import torch as th
import torch.distributed as dist
from pathlib import Path
from time import time

import matplotlib.pyplot as plt

import pickle

from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from matplotlib.figure import Figure
import wandb

import torch.nn as nn

from .replay_buffer import ReplayBuffer
from .visualization import draw_styled_network


class Trainer:
    def __init__(
        self,
        sign_net,
        actor_model,
        critic_model,
        handler,
        placement,
        policy_optimizer,
        routing,
        metrics,
        cfg,
        rank=0,
        world_size=1,
        device="cpu",
    ):
        # Multi-GPU
        self.rank = rank
        self.world_size = world_size
        self.device = device
        
        self.routing = routing
        self.metrics = metrics
        self.cfg = cfg
        
        # Move models to correct device
        actor_model = actor_model.to(self.device)
        
        if critic_model is not None:
            critic_model = critic_model.to(self.device)
            
        if sign_net is not None:
            sign_net = sign_net.to(self.device)

        # Wrap with DDP if distributed
        self.is_distributed = self.world_size > 1
        if self.is_distributed:
            self.actor_model = nn.parallel.DistributedDataParallel(
                actor_model, device_ids=[int(self.device.split(":")[-1])], output_device=int(self.device.split(":")[-1])
            )
            
            if critic_model is not None:
                self.critic_model = nn.parallel.DistributedDataParallel(
                    critic_model, device_ids=[int(self.device.split(":")[-1])], output_device=int(self.device.split(":")[-1])
                )
            else:
                self.critic_model = None

            if sign_net is not None:
                self.sign_net = nn.parallel.DistributedDataParallel(
                    sign_net, device_ids=[int(self.device.split(":")[-1])], output_device=int(self.device.split(":")[-1])
                )
            else:
                self.sign_net = None
        else:
            # single-GPU / CPU
            self.actor_model = actor_model
            self.critic_model = critic_model
            self.sign_net = sign_net

        self.handler = handler.to(self.device)
        
        
        self.placement = placement
        if self.placement is not None:
            self.placement = self.placement.to(self.device)
        
        self.output_dir = Path(HydraConfig.get().runtime.output_dir)
        
        
        # Optimizer
        param_groups = [{
                "params": self.actor_model.parameters(),
                "lr": cfg.training.actor_lr,
            }]
        
        if self.sign_net is not None:
            param_groups.append({
                "params": self.sign_net.parameters(),
                "lr": cfg.training.actor_lr,
            })
        
        if self.critic_model is not None:
            param_groups.append({
                "params": self.critic_model.parameters(),
                "lr": cfg.training.critic_lr, # Different learning rate for the critic
            })
        
        self.optimizer = th.optim.AdamW(param_groups, weight_decay=0.)
        self.policy_optimizer = policy_optimizer # RL algorithm (PPO, REINFORCE, ...)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(
            cfg.replay_buffer.batch_size_collect_effective,
            cfg.replay_buffer.batch_size_eval_effective,
            cfg.replay_buffer.critic_target,
            cfg.replay_buffer.gamma,
            cfg.replay_buffer.lambda_
        )
        
        self.step = 0
        
        # Resume from checkpoint
        if cfg.training.resume:
            self.resume_from_checkpoint(cfg.training.resume)
            
            if self.rank == 0:
                print(f"Resuming training from step {self.step}")
        else:
            self.run_id = None

        if self.rank == 0: # Do it once across all processes
            # WandB
            if cfg.wandb.logging:
                self.wandb_run = wandb.init(
                    project="routing-generation",
                    config=OmegaConf.to_container(cfg, resolve=True),
                    name=cfg.name,
                )
            else:
                self.wandb_run = None
            
            # Number of parameters
            num_actor_parameters = sum(p.numel() for p in actor_model.parameters())
            if critic_model is not None:
                num_critic_parameters = sum(p.numel() for p in critic_model.parameters())
                print(f"Total number of model parameters: actor ({num_actor_parameters / 1e6} Million) ; critic ({num_critic_parameters / 1e6} Million)")
            else:  
                print(f"Total number of model parameters: {num_actor_parameters / 1e6} Million")
                
        
    def resume_from_checkpoint(self, resume):
        checkpoint_dir = self.output_dir / "checkpoints"
        assert checkpoint_dir.exists(), "No checkpoints found."
        
        if isinstance(resume, bool):
            # resume from latest checkpoint
            checkpoint_path = max(
                checkpoint_dir.glob("step_*.pt"),
                key=lambda f: int(f.stem.split("_")[1]),
            )
        else:
            # resume from specific checkpoint
            checkpoint_path = checkpoint_dir / f"step_{resume}.pt"

        checkpoint = th.load(checkpoint_path, map_location=self.device)
        
        # Load differently whether it's distributed or not
        actor_sd = checkpoint["actor_model"]
        if self.is_distributed:
            self.actor_model.module.load_state_dict(actor_sd)
        else:
            self.actor_model.load_state_dict(actor_sd)
            
        if self.critic_model is not None:
            critic_sd = checkpoint["critic_model"]
            if self.is_distributed:
                self.critic_model.module.load_state_dict(critic_sd)
            else:
                self.critic_model.load_state_dict(critic_sd)
            
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.step = checkpoint["step"]
        self.run_id = checkpoint["run_id"]
        
    def save_checkpoint(self):
        if self.rank != 0: # Write checkpoint only once across processes
            return

        checkpoint = {}
        
        actor = self.actor_model.module.state_dict() if self.is_distributed else self.actor_model.state_dict()
        critic = None if self.critic_model is None else (self.critic_model.module.state_dict() if self.is_distributed else self.critic_model.state_dict())
        
        checkpoint["actor_model"] = actor
        checkpoint["critic_model"] = critic
        checkpoint["optimizer"] = self.optimizer.state_dict()
        checkpoint["step"] = self.step
        checkpoint["run_id"] = self.run_id

        checkpoint_dir = self.output_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        checkpoint_file = checkpoint_dir / f"step_{self.step}.pt"
        th.save(checkpoint, checkpoint_file)
        
    def train(self):
        if self.rank == 0:
            print(f"Training model on {self.device}")
            
        self.actor_model.train()
        if self.critic_model is not None:
            self.critic_model.train()
        
        # Collect a first batch of trajectories
        start_collecting_time = time()
        self.replay_buffer.clear()
        self.collect_trajectory_to_buffer()
        self.log({"training" : {"collecting_time": time() - start_collecting_time}})

        # Train
        last_step = False
        i_collect_buffer = 0
        while not last_step:
            self.step += 1
            i_collect_buffer += 1
            last_step = self.step >= self.cfg.training.num_steps
            
            # Collect transitions every `collect_interval` steps
            if i_collect_buffer % self.cfg.replay_buffer.collect_interval == 0:
                i_collect_buffer = 0
                start_collecting_time = time()
                self.replay_buffer.clear()
                self.collect_trajectory_to_buffer()
                
                self.log({"training" : {"collecting_time": time() - start_collecting_time}})



            # Do a training step
            start_update_time = time()
            log_outputs, new_collection_flag = self.run_step()
            
            # if new_collection_flag = True, trigger a new collection of trajectories
            if self.is_distributed:
                dist.all_reduce(new_collection_flag, op=dist.ReduceOp.MAX) # Check if one of the processes needs to recollect trajectories
                
            if new_collection_flag.item() == 1:
                if self.rank == 0:
                    print("KL divergence between old and new policy too high, collecting new trajectories.")
                i_collect_buffer = -1
            
            
            
            # Log every `log_interval` steps
            if self.cfg.training.log_interval > 0 and (
                self.step % self.cfg.training.log_interval == 0 or last_step
            ):
                log_outputs["update_time"] = time() - start_update_time
                self.log({"training": log_outputs})



            # Generate a batch of routings to test the model
            if self.cfg.validation.interval > 0 and (
                (self.step - self.cfg.validation.first_step) % self.cfg.validation.interval == 0
                or last_step
            ):
                self.run_test()

                if self.cfg.training.save_checkpoint:
                    self.save_checkpoint()

    def collect_trajectory_to_buffer(self):
        for i in range(self.cfg.replay_buffer.n_pass_collect):
            ( batch_each_step,
              adj_each_step,
              node_type_each_step,
              routes_two_steps_each_step,
              routes_three_steps_each_step,
              route_id_each_step,
              spectral_features_each_step,
              switch_positions_each_step,
              switch_expansion_true_each_step,
              chosen_routes_each_step,
              chosen_placement_true_each_step,
              reward_each_step,
              log_prob_each_step,
              value_each_step,
              state_each_step
            ) = self.handler.collect_trajectory(
                routing=self.routing,
                actor_model=self.actor_model,
                critic_model=self.critic_model,
                sign_net=self.sign_net,
                placement=self.placement,
                depth_episode=self.cfg.training.depth_episode
            )
                
            self.replay_buffer.push(
                     batch_each_step,
                     adj_each_step,
                     node_type_each_step,
                     routes_two_steps_each_step,
                     routes_three_steps_each_step,
                     route_id_each_step,
                     spectral_features_each_step,
                     switch_positions_each_step,
                     switch_expansion_true_each_step,
                     chosen_routes_each_step,
                     chosen_placement_true_each_step,
                     reward_each_step,
                     log_prob_each_step,
                     value_each_step,
                     state_each_step
                )
        
        self.replay_buffer.collate()

    def run_step(self):
        accumulation_steps = self.cfg.replay_buffer.n_gradient_accumulation_steps
        approx_kl = 0.
    
        self.optimizer.zero_grad()  # reset grads before accumulation
    
        for i in range(accumulation_steps):
            batch_id, old_values, old_log_probs, advantages, returns, returns_std = self.replay_buffer.sample()
        
            # Evaluate policy for the sampled batch
            new_log_probs, new_values, entropy_expansion, entropy_route, entropy_placement, switch_logits, grouped_logits, placement_logits, logs = self.handler.evaluate_sample(
                self.routing, batch_id, self.actor_model, self.critic_model, self.sign_net
            )
        
            kwargs = {
                "old_log_probs": old_log_probs,
                "values": new_values,
                "old_values": old_values,
                "advantages": advantages,
                "entropy_expansion": entropy_expansion,
                "entropy_route": entropy_route,
                "entropy_placement": entropy_placement
            }
        
            batch_loss, optimizer_logs = self.policy_optimizer(
                self.step, returns, new_log_probs, switch_logits, grouped_logits, placement_logits, **kwargs
            )
            
            logs |= optimizer_logs
            
            # Add metrics for returns
            logs["returns_mean"] = returns.mean().item() * returns_std # Unnormalize
            logs["returns_std"] = returns_std
            
            # Add metrics for logits
            logs["switch_logit_abs_max"] = switch_logits.abs().max().item()
            logs["switch_logit_mean"] = switch_logits.mean().item()
            logs["switch_logit_std"] = switch_logits.std().item()
            
            if grouped_logits.size(0) > 0:
                logs["route_logit_abs_max"] = grouped_logits.abs().max().item()
                logs["route_logit_mean"] = grouped_logits.mean().item()
                logs["route_logit_std"] = grouped_logits.std().item()
            
            if placement_logits is not None and placement_logits.size(0) > 0:
                logs["placement_logit_abs_max"] = placement_logits.abs().max().item()
                logs["placement_logit_mean"] = placement_logits.mean().item()
                logs["placement_logit_std"] = placement_logits.std().item()

        
            # If distributed and accumulating, avoid syncing grads until the last accumulation step
            if self.is_distributed and accumulation_steps > 1:
                if i < accumulation_steps - 1:
                    with self.actor_model.no_sync():
                        (batch_loss / accumulation_steps).backward()
                else:
                    (batch_loss / accumulation_steps).backward()
            else:
                (batch_loss / accumulation_steps).backward()
            
            # Compute approx kl divergence
            with th.no_grad():
                approx_kl += th.mean(old_log_probs - new_log_probs).item() / accumulation_steps
    
    
        # Clip and compute gradient norms for logging if using actor / critic methods (useful for debugging)
        max_norm = float('inf') if self.cfg.training.clip_grad_norm == None else self.cfg.training.clip_grad_norm
        actor_grad_norm = th.nn.utils.clip_grad_norm_(self.actor_model.parameters(), max_norm=max_norm).item()
        
        if self.critic_model is not None:
            logs["actor_grad_norm"] = actor_grad_norm
            
            critic_grad_norm = th.nn.utils.clip_grad_norm_(self.critic_model.parameters(), max_norm=max_norm).item()
            logs["critic_grad_norm"] = critic_grad_norm
            
    
        # Optimization step after accumulating all gradients
        self.optimizer.step()
        
        # Add approx kl to logs
        logs["approx_kl"] = approx_kl
        
        # Determine if a new batch of trajectories should be collected
        new_collection_flag = th.tensor(int(abs(approx_kl) >= self.cfg.replay_buffer.kl_limit), device="cuda")
        
        return logs, new_collection_flag

    def run_test(self):
        """Compute metrics on the generated samples and save them."""
        print(f"Running validation at {self.step} steps.")
        
        self.actor_model.eval()
        
        if self.critic_model is not None:
            self.critic_model.eval()
        
        generated_samples, wirelength, routelength, reward = self.handler.collect_trajectory(
            routing=self.routing,
            actor_model=self.actor_model,
            critic_model=self.critic_model,
            sign_net=self.sign_net,
            placement=self.placement,
            depth_episode=self.cfg.training.depth_episode,
            test=True
        )
        
        self.actor_model.train()
        
        if self.critic_model is not None:
            self.critic_model.train()
            
        
        test_results = {}

        # Collect results
        test_results["samples"] = generated_samples
            
        # Compute metrics
        for metric in self.metrics:
            test_results[str(metric)] = metric(
                predicted_samples=generated_samples,
            )
            
        # Sample plots
        routing = generated_samples[0]
        
        fig = draw_styled_network(routing["floorplan_size"], routing["blockages_positions"], routing["blockages_dimensions"], routing["graph"])
        test_results["example"] = fig
        plt.close(fig)
        
        test_results["wirelength_for_example"] = wirelength[0].item()
        test_results["routelength_for_example"] = routelength[0].item()
        test_results["reward_for_example"] = reward[0].item()
        
        test_results["wirelength_mean"] = wirelength[0].mean().item()
        test_results["routelength_mean"] = routelength[0].mean().item()
        test_results["reward_mean"] = reward[0].mean().item()
        
        # Log results
        self.log({"test": test_results})

        # Save results
        if self.cfg.training.save_checkpoint:
            test_dir = self.output_dir / "test"
            test_dir.mkdir(exist_ok=True)
            test_file = test_dir / f"step_{self.step}.pkl"
            with open(test_file, "wb") as f:
                pickle.dump(test_results, f)
        
    def log(self, log_dict: dict, prefix: str = "", indent: int = 0):
        """Logs an arbitrarily nested dict to the console and wandb."""
        if self.rank != 0:
            return
        
        for key, value in log_dict.items():
            if isinstance(value, dict):
                print(f"{'   ' * indent}{key}:")
                self.log(value, prefix=f"{prefix}{key}/", indent=indent + 1)
            elif isinstance(value, float):
                print(f"{'   ' * indent}{key}: {value}")
                if self.cfg.wandb.logging:
                    self.wandb_run.log({f"{prefix}{key}": value}, step=self.step)
            elif isinstance(value, Figure):
                if self.cfg.wandb.logging:
                    self.wandb_run.log(
                        {f"{prefix}{key}": wandb.Image(value)}, step=self.step
                    )