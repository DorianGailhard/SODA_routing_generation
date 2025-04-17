import torch as th
from pathlib import Path
from time import time

import pickle

from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from matplotlib.figure import Figure
import wandb

from torch.optim import AdamW


class Trainer:
    def __init__(
        self,
        sign_net,
        model,
        method,
        placement,
        policy_optimizer,
        routings,
        metrics,
        cfg,
    ):
        self.routings = routings
        self.metrics = metrics
        self.cfg = cfg

        self.device = "cuda" if th.cuda.is_available() else "cpu"
        self.sign_net = sign_net.to(self.device) if sign_net is not None else None
        self.model = model.to(self.device)
        
        self.method = method.to(self.device)
        self.placement = placement.to(self.device)
        
        self.output_dir = Path(HydraConfig.get().runtime.output_dir)
        self.optimizer = AdamW(self.model.parameters(), cfg.training.lr)
        self.policy_optimizer = policy_optimizer
        
        self.step = 0
        
        # Resume from checkpoint
        if cfg.training.resume:
            self.resume_from_checkpoint(cfg.training.resume)
            print(f"Resuming training from step {self.model.num_timesteps}")
        else:
            self.run_id = None

        # Logging (WandB)
        if cfg.wandb.logging:
            self.wandb_run = wandb.init(
                project="routing-generation",
                config=OmegaConf.to_container(cfg, resolve=True),
                name=cfg.name,
            )
            
        num_parameters = sum(p.numel() for p in model.parameters())
        print(f"Total number of model parameters: {num_parameters / 1e6} Million")
        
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

        checkpoint = th.load(checkpoint_path)
        self.trainer.model.policy.load_state_dict(checkpoint["model"])
        self.trainer.model.policy.optimizer.load_state_dict(checkpoint["optimizer"])
        self.step = checkpoint["step"]
        self.run_id = checkpoint["run_id"]
        
    def save_checkpoint(self):
        """Save model."""
        checkpoint = {}
        checkpoint["model"] = self.trainer.model.state_dict()
        checkpoint["optimizer"] = self.trainer.model.policy.optimizer.state_dict()
        checkpoint["step"] = self.step
        checkpoint["run_id"] = self.trainer.run_id

        checkpoint_file = self.checkpoint_dir / f"step_{self.num_timesteps}.pt"
        th.save(checkpoint, checkpoint_file)
        
    def train(self):
        print(f"Training model on {self.device}")
        self.model.train()

        last_step = False
        while not last_step:
            self.step += 1
            last_step = self.step == self.cfg.training.num_steps

            step_start_time = time()
            log_outputs = {}
            
            log_outputs = self.run_episode()
            
            if self.cfg.training.log_interval > 0 and (
                self.step % self.cfg.training.log_interval == 0 or last_step
            ):
                log_outputs["step_time"] = time() - step_start_time
                self.log({"training": log_outputs})

            if self.cfg.validation.interval > 0 and (
                self.step >= self.cfg.validation.first_step
                and self.step % self.cfg.validation.interval == 0
                or last_step
            ):
                self.run_test()

                if self.cfg.training.save_checkpoint:
                    self.save_checkpoint()

    def run_episode(self):
        reward_each_step, probability_each_step = self.method.run_episode(
            routings=self.routings, model=self.model, sign_net=self.sign_net, placement=self.placement, depth_episode=self.cfg.training.depth_episode
        )

        returns = self.policy_optimizer(self.model, self.optimizer, reward_each_step, probability_each_step)
        
        # Will be logged
        log_outputs = {}
        log_outputs["returns"] = returns.mean().item()

        return log_outputs

    def run_test(self):
        """Compute metrics on the generated samples and save them."""
        print(f"Running validation at {self.num_timesteps} steps.")

        reward_each_step, probability_each_step, generated_samples = self.method.run_test(
            routings=self.routings, model=self.model, sign_net=self.sign_net, placement=self.placement, depth_episode=self.cfg.training.depth_episode
        )
        
        test_results = {}

        # Collect results
        test_results["samples"] = generated_samples
            
        # Compute metrics
        for metric in self.trainer.metrics:
            test_results[str(metric)] = metric(
                predicted_samples=generated_samples,
            )

        # Log results
        self.log({"test": test_results})

        # Save results
        test_file = self.test_dir / f"step_{self.num_timesteps}.pkl"
        with open(test_file, "wb") as f:
            pickle.dump(test_results, f)
        
    def log(self, log_dict: dict, prefix: str = "", indent: int = 0):
        """Logs an arbitrarily nested dict to the console and wandb."""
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