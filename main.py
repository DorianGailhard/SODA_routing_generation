import os
import pickle
import random
from pathlib import Path
import math

import hydra
import numpy as np
import torch as th
import torch.distributed as dist
from omegaconf import DictConfig, open_dict

import graph_generation as gg

def infer_distributed_params():
    """Infer parameters for multi-GPU."""
    # --- torchrun / torch.distributed.launch ---
    if "RANK" in os.environ and "LOCAL_RANK" in os.environ:
        return (
            int(os.environ["RANK"]),
            int(os.environ["LOCAL_RANK"]),
            int(os.environ["WORLD_SIZE"])
        )

    # --- SLURM ---
    if "SLURM_PROCID" in os.environ:
        return (
            int(os.environ["SLURM_PROCID"]),             # global rank
            int(os.environ.get("SLURM_LOCALID", 0)),     # local GPU index
            int(os.environ.get("SLURM_NTASKS", 1))       # world size
        )

    # --- Single GPU fallback ---
    return 0, 0, 1


@hydra.main(config_path="config", config_name="config", version_base="1.3")
def main(cfg: DictConfig):    
    # --- Multi-GPU init ---
    rank, local_rank, world_size = infer_distributed_params()
    is_distributed = world_size > 1
    
    if is_distributed:
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29500")
    
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world_size,
            init_method="env://",
        )
    
    th.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    
    if cfg.debugging:
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
        
    # --- Config check ---
    if not cfg.replay_buffer.critic_target in ['gae', 'monte_carlo']:
        raise ValueError("Unknown critic target : {cfg.replay_buffer.critic_target}")
        
    # Add effective batch sizes to the config file
    with open_dict(cfg.replay_buffer):
        # --- Effective batch sizes for training ---
        batch_eval_per_gpu = math.ceil(
            cfg.replay_buffer.batch_size_eval_total / world_size
        )
        batch_eval_effective = min(
            batch_eval_per_gpu,
            cfg.replay_buffer.batch_size_eval_per_GPU_max
        )
        
        cfg.replay_buffer.batch_size_eval_effective = batch_eval_effective
        cfg.replay_buffer.n_gradient_accumulation_steps = math.ceil(
            batch_eval_per_gpu / batch_eval_effective
        )
    
        # --- Effective batch sizes for collection ---
        batch_collect_per_gpu = math.ceil(
            cfg.replay_buffer.n_trajectories_collect / world_size
        )
        batch_collect_effective = min(
            batch_collect_per_gpu,
            cfg.replay_buffer.batch_size_collect_per_GPU_max
        )
        
        cfg.replay_buffer.batch_size_collect_effective = batch_collect_effective
        cfg.replay_buffer.n_pass_collect = math.ceil(
            batch_collect_per_gpu / batch_collect_effective
        )
        
    # Fix seeds — make them different per rank to diversify data collection across processes
    seed = 1 + local_rank
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)

    # routing
    if cfg.dataset.load:
        with open(Path("./data") / f"{cfg.dataset.name}.pkl", "rb") as f:
            routing = pickle.load(f)

    routing = gg.data.Routing(routing=routing, positions_predicted_by_model=(cfg.training.placement=="predicted"))

    # Metrics
    validation_metrics = [
        #gg.metrics.Novelty(),
    ]
    
    # Placement
    if cfg.training.placement == "replace":
        placement = gg.placement.RePlAce()
        placement_predicted_dim = 0
    elif cfg.training.placement == "predicted":
        placement = None
        placement_predicted_dim = routing.placement_positions.shape[:2]
    else:
        raise ValueError(f"Unknown placement name: {cfg.training.placement}")

    # Spectral Features
    spectrum_extractor = (
        gg.spectral.SpectrumExtractor(
            num_features=cfg.spectral.num_features,
            normalized=cfg.spectral.normalized_laplacian,
        )
        if cfg.spectral.num_features > 0
        else None
    )

    # Model
    if cfg.spectral.num_features > 0:
        sign_net = gg.model.SignNet(
            num_eigenvectors=cfg.spectral.num_features,
            hidden_features=cfg.sign_net.hidden_features,
            out_features=cfg.actor_model.emb_features,
            num_layers=cfg.sign_net.num_layers,
        )
    else:
        sign_net = None

    if cfg.actor_model.name == "ppgn":
        actor_model = gg.model.PPGN_actor(
            init_in_features=2,
            target_in_features=2,
            switch_in_features=2,
            switch_expansion_out_features=1,
            switch_placement_out_features=placement_predicted_dim,
            edge_out_features=1,
            emb_features=cfg.actor_model.emb_features,
            hidden_features=cfg.actor_model.hidden_features,
            ppgn_features=cfg.actor_model.ppgn_features,
            num_layers=cfg.actor_model.num_layers,
            dropout=cfg.actor_model.dropout,
            latent_map_size=cfg.actor_model.latent_map_size,
            latent_channels=cfg.actor_model.latent_channels,
            kernel_sizes=cfg.actor_model.kernel_sizes,
            channel_sizes=cfg.actor_model.channel_sizes
        )
    else:
        raise ValueError(f"Unknown actor model name: {cfg.actor_model.name}")
    
    
    if cfg.optimizer.compute_value_function:
        if cfg.critic_model.name == "ppgn":
            critic_model = gg.model.PPGN_critic(
                init_in_features=2,
                target_in_features=2,
                switch_in_features=2,
                emb_features=cfg.actor_model.emb_features,
                hidden_features=cfg.actor_model.hidden_features,
                ppgn_features=cfg.actor_model.ppgn_features,
                num_layers=cfg.actor_model.num_layers,
                dropout=cfg.actor_model.dropout
            )
        else:
            raise ValueError(f"Unknown critic model name: {cfg.critic_model.name}")
    else:
        critic_model = None

    # Object that will handle everything regarding the hierarchical pipeline
    handler = gg.Handler(
        predict_placement=(cfg.training.placement == "predicted"),
        batch_size_collect=cfg.replay_buffer.batch_size_collect_effective,
        batch_size_eval=cfg.replay_buffer.batch_size_eval_effective,
        spectrum_extractor=spectrum_extractor,
        emb_features=cfg.actor_model.emb_features,
    )
    
    # Policy update
    if cfg.optimizer.name == "REINFORCE":
        policy_optimizer = gg.optimizer.Reinforce(
            gamma=cfg.optimizer.parameters.gamma,
            reg_logits_coef=cfg.training.regularization_logits
        )
    elif cfg.optimizer.name == "PPO":
        policy_optimizer = gg.optimizer.PPO(
            clip_epsilon=cfg.optimizer.parameters.clip_epsilon,
            value_coef=cfg.optimizer.parameters.value_coef,
            entropy_coef=cfg.optimizer.parameters.entropy_coef,
            clip_value_loss=cfg.optimizer.parameters.clip_value_loss,
            normalize_advantages=cfg.optimizer.parameters.normalize_advantages,
            entropy_decay_rate=cfg.optimizer.parameters.entropy_decay_rate,
            reg_logits_coef=cfg.training.regularization_logits,
            warm_up=cfg.optimizer.parameters.warm_up
        )
    else:
        raise ValueError(f"Unknown policy optimizer name: {cfg.optimizer.name}")

    # Trainer
    th.set_float32_matmul_precision("high")
    trainer = gg.training.Trainer(
        sign_net=sign_net,
        actor_model=actor_model,
        critic_model=critic_model,
        handler=handler,
        placement=placement,
        policy_optimizer=policy_optimizer,
        routing=routing,
        metrics=validation_metrics,
        cfg=cfg,
        rank=local_rank,
        world_size=world_size,
        device=device,
    )
    
    trainer.train()
    
    
    
    # Wait for all processes to be finished before destroying multi-GPU
    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()