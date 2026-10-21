import os


os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


import math
import random
from pathlib import Path

import hydra
import numpy as np
import torch as th
import torch.distributed as dist
from omegaconf import DictConfig, open_dict

from routing_search.environments.routing.data import (
    RoutingContext,
    RoutingContextSet,
    RoutingDataset,
    load_routing_dataset,
)
from routing_search.environments.routing.environment import RoutingEnvironment
from routing_search.runtime.distributed import initialize_distributed


ROOT = Path(__file__).resolve().parent
BASE_SEED = 0


# ===========================================================================
# Environment and model
# ===========================================================================

def build_environment(cfg, dataset: RoutingDataset):
    # Each floorplan can specify its own switch budget.
    contexts = [
        RoutingContext(
            routing=instance.routing,
            floorplan_image_size=cfg.model.floorplan_image_size,
            max_expansions=cfg.env.parameters.switch_budget,
        )
        for instance in dataset.instances
    ]
    context = RoutingContextSet(
        contexts,
        [instance.name for instance in dataset.instances],
    )
    env = RoutingEnvironment(max_expansions=cfg.env.parameters.switch_budget)

    if cfg.algo.name == "classical":
        from routing_search.environments.routing.model.uniform import (
            UniformRoutingModel,
        )

        return env, context, UniformRoutingModel()

    from routing_search.environments.routing.model.model import RoutingModel

    model = RoutingModel(
        init_in_features=2,
        target_in_features=2,
        switch_in_features=2,
        emb_features=cfg.model.emb_features,
        hidden_features=cfg.model.hidden_features,
        value_hidden_features=cfg.model.value_hidden_features,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout,
        num_routes=context.max_n_routes,
        num_init=context.max_n_init,
        num_target=context.max_n_target,
        floorplan_image_channels=context.floorplan_images.size(1),
        num_value_tasks=len(context),
        num_value_outputs=int(cfg.algo.parameters.get("value_quantiles", 1)),
        popart_decay_per_collection=cfg.training.popart.decay_per_collection,
        popart_min_std=cfg.training.popart.min_std,
    )
    return env, context, model


# ===========================================================================
# Algorithm and trainer
# ===========================================================================

def build_experiment(cfg, dataset, *, rank=0, world_size=1, device="cpu"):
    from routing_search.algorithms.classical.algorithm import Classical
    from routing_search.algorithms.mcts.algorithm import MCTS
    from routing_search.algorithms.ppo.algorithm import PPO
    from routing_search.training.trainer import Trainer

    algorithms = {"MCTS": MCTS, "PPO": PPO, "classical": Classical}

    # Split each training batch into passes that fit in GPU memory.
    with open_dict(cfg.training):
        batch_size = int(cfg.training.training_batch_size)
        microbatch = int(cfg.training.microbatch_size_per_gpu)
        cfg.training.n_gradient_accumulation_steps = math.ceil(
            batch_size / microbatch
        )

    env, context, model = build_environment(cfg, dataset)
    return Trainer(
        model=model,
        env=env,
        context=context,
        metrics=[],
        cfg=cfg,
        algorithm=algorithms[cfg.algo.name](),
        rank=rank,
        world_size=world_size,
        device=device,
    )


# ===========================================================================
# Experiment lifecycle
# ===========================================================================

@hydra.main(config_path="config", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    trainer = None
    try:
        runtime = initialize_distributed(cfg)
        seed = int(cfg.get("seed", BASE_SEED)) + runtime.rank
        random.seed(seed)
        np.random.seed(seed)
        th.manual_seed(seed)
        th.cuda.manual_seed_all(seed)

        dataset_path = ROOT / "data" / cfg.dataset.filename
        dataset = load_routing_dataset(dataset_path)
        trainer = build_experiment(
            cfg,
            dataset,
            rank=runtime.rank,
            world_size=runtime.world_size,
            device=runtime.device,
        )
        th.set_float32_matmul_precision("high")
        trainer.train()
        if dist.is_initialized():
            dist.barrier()
    finally:
        if trainer is not None:
            trainer.server.shutdown()
            if trainer.wandb_run is not None:
                trainer.wandb_run.finish()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
