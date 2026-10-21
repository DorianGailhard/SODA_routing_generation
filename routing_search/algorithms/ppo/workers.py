"""PPO episode assignments and packed worker targets."""

import torch as th

from routing_search.runtime.workers import (
    _balanced_worker_instances,
    run_episode_workers,
)

from .rollout import collect_worker
from .targets import PPOTargets


# ===========================================================================
# Collection and validation workers
# ===========================================================================

def collect_data_multiprocessing(
    trainer, n_workers, worker_collect_fn=collect_worker, instance_ids=None,
):
    collect_training_data = instance_ids is None
    if collect_training_data:
        n_instances = len(trainer.context)
        n_trajectories = int(trainer.cfg.algo.parameters.n_trajectories)
        instance_groups = _balanced_worker_instances(
            n_trajectories, n_workers, n_instances,
            instance_offset=int(trainer.rank) * (n_trajectories % n_instances),
        )
    else:
        instance_groups = [
            list(instance_ids[worker::n_workers]) for worker in range(n_workers)
        ]
    options = [
        {
            "cfg": trainer.cfg,
            "worker_id": worker,
            "sample_actions": collect_training_data,
            "collect_training_data": collect_training_data,
        }
        for worker in range(n_workers)
    ]
    results = run_episode_workers(
        trainer, instance_groups, worker_collect_fn, options,
        serialize_result=_serialize_worker_result,
    )
    return [_deserialize_worker_result(result) for result in results]


# ===========================================================================
# Worker result serialization
# ===========================================================================

def _serialize_worker_result(result):
    state_refs, targets, returns, best_candidates = result
    return (
        state_refs,
        None if targets is None else {
            name: value.numpy() for name, value in vars(targets).items()
        },
        returns,
        best_candidates,
    )


def _deserialize_worker_result(result):
    state_refs, targets, returns, best_candidates = result
    return (
        state_refs,
        None if targets is None else PPOTargets(**{
            name: th.from_numpy(value) for name, value in targets.items()
        }),
        returns,
        best_candidates,
    )
