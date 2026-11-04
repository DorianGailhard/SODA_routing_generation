"""Log experiment metrics and the best solutions found during a run."""

import os
import pickle

import torch as th
import torch.distributed as dist

from routing_search.runtime.types import LogImage


# ===========================================================================
# Console and W&B logging
# ===========================================================================

def reward_log_stats(returns):
    """Summarize collected episode rewards for scalar logging."""
    rewards = th.as_tensor(returns, dtype=th.float)
    return {
        "mean_reward": rewards.mean().item(),
        "max_reward": rewards.max().item(),
        "std_reward": rewards.std(unbiased=False).item(),
    }


def log_metrics(trainer, metrics: dict, prefix="", indent=0):
    """Print nested metrics and optionally send scalars and figures to W&B."""
    if trainer.rank != 0:
        return

    for key, value in metrics.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            print(f"{'   ' * indent}{key}:", flush=True)
            log_metrics(trainer, value, prefix=f"{name}/", indent=indent + 1)
        elif isinstance(value, (float, int, str)):
            print(f"{'   ' * indent}{key}: {value}", flush=True)
            if trainer.wandb_run is not None:
                trainer.wandb_run.log({name: value}, step=trainer.step)
        elif isinstance(value, LogImage) and trainer.wandb_run is not None:
            import wandb

            trainer.wandb_run.log({name: wandb.Image(value.data)}, step=trainer.step)


# ===========================================================================
# Best solutions
# ===========================================================================

def log_best_solutions(trainer, candidates, source="training"):
    """Gather winners, release live refs, and save improvements on rank zero."""
    references = [reference for _, _, reference in candidates]
    try:
        # Read only each instance's local winner before gathering across ranks.
        local_best = {}
        for instance_id, episode_return, reference in candidates:
            instance_id = int(instance_id)
            reward = float(episode_return)
            previous = local_best.get(instance_id)
            if previous is None or reward > previous[0]:
                local_best[instance_id] = (reward, reference)
        states = (
            trainer.server.get_state(
                [reference for _, reference in local_best.values()], device="cpu"
            )
            if local_best else []
        )
        local_solutions = [
            (instance_id, reward, state)
            for (instance_id, (reward, _)), state in zip(local_best.items(), states)
        ]
        solutions_by_rank = [local_solutions]
        if trainer.is_distributed:
            solutions_by_rank = [None] * trainer.world_size if trainer.rank == 0 else None
            dist.gather_object(local_solutions, solutions_by_rank, dst=0)
            if trainer.rank != 0:
                return []
    finally:
        # CPU snapshots are independent; all candidate slots can now be reused.
        if references:
            trainer.server.release(references)

    best_solutions = {}
    for rank_solutions in solutions_by_rank:
        for instance_id, reward, state in rank_solutions:
            previous = best_solutions.get(instance_id)
            if previous is None or reward > previous[0]:
                best_solutions[instance_id] = (reward, state)

    for instance_id, (reward, state) in best_solutions.items():
        previous_reward = trainer.best_return.get(instance_id)
        if previous_reward is not None and reward <= previous_reward:
            continue

        artifacts = trainer.env.evaluation_artifacts(state, trainer.context)
        try:
            results = {"source": source, "reward": reward, **artifacts.metrics}
            for metric in trainer.metrics:
                results[str(metric)] = metric(predicted_samples=artifacts.sample)
            instance_name = trainer.context.name(instance_id)
            best_dir = trainer.output_dir / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            solution_path = best_dir / f"{instance_name}.pkl"
            temporary_path = solution_path.with_suffix(".tmp")
            with temporary_path.open("wb") as stream:
                pickle.dump(
                    {"step": trainer.step, "sample": artifacts.sample, **results}, stream
                )
            os.replace(temporary_path, solution_path)
            trainer.best_return[instance_id] = reward

            if artifacts.visualization is not None:
                results["example"] = LogImage(artifacts.visualization)
            log_metrics(trainer, {"best": {instance_name: results}})
        finally:
            if artifacts.cleanup is not None:
                artifacts.cleanup()

    # Validation needs all winners, even when none improve the training record.
    return [
        (instance_id, reward, state)
        for instance_id, (reward, state) in best_solutions.items()
    ]
