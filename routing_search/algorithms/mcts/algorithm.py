"""Trainer-facing MCTS algorithm adapter."""

import os


os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch as th

from routing_search.runtime.types import Batch, CollectionOutput
from routing_search.training.logging import reward_log_stats

from .loss import mcts_loss
from .rollout import collect_worker
from .targets import MCTSTargets
from .workers import collect_data_multiprocessing


# ===========================================================================
# MCTS-specific methods for the trainer
# ===========================================================================

class MCTS:
    worker_collect_fn = staticmethod(collect_worker)

    def __init__(self):
        self.collection_n = 0


    def initialize(self, trainer):
        pass


    def state_dict(self):
        return {"collection_n": self.collection_n}


    def load_state_dict(self, state):
        self.collection_n = int(state["collection_n"])


    def state_bank_capacity(self, trainer):
        params = trainer.cfg.algo.parameters
        n_instances = len(trainer.context)
        trajectories_per_instance = (
            int(params.n_trajectories) + n_instances - 1
        ) // n_instances
        capacity = max(
            (int(params.n_simulations) + 2) * trajectories_per_instance,
            int(params.n_simulations_test) + 2,
        )
        return [capacity] * n_instances


    def sample_reuse(self, trainer):
        return float(trainer.cfg.algo.replay_buffer.expected_replays_per_sample)


    # ===========================================================================
    # Collection and replay
    # ===========================================================================

    def collect_data(self, trainer):
        policy_step_size = float(
            getattr(trainer.cfg.algo.parameters.gumbel, "improvement_step_size", 1.0)
        )
        self.collection_n += 1
        critic_step_size = max(policy_step_size, 1.0 / self.collection_n)
        stored_ref_batches = []
        target_batches = []
        returns = {instance_id: [] for instance_id in range(len(trainer.context))}
        candidates = []
        n_workers = int(trainer.cfg.algo.parameters.cpu_workers)
        temperature = float(trainer.cfg.algo.parameters.gumbel.scale)
        worker_results = collect_data_multiprocessing(
            trainer,
            n_workers,
            temperature,
            worker_collect_fn=self.worker_collect_fn,
            critic_step_size=critic_step_size,
        )

        for (
            stored_refs,
            targets,
            worker_returns,
            worker_candidates,
        ) in worker_results:
            if len(stored_refs):
                stored_ref_batches.append(np.asarray(stored_refs, dtype=np.int64))
            if targets is not None:
                target_batches.append(targets)
            for instance_id, values in worker_returns.items():
                returns[int(instance_id)].extend(values)
            for instance_id, candidate in worker_candidates.items():
                candidates.append((int(instance_id), *candidate))
        all_stored_refs = (
            np.concatenate(stored_ref_batches)
            if stored_ref_batches
            else np.empty(0, dtype=np.int64)
        )
        if all_stored_refs.size:
            try:
                states, target_groups = trainer.server.get_stored_states(
                    all_stored_refs,
                    device=trainer.device,
                )
                packed_targets = MCTSTargets.batch(target_batches)
                # Stored states are split across chunks, not extracted in request order.
                target_order = th.tensor(
                    [position for group in target_groups for position in group],
                    dtype=th.long,
                    device=packed_targets.returns.device,
                )
                state_batch = type(states[0]).batch(states)
                target_batch = MCTSTargets.unbatch(packed_targets, [target_order])[0]
                trainer.replay_buffer.push(Batch(state_batch, target_batch))
            finally:
                trainer.server.release_stored_states(all_stored_refs)

        logs = {
            trainer.context.name(instance_id): reward_log_stats(values)
            for instance_id, values in returns.items()
        }
        logs["num_collected_states"] = len(all_stored_refs)
        return CollectionOutput(logs=logs, candidates=candidates)


    # ===========================================================================
    # Loss and validation
    # ===========================================================================

    def compute_loss(
        self, trainer, batch, policy_out, value, normalized_value, normalized_target
    ):
        loss, logs = mcts_loss(
            batch=batch,
            policy_out=policy_out,
            value=value,
            normalized_value=normalized_value,
            normalized_target=normalized_target,
            value_coef=trainer.cfg.algo.parameters.value_coef,
        )
        per_task_metrics = logs.pop("_per_task_value_quality_metrics")
        for instance_id, metrics in enumerate(per_task_metrics):
            if metrics is not None:
                logs.setdefault(trainer.context.name(instance_id), {}).update(metrics)
        return loss, logs


    def run_validation_episodes(self, trainer, instance_ids):
        """Evaluate one MCTS episode per instance through shared-memory workers."""
        instance_ids = [int(instance_id) for instance_id in instance_ids]
        if not instance_ids:
            return []

        worker_results = collect_data_multiprocessing(
            trainer,
            int(trainer.cfg.algo.parameters.cpu_workers),
            temperature=trainer.cfg.algo.parameters.gumbel.scale_test,
            worker_collect_fn=self.worker_collect_fn,
            instance_ids=instance_ids,
        )
        return [
            (int(instance_id), *candidate)
            for _, _, _, candidates in worker_results
            for instance_id, candidate in candidates.items()
        ]


