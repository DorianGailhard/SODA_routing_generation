"""Trainer-facing PPO-EWMA algorithm and proximal-policy state."""

import copy

import torch as th

from routing_search.runtime.types import Batch, CollectionOutput
from routing_search.training.logging import reward_log_stats

from .ewma import AdvantageEWMA, advantage_moments
from .loss import ppo_loss
from .rollout import collect_worker
from .targets import PPOTargets
from .workers import collect_data_multiprocessing


# ===========================================================================
# PPO-specific methods for the trainer
# ===========================================================================

class PPO:
    worker_collect_fn = staticmethod(collect_worker)

    def __init__(self):
        self.prox_model = None
        self.prox_total_weight = 1.0
        self._pending_prox_state = None
        self.advantage_ewma = None
        self._pending_advantage_ewma_state = None


    def initialize(self, trainer):
        """Create the frozen proximal policy after model weights are loaded."""
        if trainer.cfg.algo.parameters.proximal_ewma_decay is None:
            return

        model = trainer.model.module if trainer.is_distributed else trainer.model
        self.prox_model = copy.deepcopy(model).to(trainer.device).eval()
        self.prox_model.requires_grad_(False)
        if self._pending_prox_state is not None:
            self.prox_model.load_state_dict(self._pending_prox_state)
            self._pending_prox_state = None


    def state_dict(self):
        state = {}
        if self.prox_model is not None:
            state.update(
                {
                    "proximal_model": self.prox_model.state_dict(),
                    "proximal_total_weight": self.prox_total_weight,
                }
            )
        if self.advantage_ewma is not None:
            state["advantage_ewma"] = self.advantage_ewma.state_dict()
        return state


    def load_state_dict(self, state):
        self._pending_prox_state = state.get("proximal_model")
        self.prox_total_weight = float(state.get("proximal_total_weight", 1.0))
        self._pending_advantage_ewma_state = state.get("advantage_ewma")


    def state_bank_capacity(self, trainer):
        params = trainer.cfg.algo.parameters
        n_instances = len(trainer.context)
        trajectories_per_instance = (
            int(params.n_trajectories) + n_instances - 1
        ) // n_instances
        return [
            2
            * trajectories_per_instance
            * trainer.env.trajectory_state_capacity(trainer.context[instance_id])
            for instance_id in range(n_instances)
        ]


    def sample_reuse(self, trainer):
        return float(trainer.cfg.algo.replay_buffer.epochs_per_rollout)


    # ===========================================================================
    # Collection and replay
    # ===========================================================================

    def collect_data(self, trainer):
        n_workers = int(trainer.cfg.algo.parameters.cpu_workers)
        n_instances = len(trainer.context)
        worker_results = collect_data_multiprocessing(
            trainer, n_workers, worker_collect_fn=self.worker_collect_fn,
        )

        all_state_refs = []
        all_targets = []
        returns = {instance_id: [] for instance_id in range(n_instances)}
        candidates = []
        for (
            state_refs,
            targets,
            worker_returns,
            worker_candidates,
        ) in worker_results:
            all_state_refs.extend(state_refs)
            if targets is not None:
                all_targets.append(targets)
            for instance_id, values in worker_returns.items():
                returns[int(instance_id)].extend(values)
            for instance_id, candidate in worker_candidates.items():
                candidates.append((int(instance_id), *candidate))

        if all_state_refs:
            try:
                states = trainer.server.get_batched_state(
                    all_state_refs,
                    device=trainer.device,
                )
                targets = PPOTargets.batch(all_targets)
                if trainer.cfg.algo.parameters.normalize_advantages:
                    # Update per-instance statistics once for the whole collection.
                    decay = float(trainer.cfg.algo.parameters.advantage_ewma_decay)
                    if self.advantage_ewma is None or self.advantage_ewma.decay != decay:
                        self.advantage_ewma = AdvantageEWMA(decay)
                        if self._pending_advantage_ewma_state is not None:
                            self.advantage_ewma.load_state_dict(self._pending_advantage_ewma_state)
                            self._pending_advantage_ewma_state = None
                    moments = advantage_moments(
                        targets.advantages, states.instance_id, n_instances
                    )
                    if trainer.is_distributed:
                        moments = moments.to(trainer.device)
                        th.distributed.all_reduce(moments, op=th.distributed.ReduceOp.SUM)
                    self.advantage_ewma.update(moments)
                    targets.advantages = self.advantage_ewma.normalize(
                        targets.advantages, states.instance_id
                    )
                trainer.replay_buffer.push(Batch(states, targets))
            finally:
                trainer.server.release(all_state_refs)

        logs = {
            trainer.context.name(instance_id): reward_log_stats(values)
            for instance_id, values in returns.items()
        }
        logs["num_collected_states"] = len(all_state_refs)
        return CollectionOutput(logs=logs, candidates=candidates)


    # ===========================================================================
    # Loss and validation
    # ===========================================================================

    def compute_loss(
        self, trainer, batch, policy_out, value, normalized_value, normalized_target
    ):
        prox_policy_out = None
        if trainer.cfg.algo.parameters.proximal_ewma_decay is not None:
            with th.no_grad():
                prox_policy_out, _ = trainer.env.evaluate_model(
                    trainer.context,
                    batch.state,
                    self.prox_model,
                )

        loss, logs = ppo_loss(
            batch=batch,
            policy_out=policy_out,
            value=value,
            normalized_value=normalized_value,
            normalized_target=normalized_target,
            clip_coef=trainer.cfg.algo.parameters.clip_coef,
            value_coef=trainer.cfg.algo.parameters.value_coef,
            entropy_coef=trainer.cfg.algo.parameters.entropy_coef,
            prox_policy_out=prox_policy_out,
            imp_samp_max=trainer.cfg.algo.parameters.imp_samp_max,
            n_tasks=len(trainer.context),
        )
        per_task_metrics = logs.pop("_per_task_value_quality_metrics")
        for instance_id, metrics in enumerate(per_task_metrics):
            if metrics is not None:
                logs.setdefault(trainer.context.name(instance_id), {}).update(metrics)
        return loss, logs


    def after_optimizer_step(self, trainer):
        decay = trainer.cfg.algo.parameters.proximal_ewma_decay
        if decay is None:
            return
        decay = float(decay)

        new_total_weight = decay * self.prox_total_weight + 1.0
        old_weight = decay * self.prox_total_weight / new_total_weight
        new_weight = 1.0 / new_total_weight

        actor = trainer.model.module if trainer.is_distributed else trainer.model
        prox_model = self.prox_model

        with th.no_grad():
            for prox_param, param in zip(prox_model.parameters(), actor.parameters()):
                prox_param.mul_(old_weight).add_(param.detach(), alpha=new_weight)

            for prox_buffer, buffer in zip(prox_model.buffers(), actor.buffers()):
                if prox_buffer.dtype.is_floating_point:
                    prox_buffer.mul_(old_weight).add_(buffer.detach(), alpha=new_weight)
                else:
                    prox_buffer.copy_(buffer)

        self.prox_total_weight = new_total_weight


    def run_validation_episodes(self, trainer, instance_ids):
        """Evaluate one greedy PPO episode per instance in a mixed batch."""
        instance_ids = [int(instance_id) for instance_id in instance_ids]
        if not instance_ids:
            return []

        worker_results = collect_data_multiprocessing(
            trainer,
            int(trainer.cfg.algo.parameters.cpu_workers),
            worker_collect_fn=self.worker_collect_fn,
            instance_ids=instance_ids,
        )
        return [
            (int(instance_id), *candidate)
            for _, _, _, candidates in worker_results
            for instance_id, candidate in candidates.items()
        ]
