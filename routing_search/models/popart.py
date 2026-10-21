"""Adaptive value-target normalization with output-preserving updates."""

import torch as th
import torch.nn.functional as F
from torch.nn import Linear


# ===========================================================================
# Value-target moments
# ===========================================================================

def value_target_moments(targets, task_ids, n_tasks):
    """Compute per-task counts, sums, and squared sums for scalar or vector targets."""
    targets = targets.detach()
    if targets.ndim == 2:
        target_means = targets.double().mean(dim=-1)
        target_squares = targets.double().square().mean(dim=-1)
    else:
        target_means = targets.reshape(-1).double()
        target_squares = target_means.square()
    task_ids = task_ids.detach().reshape(-1).long()
    moments = target_means.new_zeros((n_tasks, 3))
    if target_means.numel() == 0:
        return moments
    moments[:, 0] = th.bincount(task_ids, minlength=n_tasks).to(target_means)
    moments[:, 1].scatter_add_(0, task_ids, target_means)
    moments[:, 2].scatter_add_(0, task_ids, target_squares)
    return moments


# ===========================================================================
# Popart
# ===========================================================================

class PopArtLinear(Linear):
    """Linear value output whose raw predictions survive statistic updates."""

    def __init__(
        self,
        in_features,
        out_features=1,
        *,
        outputs_per_task=1,
        decay_per_collection=0.95,
        min_std=1e-3,
    ):
        super().__init__(in_features, out_features)

        self.outputs_per_task = int(outputs_per_task)
        self.decay_per_collection = float(decay_per_collection)
        self.min_std = float(min_std)
        self.register_buffer("target_mean", th.zeros(out_features))
        self.register_buffer("target_second_moment", th.ones(out_features))
        self.register_buffer("target_std", th.ones(out_features))
        self.register_buffer("stats_initialized", th.zeros(out_features, dtype=th.bool))


    def forward(self, inputs):
        normalized = F.linear(inputs, self.weight, self.bias)
        return normalized * self.target_std + self.target_mean


    def normalize(self, values, task_ids=None):
        """Normalize scalar or vector values with their task's statistics."""
        if task_ids is None:
            mean, std = self.target_mean[0], self.target_std[0]
        else:
            task_ids = task_ids.to(device=values.device, dtype=th.long).reshape(-1)
            output_ids = task_ids * self.outputs_per_task
            if values.ndim == 2:
                output_ids = output_ids[:, None] + th.arange(
                    self.outputs_per_task, device=values.device
                )
            mean, std = self.target_mean[output_ids], self.target_std[output_ids]
        return (values - mean) / std


    @th.no_grad()
    def update(self, counts, target_sums, target_square_sums, optimizer=None):
        """Update task moments and preserve initialized raw outputs exactly.

        ``counts``, ``target_sums``, and ``target_square_sums`` contain one
        aggregate per output task. Empty tasks are left untouched, allowing a
        shared model to train from partially mixed minibatches.
        """
        # All outputs of a task share the same normalization statistics.
        counts, target_sums, target_square_sums = (
            th.as_tensor(moment, device=self.weight.device, dtype=self.weight.dtype)
            .reshape(-1)
            .repeat_interleave(self.outputs_per_task)
            for moment in (counts, target_sums, target_square_sums)
        )
        active = counts > 0
        if not active.any():
            return

        safe_counts = counts.clamp_min(1)
        batch_mean = target_sums / safe_counts
        batch_second_moment = target_square_sums / safe_counts
        new_mean = self.target_mean.clone()
        new_second_moment = self.target_second_moment.clone()

        initialized = active & self.stats_initialized
        decay = self.decay_per_collection
        new_mean[initialized] = (
            decay * self.target_mean[initialized]
            + (1.0 - decay) * batch_mean[initialized]
        )
        new_second_moment[initialized] = (
            decay * self.target_second_moment[initialized]
            + (1.0 - decay) * batch_second_moment[initialized]
        )

        # The first collection calibrates a task directly to its targets.
        uninitialized = active & ~self.stats_initialized
        new_mean[uninitialized] = batch_mean[uninitialized]
        new_second_moment[uninitialized] = batch_second_moment[uninitialized]
        new_std = (
            (new_second_moment - new_mean.square()).clamp_min(self.min_std**2).sqrt()
        )

        # Preserve raw predictions for tasks whose statistics were already set.
        ratio = th.ones_like(self.target_std)
        ratio[initialized] = self.target_std[initialized] / new_std[initialized]
        self.weight[initialized] = self.weight[initialized] * ratio[initialized, None]
        self.bias[initialized] = (
            self.target_std[initialized] * self.bias[initialized]
            + self.target_mean[initialized]
            - new_mean[initialized]
        ) / new_std[initialized]

        self.target_mean[active] = new_mean[active]
        self.target_second_moment[active] = new_second_moment[active]
        self.target_std[active] = new_std[active]
        self.stats_initialized[active] = True

        if optimizer is not None and initialized.any():
            # Keep Adam's moments consistent with the rescaled output layer.
            for parameter, parameter_ratio in (
                (self.weight, ratio[:, None]),
                (self.bias, ratio),
            ):
                state = optimizer.state.get(parameter, {})
                for name, power in (
                    ("exp_avg", 1), ("exp_avg_sq", 2), ("max_exp_avg_sq", 2),
                ):
                    if name in state:
                        state[name].mul_(parameter_ratio.pow(power))
