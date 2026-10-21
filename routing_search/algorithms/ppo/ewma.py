"""Per-instance exponentially weighted PPO advantage statistics."""

import torch as th


# ===========================================================================
# Advantage normalization
# ===========================================================================

class AdvantageEWMA:
    """Per-instance EWMA moments used for PPO advantage normalization."""

    def __init__(self, decay, min_std=1e-8):
        self.decay = float(decay)
        self.min_std = float(min_std)
        self.total_weight = None
        self.sum = None
        self.second_moment = None


    def state_dict(self):
        if self.total_weight is None:
            return {}
        return {
            "total_weight": self.total_weight,
            "sum": self.sum,
            "second_moment": self.second_moment,
        }


    def load_state_dict(self, state):
        if not state:
            return
        self.total_weight = state["total_weight"].detach().cpu().double()
        self.sum = state["sum"].detach().cpu().double()
        self.second_moment = state["second_moment"].detach().cpu().double()


    def update(self, moments):
        """Incorporate [count, sum, squared-sum] moments for each instance."""
        moments = moments.detach().cpu().double()
        if self.total_weight is None:
            self.total_weight = th.zeros_like(moments[:, 0])
            self.sum = th.zeros_like(moments[:, 1])
            self.second_moment = th.zeros_like(moments[:, 2])

        self.total_weight.mul_(self.decay).add_(moments[:, 0])
        self.sum.mul_(self.decay).add_(moments[:, 1])
        self.second_moment.mul_(self.decay).add_(moments[:, 2])


    def normalize(self, advantages, instance_ids):
        instance_ids = instance_ids.to(device=advantages.device, dtype=th.long)
        weight = self.total_weight.to(device=advantages.device, dtype=advantages.dtype)
        denominator = self.total_weight.clamp_min(1.0)
        mean = (self.sum / denominator).to(
            device=advantages.device,
            dtype=advantages.dtype,
        )
        second_moment = (self.second_moment / denominator).to(
            device=advantages.device,
            dtype=advantages.dtype,
        )
        std = (
            (second_moment - mean.square())
            .clamp_min(0.0)
            .sqrt()
            .clamp_min(self.min_std)
        )
        valid = weight[instance_ids] > 0
        normalized = advantages.clone()
        normalized[valid] = (advantages[valid] - mean[instance_ids[valid]]) / std[
            instance_ids[valid]
        ]
        return normalized


# ===========================================================================
# Per-instance moments
# ===========================================================================

def advantage_moments(advantages, instance_ids, n_tasks):
    """Return count, sum, and squared-sum statistics for every instance."""
    instance_ids = instance_ids.to(device=advantages.device, dtype=th.long)
    values = advantages.detach().double()
    moments = values.new_zeros((int(n_tasks), 3))
    if values.numel() == 0:
        return moments
    moments[:, 0] = th.bincount(instance_ids, minlength=n_tasks).to(values)
    moments[:, 1].scatter_add_(0, instance_ids, values)
    moments[:, 2].scatter_add_(0, instance_ids, values.square())
    return moments
