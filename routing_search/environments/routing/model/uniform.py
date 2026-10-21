"""Parameter-free routing model with uniform scores for every legal action."""

import torch as th
from torch.nn import Module

from .outputs import PolicyScores


# ===========================================================================
# Uniform routing policy
# ===========================================================================

class UniformRoutingModel(Module):
    """Give legal actions equal scores and return an unused zero critic."""

    def forward(
        self, mode, node_type, batch, batch_routes, candidate_positions,
        active_switch, **_,
    ):
        switch_batch = batch[node_type == 0]
        placement_mask = active_switch.squeeze(1).bool() & (mode[switch_batch] == 1)
        placement_batch = switch_batch[placement_mask]
        grid_size = candidate_positions.size(1)
        zero = th.zeros((), device=mode.device)
        return (
            PolicyScores(
                switch_logits=zero.expand(switch_batch.numel()),
                route_logits=zero.expand(batch_routes.numel(), 4),
                placement_logits=zero.expand(placement_batch.numel(), grid_size, grid_size),
            ),
            zero.expand(mode.numel(), 1),
        )
