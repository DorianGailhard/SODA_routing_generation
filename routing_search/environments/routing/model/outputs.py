"""Unnormalized routing policy scores, separate from critic values."""

from dataclasses import dataclass

import torch as th


# ===========================================================================
# Outputs
# ===========================================================================

@dataclass
class PolicyScores:
    switch_logits: th.Tensor
    route_logits: th.Tensor
    placement_logits: th.Tensor
