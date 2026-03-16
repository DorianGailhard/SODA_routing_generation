import torch as th
from torch_scatter import scatter, scatter_max

from dataclasses import dataclass
from typing import Optional
from torch_sparse import SparseTensor

# Data classes for a compact state and action storage
@dataclass
class GraphState:
    batch: th.Tensor
    adj: SparseTensor
    node_type: th.Tensor
    route_id: th.Tensor
    switch_positions: th.Tensor

@dataclass
class ActionRecord:
    routes_two_steps: th.Tensor
    routes_three_steps: th.Tensor
    switch_expansion: th.Tensor
    chosen_routes: th.Tensor
    chosen_placement: Optional[th.Tensor]  # None if placement is not predicted
    reward: th.Tensor
    log_prob: th.Tensor
    value: th.Tensor
    state: th.Tensor
    

def batch_multinomial(probs, batch):
    """
    Samples one index per segment according to per-segment probability distributions.

    Args:
        probs (Tensor): 1D tensor of probabilities grouped by batch_ids.
        batch (Tensor): 1D tensor assigning each prob to a segment.

    Returns:
        chosen_idx (Tensor): Tensor of size [B] with chosen index per segment.
    """
    B = batch.max() + 1
    device = probs.device

    # 1. Compute cumulative probs within each segment
    size = scatter(th.ones_like(batch), batch)
    sample_end_index = size.cumsum(0) - 1
    
    cum_probs = th.cumsum(probs, dim=0)
    offset = th.zeros(B + 1, device=device)
    offset[1:] = cum_probs[sample_end_index]
    cum_probs = cum_probs - offset[:-1][batch]
    cum_probs[sample_end_index] = 1.  # Avoid not selecting any switch due to rounding errors

    # 2. Sample one threshold per segment
    rand = th.rand(B, device=device)
    rand_per_node = rand[batch]

    # 3. Find first node per segment where cum_prob >= threshold
    mask_hit = (cum_probs >= rand_per_node)
    idx_order = -th.arange(mask_hit.numel(), device=device).float()
    masked = idx_order * mask_hit
    masked[~mask_hit] = -th.inf
    chosen_idx, _ = scatter_max(masked, batch)  # returns the largest index for hits
    chosen_idx = -chosen_idx.long()  # back to positive indices, thus the largest negative becomes the smallest positive

    return chosen_idx