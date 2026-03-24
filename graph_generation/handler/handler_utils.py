import torch as th
from torch_sparse import SparseTensor
from torch_scatter import scatter, scatter_max
import torch.nn.functional as F

from dataclasses import dataclass
from typing import Optional

import functools


# Dataclass for a compact storage
@dataclass
class ExpandOutput:
    # Graph state
    adj: SparseTensor
    batch: th.Tensor
    node_type: th.Tensor
    route_id: th.Tensor
    switch_positions: th.Tensor
    new_route_id: th.Tensor
    new_type0: th.Tensor
    wirelength: th.Tensor
    routelength_per_route: th.Tensor
    
    # Actions (with and without isolated nodes, needed for replay buffer)
    switch_expansion: th.Tensor
    switch_expansion_with_isolated_nodes: th.Tensor
    chosen_routes: th.Tensor
    chosen_placement: Optional[th.Tensor]        # None if not predict_placement
    chosen_placement_with_isolated_nodes: Optional[th.Tensor]  # None if not predict_placement
    state_with_isolated_nodes: th.Tensor
    
    # Stats
    reward: th.Tensor
    log_prob: th.Tensor
    value: Optional[th.Tensor]  # None if critic_model is None
    
    # Placement
    routes_two_steps: th.Tensor
    routes_three_steps: th.Tensor
    probs_placement: th.Tensor
    
@dataclass
class GraphState:
    batch: th.Tensor
    adj: SparseTensor
    node_type: th.Tensor
    route_id: th.Tensor
    switch_positions: th.Tensor
    wirelength: th.Tensor
    routelength_per_route: th.Tensor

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
    
@dataclass
class Batch:
    batch:                  th.Tensor
    adj:                    SparseTensor
    node_type:              th.Tensor
    routes_two_steps:       th.Tensor
    routes_three_steps:     th.Tensor
    route_id:               th.Tensor
    switch_positions:       th.Tensor
    switch_expansion_true:  th.Tensor
    chosen_routes_true:     th.Tensor
    chosen_placement_true:  th.Tensor
    state:                  th.Tensor
    wirelength:             th.Tensor
    routelength_per_route:  th.Tensor
    last_step_flag:         th.Tensor
    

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


@functools.lru_cache(maxsize=32)
def gaussian_kernel2d(kernel_size: int, sigma: float, device=None, dtype=None):
    coords = th.arange(kernel_size, device=device, dtype=dtype) - kernel_size // 2
    x = coords.view(1, -1)
    y = coords.view(-1, 1)

    kernel = th.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()

    return kernel

def gaussian_blur2d(
    x: th.Tensor,
    kernel_size: int = 5,
    sigma: float = 1.0,
    padding: str = "reflect",
):
    """
    Apply Gaussian blur to a batch of 2D tensors.

    Args:
        x: Tensor of shape (B, H, W)
        kernel_size: odd integer
        sigma: Gaussian std
        padding: 'reflect', 'replicate', or 'constant'

    Returns:
        Tensor of shape (B, H, W)
    """
    assert x.dim() == 3, "Input must be (B, H, W)"
    assert kernel_size % 2 == 1, "kernel_size must be odd"
    
    if sigma == 0:
        return x

    B, H, W = x.shape

    kernel = gaussian_kernel2d(
        kernel_size,
        sigma,
        device=x.device,
        dtype=x.dtype,
    )

    # reshape for conv2d
    x = x.unsqueeze(1)  # (B, 1, H, W)
    kernel = kernel.unsqueeze(0).unsqueeze(0)  # (1, 1, k, k)

    pad = kernel_size // 2

    if padding == "reflect":
        x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        x = F.conv2d(x, kernel)
    else:
        x = F.conv2d(x, kernel, padding=pad)

    return x.squeeze(1)  # (B, H, W)
    

def block_diag_sparse(tensor_list):
    """Create a block diagonal SparseTensor from a collection of SparseTensors."""
    row_offset = 0
    col_offset = 0
    new_row = []
    new_col = []
    new_val = []

    for tensor in tensor_list:
        r, c = tensor.sizes()
        row, col, val = tensor.coo()
        new_row.append(row + row_offset)
        new_col.append(col + col_offset)
        new_val.append(val)
        row_offset += r
        col_offset += c

    row = th.cat(new_row, dim=0)
    col = th.cat(new_col, dim=0)
    val = th.cat(new_val, dim=0)

    total_rows = row_offset
    total_cols = col_offset

    return SparseTensor(row=row, col=col, value=val, sparse_sizes=(total_rows, total_cols))


def unbatch_adj(adj, batch, node_type, route_id, batch_size) -> tuple:
    """Subdivide the block diagonal adjacency matrix into one adjacecy matrix for each sample."""
    return ( [ adj[ batch == i, :][:, batch == i ] for i in range(batch_size) ],
             [ node_type[batch == i] for i in range(batch_size) ],
             [ route_id[batch == i] for i in range(batch_size) ] )


def compute_entropy(tensor):
    return -(tensor * tensor.clamp(min=1e-8).log()).sum(dim=1)