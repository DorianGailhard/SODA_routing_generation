import torch as th
from torch_sparse import SparseTensor

from dataclasses import dataclass
from typing import Optional

# Dataclass for a compact output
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
    wirelength: float
    routelength: float
    
    # Placement
    routes_two_steps: th.Tensor
    routes_three_steps: th.Tensor
    probs_placement: th.Tensor
    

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