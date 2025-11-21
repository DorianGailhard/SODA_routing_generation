import torch as th
from torch_sparse import SparseTensor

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


def remove_route_nodes(adj: SparseTensor, node_type: th.Tensor) -> SparseTensor:
    """Reconstruct the "physical" graph by removing the logical route nodes from it."""
    row, col, _ = adj.coo()
    device = row.device

    src_type = node_type[row]
    dst_type = node_type[col]

    is_type3 = node_type == 3

    N = node_type.size(0)

    # Step 1: Determine which type3 nodes have type0 in or out neighbors
    mask_in = dst_type == 3
    in_dst = col[mask_in]
    type0_to_type3 = src_type[mask_in] == 0

    has_type0_before = th.zeros(N, dtype=th.bool, device=device)
    has_type0_before.index_put_((in_dst[type0_to_type3],), th.ones(1, dtype=th.bool, device=device), accumulate=True)

    mask_out = src_type == 3
    out_src = row[mask_out]
    type3_to_type0 = dst_type[mask_out] == 0

    has_type0_after = th.zeros(N, dtype=th.bool, device=device)
    has_type0_after.index_put_((out_src[type3_to_type0],), th.ones(1, dtype=th.bool, device=device), accumulate=True)

    # Step 2: Build mask to keep only valid edges
    keep = th.zeros(row.size(0), dtype=th.bool, device=device)

    # Keep all type0 → type0
    keep |= (src_type == 0) & (dst_type == 0)

    # Keep type1 → type3 only if no type0 before
    keep |= (src_type == 1) & (dst_type == 3) & (~has_type0_before[col])

    # Keep type3 → type2 only if no type0 after
    keep |= (src_type == 3) & (dst_type == 2) & (~has_type0_after[row])

    # Step 3: Filter and rebuild adj
    row_filtered = row[keep]
    col_filtered = col[keep]

    adj_filtered = SparseTensor(row=row_filtered, col=col_filtered,
                                sparse_sizes=(N, N)).coalesce()

    # Step 4: Build masks for contraction
    not_type3 = ~is_type3

    A = adj_filtered[not_type3, is_type3]
    B = adj_filtered[is_type3, not_type3]

    # Contract: A @ B
    final = A @ B

    return final

def edge_index_to_num(edge_index, n):
    """Return a mapping from [source, end] to a 1D indexing for edges."""
    edge_id = edge_index[0] * n + edge_index[1]
    edge_id_to_edge_num = th.full((n * n,), -1, dtype=th.long, device=edge_index.device)
    edge_id_to_edge_num[edge_id] = th.arange(edge_id.size(0), device=edge_index.device)
    
    return edge_id_to_edge_num

def compute_entropy(tensor):
    return -(tensor * tensor.clamp(min=1e-8).log()).sum(dim=1)