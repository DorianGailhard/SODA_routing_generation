import torch as th
from torch_sparse import SparseTensor

def expand_routing(
    node_type_reduced: th.Tensor,
    switch_expansion: th.Tensor,
    batch_reduced: th.Tensor,
    route_id_reduced: th.Tensor,
    switch_positions_reduced: th.Tensor,
    adj_reduced: SparseTensor
):
    """
    Do one step of expansion for the routing and compute all the auxiliary tensors.
    """
    # Expand the chosen node
    all_expansion = th.ones_like(node_type_reduced, dtype=switch_expansion.dtype)
    all_expansion[node_type_reduced == 0] = switch_expansion

    switch_map = th.repeat_interleave(
        th.arange(0, (node_type_reduced == 0).sum(), device=node_type_reduced.device), switch_expansion
    )  # Duplicate switch indices

    all_node_map = th.repeat_interleave(
        th.arange(0, node_type_reduced.size(0), device=node_type_reduced.device), all_expansion
    )  # Duplicate node indices

    batch = batch_reduced[all_node_map]
    node_type = node_type_reduced[all_node_map]
    route_id = route_id_reduced[all_node_map]

    new_type0 = th.where(all_expansion[all_node_map] == 2)[0]

    expansion_matrix = SparseTensor(
        row=th.arange(all_node_map.size(0), device=all_node_map.device),
        col=all_node_map,
        value=th.ones(all_node_map.size(0), device=all_node_map.device),
    )

    adj_expanded, new_batch, new_route_id = get_expanded_adj(
        adj_reduced, expansion_matrix, node_type, route_id, batch
    )

    # Add indices for the new route nodes inside the clusters
    node_type = th.cat(
        [node_type, 3 * th.ones(new_route_id.size(0), device=new_route_id.device)]
    )
    batch = th.cat([batch, new_batch])
    route_id = th.cat([route_id, new_route_id])

    switch_positions = switch_positions_reduced[switch_map]

    return node_type, batch, route_id, new_route_id, adj_expanded, switch_positions, new_type0


def get_expanded_adj(
    adj_reduced: SparseTensor,
    expansion_matrix: th.Tensor,
    node_type: th.Tensor,
    route_id: th.Tensor,
    batch: th.Tensor
):
    """
    Returns the expanded adjacency matrix: first switches are duplicated (expanded), then additional route nodes are created between the two children of a duplication.

    All edge weights are set to 1.
    """   
    # For graph with route nodes
    # Step 1: Compute the expanded adjacency matrix
    adj_expanded = (
        expansion_matrix @ adj_reduced @ expansion_matrix.t()
    )
    
    # Step 2: Identify children of expanded clusters
    row, col, _ = expansion_matrix.coo()
    
    expanded_clusters = th.where(expansion_matrix.sum(dim=0) > 1)[0]
    children_nodes = row[th.isin(col, expanded_clusters)]
    
    new_batch = th.empty(0, device=children_nodes.device, dtype=th.int64)
    new_route_id = th.empty(0, device=children_nodes.device, dtype=th.int64)
    
    if len(children_nodes) > 0:
        # Step 3: Find all forward-connected nodes for expanded clusters (ie child of the cluster -> other node)
        forward_edges = adj_expanded[children_nodes] # Shape: [num_expanded_nodes, num_nodes], = 1 if there is a forward edge else 0

        # Step 4: Identify nodes to duplicate (only those connected via forward edges, i.e. child_node -> node we have to duplicate, not the reverse)
        nodes_to_duplicate = (forward_edges.sum(dim=0) > 0)  # Shape: [num_nodes]
        num_new_nodes = nodes_to_duplicate.sum().item()
        
        if num_new_nodes > 0:
            # Step 5: Create additional indices for these new nodes
            new_node_indices = th.arange(
                adj_expanded.size(0), adj_expanded.size(0) + num_new_nodes, device=adj_expanded.device()
            )
            
            # Step 6: Create the expanded adjacency matrix
            # A: Original expanded adjacency matrix
            A_row, A_col, _ = adj_expanded.coo()
            
            # Step 7: Create connections for new nodes
            # For B
            row, col, _ = adj_expanded[:, nodes_to_duplicate].coo()
            mask = (node_type[row] != 0) 
            mask = (node_type[row] == 0)
            children_id = row[mask] # Filter to keep only connections to children of expanded clusters
                                    # (necessarily before the route node as we selected forward edges)
            route_node_id = new_node_indices[col[mask]]
            
            # Concatenate results to B_row and B_col
            B_row = children_id
            B_col = route_node_id
            
            # For C
            row, col, _ = adj_expanded[nodes_to_duplicate, :].coo()
            mask = (node_type[col] != 0)
            C_row = route_node_id
            C_col = children_id
            
            
            # Combine A, B, and C into the expanded adjacency matrix
            # The expanded matrix has the structure:
            # [A, B]
            # [C, 0]
            row = th.cat([A_row, B_row, C_row])
            col = th.cat([A_col, B_col, C_col])
            
            adj_expanded = SparseTensor(
                row=row,
                col=col,
                value=th.ones_like(row),
                sparse_sizes=(adj_expanded.size(0) + num_new_nodes, adj_expanded.size(0) + num_new_nodes),
            )
            
            new_batch = batch[nodes_to_duplicate]
            new_route_id = route_id[nodes_to_duplicate]
            
    return adj_expanded, new_batch, new_route_id


def remove_isolated_nodes(
    adj_matrix: SparseTensor,
    node_type: th.Tensor
):
    """
    Remove switches that are not connected to another switch, init or target, and remove route nodes for unused route possibilities.
    """
    # Step 1: Get the row and column indices from the COO representation
    row, col, _ = adj_matrix.coo()
    
    # Step 2: Identify type 0 and 3 nodes
    mask_0_or_3 = (node_type == 0) | (node_type == 3)
    type_1_or_2_nodes = th.nonzero((node_type == 1) | (node_type == 2), as_tuple=True)[0]

    # Step 3: Filter edges where both nodes are type 0 or 3
    mask_edge_in_0_or_3 = mask_0_or_3[row] & mask_0_or_3[col]
    sub_row = row[mask_edge_in_0_or_3]
    sub_col = col[mask_edge_in_0_or_3]

    # Step 4: Find connected nodes in the subgraph
    sub_connected = th.unique(th.cat([sub_row, sub_col]), sorted=True)

    # Step 5: Final set of nodes = connected 0/3 nodes + all type 1/2 nodes
    final_nodes = th.unique(th.cat([sub_connected, type_1_or_2_nodes]), sorted=True)

    # Step 6: Create a mapping from old indices to new ones
    node_mapping = th.full((adj_matrix.size(0),), -1, dtype=th.long, device=final_nodes.device)
    node_mapping[final_nodes] = th.arange(final_nodes.size(0), device=final_nodes.device)

    # Step 7: Filter original edges where both endpoints are in final_nodes
    mask_keep_edges = (node_mapping[row] >= 0) & (node_mapping[col] >= 0)
    new_row = node_mapping[row[mask_keep_edges]]
    new_col = node_mapping[col[mask_keep_edges]]

    # Step 8: Create new sparse adjacency matrix
    new_adj = SparseTensor(
        row=new_row,
        col=new_col,
        value=th.ones(new_row.size(0), device=new_row.device),
        sparse_sizes=(final_nodes.size(0), final_nodes.size(0)),
    )

    return new_adj, final_nodes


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