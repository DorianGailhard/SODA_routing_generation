import torch as th
from torch_sparse import SparseTensor

# All utils functions related to routes

def get_routes_to_predict(
    adj: SparseTensor,
    node_type: th.Tensor,
    route_id: th.Tensor,
    num_new_nodes: int,
    new_type0: th.Tensor
):
    """
    Returns routes grouped by equivalence class with edge_index tensors
    
    Args:
        adj: SparseTensor of edges
        node_type: Tensor where 0=switch, 1=init, 2=target, 3=route node
        route_id: Tensor identifying route nodes to their corresponding route
        num_new_nodes: Number of new type3 nodes that are in the middle of the clusters (their indices are appended at the end of the indices)
        new_type0: Children of switch expansions [c1_t0a, c1_t0b, c2_t0a, c2_t0b, ...]
    
    Returns:
        Two tensors:
            - One for routes with two steps (not passing through inner route nodes). Size: [n_routes, 2, 2]
            - One for routes with three steps (passing through inner route nodes). Size: [n_routes, 3, 2]
    """
    row, col, _ = adj.coo()
    num_nodes = adj.size(0)
    new_type3_nodes = th.arange(num_nodes - num_new_nodes, num_nodes, device=new_type0.device)
    
    # Extract type 3 nodes that have connections type3 -> new type0, and that are not in the middle of the expanded cluster
    filter_before = th.isin(col, new_type0) & ~th.isin(row, new_type3_nodes)
    type3_before = row[filter_before]
    
    # Extract type 3 nodes that have connections new type0 -> type3, and that are not in the middle of the expanded cluster
    filter_after = th.isin(row, new_type0) & ~th.isin(col, new_type3_nodes)
    type3_after = col[filter_after]
    
    # Duplicate new type0 nodes to have one for each route
    new_type0_duplicated = col[filter_before]
    
    # Swap odd indices with even indices, this is useful to construct routes type3 -> first child -> second child -> type3
    new_type0_duplicated_swapped = new_type0_duplicated.view(-1, 2)[:, [1, 0]].flatten()
    
    # Duplicate twice new type3 nodes, one for the route with child1 -> child2, the other for child2 -> child1
    new_type3_nodes_duplicated =  th.repeat_interleave(new_type3_nodes, 2)
    
    # Align indices, using before indices as a basis
    route_id_before = route_id[type3_before]
    route_id_after = route_id[type3_after]
    route_id_middle = route_id[new_type3_nodes_duplicated]
    
    max_id = route_id_before.max().item() + 1 if route_id_before.size(0) > 0 else 0
    position_map = th.empty(max_id, dtype=th.long, device=route_id_before.device)
    
    position_map[route_id_after] = th.arange(route_id_after.size(0), device=route_id_after.device)
    type3_after = type3_after[position_map[route_id_before]]
    
    position_map[route_id_middle] = th.arange(route_id_middle.size(0), device=route_id_middle.device)
    new_type3_nodes_duplicated = new_type3_nodes_duplicated[position_map[route_id_before]]

    # Construct the routes, we have to separate routes of different lengths as tensors are of constant dimensions
    # type3 before -> type0 -> type3 after
    routes_two_steps = th.stack((
        th.stack([type3_before, new_type0_duplicated], dim=1),
        th.stack([new_type0_duplicated, type3_after], dim=1)), dim=1)
    
    # type3 before -> type0 -> type3 middle -> other type0 -> type3 after
    routes_three_steps = th.stack([
        th.stack([type3_before, new_type0_duplicated], dim=1),
        th.stack([new_type0_duplicated, new_type3_nodes_duplicated], dim=1),
        th.stack([new_type3_nodes_duplicated, new_type0_duplicated_swapped], dim=1),
        th.stack([new_type0_duplicated_swapped, type3_after], dim=1),
        ], dim=1)
    
    return routes_two_steps, routes_three_steps


def compute_route_score(
    routes: th.Tensor,
    n: int,
    edge_num_to_num_in_pred: th.Tensor,
    route_edge_pred: th.Tensor
):
    """
    Compute scores for route possibilities as the product of the score of their constituent edges.
    
    Args:
        routes: th.Tensor containing the indices for edges consituing the route.
        n: Number of nodes in the graph.
        edge_num_to_num_in_pred: Mapping between 2D indices [source, end] of edges and their index in the predicted tensor from the model.
        route_edge_pred: Predictions for all the edges.
    Returns:
        Score of each route.
    """
    if routes.numel() > 0:
        # Convert edge pairs to unique edge IDs
        edge_ids = routes[:, :, 0] * n + routes[:, :, 1]  # Shape: [num_steps, num_routes]
        # Map edge IDs to indices in the prediction tensor
        pred_indices = edge_num_to_num_in_pred[edge_ids]  # Shape: [num_steps, num_routes]
        # Extract predicted values
        preds = route_edge_pred[pred_indices]  # Shape: [num_steps, num_routes]
        # Compute mean probability over steps
        probs = th.mean(preds, dim=1)  # Shape: [num_routes]
    else:
        probs = th.empty(0, device=routes.device)

    return probs


def extract_route_choices(
    chosen_routes: th.Tensor,
    grouped_probs: th.Tensor,
    routes_two_steps: th.Tensor,
    routes_three_steps: th.Tensor,
    batch: th.Tensor,
    expanded_edge_index: th.Tensor,
    edge_id_to_edge_num: th.Tensor,
    edge_index_to_predict: th.Tensor,
    n: int
):
    """
    Extract edges to conserve in the graph during the filtering step, based on chosen_routes.
    
    Args:
        chosen_routes: th.Tensor containing the routes to keep.
        grouped_probs: Probabilities of all the routes.
        routes_two_steps: Routes with two steps.
        routes_three_steps: Routes with three steps.
        batch: Batch for the nodes.
        expanded_edge_index: Edge index for the expanded graph.
        edge_id_to_edge_num: Mapping between 2D indices [source, end] of edges and their index in the predicted tensor from the model.
        edge_index_to_predict: Edge index [source, end] for edges that needed to be predicted (i.e. those of routes involving expanded switches).
        n: Number of nodes in the graph.
    
    Returns:
        chosen_edge_index: [source, end] indices of edges to keep.
        route_selection_pred: Probabilities for the chosen routes.
        route_selection_batch: Batches for the chosen routes (useful when computing log probs for samples).
        edge_selection: 1D tensor, == 0 if edge is not kept, == 1 otherwise
    """
    # Two steps selection
    indices_two = (chosen_routes < 2).nonzero(as_tuple=True)[0]
    values_two = chosen_routes[indices_two]

    route_selection_pred = grouped_probs[indices_two, values_two]
    indices_two_adjusted = indices_two * 2 + values_two
    chosen_edge_index = routes_two_steps[indices_two_adjusted].reshape(-1, 2)
    route_selection_batch = batch[routes_two_steps[indices_two_adjusted, 0, 0]]

    # Three steps selection
    indices_three = (chosen_routes >= 2).nonzero(as_tuple=True)[0]
    values_three = chosen_routes[indices_three]

    if chosen_edge_index.size(0) > 0 and indices_three.numel() > 0:
        route_selection_pred = th.cat([route_selection_pred, grouped_probs[indices_three, values_three]])
        indices_three_adjusted = indices_three * 2 + values_three - 2
        chosen_edge_index = th.cat([chosen_edge_index, routes_three_steps[indices_three_adjusted].reshape(-1, 2)])
        route_selection_batch = th.cat([route_selection_batch, batch[routes_three_steps[indices_three_adjusted, 0, 0]]])
    elif indices_three.numel() > 0:
        # No two-step chosen edges, only three-step
        route_selection_pred = grouped_probs[indices_three, values_three]
        indices_three_adjusted = indices_three * 2 + values_three - 2            
        chosen_edge_index = routes_three_steps[indices_three_adjusted].reshape(-1, 2)
        route_selection_batch = batch[routes_three_steps[indices_three_adjusted, 0, 0]]

    # Construct edge selection vector
    edge_selection = th.ones(expanded_edge_index.size(1), device=expanded_edge_index.device)
    idx_predict = edge_id_to_edge_num[edge_index_to_predict[0] * n + edge_index_to_predict[1]]
    edge_selection[idx_predict] = 0 # Replace all edges to predict by 0
    
    chosen_edge_nums = chosen_edge_index[:, 0] * n + chosen_edge_index[:, 1]
    edge_selection[edge_id_to_edge_num[chosen_edge_nums]] = 1 # And then the chosen ones by 1

    return chosen_edge_index, route_selection_pred, route_selection_batch, edge_selection


def extract_route_selection_probs(
    chosen_routes_true,
    routes_two_steps,
    routes_three_steps,
    batch_indices,
    grouped_probs
):
    """
    Extract the probabilities and batch indices for the chosen routes.

    Args:
        chosen_routes_true (Tensor): Shape [num_groups], contains the index of the chosen possibility in the group (0, 1, 2 or 3rd possibility).
        routes_two_steps (Tensor): Shape [num_routes_two_steps, 2, 2].
        routes_three_steps (Tensor): Shape [num_routes_two_steps, 4, 2]..
        batch_indices (Tensor): Batch index for each node.
        grouped_probs (Tensor): Shape [num_groups, 4],
            normalized probabilities for all route options
            (2-step + 3-step).

    Returns:
        route_selection_probs (Tensor): Probabilities of chosen routes.
        route_selection_batch (Tensor): Batch indices for the chosen routes.
    """
    # --- Two-step chosen routes ---
    indices_two = (chosen_routes_true < 2).nonzero(as_tuple=True)[0]
    values_two = chosen_routes_true[indices_two]
    route_selection_probs = grouped_probs[indices_two, values_two]
    indices_two_adjusted = indices_two * 2 + values_two
    route_selection_batch = batch_indices[
        routes_two_steps[indices_two_adjusted, 0, 0]
    ]

    # --- Three-step chosen routes ---
    indices_three = (chosen_routes_true >= 2).nonzero(as_tuple=True)[0]
    values_three = chosen_routes_true[indices_three]
    indices_three_adjusted = indices_three * 2 + values_three - 2

    if chosen_routes_true.size(0) > 0 and indices_three.numel() > 0:
        # Append 3-step route probabilities & batches
        route_selection_probs = th.cat(
            [route_selection_probs, grouped_probs[indices_three, values_three]]
        )
        route_selection_batch = th.cat([
            route_selection_batch,
            batch_indices[routes_three_steps[indices_three_adjusted, 0, 0]]
        ])
    elif indices_three.numel() > 0:
        # Only 3-step routes are chosen
        route_selection_probs = grouped_probs[indices_three, values_three]
        route_selection_batch = batch_indices[
            routes_three_steps[0, indices_three_adjusted, 0]
        ]

    return route_selection_probs, route_selection_batch