"""Obstacle-aware Manhattan distances, wirelength, and routelength."""

import torch as th


# ===========================================================================
# Wirelength and routelength
# ===========================================================================

def routing_costs(
    routing,
    edge_index,
    node_type,
    positions_switches,
    batch,
    member_ptr,
    route_ids,
    instance_id,
    *,
    batch_size=None,
):
    """Compute wirelength and per-route lengths for a single or mixed batch."""
    batch_size = int(batch.max().item()) + 1 if batch_size is None else batch_size
    
    # Collapse each type-3 node into a directed edge between physical nodes.
    edge_nodes = (node_type == 3).nonzero(as_tuple=True)[0]
    sources = th.full_like(node_type, -1)
    targets = th.full_like(node_type, -1)
    rows, columns = edge_index
    incoming = node_type[columns] == 3
    outgoing = node_type[rows] == 3
    sources[columns[incoming]] = rows[incoming]
    targets[rows[outgoing]] = columns[outgoing]
    sources, targets = sources[edge_nodes], targets[edge_nodes]
    complete = (sources >= 0) & (targets >= 0)
    selected = complete & ((node_type[sources] == 0) | (node_type[sources] == 1)) & (
        (node_type[targets] == 0) | (node_type[targets] == 2)
    )
    selected_edges = selected.nonzero(as_tuple=True)[0]
    sources, targets = sources[selected], targets[selected]
    edge_graphs = batch[sources]
    switch_nodes = (node_type == 0).nonzero(as_tuple=True)[0]
    init_nodes = (node_type == 1).nonzero(as_tuple=True)[0]
    target_nodes = (node_type == 2).nonzero(as_tuple=True)[0]
    node_to_switch = _node_ordinals(node_type, switch_nodes)
    node_to_init = _node_ordinals(node_type, init_nodes, batch, batch_size)
    node_to_target = _node_ordinals(node_type, target_nodes, batch, batch_size)

    switch_instances = instance_id[batch[switch_nodes]]
    switch_width = routing.grid_shapes[switch_instances, 1]
    n_routes = routing.max_n_routes

    # Flat 1D indexing of positions.
    flat_switches = (
        positions_switches[:, 0].long() * switch_width
        + positions_switches[:, 1].long()
    )
    starts = th.empty(sources.numel(), dtype=th.long, device=batch.device)
    ends = th.empty_like(starts)
    source_switch = node_type[sources] == 0
    source_init = node_type[sources] == 1
    target_switch = node_type[targets] == 0
    target_target = node_type[targets] == 2
    starts[source_switch] = flat_switches[
        node_to_switch[sources[source_switch]]
    ]
    ends[target_switch] = flat_switches[
        node_to_switch[targets[target_switch]]
    ]
    init_ordinals = node_to_init[sources[source_init]]
    target_ordinals = node_to_target[targets[target_target]]

    source_instances = instance_id[batch[sources[source_init]]]
    target_instances = instance_id[batch[targets[target_target]]]
    starts[source_init] = routing.flat_init_positions[source_instances, init_ordinals]
    ends[target_target] = routing.flat_target_positions[
        target_instances, target_ordinals
    ]
    segment_instances = instance_id[edge_graphs]
    distance_indices = (
        routing.distance_offsets[segment_instances]
        + starts * routing.candidate_counts[segment_instances] + ends
    )
    distances = routing.objective_distances[distance_indices]

    total_wirelength = distances.new_zeros(batch_size)
    per_route_cost = distances.new_zeros((batch_size, n_routes))

    # Count each undirected physical edge once, even when routes use both directions.
    physical_endpoints = th.stack(
        (th.minimum(sources, targets), th.maximum(sources, targets)),
        dim=1,
    )
    physical_endpoints, physical_inverse = th.unique(
        physical_endpoints,
        dim=0,
        return_inverse=True,
    )
    n_physical = physical_endpoints.size(0)
    first_edges = th.full(
        (n_physical,), sources.numel(), dtype=th.long, device=batch.device
    )
    first_edges.scatter_reduce_(
        0, physical_inverse, th.arange(sources.numel(), device=batch.device), reduce="amin"
    )
    total_wirelength.index_add_(0, edge_graphs[first_edges], distances[first_edges])

    # Expand edge membership so every route receives the lengths of its edges.
    edge_indices = th.full_like(edge_nodes, -1)
    edge_indices[selected_edges] = th.arange(sources.numel(), device=batch.device)
    route_edges = th.repeat_interleave(
        edge_indices, member_ptr.diff(), output_size=route_ids.numel()
    )
    valid = (route_ids >= 0) & (route_edges >= 0)
    route_edges = route_edges[valid]
    flat_route_indices = edge_graphs[route_edges] * n_routes + route_ids[valid]
    per_route_cost.view(-1).scatter_add_(
        0,
        flat_route_indices,
        distances[route_edges],
    )
    return total_wirelength, per_route_cost


def _node_ordinals(node_type, nodes, batch=None, batch_size=None):
    """Map absolute node IDs to type-local ordinals, optionally per graph."""
    mapping = th.full_like(node_type, -1)
    ordinals = th.arange(nodes.numel(), device=node_type.device)
    if batch is not None:
        counts = th.bincount(batch[nodes], minlength=batch_size)
        starts = th.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
        ordinals = ordinals - th.repeat_interleave(
            starts, counts, output_size=nodes.numel()
        )
    mapping[nodes] = ordinals
    return mapping


# ===========================================================================
# Obstacle-aware candidate distances
# ===========================================================================

class ManhattanDistanceCalculator:
    """Precompute obstacle-aware shortest distances between Hanan-grid positions."""

    def __init__(
        self,
        blockages_positions,
        blockages_dimensions,
        placement_positions,
        tol=1e-6,
    ):
        self.tol = tol
        self.blockage_min = blockages_positions.to(placement_positions.device)
        self.blockage_max = self.blockage_min + blockages_dimensions.to(
            placement_positions.device
        )
        self.Nx, self.Ny = placement_positions.shape[:2]
        positions = placement_positions.reshape(-1, 2)
        indices = th.arange(positions.size(0), device=positions.device)

        # Connect consecutive positions along each grid axis.
        along_y = indices[indices % self.Ny != self.Ny - 1]
        along_x = indices[indices < (self.Nx - 1) * self.Ny]
        sources = th.cat([along_y, along_x])
        targets = th.cat([along_y + 1, along_x + self.Ny])
        keep = ~self._segments_blocked(positions[sources], positions[targets])
        sources, targets = sources[keep], targets[keep]
        lengths = (positions[sources] - positions[targets]).abs().sum(dim=1)

        distances = th.full(
            (positions.size(0), positions.size(0)), th.inf,
            dtype=th.float32, device=positions.device,
        )
        distances.fill_diagonal_(0)
        distances[sources, targets] = lengths
        distances[targets, sources] = lengths
        # Floyd-Warshall computes shortest paths between all candidate positions.
        for node in range(positions.size(0)):
            distances = th.minimum(
                distances, distances[:, node:node + 1] + distances[node:node + 1, :]
            )
        self.precomputed_matrix = distances


    def _segments_blocked(self, starts, ends):
        """Reject obstacle interiors and borders shared by two blockages."""
        lower = th.minimum(starts, ends)[:, None, :]
        upper = th.maximum(starts, ends)[:, None, :]
        overlaps = (self.blockage_max > lower) & (self.blockage_min < upper)
        inside = (self.blockage_min < starts[:, None, :]) & (
            starts[:, None, :] < self.blockage_max
        )
        on_border = (
            (self.blockage_min - starts[:, None, :]).abs() <= self.tol
        ) | ((self.blockage_max - starts[:, None, :]).abs() <= self.tol)

        vertical = (starts[:, 0] - ends[:, 0]).abs() < self.tol
        horizontal = (starts[:, 1] - ends[:, 1]).abs() < self.tol
        vertical_blocked = (inside[:, :, 0] & overlaps[:, :, 1]).any(dim=1)
        horizontal_blocked = (inside[:, :, 1] & overlaps[:, :, 0]).any(dim=1)
        vertical_seam = (on_border[:, :, 0] & overlaps[:, :, 1]).sum(dim=1) > 1
        horizontal_seam = (on_border[:, :, 1] & overlaps[:, :, 0]).sum(dim=1) > 1
        return (
            (~vertical & ~horizontal)
            | (vertical & (vertical_blocked | vertical_seam))
            | (horizontal & (horizontal_blocked | horizontal_seam))
        )
