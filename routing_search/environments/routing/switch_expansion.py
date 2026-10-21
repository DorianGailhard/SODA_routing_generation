"""Legal switch selections and graph expansion."""

import torch as th

from .state import bundle_endpoints


# ===========================================================================
# Switch selection
# ===========================================================================

def expansion_actions(state, switch_batch):
    """Return graph-local switch actions for nonterminal expansion states."""
    graphs = ((state.mode == 0) & ~state.is_terminal).nonzero(as_tuple=True)[0]
    mask = (state.mode[switch_batch] == 0) & ~state.is_terminal[switch_batch]
    counts = state.switch_ptr[graphs + 1] - state.switch_ptr[graphs]
    local_actions = (
        th.arange(switch_batch.numel(), device=switch_batch.device)
        - state.switch_ptr[switch_batch]
    )
    return graphs, counts, local_actions[mask], mask


# ===========================================================================
# Switch expansion
# ===========================================================================

def expand_switches(state, actions, route_width):
    """Split selected switches and append their children to each graph's queue."""
    batch_size = state.mode.numel()
    device = state.node_type.device
    node_type = state.node_type
    graph_ids = state.graph_ids
    bundle_route_ids = state.bundle_route_ids

    # =======================================================================
    # Switch selection and node duplication
    # =======================================================================

    switch_nodes = (state.node_type == 0).nonzero(as_tuple=True)[0]
    graphs = ((state.mode == 0) & ~state.is_terminal).nonzero(as_tuple=True)[0]
    # Route refinement may have removed switches before expansion in this batch.
    switch_counts = th.bincount(graph_ids[switch_nodes], minlength=batch_size)
    switch_starts = switch_counts.cumsum(0) - switch_counts
    selected_rows = switch_starts[graphs] + actions
    selected_switch_nodes = switch_nodes[selected_rows]
    repeats = th.ones(state.switch_positions.size(0), dtype=th.long, device=device)
    repeats[selected_rows] = 2
    n_nodes = node_type.numel()
    selected_node = th.zeros(n_nodes, dtype=th.bool, device=device)
    selected_node[selected_switch_nodes] = True

    node_expansion = 1 + selected_node.long()
    old_to_raw = node_expansion.cumsum(0) - node_expansion
    raw_to_old = th.repeat_interleave(th.arange(n_nodes, device=device), node_expansion)
    raw_batch = graph_ids[raw_to_old]
    raw_type = node_type[raw_to_old]

    bundle_nodes, source, target = bundle_endpoints(state.edge_index, node_type)
    n_bundles = bundle_nodes.numel()
    bundle_graph = graph_ids[bundle_nodes]
    incoming = selected_node[target]
    outgoing = selected_node[source]
    incoming_bundles = incoming.nonzero(as_tuple=True)[0]
    outgoing_bundles = outgoing.nonzero(as_tuple=True)[0]
    n_incoming = incoming_bundles.numel()
    n_outgoing = outgoing_bundles.numel()
    n_split = selected_switch_nodes.numel()

    raw_base_count = raw_to_old.numel()
    extra_count = n_incoming + n_outgoing + 2 * n_split
    extra_raw = raw_base_count + th.arange(extra_count, device=device)
    extra_in_raw = extra_raw[:n_incoming]
    extra_out_raw = extra_raw[n_incoming : n_incoming + n_outgoing]
    middle_01_raw = extra_raw[
        n_incoming + n_outgoing : n_incoming + n_outgoing + n_split
    ]
    middle_10_raw = extra_raw[n_incoming + n_outgoing + n_split :]

    extra_batch = th.cat(
        [
            bundle_graph[incoming_bundles],
            bundle_graph[outgoing_bundles],
            graph_ids[selected_switch_nodes],
            graph_ids[selected_switch_nodes],
        ]
    )
    raw_batch = th.cat([raw_batch, extra_batch])
    raw_type = th.cat(
        [raw_type, th.full((extra_count,), 3, dtype=th.long, device=device)]
    )

    # Stable graph sort preserves static init/target and bundle order locally.
    node_order = th.argsort(raw_batch, stable=True)
    raw_to_final = _inverse_permutation(node_order)
    new_batch = raw_batch[node_order]
    new_node_type = raw_type[node_order]
    old_to_final = raw_to_final[old_to_raw]
    child0 = old_to_final[selected_switch_nodes]
    child1 = raw_to_final[old_to_raw[selected_switch_nodes] + 1]

    # =======================================================================
    # Candidate edges and route memberships
    # =======================================================================

    base_bundle_raw = old_to_raw[bundle_nodes]
    all_bundle_raw = th.cat(
        [base_bundle_raw, extra_in_raw, extra_out_raw, middle_01_raw, middle_10_raw]
    )
    all_bundle_final = raw_to_final[all_bundle_raw]

    base_source_raw = old_to_raw[source]
    base_target_raw = old_to_raw[target]
    extra_source_raw = th.cat(
        [
            old_to_raw[source[incoming_bundles]],
            old_to_raw[source[outgoing_bundles]] + 1,
            old_to_raw[selected_switch_nodes],
            old_to_raw[selected_switch_nodes] + 1,
        ]
    )
    extra_target_raw = th.cat(
        [
            old_to_raw[target[incoming_bundles]] + 1,
            old_to_raw[target[outgoing_bundles]],
            old_to_raw[selected_switch_nodes] + 1,
            old_to_raw[selected_switch_nodes],
        ]
    )
    all_source = raw_to_final[th.cat([base_source_raw, extra_source_raw])]
    all_target = raw_to_final[th.cat([base_target_raw, extra_target_raw])]

    bundle_order = th.argsort(all_bundle_final)
    pre_to_bundle = _inverse_permutation(bundle_order)
    ordered_bundle_nodes = all_bundle_final[bundle_order]
    ordered_source = all_source[bundle_order]
    ordered_target = all_target[bundle_order]
    new_edge_index = th.stack(
        [
            th.stack([ordered_source, ordered_bundle_nodes], dim=1).reshape(-1),
            th.stack([ordered_bundle_nodes, ordered_target], dim=1).reshape(-1),
        ],
        dim=0,
    )

    # Preserve membership slot identities while adding the candidate edges.
    member_counts = state.member_ptr.diff()
    old_member_bundle = th.repeat_interleave(
        th.arange(n_bundles, device=device), member_counts
    )
    valid_member = bundle_route_ids >= 0
    incoming_member = valid_member & incoming[old_member_bundle]
    outgoing_member = valid_member & outgoing[old_member_bundle]
    incoming_pos = incoming_member.nonzero(as_tuple=True)[0]
    outgoing_pos = outgoing_member.nonzero(as_tuple=True)[0]

    incoming_extra_index = th.full((n_bundles,), -1, dtype=th.long, device=device)
    incoming_extra_index[incoming_bundles] = th.arange(n_incoming, device=device)
    outgoing_extra_index = th.full_like(incoming_extra_index, -1)
    outgoing_extra_index[outgoing_bundles] = th.arange(n_outgoing, device=device)

    extra_in_records = bundle_route_ids.numel() + th.arange(
        incoming_pos.numel(), device=device
    )
    extra_out_records = (
        bundle_route_ids.numel()
        + incoming_pos.numel()
        + th.arange(outgoing_pos.numel(), device=device)
    )

    pending_graph = bundle_graph[old_member_bundle[incoming_pos]]
    pending_routes = bundle_route_ids[incoming_pos]
    split_by_graph = th.full((batch_size,), -1, dtype=th.long, device=device)
    split_by_graph[graph_ids[selected_switch_nodes]] = th.arange(n_split, device=device)
    pending_split = split_by_graph[pending_graph]

    middle_01_records = (
        bundle_route_ids.numel()
        + incoming_pos.numel()
        + outgoing_pos.numel()
        + th.arange(incoming_pos.numel(), device=device)
    )
    middle_10_records = middle_01_records + incoming_pos.numel()

    record_bundle = th.cat(
        [
            old_member_bundle,
            n_bundles + incoming_extra_index[old_member_bundle[incoming_pos]],
            n_bundles
            + n_incoming
            + outgoing_extra_index[old_member_bundle[outgoing_pos]],
            n_bundles + n_incoming + n_outgoing + pending_split,
            n_bundles + n_incoming + n_outgoing + n_split + pending_split,
        ]
    )
    record_ids = th.cat(
        [
            bundle_route_ids,
            bundle_route_ids[incoming_pos],
            bundle_route_ids[outgoing_pos],
            pending_routes,
            pending_routes,
        ]
    )
    record_bundle = pre_to_bundle[record_bundle]
    member_order = th.argsort(record_bundle, stable=True)
    record_to_member = _inverse_permutation(member_order)
    new_bundle_route_ids = record_ids[member_order]
    ordered_member_counts = th.bincount(
        record_bundle, minlength=ordered_bundle_nodes.numel()
    )
    new_member_ptr = th.cat(
        [ordered_member_counts.new_zeros(1), ordered_member_counts.cumsum(0)]
    )

    # =======================================================================
    # Pending route decisions
    # =======================================================================

    # Match each route's outgoing segment by its graph-local route ID.
    route_key = pending_graph * route_width + pending_routes
    outgoing_graph = bundle_graph[old_member_bundle[outgoing_pos]]
    outgoing_key = outgoing_graph * route_width + bundle_route_ids[outgoing_pos]
    outgoing_by_key = th.full(
        (batch_size * route_width,), -1, dtype=th.long, device=device
    )
    outgoing_by_key[outgoing_key] = th.arange(outgoing_pos.numel(), device=device)
    matched_outgoing = outgoing_by_key[route_key]
    matched_outgoing_pos = outgoing_pos[matched_outgoing]

    base_bundle_final = raw_to_final[base_bundle_raw]
    extra_in_final = raw_to_final[extra_in_raw]
    extra_out_final = raw_to_final[extra_out_raw]
    middle_01_final = raw_to_final[middle_01_raw]
    middle_10_final = raw_to_final[middle_10_raw]
    in_bundle = old_member_bundle[incoming_pos]
    out_bundle = old_member_bundle[matched_outgoing_pos]
    new_candidate_nodes = th.stack(
        [
            base_bundle_final[in_bundle],
            extra_in_final[incoming_extra_index[in_bundle]],
            base_bundle_final[out_bundle],
            extra_out_final[outgoing_extra_index[out_bundle]],
            middle_01_final[pending_split],
            middle_10_final[pending_split],
        ],
        dim=1,
    )
    new_candidate_records = th.stack(
        [
            incoming_pos,
            extra_in_records,
            matched_outgoing_pos,
            extra_out_records[matched_outgoing],
            middle_01_records,
            middle_10_records,
        ],
        dim=1,
    )
    new_candidate_members = record_to_member[new_candidate_records]

    old_candidate_nodes = old_to_final[state.route_candidate_nodes]
    old_candidate_members = record_to_member[state.route_candidate_member_pos]
    all_pending_routes = th.cat([state.pending_route_ids, pending_routes])
    all_candidate_nodes = th.cat([old_candidate_nodes, new_candidate_nodes])
    all_candidate_members = th.cat([old_candidate_members, new_candidate_members])
    old_pending_graph = graph_ids[state.route_candidate_nodes[:, 0]]
    pending_order = th.argsort(th.cat([old_pending_graph, pending_graph]), stable=True)

    # =======================================================================
    # Child placement queues and state update
    # =======================================================================

    old_children = old_to_final[state.children_switches]
    new_children = th.stack([child0, child1], dim=1).reshape(-1)
    old_graph = new_batch[old_children]
    new_graph = new_batch[new_children]
    old_counts = th.bincount(old_graph, minlength=batch_size)
    new_counts = th.bincount(new_graph, minlength=batch_size)
    total_counts = old_counts + new_counts
    total_start = th.cat([total_counts.new_zeros(1), total_counts.cumsum(0)[:-1]])
    old_start = th.cat([old_counts.new_zeros(1), old_counts.cumsum(0)[:-1]])
    new_start = th.cat([new_counts.new_zeros(1), new_counts.cumsum(0)[:-1]])

    # Keep existing children before new children in each graph without sorting.
    old_positions = (
        total_start[old_graph]
        + th.arange(old_children.numel(), device=device)
        - old_start[old_graph]
    )
    new_positions = (
        total_start[new_graph]
        + old_counts[new_graph]
        + th.arange(new_children.numel(), device=device)
        - new_start[new_graph]
    )
    children = old_children.new_empty(old_children.numel() + new_children.numel())
    children[old_positions] = old_children
    children[new_positions] = new_children

    state.node_type = new_node_type
    state.graph_ids = new_batch
    state.edge_index = new_edge_index
    state.switch_positions = state.switch_positions.repeat_interleave(repeats, dim=0)
    state.active_switch = state.active_switch.repeat_interleave(repeats, dim=0)
    state.member_ptr = new_member_ptr
    state.bundle_route_ids = new_bundle_route_ids
    state.pending_route_ids = all_pending_routes[pending_order]
    state.route_candidate_nodes = all_candidate_nodes[pending_order]
    state.route_candidate_member_pos = all_candidate_members[pending_order]
    state.children_switches = children


# ===========================================================================
# Index remapping
# ===========================================================================

def _inverse_permutation(order: th.Tensor) -> th.Tensor:
    inverse = th.empty_like(order)
    inverse[order] = th.arange(order.numel(), device=order.device)
    return inverse
