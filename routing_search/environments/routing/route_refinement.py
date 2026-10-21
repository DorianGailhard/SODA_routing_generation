"""Route choices and removal of unused graph elements."""

import torch as th

from .state import mask_first_n


# Candidate segment roles:
#   0: predecessor -> child 0     1: predecessor -> child 1
#   2: child 0 -> successor       3: child 1 -> successor
#   4: child 0 -> child 1         5: child 1 -> child 0
_ACTION_ROLE_MASK = th.tensor(
    [
        [1, 0, 1, 0, 0, 0],
        [0, 1, 0, 1, 0, 0],
        [1, 0, 0, 1, 1, 0],
        [0, 1, 1, 0, 0, 1],
    ],
    dtype=th.bool,
)


# ===========================================================================
# Route refinement
# ===========================================================================

def refine_routes(state, choices):
    """Resolve the next route in each graph and compact completed route queues."""
    device = choices.device

    # =======================================================================
    # Route selection
    # =======================================================================

    pending_graph = state.graph_ids[state.route_candidate_nodes[:, 0]]
    active_pending = (
        mask_first_n(pending_graph) & (state.mode[pending_graph] == 2)
    ).nonzero(as_tuple=True)[0]
    active_graphs = pending_graph[active_pending]

    # Remove unused segment memberships, then consume the chosen route records.
    role_mask = _ACTION_ROLE_MASK.to(choices.device)[choices]
    removed = state.route_candidate_member_pos[active_pending][~role_mask]
    state.bundle_route_ids = state.bundle_route_ids.clone()
    state.bundle_route_ids[removed[removed >= 0]] = -1
    keep = th.ones(
        state.pending_route_ids.numel(), dtype=th.bool, device=device
    )
    keep[active_pending] = False
    state.pending_route_ids = state.pending_route_ids[keep]
    state.route_candidate_nodes = state.route_candidate_nodes[keep]
    state.route_candidate_member_pos = state.route_candidate_member_pos[keep]
    remaining_graph = state.graph_ids[state.route_candidate_nodes[:, 0]]
    remaining_count = th.bincount(remaining_graph, minlength=state.mode.numel())
    finished_graphs = active_graphs[remaining_count[active_graphs] == 0]
    if not finished_graphs.numel():
        return

    # =======================================================================
    # Unused segments and isolated switches
    # =======================================================================

    node_type = state.node_type
    edge_index = state.edge_index
    bundle_nodes = (node_type == 3).nonzero(as_tuple=True)[0]
    member_bundle = th.repeat_interleave(
        th.arange(bundle_nodes.numel(), device=device), state.member_ptr.diff()
    )
    valid_member = state.bundle_route_ids >= 0
    live_counts = th.bincount(
        member_bundle[valid_member], minlength=bundle_nodes.numel()
    )
    live_bundle = live_counts > 0

    node_keep = th.ones(node_type.numel(), dtype=th.bool, device=device)
    node_keep[bundle_nodes[~live_bundle]] = False
    edge_keep = node_keep[edge_index[0]] & node_keep[edge_index[1]]

    degree = th.bincount(
        edge_index[:, edge_keep].reshape(-1), minlength=node_type.numel()
    )
    finished = th.zeros(state.mode.numel(), dtype=th.bool, device=device)
    finished[finished_graphs] = True
    isolated_switch = (node_type == 0) & (degree == 0) & finished[state.graph_ids]
    node_keep[isolated_switch] = False

    # =======================================================================
    # Index remapping and state update
    # =======================================================================

    node_remap = node_keep.long().cumsum(0) - 1
    node_remap[~node_keep] = -1
    member_remap = valid_member.long().cumsum(0) - 1
    member_remap[~valid_member] = -1
    switch_keep = node_keep[node_type == 0]

    state.edge_index = node_remap[edge_index[:, edge_keep]]
    state.node_type = node_type[node_keep]
    state.graph_ids = state.graph_ids[node_keep]
    state.member_ptr = th.cat(
        [live_counts.new_zeros(1), live_counts[live_bundle].cumsum(0)]
    )
    state.bundle_route_ids = state.bundle_route_ids[valid_member]
    state.route_candidate_nodes = node_remap[state.route_candidate_nodes]
    state.route_candidate_member_pos = member_remap[state.route_candidate_member_pos]
    state.children_switches = node_remap[
        state.children_switches[node_keep[state.children_switches]]
    ]
    state.switch_positions = state.switch_positions[switch_keep]
    state.active_switch = state.active_switch[switch_keep]
