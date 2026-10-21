"""Legal candidate positions and switch placement."""

import torch as th


# ===========================================================================
# Placement actions
# ===========================================================================

def placement_actions(routing, state, graphs):
    """Return legal grid positions, their counts, and the matching score mask."""
    instance_ids = state.instance_id[graphs]
    mask = routing.valid_mask[instance_ids]
    width = routing.grid_shapes[instance_ids, 1]
    entries = mask.nonzero(as_tuple=False)
    actions = entries[:, 1] * width[entries[:, 0]] + entries[:, 2]
    return mask.flatten(1).sum(dim=1), actions, mask


# ===========================================================================
# Placement transition
# ===========================================================================

def place_switches(state, placements, routing):
    """Place each active switch using its floorplan's local grid indices."""
    graphs = (state.mode == 1).nonzero(as_tuple=True)[0]
    width = routing.grid_shapes[state.instance_id[graphs], 1]
    positions = th.stack([placements // width, placements % width], dim=-1)
    switch_graph = state.graph_ids[state.node_type == 0]
    placement_mask = (state.active_switch.squeeze(1) != 0) & (
        state.mode[switch_graph] == 1
    )
    state.switch_positions = state.switch_positions.clone()
    state.switch_positions[placement_mask] = positions.to(state.switch_positions)
