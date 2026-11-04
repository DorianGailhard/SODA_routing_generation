"""Routing environment contract, model evaluation, and state transitions."""

from dataclasses import replace

import torch as th
from torch.nn import Module

from routing_search.environments.routing.state import GraphState
from routing_search.runtime.state_bank import StateBank
from routing_search.runtime.types import Action, EvaluationArtifacts, Policy

from .data import state_to_sample
from .manhattan import routing_costs
from .route_refinement import refine_routes
from .state import mask_first_n
from .storage import RoutingStateBuffer
from .switch_expansion import expand_switches, expansion_actions
from .switch_placement import place_switches, placement_actions


ROUTE_LENGTH_WEIGHT = 0.5


# ===========================================================================
# Routing state and hierarchical decisions
# ===========================================================================

class RoutingEnvironment:
    """Routing environment with sequential decisions: switch → placement → routes."""

    def __init__(self, max_expansions):
        self.max_expansions = max_expansions
        self.device = None
        self._initial_states = {}


    def to(self, device):
        self.device = device
        self._initial_states.clear()
        return self


    def create_state_bank(self, capacity, context, device):
        contexts = context.contexts
        capacities = (
            list(capacity)
            if isinstance(capacity, (list, tuple))
            else [int(capacity)] * len(contexts)
        )
        return StateBank(
            RoutingStateBuffer(
                capacities=capacities,
                contexts=contexts,
                route_width=max(instance.n_routes for instance in contexts),
                device=device,
            )
        )


    def max_policy_actions(self, context):
        valid_counts = context.valid_mask.sum(dim=(-2, -1))
        return max(
            4,
            int(valid_counts.max().item()),
            self.max_expansions,
            context.max_expansions,
        )


    def trajectory_state_capacity(self, instance):
        """Bound the stored states in one trajectory, including its initial state."""
        return 1 + instance.max_expansions * (3 + instance.n_routes)


    # ===========================================================================
    # Structured evaluation artifacts
    # ===========================================================================

    def evaluation_artifacts(self, state, routing):
        """Package a solution, its reward and lengths, and its rendered floorplan."""
        import matplotlib.pyplot as plt

        from .visualization import render_routing

        routing = routing[int(state.instance_id.item())]
        sample = state_to_sample(state, routing)
        figure = render_routing(
            sample["floorplan_size"], sample["blockages_positions"],
            sample["blockages_dimensions"], sample["graph"],
        )
        objective = sample["wirelength"] + ROUTE_LENGTH_WEIGHT * sample["routelength"]
        return EvaluationArtifacts(
            sample=sample,
            metrics={
                "wirelength": sample["wirelength"],
                "routelength": sample["routelength"],
                "reward": -objective,
            },
            visualization=figure,
            cleanup=lambda: plt.close(figure),
        )


    # ===========================================================================
    # Legal policy evaluation
    # ===========================================================================

    def evaluate_model(self, routing, state: GraphState, model: Module):
        """Build legal action distributions from a policy-value model's scores."""
        device = state.mode.device
        switch_graph = state.graph_ids[state.node_type == 0]
        expansion_graphs, expansion_counts, switches, switch_mask = expansion_actions(
            state, switch_graph
        )
        placement_graphs = ((state.mode == 1) & ~state.is_terminal).nonzero(
            as_tuple=True
        )[0]
        placement_counts, placements, placement_mask = placement_actions(
            routing, state, placement_graphs
        )
        route_graphs = ((state.mode == 2) & ~state.is_terminal).nonzero(as_tuple=True)[0]
        route_actions = th.arange(4, device=device).repeat(route_graphs.numel())
        groups = (
            (expansion_graphs, expansion_counts, switches),
            (placement_graphs, placement_counts, placements),
            (route_graphs, route_graphs.new_full(route_graphs.shape, 4), route_actions),
        )

        pending_graph = state.graph_ids[state.route_candidate_nodes[:, 0]]
        route_indices = (
            mask_first_n(pending_graph) & (state.mode[pending_graph] == 2)
        ).nonzero(as_tuple=True)[0]
        switch_instances = state.instance_id[switch_graph]
        switch_positions = routing.placement_positions[
            switch_instances,
            state.switch_positions[:, 0],
            state.switch_positions[:, 1],
        ]
        output, value = model(
            mode=state.mode,
            instance_id=state.instance_id,
            edge_index=state.edge_index,
            member_ptr=state.member_ptr,
            bundle_route_ids=state.bundle_route_ids,
            route_candidate_nodes=state.route_candidate_nodes[route_indices],
            pending_route_ids=state.pending_route_ids[route_indices],
            batch_routes=pending_graph[route_indices],
            batch=state.graph_ids,
            node_type=state.node_type,
            init_target_pairs=routing.init_target_pairs,
            init_positions=routing.init_position_coords,
            target_positions=routing.target_position_coords,
            init_position_ids=routing.model_init_position_ids,
            target_position_ids=routing.model_target_position_ids,
            route_counts=routing.route_counts,
            switch_positions=switch_positions,
            switch_position_ids=state.switch_positions,
            floorplan_images=routing.floorplan_images,
            candidate_positions=routing.candidate_positions,
            candidate_image_coords=routing.candidate_image_coords,
            placement_distances=routing.placement_distances,
            active_switch=state.active_switch,
            wirelength=state.wirelength,
            routelength_per_route=state.routelength_per_route,
        )
        scores = (
            output.switch_logits[switch_mask],
            output.placement_logits[placement_mask],
            output.route_logits.reshape(-1),
        )

        # Write decision groups directly into graph order, avoiding extra batch copies.
        counts = th.zeros(state.mode.numel(), dtype=th.long, device=device)
        for graphs, group_counts, _ in groups:
            counts[graphs] = group_counts
        ptr = th.cat([counts.new_zeros(1), counts.cumsum(0)])
        total_actions = sum(actions.numel() for _, _, actions in groups)
        actions = th.empty(total_actions, dtype=th.long, device=device)
        logits = value.new_zeros(total_actions)
        for (graphs, group_counts, group_actions), group_scores in zip(groups, scores):
            local_ptr = th.cat([group_counts.new_zeros(1), group_counts.cumsum(0)])
            positions = th.arange(group_actions.numel(), device=device)
            positions += th.repeat_interleave(
                ptr[graphs] - local_ptr[:-1], group_counts
            )
            actions[positions] = group_actions
            logits[positions] = group_scores
        return Policy.from_logits(state.mode, actions, logits, ptr), value


    # ===========================================================================
    # Initial routing state
    # ===========================================================================

    def get_init(self, routing, batch_size: int = 1, instance_ids=None) -> GraphState:
        """Gather stored initial graphs with their remaining switch budgets."""
        instance_ids = (
            th.zeros(batch_size, dtype=th.long, device=self.device)
            if instance_ids is None
            else th.as_tensor(instance_ids, dtype=th.long, device=self.device).reshape(-1)
        )
        if routing not in self._initial_states:
            initial_states = []
            for instance_id, context in enumerate(routing.contexts):
                node_type = context.init_node_type
                graph_ids = th.zeros_like(node_type)
                switch_positions = context.init_switch_positions
                wirelength, route_lengths = routing_costs(
                    routing, context.init_edge_index, node_type, switch_positions,
                    graph_ids, context.init_member_ptr, context.init_bundle_route_ids,
                    th.tensor([instance_id], dtype=th.long, device=self.device),
                    batch_size=1,
                )
                empty = th.empty(0, dtype=th.long, device=self.device)
                n_switches = switch_positions.size(0)
                remaining_expansions = context.max_expansions - n_switches
                # A single-switch problem still optimizes that switch's position.
                place_switch = n_switches == 1 and remaining_expansions == 0
                terminal = remaining_expansions == 0 and not place_switch
                initial_states.append(GraphState.from_tensors(
                    remaining_expansions=th.tensor(
                        [remaining_expansions], dtype=th.int, device=self.device
                    ),
                    is_terminal=th.full((1,), terminal, dtype=th.bool, device=self.device),
                    instance_id=th.tensor(
                        [instance_id], dtype=th.long, device=self.device
                    ),
                    graph_ids=graph_ids,
                    mode=th.tensor(
                        [int(place_switch)], dtype=th.long, device=self.device
                    ),
                    edge_index=context.init_edge_index,
                    node_type=node_type,
                    member_ptr=context.init_member_ptr,
                    bundle_route_ids=context.init_bundle_route_ids,
                    switch_positions=switch_positions,
                    wirelength=wirelength,
                    routelength_per_route=route_lengths,
                    active_switch=th.full(
                        (n_switches, 1), float(place_switch), device=self.device
                    ),
                    pending_route_ids=empty,
                    route_candidate_nodes=empty.new_empty((0, 6)),
                    route_candidate_member_pos=empty.new_empty((0, 6)),
                    children_switches=empty,
                    reward=(
                        -(wirelength + ROUTE_LENGTH_WEIGHT * route_lengths.sum(dim=1))
                        if terminal else th.zeros(1, device=self.device)
                    ),
                ))
            self._initial_states[routing] = GraphState.batch(initial_states)
        return GraphState.unbatch(self._initial_states[routing], [instance_ids])[0]


    def apply_action(self, state: GraphState, action: Action, routing) -> GraphState:
        """Apply each graph's decision and advance its placement and route queues."""
        # Copy the container; each transition replaces only the tensors it changes.
        updated = replace(state)
        action_modes = action.mode.reshape(-1)
        action_codes = action.code.reshape(-1)
        route_width = routing.max_n_routes
        route_choices = action_codes[action_modes == 2]
        switch_choices = action_codes[action_modes == 0]
        placements = action_codes[action_modes == 1]
        if route_choices.numel():
            refine_routes(updated, route_choices)
        if switch_choices.numel():
            expand_switches(updated, switch_choices, route_width)
        if placements.numel():
            place_switches(updated, placements, routing)

        # Place queued children before resolving the routes created by a split.
        batch_size = state.mode.numel()
        updated.active_switch = th.zeros(
            (updated.switch_positions.size(0), 1), dtype=th.float, device=self.device
        )
        if updated.children_switches.numel():
            child_graph = updated.graph_ids[updated.children_switches]
            active_child = mask_first_n(child_graph)
            node_to_switch = th.full_like(updated.node_type, -1)
            node_to_switch[updated.node_type == 0] = th.arange(
                updated.switch_positions.size(0), device=self.device
            )
            updated.active_switch[
                node_to_switch[updated.children_switches[active_child]]
            ] = 1.0
            placement_graphs = child_graph[active_child]
            updated.children_switches = updated.children_switches[~active_child]
        else:
            placement_graphs = updated.graph_ids[:0]

        pending_graph = (
            updated.graph_ids[updated.route_candidate_nodes[:, 0]]
            if updated.route_candidate_nodes.numel() else updated.graph_ids[:0]
        )
        route_graphs = pending_graph[mask_first_n(pending_graph)]
        mode = th.zeros(batch_size, dtype=th.long, device=self.device)
        mode[route_graphs] = 2
        mode[placement_graphs] = 1
        mode[state.mode == -1] = 0
        remaining_expansions = state.remaining_expansions - (
            (state.mode == 0) & ~state.is_terminal
        ).int()
        is_terminal = (mode == 0) & (remaining_expansions == 0)

        # Rebuild graph pointers once after all topology changes.
        updated = GraphState.from_tensors(
            remaining_expansions=remaining_expansions,
            is_terminal=is_terminal,
            instance_id=state.instance_id,
            graph_ids=updated.graph_ids,
            mode=mode,
            edge_index=updated.edge_index,
            node_type=updated.node_type,
            member_ptr=updated.member_ptr,
            bundle_route_ids=updated.bundle_route_ids,
            switch_positions=updated.switch_positions,
            wirelength=state.wirelength.clone(),
            routelength_per_route=state.routelength_per_route.clone(),
            active_switch=updated.active_switch,
            pending_route_ids=updated.pending_route_ids,
            route_candidate_nodes=updated.route_candidate_nodes,
            route_candidate_member_pos=updated.route_candidate_member_pos,
            children_switches=updated.children_switches,
            reward=th.zeros_like(state.wirelength),
        )

        # Exact costs are evaluated after a complete expansion/placement/refinement cycle.
        completed_graphs = (mode == 0).nonzero(as_tuple=True)[0]
        if completed_graphs.numel():
            completed = GraphState.unbatch(updated, [completed_graphs])[0]
            wirelength, routelength = routing_costs(
                routing,
                completed.edge_index,
                completed.node_type,
                completed.switch_positions,
                completed.graph_ids,
                completed.member_ptr,
                completed.bundle_route_ids,
                completed.instance_id,
                batch_size=completed_graphs.numel(),
            )
            updated.wirelength[completed_graphs] = wirelength
            updated.routelength_per_route[completed_graphs] = routelength

        terminal = (is_terminal & ~state.is_terminal).nonzero(as_tuple=True)[0]
        updated.reward[terminal] = -(
            updated.wirelength[terminal]
            + ROUTE_LENGTH_WEIGHT * updated.routelength_per_route[terminal].sum(dim=1)
        )
        return updated
