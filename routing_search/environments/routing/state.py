"""Routing graph states, batching, and index remapping."""

from dataclasses import dataclass

import torch as th


# ===========================================================================
# Graph states
# ===========================================================================

@dataclass
class GraphState:
    """Batched routing state with nested graph -> bundle -> route storage.

    ``graph_ids`` maps each node to its graph in the batch.
    Type-3 graph nodes represent physical directed segments. ``bundle_ptr``
    groups those nodes by graph, while ``member_ptr`` maps each bundle to its
    logical route IDs. Pending route decisions keep direct references to the
    six candidate segment roles and their membership slots.
    """

    remaining_expansions: th.Tensor
    is_terminal: th.Tensor
    instance_id: th.Tensor
    graph_ids: th.Tensor
    node_ptr: th.Tensor
    edge_ptr: th.Tensor
    switch_ptr: th.Tensor
    bundle_ptr: th.Tensor
    pending_ptr: th.Tensor
    child_ptr: th.Tensor
    member_ptr: th.Tensor
    mode: th.Tensor
    edge_index: th.Tensor
    node_type: th.Tensor
    bundle_route_ids: th.Tensor
    switch_positions: th.Tensor
    wirelength: th.Tensor
    routelength_per_route: th.Tensor
    active_switch: th.Tensor
    pending_route_ids: th.Tensor
    route_candidate_nodes: th.Tensor
    route_candidate_member_pos: th.Tensor
    children_switches: th.Tensor
    reward: th.Tensor

    @classmethod
    def from_tensors(
        cls,
        remaining_expansions: th.Tensor,
        is_terminal: th.Tensor,
        instance_id: th.Tensor,
        graph_ids: th.Tensor,
        mode: th.Tensor,
        edge_index: th.Tensor,
        node_type: th.Tensor,
        member_ptr: th.Tensor,
        bundle_route_ids: th.Tensor,
        switch_positions: th.Tensor,
        wirelength: th.Tensor,
        routelength_per_route: th.Tensor,
        active_switch: th.Tensor,
        pending_route_ids: th.Tensor,
        route_candidate_nodes: th.Tensor,
        route_candidate_member_pos: th.Tensor,
        children_switches: th.Tensor,
        reward: th.Tensor,
    ):
        """Build a state and compute graph pointers from its tensor layout."""
        n_graphs = mode.numel()
        bundle_nodes = (node_type == 3).nonzero(as_tuple=True)[0]
        edge_graph = graph_ids[edge_index[0]]
        bundle_graph = graph_ids[bundle_nodes]
        pending_graph = graph_ids[route_candidate_nodes[:, 0]]
        child_graph = graph_ids[children_switches]

        return cls(
            remaining_expansions=remaining_expansions,
            is_terminal=is_terminal,
            instance_id=instance_id,
            graph_ids=graph_ids,
            node_ptr=_ptr(graph_ids, n_graphs),
            edge_ptr=_ptr(edge_graph, n_graphs),
            switch_ptr=_ptr(graph_ids[node_type == 0], n_graphs),
            bundle_ptr=_ptr(bundle_graph, n_graphs),
            pending_ptr=_ptr(pending_graph, n_graphs),
            child_ptr=_ptr(child_graph, n_graphs),
            member_ptr=member_ptr,
            mode=mode,
            edge_index=edge_index,
            node_type=node_type,
            bundle_route_ids=bundle_route_ids,
            switch_positions=switch_positions,
            wirelength=wirelength,
            routelength_per_route=routelength_per_route,
            active_switch=active_switch,
            pending_route_ids=pending_route_ids,
            route_candidate_nodes=route_candidate_nodes,
            route_candidate_member_pos=route_candidate_member_pos,
            children_switches=children_switches,
            reward=reward,
        )


    def to(self, device):
        return GraphState(
            **{name: value.to(device) for name, value in vars(self).items()}
        )


    # ===========================================================================
    # Batching and unbatching
    # ===========================================================================

    @classmethod
    def batch(cls, states):
        """Concatenate state batches and shift their graph-local references."""
        device = states[0].node_type.device
        sizes = {
            "graph": [state.mode.numel() for state in states],
            "node": [state.graph_ids.numel() for state in states],
            "edge": [state.edge_index.size(1) for state in states],
            "switch": [state.active_switch.size(0) for state in states],
            "bundle": [state.member_ptr.numel() - 1 for state in states],
            "member": [state.bundle_route_ids.numel() for state in states],
            "pending": [state.pending_route_ids.numel() for state in states],
            "child": [state.children_switches.numel() for state in states],
        }
        counts = {
            name: th.tensor(values, dtype=th.long, device=device)
            for name, values in sizes.items()
        }
        offsets = {
            name: value.cumsum(0) - value for name, value in counts.items()
        }

        edges = th.cat([state.edge_index for state in states], dim=1)
        edges += th.repeat_interleave(offsets["node"], counts["edge"]).unsqueeze(0)
        pending_node_offsets = th.repeat_interleave(
            offsets["node"], counts["pending"]
        ).unsqueeze(1)
        pending_member_offsets = th.repeat_interleave(
            offsets["member"], counts["pending"]
        ).unsqueeze(1)
        candidate_nodes = _offset_valid(
            th.cat([state.route_candidate_nodes for state in states]),
            pending_node_offsets,
        )
        candidate_members = _offset_valid(
            th.cat([state.route_candidate_member_pos for state in states]),
            pending_member_offsets,
        )
        children = th.cat([state.children_switches for state in states])
        children += th.repeat_interleave(offsets["node"], counts["child"])


        def join_ptr(name):
            parts = [
                getattr(state, f"{name}_ptr")[:-1] + offsets[name][index]
                for index, state in enumerate(states)
            ]
            return th.cat(parts + [counts[name].sum().reshape(1)])

        return cls(
            remaining_expansions=th.cat([state.remaining_expansions for state in states]),
            is_terminal=th.cat([state.is_terminal for state in states]),
            instance_id=th.cat([state.instance_id for state in states]),
            graph_ids=th.cat([
                state.graph_ids + offsets["graph"][index]
                for index, state in enumerate(states)
            ]),
            node_ptr=join_ptr("node"),
            edge_ptr=join_ptr("edge"),
            switch_ptr=join_ptr("switch"),
            bundle_ptr=join_ptr("bundle"),
            pending_ptr=join_ptr("pending"),
            child_ptr=join_ptr("child"),
            member_ptr=join_ptr("member"),
            mode=th.cat([state.mode for state in states]),
            edge_index=edges,
            node_type=th.cat([state.node_type for state in states]),
            bundle_route_ids=th.cat([state.bundle_route_ids for state in states]),
            switch_positions=th.cat([state.switch_positions for state in states]),
            wirelength=th.cat([state.wirelength for state in states]),
            routelength_per_route=th.cat([state.routelength_per_route for state in states]),
            active_switch=th.cat([state.active_switch for state in states]),
            pending_route_ids=th.cat([state.pending_route_ids for state in states]),
            route_candidate_nodes=candidate_nodes,
            route_candidate_member_pos=candidate_members,
            children_switches=children,
            reward=th.cat([state.reward for state in states]),
        )


    @classmethod
    def unbatch(cls, state, batch_groups):
        """Gather independent state batches, preserving the requested graph order."""
        device = state.graph_ids.device
        outputs = []
        for selected in batch_groups:
            selected = th.as_tensor(selected, dtype=th.long, device=device)
            node_counts, node_ptr, nodes = _gather_spans(
                state.node_ptr[selected], state.node_ptr[selected + 1]
            )
            edge_counts, edge_ptr, edges = _gather_spans(
                state.edge_ptr[selected], state.edge_ptr[selected + 1]
            )
            _, switch_ptr, switches = _gather_spans(
                state.switch_ptr[selected], state.switch_ptr[selected + 1]
            )
            _, bundle_ptr, bundles = _gather_spans(
                state.bundle_ptr[selected], state.bundle_ptr[selected + 1]
            )
            pending_counts, pending_ptr, pending = _gather_spans(
                state.pending_ptr[selected], state.pending_ptr[selected + 1]
            )
            child_counts, child_ptr, children = _gather_spans(
                state.child_ptr[selected], state.child_ptr[selected + 1]
            )
            member_starts = state.member_ptr[state.bundle_ptr[selected]]
            member_ends = state.member_ptr[state.bundle_ptr[selected + 1]]
            _, selected_member_ptr, members = _gather_spans(member_starts, member_ends)

            member_counts = state.member_ptr[bundles + 1] - state.member_ptr[bundles]
            member_ptr = th.cat([member_counts.new_zeros(1), member_counts.cumsum(0)])
            graph_ids = th.repeat_interleave(
                th.arange(selected.numel(), device=device), node_counts
            )
            node_offsets = node_ptr[:-1] - state.node_ptr[selected]
            member_offsets = selected_member_ptr[:-1] - member_starts
            edge_offsets = th.repeat_interleave(node_offsets, edge_counts).unsqueeze(0)
            pending_node_offsets = th.repeat_interleave(
                node_offsets, pending_counts
            ).unsqueeze(1)
            pending_member_offsets = th.repeat_interleave(
                member_offsets, pending_counts
            ).unsqueeze(1)
            candidate_nodes = _offset_valid(
                state.route_candidate_nodes[pending], pending_node_offsets
            )
            candidate_members = _offset_valid(
                state.route_candidate_member_pos[pending], pending_member_offsets
            )
            child_nodes = state.children_switches[children]
            child_nodes += th.repeat_interleave(node_offsets, child_counts)

            outputs.append(cls(
                remaining_expansions=state.remaining_expansions[selected],
                is_terminal=state.is_terminal[selected],
                instance_id=state.instance_id[selected],
                graph_ids=graph_ids,
                node_ptr=node_ptr,
                edge_ptr=edge_ptr,
                switch_ptr=switch_ptr,
                bundle_ptr=bundle_ptr,
                pending_ptr=pending_ptr,
                child_ptr=child_ptr,
                member_ptr=member_ptr,
                mode=state.mode[selected],
                edge_index=state.edge_index[:, edges] + edge_offsets,
                node_type=state.node_type[nodes],
                bundle_route_ids=state.bundle_route_ids[members],
                switch_positions=state.switch_positions[switches],
                wirelength=state.wirelength[selected],
                routelength_per_route=state.routelength_per_route[selected],
                active_switch=state.active_switch[switches],
                pending_route_ids=state.pending_route_ids[pending],
                route_candidate_nodes=candidate_nodes,
                route_candidate_member_pos=candidate_members,
                children_switches=child_nodes,
                reward=state.reward[selected],
            ))

        return outputs


def _ptr(item_graph: th.Tensor, n_graphs: int) -> th.Tensor:
    counts = th.bincount(item_graph.long(), minlength=n_graphs)
    return th.cat([counts.new_zeros(1), counts.cumsum(0)])


# ===========================================================================
# Index remapping
# ===========================================================================

def _offset_valid(values: th.Tensor, offsets: th.Tensor) -> th.Tensor:
    shifted = values + offsets
    return th.where(values >= 0, shifted, values)


def _gather_spans(starts: th.Tensor, ends: th.Tensor):
    """Pack selected tensor spans and return their lengths, pointers, and indices."""
    counts = ends - starts
    output_ptr = th.cat([counts.new_zeros(1), counts.cumsum(0)])
    total = int(output_ptr[-1].item())
    local = th.arange(total, device=starts.device) - th.repeat_interleave(
        output_ptr[:-1], counts, output_size=total
    )
    indices = th.repeat_interleave(starts, counts, output_size=total) + local
    return counts, output_ptr, indices


# ===========================================================================
# Graph grouping
# ===========================================================================

def mask_first_n(queue_graph, n=1):
    """Mask the first n queued items of each graph in a graph-sorted queue."""
    is_head = th.ones(queue_graph.numel(), dtype=th.bool, device=queue_graph.device)
    is_head[n:] = queue_graph[n:] != queue_graph[:-n]
    return is_head


def bundle_endpoints(edge_index: th.Tensor, node_type: th.Tensor):
    """Return type-3 nodes and their unique incoming/outgoing neighbors."""
    bundle_nodes = (node_type == 3).nonzero(as_tuple=True)[0]
    n_bundles = bundle_nodes.numel()
    node_to_bundle = th.full(
        (node_type.numel(),), -1, dtype=th.long, device=node_type.device
    )
    node_to_bundle[bundle_nodes] = th.arange(n_bundles, device=node_type.device)

    source = th.full((n_bundles,), -1, dtype=th.long, device=node_type.device)
    target = th.full_like(source, -1)
    row, col = edge_index
    into_bundle = node_type[col] == 3
    out_of_bundle = node_type[row] == 3
    source[node_to_bundle[col[into_bundle]]] = row[into_bundle]
    target[node_to_bundle[row[out_of_bundle]]] = col[out_of_bundle]
    return bundle_nodes, source, target
