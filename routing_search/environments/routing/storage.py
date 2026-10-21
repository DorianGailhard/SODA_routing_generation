"""Preallocated routing-state storage with floorplan-specific slots."""

import numpy as np
import torch as th

from .state import GraphState, _offset_valid


# ===========================================================================
# Routing state buffer
# ===========================================================================

class RoutingStateBuffer:
    """Preallocated storage for routing states from multiple floorplans.

    Each floorplan has reserved slots sized for its graph and switch budget.
    All slots share the same tensors, allowing states from different
    floorplans to be read and written together.
    """

    _FIELDS = ("node", "edge", "switch", "bundle", "member", "pending", "child")

    def __init__(self, capacities, contexts, device, route_width, validate_slots=False):
        self.slot_sizes = []
        for context in contexts:
            n_init = context.init_positions.size(0)
            n_target = context.target_positions.size(0)
            n_switches = context.max_expansions
            max_bundles = max(
                n_init + n_target,
                n_switches * (n_init + n_target + n_switches - 1),
            )
            self.slot_sizes.append(
                {
                    "node": n_init + n_target + n_switches + max_bundles,
                    "edge": 2 * max_bundles,
                    "switch": n_switches,
                    # Leave space for each slot's final membership pointer.
                    "bundle": max_bundles + 1,
                    "member": context.n_routes * (n_switches + 4),
                    "pending": context.n_routes,
                    "child": 2,
                }
            )
        self.slot_offsets = []
        total_slots = 0
        for capacity in capacities:
            self.slot_offsets.append(total_slots)
            total_slots += int(capacity)

        pool_sizes = {"graph": 2 * total_slots + 2}
        pool_sizes.update(
            {
                name: max(
                    sum(
                        int(capacity) * slot_size[name]
                        for capacity, slot_size in zip(capacities, self.slot_sizes)
                    ),
                    1,
                )
                for name in self._FIELDS
            }
        )
        self.state = GraphState(
            remaining_expansions=th.empty(
                pool_sizes["graph"], dtype=th.int, device=device
            ),
            is_terminal=th.empty(pool_sizes["graph"], dtype=th.bool, device=device),
            instance_id=th.empty(pool_sizes["graph"], dtype=th.long, device=device),
            graph_ids=th.empty(pool_sizes["node"], dtype=th.long, device=device),
            node_ptr=th.empty(pool_sizes["graph"] + 1, dtype=th.long, device=device),
            edge_ptr=th.empty(pool_sizes["graph"] + 1, dtype=th.long, device=device),
            switch_ptr=th.empty(pool_sizes["graph"] + 1, dtype=th.long, device=device),
            bundle_ptr=th.empty(pool_sizes["graph"] + 1, dtype=th.long, device=device),
            pending_ptr=th.empty(pool_sizes["graph"] + 1, dtype=th.long, device=device),
            child_ptr=th.empty(pool_sizes["graph"] + 1, dtype=th.long, device=device),
            member_ptr=th.empty(pool_sizes["bundle"] + 1, dtype=th.long, device=device),
            mode=th.empty(pool_sizes["graph"], dtype=th.long, device=device),
            edge_index=th.empty((2, pool_sizes["edge"]), dtype=th.long, device=device),
            node_type=th.empty(pool_sizes["node"], dtype=th.long, device=device),
            bundle_route_ids=th.empty(pool_sizes["member"], dtype=th.long, device=device),
            switch_positions=th.empty(
                (pool_sizes["switch"], 2), dtype=th.long, device=device
            ),
            wirelength=th.empty(pool_sizes["graph"], dtype=th.float, device=device),
            routelength_per_route=th.empty(
                (pool_sizes["graph"], route_width), dtype=th.float, device=device
            ),
            active_switch=th.empty(
                (pool_sizes["switch"], 1), dtype=th.float, device=device
            ),
            pending_route_ids=th.empty(pool_sizes["pending"], dtype=th.long, device=device),
            route_candidate_nodes=th.empty(
                (pool_sizes["pending"], 6), dtype=th.long, device=device
            ),
            route_candidate_member_pos=th.empty(
                (pool_sizes["pending"], 6), dtype=th.long, device=device
            ),
            children_switches=th.empty(
                pool_sizes["child"], dtype=th.long, device=device
            ),
            reward=th.empty(pool_sizes["graph"], dtype=th.float, device=device),
        )
        self.capacity = pool_sizes["graph"]
        self.validate_slots = validate_slots

        starts = {name: [] for name in self._FIELDS}
        limits = {name: [] for name in self._FIELDS}
        self.slot_owner = []
        field_offsets = {name: 0 for name in self._FIELDS}
        for instance_id, (capacity, slot_size) in enumerate(
            zip(capacities, self.slot_sizes)
        ):
            for name in self._FIELDS:
                base = field_offsets[name]
                starts[name].extend(
                    base + slot_size[name] * index for index in range(int(capacity))
                )
                limits[name].extend([slot_size[name]] * int(capacity))
                field_offsets[name] += int(capacity) * slot_size[name]
            self.slot_owner.extend([instance_id] * int(capacity))

        self.slot_owner = np.asarray(self.slot_owner, dtype=np.int32)

        self.slot_starts = {
            name: th.tensor(values, dtype=th.long, device=device)
            for name, values in starts.items()
        }
        self.slot_limits = {
            name: th.tensor(values, dtype=th.long, device=device)
            for name, values in limits.items()
        }
        self._next_slots = list(self.slot_offsets)
        self._slot_ends = [
            start + int(capacity)
            for start, capacity in zip(self.slot_offsets, capacities)
        ]
        self._free_slots = [[] for _ in capacities]


    # ===========================================================================
    # Slot allocation and ownership
    # ===========================================================================

    def clear_slots(self):
        self._next_slots = list(self.slot_offsets)
        self._free_slots = [[] for _ in self._free_slots]


    def allocate_slots(self, instance_ids):
        owners = (
            instance_ids.detach().cpu().numpy()
            if isinstance(instance_ids, th.Tensor)
            else np.asarray(instance_ids)
        ).astype(np.int64, copy=False)
        slots = np.empty(owners.size, dtype=np.int64)
        for owner in np.unique(owners):
            owner = int(owner)
            positions = np.flatnonzero(owners == owner)
            free = self._free_slots[owner]
            n_reused = min(positions.size, len(free))
            if n_reused:
                slots[positions[:n_reused]] = free[-1 : -n_reused - 1 : -1]
                del free[-n_reused:]

            needed = positions.size - n_reused
            if needed:
                start = self._next_slots[owner]
                end = start + needed
                if end > self._slot_ends[owner]:
                    raise RuntimeError(
                        "StateBank capacity exceeded for floorplan "
                        f"{owner}: capacity="
                        f"{self._slot_ends[owner] - self.slot_offsets[owner]}"
                    )
                slots[positions[n_reused:]] = np.arange(start, end)
                self._next_slots[owner] = end
        return (2 * slots).tolist()


    def release_slots(self, sample_ids):
        slots = np.asarray(sample_ids, dtype=np.int64) // 2
        if slots.size == 0:
            return
        owners = self.slot_owner[slots]
        for owner in np.unique(owners):
            self._free_slots[int(owner)].extend(slots[owners == owner].tolist())


    def owners_for_refs(self, refs):
        slots = np.asarray(refs, dtype=np.int64) // 2
        return self.slot_owner[slots].astype(np.int64, copy=False)


    # ===========================================================================
    # Reading and writing states
    # ===========================================================================

    def write(self, sample_ids, state):
        """Copy a batch into its assigned slots and offset graph references."""
        storage = self.state
        device = state.graph_ids.device
        sample_ids_t = th.as_tensor(sample_ids, dtype=th.long, device=device)
        slots = sample_ids_t // 2

        member_graph_ptr = state.member_ptr[state.bundle_ptr]
        counts = {
            "node": state.node_ptr[1:] - state.node_ptr[:-1],
            "edge": state.edge_ptr[1:] - state.edge_ptr[:-1],
            "switch": state.switch_ptr[1:] - state.switch_ptr[:-1],
            "bundle": state.bundle_ptr[1:] - state.bundle_ptr[:-1],
            "member": member_graph_ptr[1:] - member_graph_ptr[:-1],
            "pending": state.pending_ptr[1:] - state.pending_ptr[:-1],
            "child": state.child_ptr[1:] - state.child_ptr[:-1],
        }
        starts = {name: values[slots] for name, values in self.slot_starts.items()}
        limits = {name: values[slots] for name, values in self.slot_limits.items()}

        if self.validate_slots:
            for name, count in counts.items():
                if count.numel() and (count > limits[name]).any():
                    needed = int(count.max().item())
                    capacity = int(limits[name].min().item())
                    raise RuntimeError(
                        f"StateBank {name} slot exceeded: needed {needed}, "
                        f"capacity {capacity}"
                    )

        graph_ptrs = {
            "node": state.node_ptr,
            "edge": state.edge_ptr,
            "switch": state.switch_ptr,
            "bundle": state.bundle_ptr,
            "member": member_graph_ptr,
            "pending": state.pending_ptr,
            "child": state.child_ptr,
        }
        for name in ("node", "edge", "switch", "bundle", "pending", "child"):
            pointer = getattr(storage, f"{name}_ptr")
            pointer[sample_ids_t] = starts[name]
            pointer[sample_ids_t + 1] = starts[name] + counts[name]

        for name in (
            "remaining_expansions",
            "is_terminal",
            "instance_id",
            "mode",
            "wirelength",
            "routelength_per_route",
            "reward",
        ):
            getattr(storage, name)[sample_ids_t] = getattr(state, name)


        def destination(name):
            total = int(counts[name].sum().item())
            if total == 0:
                return sample_ids_t[:0]
            local = th.arange(total, device=device) - th.repeat_interleave(
                graph_ptrs[name][:-1], counts[name], output_size=total
            )
            return (
                th.repeat_interleave(starts[name], counts[name], output_size=total) + local
            )

        node_dst = destination("node")
        if node_dst.numel():
            storage.graph_ids[node_dst] = th.repeat_interleave(sample_ids_t, counts["node"])
            storage.node_type[node_dst] = state.node_type

        edge_dst = destination("edge")
        if edge_dst.numel():
            shift = th.repeat_interleave(
                starts["node"] - state.node_ptr[:-1], counts["edge"]
            )
            storage.edge_index[:, edge_dst] = state.edge_index + shift.unsqueeze(0)

        switch_dst = destination("switch")
        if switch_dst.numel():
            storage.switch_positions[switch_dst] = state.switch_positions
            storage.active_switch[switch_dst] = state.active_switch

        bundle_dst = destination("bundle")
        if bundle_dst.numel():
            bundle_counts = state.member_ptr[1:] - state.member_ptr[:-1]
            graph_for_bundle = th.repeat_interleave(
                th.arange(state.mode.numel(), device=device), counts["bundle"]
            )
            local_member_start = state.member_ptr[:-1] - member_graph_ptr[graph_for_bundle]
            storage.member_ptr[bundle_dst] = (
                starts["member"][graph_for_bundle] + local_member_start
            )
            storage.member_ptr[bundle_dst + 1] = (
                starts["member"][graph_for_bundle] + local_member_start + bundle_counts
            )

        member_dst = destination("member")
        if member_dst.numel():
            storage.bundle_route_ids[member_dst] = state.bundle_route_ids

        pending_dst = destination("pending")
        if pending_dst.numel():
            storage.pending_route_ids[pending_dst] = state.pending_route_ids
            node_shift = th.repeat_interleave(
                starts["node"] - state.node_ptr[:-1], counts["pending"]
            ).unsqueeze(1)
            member_shift = th.repeat_interleave(
                starts["member"] - member_graph_ptr[:-1], counts["pending"]
            ).unsqueeze(1)
            storage.route_candidate_nodes[pending_dst] = _offset_valid(
                state.route_candidate_nodes, node_shift
            )
            storage.route_candidate_member_pos[pending_dst] = _offset_valid(
                state.route_candidate_member_pos, member_shift
            )

        child_dst = destination("child")
        if child_dst.numel():
            shift = th.repeat_interleave(
                starts["node"] - state.node_ptr[:-1], counts["child"]
            )
            storage.children_switches[child_dst] = state.children_switches + shift


    def read(self, ref_groups):
        return GraphState.unbatch(self.state, ref_groups)[0]


    def get_batch(self, refs):
        """Read an independent batch so its live slots can be reused safely."""
        refs = th.as_tensor(refs, dtype=th.long, device=self.state.mode.device)
        return self.read([refs])
