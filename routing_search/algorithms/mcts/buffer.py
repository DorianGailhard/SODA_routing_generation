"""Fixed-capacity MCTS node/action arrays and subtree compaction."""

import numpy as np

from . import kernels


# ===========================================================================
# Preallocated search storage
# ===========================================================================

class MCTSTreeBuffer:
    def __init__(self, node_capacity=1024, action_capacity=4096, n_quantiles=1):
        self.node_capacity = int(node_capacity)
        self.action_capacity = int(action_capacity)
        self.n_quantiles = int(n_quantiles)
        int32_max = np.iinfo(np.int32).max
        if self.node_capacity > int32_max or self.action_capacity > int32_max:
            raise ValueError("MCTS buffer capacities must fit in signed 32-bit indices")
        self.n_nodes = 0
        self.n_actions = 0

        self.parent = np.empty(self.node_capacity, dtype=np.int32)
        self.incoming_action = np.empty(self.node_capacity, dtype=np.int32)
        self.state_ref = np.empty(self.node_capacity, dtype=np.int64)
        self.reward = np.empty(self.node_capacity, dtype=np.float64)
        self.is_expanded = np.empty(self.node_capacity, dtype=np.bool_)
        self.is_terminal = np.empty(self.node_capacity, dtype=np.bool_)
        self.visits = np.empty(self.node_capacity, dtype=np.int32)
        self.simulation_visits = np.empty(self.node_capacity, dtype=np.int32)
        self.value_sum = np.empty(self.node_capacity, dtype=np.float64)
        self.raw_value = np.empty(self.node_capacity, dtype=np.float64)
        self.raw_quantiles = (
            np.empty((self.node_capacity, self.n_quantiles), dtype=np.float32)
            if self.n_quantiles > 1
            else None
        )
        self.virtual_visits = np.empty(self.node_capacity, dtype=np.int32)

        self.action_start = np.empty(self.node_capacity, dtype=np.int32)
        self.action_count = np.empty(self.node_capacity, dtype=np.int32)
        self.node_mode = np.empty(self.node_capacity, dtype=np.int32)

        self.action_parent = np.empty(self.action_capacity, dtype=np.int32)
        self.action_child = np.empty(self.action_capacity, dtype=np.int32)
        self.action_code = np.empty(self.action_capacity, dtype=np.int32)
        self.action_prior = np.empty(self.action_capacity, dtype=np.float32)
        self.action_pending = np.empty(self.action_capacity, dtype=np.bool_)
        self.submission_buffer = np.empty(self.action_capacity, dtype=np.int32)
        self.node_map_buffer = np.empty(self.node_capacity, dtype=np.int32)
        self.retained_buffer = np.empty(self.node_capacity, dtype=np.bool_)
        self._retained_root = -1


    @staticmethod
    def search_capacity(n_simulations, max_policy_actions):
        """Reserve the root, simulation nodes, and a selected-move materialization."""
        nodes = max(2, int(n_simulations) + 2)
        actions = max(1, nodes * max(1, int(max_policy_actions)))
        return nodes, actions


    # ===========================================================================
    # Node and action storage
    # ===========================================================================

    def add_nodes(self, parents, incoming_actions, state_refs=None):
        """Allocate roots or children; roots use -1 for parent and incoming action."""
        parents = np.asarray(parents, dtype=np.int64)
        incoming_actions = np.asarray(incoming_actions, dtype=np.int64)
        n = int(parents.size)
        if incoming_actions.size != n:
            raise ValueError("Node parent and incoming-action counts differ")
        if n == 0:
            return np.empty(0, dtype=np.int64)

        start = self.n_nodes
        end = start + n
        if end > self.node_capacity:
            raise RuntimeError(
                f"MCTS node capacity exceeded: requested {end}, "
                f"capacity {self.node_capacity}"
            )
        self._retained_root = -1
        nodes = np.arange(start, end, dtype=np.int64)
        self.n_nodes = end

        self.parent[start:end] = parents
        self.incoming_action[start:end] = incoming_actions
        self.state_ref[start:end] = -1 if state_refs is None else state_refs
        self.reward[start:end] = 0.0
        self.is_expanded[start:end] = False
        self.is_terminal[start:end] = False
        self.visits[start:end] = 0
        self.simulation_visits[start:end] = 0
        self.value_sum[start:end] = 0.0
        self.raw_value[start:end] = 0.0
        if self.raw_quantiles is not None:
            self.raw_quantiles[start:end] = 0.0
        self.virtual_visits[start:end] = 0
        self.action_start[start:end] = self.n_actions
        self.action_count[start:end] = 0
        self.node_mode[start:end] = -1

        linked = incoming_actions >= 0
        self.action_child[incoming_actions[linked]] = nodes[linked]
        self.action_pending[incoming_actions[linked]] = False
        return nodes


    def expand_node(self, node, mode, actions, probs):
        """Attach available actions and their prior probabilities to a node."""
        actions = np.asarray(actions, dtype=np.int32)
        probs = np.asarray(probs, dtype=np.float32)

        n = int(actions.size)
        start = self.n_actions
        if start + n > self.action_capacity:
            raise RuntimeError(
                f"MCTS action capacity exceeded: requested {start + n}, "
                f"capacity {self.action_capacity}"
            )
        self._retained_root = -1
        self.n_actions += n

        self.action_start[node] = start
        self.action_count[node] = n
        self.node_mode[node] = int(mode)

        kernels.write_action_block(
            int(node),
            start,
            actions,
            probs,
            self.action_parent,
            self.action_child,
            self.action_code,
            self.action_prior,
            self.action_pending,
        )

        self.is_expanded[node] = True


    # ===========================================================================
    # Subtree retention and compaction
    # ===========================================================================

    def reroot(self, node):
        """Compact the selected subtree in place using allocation-order indices."""
        root = int(node)
        old_n_nodes = self.n_nodes
        old_n_actions = self.n_actions
        if self._retained_root != root:
            self._mark_retained(root)
        node_order = np.flatnonzero(self.retained_buffer[:old_n_nodes])
        if node_order.size == 0 or int(node_order[0]) != root:
            raise RuntimeError("Selected MCTS root is not allocation-ordered")

        n_nodes = int(node_order.size)
        counts = self.action_count[node_order]
        n_actions = int(counts.sum())

        node_map = self.node_map_buffer
        node_map[:old_n_nodes] = -1
        node_map[node_order] = np.arange(n_nodes, dtype=np.int64)

        retained_actions = (
            node_map[self.action_parent[:old_n_actions]] >= 0
            if old_n_actions
            else np.empty(0, dtype=np.bool_)
        )
        old_action_indices = np.flatnonzero(retained_actions)
        if old_action_indices.size != n_actions:
            raise RuntimeError("Retained MCTS action count is inconsistent")
        if n_actions and bool(self.action_pending[old_action_indices].any()):
            raise RuntimeError("Cannot reroot a buffer with pending actions")

        old_parents = self.parent[node_order]
        old_incoming = self.incoming_action[node_order]
        old_starts = self.action_start[node_order]
        old_children = self.action_child[old_action_indices]
        old_action_parents = self.action_parent[old_action_indices]

        node_fields = (
            "state_ref",
            "reward",
            "is_expanded",
            "is_terminal",
            "visits",
            "simulation_visits",
            "value_sum",
            "raw_value",
            "virtual_visits",
            "action_count",
            "node_mode",
        )
        for field in node_fields:
            values = getattr(self, field)[node_order]
            getattr(self, field)[:n_nodes] = values
        if self.raw_quantiles is not None:
            self.raw_quantiles[:n_nodes] = self.raw_quantiles[node_order]
        new_starts = np.full(n_nodes, n_actions, dtype=np.int64)
        has_actions = counts > 0
        new_starts[has_actions] = np.searchsorted(
            old_action_indices,
            old_starts[has_actions],
        )
        self.action_start[:n_nodes] = new_starts

        self.parent[0] = -1
        if n_nodes > 1:
            self.parent[1:n_nodes] = node_map[old_parents[1:]]
            self.incoming_action[1:n_nodes] = np.searchsorted(
                old_action_indices,
                old_incoming[1:],
            )
        self.incoming_action[0] = -1

        action_fields = (
            "action_code",
            "action_prior",
            "action_pending",
        )
        for field in action_fields:
            values = getattr(self, field)[old_action_indices]
            getattr(self, field)[:n_actions] = values
        self.action_parent[:n_actions] = node_map[old_action_parents]
        mapped_children = np.full(n_actions, -1, dtype=np.int64)
        has_child = old_children >= 0
        mapped_children[has_child] = node_map[old_children[has_child]]
        self.action_child[:n_actions] = mapped_children

        self.n_nodes = n_nodes
        self.n_actions = n_actions
        self._retained_root = -1
        return 0


    def discarded_state_refs(self, old_root, retained_root):
        """Return live refs outside retained_root and cache its compaction mask."""
        old_root = int(old_root)
        retained_root = int(retained_root)
        self._mark_retained(retained_root)
        node_ids = np.arange(self.n_nodes, dtype=np.int64)
        refs = self.state_ref[: self.n_nodes]
        discarded = (
            (refs >= 0) & ~self.retained_buffer[: self.n_nodes] & (node_ids != old_root)
        )
        return refs[discarded].astype(np.int64, copy=False).tolist()


    def _mark_retained(self, root):
        kernels.mark_retained_subtree(
            int(root),
            self.n_nodes,
            self.parent,
            self.retained_buffer,
        )
        self._retained_root = int(root)
