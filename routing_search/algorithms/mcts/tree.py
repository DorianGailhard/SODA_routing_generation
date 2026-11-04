"""MCTS simulations, Gumbel root search, and inference results."""

import math

import numpy as np
import torch as th

from routing_search.runtime.types import Action, Policy

from . import kernels
from .buffer import MCTSTreeBuffer


# ===========================================================================
# MCTS search
# ===========================================================================

class MCTSSearchTree:
    def __init__(
        self,
        server,
        params,
        n_simulations,
        max_policy_actions,
        max_in_flight,
        temperature=1.0,
        virtual_loss=None,
        discount=1.0,
        buffer_capacity=None,
    ):
        self.server = server
        self.n_simulations = int(n_simulations)
        self.root = None
        self.selected_policy = None
        self.selected_prior_value = None
        self.selected_child = None
        self.storage_pending = False
        self.temperature = float(temperature)
        self.discount = float(discount)
        self.max_in_flight = int(max_in_flight)
        self.virtual_loss = (
            params.virtual_loss if virtual_loss is None else virtual_loss
        )
        self.gumbel_c_visit = float(getattr(params.gumbel, "c_visit", 50.0))
        self.gumbel_c_scale = float(getattr(params.gumbel, "c_scale", 1.0))
        self.improvement_step_size = float(
            getattr(params.gumbel, "improvement_step_size", 1.0)
        )
        self.gumbel_max_num_considered_actions = int(
            params.gumbel.max_num_considered_actions
        )
        self._reset_root_search()
        self._gumbel_slots = np.empty(
            self.gumbel_max_num_considered_actions,
            dtype=np.int32,
        )
        self._gumbel_scores = np.empty(
            self.gumbel_max_num_considered_actions,
            dtype=np.float64,
        )
        self._gumbel_baselines = np.empty(
            self.gumbel_max_num_considered_actions,
            dtype=np.int32,
        )
        if self.temperature <= 0.0:
            self.max_in_flight = 1
            self.virtual_loss = 0.0
        capacity = buffer_capacity or MCTSTreeBuffer.search_capacity(
            n_simulations, max_policy_actions
        )
        self.buffer = MCTSTreeBuffer(
            *capacity,
            n_quantiles=int(getattr(params, "value_quantiles", 1)),
        )


    # ===========================================================================
    # Search lifecycle
    # ===========================================================================

    def start_root(self, init_result):
        self.root = int(self.buffer.add_nodes([-1], [-1], [init_result["state_ref"]])[0])
        self._apply_inference_result(self.root, init_result)


    def _reset_root_search(self):
        """Reset simulation counters and Gumbel phases for the next decision."""
        self._gumbel_target_visits = 0
        self._gumbel_rounds = 0
        self._gumbel_active_count = 0
        self.pending_simulations = 0
        self.completed_simulations = 0
        self.simulation_budget = None
        self.selection_blocked = False


    def collect_simulations(self):
        if self.selected_child is not None or self.buffer.is_terminal[self.root]:
            return []
        if self.simulation_budget is None:
            completed_at_root = max(1, int(self.buffer.simulation_visits[self.root]))
            self.simulation_budget = max(0, int(self.n_simulations) + 1 - completed_at_root)
            self._initialize_root_search()
        if self.selection_blocked:
            return []

        completed_now, submissions = self._select_simulation_leaves()
        self.completed_simulations += completed_now

        if len(submissions) == 0 and completed_now == 0:
            if self.pending_simulations:
                self.selection_blocked = True
            else:
                self.completed_simulations = self.simulation_budget

        self.pending_simulations += len(submissions)
        return submissions


    def ready_to_select_move(self):
        return (
            not self.buffer.is_terminal[self.root]
            and self.simulation_budget is not None
            and not self.pending_simulations
            and self.completed_simulations >= self.simulation_budget
            and self.selected_child is None
        )


    def _select_simulation_leaves(self):
        self._advance_sequential_halving()
        # Independent root-action subtrees each receive an in-flight budget.
        root_in_flight = max(1, self._gumbel_active_count) * self.max_in_flight
        buffer = self.buffer
        available = max(0, int(root_in_flight) - self.pending_simulations)
        if not available:
            return 0, buffer.submission_buffer[:0]

        if available > buffer.submission_buffer.size:
            raise RuntimeError(
                f"MCTS submission capacity exceeded: requested {available}, "
                f"capacity {buffer.submission_buffer.size}"
            )
        completed_now, submission_count = kernels.fill_submissions(
            int(self.root),
            self.gumbel_c_visit,
            self.gumbel_c_scale,
            int(self._gumbel_target_visits),
            int(self.pending_simulations),
            int(self.completed_simulations),
            int(self.simulation_budget),
            int(root_in_flight),
            self.discount,
            float(self.virtual_loss),
            buffer.submission_buffer,
            buffer.parent,
            buffer.is_expanded,
            buffer.is_terminal,
            buffer.visits,
            buffer.value_sum,
            buffer.simulation_visits,
            buffer.virtual_visits,
            buffer.reward,
            buffer.raw_value,
            buffer.action_start,
            buffer.action_count,
            buffer.action_child,
            buffer.action_prior,
            buffer.action_pending,
            self._gumbel_slots,
            self._gumbel_scores,
            self._gumbel_baselines,
            int(self._gumbel_active_count),
        )
        return int(completed_now), buffer.submission_buffer[:submission_count].copy()


    def complete_simulations(self, completions):
        """Expand completed leaves, then update their trees in one compiled pass."""
        n = len(completions)
        if n == 0:
            return

        action_slots = np.fromiter(
            (action_slot for action_slot, _ in completions),
            dtype=np.int64,
            count=n,
        )
        parents = self.buffer.action_parent[action_slots]
        leaves = self.buffer.action_child[action_slots]
        missing = leaves < 0
        if bool(missing.any()):
            leaves[missing] = self.buffer.add_nodes(
                parents[missing],
                action_slots[missing],
            )
        self.buffer.action_pending[action_slots] = False
        values = np.empty(n, dtype=np.float64)
        policy_slots = [
            int(result["policy_slot"])
            for _, result in completions
            if result.get("policy_slot") is not None and int(result["policy_slot"]) >= 0
        ]
        try:
            for index, (_, result) in enumerate(completions):
                values[index] = self._apply_inference_result(
                    int(leaves[index]), result, release_policy_slot=False
                )
        finally:
            if policy_slots:
                self.server.release_policy_slots(policy_slots)

        ok = kernels.complete_backups(
            parents,
            leaves,
            values,
            self.discount,
            self.buffer.parent,
            self.buffer.reward,
            self.buffer.visits,
            self.buffer.value_sum,
            self.buffer.simulation_visits,
            self.buffer.virtual_visits,
        )
        if not ok:
            raise RuntimeError("virtual_visits became negative")
        self.pending_simulations -= n
        self.completed_simulations += n
        self.selection_blocked = False


    def complete_selected_action(self, action_slot, result):
        parent = int(self.buffer.action_parent[action_slot])
        child = int(self.buffer.action_child[action_slot])
        if child < 0:
            child = int(self.buffer.add_nodes([parent], [action_slot])[0])
        self.buffer.action_pending[action_slot] = False
        self._apply_inference_result(child, result)
        self.selected_child = child


    # ===========================================================================
    # Move selection, storage, and rerooting
    # ===========================================================================

    def select_move(self):
        target_policy = self.improved_policy()
        action_slot = self.select_root_action()
        child = int(self.buffer.action_child[action_slot])
        self.selected_policy = target_policy
        self.selected_prior_value = self.prior_quantiles()
        self.selected_child = child
        return action_slot if child < 0 else None


    def prepare_move_storage(self):
        """Reserve the selected root for copying before its live state is released."""
        if self.storage_pending or self.selected_child is None or self.selected_child < 0:
            return None
        self.storage_pending = True
        selected_state_ref = int(self.buffer.state_ref[self.root])
        refs_to_release = self.buffer.discarded_state_refs(
            self.root,
            self.selected_child,
        )
        return selected_state_ref, (selected_state_ref, *refs_to_release)


    def advance_root(self):
        """Commit the stored move and return its policy, reward, and critic prior."""
        move = (
            self.selected_policy,
            float(self.buffer.reward[self.root]),
            self.selected_prior_value,
        )
        self.root = self.buffer.reroot(self.selected_child)
        self.selected_policy = None
        self.selected_prior_value = None
        self.selected_child = None
        self.storage_pending = False
        self._reset_root_search()
        return move


    def terminal_result(self):
        """Return the terminal reward and state reference, or None while unfinished."""
        if not self.buffer.is_terminal[self.root]:
            return None
        return float(self.buffer.reward[self.root]), int(self.buffer.state_ref[self.root])


    # ===========================================================================
    # Policy and critic targets
    # ===========================================================================

    def select_root_action(self):
        root = self.root
        self._advance_sequential_halving()
        start = int(self.buffer.action_start[root])
        active_count = self._gumbel_active_count
        if active_count <= 0:
            raise RuntimeError("Gumbel search has no active root actions")
        q_values, value_scale = self._completed_q_values()
        slots = self._gumbel_slots[:active_count]
        scores = (
            self._gumbel_scores[:active_count] + value_scale * q_values[slots - start]
        )
        return int(slots[int(np.argmax(scores))])


    def improved_policy(self):
        root = self.root
        start = int(self.buffer.action_start[root])
        n = int(self.buffer.action_count[root])
        end = start + n
        if n <= 0:
            return Policy(
                mode=th.tensor([-1], dtype=th.long),
                actions=th.empty(0, dtype=th.long),
                log_probs=th.empty(0, dtype=th.float),
                ptr=th.tensor([0, 0], dtype=th.long),
            )
        q_values, value_scale = self._completed_q_values()
        prior_probs = self.buffer.action_prior[start:end]
        logits = np.log(np.maximum(prior_probs, 1e-12))
        logits += value_scale * q_values
        logits -= float(logits.max())
        improved_probs = np.exp(logits)
        improved_probs /= max(float(improved_probs.sum()), 1e-12)

        # Dampen the actor target without changing the search policy.
        probs = prior_probs + self.improvement_step_size * (
            improved_probs - prior_probs
        )
        return Policy(
            mode=th.tensor([int(self.buffer.node_mode[root])], dtype=th.long),
            actions=th.from_numpy(self.buffer.action_code[start:end].copy()).long(),
            log_probs=th.from_numpy(probs.astype(np.float32)).log(),
            ptr=th.tensor([0, n], dtype=th.long),
        )


    def prior_quantiles(self):
        root = self.root
        if self.buffer.raw_quantiles is None:
            return float(self.buffer.raw_value[root])
        return self.buffer.raw_quantiles[root].copy()


    # ===========================================================================
    # Applying inference results
    # ===========================================================================

    def _apply_inference_result(self, node, result, release_policy_slot=True):
        """Store inference outputs and expand nonterminal nodes."""
        policy_slot = result.get("policy_slot")
        try:
            self.buffer.state_ref[node] = int(result["state_ref"])
            self.buffer.reward[node] = float(result["reward"])
            self.buffer.is_terminal[node] = bool(result["is_terminal"])
            quantiles = np.asarray(result["value"], dtype=np.float32).reshape(-1)
            # Use the upper quarter of the critic distribution for search.
            value = (
                float(quantiles[0])
                if quantiles.size == 1
                else float(quantiles[-quantiles.size // 4 :].mean())
            )
            self.buffer.raw_value[node] = value
            if self.buffer.raw_quantiles is not None:
                if quantiles.shape != (self.buffer.n_quantiles,):
                    raise ValueError("Inference quantiles do not match MCTS critic")
                self.buffer.raw_quantiles[node] = quantiles
            if self.buffer.is_terminal[node]:
                return 0.0

            result = self.server.policy_slots.read(result)

            # Inference policies arrive as CPU tensors or NumPy arrays.
            actions = np.asarray(result["policy_actions"], dtype=np.int32)
            if actions.size:
                mode = int(result["mode"])
                log_probs = np.asarray(result["policy_log_probs"], dtype=np.float32)
            else:
                mode = -1
                log_probs = np.empty(0, dtype=np.float32)
            self.buffer.expand_node(
                node,
                mode=mode,
                actions=actions,
                probs=kernels.probabilities_from_log(log_probs),
            )
            return value
        finally:
            if (
                release_policy_slot
                and policy_slot is not None
            ):
                self.server.release_policy_slots([policy_slot])


    # ===========================================================================
    # Root sequential halving
    # ===========================================================================

    def _initialize_root_search(self):
        """Choose root actions and initialize the sequential-halving budget."""
        root = self.root
        budget = self.simulation_budget
        start = int(self.buffer.action_start[root])
        n = int(self.buffer.action_count[root])
        if n <= 0:
            return

        priors = self.buffer.action_prior[start:start + n]
        prior_logits = np.log(np.maximum(priors, 1e-12))
        scores = prior_logits.astype(np.float64)
        if self.temperature > 0.0:
            scores += self.temperature * np.random.gumbel(size=n)
        n_considered = min(
            n,
            max(1, budget),
            self.gumbel_max_num_considered_actions,
        )
        chosen = np.argpartition(scores, -n_considered)[-n_considered:]
        chosen.sort()
        selected = start + chosen
        self._gumbel_active_count = n_considered
        self._gumbel_slots[:n_considered] = selected
        self._gumbel_scores[:n_considered] = scores[chosen]
        self._gumbel_baselines[:n_considered] = 0
        selected_children = self.buffer.action_child[selected]
        materialized = selected_children >= 0
        materialized_indices = np.flatnonzero(materialized)
        self._gumbel_baselines[materialized_indices] = self.buffer.simulation_visits[
            selected_children[materialized]
        ]

        self._gumbel_rounds = max(1, math.ceil(math.log2(n_considered)))
        self._gumbel_target_visits = max(
            1,
            budget // (self._gumbel_rounds * n_considered),
        )


    def _advance_sequential_halving(self):
        """Eliminate root actions when each active action has enough visits."""
        if self._gumbel_active_count <= 1:
            return
        root = self.root
        start = int(self.buffer.action_start[root])

        while self._gumbel_active_count > 1:
            active_count = self._gumbel_active_count
            active = self._gumbel_slots[:active_count]
            children = self.buffer.action_child[active]
            materialized = children >= 0
            counts = np.zeros(active.size, dtype=np.int64)
            counts[materialized] = np.maximum(
                0,
                self.buffer.simulation_visits[children[materialized]]
                - self._gumbel_baselines[:active_count][materialized],
            )
            if int(counts.min()) < self._gumbel_target_visits:
                return

            q_values, value_scale = self._completed_q_values()
            scores = (
                self._gumbel_scores[:active_count]
                + value_scale * q_values[active - start]
            )
            keep = max(1, (active.size + 1) // 2)
            winner_indices = np.argpartition(scores, -keep)[-keep:]
            winner_indices = winner_indices[np.argsort(active[winner_indices])]
            self._gumbel_slots[:keep] = active[winner_indices]
            self._gumbel_scores[:keep] = self._gumbel_scores[:active_count][
                winner_indices
            ]
            self._gumbel_baselines[:keep] = self._gumbel_baselines[:active_count][
                winner_indices
            ]
            self._gumbel_active_count = keep
            self._gumbel_target_visits += max(
                1,
                self.simulation_budget // (self._gumbel_rounds * keep),
            )


    def _completed_q_values(self):
        """Complete unvisited Q values, normalize them, and return their score scale."""
        root = self.root
        start = int(self.buffer.action_start[root])
        n = int(self.buffer.action_count[root])
        end = start + n
        children = self.buffer.action_child[start:end]
        has_child = children >= 0
        visits = np.zeros(n, dtype=np.float64)
        visits[has_child] = self.buffer.visits[children[has_child]]
        priors = self.buffer.action_prior[start:end]
        visited = visits > 0
        q_values = np.empty(n, dtype=np.float64)
        visited_children = children[visited]
        q_values[visited] = self.buffer.reward[visited_children] + self.discount * (
            self.buffer.value_sum[visited_children] / visits[visited]
        )
        total = float(visits.sum())
        prior_mass = max(float(priors[visited].sum()), 1e-12)
        weighted_q = float((priors[visited] * q_values[visited]).sum() / prior_mass)
        mixed_value = (self.buffer.raw_value[root] + total * weighted_q) / (total + 1.0)
        q_values[~visited] = mixed_value
        q_min, q_max = float(q_values.min()), float(q_values.max())
        q_values = (q_values - q_min) / max(q_max - q_min, 1e-8)
        value_scale = (
            self.gumbel_c_visit + (float(visits.max()) if visits.size else 0.0)
        ) * self.gumbel_c_scale
        return q_values, value_scale


# ===========================================================================
# Batched action requests
# ===========================================================================

def batch_action_requests(groups):
    """Gather grouped buffer actions into one contiguous request payload."""
    n_items = sum(len(action_slots) for _, action_slots in groups)
    state_refs = np.empty(n_items, dtype=np.int64)
    modes = np.empty(n_items, dtype=np.int64)
    codes = np.empty(n_items, dtype=np.int64)
    offset = 0
    for tree, action_slots in groups:
        action_slots = np.asarray(action_slots, dtype=np.int64)
        end = offset + action_slots.size
        buffer = tree.buffer
        parents = buffer.action_parent[action_slots]
        state_refs[offset:end] = buffer.state_ref[parents]
        modes[offset:end] = buffer.node_mode[parents]
        codes[offset:end] = buffer.action_code[action_slots]
        offset = end

    return state_refs, Action(
        mode=th.from_numpy(modes),
        code=th.from_numpy(codes),
    )
