"""Numba-compatible array kernels for MCTS selection, backup, and submission."""

import math

import numpy as np
from numba import njit


# ===========================================================================
# Simulation selection
# ===========================================================================

@njit(cache=True)
def _mixed_q_stats(
    node,
    discount,
    raw_value_arr,
    action_start_arr,
    action_count_arr,
    action_child_arr,
    action_prior_arr,
    visits_arr,
    value_sum_arr,
    reward_arr,
):
    start = action_start_arr[node]
    n = action_count_arr[node]
    total_visits = 0.0
    prior_mass = 0.0
    weighted_q = 0.0
    visited_minimum = math.inf
    visited_maximum = -math.inf
    max_visits = 0
    for offset in range(n):
        slot = start + offset
        child = action_child_arr[slot]
        if child >= 0 and visits_arr[child] > 0:
            q = reward_arr[child] + discount * value_sum_arr[child] / visits_arr[child]
            total_visits += visits_arr[child]
            prior_mass += action_prior_arr[slot]
            weighted_q += action_prior_arr[slot] * q
            if q < visited_minimum:
                visited_minimum = q
            if q > visited_maximum:
                visited_maximum = q
            if visits_arr[child] > max_visits:
                max_visits = visits_arr[child]
    if prior_mass > 0.0:
        weighted_q /= prior_mass
    else:
        weighted_q = raw_value_arr[node]
    mixed = (raw_value_arr[node] + total_visits * weighted_q) / (total_visits + 1.0)
    minimum = mixed
    maximum = mixed
    if visited_minimum < minimum:
        minimum = visited_minimum
    if visited_maximum > maximum:
        maximum = visited_maximum
    return mixed, minimum, maximum, max_visits


@njit(cache=True)
def _normalized_q_value(
    child,
    mixed_q,
    min_q,
    q_scale,
    discount,
    virtual_loss,
    visits_arr,
    value_sum_arr,
    virtual_visits_arr,
    reward_arr,
):
    """Complete and normalize one Q value, then account for pending simulations."""
    q = mixed_q
    child_visits = 0
    if child >= 0 and visits_arr[child] > 0:
        q = reward_arr[child] + discount * value_sum_arr[child] / visits_arr[child]
    q = (q - min_q) / q_scale
    if child >= 0:
        child_visits = visits_arr[child] + virtual_visits_arr[child]
        if child_visits > 0:
            q -= virtual_loss * virtual_visits_arr[child] / child_visits
    return q, child_visits


@njit(cache=True)
def best_action(
    node,
    root,
    gumbel_c_visit,
    gumbel_c_scale,
    gumbel_target_visits,
    discount,
    raw_value_arr,
    action_start_arr,
    action_count_arr,
    action_child_arr,
    action_prior_arr,
    action_pending_arr,
    root_action_slots,
    root_gumbel_scores,
    root_gumbel_baselines,
    root_active_count,
    visits_arr,
    value_sum_arr,
    simulation_visits_arr,
    virtual_visits_arr,
    reward_arr,
    virtual_loss,
):
    n = action_count_arr[node]
    if n <= 0:
        return -1

    start = action_start_arr[node]
    mixed_q, min_q, max_q, max_child_visits = _mixed_q_stats(
        node, discount, raw_value_arr, action_start_arr, action_count_arr,
        action_child_arr, action_prior_arr, visits_arr, value_sum_arr, reward_arr,
    )
    q_scale = max(max_q - min_q, 1e-8)
    value_scale = (gumbel_c_visit + max_child_visits) * gumbel_c_scale

    # At the root, prioritize the fewest visits, then the highest Gumbel score.
    if node == root:
        minimum = math.inf
        best_slot = -1
        best_score = -math.inf
        for active_idx in range(root_active_count):
            slot = root_action_slots[active_idx]
            if action_pending_arr[slot]:
                continue
            child = action_child_arr[slot]
            count = 0
            if child >= 0:
                count = (
                    simulation_visits_arr[child]
                    + virtual_visits_arr[child]
                    - root_gumbel_baselines[active_idx]
                )
            if root_active_count > 1 and count >= gumbel_target_visits:
                continue
            if count > minimum:
                continue
            if count < minimum:
                minimum = count
                best_slot = -1
                best_score = -math.inf
            q, _ = _normalized_q_value(
                child, mixed_q, min_q, q_scale, discount, virtual_loss,
                visits_arr, value_sum_arr, virtual_visits_arr, reward_arr,
            )
            score = root_gumbel_scores[active_idx] + value_scale * q
            if score > best_score:
                best_score = score
                best_slot = slot
        return best_slot

    # Interior nodes track the improved policy through empirical visit fractions.
    max_logit = -math.inf
    total_visits = 0
    for offset in range(n):
        slot = start + offset
        if action_pending_arr[slot]:
            continue
        q, child_visits = _normalized_q_value(
            action_child_arr[slot], mixed_q, min_q, q_scale, discount, virtual_loss,
            visits_arr, value_sum_arr, virtual_visits_arr, reward_arr,
        )
        total_visits += child_visits
        logit = math.log(max(action_prior_arr[slot], 1e-12)) + value_scale * q
        if logit > max_logit:
            max_logit = logit

    normalizer = 0.0
    for offset in range(n):
        slot = start + offset
        if action_pending_arr[slot]:
            continue
        q, _ = _normalized_q_value(
            action_child_arr[slot], mixed_q, min_q, q_scale, discount, virtual_loss,
            visits_arr, value_sum_arr, virtual_visits_arr, reward_arr,
        )
        normalizer += math.exp(
            math.log(max(action_prior_arr[slot], 1e-12)) + value_scale * q - max_logit
        )

    best_slot = -1
    best_score = -math.inf
    for offset in range(n):
        slot = start + offset
        if action_pending_arr[slot]:
            continue
        q, child_visits = _normalized_q_value(
            action_child_arr[slot], mixed_q, min_q, q_scale, discount, virtual_loss,
            visits_arr, value_sum_arr, virtual_visits_arr, reward_arr,
        )
        probability = math.exp(
            math.log(max(action_prior_arr[slot], 1e-12)) + value_scale * q - max_logit
        ) / max(normalizer, 1e-12)
        score = probability - child_visits / (1.0 + total_visits)
        if score > best_score:
            best_score = score
            best_slot = slot
    return best_slot


@njit(cache=True)
def select_leaf(
    root,
    gumbel_c_visit,
    gumbel_c_scale,
    gumbel_target_visits,
    discount,
    raw_value_arr,
    parent_arr,
    is_expanded_arr,
    is_terminal_arr,
    visits_arr,
    value_sum_arr,
    simulation_visits_arr,
    virtual_visits_arr,
    reward_arr,
    action_start_arr,
    action_count_arr,
    action_child_arr,
    action_prior_arr,
    action_pending_arr,
    root_action_slots,
    root_gumbel_scores,
    root_gumbel_baselines,
    root_active_count,
    virtual_loss,
):
    node = root
    while is_expanded_arr[node] and not is_terminal_arr[node]:
        action = best_action(
            node,
            root,
            gumbel_c_visit,
            gumbel_c_scale,
            gumbel_target_visits,
            discount,
            raw_value_arr,
            action_start_arr,
            action_count_arr,
            action_child_arr,
            action_prior_arr,
            action_pending_arr,
            root_action_slots,
            root_gumbel_scores,
            root_gumbel_baselines,
            root_active_count,
            visits_arr,
            value_sum_arr,
            simulation_visits_arr,
            virtual_visits_arr,
            reward_arr,
            virtual_loss,
        )
        if action < 0:
            return 0, node

        child = action_child_arr[action]
        if child < 0:
            ancestor = node
            while True:
                virtual_visits_arr[ancestor] += 1
                if ancestor == root:
                    break
                ancestor = parent_arr[ancestor]
            return 1, action

        node = child

    if is_terminal_arr[node]:
        return 2, node
    return 0, node


# ===========================================================================
# Simulation backups
# ===========================================================================

@njit(cache=True)
def backup_to_root(
    node,
    leaf_value,
    discount,
    parent_arr,
    reward_arr,
    visits_arr,
    value_sum_arr,
    simulation_visits_arr,
):
    value = leaf_value
    while node >= 0:
        visits_arr[node] += 1
        value_sum_arr[node] += value
        simulation_visits_arr[node] += 1
        parent = parent_arr[node]
        if parent >= 0:
            value = reward_arr[node] + discount * value
        node = parent


@njit(cache=True)
def complete_backups(
    parents,
    leaves,
    leaf_values,
    discount,
    parent_arr,
    reward_arr,
    visits_arr,
    value_sum_arr,
    simulation_visits_arr,
    virtual_visits_arr,
):
    """Apply completed simulations in order with one Python-to-Numba crossing."""
    ok = True
    for i in range(leaves.size):
        # Pending simulations charged virtual visits to the parent and its ancestors.
        ancestor = parents[i]
        while ancestor >= 0:
            virtual_visits_arr[ancestor] -= 1
            if virtual_visits_arr[ancestor] < 0:
                ok = False
            ancestor = parent_arr[ancestor]
        backup_to_root(
            leaves[i],
            leaf_values[i],
            discount,
            parent_arr,
            reward_arr,
            visits_arr,
            value_sum_arr,
            simulation_visits_arr,
        )
    return ok


# ===========================================================================
# Buffer compaction and policy initialization
# ===========================================================================

@njit(cache=True)
def mark_retained_subtree(root, n_nodes, parent_arr, retained_arr):
    """Mark descendants of root using the buffer's topological node order."""
    for node in range(n_nodes):
        retained_arr[node] = False
    retained_arr[root] = True
    for node in range(root + 1, n_nodes):
        parent = parent_arr[node]
        retained_arr[node] = parent >= 0 and retained_arr[parent]


@njit(cache=True)
def probabilities_from_log(log_probs):
    """Exponentiate normalized log-probabilities with a drift safeguard."""
    probabilities = np.empty(log_probs.size, dtype=np.float64)
    if log_probs.size == 0:
        return probabilities

    total = 0.0
    for i in range(log_probs.size):
        probability = math.exp(log_probs[i])
        probabilities[i] = probability
        total += probability

    if total <= 0.0 or not math.isfinite(total):
        probabilities[:] = 1.0 / log_probs.size
    else:
        probabilities /= total
    return probabilities


@njit(cache=True)
def write_action_block(
    node,
    start,
    actions,
    probabilities,
    action_parent_arr,
    action_child_arr,
    action_code_arr,
    action_prior_arr,
    action_pending_arr,
):
    """Populate a contiguous action block in one compiled pass."""
    for offset in range(actions.size):
        slot = start + offset
        action_parent_arr[slot] = node
        action_child_arr[slot] = -1
        action_code_arr[slot] = actions[offset]
        action_prior_arr[slot] = probabilities[offset]
        action_pending_arr[slot] = False


# ===========================================================================
# Simulation submissions
# ===========================================================================

@njit(cache=True)
def fill_submissions(
    root,
    gumbel_c_visit,
    gumbel_c_scale,
    gumbel_target_visits,
    pending_count,
    completed,
    n_simulations,
    max_in_flight,
    discount,
    virtual_loss,
    submission_buffer,
    parent_arr,
    is_expanded_arr,
    is_terminal_arr,
    visits_arr,
    value_sum_arr,
    simulation_visits_arr,
    virtual_visits_arr,
    reward_arr,
    raw_value_arr,
    action_start_arr,
    action_count_arr,
    action_child_arr,
    action_prior_arr,
    action_pending_arr,
    root_action_slots,
    root_gumbel_scores,
    root_gumbel_baselines,
    root_active_count,
):
    n_submissions = 0
    completed_now = 0

    while (
        pending_count + n_submissions < max_in_flight
        and completed + completed_now + pending_count + n_submissions < n_simulations
    ):
        kind, item = select_leaf(
            root,
            gumbel_c_visit,
            gumbel_c_scale,
            gumbel_target_visits,
            discount,
            raw_value_arr,
            parent_arr,
            is_expanded_arr,
            is_terminal_arr,
            visits_arr,
            value_sum_arr,
            simulation_visits_arr,
            virtual_visits_arr,
            reward_arr,
            action_start_arr,
            action_count_arr,
            action_child_arr,
            action_prior_arr,
            action_pending_arr,
            root_action_slots,
            root_gumbel_scores,
            root_gumbel_baselines,
            root_active_count,
            virtual_loss,
        )
        if kind == 2:
            backup_to_root(
                item,
                0.0,
                discount,
                parent_arr,
                reward_arr,
                visits_arr,
                value_sum_arr,
                simulation_visits_arr,
            )
            completed_now += 1
            continue

        if kind != 1:
            break

        action_pending_arr[item] = True
        submission_buffer[n_submissions] = item
        n_submissions += 1

    return completed_now, n_submissions
