"""Numba-compatible PPO sampling and return-estimation kernels."""

import math

import numpy as np
from numba import njit


# ===========================================================================
# Policy sampling
# ===========================================================================

@njit(cache=True)
def sample_shared_policies(
    action_slots,
    log_prob_slots,
    slots,
    offsets,
    lengths,
    uniforms,
    sample_actions=True,
):
    """Sample or greedily select variable-length policies without temporary arrays."""
    n = slots.size
    codes = np.empty(n, dtype=np.int64)
    log_probs = np.empty(n, dtype=np.float64)

    for i in range(n):
        slot = slots[i]
        offset = offsets[i]
        length = lengths[i]
        total = 0.0
        for j in range(length):
            total += math.exp(log_prob_slots[slot, offset + j])

        if sample_actions:
            threshold = uniforms[i] * total
            cumulative = 0.0
            selected = length - 1
            for j in range(length):
                cumulative += math.exp(log_prob_slots[slot, offset + j])
                if threshold < cumulative:
                    selected = j
                    break
        else:
            selected = 0
            for j in range(1, length):
                if log_prob_slots[slot, offset + j] > log_prob_slots[slot, offset + selected]:
                    selected = j

        codes[i] = action_slots[slot, offset + selected]
        log_probs[i] = log_prob_slots[slot, offset + selected] - math.log(total)

    return codes, log_probs


# ===========================================================================
# Return estimation
# ===========================================================================

@njit(cache=True)
def monte_carlo_returns(rewards, values, dones, bootstrap_value, gamma):
    n = rewards.size
    returns = rewards.copy()
    advantages = rewards.copy()
    running = 0.0 if dones[n - 1] else bootstrap_value

    for i in range(n - 1, -1, -1):
        running = rewards[i] + gamma * running
        returns[i] = running
        advantages[i] = running - values[i]

    return returns, advantages


@njit(cache=True)
def gae_returns(rewards, values, dones, bootstrap_value, gamma, gae_lambda):
    n = rewards.size
    returns = rewards.copy()
    advantages = rewards.copy()
    running_advantage = 0.0
    next_value = bootstrap_value

    for i in range(n - 1, -1, -1):
        nonterminal = 0.0 if dones[i] else 1.0
        delta = rewards[i] + gamma * next_value * nonterminal - values[i]
        running_advantage = delta + gamma * gae_lambda * nonterminal * running_advantage
        advantages[i] = running_advantage
        returns[i] = running_advantage + values[i]
        next_value = values[i]

    return returns, advantages
