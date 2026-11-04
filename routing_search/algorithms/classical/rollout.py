"""Batched evaluation of random, mutated, or recombined action sequences."""

from dataclasses import dataclass

import numpy as np
import torch as th

from routing_search.runtime.types import Action


# ===========================================================================
# Candidate state
# ===========================================================================

@dataclass
class Candidate:
    """An evaluated candidate and its recorded (mode, action code) decisions."""

    instance_id: int
    sequence: list[tuple[int, int]]
    state_ref: int | None = None
    episode_return: float = 0.0
    done: bool = False


# ===========================================================================
# Population evaluation
# ===========================================================================

def evaluate_population(
    instance_ids,
    server,
    incumbent_sequences,
    strategy,
    mutation_rate,
    random_fraction,
    seed,
    sequences=None,
):
    """Evaluate candidates, leaving their final-state references live for logging."""
    rng = np.random.default_rng(seed)
    instance_ids = [int(instance_id) for instance_id in instance_ids]
    population_size = len(instance_ids)
    if strategy == "genetic" and sequences is None:
        sequences = [None] * population_size

    candidates = [
        Candidate(instance_id=instance_id, sequence=[]) for instance_id in instance_ids
    ]
    if strategy == "random":
        random_candidates = np.ones(population_size, dtype=np.bool_)
    elif strategy == "genetic":
        random_candidates = np.asarray(
            [sequence is None for sequence in sequences],
            dtype=np.bool_,
        )
    else:
        random_candidates = rng.random(population_size) < random_fraction

    next_request_id = 0
    initial_request_ids = list(
        range(next_request_id, next_request_id + population_size)
    )
    next_request_id += population_size
    server.enqueue_init_requests(initial_request_ids, instance_ids=instance_ids)
    pending_requests = {
        request_id: index for index, request_id in enumerate(initial_request_ids)
    }

    # Consume each batch immediately so shared policies can be reused.
    while pending_requests:
        results = server.get_ready_results(
            pending_requests, wait_timeout_s=30.0, min_results=1,
        )
        next_steps = []
        previous_state_refs = []
        for request_id, result in results.items():
            candidate_index = pending_requests.pop(request_id)
            candidate = candidates[candidate_index]
            if candidate.state_ref is not None:
                previous_state_refs.append(candidate.state_ref)
                candidate.episode_return += float(result["reward"])
            elif result["is_terminal"]:
                candidate.episode_return = float(result["reward"])
            candidate.state_ref = int(result["state_ref"])
            candidate.done = bool(result["is_terminal"])
            if candidate.done:
                server.release_policy_slots([result["policy_slot"]])
                continue

            mutate = bool(
                random_candidates[candidate_index] or rng.random() < mutation_rate
            )
            sequence = (
                sequences[candidate_index]
                if sequences is not None
                else incumbent_sequences[candidate.instance_id]
            )
            try:
                mode, action_code = _choose_action(
                    server.policy_slots.read(result), candidate, sequence,
                    len(candidate.sequence), mutate or sequence is None, rng,
                )
            finally:
                server.release_policy_slots([result["policy_slot"]])
            next_steps.append((candidate_index, candidate.state_ref, mode, action_code))

        # Free previous states before another evaluation can allocate their successors.
        if previous_state_refs:
            server.release(previous_state_refs)
        if not next_steps:
            continue

        step_request_ids = list(
            range(next_request_id, next_request_id + len(next_steps))
        )
        next_request_id += len(next_steps)
        server.enqueue_step_requests(
            step_request_ids,
            [state_ref for _, state_ref, _, _ in next_steps],
            Action(
                mode=th.tensor([mode for _, _, mode, _ in next_steps], dtype=th.long),
                code=th.tensor(
                    [action_code for _, _, _, action_code in next_steps], dtype=th.long
                ),
            ),
        )
        for request_id, (candidate_index, _, _, _) in zip(step_request_ids, next_steps):
            pending_requests[request_id] = candidate_index

    return candidates


# ===========================================================================
# Action selection
# ===========================================================================

def _choose_action(result, candidate, sequence, step_index, mutate, rng):
    actions = result["policy_actions"]
    mode = int(result["mode"])
    inherited_action = (
        sequence[step_index]
        if sequence is not None and step_index < len(sequence)
        else None
    )
    # Replay a legal inherited decision; otherwise explore uniformly.
    if (
        inherited_action is not None
        and not mutate
        and inherited_action[0] == mode
        and np.any(actions == inherited_action[1])
    ):
        action_code = int(inherited_action[1])
    else:
        action_code = int(actions[rng.integers(actions.size)])

    candidate.sequence.append((mode, action_code))
    return mode, action_code
