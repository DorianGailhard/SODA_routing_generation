"""Batched PPO trajectory collection and behavior-policy sampling."""

import numpy as np
import torch as th

from routing_search.runtime.types import Action

from . import kernels
from .targets import PPOTargets, trajectory_targets


# ===========================================================================
# PPO episode
# ===========================================================================

class _PPOEpisode:
    def __init__(self, instance_id, result):
        self.instance_id = instance_id
        self.result = result
        self.state_refs = []
        self.transitions = []
        self.episode_return = 0.0
        self.pending = None
        self.done = bool(result["is_terminal"])
        if self.done:
            self.episode_return = float(result["reward"])
        self.final_state_ref = result["state_ref"] if self.done else None


    def record_step(self, result, collect_training_data):
        """Record one completed transition and return its previous state reference."""
        state_ref, action_code, behavior_log_prob, value = self.pending
        self.pending = None
        reward = float(result["reward"])
        if collect_training_data:
            self.state_refs.append(state_ref)
            self.transitions.append({
                "action": action_code,
                "behavior_log_prob": behavior_log_prob,
                "value": value,
                "reward": reward,
                "done": bool(result["is_terminal"]),
            })
        self.episode_return += reward
        self.result = result
        self.done = bool(result["is_terminal"])
        if self.done:
            self.final_state_ref = result["state_ref"]
        return state_ref


# ===========================================================================
# Policy sampling
# ===========================================================================

def _sample_step_actions(server, episodes, rng, sample_actions=True):
    """Select actions directly from shared policies for training or validation."""
    n_episodes = len(episodes)
    modes = np.empty(n_episodes, dtype=np.int64)
    values = np.empty(n_episodes, dtype=np.float64)
    policy_slots = np.empty(n_episodes, dtype=np.int64)
    policy_offsets = np.empty(n_episodes, dtype=np.int64)
    policy_lengths = np.empty(n_episodes, dtype=np.int64)
    for index, episode in enumerate(episodes):
        result = episode.result
        modes[index] = int(result["mode"])
        values[index] = float(result["value"].item())
        policy_slots[index] = int(result["policy_slot"])
        policy_offsets[index] = int(result["policy_offset"])
        policy_lengths[index] = int(result["policy_len"])

    try:
        codes, log_probs = kernels.sample_shared_policies(
            server.policy_slots.action_array,
            server.policy_slots.log_prob_array,
            policy_slots,
            policy_offsets,
            policy_lengths,
            rng.random(n_episodes) if sample_actions else np.zeros(n_episodes),
            sample_actions,
        )
    finally:
        server.release_policy_slots(policy_slots.tolist())

    return (
        Action(mode=th.from_numpy(modes).long(), code=th.from_numpy(codes).long()),
        codes.tolist(),
        log_probs.tolist(),
        values.tolist(),
    )


# ===========================================================================
# Worker scheduling
# ===========================================================================

def collect_worker(
    worker_instance_ids,
    server,
    cfg,
    worker_id=0,
    sample_actions=True,
    collect_training_data=True,
):
    worker_instance_ids = [int(value) for value in worker_instance_ids]
    n_trajectories = len(worker_instance_ids)
    gamma = cfg.env.parameters.discount
    gae_lambda = cfg.algo.parameters.gae_lambda
    estimator = cfg.algo.parameters.return_estimator
    seed = np.random.SeedSequence([int(th.initial_seed()), int(worker_id)])
    rng = np.random.default_rng(seed)

    training_state_refs = []
    targets = []
    req_counter = n_trajectories
    req_ids = [(int(worker_id), index + 1) for index in range(n_trajectories)]
    server.enqueue_init_requests(req_ids, worker_instance_ids)
    episodes = [None] * n_trajectories
    pending = {request_id: index for index, request_id in enumerate(req_ids)}

    # Consume each batch immediately so shared policies can be reused.
    while pending:
        results = server.get_ready_results(
            pending, wait_timeout_s=30.0, min_results=1,
        )
        ready_indices = []
        old_refs = []
        for request_id, result in results.items():
            index = pending.pop(request_id)
            episode = episodes[index]
            if episode is None:
                episode = _PPOEpisode(worker_instance_ids[index], result)
                episodes[index] = episode
            else:
                state_ref = episode.record_step(result, collect_training_data)
                if not collect_training_data:
                    old_refs.append(state_ref)
            if episode.done:
                server.release_policy_slots([result["policy_slot"]])
            else:
                ready_indices.append(index)
        if old_refs:
            server.release(old_refs)

        if ready_indices:
            ready_episodes = [episodes[index] for index in ready_indices]
            actions, action_codes, behavior_log_probs, values = _sample_step_actions(
                server,
                ready_episodes,
                rng,
                sample_actions=sample_actions,
            )
            state_refs = [episode.result["state_ref"] for episode in ready_episodes]
            step_req_ids = [
                (int(worker_id), req_counter + index + 1)
                for index in range(len(ready_episodes))
            ]
            req_counter += len(ready_episodes)
            server.enqueue_step_requests(
                step_req_ids,
                state_refs,
                actions,
            )
            for idx, (episode, req_id) in enumerate(zip(ready_episodes, step_req_ids)):
                episode.pending = (
                    state_refs[idx],
                    action_codes[idx],
                    behavior_log_probs[idx],
                    values[idx],
                )
                pending[req_id] = ready_indices[idx]

    best_episodes = {}
    for episode in episodes:
        instance_id = episode.instance_id
        previous = best_episodes.get(instance_id)
        if previous is None or episode.episode_return > previous.episode_return:
            best_episodes[instance_id] = episode
    server.release(
        [
            episode.final_state_ref
            for episode in episodes
            if best_episodes.get(episode.instance_id) is not episode
            and episode.final_state_ref is not None
        ]
    )

    returns = {}
    for episode in episodes:
        training_state_refs.extend(episode.state_refs)
        returns.setdefault(episode.instance_id, []).append(episode.episode_return)
        if collect_training_data and episode.transitions:
            targets.append(trajectory_targets(
                episode.transitions,
                gamma,
                gae_lambda,
                estimator,
            ))

    return (
        training_state_refs,
        PPOTargets.batch(targets) if targets else None,
        returns,
        {
            instance_id: (episode.episode_return, episode.final_state_ref)
            for instance_id, episode in best_episodes.items()
        },
    )
