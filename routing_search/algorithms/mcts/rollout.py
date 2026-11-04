"""Scheduled multi-episode MCTS rollouts and trajectory targets."""

import math

import numpy as np
import torch as th

from routing_search.runtime.types import Policy

from .targets import MCTSTargets, _damped_return_target
from .tree import MCTSSearchTree, batch_action_requests


# ===========================================================================
# Search budgets
# ===========================================================================

def max_in_flight_for(params, n_simulations):
    fraction = float(params.max_in_flight_fraction)
    n_simulations = int(n_simulations)
    if fraction == 0.0:
        return 1
    return min(n_simulations, max(1, math.ceil(fraction * n_simulations)))


# ===========================================================================
# MCTS episode
# ===========================================================================

class _MCTSEpisode:
    def __init__(
        self,
        n_simulations,
        server,
        cfg,
        temperature,
        max_policy_actions,
        critic_step_size=None,
    ):
        self.n_simulations = n_simulations
        self.server = server
        self.params = cfg.algo.parameters
        self.discount = float(cfg.env.parameters.discount)
        self.temperature = float(temperature)
        self.max_policy_actions = max_policy_actions
        self.critic_step_size = critic_step_size

        self.trajectory = []
        self.trajectory_rewards = []
        self.trajectory_prior_values = []
        self.trajectory_stored_refs = []
        self.final_return = None
        self.final_state_ref = None
        self.search = None
        self.done = False


    # ===========================================================================
    # Root and search lifecycle
    # ===========================================================================

    def start(self, init_result):
        self.search = MCTSSearchTree(
            server=self.server,
            params=self.params,
            n_simulations=self.n_simulations,
            max_policy_actions=self.max_policy_actions,
            temperature=self.temperature,
            max_in_flight=max_in_flight_for(self.params, self.n_simulations),
            virtual_loss=self.params.virtual_loss,
            discount=self.discount,
        )
        self.search.start_root(init_result)
        self._finish_if_terminal()


    def record_move(self, stored_ref):
        policy, reward, prior_value = self.search.advance_root()
        self.trajectory_stored_refs.append(stored_ref)
        self.trajectory.append(policy)
        self.trajectory_rewards.append(reward)
        self.trajectory_prior_values.append(prior_value)
        self._finish_if_terminal()


    # ===========================================================================
    # Terminal handling and training targets
    # ===========================================================================

    def _finish_if_terminal(self):
        result = self.search.terminal_result()
        if result is not None:
            self.final_return, self.final_state_ref = result
            self.done = True


    def build_training_data(self):
        if not self.trajectory:
            return [], None

        episode_return = self.final_return
        target_values = []
        improvement_step_size = (
            float(getattr(self.params.gumbel, "improvement_step_size", 1.0))
            if self.critic_step_size is None
            else float(self.critic_step_size)
        )

        for reward, prior_value in zip(
            reversed(self.trajectory_rewards),
            reversed(self.trajectory_prior_values),
        ):
            episode_return = reward + self.discount * episode_return
            target_value = _damped_return_target(
                prior_value,
                episode_return,
                improvement_step_size,
            )
            target_values.append(target_value)

        policy = Policy.batch(list(reversed(self.trajectory)))
        targets = MCTSTargets(
            returns=th.from_numpy(np.asarray(target_values, dtype=np.float32)),
            policy_batch=policy.batch_ids(),
            policy_actions=policy.actions,
            policy_probs=policy.probs,
        )
        return list(reversed(self.trajectory_stored_refs)), targets


# ===========================================================================
# Worker scheduling
# ===========================================================================

def collect_worker(
    worker_instance_ids,
    n_simulations,
    server,
    cfg,
    max_policy_actions,
    temperature=None,
    collect_training_data=True,
    critic_step_size=None,
):
    worker_instance_ids = [int(value) for value in worker_instance_ids]
    temperature = (
        cfg.algo.parameters.gumbel.scale if temperature is None else temperature
    )
    worker_stored_refs = []
    worker_target_batches = []
    worker_returns = {}
    best_candidates = {}
    active = []
    pending_owner = {}
    pending_storage = {}
    deferred_release_refs = []
    next_local_req_id = 0
    result_batch_size = max(1, math.ceil(
        int(cfg.training.collection_batch_size_per_gpu)
        / max(1, int(cfg.algo.parameters.cpu_workers))
    ))


    def make_req_ids(n_requests):
        nonlocal next_local_req_id
        req_ids = range(next_local_req_id, next_local_req_id + n_requests)
        next_local_req_id += n_requests
        return req_ids


    def complete_stored_moves(wait_timeout_s=0.0):
        if not pending_storage:
            return
        completed = server.poll_store_states(
            pending_storage,
            timeout=wait_timeout_s,
        )
        for handle, stored_refs in completed.items():
            episodes = pending_storage.pop(handle)
            if len(stored_refs) != len(episodes):
                raise RuntimeError(
                    "Stored MCTS search-state count mismatch: "
                    f"expected {len(episodes)}, got {len(stored_refs)}"
                )
            for episode, stored_ref in zip(episodes, stored_refs):
                episode.record_move(stored_ref)

    # All assigned trajectories start together; no refill queue is needed.
    init_requests = make_req_ids(len(worker_instance_ids))
    server.enqueue_init_requests(init_requests, worker_instance_ids)
    pending_init = dict(zip(init_requests, worker_instance_ids))
    initialized = {}
    while pending_init:
        results = server.get_ready_results(
            pending_init, wait_timeout_s=0.02, min_results=1,
        )
        for request, result in results.items():
            episode = _MCTSEpisode(
                n_simulations, server, cfg, temperature,
                max_policy_actions, critic_step_size,
            )
            episode.instance_id = pending_init.pop(request)
            episode.start(result)
            initialized[request] = episode
        # Policies are copied into the trees, so later init batches can reuse their slots.
        server.flush_policy_slots()
    active = [initialized.pop(request) for request in init_requests]

    while active:
        complete_stored_moves()

        # Store selected roots and reroot episodes whose chosen child is ready.
        store_episodes = []
        move_state_refs = []
        refs_to_release = []
        for episode in active:
            request = episode.search.prepare_move_storage()
            if request is not None:
                state_ref, released = request
                store_episodes.append(episode)
                move_state_refs.append(state_ref)
                refs_to_release.extend(released)
        if store_episodes:
            handle = server.enqueue_store_states(move_state_refs, refs_to_release)
            pending_storage[handle] = store_episodes

        finished = [episode for episode in active if episode.done]
        if finished:
            active = [episode for episode in active if not episode.done]
            for episode in finished:
                worker_returns.setdefault(episode.instance_id, []).append(
                    episode.final_return
                )
                if collect_training_data:
                    stored_refs, targets = episode.build_training_data()
                    worker_stored_refs.extend(stored_refs)
                    if targets is not None:
                        worker_target_batches.append(targets)
                current_best = best_candidates.get(episode.instance_id)
                if current_best is None or episode.final_return > current_best[0]:
                    if current_best is not None:
                        deferred_release_refs.append(current_best[1])
                    best_candidates[episode.instance_id] = (
                        episode.final_return,
                        episode.final_state_ref,
                    )
                else:
                    deferred_release_refs.append(episode.final_state_ref)
            if len(deferred_release_refs) >= 256:
                server.release_async(deferred_release_refs)
                deferred_release_refs.clear()
            continue

        # Select moves for searches that just finished. Missing selected-child
        # states are submitted below with the regular expansion burst.
        submission_groups = []
        for episode in active:
            if episode.search.ready_to_select_move():
                action_slot = episode.search.select_move()
                if action_slot is not None:
                    submission_groups.append((episode, (action_slot,)))
        selected_group_count = len(submission_groups)

        # Collect one expansion burst across all active trees managed by this worker.
        for episode in active:
            submissions = episode.search.collect_simulations()
            if len(submissions):
                submission_groups.append((episode, submissions))

        if submission_groups:
            state_refs, actions = batch_action_requests([
                (episode.search, slots) for episode, slots in submission_groups
            ])

            req_ids = make_req_ids(actions.mode.numel())
            server.enqueue_step_requests(req_ids, state_refs, actions)

            offset = 0
            for group_index, (episode, submissions) in enumerate(submission_groups):
                is_simulation = group_index >= selected_group_count
                end = offset + len(submissions)
                for req_id, submission in zip(req_ids[offset:end], submissions):
                    pending_owner[req_id] = (
                        episode,
                        int(submission),
                        is_simulation,
                    )
                offset = end
            continue

        # No local work is available, so wait for at least a few GPU results.
        if not pending_owner:
            if pending_storage:
                complete_stored_moves(wait_timeout_s=0.01)
            continue

        result_wait_s = cfg.algo.parameters.result_wait_timeout_ms / 1000.0
        if pending_storage:
            result_wait_s = min(
                result_wait_s,
                cfg.algo.parameters.timeout_ms / 1000.0,
            )
        ready_results = server.get_ready_results(
            pending_owner,
            wait_timeout_s=result_wait_s,
            min_results=min(result_batch_size, len(pending_owner)),
        )
        by_episode = {}
        for req_id, result in ready_results.items():
            episode, action_slot, is_simulation = pending_owner.pop(req_id)
            if is_simulation:
                by_episode.setdefault(episode, []).append((action_slot, result))
            else:
                episode.search.complete_selected_action(
                    action_slot, result
                )

        for episode, results in by_episode.items():
            episode.search.complete_simulations(results)
        if ready_results:
            server.flush_policy_slots()

    if deferred_release_refs:
        server.release_async(deferred_release_refs)

    # Passing one packed target batch through multiprocessing is much cheaper
    # than pickling one Python object (and several lists) per searched state.
    packed_targets = (
        MCTSTargets.batch(worker_target_batches) if worker_target_batches else None
    )

    return (
        worker_stored_refs,
        packed_targets,
        worker_returns,
        best_candidates,
    )
