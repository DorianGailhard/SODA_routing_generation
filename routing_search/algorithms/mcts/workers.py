"""MCTS worker processes and shared-memory request orchestration."""

import multiprocessing as mp
import os
import queue
import time
import traceback

import numpy as np
import torch as th

from routing_search.runtime.shared_memory import (
    SharedPolicySlots,
    SharedRequestSlots,
    SharedResultDispatcher,
    SharedResultSlots,
)
from routing_search.runtime.workers import (
    ServerProxy,
    _balanced_worker_instances,
    _complete_pending_stores,
    _pin_worker,
    _raise_if_worker_failed,
    _seed_worker_rng,
    _service_worker_commands,
    _service_worker_requests,
    _worker_failure_message,
)

from .rollout import collect_worker, max_in_flight_for
from .targets import MCTSTargets


# ===========================================================================
# Parent process orchestration
# ===========================================================================

def collect_data_multiprocessing(
    trainer,
    n_workers,
    temperature,
    worker_collect_fn=collect_worker,
    critic_step_size=None,
    instance_ids=None,
):
    # CUDA contexts must not be inherited by forked worker processes.
    ctx = mp.get_context("spawn")
    server = trainer.server
    n_instances = len(trainer.context)
    collect_training_data = instance_ids is None
    if collect_training_data:
        remainder = int(trainer.cfg.algo.parameters.n_trajectories) % n_instances
        worker_instance_ids = _balanced_worker_instances(
            int(trainer.cfg.algo.parameters.n_trajectories),
            n_workers,
            n_instances,
            instance_offset=int(trainer.rank) * remainder,
        )
    else:
        worker_instance_ids = [
            list(instance_ids[worker::n_workers]) for worker in range(n_workers)
        ]
    params = trainer.cfg.algo.parameters
    n_simulations = int(
        params.n_simulations if collect_training_data else params.n_simulations_test
    )
    command_q = ctx.Queue()
    request_q = ctx.Queue()
    request_free_queues = [ctx.Queue() for _ in range(n_workers)]
    result_q = ctx.Queue()
    response_queues = [ctx.Queue() for _ in range(n_workers)]
    delivery_queues = [ctx.Queue() for _ in range(n_workers)]
    max_policy_actions = trainer.env.max_policy_actions(trainer.context)
    request_slots, result_slots, policy_slots = _make_shared_slots(
        ctx, trainer.cfg, worker_instance_ids, max_policy_actions, n_simulations,
    )
    for free_q in request_free_queues:
        for slot in range(request_slots.n_slots_per_worker):
            free_q.put(slot)

    parent_affinity = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    )
    base_seed = int(th.initial_seed()) + int(getattr(trainer, "step", 0)) * 1_000_003
    processes = []
    dispatcher = SharedResultDispatcher(
        delivery_queues, result_slots, policy_slots,
        on_failure=server._record_failure,
    )
    server.result_dispatcher = dispatcher
    try:
        for worker_id, instance_ids in enumerate(worker_instance_ids):
            if not instance_ids:
                continue
            process = ctx.Process(
                target=_collect_worker_process,
                args=(
                    worker_id,
                    instance_ids,
                    parent_affinity,
                    command_q,
                    request_q,
                    request_free_queues[worker_id],
                    delivery_queues[worker_id],
                    response_queues[worker_id],
                    result_q,
                    policy_slots,
                    request_slots,
                    result_slots,
                    trainer.cfg,
                    float(temperature),
                    int(max_policy_actions),
                    worker_collect_fn,
                    critic_step_size,
                    base_seed,
                    n_simulations,
                    collect_training_data,
                ),
            )
            process.start()
            processes.append(process)

        worker_results = []
        pending_stores = []

        # Service inference and storage requests until every worker has returned.
        while len(worker_results) < len(processes):
            made_progress = _service_worker_commands(
                server,
                command_q,
                response_queues,
                policy_slots,
                result_slots,
                pending_stores=pending_stores,
            )
            made_progress = (
                _service_worker_requests(
                    server,
                    request_q,
                    request_free_queues,
                    request_slots,
                )
                or made_progress
            )

            try:
                _, ok, payload = result_q.get_nowait()
            except queue.Empty:
                _raise_if_worker_failed(processes)
                if not made_progress:
                    time.sleep(0.001)
                continue

            if not ok:
                raise RuntimeError(payload)
            worker_results.append(_deserialize_worker_result(payload))

        # Finish queued releases and storage copies before joining workers.
        while _service_worker_commands(
            server,
            command_q,
            response_queues,
            policy_slots,
            result_slots,
            pending_stores=pending_stores,
        ):
            _service_worker_requests(
                server,
                request_q,
                request_free_queues,
                request_slots,
            )

        while pending_stores:
            if not _complete_pending_stores(pending_stores, response_queues):
                time.sleep(0.001)

        for process in processes:
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(_worker_failure_message(process))
        return worker_results
    except BaseException:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join()
        raise
    finally:
        server.result_dispatcher = None
        dispatcher.shutdown()


# ===========================================================================
# Shared-memory allocation
# ===========================================================================

def _make_shared_slots(ctx, cfg, worker_instance_ids, max_policy_actions, n_simulations):
    params = cfg.algo.parameters
    n_workers = len(worker_instance_ids)
    batch_size = int(cfg.training.collection_batch_size_per_gpu)
    max_in_flight = max_in_flight_for(params, n_simulations)
    root_action_count = min(
        n_simulations,
        int(max_policy_actions),
        int(params.gumbel.max_num_considered_actions),
    )
    # Reserve one root simulation burst and one selected move per trajectory.
    per_tree_burst = min(n_simulations, root_action_count * max_in_flight)
    max_trajectories = max((len(ids) for ids in worker_instance_ids), default=1)
    worker_slot_size = max_trajectories * (per_tree_burst + 1)
    # Transport is a bounded pipeline; workers release slots after each batch.
    transport_slots_per_worker = 8

    return (
        SharedRequestSlots(
            ctx,
            n_workers,
            transport_slots_per_worker,
            worker_slot_size,
        ),
        SharedResultSlots(
            ctx,
            n_workers,
            transport_slots_per_worker,
            worker_slot_size,
            n_values=int(getattr(params, "value_quantiles", 1)),
        ),
        SharedPolicySlots(
            ctx=ctx,
            n_slots=4,
            slot_size=batch_size * max_policy_actions,
        ),
    )


# ===========================================================================
# Worker process entrypoint
# ===========================================================================

def _collect_worker_process(
    worker_id,
    instance_ids,
    parent_affinity,
    command_q,
    request_q,
    request_free_q,
    delivery_q,
    response_q,
    result_q,
    policy_slots,
    request_slots,
    result_slots,
    cfg,
    temperature,
    max_policy_actions,
    worker_collect_fn,
    critic_step_size,
    base_seed,
    n_simulations,
    collect_training_data,
):
    try:
        _pin_worker(worker_id, parent_affinity)
        _seed_worker_rng(base_seed, worker_id)
        th.set_num_threads(1)
        server = ServerProxy(
            worker_id,
            command_q,
            request_q,
            request_free_q,
            delivery_q,
            response_q,
            policy_slots,
            request_slots,
            result_slots,
        )
        result = worker_collect_fn(
            instance_ids,
            n_simulations,
            server,
            cfg,
            max_policy_actions=max_policy_actions,
            temperature=temperature,
            critic_step_size=critic_step_size,
            collect_training_data=collect_training_data,
        )
        server.flush_result_slots()
        server.flush_policy_slots()
        result_q.put((worker_id, True, _serialize_worker_result(result)))
    except Exception:
        result_q.put((worker_id, False, traceback.format_exc()))


# ===========================================================================
# Worker result serialization
# ===========================================================================

def _serialize_worker_result(result):
    stored_refs, targets, returns, best_candidates = result
    return (
        np.asarray(stored_refs, dtype=np.int64),
        None if targets is None else {
            name: value.numpy() for name, value in vars(targets).items()
        },
        returns,
        best_candidates,
    )


def _deserialize_worker_result(result):
    stored_refs, targets, returns, best_candidates = result
    return (
        stored_refs,
        None if targets is None else MCTSTargets(**{
            name: th.from_numpy(value) for name, value in targets.items()
        }),
        returns,
        best_candidates,
    )
