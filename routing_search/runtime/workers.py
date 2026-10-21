"""Worker communication, scheduling utilities, and process failure handling."""

import multiprocessing as mp
import os
import queue
import time
import traceback
from collections import Counter

import numpy as np
import torch as th

from routing_search.core.types import Action

from .shared_memory import (
    SharedPolicySlots,
    SharedRequestSlots,
    SharedResultDispatcher,
    SharedResultSlots,
)


# ===========================================================================
# Workers
# ===========================================================================

class ServerProxy:
    def __init__(
        self,
        worker_id,
        command_q,
        request_q,
        request_free_q,
        delivery_q,
        response_q,
        policy_slots,
        request_slots,
        result_slots,
    ):
        self.worker_id = worker_id
        self.command_q = command_q
        self.request_q = request_q
        self.request_free_q = request_free_q
        self.delivery_q = delivery_q
        self.response_q = response_q
        self.policy_slots = policy_slots
        self.request_slots = request_slots
        self.result_slots = result_slots
        self.ready_buffer = {}
        self.parent_response_buffer = {}
        self.next_tag = 0
        self.pending_policy_slots = Counter()
        self.pending_policy_release_count = 0
        self.pending_result_slots = []
        self.policy_slot_release_threshold = max(
            1,
            min(1024, request_slots.slot_size),
        )
        self.result_slot_release_threshold = max(
            1,
            min(16, result_slots.n_slots_per_worker // 2),
        )


    def _submit_parent(self, name, *args):
        self.flush_result_slots()
        self.flush_policy_slots()
        tag = self.next_tag
        self.next_tag += 1
        self.command_q.put((self.worker_id, tag, name, args))
        return tag


    # ===========================================================================
    # Stored training states
    # ===========================================================================

    def enqueue_store_states(self, state_refs, release_refs=()):
        return self._submit_parent("store_states", list(state_refs), list(release_refs))


    def poll_store_states(self, tags, timeout=0.0):
        tags = set(tags)
        if not tags:
            return {}
        deadline = time.perf_counter() + max(0.0, float(timeout))
        while True:
            try:
                if timeout > 0.0 and not any(
                    tag in self.parent_response_buffer for tag in tags
                ):
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0.0:
                        break
                    item = self.response_q.get(timeout=remaining)
                else:
                    item = self.response_q.get_nowait()
            except queue.Empty:
                break
            response_tag, ok, payload = item
            self.parent_response_buffer[response_tag] = (ok, payload)

        ready = {}
        for tag in tags:
            response = self.parent_response_buffer.pop(tag, None)
            if response is None:
                continue
            ok, payload = response
            if not ok:
                raise RuntimeError(payload)
            ready[tag] = payload
        return ready


    # ===========================================================================
    # Live simulation states
    # ===========================================================================

    def release(self, state_refs):
        tag = self._submit_parent("release", list(state_refs))
        while tag not in self.parent_response_buffer:
            response_tag, ok, payload = self.response_q.get()
            self.parent_response_buffer[response_tag] = (ok, payload)
        ok, payload = self.parent_response_buffer.pop(tag)
        if not ok:
            raise RuntimeError(payload)
        return payload


    def release_async(self, state_refs):
        self.command_q.put((self.worker_id, None, "release", (list(state_refs),)))


    # ===========================================================================
    # Inference requests and results
    # ===========================================================================

    def _req_range(self, req_ids):
        if not req_ids:
            return self.worker_id, 0, 0
        first_req_id = req_ids[0]
        first = int(
            first_req_id[1] if isinstance(first_req_id, tuple) else first_req_id
        )
        return self.worker_id, first, len(req_ids)


    def enqueue_init_requests(self, req_ids, instance_ids=None):
        if instance_ids is None:
            instance_ids = [0] * len(req_ids)
        instance_ids = [int(instance_id) for instance_id in instance_ids]
        if len(instance_ids) != len(req_ids):
            raise RuntimeError("Initial request IDs and instance IDs must align")
        self.request_q.put(("init", self._req_range(req_ids), instance_ids))


    def enqueue_step_requests(self, req_ids, state_refs, actions):
        if len(state_refs) != len(req_ids):
            raise RuntimeError(
                "Step request length mismatch before shared enqueue: "
                f"req_ids={len(req_ids)} state_refs={len(state_refs)}"
            )
        actions = actions if isinstance(actions, Action) else Action.batch(actions)
        if actions.mode.numel() != len(req_ids) or actions.code.numel() != len(req_ids):
            raise RuntimeError(
                "Step action length mismatch before shared enqueue: "
                f"req_ids={len(req_ids)} modes={actions.mode.numel()} "
                f"codes={actions.code.numel()}"
            )

        slot = self.request_free_q.get()
        descriptor = self.request_slots.write(
            self.worker_id,
            slot,
            state_refs,
            actions,
        )
        self.request_q.put(("step", self._req_range(req_ids), descriptor))


    def get_ready_results(self, req_ids, wait_timeout_s=0.05, min_results=1):
        # Return consumed policies before waiting for a batch that may need their slots.
        self.flush_policy_slots()
        wanted = req_ids if isinstance(req_ids, (dict, set)) else set(req_ids)
        sample_req_id = next(iter(wanted), None)
        local_ids = sample_req_id is None or not isinstance(sample_req_id, tuple)
        deadline = time.perf_counter() + wait_timeout_s
        ready_ids = [req_id for req_id in self.ready_buffer if req_id in wanted]

        while True:
            if len(ready_ids) >= min_results or (
                ready_ids and time.perf_counter() >= deadline
            ):
                break

            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                break

            try:
                payload = self.delivery_q.get(timeout=remaining)
            except queue.Empty:
                continue

            if not (isinstance(payload, tuple) and payload[0] == "shared_results"):
                raise RuntimeError(f"Unknown worker delivery payload: {payload!r}")

            descriptor = payload[1]
            delivered = self.result_slots.read(descriptor, local_ids=local_ids)
            self.ready_buffer.update(delivered)
            ready_ids.extend(req_id for req_id in delivered if req_id in wanted)
            self.pending_result_slots.append(int(descriptor[1]))
            if len(self.pending_result_slots) >= self.result_slot_release_threshold:
                self.flush_result_slots()

        self.flush_result_slots()
        return {req_id: self.ready_buffer.pop(req_id) for req_id in ready_ids}


    # ===========================================================================
    # Shared-memory slots
    # ===========================================================================

    def flush_result_slots(self):
        if not self.pending_result_slots:
            return
        slots = self.pending_result_slots
        self.pending_result_slots = []
        self.command_q.put((self.worker_id, None, "release_result_slots", (slots,)))


    def release_policy_slots(self, slots):
        slots = [int(slot) for slot in slots if slot is not None and int(slot) >= 0]
        if not slots:
            return
        self.pending_policy_slots.update(slots)
        self.pending_policy_release_count += len(slots)
        if self.pending_policy_release_count >= self.policy_slot_release_threshold:
            self.flush_policy_slots()


    def flush_policy_slots(self):
        if not self.pending_policy_slots:
            return
        slots = dict(self.pending_policy_slots)
        self.pending_policy_slots.clear()
        self.pending_policy_release_count = 0
        self.command_q.put((self.worker_id, None, "release_policy_slots", (slots,)))


# ===========================================================================
# Batched episode workers
# ===========================================================================

def run_episode_workers(
    trainer, instance_groups, worker_fn, worker_options, serialize_result=None,
):
    """Run independent episode batches through the shared inference service."""
    ctx = mp.get_context("spawn")
    server = trainer.server
    n_workers = len(instance_groups)
    command_q = ctx.Queue()
    request_q = ctx.Queue()
    request_free_queues = [ctx.Queue() for _ in range(n_workers)]
    result_q = ctx.Queue()
    response_queues = [ctx.Queue() for _ in range(n_workers)]
    delivery_queues = [ctx.Queue() for _ in range(n_workers)]
    request_slots, result_slots, policy_slots = _make_episode_slots(
        ctx, trainer.cfg, instance_groups, trainer.env.max_policy_actions(trainer.context),
    )
    for free_q in request_free_queues:
        for slot in range(request_slots.n_slots_per_worker):
            free_q.put(slot)

    parent_affinity = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    )
    base_seed = int(th.initial_seed()) + int(trainer.step) * 1_000_003
    processes = []
    dispatcher = SharedResultDispatcher(
        delivery_queues, result_slots, policy_slots, on_failure=server._record_failure,
    )
    server.result_dispatcher = dispatcher
    try:
        for worker_id, instance_ids in enumerate(instance_groups):
            if not instance_ids:
                continue
            process = ctx.Process(
                target=_episode_worker_process,
                args=(
                    worker_id, instance_ids, parent_affinity, command_q, request_q,
                    request_free_queues[worker_id], delivery_queues[worker_id],
                    response_queues[worker_id], result_q, policy_slots,
                    request_slots, result_slots, worker_fn, worker_options[worker_id],
                    serialize_result, base_seed,
                ),
            )
            process.start()
            processes.append(process)

        worker_results = []
        while len(worker_results) < len(processes):
            made_progress = _service_worker_requests(
                server, request_q, request_free_queues, request_slots,
            )
            made_progress = _service_worker_commands(
                server, command_q, response_queues, policy_slots, result_slots,
            ) or made_progress
            try:
                _, ok, payload = result_q.get_nowait()
            except queue.Empty:
                _raise_if_worker_failed(processes)
                if not made_progress:
                    time.sleep(0.001)
                continue
            if not ok:
                raise RuntimeError(payload)
            worker_results.append(payload)

        while _service_worker_commands(
            server, command_q, response_queues, policy_slots, result_slots,
        ):
            _service_worker_requests(server, request_q, request_free_queues, request_slots)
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


def _make_episode_slots(ctx, cfg, instance_groups, max_policy_actions):
    n_workers = len(instance_groups)
    slot_size = max(1, max(len(group) for group in instance_groups))
    return (
        SharedRequestSlots(ctx, n_workers, 64, slot_size),
        SharedResultSlots(ctx, n_workers, 64, slot_size),
        SharedPolicySlots(
            ctx=ctx, n_slots=4,
            slot_size=int(cfg.training.collection_batch_size_per_gpu) * max_policy_actions,
        ),
    )


def _episode_worker_process(
    worker_id, instance_ids, parent_affinity, command_q, request_q, request_free_q,
    delivery_q, response_q, result_q, policy_slots, request_slots, result_slots,
    worker_fn, options, serialize_result, base_seed,
):
    try:
        _pin_worker(worker_id, parent_affinity)
        _seed_worker_rng(base_seed, worker_id)
        th.set_num_threads(1)
        server = ServerProxy(
            worker_id, command_q, request_q, request_free_q, delivery_q, response_q,
            policy_slots, request_slots, result_slots,
        )
        result = worker_fn(instance_ids, server, **options)
        if serialize_result is not None:
            result = serialize_result(result)
        server.flush_result_slots()
        server.flush_policy_slots()
        result_q.put((worker_id, True, result))
    except Exception:
        result_q.put((worker_id, False, traceback.format_exc()))


# ===========================================================================
# Worker setup and scheduling
# ===========================================================================

def _balanced_worker_instances(total, n_workers, n_instances, instance_offset=0):
    """Split a globally balanced task sequence into equal worker workloads."""
    quotient, remainder = divmod(int(total), int(n_workers))
    worker_targets = [quotient + (idx < remainder) for idx in range(int(n_workers))]
    instances = [
        (int(instance_offset) + index) % int(n_instances) for index in range(int(total))
    ]
    offsets = [0]
    for target in worker_targets:
        offsets.append(offsets[-1] + target)
    return [
        instances[offsets[worker_id] : offsets[worker_id + 1]]
        for worker_id in range(int(n_workers))
    ]


def _worker_failure_message(process):
    detail = (
        " (SIGKILL; usually the Slurm/cgroup host-memory limit or an external "
        "scheduler kill)"
        if process.exitcode == -9
        else ""
    )
    return (
        f"Collection worker process {process.pid} exited with code "
        f"{process.exitcode}{detail}."
    )


def _raise_if_worker_failed(processes):
    for process in processes:
        if process.exitcode not in (None, 0):
            raise RuntimeError(_worker_failure_message(process))


def _seed_worker_rng(base_seed, worker_id):
    seed = int(
        np.random.SeedSequence([int(base_seed), int(worker_id)]).generate_state(1)[0]
    )
    th.manual_seed(seed)
    np.random.seed(seed)


def _pin_worker(worker_id, parent_affinity):
    if not hasattr(os, "sched_getaffinity"):
        return
    allowed_cpus = list(parent_affinity) or sorted(os.sched_getaffinity(0))
    if not allowed_cpus:
        return
    worker_cpus = allowed_cpus[2:] if len(allowed_cpus) > 2 else allowed_cpus
    os.sched_setaffinity(0, {worker_cpus[int(worker_id) % len(worker_cpus)]})


def _service_worker_requests(server, request_q, request_free_queues, request_slots):
    server.raise_if_failed()
    made_progress = False
    while True:
        try:
            item = request_q.get_nowait()
        except queue.Empty:
            return made_progress

        made_progress = True
        kind, req_range, payload = item
        worker_id, first, n_requests = req_range
        req_ids = [
            (int(worker_id), int(first) + idx) for idx in range(int(n_requests))
        ]
        if kind == "init":
            server.enqueue_init_requests(req_ids, payload)
        elif kind == "step":
            descriptor = payload
            state_refs, actions = request_slots.read(descriptor)
            worker_id, slot, n_requests = descriptor
            if int(n_requests) != len(state_refs) or int(n_requests) != len(req_ids):
                raise RuntimeError(
                    "Shared request descriptor length mismatch: "
                    f"descriptor={descriptor} state_refs={len(state_refs)} "
                    f"req_ids={len(req_ids)}"
                )
            server.enqueue_step_requests(
                req_ids,
                state_refs,
                actions,
            )
            request_free_queues[int(worker_id)].put(int(slot))
        else:
            raise RuntimeError(f"Unknown worker request: {kind}")

        server.raise_if_failed()


def _service_worker_commands(
    server,
    command_q,
    response_queues,
    policy_slots,
    result_slots,
    pending_stores=None,
):
    if pending_stores is None:
        pending_stores = []
    made_progress = _complete_pending_stores(pending_stores, response_queues)
    store_commands = []
    while True:
        try:
            worker_id, tag, name, args = command_q.get_nowait()
        except queue.Empty:
            break

        made_progress = True
        try:
            if name == "store_states":
                store_commands.append((worker_id, tag, args[0], args[1]))
            elif name == "release":
                server.release(*args)
                if tag is not None:
                    response_queues[worker_id].put((tag, True, None))
            elif name == "release_policy_slots":
                policy_slots.release(*args)
            elif name == "release_result_slots":
                (slots,) = args
                result_slots.release(worker_id, slots)
            else:
                raise RuntimeError(f"Unknown worker command: {name}")
        except Exception:
            if tag is None:
                raise
            response_queues[worker_id].put((tag, False, traceback.format_exc()))

    if store_commands:
        lengths = [len(refs) for _, _, refs, _ in store_commands]
        state_refs = [ref for _, _, refs, _ in store_commands for ref in refs]
        release_refs = [ref for _, _, _, refs in store_commands for ref in refs]
        try:
            future = server.enqueue_store_states(state_refs, release_refs)
        except Exception:
            failure = traceback.format_exc()
            for worker_id, tag, _, _ in store_commands:
                response_queues[worker_id].put((tag, False, failure))
        else:
            pending_stores.append((future, store_commands, lengths))

    return made_progress


def _complete_pending_stores(pending_stores, response_queues):
    made_progress = False
    still_pending = []
    for future, commands, lengths in pending_stores:
        if not future.done():
            still_pending.append((future, commands, lengths))
            continue

        made_progress = True
        try:
            stored_refs = future.result()
            expected = sum(lengths)
            if len(stored_refs) != expected:
                raise RuntimeError(
                    "Stored state count mismatch: "
                    f"expected {expected}, got {len(stored_refs)}"
                )
        except Exception:
            failure = traceback.format_exc()
            for worker_id, tag, _, _ in commands:
                response_queues[worker_id].put((tag, False, failure))
        else:
            offset = 0
            for (worker_id, tag, _, _), length in zip(commands, lengths):
                response_queues[worker_id].put(
                    (tag, True, stored_refs[offset : offset + length])
                )
                offset += length
    pending_stores[:] = still_pending
    return made_progress
