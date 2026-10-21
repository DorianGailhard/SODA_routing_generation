"""Batch worker requests on one device and deliver their results."""

import queue
import threading
import time
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, wait

import numpy as np
import torch as th

from routing_search.core.types import Action

from .shared_memory import BatchedInferenceResults


# ===========================================================================
# Inference server
# ===========================================================================

class InferenceServer:
    """Own device-side state access and batch requests from CPU workers.

    The environment applies opaque action codes and evaluates the model. The
    server transports policies and values without interpreting their contents.
    """

    def __init__(
        self,
        model,
        env,
        context,
        state_bank,
        device="cuda",
        batch_size=64,
        timeout_ms=10.0,
        show_throughput=False,
    ):
        self.device = device
        self.batch_size = batch_size
        self.timeout_s = timeout_ms / 1000.0
        self.model = model.to(device).eval()
        self.env = env.to(device)
        self.context = context
        self.state_bank = state_bank

        self._inference_queue = queue.Queue()
        self._storage_queue = queue.Queue()
        self._pending_chunks = deque()
        self._work_ready = threading.Event()
        self._state_lock = threading.RLock()
        self._queued_lock = threading.Lock()
        self._queued_requests = 0
        self._results_ready = threading.Condition()
        self._results = {}
        self.result_dispatcher = None
        self._failed_exc = None

        now = time.perf_counter()
        self._statistics = (
            {"started": now, "last_finished": now, "busy_time": 0.0, "evaluated": 0}
            if show_throughput
            else None
        )
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()


    # ===========================================================================
    # Model weights and state reset
    # ===========================================================================

    def update_weights(self, state_dict):
        self.model.load_state_dict(state_dict)
        self.model.eval()


    def clear_state_bank(self):
        with self._state_lock:
            self.state_bank.clear()


    # ===========================================================================
    # Live simulation states
    # ===========================================================================

    def get_batched_state(self, state_refs, device="cpu"):
        with self._state_lock:
            references = th.as_tensor(state_refs, dtype=th.long, device=self.device)
            return self.state_bank.get([references]).to(device)


    def get_state(self, state_refs, device="cpu"):
        state = self.get_batched_state(state_refs, device=device)
        groups = th.arange(len(state_refs), device=state.mode.device).split(1)
        return type(state).unbatch(state, groups)


    def release(self, state_refs):
        with self._state_lock:
            self.state_bank.release(state_refs)


    # ===========================================================================
    # Stored training states
    # ===========================================================================

    def enqueue_store_states(self, state_refs, release_refs=()):
        """Copy training states, then release live refs before reporting completion."""
        self.raise_if_failed()
        future = Future()
        self._storage_queue.put((list(state_refs), list(release_refs), future))
        self._work_ready.set()
        return future


    def poll_store_states(self, handles, timeout=0.0):
        self.raise_if_failed()
        handles = set(handles)
        if handles and timeout > 0 and not any(handle.done() for handle in handles):
            wait(handles, timeout=timeout, return_when=FIRST_COMPLETED)
        return {handle: handle.result() for handle in handles if handle.done()}


    def get_stored_states(self, stored_refs, device="cpu"):
        with self._state_lock:
            states, groups = self.state_bank.get_stored_states(stored_refs)
            return [state.to(device) for state in states], groups


    def release_stored_states(self, stored_refs):
        with self._state_lock:
            self.state_bank.release_stored_states(stored_refs)


    # ===========================================================================
    # Worker requests and results
    # ===========================================================================

    def raise_if_failed(self):
        with self._results_ready:
            if self._failed_exc is not None:
                raise RuntimeError(f"Inference server failed:\n{self._failed_exc}")


    def _record_failure(self, failure):
        with self._results_ready:
            if self._failed_exc is None:
                self._failed_exc = str(failure)
            self._results_ready.notify_all()


    def enqueue_init_requests(self, req_ids, instance_ids=None):
        self.raise_if_failed()
        request_ids = list(req_ids)
        if not request_ids:
            return
        instance_ids = (
            [0] * len(request_ids) if instance_ids is None else list(instance_ids)
        )
        with self._queued_lock:
            self._queued_requests += len(request_ids)
        self._inference_queue.put(("init", request_ids, instance_ids, None))
        self._work_ready.set()


    def enqueue_step_requests(self, req_ids, state_refs, actions):
        self.raise_if_failed()
        request_ids = list(req_ids)
        if not request_ids:
            return
        if not isinstance(actions, Action):
            actions = Action.batch(list(actions))
        with self._queued_lock:
            self._queued_requests += len(request_ids)
        self._inference_queue.put(
            ("step", request_ids, np.asarray(state_refs, dtype=np.int64), actions)
        )
        self._work_ready.set()


    def get_ready_results(self, req_ids, wait_timeout_s=0.05, min_results=1):
        request_ids = set(req_ids)
        deadline = time.perf_counter() + wait_timeout_s
        with self._results_ready:
            while True:
                if self._failed_exc is not None:
                    raise RuntimeError(self._failed_exc)
                ready = request_ids.intersection(self._results)
                remaining = deadline - time.perf_counter()
                if len(ready) >= min_results or remaining <= 0:
                    return {
                        request_id: self._results.pop(request_id)
                        for request_id in ready
                    }
                self._results_ready.wait(timeout=remaining)


    # ===========================================================================
    # Batching and background execution
    # ===========================================================================

    def _loop(self):
        try:
            while True:
                requests, count, stopping = self._fill_inference_batch()
                if requests:
                    with self._queued_lock:
                        self._queued_requests -= count
                        queue_size = self._queued_requests
                    self._run_batch(requests, queue_size)
                stored_states = self._store_pending_states()
                if stopping:
                    return
                if not requests and not stored_states:
                    self._work_ready.clear()
                    # Check for queued work before sleeping in case clear() erased a wake-up signal.
                    if (
                        self._pending_chunks
                        or not self._inference_queue.empty()
                        or not self._storage_queue.empty()
                    ):
                        continue
                    self._work_ready.wait()
        except Exception:
            self._record_failure(traceback.format_exc())


    def _fill_inference_batch(self):
        requests = []
        count = 0
        stopping = False
        deadline = time.perf_counter() + self.timeout_s
        while count < self.batch_size:
            if self._pending_chunks:
                chunk = self._pending_chunks.popleft()
            else:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    chunk = (
                        self._inference_queue.get(timeout=remaining)
                        if requests
                        else self._inference_queue.get_nowait()
                    )
                except queue.Empty:
                    break
                if chunk is None:
                    stopping = True
                    break

            kind, request_ids, references, actions = chunk
            take = min(self.batch_size - count, len(request_ids))
            if take < len(request_ids):
                tail_actions = (
                    Action(actions.mode[take:], actions.code[take:])
                    if actions is not None
                    else None
                )
                self._pending_chunks.appendleft(
                    (kind, request_ids[take:], references[take:], tail_actions)
                )
                head_actions = (
                    Action(actions.mode[:take], actions.code[:take])
                    if actions is not None
                    else None
                )
                chunk = (kind, request_ids[:take], references[:take], head_actions)
            requests.append(chunk)
            count += take
        return requests, count, stopping


    def _run_batch(self, requests, queue_size):
        started_at = time.perf_counter()
        request_ids, results = evaluate_batch(
            requests,
            self.model,
            self.env,
            self.context,
            self.state_bank,
            self.device,
            self._state_lock,
        )
        if self._statistics is not None:
            report_throughput(
                self._statistics, len(request_ids), queue_size, started_at
            )
        if self.result_dispatcher is not None:
            self.result_dispatcher.enqueue_results(request_ids, results)
        else:
            with self._results_ready:
                self._results.update(
                    (request_id, results.to_result(index))
                    for index, request_id in enumerate(request_ids)
                )
                self._results_ready.notify_all()


    def _store_pending_states(self):
        commands = []
        while True:
            try:
                commands.append(self._storage_queue.get_nowait())
            except queue.Empty:
                break
        if not commands:
            return False
        references = [reference for refs, _, _ in commands for reference in refs]
        release_refs = [reference for _, refs, _ in commands for reference in refs]
        try:
            with self._state_lock:
                stored_refs = self.state_bank.store_states(references)
                # Release copied states before workers submit another evaluation wave.
                self.state_bank.release(release_refs)
            if len(stored_refs) != len(references):
                raise RuntimeError("Stored state count does not match the request")
        except Exception as error:
            for _, _, future in commands:
                future.set_exception(error)
            raise
        offset = 0
        for refs, _, future in commands:
            future.set_result(stored_refs[offset : offset + len(refs)])
            offset += len(refs)
        return True


    def shutdown(self):
        self._inference_queue.put(None)
        self._work_ready.set()
        self._thread.join(timeout=5.0)
        if self.result_dispatcher is not None:
            self.result_dispatcher.shutdown()




# ===========================================================================
# Environment steps and model inference
# ===========================================================================

@th.inference_mode()
def evaluate_batch(
    requests, model, env, context, state_bank, device, state_lock
):
    """Evaluate initial states and action steps together, preserving request IDs."""
    init_request_ids = []
    init_instance_ids = []
    step_request_ids = []
    state_ref_chunks = []
    action_chunks = []
    for kind, request_ids, references, actions in requests:
        if kind == "init":
            init_request_ids.extend(request_ids)
            init_instance_ids.extend(references)
        else:
            step_request_ids.extend(request_ids)
            state_ref_chunks.append(references)
            action_chunks.append(actions)

    request_ids = init_request_ids + step_request_ids
    state_refs = (
        np.concatenate(state_ref_chunks)
        if state_ref_chunks
        else np.empty(0, dtype=np.int64)
    )
    states = []
    if init_instance_ids:
        states.append(env.get_init(context, instance_ids=init_instance_ids).to(device))

    with state_lock:
        step_instance_ids = state_bank.owners_for_refs(state_refs)
        if len(state_refs):
            references = th.as_tensor(state_refs, dtype=th.long, device=device)
            step_state = state_bank.get([references]).to(device)
    if len(state_refs):
        actions = (
            action_chunks[0]
            if len(action_chunks) == 1
            else Action.batch(action_chunks)
        ).to(device)
        states.append(env.apply_action(step_state, actions, context))
    next_state = states[0] if len(states) == 1 else type(states[0]).batch(states)

    policy, value = env.evaluate_model(context, next_state, model)
    value = value.reshape(len(request_ids), -1)

    # Transfer state metadata and critic outputs together in one synchronization.
    metadata = th.stack(
        [
            next_state.reward.reshape(-1),
            next_state.is_terminal.reshape(-1).float(),
            next_state.mode.reshape(-1).float(),
        ],
        dim=1,
    )
    metadata = th.cat([metadata, value], dim=1).cpu().numpy()

    with state_lock:
        next_state_refs = state_bank.add(
            next_state,
            instance_ids=np.concatenate(
                [np.asarray(init_instance_ids, dtype=np.int64), step_instance_ids]
            ),
        )

    policy_offsets = policy.ptr.cpu().numpy()
    results = BatchedInferenceResults(
        state_refs=next_state_refs,
        policy_actions=policy.actions.cpu(),
        policy_log_probs=policy.log_probs.cpu(),
        policy_ptr=policy_offsets,
        values=metadata[:, 3:],
        rewards=metadata[:, 0],
        terminals=metadata[:, 1].astype(np.bool_),
        modes=metadata[:, 2].astype(np.int64),
    )
    return request_ids, results


# ===========================================================================
# Throughput reporting
# ===========================================================================

def report_throughput(statistics, batch_size, queue_size, started_at):
    finished_at = time.perf_counter()
    idle_ms = max(0.0, started_at - statistics["last_finished"]) * 1000
    statistics["busy_time"] += finished_at - started_at
    statistics["last_finished"] = finished_at
    statistics["evaluated"] += batch_size
    elapsed = max(finished_at - statistics["started"], 1e-9)
    print(
        f"[gpu_server] batch={batch_size} queue={queue_size} "
        f"idle={idle_ms:.2f}ms busy={100 * statistics['busy_time'] / elapsed:.1f}% "
        f"throughput={statistics['evaluated'] / elapsed:.1f}/s",
        flush=True,
    )
