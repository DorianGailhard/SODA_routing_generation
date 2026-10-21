"""Shared-memory policy and result transport for local worker processes."""

import queue
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch as th

from routing_search.core.types import Action


# ===========================================================================
# Batched inference payloads
# ===========================================================================

@dataclass
class BatchedInferenceResults:
    """Batched policies and critic values with shape (batch, n_values)."""

    state_refs: Sequence[int] | np.ndarray
    policy_actions: th.Tensor
    policy_log_probs: th.Tensor
    policy_ptr: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    terminals: np.ndarray
    modes: np.ndarray

    def to_result(self, idx):
        start = int(self.policy_ptr[idx])
        end = int(self.policy_ptr[idx + 1])
        return {
            "state_ref": self.state_refs[idx],
            "policy_actions": self.policy_actions[start:end],
            "policy_log_probs": self.policy_log_probs[start:end],
            "value": self.values[idx],
            "reward": self.rewards[idx],
            "is_terminal": bool(self.terminals[idx]),
            "mode": int(self.modes[idx]),
        }


# ===========================================================================
# Shared policy and result slots
# ===========================================================================

class _ParentOwnedSlotAllocator:
    """Keep slot ownership local to the parent while sharing payload arrays."""

    def _initialize_allocator(self, free_slots):
        self._free_slots = free_slots
        self._allocator_lock = threading.Lock()


    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_free_slots", None)
        state.pop("_allocator_lock", None)
        return state


    def __setstate__(self, state):
        self.__dict__.update(state)
        self._free_slots = None
        self._allocator_lock = None


    def _parent_allocator(self):
        if self._allocator_lock is None or self._free_slots is None:
            raise RuntimeError("Shared-slot allocation is parent-process only")
        return self._allocator_lock, self._free_slots



class SharedPolicySlots(_ParentOwnedSlotAllocator):
    """Fixed batch slabs containing contiguous ragged policy payloads."""

    def __init__(self, ctx, n_slots, slot_size):
        self.n_slots = int(n_slots)
        self.slot_size = int(slot_size)
        self.actions = ctx.RawArray("i", self.n_slots * self.slot_size)
        self.log_probs = ctx.RawArray("f", self.n_slots * self.slot_size)
        self.action_array = np.frombuffer(self.actions, dtype=np.int32).reshape(
            self.n_slots,
            self.slot_size,
        )
        self.log_prob_array = np.frombuffer(self.log_probs, dtype=np.float32).reshape(
            self.n_slots,
            self.slot_size,
        )
        self._initialize_allocator(list(range(self.n_slots)))
        self._ref_counts = np.zeros(self.n_slots, dtype=np.int64)


    def __getstate__(self):
        state = super().__getstate__()
        state.pop("action_array", None)
        state.pop("log_prob_array", None)
        state.pop("_ref_counts", None)
        return state


    def __setstate__(self, state):
        super().__setstate__(state)
        self.action_array = np.frombuffer(self.actions, dtype=np.int32).reshape(
            self.n_slots,
            self.slot_size,
        )
        self.log_prob_array = np.frombuffer(self.log_probs, dtype=np.float32).reshape(
            self.n_slots,
            self.slot_size,
        )
        self._ref_counts = None


    def write_batch(self, results):
        n_entries = int(results.policy_actions.numel())
        if n_entries == 0:
            return -1
        if n_entries > self.slot_size:
            raise RuntimeError(
                f"Shared policy slab too small: needed {n_entries}, "
                f"capacity {self.slot_size}."
            )
        policy_ptr = np.asarray(results.policy_ptr, dtype=np.int64)
        n_references = int((np.diff(policy_ptr) > 0).sum())
        if n_references <= 0:
            return -1

        lock, free_slots = self._parent_allocator()
        with lock:
            if not free_slots:
                return None
            slot = int(free_slots.pop())
            self._ref_counts[slot] = n_references

        self.action_array[slot, :n_entries] = results.policy_actions.numpy()
        self.log_prob_array[slot, :n_entries] = results.policy_log_probs.numpy()
        return slot


    def read(self, result):
        n_policy = int(result["policy_len"])
        slot = int(result["policy_slot"])
        offset = int(result.get("policy_offset", 0))
        result = dict(result)
        if slot < 0:
            result["policy_actions"] = np.empty(n_policy, dtype=np.int32)
            result["policy_log_probs"] = np.empty(n_policy, dtype=np.float32)
            return result

        end = offset + n_policy
        result["policy_actions"] = self.action_array[slot, offset:end]
        result["policy_log_probs"] = self.log_prob_array[slot, offset:end]
        return result


    def release(self, slots):
        counts = (
            Counter({int(slot): int(count) for slot, count in slots.items()})
            if isinstance(slots, dict)
            else Counter(int(slot) for slot in slots if int(slot) >= 0)
        )
        if not counts:
            return
        lock, free_slots = self._parent_allocator()
        with lock:
            for slot, count in counts.items():
                remaining = int(self._ref_counts[slot]) - count
                if remaining < 0:
                    raise RuntimeError(
                        f"Shared policy slab {slot} released too many times"
                    )
                self._ref_counts[slot] = remaining
                if remaining == 0:
                    free_slots.append(slot)



class SharedResultSlots(_ParentOwnedSlotAllocator):
    def __init__(self, ctx, n_workers, n_slots_per_worker, slot_size, n_values=1):
        self.n_workers = int(n_workers)
        self.n_slots_per_worker = int(n_slots_per_worker)
        self.slot_size = int(slot_size)
        self.n_values = int(n_values)
        size = self.n_workers * self.n_slots_per_worker * self.slot_size

        self.req_local_ids = ctx.RawArray("q", size)
        self.state_refs = ctx.RawArray("q", size)
        self.policy_slots = ctx.RawArray("q", size)
        self.policy_offsets = ctx.RawArray("q", size)
        self.policy_lens = ctx.RawArray("q", size)
        self.modes = ctx.RawArray("q", size)
        self.terminals = ctx.RawArray("b", size)
        self.values = ctx.RawArray("d", size * self.n_values)
        self.rewards = ctx.RawArray("d", size)
        self._initialize_allocator(
            [list(range(self.n_slots_per_worker)) for _ in range(self.n_workers)]
        )
        self._initialize_views()


    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_views", None)
        return state


    def __setstate__(self, state):
        super().__setstate__(state)
        self._initialize_views()


    def _initialize_views(self):
        self._views = {
            "req": self._int_array(self.req_local_ids),
            "state": self._int_array(self.state_refs),
            "policy_slot": self._int_array(self.policy_slots),
            "policy_offset": self._int_array(self.policy_offsets),
            "policy_len": self._int_array(self.policy_lens),
            "mode": self._int_array(self.modes),
            "terminal": np.frombuffer(self.terminals, dtype=np.int8).reshape(
                self.n_workers, self.n_slots_per_worker, self.slot_size
            ),
            "value": np.frombuffer(self.values, dtype=np.float64).reshape(
                self.n_workers,
                self.n_slots_per_worker,
                self.slot_size,
                self.n_values,
            ),
            "reward": np.frombuffer(self.rewards, dtype=np.float64).reshape(
                self.n_workers, self.n_slots_per_worker, self.slot_size
            ),
        }


    def _int_array(self, storage):
        return np.frombuffer(storage, dtype=np.int64).reshape(
            self.n_workers,
            self.n_slots_per_worker,
            self.slot_size,
        )


    def write_batch(self, worker_id, req_ids, results, indices, policy_slot):
        worker_id = int(worker_id)
        n_results = len(indices)
        if n_results > self.slot_size:
            raise RuntimeError(
                f"Shared result slot too small: needed {n_results}, "
                f"capacity {self.slot_size}."
            )
        if np.shape(results.values) != (len(results.values), self.n_values):
            raise ValueError("Inference values do not match shared result slots")

        result_indices = np.asarray(indices, dtype=np.int64)
        policy_ptr = np.asarray(results.policy_ptr, dtype=np.int64)
        policy_lengths = policy_ptr[result_indices + 1] - policy_ptr[result_indices]

        lock, free_slots = self._parent_allocator()
        with lock:
            if not free_slots[worker_id]:
                return None
            slot = free_slots[worker_id].pop()

        arrays = self._views
        values = {
            "req": np.fromiter(
                (req_ids[idx][1] for idx in indices),
                dtype=np.int64,
                count=n_results,
            ),
            "state": np.asarray(results.state_refs, dtype=np.int64)[result_indices],
            "policy_slot": np.where(policy_lengths > 0, policy_slot, -1),
            "policy_offset": policy_ptr[result_indices],
            "policy_len": policy_lengths,
            "mode": np.asarray(results.modes, dtype=np.int64)[result_indices],
            "terminal": np.asarray(results.terminals, dtype=np.int8)[result_indices],
            "value": np.asarray(results.values, dtype=np.float64)[result_indices],
            "reward": np.asarray(results.rewards, dtype=np.float64)[result_indices],
        }

        dst = slice(0, n_results)
        for name, value in values.items():
            arrays[name][worker_id, slot, dst] = value
        return worker_id, slot, n_results


    def read(self, descriptor, local_ids=False):
        worker_id, slot, n_results = descriptor
        selected = (worker_id, slot, slice(0, n_results))
        req_local_ids = self._views["req"][selected].copy()
        state_refs = self._views["state"][selected].copy()
        policy_slots = self._views["policy_slot"][selected].copy()
        policy_offsets = self._views["policy_offset"][selected].copy()
        policy_lens = self._views["policy_len"][selected].copy()
        modes = self._views["mode"][selected].copy()
        terminals = self._views["terminal"][selected].copy()
        values = self._views["value"][selected].copy()
        rewards = self._views["reward"][selected].copy()

        return {
            (int(local_req_id) if local_ids else (int(worker_id), int(local_req_id))): {
                "state_ref": int(state_refs[idx]),
                "policy_slot": int(policy_slots[idx]),
                "policy_offset": int(policy_offsets[idx]),
                "policy_len": int(policy_lens[idx]),
                "value": values[idx],
                "reward": float(rewards[idx]),
                "is_terminal": bool(terminals[idx]),
                "mode": int(modes[idx]),
            }
            for idx, local_req_id in enumerate(req_local_ids)
        }


    def release(self, worker_id, slots):
        lock, free_slots = self._parent_allocator()
        with lock:
            free_slots[int(worker_id)].extend(int(slot) for slot in slots)


# ===========================================================================
# Asynchronous result dispatch
# ===========================================================================

class SharedResultDispatcher:
    def __init__(self, delivery_queues, result_slots, policy_slots, on_failure=None):
        self.delivery_queues = delivery_queues
        self.result_slots = result_slots
        self.policy_slots = policy_slots
        self._queue = queue.Queue(maxsize=max(1, policy_slots.n_slots))
        self._running = True
        self._failure = None
        self._failure_lock = threading.Lock()
        self._on_failure = on_failure
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()


    def raise_if_failed(self):
        with self._failure_lock:
            failure = self._failure
        if failure is not None:
            raise RuntimeError(f"Shared result dispatcher failed:\n{failure}")


    def enqueue_results(self, req_ids, results):
        while True:
            self.raise_if_failed()
            try:
                self._queue.put((req_ids, results), timeout=0.1)
                return
            except queue.Full:
                continue


    def _loop(self):
        while True:
            item = self._queue.get()
            if item is None:
                break
            try:
                self._deliver_results(*item)
            except Exception:
                failure = traceback.format_exc()
                with self._failure_lock:
                    self._failure = failure
                if self._on_failure is not None:
                    self._on_failure(f"Shared result dispatcher failed:\n{failure}")
                return


    def _deliver_results(self, req_ids, results):
        policy_slot = None
        while policy_slot is None:
            policy_slot = self.policy_slots.write_batch(results)
            if policy_slot is None:
                time.sleep(0.0005)

        by_worker = {}
        for idx, req_id in enumerate(req_ids):
            by_worker.setdefault(int(req_id[0]), []).append(idx)

        for worker_id, indices in by_worker.items():
            for offset in range(0, len(indices), self.result_slots.slot_size):
                descriptor = None
                chunk = indices[offset : offset + self.result_slots.slot_size]
                while descriptor is None:
                    descriptor = self.result_slots.write_batch(
                        worker_id,
                        req_ids,
                        results,
                        chunk,
                        policy_slot,
                    )
                    if descriptor is None:
                        time.sleep(0.0005)
                self.delivery_queues[worker_id].put(("shared_results", descriptor))


    def shutdown(self):
        while self._thread.is_alive():
            try:
                self._queue.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self._thread.join(timeout=5.0)
        self._running = False
        if self._thread.is_alive():
            raise RuntimeError("Shared result dispatcher did not shut down")
        self.raise_if_failed()



class SharedRequestSlots:
    def __init__(self, ctx, n_workers, n_slots_per_worker, slot_size):
        self.n_workers = int(n_workers)
        self.n_slots_per_worker = int(n_slots_per_worker)
        self.slot_size = int(slot_size)
        size = self.n_workers * self.n_slots_per_worker * self.slot_size
        self.state_refs = ctx.RawArray("q", size)
        self.action_modes = ctx.RawArray("i", size)
        self.action_codes = ctx.RawArray("i", size)
        self._initialize_views()


    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_state_refs", None)
        state.pop("_action_modes", None)
        state.pop("_action_codes", None)
        return state


    def __setstate__(self, state):
        self.__dict__.update(state)
        self._initialize_views()


    def _initialize_views(self):
        shape = (self.n_workers, self.n_slots_per_worker, self.slot_size)
        self._state_refs = np.frombuffer(self.state_refs, dtype=np.int64).reshape(shape)
        self._action_modes = np.frombuffer(self.action_modes, dtype=np.int32).reshape(
            shape
        )
        self._action_codes = np.frombuffer(self.action_codes, dtype=np.int32).reshape(
            shape
        )


    def write(self, worker_id, slot, state_refs, actions):
        actions = actions if isinstance(actions, Action) else Action.batch(actions)
        n_requests = actions.mode.numel()
        if len(state_refs) != n_requests or actions.code.numel() != n_requests:
            raise RuntimeError(
                "Shared request payload length mismatch: "
                f"state_refs={len(state_refs)} modes={actions.mode.numel()} "
                f"codes={actions.code.numel()}"
            )
        if n_requests > self.slot_size:
            raise RuntimeError(
                f"Shared request slot too small: needed {n_requests}, "
                f"capacity {self.slot_size}."
            )

        self._state_refs[worker_id, slot, :n_requests] = np.asarray(
            state_refs,
            dtype=np.int64,
        )
        self._action_modes[worker_id, slot, :n_requests] = (
            actions.mode.detach().cpu().contiguous().numpy()
        )
        self._action_codes[worker_id, slot, :n_requests] = (
            actions.code.detach().cpu().contiguous().numpy()
        )
        return worker_id, slot, n_requests


    def read(self, descriptor):
        worker_id, slot, n_requests = descriptor
        state_refs = self._state_refs[worker_id, slot, :n_requests].copy()
        modes = self._action_modes[worker_id, slot, :n_requests].copy()
        codes = self._action_codes[worker_id, slot, :n_requests].copy()
        return state_refs, Action(
            mode=th.from_numpy(modes).long(),
            code=th.from_numpy(codes).long(),
        )
