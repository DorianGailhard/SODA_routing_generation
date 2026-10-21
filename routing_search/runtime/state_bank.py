"""Live-state ownership and training snapshots over an environment-owned buffer."""

import threading

import numpy as np

from routing_search.core.types import StateBuffer


# ===========================================================================
# State bank
# ===========================================================================

class StateBank:
    """Track live slots and keep independent snapshots of training states.

    The bank locks allocation metadata. Its caller serializes tensor access
    through the inference server's state lock before reading or writing slots.
    """

    def __init__(self, buffer: StateBuffer):
        self.buffer = buffer
        self.lock = threading.Lock()

        self.live = np.zeros(int(buffer.capacity), dtype=np.bool_)

        self.stored_batches = {}
        self.stored_locations = {}
        self.stored_batch_sizes = {}
        self.stored_batch_remaining = {}
        self.next_stored_ref = 1
        self.next_stored_batch = 1
        self.clear()


    def clear(self):
        with self.lock:
            self.live.fill(False)
            self.stored_batches.clear()
            self.stored_locations.clear()
            self.stored_batch_sizes.clear()
            self.stored_batch_remaining.clear()
            self.next_stored_ref = 1
            self.next_stored_batch = 1
            self.buffer.clear_slots()


    # ===========================================================================
    # Live simulation states
    # ===========================================================================

    def owners_for_refs(self, refs):
        return self.buffer.owners_for_refs(refs)


    def add(self, state, instance_ids=None):
        with self.lock:
            owners = state.instance_id if instance_ids is None else instance_ids
            sample_ids = self.buffer.allocate_slots(owners)

        try:
            self.buffer.write(sample_ids, state)
        except Exception:
            with self.lock:
                self.buffer.release_slots(sample_ids)
            raise
        with self.lock:
            self.live[np.asarray(sample_ids, dtype=np.int64)] = True
        return sample_ids


    def get(self, ref_groups):
        return self.buffer.read(ref_groups)


    def release(self, refs):
        refs = np.asarray(refs, dtype=np.int64)
        if refs.size == 0:
            return
        with self.lock:
            refs = np.unique(refs[(refs >= 0) & (refs < self.live.size)])
            released = refs[self.live[refs]]
            self.live[released] = False
            self.buffer.release_slots(released.tolist())


    # ===========================================================================
    # Stored training states
    # ===========================================================================

    def store_states(self, refs):
        if len(refs) == 0:
            return []

        state_batch = self.buffer.get_batch(refs)
        n_states = len(refs)
        with self.lock:
            stored_refs = list(
                range(
                    self.next_stored_ref,
                    self.next_stored_ref + n_states,
                )
            )
            self.next_stored_ref += n_states
            batch_ref = self.next_stored_batch
            self.next_stored_batch += 1
            self.stored_batches[batch_ref] = state_batch
            self.stored_batch_sizes[batch_ref] = n_states
            self.stored_batch_remaining[batch_ref] = n_states
            self.stored_locations.update(
                (stored_ref, (batch_ref, local_idx))
                for local_idx, stored_ref in enumerate(stored_refs)
            )
        return stored_refs


    def get_stored_states(self, stored_refs):
        if len(stored_refs) == 0:
            return [], []

        with self.lock:
            # Group refs by their storage chunk.
            grouped = {}
            for position, stored_ref in enumerate(stored_refs):
                batch_ref, local_idx = self.stored_locations[stored_ref]
                grouped.setdefault(batch_ref, []).append((local_idx, position))

            # Extract states by chunk and track their positions in the original request.
            states = []
            position_groups = []
            for batch_ref, entries in grouped.items():
                entries.sort(key=lambda item: item[0])
                local_indices = [local_idx for local_idx, _ in entries]
                state = self.stored_batches[batch_ref]
                if local_indices != list(range(self.stored_batch_sizes[batch_ref])):
                    state = type(state).unbatch(state, [local_indices])[0]
                states.append(state)
                position_groups.append([position for _, position in entries])

        return states, position_groups


    def release_stored_states(self, stored_refs):
        with self.lock:
            for ref in stored_refs:
                location = self.stored_locations.pop(ref, None)
                if location is None:
                    continue
                batch_ref, _ = location
                self.stored_batch_remaining[batch_ref] -= 1
                if self.stored_batch_remaining[batch_ref] == 0:
                    self.stored_batches.pop(batch_ref)
                    self.stored_batch_sizes.pop(batch_ref)
                    self.stored_batch_remaining.pop(batch_ref)
