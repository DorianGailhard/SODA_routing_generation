"""Generic replay storage and grouped minibatch sampling."""

from collections import deque

import torch as th

from routing_search.runtime.types import Batch


# ===========================================================================
# Replay buffer
# ===========================================================================

class ReplayBuffer:
    """Retain recent collections, or replace them on each push when unset.

    Sampling walks a shuffled order. An incomplete tail is skipped when the
    next minibatch would cross it, then a fresh permutation is drawn.
    """

    def __init__(self, max_collections=None, device: str = "cuda"):
        self.max_collections = None if max_collections is None else int(max_collections)
        self.device = device

        self.storage = None
        self.collection_sizes = deque()
        self.num_samples = 0

        self.sample_offset = 0
        self.sample_order = None


    def push(self, batch: Batch):
        new_batch = batch.to(self.device)
        # Mode -1 marks states excluded from policy training by the environment.
        new_size = new_batch.state.mode.numel()
        idx = th.arange(new_size, device=self.device)[new_batch.state.mode != -1]
        new_batch = Batch.unbatch(
            new_batch,
            [idx],
        )[0].to(self.device)
        new_size = int(idx.numel())

        if self.max_collections is None or self.storage is None:
            self.storage = new_batch
            self.collection_sizes.clear()
            self.collection_sizes.append(new_size)
            self.num_samples = new_size
        else:
            self.storage = Batch.batch([self.storage, new_batch]).to(self.device)
            self.collection_sizes.append(new_size)
            self.num_samples += new_size

            if len(self.collection_sizes) > self.max_collections:
                drop = self.collection_sizes.popleft()
                keep = th.arange(drop, self.num_samples, device=self.device)
                self.storage = Batch.unbatch(self.storage, [keep])[0].to(self.device)
                self.num_samples -= drop

        self.sample_order = None
        self.sample_offset = 0


    def sample(self, batch_size: int) -> Batch:
        if (
            self.sample_order is None
            or self.sample_offset + batch_size > self.num_samples
        ):
            self.sample_order = th.randperm(self.num_samples, device=self.device)
            self.sample_offset = 0

        # Track the sample offset, since accumulated microbatches can differ in size.
        selected = self.sample_order[
            self.sample_offset : self.sample_offset + batch_size
        ]
        self.sample_offset += selected.numel()

        return Batch.unbatch(
            self.storage,
            [selected],
        )[0].to(self.device)
