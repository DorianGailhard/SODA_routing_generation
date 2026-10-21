"""Environment-independent actions, batches, protocols, and logging types."""

from dataclasses import dataclass
from typing import Any, Callable, Protocol

import torch as th


# ===========================================================================
# Environment-neutral actions and policies
# ===========================================================================

@dataclass
class Policy:
    """Legal actions packed by state; ptr delimits each state's distribution.

    Mode and action codes are interpreted only by the environment. States with
    no legal actions have an empty interval, including terminal states.
    """

    mode: th.Tensor
    actions: th.Tensor
    log_probs: th.Tensor
    ptr: th.Tensor

    @property
    def probs(self):
        return self.log_probs.exp()


    @classmethod
    def from_logits(cls, mode, actions, logits, ptr):
        """Normalize packed scores independently for each graph."""
        graphs = th.repeat_interleave(
            th.arange(mode.numel(), device=mode.device), ptr.diff()
        )
        maxima = logits.new_full((mode.numel(),), -th.inf)
        maxima.scatter_reduce_(0, graphs, logits, reduce="amax", include_self=True)
        shifted = logits - maxima[graphs]
        normalizers = logits.new_zeros(mode.numel())
        normalizers.scatter_add_(0, graphs, shifted.exp())
        return cls(mode, actions, shifted - normalizers[graphs].log(), ptr)


    def batch_ids(self):
        counts = self.ptr.diff()
        return th.repeat_interleave(
            th.arange(self.mode.numel(), device=self.mode.device), counts
        )


    @th.no_grad()
    def greedy(self):
        """Choose one action per graph, taking the first action when scores tie."""
        batch = self.batch_ids()
        maxima = self.log_probs.new_full((self.mode.numel(),), -th.inf)
        maxima.scatter_reduce_(0, batch, self.log_probs, reduce="amax", include_self=True)
        positions = th.arange(self.actions.numel(), device=self.actions.device)
        winners = positions.masked_fill(
            self.log_probs != maxima[batch], self.actions.numel()
        )
        selected = self.ptr.new_full((self.mode.numel(),), self.actions.numel())
        selected.scatter_reduce_(0, batch, winners, reduce="amin", include_self=True)
        active = self.ptr.diff() > 0
        codes = th.zeros_like(self.mode)
        codes[active] = self.actions[selected[active]]
        return Action(self.mode.masked_fill(~active, -1), codes)


    @th.no_grad()
    def sample(self):
        """Sample each packed distribution with independent Gumbel perturbations."""
        noise = -th.empty_like(self.log_probs).exponential_().log()
        return Policy(self.mode, self.actions, self.log_probs + noise, self.ptr).greedy()


    def to(self, device):
        return Policy(
            mode=self.mode.to(device),
            actions=self.actions.to(device),
            log_probs=self.log_probs.to(device),
            ptr=self.ptr.to(device),
        )


    @classmethod
    def batch(cls, policies):
        counts = th.cat([policy.ptr.diff() for policy in policies])
        return cls(
            mode=th.cat([policy.mode for policy in policies]),
            actions=th.cat([policy.actions for policy in policies]),
            log_probs=th.cat([policy.log_probs for policy in policies]),
            ptr=th.cat([counts.new_zeros(1), counts.cumsum(0)]),
        )


    @classmethod
    def unbatch(cls, policy, batch_groups):
        """Extract graph groups, preserving their requested order and empty rows."""
        policies = []
        for graphs in batch_groups:
            graphs = th.as_tensor(graphs, dtype=th.long, device=policy.mode.device)
            counts = policy.ptr[graphs + 1] - policy.ptr[graphs]
            ptr = th.cat([counts.new_zeros(1), counts.cumsum(0)])
            positions = th.repeat_interleave(policy.ptr[graphs] - ptr[:-1], counts)
            positions = positions + th.arange(positions.numel(), device=positions.device)
            policies.append(
                cls(
                    mode=policy.mode[graphs],
                    actions=policy.actions[positions],
                    log_probs=policy.log_probs[positions],
                    ptr=ptr,
                )
            )
        return policies



@dataclass
class Action:
    """One environment-defined mode and action code for each state in a batch."""

    mode: th.Tensor
    code: th.Tensor

    def to(self, device):
        return Action(
            mode=self.mode.to(device),
            code=self.code.to(device),
        )


    @classmethod
    def batch(cls, actions):
        return cls(
            mode=th.cat([action.mode for action in actions]),
            code=th.cat([action.code for action in actions]),
        )


# ===========================================================================
# Generic replay batches
# ===========================================================================

@dataclass
class Batch:
    state: Any
    target: Any

    @classmethod
    def batch(cls, batches):
        state_type = type(batches[0].state)
        target_type = type(batches[0].target)
        return cls(
            state=state_type.batch([batch.state for batch in batches]),
            target=target_type.batch([batch.target for batch in batches]),
        )


    @classmethod
    def unbatch(cls, batch, batch_groups):
        states = type(batch.state).unbatch(batch.state, batch_groups)
        targets = type(batch.target).unbatch(batch.target, batch_groups)
        return [cls(state, target) for state, target in zip(states, targets)]


    def to(self, device):
        return Batch(
            state=self.state.to(device),
            target=self.target.to(device),
        )


# ===========================================================================
# Generic environment output contracts
# ===========================================================================

@dataclass
class EvaluationArtifacts:
    """Environment-owned sample and metrics; the consumer calls cleanup once."""

    sample: Any
    metrics: dict[str, float]
    visualization: Any = None
    cleanup: Callable[[], None] | None = None



@dataclass
class CollectionOutput:
    """Collection logs and candidate (instance, reward, state reference) records.

    Candidates remain live until the trainer logs them and releases their refs.
    Algorithms own target construction and insertion into the replay buffer.
    """

    logs: dict[str, Any]
    candidates: list[tuple[int, float, int]]



@dataclass
class LogImage:
    data: Any



class Environment(Protocol):
    """Adapt domain states and models to the shared collection interface.

    Contexts support len(), integer indexing, and name(instance_id). State
    batches expose instance_id, mode, reward, and is_terminal tensors, plus
    to(), batch(), and unbatch(). Critic outputs have shape [states, outputs];
    only the algorithm assigns meaning to those outputs.
    """

    def to(self, device): ...


    def get_init(self, context, batch_size=1, instance_ids=None): ...


    def apply_action(self, state, action: Action, context): ...


    def evaluate_model(self, context, state, model): ...


    def create_state_bank(self, capacity, context, device): ...


    def max_policy_actions(self, context) -> int: ...


    def trajectory_state_capacity(self, instance) -> int: ...


    def evaluation_artifacts(self, state, context) -> EvaluationArtifacts: ...



class StateBuffer(Protocol):
    """Environment-owned storage whose reads return independent state batches."""

    capacity: int

    def clear_slots(self): ...


    def allocate_slots(self, instance_ids) -> list[int]: ...


    def release_slots(self, sample_ids: list[int]): ...


    def owners_for_refs(self, refs): ...


    def write(self, sample_ids: list[int], state): ...


    def read(self, ref_groups): ...


    def get_batch(self, refs: list[int]) -> Any: ...


