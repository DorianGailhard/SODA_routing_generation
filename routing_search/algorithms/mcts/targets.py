"""Ragged improved-policy targets and damped realized-return supervision."""

from dataclasses import dataclass

import numpy as np
import torch as th


# ===========================================================================
# Targets
# ===========================================================================

@dataclass
class MCTSTargets:
    returns: th.Tensor
    policy_batch: th.Tensor
    policy_actions: th.Tensor
    policy_probs: th.Tensor

    @classmethod
    def batch(cls, targets):
        returns = th.cat([target.returns for target in targets])
        device = returns.device
        sample_counts = th.tensor(
            [target.returns.size(0) for target in targets],
            dtype=th.long,
            device=device,
        )
        offsets = th.cat([sample_counts.new_zeros(1), sample_counts.cumsum(0)[:-1]])
        policy_counts = th.tensor(
            [target.policy_batch.numel() for target in targets],
            dtype=th.long,
            device=device,
        )
        policy_batch = th.cat([target.policy_batch for target in targets])
        policy_batch = policy_batch + th.repeat_interleave(offsets, policy_counts)

        return cls(
            returns=returns,
            policy_batch=policy_batch,
            policy_actions=th.cat([target.policy_actions for target in targets]),
            policy_probs=th.cat([target.policy_probs for target in targets]),
        )


    @classmethod
    def unbatch(cls, targets, batch_groups):
        """Select each group and remap its policy targets to local state indices."""
        device = targets.returns.device
        groups = []
        for selected in batch_groups:
            selected = th.as_tensor(selected, dtype=th.long, device=device)
            batch_remap = th.full(
                (targets.returns.size(0),), -1, dtype=th.long, device=device,
            )
            batch_remap[selected] = th.arange(selected.numel(), device=device)
            remapped_policy_batch = batch_remap[targets.policy_batch]
            keep = remapped_policy_batch >= 0
            groups.append(cls(
                returns=targets.returns[selected],
                policy_batch=remapped_policy_batch[keep],
                policy_actions=targets.policy_actions[keep],
                policy_probs=targets.policy_probs[keep],
            ))
        return groups


    def to(self, device):
        return MCTSTargets(
            returns=self.returns.to(device),
            policy_batch=self.policy_batch.to(device),
            policy_actions=self.policy_actions.to(device),
            policy_probs=self.policy_probs.to(device),
        )


# ===========================================================================
# Critic return targets
# ===========================================================================

def _damped_return_target(prior_value, observed_return, improvement_step_size):
    """Take an outer EMA step for each frozen return quantile."""
    prior = np.asarray(prior_value, dtype=np.float32)
    target = prior + float(improvement_step_size) * (float(observed_return) - prior)
    return float(target) if target.ndim == 0 else target
