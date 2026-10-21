"""PPO rollout targets and selected Monte Carlo/GAE return estimator."""

from dataclasses import dataclass

import numpy as np
import torch as th

from . import kernels


# ===========================================================================
# Targets
# ===========================================================================

@dataclass
class PPOTargets:
    actions: th.Tensor
    behavior_log_probs: th.Tensor
    returns: th.Tensor
    advantages: th.Tensor

    @classmethod
    def batch(cls, targets):
        return cls(
            actions=th.cat([target.actions for target in targets]),
            behavior_log_probs=th.cat(
                [target.behavior_log_probs for target in targets]
            ),
            returns=th.cat([target.returns for target in targets]),
            advantages=th.cat([target.advantages for target in targets]),
        )


    @classmethod
    def unbatch(cls, targets, batch_groups):
        return [
            cls(
                actions=targets.actions[selected],
                behavior_log_probs=targets.behavior_log_probs[selected],
                returns=targets.returns[selected],
                advantages=targets.advantages[selected],
            )
            for selected in batch_groups
        ]


    def to(self, device):
        return PPOTargets(
            actions=self.actions.to(device),
            behavior_log_probs=self.behavior_log_probs.to(device),
            returns=self.returns.to(device),
            advantages=self.advantages.to(device),
        )


# ===========================================================================
# Trajectory return targets
# ===========================================================================

def trajectory_targets(transitions, gamma, gae_lambda, estimator):
    """Build targets for one completed trajectory, with zero terminal bootstrap."""
    actions = th.tensor(
        [transition["action"] for transition in transitions],
        dtype=th.long,
    )
    behavior_log_probs = th.tensor(
        [transition["behavior_log_prob"] for transition in transitions],
        dtype=th.float,
    )
    rewards = np.asarray([t["reward"] for t in transitions], dtype=np.float64)
    values = np.asarray([t["value"] for t in transitions], dtype=np.float64)
    dones = np.asarray([t["done"] for t in transitions], dtype=np.bool_)

    if estimator == "monte_carlo":
        returns, advantages = kernels.monte_carlo_returns(
            rewards,
            values,
            dones,
            0.0,
            float(gamma),
        )
    elif estimator == "gae":
        returns, advantages = kernels.gae_returns(
            rewards,
            values,
            dones,
            0.0,
            float(gamma),
            float(gae_lambda),
        )
    else:
        raise ValueError(f"Unknown PPO return estimator: {estimator}")

    returns = th.from_numpy(returns).float()
    advantages = th.from_numpy(advantages).float()

    return PPOTargets(
        actions=actions,
        behavior_log_probs=behavior_log_probs,
        returns=returns,
        advantages=advantages,
    )
