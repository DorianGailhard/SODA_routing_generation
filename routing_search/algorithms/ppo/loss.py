"""Clipped PPO-EWMA policy and normalized value regression losses."""

import math

import torch as th
import torch.nn.functional as F

from routing_search.training.metrics import value_metrics


# ===========================================================================
# Loss
# ===========================================================================

def _selected_log_probs(policy_out, actions):
    """Gather chosen actions from the packed policy without a dense lookup table."""
    n_samples = actions.numel()
    if policy_out.actions.numel() == 0:
        log_probs = th.zeros_like(actions, dtype=th.float)
        return log_probs, log_probs.new_zeros(())

    policy_batch = policy_out.batch_ids()
    row_log_probs = policy_out.log_probs
    log_probs = row_log_probs.new_zeros(n_samples)
    selected = policy_out.actions == actions[policy_batch]
    log_probs.scatter_add_(0, policy_batch[selected], row_log_probs[selected])

    probs = row_log_probs.exp()
    entropy = row_log_probs.new_zeros(n_samples).scatter_add_(
        0,
        policy_batch,
        -(probs * row_log_probs),
    )
    return log_probs, entropy.mean()


def ppo_loss(
    batch,
    policy_out,
    value,
    normalized_value,
    normalized_target,
    clip_coef,
    value_coef,
    entropy_coef,
    prox_policy_out=None,
    imp_samp_max=100.0,
    n_tasks=None,
):
    target = batch.target
    # Policy loss: clip updates around the behavior or proximal policy.
    actions = target.actions.long()
    behavior_log_probs = target.behavior_log_probs
    advantages = target.advantages

    log_probs, entropy = _selected_log_probs(policy_out, actions)
    proximal_log_probs = behavior_log_probs
    if prox_policy_out is not None:
        proximal_log_probs, _ = _selected_log_probs(
            prox_policy_out,
            actions,
        )

    behavior_log_ratio = log_probs - behavior_log_probs
    behavior_ratio = behavior_log_ratio.exp()
    proximal_log_ratio = log_probs - proximal_log_probs
    proximal_ratio = proximal_log_ratio.exp()

    adjusted_behavior_log_probs = behavior_log_probs
    if imp_samp_max is not None and imp_samp_max > 0:
        adjusted_behavior_log_probs = th.maximum(
            behavior_log_probs,
            log_probs.detach() - math.log(imp_samp_max),
        )

    clipped_log_ratio = proximal_log_ratio.clamp(
        math.log(1.0 - clip_coef),
        math.log(1.0 + clip_coef),
    )
    policy_loss = -th.minimum(
        (log_probs - adjusted_behavior_log_probs).exp() * advantages,
        (clipped_log_ratio + proximal_log_probs - adjusted_behavior_log_probs).exp()
        * advantages,
    ).mean()

    # Critic loss: regress normalized scalar return targets.
    value_pred = value.view(-1)
    value_loss = F.mse_loss(
        normalized_value.view(-1),
        normalized_target.view(-1),
    )
    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
    if n_tasks is None:
        n_tasks = (
            int(batch.state.instance_id.max().item()) + 1
            if batch.state.instance_id.numel()
            else 0
        )
    critic_metrics, per_task_quality_metrics = value_metrics(
        value_pred,
        target.returns,
        batch.state.instance_id,
        n_tasks=n_tasks,
    )
    logs = {
        "loss": loss.detach().item(),
        "policy_loss": policy_loss.detach().item(),
        "value_loss": value_loss.detach().item(),
        "entropy": entropy.detach().item(),
        "approx_kl": (0.5 * proximal_log_ratio.square().mean()).detach().item(),
        "behavior_kl": ((behavior_ratio - 1.0) - behavior_log_ratio)
        .mean()
        .detach()
        .item(),
        "clip_frac": ((proximal_ratio - 1.0).abs() > clip_coef)
        .float()
        .mean()
        .detach()
        .item(),
        **critic_metrics,
        "_per_task_value_quality_metrics": per_task_quality_metrics,
    }
    return loss, logs
