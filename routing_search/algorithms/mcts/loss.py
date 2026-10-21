"""MCTS policy cross-entropy and scalar/quantile value losses."""

import torch as th
import torch.nn.functional as F

from routing_search.training.metrics import value_metrics


# ===========================================================================
# Loss
# ===========================================================================

def mcts_loss(
    batch,
    policy_out,
    value,
    normalized_value,
    normalized_target,
    value_coef=0.5,
):
    targets = batch.target
    device = value.device
    n_samples = value.size(0)

    # Policy loss: match the improved MCTS action distribution.
    policy_loss = th.zeros((), device=device)
    policy_stats = {}

    if targets.policy_actions.numel() > 0 and policy_out.actions.numel() > 0:
        policy_batch = policy_out.batch_ids()
        log_probs = policy_out.log_probs

        max_action = 1 + max(
            int(policy_out.actions.max().item()),
            int(targets.policy_actions.max().item()),
        )
        action_rows = th.full(
            (n_samples, max_action),
            -1,
            dtype=th.int32,
            device=device,
        )
        action_rows[policy_batch, policy_out.actions] = th.arange(
            policy_out.actions.numel(),
            dtype=th.int32,
            device=device,
        )
        rows = action_rows[targets.policy_batch, targets.policy_actions]
        active = rows >= 0

        if active.any():
            batch_ids = targets.policy_batch[active]
            target_probs = targets.policy_probs[active]
            prob_sums = th.zeros(n_samples, device=device).scatter_add_(
                0,
                batch_ids,
                target_probs,
            )
            target_probs = target_probs / prob_sums[batch_ids].clamp_min(1e-9)
            losses = th.zeros(n_samples, device=device).scatter_add_(
                0,
                batch_ids,
                -(target_probs * log_probs[rows[active].long()]),
            )
            active_samples = prob_sums > 0
            policy_loss = losses[active_samples].mean()

            probs = log_probs.exp()
            entropy = th.zeros(n_samples, device=device).scatter_add_(
                0,
                policy_batch,
                -(probs * log_probs),
            )
            target_entropy = th.zeros(n_samples, device=device).scatter_add_(
                0,
                batch_ids,
                -(target_probs * target_probs.clamp_min(1e-9).log()),
            )
            mean_target_entropy = target_entropy[active_samples].mean()
            policy_stats = {
                "policy_entropy": entropy[active_samples].mean(),
                "policy_target_entropy": mean_target_entropy,
                "policy_kl": (policy_loss - mean_target_entropy).clamp_min(0.0),
                "policy_prob_max": target_probs.max(),
            }

    # Critic loss: fit normalized return targets with scalar MSE or quantile Huber loss.
    value_pred = value.squeeze(-1) if value.ndim == 2 and value.size(1) == 1 else value
    value_target = targets.returns
    normalized_pred = (
        normalized_value.squeeze(-1)
        if normalized_value.ndim == 2 and normalized_value.size(1) == 1
        else normalized_value
    )
    if value_pred.ndim == 2:
        if value_target.shape != value_pred.shape:
            raise ValueError("Quantile value targets must match critic outputs")
        n_quantiles = value_pred.size(1)
        taus = (
            th.arange(n_quantiles, device=device, dtype=value.dtype) + 0.5
        ) / n_quantiles
        errors = normalized_target - normalized_pred
        huber = F.smooth_l1_loss(normalized_pred, normalized_target, reduction="none")
        value_loss = (
            th.abs(taus - (errors.detach() < 0).to(value.dtype)) * huber
        ).mean()
        upper_count = n_quantiles // 4
        metric_pred = value_pred[:, -upper_count:].mean(dim=-1)
        metric_target = value_target[:, -upper_count:].mean(dim=-1)
    else:
        value_loss = F.mse_loss(normalized_pred, normalized_target)
        metric_pred = value_pred
        metric_target = value_target
    loss = policy_loss + value_coef * value_loss
    n_tasks = (
        int(batch.state.instance_id.max().item()) + 1
        if batch.state.instance_id.numel()
        else 0
    )
    critic_metrics, per_task_quality_metrics = value_metrics(
        metric_pred,
        metric_target,
        batch.state.instance_id,
        n_tasks=n_tasks,
    )

    logs = {
        "loss": loss.detach().item(),
        "policy_loss": policy_loss.detach().item(),
        "value_loss": value_loss.detach().item(),
        **{key: metric.detach().item() for key, metric in policy_stats.items()},
        **critic_metrics,
        "_per_task_value_quality_metrics": per_task_quality_metrics,
    }
    return loss, logs
