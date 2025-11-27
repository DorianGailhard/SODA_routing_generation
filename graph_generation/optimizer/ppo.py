import torch
import torch.nn.functional as F

from .optimizer import Optimizer

class PPO(Optimizer):
    def __init__(self, clip_epsilon=0.2, value_coef=0.5, entropy_coef=0.002, clip_value_loss=True, normalize_advantages=True, entropy_decay_rate=0.9999):
        """
        Initialize the PPO agent.

        Args:
        - clip_epsilon (float): Clipping epsilon for PPO updates.
        - value_coef (float): Coefficient for the value loss.
        - entropy_coef (float): Coefficient for the entropy bonus.
        - clip_value_loss (bool): Use the clipped loss for value.
        - normalize_advantages (bool): Normalize advantages before computing the loss.
        - entropy_decay_rate (float): Coefficient in the exponential entropy coef decay.
        - reg_logits_coef (float): Regularization coefficient for the logits outputted by the model.
        """
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.clip_value_loss = clip_value_loss
        self.normalize_advantages = normalize_advantages
        self.entropy_decay_rate = entropy_decay_rate

    def __call__(self, step, returns, log_probs, **kwargs):
        """
        Perform the PPO policy update.

        Args:
        - step (int): Current step.
        - returns (torch.Tensor): Returns from the old policy. Shape: [batch_size]
        - log_probs (torch.Tensor): Action log-probabilities from the current policy.
        - kwargs: Extra PPO-specific arguments:
            - old_log_probs (torch.Tensor): Log probs of actions taken (from old policy).
            - values (torch.Tensor): Value predictions from current policy.
            - old_values (torch.Tensor): Value predictions from old policy.
            - advantages (torch.Tensor): Advantages computed using the old policy.
            - entropy (torch.Tensor): Entropy from current policy.
        """
        old_log_probs = kwargs["old_log_probs"].detach()              # shape: [batch_size]
        values = kwargs["values"]                                     # shape: [batch_size]
        old_values = kwargs["old_values"].detach()                    # shape: [batch_size]
        advantages = kwargs["advantages"].detach()                    # shape: [batch_size]
        entropy = kwargs["entropy"]                                   # shape: [batch_size]
        
        # Normalize advantages
        if self.normalize_advantages:
            normalized_advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Policy loss
        ratios = torch.exp(log_probs - old_log_probs)
        surr1 = ratios * normalized_advantages
        surr2 = torch.clamp(ratios, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * normalized_advantages
        
        policy_loss = -torch.mean(torch.min(surr1, surr2))
        
        # Entropy loss
        entropy_coef = (self.entropy_coef * self.entropy_decay_rate ** step) # Decay entropy coef
        entropy_loss = entropy.mean()
        
        # Clipped value loss
        if self.clip_value_loss:
            value_loss_unclipped = (values - returns)**2
            values_clipped = old_values + torch.clamp(values - old_values, -self.clip_epsilon, self.clip_epsilon)
            value_loss_clipped = (values_clipped - returns)**2
            value_loss = torch.mean(torch.max(value_loss_unclipped, value_loss_clipped))
        else:
            value_loss = torch.mean((values - returns)**2)
        
        # Total loss
        total_loss = self.value_coef * value_loss + policy_loss - entropy_coef * entropy_loss
        total_loss_value = total_loss.item()

        # --- Diagnostics ---
        with torch.no_grad():
            # 1. Fraction of updates where ratio was clipped
            clip_fraction = torch.mean((torch.abs(ratios - 1.0) > self.clip_epsilon).float()).item()

            # 2. Value RMSE (same units as reward)
            value_rmse = torch.sqrt(F.mse_loss(values, returns)).item()

            # 3. Explained variance: 1 - Var(V - R) / Var(R)
            var_y = torch.var(returns)
            explained_variance = 1.0 - torch.var(returns - values) / (var_y + 1e-8)
            explained_variance = explained_variance.item()

            # 4. Advantage normalization diagnostics
            adv_mean = advantages.mean().item()
            adv_std = advantages.std().item()

        # --- Return losses and metrics ---
        return total_loss, {
            "total_loss": total_loss_value,
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "value_rmse": value_rmse,
            "explained_variance": explained_variance,
            "advantages_mean": adv_mean,
            "advantages_std": adv_std,
            "advantages_normalized_max_abs": normalized_advantages.abs().max().item(),
            "entropy": entropy_loss.item(),
            "clip_fraction": clip_fraction,
            "value_pred_mean": values.mean().item(),
            "value_pred_std": values.std().item(),
            "returns_mean": returns.mean().item(),
            "returns_std": returns.std().item(),
        }