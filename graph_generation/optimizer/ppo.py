import torch
import torch.nn.functional as F

from .optimizer import Optimizer

class PPO(Optimizer):
    def __init__(self, clip_epsilon=0.2, value_coef=0.5, entropy_coef=0.002, clip_value_loss=True, entropy_decay_rate=0.9999, warm_up_n=3_000):
        """
        Initialize the PPO agent.

        Args:
        - clip_epsilon (float): Clipping epsilon for PPO updates.
        - value_coef (float): Coefficient for the value loss.
        - entropy_coef (float): Coefficient for the entropy bonus.
        - clip_value_loss (bool): Use the clipped loss for value.
        - entropy_decay_rate (float): Coefficient in the exponential entropy coef decay.
        - warm_up_n (int): Number of steps during which the actor model is frozen and only critic is trained.
        """
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.clip_value_loss = clip_value_loss
        self.entropy_decay_rate = entropy_decay_rate
        self.warm_up_n = warm_up_n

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
        old_log_probs = kwargs["old_log_probs"]                   # shape: [batch_size]
        values = kwargs["values"]                                 # shape: [batch_size]
        old_values = kwargs["old_values"]                         # shape: [batch_size]
        advantages = kwargs["advantages"]                         # shape: [batch_size]
        entropy = kwargs["entropy"]                               # shape: [batch_size]
        
        # Ratio of new to old policy probabilities
        ratios = torch.exp(log_probs - old_log_probs)
        
        # Clipped surrogate objective
        surr1 = ratios * advantages
        surr2 = torch.clamp(ratios, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
        
        # Losses
        policy_loss = -torch.mean(torch.min(surr1, surr2))
        
        entropy_coef = (self.entropy_coef * self.entropy_decay_rate ** step) # Decay entropy coef
        entropy_loss = entropy.mean()
        
        # Clipped value loss
        if self.clip_value_loss:
            values_clipped = old_values + torch.clamp(values - old_values, -self.clip_epsilon, self.clip_epsilon)
            value_loss_unclipped = F.smooth_l1_loss(values, returns)
            value_loss_clipped = (values_clipped - returns) ** 2
            value_loss = torch.mean(torch.max(value_loss_unclipped, value_loss_clipped))
        else:
            value_loss = F.smooth_l1_loss(values, returns)
        
        # If outside warm up regime, train everything
        if step >= self.warm_up_n:
            total_loss = self.value_coef * value_loss + policy_loss - entropy_coef * entropy_loss
            total_loss_value = total_loss.item()
        else:
        # Else train only the critic
            total_loss = self.value_coef * value_loss + 0.0 * (policy_loss - entropy_coef * entropy_loss) # * 0.0 to force gradient flow (needed for multi-gpu)
            total_loss_value = (self.value_coef * value_loss + policy_loss - entropy_coef * entropy_loss).item()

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
            "entropy": entropy_loss.item(),
            "clip_fraction": clip_fraction,
            "value_pred_mean": values.mean().item(),
            "value_pred_std": values.std().item(),
            "returns_mean": returns.mean().item(),
            "returns_std": returns.std().item(),
        }