import torch
import torch.nn.functional as F

from .optimizer import Optimizer

class PPO(Optimizer):
    def __init__(
            self,
            clip_epsilon=0.2,
            value_coef=0.5,
            entropy_coef=0.002,
            clip_value_loss=True,
            normalize_advantages=True,
            entropy_decay_rate=0.9999,
            reg_logits_coef=0.,
            warm_up=1000
        ):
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
        - warm_up (int): Number of steps during which the actor is frozen.
        """
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.clip_value_loss = clip_value_loss
        self.normalize_advantages = normalize_advantages
        self.entropy_decay_rate = entropy_decay_rate
        self.reg_logits_coef = reg_logits_coef
        self.warm_up = warm_up

    def __call__(self, step, returns, log_probs, switch_logits, grouped_logits, placement_logits, **kwargs):
        """
        Perform the PPO policy update.

        Args:
        - step (int): Current step.
        - returns (torch.Tensor): Returns from the old policy. Shape: [batch_size]
        - log_probs (torch.Tensor): Action log-probabilities from the current policy.
        - switch_logits, grouped_logits, placement_logits (torch.Tensor): Logits for the actions.
        - kwargs: Extra PPO-specific arguments:
            - old_log_probs (torch.Tensor): Log probs of actions taken (from old policy).
            - values (torch.Tensor): Value predictions from current policy.
            - old_values (torch.Tensor): Value predictions from old policy.
            - advantages (torch.Tensor): Advantages computed using the old policy.
            - entropy_expansion, entropy_route, entropy_placement (torch.Tensor): Entropy from current policy.
        """
        old_log_probs = kwargs["old_log_probs"].detach()              # shape: [batch_size]
        values = kwargs["values"]                                     # shape: [batch_size]
        old_values = kwargs["old_values"].detach()                    # shape: [batch_size]
        advantages = kwargs["advantages"].detach()                    # shape: [batch_size]
        entropy_expansion = kwargs["entropy_expansion"]               # shape: [batch_size]
        entropy_route = kwargs["entropy_route"]                       # shape: [batch_size]
        entropy_placement = kwargs["entropy_placement"]               # shape: [batch_size]
        
        # Normalize advantages
        if self.normalize_advantages:
            advantages_for_loss = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        else:
            advantages_for_loss = advantages
        
        # Policy loss
        ratios = torch.exp(log_probs - old_log_probs)
        surr1 = ratios * advantages_for_loss
        surr2 = torch.clamp(ratios, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages_for_loss
        policy_loss = -torch.mean(torch.min(surr1, surr2))
        
        # Entropy loss
        entropy_coef = (self.entropy_coef * self.entropy_decay_rate ** max(0, step - self.warm_up)) # Decay entropy coef
        entropy_loss = entropy_expansion.mean() + entropy_route.mean() + entropy_placement.mean()
        
        # Clipped value loss
        if self.clip_value_loss:
            value_loss_unclipped = (values - returns)**2
            values_clipped = old_values + torch.clamp(values - old_values, -self.clip_epsilon, self.clip_epsilon)
            value_loss_clipped = (values_clipped - returns)**2
            value_loss = torch.mean(torch.max(value_loss_unclipped, value_loss_clipped))
        else:
            value_loss = torch.mean((values - returns)**2)
            
        # Total loss
        if step > self.warm_up:
            total_loss = self.value_coef * value_loss + policy_loss - entropy_coef * entropy_loss
            total_loss_value = total_loss.item()
        else:
            total_loss = self.value_coef * value_loss
            total_loss_value = (total_loss + policy_loss - entropy_coef * entropy_loss).item() # To avoid a discontinuity when actor is unfrozen
        
        # Add regularization
        if step > self.warm_up:
            reg_loss = self.reg_logits_coef * (
                torch.mean(switch_logits**2)
                + torch.mean(grouped_logits**2)
                + torch.mean(placement_logits**2)
            )
            
            total_loss = total_loss + reg_loss
        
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
            "advantages_normalized_max_abs": advantages_for_loss.abs().max().item(),
            "entropy": entropy_loss.item(),
            "entropy_expansion": entropy_expansion.mean().item(),
            "entropy_route": entropy_route.mean().item(),
            "entropy_placement": entropy_placement.mean().item(),
            "clip_fraction": clip_fraction,
            "value_pred_mean": values.mean().item(),
            "value_pred_std": values.std().item()
        }