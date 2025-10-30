import torch

from .optimizer import Optimizer

class PPO(Optimizer):
    def __init__(self, clip_epsilon=0.2, value_coef=0.5, entropy_coef=0.002, clip_value_loss=True, entropy_decay_rate=0.9999):
        """
        Initialize the PPO agent.

        Args:
        - clip_epsilon (float): Clipping epsilon for PPO updates.
        - value_coef (float): Coefficient for the value loss.
        - entropy_coef (float): Coefficient for the entropy bonus.
        """
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.clip_value_loss = clip_value_loss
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
        entropy_loss = entropy.mean()
        
        # Clipped value loss
        if self.clip_value_loss:
            values_clipped = old_values + torch.clamp(values - old_values, -self.clip_epsilon, self.clip_epsilon)
            value_loss_unclipped = (values - returns) ** 2
            value_loss_clipped = (values_clipped - returns) ** 2
            value_loss = torch.mean(torch.max(value_loss_unclipped, value_loss_clipped))
        else:
            value_loss = torch.mean((values - returns) ** 2)
        
        entropy_coef = (self.entropy_coef * self.entropy_decay_rate ** step) # Decay entropy coef
        total_loss = policy_loss + self.value_coef * value_loss - entropy_coef * entropy_loss

        # Additional PPO metrics
        with torch.no_grad():
            clip_fraction = torch.mean((torch.abs(ratios - 1.0) > self.clip_epsilon).float()).item()
    
        return total_loss, {
            "advantages": advantages.mean().item(),
            "returns": returns.mean().item(),
            "total_loss": total_loss.item(),
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy_loss.item(),
            "clip_fraction": clip_fraction,
            "value_pred_mean": values.mean().item(),
        }