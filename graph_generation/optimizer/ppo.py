import torch

from .optimizer import Optimizer

class PPO(Optimizer):
    def __init__(self, gamma=0.99, clip_epsilon=0.2, value_coef=0.5, entropy_coef=0.002):
        """
        Initialize the PPO agent.

        Args:
        - gamma (float): Discount factor for future rewards.
        - clip_epsilon (float): Clipping epsilon for PPO updates.
        - value_coef (float): Coefficient for the value loss.
        - entropy_coef (float): Coefficient for the entropy bonus.
        """
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef

    def __call__(self, optimizer, returns, log_probs, **kwargs):
        """
        Perform the PPO policy update.

        Args:
        - optimizer (torch.optim.Optimizer): The optimizer.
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
        
        # Normalize advantages and returns
        advantages_normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        returns_normalized = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        # Ratio of new to old policy probabilities
        ratios = torch.exp(log_probs - old_log_probs)
        
        # Clipped surrogate objective
        surr1 = ratios * advantages_normalized
        surr2 = torch.clamp(ratios, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages_normalized
        
        # Losses
        policy_loss = -torch.mean(torch.min(surr1, surr2))
        entropy_loss = entropy.mean()
        
        # Clipped value loss
        values_clipped = old_values + torch.clamp(values - old_values, -self.clip_epsilon, self.clip_epsilon)
        value_loss_unclipped = (values - returns_normalized) ** 2
        value_loss_clipped = (values_clipped - returns_normalized) ** 2
        value_loss = 0.5 * torch.mean(torch.max(value_loss_unclipped, value_loss_clipped))
        
        total_loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_loss
        
        # Optimization
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # Additional PPO metrics
        with torch.no_grad():
            approx_kl = torch.mean(old_log_probs - log_probs).item()
            clip_fraction = torch.mean((torch.abs(ratios - 1.0) > self.clip_epsilon).float()).item()
    
        return {
            "advantages": advantages.mean().item(),
            "returns": returns.mean().item(),
            "total_loss": total_loss.item(),
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy_loss.item(),
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
            "value_pred_mean": values.mean().item(),
        }