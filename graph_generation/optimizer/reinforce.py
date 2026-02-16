import torch

from .optimizer import Optimizer

class Reinforce(Optimizer):
    def __init__(self, gamma=0.99, reg_logits_coef=0.):
        """
        Initialize the REINFORCE agent.

        Args:
        - gamma (float): Discount factor for future rewards (default is 0.99).
        """
        self.gamma = gamma
        self.reg_logits_coef = reg_logits_coef

    def __call__(self, step, returns, log_probs, switch_logits, grouped_logits, placement_logits, **kwargs):
        """
        Update the policy using the REINFORCE algorithm.

        Args:
        - step (int): Current step.
        - returns (torch.Tensor): Returns from the old policy. Shape: [batch_size]
        - log_probs (torch.Tensor): Action log-probabilities from the current policy.
        - switch_logits, grouped_logits, placement_logits (torch.Tensor): Logits for the actions.
        """
        # Compute the loss (policy gradient loss)
        loss = torch.sum(log_probs * returns)  # We want to minimize the return (i.e. wirelength)
        
        # Add regularization
        reg_loss = self.reg_logits_coef * (
            torch.mean(switch_logits**2)
            + torch.mean(grouped_logits**2)
            + torch.mean(placement_logits**2)
        )
        
        loss = loss + reg_loss

        return loss, {"loss": loss.mean().item()}