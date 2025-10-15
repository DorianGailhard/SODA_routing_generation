import torch

from .optimizer import Optimizer

class Reinforce(Optimizer):
    def __init__(self, gamma=0.99):
        """
        Initialize the REINFORCE agent.

        Args:
        - gamma (float): Discount factor for future rewards (default is 0.99).
        """
        self.gamma = gamma

    def __call__(self, optimizer, returns, log_probs, **kwargs):
        """
        Update the policy using the REINFORCE algorithm.

        Args:
        - optimizer (torch.optim.Optimizer): The optimizer.
        - returns (torch.Tensor): Returns from the old policy. Shape: [batch_size]
        - log_probs (torch.Tensor): Action log-probabilities from the current policy.
        """
        # Compute the loss (policy gradient loss)
        loss = torch.sum(log_probs * returns)  # We want to minimize the return (i.e. wirelength)

        # Perform the optimization step
        optimizer.zero_grad()  # Clear previous gradients
        loss.backward()  # Backpropagate to compute gradients
        optimizer.step()  # Update the policy network parameters
        
        return {"loss": loss.mean().item()}