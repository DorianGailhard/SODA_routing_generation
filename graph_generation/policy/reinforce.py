import torch

class Reinforce:
    def __init__(self, gamma=0.99):
        """
        Initialize the REINFORCE agent.

        Args:
        - gamma (float): Discount factor for future rewards (default is 0.99).
        """
        self.gamma = gamma

    def __call__(self, model, optimizer, reward_each_step, probs):
        """
        Update the policy using the REINFORCE algorithm.

        Args:
        - model (nn.Module): The policy network to update.
        - optimizer (torch.optim.Optimizer): The optimizer to use.
        - reward_each_step (torch.Tensor): A tensor of rewards for each step in the episode.
        - probs (torch.Tensor): Probabilities for the chosen actions.
        """
        # Compute returns (discounted cumulative rewards)
        returns = self.compute_returns(reward_each_step)

        # Compute logprobs
        log_probs = torch.log(probs)
            
        # Compute the loss (policy gradient loss)
        loss = torch.sum(log_probs * returns)  # We want to minimize the return

        # Perform the optimization step
        optimizer.zero_grad()  # Clear previous gradients
        loss.backward()  # Backpropagate to compute gradients
        optimizer.step()  # Update the policy network parameters
        
        return returns

    def compute_returns(self, rewards):
        """
        Compute the returns (discounted rewards) from the rewards tensor using the correct formula.
    
        Args:
        - rewards (torch.Tensor): A tensor of rewards at each timestep (shape: [batch_size, num_steps]).
        
        Returns:
        - returns (torch.Tensor): A tensor of returns (shape: [batch_size, num_steps]).
        """
        batch_size, num_steps = rewards.shape
    
        # Step 1: Multiply by the gamma powers (gamma^0, gamma^1, ..., gamma^(num_steps-1))
        gamma_powers = self.gamma ** torch.arange(num_steps, device=rewards.device).unsqueeze(0)
        rewards_with_gamma = rewards * gamma_powers
        
        # Step 1: Reverse the rewards tensor
        rewards_reversed = rewards_with_gamma.flip(dims=[1])
    
        # Step 3: Cumulative sum of rewards * gamma powers (from the last step)
        cumulative_returns = torch.cumsum(rewards_reversed, dim=1)
    
        # Step 4: Reverse the cumulative returns to original order
        cumulative_returns = cumulative_returns.flip(dims=[1])
    
        # Step 5: Divide by gamma powers to remove the unnecessary powers of gamma
        returns = cumulative_returns / gamma_powers
    
        return returns