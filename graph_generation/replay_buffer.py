from torch_geometric.data import Batch
import torch as th

from torch_geometric.data import Data
from torch_geometric.typing import SparseTensor
import random

class ReplayBuffer:
    def __init__(self, batch_size_collect, batch_size_eval):
        self.batches = []
        self.rewards = None
        self.log_probs = None
        self.advantages = None
        self.returns = None
        self.values = None
        
        self.batch_size_collect = batch_size_collect
        self.batch_size_eval = batch_size_eval

    def push(self,
         batch,
         adj,
         node_type,
         routes_two_steps,
         routes_three_steps,
         spectral_features,
         switch_positions,
         switch_expansion_true,
         chosen_routes,
         chosen_placement_true,
         reward,
         log_prob,
         value,
         state,
         gamma=0.99,
         lambda_=0.95):
        # Compute advantage and return
        rewards_stacked = th.stack(reward, dim=0)  # [T, batch_size]
        values_stacked = th.stack(value, dim=0)    # [T, batch_size]
        log_probs_stacked = th.stack(log_prob, dim=0)  # [T, batch_size]
        
        T, B = rewards_stacked.shape  # [timesteps, batch_size]
        device = rewards_stacked.device
        
        # Append a 0 for V_{T} since episode ends (no bootstrap)
        next_values = th.cat([values_stacked[1:], th.zeros(1, B, device=device)], dim=0)  # [T, B]
        
        # Temporal-difference residuals δ_t = r_t + γ * V_{t+1} − V_t
        deltas = rewards_stacked + gamma * next_values - values_stacked  # [T, B]
        
        # Vectorized GAE computation using reversed cumulative sum
        gl = gamma * lambda_
        powers = gl ** th.arange(T, device=device, dtype=values_stacked.dtype)   # [1, gl, gl^2, ...]
        inv_powers = 1.0 / powers
        
        # Pre-weight reversed deltas with inverse powers, cumsum, then re-weight and flip back
        deltas_rev = deltas.flip(0) * inv_powers.unsqueeze(1)   # [T, B]
        gae_rev = th.cumsum(deltas_rev, dim=0)                  # [T, B]
        advantages = (gae_rev * powers.unsqueeze(1)).flip(0)    # [T, B]
        
        # Returns = advantage + value
        returns = advantages + values_stacked  # [T, B]
        
        # --- Process all timesteps for each batch ---
        for step in range(T):
            for batch_index in range(self.batch_size_collect):
                batch_step = batch[step]
                
                # Compute masks inline (used only once)
                batch_mask = batch_step == batch_index
                batch_type0_mask = batch_step[node_type[step] == 0] == batch_index
                
                # Compute indices for routes
                num_nodes = batch_mask.sum()
                indices = th.zeros(batch_step.size(0), dtype=th.long, device=device)
                indices[batch_mask] = th.arange(num_nodes, dtype=th.long, device=device)
                
                # Compute route masks inline
                routes_two_mask = batch_step[routes_two_steps[step][:, 0, 0]] == batch_index
                routes_three_mask = batch_step[routes_three_steps[step][:, 0, 0]] == batch_index
                
                routes_two_steps_indices_aligned = indices[
                    routes_two_steps[step][routes_two_mask, :, :]
                ]
                routes_three_steps_indices_aligned = indices[
                    routes_three_steps[step][routes_three_mask, :, :]
                ]
                
                # Handle spectral features
                spec_feat = spectral_features[step][batch_mask] if spectral_features[step] is not None else None
                
                # Handle chosen_placement_true
                chosen_placement = (
                    th.atleast_1d(chosen_placement_true[step][batch_type0_mask])
                    if len(chosen_placement_true) > 0 else None
                )
                
                # Get route indices for chosen_routes (every other element starting at 0)
                routes_two_every_other = batch_step[routes_two_steps[step][::2, 0, 0]] == batch_index
                
                # Push data object
                data = ReducedGraphData(
                    adj=adj[step][batch_mask][:, batch_mask],
                    node_type=node_type[step][batch_mask],
                    routes_two_steps=routes_two_steps_indices_aligned,
                    routes_three_steps=routes_three_steps_indices_aligned,
                    spectral_features=spec_feat,
                    switch_positions=th.atleast_2d(switch_positions[step][batch_type0_mask]),
                    switch_expansion_true=th.atleast_1d(switch_expansion_true[step][batch_type0_mask]),
                    chosen_routes_true=chosen_routes[step][routes_two_every_other],
                    chosen_placement_true=chosen_placement,
                    state=th.atleast_1d(state[step][batch_type0_mask]),
                    last_step_flag=th.tensor(step == T - 1, dtype=th.bool, device=device)
                )
                
                # Store timestep data using vectorized access
                self.batches.append(data)
        
        if self.rewards is None:
            self.rewards = rewards_stacked.reshape(-1)
            self.log_probs = log_probs_stacked.reshape(-1)
            self.values = values_stacked.reshape(-1)
            self.advantages = advantages.reshape(-1)
            self.returns = returns.reshape(-1)
        else:
            self.rewards = th.cat((self.rewards, rewards_stacked.reshape(-1)))
            self.log_probs = th.cat((self.log_probs, log_probs_stacked.reshape(-1)))
            self.values = th.cat((self.values, values_stacked.reshape(-1)))
            self.advantages = th.cat((self.advantages, advantages.reshape(-1)))
            self.returns = th.cat((self.returns, returns.reshape(-1)))
                
    def sample(self):
        indices = random.sample(range(len(self.batches)), self.batch_size_eval)
        return (
            Batch.from_data_list([self.batches[i] for i in indices]),
            self.values[indices],
            self.log_probs[indices],
            self.advantages[indices],
            self.returns[indices]
        )

    def clear(self):
        self.batches = []
        self.rewards = None
        self.log_probs = None
        self.advantages = None
        self.returns = None
        self.values = None



class ReducedGraphData(Data):
    def __init__(self, **kwargs):
        if not kwargs:
            super().__init__()
            return
        
        super().__init__(x=th.zeros(kwargs["adj"].size(0)))
        for key, value in kwargs.items():
            if value is None:
                continue
            elif isinstance(value, int):
                value = th.tensor(value).type(th.long)
            elif isinstance(value, SparseTensor):
                pass
            elif isinstance(value, th.Tensor):
                pass
            else:
                raise ValueError(f"Unsupported type {type(value)} for key {key}")

            setattr(self, key, value)

    def __cat_dim__(self, key, value, *args, **kwargs):
        # For SparseTensor, concat diagonally (default PyG behavior)
        if isinstance(value, SparseTensor):
            return (0, 1)
        return super().__cat_dim__(key, value, *args, **kwargs)

    def __inc__(self, key, value, *args, **kwargs):
        # Treat route edges like edge_index: increment by num nodes
        if key in ['routes_two_steps', 'routes_three_steps']:
            return self.x.size(0)  # Number of nodes
        return super().__inc__(key, value, *args, **kwargs)