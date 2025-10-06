from torch_geometric.data import Batch
import torch as th

from torch_geometric.data import Data
from torch_geometric.typing import SparseTensor

import random

class ReplayBuffer:
    def __init__(self, batch_size):
        self.batches = []
        self.rewards = []
        self.log_probs = []
        self.advantages = []
        self.returns = []
        self.values = []
        
        self.batch_size = batch_size

    def push(self,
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

        T = len(chosen_routes)  # trajectory length
        
        for batch in range(self.batch_size):
            # --- Compute returns and advantages for this trajectory (batch index) ---
            advantages = []
            returns = []
            gae = 0.0
            
            for step in reversed(range(T)):
                r = reward[step][batch]
                v = value[step][batch]
                if step == T - 1:
                    nv = 0.0  # or next_value if episode continues
                else:
                    nv = value[step + 1][batch]
    
                delta = r + gamma * nv - v
                gae = delta + gamma * lambda_ * gae
                adv = gae
                ret = adv + v
    
                advantages.insert(0, adv)
                returns.insert(0, ret)
                
            # --- Push timestep-level data ---
            for step in range(T):
                data = ReducedGraphData(
                    adj=adj[step][batch],
                    node_type=node_type[step][batch],
                    routes_two_steps=routes_two_steps[step][batch],
                    routes_three_steps=routes_three_steps[step][batch],
                    spectral_features=spectral_features[step][batch],
                    switch_positions=th.atleast_2d(switch_positions[step][batch]),
                    switch_expansion_true=th.atleast_1d(switch_expansion_true[step][batch]),
                    chosen_routes_true=chosen_routes[step][batch],
                    chosen_placement_true=th.atleast_1d(chosen_placement_true[step][batch]) if len(chosen_placement_true) > 0 else None,
                    state=th.atleast_1d(state[step][batch])
                )
    
                self.batches.append(data)
                self.rewards.append(reward[step][batch])
                self.log_probs.append(log_prob[step][batch])
                self.values.append(value[step][batch])
                self.advantages.append(advantages[step])
                self.returns.append(returns[step])

    def sample(self):
        indices = random.sample(range(len(self.batches)), self.batch_size)
        return (
            Batch.from_data_list([self.batches[i] for i in indices]),
            th.stack([self.log_probs[i] for i in indices]),
            th.stack([self.advantages[i] for i in indices]),
            th.stack([self.returns[i] for i in indices])
        )

    def clear(self):
        self.batches = []
        self.rewards = []
        self.log_probs = []
        self.advantages = []
        self.returns = []
        self.values = []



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