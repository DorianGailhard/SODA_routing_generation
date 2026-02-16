import torch as th
from torch_geometric.typing import SparseTensor
import math

class ReplayBuffer:
    def __init__(self, batch_size_collect, batch_size_eval, critic_target, gamma=0.99, lambda_=0.95):
        # --- Hyperparameters ---
        self.critic_target = critic_target
        self.gamma = gamma
        self.lambda_ = lambda_
        
        # --- Lists for environment states ---
        self.batch = []
        self.adj = []
        self.node_type = []
        self.routes_two_steps = []
        self.routes_three_steps = []
        self.route_id = []
        self.spectral_features = []
        self.switch_positions = []
        self.switch_expansion_true = []
        self.chosen_routes = []
        self.chosen_placement_true = []
        self.state = []
        
        # --- Scalars/tensors for RL training signals ---
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.advantages = []
        self.returns = []
        self.last_step_flag = []
        
        self.batch_size_collect = batch_size_collect
        self.batch_size_eval = batch_size_eval
        
        # --- Running stats for reward normalization ---
        self.returns_mean = 0.0
        self.returns_var = 1.0
        self.returns_count = 0
        
        # Minibatching
        self.i = 0
        self.random_order = None
        self.num_batches = 0
        

    def push(self,
             batch,
             adj,
             node_type,
             routes_two_steps,
             routes_three_steps,
             route_id,
             spectral_features,
             switch_positions,
             switch_expansion_true,
             chosen_routes,
             chosen_placement_true,
             reward,
             log_prob,
             value,
             state):
        """
        Extend the buffer with lists of tensors.
        """
        device = batch[0].device
        
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.last_step_flag.extend([th.full((self.batch_size_collect,), False, dtype=th.bool, device=device) for _ in range(len(batch))])
        self.last_step_flag[-1][:] = True
        
        # --- Store raw lists ---
        self.batch.extend(batch)
        self.adj.extend(adj)
        self.node_type.extend(node_type)
        self.routes_two_steps.extend(routes_two_steps)
        self.routes_three_steps.extend(routes_three_steps)
        self.route_id.extend(route_id)
        self.spectral_features.extend(spectral_features)
        self.switch_positions.extend(switch_positions)
        self.switch_expansion_true.extend(switch_expansion_true)
        self.chosen_routes.extend(chosen_routes)
        self.chosen_placement_true.extend(chosen_placement_true)
        self.state.extend(state)
    
    def collate(self):
        """
        Collate all stored lists into unified tensors in-place.
        """
        device = self.node_type[0].device
        
        # --- Compute returns and advantages ---
        rewards, values, log_probs = self.rewards, self.values, self.log_probs
        self.rewards, self.values, self.log_probs = [], [], []
        
        for reward, value, log_prob in zip(rewards, values, log_probs):
            rewards_stacked = th.stack(reward, dim=0)      # [T, B]
            values_stacked = th.stack(value, dim=0)        # [T, B]
            log_probs_stacked = th.stack(log_prob, dim=0)  # [T, B]
            
            T, B = rewards_stacked.shape
            
            # --- Compute running stats for returns, using a discounted sum i.e. Monte-Carlo returns ---
            discounts = self.gamma ** th.arange(T, device=device, dtype=rewards_stacked.dtype)
            mc_returns = th.flip(
                th.cumsum(th.flip(rewards_stacked * discounts.unsqueeze(1), dims=[0]), dim=0),
                dims=[0]
            ) / discounts.unsqueeze(1)
            
            self.update_running_stats(mc_returns.flatten())
            
            # ----- Monte Carlo -----
            if self.critic_target == 'monte_carlo':
                self.returns.append(mc_returns.flatten())
    
            # --- Append training signals ---
            self.rewards.append(rewards_stacked.flatten())
            self.log_probs.append(log_probs_stacked.flatten())
            self.values.append(values_stacked.flatten())
            
        # ----- GAE -----
        # Compute GAEs after having computed the running stats
        if self.critic_target == 'gae':
            for reward, value in zip(rewards, values):
                rewards_stacked = th.stack(reward, dim=0) / (math.sqrt(self.returns_var) + 1e-8)      # [T, B]
                values_stacked = th.stack(value, dim=0)                                               # [T, B]
                log_probs_stacked = th.stack(log_prob, dim=0)                                         # [T, B]
                
                T, B = rewards_stacked.shape
                
                next_values = th.cat([values_stacked[1:], th.zeros(1, B, device=device)], dim=0)
                deltas = rewards_stacked + self.gamma * next_values - values_stacked
                
                gae_discount = self.gamma * self.lambda_
                discounts = gae_discount ** th.arange(T, device=device, dtype=values_stacked.dtype)
                
                advantages = th.flip(
                    th.cumsum(
                        th.flip(deltas, dims=[0]) / discounts.unsqueeze(1),
                        dim=0
                    ) * discounts.unsqueeze(1),
                    dims=[0]
                )
                
                returns = advantages + values_stacked
                
                # --- Append training signals ---
                self.returns.append(returns.flatten())
                self.advantages.append(advantages.flatten())
        
        
        # --- Collate RL signals ---
        self.rewards = th.cat(self.rewards)
        self.log_probs = th.cat(self.log_probs)
        self.values = th.cat(self.values)
        self.last_step_flag = th.cat(self.last_step_flag)
        
        if self.critic_target == 'monte_carlo':
            self.returns = ( th.cat(self.returns)) / (math.sqrt(self.returns_var) + 1e-8) # Normalize the returns
            self.advantages = self.returns - self.values
            
        elif self.critic_target == 'gae':
            self.returns = th.cat(self.returns)
            self.advantages = th.cat(self.advantages)
            
        # --- Collate environment states ---
        # --- Compute node offsets ---
        num_nodes_per_graph = th.tensor([nt.size(0) for nt in self.node_type], device=device)
        node_offsets = th.cat([
            th.zeros(1, device=device, dtype=th.long),
            th.cumsum(num_nodes_per_graph, dim=0)[:-1]
        ])
        total_nodes = int(num_nodes_per_graph.sum())
    
        # --- Collate adjacency ---
        rows, cols, vals = [], [], []
        for i, adj in enumerate(self.adj):
            r, c, v = adj.coo()
            offset = node_offsets[i]
            rows.append(r + offset)
            cols.append(c + offset)
            vals.append(v)
        self.adj = SparseTensor(
            row=th.cat(rows),
            col=th.cat(cols),
            value=th.cat(vals),
            sparse_sizes=(total_nodes, total_nodes)
        ).coalesce()
    
        # --- Collate tensors with node IDs (routes & batch) ---
        translated_routes_two = []
        translated_routes_three = []
    
        for i, (r2, r3) in enumerate(zip(self.routes_two_steps, self.routes_three_steps)):
            offset = node_offsets[i]
            translated_routes_two.append(r2 + offset)
            translated_routes_three.append(r3 + offset)
    
        self.routes_two_steps = th.cat(translated_routes_two, dim=0)
        self.routes_three_steps = th.cat(translated_routes_three, dim=0)
        self.route_id = th.cat(self.route_id, dim=0)
        self.chosen_routes = th.cat(self.chosen_routes, dim=0)
    
        # --- Batch tensor with translated node IDs ---
        translated_batches = []
        for i, b in enumerate(self.batch):
            translated_batches.append(b + i*self.batch_size_collect)
        self.batch = th.cat(translated_batches, dim=0)
    
        # --- Collate simple node-wise tensors ---
        self.node_type = th.cat(self.node_type, dim=0)
        if self.spectral_features[0] is not None:
            self.spectral_features = th.cat(self.spectral_features, dim=0)
        else:
            self.spectral_features = None
    
        self.switch_positions = th.cat(self.switch_positions, dim=0)
        self.switch_expansion_true = th.cat(self.switch_expansion_true, dim=0)
        self.chosen_placement_true = th.cat(self.chosen_placement_true, dim=0)
        self.state = th.cat(self.state, dim=0)
        
        # Minibatching
        self.num_batches = int(self.batch.max().item() + 1)
        
    def sample(self):
        """
        Sample a subset of graphs (batches) from the replay buffer and
        return a dictionary along with the corresponding RL signals.
        """
        device = self.batch.device
        
        # --- Randomly reorder batches ---
        if self.random_order is None or self.i == self.num_batches // self.batch_size_eval:
            self.random_order = th.randperm(self.num_batches, device=device)
            self.i = 0
    
        selected_batches, _ = self.random_order[self.i * self.batch_size_eval : (self.i+1) * self.batch_size_eval].sort()
        self.i += 1
        
        # --- Node masks ---
        mask_nodes = th.isin(self.batch, selected_batches)
        mask_nodes_type0 = mask_nodes[self.node_type == 0]
    
        # --- Remap node IDs to contiguous new IDs ---
        id_remapped = th.full((self.node_type.size(0),), -1, device=device, dtype=th.long)
        id_remapped[mask_nodes] = th.arange(mask_nodes.sum(), device=device, dtype=th.long)
    
        # --- Create contiguous batch IDs for selected graphs ---
        old_to_new_batch = th.full((self.num_batches,), -1, device=device, dtype=th.long)
        old_to_new_batch[selected_batches] = th.arange(len(selected_batches), device=device)
    
        # --- Subset and remap tensors ---
        batch_sub = old_to_new_batch[self.batch[mask_nodes]]
        node_type_sub = self.node_type[mask_nodes]
        spectral_sub = self.spectral_features[mask_nodes] if self.spectral_features is not None else None
        switch_pos_sub = self.switch_positions[mask_nodes_type0]
        switch_exp_sub = self.switch_expansion_true[mask_nodes_type0]
        chosen_place_sub = self.chosen_placement_true[mask_nodes_type0]
        state_sub = self.state[mask_nodes_type0]
    
        # Remap routes
        routes_mask = th.isin(self.batch[self.routes_two_steps[:, 0, 0]], selected_batches)
        
        routes_two_sub = id_remapped[self.routes_two_steps[routes_mask]]
        routes_three_sub = id_remapped[self.routes_three_steps[routes_mask]]
        route_id_sub = self.route_id[mask_nodes]
        chosen_routes_sub = self.chosen_routes[routes_mask[::2]]
    
        # Subgraph adjacency extraction
        row, col, val = self.adj.coo()
        adj_mask = mask_nodes[row] & mask_nodes[col]
        adj_sub = SparseTensor(
            row=id_remapped[row[adj_mask]],
            col=id_remapped[col[adj_mask]],
            value=val[adj_mask],
            sparse_sizes=(mask_nodes.sum().item(), mask_nodes.sum().item())
        ).coalesce()
    
        # --- RL signals: one scalar per batch ---
        log_probs_sub = self.log_probs[selected_batches]
        values_sub = self.values[selected_batches]
        advantages_sub = self.advantages[selected_batches]
        returns_sub = self.returns[selected_batches]
        last_step_sub = self.last_step_flag[selected_batches]
        
        # --- Return collated PyG Batch + signals ---
        return {
            "batch": batch_sub,
            "adj": adj_sub,
            "node_type": node_type_sub,
            "routes_two_steps": routes_two_sub,
            "routes_three_steps": routes_three_sub,
            "route_id": route_id_sub,
            "spectral_features": spectral_sub,
            "switch_positions": switch_pos_sub,
            "switch_expansion_true": switch_exp_sub,
            "chosen_routes_true": chosen_routes_sub,
            "chosen_placement_true": chosen_place_sub,
            "state": state_sub,
            "last_step_flag": last_step_sub
        }, values_sub, log_probs_sub, advantages_sub, returns_sub, (math.sqrt(self.returns_var) + 1e-8) # var is useful for logging
    
    
    def update_running_stats(self, x):
        """
        Update running mean and variance using Welford's algorithm.
        x is a tensor of returns (flattened).
        """
        x = x.float()
        batch_count = x.numel()
        batch_mean = x.mean()
        batch_var = x.var(unbiased=False)
    
        # Combine existing stats with batch stats
        delta = batch_mean - self.returns_mean
    
        new_count = self.returns_count + batch_count
        new_mean = self.returns_mean + delta * batch_count / new_count
    
        m_a = self.returns_var * self.returns_count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta**2 * self.returns_count * batch_count / new_count
    
        new_var = M2 / new_count
    
        self.returns_mean = new_mean
        self.returns_var = new_var
        self.returns_count = new_count

    def clear(self):
        # --- Lists for environment states ---
        self.batch = []
        self.adj = []
        self.node_type = []
        self.routes_two_steps = []
        self.routes_three_steps = []
        self.route_id = []
        self.spectral_features = []
        self.switch_positions = []
        self.switch_expansion_true = []
        self.chosen_routes = []
        self.chosen_placement_true = []
        self.state = []
        
        # --- Scalars/tensors for RL training signals ---
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.advantages = []
        self.returns = []
        self.last_step_flag = []