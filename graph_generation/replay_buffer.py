from torch_geometric.data import Batch
import torch as th
from torch_scatter import scatter

from torch_geometric.data import Data
from torch_geometric.typing import SparseTensor
import random

class ReplayBuffer:
    def __init__(self, batch_size_collect, batch_size_eval):
        # Lists for environment states
        self.batch = []
        self.adj = []
        self.node_type = []
        self.routes_two_steps = []
        self.routes_three_steps = []
        self.spectral_features = []
        self.switch_positions = []
        self.switch_expansion_true = []
        self.chosen_routes = []
        self.chosen_placement_true = []
        self.state = []
        
        # Scalars/tensors for RL training signals
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.advantages = []
        self.returns = []
        self.last_step_flag = []
        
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
        """
        Extend the buffer with lists of tensors (no per-sample splitting).
        Compute advantages and returns, then append them as concatenated tensors.
        """        
        # --- Compute GAE (Generalized Advantage Estimation) ---
        rewards_stacked = th.stack(reward, dim=0)          # [T, B]
        values_stacked = th.stack(value, dim=0)            # [T, B]
        log_probs_stacked = th.stack(log_prob, dim=0)      # [T, B]

        T, B = rewards_stacked.shape
        device = rewards_stacked.device

        next_values = th.cat([values_stacked[1:], th.zeros(1, B, device=device)], dim=0)
        deltas = rewards_stacked + gamma * next_values - values_stacked

        gl = gamma * lambda_
        powers = gl ** th.arange(T, device=device, dtype=values_stacked.dtype)
        inv_powers = 1.0 / powers

        deltas_rev = deltas.flip(0) * inv_powers.unsqueeze(1)
        gae_rev = th.cumsum(deltas_rev, dim=0)
        advantages = (gae_rev * powers.unsqueeze(1)).flip(0)
        returns = advantages + values_stacked

        # --- Append training signals ---
        self.rewards.append(rewards_stacked.reshape(-1))
        self.log_probs.append(log_probs_stacked.reshape(-1))
        self.values.append(values_stacked.reshape(-1))
        self.advantages.append(advantages.reshape(-1))
        self.returns.append(returns.reshape(-1))
        
        # --- Store raw lists ---
        self.batch.extend(batch)
        self.adj.extend(adj)
        self.node_type.extend(node_type)
        self.routes_two_steps.extend(routes_two_steps)
        self.routes_three_steps.extend(routes_three_steps)
        self.spectral_features.extend(spectral_features)
        self.switch_positions.extend(switch_positions)
        self.switch_expansion_true.extend(switch_expansion_true)
        self.chosen_routes.extend(chosen_routes)
        self.chosen_placement_true.extend(chosen_placement_true)
        self.state.extend(state)
        
        self.last_step_flag.extend([th.full((self.batch_size_collect,), False, dtype=th.bool, device=device) for _ in range(len(batch))])
        self.last_step_flag[-1][:] = True
                                    
    
    def collate(self):
        """
        Collate all stored lists into unified tensors in-place.
        """
        device = self.node_type[0].device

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
    
        # --- Collate RL signals (already 1D) ---
        self.rewards = th.cat(self.rewards)
        self.log_probs = th.cat(self.log_probs)
        self.values = th.cat(self.values)
        self.advantages = th.cat(self.advantages)
        self.returns = th.cat(self.returns)
        self.last_step_flag = th.cat(self.last_step_flag)
        
    def sample(self):
        """
        Sample a subset of graphs (batches) from the replay buffer and
        return a dictionary along with the corresponding RL signals.
        """
        device = self.batch.device
        num_batches = int(self.batch.max().item() + 1)
    
        # --- Randomly sample batch indices using torch (not random) ---
        selected_batches = th.randperm(num_batches, device=device)[: self.batch_size_eval]
    
        # --- Node masks ---
        mask_nodes = th.isin(self.batch, selected_batches)
        mask_nodes_type0 = mask_nodes[self.node_type == 0]
    
        # --- Remap node IDs to contiguous new IDs ---
        id_remapped = th.full((self.node_type.size(0),), -1, device=device, dtype=th.long)
        id_remapped[mask_nodes] = th.arange(mask_nodes.sum(), device=device, dtype=th.long)
    
        # --- Create contiguous batch IDs for selected graphs ---
        old_to_new_batch = th.full((num_batches,), -1, device=device, dtype=th.long)
        old_to_new_batch[selected_batches] = th.arange(len(selected_batches), device=device)
    
        # --- Subset and remap tensors ---
        batch_sub = old_to_new_batch[self.batch[mask_nodes]]
        node_type_sub = self.node_type[mask_nodes]
        spectral_sub = self.spectral_features[mask_nodes] if self.spectral_features is not None else None
        switch_pos_sub = self.switch_positions[mask_nodes_type0]
        switch_exp_sub = self.switch_expansion_true[mask_nodes_type0]
        chosen_place_sub = self.chosen_placement_true[mask_nodes_type0]
        state_sub = self.state[mask_nodes_type0]
    
        # Remap routes efficiently (vectorized)
        routes_mask = th.isin(self.batch[self.routes_two_steps[:, 0, 0]], selected_batches)
        
        routes_two_sub = id_remapped[self.routes_two_steps[routes_mask]]
        routes_three_sub = id_remapped[self.routes_three_steps[routes_mask]]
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
            "spectral_features": spectral_sub,
            "switch_positions": switch_pos_sub,
            "switch_expansion_true": switch_exp_sub,
            "chosen_routes_true": chosen_routes_sub,
            "chosen_placement_true": chosen_place_sub,
            "state": state_sub,
            "last_step_flag": last_step_sub
        }, values_sub, log_probs_sub, advantages_sub, returns_sub

    def clear(self):
        self.__init__(self.batch_size_collect, self.batch_size_eval)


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