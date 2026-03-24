import torch as th
from torch.nn import Module
import torch.nn.functional as F
from torch_scatter import scatter, scatter_max
from torch_sparse import SparseTensor
from torch_geometric.utils import softmax

from .handler_graph import expand_routing, remove_isolated_nodes, remove_route_nodes, edge_index_to_num
from .handler_routes import compute_route_score, get_routes_to_predict, extract_route_choices, extract_route_selection_probs
from .handler_placement import compute_placement_probs
from .handler_utils import ExpandOutput, GraphState, ActionRecord, batch_multinomial, gaussian_blur2d, block_diag_sparse, unbatch_adj, compute_entropy


class Handler:
    """Routing generation method generating graphs by local expansion."""  
    @property
    def device(self):
        return self._device

    def to(self, device):
        self._device = device
        return self

    def __init__(
        self,
        predict_placement,
        batch_size_collect,
        batch_size_eval,
        emb_features,
        policy_mixing_strength,
        policy_mixing_blur_sigma
    ):
        self.predict_placement = predict_placement
        self.batch_size_collect = batch_size_collect
        self.batch_size_eval = batch_size_eval
        self.emb_features = emb_features
        
        self.policy_mixing_strength = policy_mixing_strength
        self.policy_mixing_blur_sigma = policy_mixing_blur_sigma
        

    def evaluate_sample(self, routing, batch, actor_model: Module, critic_model: Module):
        """Train on a batch of samples."""
        logs = {}
        
        init_positions = th.concatenate([routing.init_positions]*self.batch_size_eval, dim=0)
        target_positions = th.concatenate([routing.target_positions]*self.batch_size_eval, dim=0)
        
        edge_index = th.stack(batch.adj.coo()[:2], dim=0)
        edge_index_to_predict = th.cat([
                                    batch.routes_two_steps.reshape(-1, 2),
                                    batch.routes_three_steps.reshape(-1, 2)
                                ], dim=0).t()

        # Get prediction with new policy on this sample
        switch_expansion_pred, switch_placement_pred, route_edge_pred = actor_model(
            edge_index=edge_index,
            edge_index_to_predict=edge_index_to_predict,
            batch=batch.batch,
            node_type=batch.node_type,
            route_id=batch.route_id,
            init_positions=init_positions,
            target_positions=target_positions,
            switch_positions=batch.switch_positions,
            state=batch.state,
            wirelength=batch.wirelength,
            routelength_per_route=batch.routelength_per_route
        )
        
        if critic_model is not None:
            value = critic_model(
                edge_index=edge_index,
                edge_index_to_predict=edge_index_to_predict,
                batch=batch.batch,
                node_type=batch.node_type,
                route_id=batch.route_id,
                init_positions=init_positions,
                target_positions=target_positions,
                switch_positions=batch.switch_positions,
                state=batch.state,
                wirelength=batch.wirelength,
                routelength_per_route=batch.routelength_per_route
            ).squeeze(1)
        else:
            value = None
            
        
        
        # ----- Step 1: Switch Expansion -----
        switch_expansion_pred = switch_expansion_pred.squeeze(1)
        switch_expansions_probs = softmax(switch_expansion_pred, batch.batch[batch.node_type == 0]) # Normalize probs for switch expansion
        
        entropy_expansion = scatter(
            -switch_expansions_probs * switch_expansions_probs.clamp(min=1e-8).log(),
            batch.batch[batch.node_type == 0],
            dim=0,
            dim_size=self.batch_size_eval,
            reduce='sum'
        )
        entropy_expansion = entropy_expansion[~batch.last_step_flag] # Keep only for expanding steps

        switch_probs = switch_expansions_probs[batch.switch_expansion_true == 2] # Extract switch prob for the switch that was expanded
        switch_logits = switch_expansion_pred # Store logits for later
        
        
        
        # ----- Step 2: Route selection -----
        route_edge_pred = route_edge_pred.float().squeeze(1)

        # Map edge to its prediction index in the tensor
        n = batch.node_type.size(0)
        edge_id_to_edge_num = edge_index_to_num(edge_index, n)
        
        # Compute the predicted logit for each possiblity for each route to predict as mean(pred of edges composing it)
        two_step_logits = compute_route_score(batch.routes_two_steps, n, edge_id_to_edge_num, route_edge_pred)
        three_step_logits = compute_route_score(batch.routes_three_steps, n, edge_id_to_edge_num, route_edge_pred)
        
        # Get probs for the chosen routes in the trajectory
        if edge_index_to_predict.numel() > 0:
            # Reshape probabilities to group them
            # Each group has 4 possibilities
            # Stack probabilities for each group: [num_groups, 4]
            grouped_logits = th.cat([
                two_step_logits.reshape(-1, 2),      # Two possibilites for the same route, with length 2
                three_step_logits.reshape(-1, 2)     # Same for routes of length 3, thus why the reshape
            ], dim=1)  # Shape: [num_groups, 4]
            
            std = grouped_logits.std(dim=0)
            logs["grouped_logits_std0"] = std[0].item()
            logs["grouped_logits_std1"] = std[1].item()
            logs["grouped_logits_std2"] = std[2].item()
            logs["grouped_logits_std3"] = std[3].item()
            
            grouped_probs = F.softmax(grouped_logits, dim=1) # Normalize probs along 4 possibilities
            
            # Get probs for chosen routes
            route_selection_probs, route_selection_batch = extract_route_selection_probs(
                chosen_routes_true=batch.chosen_routes_true,
                routes_two_steps=batch.routes_two_steps,
                routes_three_steps=batch.routes_three_steps,
                batch_indices=batch.batch,
                grouped_probs=grouped_probs
            )
            
            entropy_route = scatter(
                compute_entropy(grouped_probs),
                route_selection_batch,
                dim=0,
                dim_size=self.batch_size_eval,
                reduce='sum'
            )
        else:
            entropy_route = th.zeros(self.batch_size_eval, device=self.device)
            route_selection_probs = th.empty(0, dtype=th.float, device=self.device)
            route_selection_batch = th.empty(0, dtype=th.int, device=self.device)
            grouped_logits = th.empty(0, dtype=th.float, device=self.device)
            
            
            
        # ----- Step 3: Placement -----
        children_switches_mask = (batch.state.squeeze(1) != 0) # Only children of expansion can be moved
        probs_placement = None # Store logits for later
        entropy_placement = None
        
        if self.predict_placement:
            probs_flat, probs_2d, pred_flat, valid_flat = compute_placement_probs(switch_placement_pred, routing.valid_mask)
            
            logs["placement_std_max"] = pred_flat[children_switches_mask][:, valid_flat].std(dim=0).max().item()
            entropy_placement = scatter(
                compute_entropy(probs_flat[children_switches_mask]),
                batch.batch[batch.node_type == 0][children_switches_mask],
                dim=0,
                dim_size=self.batch_size_eval,
                reduce='sum'
            )
            placement_probs_selected = probs_2d[
                th.arange(probs_2d.size(0), dtype=th.long, device=self.device),
                batch.chosen_placement_true[:, 0],
                batch.chosen_placement_true[:, 1]
            ]
            probs_placement = pred_flat[children_switches_mask][:, valid_flat]
        else:
            entropy_placement = th.zeros(self.batch_size_eval, device=self.device)


        # Compute log probs
        # --- switch log probs ---
        # Ignore switch for samples where last_step_flag == True        
        switch_log_prob = th.where(
            batch.last_step_flag,
            th.zeros_like(switch_probs),
            th.log(switch_probs)
        )  # [B,1]
        
        # --- route selection log probs ---
        route_log_prob = scatter(
            th.log(route_selection_probs),
            route_selection_batch,
            dim=0,
            dim_size=self.batch_size_eval,
            reduce='sum'
        )
        
        # --- placement log probs ---
        if self.predict_placement:
            placement_batch = batch.batch[batch.node_type == 0]
            placement_log_prob = scatter(
                th.log(placement_probs_selected[children_switches_mask]),
                placement_batch[children_switches_mask],
                dim=0,
                dim_size=self.batch_size_eval,
                reduce='sum'
            )
        else:
            placement_log_prob = th.zeros(self.batch_size_eval, device=switch_probs.device)
        
        # --- stack all three components ---
        all_log_probs = th.stack([switch_log_prob, route_log_prob, placement_log_prob], dim=1)  # [B,3]
        
        # --- compute log prob ---
        log_prob = all_log_probs.sum(dim=1)  # [B]
        
        return log_prob, value, entropy_expansion, entropy_route, entropy_placement, switch_logits, grouped_logits, probs_placement, logs



    @th.no_grad()
    def collect_trajectory(self, routing, actor_model: Module, critic_model: Module, placement, depth_episode, test=False):
        """Collect a batch of trajectories for the replay buffer."""
        # Init the batch
        adj = block_diag_sparse([routing.init_adj]*self.batch_size_collect)
        batch = th.repeat_interleave(th.arange(self.batch_size_collect, device=self.device, dtype=th.int64), th.tensor(routing.init_node_type.shape[0], device=self.device))
        
        switch_expansion = th.ones(self.batch_size_collect, dtype=th.int, device=self.device)
        
        node_type = th.concatenate([routing.init_node_type]*self.batch_size_collect)

        route_id = th.cat([routing.init_route_id + i * routing.n_routes for i in range(self.batch_size_collect)])
        route_id[node_type != 3] = -1
        
        init_positions = th.concatenate([routing.init_positions]*self.batch_size_collect, dim=0)
        target_positions = th.concatenate([routing.target_positions]*self.batch_size_collect, dim=0)
        
        new_route_id = th.empty(0, dtype=th.int, device=self.device)
        new_type0 = th.empty(0, dtype=th.int, device=self.device)
        
        # Init placement
        if not self.predict_placement:
            switch_positions = th.cat([ placement(
                edge_index=th.stack(adj.coo()[:2], dim=0),
                node_type=node_type,
                floorplan_dim=routing.floorplan_dim,
                blockages_pos=routing.blockages_positions,
                blockages_size=routing.blockages_dimensions,
                init_positions=routing.init_positions,
                target_positions=routing.target_positions,
            ) for adj, node_type in zip(*unbatch_adj(remove_route_nodes(adj, node_type), batch[node_type != 3], node_type[node_type != 3], self.batch_size_collect)) ])
        else:
            valid_idx = routing.valid_mask.nonzero(as_tuple=False)
            sampled = valid_idx[th.randint(len(valid_idx), (self.batch_size_collect,), device=self.device)]
            switch_positions = routing.placement_positions[sampled[:, 0], sampled[:, 1]]
            
        probs_placement = th.zeros((self.batch_size_collect, routing.valid_mask.numel()), dtype=th.float, device=self.device)
        wirelength, routelength_per_route = routing.get_wirelength_and_routelength(adj, node_type, switch_positions, batch, route_id % (routing.n_routes))
        
        # Store everything for the replay buffer
        # Initial state (step 0, before any expansion)
        graph_states = [GraphState(
            batch=batch,
            adj=adj,
            node_type=node_type,
            route_id=route_id % routing.n_routes,
            switch_positions=switch_positions,
            wirelength=wirelength,
            routelength_per_route=routelength_per_route
        )]
        actions = []


        # Compute next step
        for i in range(depth_episode):
            out = self.expand(
                i == depth_episode-1,
                adj,
                routing,
                batch,
                switch_expansion,
                node_type,
                route_id,
                init_positions,
                target_positions,
                switch_positions,
                new_route_id,
                new_type0,
                actor_model=actor_model,
                critic_model=critic_model,
                placement=placement,
                probs_placement=probs_placement,
                wirelength=wirelength,
                routelength_per_route=routelength_per_route,
                test=test
            )
                
            # Update mutable state for next iteration
            adj, batch, node_type, route_id = out.adj, out.batch, out.node_type, out.route_id
            switch_expansion, switch_positions = out.switch_expansion, out.switch_positions
            new_route_id, new_type0 = out.new_route_id, out.new_type0
            probs_placement = out.probs_placement
            wirelength=out.wirelength
            routelength_per_route=out.routelength_per_route
                
            # Record what happened this step
            actions.append(ActionRecord(
                routes_two_steps=out.routes_two_steps,
                routes_three_steps=out.routes_three_steps,
                switch_expansion=out.switch_expansion_with_isolated_nodes,
                chosen_routes=out.chosen_routes,
                chosen_placement=out.chosen_placement_with_isolated_nodes if self.predict_placement else None,
                reward=out.reward,
                log_prob=out.log_prob,
                value=out.value,
                state=out.state_with_isolated_nodes,
            ))
        
            # Record graph state after this expansion (will be used as input for next step in replay buffer)
            graph_states.append(GraphState(
                batch=out.batch,
                adj=out.adj,
                node_type=out.node_type,
                route_id=out.route_id % routing.n_routes,
                switch_positions=out.switch_positions,
                wirelength=wirelength,
                routelength_per_route=routelength_per_route
            ))
            
        if test:
            adjs, node_types, route_ids = unbatch_adj(adj, batch, node_type, route_id, self.batch_size_collect)
            generated_samples = []
            
            for i in range(len(adjs)):
                sample = {
                        "floorplan_size": tuple(routing.floorplan_dim),
                        "blockages_positions": routing.blockages_positions.cpu().numpy(),
                        "blockages_dimensions": routing.blockages_dimensions.cpu().numpy(),
                        "graph": routing.torch_sparse_to_routing(
                                    adjs[i],
                                    node_types[i],
                                    switch_positions[batch[node_type == 0] == i],
                                    route_ids[i] % routing.n_routes
                                 ),
                        "wirelength": out.wirelength[i].item(),
                        "routelength": out.routelength_per_route.sum(dim=1)[i].item(), # Sum routelengths per sample
                        "reward": out.reward[i].item(),
                        "probs_placement": probs_placement[batch[node_type == 0] == i].cpu().numpy()
                    }
                
                generated_samples.append(sample)
            
            return generated_samples
        else:
            return graph_states[:-1], actions
    
    def expand(
        self,
        last_step_flag,
        adj,
        routing,
        batch,
        switch_expansion,
        node_type,
        route_id,
        init_positions,
        target_positions,
        switch_positions,
        new_route_id,
        new_type0,
        actor_model: Module,
        critic_model: Module,
        placement,
        probs_placement,
        wirelength,
        routelength_per_route,
        test
    ):
        """Expands a routing by a single switch."""  
        # At the beginning, adj is assumed already expanded
        # We only filter edges and choose which switch to expand next
        # This switch is expanded at the very end of this function
        
        # Compute edge index
        expanded_edge_index = th.stack(adj.coo()[:2], dim=0)
        
        # Do predictions
        routes_two_steps, routes_three_steps = get_routes_to_predict(adj, node_type, route_id, new_route_id.size(0), new_type0)
        edge_index_to_predict = th.cat([
                                    routes_two_steps.reshape(-1, 2),
                                    routes_three_steps.reshape(-1, 2)
                                ], dim=0).t()
        
        state = th.zeros(node_type.size(0), 1, device=self.device) # Non-expanded switches get state 0
        state[new_type0[::2], 0] = 1 # One of the children gets 1 and the other -1
        state[new_type0[1::2], 0] = -1 # This is needed otherwise both children have the same input and thus the same output
        state = state[node_type == 0]
        
        switch_expansion_pred, switch_placement_pred, route_edge_pred = actor_model(
            edge_index=expanded_edge_index,
            edge_index_to_predict=edge_index_to_predict,
            batch=batch,
            node_type=node_type,
            route_id=route_id % (routing.n_routes),
            init_positions=init_positions,
            target_positions=target_positions,
            switch_positions=switch_positions,
            state=state,
            wirelength=wirelength,
            routelength_per_route=routelength_per_route
        )
        
        if critic_model is not None:
            value = critic_model(
                edge_index=expanded_edge_index,
                edge_index_to_predict=edge_index_to_predict,
                batch=batch,
                node_type=node_type,
                route_id=route_id % (routing.n_routes),
                init_positions=init_positions,
                target_positions=target_positions,
                switch_positions=switch_positions,
                state=state,
                wirelength=wirelength,
                routelength_per_route=routelength_per_route
            ).squeeze(1)
        else:
            value = None
        
        # Choose actions for next step
        # Which switch to expand for next expansion (one per sample)
        switch_expansion_pred = switch_expansion_pred.squeeze(1)
        switch_expansion_pred = softmax(switch_expansion_pred, batch[node_type == 0]) # Normalize probs for switch expansion
        
        switch_expansion = th.ones_like(switch_expansion_pred, dtype=th.long)
    
        mask = (node_type == 0)
        batch_ids = batch[mask]
        
        # --- TEST MODE (greedy argmax) ---
        if test:
            _, max_indices = scatter_max(switch_expansion_pred, batch_ids)
            switch_expansion[max_indices] = 2
        
        # --- TRAIN MODE (multinomial) ---
        else:
            # Policy mixing to improve exploration
            mask = (node_type == 0)
            num_switches = scatter(th.ones_like(batch[mask]), batch[mask])
            uniform_probs = 1.0 / num_switches[batch[mask]]
            
            alpha = self.policy_mixing_strength
            switch_expansion_pred = (1 - alpha) * switch_expansion_pred + alpha * uniform_probs
            
            # Choose switches using a multinomial distribution
            chosen_idx = batch_multinomial(switch_expansion_pred, batch_ids)
        
            # Expand those switches
            switch_expansion[chosen_idx] = 2
        
        switch_probs = switch_expansion_pred[switch_expansion == 2] # Extract predictions for expanded nodes (one per sample)
                                                                    # We keep probs for switches even if they are disconnected             
             
                
        # Route selection
        route_edge_pred = route_edge_pred.float().squeeze(1)
        
        n = node_type.size(0)
        
        # Map edge to its prediction index in the tensor
        edge_id_to_edge_num = edge_index_to_num(expanded_edge_index, n)
        
        # Compute the predicted logit for each possiblity for each route to predict as mean(pred of edges composing it)
        two_step_logits = compute_route_score(routes_two_steps, n, edge_id_to_edge_num, route_edge_pred)
        three_step_logits = compute_route_score(routes_three_steps, n, edge_id_to_edge_num, route_edge_pred)

        # Choose a route for each group
        if edge_index_to_predict.numel() > 0:
            # Reshape probabilities to group them
            # Each group has 4 possibilities
            
            # Stack probabilities for each group: [num_groups, 4]
            grouped_logits = th.cat([
                two_step_logits.reshape(-1, 2),      # Index 0 and 1 are the two possibilites for the same route, with length 2
                three_step_logits.reshape(-1, 2)     # Same for routes of length 3, thus why the reshape
            ], dim=1)  # Shape: [num_groups, 4]
            
            grouped_probs = F.softmax(grouped_logits, dim=1) # Normalize probs along 4 possibilities
            
            # Choose a route
            if test:
                # Greedy selection
                chosen_routes = th.argmax(grouped_probs, dim=1)
            else:
                # Policy mixing to improve exploration
                alpha = self.policy_mixing_strength
                grouped_probs = (1 - alpha) * grouped_probs + alpha * 0.25
                
                # Sample from softmax distribution row-wise
                chosen_routes = th.multinomial(grouped_probs, num_samples=1).squeeze(1)
                
            # Extract choices for routes
            chosen_edge_index, route_selection_probs, route_selection_batch, edge_selection = extract_route_choices(
                                                                                                    chosen_routes,
                                                                                                    grouped_probs,
                                                                                                    routes_two_steps,
                                                                                                    routes_three_steps,
                                                                                                    batch,
                                                                                                    expanded_edge_index,
                                                                                                    edge_id_to_edge_num,
                                                                                                    edge_index_to_predict,
                                                                                                    n
                                                                                                )
        else:
            route_selection_probs = th.empty(0, dtype=th.float, device=self.device)
            route_selection_batch = th.empty(0, dtype=th.long, device=self.device)
            edge_selection = th.ones(expanded_edge_index.size(1), device=self.device)
            chosen_routes = th.empty(0, dtype=th.long, device=self.device)
        
        
        
        # Placement for all nodes (only if the model predicts it)
        if self.predict_placement:
            # Blur the logits to avoid collapse
            if not test:
                switch_placement_pred = gaussian_blur2d(
                    x=switch_placement_pred,
                    kernel_size=9,
                    sigma=self.policy_mixing_blur_sigma
                )
            
            B, Nx, Ny = switch_placement_pred.shape
            probs_flat, probs_2d, pred_flat, valid_flat = compute_placement_probs(switch_placement_pred, routing.valid_mask)
            
            children_switches_mask = (state.squeeze(1) != 0) # Only children of expansion can be moved
            
            # Replace the placement probs for the nodes currently undergoing expansion
            probs_placement[children_switches_mask] = probs_flat[children_switches_mask]
            
            # Choose placement based on probs
            if test:
                # Greedy selection per switch
                chosen_flat = probs_flat.argmax(dim=1)
            else:
                chosen_flat = th.multinomial(probs_flat, num_samples=1).squeeze(1)
            
            chosen_placement = th.stack([chosen_flat // Ny, chosen_flat % Ny], dim=1)
            placement_probs = probs_2d[th.arange(switch_placement_pred.size(0), device=self.device), chosen_placement[:, 0], chosen_placement[:, 1]]
            
            
        
        # Compute log probs for the action
        # --- switch log probs ---
        if not last_step_flag:
            switch_log_prob = th.log(switch_probs)
        else:
            switch_log_prob = th.zeros(self.batch_size_collect, device=switch_probs.device)
        
        # --- route selection log probs ---
        route_log_prob = scatter(
            th.log(route_selection_probs),
            route_selection_batch,
            dim=0,
            dim_size=self.batch_size_collect,
            reduce='sum'
        )
        
        # --- placement log probs ---
        if self.predict_placement:
            placement_batch = batch[node_type == 0]
            
            placement_log_prob = scatter(
                th.log(placement_probs[children_switches_mask]),
                placement_batch[children_switches_mask],
                dim=0,
                dim_size=self.batch_size_collect,
                reduce='sum'
            )
        else:
            placement_log_prob = th.zeros(self.batch_size_collect, device=switch_probs.device)
            
        # --- stack all three components ---
        all_log_probs = th.stack([switch_log_prob, route_log_prob, placement_log_prob], dim=1)  # [B,3]
        
        # --- compute log prob ---
        log_prob = all_log_probs.sum(dim=1)  # [B]
        # = log( product(switch_expansion, selection_route1, selection_route2, ..., placement1, placement2, ...) )
        
        
        
        # Update the current state
        # Build new sparse adjacency matrix following choice for routes
        adj = SparseTensor.from_edge_index(
            expanded_edge_index[:, edge_selection == 1],
            sparse_sizes=adj.sizes(),
            edge_attr = th.ones(th.sum(edge_selection == 1), device=edge_selection.device)
        )
        
        # Remove disconnected switches and route nodes
        adj, nodes_kept = remove_isolated_nodes(adj, node_type)
        switch_kept = th.isin(th.nonzero(node_type == 0, as_tuple=True)[0], nodes_kept)
        node_type = node_type[nodes_kept]
        batch = batch[nodes_kept]
        
        switch_expansion_with_isolated_nodes = switch_expansion # Necessary for when pushing to the replay buffer, as the model is trained on the whole graph before removing isolated nodes
        switch_expansion = switch_expansion[switch_kept]
        
        chosen_placement_with_isolated_nodes = chosen_placement # Same
        chosen_placement = chosen_placement[switch_kept]
        
        state_with_isolated_nodes = state # Same
        state = state[switch_kept]
        
        switch_positions = switch_positions[switch_kept]
        route_id = route_id[nodes_kept]
        
        probs_placement = probs_placement[switch_kept]
        
        
        
        # get final placement after filtering isolated nodes
        children_switches_mask = (state.squeeze(1) != 0)
        
        if not self.predict_placement:
            switch_positions = th.cat([ placement(
                    edge_index=th.stack(adj.coo()[:2], dim=0),
                    node_type=node_type,
                    floorplan_dim=routing.floorplan_dim,
                    blockages_pos=routing.blockages_positions,
                    blockages_size=routing.blockages_dimensions,
                    init_positions=routing.init_positions,
                    target_positions=routing.target_positions,
                ) for i, (adj, node_type) in enumerate(zip(*unbatch_adj(remove_route_nodes(adj, node_type), batch[node_type != 3], node_type[node_type != 3], self.batch_size_collect)))
            ])
        else:
            switch_positions[children_switches_mask] = routing.placement_positions[chosen_placement[children_switches_mask, 0], chosen_placement[children_switches_mask, 1]]
        
        
        
        # Once we have the routing / placement, compute routelength, wirelength and reward for the chosen action
        wirelength, routelength_per_route = routing.get_wirelength_and_routelength(adj, node_type, switch_positions, batch, route_id % routing.n_routes)
        
        if last_step_flag:
            routelength_total = routelength_per_route.sum(dim=1) # Sum routelengths per sample
            reward = -(wirelength + 0.5*routelength_total) # Minus sign because we want to minimize the wirelength
        else:
            reward = th.zeros(self.batch_size_collect, dtype=th.float, device=batch.device)
        
        
        # Expand the new routing for the next step
        if not last_step_flag:
            node_type, batch, route_id, new_route_id, adj, switch_positions, new_type0 = expand_routing(
                                                                                            node_type,
                                                                                            switch_expansion,
                                                                                            batch,
                                                                                            route_id,
                                                                                            switch_positions,
                                                                                            adj
                                                                                         )
            
            # Also expand the placement probs for plotting later
            probs_placement = th.repeat_interleave(probs_placement, switch_expansion, dim=0)
 
        return ExpandOutput(
            adj=adj,
            batch=batch,
            node_type=node_type,
            route_id=route_id,
            switch_positions=switch_positions,
            new_route_id=new_route_id,
            new_type0=new_type0,
            switch_expansion=switch_expansion,
            switch_expansion_with_isolated_nodes=switch_expansion_with_isolated_nodes,
            chosen_routes=chosen_routes,
            chosen_placement=chosen_placement if self.predict_placement else None,
            chosen_placement_with_isolated_nodes=chosen_placement_with_isolated_nodes if self.predict_placement else None,
            state_with_isolated_nodes=state_with_isolated_nodes,
            reward=reward,
            log_prob=log_prob,
            value=value,
            wirelength=wirelength,
            routelength_per_route=routelength_per_route,
            routes_two_steps=routes_two_steps,
            routes_three_steps=routes_three_steps,
            probs_placement=probs_placement,
        )