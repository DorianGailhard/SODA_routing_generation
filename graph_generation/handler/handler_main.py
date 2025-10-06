import torch as th
import torch.nn.functional as F
from torch.nn import Module
from torch_scatter import scatter
from torch_sparse import SparseTensor
from torch_geometric.utils import softmax

from .handler_graph import expand_routing, remove_isolated_nodes
from .handler_routes import compute_route_probs, get_routes_to_predict, extract_route_choices, extract_route_selection_probs
from .handler_utils import block_diag_sparse, remove_route_nodes, unbatch_adj, edge_index_to_num, compute_entropy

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
        batch_size,
        spectrum_extractor,
        emb_features,
    ):
        self.predict_placement = predict_placement
        self.batch_size = batch_size
        self.spectrum_extractor = spectrum_extractor
        self.emb_features = emb_features
        

    def evaluate_sample(self, routing, batch, actor_model: Module, critic_model: Module, sign_net: Module):
        """Train on a batch of samples."""
        init_positions = th.concatenate([routing.init_positions]*self.batch_size, dim=0)
        target_positions = th.concatenate([routing.target_positions]*self.batch_size, dim=0)
        
        edge_index = th.stack(batch.adj.coo()[:2], dim=0)
        edge_index_to_predict = th.cat([
                                    batch.routes_two_steps.reshape(-1, 2),
                                    batch.routes_three_steps.reshape(-1, 2)
                                ], dim=0).t()
        
        if self.spectrum_extractor is not None:
            node_emb = sign_net(
                spectral_features=batch.spectral_features, edge_index=batch.adj
            )
        else:
            node_emb = th.randn(
                batch.node_type.size(0), self.emb_features, device=self.device
            )

        # Get prediction with new policy on this sample
        switch_pred, route_edge_pred = actor_model(
            edge_index=edge_index,
            edge_index_to_predict=edge_index_to_predict,
            batch=batch.batch,
            node_type=batch.node_type,
            init_positions=init_positions,
            target_positions=target_positions,
            switch_positions=batch.switch_positions,
            node_emb=node_emb,
            state=batch.state
        )
        
        if critic_model is not None:
            value = critic_model(
                edge_index=edge_index,
                edge_index_to_predict=edge_index_to_predict,
                batch=batch.batch,
                node_type=batch.node_type,
                init_positions=init_positions,
                target_positions=target_positions,
                switch_positions=batch.switch_positions,
                node_emb=node_emb
            ).squeeze(1)
        else:
            value = None
            
        entropy = th.zeros(self.batch_size, device=self.device, dtype=th.float)
            
        # ----- Step 1: Switch Expansion -----
        switch_pred = switch_pred.float() # 0 corresponds to switch expansions, other indices to the predicted positions
        switch_expansions_probs = softmax(switch_pred[:, 0], batch.batch[batch.node_type == 0]) # Normalize probs for switch expansion
        entropy = entropy.scatter_add_(0, batch.batch[batch.node_type == 0], -(switch_expansions_probs * switch_expansions_probs.clamp(min=1e-8).log())) 
        switch_probs = switch_expansions_probs[batch.switch_expansion_true == 2] # Extract switch prob for the switch that was expanded
        
        # ----- Step 2: Route selection -----
        route_edge_pred = route_edge_pred.float().squeeze(1)

        # Map edge to its prediction index in the tensor
        n = batch.node_type.size(0)
        edge_num_to_num_in_pred = edge_index_to_num(edge_index_to_predict, n)
        
        # Compute the predicted prob for each possiblity for each route to predict as mean(pred of edges composing it)
        two_step_probs = compute_route_probs(batch.routes_two_steps, n, edge_num_to_num_in_pred, route_edge_pred)
        three_step_probs = compute_route_probs(batch.routes_three_steps, n, edge_num_to_num_in_pred, route_edge_pred)
        
        # Get probs for the chosen routes in the trajectory
        if edge_index_to_predict.numel() > 0:
            # Reshape probabilities to group them
            # Each group has 4 possibilities: [2-step, 3-step, 2-step_no_route, 3-step_no_route]
            
            # Stack probabilities for each group: [num_groups, 4]
            grouped_probs = th.cat([
                two_step_probs.reshape(-1, 2),      # Index 0 and 1 are the two possibilites for the same route, with length 2
                three_step_probs.reshape(-1, 2)     # Same for routes of length 3, thus why the reshape
            ], dim=1)  # Shape: [num_groups, 4]
            
            grouped_probs = F.softmax(grouped_probs, dim=1) # Normalize probs along 4 possibilities
            
            # Get probs for chosen routes
            route_selection_probs, route_selection_batch = extract_route_selection_probs(
                chosen_routes_true=batch.chosen_routes_true,
                routes_two_steps=batch.routes_two_steps,
                routes_three_steps=batch.routes_three_steps,
                batch_indices=batch.batch,
                grouped_probs=grouped_probs
            )
            
            entropy = entropy.scatter_add_(0, route_selection_batch, compute_entropy(grouped_probs))
        else:
            route_selection_probs = th.empty(0, dtype=th.float, device=self.device)
            route_selection_batch = th.empty(0, dtype=th.int, device=self.device)
            
            
        # ----- Step 3: Placement -----
        if self.predict_placement:
            switch_positions_probs = F.softmax(switch_pred[:, 1:], dim=1) # Normalize probs for placement
            entropy = entropy.scatter_add_(0, batch.batch[batch.node_type == 0], compute_entropy(switch_positions_probs))
            switch_positions_probs_selected = switch_positions_probs[th.arange(switch_positions_probs.size(0), dtype=th.long, device=switch_pred.device), batch.chosen_placement_true]

        prob = th.stack([ th.cat(
                [switch_probs[i].view(-1),
                 
                 route_selection_probs[route_selection_batch == i],
                 # Extract routes for this specific batch
                 
                 switch_positions_probs_selected[batch.batch[batch.node_type == 0] == i] if self.predict_placement else None
                 
                 ]).mean() # = mean(pred_expanded_node, pred_chosen_route1, pred_chosen_route2, ...)
            
            for i in range (self.batch_size) # For each sample
        ])
        
        log_prob = th.log(prob)
        return log_prob, value, entropy



    @th.no_grad()
    def collect_trajectory(self, routing, actor_model: Module, critic_model: Module, sign_net: Module, placement, depth_episode, test=False):
        """Collect a batch of trajectories for the replay buffer."""
        # Init the batch
        adj = block_diag_sparse([routing.init_adj]*self.batch_size)
        batch = th.repeat_interleave(th.arange(self.batch_size, device=self.device, dtype=th.int64), th.tensor(routing.init_node_type.shape[0], device=self.device))
        
        switch_expansion = th.ones(self.batch_size, dtype=th.int, device=self.device)
        
        node_type = th.concatenate([routing.init_node_type]*self.batch_size)

        offset = routing.init_route_id.max().item() + 1
        route_id = th.cat([routing.init_route_id + i * offset for i in range(self.batch_size)])
        route_id[node_type != 3] = -1
        
        init_positions = th.concatenate([routing.init_positions]*self.batch_size, dim=0)
        target_positions = th.concatenate([routing.target_positions]*self.batch_size, dim=0)
        
        # Init switch positions
        if not self.predict_placement:
            switch_positions = th.cat([ placement(
                edge_index=th.stack(adj.coo()[:2], dim=0),
                node_type=node_type,
                floorplan_dim=routing.floorplan_dim,
                blockages_pos=routing.blockages_positions,
                blockages_size=routing.blockages_dimensions,
                init_positions=routing.init_positions,
                target_positions=routing.target_positions,
            ) for adj, node_type in zip(*unbatch_adj(remove_route_nodes(adj, node_type), batch[node_type != 3], node_type[node_type != 3], self.batch_size)) ])
        else:
            switch_positions = routing.placement_positions[th.randint(0, routing.placement_positions.shape[0], (self.batch_size,))]
            
        new_route_id = th.empty(0, dtype=th.int, device=self.device)
        new_type0 = th.empty(0, dtype=th.int, device=self.device)
        
        # Store everything for the replay buffer
        adj_each_step = [[ adj[batch == i, :][:, batch == i] for i in range(self.batch_size) ]]
        node_type_each_step = [[ node_type[batch == i] for i in range(self.batch_size) ]]
        routes_two_steps_each_step = []
        routes_three_steps_each_step = []
        spectral_features_each_step = []
        switch_positions_each_step = [[ switch_positions[batch[node_type == 0] == i] for i in range(self.batch_size) ]]
        switch_expansion_true_each_step = []
        chosen_routes_each_step = []
        chosen_placement_true_each_step = []
        reward_each_step = []
        log_prob_each_step = []
        value_each_step = []
        state_each_step= []

        # Compute next step
        batch_old = batch
        node_type_old = node_type
        
        for i in range(depth_episode):
            ( adj, batch, switch_expansion, switch_expansion_with_isolated_nodes, node_type, route_id, new_route_id,
            new_type0, reward, log_prob, value, switch_positions, routes_two_steps, routes_three_steps, chosen_routes,
            chosen_placement, chosen_placement_with_isolated_nodes, spectral_features, state ) = self.expand(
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
                sign_net=sign_net,
                placement=placement,
                test=test
            )
            
            # Unbatch and append
            adj_each_step.append([ adj[batch == i, :][:, batch == i] for i in range(self.batch_size) ])
            node_type_each_step.append([ node_type[batch == i] for i in range(self.batch_size) ])
            spectral_features_each_step.append([ spectral_features[batch_old == i] for i in range(self.batch_size) ])
            switch_positions_each_step.append([ switch_positions[batch[node_type == 0] == i] for i in range(self.batch_size) ])
            switch_expansion_true_each_step.append([ switch_expansion_with_isolated_nodes[batch_old[node_type_old == 0] == i] for i in range(self.batch_size) ])
            chosen_routes_each_step.append([ chosen_routes[batch_old[routes_two_steps[::2, 0, 0]] == i] for i in range(self.batch_size) ])
            reward_each_step.append([ reward[i] for i in range(self.batch_size)])
            log_prob_each_step.append([ log_prob[i] for i in range(self.batch_size)])
            value_each_step.append([ value[i] for i in range(self.batch_size)])
            state_each_step.append([ state[batch_old[node_type_old == 0] == i] for i in range(self.batch_size) ])
            
            # For routes, node indices need to be reworked because node indices for samples i > 0 don't start at 0
            routes_two_steps_indices_aligned = []
            routes_three_steps_indices_aligned = []
            
            indices = th.zeros(spectral_features.size(0), dtype=th.long, device=spectral_features.device)
            
            for i in range(self.batch_size):
                # Map old indices to new indices starting from 0
                indices[batch_old == i] = th.arange((batch_old == i).sum(), dtype=th.long, device=batch.device)
                
                # Renumber nodes in edge indices for routes
                routes_two_steps_indices_aligned.append( indices[ routes_two_steps[batch_old[routes_two_steps[:, 0, 0]] == i, :, :] ] )
                routes_three_steps_indices_aligned.append( indices[ routes_three_steps[batch_old[routes_three_steps[:, 0, 0]] == i, :, :] ] )
                
            
            routes_two_steps_each_step.append(routes_two_steps_indices_aligned)
            routes_three_steps_each_step.append(routes_three_steps_indices_aligned)            
            
            if self.predict_placement:
                chosen_placement_true_each_step.append([ chosen_placement_with_isolated_nodes[batch_old[node_type_old == 0] == i] for i in range(self.batch_size) ])
 
            batch_old = batch
            node_type_old = node_type
            
            if switch_expansion.max() <= 1:
                break
            
        if test:
            adjs, node_types = unbatch_adj(adj, batch, node_type, self.batch_size)
            generated_samples = []
            
            for i in range(len(adjs)):
                sample = {
                        "floorplan_size": tuple(routing.floorplan_dim),
                        "blockages_positions": routing.blockages_positions.cpu().numpy(),
                        "blockages_dimensions": routing.blockages_dimensions.cpu().numpy(),
                        "graph": routing.torch_sparse_to_routing(adjs[i], node_types[i], switch_positions[batch[node_type == 0] == i])
                    }
                
                generated_samples.append(sample)
            
            return generated_samples, reward_each_step[-1]
        else:
            return ( adj_each_step,
                     node_type_each_step,
                     routes_two_steps_each_step,
                     routes_three_steps_each_step,
                     spectral_features_each_step,
                     switch_positions_each_step,
                     switch_expansion_true_each_step,
                     chosen_routes_each_step,
                     chosen_placement_true_each_step,
                     reward_each_step,
                     log_prob_each_step,
                     value_each_step,
                     state_each_step
                   )
    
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
        sign_net: Module,
        placement,
        test
    ):
        """Expands a routing by a single switch."""  
        # At the beginning, adj is assumed already expanded
        # We only filter edges and chose which switch to expand next
        # This switch is expanded at the very most end of the function
        
        # Compute edge index
        expanded_edge_index = th.stack(adj.coo()[:2], dim=0)
        
        # get node embeddings for the expanded routing
        if self.spectrum_extractor is not None:
            spectral_features = th.cat(
                [
                    th.tensor(
                        self.spectrum_extractor(adj.to("cpu").to_scipy(layout="coo")),
                        dtype=th.float32,
                        device=self.device,
                    )
                    for adj in unbatch_adj(adj, batch, node_type, self.batch_size)[0]
                ]
            )
            node_emb = sign_net(
                spectral_features=spectral_features, edge_index=adj
            )
        else:
            spectral_features = None
            node_emb = th.randn(
                node_type.size(0), self.emb_features, device=self.device
            )
        
        # Do predictions
        routes_two_steps, routes_three_steps = get_routes_to_predict(adj, node_type, route_id, new_route_id.size(0), new_type0)
        edge_index_to_predict = th.cat([
                                    routes_two_steps.reshape(-1, 2),
                                    routes_three_steps.reshape(-1, 2)
                                ], dim=0).t()        
        
        state = th.zeros(node_type.size(0), 1, device=batch.device) # Non-expanded switches get state 0
        state[new_type0[::2], 0] = 1 # One of the children gets 1 and the other - 1
        state[new_type0[1::2], 0] = -1 # This is needed otherwise both children have the same input and thus the same output
        state = state[node_type == 0]
        
        switch_pred, route_edge_pred = actor_model(
            edge_index=expanded_edge_index,
            edge_index_to_predict=edge_index_to_predict,
            batch=batch,
            node_type=node_type,
            init_positions=init_positions,
            target_positions=target_positions,
            switch_positions=switch_positions,
            node_emb=node_emb,
            state=state
        )
        
        if critic_model is not None:
            value = critic_model(
                edge_index=expanded_edge_index,
                edge_index_to_predict=edge_index_to_predict,
                batch=batch,
                node_type=node_type,
                init_positions=init_positions,
                target_positions=target_positions,
                switch_positions=switch_positions,
                node_emb=node_emb
            ).squeeze(1)
        else:
            value = None
            
        switch_pred = switch_pred.float() # 0 corresponds to switch expansions, other indices to the predicted positions
        switch_pred[:, 0] = softmax(switch_pred[:, 0], batch[node_type == 0]) # Normalize probs for switch expansion
        switch_pred[:, 1:] = F.softmax(switch_pred[:, 1:], dim=1) # Normalize probs for placement
        
        route_edge_pred = route_edge_pred.float().squeeze(1)
        
        # Choose actions for next step
        # Which switch to expand for next expansion (one per sample)
        switch_expansion = th.ones_like(switch_pred[:, 0], dtype=th.long)
    
        size = scatter(th.ones_like(batch[node_type == 0]), batch[node_type == 0])
        node_range_end = size.cumsum(0)
        node_range_start = node_range_end - size
        
        for i in range(self.batch_size):
            if test:
                # Use argmax for greedy action selection
                new_node_idx = th.argmax(
                    switch_pred[node_range_start[i]:node_range_end[i], 0]
                ).unsqueeze(0) + node_range_start[i]
            else:
                # Sample from the distribution
                new_node_idx = th.multinomial(
                    switch_pred[node_range_start[i]:node_range_end[i], 0], num_samples=1
                ) + node_range_start[i]
                
            switch_expansion[new_node_idx] = 2
            
        
        switch_probs = switch_pred[switch_expansion == 2, 0] # Extract predictions for expanded nodes (one per sample)
                                                             # We keep probs for switches even if they are disconnected
             
        # Route selection
        n = node_type.size(0)

        # Map edge to its prediction index in the tensor
        edge_id_to_edge_num = edge_index_to_num(expanded_edge_index, n)
        edge_num_to_num_in_pred = edge_index_to_num(edge_index_to_predict, n)
        
        # Compute the predicted prob for each possiblity for each route to predict as mean(pred of edges composing it)
        two_step_probs = compute_route_probs(routes_two_steps, n, edge_num_to_num_in_pred, route_edge_pred)
        three_step_probs = compute_route_probs(routes_three_steps, n, edge_num_to_num_in_pred, route_edge_pred)

        
        # Choose a route for each group
        if edge_index_to_predict.numel() > 0:
            # Reshape probabilities to group them
            # Each group has 4 possibilities
            
            # Stack probabilities for each group: [num_groups, 4]
            grouped_probs = th.cat([
                two_step_probs.reshape(-1, 2),      # Index 0 and 1 are the two possibilites for the same route, with length 2
                three_step_probs.reshape(-1, 2)     # Same for routes of length 3, thus why the reshape
            ], dim=1)  # Shape: [num_groups, 4]
            
            grouped_probs = F.softmax(grouped_probs, dim=1) # Normalize probs along 4 possibilities
            
            # Choose a route
            if test:
                # Greedy selection
                chosen_routes = th.argmax(grouped_probs, dim=1)
            else:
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
        
        # Build new sparse adjacency matrix following choice for routes
        adj = SparseTensor.from_edge_index(
            expanded_edge_index[:, edge_selection == 1],
            sparse_sizes=adj.sizes(),
            edge_attr = th.ones(th.sum(edge_selection == 1), device=edge_selection.device)
        )
        
        # get placement (only if the model predicts it, here we also predict for isolated nodes)
        if self.predict_placement:
            if test:
                # Greedy selection per switch
                chosen_placement = th.argmax(switch_pred[:, 1:], dim=1)
            else:
                # Sample from softmax for each row
                chosen_placement = th.multinomial(switch_pred[:, 1:], num_samples=1).squeeze(1)
        
        # Remove disconnected switches and route nodes
        adj, nodes_kept = remove_isolated_nodes(adj, node_type)
        switch_kept = th.isin(th.nonzero(node_type == 0, as_tuple=True)[0], nodes_kept)
        node_type = node_type[nodes_kept]
        batch = batch[nodes_kept]
        
        switch_expansion_with_isolated_nodes = switch_expansion
        switch_expansion = switch_expansion[switch_kept]
        
        chosen_placement_with_isolated_nodes = chosen_placement
        chosen_placement = chosen_placement[switch_kept]
        
        switch_pred = switch_pred[switch_kept]
        route_id = route_id[nodes_kept]
        
        
        # Get reward
        # get placement (only if it is done using an algorithm, here we ignore isolated nodes)
        if not self.predict_placement:
            switch_positions = th.cat([ placement(
                    edge_index=th.stack(adj.coo()[:2], dim=0),
                    node_type=node_type,
                    floorplan_dim=routing.floorplan_dim,
                    blockages_pos=routing.blockages_positions,
                    blockages_size=routing.blockages_dimensions,
                    init_positions=routing.init_positions,
                    target_positions=routing.target_positions,
                ) for i, (adj, node_type) in enumerate(zip(*unbatch_adj(remove_route_nodes(adj, node_type), batch[node_type != 3], node_type[node_type != 3], self.batch_size)))
            ])
        else:
            switch_positions = routing.placement_positions[chosen_placement]
            switch_positions_probs = switch_pred[th.arange(switch_pred.size(0), device=switch_pred.device), chosen_placement + 1]
        
        # Once we have the routing / placement, compute reward and probability for the chosen action
        if last_step_flag:
            wirelength, routelength = routing.get_wirelength(adj, node_type, switch_positions, batch)
            reward = (wirelength + 0.5*routelength) / 10_000 # else rewards are huge
        else:
            reward = th.zeros(self.batch_size, dtype=th.float, device=batch.device)
        
        
        probs_list = []
        for i in range(self.batch_size):
            tensors = []
        
            # Add switch expansion probs unless it's the last step
            if not last_step_flag:
                tensors.append(switch_probs[i].view(-1))
        
            # Add route selection probs
            tensors.append(route_selection_probs[route_selection_batch == i])
        
            # Add placement probs if predicted by the model
            if self.predict_placement:
                tensors.append(switch_positions_probs[batch[node_type == 0] == i])
        
            # Concatenate and average
            probs_list.append(th.cat(tensors).mean())
        
        prob = th.stack(probs_list)
        log_prob = th.log(prob)
        
        # Construct the new routing for next step
        # Expand the chosen node
        if not last_step_flag:
            node_type, batch, route_id, new_route_id, adj, switch_positions, new_type0 = expand_routing(
                                                                                                node_type,
                                                                                                switch_expansion,
                                                                                                batch,
                                                                                                route_id,
                                                                                                switch_positions,
                                                                                                adj
                                                                                            )

        return ( adj,
                 batch,
                 switch_expansion, 
                 switch_expansion_with_isolated_nodes,
                 node_type,
                 route_id,
                 new_route_id,
                 new_type0,
                 reward,
                 log_prob,
                 value,
                 switch_positions,
                 routes_two_steps,
                 routes_three_steps,
                 chosen_routes,
                 chosen_placement if self.predict_placement else None,
                 chosen_placement_with_isolated_nodes if self.predict_placement else None,
                 spectral_features,
                 state
               )