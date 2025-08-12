import torch as th
import torch.nn.functional as F
from torch.nn import Module
from torch_scatter import scatter
from torch_sparse import SparseTensor

from torch_geometric.utils import softmax

from .method import Method

class Expansion(Method):
    """Routing generation method generating graphs by local expansion."""  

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
                node_emb=node_emb,
            ).squeeze(1)
        else:
            value = None
            
        
        ##########################################################################################
        # First : switch expansion
        switch_pred = switch_pred.float() # 0 corresponds to switch expansions, other indices to the predicted positions
        switch_pred[:, 0] = softmax(switch_pred[:, 0], batch.batch[batch.node_type == 0]) # Normalize probs for switch expansion
        switch_probs = switch_pred[batch.switch_expansion_true == 2, 0] # Extract switch prob for the switch that was expanded
        
        ##########################################################################################
        # Second : route selection
        route_edge_pred = route_edge_pred.float().squeeze(1)
        
        # Which edges to keep
        n = batch.node_type.size(0)

        # Map edge to its prediction index in the tensor
        # For all edges
        edge_id = edge_index[0] * n + edge_index[1]
        edge_id_to_edge_num = th.full((n * n,), -1, dtype=th.long, device=self.device)
        edge_id_to_edge_num[edge_id] = th.arange(edge_id.size(0), device=self.device)
        
        # Extract edges to predict
        edge_num_to_num_in_pred = th.full((n * n,), -1, dtype=th.long, device=self.device)
        edge_num_to_num_in_pred[edge_index_to_predict[0]*n + edge_index_to_predict[1]] = th.arange(edge_index_to_predict.size(1), device=self.device)
        
        # Compute the predicted prob for each possiblity for each route to predict as mean(pred of edges composing it)
        two_step_probs = self.compute_route_probs(batch.routes_two_steps, n, edge_num_to_num_in_pred, route_edge_pred)
        three_step_probs = self.compute_route_probs(batch.routes_three_steps, n, edge_num_to_num_in_pred, route_edge_pred)
        
        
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
            indices_two = (batch.chosen_routes_true < 2).nonzero(as_tuple=True)[0]
            values_two = batch.chosen_routes_true[indices_two]
            route_selection_probs = grouped_probs[indices_two, values_two]
            indices_two_adjusted = indices_two * 2 + values_two
            route_selection_batch = batch.batch[batch.routes_two_steps[indices_two_adjusted, 0, 0]]
        
            indices_three = (batch.chosen_routes_true >= 2).nonzero(as_tuple=True)[0]
            values_three = batch.chosen_routes_true[indices_three]
            indices_three_adjusted = indices_three * 2 + values_three - 2
        
            if batch.chosen_routes_true.size(0) > 0 and indices_three.numel() > 0:
                route_selection_probs = th.cat([route_selection_probs, grouped_probs[indices_three, values_three]])
                route_selection_batch = th.cat([route_selection_batch, batch.batch[batch.routes_three_steps[indices_three_adjusted, 0, 0]]])
            elif indices_three.numel() > 0:
                # No two-step chosen edges, only three-step
                route_selection_probs = grouped_probs[indices_three, values_three]
                route_selection_batch = batch.batch[batch.routes_three_steps[0, indices_three_adjusted, 0]]
        else:
            route_selection_probs = th.empty(0, dtype=th.float, device=self.device)
            route_selection_batch = th.empty(0, dtype=th.int, device=self.device)
            
            
        ##########################################################################################
        # Third : placement
        if self.predict_placement:
            switch_pred[:, 1:] = F.softmax(switch_pred[:, 1:], dim=1) # Normalize probs for placement
            switch_positions_probs = switch_pred[th.arange(switch_pred.size(0), dtype=th.long, device=switch_pred.device), batch.chosen_placement_true]

        prob = th.stack([ th.cat(
                [switch_probs[i].view(-1),
                 
                 route_selection_probs[route_selection_batch == i],
                 # Extract routes for this specific batch
                 
                 switch_positions_probs[batch.batch[batch.node_type == 0] == i] if self.predict_placement else None
                 
                 ]).mean() # = mean(pred_expanded_node, pred_chosen_route1, pred_chosen_route2, ...)
            
            for i in range (self.batch_size) # For each sample
        ])
        
        log_prob = th.log(prob)
        return log_prob, value



    @th.no_grad()
    def collect_trajectory(self, routing, actor_model: Module, critic_model: Module, sign_net: Module, placement, depth_episode, test=False):
        """Samples a batch of routings."""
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
            switch_positions = th.cat([
                routing.placement_positions[th.randint(0, routing.placement_positions.shape[0], (1,))].reshape(1, 2)
                
                for i in range(self.batch_size)
            ])
            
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

        # Compute next step
        batch_old = batch
        node_type_old = node_type
        
        for i in range(depth_episode):
            ( adj, batch, switch_expansion, switch_expansion_with_isolated_nodes, node_type, route_id, new_route_id,
            new_type0, reward, log_prob, value, switch_positions, routes_two_steps, routes_three_steps, chosen_routes,
            chosen_placement, chosen_placement_with_isolated_nodes, spectral_features ) = self.expand(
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
                        "graph": routing.torch_sparse_to_routing(adjs[i], node_types[i], switch_positions[i])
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
                     value_each_step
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
            node_emb = th.randn(
                node_type.size(0), self.emb_features, device=self.device
            )
        
        
        
        # Do predictions
        routes_two_steps, routes_three_steps = self.get_routes_to_predict(adj, node_type, route_id, new_route_id.size(0), new_type0)
        edge_index_to_predict = th.cat([
                                    routes_two_steps.reshape(-1, 2),
                                    routes_three_steps.reshape(-1, 2)
                                ], dim=0).t()        
        
        switch_pred, route_edge_pred = actor_model(
            edge_index=expanded_edge_index,
            edge_index_to_predict=edge_index_to_predict,
            batch=batch,
            node_type=node_type,
            init_positions=init_positions,
            target_positions=target_positions,
            switch_positions=switch_positions,
            node_emb=node_emb,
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
                node_emb=node_emb,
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
        # For all edges
        edge_id = expanded_edge_index[0] * n + expanded_edge_index[1]
        edge_id_to_edge_num = th.full((n * n,), -1, dtype=th.long, device=self.device)
        edge_id_to_edge_num[edge_id] = th.arange(edge_id.size(0), device=self.device)
        
        # Extract edges to predict
        edge_num_to_num_in_pred = th.full((n * n,), -1, dtype=th.long, device=self.device)
        edge_num_to_num_in_pred[edge_index_to_predict[0]*n + edge_index_to_predict[1]] = th.arange(edge_index_to_predict.size(1), device=self.device)
        
        # Compute the predicted prob for each possiblity for each route to predict as mean(pred of edges composing it)
        two_step_probs = self.compute_route_probs(routes_two_steps, n, edge_num_to_num_in_pred, route_edge_pred)
        three_step_probs = self.compute_route_probs(routes_three_steps, n, edge_num_to_num_in_pred, route_edge_pred)


        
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
            chosen_edge_index, route_selection_probs, route_selection_batch, edge_selection = self.extract_route_choices(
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
        
        # get placement (only if the model predicts it, here we need to also predict for isolated nodes)
        if self.predict_placement:
            if test:
                # Greedy selection per switch
                chosen_placement = th.argmax(switch_pred[:, 1:], dim=1)
            else:
                # Sample from softmax for each row
                chosen_placement = th.multinomial(switch_pred[:, 1:], num_samples=1).squeeze(1)
        
        
        
        # Remove disconnected switches and route nodes
        adj, nodes_kept = self.remove_isolated_nodes(adj, node_type)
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
            switch_positions = [ placement(
                    edge_index=th.stack(adj.coo()[:2], dim=0),
                    node_type=node_type,
                    floorplan_dim=routing.floorplan_dim,
                    blockages_pos=routing.blockages_positions,
                    blockages_size=routing.blockages_dimensions,
                    init_positions=routing.init_positions,
                    target_positions=routing.target_positions,
                ) for i, (adj, node_type) in enumerate(zip(*unbatch_adj(remove_route_nodes(adj, node_type), batch[node_type != 3], node_type[node_type != 3], self.batch_size)))
            ]  
        else:
            switch_positions = []
            switch_positions_probs = []
            
            # Unbatch probs and placement for non isolated nodes
            for i in range(self.batch_size):
                # Mask to select switches from sample i
                mask = (batch[node_type == 0] == i)
                
                # Use the selected indices to get placement positions
                switch_positions.append(routing.placement_positions[chosen_placement[mask]])
                switch_positions_probs.append(switch_pred[batch[node_type == 0] == i, chosen_placement[mask] + 1])
                
        
        
        # Once we have the routing / placement, compute reward and probability for the chosen action
        wirelength = th.tensor(
            [ routing.get_wirelength(adj_sample, node_type_sample, switch_positions[i], routelength=False)
            for i, (adj_sample, node_type_sample) in enumerate(zip(*unbatch_adj(adj, batch, node_type, self.batch_size))) ],
        dtype=th.float, device=self.device)
        
        routelength = th.tensor(
            [ routing.get_wirelength(adj_sample, node_type_sample, switch_positions[i], routelength=True)
            for i, (adj_sample, node_type_sample) in enumerate(zip(*unbatch_adj(adj, batch, node_type, self.batch_size))) ],
        dtype=th.float, device=self.device)

        prob = th.stack([ th.cat(
                [switch_probs[i].view(-1),
                 
                 route_selection_probs[route_selection_batch == i],
                 # Extract routes for this specific batch
                 
                 switch_positions_probs[i] if self.predict_placement else None
                 
                 ]).mean() # = mean(pred_expanded_node, pred_chosen_route1, pred_chosen_route2, ...)
            
            for i in range (self.batch_size) # For each sample
        ])
        
        log_prob = th.log(prob)
        
        reward = wirelength + 0.5*routelength
        
        
        
        # Construct the new routing for next step
        # Expand the chosen node
        if not last_step_flag:
            node_type, batch, route_id, new_route_id, adj, switch_positions, new_type0 = self.expand_routing(
                                                                                                            node_type,
                                                                                                            switch_expansion,
                                                                                                            batch,
                                                                                                            route_id,
                                                                                                            switch_positions,
                                                                                                            adj
                                                                                                        )
        else:
            switch_positions = th.cat(switch_positions) # For compatibility, get a tensor instead of list of tensors

        return adj, batch, switch_expansion, switch_expansion_with_isolated_nodes, node_type, route_id, new_route_id, new_type0, reward, log_prob, value, switch_positions, routes_two_steps, routes_three_steps, chosen_routes, chosen_placement if self.predict_placement else None, chosen_placement_with_isolated_nodes if self.predict_placement else None, spectral_features
    
    

    def expand_routing(self, node_type_reduced, switch_expansion, batch_reduced, route_id_reduced, switch_positions_reduced, adj_reduced):
        # Expand the chosen node
        all_expansion = th.ones_like(node_type_reduced, dtype=switch_expansion.dtype)
        all_expansion[node_type_reduced == 0] = switch_expansion
    
        switch_map = th.repeat_interleave(
            th.arange(0, (node_type_reduced == 0).sum(), device=self.device), switch_expansion
        )  # Duplicate switch indices
    
        all_node_map = th.repeat_interleave(
            th.arange(0, node_type_reduced.size(0), device=self.device), all_expansion
        )  # Duplicate node indices
    
        batch = batch_reduced[all_node_map]
        node_type = node_type_reduced[all_node_map]
        route_id = route_id_reduced[all_node_map]
    
        new_type0 = th.where(all_expansion[all_node_map] == 2)[0]
    
        expansion_matrix = SparseTensor(
            row=th.arange(all_node_map.size(0), device=self.device),
            col=all_node_map,
            value=th.ones(all_node_map.size(0), device=self.device),
        )
    
        adj_expanded, new_batch, new_route_id = self.get_expanded_adj(
            adj_reduced, expansion_matrix, node_type, route_id, batch
        )
    
        # Add indices for the new route nodes inside the clusters
        node_type = th.cat(
            [node_type, 3 * th.ones(new_route_id.size(0), device=self.device)]
        )
        batch = th.cat([batch, new_batch])
        route_id = th.cat([route_id, new_route_id])
    
        switch_positions = th.cat(switch_positions_reduced, dim=0)[switch_map]
    
        return node_type, batch, route_id, new_route_id, adj_expanded, switch_positions, new_type0


    def get_expanded_adj(self, adj_reduced, expansion_matrix, node_type, route_id, batch):
        """Returns the expanded adjacency matrix: first switches are duplicated (expanded), then additional route nodes are created between the two children of a duplication.

        All edge weights are set to 1.
        """        
        # For graph with route nodes
        # Step 1: Compute the expanded adjacency matrix
        adj_expanded = (
            expansion_matrix @ adj_reduced @ expansion_matrix.t()
        )
        
        # Step 2: Identify children of expanded clusters
        row, col, _ = expansion_matrix.coo()
        
        expanded_clusters = th.where(expansion_matrix.sum(dim=0) > 1)[0]
        children_nodes = row[th.isin(col, expanded_clusters)]
        
        new_batch = th.empty(0, device=self.device, dtype=th.int64)
        new_route_id = th.empty(0, device=self.device, dtype=th.int64)
        
        if len(children_nodes) > 0:
            # Step 3: Find all forward-connected nodes for expanded clusters (ie child of the cluster -> other node)
            forward_edges = adj_expanded[children_nodes] # Shape: [num_expanded_nodes, num_nodes], = 1 if there is a forward edge else 0

            # Step 4: Identify nodes to duplicate (only those connected via forward edges, i.e. child_node -> node we have to duplicate, not the reverse)
            nodes_to_duplicate = (forward_edges.sum(dim=0) > 0)  # Shape: [num_nodes]
            num_new_nodes = nodes_to_duplicate.sum().item()
            
            if num_new_nodes > 0:
                # Step 5: Create additional indices for these new nodes
                new_node_indices = th.arange(
                    adj_expanded.size(0), adj_expanded.size(0) + num_new_nodes, device=adj_expanded.device()
                )
                
                # Step 6: Create the expanded adjacency matrix
                # A: Original expanded adjacency matrix
                A_row, A_col, _ = adj_expanded.coo()
                
                # Step 7: Create connections for new nodes
                # For B
                row, col, _ = adj_expanded[:, nodes_to_duplicate].coo()
                mask = (node_type[row] != 0)
                B_row = row[mask] # Filter to keep only connections to init and target
                B_col = new_node_indices[col[mask]]
                
                # Now connect to the two children of each expansion  
                mask = (node_type[row] == 0)
                children_id = row[mask] # Filter to keep only connections to children of expanded clusters
                                        # (necessarily before the route node as we identified forward edges)
                route_node_id = new_node_indices[col[mask]]
                
                # Concatenate results to B_row and B_col
                B_row = th.cat([B_row, children_id])
                B_col = th.cat([B_col, route_node_id])
                
                # For C
                row, col, _ = adj_expanded[nodes_to_duplicate, :].coo()
                mask = (node_type[col] != 0)
                C_col = col[mask] # Filter to keep only connections to init and target
                C_row = new_node_indices[row[mask]]
                
                # Now connect to the two children of each expansion
                # Indices already computed for B, we put edges in both directions
                C_row = th.cat([C_row, route_node_id])
                C_col = th.cat([C_col, children_id])
                
                
                # Combine A, B, and C into the expanded adjacency matrix
                # The expanded matrix has the structure:
                # [A, B]
                # [C, 0]
                row = th.cat([A_row, B_row, C_row])
                col = th.cat([A_col, B_col, C_col])
                
                adj_expanded = SparseTensor(
                    row=row,
                    col=col,
                    value=th.ones_like(row),
                    sparse_sizes=(adj_expanded.size(0) + num_new_nodes, adj_expanded.size(0) + num_new_nodes),
                )
                
                new_batch = batch[nodes_to_duplicate]
                new_route_id = route_id[nodes_to_duplicate]
                
        return adj_expanded, new_batch, new_route_id
    
    
    def get_routes_to_predict(self,
                              adj: SparseTensor,
                              node_type: th.Tensor,
                              route_id: th.Tensor,
                              num_new_nodes: int,
                              new_type0: th.Tensor):
        """
        Returns routes grouped by equivalence class with edge_index tensors
        
        Args:
            adj: SparseTensor of edges
            node_type: Tensor where 0=switch, 1=init, 2=target, 3=route node
            route_id: Tensor identifying route nodes to their corresponding route
            num_new_nodes: Number of new type3 nodes that are in the middle of the clusters (their indices are appended at the end of the indices)
            new_type0: Children of switch expansions [c1_t0a, c1_t0b, c2_t0a, c2_t0b, ...]
        
        Returns:
            Two tensors:
                - One for routes with two steps (not passing through inner route nodes). Size: [n_routes, 2, 2]
                - One for routes with three steps (passing through inner route nodes). Size: [n_routes, 3, 2]
        """
        row, col, _ = adj.coo()
        num_nodes = adj.size(0)
        new_type3_nodes = th.arange(num_nodes - num_new_nodes, num_nodes, device=new_type0.device)
        
        # Extract type 3 nodes that have connections type3 -> new type0, and that are not in the middle of the expanded cluster
        filter_before = th.isin(col, new_type0) & ~th.isin(row, new_type3_nodes)
        type3_before = row[filter_before]
        
        # Extract type 3 nodes that have connections new type0 -> type3, and that are not in the middle of the expanded cluster
        filter_after = th.isin(row, new_type0) & ~th.isin(col, new_type3_nodes)
        type3_after = col[filter_after]
        
        # Duplicate new type0 nodes to have one for each route
        new_type0_duplicated = col[filter_before]
        
        # Swap odd indices with even indices, this is useful to construct routes type3 -> first child -> second child -> type3
        new_type0_duplicated_swapped = new_type0_duplicated.view(-1, 2)[:, [1, 0]].flatten()
        
        # Duplicate twice new type3 nodes, one for the route with child1 -> child2, the other for child2 -> child1
        new_type3_nodes_duplicated =  th.repeat_interleave(new_type3_nodes, 2)
        
        # Align indices, middle and after are already aligned by construction, but before is not
        route_id_before = route_id[type3_before]
        route_id_after = route_id[type3_after]
        route_id_middle = route_id[new_type3_nodes_duplicated]
        
        max_id = route_id_before.max().item() + 1 if route_id_before.size(0) > 0 else 0
        position_map = th.empty(max_id, dtype=th.long, device=route_id_before.device)
        
        position_map[route_id_after] = th.arange(route_id_after.size(0), device=route_id_after.device)
        type3_after = type3_after[position_map[route_id_before]]
        
        position_map[route_id_middle] = th.arange(route_id_middle.size(0), device=route_id_middle.device)
        new_type3_nodes_duplicated = new_type3_nodes_duplicated[position_map[route_id_before]]

        # Construct the routes, we have to separate routes of different lengths as tensors are of constant dimensions
        # type3 before -> type0 -> type3 after
        routes_two_steps = th.stack((
            th.stack([type3_before, new_type0_duplicated], dim=1),
            th.stack([new_type0_duplicated, type3_after], dim=1)), dim=1)
        
        # type3 before -> type0 -> type3 middle -> other type0 -> type3 after
        routes_three_steps = th.stack([
            th.stack([type3_before, new_type0_duplicated], dim=1),
            th.stack([new_type0_duplicated, new_type3_nodes_duplicated], dim=1),
            th.stack([new_type3_nodes_duplicated, new_type0_duplicated_swapped], dim=1),
            th.stack([new_type0_duplicated_swapped, type3_after], dim=1),
            ], dim=1)
        
        return routes_two_steps, routes_three_steps
    
    
    def compute_route_probs(self, routes, n, edge_num_to_num_in_pred, route_edge_pred):
        if routes.numel() > 0:
            # Convert edge pairs to unique edge IDs
            edge_ids = routes[:, :, 0] * n + routes[:, :, 1]  # Shape: [num_steps, num_routes]
            # Map edge IDs to indices in the prediction tensor
            pred_indices = edge_num_to_num_in_pred[edge_ids]  # Shape: [num_steps, num_routes]
            # Extract predicted values
            preds = route_edge_pred[pred_indices]  # Shape: [num_steps, num_routes]
            # Compute mean probability over steps
            probs = th.mean(preds, dim=1)  # Shape: [num_routes]
        else:
            probs = th.empty(0, device=self.device)

        return probs
    
    
    def extract_route_choices(
        self,
        chosen_routes,
        grouped_probs,
        routes_two_steps,
        routes_three_steps,
        batch,
        expanded_edge_index,
        edge_id_to_edge_num,
        edge_index_to_predict,
        n
    ):
        # Two steps selection
        indices_two = (chosen_routes < 2).nonzero(as_tuple=True)[0]
        values_two = chosen_routes[indices_two]
    
        route_selection_pred = grouped_probs[indices_two, values_two]
        indices_two_adjusted = indices_two * 2 + values_two
        chosen_edge_index = routes_two_steps[indices_two_adjusted].reshape(-1, 2)
        route_selection_batch = batch[routes_two_steps[indices_two_adjusted, 0, 0]]
    
        # Three steps selection
        indices_three = (chosen_routes >= 2).nonzero(as_tuple=True)[0]
        values_three = chosen_routes[indices_three]
    
        if chosen_edge_index.size(0) > 0 and indices_three.numel() > 0:
            route_selection_pred = th.cat([route_selection_pred, grouped_probs[indices_three, values_three]])
            indices_three_adjusted = indices_three * 2 + values_three - 2
            chosen_edge_index = th.cat([chosen_edge_index, routes_three_steps[indices_three_adjusted].reshape(-1, 2)])
            route_selection_batch = th.cat([route_selection_batch, batch[routes_three_steps[indices_three_adjusted, 0, 0]]])
        elif indices_three.numel() > 0:
            # No two-step chosen edges, only three-step
            route_selection_pred = grouped_probs[indices_three, values_three]
            indices_three_adjusted = indices_three * 2 + values_three - 2            
            chosen_edge_index = routes_three_steps[indices_three_adjusted].reshape(-1, 2)
            route_selection_batch = batch[routes_three_steps[indices_three_adjusted, 0, 0]]
    
        # Construct edge selection vector
        edge_selection = th.ones(expanded_edge_index.size(1), device=self.device)
        idx_predict = edge_id_to_edge_num[edge_index_to_predict[0] * n + edge_index_to_predict[1]]
        edge_selection[idx_predict] = 0
        chosen_edge_nums = chosen_edge_index[:, 0] * n + chosen_edge_index[:, 1]
        edge_selection[edge_id_to_edge_num[chosen_edge_nums]] = 1
    
        return chosen_edge_index, route_selection_pred, route_selection_batch, edge_selection
    
    
    def remove_isolated_nodes(self, adj_matrix, node_type):
        # Step 1: Get the row and column indices from the COO representation
        row, col, _ = adj_matrix.coo()
        
        # Step 2: Identify type 0 and 3 nodes
        mask_0_or_3 = (node_type == 0) | (node_type == 3)
        type_1_or_2_nodes = th.nonzero((node_type == 1) | (node_type == 2), as_tuple=True)[0]
    
        # Step 3: Filter edges where both nodes are type 0 or 3
        mask_edge_in_0_or_3 = mask_0_or_3[row] & mask_0_or_3[col]
        sub_row = row[mask_edge_in_0_or_3]
        sub_col = col[mask_edge_in_0_or_3]
    
        # Step 4: Find connected nodes in the subgraph
        sub_connected = th.unique(th.cat([sub_row, sub_col]), sorted=True)
    
        # Step 5: Final set of nodes = connected 0/3 nodes + all type 1/2 nodes
        final_nodes = th.unique(th.cat([sub_connected, type_1_or_2_nodes]), sorted=True)
    
        # Step 6: Create a mapping from old indices to new ones
        node_mapping = th.full((adj_matrix.size(0),), -1, dtype=th.long, device=self.device)
        node_mapping[final_nodes] = th.arange(final_nodes.size(0), device=self.device)
    
        # Step 7: Filter original edges where both endpoints are in final_nodes
        mask_keep_edges = (node_mapping[row] >= 0) & (node_mapping[col] >= 0)
        new_row = node_mapping[row[mask_keep_edges]]
        new_col = node_mapping[col[mask_keep_edges]]
    
        # Step 8: Create new sparse adjacency matrix
        new_adj = SparseTensor(
            row=new_row,
            col=new_col,
            value=th.ones(new_row.size(0), device=self.device),
            sparse_sizes=(final_nodes.size(0), final_nodes.size(0)),
        )
    
        return new_adj, final_nodes
    

def block_diag_sparse(tensor_list):
    row_offset = 0
    col_offset = 0
    new_row = []
    new_col = []
    new_val = []

    for tensor in tensor_list:
        r, c = tensor.sizes()
        row, col, val = tensor.coo()
        new_row.append(row + row_offset)
        new_col.append(col + col_offset)
        new_val.append(val)
        row_offset += r
        col_offset += c

    row = th.cat(new_row, dim=0)
    col = th.cat(new_col, dim=0)
    val = th.cat(new_val, dim=0)

    total_rows = row_offset
    total_cols = col_offset

    return SparseTensor(row=row, col=col, value=val, sparse_sizes=(total_rows, total_cols))



def unbatch_adj(adj, batch, node_type, batch_size) -> tuple:
    return [ adj[ batch == i, :][:, batch == i ]
    for i in range(batch_size) ], [ node_type[batch == i] for i in range(batch_size) ]



def remove_route_nodes(adj: SparseTensor, node_type: th.Tensor) -> SparseTensor:
    row, col, _ = adj.coo()
    device = row.device

    src_type = node_type[row]
    dst_type = node_type[col]

    is_type3 = node_type == 3

    N = node_type.size(0)

    # Step 1: Determine which type3 nodes have type0 in or out neighbors
    mask_in = dst_type == 3
    in_dst = col[mask_in]
    type0_to_type3 = src_type[mask_in] == 0

    has_type0_before = th.zeros(N, dtype=th.bool, device=device)
    has_type0_before.index_put_((in_dst[type0_to_type3],), th.ones(1, dtype=th.bool, device=device), accumulate=True)

    mask_out = src_type == 3
    out_src = row[mask_out]
    type3_to_type0 = dst_type[mask_out] == 0

    has_type0_after = th.zeros(N, dtype=th.bool, device=device)
    has_type0_after.index_put_((out_src[type3_to_type0],), th.ones(1, dtype=th.bool, device=device), accumulate=True)

    # Step 2: Build mask to keep only valid edges
    keep = th.zeros(row.size(0), dtype=th.bool, device=device)

    # Keep all type0 → type0
    keep |= (src_type == 0) & (dst_type == 0)

    # Keep type1 → type3 only if no type0 before
    keep |= (src_type == 1) & (dst_type == 3) & (~has_type0_before[col])

    # Keep type3 → type2 only if no type0 after
    keep |= (src_type == 3) & (dst_type == 2) & (~has_type0_after[row])

    # Step 3: Filter and rebuild adj
    row_filtered = row[keep]
    col_filtered = col[keep]

    adj_filtered = SparseTensor(row=row_filtered, col=col_filtered,
                                sparse_sizes=(N, N)).coalesce()

    # Step 4: Build masks for contraction
    not_type3 = ~is_type3

    A = adj_filtered[not_type3, is_type3]
    B = adj_filtered[is_type3, not_type3]

    # Contract: A @ B
    final = A @ B

    return final