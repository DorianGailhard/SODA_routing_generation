import torch as th
from torch.nn import Module
from torch_scatter import scatter
from torch_sparse import SparseTensor

from .data import Routing

from .method import Method


class Expansion(Method):
    """Routing generation method generating graphs by local expansion."""  

    def __init__(
        self,
        spectrum_extractor,
        emb_features,
    ):
        self.spectrum_extractor = spectrum_extractor
        self.emb_features = emb_features


    def run_episode(self, routings, model: Module, sign_net: Module, placement, depth_episode, return_routing=False):
        """Samples a batch of routings."""
        # Init the batch
        adj = block_diag_sparse([routing.init_adj for routing in routings])
        adj_no_route_node = block_diag_sparse([routing.init_adj_no_route_node for routing in routings])
        batch = th.repeat_interleave(th.arange(len(routings), device=self.device, dtype=th.int64), th.tensor([routing.init_node_type.shape[0] for routing in routings], device=self.device))
        
        node_expansion = th.ones(len(routings), dtype=th.int, device=self.device)
        node_pred_previous = th.zeros(len(routings), device=self.device)
        
        node_type = th.concatenate([routing.init_node_type for routing in routings])
        
        init_positions = th.concatenate([routing.init_positions for routing in routings], dim=0)
        target_positions = th.concatenate([routing.target_positions for routing in routings], dim=0)
        
        # Init switch positions
        switch_positions = [ placement(
            edge_index=th.stack(adj.coo()[:2], dim=0),
            node_type=node_type,
            floorplan_dim=routings[i].floorplan_dim,
            blockages_pos=routings[i].blockages_positions,
            blockages_size=routings[i].blockages_dimensions,
            init_positions=routings[i].init_positions,
            target_positions=routings[i].target_positions,
            ) for i, (adj, node_type) in enumerate(zip(*unbatch_adj(adj_no_route_node, batch[node_type != 3], node_type[node_type != 3]))) ]

        # Store rewards and probs
        reward_each_step = []
        probability_each_step = []
        
        # Sample
        for i in range(depth_episode):
            adj, adj_no_route_node, batch, node_expansion, node_pred_previous, node_type, reward, prob, switch_positions = self.expand(
                adj,
                adj_no_route_node,
                routings,
                batch,
                node_expansion,
                node_pred_previous,
                node_type,
                init_positions,
                target_positions,
                switch_positions,
                model=model,
                sign_net=sign_net,
                placement=placement
            )
            
            reward_each_step.append(reward)
            probability_each_step.append(prob)
            
            if node_expansion.max() <= 1:
                break
            
        if return_routing:
            adjs, node_types = unbatch_adj(adj, batch, node_type)
            generated_samples = []
            
            for i in range(len(adjs)):
                sample = {
                        "floorplan_size": routings[i].floorplan_dim,
                        "blockages_positions": routings[i].blockages_positions,
                        "blockages_dimensions": routings[i].blockages_dimensions,
                        "graph": Routing.torch_sparse_to_routing(adjs[i], node_types[i], switch_positions[i])
                    }
                
                generated_samples.append(sample)
            
            return th.stack(reward_each_step), th.stack(probability_each_step), generated_samples
        else:
            return th.stack(reward_each_step), th.stack(probability_each_step)
        
    
    def expand(
        self,
        adj_reduced,
        adj_no_route_node_reduced,
        routings,
        batch_reduced,
        node_expansion,
        node_pred_previous,
        node_type_reduced,
        init_positions,
        target_positions,
        switch_positions_reduced,
        model: Module,
        sign_net: Module,
        placement,
    ):
        """Expands a routing by a single level."""        
        # Construct the new routing
        # Expand the chosen node
        node_map = th.repeat_interleave(
            th.arange(0, (node_type_reduced == 0).sum(), device=self.device), node_expansion
        ) # Duplicate switch indices
        
        # Add the rest of the graph (node map is indices only for switches)
        all_node_map = th.cat([node_map, th.arange(node_expansion.size(0), adj_reduced.size(0), device=self.device)])
        
        batch = batch_reduced[all_node_map]
        node_type = node_type_reduced[all_node_map]

        expansion_matrix = SparseTensor(
            row=th.arange(all_node_map.size(0), device=self.device),
            col=all_node_map,
            value=th.ones(all_node_map.size(0), device=self.device),
        )
        
        adj_augmented, adj_no_route_node_augmented, number_new_route_nodes, new_batch = self.get_augmented_routing(adj_reduced, adj_no_route_node_reduced, expansion_matrix, node_type, batch)
        augmented_edge_index = th.stack(adj_augmented.coo()[:2], dim=0)
        
        # Add indices for the new route nodes inside the clusters
        node_type = th.cat(
            [node_type, 3*th.ones(number_new_route_nodes, device=self.device)]
        )
        batch = th.cat(
            [batch, new_batch]
        )
        
        switch_positions = th.cat(switch_positions_reduced, dim=0)[node_map]
        
        
        
        
        # get node embeddings for the expanded routing
        if self.spectrum_extractor is not None:
            spectral_features = th.cat(
                [
                    th.tensor(
                        self.spectrum_extractor(adj.to("cpu").to_scipy(layout="coo")),
                        dtype=th.float32,
                        device=self.device,
                    )
                    for adj in unbatch_adj(adj_augmented, batch, node_type)[0]
                ]
            )
            node_emb = sign_net(
                spectral_features=spectral_features, edge_index=adj_augmented
            )
        else:
            node_emb = th.randn(
                node_type.size(0), self.emb_features, device=self.device
            )
            
        
        
        
        # Decide next actions
        # Get indices of expanded switches
        new_type0 = th.repeat_interleave(th.arange(th.sum(node_type_reduced == 0), device=self.device)[node_expansion == 2], 2)
        new_type0[1::2] += 1
        
        routes_two_steps, routes_three_steps, routes_two_steps_no_route_nodes, routes_three_steps_no_route_nodes = self.get_routes_to_predict(adj_augmented, node_type, number_new_route_nodes, new_type0)
        
        edge_index_to_predict = th.cat([
                                    routes_two_steps.reshape(-1, 2),
                                    routes_three_steps.reshape(-1, 2)
                                ], dim=0).t()

        node_pred, route_edge_pred = model(
            edge_index=augmented_edge_index,
            edge_index_to_predict=edge_index_to_predict,
            batch=batch,
            node_type=node_type,
            init_positions=init_positions,
            target_positions=target_positions,
            switch_positions=switch_positions,
            model=model,
            node_emb=node_emb,
        )
        
        node_pred = node_pred.float().squeeze(1)
        route_edge_pred = route_edge_pred.float().squeeze(1)
        
        # Choose actions for next step
        # Which switch to expand for next expansion (one per sample)
        node_expansion = th.ones_like(node_pred, dtype=th.long)
    
        size = scatter(th.ones_like(batch[node_type == 0]), batch[node_type == 0])
        node_range_end = size.cumsum(0)
        node_range_start = node_range_end - size

        for i in range(len(routings)):
            new_node_idx = (
                th.argmax(
                    node_pred[node_range_start[i] : node_range_end[i]]
                )
                + node_range_start[i]
            )
            node_expansion[new_node_idx] = 2
            
        # Which edges to keep
        # Compute the predicted prob for each possiblity for each route to predict as mean(pred of edges composing it)
        n = node_type.size(0)

        # Map edge to its prediction index in the tensor
        # For all edges
        edge_id = augmented_edge_index[0] * n + augmented_edge_index[1]
        edge_id_to_edge_num = th.full((n * n,), -1, dtype=th.long, device=self.device)
        edge_id_to_edge_num[edge_id] = th.arange(edge_id.size(0), device=self.device)
        
        # Extract edges to predict
        edge_num_to_num_in_pred = th.zeros_like(edge_id_to_edge_num)
        edge_num_to_num_in_pred[edge_index_to_predict[0]*n + edge_index_to_predict[1]] = th.arange(edge_index_to_predict.size(1), device=self.device)
        
        # Compute probabiliites
        # Compute probabilities for two-step routes
        if routes_two_steps.numel() > 0:
           # Convert edges to edge IDs: last dimension [2] -> edge_id
           two_step_edge_ids = routes_two_steps[:, :, 0] * n + routes_two_steps[:, :, 1]  # Shape: [num_steps, num_routes]
           # Map to prediction indices
           two_step_pred_indices = edge_num_to_num_in_pred[two_step_edge_ids]  # Shape: [num_steps, num_routes]
           # Extract corresponding predicted values
           two_step_preds = route_edge_pred[two_step_pred_indices]  # Shape: [num_steps, num_routes]
           # Compute mean along the first dimension (num_steps)
           two_step_probs = th.mean(two_step_preds, dim=0)  # Shape: [num_routes]
        else:
           two_step_probs = th.empty(0, device=self.device)
        
        # Compute probabilities for three-step routes
        if routes_three_steps.numel() > 0:
           # Convert edges to edge IDs: last dimension [2] -> edge_id
           three_step_edge_ids = routes_three_steps[:, :, 0] * n + routes_three_steps[:, :, 1]  # Shape: [num_steps, num_routes]
           # Map to prediction indices
           three_step_pred_indices = edge_num_to_num_in_pred[three_step_edge_ids]  # Shape: [num_steps, num_routes]
           # Extract corresponding predicted values
           three_step_preds = route_edge_pred[three_step_pred_indices]  # Shape: [num_steps, num_routes]
           # Compute mean along the first dimension (num_steps)
           three_step_probs = th.mean(three_step_preds, dim=0)  # Shape: [num_routes]
        else:
           three_step_probs = th.empty(0, device=self.device)
        
        # Choose the best route from each group
        if edge_index_to_predict.numel() > 0:
            # Reshape probabilities to group them
            # Each group has 4 possibilities: [2-step, 3-step, 2-step_no_route, 3-step_no_route]
            
            # Stack probabilities for each group: [num_groups, 4]
            grouped_probs = th.cat([
                two_step_probs.reshape(-1, 2),      # Index 0 and 1 are the two possibilites for the same route, with length 2
                three_step_probs.reshape(-1, 2)     # Same for routes of length 3, thus why the reshape
            ], dim=1)  # Shape: [num_groups, 4]
            
            # Find best option for each group
            best_routes = th.argmax(grouped_probs, dim=1)  # Shape: [num_groups]
        
            # Extract choices for routes
            # Two steps
            indices = (best_routes < 2).nonzero(as_tuple=True)[0]
            values = best_routes[indices]
            
            indices = indices*2 + values
            chosen_edge_index = routes_two_steps[:, indices].reshape(-1, 2)
            route_selection_pred = two_step_probs[indices]
            route_selection_batch = batch[ routes_two_steps[0, indices, 0] ]
            
            indices = (best_routes >= 2).nonzero(as_tuple=True)[0]
            values = best_routes[indices]
            
            indices = indices*2 + values - 2
            if chosen_edge_index.size(0) > 0:
                chosen_edge_index = th.cat([ chosen_edge_index, routes_three_steps[:, indices].reshape(-1, 2) ])
                route_selection_pred = th.cat([ route_selection_pred, three_step_probs[indices] ])
                route_selection_batch = th.cat([ route_selection_batch, batch[ routes_three_steps[0, indices, 0] ] ])
            else:
                chosen_edge_index = routes_three_steps[:, indices].reshape(-1, 2)
                route_selection_pred = route_selection_pred, three_step_probs[indices]
                route_selection_batch = route_selection_batch, batch[ routes_three_steps[0, indices, 0] ] 
            
            # Construct the edge selection vector
            edge_selection = th.ones(augmented_edge_index.size(1), device=self.device)
            edge_selection[edge_id_to_edge_num[edge_index_to_predict[0] * n + edge_index_to_predict[1]]] = 0
            edge_selection[edge_id_to_edge_num[chosen_edge_index[:, 0] * n + chosen_edge_index[:, 1]]] = 1
        else:
            route_selection_pred = th.empty(0, dtype=th.float, device=self.device)
            route_selection_batch = th.empty(0, dtype=th.int, device=self.device)
            edge_selection = th.ones(augmented_edge_index.size(1), device=self.device)
        
        # Build new sparse adjacency matrix following choice for routes
        adj = SparseTensor.from_edge_index(
            augmented_edge_index[:, edge_selection == 1],
            sparse_sizes=adj_augmented.sizes(),
        )
        
        # Remove disconnected switches route nodes
        adj, nodes_kept = self.remove_isolated_nodes(adj, node_type)
        node_type = node_type[nodes_kept]
        batch = batch[nodes_kept]
        node_expansion = node_expansion[nodes_kept[node_type == 0]]
        node_pred = node_pred[nodes_kept[node_type == 0]]


        # Update the adjacency matrix without route node
        n = adj_no_route_node_augmented.size(0)
        augmented_edge_index = th.stack(adj_no_route_node_augmented.coo()[:2], dim=0)

        edge_id = augmented_edge_index[0] * n + augmented_edge_index[1]
        edge_id_to_edge_num = th.full((n * n,), -1, dtype=th.long, device=self.device)
        edge_id_to_edge_num[edge_id] = th.arange(edge_id.size(0), device=self.device)

        # Identify corresponding selected edges
        edge_index_to_predict = th.cat([
                                    routes_two_steps_no_route_nodes.reshape(-1, 2),
                                    routes_three_steps_no_route_nodes.reshape(-1, 2)
                                ], dim=0).t()
            
        if edge_index_to_predict.numel() > 0:
            # Two steps
            indices = (best_routes < 2).nonzero(as_tuple=True)[0]
            values = best_routes[indices]
            
            indices = indices*2 + values
            chosen_edge_index = routes_two_steps_no_route_nodes[:, indices].reshape(-1, 2)
            
            
            indices = (best_routes >= 2).nonzero(as_tuple=True)[0]
            values = best_routes[indices]
            
            indices = indices*2 - 2 + values
            chosen_edge_index = th.cat([ chosen_edge_index, routes_three_steps_no_route_nodes[:, indices].reshape(-1, 2) ])
            
            
            # Construct the edge selection vector            
            edge_selection = th.ones(augmented_edge_index.size(1), device=self.device)
            edge_selection[edge_id_to_edge_num[edge_index_to_predict[0] * n + edge_index_to_predict[1]]] = 0
            edge_selection[edge_id_to_edge_num[chosen_edge_index[:, 0] * n + chosen_edge_index[:, 1]]] = 1
        else:
            edge_selection = th.ones(augmented_edge_index.size(1), device=self.device)
            
        
        adj_no_route_node = SparseTensor.from_edge_index(
            augmented_edge_index[:, edge_selection == 1],
            sparse_sizes=adj_no_route_node_augmented.sizes(),
        )
        
        adj_no_route_node = adj_no_route_node[nodes_kept[node_type != 3], :][:, nodes_kept[node_type != 3]]

        
        
        # Get reward
        # get placement
        switch_positions = [ placement(
                edge_index=th.stack(adj_no_route_node.coo()[:2], dim=0),
                node_type=node_type,
                floorplan_dim=routings[i].floorplan_dim,
                blockages_pos=routings[i].blockages_positions,
                blockages_size=routings[i].blockages_dimensions,
                init_positions=routings[i].init_positions,
                target_positions=routings[i].target_positions,
            ) for i, (adj, node_type) in enumerate(zip(*unbatch_adj(adj_no_route_node, batch[node_type != 3], node_type[node_type != 3])))
        ]
        
        # Once we have the routing / placement, compute reward and probability for the chosen action
        wirelength = th.stack(
            [ routings[i].get_wirelength(adj_sample, node_type_sample, switch_positions[i], routelength=False)
            for i, (adj_sample, node_type_sample) in enumerate(zip(*unbatch_adj(adj, batch, node_type))) ],
        dim=0)
        
        routelength = th.stack(
            [ routings[i].get_wirelength(adj_sample, node_type_sample, switch_positions[i], routelength=True)
            for i, (adj_sample, node_type_sample) in enumerate(zip(*unbatch_adj(adj, batch, node_type))) ],
        dim=0)
        
        node_pred = node_pred[node_expansion == 2] # Extract predictions for expanded nodes (one per sample)
        prob = th.stack([ th.cat(
                [node_pred_previous[i].view(-1),
                 
                 route_selection_pred[route_selection_batch == i]
                 # Extract routes for this specific batch
                 
                 ]).mean() # = mean(pred_expanded_node, pred_chosen_route1, pred_chosen_route2, ...)
            
            for i in range (len(routings)) # For each sample
        ])
        
        reward = wirelength + 0.5*routelength
        
        return adj, adj_no_route_node, batch, node_expansion, node_pred, node_type, reward, prob, switch_positions
    
    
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


    def get_augmented_routing(self, adj_reduced, adj_no_route_node_reduced, expansion_matrix, node_type, batch):
        """Returns the expanded adjacency matrix: first switches are duplicated (expanded), then additional route nodes are created between the two children of a duplication.

        All edge weights are set to 1.
        """
        # For graph without route nodes
        n_route_nodes = (node_type == 3).sum()
        expansion_matrix_no_route_node = expansion_matrix[:-n_route_nodes, :][:, :-n_route_nodes]
        adj_no_route_node_augmented = (
            expansion_matrix_no_route_node @ adj_no_route_node_reduced.set_diag(1) @ expansion_matrix_no_route_node.t()
        ).remove_diag()
        adj_no_route_node_augmented = adj_no_route_node_augmented.set_value(
            th.ones(adj_no_route_node_augmented.nnz(), device=self.device), layout="coo"
        )
        
        # For graph with route nodes
        # Step 1: Compute the augmented adjacency matrix
        adj_augmented = (
            expansion_matrix @ adj_reduced @ expansion_matrix.t()
        )
        
        # Step 2: Identify children of expanded clusters
        row, col, _ = expansion_matrix.coo()
        
        expanded_clusters = th.where(expansion_matrix.sum(dim=0) > 1)[0]
        children_nodes = row[th.isin(col, expanded_clusters)]
        
        num_new_nodes = 0
        new_batch = th.empty(0, device=self.device, dtype=th.int64)
        
        if len(children_nodes) > 0:
            # Step 3: Find all forward-connected nodes for expanded clusters (ie child of the cluster -> other node)
            forward_edges = adj_augmented[children_nodes] # Shape: [num_expanded_nodes, num_nodes], = 1 if there is a forward edge else 0

            # Step 4: Identify nodes to duplicate (only those connected via forward edges, i.e. child_node -> node we have to duplicate, not the reverse)
            nodes_to_duplicate = (forward_edges.sum(dim=0) > 0)  # Shape: [num_nodes]
            num_new_nodes = nodes_to_duplicate.sum().item()
            
            if num_new_nodes > 0:
                # Step 5: Create additional indices for these new nodes
                new_node_indices = th.arange(
                    adj_augmented.size(0), adj_augmented.size(0) + num_new_nodes, device=adj_augmented.device()
                )
                
                # Step 6: Create the expanded adjacency matrix
                # A: Original augmented adjacency matrix
                A_row, A_col, _ = adj_augmented.coo()
                
                # Step 7: Create connections for new nodes
                # For B
                row, col, _ = adj_augmented[:, nodes_to_duplicate].coo()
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
                row, col, _ = adj_augmented[nodes_to_duplicate, :].coo()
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
                
                adj_augmented = SparseTensor(
                    row=row,
                    col=col,
                    value=th.ones_like(row),
                    sparse_sizes=(adj_augmented.size(0) + num_new_nodes, adj_augmented.size(0) + num_new_nodes),
                )
                
                new_batch = batch[nodes_to_duplicate]
                
        return adj_augmented, adj_no_route_node_augmented, num_new_nodes, new_batch
    
    def get_routes_to_predict(self,
                              adj: SparseTensor,
                              node_type: th.Tensor,
                              num_new_nodes: int,
                              new_type0: th.Tensor):
        """
        Returns routes grouped by equivalence class with edge_index tensors
        
        Args:
            adj: SparseTensor of edges
            node_type: Tensor where 1=type1, 2=type2, 3=type3, 4=type0
            num_new_nodes: Number of new type3 nodes per cluster
            new_type0: Tensor containing consecutive pairs of type0 nodes [c1_t0a, c1_t0b, c2_t0a, c2_t0b, ...]
        
        Returns:
            Two list of lists (one for graph with route nodes and one without) where:
            - Outer list contains equivalence classes (init, target)
            - Inner list contains all route options for that class
            - Each route is a tensor in edge_index format
        """
        row, col, _ = adj.coo()
        num_nodes = adj.size(0)
        new_type3_nodes = th.arange(num_nodes - num_new_nodes, num_nodes, device=new_type0.device)
        
        # Extract type 3 nodes that have connections type3 -> new type0, and that are not in the middle of the expanded cluster
        filter_before = th.isin(col, new_type0) & ~th.isin(row, new_type3_nodes)
        type3_before = row[filter_before]
        
        # Duplicate new type0 nodes to have one for each route
        new_type0_duplicated = col[filter_before]
        
        # Swap odd indices with even indices, this is useful to construct routes type3 -> first child -> second child -> type3
        new_type0_duplicated_swapped = new_type0_duplicated.view(-1, 2)[:, [1, 0]].flatten()
        
        # Duplicate twice new type3 nodes, one for the route with child1 -> child2, the other for child2 -> child1
        new_type3_nodes_duplicated =  th.repeat_interleave(new_type3_nodes, 2)
        
        # Extract type 3 nodes that have connections new type0 -> type3, and that are not in the middle of the expanded cluster
        filter_after = th.isin(row, new_type0) & ~th.isin(col, new_type3_nodes)
        type3_after = col[filter_after].sort()[0]
        
        # Construct the routes, we have to separate routes of different lengths as tensors are of constant dimensions
        # type3 before -> type0 -> type3 after
        routes_two_steps = th.stack((
            th.stack([type3_before, new_type0_duplicated], dim=1),
            th.stack([new_type0_duplicated, type3_after], dim=1)), dim=0)
        
        # type3 before -> type0 -> type3 middle -> other type0 -> type3 after
        routes_three_steps = th.stack([
            th.stack([type3_before, new_type0_duplicated], dim=1),
            th.stack([new_type0_duplicated, new_type3_nodes_duplicated], dim=1),
            th.stack([new_type3_nodes_duplicated, new_type0_duplicated_swapped], dim=1),
            th.stack([new_type0_duplicated_swapped, type3_after], dim=1),
            ], dim=0)
        
        
        
        # For the graph without route nodes, used for placement
        # type0 or type1 if no type0 -> type3 before
        filter_type3_before = th.isin(col, type3_before)
        src = row[filter_type3_before]
        dest = col[filter_type3_before]
        selection = th.zeros_like(src).bool()
        selection[node_type[src] == 0] = True # If there is a type0 node before, we select it
        
        # Otherwise we have to select the type1 node
        has_type0_before = th.zeros(adj.size(0), dtype=th.bool, device=new_type0.device)
        has_type0_before[dest[node_type[src] == 0]] = True # Has a type0 node before
        selection[(node_type[src] == 1) & (has_type0_before[dest] == False)] = True # If no type0 node before, then we select the type1 node
        before = src[selection] # This gives the before node we selected
        before_which_type3 = dest[selection] # And to which type3 node it is connected
        
        # But now we have only one before node for each type3 node, while there are two routes for each type3 nodes
        # So we need to duplicate the before nodes to have one for each route
        mapping = -th.ones(adj.size(0), dtype=th.long, device=before.device)    # Used to align the indices between type3_before and before_which_type3
        mapping[before_which_type3] = th.arange(len(before), device=before.device)
        before_idx = mapping[type3_before]
        before_broadcast = before[before_idx]
        
        
        # type3 after -> type0 or type2 if no type0
        filter_type3_after = th.isin(row, type3_after)
        src = row[filter_type3_after]
        dest = col[filter_type3_after]
        selection = th.zeros_like(src).bool()
        
        selection[node_type[dest] == 0] = True # If there is a type0 node after, we select it
        
        # Otherwise we have to select the type2 node
        has_type0_after = th.zeros(adj.size(0), dtype=th.bool, device=new_type0.device)
        has_type0_after[src[node_type[dest] == 0]] = True # Has a type0 node before
        
        selection[(node_type[dest] == 2) & (has_type0_after[dest] == False)] = True # If no type0 node after, then we select the type2 node
        after = dest[selection]
        after_which_type3 = src[selection]
        
        # Broadcast
        mapping = -th.ones(adj.size(0), dtype=th.long, device=after.device)    # Used to align the indices between type3_after and after_which_type3
        mapping[after_which_type3] = th.arange(len(after), device=after.device)
        after_idx = mapping[type3_after]
        after_broadcast = after[after_idx]
        
        
        # Construct the routes, we have to separate routes of different lengths as tensors are of constant dimensions
        # type0 before -> type0 -> type0 after
        routes_two_steps_no_route_nodes = th.stack([
            th.stack([before_broadcast, new_type0_duplicated], dim=1),
            th.stack([new_type0_duplicated, after_broadcast], dim=1)], dim=0)
        
        # type0 before -> type0 middle -> other type0 middle -> type0 after
        routes_three_steps_no_route_nodes = th.stack([
            th.stack([before_broadcast, new_type0_duplicated], dim=1),
            th.stack([new_type0_duplicated, new_type0_duplicated_swapped], dim=1),
            th.stack([new_type0_duplicated_swapped, after_broadcast], dim=1),
            ], dim=0)
            
        
        return routes_two_steps, routes_three_steps, routes_two_steps_no_route_nodes, routes_three_steps_no_route_nodes
    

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



def unbatch_adj(adj, batch, node_type) -> tuple:
    size = scatter(th.ones_like(batch), batch)
    routing_end_idx = size.cumsum(0)
    routing_start_idx = routing_end_idx - size
    
    return [ adj[routing_start_idx[i] : routing_end_idx[i], :][:, routing_start_idx[i] : routing_end_idx[i] ]
    for i in range(len(size)) ], [ node_type[routing_start_idx[i] : routing_end_idx[i]] for i in range(len(size)) ]