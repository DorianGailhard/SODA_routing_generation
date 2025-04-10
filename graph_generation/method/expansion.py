import networkx as nx
import torch as th
from th.nn import Module
from torch_scatter import scatter
from torch_sparse import SparseTensor
from torch_geometric.utils import block_diag

from collections import defaultdict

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


    def run_episode(self, routings, model: Module, sign_net: Module, placement):
        """Samples a batch of routings."""
        # Init the batch
        adj = block_diag([routing.init_adj for routing in routings])
        batch = th.repeat_interleave(th.arange(len(routings), device=self.device), [routing.node_type.shape[0] for routing in routings])
        
        node_expansion = th.ones_like(batch)
        node_pred = th.zeros(len(routings), device=self.device)
        
        route_selection_pred = th.zeros(len(adj.nnz()), device=self.device)
        
        node_type = th.concatenate([routing.node_type for routing in routings])
        target_size = 10 * th.ones(len(routings), device=self.device)
        
        init_positions = th.concatenate([routing.blockages_positions for routing in routings], dim=0)
        target_positions = th.concatenate([routing.blockages_positions for routing in routings], dim=0)
        
        # Init switch positions
        switch_positions = [ placement(
            edge_index=th.stack(adj.coo()[:2], dim=0),
            node_type=node_type,
            floorplan_dim=routings[i].floorplan_dim,
            blockages_pos=routings[i].blockages_pos,
            blockages_size=routings[i].blockages_size,
            ) for i, (adj, node_type) in enumerate(zip(unbatch_adj(adj, batch, node_type))) ]
        
        # Store rewards and probs
        reward_each_step = []
        probability_each_step = []
        reward_terms = []
        
        # Sample
        while (node_type == 0).sum() < target_size.sum():
            adj, batch, node_expansion, node_pred, route_selection_pred, edge_selection, edge_pred, node_type, reward, prob, switch_positions = self.expand(
                adj,
                routings,
                batch,
                node_expansion,
                node_pred,
                route_selection_pred,
                node_type,
                init_positions,
                target_positions,
                switch_positions,
                target_size,
                model=model,
                sign_net=sign_net,
                placement=placement
            )
            
            reward_each_step.append(reward)
            probability_each_step.append(prob)
            
            if node_expansion.max() <= 1:
                break
        
        return reward_each_step, probability_each_step, reward_terms
    
    def run_test(self, routings, model: Module, sign_net: Module, placement):
        #
          """      
        # return routings      
        # First group nodes from the same graph together (augmented adj computation is a bit complicated and the indices are not necessarily contiguous)
        sort_indices = th.argsort(batch)
        adj = adj[sort_indices, :][:, sort_indices]
        node_type = node_type[sort_indices]        
        
        adjs, node_types = unbatch_adj(adj, batch, node_type)
        routings = [Routing.torch_sparse_to_routing(adj, node_type, switch_positions)]
        
        return reward_each_step, probability_each_step, reward_terms"""
    
    def expand(
        self,
        adj_reduced,
        routings,
        batch_reduced,
        node_expansion,
        node_pred,
        route_selection_pred,
        node_type_reduced,
        init_positions,
        target_positions,
        switch_positions_reduced,
        target_size,
        model: Module,
        sign_net: Module,
        placement,
    ):
        """Expands a routing by a single level."""
        # get node embeddings for the reduced routing
        if self.spectrum_extractor is not None:
            spectral_features = th.cat(
                [
                    th.tensor(
                        self.spectrum_extractor(adj.to("cpu").to_scipy(layout="coo")),
                        dtype=th.float32,
                        device=self.device,
                    )
                    for adj in unbatch_adj(adj_reduced, batch_reduced, node_type_reduced)[0]
                ]
            )
            node_emb_reduced = sign_net(
                spectral_features=spectral_features, edge_index=adj_reduced
            )
        else:
            node_emb_reduced = th.randn(
                node_type_reduced.size(0), self.emb_features, device=self.device
            )
        
        
        # Construct the new routing
        # Expand the chosen node
        node_map = th.repeat_interleave(
            th.arange(0, th.sum(node_type_reduced == 0), device=self.device), node_expansion
        )
        
        all_node_map = th.cat([node_map, th.arange(node_map.size(0), node_map.size(0) + adj_reduced.size(0), device=self.device)])
        
        expansion_matrix = SparseTensor(
            row=th.arange(all_node_map.size(0), device=self.device),
            col=all_node_map,
            value=th.ones(all_node_map.size(0), device=self.device),
        )
        
        adj_augmented, number_new_route_nodes, new_batch = self.get_augmented_routing(adj_reduced, expansion_matrix, batch_reduced)
        augmented_edge_index = th.stack(adj_augmented.coo()[:2], dim=0)
        
        node_type = th.cat([node_type_reduced, th.ones(number_new_route_nodes, device=self.device)])
        batch = th.cat([batch_reduced[all_node_map], new_batch])
        all_node_map = th.cat([node_map, th.arange(node_map.size(0), node_map.size(0) + number_new_route_nodes, device=self.device)])
        
        node_emb = node_emb_reduced[all_node_map]
        switch_positions = switch_positions_reduced[node_map]
        
        
        
        # Get reward for previous action
        # get placement
        switch_positions = [ placement(
            edge_index=th.stack(adj.coo()[:2], dim=0),
            node_type=node_type,
            floorplan_dim=routings[i].floorplan_dim,
            blockages_pos=routings[i].blockages_pos,
            blockages_size=routings[i].blockages_size,
            ) for i, (adj, node_type) in enumerate(zip(unbatch_adj(adj_reduced, batch, node_type))) ]
        
        # Compute reward and probability for the chosen action
        wirelength = th.cat([routings[i].get_wirelength(adj, node_type, switch_positions[i], route=False)
                             for i, (adj, node_type) in enumerate(zip(unbatch_adj(adj_reduced, batch, node_type))) ],
                            dim=0)
        
        routelength = th.cat([routings[i].get_wirelength(adj, node_type, switch_positions[i], route=True)
                             for i, (adj, node_type) in enumerate(zip(unbatch_adj(adj_reduced, batch, node_type))) ],
                            dim=0)
        
        prob = node_pred[node_expansion == 2]
        prob = th.cat([prob, route_selection_pred], dim=-1).mean()
        reward = wirelength + 0.5*routelength
        
        
        
        # Decide next actions
        new_type0 = th.repeat_interleave(th.arange(th.sum(node_type_reduced == 0), device=self.device)[node_expansion == 2], 2)
        new_type0[1::2] += 1
        
        routes = self.get_routes_to_predict(adj_reduced, node_type, number_new_route_nodes, new_type0)
        edge_index_to_predict = th.cat(routes, dim=0)
        
        
        node_pred, route_edge_pred = model.predict_prob(
            edge_index=augmented_edge_index,
            edge_index_to_predict=edge_index_to_predict,
            batch=batch,
            node_type=node_type,
            init_positions=init_positions,
            target_positions=target_positions,
            switch_positions=th.cat(switch_positions, dim=0),
            model=model,
            model_kwargs={
                "node_emb": node_emb,
                "target_size": target_size.float(),
            },
        )
        
        # Choose actions for next step
        # Which switch to expand
        node_to_expand = th.argmax(node_pred)

        # get node attributes
        node_attr = th.ones(batch_reduced.size(0), dtype=th.long, device=self.device)
        node_attr[node_to_expand] = 2
        
        
        # Which edges to keep
        # Compute the predicted prob for each possiblity for each route to predict as the mean of the pred for the edges composing it
        n = node_type.size(0)
        
        edge_id = augmented_edge_index[0] * n + augmented_edge_index[1]
        edge_id_to_edge_num = th.full((n * n,), -1, dtype=th.long, device=self.device)
        edge_id_to_edge_num[edge_id] = th.arange(edge_id.size(0), device=self.device)
        
        edge_to_pred_idx = th.argsort(edge_id_to_edge_num[edge_index_to_predict])
        
        predicted_probs = [[ th.mean([route_edge_pred[edge_to_pred_idx[edge]] for edge in possibility]) for possibility in route] for route in routes]
        
        best = th.argmax(predicted_probs, dim=1)
        chosen_possibility = [ routes[i][best[i]] for i in range(len(best)) ]
        
        route_selection_pred = [ predicted_probs[i][best[i]] for i in range(len(best)) ]
        
        edge_selection = th.ones(augmented_edge_index, device=self.device)
        
        for route in routes:
            for possibility in route:
                for edge in possibility:
                    edge_selection[edge_id_to_edge_num[edge[0] * n + edge[1]]] = 0
                    
        for possibility in chosen_possibility:
            for edge in possibility:
                edge_selection[edge_id_to_edge_num[edge[0] * n + edge[1]]] = 1
                
        
        
        # Build new sparse adjacency matrix following choice for routes
        adj = SparseTensor.from_edge_index(
            augmented_edge_index[:, edge_selection],
            sparse_sizes=adj_augmented.sizes(),
        )
        
        # Remove disconnected switches and route nodes
        adj, nodes_kept = self.remove_isolated_nodes(adj)
        node_type = node_type[nodes_kept]
        
        
        return adj, batch, node_attr, node_pred, route_selection_pred, node_type, reward, prob, switch_positions
    
    def remove_isolated_nodes(self, adj_matrix):
        # Step 1: Get the row and column indices from the COO representation
        row, col = adj_matrix.coo()
    
        # Step 2: Identify connected nodes (nodes that appear in either row or col)
        connected_nodes = th.unique(th.cat([row, col]), sorted=True)
    
        # Step 3: Create a mapping from old node indices to new ones
        node_mapping = th.zeros(adj_matrix.size(0), dtype=th.long, device=self.device)
        node_mapping[connected_nodes] = th.arange(connected_nodes.size(0), device=self.device)
    
        # Step 4: Remap the row and column indices
        new_row = node_mapping[row]
        new_col = node_mapping[col]
    
        # Step 5: Create the new sparse tensor with updated size
        adj_matrix = SparseTensor(
            row=new_row,
            col=new_col,
            value=th.ones_like(new_row),
            sparse_sizes=(connected_nodes.size(0), connected_nodes.size(0)),
        )
    
        return adj_matrix, connected_nodes

    def get_augmented_routing(self, adj_reduced, expansion_matrix, node_type_reduced, batch):
        """Returns the expanded adjacency matrix: first switches are duplicated (expanded), then additional route nodes are created between the two children of a duplication.

        All edge weights are set to 1.
        """
        # Step 1: Compute the augmented adjacency matrix
        adj_expanded = (
            expansion_matrix @ adj_reduced @ expansion_matrix.t()
        )
        
        row, col = expansion_matrix.coo()
        node_type = node_type_reduced[col[th.argsort(row)]]
        
        # Step 2: Identify expanded nodes
        expanded_nodes = th.where(expansion_matrix.sum(dim=0) > 1)[0]
        
        if len(expanded_nodes) > 0:
            # Step 3: Find all forward-connected nodes for duplicated nodes
            forward_edges = adj_expanded[expanded_nodes] > 0 # Shape: [num_expanded_nodes, num_nodes]
            
            # Step 4: Identify nodes to duplicate (only those connected via forward edges, i.e. duplicated_node -> other_node, not the reverse)
            nodes_to_duplicate = (forward_edges.sum(dim=0) > 0) & (node_type == 3)  # Shape: [num_nodes]
            num_new_nodes = nodes_to_duplicate.sum().item()
            
            if num_new_nodes > 0:
                # Step 5: Create additional indices for these new nodes
                new_node_indices = th.arange(
                    adj_expanded.size(0), adj_expanded.size(0) + num_new_nodes, device=adj_expanded.device()
                )
                
                # Step 6: Create the expanded adjacency matrix
                # A: Original augmented adjacency matrix
                A_row, A_col = adj_expanded.coo()
                
                # Step 7: Create connections for new nodes
                # For B
                B_row, col = adj_expanded[:, nodes_to_duplicate].coo()
                B_row = B_row[node_type[B_row] != 0] # Filter to keep only connections to init and target
                B_col = new_node_indices[col[node_type[B_row] != 0]]
                
                # Now connect to the two children of each expansion
                switch_id, route_node_id = adj_expanded[expanded_nodes, nodes_to_duplicate].coo()
                children_nodes_id, id_cluster = expansion_matrix[expanded_nodes].coo()
                
                argsort_children_id = th.argsort(children_nodes_id)
                id_cluster = id_cluster[argsort_children_id]
                
                clusters = id_cluster[th.searchsorted(children_nodes_id[argsort_children_id], switch_id)]
                
                row_exp, col_exp = expansion_matrix[:, clusters].coo() 
                
                new_col = new_node_indices[th.repeat_interleave(route_node_id[th.argsort(clusters)], 2)]
                new_row = row_exp[th.argsort(clusters[col_exp])]
                
                # Concatenate results to B_row and B_col
                B_row = th.cat([B_row, new_row])
                B_col = th.cat([B_col, new_col])
                
                
                # For C
                row, C_col = adj_expanded[nodes_to_duplicate, :].coo()
                C_col = C_col[node_type[C_col] != 0] # Filter to keep only connections to init and target
                C_row = new_node_indices[row[node_type[C_col] != 0]]
                
                # Now connect to the two children of each expansion
                switch_id, route_node_id = adj_expanded[expanded_nodes, nodes_to_duplicate].coo()
                children_nodes_id, id_cluster = expansion_matrix[expanded_nodes].coo()
                
                # Indices already computed for B, we put edges in both directions
                new_row = new_node_indices[th.repeat_interleave(route_node_id[th.argsort(clusters)], 2)]
                new_col = row_exp[th.argsort(clusters[col_exp])]
                
                # Concatenate results to B_row and B_col
                C_row = th.cat([C_row, new_row])
                C_col = th.cat([C_col, new_col])
                
                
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
                    sparse_sizes=(adj_expanded.size(0) + num_new_nodes, adj_expanded.size(0) + num_new_nodes),
                )
                
                new_batch = batch[nodes_to_duplicate]
            else:
                num_new_nodes = 0
                new_batch = th.Tensor([], device=self.device)
                
        return adj_augmented, num_new_nodes, new_batch

    def get_routes_to_predict(adj: SparseTensor,
                             node_type: th.Tensor,
                             num_new_nodes: int,
                             new_type0: th.Tensor):
        """
        Minimal route analysis with single node per equivalence class
        
        Args:
            adj: SparseTensor of edges
            node_type: Tensor where 1=type1, 2=type2, 3=type3, 4=type0
            num_new_nodes: Number of new type3 nodes per cluster
            new_type0: Tensor containing consecutive pairs of type0 nodes [c1_t0a, c1_t0b, c2_t0a, c2_t0b, ...]
        
        Returns:
            Dict mapping (type1, type2) tuples to route information
        """
        row, col, _ = adj.coo()
        num_nodes = adj.size(0)
        new_type3_nodes = list(range(num_nodes - num_new_nodes, num_nodes))
        
        # Group type0 nodes into consecutive pairs
        type0_pairs = [(new_type0[i], new_type0[i+1]) for i in range(0, len(new_type0), 2)]
        
        # Build edge index mapping (src, dst) -> edge_idx
        edge_map = defaultdict(dict)
        for idx, (src, dst) in enumerate(zip(row.tolist(), col.tolist())):
            edge_map[src][dst] = idx
        
        # Build equivalence classes
        eq_classes = {}
        
        # Process each type0 pair
        for type0_1, type0_2 in type0_pairs:
            # Get all connected type3 nodes (connected to both type0_1 and type0_2)
            connected_type3 = set(col[(row == type0_1)].tolist()) & set(col[(row == type0_2)].tolist())
            
            # Classify nodes for this pair
            for node in set(row[(col == type0_1) | (col == type0_2)].tolist()):
                if node in new_type3_nodes:
                    continue
                neighbors = col[row == node].tolist()
                type1 = tuple(sorted(n for n in neighbors if node_type[n] == 1))
                type2 = tuple(sorted(n for n in neighbors if node_type[n] == 2))
                
                # There's exactly one before node per (type1, type2) pair
                if (type1, type2) not in eq_classes:
                    eq_classes[(type1, type2)] = {
                        'before': None,
                        'inside': None,
                        'after': None,
                        'type0_pairs': []
                    }
                eq_classes[(type1, type2)]['before'] = node
            
            for node in set(col[(row == type0_1) | (row == type0_2)].tolist()):
                if node in new_type3_nodes:
                    continue
                neighbors = col[row == node].tolist()
                type1 = tuple(sorted(n for n in neighbors if node_type[n] == 1))
                type2 = tuple(sorted(n for n in neighbors if node_type[n] == 2))
                
                # There's exactly one after node per (type1, type2) pair
                eq_classes[(type1, type2)]['after'] = node
            
            # Process inside nodes (new nodes connected to both type0)
            for node in set(new_type3_nodes) & connected_type3:
                neighbors = col[row == node].tolist()
                type1 = tuple(sorted(n for n in neighbors if node_type[n] == 1))
                type2 = tuple(sorted(n for n in neighbors if node_type[n] == 2))
                
                # There's exactly one inside node per (type1, type2) pair
                eq_classes[(type1, type2)]['inside'] = node
                eq_classes[(type1, type2)]['type0_pairs'].append((type0_1, type0_2))
        
        # Generate all possible routes
        for (type1, type2), data in eq_classes.items():
            routes = []
            
            # Get the single nodes
            before = data['before']
            inside = data['inside']
            after = data['after']
            
            # Generate routes for each type0 pair
            for type0_1, type0_2 in data['type0_pairs']:
                # Direct routes (2 variants)
                routes.extend([
                    {
                        'type': 'direct',
                        'path': [before, type0_1, after],
                        'edges': [edge_map[before][type0_1], edge_map[type0_1][after]],
                        'type0_pair': (type0_1, type0_2)
                    },
                    {
                        'type': 'direct',
                        'path': [before, type0_2, after],
                        'edges': [edge_map[before][type0_2], edge_map[type0_2][after]],
                        'type0_pair': (type0_1, type0_2)
                    }
                ])
                
                # Via inside routes (2 variants)
                routes.extend([
                    {
                        'type': 'via_inside',
                        'path': [before, type0_1, inside, type0_2, after],
                        'edges': [
                            edge_map[before][type0_1],
                            edge_map[type0_1][inside],
                            edge_map[inside][type0_2],
                            edge_map[type0_2][after]
                        ],
                        'type0_pair': (type0_1, type0_2)
                    },
                    {
                        'type': 'via_inside',
                        'path': [before, type0_2, inside, type0_1, after],
                        'edges': [
                            edge_map[before][type0_2],
                            edge_map[type0_2][inside],
                            edge_map[inside][type0_1],
                            edge_map[type0_1][after]
                        ],
                        'type0_pair': (type0_1, type0_2)
                    }
                ])
            
            data['routes'] = routes
        
        return eq_classes


def unbatch_adj(adj, batch, node_type) -> tuple:
    size = scatter(th.ones_like(batch), batch)
    
    routing_end_idx = size.cumsum(0)
    routing_start_idx = routing_end_idx - size
    
    return [ adj[routing_start_idx[i] : routing_end_idx[i], :][:, routing_start_idx[i] : routing_end_idx[i] ]
    for i in range(len(size)) ], [ node_type[routing_start_idx[i] : routing_end_idx[i]] for i in range(len(size)) ]