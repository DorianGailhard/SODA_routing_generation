import torch as th
import networkx as nx
from torch_sparse import SparseTensor

import numpy as np

from .wirelength import ManhattanDistanceCalculator, ManhattanDistanceCalculator_FinitePositions

class Routing:
    def __init__(self, routing, positions_predicted_by_model):
        # Initialize the attributes for the Routing class
        self.device = "cuda" if th.cuda.is_available() else "cpu"
        
        self.adj, self.node_type, self.switch_positions, self.init_positions, self.target_positions = self.routing_to_torch_sparse(routing["graph"])
        
        self.init_adj, self.init_node_type, self.init_route_id = self.get_init_torch_sparse(self.adj, self.node_type)
        
        self.blockages_positions = th.stack([th.tensor(block["pos"], device=self.device) for block in routing["blockages"]], dim=0)
        self.blockages_dimensions = th.stack([th.tensor(block["dim"], device=self.device) for block in routing["blockages"]], dim=0)
        
        self.floorplan_dim = routing["floorplan_dim"] # (height, width)
        
        self.placement_positions = self.compute_placement_positions()

        # Initialize Manhattan distance calculator
        if not positions_predicted_by_model:
            self.manhattan_calculator = ManhattanDistanceCalculator(self.floorplan_dim, self.blockages_positions, self.blockages_dimensions, self.device)
        else:
            self.manhattan_calculator = ManhattanDistanceCalculator_FinitePositions(self.floorplan_dim, self.blockages_positions, self.blockages_dimensions, self.placement_positions, self.device)
        
    def routing_to_torch_sparse(self, route_graph):
        node_mapping = {}
        node_type_list = []
        positions_list = []
        edge_list = []
        
        node_type_str_to_int = {"s": 0, "i" : 1, "t": 2}
        
        # Assign unique indices to nodes
        for idx, node in enumerate(route_graph.nodes):
            node_mapping[node] = idx
            node_type_list.append(node_type_str_to_int[route_graph.nodes[node]["T"]])  # Assign type
            positions_list.append([route_graph.nodes[node]["x"], route_graph.nodes[node]["y"]])
        
        # Process edges and create route nodes
        for u, v in route_graph.edges:
            for route in route_graph.edges[u, v]["routes"]:
                route_node = f"route_{u}_{v}_{route}"
                route_idx = len(node_mapping)
                node_mapping[route_node] = route_idx
                node_type_list.append(3)  # Route node type
                
                # Insert a route node inside the edge
                edge_list.append((node_mapping[u], route_idx)) # switch -> route node
                edge_list.append((route_idx, node_mapping[v])) # route node -> other switch
                
                edge_list.append((node_mapping[route[0]], route_idx)) # init -> route node
                edge_list.append((route_idx, node_mapping[route[0]])) # route node -> init
                
                edge_list.append((node_mapping[route[1]], route_idx)) # target -> route node
                edge_list.append((route_idx, node_mapping[route[1]])) # route node -> target
                
        # Convert edge list to tensors
        edge_index = th.tensor(edge_list, dtype=th.long, device=self.device).t()
        num_nodes = len(node_mapping)
        
        # Create adjacency matrix as sparse tensor
        adjacency_matrix = SparseTensor.from_edge_index(edge_index, sparse_sizes=(num_nodes, num_nodes)).coalesce(reduce="mean")
        
        # Convert to tensors
        node_type = th.tensor(node_type_list, dtype=th.long, device=self.device)
        positions = th.tensor(positions_list, dtype=th.float32, device=self.device)
        
        # Sort so we have node_type = [0, 0, ... 1, 1, ... 2 .. 3]
        sorted_order = th.argsort(node_type)
        
        adjacency_matrix = adjacency_matrix[sorted_order, :][:, sorted_order]
        node_type = node_type[sorted_order]
        positions = positions[sorted_order[node_type != 3]]
        
        node_type_no_3 = node_type[node_type != 3]
        
        return adjacency_matrix, node_type, positions[node_type_no_3 == 0], positions[node_type_no_3 == 1], positions[node_type_no_3 == 2]
    
    
    def torch_sparse_to_routing(self, adj_matrix, node_type, positions_switches):
        routing = nx.DiGraph()
        
        # Get positions
        positions = th.zeros((node_type.size(0), 2), device=self.device)
        positions[node_type == 0] = positions_switches
        positions[node_type == 1] = self.init_positions
        positions[node_type == 2] = self.target_positions
        
        # Create nodes
        type_for_label = {0: "switch", 1: "init", 2: "target"}
        
        node_indices = th.where(node_type != 3)[0]
        node_attrs = {
            i.item(): {
                'T': node_type[i].item(),
                'x': positions[i][0].item(),
                'y': positions[i][1].item(),
                'label': type_for_label[node_type[i].item()] + str((node_type[:i] == node_type[i]).sum().item())
            } for i in node_indices
        }
        
        routing.add_nodes_from(node_attrs.items())
        
        # Find route nodes (type 3)
        row, col, _ = adj_matrix.coo()
        
        route_nodes = th.where(node_type == 3)[0]
        processed_routes = {}
        
        # Process route nodes
        for route_node in route_nodes:
            route_node = route_node.item()
            
            neighbors_in = row[col == route_node]
            neighbors_out = col[row == route_node]
            
            switch_in = neighbors_in[node_type[neighbors_in] == 0]
            switch_out = neighbors_out[node_type[neighbors_out] == 0]
            
            # Find how to collapse the route node
            if len(switch_in) == 1 and len(switch_out) == 1: # switch -> switch
                u, v = switch_in[0].item(), switch_out[0].item()
                route = (
                    row[(col == route_node) & (node_type[row] == 1)][0].item(),
                    col[(row == route_node) & (node_type[col] == 2)][0].item()
                )
            elif len(switch_in) == 1 and len(switch_out) == 0: # switch -> target
                u, v = switch_in[0].item(), neighbors_out[node_type[neighbors_out] == 2].item()
                route = (
                    row[(col == route_node) & (node_type[row] == 1)][0].item(),
                    v
                )
            elif len(switch_in) == 0 and len(switch_out) == 1: # init -> switch
                u, v = neighbors_in[node_type[neighbors_in] == 1].item(), switch_out[0].item()
                route = (
                    u,
                    col[(row == route_node) & (node_type[col] == 2)][0].item()
                )
            elif len(switch_in) == 0 and len(switch_out) == 0: # init -> target
                u, v = neighbors_in[node_type[neighbors_in] == 1].item(), neighbors_out[node_type[neighbors_out] == 2].item()
                route = (
                    u,
                    v
                )
            
            # Update processed routes
            key = (u, v)
            processed_routes.setdefault(key, []).append(route)
        
        # Add edges
        for (u, v), routes in processed_routes.items():
            routing.add_edge(u, v, attrs={"routes": routes})
            
        return routing
    
    
    def get_init_torch_sparse(self, adj, node_type):
        row, col, _ = adj.coo()
        init_target_pairs = set()
        
        # Get all route nodes (type=3)
        route_nodes = th.where(node_type == 3)[0]
        
        for r in route_nodes:
            # Get all neighbors of this route node
            neighbors = col[row == r]  # Outgoing edges from route node `r`
            
            # Extract the initiator(s) and target(s)
            initiators = neighbors[node_type[neighbors] == 1]
            targets = neighbors[node_type[neighbors] == 2]
            
            init_target_pairs.add((initiators[0].item(), targets[0].item()))
            
        # Now build the sparse adjacency matrix
        row_list = []
        col_list = []
        
        shift_index = (node_type == 0).sum() - 1 # How much is it necessary to shift the indices for initiators and targets
        
        node_type = th.tensor([0] + [1]*(node_type == 1).sum() + [2]*(node_type == 2).sum() + [3]*(2 * len(init_target_pairs)), device=self.device)
        route_id = -th.ones_like(node_type)
        n_nodes = len(node_type)
        
        for i, (init, target) in enumerate(init_target_pairs):
            # route id
            route_id[n_nodes-1 - 2*i] = i
            route_id[n_nodes-1 - 2*i - 1] = i
            
            # init <-> left route node
            row_list.append(init - shift_index)
            col_list.append(n_nodes-1 - 2*i) # n_nodes-1 because indices start at 0
            
            row_list.append(n_nodes-1 - 2*i)
            col_list.append(init - shift_index)
            
            # left route node <-> target
            row_list.append(target - shift_index)
            col_list.append(n_nodes-1 - 2*i)
            
            row_list.append(n_nodes-1 - 2*i)
            col_list.append(target - shift_index)
            
            
            # left route node -> switch
            row_list.append(n_nodes-1 - 2*i)
            col_list.append(0)
            
            # switch -> right route node
            row_list.append(0)
            col_list.append(n_nodes-1 - 2*i - 1)
            
            
            # right route node <-> init
            row_list.append(n_nodes-1 - 2*i - 1)
            col_list.append(init - shift_index)
            
            row_list.append(init - shift_index)
            col_list.append(n_nodes-1 - 2*i - 1)
            
            # right route node <-> target
            row_list.append(n_nodes-1 - 2*i - 1)
            col_list.append(target - shift_index)
            
            row_list.append(target - shift_index)
            col_list.append(n_nodes-1 - 2*i - 1)
            
        
        adj = SparseTensor(
            row=th.tensor(row_list, device=self.device),
            col=th.tensor(col_list, device=self.device),
            value=th.ones(len(row_list), device=self.device),
            sparse_sizes=(node_type.size(0), node_type.size(0))
        )
        
        return adj, node_type, route_id
    
    def compute_placement_positions(self):
        # Extract blockage boundaries
        blockage_mins = self.blockages_positions  # [n_blockages, 2]
        blockage_sizes = self.blockages_dimensions
        blockage_maxs = blockage_mins + blockage_sizes
    
        # Collect y (row) and x (col) coordinates from blockage corners
        y_coords = th.cat([
            blockage_mins[:, 0], 
            blockage_maxs[:, 0],
            self.init_positions[:, 0],
            self.target_positions[:, 0]
        ]).unique()
    
        x_coords = th.cat([
            blockage_mins[:, 1], 
            blockage_maxs[:, 1],
            self.init_positions[:, 1],
            self.target_positions[:, 1]
        ]).unique()
    
        # Build full Hanan grid
        yy, xx = th.meshgrid(y_coords, x_coords, indexing='ij')
        positions = th.stack([yy.flatten(), xx.flatten()], dim=1)  # [n_positions, 2]
    
        # Filter out points inside any blockage
        pos = positions.unsqueeze(1)  # [n_positions, 1, 2]
        blk_min = blockage_mins.unsqueeze(0)  # [1, n_blockages, 2]
        blk_max = blockage_maxs.unsqueeze(0)  # [1, n_blockages, 2]
    
        inside_y = (pos[:, :, 0] > blk_min[:, :, 0]) & (pos[:, :, 0] < blk_max[:, :, 0])
        inside_x = (pos[:, :, 1] > blk_min[:, :, 1]) & (pos[:, :, 1] < blk_max[:, :, 1])
        inside_any_block = (inside_y & inside_x).any(dim=1)
    
        # Handle seam points ---
        # A point is "on the border" of a blockage if its y matches the top/bottom edge
        # while x is inside horizontally, OR its x matches left/right edge while y is inside vertically
        on_horizontal_border = ((pos[:, :, 0] == blk_min[:, :, 0]) | (pos[:, :, 0] == blk_max[:, :, 0])) \
                               & (pos[:, :, 1] >= blk_min[:, :, 1]) & (pos[:, :, 1] <= blk_max[:, :, 1])
        on_vertical_border = ((pos[:, :, 1] == blk_min[:, :, 1]) | (pos[:, :, 1] == blk_max[:, :, 1])) \
                             & (pos[:, :, 0] >= blk_min[:, :, 0]) & (pos[:, :, 0] <= blk_max[:, :, 0])
    
        on_border = on_horizontal_border | on_vertical_border  # [n_positions, n_blockages]
        n_borders = on_border.sum(dim=1)  # count how many blockages share this point
    
        # Valid if not inside a block, and not on seams (≤1 border contact is fine)
        valid_positions = positions[(~inside_any_block) & (n_borders <= 1)]
    
        return valid_positions

    def get_wirelength(self, adj: SparseTensor, node_type: th.Tensor,
                   positions_switches: th.Tensor, batch: th.Tensor) :
        """
        Vectorized total wirelength computation using batched Manhattan distances.
        Return both wirelength and routelength.
        """
        def accumulate_distances(p1: th.Tensor, p2: th.Tensor, weights: th.Tensor, batch: th.Tensor, batch_size: int):
            if p1.numel() == 0 or p1.numel() != p2.numel():
                return 0.0, 0.0
        
            dists = self.manhattan_calculator.calculate_distances(p1, p2)
        
            # Pad result to ensure same size as batch
            wirelength = th.zeros(batch_size, device=batch.device, dtype=th.float)
            routelength = th.zeros(batch_size, device=batch.device, dtype=th.float)
            wirelength.scatter_add_(0, batch, dists)
            routelength.scatter_add_(0, batch, dists * weights.float())
        
            return wirelength, routelength
        
        total_wirelength = th.zeros(batch.max().item() + 1, device=batch.device, dtype=th.float)
        total_routelength = th.zeros(batch.max().item() + 1, device=batch.device, dtype=th.float)
        
        row, col, _ = adj.coo()
        type0 = node_type == 0  # switch
        type1 = node_type == 1  # initiator
        type2 = node_type == 2  # target
        type3 = node_type == 3  # route
        
        n_init = self.init_positions.size(0)
        n_target = self.target_positions.size(0)
        
        batch_size = batch.max() + 1
        batch_switch = batch[node_type == 0]
        
        # --------- 1. Switch ↔ Switch through route ----------
        adj_switch = adj[type0, type3] @ adj[type3, type0]
        row_s2s, col_s2s, n_s2s = adj_switch.coo()
        
        wirelength, routelength = accumulate_distances(positions_switches[row_s2s], positions_switches[col_s2s], n_s2s, batch_switch[row_s2s], batch_size)
        total_wirelength += wirelength/2   # /2 because we count twice each edge, s1 -> s2 and s2 -> s1
        total_routelength += routelength/2
        
        # --------- 2. Initiator → Route → Switch (no switch before route) ----------
        route_with_switch_before = th.zeros_like(type3)
        route_with_switch_before.index_put_((col,), (type0[row] & type3[col]), accumulate=True)
        valid_route_nodes = type3 & ~route_with_switch_before
        
        adj_init_to_route = adj[type1, valid_route_nodes]
        adj_route_to_switch = adj[valid_route_nodes, type0]
        adj_combined = adj_init_to_route @ adj_route_to_switch
        row_ir, col_ir, n_ir = adj_combined.coo()
        
        wirelength, routelength = accumulate_distances(self.init_positions[row_ir % n_init], positions_switches[col_ir], n_ir, batch_switch[col_ir], batch_size)
        total_wirelength += wirelength
        total_routelength += routelength
    
        # --------- 3. Switch → Route → Target (no switch after route) ----------
        route_with_switch_after = th.zeros_like(type3)
        route_with_switch_after.index_put_((row,), (type3[row] & type0[col]), accumulate=True)
        valid_route_nodes = type3 & ~route_with_switch_after
    
        adj_switch_to_route = adj[type0, valid_route_nodes]
        adj_route_to_target = adj[valid_route_nodes, type2]
        adj_combined = adj_switch_to_route @ adj_route_to_target
        row_rt, col_rt, n_rt = adj_combined.coo()
        
        wirelength, routelength = accumulate_distances(positions_switches[row_rt], self.target_positions[col_rt % n_target], n_rt, batch_switch[row_rt], batch_size)
        total_wirelength += wirelength
        total_routelength += routelength
        
        # Set batch size to 1 and uncomment to compare the wirelength computed to a reference implementation using A*
        """
        wire_two = self.compute_wirelength_reference(adj, node_type, positions_switches, self.init_positions, self.target_positions, batch, self.floorplan_dim, self.blockages_positions, self.blockages_dimensions)
        print(f"total_wirelength : {total_wirelength}")
        print(f"wire_two : {wire_two}")"""
        
        return total_wirelength, total_routelength


    def compute_wirelength_reference(self, adj, node_type, positions_switches, init_positions, target_positions, batch,
                                 floorplan_size, blockages_positions, blockages_dimensions):
        """
        Returns: (total_length, edge_lengths) where edge_lengths is dict {(u,v): length}
        Policy: if an edge cannot be routed (no path), its length is np.inf and total_length will become np.inf.
                Change policy if you prefer raising or skipping unreachable edges.
        """
        G = self.torch_sparse_to_routing(adj, node_type, positions_switches)
        
        pos = {}
        
        for node in G.nodes():
            # Get position from node attributes
            x = G.nodes[node].get('x', 0)
            y = G.nodes[node].get('y', 0)
            
            pos[node] = (x, y)
        
        blockages_positions = blockages_positions.cpu().numpy()
        blockages_dimensions = blockages_dimensions.cpu().numpy()
        return draw_manhattan_paths(None, G, pos, floorplan_size, blockages_positions, blockages_dimensions)
        
def draw_manhattan_paths(ax, graph, pos, floorplan_size, blockages_positions, blockages_dimensions):
    """
    Draw Manhattan paths using a Hanan grid formed by node and blockage corners.
    Vectorized blockage-aware path routing.
    """
    width, height = floorplan_size
    
    # 1. Hanan grid lines from node and blockage corners
    node_coords = np.array(list(pos.values()))
    blockages_positions = np.array(blockages_positions)
    blockages_dimensions = np.array(blockages_dimensions)
    
    x_lines = node_coords[:, 0]
    y_lines = node_coords[:, 1]
    
    if blockages_positions.size > 0:
        x_bl = blockages_positions[:, 0]
        y_bl = blockages_positions[:, 1]
        w_bl = blockages_dimensions[:, 0]
        h_bl = blockages_dimensions[:, 1]
        
        x_lines = np.concatenate([x_lines, x_bl, x_bl + w_bl])
        y_lines = np.concatenate([y_lines, y_bl, y_bl + h_bl])
    
    x_lines = np.unique(x_lines)
    y_lines = np.unique(y_lines)
    
    # 2. Hanan point grid
    xv, yv = np.meshgrid(x_lines, y_lines)
    hanan_points = np.column_stack((xv.ravel(), yv.ravel()))
    
    # 3. Vectorized blockage interior check
    if blockages_positions.size > 0:
        hp = hanan_points[:, None, :]  # (P, 1, 2)
        bl = blockages_positions[None, :, :]  # (1, B, 2)
        tr = bl + blockages_dimensions[None, :, :]  # (1, B, 2)
    
        in_x = (hp[:, :, 0] > bl[:, :, 0]) & (hp[:, :, 0] < tr[:, :, 0])
        in_y = (hp[:, :, 1] > bl[:, :, 1]) & (hp[:, :, 1] < tr[:, :, 1])
        inside_any = np.any(in_x & in_y, axis=1)  # shape: (P,)
    
        allowed = ~inside_any
        hanan_points = hanan_points[allowed]

    # 4. Build graph
    hanan_graph = nx.Graph()
    point_dict = {(x, y): idx for idx, (x, y) in enumerate(hanan_points)}
    for pt in point_dict:
        hanan_graph.add_node(pt)

    # 5. Build horizontal edges
    for x in x_lines:
        y_candidates = hanan_points[hanan_points[:, 0] == x][:, 1]
        y_sorted = np.sort(y_candidates)
        y_pairs = np.column_stack((y_sorted[:-1], y_sorted[1:]))
        for y1, y2 in y_pairs:
            p1, p2 = (x, y1), (x, y2)
            if not _segment_blocked(p1, p2, blockages_positions, blockages_dimensions):
                hanan_graph.add_edge(p1, p2, weight=abs(y2 - y1))

    # 6. Build vertical edges
    for y in y_lines:
        x_candidates = hanan_points[hanan_points[:, 1] == y][:, 0]
        x_sorted = np.sort(x_candidates)
        x_pairs = np.column_stack((x_sorted[:-1], x_sorted[1:]))
        for x1, x2 in x_pairs:
            p1, p2 = (x1, y), (x2, y)
            if not _segment_blocked(p1, p2, blockages_positions, blockages_dimensions):
                hanan_graph.add_edge(p1, p2, weight=abs(x2 - x1))

    # 7. Route each edge using A* and draw
    hanan_array = np.array(list(point_dict.keys()))
    wirelength = 0
    
    for u, v in graph.edges():
        p_start = np.array(pos[u])
        p_end = np.array(pos[v])

        # Snap to nearest Hanan points using vectorized distance
        dists_start = np.abs(hanan_array - p_start).sum(axis=1)
        dists_end = np.abs(hanan_array - p_end).sum(axis=1)

        start_node = tuple(hanan_array[np.argmin(dists_start)])
        end_node = tuple(hanan_array[np.argmin(dists_end)])
        
        try:
            path = nx.astar_path(
                hanan_graph, start_node, end_node,
                heuristic=lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1])
            )
            # path is a list of coordinate tuples [(x1, y1), (x2, y2), ...]
            length = sum(
                abs(x1 - x2) + abs(y1 - y2)
                for (x1, y1), (x2, y2) in zip(path, path[1:])
            )
            
            wirelength += length
        except nx.NetworkXNoPath:
            continue
        
    return wirelength
        


def _segment_blocked(p1, p2, block_pos, block_dims):
    x1, y1 = p1
    x2, y2 = p2

    if block_pos.size == 0:
        return False

    x_min, x_max = min(x1, x2), max(x1, x2)
    y_min, y_max = min(y1, y2), max(y1, y2)

    bx = block_pos[:, 0]
    by = block_pos[:, 1]
    bw = block_dims[:, 0]
    bh = block_dims[:, 1]

    bx_min = bx
    bx_max = bx + bw
    by_min = by
    by_max = by + bh

    if x1 == x2:
        # Vertical segment
        intersects_x = (bx_min < x1) & (x1 < bx_max)
        intersects_y = (by_max > y_min) & (by_min < y_max)
        if np.any(intersects_x & intersects_y):
            return True

        # Check shared vertical borders
        on_border = ((bx_min == x1) | (bx_max == x1)) & intersects_y
        blocks_on_border = np.where(on_border)[0]
        for i in range(len(blocks_on_border)):
            for j in range(i + 1, len(blocks_on_border)):
                # Check if y-ranges overlap
                a, b = blocks_on_border[i], blocks_on_border[j]
                if by_min[a] < by_max[b] and by_min[b] < by_max[a]:
                    return True

    elif y1 == y2:
        # Horizontal segment
        intersects_y = (by_min < y1) & (y1 < by_max)
        intersects_x = (bx_max > x_min) & (bx_min < x_max)
        if np.any(intersects_x & intersects_y):
            return True

        # Check shared horizontal borders
        on_border = ((by_min == y1) | (by_max == y1)) & intersects_x
        blocks_on_border = np.where(on_border)[0]
        for i in range(len(blocks_on_border)):
            for j in range(i + 1, len(blocks_on_border)):
                a, b = blocks_on_border[i], blocks_on_border[j]
                if bx_min[a] < bx_max[b] and bx_min[b] < bx_max[a]:
                    return True
    else:
        return True  # not axis-aligned

    return False