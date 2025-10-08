import torch as th
import networkx as nx
from torch_sparse import SparseTensor

from typing import Tuple
import numpy as np

class Routing:
    def __init__(self, routing):
        # Initialize the attributes for the Routing class
        self.device = "cuda" if th.cuda.is_available() else "cpu"
        
        self.adj, self.node_type, self.switch_positions, self.init_positions, self.target_positions = self.routing_to_torch_sparse(routing["graph"])
        
        self.init_adj, self.init_node_type, self.init_route_id = self.get_init_torch_sparse(self.adj, self.node_type)
        
        self.blockages_positions = th.stack([th.tensor(block["pos"], device=self.device) for block in routing["blockages"]], dim=0)
        self.blockages_dimensions = th.stack([th.tensor(block["dim"], device=self.device) for block in routing["blockages"]], dim=0)
        
        self.floorplan_dim = routing["floorplan_dim"] # (height, width)
        
        self.placement_positions = self.compute_placement_positions()

        # Initialize Manhattan distance calculator
        self.manhattan_calculator = ManhattanDistanceCalculator(self.floorplan_dim, self.blockages_positions, self.blockages_dimensions, self.device)
        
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
        total_wirelength += wirelength
        total_routelength += routelength
        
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
        
        """wire_two = self.compute_wirelength_reference(adj, node_type, positions_switches, self.init_positions, self.target_positions, batch, self.floorplan_dim, self.blockages_positions, self.blockages_dimensions)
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



class ManhattanDistanceCalculator:
    def __init__(self,
                 floorplan_dim: Tuple[float, float], 
                 blockages_positions: th.Tensor,    # shape (N, 2)
                 blockages_dimensions: th.Tensor,   # shape (N, 2)
                 device):
        self.device = device
    
        self.width, self.height = floorplan_dim
        self.blockages_positions = blockages_positions
        self.blockages_dimensions = blockages_dimensions
        
        # Precompute free regions as tensors
        self.region_x, self.region_y, self.region_width, self.region_height = self._compute_free_regions()
        
        # Build corner graph and precompute all optimization data
        self.corner_graph = self._build_corner_graph()
        self.region_distances, self.entry_exit_corners = self._precompute_region_data()

    def _compute_free_regions(self) -> Tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        """Vectorized computation of free regions using a Hanan-grid approach."""
        device = self.device
        pos = self.blockages_positions  # shape: (N, 2)
        dim = self.blockages_dimensions  # shape: (N, 2)
    
        # Compute left-bottom and right-top corners
        bl = pos  # (N, 2)
        br = pos + dim  # (N, 2)
        bc = (bl + br) / 2  # (N, 2)
    
        # Hanan grid lines: x = [0, width] + all unique bl_x, br_x, center_x
        x_lines = th.cat([
            th.tensor([0.0, self.width], device=device),
            bl[:, 0], br[:, 0], bc[:, 0]
        ])
        y_lines = th.cat([
            th.tensor([0.0, self.height], device=device),
            bl[:, 1], br[:, 1], bc[:, 1]
        ])
    
        # Sort and get unique grid lines
        x_lines = th.unique(x_lines).sort().values
        y_lines = th.unique(y_lines).sort().values
    
        # Form all grid cells from consecutive line pairs
        x1 = x_lines[:-1]
        x2 = x_lines[1:]
        y1 = y_lines[:-1]
        y2 = y_lines[1:]
    
        # Create 2D grid of all possible (x1, x2, y1, y2) rectangles
        x1_grid, y1_grid = th.meshgrid(x1, y1, indexing='ij')  # shape: (M, K)
        x2_grid, y2_grid = th.meshgrid(x2, y2, indexing='ij')  # shape: (M, K)
    
        # Flatten the grids
        x1f = x1_grid.flatten()
        y1f = y1_grid.flatten()
        x2f = x2_grid.flatten()
        y2f = y2_grid.flatten()
    
        # Compute candidate region bounds: (R, 4)
        regions = th.stack([x1f, y1f, x2f, y2f], dim=1)  # shape: (R, 4)
    
        region_x1, region_y1, region_x2, region_y2 = regions[:, 0], regions[:, 1], regions[:, 2], regions[:, 3]
        block_x1, block_y1 = bl[:, 0], bl[:, 1]
        block_x2, block_y2 = br[:, 0], br[:, 1]
    
        # (R, B) overlap check
        overlap_x = (region_x2[:, None] > block_x1[None, :]) & (region_x1[:, None] < block_x2[None, :])
        overlap_y = (region_y2[:, None] > block_y1[None, :]) & (region_y1[:, None] < block_y2[None, :])
        overlaps = overlap_x & overlap_y  # shape: (R, B)
    
        # Filter out overlapping regions
        non_overlapping = ~overlaps.any(dim=1)
        free_regions = regions[non_overlapping]
    
        # Return components
        return (
            free_regions[:, 0],  # x
            free_regions[:, 1],  # y
            free_regions[:, 2] - free_regions[:, 0],  # width
            free_regions[:, 3] - free_regions[:, 1],  # height
        )

    
    def _build_corner_graph(self) -> nx.Graph:
        """Build graph connecting corners of adjacent non-blocked regions with Manhattan distances."""
        G = nx.Graph()
    
        xs, ys, ws, hs = self.region_x, self.region_y, self.region_width, self.region_height
        n_regions = xs.shape[0]
    
        # Quantize positions to avoid rounding mismatches
        def quantize(v, eps=1e-6):
            return round(float(v) / eps) * eps
    
        # Index regions by their (x, y) positions for fast neighbor lookup
        region_lookup = {
            (quantize(xs[i]), quantize(ys[i])): i
            for i in range(n_regions)
        }
    
        def get_corners(i: int):
            x, y, w, h = float(xs[i]), float(ys[i]), float(ws[i]), float(hs[i])
            return [
                (x, y),           # bottom-left
                (x + w, y),       # bottom-right
                (x, y + h),       # top-left
                (x + w, y + h),   # top-right
            ]
    
        # Add nodes and internal edges
        for r_idx in range(n_regions):
            corners = get_corners(r_idx)
            for c_idx, corner in enumerate(corners):
                G.add_node((r_idx, c_idx), pos=corner, region=r_idx)
    
            # Fully connect corners inside the region
            for i in range(4):
                for j in range(i + 1, 4):
                    x1, y1 = corners[i]
                    x2, y2 = corners[j]
                    dist = abs(x1 - x2) + abs(y1 - y2)
                    G.add_edge((r_idx, i), (r_idx, j), weight=dist)
    
        # Add edges between adjacent regions (right and top neighbors only)
        for r_idx in range(n_regions):
            x, y, w, h = float(xs[r_idx]), float(ys[r_idx]), float(ws[r_idx]), float(hs[r_idx])
            corners = get_corners(r_idx)
    
            # Right neighbor
            neighbor = region_lookup.get((quantize(x + w), quantize(y)))
            if neighbor is not None:
                neighbor_corners = get_corners(neighbor)
                # Match corners along the shared edge
                for i, (cx1, cy1) in enumerate(corners):
                    for j, (cx2, cy2) in enumerate(neighbor_corners):
                        if abs(cx1 - cx2) < 1e-6 and abs(cy1 - cy2) < 1e-6:
                            dist = abs(cx1 - cx2) + abs(cy1 - cy2)
                            G.add_edge((r_idx, i), (neighbor, j), weight=dist)
    
            # Bottom neighbor
            neighbor = region_lookup.get((quantize(x), quantize(y + h)))
            if neighbor is not None:
                neighbor_corners = get_corners(neighbor)
                for i, (cx1, cy1) in enumerate(corners):
                    for j, (cx2, cy2) in enumerate(neighbor_corners):
                        if abs(cx1 - cx2) < 1e-6 and abs(cy1 - cy2) < 1e-6:
                            dist = abs(cx1 - cx2) + abs(cy1 - cy2)
                            G.add_edge((r_idx, i), (neighbor, j), weight=dist)
    
        return G

    
    def _precompute_region_data(self) -> Tuple[th.Tensor, th.Tensor]:
        """Precompute region pairwise distances and entry/exit corner indices and alignment flags."""
        G = self.corner_graph
        n_regions = self.region_x.shape[0]
    
        # Compute all pairs shortest paths distances between corners
        # Use Floyd-Warshall or Johnson's algorithm for sparse graph
        dist_matrix = dict(nx.all_pairs_dijkstra_path_length(G, weight='weight'))
        
        # Initialize region_distances with inf, diagonal 0
        region_distances = th.full((n_regions, n_regions), float('inf'), dtype=th.float32, device=self.device)
        region_distances.fill_diagonal_(0)
        
        # Initialize entry_exit_corners tensor with -1
        entry_exit_corners = th.full((n_regions, n_regions, 3), -1, dtype=th.int32, device=self.device)
        
        # Prepare arrays for region bounding boxes for vectorized overlap check
        x = self.region_x.cpu().numpy()
        y = self.region_y.cpu().numpy()
        w = self.region_width.cpu().numpy()
        h = self.region_height.cpu().numpy()
        
        lefts = x
        rights = x + w
        bottoms = y
        tops = y + h
        
        # Precompute blockages as numpy arrays for vectorized check
        bl_x = np.array([float(pos[0]) for pos in self.blockages_positions])
        bl_y = np.array([float(pos[1]) for pos in self.blockages_positions])
        bl_w = np.array([float(dim[0]) for dim in self.blockages_dimensions])
        bl_h = np.array([float(dim[1]) for dim in self.blockages_dimensions])
        bl_rights = bl_x + bl_w
        bl_tops = bl_y + bl_h
        
        # Helper vectorized is_clear_path
        def is_clear_path_vectorized(i_arr, j_arr):
            # Get region bounding boxes for pairs
            l1, l2 = lefts[i_arr], lefts[j_arr]
            r1, r2 = rights[i_arr], rights[j_arr]
            b1, b2 = bottoms[i_arr], bottoms[j_arr]
            t1, t2 = tops[i_arr], tops[j_arr]
    
            # Determine vertical or horizontal adjacency
            tol = 1e-6
            vertical_adj = (np.abs(l1 - l2) < tol) & (np.abs(r1 - r2) < tol) & ((t1 <= b2) | (t2 <= b1))
            horizontal_adj = (np.abs(b1 - b2) < tol) & (np.abs(t1 - t2) < tol) & ((r1 <= l2) | (r2 <= l1))
    
            clear = np.zeros_like(vertical_adj, dtype=bool)
    
            # Vertical adjacency case
            if vertical_adj.any():
                idx = np.where(vertical_adj)[0]
                for k in idx:
                    x_range = (l1[k], r1[k])
                    y_range = (min(t1[k], t2[k]), max(b1[k], b2[k]))
                    # Check overlap with all blockages
                    overlap = np.any(~((bl_rights <= x_range[0]) | (bl_x >= x_range[1]) | (bl_tops <= y_range[0]) | (bl_y >= y_range[1])))
                    clear[k] = not overlap
    
            # Horizontal adjacency case
            if horizontal_adj.any():
                idx = np.where(horizontal_adj)[0]
                for k in idx:
                    y_range = (b1[k], t1[k])
                    x_range = (min(r1[k], r2[k]), max(l1[k], l2[k]))
                    overlap = np.any(~((bl_rights <= x_range[0]) | (bl_x >= x_range[1]) | (bl_tops <= y_range[0]) | (bl_y >= y_range[1])))
                    clear[k] = not overlap
    
            return clear
    
        # For each region pair, find minimal corner-corner distance and corresponding corners
        # Instead of nested loops, build pairwise arrays and vectorize
        pairs_i, pairs_j = [], []
        for i in range(n_regions):
            for j in range(i+1, n_regions):
                pairs_i.append(i)
                pairs_j.append(j)
        pairs_i = np.array(pairs_i)
        pairs_j = np.array(pairs_j)
    
        # Vectorized minimal distance and corner pairs:
        best_dists = np.full(len(pairs_i), np.inf)
        best_src_corners = np.full(len(pairs_i), -1)
        best_dst_corners = np.full(len(pairs_i), -1)
    
        for src_corner_idx in range(4):
            for dst_corner_idx in range(4):
                # Map region corner to global corner node id
                src_nodes = [ (pairs_i[k], src_corner_idx) for k in range(len(pairs_i)) ]
                dst_nodes = [ (pairs_j[k], dst_corner_idx) for k in range(len(pairs_j)) ]
    
                # Retrieve distances from dist_matrix dict:
                # dist_matrix[src_node] = {dst_node: dist, ...}
                # The nodes are tuples like (region, corner)
                dists = []
                for k in range(len(pairs_i)):
                    src = src_nodes[k]
                    dst = dst_nodes[k]
                    d = dist_matrix.get(src, {}).get(dst, np.inf)
                    dists.append(d)
                dists = np.array(dists)
    
                improved = dists < best_dists
                best_dists[improved] = dists[improved]
                best_src_corners[improved] = src_corner_idx
                best_dst_corners[improved] = dst_corner_idx
    
        # Determine clear paths vectorized
        clear_paths = is_clear_path_vectorized(pairs_i, pairs_j)
        
        # Write results symmetrically
        for idx, (i, j) in enumerate(zip(pairs_i, pairs_j)):
            d = best_dists[idx]
            if d == np.inf:
                continue
            region_distances[i, j] = d
            region_distances[j, i] = d
    
            aligned_flag = 5 if clear_paths[idx] else -1
            entry_exit_corners[i, j] = th.tensor([best_src_corners[idx], best_dst_corners[idx], aligned_flag], device=self.device)
            entry_exit_corners[j, i] = th.tensor([best_dst_corners[idx], best_src_corners[idx], aligned_flag], device=self.device)
            
        return region_distances, entry_exit_corners


    
    def calculate_distances(self, p1s: th.Tensor, p2s: th.Tensor) -> th.Tensor:
        """
        Fully vectorized optimized distance calculation between point pairs.
    
        Args:
            p1s: (N, 2) tensor of source points
            p2s: (N, 2) tensor of destination points
    
        Returns:
            distances: (N,) tensor of Manhattan distances (inf if unreachable)
        """
        N = p1s.shape[0]
        x1s, y1s = p1s[:, 0], p1s[:, 1]
        x2s, y2s = p2s[:, 0], p2s[:, 1]
        
        # -------- Region detection via vectorized inequalities --------
        def find_region(xs, ys):
            x_in = (xs[:, None] >= self.region_x[None, :]) & (xs[:, None] <= (self.region_x + self.region_width)[None, :])
            y_in = (ys[:, None] >= self.region_y[None, :]) & (ys[:, None] <= (self.region_y + self.region_height)[None, :])
            inside = x_in & y_in
            found_region = th.where(
                inside.any(dim=1),
                inside.float().argmax(dim=1),
                th.full((xs.shape[0],), -1, dtype=th.long, device=self.device)
            )
            valid = inside.any(dim=1)
            return found_region, valid
    
        region1, valid1 = find_region(x1s, y1s)
        region2, valid2 = find_region(x2s, y2s)
        valid = valid1 & valid2
        
        distances = th.full((N,), float('inf'), dtype=th.float32, device=self.device)
    
        # -------- Case 1: same region (direct Manhattan) --------
        same_region = (region1 == region2) & valid
        distances[same_region] = th.abs(x1s[same_region] - x2s[same_region]) + th.abs(y1s[same_region] - y2s[same_region])
    
        # -------- Case 2: different regions --------
        diff_mask = (region1 != region2) & valid
    
        r1 = region1[diff_mask]
        r2 = region2[diff_mask]
    
        x1, y1 = x1s[diff_mask], y1s[diff_mask]
        x2, y2 = x2s[diff_mask], y2s[diff_mask]
    
        dists_between_regions = self.region_distances[r1, r2]  # (M,)
    
        # Check if path exists
        path_exists = dists_between_regions != float('inf')
        
        if path_exists.any():
            r1 = r1[path_exists]
            r2 = r2[path_exists]
            x1 = x1[path_exists]
            y1 = y1[path_exists]
            x2 = x2[path_exists]
            y2 = y2[path_exists]
            dists_between_regions = dists_between_regions[path_exists]
    
            # Get entry/exit corner ids and flags
            entry_corners = self.entry_exit_corners[r1, r2, 0]  # (M,)
            exit_corners  = self.entry_exit_corners[r1, r2, 1]  # (M,)
            flags         = self.entry_exit_corners[r1, r2, 2]  # (M,)
    
            # -------- Case 2a: aligned regions (flag == 5) --------
            direct_mask = flags == 5
            direct_indices = diff_mask.nonzero(as_tuple=True)[0][path_exists][direct_mask]
            distances[direct_indices] = th.abs(x1[direct_mask] - x2[direct_mask]) + th.abs(y1[direct_mask] - y2[direct_mask])
            
            # -------- Case 2b: non-aligned regions (route through corners) --------
            corner_mask = flags != 5
            if corner_mask.any():
                # Get positions of corners for r1 and r2 using their corner IDs
                def get_corner_pos(region_ids, corner_ids):
                    x = self.region_x[region_ids]
                    y = self.region_y[region_ids]
                    w = self.region_width[region_ids]
                    h = self.region_height[region_ids]
                
                    corner_x = th.where((corner_ids == 0) | (corner_ids == 2), x, x + w)
                    corner_y = th.where((corner_ids == 0) | (corner_ids == 1), y, y + h)
                    return th.stack([corner_x, corner_y], dim=-1)
    
                src_corner_pos = get_corner_pos(r1[corner_mask], entry_corners[corner_mask])
                dst_corner_pos = get_corner_pos(r2[corner_mask], exit_corners[corner_mask])
    
                d1 = th.abs(x1[corner_mask] - src_corner_pos[:, 0]) + th.abs(y1[corner_mask] - src_corner_pos[:, 1])
                d2 = th.abs(x2[corner_mask] - dst_corner_pos[:, 0]) + th.abs(y2[corner_mask] - dst_corner_pos[:, 1])
                d_mid = dists_between_regions[corner_mask]
    
                final_dist = d1 + d_mid + d2
                dst_indices = diff_mask.nonzero(as_tuple=True)[0][path_exists][corner_mask]
                distances[dst_indices] = final_dist
    
        return distances