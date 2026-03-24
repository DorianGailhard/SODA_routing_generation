import torch as th
import networkx as nx
from torch_sparse import SparseTensor

import numpy as np

from .wirelength import ManhattanDistanceCalculator, ManhattanDistanceCalculator_FinitePositions

class Routing:
    def __init__(self, routing, positions_predicted_by_model):
        # Initialize the attributes for the Routing class
        self.device = "cuda" if th.cuda.is_available() else "cpu"
        
        self.floorplan_dim = routing["floorplan_dim"] # (height, width)
        normalizing_factor = min(list(self.floorplan_dim)) # Used to normalize all the pos
        self.floorplan_dim = (self.floorplan_dim[0] / normalizing_factor , self.floorplan_dim[1] / normalizing_factor)
        
        self.adj, self.node_type, self.switch_positions, self.init_positions, self.target_positions, self.init_target_pairs = self.routing_to_torch_sparse(routing["graph"])
        self.n_routes = len(self.init_target_pairs)
        
        self.switch_positions = self.switch_positions / normalizing_factor
        self.init_positions = self.init_positions / normalizing_factor
        self.target_positions = self.target_positions / normalizing_factor
        
        self.init_adj, self.init_node_type, self.init_route_id = self.get_init_torch_sparse(self.node_type, self.init_target_pairs)
        
        self.blockages_positions = th.stack([th.tensor(block["pos"], device=self.device) for block in routing["blockages"]], dim=0) / normalizing_factor
        self.blockages_dimensions = th.stack([th.tensor(block["dim"], device=self.device) for block in routing["blockages"]], dim=0) / normalizing_factor
        
        # Initialize Manhattan distance calculator
        if not positions_predicted_by_model:
            self.placement_positions = None
            self.manhattan_calculator = ManhattanDistanceCalculator(self.floorplan_dim, self.blockages_positions, self.blockages_dimensions, self.device)
        else:
            self.placement_positions, self.valid_mask = self.compute_placement_positions()
            self.manhattan_calculator = ManhattanDistanceCalculator_FinitePositions(self.floorplan_dim, self.blockages_positions, self.blockages_dimensions, self.placement_positions, self.device)
        
    def routing_to_torch_sparse(self, route_graph):
        node_mapping = {}
        node_type_list = []
        positions_list = []
        edge_list = []
        init_target_pairs = set()
        
        node_type_str_to_int = {"s": 0, "i": 1, "t": 2}
        
        # Sort nodes by custom priority: type 1 first, then 2, then 0 (useful for get_init and sparse_to_routing)
        sorted_nodes = sorted(
            route_graph.nodes,
            key=lambda n: {1: 0, 2: 1, 0: 2}[node_type_str_to_int[route_graph.nodes[n]["T"]]]
        )
        
        # Assign unique indices based on the sorted order
        for idx, node in enumerate(sorted_nodes):
            node_mapping[node] = idx
            node_type_list.append(node_type_str_to_int[route_graph.nodes[node]["T"]])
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
                
                # Keep track of all (init, target) pairs that need to communicate
                init_target_pairs.add((node_mapping[route[0]], node_mapping[route[1]]))
                
        # Convert edge list to tensors
        edge_index = th.tensor(edge_list, dtype=th.long, device=self.device).t()
        num_nodes = len(node_mapping)
        
        # Create adjacency matrix as sparse tensor
        adjacency_matrix = SparseTensor.from_edge_index(edge_index, sparse_sizes=(num_nodes, num_nodes)).coalesce(reduce="mean")
        
        # Convert to numpy ndarrays
        node_type_np = np.asarray(node_type_list, dtype=np.int64)
        positions_np = np.asarray(positions_list, dtype=np.float32)
        
        # Sort so we have node_type = [0, 0, ... 1, 1, ... 2 .. 3]
        sorted_order = np.argsort(node_type_np, kind="stable")
        node_type_np = node_type_np[sorted_order]
        positions_np = positions_np[sorted_order[node_type_np != 3]]
        adjacency_matrix = adjacency_matrix[sorted_order, :][:, sorted_order]
        
        # Convert to torch tensors
        node_type = th.tensor(node_type_np, dtype=th.long, device=self.device)
        positions = th.tensor(positions_np, dtype=th.float32, device=self.device)
        
        # Remove node_type == 3
        node_type_no_3 = node_type[node_type != 3]
        
        return adjacency_matrix, node_type, positions[node_type_no_3 == 0], positions[node_type_no_3 == 1], positions[node_type_no_3 == 2], list(init_target_pairs)
    
    
    def torch_sparse_to_routing(self, adj_matrix, node_type, positions_switches, route_id):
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
            
            neighbor_in = row[col == route_node][0].item()
            neighbor_out = col[row == route_node][0].item()
            
            # Update processed routes
            edge = (neighbor_in, neighbor_out) # edge in the graph with collapsed route nodes
            
            route_idx = route_id[route_node]
            init, target = self.init_target_pairs[route_idx] # (init, target) couple represented by the route node
            route = (node_attrs[init]["label"], node_attrs[target]["label"])
            
            processed_routes.setdefault(edge, []).append(route)
            
        # Add edges
        for (u, v), routes in processed_routes.items():
            routing.add_edge(u, v, routes=routes)
            
        return routing
    
    
    def get_init_torch_sparse(self, node_type, init_target_pairs):
        # Now build the sparse adjacency matrix
        row_list = []
        col_list = []
        
        node_type = th.tensor([1]*(node_type == 1).sum() + [2]*(node_type == 2).sum() + [0] + [3]*(2 * len(init_target_pairs)), device=self.device)
        route_id = -th.ones_like(node_type)
        n_nodes = len(node_type)
        n_init_target = (node_type == 1).sum() + (node_type == 2).sum()
        
        for i, (init, target) in enumerate(init_target_pairs):
            # route id
            route_id[n_nodes-1 - 2*i] = i
            route_id[n_nodes-1 - 2*i - 1] = i
            
            # init -> left route node
            row_list.append(init)
            col_list.append(n_nodes-1 - 2*i) # n_nodes-1 because indices start at 0
            
            # left route node -> switch
            row_list.append(n_nodes-1 - 2*i)
            col_list.append(n_init_target)
            
            # switch -> right route node
            row_list.append(n_init_target)
            col_list.append(n_nodes-1 - 2*i - 1)
            
            # right route node -> target
            row_list.append(n_nodes-1 - 2*i - 1)
            col_list.append(target)
            
        
        adj = SparseTensor(
            row=th.tensor(row_list, device=self.device),
            col=th.tensor(col_list, device=self.device),
            value=th.ones(len(row_list), device=self.device),
            sparse_sizes=(node_type.size(0), node_type.size(0))
        )
        
        return adj, node_type, route_id
    
    def compute_placement_positions(self):
        blockage_mins = self.blockages_positions
        blockage_maxs = blockage_mins + self.blockages_dimensions
    
        # --- 1. Hanan grid ---
        x_coords = th.cat([
            blockage_mins[:, 0], blockage_maxs[:, 0],
            self.init_positions[:, 0], self.target_positions[:, 0]
        ]).unique().sort().values
    
        y_coords = th.cat([
            blockage_mins[:, 1], blockage_maxs[:, 1],
            self.init_positions[:, 1], self.target_positions[:, 1]
        ]).unique().sort().values
    
        xx, yy = th.meshgrid(x_coords, y_coords, indexing='xy')
        grid_positions = th.stack([xx, yy], dim=-1)
        positions = grid_positions.reshape(-1, 2)   # (P, 2)
    
        px = positions[:, 0].unsqueeze(1)   # (P, 1)
        py = positions[:, 1].unsqueeze(1)   # (P, 1)
        xmin = blockage_mins[:, 0].unsqueeze(0)   # (1, B)
        ymin = blockage_mins[:, 1].unsqueeze(0)
        xmax = blockage_maxs[:, 0].unsqueeze(0)
        ymax = blockage_maxs[:, 1].unsqueeze(0)
    
        tol = 1e-6
        B = blockage_mins.shape[0]
        not_same = ~th.eye(B, dtype=th.bool, device=positions.device)
    
        # --- 2. Strictly inside a blockage ---
        inside_any = (
            (px > xmin) & (px < xmax) &
            (py > ymin) & (py < ymax)
        ).any(dim=1)
    
        # --- 3. Seam between two blockages ---
        # on_vert[p, b]: p is on left/right edge of b, strictly within its y-span
        on_vert  = (((px - xmin).abs() <= tol) | ((px - xmax).abs() <= tol)) & \
                   (py > ymin) & (py < ymax)
    
        # on_horiz[p, b]: p is on top/bottom edge of b, strictly within its x-span
        on_horiz = (((py - ymin).abs() <= tol) | ((py - ymax).abs() <= tol)) & \
                   (px > xmin) & (px < xmax)
    
        vert_seam  = (on_vert.unsqueeze(2)  & on_vert.unsqueeze(1)  & not_same).any(dim=2).any(dim=1)
        horiz_seam = (on_horiz.unsqueeze(2) & on_horiz.unsqueeze(1) & not_same).any(dim=2).any(dim=1)
    
        # --- 4. Valid mask ---
        valid_flat = ~inside_any & ~vert_seam & ~horiz_seam
        valid_mask = valid_flat.reshape(xx.shape[0], xx.shape[1])
    
        return grid_positions, valid_mask
    
    def get_wirelength_and_routelength(self, adj, node_type, positions_switches, batch, route_id):
        # Computes two costs from the routing graph:
        #   - total_wirelength: Manhattan distance sum per batch sample (shape: [batch_size])
        #   - per_route_cost:   Manhattan distance sum per route (shape: [batch_size, n_routes])
        #
        # Three edge patterns are considered: switch→route→switch, init→route→switch, switch→route→target
        # init→route→target are ignored for readability reasons, as they unnecessarily lengthen the function,
        # while not being useful to the model as they are constant
        batch_size = batch.max().item() + 1
        n_routes   = route_id[route_id >= 0].max().item() + 1
        device     = batch.device
    
        total_wirelength = th.zeros(batch_size,           device=device, dtype=th.float)
        per_route_cost   = th.zeros(batch_size, n_routes, device=device, dtype=th.float)
    
        # ── Node-type masks ──────────────────────────────────────────────────────
        type0, type1, type2, type3 = (node_type == i for i in range(4))
        n_init, n_target = self.init_positions.size(0), self.target_positions.size(0)
    
        batch_switch       = batch[type0]
        batch_route        = batch[type3]
        route_ids_of_nodes = route_id[type3]
    
        # ── Sparse sub-adjacency blocks ──────────────────────────────────────────
        adj_s2r, adj_r2s = adj[type0, type3], adj[type3, type0]
        adj_i2r, adj_r2t = adj[type1, type3], adj[type3, type2]
    
        row_s2r, col_s2r, _ = adj_s2r.coo()   # switch → route
        row_r2s, col_r2s, _ = adj_r2s.coo()   # route  → switch
        row_i2r, col_i2r, _ = adj_i2r.coo()   # init   → route
        row_r2t, col_r2t, _ = adj_r2t.coo()   # route  → target
    
        # ── Per-route-node lookups: what is connected on each side? ──────────────
        n_route_nodes = route_ids_of_nodes.size(0)
    
        route_to_switch = th.full((n_route_nodes,), -1, dtype=th.long, device=device)
        route_to_target = th.full((n_route_nodes,), -1, dtype=th.long, device=device)
        route_to_switch[row_r2s] = col_r2s
        route_to_target[row_r2t] = col_r2t
    
        has_switch_out = route_to_switch >= 0
        has_target_out = route_to_target >= 0
        has_switch_in  = th.zeros(n_route_nodes, dtype=th.bool, device=device)
        has_init_in    = th.zeros(n_route_nodes, dtype=th.bool, device=device)
        has_switch_in[col_s2r] = True
        has_init_in[col_i2r]   = True
    
        # ── Case 1: Switch → Route → Switch ─────────────────────────────────────
        row_s2s, col_s2s, _ = (adj_s2r @ adj_r2s).coo()
        if row_s2s.numel() > 0:
            dists = self.manhattan_calculator.calculate_distances(positions_switches[row_s2s], positions_switches[col_s2s])
            total_wirelength.index_add_(0, batch_switch[row_s2s], dists)
    
        mask = has_switch_out[col_s2r] & has_switch_in[col_s2r]
        if mask.any():
            dists    = self.manhattan_calculator.calculate_distances(positions_switches[row_s2r[mask]],
                                                                     positions_switches[route_to_switch[col_s2r[mask]]])
            flat_idx = batch_route[col_s2r[mask]] * n_routes + route_ids_of_nodes[col_s2r[mask]]
            per_route_cost.view(-1).scatter_add_(0, flat_idx, dists)
    
        # ── Case 2: Init → Route → Switch ────────────────────────────────────────
        row_ir, col_ir, _ = (adj_i2r @ adj_r2s).coo()
        if row_ir.numel() > 0:
            dists = self.manhattan_calculator.calculate_distances(self.init_positions[row_ir % n_init], positions_switches[col_ir])
            total_wirelength.index_add_(0, batch_switch[col_ir], dists)
    
        mask = has_switch_out[col_i2r] & has_init_in[col_i2r]
        if mask.any():
            dists    = self.manhattan_calculator.calculate_distances(self.init_positions[row_i2r[mask] % n_init],
                                                                     positions_switches[route_to_switch[col_i2r[mask]]])
            flat_idx = batch_route[col_i2r[mask]] * n_routes + route_ids_of_nodes[col_i2r[mask]]
            per_route_cost.view(-1).scatter_add_(0, flat_idx, dists)
    
        # ── Case 3: Switch → Route → Target ──────────────────────────────────────
        row_rt, col_rt, _ = (adj_s2r @ adj_r2t).coo()
        if row_rt.numel() > 0:
            dists = self.manhattan_calculator.calculate_distances(positions_switches[row_rt], self.target_positions[col_rt % n_target])
            total_wirelength.index_add_(0, batch_switch[row_rt], dists)
    
        mask = has_target_out[col_s2r] & has_switch_in[col_s2r]
        if mask.any():
            dists    = self.manhattan_calculator.calculate_distances(positions_switches[row_s2r[mask]],
                                                                     self.target_positions[route_to_target[col_s2r[mask]] % n_target])
            flat_idx = batch_route[col_s2r[mask]] * n_routes + route_ids_of_nodes[col_s2r[mask]]
            per_route_cost.view(-1).scatter_add_(0, flat_idx, dists)
    
        """# Uncomment to compare against A* reference
        wire_two       = []
        route_cost_two = []
        
        for i in range(batch_size):
            adj_i          = adj[batch == i, :][:, batch == i]
            node_type_i    = node_type[batch == i]
            positions_sw_i = positions_switches[batch[node_type == 0] == i]
            route_id_i     = route_id[batch == i]
        
            wirel, per_route = self.compute_wirelength_reference(
                adj_i, node_type_i, positions_sw_i, batch,
                self.floorplan_dim, self.blockages_positions, self.blockages_dimensions,
                n_routes, route_id_i
            )
            wire_two.append(wirel)
            route_cost_two.append(per_route)
        
        route_cost_two = th.stack(route_cost_two)  # (batch_size, n_routes)
        
        print(f"total_wirelength : {total_wirelength[:10]}")
        print(f"wire_two         : {wire_two[:10]}")
        print(f"per_route_cost   : {per_route_cost[:10]}")
        print(f"route_cost_two   : {route_cost_two[:10]}")"""
    
        return total_wirelength, per_route_cost

    def compute_wirelength_reference(self, adj, node_type, positions_switches, batch,
                                 floorplan_size, blockages_positions, blockages_dimensions, n_routes, route_id):
        G   = self.torch_sparse_to_routing_wirelength(adj, node_type, positions_switches, route_id, n_routes)
        pos = {node: (G.nodes[node].get('x', 0), G.nodes[node].get('y', 0)) for node in G.nodes()}
    
        return draw_manhattan_paths_reference(G, pos, floorplan_size,
                                              blockages_positions.cpu().numpy(),
                                              blockages_dimensions.cpu().numpy(),
                                              n_routes)
    
    def torch_sparse_to_routing_wirelength(self, adj_matrix, node_type, positions_switches, route_id, n_routes):
        routing = nx.DiGraph()
    
        positions = th.zeros((node_type.size(0), 2), device=self.device)
        positions[node_type == 0] = positions_switches
        positions[node_type == 1] = self.init_positions
        positions[node_type == 2] = self.target_positions
    
        type_for_label = {0: "switch", 1: "init", 2: "target"}
        node_indices = th.where(node_type != 3)[0]
        node_attrs = {
            i.item(): {
                'T':     node_type[i].item(),
                'x':     positions[i][0].item(),
                'y':     positions[i][1].item(),
                'label': type_for_label[node_type[i].item()] + str((node_type[:i] == node_type[i]).sum().item())
            } for i in node_indices
        }
        routing.add_nodes_from(node_attrs.items())
    
        row, col, _ = adj_matrix.coo()
    
        for route_node in th.where(node_type == 3)[0]:
            r            = route_node.item()
            neighbor_in  = row[col == r][0].item()
            neighbor_out = col[row == r][0].item()
            rid          = route_id[r].item() % n_routes
            if routing.has_edge(neighbor_in, neighbor_out):
                routing.edges[neighbor_in, neighbor_out]['route_ids'].append(rid)
            else:
                routing.add_edge(neighbor_in, neighbor_out, route_ids=[rid])
    
        return routing
        
def draw_manhattan_paths_reference(graph, pos, floorplan_size, blockages_positions, blockages_dimensions, n_routes):
    """
    Reference wirelength computation using A* on a Hanan grid.
    Returns total wirelength (float) and per_route_cost (tensor of shape (n_routes,)).
    """
    width, height = floorplan_size

    # ── Hanan grid lines from node and blockage corners ──────────────────────
    node_coords          = np.array(list(pos.values()))
    blockages_positions  = np.array(blockages_positions)
    blockages_dimensions = np.array(blockages_dimensions)

    x_lines = node_coords[:, 0]
    y_lines = node_coords[:, 1]

    if blockages_positions.size > 0:
        x_bl, y_bl = blockages_positions[:, 0], blockages_positions[:, 1]
        w_bl, h_bl = blockages_dimensions[:, 0], blockages_dimensions[:, 1]
        x_lines = np.concatenate([x_lines, x_bl, x_bl + w_bl])
        y_lines = np.concatenate([y_lines, y_bl, y_bl + h_bl])

    x_lines = np.unique(x_lines)
    y_lines = np.unique(y_lines)

    # ── Hanan point grid, excluding blockage interiors ───────────────────────
    xv, yv       = np.meshgrid(x_lines, y_lines)
    hanan_points = np.column_stack((xv.ravel(), yv.ravel()))

    if blockages_positions.size > 0:
        hp   = hanan_points[:, None, :]
        bl   = blockages_positions[None, :, :]
        tr   = bl + blockages_dimensions[None, :, :]
        in_x = (hp[:, :, 0] > bl[:, :, 0]) & (hp[:, :, 0] < tr[:, :, 0])
        in_y = (hp[:, :, 1] > bl[:, :, 1]) & (hp[:, :, 1] < tr[:, :, 1])
        hanan_points = hanan_points[~np.any(in_x & in_y, axis=1)]

    # ── Build Hanan graph ────────────────────────────────────────────────────
    hanan_graph = nx.Graph()
    point_dict  = {(x, y): idx for idx, (x, y) in enumerate(hanan_points)}
    hanan_graph.add_nodes_from(point_dict)

    for x in x_lines:
        y_sorted = np.sort(hanan_points[hanan_points[:, 0] == x][:, 1])
        for y1, y2 in zip(y_sorted, y_sorted[1:]):
            if not _segment_blocked((x, y1), (x, y2), blockages_positions, blockages_dimensions):
                hanan_graph.add_edge((x, y1), (x, y2), weight=abs(y2 - y1))

    for y in y_lines:
        x_sorted = np.sort(hanan_points[hanan_points[:, 1] == y][:, 0])
        for x1, x2 in zip(x_sorted, x_sorted[1:]):
            if not _segment_blocked((x1, y), (x2, y), blockages_positions, blockages_dimensions):
                hanan_graph.add_edge((x1, y), (x2, y), weight=abs(x2 - x1))

    # ── Route each edge via A* ───────────────────────────────────────────────
    hanan_array    = np.array(list(point_dict.keys()))
    wirelength     = 0.0
    per_route_cost = th.zeros(n_routes, dtype=th.float)

    for u, v in graph.edges():
        p_start    = np.array(pos[u])
        p_end      = np.array(pos[v])
        start_node = tuple(hanan_array[np.argmin(np.abs(hanan_array - p_start).sum(axis=1))])
        end_node   = tuple(hanan_array[np.argmin(np.abs(hanan_array - p_end  ).sum(axis=1))])

        try:
            path   = nx.astar_path(hanan_graph, start_node, end_node,
                                   heuristic=lambda a, b: abs(a[0]-b[0]) + abs(a[1]-b[1]))
            length = sum(abs(x1-x2) + abs(y1-y2) for (x1,y1),(x2,y2) in zip(path, path[1:]))
        except nx.NetworkXNoPath:
            continue

        wirelength += length
        for rid in graph.edges[u, v]['route_ids']:
            per_route_cost[rid] += length

    return wirelength, per_route_cost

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