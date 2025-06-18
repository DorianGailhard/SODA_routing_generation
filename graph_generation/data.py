import torch as th
import networkx as nx
from torch_sparse import SparseTensor

from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import numpy as np

class Routing:
    def __init__(self, routing):
        # Initialize the attributes for the Routing class
        self.device = "cuda" if th.cuda.is_available() else "cpu"
        
        self.adj, self.node_type, self.switch_positions, self.init_positions, self.target_positions = self.routing_to_torch_sparse(routing["graph"])
        
        self.init_adj, self.init_adj_no_route_node, self.init_node_type = self.get_init_torch_sparse(self.adj, self.node_type)
        
        self.blockages_positions = th.stack([th.tensor(block["pos"], device=self.device) for block in routing["blockages"]], dim=0)
        self.blockages_dimensions = th.stack([th.tensor(block["dim"], device=self.device) for block in routing["blockages"]], dim=0)
        
        self.floorplan_dim = routing["floorplan_dim"] # (height, width)

        # Initialize Manhattan distance calculator
        self.manhattan_calculator = ManhattanDistanceCalculator(self.floorplan_dim, self.blockages_positions, self.blockages_dimensions)
        
    def routing_to_torch_sparse(self, route_graph):
        node_mapping = {}
        node_type_list = []
        positions_switch_list = []
        positions_init_list = []
        positions_target_list = []
        edge_list = []
        
        node_type_str_to_int = {"s": 0, "i" : 1, "t": 2}
        
        # Assign unique indices to nodes
        for idx, node in enumerate(route_graph.nodes):
            node_mapping[node] = idx
            node_type_list.append(node_type_str_to_int[route_graph.nodes[node]["T"]])  # Assign type
            
            if route_graph.nodes[node]["T"] == "s":
                positions_switch_list.append([route_graph.nodes[node]["x"], route_graph.nodes[node]["y"]])
            elif route_graph.nodes[node]["T"] == "i":
                positions_init_list.append([route_graph.nodes[node]["x"], route_graph.nodes[node]["y"]])
            elif route_graph.nodes[node]["T"] == "t":
                positions_target_list.append([route_graph.nodes[node]["x"], route_graph.nodes[node]["y"]])
        
        # Process edges and create route nodes
        for u, v in route_graph.edges:
            for route in route_graph.edges[u, v]["routes"]:
                route_node = f"route_{u}_{v}_{route}"
                route_idx = len(node_mapping)
                node_mapping[route_node] = route_idx
                node_type_list.append(3)  # Route node type (T=r)
                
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
        
        # Convert node_type list to tensor
        node_type = th.tensor(node_type_list, dtype=th.long, device=self.device)
        positions_switch = th.tensor(positions_switch_list, device=self.device)
        positions_init = th.tensor(positions_init_list, device=self.device)
        positions_target = th.tensor(positions_target_list, device=self.device)
        
        # Sort so we have node_type = [0, 0, ... 1, 1, ... 2 .. 3]
        sorted_order = th.argsort(node_type)
        
        return adjacency_matrix[sorted_order, :][:, sorted_order], node_type[sorted_order], positions_switch, positions_init, positions_target
    
    
    def torch_sparse_to_routing(self, adj_matrix, node_type, positions_switches):
        routing = nx.DiGraph()
        
        # Get positions
        positions = th.zeros((node_type.size(0), 2), device=self.device)
        positions[node_type == 0] = positions_switches
        positions[node_type == 1] = self.init_positions
        positions[node_type == 2] = self.target_positions
        
        # Create nodes
        type_for_label = {0: "switch", 1: "init", 2: "target"}
        
        non_route_mask = node_type != 3
        node_indices = th.where(non_route_mask)[0]
        node_attrs = {
            i.item(): {
                'T': node_type[i].item(),
                'x': positions[i][0],
                'y': positions[i][1],
                'label': type_for_label[i.item()] + i.item()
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
                u, v = switch_in[0].item(), neighbors_out[0].item()
                route = (
                    row[(col == route_node) & (node_type[row] == 1)][0].item(),
                    v
                )
            elif len(switch_in) == 0 and len(switch_out) == 1: # init -> switch
                u, v = neighbors_in[0].item(), switch_out[0].item()
                route = (
                    u,
                    col[(row == route_node) & (node_type[col] == 2)][0].item()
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
        
        node_type_list = [0] + [1]*(node_type == 1).sum() + [2]*(node_type == 2).sum() + [3]*(2 * len(init_target_pairs))
        n_nodes = len(node_type_list)
        
        shift_index = (node_type == 0).sum() - 1 # How much is it necessary to shift the indices for initiators and targets
        
        for i, (init, target) in enumerate(init_target_pairs):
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
            
            
        node_type = th.tensor(node_type_list, device=self.device)
        
        adj = SparseTensor(
            row=th.tensor(row_list, device=self.device),
            col=th.tensor(col_list, device=self.device),
            value=th.ones(len(row_list), device=self.device),
            sparse_sizes=(node_type.size(0), node_type.size(0))
        )
        
        
        # Build sparse adjacency matrix without route nodes
        row_list = []
        col_list = []
        
        init_set = set()
        target_set = set()
        
        # Collect unique inits and targets
        for init, target in init_target_pairs:
            init_set.add(init - shift_index)
            target_set.add(target - shift_index)

        # Create edges: init -> 0
        for init in init_set:
            row_list.append(init)
            col_list.append(0)
        
        # Create edges: 0 -> target
        for target in target_set:
            row_list.append(0)
            col_list.append(target)

        size = 1 + (node_type == 1).sum() + (node_type == 2).sum()

        adj_no_route_node = SparseTensor(
            row=th.tensor(row_list, device=self.device),
            col=th.tensor(col_list, device=self.device),
            value=th.ones(len(row_list), device=self.device),
            sparse_sizes=(size, size)
        )
        
        return adj, adj_no_route_node, node_type
    
    
    def get_wirelength(self, adj: SparseTensor, node_type: th.Tensor,
                   positions_switches: th.Tensor, routelength: bool) -> float:
        """
        Calculate total wirelength with:
        - switch-to-switch: uses calculate_distances()
        - init/blockage-to-switch: uses calculate_distances_to_blockage()
        - switch-to-target/blockage: uses calculate_distances_to_blockage()
        
        
        - routelength: if True, compute the sum of the length of all routes instead of only wires
        """
        # Move positions to cpu and numpy for fast access
        positions = th.zeros((node_type.size(0), 2), device=self.device)
        positions[node_type == 0] = positions_switches
        positions[node_type == 1] = self.init_positions
        positions[node_type == 2] = self.target_positions        
        
        total_wirelength = th.tensor(0., device=self.device)
        
        # Switch -> switch connection
        if len(positions) > 1:
            adj_switch = adj[node_type == 0, node_type == 3]@adj[node_type == 3, node_type == 0]
            row, col, n_routes = adj_switch.coo()
            
            pos_src = positions[row]
            pos_dst = positions[col]
            
            dist_switch = self.manhattan_calculator.calculate_distances(pos_src.cpu().numpy(), pos_dst.cpu().numpy())
            
            if routelength:
                total_wirelength += (n_routes * th.as_tensor(dist_switch, device=self.device)).sum()
            else:
                total_wirelength += dist_switch.sum()
                
             
                
             
        # Initiator -> switch connection
        row, col, n_routes = adj.coo()
        type0_mask = node_type == 0
        type3_mask = node_type == 3
        
        # Find all route nodes that are init -> route -> switch
        # Get all type3 nodes with incoming 0->3
        incoming = col[type0_mask[row] & type3_mask[col]]
        
        # Get all type3 nodes with outgoing 3->0
        outgoing = row[type3_mask[row] & type0_mask[col]]
        
        # Only keep route_node -> switch, no switch before
        cond = th.zeros_like(type3_mask)
        cond[outgoing] = True
        cond[incoming] = False
        
        
        adj_init_cond = adj[node_type == 1, cond]@adj[cond, node_type == 0]
        row_init_cond, col_init_cond, n_init_cond = adj_init_cond.coo()
        
        pos_src = positions[row_init_cond]
        pos_dst = positions[col_init_cond]
        
        dist_init_switch = self.manhattan_calculator.calculate_distances(pos_src.cpu().numpy(), pos_dst.cpu().numpy())
        
        if routelength:
            total_wirelength += (n_init_cond * th.as_tensor(dist_init_switch, device=self.device)).sum()
        else:
            total_wirelength += dist_init_switch.sum()
            
            
            
        # Switch -> target connection
        row, col, n_routes = adj.coo()
        type0_mask = node_type == 0
        type3_mask = node_type == 3
        
        # Find all route nodes that are init -> route -> switch
        # Get all type3 nodes with incoming 0->3
        incoming = col[type0_mask[row] & type3_mask[col]]
        
        # Get all type3 nodes with outgoing 3->0
        outgoing = row[type3_mask[row] & type0_mask[col]]
        
        # Only keep switch -> route_node, no switch after
        cond = th.zeros_like(type3_mask)
        cond[incoming] = True
        cond[outgoing] = False
        
        
        adj_target_cond = adj[node_type == 0, cond]@adj[cond, node_type == 2]
        row_target_cond, col_target_cond, n_target_cond = adj_target_cond.coo()
        
        pos_src = positions[row_target_cond]
        pos_dst = positions[col_target_cond]
        
        dist_switch_target = self.manhattan_calculator.calculate_distances(pos_src.cpu().numpy(), pos_dst.cpu().numpy())
        
        if routelength:
            total_wirelength += (n_target_cond * th.as_tensor(dist_switch_target, device=self.device)).sum().item()
        else:
            total_wirelength += dist_switch_target.sum().item()
        
    
        return total_wirelength


@dataclass
class Region:
    left: float
    bottom: float
    right: float
    top: float

class ManhattanDistanceCalculator:
    def __init__(self,
                 floorplan_dim: Tuple[float, float], 
                 blockages_positions: th.Tensor, 
                 blockages_dimensions: th.Tensor):
        self.width, self.height = floorplan_dim
        self.blockages_positions = blockages_positions
        self.blockages_dimensions = blockages_dimensions
        
        # Precompute free regions
        self.free_regions = self._compute_free_regions()
        
        # Build corner graph and precompute all optimization data
        self.corner_graph = self._build_corner_graph()
        self.region_distances, self.entry_exit_corners = self._precompute_region_data()
        
        # Precompute region-to-blockage distances
        # Not necessarily for now
        #self.region_blockage_distances = self._precompute_region_blockage_distances()
    
    def _compute_free_regions(self) -> List[Region]:
        """Compute free regions by subtracting blockages from floorplan"""
        free_regions = [Region(0.0, 0.0, self.width, self.height)]
        
        for pos, dim in zip(self.blockages_positions, self.blockages_dimensions):
            bl, bb = float(pos[0]), float(pos[1])
            br, bt = bl + float(dim[0]), bb + float(dim[1])
            
            new_regions = []
            for region in free_regions:
                # Check if there's any overlap between blockage and region
                if (br <= region.left or bl >= region.right or
                    bt <= region.bottom or bb >= region.top):
                    new_regions.append(region)
                    continue
                
                # Split into non-overlapping parts
                # Left strip
                if bl > region.left:
                    new_regions.append(Region(
                        region.left, region.bottom,
                        bl, region.top
                    ))
                
                # Right strip
                if br < region.right:
                    new_regions.append(Region(
                        br, region.bottom,
                        region.right, region.top
                    ))
                
                # Middle strips
                middle_left = max(region.left, bl)
                middle_right = min(region.right, br)
                
                # Bottom strip
                if bb > region.bottom:
                    new_regions.append(Region(
                        middle_left, region.bottom,
                        middle_right, bb
                    ))
                
                # Top strip
                if bt < region.top:
                    new_regions.append(Region(
                        middle_left, bt,
                        middle_right, region.top
                    ))
            
            free_regions = new_regions
        
        return free_regions
    
    def _get_region_corners(self, region: Region) -> List[Tuple[float, float]]:
        """Get all four corners of a region"""
        return [
            (region.left, region.bottom),
            (region.left, region.top),
            (region.right, region.bottom),
            (region.right, region.top)
        ]
    
    def _build_corner_graph(self) -> nx.Graph:
        """Build graph connecting corners of adjacent regions with Manhattan distances"""
        G = nx.Graph()
        regions = self.free_regions
        
        # Add all corners as nodes with region reference
        for r_idx, region in enumerate(regions):
            corners = self._get_region_corners(region)
            for c_idx, corner in enumerate(corners):
                node_id = (r_idx, c_idx)
                G.add_node(node_id, pos=corner, region=r_idx)
        
        # Connect corners within the same region
        for r_idx, region in enumerate(regions):
            corners = self._get_region_corners(region)
            for i in range(len(corners)):
                for j in range(i+1, len(corners)):
                    x1, y1 = corners[i]
                    x2, y2 = corners[j]
                    dist = abs(x1 - x2) + abs(y1 - y2)
                    G.add_edge((r_idx, i), (r_idx, j), weight=dist)
        
        # Connect corners between adjacent regions
        for i in range(len(regions)):
            r1 = regions[i]
            r1_corners = self._get_region_corners(r1)
            
            for j in range(i+1, len(regions)):
                r2 = regions[j]
                r2_corners = self._get_region_corners(r2)
                
                # Check horizontal adjacency: left/right
                if abs(r1.right - r2.left) < 1e-6 or abs(r2.right - r1.left) < 1e-6:
                    y_min = max(r1.bottom, r2.bottom)
                    y_max = min(r1.top, r2.top)
                    if y_min < y_max:
                        # Try all corners between them
                        for c1_idx, (x1, y1) in enumerate(r1_corners):
                            for c2_idx, (x2, y2) in enumerate(r2_corners):
                                if abs(x1 - x2) < 1e-6:
                                    dist = abs(x1 - x2) + abs(y1 - y2)
                                    G.add_edge((i, c1_idx), (j, c2_idx), weight=dist)
                
                # Check vertical adjacency: top/bottom
                if abs(r1.top - r2.bottom) < 1e-6 or abs(r2.top - r1.bottom) < 1e-6:
                    x_min = max(r1.left, r2.left)
                    x_max = min(r1.right, r2.right)
                    if x_min < x_max:
                        for c1_idx, (x1, y1) in enumerate(r1_corners):
                            for c2_idx, (x2, y2) in enumerate(r2_corners):
                                if abs(y1 - y2) < 1e-6:
                                    dist = abs(x1 - x2) + abs(y1 - y2)
                                    G.add_edge((i, c1_idx), (j, c2_idx), weight=dist)

        
        return G
    
    def _precompute_region_data(self) -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], Tuple[Tuple[float, float], Tuple[float, float]]]]:
        """Precompute region distances and optimal entry/exit corners"""
        distances = {}
        entry_exit_corners = {}
        G = self.corner_graph
        
        # Precompute all pairs shortest paths between regions
        for src_region in range(len(self.free_regions)):
            # Get all corners in source region
            src_corners = [(src_region, i) for i in range(4)]
            
            for dst_region in range(src_region+1, len(self.free_regions)):
                if src_region == dst_region:
                    distances[(src_region, dst_region)] = 0.0
                    entry_exit_corners[(src_region, dst_region)] = (None, None)
                    continue
                
                # Get all corners in destination region
                dst_corners = [(dst_region, i) for i in range(4)]
                
                min_dist = float('inf')
                best_entry = None
                best_exit = None
                
                # Compute shortest distances from all src_corners in one call
                distances_from_src, paths_from_src = nx.multi_source_dijkstra(G, src_corners, weight="weight")
                
                # Loop over all dst_corners and find the one with minimal distance
                if dst_corners[0] in distances_from_src: # Only check one corner because if it is connected to src_corners, they all are
                    for dst_corner in dst_corners:
                        dist = distances_from_src[dst_corner]
                        if dist < min_dist:
                            min_dist = dist
                            best_entry = dst_corner
                            best_exit = paths_from_src[dst_corner][0]  # first node in path is the src
                
                if min_dist < float('inf'):
                    distances[(src_region, dst_region)] = min_dist
                    src_pos = G.nodes[best_exit]['pos']
                    dst_pos = G.nodes[best_entry]['pos']
                    entry_exit_corners[(src_region, dst_region)] = (src_pos, dst_pos)
                    
                    # Distances are symmetric, no need to compute twice
                    distances[(dst_region, src_region)] = min_dist
                    entry_exit_corners[(dst_region, src_region)] = (dst_pos, src_pos)
                    
        return distances, entry_exit_corners
    
    def _precompute_region_blockage_distances(self) -> Dict[Tuple[int, int], Tuple[float, Tuple[float, float]]]:
        """Precompute distances accounting for paths through corner graph"""
        region_blockage_dist = {}
        
        # Precompute all blockage boundary corners
        blockage_corners = []
        for pos, dim in zip(self.blockages_positions, self.blockages_dimensions):
            bl, bb = float(pos[0]), float(pos[1])
            br, bt = bl + float(dim[0]), bb + float(dim[1])
            blockage_corners.append([(bl, bb), (bl, bt), (br, bb), (br, bt)])
        
        for r_idx, region in enumerate(self.free_regions):
            region_corners = self._get_region_corners(region)
            
            for b_idx, (pos, dim) in enumerate(zip(self.blockages_positions, self.blockages_dimensions)):
                bl, bb = float(pos[0]), float(pos[1])
                br, bt = bl + float(dim[0]), bb + float(dim[1])
                
                # First check direct adjacency
                is_adjacent = (
                    abs(region.right - bl) < 1e-6 or  # Right adjacent
                    abs(region.left - br) < 1e-6 or   # Left adjacent
                    abs(region.top - bb) < 1e-6 or    # Top adjacent
                    abs(region.bottom - bt) < 1e-6    # Bottom adjacent
                )
                
                if is_adjacent:
                    region_blockage_dist[(r_idx, b_idx)] = (0.0, None)
                    continue
                    
                # For non-adjacent regions, find optimal path through corner graph
                min_dist = float('inf')
                best_corner = None
                
                # Find all corners in the graph that touch this blockage
                target_corners = []
                for node in self.corner_graph.nodes():
                    node_r_idx, corner_idx = node
                    corner = self.corner_graph.nodes[node]['pos']
                    
                    # Check if corner lies on blockage boundary
                    for bc in blockage_corners[b_idx]:
                        if (abs(corner[0] - bc[0]) < 1e-6 and abs(corner[1] - bc[1]) < 1e-6):
                            target_corners.append(node)
                            break
                
                # Find shortest path from region corners to any blockage boundary corner
                for start_corner_idx, start_corner in enumerate(region_corners):
                    start_node = (r_idx, start_corner_idx)
                    
                    for target_node in target_corners:
                        if nx.has_path(self.corner_graph, start_node, target_node):
                            try:
                                path_dist = nx.shortest_path_length(
                                    self.corner_graph, 
                                    start_node, 
                                    target_node, 
                                    weight='weight'
                                )
                                if path_dist < min_dist:
                                    min_dist = path_dist
                                    best_corner = start_corner
                            except nx.NetworkXNoPath:
                                continue
                
                if min_dist < float('inf'):
                    region_blockage_dist[(r_idx, b_idx)] = (min_dist, best_corner)
                else:
                    region_blockage_dist[(r_idx, b_idx)] = (float('inf'), None)
        
        return region_blockage_dist
    
    def get_region_blockage_distance_and_corner(self, region_idx: int, blockage_idx: int) -> Tuple[float, Optional[Tuple[float, float]]]:
        """Get precomputed distance and optimal corner between region and blockage"""
        return self.region_blockage_distances.get((region_idx, blockage_idx), (float('inf'), None))
    
    def calculate_distances_to_blockages(self, points: np.ndarray, blockage_indices: np.ndarray) -> np.ndarray:
        """Compute distances where points[i] corresponds to blockage_indices[i]"""
        points = np.asarray(points, dtype=np.float32)
        blockage_indices = np.asarray(blockage_indices, dtype=np.int32)
        
        # Initialize distance array (one per point)
        distances = np.full(len(points), float('inf'), dtype=np.float32)
        
        # Get blockage boundaries in one batch
        blockage_pos = self.blockages_positions[blockage_indices].numpy().astype(np.float32)
        blockage_dim = self.blockages_dimensions[blockage_indices].numpy().astype(np.float32)
        bl = blockage_pos[:, 0]  # Left boundaries
        bb = blockage_pos[:, 1]  # Bottom boundaries
        br = bl + blockage_dim[:, 0]  # Right boundaries
        bt = bb + blockage_dim[:, 1]  # Top boundaries
        
        # Find region for each point
        for i, (point, b_idx) in enumerate(zip(points, blockage_indices)):
            region_idx = self._find_region_for_point(point)
            if region_idx == -1:
                continue  # Point is inside blockage
            
            dist, corner = self.region_blockage_distances.get((region_idx, b_idx), (float('inf'), None))
            
            if dist == 0:  # Direct Manhattan distance
                x, y = point
                dx = max(max(bl[i] - x, x - br[i]), 0)
                dy = max(max(bb[i] - y, y - bt[i]), 0)
                distances[i] = dx + dy
            elif dist < float('inf'):
                # Distance = point-to-corner + region-to-blockage
                distances[i] = abs(point[0] - corner[0]) + abs(point[1] - corner[1]) + dist
        
        return distances
    
    def calculate_distances(self, p1s: np.ndarray, p2s: np.ndarray) -> np.ndarray:
        """Optimized distance calculation between point pairs"""
        p1s = np.asarray(p1s, dtype=np.float64)
        p2s = np.asarray(p2s, dtype=np.float64)
        distances = np.full(len(p1s), float('inf'))
        
        for i, ((x1, y1), (x2, y2)) in enumerate(zip(p1s, p2s)):
            r1 = self._find_region_for_point((x1, y1))
            r2 = self._find_region_for_point((x2, y2))
            
            if r1 == -1 or r2 == -1:
                continue  # At least one point is blocked
            
            if r1 == r2:
                # Same region - direct Manhattan distance
                distances[i] = abs(x1 - x2) + abs(y1 - y2)
            elif (r1, r2) in self.region_distances:
                # Check if regions are adjacent (distance ≈ 0)
                if self.region_distances[(r1, r2)] < 1e-6:
                    distances[i] = abs(x1 - x2) + abs(y1 - y2)
                else:
                    # Use precomputed path through corners
                    exit_corner, entry_corner = self.entry_exit_corners[(r1, r2)]
                    if exit_corner and entry_corner:
                        dist_p1_exit = abs(x1 - exit_corner[0]) + abs(y1 - exit_corner[1])
                        dist_entry_p2 = abs(entry_corner[0] - x2) + abs(entry_corner[1] - y2)
                        distances[i] = dist_p1_exit + self.region_distances[(r1, r2)] + dist_entry_p2
                        
        return distances
    
    def _find_region_for_point(self, point: Tuple[float, float]) -> int:
        """Find index of region containing point, or -1 if blocked"""
        x, y = point
        for i, region in enumerate(self.free_regions):
            if (region.left <= x <= region.right and 
                region.bottom <= y <= region.top):
                return i
        return -1