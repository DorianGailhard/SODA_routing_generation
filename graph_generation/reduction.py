from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
import scipy as sp
from numpy.typing import NDArray
from scipy.sparse import coo_array, csr_array, eye

import networkx as nx

real = np.floating | float


class Reduction(ABC):
    """Abstract class for graph reduction."""

    max_routes_in_common_cost: bool
    min_red_frac: real
    max_red_frac: real
    red_threshold: int
    rand_lambda: int

    def __init__(self, adj, adj_route, node_type, expansion_matrix=None, level=0):
        self.adj = csr_array(adj, dtype=np.float64) # node indices are in that order : [ __switches__ ; the rest ; __route nodes__ ]
        self.adj_route = csr_array(adj, dtype=np.float64) # Contains only the switches. Useful to keep track of which switches can be merged together.
        self.node_type = node_type # 0 for switches, 1 for route nodes, 2 for inititators, 3 for targets
        self.n = (node_type == 0).sum() # number of switches
        self.node_degree = adj.sum(0)
        self.expansion_matrix = expansion_matrix
        self.node_expansion = (
            np.ones(self.n, dtype=np.int32)
            if expansion_matrix is None
            else expansion_matrix.sum(0).astype(np.int32)
        )
        self.level = level

    def get_reduced_graph(self, rng=np.random.default_rng()):
        C, contraction_remaining = self.get_coarsening_matrix(rng)
        # P_inv = C.T with all non-zero entries set to 1
        P_inv = C.T.astype(bool).astype(C.dtype)

        adj_reduced = (P_inv.T @ self.adj @ P_inv).astype(bool).astype(int)
        
        node_type_reduced = np.zeros(adj_reduced.shape[0], dtype=int)
        node_type_reduced[P_inv.col] = self.node_type[P_inv.row]
        
        # remove columns / rows full of zeros (removed route nodes)
        adj_reduced, nodes_to_keep = self.remove_isolated_nodes(adj_reduced)
        node_type_reduced = node_type_reduced[nodes_to_keep]
        
        # Merge switches in the route graph
        P_inv_route = P_inv[self.node_type == 0][:, node_type_reduced == 0]
        adj_route_reduced = (P_inv_route.T @ self.adj_route @ P_inv_route).astype(bool).astype(int)

        return self.__class__(
            adj=adj_reduced,
            adj_route=adj_route_reduced,
            node_type=node_type_reduced,
            expansion_matrix=P_inv,
            level=self.level + 1,
        ), contraction_remaining
    
    def remove_isolated_nodes(self, adj_matrix):
        """
        Removes isolated nodes from a SciPy sparse adjacency matrix.
        
        Parameters:
        adj_matrix (scipy.sparse matrix): The input adjacency matrix (should be square).
        
        Returns:
        new_adj_matrix (scipy.sparse matrix): The new adjacency matrix with isolated nodes removed.
        connected_nodes (numpy.ndarray): The indices of the connected nodes in the original matrix.
        """
        # Step 1: Identify connected nodes (nodes with at least one connection)
        row, col = adj_matrix.nonzero()
        connected_nodes = np.unique(np.concatenate([row, col]))
        
        # Step 2: Create a mapping from old node indices to new ones
        node_mapping = -np.ones(adj_matrix.shape[0], dtype=int)
        node_mapping[connected_nodes] = np.arange(len(connected_nodes))
        
        # Step 3: Remap the row and column indices
        new_row = node_mapping[row]
        new_col = node_mapping[col]
        
        # Step 4: Construct the new adjacency matrix
        new_adj_matrix = sp.coo_matrix(
            (np.ones_like(new_row), (new_row, new_col)),
            shape=(len(connected_nodes), len(connected_nodes))
        )
        
        return new_adj_matrix.tocsr(), connected_nodes
    
    def get_route_nodes_to_remove(self, partitions):
        # return a list of node indices for the route nodes that were between the switches that will be merged
        to_remove = set()
    
        for u, v in partitions:
            # Find nodes with u -> n
            u_to_n = set(self.adj[u].indices)
            
            # Find nodes with n -> v
            n_to_v = set(self.adj[:, v].tocsc().indices)
            
            # Find nodes with v -> n
            v_to_n = set(self.adj[v].indices)
            
            # Find nodes with n -> u
            n_to_u = set(self.adj[:, u].tocsc().indices)
            
            # Collect all intermediate nodes for both directions
            intermediate_nodes = (u_to_n & n_to_v) | (v_to_n & n_to_u)
            
            # Add to the set of nodes to remove
            to_remove.update(intermediate_nodes)
            
        return to_remove
    

    def get_coarsening_matrix(self, rng) -> coo_array:
        # get the contraction sets and their costs
        contraction_sets = self.get_contraction_sets()
        costs = (
            np.apply_along_axis(self.get_cost, 1, contraction_sets)
            if len(contraction_sets) > 0
            else np.array([])
        )

        # compute reduction fraction
        if self.n <= self.red_threshold:
            reduction_fraction = self.max_red_frac
        else:
            reduction_fraction = rng.uniform(self.min_red_frac, self.max_red_frac)

        # get partitioning minimizing the cost in a randomized fashion
        perm = costs.argsort()
        contraction_sets = contraction_sets[perm]
        partitions = []
        marked = np.zeros(self.n, dtype=bool)
        for contraction_set in contraction_sets:
            if (
                not marked[contraction_set].any()
                and rng.uniform() >= self.rand_lambda  # randomize
            ):
                partitions.append(contraction_set)
                marked[contraction_set] = True
                if marked.sum() - len(partitions) >= reduction_fraction * self.n:
                    break

        # construct projection matrix
        P = eye(self.n, format="lil")
        
        # remove unnecessary route nodes
        to_remove = self.get_route_nodes_to_remove(partitions)
        P[to_remove, to_remove] = 0
        
        mask = np.ones(self.adj.shape[0], dtype=bool)
        for partition in partitions:
            size = len(partition)
            size = np.sqrt(size) if self.sqrt_partition_size else size
            P[partition[0], partition] = 1
            mask[partition[1:]] = False
        P = P[mask, :]
        return coo_array(P, dtype=np.float64), (len(contraction_sets) > 0)

    @abstractmethod
    def get_contraction_sets(self) -> Sequence[NDArray]:
        pass

    def get_cost(self, nodes: NDArray) -> real:
        if self.max_routes_in_common_cost:
            return self.get_max_routes_in_common_cost(nodes)
        else:
            return np.random.rand()

    def get_max_routes_in_common_cost(self, nodes: NDArray) -> real:
        raise ValueError("Not implemented.")


class EdgeReduction(Reduction):
    """Graph reduction by contracting edges.

    Class implements optimized routines for local variation cost computation.
    """

    def get_contraction_sets(self) -> Sequence[NDArray]:
        # In the following, I extract indices from !! adj_route !! and use them for !! adj !!. This isn't an
        # error with mismatched indices. This can be done because the indices of switches are the same between
        # the two matrices (remind that node indices are in that order : [ __switches__ ; the rest ; __route nodes__ ])
        
        us, vs, _ = sp.sparse.find(sp.sparse.triu(self.adj_route))
        return np.stack([us, vs], axis=1)

    def max_routes_in_common_cost(self, edge: NDArray) -> real:
        """Compute the opposite of the number of routes in common between two switches. We return the opposite so the switches with maximum routes in common have the lowest cost."""
        u, v = edge
        
        # Get the neighbors
        neighbors_u = self.adj[u].nonzero()[1]
        neighbors_v = self.adj[v].nonzero()[1]
    
        # Find the common neighbors
        common_neighbors = np.intersect1d(neighbors_u, neighbors_v, assume_unique=True)
    
        # Return the number of common neighbors
        return -len(common_neighbors)


class ReductionFactory:
    def format_routing(self, routing):
        # Define inverse mapping for node types
        inverse_type_mapping = {'s': 0, 'i': 1, 't': 2, 'r': 3}
    
        # Extract node types from node attributes
        num_nodes = routing.number_of_nodes()
        node_type = np.zeros(num_nodes, dtype=np.int32)
    
        for node, attrs in routing.nodes(data=True):
            node_type[node] = inverse_type_mapping.get(attrs.get('T', 'unknown'), -1)  # Default to -1 if unknown
    
        # Extract edges
        row, col = [], []
        for src, dst in routing.edges():
            row.append(src)
            col.append(dst)
    
        # Convert to SciPy sparse adjacency matrix
        adj = coo_array((np.ones(len(row)), (row, col)), shape=(num_nodes, num_nodes), dtype=np.float32)
    
        
        # Now compute the "route adjacency", i.e. which switches are connected by route nodes (useful to speed up computations)
        # Create a mask for 's' and 'r' nodes
        s_mask = (node_type == 0)
        r_mask = (node_type == 3)
        
        # Extract submatrices for 's' and 'r' nodes
        adj_sr = adj[s_mask, :][:, r_mask]  # 's' -> 'r' connections
        adj_rs = adj[r_mask, :][:, s_mask]  # 'r' -> 's' connections
        
        # Compute the 's' -> 'r' -> 's' connections
        adj_s_s = adj_sr @ adj_rs
        
        # Convert the result to a sparse matrix
        adj_route = coo_array(adj_s_s)
        
        return adj, node_type, adj_route
    
    def __init__(
        self,
        contraction_family,
        cost_type,
        min_red_frac,
        max_red_frac,
        red_threshold,
        rand_lambda,
    ):
        self.contraction_family = contraction_family
        self.cost_type = cost_type
        self.min_red_frac = min_red_frac
        self.max_red_frac = max_red_frac
        self.red_threshold = red_threshold
        self.rand_lambda = rand_lambda

    def __call__(self, routing: nx.Graph) -> Reduction:
        if self.contraction_family == "edges":
            reduction = EdgeReduction
        else:
            raise ValueError("Unknown contraction family.")

        if self.cost_type == "max_routes_in_common":
            reduction.max_routes_in_common_cost = True
        elif self.cost_type == "random":
            reduction.max_routes_in_common_cost = False
        else:
            raise ValueError("Unknown reduction cost type.")

        reduction.min_red_frac = self.min_red_frac
        reduction.max_red_frac = self.max_red_frac
        reduction.red_threshold = self.red_threshold
        reduction.rand_lambda = self.rand_lambda
        
        adj, node_type, adj_route = self.format_routing(routing)
        
        return reduction(adj, adj_route, node_type)