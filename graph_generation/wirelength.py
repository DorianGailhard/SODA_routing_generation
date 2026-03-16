import torch as th
import networkx as nx

from typing import Tuple
import numpy as np


# This calculator is used when positions are continuous and not fixed to the Hanan grid
# It is not exact but much better than the classic HWPL which ignore blockages

# Quantize positions to avoid rounding mismatches
def quantize(v, eps=1e-6):
    return round(float(v) / eps) * eps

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
            for corner in corners:
                G.add_node((quantize(corner[0]), quantize(corner[1])), pos=corner, region=r_idx)
    
            # Add edges between corners
            for i in range(4):
                for j in range(i, 4):
                    corner1 = corners[i]
                    corner2 = corners[j]
                    
                    dist = abs(corner1[0] - corner2[0]) + abs(corner1[1] - corner2[1])
                    G.add_edge((quantize(corner1[0]), quantize(corner1[1])), (quantize(corner2[0]), quantize(corner2[1])), weight=dist)
    
        return G

    
    def _precompute_region_data(self) -> Tuple[th.Tensor, th.Tensor]:
        """Precompute region pairwise distances, entry/exit corners, and alignment flags."""        
        G = self.corner_graph
        n_regions = self.region_x.shape[0]
    
        # Compute all pairs shortest paths distances between corners
        dist_matrix = dict(nx.all_pairs_dijkstra_path_length(G, weight='weight'))
        
        # Initialize region_distances with inf, diagonal 0
        region_distances = th.full((n_regions, n_regions), float('inf'),
                                   dtype=th.float32, device=self.device)
        region_distances.fill_diagonal_(0)
        
        # entry_exit_corners: [corner1, corner2, alignment_flag]
        entry_exit_corners = th.full((n_regions, n_regions, 3), -1,
                                     dtype=th.int32, device=self.device)
    
        def get_corners(i: int):
            x, y, w, h = float(self.region_x[i]), float(self.region_y[i]), \
                         float(self.region_width[i]), float(self.region_height[i])
            return [
                (x, y),           # bottom-left
                (x + w, y),       # bottom-right
                (x, y + h),       # top-left
                (x + w, y + h),   # top-right
            ]
    
        # Region bounding boxes
        lefts   = self.region_x.cpu().numpy()
        bottoms = self.region_y.cpu().numpy()
        rights  = lefts + self.region_width.cpu().numpy()
        tops    = bottoms + self.region_height.cpu().numpy()
    
        # Blockages bounding boxes (from pos + dim)
        bl_pos = self.blockages_positions.cpu().numpy()      # (N, 2)
        bl_dim = self.blockages_dimensions.cpu().numpy()     # (N, 2)
    
        bl_lefts   = bl_pos[:, 0]
        bl_bottoms = bl_pos[:, 1]
        bl_rights  = bl_lefts + bl_dim[:, 0]
        bl_tops    = bl_bottoms + bl_dim[:, 1]
    
        def is_clear_path(i: int, j: int) -> bool:
            """Check if regions i and j are aligned and not blocked."""
            l1, r1, b1, t1 = lefts[i], rights[i], bottoms[i], tops[i]
            l2, r2, b2, t2 = lefts[j], rights[j], bottoms[j], tops[j]
    
            tol = 1e-6
            # Vertical alignment: same x span
            if abs(l1 - l2) < tol and abs(r1 - r2) < tol:
                y_range = (min(t1, t2), max(b1, b2))
                x_range = (l1, r1)
                # Check overlap with blockages
                for bx, by, br, bt in zip(bl_lefts, bl_bottoms, bl_rights, bl_tops):
                    if not (br <= x_range[0] or bx >= x_range[1] or
                            bt <= y_range[0] or by >= y_range[1]):
                        return False
                return True
    
            # Horizontal alignment: same y span
            if abs(b1 - b2) < tol and abs(t1 - t2) < tol:
                x_range = (min(r1, r2), max(l1, l2))
                y_range = (b1, t1)
                for bx, by, br, bt in zip(bl_lefts, bl_bottoms, bl_rights, bl_tops):
                    if not (br <= x_range[0] or bx >= x_range[1] or
                            bt <= y_range[0] or by >= y_range[1]):
                        return False
                return True
    
            return False
    
        for i in range(n_regions):
            for j in range(i+1, n_regions):
                best_dist = float('inf')
                best_corners = (-1, -1)
                for corner1_idx, corner1 in enumerate(get_corners(i)):
                    for corner2_idx, corner2 in enumerate(get_corners(j)):
                        src = (quantize(corner1[0]), quantize(corner1[1]))
                        dst = (quantize(corner2[0]), quantize(corner2[1]))
                        dist = dist_matrix.get(src, {}).get(dst, np.inf)
                        if dist < best_dist:
                            best_dist = dist
                            best_corners = (corner1_idx, corner2_idx)
                if best_dist < float('inf'):
                    region_distances[i, j] = best_dist
                    region_distances[j, i] = best_dist
                    aligned = 1 if is_clear_path(i, j) else 0
                    entry_exit_corners[i, j] = th.tensor([best_corners[0], best_corners[1], aligned],
                                                         dtype=th.int32, device=self.device)
                    entry_exit_corners[j, i] = th.tensor([best_corners[1], best_corners[0], aligned],
                                                         dtype=th.int32, device=self.device)
    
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
    
            # -------- Case 2a: aligned regions (flag == 1) --------
            direct_mask = flags == 1
            direct_indices = diff_mask.nonzero(as_tuple=True)[0][path_exists][direct_mask]
            distances[direct_indices] = th.abs(x1[direct_mask] - x2[direct_mask]) + th.abs(y1[direct_mask] - y2[direct_mask])
            
            # -------- Case 2b: non-aligned regions (route through corners) --------
            corner_mask = flags != 1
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
    
    
    
    
# When placement is predicted by the model, there is a finite number of possibilites, we can precompute the wirelength exactly
class ManhattanDistanceCalculator_FinitePositions:
    def __init__(self,
                 floorplan_dim: Tuple[float, float],
                 blockages_positions: th.Tensor,    # (B,2)
                 blockages_dimensions: th.Tensor,   # (B,2)
                 placement_positions: th.Tensor,    # (M,2)
                 device,
                 tol: float = 1e-6):
        self.device = device
        self.width, self.height = floorplan_dim
        self.blockages_positions = blockages_positions.to(device)
        self.blockages_dimensions = blockages_dimensions.to(device)
        self.placement_positions = placement_positions.reshape(-1, 2).to(device)
        self.tol = tol

        self.bx_min = self.blockages_positions[:, 0]
        self.by_min = self.blockages_positions[:, 1]
        self.bx_max = self.bx_min + self.blockages_dimensions[:, 0]
        self.by_max = self.by_min + self.blockages_dimensions[:, 1]

        self.precomputed_matrix = self._precompute_all_pairs()

    def _segments_blocked(self, p1s: th.Tensor, p2s: th.Tensor) -> th.Tensor:
        E = p1s.shape[0]
        blocked = th.zeros(E, dtype=th.bool, device=self.device)
        if self.blockages_positions.numel() == 0 or E == 0:
            return blocked
    
        x1, y1 = p1s[:, 0], p1s[:, 1]
        x2, y2 = p2s[:, 0], p2s[:, 1]
        x_min = th.minimum(x1, x2)
        x_max = th.maximum(x1, x2)
        y_min = th.minimum(y1, y2)
        y_max = th.maximum(y1, y2)
    
        bx_min = self.bx_min  # (B,)
        bx_max = self.bx_max
        by_min = self.by_min
        by_max = self.by_max
        B = bx_min.shape[0]
        not_same_b = ~th.eye(B, dtype=th.bool, device=self.device)  # (B, B)
    
        # ---- vertical segments ----
        is_vert = th.abs(x1 - x2) < self.tol
        if is_vert.any():
            ev  = th.where(is_vert)[0]
            xv  = x1[ev]
            ymn = y_min[ev]
            ymx = y_max[ev]
    
            int_x = (bx_min[None, :] < xv[:, None]) & (xv[:, None] < bx_max[None, :])
            int_y = (by_max[None, :] > ymn[:, None]) & (by_min[None, :] < ymx[:, None])
            blocked[ev] |= (int_x & int_y).any(dim=1)
    
            # seam: segment touches border of b_i and b_j, both overlapping the segment y-span
            # — no need to check b_i/b_j y-overlap separately, it's implied transitively by int_y
            on_border = ((bx_min[None, :] == xv[:, None]) | (bx_max[None, :] == xv[:, None])) & int_y
            blocked[ev] |= (on_border.unsqueeze(2) & on_border.unsqueeze(1) & not_same_b).any(dim=2).any(dim=1)
    
        # ---- horizontal segments ----
        is_horiz = th.abs(y1 - y2) < self.tol
        if is_horiz.any():
            eh  = th.where(is_horiz)[0]
            yh  = y1[eh]
            xmn = x_min[eh]
            xmx = x_max[eh]
    
            int_y = (by_min[None, :] < yh[:, None]) & (yh[:, None] < by_max[None, :])
            int_x = (bx_max[None, :] > xmn[:, None]) & (bx_min[None, :] < xmx[:, None])
            blocked[eh] |= (int_y & int_x).any(dim=1)
    
            # seam: same reasoning as vertical case, b_i/b_j x-overlap implied by int_x
            on_border = ((by_min[None, :] == yh[:, None]) | (by_max[None, :] == yh[:, None])) & int_x
            blocked[eh] |= (on_border.unsqueeze(2) & on_border.unsqueeze(1) & not_same_b).any(dim=2).any(dim=1)
    
        blocked[~is_vert & ~is_horiz] = True
        return blocked

    def _build_edge_tensors(self):
        pts = self.placement_positions   # (M, 2) — the actual valid positions
        xs_unique = th.unique(pts[:, 0])  # (Mx,) sorted
        ys_unique = th.unique(pts[:, 1])  # (My,) sorted
        Mx = xs_unique.shape[0]
        My = ys_unique.shape[0]
        N  = Mx * My  # full grid size

        # ---- Build full grid positions ----
        # node (i, j) = index i*Mx + j  →  position (xs_unique[j], ys_unique[i])
        grid_x = xs_unique.repeat(My)                      # (N,) : j cycles fast
        grid_y = ys_unique.repeat_interleave(Mx)           # (N,) : i cycles slow
        grid_pts = th.stack([grid_x, grid_y], dim=1)       # (N, 2)

        # ---- Mark valid grid nodes (exist in placement_positions) ----
        # (N, M) match matrix
        diffs = th.abs(grid_pts[:, None, :] - pts[None, :, :])  # (N, M, 2)
        valid_node = (diffs <= self.tol).all(dim=-1).any(dim=1)  # (N,) bool

        # Also build mapping: grid node index → placement_positions index (-1 if invalid)
        match = (diffs <= self.tol).all(dim=-1)             # (N, M)
        grid_to_placement = th.where(
            valid_node,
            match.float().argmax(dim=1),
            th.full((N,), -1, dtype=th.long, device=self.device)
        )

        # ---- Horizontal candidate edges: (i,j) → (i,j+1) ----
        # All nodes except last column: indices where (index % Mx) != Mx-1
        all_idx = th.arange(N, device=self.device)
        not_last_col = (all_idx % Mx) != (Mx - 1)
        u_h = all_idx[not_last_col]          # (N - My,)
        v_h = u_h + 1

        # ---- Vertical candidate edges: (i,j) → (i+1,j) ----
        not_last_row = all_idx < (My - 1) * Mx
        u_v = all_idx[not_last_row]          # (N - Mx,)
        v_v = u_v + Mx

        # ---- Concatenate all candidates ----
        u_all = th.cat([u_h, u_v])
        v_all = th.cat([v_h, v_v])

        # ---- Filter: both endpoints must be valid grid nodes ----
        both_valid = valid_node[u_all] & valid_node[v_all]
        u_all = u_all[both_valid]
        v_all = v_all[both_valid]

        if u_all.numel() == 0:
            return (th.zeros(0, dtype=th.long, device=self.device),
                    th.zeros(0, dtype=th.long, device=self.device),
                    th.zeros(0, dtype=th.float32, device=self.device))

        # ---- Batch blocked check ----
        p1s = grid_pts[u_all]   # (E, 2)
        p2s = grid_pts[v_all]   # (E, 2)
        keep = ~self._segments_blocked(p1s, p2s)

        # ---- Remap grid indices → placement_positions indices ----
        src = grid_to_placement[u_all[keep]]
        dst = grid_to_placement[v_all[keep]]
        w   = (p2s[keep] - p1s[keep]).abs().sum(dim=1)

        return src, dst, w

    def _floyd_warshall(self, src: th.Tensor, dst: th.Tensor, w: th.Tensor) -> th.Tensor:
        M   = self.placement_positions.shape[0]
        dist = th.full((M, M), float("inf"), dtype=th.float32, device=self.device)
        dist.fill_diagonal_(0.0)
        dist[src, dst] = th.minimum(dist[src, dst], w)
        dist[dst, src] = th.minimum(dist[dst, src], w)
        for k in range(M):
            dist = th.minimum(dist, dist[:, k:k+1] + dist[k:k+1, :])
        return dist

    def _precompute_all_pairs(self) -> th.Tensor:
        src, dst, w = self._build_edge_tensors()
        return self._floyd_warshall(src, dst, w)

    def calculate_distances(self, p1s: th.Tensor, p2s: th.Tensor) -> th.Tensor:
        def match_positions(ps: th.Tensor):
            diffs = th.abs(ps[:, None, :] - self.placement_positions[None, :, :])
            close = (diffs <= self.tol).all(dim=-1)
            idx   = close.float().argmax(dim=1)
            valid = close.any(dim=1)
            idx   = th.where(valid, idx, th.full_like(idx, -1))
            return idx, valid

        idx1, valid1 = match_positions(p1s.to(self.device))
        idx2, valid2 = match_positions(p2s.to(self.device))
        valid = valid1 & valid2

        dists = th.full((p1s.shape[0],), float("inf"), dtype=th.float32, device=self.device)
        dists[valid] = self.precomputed_matrix[idx1[valid], idx2[valid]]
        return dists