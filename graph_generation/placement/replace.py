import torch as th
import torch.nn.functional as F
from torch.optim import Adam

from .placement import Placement

class RePlAce(Placement):
    def __init__(self, num_iter=100, lr=0.1, wire_weight=1.0, density_weight=0.1):
        self.num_iter = num_iter
        self.lr = lr
        self.wire_weight = wire_weight
        self.density_weight = density_weight
    
    def __call__(self, edge_index, node_type, floorplan_dim, 
                 blockages_pos, blockages_size, init_positions, target_positions):
        # Extract switch indices
        switch_idx = th.where(node_type == 0)[0]
        num_switches = len(switch_idx)
        
        # Initialize switch positions
        switch_positions = th.rand((num_switches, 2), device=self.device) * \
                          th.tensor(floorplan_dim, device=self.device)
        switch_positions = switch_positions.requires_grad_(True)
        
        # Precompute all connection indices
        src, dst = edge_index
        
        # Switch-to-switch connections
        switch_mask = node_type == 0
        s2s_mask = switch_mask[src] & switch_mask[dst]
        s2s_src = th.searchsorted(switch_idx, src[s2s_mask])
        s2s_dst = th.searchsorted(switch_idx, dst[s2s_mask])
        
        # Initiator-to-switch connections
        init_mask = node_type == 1
        i2s_mask = init_mask[src] & switch_mask[dst]
        i2s_src = src[i2s_mask] - init_mask.nonzero().min()  # init positions index
        i2s_dst = th.searchsorted(switch_idx, dst[i2s_mask])  # switch positions index
        
        # Switch-to-target connections
        target_mask = node_type == 2
        s2t_mask = switch_mask[src] & target_mask[dst]
        s2t_src = th.searchsorted(switch_idx, src[s2t_mask])  # switch positions index
        s2t_dst = dst[s2t_mask] - target_mask.nonzero().min()  # target positions index
        
        # Bound positions within the floorplan
        max_pos = th.tensor(floorplan_dim, device=self.device)
        min_pos = th.zeros_like(max_pos)
        
        optimizer = Adam([switch_positions], lr=self.lr)
        for iter in range(self.num_iter):
            optimizer.zero_grad()
            
            # Switch-to-switch wirelength
            s2s_wl = th.sum(
                th.abs(switch_positions[s2s_src] - switch_positions[s2s_dst])
            ) if len(s2s_src) > 0 else 0.0
            
            # Initiator-to-switch wirelength
            i2s_wl = th.sum(
                th.abs(init_positions[i2s_src] - switch_positions[i2s_dst])
            ) if len(i2s_src) > 0 else 0.0
            
            # Switch-to-target wirelength
            s2t_wl = th.sum(
                th.abs(switch_positions[s2t_src] - target_positions[s2t_dst])
            ) if len(s2t_src) > 0 else 0.0
            
            total_wl = s2s_wl + i2s_wl + s2t_wl
            
            # Density cost (switch positions only)
            density = self.compute_switch_density(
                switch_positions, 
                floorplan_dim,
                blockages_pos,
                blockages_size,
                init_positions,
                target_positions
            )
            
            # Total cost
            cost = self.wire_weight * total_wl + self.density_weight * density
            cost.backward()
            optimizer.step()
            
            # Apply floorplan constraints
            with th.no_grad():
                switch_positions.data = switch_positions.clamp(
                    min_pos, max_pos)
            
        positions = th.zeros((node_type.size(0), 2), device=self.device)
        positions[node_type == 0] = switch_positions
        positions[node_type == 1] = init_positions
        positions[node_type == 2] = target_positions
        print(check_blockage_violations(positions, node_type, blockages_pos, blockages_size))
        return switch_positions.detach()
    
    def compute_switch_density(self, switch_positions, floorplan_dim,
                         blockages_pos, blockages_size,
                         init_positions, target_positions):
        """
        Simple density computation that only pushes switches away from blockages.
        Returns always-positive density cost.
        """
        device = switch_positions.device
        density_cost = th.tensor(0.0, device=device)
        
        # Convert to float32 if needed
        blockages_pos = blockages_pos.float()
        blockages_size = blockages_size.float()
        switch_positions = switch_positions.float()
        
        for i in range(len(blockages_pos)):
            bl_pos = blockages_pos[i]
            bl_size = blockages_size[i]
            bl_center = bl_pos + bl_size/2
            
            # Vector from switches to blockage center
            delta = switch_positions - bl_center
            
            # Normalized distance (0 at blockage edge, 1 at center)
            dist_x = th.abs(delta[:, 0]) / (bl_size[0]/2)
            dist_y = th.abs(delta[:, 1]) / (bl_size[1]/2)
            
            # Inside blockage mask (either dimension inside)
            inside = (dist_x < 1.0) & (dist_y < 1.0)
            
            # Cost increases as switches get closer to center
            # Max penalty at center (1.0), 0 at edges
            penalty = (1.0 - th.maximum(dist_x, dist_y)) * inside.float()
            
            # Accumulate cost (will be 0 outside blockages)
            density_cost += th.sum(penalty)
        
        return density_cost
    
def check_blockage_violations(positions, node_type, blockages_pos, blockages_size):
    """
    Check how many nodes are inside blockages, categorized by node type.
    
    Args:
        positions: [N, 2] tensor of node positions
        node_type: [N] tensor where 0=switch, 1=initiator, 2=target
        blockages_pos: [B, 2] positions of blockages (bottom-left corners)
        blockages_size: [B, 2] sizes of blockages (width, height)
        
    Returns:
        violation_counts: dict with counts for each node type
    """
    violation_counts = {
        'switch': 0,
        'initiator': 0,
        'target': 0
    }
    
    # Convert to numpy for easier handling (if using th tensors)
    if th.is_tensor(positions):
        positions = positions.detach().cpu().numpy()
    if th.is_tensor(node_type):
        node_type = node_type.detach().cpu().numpy()
    if th.is_tensor(blockages_pos):
        blockages_pos = blockages_pos.detach().cpu().numpy()
    if th.is_tensor(blockages_size):
        blockages_size = blockages_size.detach().cpu().numpy()
    
    for i, pos in enumerate(positions):
        node_t = node_type[i]
        type_name = 'switch' if node_t == 0 else 'initiator' if node_t == 1 else 'target'
        
        for blockage_idx in range(len(blockages_pos)):
            bl_pos = blockages_pos[blockage_idx]
            bl_size = blockages_size[blockage_idx]
            bl_max = bl_pos + bl_size
            
            # Check if point is inside this blockage
            if (pos[0] >= bl_pos[0] and pos[0] <= bl_max[0] and
                pos[1] >= bl_pos[1] and pos[1] <= bl_max[1]):
                violation_counts[type_name] += 1
                break  # only count once even if in multiple blockages
    
    return violation_counts
