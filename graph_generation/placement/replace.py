import torch
import torch.nn.functional as F
from torch.optim import Adam

class RePlAce:
    def __init__(self, grid_size=(100, 100), lr=0.1, steps=1000, sigma=5.0, 
                 density_weight=1.0, wire_weight=0.1, device='cpu'):
        self.grid_size = grid_size
        self.lr = lr
        self.steps = steps
        self.sigma = sigma
        self.density_weight = density_weight
        self.wire_weight = wire_weight
        self.device = device
    
    def compute_density(self, positions, blockages_pos, blockages_size):
        density = torch.zeros(self.grid_size, device=self.device)

        # Convert positions to grid coordinates
        grid_pos = positions.round().long()
        valid_mask = ((grid_pos >= 0) & (grid_pos < torch.tensor(self.grid_size, device=self.device))).all(dim=1)
        valid_pos = grid_pos[valid_mask]
        
        # Accumulate density
        density.index_put_(
            (valid_pos[:, 0], valid_pos[:, 1]),
            torch.ones(valid_pos.shape[0], device=self.device),
            accumulate=True
        )

        # Apply Gaussian smoothing using convolution
        if self.sigma > 0:
            kernel_size = int(2 * self.sigma) + 1
            kernel = self.gaussian_kernel(kernel_size, self.sigma).to(self.device)
            density = F.conv2d(density.unsqueeze(0).unsqueeze(0), kernel, padding=kernel_size // 2).squeeze()

        # Apply blockage penalty
        for pos, size in zip(blockages_pos, blockages_size):
            x, y = int(pos[0]), int(pos[1])
            w, h = int(size[0]), int(size[1])
            density[x:x + w, y:y + h] += 100.0

        return density

    def gaussian_kernel(self, size, sigma):
        coords = torch.arange(size, dtype=torch.float32) - size // 2
        g = torch.exp(-0.5 * (coords / sigma) ** 2)
        kernel = g[:, None] * g[None, :]
        kernel /= kernel.sum()
        return kernel.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, size, size)

    def compute_wirelength(self, positions, edge_index):
        if edge_index.shape[1] == 0:
            return torch.tensor(0.0, device=self.device)

        src, dst = positions[edge_index[0]], positions[edge_index[1]]
        return torch.sum(torch.abs(src - dst))

    def avoid_blockages(self, positions, blockages_pos, blockages_size):
        for i, pos in enumerate(positions):
            for b_pos, b_size in zip(blockages_pos, blockages_size):
                bx, by = b_pos
                bw, bh = b_size
                if bx <= pos[0] <= bx + bw and by <= pos[1] <= by + bh:
                    # Push away from blockage
                    direction = (pos - torch.tensor([bx + bw / 2, by + bh / 2], device=self.device)).sign()
                    positions[i] += direction * 2  # Small push
        return torch.clamp(positions, 0, torch.tensor(self.grid_size, device=self.device) - 1)

    def __call__(self, edge_index, node_type, blockages_pos, blockages_size):
        switch_mask = node_type == 0
        switch_positions = torch.rand((switch_mask.sum(), 2), device=self.device) * \
                           torch.tensor(self.grid_size, device=self.device)
        switch_positions.requires_grad = True

        optimizer = Adam([switch_positions], lr=self.lr)
        best_positions, best_loss = None, float('inf')

        # Remap edges
        switch_indices = torch.where(switch_mask)[0]
        switch_map = {orig_idx.item(): new_idx for new_idx, orig_idx in enumerate(switch_indices)}
        remapped_edges = torch.stack([torch.tensor([switch_map[i.item()] for i in edge_index[0]]),
                                      torch.tensor([switch_map[i.item()] for i in edge_index[1]])], dim=0)

        for step in range(self.steps):
            optimizer.zero_grad()
            
            density = self.compute_density(switch_positions, blockages_pos, blockages_size)
            density_cost = torch.sum(density * density)
            wire_cost = self.compute_wirelength(switch_positions, remapped_edges)
            loss = self.density_weight * density_cost + self.wire_weight * wire_cost
            
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                switch_positions.data = self.avoid_blockages(switch_positions, blockages_pos, blockages_size)

                if loss.item() < best_loss:
                    best_loss = loss.item()
                    best_positions = switch_positions.clone()

        return best_positions