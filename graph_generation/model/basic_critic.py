import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool

class BasicCritic(nn.Module):
    def __init__(self, node_emb_dim, hidden_dim):
        super(BasicCritic, self).__init__()
        self.node_emb_dim = node_emb_dim
        self.hidden_dim = hidden_dim

        # GNN layers
        self.conv1 = GCNConv(node_emb_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Position encoding
        self.pos_encoder = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Combine node features and positional encodings
        self.feature_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )

        # Readout MLP
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(
        self,
        edge_index,
        edge_index_to_predict,
        batch,
        node_type,
        init_positions,
        target_positions,
        switch_positions,
        node_emb,
    ):
        # Initial GNN encoding
        x = F.relu(self.conv1(node_emb, edge_index))
        x = F.relu(self.conv2(x, edge_index))

        # Position embedding based on node type
        pos_encoding = torch.zeros_like(x)

        pos_encoding[node_type == 0] = self.pos_encoder(switch_positions)
        pos_encoding[node_type == 1] = self.pos_encoder(init_positions)
        pos_encoding[node_type == 2] = self.pos_encoder(target_positions)

        # Combine GNN and position
        x = self.feature_mlp(torch.cat([x, pos_encoding], dim=-1))

        # Optional: pool per node, edge, or global depending on your critic goal
        # Here, we do a mean pooling per graph in the batch
        graph_repr = global_mean_pool(x, batch)

        # Predict scalar value per graph
        value = self.value_head(graph_repr)
        
        return value
