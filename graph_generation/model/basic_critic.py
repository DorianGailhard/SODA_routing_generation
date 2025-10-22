import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool, global_max_pool
from torch_geometric.nn.inits import reset

class BasicCritic(nn.Module):
    """
    Critic designed for large graphs:
    - GINConv backbone
    - Lightweight per-node gating + mean+max pooling
    - Positional encoder + type embedding
    - LayerNorm + residual connections
    """

    def __init__(
        self,
        node_emb_dim: int,
        hidden_dim: int = 256,
        pos_dim: int = 2,
        n_node_types: int = 4,
        value_scale: float = 1.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.node_emb_dim = node_emb_dim
        self.hidden_dim = hidden_dim
        self.pos_dim = pos_dim
        self.n_node_types = n_node_types
        self.value_scale = value_scale
        self.dropout = dropout

        # --- GIN backbone ---
        def make_gin_mlp(in_dim, out_dim):
            return nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
                nn.ReLU()
            )

        self.conv1 = GINConv(make_gin_mlp(node_emb_dim, hidden_dim))
        self.conv2 = GINConv(make_gin_mlp(hidden_dim, hidden_dim))

        # Optional extra conv for deeper networks (comment/uncomment as needed)
        # self.conv3 = GINConv(make_gin_mlp(hidden_dim, hidden_dim))

        # --- Positional encoder + type embedding ---
        # Shared MLP from (pos_dim) -> hidden_dim
        self.pos_encoder = nn.Sequential(
            nn.Linear(pos_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.type_emb = nn.Embedding(n_node_types, hidden_dim)

        # --- Node-level gating (lightweight) ---
        # single linear to scalar then sigmoid; multiplied to x -> additive effect
        self.node_gate = nn.Linear(hidden_dim, 1)

        # --- Feature MLP after concatenating GNN output and pos encoding ---
        # We concat: [gnn_x, pos_enc] -> 2*hidden_dim
        self.feature_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        )

        # Residual projection if needed
        self.res_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- Global pooling: mean + max (cheap and effective) ---
        # We'll compute gated_x = x * sigmoid(gate)
        # then mean_pool and max_pool and concat them: [mean || max] -> 2*hidden_dim

        # --- Value head ---
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1)
        )

    def _reset_parameters(self):
        # Reset GIN conv internal MLPs (uses torch_geometric defaults)
        try:
            reset(self.conv1)
            reset(self.conv2)
        except Exception:
            pass
        # simple resets
        nn.init.xavier_uniform_(self.node_gate.weight)
        if self.node_gate.bias is not None:
            nn.init.constant_(self.node_gate.bias, 0.0)

    def forward(
        self,
        edge_index,
        edge_index_to_predict,
        batch,
        node_type,
        route_id,
        init_positions,
        target_positions,
        switch_positions,
        node_emb,
    ):
        """
        Args:
            edge_index: LongTensor [2, E]
            edge_index_to_predict : LongTensor [2, E] (not used)
            batch: LongTensor [N] mapping nodes to graph idx
            node_type: LongTensor [N] in {0,1,2}
            init_positions, target_positions, switch_positions: FloatTensor [N, pos_dim]
                Each should have values meaningful only on nodes of the corresponding type.
                For nodes of other types, you may pass zeros or a default value.
            node_emb: FloatTensor [N, node_emb_dim]
        Returns:
            value: FloatTensor [num_graphs, 1]
        """
        node_type = node_type.long()
        
        # --- GNN encoding ---
        x = F.relu(self.conv1(node_emb, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        # x = F.relu(self.conv3(x, edge_index))  # optional extra layer

        # --- Positional encoding: shared encoder + type embedding ---
        # Build per-node pos input by selecting the right position tensor according to node_type
        # To keep compiled graph friendly we compute all and then mask
        pos_init = self.pos_encoder(init_positions)
        pos_target = self.pos_encoder(target_positions)
        pos_switch = self.pos_encoder(switch_positions)

        # Compose pos_enc via masking: this avoids Python loops
        # node_type == 0 -> switch, 1 -> init, 2 -> target (match your original mapping)
        pos_enc = torch.zeros((node_type.size(0), *pos_init.shape[1:]), device=pos_init.device)
        
        pos_enc[node_type == 0] = pos_switch
        pos_enc[node_type == 1] = pos_init
        pos_enc[node_type == 2] = pos_target

        # Add type embedding
        pos_enc = pos_enc + self.type_emb(node_type)

        # --- Combine GNN features and pos encodings ---
        concat = torch.cat([x, pos_enc], dim=-1)         # [N, 2*hidden_dim]
        feat = self.feature_mlp(concat)                  # [N, hidden_dim]

        # Residual (projected)
        res = self.res_proj(concat)
        feat = feat + res
        feat = F.relu(feat)

        # --- Lightweight gating ---
        gate_logits = self.node_gate(feat).squeeze(-1)   # [N]
        gate = torch.sigmoid(gate_logits).unsqueeze(-1)  # [N,1]
        gated_feat = feat * gate                         # [N, hidden_dim]

        # --- Cheap global pooling: mean + max ---
        mean_pool = global_mean_pool(gated_feat, batch)  # [num_graphs, hidden_dim]
        max_pool = global_max_pool(gated_feat, batch)    # [num_graphs, hidden_dim]

        graph_repr = torch.cat([mean_pool, max_pool], dim=-1)  # [num_graphs, 2*hidden_dim]

        # --- Value head ---
        value = self.value_head(graph_repr)               # [num_graphs, 1]
        if self.value_scale != 1.0:
            value = torch.tanh(value) * self.value_scale
        return value
