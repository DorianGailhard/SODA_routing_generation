import torch as th
from torch.nn import Dropout, Linear, Module, ModuleList, ReLU, Sequential
from torch_scatter import scatter
from torch_geometric.nn import global_mean_pool
from torch_geometric.nn.encoding import PositionalEncoding

from .mlp import MLP


class EdgeGNNLayer(Module):
    """Edge-GNN layer: updates edge and node embeddings."""
    def __init__(self, hidden_features):
        super().__init__()
        self.edge_mlp = Sequential(
            Linear(2 * hidden_features, hidden_features),
            ReLU(),
            Linear(hidden_features, hidden_features),
        )
        self.node_mlp = Sequential(
            Linear(hidden_features, hidden_features),
            ReLU(),
            Linear(hidden_features, hidden_features),
        )

    def forward(self, x, edge_index, edge_attr):
        row, col = edge_index
        # Update edges from nodes
        edge_input = th.cat([x[row], x[col]], dim=-1)
        edge_attr = self.edge_mlp(edge_input)
        # Update nodes from edges
        agg = scatter(edge_attr, row, dim=0, dim_size=x.size(0), reduce='mean')
        x = self.node_mlp(agg)
        return x, edge_attr


class GRLCritic(Module):
    """Google-style critic preserving your inputs."""
    def __init__(
        self,
        init_in_features, target_in_features, switch_in_features,
        emb_features, hidden_features,
        num_gnn_layers, dropout=0.0
    ):
        super().__init__()

        # Node embeddings
        self.init_pos_layer = Linear(init_in_features, emb_features)
        self.target_pos_layer = Linear(target_in_features, emb_features)
        self.switch_pos_layer = Linear(switch_in_features, emb_features)
        self.route_id_emb_layer = PositionalEncoding(emb_features, base_freq=1e-4)
        self.state_condition = Linear(1, 2 * emb_features)

        # Node type MLPs
        self.init_in_mlp = MLP(2 * emb_features, [hidden_features, hidden_features])
        self.target_in_mlp = MLP(2 * emb_features, [hidden_features, hidden_features])
        self.switch_in_mlp = MLP(2 * emb_features, [hidden_features, hidden_features])
        self.route_node_in_mlp = MLP(2 * emb_features, [hidden_features, hidden_features])

        # Edge MLP
        self.edge_in_mlp = MLP(4 * emb_features, [hidden_features, hidden_features])
        self.edge_to_predict_in_mlp = MLP(4 * emb_features, [hidden_features, hidden_features])

        # Edge-GNN layers
        self.edge_gnn_layers = ModuleList([EdgeGNNLayer(hidden_features) for _ in range(num_gnn_layers)])

        # Critic MLP head
        self.value_head = MLP(2 * hidden_features, [256, 128], 1)

        self.dropout = Dropout(dropout)
        self.hidden_features = hidden_features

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
        state
    ):
        n = node_type.size(0)
        
        # --- Node embeddings ---
        init_pos_emb = self.init_pos_layer(init_positions)
        target_pos_emb = self.target_pos_layer(target_positions)
        gamma_beta = self.state_condition(state)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        switch_pos_emb = gamma * self.switch_pos_layer(switch_positions) + beta
        route_id_emb = self.route_id_emb_layer(route_id)

        x = th.zeros(node_emb.size(0), self.hidden_features, device=node_emb.device)
        x[node_type == 1] = self.init_in_mlp(th.cat([init_pos_emb, node_emb[node_type==1]], dim=-1))
        x[node_type == 2] = self.target_in_mlp(th.cat([target_pos_emb, node_emb[node_type==2]], dim=-1))
        x[node_type == 0] = self.switch_in_mlp(th.cat([switch_pos_emb, node_emb[node_type==0]], dim=-1))
        x[node_type == 3] = self.route_node_in_mlp(th.cat([route_id_emb[node_type==3], node_emb[node_type==3]], dim=-1))

        # --- Edge embeddings ---
        edge_attr = th.cat([
            node_emb[edge_index[0]],
            node_emb[edge_index[1]],
            route_id_emb[edge_index[0]],
            route_id_emb[edge_index[1]]
        ], dim=-1)
        edge_attr = self.edge_in_mlp(edge_attr)

        if edge_index_to_predict.size(1) > 0:
            edge_attr_to_predict = th.cat([
                node_emb[edge_index_to_predict[0]],
                node_emb[edge_index_to_predict[1]],
                route_id_emb[edge_index_to_predict[0]],
                route_id_emb[edge_index_to_predict[1]]
            ], dim=-1)
            edge_attr_to_predict = self.edge_to_predict_in_mlp(edge_attr_to_predict)
            # replace edges to predict
            edge_index_to_num = -th.ones(n*n, dtype=th.int, device=edge_attr.device)
            edge_index_to_num[edge_index[0]*n + edge_index[1]] = th.arange(edge_index.size(1), dtype=th.int, device=edge_attr.device)
            
            edge_attr[edge_index_to_num[edge_index_to_predict[0]*n + edge_index_to_predict[1]]] = edge_attr_to_predict

        # --- Edge-GNN layers ---
        for layer in self.edge_gnn_layers:
            x, edge_attr = layer(x, edge_index, edge_attr)

        # --- Graph-level representation ---
        global_emb = global_mean_pool(x, batch)
        switch_mask = (node_type == 0)
        switch_emb = global_mean_pool(x[switch_mask], batch[switch_mask])
        graph_repr = th.cat([global_emb, switch_emb], dim=-1)

        # --- Critic output ---
        value_per_graph = self.value_head(graph_repr)
        return value_per_graph
