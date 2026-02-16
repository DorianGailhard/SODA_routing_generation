import torch as th
import torch.nn as nn
from torch.nn import Dropout, Linear, Module, ModuleList
from torch_geometric.typing import SparseTensor
from torch_scatter import scatter
from torch_geometric.nn.encoding import PositionalEncoding

from .mlp import MLP


class PPGN_actor(Module):
    """Our proposed SparsePPGN model.

    Operates on a sparse graph representation.
    """

    def __init__(
        self,
        init_in_features: int,
        target_in_features: int,
        switch_in_features: int,
        switch_out_features: int,
        edge_out_features: int,
        emb_features: int,
        hidden_features: int,
        ppgn_features: int,
        num_layers: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        # Embedding layers
        self.init_pos_layer = Linear(init_in_features, emb_features)
        self.target_pos_layer = Linear(target_in_features, emb_features)
        
        self.route_id_emb_layer = PositionalEncoding(emb_features, base_freq=1e-4)
        self.state_condition = Linear(1, 2 * emb_features)
        self.switch_pos_layer = Linear(switch_in_features, emb_features)
        
        # In layers
        self.init_in_mlp = MLP(2 * emb_features, [hidden_features, hidden_features])
        self.target_in_mlp = MLP(2 * emb_features, [hidden_features, hidden_features])
        self.switch_in_mlp = MLP(2 * emb_features, [hidden_features, hidden_features])
        self.route_node_in_mlp = MLP(2 * emb_features, [hidden_features, hidden_features])
        self.edge_in_mlp = MLP(4 * emb_features + 2, [hidden_features, hidden_features])
        self.edge_to_predict_in_mlp = MLP(4 * emb_features + 2, [hidden_features, hidden_features])

        # GNN layers
        self.sparse_ppgn_layers = ModuleList(
            [SparsePPGNLayer(hidden_features, ppgn_features) for _ in range(num_layers)]
        )
        
        # Out layers        
        self.switch_out_layer = Linear((num_layers + 1) * hidden_features, switch_out_features)
        self.edge_out_layer = Linear((num_layers + 1) * hidden_features, edge_out_features)
        
        nn.init.normal_(self.switch_out_layer.weight, std=0.01)
        nn.init.zeros_(self.switch_out_layer.bias)
        
        nn.init.normal_(self.edge_out_layer.weight, std=0.01)
        nn.init.zeros_(self.edge_out_layer.bias)

        # Dropout
        self.dropout = Dropout(dropout)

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
        # Embedding
        init_pos_emb = self.init_pos_layer(init_positions)
        target_pos_emb = self.target_pos_layer(target_positions)
        
        # FiLM layer for conditioning on state (-1 for one child, 1 for the other and 0 for unexpanded switches)
        gamma_beta = self.state_condition(state)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        switch_pos_emb = gamma * self.switch_pos_layer(switch_positions) + beta
        
        # Positional encoding for route ids
        route_id_emb = self.route_id_emb_layer(route_id)
        
        # Input
        # Initiators
        x_init = [
            init_pos_emb,
            node_emb[node_type==1]
        ]
        x_init = th.cat(x_init, dim=-1)
            
        x_init = self.dropout(x_init)
        x_init = self.init_in_mlp(x_init)
        
        # Targets
        x_target = [
            target_pos_emb,
            node_emb[node_type==2]
        ]
        
        x_target = th.cat(x_target, dim=-1)
            
        x_target = self.dropout(x_target)
        x_target = self.target_in_mlp(x_target)
        
        # Switches
        x_switch = [
            switch_pos_emb,
            node_emb[node_type==0]
        ]
        
        x_switch = th.cat(x_switch, dim=-1)
            
        x_switch = self.dropout(x_switch)
        x_switch = self.switch_in_mlp(x_switch)
        
        # Route nodes
        x_route_node = [
            route_id_emb[node_type==3],
            node_emb[node_type==3]
        ]
        
        x_route_node = th.cat(x_route_node, dim=-1)
            
        x_route_node = self.dropout(x_route_node)
        x_route_node = self.route_node_in_mlp(x_route_node)
        
        
        # Edges
        # Original edges
        num_orig_edges = edge_index.size(1)
        true_direction_feature = th.tensor([1.0, 0.0], device=node_emb.device).unsqueeze(0).repeat(num_orig_edges, 1)
        
        x_edge_orig = [
            node_emb[edge_index[0]],
            node_emb[edge_index[1]],
            route_id_emb[edge_index[0]],
            route_id_emb[edge_index[1]],
            true_direction_feature
        ]
        
        x_edge_orig = th.cat(x_edge_orig, dim=-1)
        
        # Symmetric edges
        edge_index_rev = th.stack(
            [edge_index[1], edge_index[0]], dim=0
        )
        
        # Filter out reverse edges that already exist
        num_nodes = node_emb.size(0)
        
        orig_ids = edge_index[0] * num_nodes + edge_index[1]
        rev_ids  = edge_index_rev[0] * num_nodes + edge_index_rev[1]
        
        keep_mask = ~th.isin(rev_ids, orig_ids)
        edge_index_rev = edge_index_rev[:, keep_mask]
        
        x_edge_rev = [
            node_emb[edge_index_rev[0]],
            node_emb[edge_index_rev[1]],
            route_id_emb[edge_index_rev[0]],
            route_id_emb[edge_index_rev[1]],
            1 - true_direction_feature[keep_mask, :] # Highlight that this edge is not in the true direction
        ]
        
        x_edge_rev = th.cat(x_edge_rev, dim=-1)
        
        x_edge = th.cat([x_edge_orig, x_edge_rev], dim=0)
        x_edge = self.dropout(x_edge)
        x_edge = self.edge_in_mlp(x_edge)
        
        # !!!! Edges to predict found a bit below !!!!

        # construct triangle_index
        # the indexed elements are the edges of the triangles (including self-loops)
        # for each triangle (a, b, c) the message x[a] * x[b] is sent to x[c]
        # a = (s,u), b = (u,v), c = (v,t)
        # add self-loops and symmetric edges
        self_loop_index = th.arange(node_emb.size(0), device=node_emb.device)[
            None, :
        ].expand(2, -1)
        edge_index_ext = th.cat([self_loop_index, edge_index, edge_index_rev], dim=1)
        
        x = th.zeros(node_emb.size(0), x_init.size(1), device=x_init.device)

        # Change the indices so they correspond to the indices of the graph
        x[node_type == 0] = x_switch
        x[node_type == 1] = x_init
        x[node_type == 2] = x_target
        x[node_type == 3] = x_route_node
        x = th.cat([x, x_edge], dim=0)

        n = node_emb.size(0)
        edge_id = edge_index_ext[0] * n + edge_index_ext[1]
        edge_id_to_edge_num = th.full((n * n,), -1, dtype=th.long, device=x.device)
        edge_id_to_edge_num[edge_id] = th.arange(edge_id.size(0), device=x.device)
        
        # Edges to predict
        # Replace edge embedding with a special embedding when the edge needs to be predicted (not very clean, but don't know how to do it else)
        # Original edges
        num_orig_edges = edge_index_to_predict.size(1)
        true_direction_feature = th.tensor([1.0, 0.0], device=node_emb.device).unsqueeze(0).repeat(num_orig_edges, 1)
        
        x_edge_to_predict_orig = [
            node_emb[edge_index_to_predict[0]],
            node_emb[edge_index_to_predict[1]],
            route_id_emb[edge_index_to_predict[0]],
            route_id_emb[edge_index_to_predict[1]],
            true_direction_feature
        ]
        
        x_edge_to_predict_orig = th.cat(x_edge_to_predict_orig, dim=-1)
        
        # Symmetric edges
        # Build reverse edges
        edge_index_to_predict_rev = th.stack(
            [edge_index_to_predict[1], edge_index_to_predict[0]], dim=0
        )
        
        # Filter out reverse edges that already exist
        num_nodes = node_emb.size(0)
        
        orig_ids = edge_index_to_predict[0] * num_nodes + edge_index_to_predict[1]
        rev_ids  = edge_index_to_predict_rev[0] * num_nodes + edge_index_to_predict_rev[1]
        
        keep_mask = ~th.isin(rev_ids, orig_ids)
        edge_index_to_predict_rev = edge_index_to_predict_rev[:, keep_mask]
        
        x_edge_to_predict_rev = [
            node_emb[edge_index_to_predict_rev[0]],
            node_emb[edge_index_to_predict_rev[1]],
            route_id_emb[edge_index_to_predict_rev[0]],
            route_id_emb[edge_index_to_predict_rev[1]],
            1 - true_direction_feature[keep_mask, :] # Highlight that this edge is not in the true direction
        ]
        
        x_edge_to_predict_rev = th.cat(x_edge_to_predict_rev, dim=-1)
                
        x_edge_to_predict = th.cat([x_edge_to_predict_orig, x_edge_to_predict_rev], dim=0)
        x_edge_to_predict = self.dropout(x_edge_to_predict)
        x_edge_to_predict = self.edge_to_predict_in_mlp(x_edge_to_predict)
        
        
        edge_index_to_predict_full = th.cat([edge_index_to_predict, edge_index_to_predict_rev], dim=1)
        x[edge_id_to_edge_num[edge_index_to_predict_full[0] * n + edge_index_to_predict_full[1]]] = x_edge_to_predict
        

        rowptr, col = SparseTensor.from_edge_index(
            edge_index_ext, sparse_sizes=(n, n)
        ).csr()[:2]
        out_degrees = rowptr[1:] - rowptr[:-1]
        two_hop = edge_index_ext.repeat_interleave(
            out_degrees[edge_index_ext[1]], dim=1
        )
        offsets = th.arange(two_hop.size(1), device=x.device) - (
            (
                th.cat(
                    [
                        th.zeros_like(out_degrees[0])[None],
                        out_degrees[edge_index_ext[1, :-1]],
                    ]
                )
            ).cumsum(0)
        ).repeat_interleave(out_degrees[edge_index_ext[1]], dim=0)
        two_hop = th.cat([two_hop, col[rowptr[two_hop[1]] + offsets][None]])
        triangles = two_hop[:, edge_id_to_edge_num[two_hop[0] * n + two_hop[2]] >= 0]
        triangle_index = th.stack(
            [
                edge_id_to_edge_num[triangles[0] * n + triangles[1]],
                edge_id_to_edge_num[triangles[1] * n + triangles[2]],
                edge_id_to_edge_num[triangles[0] * n + triangles[2]],
            ]
        )

        # Layers
        num_messages = scatter(
            th.ones(triangle_index.size(1), device=x.device), triangle_index[2], dim=0
        )
        norm_factor = 1.0 / num_messages.sqrt()
        skip = [x]
        for layer in self.sparse_ppgn_layers:
            x = layer(x, triangle_index, norm_factor)
            skip.append(x)
            
        # Skip layer
        x = th.cat(skip, dim=-1)
        x = self.dropout(x)

        # Out layers
        out_switch = self.switch_out_layer(x[:n][node_type == 0])
        
        if edge_index_to_predict.size(1) > 0:
            out_edge = self.edge_out_layer(x[edge_id_to_edge_num[edge_index_to_predict[0] * n + edge_index_to_predict[1]]])
        else:
            out_edge = th.empty((0, 1), device=x.device)
            
        return out_switch, out_edge


class SparsePPGNLayer(Module):
    def __init__(self, hidden_features, ppgn_features):
        super().__init__()

        self.mlp1 = MLP(
            in_features=hidden_features,
            hidden_features=[hidden_features, ppgn_features],
        )
        self.mlp2 = MLP(
            in_features=hidden_features,
            hidden_features=[hidden_features, ppgn_features],
        )
        self.mlp3 = MLP(
            in_features=hidden_features + ppgn_features,
            hidden_features=[hidden_features, hidden_features],
        )

    def forward(self, x, triangle_index, norm_factor):
        m1 = self.mlp1(x)
        m2 = self.mlp2(x)

        m = scatter(
            m1[triangle_index[0]] * m2[triangle_index[1]], triangle_index[2], dim=0
        )
        m = m * norm_factor[:, None]

        x = self.mlp3(th.cat([x, m], dim=-1))
        return x