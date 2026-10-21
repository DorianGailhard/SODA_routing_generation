"""Reusable MLPs, weighted graph pooling, and directed message passing."""

import torch as th
import torch.nn as nn
from torch.nn import Dropout, LayerNorm, Linear, Module, ModuleList
from torch_scatter import scatter


# ===========================================================================
# Layers
# ===========================================================================

class MLP(Module):
    """Layer-normalized ReLU MLP with an optional output projection."""

    def __init__(
        self,
        in_features: int,
        hidden_features: list[int],
        out_features: int | None = None,
        bias: bool = True,
        norm_layer=LayerNorm,
    ):
        super().__init__()
        lin_layers = []
        norm_layers = []
        current_features = in_features
        for hidden_dim in hidden_features:
            lin_layers.append(Linear(current_features, hidden_dim, bias=bias))
            norm_layers.append(norm_layer(hidden_dim))
            current_features = hidden_dim

        self.out_layer = (
            Linear(current_features, out_features, bias=bias)
            if out_features is not None
            else None
        )
        self.lin_layers = ModuleList(lin_layers)
        self.norm_layers = ModuleList(norm_layers)


    def forward(self, x):
        for linear, norm in zip(self.lin_layers, self.norm_layers):
            x = th.relu(norm(linear(x)))
        return self.out_layer(x) if self.out_layer is not None else x



class AttentionPool(Module):
    """Read a weighted node set with learned attention queries."""

    def __init__(self, features: int, n_queries: int = 4):
        super().__init__()
        self.scale = features**-0.5
        self.queries = nn.Parameter(th.empty(n_queries, features))
        self.key = Linear(features, features, bias=False)
        self.value = Linear(features, features, bias=False)
        self.norm = LayerNorm(features)
        nn.init.normal_(self.queries, std=self.scale)


    def forward(self, x, batch, n_graphs, token_weight=None):
        scores = self.key(x) @ self.queries.T * self.scale
        if token_weight is None:
            token_weight = scores.new_ones(scores.size(0))
        live_token = token_weight > 0
        scores = th.where(live_token[:, None], scores, -th.inf)
        score_max = scatter(
            scores,
            batch,
            dim=0,
            dim_size=n_graphs,
            reduce="max",
        )
        weights = (scores - score_max[batch]).exp() * token_weight[:, None]
        normalizer = scatter(
            weights,
            batch,
            dim=0,
            dim_size=n_graphs,
            reduce="sum",
        ).clamp_min(1e-12)
        weights = weights / normalizer[batch]

        values = self.value(x)
        # Pool each query separately to bound the node-feature temporary.
        pooled = th.stack(
            [
                scatter(
                    weights[:, query : query + 1] * values,
                    batch,
                    dim=0,
                    dim_size=n_graphs,
                    reduce="sum",
                )
                for query in range(self.queries.size(0))
            ],
            dim=1,
        )
        return self.norm(pooled + self.queries.unsqueeze(0))



class MessagePassingLayer(Module):
    """Update nodes from separately weighted incoming and outgoing messages."""

    def __init__(self, hidden_features, dropout):
        super().__init__()
        self.src_msg = MLP(2 * hidden_features, [hidden_features], hidden_features)
        self.dst_msg = MLP(2 * hidden_features, [hidden_features], hidden_features)
        self.update = MLP(3 * hidden_features, [hidden_features], hidden_features)
        self.dropout = Dropout(dropout)


    def forward(self, nodes, edge_index, edges, source_weights, target_weights):
        sources, targets = edge_index
        source_messages = self.src_msg(th.cat([nodes[sources], edges], dim=-1))
        target_messages = self.dst_msg(th.cat([nodes[targets], edges], dim=-1))
        source_messages = source_messages * source_weights.unsqueeze(-1)
        target_messages = target_messages * target_weights.unsqueeze(-1)
        incoming = scatter(source_messages, targets, dim=0, dim_size=nodes.size(0))
        outgoing = scatter(target_messages, sources, dim=0, dim_size=nodes.size(0))
        update = self.update(th.cat([nodes, incoming, outgoing], dim=-1))
        return nodes + self.dropout(update)
