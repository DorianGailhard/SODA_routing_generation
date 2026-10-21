"""Routing policy-value model with graph and floorplan features."""

import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Dropout, Linear, Module, ModuleList
from torch_scatter import scatter

from routing_search.models.layers import MLP, AttentionPool, MessagePassingLayer
from routing_search.models.popart import PopArtLinear

from .floorplan_encoder import FloorplanEncoder
from .outputs import PolicyScores


# ===========================================================================
# Routing policy-value model
# ===========================================================================

class RoutingModel(Module):
    """Encode routing graphs and predict switch, placement, route, and value scores."""

    # These tensors encode instance identities or task-specific value statistics.
    # Keep them freshly initialized when transferring shared routing knowledge.
    instance_specific_parameter_prefixes = (
        "init_id_emb_layer.",
        "target_id_emb_layer.",
        "route_id_emb_layer.",
        "value_head.out_layer.",
    )

    def __init__(
        self,
        init_in_features: int,
        target_in_features: int,
        switch_in_features: int,
        emb_features: int,
        hidden_features: int,
        value_hidden_features: int,
        num_layers: int,
        dropout: float,
        num_routes: int,
        num_init: int,
        num_target: int,
        floorplan_image_channels: int = 2,
        num_value_tasks: int = 1,
        num_value_outputs: int = 1,
        popart_decay_per_collection: float = 0.95,
        popart_min_std: float = 1e-3,
    ):
        super().__init__()
        self.hidden_features = hidden_features
        self.num_value_outputs = int(num_value_outputs)

        self.mode_emb_layer = nn.Embedding(4, emb_features)
        self.init_pos_emb_layer = Linear(init_in_features, emb_features)
        self.target_pos_emb_layer = Linear(target_in_features, emb_features)
        self.init_id_emb_layer = nn.Embedding(num_init, emb_features)
        self.target_id_emb_layer = nn.Embedding(num_target, emb_features)
        self.route_id_emb_layer = nn.Embedding(num_routes, emb_features)

        self.floorplan_encoder = FloorplanEncoder(
            floorplan_image_channels,
            emb_features,
            hidden_features,
        )
        self.floorplan_node_condition = Linear(
            hidden_features,
            2 * hidden_features,
        )
        self.floorplan_candidate_condition = MLP(
            emb_features,
            [hidden_features],
            hidden_features,
        )

        self.switch_pos_emb_layer = Linear(switch_in_features, emb_features)
        self.active_switch_condition = Linear(1, 2 * emb_features)
        self.wirelength_emb_layer = Linear(1, emb_features)
        self.routelength_per_route_emb_layer = Linear(1, emb_features)
        self.distance_emb_layer = Linear(1, emb_features)
        self.bundle_count_emb_layer = Linear(1, emb_features)

        self.init_in_mlp = MLP(3 * emb_features, [hidden_features, hidden_features])
        self.target_in_mlp = MLP(3 * emb_features, [hidden_features, hidden_features])
        self.switch_in_mlp = MLP(3 * emb_features, [hidden_features, hidden_features])
        self.route_member_in_mlp = MLP(
            6 * emb_features,
            [hidden_features, hidden_features],
            hidden_features,
        )
        self.route_node_in_mlp = MLP(
            3 * emb_features + 2 * hidden_features,
            [hidden_features, hidden_features],
        )
        self.edge_in_mlp = MLP(3 * emb_features, [hidden_features, hidden_features])

        self.layers = ModuleList(
            [MessagePassingLayer(hidden_features, dropout) for _ in range(num_layers)]
        )
        skip_features = (num_layers + 1) * hidden_features

        self.switch_out_layer = MLP(
            skip_features,
            [hidden_features],
            1,
        )
        self.placement_query = Linear(skip_features, hidden_features)
        self.placement_candidate = MLP(
            2,
            [hidden_features],
            hidden_features,
        )
        self.placement_geometry_weights = Linear(skip_features, 4)
        self.placement_scale = hidden_features**-0.5

        self.route_choice_layer = MLP(
            4 * skip_features + hidden_features,
            [hidden_features, hidden_features],
            1,
        )
        self.value_pool = AttentionPool(hidden_features)
        self.value_head = MLP(
            hidden_features * 4,
            [value_hidden_features, value_hidden_features],
            num_value_tasks * self.num_value_outputs,
        )
        self.value_head.out_layer = PopArtLinear(
            value_hidden_features,
            out_features=num_value_tasks * self.num_value_outputs,
            outputs_per_task=self.num_value_outputs,
            decay_per_collection=popart_decay_per_collection,
            min_std=popart_min_std,
        )
        self.dropout = Dropout(dropout)
        self._floorplan_cache = None


    # ===========================================================================
    # Hierarchical policy and critic evaluation
    # ===========================================================================

    def forward(
        self,
        mode,
        instance_id,
        edge_index,
        member_ptr,
        bundle_route_ids,
        route_candidate_nodes,
        pending_route_ids,
        batch_routes,
        batch,
        node_type,
        init_target_pairs,
        init_positions,
        target_positions,
        init_position_ids,
        target_position_ids,
        route_counts,
        switch_positions,
        switch_position_ids,
        floorplan_images,
        candidate_positions,
        candidate_image_coords,
        placement_distances,
        active_switch,
        wirelength,
        routelength_per_route,
    ):
        # =======================================================================
        # Static floorplan and terminal features
        # =======================================================================

        if th.is_inference_mode_enabled():
            (
                floorplan_spatial,
                floorplan_global,
                cached_candidate_keys,
            ) = self._prepare_floorplan_features(
                floorplan_images, candidate_positions, candidate_image_coords
            )
        else:
            # Training needs fresh features connected to the current autograd graph.
            self._floorplan_cache = None
            floorplan_spatial, floorplan_global = self.floorplan_encoder(
                floorplan_images
            )
            cached_candidate_keys = None

        mode_emb = self.mode_emb_layer(mode)
        init_id_emb = self.init_id_emb_layer.weight
        target_id_emb = self.target_id_emb_layer.weight
        route_id_emb = self.route_id_emb_layer.weight
        wirelength_emb = self.wirelength_emb_layer(wirelength.unsqueeze(-1))
        route_length_emb = self.routelength_per_route_emb_layer(
            routelength_per_route.unsqueeze(-1)
        )

        is_switch = node_type == 0
        is_init = node_type == 1
        is_target = node_type == 2
        is_route_node = node_type == 3
        n_nodes = node_type.size(0)
        n_graphs = mode.size(0)
        max_routes = routelength_per_route.size(1)
        candidate_grid_size = candidate_positions.size(1)


        def local_indices(nodes):
            graph = batch[nodes]
            counts = th.bincount(graph, minlength=n_graphs)
            ptr = th.cat([counts.new_zeros(1), counts.cumsum(0)])
            local = th.arange(nodes.numel(), device=node_type.device)
            local -= th.repeat_interleave(ptr[:-1], counts, output_size=nodes.numel())
            return graph, local

        init_nodes = is_init.nonzero(as_tuple=True)[0]
        target_nodes = is_target.nonzero(as_tuple=True)[0]
        init_graph, init_local = local_indices(init_nodes)
        target_graph, target_local = local_indices(target_nodes)
        init_instance = instance_id[init_graph]
        target_instance = instance_id[target_graph]
        init_node_positions = init_positions[init_instance, init_local]
        target_node_positions = target_positions[target_instance, target_local]
        init_node_pos_emb = self.init_pos_emb_layer(init_node_positions)
        target_node_pos_emb = self.target_pos_emb_layer(target_node_positions)

        pos = th.zeros(n_nodes, 2, device=batch.device)
        pos[is_switch] = switch_positions
        pos[init_nodes] = init_node_positions
        pos[target_nodes] = target_node_positions

        in_neighbor = th.zeros(n_nodes, dtype=th.long, device=node_type.device)
        out_neighbor = th.zeros(n_nodes, dtype=th.long, device=node_type.device)
        into_bundle = is_route_node[edge_index[1]]
        out_of_bundle = is_route_node[edge_index[0]]
        in_neighbor[edge_index[1][into_bundle]] = edge_index[0][into_bundle]
        out_neighbor[edge_index[0][out_of_bundle]] = edge_index[1][out_of_bundle]

        route_node_idx = is_route_node.nonzero(as_tuple=True)[0]
        n_bundles = route_node_idx.numel()
        node_to_bundle = th.full((n_nodes,), -1, dtype=th.long, device=node_type.device)
        node_to_bundle[route_node_idx] = th.arange(n_bundles, device=node_type.device)
        manhattan_dist = (
            (pos[in_neighbor[route_node_idx]] - pos[out_neighbor[route_node_idx]])
            .abs()
            .sum(-1)
        )
        manhattan_dist_emb = self.distance_emb_layer(manhattan_dist.unsqueeze(-1))

        # =======================================================================
        # Logical routes and physical segments
        # =======================================================================

        # Encode each logical route once per graph, then pool those learned
        # representations over the ragged membership of each physical segment.
        graph_pairs = init_target_pairs[instance_id]
        graph_init_positions = init_positions[instance_id]
        graph_target_positions = target_positions[instance_id]
        static_route_features = th.cat(
            [
                route_id_emb.unsqueeze(0).expand(n_graphs, -1, -1),
                init_id_emb[graph_pairs[:, :, 0]],
                target_id_emb[graph_pairs[:, :, 1]],
                self.init_pos_emb_layer(
                    th.gather(
                        graph_init_positions,
                        1,
                        graph_pairs[:, :, 0:1].expand(-1, -1, 2),
                    )
                ),
                self.target_pos_emb_layer(
                    th.gather(
                        graph_target_positions,
                        1,
                        graph_pairs[:, :, 1:2].expand(-1, -1, 2),
                    )
                ),
            ],
            dim=-1,
        )
        route_features = th.cat(
            [static_route_features, route_length_emb],
            dim=-1,
        )
        route_repr = self.route_member_in_mlp(route_features).reshape(
            n_graphs * max_routes, self.hidden_features
        )

        membership_counts = member_ptr[1:] - member_ptr[:-1]
        member_bundle = th.repeat_interleave(
            th.arange(n_bundles, device=node_type.device), membership_counts
        )
        valid_member = bundle_route_ids >= 0
        live_bundle = member_bundle[valid_member]
        live_route_ids = bundle_route_ids[valid_member]
        bundle_graph = batch[route_node_idx]
        member_key = bundle_graph[live_bundle] * max_routes + live_route_ids
        member_repr = route_repr[member_key]
        live_counts = th.bincount(live_bundle, minlength=n_bundles).to(
            member_repr.dtype
        )
        count_denom = live_counts.clamp_min(1).unsqueeze(-1)
        bundle_mean = (
            scatter(
                member_repr,
                live_bundle,
                dim=0,
                dim_size=n_bundles,
                reduce="sum",
            )
            / count_denom
        )
        bundle_max = scatter(
            member_repr,
            live_bundle,
            dim=0,
            dim_size=n_bundles,
            reduce="max",
        )
        bundle_class_mean = (
            scatter(
                route_id_emb[live_route_ids],
                live_bundle,
                dim=0,
                dim_size=n_bundles,
                reduce="sum",
            )
            / count_denom
        )
        bundle_route_count = route_counts[instance_id[bundle_graph]].clamp_min(1)
        normalized_count = (
            live_counts.log1p() / bundle_route_count.float().log1p()
        ).unsqueeze(-1)
        bundle_count_emb = self.bundle_count_emb_layer(normalized_count)

        gamma, beta = self.active_switch_condition(active_switch).chunk(2, dim=-1)
        switch_pos_emb = gamma * self.switch_pos_emb_layer(switch_positions) + beta

        # =======================================================================
        # Graph encoding and message passing
        # =======================================================================

        x = th.empty(n_nodes, self.hidden_features, device=batch.device)
        x[init_nodes] = self.init_in_mlp(
            th.cat(
                [
                    mode_emb[init_graph],
                    init_node_pos_emb,
                    init_id_emb[init_local],
                ],
                dim=-1,
            )
        )
        x[target_nodes] = self.target_in_mlp(
            th.cat(
                [
                    mode_emb[target_graph],
                    target_node_pos_emb,
                    target_id_emb[target_local],
                ],
                dim=-1,
            )
        )
        x[is_switch] = self.switch_in_mlp(
            th.cat(
                [
                    mode_emb[batch[is_switch]],
                    switch_pos_emb,
                    wirelength_emb[batch[is_switch]],
                ],
                dim=-1,
            )
        )

        x[is_route_node] = self.route_node_in_mlp(
            th.cat(
                [
                    mode_emb[batch[is_route_node]],
                    manhattan_dist_emb,
                    bundle_count_emb,
                    bundle_mean,
                    bundle_max,
                ],
                dim=-1,
            )
        )
        floorplan_gamma, floorplan_beta = self.floorplan_node_condition(
            floorplan_global
        ).chunk(2, dim=-1)
        node_instance = instance_id[batch]
        x = x * (1.0 + floorplan_gamma[node_instance].tanh())
        x = x + floorplan_beta[node_instance]
        x = self.dropout(x)

        edge_bundle_node = th.where(
            is_route_node[edge_index[0]], edge_index[0], edge_index[1]
        )
        edge_bundle = node_to_bundle[edge_bundle_node]
        edge_attr = self.edge_in_mlp(
            th.cat(
                [
                    mode_emb[batch[edge_index[0]]],
                    bundle_class_mean[edge_bundle],
                    bundle_count_emb[edge_bundle],
                ],
                dim=-1,
            )
        )
        edge_attr = self.dropout(edge_attr)

        skip = [x]
        edge_multiplicity = live_counts[edge_bundle]
        # Bundles collect one message per physical endpoint; physical nodes
        # receive one message for every logical route using the segment.
        source_weights = th.where(
            is_route_node[edge_index[1]],
            th.ones_like(edge_multiplicity),
            edge_multiplicity,
        )
        target_weights = th.where(
            is_route_node[edge_index[0]],
            th.ones_like(edge_multiplicity),
            edge_multiplicity,
        )
        for layer in self.layers:
            x = layer(
                x,
                edge_index,
                edge_attr,
                source_weights,
                target_weights,
            )
            skip.append(x)
        value_features = x
        x = self.dropout(th.cat(skip, dim=-1))

        # =======================================================================
        # Switch selection and placement
        # =======================================================================

        switch_features = x[is_switch]
        switch_batch = batch[is_switch]
        switch_logits = self.switch_out_layer(switch_features).squeeze(-1)

        active_mask = active_switch.squeeze(1) != 0
        active_features = switch_features[active_mask]
        if active_features.numel() > 0:
            # Score positions against the directed segments touching each active
            # switch. Distances are precomputed, so this remains gather/reduce work.
            switch_nodes = is_switch.nonzero(as_tuple=True)[0]
            active_nodes = switch_nodes[active_mask]
            node_position_ids = th.full(
                (n_nodes,), -1, dtype=th.long, device=node_type.device
            )
            node_position_ids[is_switch] = (
                switch_position_ids[:, 0].long() * candidate_grid_size
                + switch_position_ids[:, 1].long()
            )
            node_position_ids[init_nodes] = init_position_ids[init_instance, init_local]
            node_position_ids[target_nodes] = target_position_ids[
                target_instance, target_local
            ]

            if cached_candidate_keys is None:
                candidate_keys = self._placement_candidate_keys(
                    floorplan_spatial, candidate_positions, candidate_image_coords
                )
            else:
                candidate_keys = cached_candidate_keys
            active_instances = instance_id[switch_batch[active_mask]]
            placement_logits = self._placement_logits(
                active_features,
                active_nodes,
                active_instances,
                node_position_ids,
                in_neighbor[route_node_idx],
                out_neighbor[route_node_idx],
                live_counts,
                route_counts[active_instances],
                candidate_positions,
                candidate_keys,
                placement_distances,
            )
        else:
            placement_logits = active_features.new_empty(
                0, candidate_grid_size, candidate_grid_size
            )

        # =======================================================================
        # Route refinement and value prediction
        # =======================================================================

        if route_candidate_nodes.numel() > 0:
            candidate_source = in_neighbor[route_candidate_nodes]
            candidate_target = out_neighbor[route_candidate_nodes]
            candidate_route_repr = route_repr[
                batch_routes * max_routes + pending_route_ids
            ]
            role_scores = self.route_choice_layer(
                th.cat(
                    [
                        x[candidate_source],
                        x[route_candidate_nodes],
                        x[candidate_target],
                        x[candidate_source] * x[candidate_target],
                        candidate_route_repr[:, None, :].expand(-1, 6, -1),
                    ],
                    dim=-1,
                )
            ).squeeze(-1)
            route_logits = th.stack(
                [
                    role_scores[:, [0, 2]].mean(dim=1),
                    role_scores[:, [1, 3]].mean(dim=1),
                    role_scores[:, [0, 3, 4]].mean(dim=1),
                    role_scores[:, [1, 2, 5]].mean(dim=1),
                ],
                dim=1,
            )
        else:
            route_logits = x.new_empty(0, 4)

        value_weight = value_features.new_ones(n_nodes)
        value_weight[route_node_idx] = live_counts
        value_tokens = self.value_pool(value_features, batch, n_graphs, value_weight)
        value_by_task = self.value_head(value_tokens.flatten(1)).view(
            n_graphs, -1, self.num_value_outputs
        )
        value_per_graph = value_by_task[
            th.arange(n_graphs, device=instance_id.device), instance_id
        ]
        if self.num_value_outputs == 1:
            value_per_graph = value_per_graph[:, 0]

        return (
            PolicyScores(
                switch_logits=switch_logits,
                route_logits=route_logits,
                placement_logits=placement_logits,
            ),
            value_per_graph,
        )


    # ===========================================================================
    # Placement scoring
    # ===========================================================================

    def _placement_logits(
        self,
        active_features,
        active_nodes,
        active_instances,
        node_position_ids,
        segment_sources,
        segment_targets,
        segment_weights,
        route_counts,
        candidate_positions,
        candidate_keys,
        placement_distances,
    ):
        grid_size = candidate_positions.size(1)
        candidate_count = grid_size**2
        active_count = active_nodes.numel()
        node_to_active = th.full_like(node_position_ids, -1)
        node_to_active[active_nodes] = th.arange(
            active_count, device=active_nodes.device
        )
        incoming_cost = active_features.new_zeros(active_count, candidate_count)
        outgoing_cost = active_features.new_zeros(active_count, candidate_count)
        cost_scale = route_counts.clamp_min(1)[:, None]

        # Sum directed segment lengths for each candidate position. Grouping by
        # floorplan avoids repeating its distance table for every active switch.
        for costs, switches, neighbors in (
            (incoming_cost, segment_targets, segment_sources),
            (outgoing_cost, segment_sources, segment_targets),
        ):
            active_indices = node_to_active[switches]
            selected = (active_indices >= 0).nonzero(as_tuple=True)[0]
            active_indices = active_indices[selected]
            instances = active_instances[active_indices]
            neighbor_positions = node_position_ids[neighbors[selected]]
            weights = segment_weights[selected]
            for instance in instances.unique(sorted=True).tolist():
                positions = (instances == instance).nonzero(as_tuple=True)[0]
                # Bound temporary gather size for large inference batches.
                for chunk in positions.split(4096):
                    distances = placement_distances[instance, neighbor_positions[chunk]]
                    costs.index_add_(
                        0, active_indices[chunk], distances * weights[chunk, None]
                    )
            costs /= cost_scale

        candidate_positions = candidate_positions.view(-1, candidate_count, 2)
        current_position_ids = node_position_ids[active_nodes]
        queries = self.placement_query(active_features)
        geometry_weights = self.placement_geometry_weights(active_features)
        logits = active_features.new_zeros(active_count, candidate_count)
        for instance in active_instances.unique(sorted=True).tolist():
            selected = (active_instances == instance).nonzero(as_tuple=True)[0]
            positions = candidate_positions[instance]
            current_positions = positions[current_position_ids[selected]]
            scores = (queries[selected] @ candidate_keys[instance].T) * self.placement_scale
            scores = scores + geometry_weights[selected, 0:1] * (
                positions[None, :, 0] - current_positions[:, 0:1]
            )
            scores = scores + geometry_weights[selected, 1:2] * (
                positions[None, :, 1] - current_positions[:, 1:2]
            )
            scores = scores + geometry_weights[selected, 2:3] * incoming_cost[selected]
            scores = scores + geometry_weights[selected, 3:4] * outgoing_cost[selected]
            logits = logits.index_copy(0, selected, scores)
        return logits.view(active_count, grid_size, grid_size)


    # ===========================================================================
    # Floorplan features
    # ===========================================================================

    def train(self, mode=True):
        self._floorplan_cache = None
        return super().train(mode)


    def load_state_dict(self, *args, **kwargs):
        self._floorplan_cache = None
        return super().load_state_dict(*args, **kwargs)


    def _apply(self, transform):
        self._floorplan_cache = None
        return super()._apply(transform)


    def _prepare_floorplan_features(
        self,
        floorplan_images,
        candidate_positions,
        candidate_image_coords,
    ):
        """Reuse features for the current model weights and immutable input tensors."""
        inputs = (floorplan_images, candidate_positions, candidate_image_coords)
        if self._floorplan_cache is not None:
            cached_inputs, features = self._floorplan_cache
            if all(
                current is cached for current, cached in zip(inputs, cached_inputs)
            ):
                return features
        floorplan_spatial, floorplan_global = self.floorplan_encoder(floorplan_images)
        candidate_keys = self._placement_candidate_keys(
            floorplan_spatial, candidate_positions, candidate_image_coords
        )
        features = (floorplan_spatial, floorplan_global, candidate_keys)
        self._floorplan_cache = inputs, features
        return features


    def _placement_candidate_keys(
        self, floorplan_spatial, candidate_positions, candidate_image_coords
    ):
        n_instances = candidate_positions.size(0)
        image_grid = candidate_image_coords.to(
            device=floorplan_spatial.device,
            dtype=floorplan_spatial.dtype,
        ).reshape(n_instances, -1, 1, 2)
        candidate_context = F.grid_sample(
            floorplan_spatial,
            image_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, :, :, 0].transpose(1, 2)
        positions = candidate_positions.reshape(n_instances, -1, 2)
        return self.placement_candidate(positions) + self.floorplan_candidate_condition(
            candidate_context
        )


    # ===========================================================================
    # Value normalization
    # ===========================================================================

    @property
    def value_normalizer(self):
        return self.value_head.out_layer
