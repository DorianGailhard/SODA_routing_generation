"""Routing datasets, graph conversion, and static floorplan inputs."""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import networkx as nx
import torch as th

from .manhattan import ManhattanDistanceCalculator
from .state import GraphState, bundle_endpoints


# ===========================================================================
# Routing datasets
# ===========================================================================

@dataclass(frozen=True)
class RoutingInstance:
    """A floorplan's geometry, initial routing, and descriptive metadata."""

    name: str
    routing: Mapping[str, Any]
    metadata: Mapping[str, Any] = field(default_factory=dict)



@dataclass(frozen=True)
class RoutingDataset:
    """The floorplans used together in an experiment."""

    instances: tuple[RoutingInstance, ...]

    @classmethod
    def from_payload(cls, payload):
        return cls(
            tuple(
                RoutingInstance(
                    name=instance["name"],
                    routing=instance["routing"],
                    metadata=instance.get("metadata", {}),
                )
                for instance in payload["floorplans"]
            )
        )


def load_routing_dataset(path: str | Path):
    """Read the floorplans from a dataset pickle."""
    with Path(path).open("rb") as stream:
        payload = pickle.load(stream)
    return RoutingDataset.from_payload(payload)


# ===========================================================================
# Graph conversion
# ===========================================================================

def encode_routing_graph(graph, routing):
    """Convert a physical routing graph to the bundled tensor layout."""
    device = routing.device
    nodes_by_type = [
        [node for node, attrs in graph.nodes(data=True) if attrs["T"] == kind]
        for kind in ("s", "i", "t")
    ]
    nodes = [node for group in nodes_by_type for node in group]
    node_indices = {node: index for index, node in enumerate(nodes)}
    route_indices = {tuple(demand): index for index, demand in enumerate(routing.demands)}
    edges = list(graph.edges(data=True))
    bundle_nodes = len(nodes) + th.arange(len(edges), device=device)
    sources = th.tensor(
        [node_indices[left] for left, _, _ in edges], dtype=th.long, device=device
    )
    targets = th.tensor(
        [node_indices[right] for _, right, _ in edges], dtype=th.long, device=device
    )
    edge_index = th.stack((th.cat((sources, bundle_nodes)), th.cat((bundle_nodes, targets))))
    node_type = th.tensor(
        [kind for kind, group in enumerate(nodes_by_type) for _ in group]
        + [3] * len(edges), dtype=th.long, device=device,
    )
    counts = th.tensor(
        [len(attrs["routes"]) for _, _, attrs in edges], dtype=th.long, device=device
    )
    member_ptr = th.cat((counts.new_zeros(1), counts.cumsum(0)))
    members = th.tensor(
        [route_indices[tuple(demand)] for _, _, attrs in edges for demand in attrs["routes"]],
        dtype=th.long, device=device,
    )
    switch_coordinates = th.tensor(
        [[graph.nodes[node]["x"], graph.nodes[node]["y"]] for node in nodes_by_type[0]],
        dtype=th.float, device=device,
    ) / routing.coordinate_scale
    switch_positions = coordinates_to_grid_indices(
        switch_coordinates, routing.placement_positions
    )
    edge_order = th.argsort(edge_index[0] * node_type.numel() + edge_index[1])
    return (
        edge_index[:, edge_order], node_type, member_ptr, members, switch_positions,
    )


def decode_routing_graph(
    edge_index,
    node_type,
    switch_position_indices,
    member_ptr,
    bundle_route_ids,
    *,
    placement_positions,
    init_position_indices,
    target_position_indices,
    init_target_pairs,
):
    """Decode one completed tensor graph for rendering and artifact export."""
    graph = nx.DiGraph()
    device = node_type.device
    # Candidate states are gathered on CPU for logging while the immutable
    # routing context stays on the training device. Decode on the state device.
    placement_positions = placement_positions.to(device)
    init_position_indices = init_position_indices.to(device)
    target_position_indices = target_position_indices.to(device)
    init_target_pairs = init_target_pairs.to(device)
    switch_position_indices = switch_position_indices.to(device)
    member_ptr = member_ptr.to(device)
    bundle_route_ids = bundle_route_ids.to(device)
    positions = th.zeros((node_type.size(0), 2), device=device)
    positions[node_type == 0] = placement_positions[
        switch_position_indices[:, 0],
        switch_position_indices[:, 1],
    ]
    positions[node_type == 1] = placement_positions[
        init_position_indices[:, 0],
        init_position_indices[:, 1],
    ]
    positions[node_type == 2] = placement_positions[
        target_position_indices[:, 0],
        target_position_indices[:, 1],
    ]

    labels = {0: "switch", 1: "init", 2: "target"}
    ordinals = [0, 0, 0]
    physical_nodes = (node_type != 3).nonzero(as_tuple=True)[0]
    for node, kind, (x, y) in zip(
        physical_nodes.tolist(), node_type[physical_nodes].tolist(),
        positions[physical_nodes].tolist(),
    ):
        graph.add_node(node, T=kind, x=x, y=y, label=f"{labels[kind]}{ordinals[kind]}")
        ordinals[kind] += 1

    route_labels = [
        (f"init{left}", f"target{right}")
        for left, right in init_target_pairs.tolist()
    ]
    decoded_edges = {}
    _, sources, targets = bundle_endpoints(edge_index, node_type)
    route_ids = bundle_route_ids.tolist()
    offsets = member_ptr.tolist()
    for source, target, start, stop in zip(
        sources.tolist(), targets.tolist(), offsets[:-1], offsets[1:],
    ):
        routes = [
            route_labels[index] for index in route_ids[start:stop] if index >= 0
        ]
        decoded_edges.setdefault((source, target), []).extend(routes)

    for (source, target), routes in decoded_edges.items():
        graph.add_edge(source, target, routes=routes)
    return graph


def state_to_sample(state: GraphState, routing):
    """Convert a single GraphState into a logging-friendly dictionary."""
    graph = decode_routing_graph(
        state.edge_index,
        state.node_type,
        state.switch_positions,
        state.member_ptr,
        state.bundle_route_ids,
        placement_positions=routing.placement_positions,
        init_position_indices=routing.init_positions,
        target_position_indices=routing.target_positions,
        init_target_pairs=routing.init_target_pairs,
    )
    return {
        "floorplan_size": tuple(routing.floorplan_dim),
        "blockages_positions": routing.blockages_positions.cpu().numpy(),
        "blockages_dimensions": routing.blockages_dimensions.cpu().numpy(),
        "graph": graph,
        "wirelength": state.wirelength.item(),
        "routelength": state.routelength_per_route.sum().item(),
    }


# ===========================================================================
# Floorplan preparation
# ===========================================================================

def blockage_tensors(blockages, *, device, scale=1.0):
    """Convert canonical blockage records to two ``[B, 2]`` tensors."""
    positions = th.tensor(
        [blockage["pos"] for blockage in blockages],
        dtype=th.float,
        device=device,
    ).reshape(-1, 2)
    dimensions = th.tensor(
        [blockage["dim"] for blockage in blockages],
        dtype=th.float,
        device=device,
    ).reshape(-1, 2)
    return positions / scale, dimensions / scale


def build_candidate_grid(
    blockage_positions,
    blockage_dimensions,
    init_positions,
    target_positions,
    *,
    tolerance=1e-6,
):
    """Build the extended Hanan grid and mask infeasible intersections."""
    blockage_max = blockage_positions + blockage_dimensions
    x_coords = th.cat(
        (
            blockage_positions[:, 0], blockage_max[:, 0],
            init_positions[:, 0], target_positions[:, 0],
        )
    ).unique(sorted=True)
    y_coords = th.cat(
        (
            blockage_positions[:, 1], blockage_max[:, 1],
            init_positions[:, 1], target_positions[:, 1],
        )
    ).unique(sorted=True)

    xx, yy = th.meshgrid(x_coords, y_coords, indexing="ij")
    grid = th.stack([xx, yy], dim=-1)
    positions = grid.reshape(-1, 2)
    px = positions[:, 0, None]
    py = positions[:, 1, None]
    xmin = blockage_positions[:, 0][None]
    ymin = blockage_positions[:, 1][None]
    xmax = blockage_max[:, 0][None]
    ymax = blockage_max[:, 1][None]

    inside = ((px > xmin) & (px < xmax) & (py > ymin) & (py < ymax)).any(1)
    on_vertical = (
        (((px - xmin).abs() <= tolerance) | ((px - xmax).abs() <= tolerance))
        & (py > ymin)
        & (py < ymax)
    )
    on_horizontal = (
        (((py - ymin).abs() <= tolerance) | ((py - ymax).abs() <= tolerance))
        & (px > xmin)
        & (px < xmax)
    )

    vertical_seam = on_vertical.sum(dim=1) > 1
    horizontal_seam = on_horizontal.sum(dim=1) > 1
    return grid, (~inside & ~vertical_seam & ~horizontal_seam).view(grid.shape[:2])


def coordinates_to_grid_indices(coordinates, grid, *, tolerance=1e-6):
    """Map exact Hanan-grid coordinates to integer ``[x, y]`` indices."""
    coordinates = coordinates.to(grid.device)
    x_matches = (coordinates[:, 0, None] - grid[None, :, 0, 0]).abs() <= tolerance
    y_matches = (coordinates[:, 1, None] - grid[None, 0, :, 1]).abs() <= tolerance
    return th.stack(
        [x_matches.long().argmax(dim=1), y_matches.long().argmax(dim=1)],
        dim=1,
    )


def rasterize_floorplan(
    floorplan_dimensions,
    blockage_positions,
    blockage_dimensions,
    candidate_grid,
    candidate_mask,
    *,
    image_size,
):
    """Rasterize blockage occupancy and legal candidate locations."""
    image_size = int(image_size)
    width, height = (float(value) for value in floorplan_dimensions)

    image = th.zeros(
        (2, image_size, image_size),
        dtype=th.float,
        device=candidate_grid.device,
    )
    for position, dimensions in zip(
        blockage_positions.tolist(),
        blockage_dimensions.tolist(),
    ):
        x_min = max(0, min(image_size - 1, int(position[0] / width * image_size)))
        y_min = max(0, min(image_size - 1, int(position[1] / height * image_size)))
        x_max = max(
            x_min + 1,
            min(
                image_size,
                math.ceil((position[0] + dimensions[0]) / width * image_size),
            ),
        )
        y_max = max(
            y_min + 1,
            min(
                image_size,
                math.ceil((position[1] + dimensions[1]) / height * image_size),
            ),
        )
        image[0, y_min:y_max, x_min:x_max] = 1.0

    positions = candidate_grid.reshape(-1, 2).float()
    dimensions = positions.new_tensor([width, height]).clamp_min(1e-6)
    image_coordinates = (2.0 * positions / dimensions - 1.0).clamp(-1.0, 1.0)
    valid_coordinates = image_coordinates[candidate_mask.flatten()]
    pixels = ((valid_coordinates + 1.0) * 0.5 * (image_size - 1)).round().long()
    image[1, pixels[:, 1], pixels[:, 0]] = 1.0
    return image, image_coordinates


# ===========================================================================
# Static floorplan data
# ===========================================================================

class RoutingContext:
    """Static geometry and graph tensors for one floorplan."""

    def __init__(
        self,
        routing,
        floorplan_image_size=128,
        max_expansions=4,
    ):
        self.device = "cuda" if th.cuda.is_available() else "cpu"
        self.demands = routing["demands"]
        self.max_expansions = int(routing.get("max_expansions", max_expansions))

        graph = routing["graph"]
        initiators = [
            node for node, attrs in graph.nodes(data=True) if attrs["T"] == "i"
        ]
        targets = [
            node for node, attrs in graph.nodes(data=True) if attrs["T"] == "t"
        ]
        init_indices = {node: index for index, node in enumerate(initiators)}
        target_indices = {node: index for index, node in enumerate(targets)}
        self.init_positions = th.tensor(
            [[graph.nodes[node]["x"], graph.nodes[node]["y"]] for node in initiators],
            dtype=th.float, device=self.device,
        )
        self.target_positions = th.tensor(
            [[graph.nodes[node]["x"], graph.nodes[node]["y"]] for node in targets],
            dtype=th.float, device=self.device,
        )
        self.init_target_pairs = th.tensor(
            [(init_indices[left], target_indices[right]) for left, right in self.demands],
            dtype=th.long, device=self.device,
        )
        self.n_routes = self.init_target_pairs.size(0)

        raw_dimensions = tuple(float(value) for value in routing["floorplan_dim"])
        self.coordinate_scale = min(raw_dimensions)
        self.floorplan_dim = tuple(
            value / self.coordinate_scale for value in raw_dimensions
        )
        self.init_positions /= self.coordinate_scale
        self.target_positions /= self.coordinate_scale

        self.blockages_positions, self.blockages_dimensions = blockage_tensors(
            routing["blockages"],
            device=self.device,
            scale=self.coordinate_scale,
        )
        self.placement_positions, self.valid_mask = build_candidate_grid(
            self.blockages_positions,
            self.blockages_dimensions,
            self.init_positions,
            self.target_positions,
        )
        self.floorplan_image, self.candidate_image_coords = rasterize_floorplan(
            self.floorplan_dim,
            self.blockages_positions,
            self.blockages_dimensions,
            self.placement_positions,
            self.valid_mask,
            image_size=floorplan_image_size,
        )
        self.manhattan_calculator = ManhattanDistanceCalculator(
            self.blockages_positions,
            self.blockages_dimensions,
            self.placement_positions,
        )

        self.init_positions = coordinates_to_grid_indices(
            self.init_positions,
            self.placement_positions,
        )
        self.target_positions = coordinates_to_grid_indices(
            self.target_positions,
            self.placement_positions,
        )
        ny = self.manhattan_calculator.Ny
        self.flat_init_positions = (
            self.init_positions[:, 0].long() * ny + self.init_positions[:, 1].long()
        )
        self.flat_target_positions = (
            self.target_positions[:, 0].long() * ny + self.target_positions[:, 1].long()
        )
        self.init_position_coords = self.placement_positions[
            self.init_positions[:, 0],
            self.init_positions[:, 1],
        ]
        self.target_position_coords = self.placement_positions[
            self.target_positions[:, 0],
            self.target_positions[:, 1],
        ]
        (
            self.init_edge_index, self.init_node_type, self.init_member_ptr,
            self.init_bundle_route_ids, self.init_switch_positions,
        ) = encode_routing_graph(graph, self)



class RoutingContextSet:
    """Padded model inputs and packed exact objectives for many floorplans."""

    def __init__(self, contexts, names):
        self.contexts = tuple(contexts)
        self.names = tuple(str(name) for name in names)

        self.device = self.contexts[0].device
        self.candidate_grid_size = max(
            max(context.placement_positions.shape[:2]) for context in self.contexts
        )

        self.max_n_routes = max(context.n_routes for context in self.contexts)
        self.max_n_init = max(
            context.init_positions.size(0) for context in self.contexts
        )
        self.max_n_target = max(
            context.target_positions.size(0) for context in self.contexts
        )
        self.max_expansions = max(context.max_expansions for context in self.contexts)

        # =======================================================================
        # Padded model inputs and packed Manhattan distances
        # =======================================================================

        device = self.contexts[0].placement_positions.device
        size = self.candidate_grid_size
        n_instances = len(self.contexts)
        self.grid_shapes = th.empty((n_instances, 2), dtype=th.long, device=device)
        self.route_counts = th.empty(n_instances, dtype=th.long, device=device)
        self.candidate_counts = th.empty(n_instances, dtype=th.long, device=device)

        self.placement_positions = th.zeros(
            (n_instances, size, size, 2), dtype=th.float, device=device
        )
        self.candidate_positions = th.zeros_like(self.placement_positions)
        self.candidate_image_coords = th.zeros_like(self.placement_positions)
        self.valid_mask = th.zeros(
            (n_instances, size, size), dtype=th.bool, device=device
        )
        self.init_position_coords = th.zeros(
            (n_instances, self.max_n_init, 2), dtype=th.float, device=device
        )
        self.target_position_coords = th.zeros(
            (n_instances, self.max_n_target, 2), dtype=th.float, device=device
        )
        self.flat_init_positions = th.zeros(
            (n_instances, self.max_n_init), dtype=th.long, device=device
        )
        self.flat_target_positions = th.zeros(
            (n_instances, self.max_n_target), dtype=th.long, device=device
        )
        self.model_init_position_ids = th.zeros_like(self.flat_init_positions)
        self.model_target_position_ids = th.zeros_like(self.flat_target_positions)
        self.init_target_pairs = th.zeros(
            (n_instances, self.max_n_routes, 2), dtype=th.long, device=device
        )

        floorplan_images = []
        objective_distances = []
        distance_offsets = [0]
        padded_candidate_count = size**2
        self.placement_distances = th.zeros(
            (n_instances, padded_candidate_count, padded_candidate_count),
            dtype=th.float,
            device=device,
        )
        for instance_id, context in enumerate(self.contexts):
            nx, ny = context.placement_positions.shape[:2]
            n_routes = int(context.n_routes)
            n_init = int(context.init_positions.size(0))
            n_target = int(context.target_positions.size(0))
            n_candidates = nx * ny
            self.grid_shapes[instance_id] = self.grid_shapes.new_tensor((nx, ny))
            self.route_counts[instance_id] = n_routes
            self.candidate_counts[instance_id] = n_candidates

            positions = context.placement_positions.float()
            flattened = positions.reshape(-1, 2)
            coordinate_min = flattened.amin(0)
            coordinate_span = (flattened.amax(0) - coordinate_min).clamp_min(1e-6)
            normalized = 2.0 * (positions - coordinate_min) / coordinate_span - 1.0
            self.placement_positions[instance_id, :nx, :ny] = positions
            self.candidate_positions[instance_id, :nx, :ny] = normalized
            self.candidate_image_coords[instance_id, :nx, :ny] = (
                context.candidate_image_coords.view(nx, ny, 2)
            )
            self.valid_mask[instance_id, :nx, :ny] = context.valid_mask
            self.init_position_coords[instance_id, :n_init] = (
                context.init_position_coords
            )
            self.target_position_coords[instance_id, :n_target] = (
                context.target_position_coords
            )
            self.flat_init_positions[instance_id, :n_init] = context.flat_init_positions
            self.flat_target_positions[instance_id, :n_target] = (
                context.flat_target_positions
            )
            self.model_init_position_ids[instance_id, :n_init] = (
                context.init_positions[:, 0].long() * size
                + context.init_positions[:, 1].long()
            )
            self.model_target_position_ids[instance_id, :n_target] = (
                context.target_positions[:, 0].long() * size
                + context.target_positions[:, 1].long()
            )
            self.init_target_pairs[instance_id, :n_routes] = context.init_target_pairs
            floorplan_images.append(context.floorplan_image)

            exact_matrix = context.manhattan_calculator.precomputed_matrix.float()
            objective_distances.append(exact_matrix.reshape(-1))
            finite = exact_matrix[th.isfinite(exact_matrix)]
            scale = (
                finite.amax().clamp_min(1e-6)
                if finite.numel()
                else exact_matrix.new_tensor(1.0)
            )
            model_matrix = th.nan_to_num(
                exact_matrix / scale,
                nan=0.0,
                posinf=2.0,
                neginf=0.0,
            )
            local_ids = th.arange(n_candidates, device=device)
            padded_ids = local_ids // ny * size + local_ids % ny
            self.placement_distances[instance_id][
                padded_ids[:, None], padded_ids[None, :]
            ] = model_matrix
            distance_offsets.append(distance_offsets[-1] + exact_matrix.numel())

        self.floorplan_images = th.stack(floorplan_images)
        self.objective_distances = th.cat(objective_distances)
        self.distance_offsets = th.tensor(
            distance_offsets[:-1], dtype=th.long, device=device
        )


    def __len__(self):
        return len(self.contexts)


    def __getitem__(self, instance_id):
        return self.contexts[int(instance_id)]


    def name(self, instance_id):
        return self.names[int(instance_id)]
