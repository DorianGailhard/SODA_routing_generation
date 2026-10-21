"""Convert completed routing states into inspectable floorplan figures."""

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


# ===========================================================================
# Visualization
# ===========================================================================

def render_routing(
    floorplan_size,
    blockages_positions,
    blockages_dimensions,
    graph,
    fig_size=15,
    info_position="right",
    info_width_ratio=1.0,
    info_height_ratio=0.65,
    info_font_size=10,
    info_linespacing=1.5,
    info_vertical_position=0.5,
):
    """Draw the physical network and a right or bottom route summary."""
    floorplan_width, floorplan_height = floorplan_size
    aspect_ratio = floorplan_width / floorplan_height

    # =======================================================================
    # Figure layout
    # =======================================================================

    if info_position == "right":
        if aspect_ratio >= 1:
            figsize = (fig_size * 1.4, fig_size / aspect_ratio)
        else:
            figsize = (fig_size * aspect_ratio * 1.4, fig_size)
        fig, (ax, ax_info) = plt.subplots(
            1,
            2,
            figsize=figsize,
            gridspec_kw={"width_ratios": [2.5, float(info_width_ratio)]},
        )
    else:
        floorplan_figure_width = fig_size * max(1.0, aspect_ratio)
        floorplan_figure_height = floorplan_figure_width / aspect_ratio
        info_figure_height = floorplan_figure_height * float(info_height_ratio)
        fig, (ax, ax_info) = plt.subplots(
            2,
            1,
            figsize=(
                floorplan_figure_width,
                floorplan_figure_height + info_figure_height,
            ),
            gridspec_kw={
                "height_ratios": [floorplan_figure_height, info_figure_height]
            },
        )
    ax.set_xlim(0, floorplan_width)
    ax.set_ylim(0, floorplan_height)

    # =======================================================================
    # Blockages and physical nodes
    # =======================================================================

    for i, (pos_b, dims) in enumerate(zip(blockages_positions, blockages_dimensions)):
        x, y = pos_b
        w, h = dims
        name = f"Blockage{i}"
        ax.add_patch(
            patches.Rectangle(
                (x, y),
                w,
                h,
                linewidth=1,
                edgecolor="black",
                facecolor="lightblue",
                alpha=1.0,
                zorder=1,
            )
        )
        bbox = ax.get_window_extent()
        font_size = (
            min(
                w * bbox.width / floorplan_width / (len(name) * 0.8),
                h * bbox.height / floorplan_height,
            )
            * 0.9
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            name,
            ha="center",
            va="center",
            fontsize=font_size,
            fontweight="bold",
            color="white",
            zorder=2,
        )

    positions = {}
    node_colors = {}
    node_shapes = {}
    switch_nodes = []
    switch_positions = []

    for node, attributes in graph.nodes(data=True):
        x, y = attributes["x"], attributes["y"]
        node_type = attributes["T"]
        positions[node] = (x, y)

        if node_type == 0:
            node_colors[node] = "yellow"
            node_shapes[node] = "o"
            switch_nodes.append(node)
            switch_positions.append((x, y))
        elif node_type in (1, 2):
            node_colors[node] = "brown"
            node_shapes[node] = "s"

    # =======================================================================
    # Physical wires, Hanan grid, and node labels
    # =======================================================================

    hanan_points = draw_manhattan_paths(
        ax, graph, positions, blockages_positions, blockages_dimensions
    )

    hanan_x = sorted({x for x, _ in hanan_points})
    hanan_y = sorted({y for _, y in hanan_points})
    for x in hanan_x:
        ax.axvline(
            x=x, color="gray", linestyle="--", linewidth=0.5, alpha=0.3, zorder=-2
        )
    for y in hanan_y:
        ax.axhline(
            y=y, color="gray", linestyle="--", linewidth=0.5, alpha=0.3, zorder=-2
        )

    for shape, nodes in [
        ("s", [n for n in graph.nodes() if node_shapes.get(n) == "s"]),
        ("o", [n for n in graph.nodes() if node_shapes.get(n) == "o"]),
    ]:
        if nodes:
            nx.draw_networkx_nodes(
                graph,
                {node: positions[node] for node in nodes},
                nodelist=nodes,
                node_color=[node_colors[n] for n in nodes],
                node_shape=shape,
                node_size=200,
                alpha=1,
                edgecolors="black",
                ax=ax,
            )

    for node, (x, y) in positions.items():
        ax.annotate(
            graph.nodes[node]["label"],
            xy=(x, y),
            xytext=(7, -7),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=8,
            bbox=dict(
                facecolor="white",
                edgecolor="black",
                alpha=0.8,
                boxstyle="round,pad=0.2",
            ),
            zorder=3,
        )

    for node in switch_nodes:
        x, y = positions[node]
        ax.text(
            x,
            y,
            "×",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            zorder=4,
        )

    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_edgecolor("black")

    # =======================================================================
    # Switch coordinates and logical routes
    # =======================================================================

    ax_info.axis("off")

    switch_coordinates = "\n".join(
        f"({x:.3f}, {y:.3f})" for x, y in switch_positions
    )
    nodes_by_label = {
        attributes["label"]: node for node, attributes in graph.nodes(data=True)
    }
    # Index route edges once instead of scanning the whole network for each route.
    route_graphs = {}
    for source, target, attributes in graph.edges(data=True):
        for pair in attributes["routes"]:
            if pair not in route_graphs:
                route_graphs[pair] = nx.DiGraph()
            route_graphs[pair].add_edge(source, target)

    route_paths_text = []
    for pair in sorted(route_graphs):
        init_name, target_name = pair
        start_node = nodes_by_label.get(init_name)
        end_node = nodes_by_label.get(target_name)

        path_str = f"$\\mathbf{{{init_name}}}$"
        if start_node is not None and end_node is not None:
            try:
                sequence = nx.shortest_path(
                    route_graphs[pair], source=start_node, target=end_node
                )
                for n_id in sequence[1:-1]:
                    path_str += f" $\\to$ {graph.nodes[n_id].get('label', str(n_id))}"
                path_str += f" $\\to$ $\\mathbf{{{target_name}}}$"
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                path_str += f" $\\to$ [broken] $\\to$ $\\mathbf{{{target_name}}}$"
        else:
            path_str += f" $\\to$ [?] $\\to$ $\\mathbf{{{target_name}}}$"
        route_paths_text.append(path_str)

    info_str = (
        f"NETLIST SUMMARY\n"
        f"{'=' * 25}\n"
        f"Total Switches: {len(switch_nodes)}\n"
        f"Switch Coordinates:\n{switch_coordinates or 'None'}\n\n"
        f"Active Route Paths:\n" + "\n".join(route_paths_text)
    )
    info_y = info_vertical_position if info_position == "right" else 1.0
    info_va = "center" if info_position == "right" else "top"
    ax_info.text(
        0,
        info_y,
        info_str,
        transform=ax_info.transAxes,
        fontsize=info_font_size,
        va=info_va,
        ha="left",
        family="monospace",
        linespacing=info_linespacing,
    )

    plt.tight_layout()

    if info_position == "right":
        # Keep the sidebar aligned with the floorplan after tight_layout().
        pos_main = ax.get_position()
        pos_info = ax_info.get_position()
        ax_info.set_position(
            [pos_info.x0, pos_main.y0, pos_info.width, pos_main.height]
        )

    return fig


def draw_manhattan_paths(
    ax, graph, pos, blockages_positions, blockages_dimensions
):
    """Draw physical wires along obstacle-free Hanan-grid paths."""
    # Build grid coordinates from terminal positions and blockage corners.
    node_coords = np.array(list(pos.values()))
    blockages_positions = np.array(blockages_positions)
    blockages_dimensions = np.array(blockages_dimensions)

    x_lines = node_coords[:, 0]
    y_lines = node_coords[:, 1]

    if blockages_positions.size > 0:
        x_bl = blockages_positions[:, 0]
        y_bl = blockages_positions[:, 1]
        w_bl = blockages_dimensions[:, 0]
        h_bl = blockages_dimensions[:, 1]

        x_lines = np.concatenate([x_lines, x_bl, x_bl + w_bl])
        y_lines = np.concatenate([y_lines, y_bl, y_bl + h_bl])

    x_lines = np.unique(x_lines)
    y_lines = np.unique(y_lines)

    xv, yv = np.meshgrid(x_lines, y_lines)
    hanan_points = np.column_stack((xv.ravel(), yv.ravel()))

    # Remove points inside blockages.
    if blockages_positions.size > 0:
        hp = hanan_points[:, None, :]  # (P, 1, 2)
        bl = blockages_positions[None, :, :]  # (1, B, 2)
        tr = bl + blockages_dimensions[None, :, :]  # (1, B, 2)

        in_x = (hp[:, :, 0] > bl[:, :, 0]) & (hp[:, :, 0] < tr[:, :, 0])
        in_y = (hp[:, :, 1] > bl[:, :, 1]) & (hp[:, :, 1] < tr[:, :, 1])
        inside_any = np.any(in_x & in_y, axis=1)  # shape: (P,)

        allowed = ~inside_any
        hanan_points = hanan_points[allowed]

    hanan_graph = nx.Graph()
    point_dict = {tuple(point): index for index, point in enumerate(hanan_points)}
    hanan_graph.add_nodes_from(point_dict)

    # Connect neighboring points vertically, then horizontally.
    for x in x_lines:
        y_candidates = hanan_points[hanan_points[:, 0] == x][:, 1]
        y_sorted = np.sort(y_candidates)
        y_pairs = np.column_stack((y_sorted[:-1], y_sorted[1:]))
        for y1, y2 in y_pairs:
            p1, p2 = (x, y1), (x, y2)
            if not _segment_blocked(p1, p2, blockages_positions, blockages_dimensions):
                hanan_graph.add_edge(p1, p2, weight=abs(y2 - y1))

    for y in y_lines:
        x_candidates = hanan_points[hanan_points[:, 1] == y][:, 0]
        x_sorted = np.sort(x_candidates)
        x_pairs = np.column_stack((x_sorted[:-1], x_sorted[1:]))
        for x1, x2 in x_pairs:
            p1, p2 = (x1, y), (x2, y)
            if not _segment_blocked(p1, p2, blockages_positions, blockages_dimensions):
                hanan_graph.add_edge(p1, p2, weight=abs(x2 - x1))

    # Route each physical wire using A*. Reciprocal directed
    # route segments share one physical wire under the routing objective, so
    # they must also share one visual segment.
    hanan_array = np.array(list(point_dict.keys()))
    physical_edges = {}
    for u, v in graph.edges():
        key = frozenset((u, v))
        physical_edges.setdefault(key, (u, v))

    for u, v in physical_edges.values():
        p_start = np.array(pos[u])
        p_end = np.array(pos[v])

        # Snap to nearest Hanan points using vectorized distance
        dists_start = np.abs(hanan_array - p_start).sum(axis=1)
        dists_end = np.abs(hanan_array - p_end).sum(axis=1)

        start_node = tuple(hanan_array[np.argmin(dists_start)])
        end_node = tuple(hanan_array[np.argmin(dists_end)])

        try:
            path = nx.astar_path(
                hanan_graph,
                start_node,
                end_node,
                heuristic=lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1]),
            )
        except nx.NetworkXNoPath:
            continue

        # Draw line
        xs, ys = zip(*path)
        ax.plot(xs, ys, color="black", linewidth=2, solid_capstyle="round", zorder=0)

    return point_dict


def _segment_blocked(p1, p2, block_pos, block_dims):
    x1, y1 = p1
    x2, y2 = p2

    if block_pos.size == 0:
        return False

    x_min, x_max = min(x1, x2), max(x1, x2)
    y_min, y_max = min(y1, y2), max(y1, y2)

    bx = block_pos[:, 0]
    by = block_pos[:, 1]
    bw = block_dims[:, 0]
    bh = block_dims[:, 1]

    bx_min = bx
    bx_max = bx + bw
    by_min = by
    by_max = by + bh

    if x1 == x2:
        # Vertical segment
        intersects_x = (bx_min < x1) & (x1 < bx_max)
        intersects_y = (by_max > y_min) & (by_min < y_max)
        if np.any(intersects_x & intersects_y):
            return True

        # Check shared vertical borders
        on_border = ((bx_min == x1) | (bx_max == x1)) & intersects_y
        blocks_on_border = np.where(on_border)[0]
        for i in range(len(blocks_on_border)):
            for j in range(i + 1, len(blocks_on_border)):
                # Check if y-ranges overlap
                a, b = blocks_on_border[i], blocks_on_border[j]
                if by_min[a] < by_max[b] and by_min[b] < by_max[a]:
                    return True

    elif y1 == y2:
        # Horizontal segment
        intersects_y = (by_min < y1) & (y1 < by_max)
        intersects_x = (bx_max > x_min) & (bx_min < x_max)
        if np.any(intersects_x & intersects_y):
            return True

        # Check shared horizontal borders
        on_border = ((by_min == y1) | (by_max == y1)) & intersects_x
        blocks_on_border = np.where(on_border)[0]
        for i in range(len(blocks_on_border)):
            for j in range(i + 1, len(blocks_on_border)):
                a, b = blocks_on_border[i], blocks_on_border[j]
                if bx_min[a] < bx_max[b] and bx_min[b] < bx_max[a]:
                    return True
    else:
        return True  # not axis-aligned

    return False
