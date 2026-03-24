import networkx as nx

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
import matplotlib.colors as mcolors

import numpy as np

def draw_styled_network(
    floorplan_size,
    blockages_positions,
    blockages_dimensions,
    graph,
    fig_size=15,
    placement_positions=None,
    valid_mask=None,
    probs_placement=None,
):
    """
    Visualize EDA floorplan with blockages and network graph.
    Optionally overlays a switch-placement probability heatmap when
    placement_positions, valid_mask and probs_placement are all provided.

    Parameters
    ----------
    floorplan_size      : (W, H) tuple
    blockages_positions : list/array of (x, y) blockage origins
    blockages_dimensions: list/array of (w, h) blockage sizes
    graph               : networkx graph with node attrs x, y, T, label
    fig_size            : base figure size
    placement_positions : array (H, W, 2) — floorplan (x, y) per candidate cell
    valid_mask          : bool array (Nx*Ny,) — True where a switch can be placed
    probs_placement     : float array (B, Nx*Ny) — normalised probabilities per switch.
                          Heatmap displays max over dim 0 (highest prob any switch
                          assigns to each position).
    """
    floorplan_width, floorplan_height = floorplan_size
    aspect_ratio = floorplan_width / floorplan_height

    # ── Figure layout ────────────────────────────────────────────────────────
    # Scale figure to preserve floorplan aspect ratio, with extra width for info panel
    if aspect_ratio >= 1:
        figsize = (fig_size * 1.4, fig_size / aspect_ratio)
    else:
        figsize = (fig_size * aspect_ratio * 1.4, fig_size)

    fig, (ax, ax_info) = plt.subplots(1, 2, figsize=figsize,
                                      gridspec_kw={'width_ratios': [2.5, 1]})
    ax.set_xlim(0, floorplan_width)
    ax.set_ylim(0, floorplan_height)

    # ── Heatmap (optional) ───────────────────────────────────────────────────
    # Shown when placement_positions, valid_mask and probs_placement are all provided.
    # Each cell is colored by the highest probability any switch assigns to that position.
    show_heatmap = all(v is not None for v in [placement_positions, valid_mask, probs_placement])
    if show_heatmap:
        flat_pos   = placement_positions.reshape(-1, 2)
        
        # Clip to avoid having negative values due to numerical imprecisions
        flat_probs = np.clip(probs_placement.max(axis=0) * valid_mask.reshape(-1), 0.0, None)
        
        # Cell borders: midpoints between consecutive grid lines
        xs_sorted = np.sort(np.unique(flat_pos[:, 0]))
        ys_sorted = np.sort(np.unique(flat_pos[:, 1]))
        x_borders = np.concatenate([[0],        (xs_sorted[:-1] + xs_sorted[1:]) / 2, [floorplan_width]])
        y_borders = np.concatenate([[0],        (ys_sorted[:-1] + ys_sorted[1:]) / 2, [floorplan_height]])
        xi_map = {float(x): i for i, x in enumerate(xs_sorted)}
        yi_map = {float(y): i for i, y in enumerate(ys_sorted)}

        base_cmap    = plt.cm.plasma
        heatmap_cmap = mcolors.LinearSegmentedColormap.from_list("plasma_alpha", base_cmap(np.linspace(0, 1, 256)))
        norm         = mcolors.Normalize(vmin=0.0, vmax=flat_probs.max() or 1.0)

        for (cx, cy), prob in zip(flat_pos, flat_probs):
            ix = xi_map[float(cx)]
            iy = yi_map[float(cy)]
            ax.add_patch(patches.Rectangle(
                (x_borders[ix], y_borders[iy]), x_borders[ix+1] - x_borders[ix], y_borders[iy+1] - y_borders[iy],
                linewidth=0, facecolor=heatmap_cmap(norm(prob)), zorder=0,
            ))

        # Colorbar on the left of the main axis
        sm = plt.cm.ScalarMappable(cmap=base_cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02, location="left")
        cbar.set_label("Max switch placement probability", fontsize=10, fontweight="bold")
        cbar.ax.tick_params(labelsize=9)
        for label in cbar.ax.get_yticklabels():
            label.set_fontweight("bold")
        cbar.outline.set_linewidth(2.0)

    # ── Blockages ────────────────────────────────────────────────────────────
    for i, (pos_b, dims) in enumerate(zip(blockages_positions, blockages_dimensions)):
        x, y   = pos_b
        w, h   = dims
        name   = f"Blockage{i}"
        ax.add_patch(patches.Rectangle(
            (x, y), w, h,
            linewidth=1, edgecolor='black', facecolor='lightblue', alpha=1., zorder=1,
        ))
        bbox = ax.get_window_extent()
        font_size = min(w * bbox.width  / floorplan_width  / (len(name) * 0.8),
                        h * bbox.height / floorplan_height) * 0.9
        ax.text(x + w/2, y + h/2, name, ha='center', va='center',
                fontsize=font_size, fontweight='bold', color='white', zorder=2)

    # ── Nodes ────────────────────────────────────────────────────────────────
    pos          = {}
    node_colors  = {}
    node_shapes  = {}
    switch_nodes = []
    switch_pos   = []

    for node in graph.nodes():
        nx_val    = graph.nodes[node].get('x', 0)
        ny_val    = graph.nodes[node].get('y', 0)
        node_type = graph.nodes[node].get('T', 0)
        pos[node] = (nx_val, ny_val)

        if node_type == 0:
            node_colors[node] = 'yellow'; node_shapes[node] = 'o'
            switch_nodes.append(node);    switch_pos.append((nx_val, ny_val))
        elif node_type in (1, 2):
            node_colors[node] = 'brown';  node_shapes[node] = 's'

    # ── Edges (Manhattan routing + Hanan grid) ───────────────────────────────
    # draw_manhattan_paths routes edges via A* on a blockage-aware Hanan grid
    hanan_points = draw_manhattan_paths(ax, graph, pos, floorplan_size, blockages_positions, blockages_dimensions)

    hanan_x = sorted(set(x for x, y in hanan_points.keys()))
    hanan_y = sorted(set(y for x, y in hanan_points.keys()))
    for x in hanan_x:
        ax.axvline(x=x, color='gray', linestyle='--', linewidth=0.5, alpha=0.3, zorder=-2)
    for y in hanan_y:
        ax.axhline(y=y, color='gray', linestyle='--', linewidth=0.5, alpha=0.3, zorder=-2)

    # Draw inits / targets and switches
    for shape, nodes in [('s', [n for n in graph.nodes() if node_shapes.get(n) == 's']),
                         ('o', [n for n in graph.nodes() if node_shapes.get(n) == 'o'])]:
        if nodes:
            nx.draw_networkx_nodes(graph, {n: pos[n] for n in nodes}, nodelist=nodes,
                                   node_color=[node_colors[n] for n in nodes],
                                   node_shape=shape, node_size=200, alpha=1,
                                   edgecolors='black', ax=ax)

    for node, (nx_val, ny_val) in pos.items():
        ax.annotate(graph.nodes[node]['label'], xy=(nx_val, ny_val), xytext=(7, -7),
                    textcoords='offset points', ha='left', va='top', fontsize=8,
                    bbox=dict(facecolor='white', edgecolor='black', alpha=0.8, boxstyle='round,pad=0.2'),
                    zorder=3)

    for node in switch_nodes:
        nx_val, ny_val = pos[node]
        ax.text(nx_val, ny_val, '×', ha='center', va='center', fontsize=12, fontweight='bold', zorder=4)

    # Parameters of the ax
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_facecolor("white")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(1.5); spine.set_edgecolor("black")

    # ── Info panel ───────────────────────────────────────────────────────────
    # Reconstructs each route path as init → switch(es) → target
    ax_info.axis('off')

    sw_formatted = "\n".join([f"({x:.3f}, {y:.3f})" for x, y in switch_pos])

    unique_route_pairs = set()
    for u, v in graph.edges:
        unique_route_pairs.update(graph.edges[u, v].get("routes", []))

    route_paths_text = []
    for pair in sorted(unique_route_pairs):
        init_name, target_name = pair
        route_edges = [(u, v) for u, v in graph.edges if pair in graph.edges[u, v].get("routes", [])]
        temp_sub    = nx.DiGraph(route_edges)
        start_node  = [n for n, d in graph.nodes(data=True) if d.get('label') == init_name]
        end_node    = [n for n, d in graph.nodes(data=True) if d.get('label') == target_name]

        path_str = f"$\\mathbf{{{init_name}}}$"
        if start_node and end_node:
            try:
                sequence = nx.shortest_path(temp_sub, source=start_node[0], target=end_node[0])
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
        f"{'='*25}\n"
        f"Total Switches: {len(switch_nodes)}\n"
        f"Switch Coordinates:\n{sw_formatted or 'None'}\n\n"
        f"Active Route Paths:\n" + "\n".join(route_paths_text)
    )
    ax_info.text(0, 0.5, info_str, transform=ax_info.transAxes,
             fontsize=10, va='center', ha='left', family='monospace', linespacing=1.5)

    plt.tight_layout()
    
    # Align ax_info vertically to ax
    pos_main = ax.get_position()
    pos_info = ax_info.get_position()
    ax_info.set_position([pos_info.x0, pos_main.y0, pos_info.width, pos_main.height])

    return fig


def draw_manhattan_paths(ax, graph, pos, floorplan_size, blockages_positions, blockages_dimensions):
    """
    Draw Manhattan paths using a Hanan grid formed by node and blockage corners.
    Vectorized blockage-aware path routing.
    """
    width, height = floorplan_size
    
    # 1. Hanan grid lines from node and blockage corners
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
    
    # 2. Hanan point grid
    xv, yv = np.meshgrid(x_lines, y_lines)
    hanan_points = np.column_stack((xv.ravel(), yv.ravel()))
    
    # 3. Vectorized blockage interior check
    if blockages_positions.size > 0:
        hp = hanan_points[:, None, :]  # (P, 1, 2)
        bl = blockages_positions[None, :, :]  # (1, B, 2)
        tr = bl + blockages_dimensions[None, :, :]  # (1, B, 2)
    
        in_x = (hp[:, :, 0] > bl[:, :, 0]) & (hp[:, :, 0] < tr[:, :, 0])
        in_y = (hp[:, :, 1] > bl[:, :, 1]) & (hp[:, :, 1] < tr[:, :, 1])
        inside_any = np.any(in_x & in_y, axis=1)  # shape: (P,)
    
        allowed = ~inside_any
        hanan_points = hanan_points[allowed]

    # 4. Build graph
    hanan_graph = nx.Graph()
    point_dict = {(x, y): idx for idx, (x, y) in enumerate(hanan_points)}
    for pt in point_dict:
        hanan_graph.add_node(pt)

    # 5. Build horizontal edges
    for x in x_lines:
        y_candidates = hanan_points[hanan_points[:, 0] == x][:, 1]
        y_sorted = np.sort(y_candidates)
        y_pairs = np.column_stack((y_sorted[:-1], y_sorted[1:]))
        for y1, y2 in y_pairs:
            p1, p2 = (x, y1), (x, y2)
            if not _segment_blocked(p1, p2, blockages_positions, blockages_dimensions):
                hanan_graph.add_edge(p1, p2, weight=abs(y2 - y1))

    # 6. Build vertical edges
    for y in y_lines:
        x_candidates = hanan_points[hanan_points[:, 1] == y][:, 0]
        x_sorted = np.sort(x_candidates)
        x_pairs = np.column_stack((x_sorted[:-1], x_sorted[1:]))
        for x1, x2 in x_pairs:
            p1, p2 = (x1, y), (x2, y)
            if not _segment_blocked(p1, p2, blockages_positions, blockages_dimensions):
                hanan_graph.add_edge(p1, p2, weight=abs(x2 - x1))

    # 7. Route each edge using A* and draw
    hanan_array = np.array(list(point_dict.keys()))
    for u, v in graph.edges():
        p_start = np.array(pos[u])
        p_end = np.array(pos[v])

        # Snap to nearest Hanan points using vectorized distance
        dists_start = np.abs(hanan_array - p_start).sum(axis=1)
        dists_end = np.abs(hanan_array - p_end).sum(axis=1)

        start_node = tuple(hanan_array[np.argmin(dists_start)])
        end_node = tuple(hanan_array[np.argmin(dists_end)])

        try:
            path = nx.astar_path(
                hanan_graph, start_node, end_node,
                heuristic=lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1])
            )
        except nx.NetworkXNoPath:
            continue

        # Draw line
        xs, ys = zip(*path)
        ax.plot(xs, ys, color='black', linewidth=2, solid_capstyle='round', zorder=0)

        # Draw final arrow
        if len(path) >= 2:
            x1, y1 = path[-2]
            x2, y2 = path[-1]
            
            arrow = FancyArrowPatch(
                (x1, y1), (x2, y2),
                arrowstyle='-|>',
                color='black',
                linewidth=2,
                mutation_scale=30,
                zorder=0
            )
            ax.add_patch(arrow)
            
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