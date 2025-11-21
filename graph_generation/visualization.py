import networkx as nx

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch

import numpy as np

def draw_styled_network(floorplan_size, blockages_positions, blockages_dimensions, graph):
    """
    Visualize EDA floorplan with blockages and network graph.
    
    Parameters:
    -----------
    floorplan_size : tuple
        (width, height) of the floorplan
    blockages_positions : list of tuples
        [(x, y), ...] positions of blockages
    blockages_dimensions : list of tuples
        [(width, height), ...] dimensions of blockages
    graph : networkx.DiGraph
        NetworkX graph with node attributes:
        - .x, .y: position coordinates
        - .T: type (0=switch, 1=initiator, 2=target)
    """
    
    # Calculate figure size based on floorplan aspect ratio
    floorplan_width, floorplan_height = floorplan_size
    aspect_ratio = floorplan_width / floorplan_height
    if aspect_ratio >= 1:
        figsize = (20, 20 / aspect_ratio)
    else:
        figsize = (20 * aspect_ratio, 20)
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=figsize)
    
    # Set floorplan bounds
    ax.set_xlim(0, floorplan_width)
    ax.set_ylim(0, floorplan_height)
    
    # Draw blockages
    for i, (pos, dims) in enumerate(zip(blockages_positions, blockages_dimensions)):
        x, y = pos
        width, height = dims
        name = f"Blockage{i}"
        
        # Create rectangle with light blue background and black border
        rect = patches.Rectangle(
            (x, y), width, height,
            linewidth=1,
            edgecolor='black',
            facecolor='lightblue',
            alpha=0.7
        )
        ax.add_patch(rect)
        
        # Calculate optimal font size to fit both width and height constraints
        # Get the current axis dimensions in display coordinates
        bbox = ax.get_window_extent()
        ax_width_pixels = bbox.width
        ax_height_pixels = bbox.height
        
        # Calculate pixels per unit in both directions
        pixels_per_unit_x = ax_width_pixels / floorplan_width
        pixels_per_unit_y = ax_height_pixels / floorplan_height
        
        # Calculate blockage size in pixels
        blockage_width_pixels = width * pixels_per_unit_x
        blockage_height_pixels = height * pixels_per_unit_y
        
        # Estimate font size based on text width and height constraints
        # Rough estimates: character width ≈ 0.8 * font_size, character height ≈ 1.0 * font_size
        text_length = len(name)
        
        # Font size constrained by width
        font_size_width = blockage_width_pixels / (text_length * 0.8) if text_length > 0 else blockage_width_pixels
        
        # Font size constrained by height
        font_size_height = blockage_height_pixels  # Leave some margin
        
        # Use the smaller constraint to ensure text fits
        font_size = min(font_size_width, font_size_height) * 0.9
        
        # Add text label centered in the blockage
        text_x = x + width / 2
        text_y = y + height / 2
        
        ax.text(
            text_x, text_y, name,
            ha='center', va='center',
            fontsize=font_size,
            fontweight='bold',
            color='white',
            fontfamily='sans-serif',
            zorder=1
        )
    
    # Extract node positions and properties from graph
    pos = {}
    node_colors = {}
    node_shapes = {}
    switch_nodes = []
    
    for node in graph.nodes():
        # Get position from node attributes
        x = graph.nodes[node].get('x', 0)
        y = graph.nodes[node].get('y', 0)
        node_type = graph.nodes[node].get('T', 0)
        
        pos[node] = (x, y)
        
        if node_type == 0:  # Switch
            node_colors[node] = 'yellow'
            node_shapes[node] = 'o'
            switch_nodes.append(node)
        elif node_type == 1:  # Initiator
            node_colors[node] = 'brown'
            node_shapes[node] = 's'
        elif node_type == 2:  # Target
            node_colors[node] = 'brown'
            node_shapes[node] = 's'
    
    # Draw edges
    draw_manhattan_paths(ax, graph, pos, floorplan_size, blockages_positions, blockages_dimensions)
    
    # Separate nodes by shape for different drawing calls
    square_nodes = [node for node in graph.nodes() if node_shapes.get(node) == 's']
    circle_nodes = [node for node in graph.nodes() if node_shapes.get(node) == 'o']
    
    # Draw square nodes (initiators and targets)
    if square_nodes:
        square_pos = {node: pos[node] for node in square_nodes}
        square_colors = [node_colors[node] for node in square_nodes]
        nx.draw_networkx_nodes(
            graph, square_pos, 
            nodelist=square_nodes,
            node_color=square_colors,
            node_shape='s',
            node_size=200,
            alpha=1,
            edgecolors='black'
        )
    
    # Draw circle nodes (switches)
    if circle_nodes:
        circle_pos = {node: pos[node] for node in circle_nodes}
        circle_colors = [node_colors[node] for node in circle_nodes]
        nx.draw_networkx_nodes(
            graph, circle_pos,
            nodelist=circle_nodes, 
            node_color=circle_colors,
            node_shape='o',
            node_size=200,
            alpha=1,
            edgecolors='black'
        )
        
    # Draw node labels
    for node, (x, y) in pos.items():
        ax.annotate(
            graph.nodes[node]['label'],
            xy=(x, y),
            xytext=(7, -7),  # Offset in screen points (x=right, y=up)
            textcoords='offset points',
            ha='left',
            va='top',
            fontsize=8,
            bbox=dict(
                facecolor='white',
                edgecolor='black',
                alpha=0.8,
                boxstyle='round,pad=0.2'
                )
        )
    
    # Draw X marks on switch nodes
    for node in switch_nodes:
        if node in pos:
            x, y = pos[node]
            ax.text(x, y, '×', ha='center', va='center', 
                   fontsize=12, fontweight='bold', color='black')
    
    # Set axis properties
    ax.set_aspect('equal')
    
    # Clean interface - remove grid, labels, title and ticks
    ax.grid(False)
    ax.set_facecolor('white')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('')
    ax.set_ylabel('')
    
    scale = fig.get_size_inches()[0]  # width in inches
    ax.set_title(f"{len(switch_nodes)} switches", fontsize=scale * 2)
    
    plt.tight_layout()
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
        ax.plot(xs, ys, color='black', linewidth=1.5, solid_capstyle='round', zorder=0)

        # Draw final arrow
        if len(path) >= 2:
            x1, y1 = path[-2]
            x2, y2 = path[-1]
            
            arrow = FancyArrowPatch(
                (x1, y1), (x2, y2),
                arrowstyle='-|>',
                color='black',
                linewidth=1,
                mutation_scale=30,
                zorder=1
            )
            ax.add_patch(arrow)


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