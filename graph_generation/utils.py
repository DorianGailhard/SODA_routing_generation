#####################################################################################
#
# Copyright (c) 2023-2025, Arteris IP SAS and its applicable affiliates 
# (including Arteris, Inc. and its wholly owned subsidiaries).
# All rights reserved.
#
# https://www.arteris.com
#
# ARTERIS PROPRIETARY/CONFIDENTIAL.
# Unauthorized reproduction, modification or communication is strictly prohibited.
#
#####################################################################################

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
from copy import deepcopy
from screeninfo import get_monitors
import cv2

from topo_edit_graphs.NoCModel import Network


def _my_draw_networkx_edge_labels(G, pos, edge_labels=None, label_pos=0.5, font_size=10, font_color="k", 
                                 font_family="sans-serif", font_weight="normal", alpha=None, bbox=None,
                                 horizontalalignment="center", verticalalignment="center", ax=None, 
                                 rotate=True, clip_on=True, rad=0):
    """Draw edge labels.

    Parameters
    ----------
    G : graph
        A networkx graph

    pos : dictionary
        A dictionary with nodes as keys and positions as values.
        Positions should be sequences of length 2.

    edge_labels : dictionary (default={})
        Edge labels in a dictionary of labels keyed by edge two-tuple.
        Only labels for the keys in the dictionary are drawn.

    label_pos : float (default=0.5)
        Position of edge label along edge (0=head, 0.5=center, 1=tail)

    font_size : int (default=10)
        Font size for text labels

    font_color : string (default='k' black)
        Font color string

    font_weight : string (default='normal')
        Font weight

    font_family : string (default='sans-serif')
        Font family

    alpha : float or None (default=None)
        The text transparency

    bbox : Matplotlib bbox, optional
        Specify text box properties (e.g. shape, color etc.) for edge labels.
        Default is {boxstyle='round', ec=(1.0, 1.0, 1.0), fc=(1.0, 1.0, 1.0)}.

    horizontalalignment : string (default='center')
        Horizontal alignment {'center', 'right', 'left'}

    verticalalignment : string (default='center')
        Vertical alignment {'center', 'top', 'bottom', 'baseline', 'center_baseline'}

    ax : Matplotlib Axes object, optional
        Draw the graph in the specified Matplotlib axes.

    rotate : bool (deafult=True)
        Rotate edge labels to lie parallel to edges

    clip_on : bool (default=True)
        Turn on clipping of edge labels at axis boundaries

    Returns
    -------
    dict
        `dict` of labels keyed by edge

    """
    if ax is None:
        ax = plt.gca()
    if edge_labels is None:
        labels = {(u, v): d for u, v, d in G.edges(data=True)}
    else:
        labels = edge_labels
    text_items = {}
    for (n1, n2), label in labels.items():
        (x1, y1) = pos[n1]
        (x2, y2) = pos[n2]
        (x, y) = (
            x1 * label_pos + x2 * (1.0 - label_pos),
            y1 * label_pos + y2 * (1.0 - label_pos),
        )
        
        
        pos_1 = ax.transData.transform(np.array(pos[n1]))
        pos_2 = ax.transData.transform(np.array(pos[n2]))
        linear_mid = 0.5*pos_1 + 0.5*pos_2
        d_pos = pos_2 - pos_1
        rotation_matrix = np.array([(0,1), (-1,0)])
        ctrl_1 = linear_mid + rad*rotation_matrix@d_pos
        
        bezier_point = pos_1*label_pos*label_pos + 2*ctrl_1*label_pos*(1-label_pos) + pos_2*(1-label_pos)*(1-label_pos)

        (x, y) = ax.transData.inverted().transform(bezier_point)

        if rotate:
            # in degrees
            angle = np.arctan2(y2 - y1, x2 - x1) / (2.0 * np.pi) * 360
            # make label orientation "right-side-up"
            if angle > 90:
                angle -= 180
            if angle < -90:
                angle += 180
            # transform data coordinate angle to screen coordinate angle
            xy = np.array((x, y))
            trans_angle = ax.transData.transform_angles(
                np.array((angle,)), xy.reshape((1, 2))
            )[0]
        else:
            trans_angle = 0.0
        # use default box of white with white border
        if bbox is None:
            bbox = dict(boxstyle="round", ec=(1.0, 1.0, 1.0), fc=(1.0, 1.0, 1.0))
        if not isinstance(label, str):
            label = str(label)  # this makes "1" and 1 labeled the same

        t = ax.text(x, y, label, size=font_size, color=font_color, family=font_family, 
                    weight=font_weight, alpha=alpha, horizontalalignment=horizontalalignment,
                    verticalalignment=verticalalignment, rotation=trans_angle, transform=ax.transData,
                    bbox=bbox, zorder=1, clip_on=clip_on)
        text_items[(n1, n2)] = t

    ax.tick_params(
        axis="both",
        which="both",
        bottom=False,
        left=False,
        labelbottom=False,
        labelleft=False,
    )

    return text_items


def draw_nodes_labels(nx_graph: nx.DiGraph, pos: dict[str, tuple[int, int]], node_size: int) -> None:
  for n, data in nx_graph.nodes(data=True):
    x, y = pos[n]
    plt.text(x, y+0.01*(node_size/100), s=str(n) + ' : ' + str(data['attrs']), horizontalalignment='center', fontsize=10)


def draw_graph(net: Network, draw_edge_labels: bool = False, block: bool = False) -> None:
  local_graph = deepcopy(net.netGraph)
  """method to be able to draw the nxGraph associated to the object """
  fig = plt.figure(figsize=(15, 15))
  manager = plt.get_current_fig_manager()
  
  # Get the dimensions of the monitors
  monitors = get_monitors()
  
  # Identify the secondary monitor
  secondary_monitor = None
  for monitor in monitors:
    if monitor.x != 0 or monitor.y != 0:  # Assume non-primary monitors have non-zero x or y
      secondary_monitor = monitor
      break

  if secondary_monitor is not None:
    # Get geometry of the secondary monitor
    x, y = secondary_monitor.x, secondary_monitor.y
  else:
    # Get geometry of the principal monitor (second does not exist)
    x, y = monitors[0].x, monitors[0].y
  
  for n, data in local_graph.nodes(data=True):
    pos = 0
    if data['attrs'].T == 'i':
      pos = -5
    elif data['attrs'].T == 't':
      pos = 5
    local_graph.nodes[n]['role']=pos
  positions = nx.multipartite_layout(local_graph, subset_key='role')

  ns = 500
  fs = 10
  arc_rad = 0.1
  nx.draw_networkx_nodes(local_graph, positions, node_size=ns, node_color='lightblue')
  draw_nodes_labels(local_graph, pos=positions, node_size=ns)

  curved_edges = [edge for edge in local_graph.edges() if list(reversed(edge)) in local_graph.edges()]
  straight_edges = list(set(local_graph.edges()) - set(curved_edges))
  nx.draw_networkx_edges(local_graph, positions, edgelist=local_graph.edges(), node_size=ns, connectionstyle=f'arc3, rad = {arc_rad}')

  # Draw edge labels according to curvature
  if draw_edge_labels: 
    edge_labels = {(u, v): str(data['attrs']) for u, v, data in local_graph.edges(data=True)}
    curved_edge_labels = {edge: edge_labels[edge] for edge in curved_edges}
    straight_edge_labels = {edge: edge_labels[edge] for edge in straight_edges}
    _my_draw_networkx_edge_labels(local_graph, positions, edge_labels=edge_labels, font_color='red', font_size=fs, rad=arc_rad, rotate=False, label_pos=0.3)
  
  # manager.window.move(x, y)

  plt.box(False)
  plt.show(block=block)
  
  
def get_state_image(state: Network, 
                     img_dim: int = 128, 
                     containing_elements: str = 'all', 
                     include_areas: bool = False, 
                     include_names: bool = False, 
                     include_connectivity: bool = False, 
                     connectivity_as_wire: bool = False,
                     include_title: str = '',
                     include_av_positions = False) -> np.ndarray: 
  """
  Given a network, it shows an image representing the network.

  Args:
    network: the network we want to represent as image
    img_dim: the size of the image (square image of shape (img_dim x img_dim))
    containing_elements: a string to indicate what we want to include in the image
      'all': includes all the units
      'just_nius': includes just the NIUs
      'nius_and_switches': includes the NIUs and the switches (without adapters, pipes, etc.
    include_areas: True if we want the size of units to be proportional with respect to its estimated occupancy area
    include_names: True if we want to include units names within the image
    include_connectivity: True if we want to draw connectivity between units
    connectivity_as_wire: if True, it draws connectivity in Manhattan sense (avoiding blockages)

  Returns:
    None # TO DO Instead of showing could provide the ndarray corresponding to the image
    
  """
      
  grey_color = (127, 127, 127)
  green_color = (0, 255, 0)
  blue_color = (255, 0, 0)
  red_color = (0, 0, 255)
  yellow_color = (0, 255, 255)
  wire_color = (51, 153, 255)
  area_scaling_factor = 0.5   # scaling factor if occupancy area is considerd (this factor is multiplied by the occupancy area)
      
  # create an image with original dimension of the floorplan
  f_width = int(min(1024, state.floorplan.width))
  f_height = int(f_width * (state.floorplan.height/state.floorplan.width)) 
  superpixel_dim = max(2, min(f_width, f_height)*0.01)
  font_scale = min(f_width, f_height)*0.001
  thickness = 1
  scale_factor_x = f_width/state.floorplan.width
  scale_factor_y = f_height/state.floorplan.height
  
  orig_img = np.ones((f_height, f_width, 3), dtype = np.uint8)
  orig_img.fill(255)
  mask = np.ones((f_height, f_width), dtype = np.uint8)   # create mask for drawing wires out of blockages
  mask.fill(255) 
  # blockages 
  blockages = [[int(c) for c in b] for b in state.floorplan.blockages]
  for xB, yB, wB, hB in blockages:
    x = int(scale_factor_x*xB)
    y = int(scale_factor_y*yB)
    w = int(scale_factor_x*wB)
    h = int(scale_factor_y*hB)
    cv2.rectangle(orig_img, (x, f_height-1-y-h), (x+w-1, f_height-1-y), grey_color, -1)
    cv2.rectangle(mask, (x, f_height-1-y-h), (x+w-1, f_height-1-y), 0, -1)
        
  # nius, and positions
  G = state.getNxGraph('all')
  initiators = {}
  for u, data in G.nodes(data=True):
    if data['attrs'].T.upper() == 'I':
      initiators.update({u: (np.array((data['attrs'].xy[0]*scale_factor_x, data['attrs'].xy[1]*scale_factor_y, data['attrs'].a)).astype(float), blue_color)})
  targets = {}
  for u, data in G.nodes(data=True):
    if data['attrs'].T.upper() == 'T':
      targets.update({u: (np.array((data['attrs'].xy[0]*scale_factor_x, data['attrs'].xy[1]*scale_factor_y, data['attrs'].a)).astype(float), red_color)})
  switches = {}
  for u, data in G.nodes(data=True):
    if data['attrs'].T.upper() == 'S':
      switches.update({u: (np.array((data['attrs'].xy[0]*scale_factor_x, data['attrs'].xy[1]*scale_factor_y, data['attrs'].a)).astype(float), green_color)})
  others = {}
  for u, data in G.nodes(data=True):
    if data['attrs'].T.upper() not in ('T', 'I', 'S'):
      others.update({u: (np.array((data['attrs'].xy[0]*scale_factor_x, data['attrs'].xy[1]*scale_factor_y, data['attrs'].a)).astype(float), yellow_color)})
      
  units_to_consider = {**initiators, **targets}
  if containing_elements == 'nius_and_switches' or containing_elements == 'all':
    units_to_consider = {**units_to_consider, **switches}
  if containing_elements == 'all':
    units_to_consider = {**units_to_consider, **others}
    
  for n in units_to_consider:
    node, u_color = units_to_consider[n]
    if 0<=node[0]<=f_width and 0<=node[1]<=f_height:
      current_dim = superpixel_dim
      if include_areas:
        if node[2]>1:
          current_dim = int(superpixel_dim*node[2]*area_scaling_factor)
        else:
          current_dim = int(current_dim)
      else:
        current_dim = int(current_dim)
      if include_names:
        cv2.putText(orig_img, n, (int(node[0]), f_height-int(node[1])-current_dim-2), cv2.FONT_HERSHEY_COMPLEX, font_scale, (0,0,0), thickness, cv2.LINE_AA)
      cv2.circle(orig_img, (int(node[0]), f_height-int(node[1])-1), current_dim, u_color, -1)

  if include_connectivity:
    if containing_elements=='nius_and_switches':
      G = state.getNxGraph('nius_and_switches')
    elif containing_elements=='just_nius':
      G = state.getNxGraph('connectivity')
    units = {**initiators, **targets, **switches, **others}
    for e in G.edges():
      node1, _ = units[e[0]]
      node2, _ = units[e[1]]
      pos1 = (int(node1[0]), f_height-int(node1[1]))   # position of the first unit
      pos2 = (int(node2[0]), f_height-int(node2[1]))   # position of the second unit
      if connectivity_as_wire:
        # draw 'Manhattan-based' tracing between units
        draw_manhattan_path_with_obstacle_avoidance(orig_img, mask, pos1, pos2, wire_color, thickness)
      else:
        # draw straight line between units
        cv2.line(orig_img, pos1, pos2, wire_color, thickness) 
  
  if include_av_positions:
    for x, y in state.floorplan.available_positions:
      xP = int(scale_factor_x*x)
      yP = f_height-int(scale_factor_y*y)
      pointSize = 10
      cv2.line(orig_img, (xP - pointSize, yP - pointSize), (xP + pointSize, yP + pointSize), (0, 0, 0), thickness)
      cv2.line(orig_img, (xP - pointSize, yP + pointSize), (xP + pointSize, yP - pointSize), (0, 0, 0), thickness)

  aspect_ratio = orig_img.shape[1] / orig_img.shape[0]
  
  if orig_img.shape[1] > orig_img.shape[0]:
      new_width = img_dim
      new_height = int(img_dim / aspect_ratio)
  else:
      new_height = img_dim
      new_width = int(img_dim * aspect_ratio)
  
  resized_image = cv2.resize(orig_img, (new_width, new_height), interpolation=cv2.INTER_AREA)
  
  img = np.full((img_dim, img_dim, 3), (0, 0, 0), dtype=np.uint8)
  
  x_offset = (img_dim - new_width) // 2
  y_offset = (img_dim - new_height) // 2
  
  img[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = resized_image

  if include_title!='':
    start_point = (5, 15)
    fscale = 0.5
    text = include_title
    top, left, bottom, right = get_text_rectangle(text, start_point, cv2.FONT_HERSHEY_COMPLEX, fscale, thickness)
    background = extract_rectangle(img, top, left, bottom, right)
    text_color = get_contrasting_color(background, text_color_light=(255, 255, 255), text_color_dark=(0, 0, 0))
    cv2.putText(img, text, start_point, cv2.FONT_HERSHEY_COMPLEX, fscale, text_color, thickness, cv2.LINE_AA)

  return img
    

## Internal functions for drawing images
def extract_rectangle(image, top, left, bottom, right):
  x1 = max(0, left)
  y1 = max(0, top)
  x2 = min(image.shape[1], right)
  y2 = min(image.shape[0], bottom)

  rectangle = image[y1:y2, x1:x2]

  return rectangle

def get_text_rectangle(text, start_point, font, font_scale, thickness):
  text_size, baseline = cv2.getTextSize(text, font, font_scale, thickness)
  text_width, text_height = text_size

  x, y = start_point

  bottom = y
  left = x

  top = y - text_height + 1
  right = x + text_width - 1

  return top, left, bottom, right

def get_contrasting_color(image_array, text_color_light=(255, 255, 255), text_color_dark=(0, 0, 0)):

  image_rgb = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)

  avg_color = np.mean(image_rgb, axis=(0, 1))  # Average R, G, B
  
  def rgb_to_luminance(rgb):
    r, g, b = [c / 255.0 for c in rgb]
    r = r / 12.92 if r <= 0.03928 else ((r + 0.055) / 1.055) ** 2.4
    g = g / 12.92 if g <= 0.03928 else ((g + 0.055) / 1.055) ** 2.4
    b = b / 12.92 if b <= 0.03928 else ((b + 0.055) / 1.055) ** 2.4
    return 0.2126 * r + 0.7152 * g + 0.0722 * b
  
  luminance = rgb_to_luminance(avg_color)
  
  text_color = text_color_light if luminance < 0.5 else text_color_dark
  
  return text_color

def is_allowed(mask, point):
  """Check if a point is in an allowed position (white pixel) on the mask and within bounds."""
  x, y = point
  # Check if the point is within image boundaries
  if x < 0 or x >= mask.shape[1] or y < 0 or y >= mask.shape[0]:
    return False
  return mask[y, x] == 255  # White pixel means allowed

def check_ahead(mask, current, direction):
  """Check if there are obstacles in the direction of movement within the buffer range."""
  buffer_pixels = 7
  x, y = current
  dx, dy = direction
  
  # Check up to `buffer_pixels` ahead for obstacles
  for i in range(1, buffer_pixels + 1):
    new_point = (x + i * dx, y + i * dy)
    if not is_allowed(mask, new_point):
      return False  # Obstacle detected within buffer zone
  return True  # No obstacle detected within buffer zone

def manhattan_distance(p1, p2):
  """Calculate Manhattan distance between two points."""
  return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

def find_detour(mask, current, direction, visited, goal):
  """Find a detour around the obstacle by checking neighboring points towards the goal."""
  x, y = current
  dx, dy = direction

  # Create a list of alternative directions (up, down, left, right)
  alternate_directions = []
  
  if dx != 0:  # If moving horizontally, consider vertical detours (up/down)
    alternate_directions = [(0, -1), (0, 1)]  # Try up or down
  elif dy != 0:  # If moving vertically, consider horizontal detours (left/right)
    alternate_directions = [(-1, 0), (1, 0)]  # Try left or right

  # For each detour option, calculate Manhattan distance to the goal
  detours = []
  for adx, ady in alternate_directions:
    for offset in range(1, 30):  # Limit detour distance to avoid infinite loops
      new_point = (x + adx * offset, y + ady * offset)
      if is_allowed(mask, new_point) and new_point not in visited:
        dist_to_goal = manhattan_distance(new_point, goal)
        detours.append((dist_to_goal, new_point))
  
  # If no valid detours, return None
  if not detours:
    return None
  
  # Sort detours by Manhattan distance to the goal and return the closest
  detours.sort(key=lambda x: x[0])
  return detours[0][1]

def draw_manhattan_path_with_obstacle_avoidance(image, mask, p1, p2, color=(0, 255, 0), thickness=2):
  # if p1[0]==2270 and p1[1]==685 and p2[0]==970 and p2[1]==1005:
    # thickness=4
    # vis = True
  # else:
    # vis = False
  vis = False 
  current_point = p1
  visited = set()  # Track visited points

  # Move horizontally first (from x1 to x2)
  while current_point[0] != p2[0]:
    direction = (1 if p1[0] < p2[0] else -1, 0)
    next_point = (current_point[0] + direction[0], current_point[1])
    
    # Check buffer zone ahead for obstacles
    if not check_ahead(mask, current_point, direction):
      # If obstacle is detected ahead, find a detour
      detour_point = find_detour(mask, current_point, direction, visited, p2)
      if detour_point:
        cv2.line(image, current_point, detour_point, color, thickness)
        current_point = detour_point
        visited.add(current_point)  # Mark the point as visited
      else:
        break  # If no detour is found, exit (no solution)
    else:
      # Draw the horizontal line if no obstacles
      cv2.line(image, current_point, next_point, color, thickness)
      current_point = next_point
    if vis:
      tmpimg = cv2.resize(image, (1024, 1024), interpolation = cv2.INTER_AREA)
      cv2.imshow('tmp', tmpimg)
      cv2.waitKey(1)

  # Move vertically (from y1 to y2)
  while current_point[1] != p2[1]:
    direction = (0, 1 if p1[1] < p2[1] else -1)
    next_point = (current_point[0], current_point[1] + direction[1])

    # Check buffer zone ahead for obstacles
    if not check_ahead(mask, current_point, direction):
      # If obstacle is detected ahead, find a detour
      detour_point = find_detour(mask, current_point, direction, visited, p2)
      if detour_point:
        cv2.line(image, current_point, detour_point, color, thickness)
        current_point = detour_point
        visited.add(current_point)  # Mark the point as visited
      else:
        break  # If no detour is found, exit (no solution)
    else:
      # Draw the vertical line if no obstacles
      cv2.line(image, current_point, next_point, color, thickness)
      current_point = next_point
    if vis:
      tmpimg = cv2.resize(image, (1024, 1024), interpolation = cv2.INTER_AREA)
      cv2.imshow('tmp', tmpimg)
      cv2.waitKey(40)


def draw_state_graph(state: Network, draw_edge_labels: bool = True, block: bool = True) -> None:
  draw_graph(state.netGraph, draw_edge_labels, block)



def draw_score(y, prev_points, GTvalue, x_max=2500, y_max=270000):

  x = len(prev_points) + 1
    
  WIDTH, HEIGHT = 800, 600
  MARGIN = 50
  # Normalize x and y values to fit in the image
  x_scaled = int((x / x_max) * (WIDTH - 2*MARGIN)) + MARGIN
  y_scaled = HEIGHT - int((y / y_max) * (HEIGHT - 2*MARGIN)) - MARGIN

  prev_points.append((x_scaled, y_scaled))

  # Clear the graph and redraw axes
  img = np.ones((HEIGHT, WIDTH, 3), dtype=np.uint8) * 255

  # Draw X and Y axes
  cv2.line(img, (MARGIN, HEIGHT - MARGIN), (WIDTH - MARGIN, HEIGHT - MARGIN), (0, 0, 0), 2)  # X-axis
  cv2.line(img, (MARGIN, HEIGHT - MARGIN), (MARGIN, MARGIN), (0, 0, 0), 2)  # Y-axis

  # Draw all points in the graph
  for i in range(1, len(prev_points)):
    cv2.line(img, prev_points[i-1], prev_points[i], (255, 0, 0), 2)

  # Draw tick marks and labels on X-axis
  for i in range(0, x_max + 1, x_max // 5):  # Adjust tick count as needed
      x_tick = int((i / x_max) * (WIDTH - 2 * MARGIN)) + MARGIN
      cv2.line(img, (x_tick, HEIGHT - MARGIN), (x_tick, HEIGHT - MARGIN + 5), (0, 0, 0), 2)
      cv2.putText(img, str(i), (x_tick - 10, HEIGHT - MARGIN + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

  # Draw tick marks and labels on Y-axis
  for j in range(0, y_max + 1, y_max // 5):
      y_tick = HEIGHT - int((j / y_max) * (HEIGHT - 2 * MARGIN)) - MARGIN
      cv2.line(img, (MARGIN - 5, y_tick), (MARGIN, y_tick), (0, 0, 0), 2)
      cv2.putText(img, str(j), (MARGIN - 40, y_tick + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

  # Draw the horizontal line of the GTvalue
  gtvalue_scaled = HEIGHT - int((GTvalue / y_max) * (HEIGHT - 2*MARGIN)) - MARGIN
  cv2.line(img, (MARGIN, gtvalue_scaled), (WIDTH - MARGIN, gtvalue_scaled), (0, 0, 255), 2)  # Red line
        
  # Return the graph
  return img, prev_points