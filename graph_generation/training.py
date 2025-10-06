import torch as th
from pathlib import Path
from time import time

import pickle

from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from matplotlib.figure import Figure
import wandb

from torch.optim import AdamW

import networkx as nx

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch

import numpy as np


from .replay_buffer import ReplayBuffer


class Trainer:
    def __init__(
        self,
        sign_net,
        actor_model,
        critic_model,
        handler,
        placement,
        policy_optimizer,
        routing,
        metrics,
        cfg
    ):
        self.routing = routing
        self.metrics = metrics
        self.cfg = cfg

        self.device = "cuda" if th.cuda.is_available() else "cpu"
        self.sign_net = sign_net.to(self.device) if sign_net is not None else None
        self.actor_model = actor_model.to(self.device)
        
        if self.cfg.optimizer.compute_value_function:
            self.critic_model = critic_model.to(self.device)
        else:
            self.critic_model = None
        
        self.handler = handler.to(self.device)
        
        
        self.placement = placement
        
        if self.placement is not None:
            self.placement = self.placement.to(self.device)
        
        self.output_dir = Path(HydraConfig.get().runtime.output_dir)
        
        
        params = list(self.actor_model.parameters())
        if self.cfg.optimizer.compute_value_function:
            params += list(self.critic_model.parameters())
            
        self.optimizer = AdamW(params, cfg.training.lr)
        self.policy_optimizer = policy_optimizer
        
        self.replay_buffer = ReplayBuffer(cfg.training.batch_size)
        
        self.step = 0
        
        # Resume from checkpoint
        if cfg.training.resume:
            self.resume_from_checkpoint(cfg.training.resume)
            print(f"Resuming training from step {self.step}")
        else:
            self.run_id = None

        # Logging (WandB)
        if cfg.wandb.logging:
            self.wandb_run = wandb.init(
                project="routing-generation",
                config=OmegaConf.to_container(cfg, resolve=True),
                name=cfg.name,
            )
            
        num_parameters = sum(p.numel() for p in actor_model.parameters())
        print(f"Total number of model parameters: {num_parameters / 1e6} Million")
        
    def resume_from_checkpoint(self, resume):
        checkpoint_dir = self.output_dir / "checkpoints"
        assert checkpoint_dir.exists(), "No checkpoints found."
        if isinstance(resume, bool):
            # resume from latest checkpoint
            checkpoint_path = max(
                checkpoint_dir.glob("step_*.pt"),
                key=lambda f: int(f.stem.split("_")[1]),
            )
        else:
            # resume from specific checkpoint
            checkpoint_path = checkpoint_dir / f"step_{resume}.pt"

        checkpoint = th.load(checkpoint_path)
        self.actor_model.load_state_dict(checkpoint["actor_model"])
        
        if self.critic_model is not None:
            self.critic_model.load_state_dict(checkpoint["critic_model"])
            
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.step = checkpoint["step"]
        self.run_id = checkpoint["run_id"]
        
    def save_checkpoint(self):
        """Save actor_model."""
        checkpoint = {}
        checkpoint["actor_model"] = self.actor_model.state_dict()
        checkpoint["critic_model"] = self.critic_model.state_dict() if self.critic_model is not None else None
        checkpoint["optimizer"] = self.optimizer.state_dict()
        checkpoint["step"] = self.step
        checkpoint["run_id"] = self.run_id

        checkpoint_dir = self.output_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        checkpoint_file = checkpoint_dir / f"step_{self.step}.pt"
        th.save(checkpoint, checkpoint_file)
        
    def train(self):
        print(f"Training model on {self.device}")
        self.actor_model.train()
        
        if self.critic_model is not None:
            self.critic_model.train()
        
        # Collect a first batch of trajectories
        start_collecting_time = time()
        self.replay_buffer.clear()
        self.collect_trajectory_to_buffer()
        self.log({"training" : {"collecting_time": time() - start_collecting_time}})

        # Train
        last_step = False
        while not last_step:
            self.step += 1
            last_step = self.step >= self.cfg.training.num_steps
            
            # Collect transitions every `collect_interval` steps
            if self.step % self.cfg.replay_buffer.collect_interval == 0:
                start_collecting_time = time()
                self.replay_buffer.clear()
                self.collect_trajectory_to_buffer()
                
                self.log({"training" : {"collecting_time": time() - start_collecting_time}})

            # Do a training step
            start_update_time = time()
            log_outputs = self.run_step()
            
            # Log every `log_interval` steps
            if self.cfg.training.log_interval > 0 and (
                self.step % self.cfg.training.log_interval == 0 or last_step
            ):
                log_outputs["update_time"] = time() - start_update_time
                self.log({"training": log_outputs})

            # Generate a batch of routings to test the model
            if self.cfg.validation.interval > 0 and (
                self.step >= self.cfg.validation.first_step
                and self.step % self.cfg.validation.interval == 0
                or last_step
            ):
                self.run_test()

                if self.cfg.training.save_checkpoint:
                    self.save_checkpoint()

    def collect_trajectory_to_buffer(self):
        ( adj_each_step,
          node_type_each_step,
          routes_two_steps_each_step,
          routes_three_steps_each_step,
          spectral_features_each_step,
          switch_positions_each_step,
          switch_expansion_true_each_step,
          chosen_routes_each_step,
          chosen_placement_true_each_step,
          reward_each_step,
          log_prob_each_step,
          value_each_step,
          state_each_step
        ) = self.handler.collect_trajectory(
            routing=self.routing,
            actor_model=self.actor_model,
            critic_model=self.critic_model,
            sign_net=self.sign_net,
            placement=self.placement,
            depth_episode=self.cfg.training.depth_episode
        )
            
        self.replay_buffer.push(
                 adj_each_step,
                 node_type_each_step,
                 routes_two_steps_each_step,
                 routes_three_steps_each_step,
                 spectral_features_each_step,
                 switch_positions_each_step,
                 switch_expansion_true_each_step,
                 chosen_routes_each_step,
                 chosen_placement_true_each_step,
                 reward_each_step,
                 log_prob_each_step,
                 value_each_step,
                 state_each_step
            )

    def run_step(self):
        batch, old_log_probs, advantages, returns = self.replay_buffer.sample()
        new_log_probs, new_values, entropy = self.handler.evaluate_sample(self.routing, batch, self.actor_model, self.critic_model, self.sign_net)
        
        kwargs = {"old_log_probs": old_log_probs,
                  "values": new_values,
                  "advantages": advantages,
                  "entropy": entropy
                 }

        returns = self.policy_optimizer(self.optimizer, returns, new_log_probs, **kwargs)
        
        # Will be logged
        log_outputs = {}
        log_outputs["returns"] = returns.mean().item()

        return log_outputs

    def run_test(self):
        """Compute metrics on the generated samples and save them."""
        print(f"Running validation at {self.step} steps.")
        
        
        self.actor_model.eval()
        
        if self.critic_model is not None:
            self.critic_model.eval()
        
        generated_samples, rewards = self.handler.collect_trajectory(
            routing=self.routing,
            actor_model=self.actor_model,
            critic_model=self.critic_model,
            sign_net=self.sign_net,
            placement=self.placement,
            depth_episode=self.cfg.training.depth_episode,
            test=True
        )
        
        self.actor_model.train()
        
        if self.critic_model is not None:
            self.critic_model.train()
            
        
        test_results = {}

        # Collect results
        test_results["samples"] = generated_samples
            
        # Compute metrics
        for metric in self.metrics:
            test_results[str(metric)] = metric(
                predicted_samples=generated_samples,
            )
            
        # Sample plots
        routing = generated_samples[0]
        test_results["example"] = draw_styled_network(routing["floorplan_size"], routing["blockages_positions"], routing["blockages_dimensions"], routing["graph"])
        test_results["reward_for_example"] = rewards[0].item()
        
        # Log results
        self.log({"test": test_results})

        # Save results
        test_dir = self.output_dir / "test"
        test_dir.mkdir(exist_ok=True)
        test_file = test_dir / f"step_{self.step}.pkl"
        with open(test_file, "wb") as f:
            pickle.dump(test_results, f)
        
    def log(self, log_dict: dict, prefix: str = "", indent: int = 0):
        """Logs an arbitrarily nested dict to the console and wandb."""
        for key, value in log_dict.items():
            if isinstance(value, dict):
                print(f"{'   ' * indent}{key}:")
                self.log(value, prefix=f"{prefix}{key}/", indent=indent + 1)
            elif isinstance(value, float):
                print(f"{'   ' * indent}{key}: {value}")
                if self.cfg.wandb.logging:
                    self.wandb_run.log({f"{prefix}{key}": value}, step=self.step)
            elif isinstance(value, Figure):
                if self.cfg.wandb.logging:
                    self.wandb_run.log(
                        {f"{prefix}{key}": wandb.Image(value)}, step=self.step
                    )


     
            


## Visualization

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
        figsize = (30, 30 / aspect_ratio)
    else:
        figsize = (30 * aspect_ratio, 30)
    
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