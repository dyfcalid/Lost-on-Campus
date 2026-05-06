#!/usr/bin/env python3
"""
Visualize generated keypoints from generate_keypoints.py output.

Creates a composite visualization showing:
- Row 1: Init keypoint front and pano images
- Row 2: Goal keypoint front and pano images  
- Bottom: Global bird's eye view map with all trajectories

Usage:
    python scripts/visualize_keypoints.py \
        -s data/24_Clark \
        -m outputs/24_Clark \
        --keypoints_dir output_generated/keypoints \
        --csv_path output_generated/uid_lst_generated.csv \
        --num_samples 5 \
        --output vis_keypoints.jpg
"""

import os
import sys
import json
import csv
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as path_effects
from matplotlib.gridspec import GridSpec
from PIL import Image
import torch

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene
from scene.gaussian_model import GaussianModel
from utils.visualize_utils import (
    render_bird_eye_view,
    build_bev_projection_meta,
    bev_world_to_pixel,
    camera_heading_from_rotation,
)


def load_keypoint_data(keypoints_dir, uid):
    """Load keypoint images and pose data."""
    keypoint_path = os.path.join(keypoints_dir, uid)
    
    # Load images
    front_path = os.path.join(keypoint_path, "front.png")
    pano_path = os.path.join(keypoint_path, "pano.png")
    pose_path = os.path.join(keypoint_path, "pose.json")
    
    front_img = np.array(Image.open(front_path))
    pano_img = np.array(Image.open(pano_path))
    
    with open(pose_path, 'r') as f:
        pose_data = json.load(f)
    
    location = np.array(pose_data['location'])
    rotation = np.array(pose_data.get('rotation', np.eye(3))).astype(np.float32)
    
    return front_img, pano_img, location, rotation


def load_keypoint_pairs(csv_path, keypoints_dir, num_samples=None):
    """Load keypoint pairs from CSV."""
    pairs = []
    
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            init_uid = row[0]
            goal_uid = row[1]
            pairs.append((init_uid, goal_uid))
    
    if num_samples is not None and num_samples < len(pairs):
        # Sample evenly distributed pairs
        indices = np.linspace(0, len(pairs) - 1, num_samples, dtype=int)
        pairs = [pairs[i] for i in indices]
    
    print(f"Loaded {len(pairs)} keypoint pairs")
    
    # Load data for all pairs
    pair_data = []
    for init_uid, goal_uid in pairs:
        init_front, init_pano, init_loc, init_rot = load_keypoint_data(keypoints_dir, init_uid)
        goal_front, goal_pano, goal_loc, goal_rot = load_keypoint_data(keypoints_dir, goal_uid)
        
        pair_data.append({
            'init_uid': init_uid,
            'goal_uid': goal_uid,
            'init_front': init_front,
            'init_pano': init_pano,
            'init_loc': init_loc,
            'init_rot': init_rot,
            'goal_front': goal_front,
            'goal_pano': goal_pano,
            'goal_loc': goal_loc,
            'goal_rot': goal_rot,
        })
    
    return pair_data


def render_global_map(gaussians, pipeline, background, pair_data, resolution=2048, up_axis='Z'):
    """Render bird's eye view map with all keypoint locations."""
    # Collect all locations
    keypoints = []
    for pair in pair_data:
        keypoints.append(pair['init_loc'])
        keypoints.append(pair['goal_loc'])
    
    keypoints = np.array(keypoints)
    center = np.mean(keypoints, axis=0)
    
    print(f"Rendering global map with {len(keypoints)} keypoints...")
    
    target_fov_deg = 30.0

    # Render bird's eye view - now includes up_axis parameter
    map_img, bounds, scale, _ = render_bird_eye_view(
        gaussians, pipeline, background, center,
        traj_points=None,
        key_points=keypoints,
        size_meters=50,
        resolution=resolution,
        clip_height=2.0,
        focus_on_trajectory=True,
        padding_factor=0.2,
        target_fov_deg=target_fov_deg,
        up_axis=up_axis
    )

    map_meta = build_bev_projection_meta(bounds, keypoints, up_axis=up_axis, target_fov_deg=target_fov_deg)

    return map_img, bounds, scale, up_axis, map_meta


def world_to_pixel(loc, bounds, img_shape, up_axis='Z', map_meta=None):
    """Convert world coordinates to pixel coordinates."""
    return bev_world_to_pixel(loc, bounds, img_shape, up_axis=up_axis, flip_y=True, map_meta=map_meta)


def create_visualization(pair_data, map_img, bounds, output_path="vis_keypoints.jpg", up_axis='Z', map_meta=None):
    """Create composite visualization."""
    num_samples = len(pair_data)
    
    # Get image dimensions to calculate proper aspect ratios
    sample_front = pair_data[0]['init_front']
    sample_pano = pair_data[0]['init_pano']
    front_h, front_w = sample_front.shape[:2]
    pano_h, pano_w = sample_pano.shape[:2]
    
    # Calculate height ratios to make front and pano same width
    # If pano is wider, we need to scale pano height down
    # front_height / pano_height should be proportional to their aspect ratios
    front_aspect = front_w / front_h
    pano_aspect = pano_w / pano_h
    height_ratio = front_aspect / pano_aspect  # pano relative to front
    
    cols = min(num_samples, 10)
    sample_blocks = int(np.ceil(num_samples / cols))

    fig = plt.figure(figsize=(1.8 * cols, 10 + 4 * sample_blocks))

    # Use nested grids: keep inter-group gap, but shrink front/pano gap inside each group.
    outer_gs = GridSpec(2 * sample_blocks + 1, 1, figure=fig,
                        height_ratios=[1 + height_ratio] * (2 * sample_blocks) + [4],
                        hspace=0.1)
    group_gs = [
        outer_gs[g, 0].subgridspec(2, cols, height_ratios=[1, height_ratio], hspace=0.02, wspace=0.05)
        for g in range(2 * sample_blocks)
    ]
    
    # Init keypoints, wrapped by column limit and interleaved with goal per block.
    for i, pair in enumerate(pair_data):
        block_idx = i // cols
        col_idx = i % cols

        init_group_idx = block_idx * 2

        # Front view
        ax_front = fig.add_subplot(group_gs[init_group_idx][0, col_idx])
        ax_front.imshow(pair['init_front'])
        ax_front.set_title(f"Init {i+1}: {pair['init_uid']}", fontsize=9, fontweight='bold', pad=3)
        ax_front.axis('off')
        ax_front.set_aspect('equal')
        
        # Pano view
        ax_pano = fig.add_subplot(group_gs[init_group_idx][1, col_idx])
        ax_pano.imshow(pair['init_pano'])
        ax_pano.axis('off')
        ax_pano.set_aspect('equal')
    
    # Goal keypoints follow init within each block.
    for i, pair in enumerate(pair_data):
        block_idx = i // cols
        col_idx = i % cols

        goal_group_idx = block_idx * 2 + 1

        # Front view
        ax_front = fig.add_subplot(group_gs[goal_group_idx][0, col_idx])
        ax_front.imshow(pair['goal_front'])
        ax_front.set_title(f"Goal {i+1}: {pair['goal_uid']}", fontsize=9, fontweight='bold', pad=3)
        ax_front.axis('off')
        ax_front.set_aspect('equal')
        
        # Pano view
        ax_pano = fig.add_subplot(group_gs[goal_group_idx][1, col_idx])
        ax_pano.imshow(pair['goal_pano'])
        ax_pano.axis('off')
        ax_pano.set_aspect('equal')
    
    # Bottom rows: Global map with trajectories (spans all columns and 2 rows)
    ax_map = fig.add_subplot(outer_gs[2 * sample_blocks, 0])
    
    if map_img.max() <= 1.0:
        map_img_display = (map_img * 255).astype(np.uint8)
    else:
        map_img_display = map_img.astype(np.uint8)
    
    ax_map.imshow(map_img_display)
    
    # Plot trajectories (init -> goal arrows)
    colors = plt.cm.rainbow(np.linspace(0, 1, num_samples))
    x_min, x_max, y_min, y_max = bounds
    max_span = max(x_max - x_min, y_max - y_min)
    heading_len = max_span * 0.03
    
    for i, pair in enumerate(pair_data):
        init_px, init_py = world_to_pixel(pair['init_loc'], bounds, map_img.shape, up_axis, map_meta)
        goal_px, goal_py = world_to_pixel(pair['goal_loc'], bounds, map_img.shape, up_axis, map_meta)
        
        # Draw arrow from init to goal
        arrow = patches.FancyArrowPatch(
            (init_px, init_py), (goal_px, goal_py),
            arrowstyle='->', mutation_scale=30, linewidth=3,
            color=colors[i], alpha=0.8, zorder=5
        )
        ax_map.add_patch(arrow)
        
        # Draw init point (green star)
        ax_map.scatter([init_px], [init_py], c='green', s=300, marker='*', 
                      edgecolors='darkgreen', linewidths=2, zorder=10, alpha=0.9)
        
        # Draw goal point (red star)
        ax_map.scatter([goal_px], [goal_py], c='red', s=300, marker='*',
                      edgecolors='darkred', linewidths=2, zorder=10, alpha=0.9)

        # Draw camera heading arrows
        init_heading = camera_heading_from_rotation(pair['init_rot'], up_axis)
        if init_heading is not None:
            init_head = pair['init_loc'] + init_heading * heading_len
            hx0, hy0 = world_to_pixel(pair['init_loc'], bounds, map_img.shape, up_axis, map_meta)
            hx1, hy1 = world_to_pixel(init_head, bounds, map_img.shape, up_axis, map_meta)
            heading_arrow = patches.FancyArrowPatch(
                (hx0, hy0), (hx1, hy1), arrowstyle='-|>', mutation_scale=20,
                linewidth=2, color='green', alpha=0.9, zorder=9
            )
            heading_arrow.set_path_effects([
                path_effects.Stroke(linewidth=4, foreground='black'),
                path_effects.Normal()
            ])
            ax_map.add_patch(heading_arrow)

        goal_heading = camera_heading_from_rotation(pair['goal_rot'], up_axis)
        if goal_heading is not None:
            goal_head = pair['goal_loc'] + goal_heading * heading_len
            hx0, hy0 = world_to_pixel(pair['goal_loc'], bounds, map_img.shape, up_axis, map_meta)
            hx1, hy1 = world_to_pixel(goal_head, bounds, map_img.shape, up_axis, map_meta)
            heading_arrow = patches.FancyArrowPatch(
                (hx0, hy0), (hx1, hy1), arrowstyle='-|>', mutation_scale=20,
                linewidth=2, color='red', alpha=0.9, zorder=9
            )
            heading_arrow.set_path_effects([
                path_effects.Stroke(linewidth=4, foreground='black'),
                path_effects.Normal()
            ])
            ax_map.add_patch(heading_arrow)
        
        # Add sample number labels
        ax_map.text(init_px, init_py - 30, f"{i+1}", fontsize=12, fontweight='bold',
                   ha='center', va='bottom', color='white',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='green', alpha=0.7))
        ax_map.text(goal_px, goal_py - 30, f"{i+1}", fontsize=12, fontweight='bold',
                   ha='center', va='bottom', color='white',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.7))
    
    ax_map.set_title('Global Map with Trajectories (Init→Goal)', fontsize=14, fontweight='bold', pad=2)
    ax_map.axis('off')
    
    # Add legend
    legend_elements = [
        plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='green', 
                  markeredgecolor='darkgreen', markersize=15, label='Init'),
        plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='red',
                  markeredgecolor='darkred', markersize=15, label='Goal'),
        plt.Line2D([0], [0], color='green', marker='>', markersize=10, label='Init Heading'),
        plt.Line2D([0], [0], color='red', marker='>', markersize=10, label='Goal Heading'),
    ]
    ax_map.legend(handles=legend_elements, loc='upper right', fontsize=12, framealpha=0.9)
    
    plt.tight_layout(pad=0.1, w_pad=0.0, h_pad=0.0)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
    plt.close()
    
    print(f"Visualization saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize generated keypoints")
    
    # Input paths
    parser.add_argument("-m", "--model_path", required=True, type=str,
                       help="Path to trained GS model")
    parser.add_argument("-s", "--source_path", required=True, type=str,
                       help="Path to source data")
    parser.add_argument("--keypoints_dir", required=True, type=str,
                       help="Directory containing keypoint folders")
    parser.add_argument("--csv_path", required=True, type=str,
                       help="Path to CSV file with keypoint pairs")
    
    # Visualization parameters
    parser.add_argument("--num_samples", default=5, type=int,
                       help="Number of samples to visualize")
    parser.add_argument("--iteration", default=-1, type=int,
                       help="Model iteration to load")
    parser.add_argument("--map_resolution", default=2048, type=int,
                       help="Resolution for bird's eye view map")
    parser.add_argument("--up_axis", default='Z', type=str, choices=['Y', 'Z'],
                       help="Up axis for coordinate system (Y or Z)")
    
    # Output
    parser.add_argument("--output", default="vis_keypoints.jpg", type=str,
                       help="Output image path")
    
    args = parser.parse_args()
    
    # Load keypoint pairs
    pair_data = load_keypoint_pairs(args.csv_path, args.keypoints_dir, args.num_samples)
    
    # Load GS model for rendering global map
    print(f"Loading model from {args.model_path}")
    
    sys.argv = ['', '-m', args.model_path, '-s', args.source_path]
    
    parser_model = argparse.ArgumentParser()
    model_params = ModelParams(parser_model, sentinel=True)
    pipeline_params = PipelineParams(parser_model)
    args_model = get_combined_args(parser_model)
    
    dataset = model_params.extract(args_model)
    pipeline = pipeline_params.extract(args_model)
    
    gaussians = GaussianModel(dataset)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, 
                shuffle=False, resolution_scales=dataset.resolution_scales, load_images=False)
    gaussians.eval()
    
    # Setup background
    if dataset.white_background:
        bg_color = [1.0, 1.0, 1.0]
    else:
        bg_color = [0.0, 0.0, 0.0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    # Render global map with up_axis parameter
    with torch.no_grad():
        map_img, bounds, scale, up_axis, map_meta = render_global_map(
            gaussians, pipeline, background, pair_data, 
            resolution=args.map_resolution,
            up_axis=args.up_axis
        )
    
    # Create visualization with up_axis parameter
    create_visualization(pair_data, map_img, bounds, args.output, up_axis=up_axis, map_meta=map_meta)
    
    print("Done!")


if __name__ == "__main__":
    main()