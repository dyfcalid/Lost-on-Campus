from typing import Callable, Dict, List, Optional, Tuple, Type

import cv2
import numpy as np
import torch as th
import torch.nn.functional as F


def add_label_centered(
    img: np.ndarray,
    text: str,
    font_scale: float = 1.0,
    thickness: int = 2,
    alignment: str = "top",
    color: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    font = cv2.FONT_HERSHEY_SIMPLEX
    textsize = cv2.getTextSize(text, font, font_scale, thickness=thickness)[0]
    img = img.astype(np.uint8).copy()

    if alignment == "top":
        cv2.putText(
            img,
            text,
            ((img.shape[1] - textsize[0]) // 2, 50),
            font,
            font_scale,
            color,
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )
    elif alignment == "bottom":
        cv2.putText(
            img,
            text,
            ((img.shape[1] - textsize[0]) // 2, img.shape[0] - textsize[1]),
            font,
            font_scale,
            color,
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )
    else:
        raise ValueError("Unknown text alignment")

    return img

def tensor2rgbjet(
    tensor: th.Tensor, x_max: Optional[float] = None, x_min: Optional[float] = None
) -> np.ndarray:
    return cv2.applyColorMap(tensor2rgb(tensor, x_max=x_max, x_min=x_min), cv2.COLORMAP_JET)


def tensor2rgb(
    tensor: th.Tensor, x_max: Optional[float] = None, x_min: Optional[float] = None
) -> np.ndarray:
    x = tensor.data.cpu().numpy()
    if x_min is None:
        x_min = x.min()
    if x_max is None:
        x_max = x.max()

    gain = 255 / np.clip(x_max - x_min, 1e-3, None)
    x = (x - x_min) * gain
    x = x.clip(0.0, 255.0)
    x = x.astype(np.uint8)
    return x


def tensor2image(
    tensor: th.Tensor,
    x_max: Optional[float] = 1.0,
    x_min: Optional[float] = 0.0,
    mode: str = "rgb",
    mask: Optional[th.Tensor] = None,
    label: Optional[str] = None,
) -> np.ndarray:

    tensor = tensor.detach()

    # Apply mask
    if mask is not None:
        tensor = tensor * mask

    if len(tensor.size()) == 2:
        tensor = tensor[None]

    # Make three channel image
    assert len(tensor.size()) == 3, tensor.size()
    n_channels = tensor.shape[0]
    if n_channels == 1:
        tensor = tensor.repeat(3, 1, 1)
    elif n_channels != 3:
        raise ValueError(f"Unsupported number of channels {n_channels}.")

    # Convert to display format
    img = tensor.permute(1, 2, 0)

    if mode == "rgb":
        img = tensor2rgb(img, x_max=x_max, x_min=x_min)
    elif mode == "jet":
        # `cv2.applyColorMap` assumes input format in BGR
        img[:, :, :3] = img[:, :, [2, 1, 0]]
        img = tensor2rgbjet(img, x_max=x_max, x_min=x_min)
        # convert back to rgb
        img[:, :, :3] = img[:, :, [2, 1, 0]]
    else:
        raise ValueError(f"Unsupported mode {mode}.")

    if label is not None:
        img = add_label_centered(img, label)

    return img
    
# d: b x 1 x H x W
# screenCoords: b x 2 x H X W
# focal: b x 2 x 2
# princpt: b x 2
# out: b x 3 x H X W
def depthImgToPosCam_Batched(d, screenCoords, focal, princpt):
    p = screenCoords - princpt[:, :, None, None]
    x = (d * p[:, 0:1, :, :]) / focal[:, 0:1, 0, None, None]
    y = (d * p[:, 1:2, :, :]) / focal[:, 1:2, 1, None, None]
    return th.cat([x, y, d], dim=1)

# p: b x 3 x H x W
# out: b x 3 x H x W
def computeNormalsFromPosCam_Batched(p):
    p = F.pad(p, (1, 1, 1, 1), "replicate")
    d0 = p[:, :, 2:, 1:-1] - p[:, :, :-2, 1:-1]
    d1 = p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2]
    n = th.cross(d0, d1, dim=1)
    norm = th.norm(n, dim=1, keepdim=True)
    norm = norm + 1e-5
    norm[norm < 1e-5] = 1  # Can not backprop through this
    return -n / norm

def visualize_normal(inputs, depth_p):
    # Normals
    uv = th.stack(
        th.meshgrid(
            th.arange(depth_p.shape[2]), th.arange(depth_p.shape[1]), indexing="xy"
        ),
        dim=0,
    )[None].float().cuda()
    position = depthImgToPosCam_Batched(
        depth_p[None, ...], uv, inputs["focal"], inputs["princpt"]
    )
    normal = 0.5 * (computeNormalsFromPosCam_Batched(position) + 1.0)
    normal = normal[0, [2, 1, 0], :, :]  # legacy code assumes BGR format
    normal_p = tensor2image(normal, label="normal_p")

    return normal_p


#!/usr/bin/env python3
"""
Visualize navigation trajectory on a bird's eye view map.
Diagnostic Version: Checks bounds vs point coordinates explicitly.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import torch
import json
import argparse
import math
from argparse import ArgumentParser

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Try imports
try:
    from scene import Scene
    from scene.gaussian_model import GaussianModel
    from scene.cameras import Camera
    from arguments import ModelParams, PipelineParams
    from gaussian_renderer import render
except ImportError as e:
    print(f"Error importing project modules: {e}")
    sys.exit(1)


def render_bird_eye_view(
    gaussians,
    pipeline,
    background,
    center,
    traj_points=None,
    key_points=None,
    size_meters=50,
    resolution=1024,
    clip_height=3.0,
    focus_on_trajectory=True,
    padding_factor=1.0,
    target_fov_deg=30.0,
    up_axis='Z',
    return_aux=False,
):
    """
    Render a bird's eye view with MANDATORY bounds checking. (Remove Gaussians above height threshold)
    """
    print(f"\n[RENDER] --- Starting Render Bounds Calculation ---")
    if up_axis.upper() == 'Y':
        idx_h1, idx_h2 = 0, 2 # X, Z are horizontal
        idx_v = 1             # Y is vertical
        # In Y-Up world, usually Z maps to image "Up" (North)
        right_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        up_vec    = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        fwd_vec   = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    else: # Default to Z-up
        idx_h1, idx_h2 = 0, 1 # X, Y are horizontal
        idx_v = 2             # Z is vertical
        # In Z-Up world, usually Y maps to image "Up" (North)
        right_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        up_vec    = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        fwd_vec   = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    
    has_points = (traj_points is not None and len(traj_points) > 0) or (key_points is not None and len(key_points) > 0)
    
    if has_points:
        print("  [Mode] Dynamic Bounds (Points detected)")
        
        points_to_check = []
        if traj_points is not None:
            points_to_check.extend(list(traj_points))
        if key_points is not None:
            points_to_check.extend([p for p in key_points if p is not None])

        all_points = np.array(points_to_check)
        
        t_min_h1, t_max_h1 = all_points[:, idx_h1].min(), all_points[:, idx_h1].max()
        t_min_h2, t_max_h2 = all_points[:, idx_h2].min(), all_points[:, idx_h2].max()
        
        width_span = t_max_h1 - t_min_h1
        height_span = t_max_h2 - t_min_h2
        max_span = max(max(width_span, height_span), 5.0)
        view_span = max_span * (1 + padding_factor)
        center_h1 = (t_min_h1 + t_max_h1) / 2.0
        center_h2 = (t_min_h2 + t_max_h2) / 2.0
        
        half_span = view_span / 2.0
        h1_min = center_h1 - half_span
        h1_max = center_h1 + half_span
        h2_min = center_h2 - half_span
        h2_max = center_h2 + half_span
        
        print(f"  [Calculated Bounds] H1: [{h1_min:.2f}, {h1_max:.2f}], H2: [{h2_min:.2f}, {h2_max:.2f}]")
        print(f"  [View Span] {view_span:.2f}m (Square)")
        
        # if key_points is not None:
        #     for i, kp in enumerate(key_points):
        #         if kp is not None:
        #             g1, g2 = kp[idx_h1], kp[idx_h2]
        #             in_1 = h1_min <= g1 <= h1_max
        #             in_2 = h2_min <= g2 <= h2_max
        #             status = "OK" if (in_1 and in_2) else "FAIL (OUT OF BOUNDS)"
        #             print(f"  [Check Point {i}] ({g1:.2f}, {g2:.2f}) -> {status}")
        
    else:
        print("  [Mode] Fixed Center Size (Fallback - No points provided)")
        view_span = float(size_meters)
        half_span = view_span / 2.0
        center_h1, center_h2 = center[idx_h1], center[idx_h2]
        h1_min, h1_max = center_h1 - half_span, center_h1 + half_span
        h2_min, h2_max = center_h2 - half_span, center_h2 + half_span

    image_width = resolution
    image_height = resolution
    
    target_fov_rad = math.radians(target_fov_deg)
    required_height = (view_span / 2.0) / math.tan(target_fov_rad / 2.0)
    required_height *= 1.1 
    cam_height = max(required_height, 5.0)


    eye_pos = np.zeros(3, dtype=np.float32)
    eye_pos[idx_h1] = center_h1
    eye_pos[idx_h2] = center_h2
    avg_height = all_points[:, idx_v].mean() if has_points else center[idx_v]
    eye_pos[idx_v] = avg_height + cam_height
    R_c2w = np.column_stack([right_vec, up_vec, fwd_vec])
    R_wc = R_c2w.T
    T_wc = -R_wc @ eye_pos
    
    FoVy = target_fov_rad
    FoVx = target_fov_rad
    
    
    blank_image = torch.zeros(3, image_height, image_width, device="cuda")
    cam = Camera(
        colmap_id=-1, R=R_wc, T=T_wc, FoVx=FoVx, FoVy=FoVy,
        image=blank_image, gt_alpha_mask=None, gt_non_transient_mask=None, gt_sky_mask=None,
        image_name="bird_eye", resolution_scale=1.0, uid=9999,
        trans=np.array([0., 0., 0.]), scale=1.0, data_device="cuda"
    )
    
    with torch.no_grad():
        xyzs, vertices, normals, colors, geovalues, visible_mask = gaussians.generate_neural_gaussians(
            cam, ape_code=-1000, scaling_modifier=1.0
        )

        # Clip high gaussians (e.g., sky) to avoid top-down occlusion in BEV.
        if xyzs.shape[0] > 0:
            clip_upper = float(avg_height + clip_height)
            center_height = xyzs[:, idx_v]
            tri_max_height = vertices[:, :, idx_v].amax(dim=1)
            keep_mask = torch.logical_and(center_height <= clip_upper, tri_max_height <= clip_upper)

            total_count = int(keep_mask.numel())
            kept_count = int(keep_mask.sum().item())
            if 0 < kept_count < total_count:
                xyzs = xyzs[keep_mask]
                vertices = vertices[keep_mask]
                normals = normals[keep_mask]
                colors = colors[keep_mask]
                geovalues = geovalues[keep_mask]
                print(f"  [Height Clip] <= {clip_upper:.2f}, keeping {kept_count}/{total_count} gaussians")
            elif kept_count == 0:
                print(f"  [Height Clip] <= {clip_upper:.2f} removed all gaussians, skip clipping")
            else:
                print(f"  [Height Clip] <= {clip_upper:.2f}, keeping all gaussians")

        render_pkg = render(cam, (xyzs, vertices, normals, colors, geovalues, visible_mask), pipeline, background)
        
        alpha_mask = (render_pkg["rend_alpha"] > 0.1).float()
        background_expanded = background.view(3, 1, 1).expand(render_pkg["render"].shape)
        image = render_pkg["render"] * alpha_mask + background_expanded * (1.0 - alpha_mask)
        image = torch.clamp(image, 0.0, 1.0)
        
        rendered_img = image.permute(1, 2, 0).detach().cpu().numpy()
        if return_aux:
            alpha_img = render_pkg["rend_alpha"].squeeze(0).detach().cpu().numpy()
            normal_img = render_pkg["rend_normal"].permute(1, 2, 0).detach().cpu().numpy()
            depth_img = render_pkg["surf_depth"].squeeze(0).detach().cpu().numpy()
            count_img = render_pkg["count_accum"].detach().cpu().numpy()
            weight_img = render_pkg["weight_accum"].detach().cpu().numpy()

        rendered_img = np.flipud(rendered_img)
        if return_aux:
            alpha_img = np.flipud(alpha_img)
            normal_img = np.flipud(normal_img)
            depth_img = np.flipud(depth_img)
            count_img = np.flipud(count_img)
            weight_img = np.flipud(weight_img)

    actual_span = 2 * cam_height * math.tan(target_fov_rad / 2.0)
    
    rendered_h1_min = center_h1 - actual_span / 2
    rendered_h1_max = center_h1 + actual_span / 2
    rendered_h2_min = center_h2 - actual_span / 2
    rendered_h2_max = center_h2 + actual_span / 2
    
    final_bounds = (rendered_h1_min, rendered_h1_max, rendered_h2_min, rendered_h2_max)
    scale = (image_width / actual_span, image_height / actual_span)
    
    print(f"  [Final Bounds] {final_bounds}")

    if return_aux:
        aux = {
            "alpha": alpha_img,
            "normal": normal_img,
            "depth": depth_img,
            "count": count_img,
            "weight": weight_img,
            "avg_height": float(avg_height),
            "eye_height": float(eye_pos[idx_v]),
            "clip_upper": float(clip_upper if xyzs.shape[0] > 0 else avg_height + clip_height),
            "background_rgb": background.detach().cpu().numpy(),
        }
        return rendered_img, final_bounds, scale, final_bounds, aux

    return rendered_img, final_bounds, scale, final_bounds

def build_occupancy_map_from_gaussians(gaussians, traj_points, key_points=None, size_meters=50, resolution=1024, focus_on_trajectory=True, padding_factor=0.3):
    # Fallback to render_bird_eye_view logic for bounds consistency
    pass


def bev_axis_indices(up_axis='Z'):
    """Return (horizontal_x, horizontal_y, vertical) axis indices for a BEV frame."""
    if up_axis.upper() == 'Y':
        return 0, 2, 1
    return 0, 1, 2


def camera_heading_from_rotation(rotation_c2w, up_axis='Z'):
    """Compute normalized camera forward direction projected onto the BEV ground plane."""
    forward = np.asarray(rotation_c2w, dtype=np.float32)[:, 2].copy()
    _, _, idx_v = bev_axis_indices(up_axis)
    forward[idx_v] = 0.0
    norm = np.linalg.norm(forward)
    if norm < 1e-6:
        return None
    return forward / norm


def build_bev_projection_meta(bounds, points=None, up_axis='Z', target_fov_deg=30.0):
    """Build lightweight metadata for BEV point projection with height compensation."""
    x_min, x_max, y_min, y_max = bounds
    center_h1 = 0.5 * (x_min + x_max)
    center_h2 = 0.5 * (y_min + y_max)
    span = max(x_max - x_min, y_max - y_min)
    cam_height = span / (2.0 * math.tan(math.radians(target_fov_deg) / 2.0) + 1e-8)

    _, _, idx_v = bev_axis_indices(up_axis)
    reference_height = 0.0
    if points is not None:
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim == 2 and pts.shape[0] > 0 and pts.shape[1] > idx_v:
            reference_height = float(pts[:, idx_v].mean())

    return {
        'center_h1': float(center_h1),
        'center_h2': float(center_h2),
        'cam_height': float(cam_height),
        'reference_height': float(reference_height),
    }


def bev_world_to_pixel(loc, bounds, img_shape, up_axis='Z', flip_y=True, map_meta=None):
    """Project world point to BEV pixel. Optional map_meta adds height-based perspective compensation."""
    x_min, x_max, y_min, y_max = bounds
    height, width = img_shape[:2]

    idx_x, idx_y, idx_v = bev_axis_indices(up_axis)

    proj_x = float(loc[idx_x])
    proj_y = float(loc[idx_y])

    if map_meta is not None and len(loc) > idx_v:
        depth = map_meta['cam_height'] + (map_meta['reference_height'] - float(loc[idx_v]))
        depth = max(depth, 1e-6)
        perspective_scale = map_meta['cam_height'] / depth
        proj_x = map_meta['center_h1'] + (proj_x - map_meta['center_h1']) * perspective_scale
        proj_y = map_meta['center_h2'] + (proj_y - map_meta['center_h2']) * perspective_scale

    norm_x = (proj_x - x_min) / max((x_max - x_min), 1e-8)
    norm_y = (proj_y - y_min) / max((y_max - y_min), 1e-8)

    px = norm_x * width
    py = (1.0 - norm_y) * height if flip_y else norm_y * height
    return px, py


def visualize_trajectory_on_map(map_image, traj_points, init_point=None, goal_point=None, bounds=None, scale=None, traj_bounds=None, save_path="trajectory_map.png", up_axis='Z', map_meta=None, target_fov_deg=30.0):
    if map_image.max() <= 1.0: map_image = (map_image * 255).astype(np.uint8)
    else: map_image = map_image.astype(np.uint8)

    if bounds is None: return

    if map_meta is None:
        map_meta = build_bev_projection_meta(bounds, traj_points, up_axis=up_axis, target_fov_deg=target_fov_deg)

    def world_to_pixel(loc):
        return bev_world_to_pixel(loc, bounds, map_image.shape, up_axis=up_axis, flip_y=True, map_meta=map_meta)

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(map_image)
    
    traj_img = []
    for p in traj_points:
        px, py = world_to_pixel(p)
        traj_img.append([px, py])
    traj_img = np.array(traj_img)
    
    if len(traj_img) > 1:
        colors = plt.cm.RdYlGn_r(np.linspace(0, 1, len(traj_img)-1))
        segments = []
        segment_colors = []
        for i in range(len(traj_img)-1):
            segments.append([[traj_img[i, 0], traj_img[i, 1]], [traj_img[i+1, 0], traj_img[i+1, 1]]])
            segment_colors.append(colors[i])
        lc = LineCollection(segments, colors=segment_colors, linewidths=5, alpha=0.85, capstyle='butt', joinstyle='miter', zorder=7)
        ax.add_collection(lc)
    
    ax.scatter(traj_img[:, 0], traj_img[:, 1], c='gold', s=2, alpha=0.9, zorder=8)
    
    if init_point is not None:
        sx, sy = world_to_pixel(init_point)
        ax.scatter([sx], [sy], c='green', s=150, marker='*', edgecolors='darkgreen', linewidths=3, zorder=7, label='Start')

    if goal_point is not None:
        ex, ey = world_to_pixel(goal_point)
        ax.scatter([ex], [ey], c='red', s=650, marker='*', edgecolors='darkred', linewidths=3, zorder=10, label='Goal')

    end_point = traj_points[-1] if len(traj_points) > 0 else None
    if end_point is not None:
        ex, ey = world_to_pixel(end_point)
        ax.scatter([ex], [ey], c='yellow', s=150, marker='o', edgecolors='yellow', linewidths=3, zorder=10, label='End')

    ax.set_title('Navigation Trajectory', fontsize=18, fontweight='bold', pad=20)
    ax.legend(loc='upper right', fontsize=13)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()