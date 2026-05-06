#!/usr/bin/env python3
"""
Visualize reconstruction camera trajectory in bird's-eye view.

The script loads cameras from a trained model via Scene, extracts camera centers as
trajectory points, renders a BEV map from Gaussian primitives, and overlays the
camera trajectory (plus optional heading arrows).

Usage:
    python scripts/visualize_reconstruction.py \
        -m outputs/24_Clark \
        -s data/24_Clark \
        --iteration 40000 \
        --split train \
        --up_axis auto \
        --heading_stride 32 \
        --heading_consecutive 4 \
        --plot_mask \
        --output outputs/24_Clark/reconstruction_bev.jpg
"""

import argparse
import os
import sys

import matplotlib.patches as patches
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

# Add project root to path
# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def auto_detect_up_axis(traj_points):
    """Detect up axis from trajectory spread."""
    if traj_points is None or len(traj_points) < 2:
        print("[Auto-Detect] Trajectory too short, defaulting to Z-up.")
        return "Z"

    points = np.asarray(traj_points, dtype=np.float32)
    x_range = points[:, 0].max() - points[:, 0].min()
    y_range = points[:, 1].max() - points[:, 1].min()
    z_range = points[:, 2].max() - points[:, 2].min()

    print(f"[Auto-Detect] Motion Ranges -> X: {x_range:.2f}m, Y: {y_range:.2f}m, Z: {z_range:.2f}m")
    ranges = {"X": x_range, "Y": y_range, "Z": z_range}
    min_axis = min(ranges, key=ranges.get)

    detected_axis = "Y" if min_axis == "Y" else "Z"
    print(f"[Auto-Detect] Detected Up-Axis: {detected_axis}")
    return detected_axis


def camera_center_to_numpy(camera):
    """Convert camera center to numpy array."""
    center = camera.camera_center
    if isinstance(center, torch.Tensor):
        center = center.detach().cpu().numpy()
    return np.asarray(center, dtype=np.float32)


def load_model_and_scene(model_path, source_path, iteration):
    """Load Gaussian model and scene cameras."""
    from arguments import ModelParams, PipelineParams, get_combined_args
    from scene import Scene
    from scene.gaussian_model import GaussianModel

    sys_argv_backup = sys.argv
    cmd_args = ["", "-m", model_path]
    if source_path is not None:
        cmd_args.extend(["-s", source_path])

    try:
        sys.argv = cmd_args
        parser_model = argparse.ArgumentParser()
        model_params = ModelParams(parser_model, sentinel=True)
        pipeline_params = PipelineParams(parser_model)
        args_model = get_combined_args(parser_model)
    finally:
        sys.argv = sys_argv_backup

    dataset = model_params.extract(args_model)
    pipeline = pipeline_params.extract(args_model)

    if not os.path.exists(dataset.source_path):
        raise FileNotFoundError(
            f"Source path does not exist: {dataset.source_path}. "
            "Please provide a valid --source_path."
        )

    print(f"Loading model from {model_path}")
    print(f"Using source path: {dataset.source_path}")

    gaussians = GaussianModel(dataset)
    scene = Scene(
        dataset,
        gaussians,
        load_iteration=iteration,
        shuffle=False,
        resolution_scales=dataset.resolution_scales,
        load_images=False,
    )
    gaussians.eval()

    bg_color = [1.0, 1.0, 1.0] if dataset.white_background else [0.0, 0.0, 0.0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    return dataset, pipeline, gaussians, scene, background


def collect_cameras(scene, split="train"):
    """Collect cameras based on split selection."""
    if split == "train":
        cameras = scene.getTrainCameras()
    elif split == "test":
        cameras = scene.getTestCameras()
    else:
        cameras = scene.getTrainCameras() + scene.getTestCameras()
    return cameras


def sort_cameras(cameras, order="image_name"):
    """Sort cameras to form a stable trajectory order."""
    if order == "image_name":
        return sorted(cameras, key=lambda cam: cam.image_name)
    if order == "uid":
        return sorted(cameras, key=lambda cam: cam.uid)
    return cameras


def mask_area_sqm(mask, bounds, img_shape):
    """Convert a binary mask area from pixels to square meters."""
    height, width = img_shape[:2]
    pixel_area = ((bounds[1] - bounds[0]) / max(width, 1)) * ((bounds[3] - bounds[2]) / max(height, 1))
    return float(mask.astype(np.float32).sum() * pixel_area)


def clean_binary_mask(mask, close_kernel=9, open_kernel=5, min_component_area=64):
    """Denoise a binary mask with morphology and small-component removal."""
    mask_bool = mask > 0

    if close_kernel > 1:
        kernel = np.ones((close_kernel, close_kernel), dtype=bool)
        mask_bool = ndimage.binary_closing(mask_bool, structure=kernel)
    if open_kernel > 1:
        kernel = np.ones((open_kernel, open_kernel), dtype=bool)
        mask_bool = ndimage.binary_opening(mask_bool, structure=kernel)

    labels, num_labels = ndimage.label(mask_bool, structure=np.ones((3, 3), dtype=np.uint8))
    if num_labels == 0:
        return np.zeros_like(mask_bool, dtype=bool)

    component_sizes = np.bincount(labels.ravel())
    keep = component_sizes >= int(min_component_area)
    keep[0] = False
    return keep[labels]


def fill_mask_holes(mask):
    """Fill enclosed holes so the interior of a mask becomes solid."""
    return ndimage.binary_fill_holes(mask > 0)


def build_reconstruction_mask(alpha_map, alpha_threshold=0.1, close_kernel=9, open_kernel=3, min_component_area=96):
    """Build a solid reconstruction mask from the rendered alpha map."""
    reconstruction_mask = clean_binary_mask(
        alpha_map >= float(alpha_threshold),
        close_kernel=close_kernel,
        open_kernel=open_kernel,
        min_component_area=min_component_area,
    )
    reconstruction_mask = fill_mask_holes(reconstruction_mask)
    reconstruction_mask = clean_binary_mask(
        reconstruction_mask,
        close_kernel=max(3, close_kernel),
        open_kernel=0,
        min_component_area=min_component_area,
    )
    return reconstruction_mask


def estimate_world_height_map(depth_map, eye_height):
    """Recover world vertical height from the top-down depth map."""
    depth_map = np.asarray(depth_map, dtype=np.float32)
    height_map = np.full_like(depth_map, np.nan, dtype=np.float32)
    valid = np.isfinite(depth_map) & (depth_map > 0)
    height_map[valid] = float(eye_height) - depth_map[valid]
    return height_map


def draw_trajectory_seed_mask(traj_pixels, shape, line_thickness=5, point_radius=4):
    """Rasterize the trajectory into a seed mask for component selection."""
    seed = Image.new("L", (shape[1], shape[0]), 0)
    draw = ImageDraw.Draw(seed)
    if len(traj_pixels) == 0:
        return np.zeros(shape[:2], dtype=bool)

    pts = [(float(px), float(py)) for px, py in traj_pixels]
    if len(pts) > 1:
        draw.line(pts, fill=1, width=max(1, int(line_thickness)))
    for px, py in traj_pixels:
        radius = max(1, int(point_radius))
        draw.ellipse(
            (
                int(round(px)) - radius,
                int(round(py)) - radius,
                int(round(px)) + radius,
                int(round(py)) + radius,
            ),
            fill=1,
        )
    return np.asarray(seed, dtype=np.uint8).astype(bool)


def build_traj_proximity_mask(traj_pixels, shape, max_distance_px):
    """Keep pixels whose nearest trajectory point is within the requested distance."""
    if len(traj_pixels) == 0:
        return np.zeros(shape[:2], dtype=bool)

    seed = np.ones(shape[:2], dtype=bool)
    rounded_pixels = np.round(traj_pixels).astype(np.int32)
    height, width = shape[:2]
    for px, py in rounded_pixels:
        if 0 <= px < width and 0 <= py < height:
            seed[py, px] = False

    distance_px = ndimage.distance_transform_edt(seed)
    return distance_px <= float(max_distance_px)


def estimate_navigable_mask(
    reconstruction_mask,
    normal_map,
    height_map,
    traj_points,
    traj_pixels,
    up_axis,
    seed_radius_px=4,
    max_traj_distance_m=15.0,
    meters_per_pixel=1.0,
    normal_threshold=0.55,
    min_component_area=96,
    seed_dilation_px=7,
    close_kernel=9,
    open_kernel=3,
):
    """
    Estimate navigable area as trajectory-connected, near-horizontal reconstructed surfaces.
    """
    _, _, idx_v = (0, 2, 1) if up_axis.upper() == "Y" else (0, 1, 2)
    vertical_alignment = np.abs(normal_map[..., idx_v])
    traj_heights = np.asarray(traj_points, dtype=np.float32)[:, idx_v]
    # max_ground_height = float(np.percentile(traj_heights, 50))
    max_ground_height = float(traj_heights.max())
    height_valid = np.isfinite(height_map) & (height_map <= max_ground_height)
    max_distance_px = max(1.0, float(max_traj_distance_m) / max(float(meters_per_pixel), 1e-6))
    proximity_valid = build_traj_proximity_mask(
        traj_pixels=traj_pixels,
        shape=reconstruction_mask.shape,
        max_distance_px=max_distance_px,
    )

    ground_like = (
        reconstruction_mask
        & np.isfinite(vertical_alignment)
        & (vertical_alignment >= float(normal_threshold))
        & height_valid
        & proximity_valid
    )
    ground_like = clean_binary_mask(
        ground_like,
        close_kernel=max(close_kernel, 11),
        open_kernel=open_kernel,
        min_component_area=min_component_area,
    )

    seed_mask = draw_trajectory_seed_mask(
        traj_pixels,
        reconstruction_mask.shape,
        line_thickness=max(3, int(seed_radius_px * 2)),
        point_radius=max(2, int(seed_radius_px)),
    )
    seed_hits = seed_mask & ground_like

    if not np.any(seed_hits):
        dilation_size = max(1, int(seed_dilation_px))
        dilated_seed = ndimage.binary_dilation(
            seed_mask,
            structure=np.ones((dilation_size, dilation_size), dtype=bool),
            iterations=1,
        )
        return clean_binary_mask(
            reconstruction_mask & dilated_seed,
            close_kernel=max(3, close_kernel),
            open_kernel=open_kernel,
            min_component_area=min_component_area,
        )

    labels, num_labels = ndimage.label(ground_like, structure=np.ones((3, 3), dtype=np.uint8))
    selected = np.zeros_like(ground_like, dtype=bool)
    touched_labels = np.unique(labels[seed_hits])
    for label_idx in touched_labels:
        if label_idx == 0:
            continue
        selected |= labels == label_idx

    selected = clean_binary_mask(
        selected,
        close_kernel=close_kernel,
        open_kernel=open_kernel,
        min_component_area=min_component_area,
    )
    return selected


def compute_mask_bbox(mask, padding_px=24):
    """Compute a padded crop box from a binary mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None

    height, width = mask.shape[:2]
    x0 = max(0, int(xs.min()) - padding_px)
    x1 = min(width, int(xs.max()) + padding_px + 1)
    y0 = max(0, int(ys.min()) - padding_px)
    y1 = min(height, int(ys.max()) + padding_px + 1)
    return x0, y0, x1, y1


def crop_bounds(bounds, img_shape, crop_box, flip_y=True):
    """Update world bounds after cropping a BEV image."""
    x_min, x_max, y_min, y_max = bounds
    height, width = img_shape[:2]
    x0, y0, x1, y1 = crop_box

    span_x = x_max - x_min
    span_y = y_max - y_min

    cropped_x_min = x_min + (x0 / max(width, 1)) * span_x
    cropped_x_max = x_min + (x1 / max(width, 1)) * span_x

    if flip_y:
        cropped_y_max = y_max - (y0 / max(height, 1)) * span_y
        cropped_y_min = y_max - (y1 / max(height, 1)) * span_y
    else:
        cropped_y_min = y_min + (y0 / max(height, 1)) * span_y
        cropped_y_max = y_min + (y1 / max(height, 1)) * span_y

    return (cropped_x_min, cropped_x_max, cropped_y_min, cropped_y_max)


def crop_array(arr, crop_box):
    """Crop an image or mask with a shared crop box."""
    if arr is None:
        return None
    x0, y0, x1, y1 = crop_box
    return arr[y0:y1, x0:x1]


def compute_bev_metrics(
    map_aux,
    bounds,
    traj_points,
    up_axis,
    map_meta,
):
    """Compute reconstruction and navigable area estimates from BEV auxiliary maps."""
    from utils.visualize_utils import bev_world_to_pixel

    alpha_map = np.squeeze(np.asarray(map_aux["alpha"], dtype=np.float32))
    normal_map = np.asarray(map_aux["normal"], dtype=np.float32)
    height_map = estimate_world_height_map(map_aux["depth"], map_aux["eye_height"])

    reconstruction_mask = build_reconstruction_mask(alpha_map)
    traj_pixels = np.array(
        [bev_world_to_pixel(p, bounds, alpha_map.shape, up_axis=up_axis, flip_y=True, map_meta=map_meta) for p in traj_points],
        dtype=np.float32,
    )

    meters_per_pixel_x = (bounds[1] - bounds[0]) / max(alpha_map.shape[1], 1)
    meters_per_pixel_y = (bounds[3] - bounds[2]) / max(alpha_map.shape[0], 1)
    meters_per_pixel = max((meters_per_pixel_x + meters_per_pixel_y) * 0.5, 1e-6)
    seed_radius_px = max(1, int(round(0.75 / meters_per_pixel)))

    navigable_mask = estimate_navigable_mask(
        reconstruction_mask=reconstruction_mask,
        normal_map=normal_map,
        height_map=height_map,
        traj_points=traj_points,
        traj_pixels=traj_pixels,
        up_axis=up_axis,
        seed_radius_px=seed_radius_px,
        meters_per_pixel=meters_per_pixel,
    )

    reconstruction_area_sqm = mask_area_sqm(reconstruction_mask, bounds, alpha_map.shape)
    navigable_area_sqm = mask_area_sqm(navigable_mask, bounds, alpha_map.shape)

    return {
        "reconstruction_mask": reconstruction_mask,
        "navigable_mask": navigable_mask,
        "reconstruction_area_sqm": reconstruction_area_sqm,
        "navigable_area_sqm": navigable_area_sqm,
        "navigable_ratio": navigable_area_sqm / max(reconstruction_area_sqm, 1e-6),
    }


def create_reconstruction_visualization(
    map_img,
    bounds,
    cameras,
    traj_points,
    up_axis,
    output_path,
    line_width=3.0,
    point_size=6,
    heading_stride=20,
    heading_consecutive=1,
    map_meta=None,
    target_fov_deg=30.0,
    flip_y=True,
    reconstruction_mask=None,
    navigable_mask=None,
    plot_mask=False,
    stats=None,
):
    """Overlay camera trajectory on a BEV map."""
    from utils.visualize_utils import build_bev_projection_meta, bev_world_to_pixel, camera_heading_from_rotation

    if map_img.max() <= 1.0:
        map_img_display = (map_img * 255).astype(np.uint8)
    else:
        map_img_display = map_img.astype(np.uint8)

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(map_img_display)

    if plot_mask and reconstruction_mask is not None and np.any(reconstruction_mask):
        recon_overlay = np.zeros((reconstruction_mask.shape[0], reconstruction_mask.shape[1], 4), dtype=np.float32)
        recon_overlay[..., 0] = 0.25
        recon_overlay[..., 1] = 0.55
        recon_overlay[..., 2] = 0.95
        recon_overlay[..., 3] = reconstruction_mask.astype(np.float32) * 0.25
        ax.imshow(recon_overlay, zorder=2)

    if plot_mask and navigable_mask is not None and np.any(navigable_mask):
        nav_overlay = np.zeros((navigable_mask.shape[0], navigable_mask.shape[1], 4), dtype=np.float32)
        nav_overlay[..., 0] = 0.00
        nav_overlay[..., 1] = 0.55
        nav_overlay[..., 2] = 0.20
        nav_overlay[..., 3] = navigable_mask.astype(np.float32) * 0.5
        ax.imshow(nav_overlay, zorder=3)

    if map_meta is None:
        map_meta = build_bev_projection_meta(bounds, traj_points, up_axis=up_axis, target_fov_deg=target_fov_deg)

    trajectory_pixels = np.array(
        [bev_world_to_pixel(p, bounds, map_img_display.shape, up_axis=up_axis, flip_y=flip_y, map_meta=map_meta) for p in traj_points],
        dtype=np.float32,
    )

    if len(trajectory_pixels) > 1:
        segments = np.stack([trajectory_pixels[:-1], trajectory_pixels[1:]], axis=1)
        line = LineCollection(
            segments,
            cmap="turbo",
            linewidths=line_width,
            alpha=0.9,
            zorder=5,
        )
        line.set_array(np.linspace(0, 1, len(segments)))
        ax.add_collection(line)

    ax.scatter(
        trajectory_pixels[:, 0],
        trajectory_pixels[:, 1],
        c="white",
        s=point_size,
        alpha=0.8,
        linewidths=0,
        zorder=6,
    )

    start_px, start_py = trajectory_pixels[0]
    end_px, end_py = trajectory_pixels[-1]

    ax.scatter([start_px], [start_py], c="green", s=220, marker="*", edgecolors="darkgreen", linewidths=2, zorder=10)
    ax.scatter([end_px], [end_py], c="red", s=220, marker="*", edgecolors="darkred", linewidths=2, zorder=10)

    ax.text(
        start_px,
        start_py - 20,
        "Start",
        fontsize=10,
        color="white",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="green", alpha=0.7),
        zorder=11,
    )
    ax.text(
        end_px,
        end_py - 20,
        "End",
        fontsize=10,
        color="white",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="red", alpha=0.7),
        zorder=11,
    )

    x_min, x_max, y_min, y_max = bounds
    max_span = max(x_max - x_min, y_max - y_min)
    heading_len = max_span * 0.03

    if heading_stride > 0 and heading_consecutive > 0:
        for block_start in range(0, len(cameras), heading_stride):
            block_end = min(block_start + heading_consecutive, len(cameras))
            for idx in range(block_start, block_end):
                cam = cameras[idx]
                heading = camera_heading_from_rotation(cam.R, up_axis=up_axis)
                if heading is None:
                    continue

                center = traj_points[idx]
                head_point = center + heading * heading_len
                hx0, hy0 = bev_world_to_pixel(center, bounds, map_img_display.shape, up_axis=up_axis, flip_y=flip_y, map_meta=map_meta)
                hx1, hy1 = bev_world_to_pixel(head_point, bounds, map_img_display.shape, up_axis=up_axis, flip_y=flip_y, map_meta=map_meta)

                heading_arrow = patches.FancyArrowPatch(
                    (hx0, hy0),
                    (hx1, hy1),
                    arrowstyle="-|>",
                    mutation_scale=18,
                    linewidth=1.8,
                    color="cyan",
                    alpha=0.9,
                    zorder=9,
                )
                heading_arrow.set_path_effects(
                    [
                        path_effects.Stroke(linewidth=3.2, foreground="black"),
                        path_effects.Normal(),
                    ]
                )
                ax.add_patch(heading_arrow)

    ax.set_title(f"Reconstruction Camera Trajectory ({len(cameras)} cameras)", fontsize=14, fontweight="bold", pad=10)
    ax.axis("off")

    legend_elements = [
        plt.Line2D([0], [0], color="white", linewidth=3, label="Trajectory"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="green", markeredgecolor="darkgreen", markersize=12, label="Start"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="red", markeredgecolor="darkred", markersize=12, label="End"),
        plt.Line2D([0], [0], color="cyan", marker=">", markersize=8, label="Camera heading"),
    ]
    if plot_mask:
        legend_elements.extend(
            [
                patches.Patch(facecolor=(0.25, 0.55, 0.95, 0.25), edgecolor="none", label="Reconstruction mask"),
                patches.Patch(facecolor=(0.00, 0.55, 0.20, 0.5), edgecolor="none", label="Navigable mask"),
            ]
        )
    ax.legend(handles=legend_elements, loc="upper right", fontsize=11, framealpha=0.9)

    if stats is not None:
        stats_text = "\n".join(
            [
                f"Reconstructed: {stats['reconstruction_area_sqm']:.2f} m^2",
                f"Navigable est.: {stats['navigable_area_sqm']:.2f} m^2",
                f"Navigable ratio: {stats['navigable_ratio'] * 100.0:.1f}%",
            ]
        )
        ax.text(
            0.02,
            0.98,
            stats_text,
            transform=ax.transAxes,
            fontsize=11,
            color="white",
            ha="left",
            va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="black", alpha=0.62),
            zorder=12,
        )

    plt.tight_layout(pad=0.3)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0.08)
    plt.close()

    print(f"Visualization saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize reconstruction camera trajectory in BEV")

    parser.add_argument("-m", "--model_path", required=True, type=str, help="Path to trained GS model")
    parser.add_argument("-s", "--source_path", default=None, type=str, help="Path to source data (overrides cfg_args)")
    parser.add_argument("--iteration", default=-1, type=int, help="Model iteration to load")
    parser.add_argument("--split", default="train", choices=["train", "test", "all"], help="Which cameras to visualize")
    parser.add_argument(
        "--camera_order",
        default="image_name",
        choices=["image_name", "uid", "none"],
        help="Order used to connect cameras into a trajectory",
    )
    parser.add_argument("--stride", default=1, type=int, help="Subsample cameras by stride")
    parser.add_argument("--max_cameras", default=None, type=int, help="Optional max number of cameras after stride")

    parser.add_argument("--up_axis", default="auto", choices=["auto", "Y", "Z"], help="Up axis for coordinate system")
    parser.add_argument("--map_resolution", default=2048, type=int, help="Resolution for BEV map")
    parser.add_argument("--size_meters", default=50.0, type=float, help="Fallback BEV size if needed")
    parser.add_argument("--padding_factor", default=0.2, type=float, help="Dynamic bounds padding factor")
    parser.add_argument("--target_fov_deg", default=30.0, type=float, help="Top-down camera FOV for BEV rendering")
    parser.add_argument("--flip_y", dest="flip_y", action="store_true", help="Flip Y axis during world->pixel projection (default)")
    parser.add_argument("--no_flip_y", dest="flip_y", action="store_false", help="Disable Y axis flip during world->pixel projection")
    parser.set_defaults(flip_y=True)

    parser.add_argument("--line_width", default=3.0, type=float, help="Trajectory line width")
    parser.add_argument("--point_size", default=6, type=float, help="Trajectory point size")
    parser.add_argument("--heading_stride", default=20, type=int, help="Global stride for heading start indices (<=0 disables)")
    parser.add_argument("--heading_consecutive", default=1, type=int, help="Draw heading arrows for N consecutive cameras in each group (<=0 disables)")
    parser.add_argument("--crop_padding_px", default=32, type=int, help="Padding in pixels when cropping blank margins")
    parser.add_argument("--plot_mask", action="store_true", help="Overlay reconstruction_mask and navigable_mask")
    parser.add_argument("--output", default="reconstruction_bev.png", type=str, help="Output image path")

    args = parser.parse_args()

    from utils.visualize_utils import render_bird_eye_view, build_bev_projection_meta

    dataset, pipeline, gaussians, scene, background = load_model_and_scene(
        model_path=args.model_path,
        source_path=args.source_path,
        iteration=args.iteration,
    )

    cameras = collect_cameras(scene, split=args.split)
    if not cameras:
        raise RuntimeError(f"No cameras found for split: {args.split}")

    cameras = sort_cameras(cameras, order=args.camera_order)

    stride = max(1, int(args.stride))
    cameras = cameras[::stride]
    if args.max_cameras is not None and args.max_cameras > 0:
        cameras = cameras[: args.max_cameras]

    if len(cameras) < 2:
        raise RuntimeError("Need at least two cameras to draw a trajectory.")

    traj_points = np.array([camera_center_to_numpy(cam) for cam in cameras], dtype=np.float32)

    if args.up_axis == "auto":
        up_axis = auto_detect_up_axis(traj_points)
    else:
        up_axis = args.up_axis.upper()
        print(f"[User] Using up-axis: {up_axis}")

    center = np.mean(traj_points, axis=0)
    key_points = [traj_points[0], traj_points[-1]]

    print(f"Rendering BEV map with {len(cameras)} camera poses...")
    with torch.no_grad():
        map_img, bounds, _, _, map_aux = render_bird_eye_view(
            gaussians,
            pipeline,
            background,
            center,
            traj_points=traj_points,
            key_points=key_points,
            size_meters=args.size_meters,
            resolution=args.map_resolution,
            focus_on_trajectory=True,
            padding_factor=args.padding_factor,
            target_fov_deg=args.target_fov_deg,
            up_axis=up_axis,
            return_aux=True,
        )

    map_meta = build_bev_projection_meta(bounds, traj_points, up_axis=up_axis, target_fov_deg=args.target_fov_deg)
    metrics = compute_bev_metrics(
        map_aux=map_aux,
        bounds=bounds,
        traj_points=traj_points,
        up_axis=up_axis,
        map_meta=map_meta,
    )

    crop_box = compute_mask_bbox(metrics["reconstruction_mask"], padding_px=max(0, int(args.crop_padding_px)))
    if crop_box is not None:
        original_shape = map_img.shape
        map_img = crop_array(map_img, crop_box)
        metrics["navigable_mask"] = crop_array(metrics["navigable_mask"], crop_box)
        metrics["reconstruction_mask"] = crop_array(metrics["reconstruction_mask"], crop_box)
        bounds = crop_bounds(bounds, original_shape, crop_box, flip_y=True)
        map_meta = build_bev_projection_meta(bounds, traj_points, up_axis=up_axis, target_fov_deg=args.target_fov_deg)

    print(f"Reconstructed area: {metrics['reconstruction_area_sqm']:.2f} m^2")
    print(f"Estimated navigable area: {metrics['navigable_area_sqm']:.2f} m^2")
    print(f"Estimated navigable ratio: {metrics['navigable_ratio'] * 100.0:.1f}%")

    create_reconstruction_visualization(
        map_img=map_img,
        bounds=bounds,
        cameras=cameras,
        traj_points=traj_points,
        up_axis=up_axis,
        output_path=args.output,
        line_width=args.line_width,
        point_size=args.point_size,
        heading_stride=args.heading_stride,
        heading_consecutive=args.heading_consecutive,
        map_meta=map_meta,
        target_fov_deg=args.target_fov_deg,
        flip_y=args.flip_y,
        reconstruction_mask=metrics["reconstruction_mask"],
        navigable_mask=metrics["navigable_mask"],
        plot_mask=args.plot_mask,
        stats=metrics,
    )

    print("Done!")


if __name__ == "__main__":
    main()
