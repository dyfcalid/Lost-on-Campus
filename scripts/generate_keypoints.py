"""
Automated keypoint generation script for VLM navigation evaluation.

This script samples camera poses from existing views and generates keypoint pairs
for navigation evaluation. It supports:
- Custom sampling parameters (number, frame interval, distance interval)
- Vertical distance constraints
- Random horizontal rotation and translation perturbations
- GS-based image rendering

Usage:
    python scripts/generate_keypoints.py \
        -s data/24_Clark \
        -m outputs/24_Clark \
        --min_distance 5.0 \
        --max_distance 25.0 \
        --random_rotation 360.0 \
        --max_vertical_diff 1.0 \
        --force_same_height \
        --distance_uniform_sampling \
        --distance_bins 20 \
        --num_pairs 100 \
        --output_dir outputs/24_Clark/cases_random
"""

import os
import sys
import json
import csv
import random
import string
import argparse
import numpy as np
import torch
import imageio
from PIL import Image
from tqdm import tqdm
from scipy.spatial.transform import Rotation
import py360convert as py360

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import Scene
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel
from navigation.utils import (
    RT_from_center, local_axes_from_Rwc, vis_depth,
    make_cubemap_from_base_orientation
)


def generate_uid(length=6):
    """Generate a random unique identifier."""
    return ''.join(random.choices(string.ascii_letters + string.digits, k=length))


def get_camera_position(view):
    """Extract camera position from a view."""
    if hasattr(view, 'camera_center'):
        if isinstance(view.camera_center, torch.Tensor):
            return view.camera_center.detach().cpu().numpy()
        return view.camera_center
    # Fallback: compute from R and T
    R = view.R.T  # world->camera to camera->world
    T = view.T
    return -R @ T


def get_camera_rotation(view):
    """Extract camera rotation (world->camera) from a view."""
    return view.R.T  # R is stored as camera->world, transpose to get world->camera


def compute_horizontal_distance(pos1, pos2, up_axis=1):
    """Compute horizontal distance (ignoring vertical axis)."""
    diff = pos1 - pos2
    diff[up_axis] = 0
    return np.linalg.norm(diff)


def compute_vertical_distance(pos1, pos2, up_axis=1):
    """Compute vertical distance."""
    return abs(pos1[up_axis] - pos2[up_axis])


def apply_random_horizontal_rotation(R_wc, up, angle_degrees):
    """Apply random horizontal rotation to camera orientation."""
    if angle_degrees <= 0:
        return R_wc
    
    angle = np.random.uniform(-angle_degrees, angle_degrees)
    quat = Rotation.from_matrix(R_wc.T)
    delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
    R_wc_new = (delta * quat).as_matrix().T
    return R_wc_new.astype(np.float32)

def apply_random_horizontal_rotation_with_constraint(
    R_wc, up, angle_degrees, 
    C_goal, C_init,
    max_attempts: int = 100,
):
    if angle_degrees <= 0:
        return R_wc
    
    for attempt in range(max_attempts):
        angle = np.random.uniform(-angle_degrees, angle_degrees)
        quat = Rotation.from_matrix(R_wc.T)
        delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
        R_wc_new = (delta * quat).as_matrix().T
        R_wc_new = R_wc_new.astype(np.float32)
        
        # Check orientation constraint
        if check_goal_orientation(C_init, C_goal, R_wc_new):
            return R_wc_new
    
    # If all attempts fail, return original rotation (no perturbation)
    print(f"  Warning: Could not find valid rotation after {max_attempts} attempts, using original orientation")
    return R_wc

def apply_random_horizontal_translation(C, right, fwd, max_translation):
    """Apply random horizontal translation to camera position."""
    if max_translation <= 0:
        return C
    
    # Random translation in horizontal plane (right + forward directions)
    tx = np.random.uniform(-max_translation, max_translation)
    tz = np.random.uniform(-max_translation, max_translation)
    C_new = C + tx * right + tz * fwd
    return C_new.astype(np.float32)


def project_to_plane(point, plane_origin, plane_normal, eps=1e-8):
    """Project a 3D point onto a plane defined by origin and normal."""
    p = np.asarray(point, dtype=np.float32)
    o = np.asarray(plane_origin, dtype=np.float32)
    n = np.asarray(plane_normal, dtype=np.float32)
    n_norm = np.linalg.norm(n)
    if n_norm < eps:
        return p
    n = n / n_norm
    return (p - np.dot(p - o, n) * n).astype(np.float32)


def render_keypoint_images(view, gaussians, pipeline, background, depth_scale, ape_code, face_size=512):
    """Render front view and panorama for a keypoint."""
    faces = make_cubemap_from_base_orientation(view, face_size=face_size, use_base_as="F")
    
    rendered_faces = {}
    rendered_depths = {}
    
    for key, face_cam in faces.items():
        xyzs, vertices, normals, colors, geovalues, visible_mask = \
            gaussians.generate_neural_gaussians(face_cam, ape_code=ape_code, scaling_modifier=1.)
        render_pkg = render(face_cam, (xyzs, vertices, normals, colors, geovalues, visible_mask), pipeline, background)
        
        alpha_mask = (render_pkg["rend_alpha"] > 0.1).float()
        depth = render_pkg["surf_depth"] * alpha_mask * depth_scale
        image = render_pkg["render"]
        
        rendering = torch.clamp(image, 0.0, 1.0)
        rendered_faces[key] = rendering.permute(1, 2, 0).detach().cpu().numpy()
        
        depth[depth == 0] = 100.
        rendered_depths[key] = depth.squeeze().cpu().numpy()
    
    # Generate panorama
    pano = py360.c2e(rendered_faces, 512, 1024, cube_format='dict', mode='cubic')
    pano = (np.clip(pano, 0, 1) * 255).astype(np.uint8)
    
    # Get front view
    front = (rendered_faces['F'] * 255).astype(np.uint8)
    
    return front, pano, rendered_faces, rendered_depths


def check_goal_orientation(init_pos, goal_pos, goal_R_wc, up_axis=1):
    """
    Check if goal's forward direction is not opposite to the direction from init to goal.
    
    Args:
        init_pos: Init camera position (3D numpy array)
        goal_pos: Goal camera position (3D numpy array)
        goal_R_wc: Goal camera rotation matrix (world->camera)
        up_axis: Vertical axis index
    
    Returns:
        True if cosine(goal_forward, init_to_goal_direction) > 0
    """
    # Direction from init to goal
    init_to_goal = goal_pos - init_pos
    init_to_goal_norm = np.linalg.norm(init_to_goal)
    if init_to_goal_norm < 1e-6:
        return True  # Same position, accept
    init_to_goal_dir = init_to_goal / init_to_goal_norm
    
    # Get goal's forward direction (camera looks along -Z in camera space)
    # R_wc transforms world to camera, so the camera's forward in world space is -R_wc^T * [0, 0, 1]
    # Which is equivalent to -third column of R_wc
    right, up, fwd = local_axes_from_Rwc(goal_R_wc)
    
    # Compute cosine similarity
    cos_angle = np.dot(fwd, init_to_goal_dir)
    
    return cos_angle > 0


def farthest_pair_sampling(valid_pairs, num_pairs, enforce_disjoint: bool = True):
    """
    Select pairs using farthest point sampling strategy.
    
    This ensures uniform distribution by iteratively selecting the pair
    that has maximum minimum distance to all already selected pairs.
    
    Args:
        valid_pairs: List of all valid (init_idx, goal_idx) tuples
        num_pairs: Target number of pairs to sample
        enforce_disjoint: If True, the same view cannot appear in two pairs
    
    Returns:
        List of selected pairs with uniform distribution
    """
    if len(valid_pairs) == 0 or num_pairs <= 0:
        return []
    
    # Convert to numpy for faster computation
    pairs_array = np.array(valid_pairs)  # Shape: (N, 2)
    n_pairs = len(pairs_array)
    
    # Track selected indices and minimum distances
    selected_indices = []
    min_distances = np.full(n_pairs, np.inf)  # Min distance to any selected pair
    used_views = set()
    
    # Start with a random pair (or the first one)
    first_idx = np.random.randint(n_pairs)
    selected_indices.append(first_idx)
    if enforce_disjoint:
        used_views.update((pairs_array[first_idx][0], pairs_array[first_idx][1]))
    
    # Update distances from the first selected pair
    first_pair = pairs_array[first_idx]
    for i in range(n_pairs):
        if i != first_idx:
            # Distance metric: minimum of init distance and goal distance
            # This prevents selecting pairs that share similar init or goal frames
            dist = compute_pair_distance(pairs_array[i], first_pair)
            min_distances[i] = dist
    
    # Iteratively select the farthest pair
    while len(selected_indices) < num_pairs:
        # Find the pair with maximum minimum distance to selected pairs
        # Exclude already selected pairs by setting their distance to -inf
        distances_copy = min_distances.copy()
        for idx in selected_indices:
            distances_copy[idx] = -np.inf

        # Enforce disjoint views across selected pairs.
        if enforce_disjoint:
            for i, (init_idx, goal_idx) in enumerate(pairs_array):
                if init_idx in used_views or goal_idx in used_views:
                    distances_copy[i] = -np.inf
        
        farthest_idx = np.argmax(distances_copy)
        
        if distances_copy[farthest_idx] == -np.inf:
            # All pairs are selected or no valid pairs left
            break
        
        selected_indices.append(farthest_idx)
        if enforce_disjoint:
            used_views.update((pairs_array[farthest_idx][0], pairs_array[farthest_idx][1]))
        
        # Update minimum distances
        new_pair = pairs_array[farthest_idx]
        for i in range(n_pairs):
            if i not in selected_indices:
                dist = compute_pair_distance(pairs_array[i], new_pair)
                min_distances[i] = min(min_distances[i], dist)
    
    # Return selected pairs
    selected_pairs = [valid_pairs[i] for i in selected_indices]
    
    # Report statistics
    if len(selected_pairs) > 1:
        final_min_dist = compute_min_pairwise_distance(selected_pairs)
        print(f"  FPS sampling: selected {len(selected_pairs)} pairs with min frame gap = {final_min_dist}")
    
    return selected_pairs


def distance_stratified_sampling(
    valid_pairs,
    pair_distances,
    num_pairs,
    min_distance,
    max_distance,
    num_bins: int = 5,
    enforce_disjoint: bool = True,
):
    """
    Sample pairs to approximately balance counts across distance bins.

    Args:
        valid_pairs: List of all valid (init_idx, goal_idx) tuples
        pair_distances: Distance for each pair in valid_pairs
        num_pairs: Target number of pairs to sample
        min_distance: Lower bound used to build bins
        max_distance: Upper bound used to build bins
        num_bins: Number of distance bins
        enforce_disjoint: If True, the same view cannot appear in two pairs

    Returns:
        List of selected pairs
    """
    if len(valid_pairs) == 0 or num_pairs <= 0:
        return []

    num_bins = max(1, int(num_bins))
    distances = np.asarray(pair_distances, dtype=np.float32)

    # Build inclusive bins in [min_distance, max_distance]. The last bin includes the right edge.
    edges = np.linspace(min_distance, max_distance, num_bins + 1, dtype=np.float32)
    if num_bins == 1:
        bin_ids = np.zeros(len(valid_pairs), dtype=np.int32)
    else:
        bin_ids = np.digitize(distances, edges[1:-1], right=False)

    per_bin_indices = [[] for _ in range(num_bins)]
    for idx, bin_idx in enumerate(bin_ids):
        per_bin_indices[int(bin_idx)].append(idx)

    for indices in per_bin_indices:
        random.shuffle(indices)
    candidate_counts = np.array([len(indices) for indices in per_bin_indices], dtype=np.int32)

    # Equal-count target per bin; extra quotas go to bins with more candidates.
    base = num_pairs // num_bins
    remainder = num_pairs % num_bins
    target_counts = np.full(num_bins, base, dtype=np.int32)
    if remainder > 0:
        order = np.argsort(-candidate_counts)
        for i in range(remainder):
            target_counts[order[i % num_bins]] += 1

    selected_pairs = []
    selected_pair_indices = set()
    used_views = set()
    selected_counts = np.zeros(num_bins, dtype=np.int32)

    def pop_next_valid_from_bin(bin_idx: int):
        indices = per_bin_indices[bin_idx]
        while indices:
            pair_idx = indices.pop()
            if pair_idx in selected_pair_indices:
                continue
            init_idx, goal_idx = valid_pairs[pair_idx]
            if enforce_disjoint and (init_idx in used_views or goal_idx in used_views):
                continue
            return pair_idx
        return None

    # Phase 1: fulfill per-bin quotas as much as possible.
    while len(selected_pairs) < num_pairs:
        deficits = target_counts - selected_counts
        prioritized_bins = np.argsort(-deficits)

        made_progress = False
        for bin_idx in prioritized_bins:
            if deficits[bin_idx] <= 0:
                continue
            pair_idx = pop_next_valid_from_bin(int(bin_idx))
            if pair_idx is None:
                continue

            init_idx, goal_idx = valid_pairs[pair_idx]
            selected_pairs.append((init_idx, goal_idx))
            selected_pair_indices.add(pair_idx)
            selected_counts[bin_idx] += 1
            if enforce_disjoint:
                used_views.update((init_idx, goal_idx))
            made_progress = True

            if len(selected_pairs) >= num_pairs:
                break

        if not made_progress:
            break

    # Phase 2: if some quotas are impossible, fill from any remaining valid pairs.
    if len(selected_pairs) < num_pairs:
        remaining_indices = list(range(len(valid_pairs)))
        random.shuffle(remaining_indices)
        for pair_idx in remaining_indices:
            if pair_idx in selected_pair_indices:
                continue

            init_idx, goal_idx = valid_pairs[pair_idx]
            if enforce_disjoint and (init_idx in used_views or goal_idx in used_views):
                continue

            selected_pairs.append((init_idx, goal_idx))
            selected_pair_indices.add(pair_idx)
            selected_counts[int(bin_ids[pair_idx])] += 1
            if enforce_disjoint:
                used_views.update((init_idx, goal_idx))

            if len(selected_pairs) >= num_pairs:
                break

    print("  Distance-stratified sampling summary:")
    for bin_idx in range(num_bins):
        left = edges[bin_idx]
        right = edges[bin_idx + 1]
        right_bracket = "]" if bin_idx == num_bins - 1 else ")"
        print(
            f"    bin[{left:.2f}, {right:.2f}{right_bracket}: "
            f"target={target_counts[bin_idx]}, selected={selected_counts[bin_idx]}, "
            f"candidates={candidate_counts[bin_idx]}"
        )

    if len(selected_pairs) < num_pairs:
        disjoint_msg = " with disjoint-view constraint" if enforce_disjoint else ""
        print(
            f"  Warning: only sampled {len(selected_pairs)} / {num_pairs} pairs"
            f"{disjoint_msg}."
        )

    return selected_pairs


def compute_pair_distance(pair1, pair2):
    """
    Compute distance between two pairs.
    
    Uses the minimum of init-to-init and goal-to-goal distances,
    which ensures that selected pairs don't share similar frames.
    
    Args:
        pair1: (init_idx1, goal_idx1)
        pair2: (init_idx2, goal_idx2)
    
    Returns:
        Distance metric (larger = more different)
    """
    init_dist = abs(pair1[0] - pair2[0])
    goal_dist = abs(pair1[1] - pair2[1])
    
    # Use minimum distance - if either init or goal is close, pairs are considered close
    return min(init_dist, goal_dist)


def compute_min_pairwise_distance(pairs):
    """Compute the minimum pairwise distance among all selected pairs."""
    min_dist = np.inf
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            dist = compute_pair_distance(pairs[i], pairs[j])
            min_dist = min(min_dist, dist)
    return min_dist


def sample_keypoint_pairs(
    views,
    num_pairs: int,
    view_start: int = None,
    view_end: int = None,
    min_distance: float = 5.0,
    max_distance: float = 50.0,
    frame_interval: int = None,
    max_vertical_diff: float = None,
    up_axis: int = 1,
    first_match_only: bool = False,
    farthest_uniform_sampling: bool = False,
    distance_uniform_sampling: bool = False,
    distance_bins: int = 5,
    enforce_disjoint: bool = True,
):
    """
    Sample keypoint pairs from views based on distance/frame constraints.
    
    Args:
        views: List of camera views
        num_pairs: Number of pairs to sample
        min_distance: Minimum distance between pair points
        max_distance: Maximum distance between pair points
        frame_interval: If set, sample pairs with this frame interval
        max_vertical_diff: Maximum vertical distance allowed between pairs
        up_axis: Axis index for vertical direction (default 1 for Y-up)
        view_start: Start index for view range (inclusive)
        view_end: End index for view range (inclusive)
        first_match_only: If True, for each init only keep the first goal that meets min_distance
        farthest_uniform_sampling: If True, use farthest pair sampling in frame-index space
        distance_uniform_sampling: If True, balance sampled pairs over distance bins
        distance_bins: Number of bins used by distance-uniform sampling
        enforce_disjoint: If True, the same view cannot appear in two pairs
    
    Returns:
        List of (init_idx, goal_idx) tuples (direction may be randomly swapped)
    """
    n_views = len(views)

    # Apply view range limits
    start_idx = view_start if view_start is not None else 0
    end_idx = view_end if view_end is not None else n_views - 1
    start_idx = max(0, start_idx)
    end_idx = min(n_views - 1, end_idx)
    
    print(f"  Using view range: [{start_idx}, {end_idx}] ({end_idx - start_idx + 1} views)")
    
    # Get all positions
    positions = np.array([get_camera_position(v) for v in views])
    # Use each init view's local up axis for vertical checks.
    init_ups = np.array([local_axes_from_Rwc(get_camera_rotation(v))[1] for v in views], dtype=np.float32)
    
    valid_pairs = []
    valid_distances = []
    
    if frame_interval is not None:
        # Sample based on frame interval
        for i in range(start_idx, end_idx + 1):
            j = i + frame_interval
            if j >= end_idx + 1:
                continue
            
            dist = np.linalg.norm(positions[i] - positions[j])
            vert_diff = abs(np.dot(positions[i] - positions[j], init_ups[i]))
            
            if min_distance <= dist <= max_distance:
                if max_vertical_diff is None or vert_diff <= max_vertical_diff:
                    valid_pairs.append((i, j))
                    valid_distances.append(float(dist))
    else:
        # Sample based on distance constraints
        for i in range(start_idx, end_idx + 1):
            if first_match_only:
                # only keep the first goal that meets min_distance (temporal order)
                for j in range(i + 1, end_idx + 1):
                    dist = np.linalg.norm(positions[i] - positions[j])
                    vert_diff = abs(np.dot(positions[i] - positions[j], init_ups[i]))
                    
                    if dist >= min_distance:
                        if dist <= max_distance:
                            if max_vertical_diff is None or vert_diff <= max_vertical_diff:
                                valid_pairs.append((i, j))
                                valid_distances.append(float(dist))
                        break
            else:
                # All random pairs
                for j in range(i + 1, end_idx + 1):
                    dist = np.linalg.norm(positions[i] - positions[j])
                    vert_diff = abs(np.dot(positions[i] - positions[j], init_ups[i]))
                    
                    if min_distance <= dist <= max_distance:
                        if max_vertical_diff is None or vert_diff <= max_vertical_diff:
                            valid_pairs.append((i, j))
                            valid_distances.append(float(dist))
    
    print(f"Found {len(valid_pairs)} valid pairs meeting constraints")
    
    if len(valid_pairs) == 0:
        print("Warning: No valid pairs found. Try adjusting distance constraints.")
        return []
    
    # Sample requested number of pairs.
    if distance_uniform_sampling:
        selected = distance_stratified_sampling(
            valid_pairs,
            valid_distances,
            num_pairs,
            min_distance=min_distance,
            max_distance=max_distance,
            num_bins=distance_bins,
            enforce_disjoint=enforce_disjoint,
        )
    elif farthest_uniform_sampling:
        selected = farthest_pair_sampling(valid_pairs, num_pairs, enforce_disjoint=enforce_disjoint)
    else:
        candidate_indices = list(range(len(valid_pairs)))
        random.shuffle(candidate_indices)

        selected = []
        used_views = set()
        for pair_idx in candidate_indices:
            init_idx, goal_idx = valid_pairs[pair_idx]
            if enforce_disjoint and (init_idx in used_views or goal_idx in used_views):
                continue
            selected.append((init_idx, goal_idx))
            if enforce_disjoint:
                used_views.update((init_idx, goal_idx))
            if len(selected) == num_pairs:
                break

    if len(selected) < num_pairs:
        disjoint_msg = " with disjoint-view constraint" if enforce_disjoint else ""
        print(f"  Warning: sampled {len(selected)} / {num_pairs} pairs{disjoint_msg}.")

    # Randomly swap pair direction
    selected = list(selected)
    for k, (init_idx, goal_idx) in enumerate(selected):
        if random.random() < 0.5:
            selected[k] = (goal_idx, init_idx)
    
    return selected


def create_keypoint_from_view(
    view,
    gaussians,
    pipeline,
    background,
    depth_scale,
    ape_code,
    output_path: str,
    random_rotation: float = 0.0,
    random_translation: float = 0.0,
    init_position: np.ndarray = None,
    force_plane_origin: np.ndarray = None,
    force_plane_normal: np.ndarray = None,
    up_axis: int = 1,
):
    """
    Create a keypoint from a view with optional perturbations.
    
    Args:
        view: Source camera view
        gaussians: Gaussian model
        pipeline: Rendering pipeline
        background: Background color
        depth_scale: Depth scaling factor
        ape_code: Appearance embedding code
        output_path: Path to save keypoint data
        random_rotation: Max random horizontal rotation in degrees
        random_translation: Max random horizontal translation in meters
        force_plane_origin: If set with force_plane_normal, project location to this plane
        force_plane_normal: Plane normal for force_plane_origin
        up_axis: Vertical axis index
    
    Returns:
        uid: Generated unique identifier
        pose: Pose dictionary
    """
    uid = generate_uid()
    save_path = os.path.join(output_path, uid)
    os.makedirs(save_path, exist_ok=True)
    
    # Get camera parameters
    C = get_camera_position(view)
    R_wc = get_camera_rotation(view)
    right, up, fwd = local_axes_from_Rwc(R_wc)
    
    # Apply perturbations
    C_new = C.copy()
    R_wc_new = R_wc.copy()
    
    # Random horizontal translation
    if random_translation > 0:
        C_new = apply_random_horizontal_translation(C_new, right, fwd, random_translation)
    
    # Force to init horizontal plane when requested.
    if force_plane_origin is not None and force_plane_normal is not None:
        C_new = project_to_plane(C_new, force_plane_origin, force_plane_normal)
    
    # Random horizontal rotation
    if random_rotation > 0:
        if init_position is not None:
            # This is a goal keypoint, apply constraint
            R_wc_new = apply_random_horizontal_rotation_with_constraint(
                R_wc_new, up, random_rotation, C_goal=C_new, C_init=init_position,
            )
        else:
            # This is an init keypoint, no constraint
            R_wc_new = apply_random_horizontal_rotation(R_wc_new, up, random_rotation)
    
    # Create camera view for rendering
    R_np, T_np = RT_from_center(R_wc_new, C_new)
    
    render_view = Camera(
        colmap_id=-1,
        R=R_np.transpose(), T=T_np,
        FoVx=view.FoVx, FoVy=view.FoVy,
        image=torch.zeros(3, 512, 512).cuda(),
        gt_alpha_mask=None,
        gt_non_transient_mask=None,
        gt_sky_mask=None,
        image_name=f"keypoint_{uid}",
        resolution_scale=1.0,
        uid=999,
        trans=getattr(view, "trans", np.array([0., 0., 0.])),
        scale=float(getattr(view, "scale", 1.0)),
    )
    render_view.camera_center = torch.tensor(C_new, dtype=torch.float32).cuda()
    
    # Render images
    with torch.no_grad():
        front, pano, _, _ = render_keypoint_images(
            render_view, gaussians, pipeline, background, depth_scale, ape_code
        )
    
    # Save pose
    pose = {
        "rotation": R_np.transpose().tolist(),
        "translation": T_np.tolist(),
        "location": C_new.tolist(),
        "source_view_idx": int(view.uid) if hasattr(view, 'uid') else -1,
    }
    
    with open(os.path.join(save_path, "pose.json"), 'w') as fp:
        json.dump(pose, fp, indent=2)
    
    # Save images
    imageio.imsave(os.path.join(save_path, "front.png"), front)
    imageio.imsave(os.path.join(save_path, "pano.png"), pano)
    
    return uid, pose


def generate_keypoints(
    model_path: str,
    source_path: str,
    iteration: int,
    num_pairs: int,
    view_start: int = None,
    view_end: int = None,
    min_distance: float = 5.0,
    max_distance: float = 50.0,
    frame_interval: int = None,
    first_match_only: bool = False, 
    max_vertical_diff: float = None,
    force_same_height: bool = False,
    farthest_uniform_sampling: bool = False,
    distance_uniform_sampling: bool = False,
    distance_bins: int = 5,
    allow_shared_views: bool = False,
    random_rotation: float = 0.0,
    random_translation: float = 0.0,
    output_dir: str = None,
    output_csv: str = None,
    up_axis: int = 1,
    ape_code: int = -1000,
    seed: int = 42,
    debug: bool = False,
):
    """
    Main function to generate keypoint pairs.
    
    Args:
        model_path: Path to the GS model
        iteration: Model iteration to load
        num_pairs: Number of keypoint pairs to generate
        view_start: Start index for view range (inclusive)
        view_end: End index for view range (inclusive)
        min_distance: Minimum distance between pairs
        max_distance: Maximum distance between pairs
        frame_interval: If set, use frame interval instead of distance
        first_match_only: If True, for each init only keep the first goal that meets min_distance
        max_vertical_diff: Maximum vertical difference allowed
        force_same_height: Force pairs to have same height
        farthest_uniform_sampling: If True, sample pairs using farthest pair sampling in frame-index space
        distance_uniform_sampling: If True, balance sampled pairs over distance bins
        distance_bins: Number of bins used by distance-uniform sampling
        allow_shared_views: If True, init/goal views can be reused across different pairs
        random_rotation: Random rotation perturbation (degrees)
        random_translation: Random translation perturbation (meters)
        output_dir: Output directory for keypoints
        output_csv: Output CSV file path
        up_axis: Vertical axis (0=X, 1=Y, 2=Z)
        ape_code: Appearance embedding code
        seed: Random seed
        debug: If True, render all camera views sequentially and save front views only
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Set output paths
    if output_dir is None:
        output_dir = model_path
    if output_csv is None:
        output_csv = os.path.join(output_dir, "uid_lst_generated.csv")
    
    output_dir = os.path.join(output_dir, "keypoints")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading model from {model_path}")
    
    # Create argument parser for model loading
    parser = argparse.ArgumentParser()
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    
    # Set model path
    sys.argv = ['', '-m', model_path, '-s', source_path]
    args = get_combined_args(parser)
    
    # Load model
    dataset = model_params.extract(args)
    pipeline = pipeline_params.extract(args)
    
    gaussians = GaussianModel(dataset)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False, resolution_scales=dataset.resolution_scales, load_images=False)
    gaussians.eval()
    
    # Setup background
    if dataset.random_background:
        bg_color = [np.random.random(), np.random.random(), np.random.random()]
    elif dataset.white_background:
        bg_color = [1.0, 1.0, 1.0]
    else:
        bg_color = [0.0, 0.0, 0.0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    depth_scale = scene.coordinate_inv_scaling
    
    # Get views
    views = scene.getTrainCameras()
    print(f"Loaded {len(views)} views")

    # ========== DEBUG MODE ==========
    if debug:
        debug_dir = os.path.join(output_dir, "debug_views")
        os.makedirs(debug_dir, exist_ok=True)

        # Apply view range for debug mode too
        start_idx = view_start if view_start is not None else 0
        end_idx = view_end if view_end is not None else len(views) - 1
        start_idx = max(0, start_idx)
        end_idx = min(len(views) - 1, end_idx)
        debug_views = views[start_idx:end_idx + 1]

        print(f"Debug mode: rendering {len(debug_views)} camera views (range [{start_idx}, {end_idx}))...")
        
        with torch.no_grad():
            for idx, view in enumerate(tqdm(debug_views, desc="Rendering debug views")):
                actual_idx = start_idx + idx
                # Render front view only
                front, _, _, _ = render_keypoint_images(
                    view, gaussians, pipeline, background, depth_scale, ape_code
                )
                
                # Save front view as jpg
                front_path = os.path.join(debug_dir, f"{actual_idx:06d}_front.jpg")
                imageio.imsave(front_path, front, quality=90)
                
                # Also save camera position info
                C = get_camera_position(view)
                if idx % 100 == 0:
                    print(f"  View {actual_idx}: position = {C}")
        
        # Save positions to json for reference
        positions_data = []
        for idx, view in enumerate(debug_views):
            actual_idx = start_idx + idx
            C = get_camera_position(view)
            positions_data.append({
                "idx": actual_idx,
                "position": C.tolist(),
                "uid": int(view.uid) if hasattr(view, 'uid') else actual_idx
            })
        
        positions_path = os.path.join(debug_dir, "camera_positions.json")
        with open(positions_path, 'w') as fp:
            json.dump(positions_data, fp, indent=2)
        
        print(f"\nDebug rendering complete!")
        print(f"  Front views saved to: {debug_dir}")
        print(f"  Camera positions saved to: {positions_path}")
        return
    
    # Sample pairs
    print(f"Sampling {num_pairs} keypoint pairs...")
    print(f"  Distance range: [{min_distance}, {max_distance}] meters")
    if frame_interval:
        print(f"  Frame interval: {frame_interval}")
    if max_vertical_diff:
        print(f"  Max vertical diff: {max_vertical_diff} meters")
    if first_match_only:
        print(f"  First match only: enabled (temporally adjacent pairs)")
    if farthest_uniform_sampling:
        print(f"  Uniform sampling: enabled (farthest pair sampling in frame-index space)")
    if distance_uniform_sampling:
        print(f"  Distance-uniform sampling: enabled ({distance_bins} bins)")
    if allow_shared_views:
        print("  Shared views across pairs: enabled")
    if farthest_uniform_sampling and distance_uniform_sampling:
        print("  Warning: both uniform modes enabled; distance-uniform sampling takes priority.")
    
    pairs = sample_keypoint_pairs(
        views,
        num_pairs=num_pairs,
        view_start=view_start,
        view_end=view_end,
        min_distance=min_distance,
        max_distance=max_distance,
        frame_interval=frame_interval,
        max_vertical_diff=max_vertical_diff,
        up_axis=up_axis,
        first_match_only=first_match_only,
        farthest_uniform_sampling=farthest_uniform_sampling,
        distance_uniform_sampling=distance_uniform_sampling,
        distance_bins=distance_bins,
        enforce_disjoint=not allow_shared_views,
    )
    
    if len(pairs) == 0:
        print("No valid pairs found. Exiting.")
        return
    
    print(f"Generating {len(pairs)} keypoint pairs...")
    
    # Generate keypoints and collect UIDs
    uid_pairs = []
    generated_uids = {}  # view_idx -> uid mapping
    generated_locations = {}  # view_idx -> generated location
    
    with torch.no_grad():
        for init_idx, goal_idx in tqdm(pairs, desc="Generating keypoints"):
            # Determine heights for force_same_height option
            init_pos = get_camera_position(views[init_idx])
            goal_pos = get_camera_position(views[goal_idx])
            
            # Create init keypoint if not already created
            if init_idx not in generated_uids:
                init_uid, init_pose = create_keypoint_from_view(
                    views[init_idx],
                    gaussians, pipeline, background, depth_scale, ape_code,
                    output_dir,
                    random_rotation=random_rotation,
                    random_translation=random_translation,
                    up_axis=up_axis,
                    init_position=None,
                )
                generated_uids[init_idx] = init_uid
                generated_locations[init_idx] = np.array(init_pose["location"], dtype=np.float32)
                print(f"  Created init keypoint: {init_uid} (view {init_idx})")
            else:
                init_uid = generated_uids[init_idx]

            if init_idx in generated_locations:
                init_pos_for_goal = generated_locations[init_idx]
            else:
                init_pos_for_goal = np.array(init_pos, dtype=np.float32)

            force_plane_normal = None
            if force_same_height:
                _, force_plane_normal, _ = local_axes_from_Rwc(get_camera_rotation(views[init_idx]))
            
            # Create goal keypoint if not already created
            if goal_idx not in generated_uids:
                goal_uid, goal_pose = create_keypoint_from_view(
                    views[goal_idx],
                    gaussians, pipeline, background, depth_scale, ape_code,
                    output_dir,
                    random_rotation=random_rotation,
                    random_translation=random_translation,
                    force_plane_origin=init_pos_for_goal if force_same_height else None,
                    force_plane_normal=force_plane_normal,
                    up_axis=up_axis,
                    init_position=init_pos_for_goal,
                )
                generated_uids[goal_idx] = goal_uid
                generated_locations[goal_idx] = np.array(goal_pose["location"], dtype=np.float32)
                print(f"  Created goal keypoint: {goal_uid} (view {goal_idx})")
            else:
                goal_uid = generated_uids[goal_idx]
            
            uid_pairs.append((init_uid, goal_uid))
    
    # Save CSV
    print(f"Saving {len(uid_pairs)} pairs to {output_csv}")
    with open(output_csv, 'w', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['init_scene', 'goal_scene'])
        for init_uid, goal_uid in uid_pairs:
            writer.writerow([init_uid, goal_uid])
    
    # Save metadata
    metadata = {
        'num_pairs': len(uid_pairs),
        'num_keypoints': len(generated_uids),
        'min_distance': min_distance,
        'max_distance': max_distance,
        'frame_interval': frame_interval,
        'max_vertical_diff': max_vertical_diff,
        'force_same_height': force_same_height,
        'farthest_uniform_sampling': farthest_uniform_sampling,
        'distance_uniform_sampling': distance_uniform_sampling,
        'distance_bins': distance_bins,
        'allow_shared_views': allow_shared_views,
        'random_rotation': random_rotation,
        'random_translation': random_translation,
        'up_axis': up_axis,
        'seed': seed,
    }
    
    metadata_path = os.path.join(output_dir, "generation_metadata.json")
    with open(metadata_path, 'w') as fp:
        json.dump(metadata, fp, indent=2)
    
    print(f"\nGeneration complete!")
    print(f"  Keypoints saved to: {output_dir}")
    print(f"  CSV saved to: {output_csv}")
    print(f"  Metadata saved to: {metadata_path}")
    print(f"  Total keypoints: {len(generated_uids)}")
    print(f"  Total pairs: {len(uid_pairs)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate keypoint pairs for VLM navigation evaluation")
    
    # Model parameters
    parser.add_argument("-s", "--source_path", required=True, type=str,
                        help="Path to the source data (e.g., data/24_Clark)")
    parser.add_argument("-m", "--model_path", required=True, type=str,
                        help="Path to the trained GS model")
    parser.add_argument("--iteration", default=-1, type=int,
                        help="Model iteration to load (-1 for latest)")
    parser.add_argument("--ape", default=-1000, type=int,
                        help="Appearance embedding code")
    
    # Sampling parameters
    parser.add_argument("--num_pairs", default=50, type=int,
                        help="Number of keypoint pairs to generate")
    parser.add_argument("--view_start", default=None, type=int,
                        help="Start index for view range (inclusive)")
    parser.add_argument("--view_end", default=None, type=int,
                        help="End index for view range (inclusive)")
    parser.add_argument("--min_distance", default=5.0, type=float,
                        help="Minimum distance between init and goal (meters)")
    parser.add_argument("--max_distance", default=50.0, type=float,
                        help="Maximum distance between init and goal (meters)")
    parser.add_argument("--frame_interval", default=None, type=int,
                        help="Sample pairs with fixed frame interval (overrides distance-based sampling)")
    parser.add_argument("--first_match_only", action="store_true",
                        help="For each init, only keep the first goal that meets min_distance (temporally adjacent)")
    parser.add_argument("--farthest_uniform_sampling", action="store_true",
                        help="Use farthest pair sampling in frame-index space")
    parser.add_argument("--distance_uniform_sampling", action="store_true",
                        help="Use distance-stratified sampling to balance pair counts across distance bins")
    parser.add_argument("--distance_bins", default=5, type=int,
                        help="Number of distance bins for --distance_uniform_sampling")
    parser.add_argument("--allow_shared_views", action="store_true",
                        help="Allow init/goal views to be reused across pairs")
    
    # Vertical constraints
    parser.add_argument("--max_vertical_diff", default=None, type=float,
                        help="Maximum vertical distance between pairs (meters)")
    parser.add_argument("--force_same_height", action="store_true",
                        help="Force init and goal to have the same height")
    parser.add_argument("--up_axis", default=2, type=int, choices=[0, 1, 2],
                        help="Vertical axis (0=X, 1=Y, 2=Z, default=2 for Z-up)")
    
    # Perturbation parameters
    parser.add_argument("--random_rotation", default=0.0, type=float,
                        help="Max random horizontal rotation perturbation (degrees)")
    parser.add_argument("--random_translation", default=0.0, type=float,
                        help="Max random horizontal translation perturbation (meters)")
    
    # Output parameters
    parser.add_argument("--output_dir", default=None, type=str,
                        help="Output directory for keypoints (default: model_path/keypoint)")
    parser.add_argument("--output_csv", default=None, type=str,
                        help="Output CSV file path (default: eval/uid_lst_generated.csv)")
    
    # Other
    parser.add_argument("--seed", default=42, type=int,
                        help="Random seed for reproducibility")
    parser.add_argument("--debug", action="store_true",
                        help="Debug mode: render all camera views sequentially and save front views only")
    
    args = parser.parse_args()
    
    generate_keypoints(
        model_path=args.model_path,
        source_path=args.source_path,
        iteration=args.iteration,
        num_pairs=args.num_pairs,
        view_start=args.view_start,
        view_end=args.view_end,
        min_distance=args.min_distance,
        max_distance=args.max_distance,
        frame_interval=args.frame_interval,
        first_match_only=args.first_match_only,
        max_vertical_diff=args.max_vertical_diff,
        force_same_height=args.force_same_height,
        farthest_uniform_sampling=args.farthest_uniform_sampling,
        distance_uniform_sampling=args.distance_uniform_sampling,
        distance_bins=args.distance_bins,
        allow_shared_views=args.allow_shared_views,
        random_rotation=args.random_rotation,
        random_translation=args.random_translation,
        output_dir=args.output_dir,
        output_csv=args.output_csv,
        up_axis=args.up_axis,
        ape_code=args.ape,
        seed=args.seed,
        debug=args.debug,
    )