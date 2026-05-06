"""
CPU-only keypoint generation script for VLM navigation evaluation.

This script samples camera poses from source views and generates keypoint pairs
without using GPU and without rendering any images.

Compared with scripts/generate_keypoints.py:
- No Gaussian model loading
- No rendering (front/pano images are not generated)
- CPU-only pose perturbation and pair sampling

Usage:
    python scripts/generate_keypoints_cpu.py \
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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm
from scipy.spatial.transform import Rotation

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene.colmap_loader import (
    read_extrinsics_text,
    read_intrinsics_text,
    qvec2rotmat,
    read_extrinsics_binary,
    read_intrinsics_binary,
)


@dataclass
class SimpleView:
    """Minimal camera view container used by CPU keypoint generation."""

    uid: int
    R: np.ndarray  # camera->world rotation
    T: np.ndarray  # world->camera translation
    image_name: str


def generate_uid(length=6):
    """Generate a random unique identifier."""
    return "".join(random.choices(string.ascii_letters + string.digits, k=length))


def local_axes_from_Rwc(R_wc):
    """Return (right, up, forward) in world coords from world->camera R."""
    R_c2w = R_wc.T
    right = R_c2w[:, 0]
    up = R_c2w[:, 1]
    forward = R_c2w[:, 2]
    return right.astype(np.float32), up.astype(np.float32), forward.astype(np.float32)


def RT_from_center(R_wc, C_world):
    """Given world->camera rotation and camera center, return (R_wc, T_wc)."""
    T = -R_wc @ C_world.reshape(3)
    return R_wc.astype(np.float32), T.astype(np.float32)


def get_camera_position(view):
    """Extract camera position from a view."""
    R_c2w = view.R
    T_wc = view.T
    return (-R_c2w @ T_wc).astype(np.float32)


def get_camera_rotation(view):
    """Extract camera rotation (world->camera) from a view."""
    return view.R.T.astype(np.float32)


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
    R_wc,
    up,
    angle_degrees,
    C_goal,
    C_init,
    max_attempts: int = 100,
):
    """Apply random horizontal rotation while enforcing init->goal facing constraint."""
    if angle_degrees <= 0:
        return R_wc

    for _ in range(max_attempts):
        angle = np.random.uniform(-angle_degrees, angle_degrees)
        quat = Rotation.from_matrix(R_wc.T)
        delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
        R_wc_new = (delta * quat).as_matrix().T.astype(np.float32)

        if check_goal_orientation(C_init, C_goal, R_wc_new):
            return R_wc_new

    print(
        f"  Warning: Could not find valid rotation after {max_attempts} attempts, "
        "using original orientation"
    )
    return R_wc


def apply_random_horizontal_translation(C, right, fwd, max_translation):
    """Apply random horizontal translation to camera position."""
    if max_translation <= 0:
        return C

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


def check_goal_orientation(init_pos, goal_pos, goal_R_wc, up_axis=1):
    """
    Check if goal's forward direction is not opposite to init->goal direction.

    Returns:
        True if cosine(goal_forward, init_to_goal_direction) > 0
    """
    init_to_goal = goal_pos - init_pos
    init_to_goal_norm = np.linalg.norm(init_to_goal)
    if init_to_goal_norm < 1e-6:
        return True

    init_to_goal_dir = init_to_goal / init_to_goal_norm

    _, _, fwd = local_axes_from_Rwc(goal_R_wc)
    cos_angle = np.dot(fwd, init_to_goal_dir)

    return cos_angle > 0


def compute_pair_distance(pair1, pair2):
    """
    Compute distance between two pairs in frame-index space.

    Uses min(init-to-init, goal-to-goal), so if either side is close,
    the two pairs are considered close.
    """
    init_dist = abs(pair1[0] - pair2[0])
    goal_dist = abs(pair1[1] - pair2[1])
    return min(init_dist, goal_dist)


def compute_min_pairwise_distance(pairs):
    """Compute minimum pairwise distance among selected pairs."""
    min_dist = np.inf
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            dist = compute_pair_distance(pairs[i], pairs[j])
            min_dist = min(min_dist, dist)
    return min_dist


def farthest_pair_sampling(valid_pairs, num_pairs, enforce_disjoint: bool = True):
    """
    Select pairs using farthest-point sampling in pair-index space.

    Args:
        valid_pairs: All valid (init_idx, goal_idx) pairs
        num_pairs: Number of pairs to sample
        enforce_disjoint: If True, no view can appear in multiple pairs
    """
    if len(valid_pairs) == 0 or num_pairs <= 0:
        return []

    pairs_array = np.array(valid_pairs)
    n_pairs = len(pairs_array)

    selected_indices = []
    min_distances = np.full(n_pairs, np.inf)
    used_views = set()

    first_idx = np.random.randint(n_pairs)
    selected_indices.append(first_idx)
    if enforce_disjoint:
        used_views.update((pairs_array[first_idx][0], pairs_array[first_idx][1]))

    first_pair = pairs_array[first_idx]
    for i in range(n_pairs):
        if i != first_idx:
            min_distances[i] = compute_pair_distance(pairs_array[i], first_pair)

    while len(selected_indices) < num_pairs:
        distances_copy = min_distances.copy()
        for idx in selected_indices:
            distances_copy[idx] = -np.inf

        if enforce_disjoint:
            for i, (init_idx, goal_idx) in enumerate(pairs_array):
                if init_idx in used_views or goal_idx in used_views:
                    distances_copy[i] = -np.inf

        farthest_idx = np.argmax(distances_copy)
        if distances_copy[farthest_idx] == -np.inf:
            break

        selected_indices.append(farthest_idx)
        if enforce_disjoint:
            used_views.update((pairs_array[farthest_idx][0], pairs_array[farthest_idx][1]))

        new_pair = pairs_array[farthest_idx]
        for i in range(n_pairs):
            if i not in selected_indices:
                dist = compute_pair_distance(pairs_array[i], new_pair)
                min_distances[i] = min(min_distances[i], dist)

    selected_pairs = [valid_pairs[i] for i in selected_indices]

    if len(selected_pairs) > 1:
        final_min_dist = compute_min_pairwise_distance(selected_pairs)
        print(
            f"  FPS sampling: selected {len(selected_pairs)} pairs "
            f"with min frame gap = {final_min_dist}"
        )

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
    """Sample pairs to approximately balance counts across distance bins."""
    if len(valid_pairs) == 0 or num_pairs <= 0:
        return []

    num_bins = max(1, int(num_bins))
    distances = np.asarray(pair_distances, dtype=np.float32)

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

    Returns:
        List of (init_idx, goal_idx) tuples (direction may be randomly swapped)
    """
    n_views = len(views)

    start_idx = view_start if view_start is not None else 0
    end_idx = view_end if view_end is not None else n_views - 1
    start_idx = max(0, start_idx)
    end_idx = min(n_views - 1, end_idx)

    print(f"  Using view range: [{start_idx}, {end_idx}] ({end_idx - start_idx + 1} views)")

    positions = np.array([get_camera_position(v) for v in views], dtype=np.float32)
    init_ups = np.array(
        [local_axes_from_Rwc(get_camera_rotation(v))[1] for v in views],
        dtype=np.float32,
    )

    valid_pairs = []
    valid_distances = []

    if frame_interval is not None:
        for i in range(start_idx, end_idx + 1):
            j = i + frame_interval
            if j >= end_idx + 1:
                continue

            diff = positions[i] - positions[j]
            dist = np.linalg.norm(diff)
            vert_diff = abs(np.dot(diff, init_ups[i]))

            if min_distance <= dist <= max_distance:
                if max_vertical_diff is None or vert_diff <= max_vertical_diff:
                    valid_pairs.append((i, j))
                    valid_distances.append(float(dist))
    else:
        for i in range(start_idx, end_idx + 1):
            if first_match_only:
                for j in range(i + 1, end_idx + 1):
                    diff = positions[i] - positions[j]
                    dist = np.linalg.norm(diff)
                    vert_diff = abs(np.dot(diff, init_ups[i]))

                    if dist >= min_distance:
                        if dist <= max_distance:
                            if max_vertical_diff is None or vert_diff <= max_vertical_diff:
                                valid_pairs.append((i, j))
                                valid_distances.append(float(dist))
                        break
            else:
                for j in range(i + 1, end_idx + 1):
                    diff = positions[i] - positions[j]
                    dist = np.linalg.norm(diff)
                    vert_diff = abs(np.dot(diff, init_ups[i]))

                    if min_distance <= dist <= max_distance:
                        if max_vertical_diff is None or vert_diff <= max_vertical_diff:
                            valid_pairs.append((i, j))
                            valid_distances.append(float(dist))

    print(f"Found {len(valid_pairs)} valid pairs meeting constraints")

    if len(valid_pairs) == 0:
        print("Warning: No valid pairs found. Try adjusting distance constraints.")
        return []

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

    selected = list(selected)
    for k, (init_idx, goal_idx) in enumerate(selected):
        if random.random() < 0.5:
            selected[k] = (goal_idx, init_idx)

    return selected


def load_colmap_views(source_path):
    """Load camera extrinsics from COLMAP reconstruction without image loading."""
    sparse_dir = os.path.join(source_path, "sparse", "0")

    try:
        cameras_extrinsic_file = os.path.join(sparse_dir, "images.bin")
        cameras_intrinsic_file = os.path.join(sparse_dir, "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        _ = read_intrinsics_binary(cameras_intrinsic_file)
    except Exception:
        cameras_extrinsic_file = os.path.join(sparse_dir, "images.txt")
        cameras_intrinsic_file = os.path.join(sparse_dir, "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        _ = read_intrinsics_text(cameras_intrinsic_file)

    records = []
    for extr in cam_extrinsics.values():
        R_c2w = np.transpose(qvec2rotmat(extr.qvec)).astype(np.float32)
        T_wc = np.asarray(extr.tvec, dtype=np.float32)
        image_name = Path(extr.name).stem
        records.append((image_name, R_c2w, T_wc))

    records.sort(key=lambda x: x[0])

    views = [
        SimpleView(uid=i, R=R_c2w, T=T_wc, image_name=image_name)
        for i, (image_name, R_c2w, T_wc) in enumerate(records)
    ]
    return views


def load_wriva_views(source_path):
    """Load camera extrinsics from transforms_train.json without image loading."""
    transforms_path = os.path.join(source_path, "transforms_train.json")
    if not os.path.exists(transforms_path):
        raise FileNotFoundError(f"WRIVA transforms file not found: {transforms_path}")

    with open(transforms_path, "r") as fp:
        contents = json.load(fp)

    records = []
    for frame in contents.get("frames", []):
        c2w = np.asarray(frame["transform_matrix"], dtype=np.float32)

        # OpenGL/Blender (Y up, Z back) -> COLMAP (Y down, Z forward)
        c2w[:3, 1:3] *= -1

        w2c = np.linalg.inv(c2w).astype(np.float32)
        R_c2w = w2c[:3, :3].T.astype(np.float32)
        T_wc = w2c[:3, 3].astype(np.float32)

        image_name = Path(frame.get("file_path", "")).stem
        records.append((image_name, R_c2w, T_wc))

    records.sort(key=lambda x: x[0])

    views = [
        SimpleView(uid=i, R=R_c2w, T=T_wc, image_name=image_name)
        for i, (image_name, R_c2w, T_wc) in enumerate(records)
    ]
    return views


def load_views_from_source(source_path):
    """Load views from source path (COLMAP or WRIVA)."""
    if os.path.exists(os.path.join(source_path, "sparse")):
        print("Detected COLMAP-style dataset")
        return load_colmap_views(source_path)

    print("Detected WRIVA-style dataset")
    return load_wriva_views(source_path)


def create_keypoint_from_view(
    view,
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

    This CPU-only variant only saves pose.json and does not render any images.
    """
    uid = generate_uid()
    save_path = os.path.join(output_path, uid)
    os.makedirs(save_path, exist_ok=True)

    C = get_camera_position(view)
    R_wc = get_camera_rotation(view)
    right, up, fwd = local_axes_from_Rwc(R_wc)

    C_new = C.copy()
    R_wc_new = R_wc.copy()

    if random_translation > 0:
        C_new = apply_random_horizontal_translation(C_new, right, fwd, random_translation)

    if force_plane_origin is not None and force_plane_normal is not None:
        C_new = project_to_plane(C_new, force_plane_origin, force_plane_normal)

    if random_rotation > 0:
        if init_position is not None:
            R_wc_new = apply_random_horizontal_rotation_with_constraint(
                R_wc_new,
                up,
                random_rotation,
                C_goal=C_new,
                C_init=init_position,
            )
        else:
            R_wc_new = apply_random_horizontal_rotation(R_wc_new, up, random_rotation)

    R_np, T_np = RT_from_center(R_wc_new, C_new)

    pose = {
        "rotation": R_np.transpose().tolist(),  # camera->world
        "translation": T_np.tolist(),
        "location": C_new.tolist(),
        "source_view_idx": int(view.uid),
    }

    with open(os.path.join(save_path, "pose.json"), "w") as fp:
        json.dump(pose, fp, indent=2)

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
    """Main function to generate keypoint pairs (CPU-only, no rendering)."""
    random.seed(seed)
    np.random.seed(seed)

    if output_dir is None:
        output_dir = model_path
    if output_csv is None:
        output_csv = os.path.join(output_dir, "uid_lst_generated.csv")

    output_dir = os.path.join(output_dir, "keypoints")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading views from {source_path}")
    views = load_views_from_source(source_path)
    print(f"Loaded {len(views)} views")

    if debug:
        debug_dir = os.path.join(output_dir, "debug_views")
        os.makedirs(debug_dir, exist_ok=True)

        start_idx = view_start if view_start is not None else 0
        end_idx = view_end if view_end is not None else len(views) - 1
        start_idx = max(0, start_idx)
        end_idx = min(len(views) - 1, end_idx)
        debug_views = views[start_idx : end_idx + 1]

        print(
            f"Debug mode: exporting camera poses for {len(debug_views)} views "
            f"(range [{start_idx}, {end_idx}])"
        )

        positions_data = []
        for idx, view in enumerate(tqdm(debug_views, desc="Exporting debug poses")):
            actual_idx = start_idx + idx
            C = get_camera_position(view)
            R_wc = get_camera_rotation(view)
            _, _, fwd = local_axes_from_Rwc(R_wc)
            positions_data.append(
                {
                    "idx": actual_idx,
                    "image_name": view.image_name,
                    "position": C.tolist(),
                    "forward": fwd.tolist(),
                    "uid": int(view.uid),
                }
            )

        positions_path = os.path.join(debug_dir, "camera_positions.json")
        with open(positions_path, "w") as fp:
            json.dump(positions_data, fp, indent=2)

        print("\nDebug export complete!")
        print(f"  Camera poses saved to: {positions_path}")
        return

    print(f"Sampling {num_pairs} keypoint pairs...")
    print(f"  Distance range: [{min_distance}, {max_distance}] meters")
    if frame_interval:
        print(f"  Frame interval: {frame_interval}")
    if max_vertical_diff:
        print(f"  Max vertical diff: {max_vertical_diff} meters")
    if first_match_only:
        print("  First match only: enabled (temporally adjacent pairs)")
    if farthest_uniform_sampling:
        print("  Uniform sampling: enabled (farthest pair sampling in frame-index space)")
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

    print(f"Generating {len(pairs)} keypoint pairs (pose only, no images)...")

    uid_pairs = []
    generated_uids = {}  # view_idx -> uid mapping
    generated_locations = {}  # view_idx -> generated location

    for init_idx, goal_idx in tqdm(pairs, desc="Generating keypoints"):
        init_pos = get_camera_position(views[init_idx])

        if init_idx not in generated_uids:
            init_uid, init_pose = create_keypoint_from_view(
                views[init_idx],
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

        if goal_idx not in generated_uids:
            goal_uid, goal_pose = create_keypoint_from_view(
                views[goal_idx],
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

    print(f"Saving {len(uid_pairs)} pairs to {output_csv}")
    with open(output_csv, "w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["init_scene", "goal_scene"])
        for init_uid, goal_uid in uid_pairs:
            writer.writerow([init_uid, goal_uid])

    metadata = {
        "cpu_only": True,
        "render_images": False,
        "num_pairs": len(uid_pairs),
        "num_keypoints": len(generated_uids),
        "min_distance": min_distance,
        "max_distance": max_distance,
        "frame_interval": frame_interval,
        "max_vertical_diff": max_vertical_diff,
        "force_same_height": force_same_height,
        "farthest_uniform_sampling": farthest_uniform_sampling,
        "distance_uniform_sampling": distance_uniform_sampling,
        "distance_bins": distance_bins,
        "allow_shared_views": allow_shared_views,
        "random_rotation": random_rotation,
        "random_translation": random_translation,
        "up_axis": up_axis,
        "seed": seed,
        "iteration": iteration,
        "ape_code": ape_code,
    }

    metadata_path = os.path.join(output_dir, "generation_metadata.json")
    with open(metadata_path, "w") as fp:
        json.dump(metadata, fp, indent=2)

    print("\nGeneration complete!")
    print(f"  Keypoints saved to: {output_dir}")
    print(f"  CSV saved to: {output_csv}")
    print(f"  Metadata saved to: {metadata_path}")
    print(f"  Total keypoints: {len(generated_uids)}")
    print(f"  Total pairs: {len(uid_pairs)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate keypoint pairs on CPU without rendering images"
    )

    # Paths
    parser.add_argument(
        "-s",
        "--source_path",
        required=True,
        type=str,
        help="Path to source data (e.g., data/24_Clark)",
    )
    parser.add_argument(
        "-m",
        "--model_path",
        required=True,
        type=str,
        help="Output root path (kept for compatibility with generate_keypoints.py)",
    )

    # Compatibility arguments (not used for rendering in CPU mode)
    parser.add_argument(
        "--iteration",
        default=-1,
        type=int,
        help="Compatibility argument; kept for CLI parity",
    )
    parser.add_argument(
        "--ape",
        default=-1000,
        type=int,
        help="Compatibility argument; kept for CLI parity",
    )

    # Sampling parameters
    parser.add_argument(
        "--num_pairs",
        default=50,
        type=int,
        help="Number of keypoint pairs to generate",
    )
    parser.add_argument(
        "--view_start",
        default=None,
        type=int,
        help="Start index for view range (inclusive)",
    )
    parser.add_argument(
        "--view_end",
        default=None,
        type=int,
        help="End index for view range (inclusive)",
    )
    parser.add_argument(
        "--min_distance",
        default=5.0,
        type=float,
        help="Minimum distance between init and goal (meters)",
    )
    parser.add_argument(
        "--max_distance",
        default=50.0,
        type=float,
        help="Maximum distance between init and goal (meters)",
    )
    parser.add_argument(
        "--frame_interval",
        default=None,
        type=int,
        help="Sample pairs with fixed frame interval (overrides distance-based sampling)",
    )
    parser.add_argument(
        "--first_match_only",
        action="store_true",
        help="For each init, only keep the first goal that meets min_distance",
    )
    parser.add_argument(
        "--farthest_uniform_sampling",
        action="store_true",
        help="Use farthest pair sampling in frame-index space",
    )
    parser.add_argument(
        "--distance_uniform_sampling",
        action="store_true",
        help="Use distance-stratified sampling to balance pair counts across distance bins",
    )
    parser.add_argument(
        "--distance_bins",
        default=5,
        type=int,
        help="Number of distance bins for --distance_uniform_sampling",
    )
    parser.add_argument(
        "--allow_shared_views",
        action="store_true",
        help="Allow init/goal views to be reused across pairs",
    )

    # Vertical constraints
    parser.add_argument(
        "--max_vertical_diff",
        default=None,
        type=float,
        help="Maximum vertical distance between pairs (meters)",
    )
    parser.add_argument(
        "--force_same_height",
        action="store_true",
        help="Force init and goal to lie on the same height plane",
    )
    parser.add_argument(
        "--up_axis",
        default=2,
        type=int,
        choices=[0, 1, 2],
        help="Vertical axis (0=X, 1=Y, 2=Z, default=2 for Z-up)",
    )

    # Perturbation parameters
    parser.add_argument(
        "--random_rotation",
        default=0.0,
        type=float,
        help="Max random horizontal rotation perturbation (degrees)",
    )
    parser.add_argument(
        "--random_translation",
        default=0.0,
        type=float,
        help="Max random horizontal translation perturbation (meters)",
    )

    # Output parameters
    parser.add_argument(
        "--output_dir",
        default=None,
        type=str,
        help="Output directory root (default: model_path)",
    )
    parser.add_argument(
        "--output_csv",
        default=None,
        type=str,
        help="Output CSV file path (default: output_dir/uid_lst_generated.csv)",
    )

    # Other
    parser.add_argument(
        "--seed",
        default=42,
        type=int,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode: export source camera positions/forward vectors only",
    )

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
