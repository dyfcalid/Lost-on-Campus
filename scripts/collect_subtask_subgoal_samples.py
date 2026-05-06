"""
Collect sub-goal selection QA samples from raw camera reconstruction data.

Task description
----------------
Given an **init image** (start view) and a **goal image** (target view), the
VLM must select the correct **sub-goal image** from 4 candidate images. The
correct sub-goal sits along the trajectory between init and goal (a plausible
intermediate viewpoint a navigation agent would pass through). The 3
distractors are sampled from outside the [init, goal] trajectory range.

This evaluates the VLM's ability to:
  * read visual cues from init / goal images,
  * plan a plausible intermediate viewpoint along a path between them.

Sampling strategy (per scene)
-----------------------------
For each scene under ``--data_root`` (default: ``data``), camera extrinsics
are loaded directly from the COLMAP / WRIVA reconstruction (no Gaussian
model loading required). The temporal order is given by sorting frames by
image name.

For each (init, goal) pair drawn from the trajectory:
  1. straight-line distance is in [--min_distance, --max_distance];
  2. the original camera rotations (optionally perturbed by
     ``--random_rotation`` deg around their up axes) satisfy:

       * angle(init_fwd, init->goal direction)  <= --max_view_angle
       * angle(goal_fwd, init->goal direction)  <= --max_view_angle
       * angle(init_fwd, goal_fwd)              <= --max_view_angle

     (default 90 deg, ensuring view coverage and direction consistency).

The correct sub-goal is a frame whose trajectory index lies in the middle
fraction (``--mid_low_frac`` .. ``--mid_high_frac``) of [i, j]; its rotation
is the slerp of init/goal rotations at t=0.5.

The 3 distractors are sampled from indices < i - ``--end_gap`` (side A) or
> j + ``--end_gap`` (side B) such that:

  * they are NOT all on the same side;
  * each distractor is within ``--max_distractor_distance`` of init or goal;
  * each distractor's rotation is random but stays within --max_view_angle of
    init OR goal forward direction;
  * at least one distractor's facing azimuth lies (horizontally) between
    init's and goal's azimuths.

Output is a JSON file mirroring the structure of
``collect_subtask_action_samples.py`` (metadata + samples list, with optional
``--clean_data`` minimal mode).

Usage
-----
    python scripts/collect_subtask_subgoal_samples.py \
        --data_root data \
        --scenes 24_Clark 28_Garland \
        --output eval/subtask_subgoal_samples.json \
        --min_distance 5.0 \
        --max_distance 25.0 \
        --min_frame_gap 10 \
        --max_frame_gap 100 \
        --max_distractor_distance 10.0 \
        --random_rotation 360.0 \
        --max_pairs_per_scene 100 \
        --seed 42 \
        --clean_data \
        --total_samples 1000
"""

import argparse
import glob
import importlib.util
import json
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _load_colmap_loader_module():
    """Import ``scene.colmap_loader`` directly (skipping the heavy ``scene/__init__``)."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    module_path = os.path.join(project_root, "scene", "colmap_loader.py")
    spec = importlib.util.spec_from_file_location("colmap_loader", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load colmap_loader from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_colmap_loader = _load_colmap_loader_module()
qvec2rotmat = _colmap_loader.qvec2rotmat
read_extrinsics_binary = _colmap_loader.read_extrinsics_binary
read_extrinsics_text = _colmap_loader.read_extrinsics_text
read_intrinsics_binary = _colmap_loader.read_intrinsics_binary
read_intrinsics_text = _colmap_loader.read_intrinsics_text


# ============================================================
# Constants
# ============================================================

OPTION_LETTERS = ['A', 'B', 'C', 'D']  # 1 correct + 3 distractors
NUM_OPTIONS = len(OPTION_LETTERS)


# ============================================================
# Camera view container & loaders (CPU-only, no rendering)
# ============================================================

@dataclass
class SimpleView:
    """Minimal camera view container for sub-goal sampling."""

    uid: int
    R_c2w: np.ndarray  # camera->world rotation (3x3)
    T_wc: np.ndarray   # world->camera translation (3,)
    image_name: str


def load_colmap_views(source_path: str) -> List[SimpleView]:
    """Load COLMAP camera extrinsics from ``<source_path>/sparse/0``."""
    sparse_dir = os.path.join(source_path, "sparse", "0")

    try:
        cam_extrinsics = read_extrinsics_binary(os.path.join(sparse_dir, "images.bin"))
        _ = read_intrinsics_binary(os.path.join(sparse_dir, "cameras.bin"))
    except Exception:
        cam_extrinsics = read_extrinsics_text(os.path.join(sparse_dir, "images.txt"))
        _ = read_intrinsics_text(os.path.join(sparse_dir, "cameras.txt"))

    records = []
    for extr in cam_extrinsics.values():
        R_c2w = np.transpose(qvec2rotmat(extr.qvec)).astype(np.float32)
        T_wc = np.asarray(extr.tvec, dtype=np.float32)
        image_name = Path(extr.name).stem
        records.append((image_name, R_c2w, T_wc))

    records.sort(key=lambda x: x[0])
    return [
        SimpleView(uid=i, R_c2w=R_c2w, T_wc=T_wc, image_name=image_name)
        for i, (image_name, R_c2w, T_wc) in enumerate(records)
    ]


def load_wriva_views(source_path: str) -> List[SimpleView]:
    """Load WRIVA-style camera extrinsics from ``transforms_train.json``."""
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
    return [
        SimpleView(uid=i, R_c2w=R_c2w, T_wc=T_wc, image_name=image_name)
        for i, (image_name, R_c2w, T_wc) in enumerate(records)
    ]


def load_views_from_source(source_path: str) -> List[SimpleView]:
    """Auto-detect and load camera views from a scene source directory."""
    if os.path.isdir(os.path.join(source_path, "sparse")):
        return load_colmap_views(source_path)
    return load_wriva_views(source_path)


# ============================================================
# Pose helpers
# ============================================================

def get_camera_position(view: SimpleView) -> np.ndarray:
    """World-space camera center: C = -R_c2w @ T_wc."""
    return (-view.R_c2w @ view.T_wc).astype(np.float32)


def get_camera_Rwc(view: SimpleView) -> np.ndarray:
    """World-to-camera rotation."""
    return view.R_c2w.T.astype(np.float32)


def local_axes_from_Rwc(R_wc: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (right, up, forward) axes in world coords from world->camera R."""
    R_c2w = R_wc.T
    right = R_c2w[:, 0].astype(np.float32)
    up = R_c2w[:, 1].astype(np.float32)
    forward = R_c2w[:, 2].astype(np.float32)
    return right, up, forward


def angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle in degrees between two 3D vectors."""
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_a)))


def slerp_Rwc(R1: np.ndarray, R2: np.ndarray, t: float) -> np.ndarray:
    """Spherical interpolation between two world->camera rotations."""
    rots = Rotation.from_matrix(np.stack([R1, R2], axis=0))
    return Slerp([0.0, 1.0], rots)(float(t)).as_matrix().astype(np.float32)


def perturb_rotation_around_up(
    R_wc: np.ndarray, perturb_deg: float, rng: random.Random,
) -> np.ndarray:
    """Rotate R_wc by a uniform random angle in [-perturb_deg, perturb_deg] around its up axis."""
    if perturb_deg <= 0:
        return R_wc.copy()
    _, up, _ = local_axes_from_Rwc(R_wc)
    angle = rng.uniform(-perturb_deg, perturb_deg)
    delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
    quat = Rotation.from_matrix(R_wc.T)
    return (delta * quat).as_matrix().T.astype(np.float32)


def random_rotation_around_up(
    R_wc: np.ndarray, rng: random.Random,
) -> np.ndarray:
    """Replace yaw with a uniform random value in [-180, 180] around the up axis."""
    return perturb_rotation_around_up(R_wc, 180.0, rng)


def project_horizontal(v: np.ndarray, up_axis: int = 1) -> np.ndarray:
    """Project a 3D vector onto the horizontal plane orthogonal to ``up_axis``."""
    out = v.copy().astype(np.float32)
    out[up_axis] = 0.0
    return out


def horizontal_angle_signed(v_from: np.ndarray, v_to: np.ndarray, up: np.ndarray) -> float:
    """Signed horizontal angle (deg) from v_from to v_to about ``up`` (right-hand rule)."""
    a = project_horizontal_about_up(v_from, up)
    b = project_horizontal_about_up(v_to, up)
    n_a = float(np.linalg.norm(a))
    n_b = float(np.linalg.norm(b))
    if n_a < 1e-6 or n_b < 1e-6:
        return 0.0
    a /= n_a
    b /= n_b
    cos_a = float(np.clip(np.dot(a, b), -1.0, 1.0))
    sin_a = float(np.dot(np.cross(a, b), up / (np.linalg.norm(up) + 1e-12)))
    return float(np.degrees(np.arctan2(sin_a, cos_a)))


def project_horizontal_about_up(v: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Remove the component of ``v`` along ``up`` (general up vector)."""
    up_norm = float(np.linalg.norm(up))
    if up_norm < 1e-6:
        return v.astype(np.float32).copy()
    up_unit = up / up_norm
    return (v - np.dot(v, up_unit) * up_unit).astype(np.float32)


def is_signed_angle_between(angle: float, lo: float, hi: float) -> bool:
    """Check if *angle* (deg) lies on the shorter arc from *lo* to *hi* (both in deg)."""
    def wrap(a: float) -> float:
        return ((a + 180.0) % 360.0) - 180.0
    lo = wrap(lo)
    hi = wrap(hi)
    a = wrap(angle)
    diff = wrap(hi - lo)  # signed shorter arc from lo to hi
    rel = wrap(a - lo)    # signed offset of angle from lo
    if diff >= 0:
        return 0.0 <= rel <= diff
    return diff <= rel <= 0.0


# ============================================================
# Direction-consistency check for (init, goal) pairs
# ============================================================

def check_pair_directions(
    init_pos: np.ndarray,
    init_R: np.ndarray,
    goal_pos: np.ndarray,
    goal_R: np.ndarray,
    max_view_angle: float = 90.0,
) -> bool:
    """Check that init/goal forward dirs and init->goal line are within max_view_angle of each other."""
    diff = goal_pos - init_pos
    if float(np.linalg.norm(diff)) < 1e-6:
        return False
    init_fwd = local_axes_from_Rwc(init_R)[2]
    goal_fwd = local_axes_from_Rwc(goal_R)[2]

    if angle_between_vectors(init_fwd, diff) > max_view_angle:
        return False
    if angle_between_vectors(goal_fwd, diff) > max_view_angle:
        return False
    if angle_between_vectors(init_fwd, goal_fwd) > max_view_angle:
        return False
    return True


def randomize_pair_rotations(
    init_pos: np.ndarray,
    init_R: np.ndarray,
    goal_pos: np.ndarray,
    goal_R: np.ndarray,
    random_rotation: float,
    max_view_angle: float,
    rng: random.Random,
    max_attempts: int = 50,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Apply random yaw perturbations to init/goal rotations subject to direction constraints.

    Returns ``(init_R_new, goal_R_new)`` or ``None`` if no valid perturbation found.
    A ``random_rotation`` of 0 means "use original rotations" -- still validated
    against the direction constraints.
    """
    if random_rotation <= 0:
        if check_pair_directions(init_pos, init_R, goal_pos, goal_R, max_view_angle):
            return init_R.copy(), goal_R.copy()
        return None

    for _ in range(max_attempts):
        cand_init = perturb_rotation_around_up(init_R, random_rotation, rng)
        cand_goal = perturb_rotation_around_up(goal_R, random_rotation, rng)
        if check_pair_directions(init_pos, cand_init, goal_pos, cand_goal, max_view_angle):
            return cand_init, cand_goal
    return None


# ============================================================
# Sub-goal candidate sampling (per (init, goal) pair)
# ============================================================

def pick_subgoal_index(
    i: int, j: int, mid_low_frac: float, mid_high_frac: float, rng: random.Random,
) -> int:
    """Pick a trajectory index in the middle fraction of [i, j]."""
    mid_low_frac = max(0.0, min(0.5, mid_low_frac))
    mid_high_frac = max(0.5, min(1.0, mid_high_frac))
    span = j - i
    lo = i + max(1, int(round(span * mid_low_frac)))
    hi = i + min(span - 1, int(round(span * mid_high_frac)))
    if hi < lo:
        hi = lo
    return rng.randint(lo, hi)


def find_distractor_rotation_for_pair(
    base_R: np.ndarray,
    init_fwd: np.ndarray,
    goal_fwd: np.ndarray,
    rng: random.Random,
    max_view_angle: float,
    must_be_between: bool,
    init_az: float,
    goal_az: float,
    up_ref: np.ndarray,
    max_attempts: int = 60,
) -> Optional[Tuple[np.ndarray, bool]]:
    """Build a randomly-yawed rotation that satisfies the distractor angle constraints.

    Returns (R_new, is_between) where ``is_between`` indicates whether the
    new forward azimuth lies on the shorter arc between init's and goal's
    forward azimuths. If ``must_be_between`` is True the function only
    returns a rotation that is between.
    """
    for _ in range(max_attempts):
        cand_R = random_rotation_around_up(base_R, rng)
        cand_fwd = local_axes_from_Rwc(cand_R)[2]
        within_init = angle_between_vectors(cand_fwd, init_fwd) <= max_view_angle
        within_goal = angle_between_vectors(cand_fwd, goal_fwd) <= max_view_angle
        if not (within_init or within_goal):
            continue

        cand_az = horizontal_angle_signed(np.array([1.0, 0.0, 0.0]), cand_fwd, up_ref)
        between = is_signed_angle_between(cand_az, init_az, goal_az)

        if must_be_between and not between:
            continue
        return cand_R.astype(np.float32), bool(between)
    return None


def gather_distractor_candidates(
    positions: np.ndarray,
    init_idx: int,
    goal_idx: int,
    init_pos: np.ndarray,
    goal_pos: np.ndarray,
    end_gap: int,
    max_distractor_distance: float,
) -> Tuple[List[int], List[int]]:
    """Return (side_A_indices, side_B_indices) of trajectory frames eligible as distractors.

    Side A: indices < init_idx - end_gap with min(d_to_init, d_to_goal) <= threshold.
    Side B: indices > goal_idx + end_gap with min(d_to_init, d_to_goal) <= threshold.
    """
    n = len(positions)
    side_a, side_b = [], []
    
    a_end = max(0, init_idx - end_gap)
    b_start = min(n, goal_idx + end_gap + 1)
    
    if a_end > 0:
        pos_a = positions[:a_end]
        d_init_a = np.linalg.norm(pos_a - init_pos, axis=-1)
        d_goal_a = np.linalg.norm(pos_a - goal_pos, axis=-1)
        valid_a = np.minimum(d_init_a, d_goal_a) <= max_distractor_distance
        side_a = np.nonzero(valid_a)[0].tolist()
        
    if b_start < n:
        pos_b = positions[b_start:]
        d_init_b = np.linalg.norm(pos_b - init_pos, axis=-1)
        d_goal_b = np.linalg.norm(pos_b - goal_pos, axis=-1)
        valid_b = np.minimum(d_init_b, d_goal_b) <= max_distractor_distance
        side_b = (np.nonzero(valid_b)[0] + b_start).tolist()
        
    return side_a, side_b


def select_distractor_indices(
    side_a: Sequence[int],
    side_b: Sequence[int],
    rng: random.Random,
    num_needed: int = 3,
) -> Optional[List[int]]:
    """Pick *num_needed* distractor indices, not all from the same side.

    Splits as 1+2 or 2+1 (when num_needed=3). At least one from each side.
    """
    if not side_a or not side_b:
        return None
    if len(side_a) + len(side_b) < num_needed:
        return None

    # Distribute counts: at least one per side.
    if num_needed == 3:
        if rng.random() < 0.5 and len(side_a) >= 1 and len(side_b) >= 2:
            n_a, n_b = 1, 2
        elif len(side_a) >= 2 and len(side_b) >= 1:
            n_a, n_b = 2, 1
        elif len(side_a) >= 1 and len(side_b) >= 2:
            n_a, n_b = 1, 2
        else:
            return None
    else:
        # Generic split, ensure both sides represented.
        n_a = rng.randint(1, num_needed - 1)
        n_b = num_needed - n_a
        if n_a > len(side_a) or n_b > len(side_b):
            n_a = min(n_a, len(side_a))
            n_b = num_needed - n_a
            if n_a < 1 or n_b < 1 or n_b > len(side_b):
                return None

    pick_a = rng.sample(list(side_a), n_a)
    pick_b = rng.sample(list(side_b), n_b)
    return pick_a + pick_b


def build_subgoal_sample(
    views: List[SimpleView],
    positions: np.ndarray,
    init_idx: int,
    goal_idx: int,
    rng: random.Random,
    *,
    random_rotation: float,
    max_view_angle: float,
    mid_low_frac: float,
    mid_high_frac: float,
    end_gap: int,
    max_distractor_distance: float,
) -> Optional[Dict[str, Any]]:
    """Try to assemble one full sub-goal QA sample for a given (init, goal) pair."""
    init_view = views[init_idx]
    goal_view = views[goal_idx]
    init_pos = positions[init_idx]
    goal_pos = positions[goal_idx]
    init_R_orig = get_camera_Rwc(init_view)
    goal_R_orig = get_camera_Rwc(goal_view)

    # Step 1: choose (possibly randomized) init/goal rotations satisfying direction constraints.
    pair_rots = randomize_pair_rotations(
        init_pos, init_R_orig, goal_pos, goal_R_orig,
        random_rotation=random_rotation,
        max_view_angle=max_view_angle,
        rng=rng,
    )
    if pair_rots is None:
        return None
    init_R, goal_R = pair_rots
    init_fwd = local_axes_from_Rwc(init_R)[2]
    goal_fwd = local_axes_from_Rwc(goal_R)[2]
    up_ref = local_axes_from_Rwc(init_R)[1]

    # Compute reference azimuths once (relative to a fixed in-plane axis).
    ref_x = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    init_az = horizontal_angle_signed(ref_x, init_fwd, up_ref)
    goal_az = horizontal_angle_signed(ref_x, goal_fwd, up_ref)

    # Step 2: pick a sub-goal index and its rotation (slerp midpoint of init/goal).
    sub_idx = pick_subgoal_index(init_idx, goal_idx, mid_low_frac, mid_high_frac, rng)
    sub_pos = positions[sub_idx]
    sub_R = slerp_Rwc(init_R, goal_R, 0.5)

    # Step 3: gather distractor candidates from outside [init, goal] range.
    side_a, side_b = gather_distractor_candidates(
        positions=positions,
        init_idx=init_idx,
        goal_idx=goal_idx,
        init_pos=init_pos,
        goal_pos=goal_pos,
        end_gap=end_gap,
        max_distractor_distance=max_distractor_distance,
    )
    distractor_indices = select_distractor_indices(side_a, side_b, rng, num_needed=3)
    if distractor_indices is None:
        return None

    # Step 4: assign each distractor a rotation; ensure at least one is "between".
    distractor_rotations: List[np.ndarray] = []
    distractor_between_flags: List[bool] = []
    success = False
    for d_idx in distractor_indices:
        base_R = get_camera_Rwc(views[d_idx])
        result = find_distractor_rotation_for_pair(
            base_R=base_R,
            init_fwd=init_fwd,
            goal_fwd=goal_fwd,
            rng=rng,
            max_view_angle=max_view_angle,
            must_be_between=False,
            init_az=init_az,
            goal_az=goal_az,
            up_ref=up_ref,
        )
        if result is None:
            return None
        rot, between = result
        distractor_rotations.append(rot)
        distractor_between_flags.append(between)
        if between:
            success = True

    # If none ended up between, force one of them to be between by re-sampling.
    if not success:
        forced = False
        order = list(range(len(distractor_indices)))
        rng.shuffle(order)
        for idx_in_list in order:
            d_idx = distractor_indices[idx_in_list]
            base_R = get_camera_Rwc(views[d_idx])
            result = find_distractor_rotation_for_pair(
                base_R=base_R,
                init_fwd=init_fwd,
                goal_fwd=goal_fwd,
                rng=rng,
                max_view_angle=max_view_angle,
                must_be_between=True,
                init_az=init_az,
                goal_az=goal_az,
                up_ref=up_ref,
            )
            if result is not None:
                rot, between = result
                distractor_rotations[idx_in_list] = rot
                distractor_between_flags[idx_in_list] = True
                forced = True
                break
        if not forced:
            return None

    # Step 5: shuffle correct + 3 distractors into A/B/C/D.
    all_indices = [sub_idx] + list(distractor_indices)
    all_positions = [sub_pos] + [positions[d] for d in distractor_indices]
    all_rotations = [sub_R] + distractor_rotations
    is_correct_flags = [True, False, False, False]
    is_between_flags = [True] + distractor_between_flags  # correct is exactly between

    order = list(range(NUM_OPTIONS))
    rng.shuffle(order)

    options: Dict[str, Dict[str, Any]] = {}
    correct_letter = ''
    for new_pos, original in enumerate(order):
        letter = OPTION_LETTERS[new_pos]
        options[letter] = {
            'trajectory_index': int(all_indices[original]),
            'frame_name': views[all_indices[original]].image_name,
            'position': [float(x) for x in all_positions[original]],
            'rotation': [[float(v) for v in row] for row in all_rotations[original]],
            'is_between_init_goal_azimuth': bool(is_between_flags[original]),
        }
        if is_correct_flags[original]:
            correct_letter = letter

    sample = {
        'init_index': int(init_idx),
        'goal_index': int(goal_idx),
        'subgoal_index': int(sub_idx),
        'init_frame_name': init_view.image_name,
        'goal_frame_name': goal_view.image_name,
        'subgoal_frame_name': views[sub_idx].image_name,
        'init_position': [float(x) for x in init_pos],
        'init_rotation': [[float(v) for v in row] for row in init_R],
        'goal_position': [float(x) for x in goal_pos],
        'goal_rotation': [[float(v) for v in row] for row in goal_R],
        'subgoal_position': [float(x) for x in sub_pos],
        'subgoal_rotation': [[float(v) for v in row] for row in sub_R],
        'distance_init_goal': float(np.linalg.norm(goal_pos - init_pos)),
        'options': options,
        'correct_answer': correct_letter,
    }
    return sample


# ============================================================
# Per-scene pair sampling
# ============================================================

def collect_samples_for_scene(
    scene: str,
    source_path: str,
    rng: random.Random,
    *,
    min_distance: float,
    max_distance: float,
    min_frame_gap: int,
    max_frame_gap: int,
    max_view_angle: float,
    random_rotation: float,
    mid_low_frac: float,
    mid_high_frac: float,
    end_gap: int,
    max_distractor_distance: float,
    max_pairs_per_scene: int,
    pair_search_attempts: int,
    stats: Dict[str, int],
) -> List[Dict[str, Any]]:
    """Collect candidate sub-goal samples from a single scene's camera trajectory."""
    if not os.path.isdir(source_path):
        print(f"  [Warning] Scene path does not exist: {source_path}")
        stats['skipped_missing_scene'] = stats.get('skipped_missing_scene', 0) + 1
        return []

    try:
        views = load_views_from_source(source_path)
    except Exception as exc:
        print(f"  [Warning] Failed to load views for {scene}: {exc}")
        stats['skipped_load_error'] = stats.get('skipped_load_error', 0) + 1
        return []

    if len(views) < 4:
        stats['skipped_too_few_views'] = stats.get('skipped_too_few_views', 0) + 1
        return []

    positions = np.stack([get_camera_position(v) for v in views], axis=0).astype(np.float32)
    n_views = len(views)

    # Find all (i, j) candidate pairs satisfying distance and buffer constraints.
    # Vectorized: compute the full pairwise distance matrix and mask the valid region.
    diff = positions[:, None, :] - positions[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=-1)
    iv, jv = np.indices(dist_mat.shape)
    frame_diff = jv - iv
    mask = (
        (iv >= end_gap)
        & (jv < n_views - end_gap)
        & (dist_mat >= min_distance)
        & (dist_mat <= max_distance)
        & (frame_diff >= min_frame_gap)
    )
    if max_frame_gap > 0:
        mask &= (frame_diff <= max_frame_gap)
        
    pair_array = np.argwhere(mask)
    valid_pairs: List[Tuple[int, int]] = [(int(i), int(j)) for i, j in pair_array]

    if not valid_pairs:
        stats['skipped_no_valid_pairs'] = stats.get('skipped_no_valid_pairs', 0) + 1
        print(f"  [Info] {scene}: no (init, goal) pairs within "
              f"[{min_distance}, {max_distance}] m and end_gap={end_gap}.")
        return []

    rng.shuffle(valid_pairs)
    print(f"  {scene}: {n_views} views, {len(valid_pairs)} candidate pairs")

    samples: List[Dict[str, Any]] = []
    target = (
        len(valid_pairs)
        if max_pairs_per_scene <= 0
        else min(max_pairs_per_scene, len(valid_pairs))
    )

    attempts_per_pair = max(1, pair_search_attempts)
    examined = 0
    used_init_goal: set = set()

    for (init_idx, goal_idx) in valid_pairs:
        if len(samples) >= target:
            break
        examined += 1
        if (init_idx, goal_idx) in used_init_goal:
            continue

        sample = None
        for _ in range(attempts_per_pair):
            sample = build_subgoal_sample(
                views=views,
                positions=positions,
                init_idx=init_idx,
                goal_idx=goal_idx,
                rng=rng,
                random_rotation=random_rotation,
                max_view_angle=max_view_angle,
                mid_low_frac=mid_low_frac,
                mid_high_frac=mid_high_frac,
                end_gap=end_gap,
                max_distractor_distance=max_distractor_distance,
            )
            if sample is not None:
                break
                
            # If no random rotation and direction check fails, further attempts will also fail, so short-circuit.
            if random_rotation <= 0:
                init_R_orig = get_camera_Rwc(views[init_idx])
                goal_R_orig = get_camera_Rwc(views[goal_idx])
                if not check_pair_directions(positions[init_idx], init_R_orig, positions[goal_idx], goal_R_orig, max_view_angle):
                    break

        if sample is None:
            stats['skipped_no_valid_construction'] = stats.get(
                'skipped_no_valid_construction', 0) + 1
            continue

        sample['source_scene'] = scene
        sample['source_path'] = source_path
        # Heuristic: model_path conventionally lives under outputs/<scene>.
        sample.setdefault('model_path', os.path.join('outputs', scene))
        sample.setdefault('gaussian_checkpoint', '')
        samples.append(sample)
        used_init_goal.add((init_idx, goal_idx))

    print(f"  {scene}: examined {examined}/{len(valid_pairs)} pairs, kept {len(samples)} samples")
    stats['valid_scenes'] = stats.get('valid_scenes', 0) + 1
    return samples


# ============================================================
# Generic utilities (parsing / IDs / balanced selection)
# ============================================================

def parse_multi_patterns(values: Optional[List[str]]) -> List[str]:
    """Parse space-/comma-separated CLI patterns. Returns ['*'] when empty."""
    if not values:
        return ["*"]
    patterns: List[str] = []
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if item:
                patterns.append(item)
    return patterns or ["*"]


def sanitize_id_part(value: str) -> str:
    """Make IDs filesystem- and JSON-safe."""
    return str(value or "unknown").replace(os.sep, "_").replace("/", "_")


def discover_scenes(data_root: str, scene_patterns: List[str]) -> List[Tuple[str, str]]:
    """Return list of (scene_name, scene_path) under ``data_root`` matching patterns."""
    scenes: List[Tuple[str, str]] = []
    for pattern in scene_patterns:
        full_pattern = os.path.join(data_root, pattern)
        for path in sorted(glob.glob(full_pattern)):
            if os.path.isdir(path):
                scenes.append((os.path.basename(os.path.normpath(path)), path))

    seen = set()
    deduped: List[Tuple[str, str]] = []
    for name, path in scenes:
        if name in seen:
            continue
        seen.add(name)
        deduped.append((name, path))
    return deduped


def position_location_key(position, precision: int = 3) -> Tuple[float, ...]:
    """Quantize a position for de-duplication within a scene."""
    return tuple(round(float(v), precision) for v in position)


def interleave_by_key(
    samples: List[Dict[str, Any]], key_fn, rng: random.Random,
) -> List[Dict[str, Any]]:
    """Round-robin interleave samples grouped by key_fn after shuffling each bucket."""
    buckets: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        buckets[key_fn(sample)].append(sample)
    keys = list(buckets.keys())
    rng.shuffle(keys)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    output: List[Dict[str, Any]] = []
    indices = {key: 0 for key in keys}
    while True:
        progressed = False
        for key in keys:
            idx = indices[key]
            bucket = buckets[key]
            if idx >= len(bucket):
                continue
            output.append(bucket[idx])
            indices[key] = idx + 1
            progressed = True
        if not progressed:
            break
    return output


def balanced_select_samples(
    candidates: List[Dict[str, Any]],
    total_samples: int,
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Round-robin across scenes; skip samples whose init/goal location reuses an already-used slot."""
    stats = {
        'candidate_samples': len(candidates),
        'skipped_duplicate_location': 0,
    }
    if not candidates:
        return [], stats

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sample in candidates:
        groups[sample.get('source_scene', 'unknown_scene')].append(sample)

    group_keys = list(groups.keys())
    rng.shuffle(group_keys)
    for key in group_keys:
        groups[key] = interleave_by_key(
            groups[key],
            key_fn=lambda s: (s['init_index'], s['goal_index']),
            rng=rng,
        )

    target = len(candidates) if total_samples <= 0 else total_samples
    selected: List[Dict[str, Any]] = []
    used_init_keys: Dict[str, set] = defaultdict(set)
    used_goal_keys: Dict[str, set] = defaultdict(set)
    group_indices = {key: 0 for key in group_keys}

    while len(selected) < target:
        added_this_round = False
        for key in group_keys:
            if len(selected) >= target:
                break
            group = groups[key]
            idx = group_indices[key]
            chosen = None
            while idx < len(group):
                candidate = group[idx]
                idx += 1
                scene = candidate.get('source_scene', 'unknown_scene')
                init_key = position_location_key(candidate['init_position'])
                goal_key = position_location_key(candidate['goal_position'])
                if init_key in used_init_keys[scene] or goal_key in used_goal_keys[scene]:
                    stats['skipped_duplicate_location'] += 1
                    continue
                used_init_keys[scene].add(init_key)
                used_goal_keys[scene].add(goal_key)
                chosen = candidate
                break
            group_indices[key] = idx
            if chosen is not None:
                selected.append(chosen)
                added_this_round = True
        if not added_this_round:
            break

    return selected, stats

def make_clean_option(options: Dict[str, Any]) -> Dict[str, Any]:
    return {
        lbl: {
            'position': opt.get('position'),
            'rotation': opt.get('rotation'),
            'is_between': opt.get('is_between'),
        }
        for lbl, opt in options.items()
    }

def make_clean_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only fields needed for VLM rendering / evaluation."""
    return {
        'global_id': sample['global_id'],
        'source_scene': sample.get('source_scene', ''),
        'model_path': sample.get('model_path', ''),
        'gaussian_checkpoint': sample.get('gaussian_checkpoint', ''),
        'init_position': sample['init_position'],
        'init_rotation': sample['init_rotation'],
        'goal_position': sample['goal_position'],
        'goal_rotation': sample['goal_rotation'],
        'subgoal_position': sample['subgoal_position'],
        'subgoal_rotation': sample['subgoal_rotation'],
        'distance_init_goal': sample['distance_init_goal'],
        'options': make_clean_option(sample['options']),
        'correct_answer': sample['correct_answer'],
    }


def assign_sample_ids(samples: List[Dict[str, Any]]) -> None:
    """Mutate samples in place to add ``global_id`` and a stable ``sample_id``."""
    for i, sample in enumerate(samples):
        sample['global_id'] = i
        sample['sample_id'] = "_".join([
            sanitize_id_part(sample.get('source_scene', 'unknown_scene')),
            f"i{sample['init_index']}",
            f"g{sample['goal_index']}",
            f"s{sample['subgoal_index']}",
        ])


# ============================================================
# Top-level collection pipeline
# ============================================================

def collect_samples(
    data_root: str = "data",
    scenes: Optional[List[str]] = None,
    *,
    min_distance: float = 5.0,
    max_distance: float = 25.0,
    min_frame_gap: int = 2,
    max_frame_gap: int = 100,
    max_view_angle: float = 90.0,
    random_rotation: float = 0.0,
    mid_low_frac: float = 0.4,
    mid_high_frac: float = 0.6,
    end_gap: int = 5,
    max_distractor_distance: float = 20.0,
    max_pairs_per_scene: int = -1,
    pair_search_attempts: int = 3,
    total_samples: int = -1,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Discover scenes under ``data_root`` and collect QA samples."""
    if min_distance <= 0:
        raise ValueError("--min_distance must be > 0")
    if max_distance < min_distance:
        raise ValueError("--max_distance must be >= --min_distance")
    if mid_low_frac >= mid_high_frac:
        raise ValueError("--mid_low_frac must be < --mid_high_frac")

    rng = random.Random(seed)
    np.random.seed(seed)

    scene_patterns = parse_multi_patterns(scenes)
    discovered = discover_scenes(data_root, scene_patterns)
    if not discovered:
        print(f"[Error] No scenes found under '{data_root}' for patterns {scene_patterns}.")
        return [], {}

    print(f"Found {len(discovered)} scene(s) under '{data_root}'")

    stats: Dict[str, int] = defaultdict(int)
    candidate_samples: List[Dict[str, Any]] = []

    for scene_name, scene_path in discovered:
        scene_samples = collect_samples_for_scene(
            scene=scene_name,
            source_path=scene_path,
            rng=rng,
            min_distance=min_distance,
            max_distance=max_distance,
            min_frame_gap=min_frame_gap,
            max_frame_gap=max_frame_gap,
            max_view_angle=max_view_angle,
            random_rotation=random_rotation,
            mid_low_frac=mid_low_frac,
            mid_high_frac=mid_high_frac,
            end_gap=end_gap,
            max_distractor_distance=max_distractor_distance,
            max_pairs_per_scene=max_pairs_per_scene,
            pair_search_attempts=pair_search_attempts,
            stats=stats,
        )
        candidate_samples.extend(scene_samples)

    selected, sel_stats = balanced_select_samples(
        candidate_samples,
        total_samples=total_samples,
        rng=rng,
    )
    assign_sample_ids(selected)

    # Print collection summary.
    print(f"\n{'=' * 55}")
    print("Collection Statistics")
    print(f"{'=' * 55}")
    print(f"  Scenes discovered           : {len(discovered)}")
    print(f"  Scenes producing samples    : {stats.get('valid_scenes', 0)}")
    print(f"  Skipped (missing scene)     : {stats.get('skipped_missing_scene', 0)}")
    print(f"  Skipped (load error)        : {stats.get('skipped_load_error', 0)}")
    print(f"  Skipped (too few views)     : {stats.get('skipped_too_few_views', 0)}")
    print(f"  Skipped (no valid pairs)    : {stats.get('skipped_no_valid_pairs', 0)}")
    print(f"  Pair builds that failed     : {stats.get('skipped_no_valid_construction', 0)}")
    print(f"  Candidate samples           : {sel_stats['candidate_samples']}")
    print(f"  Skipped duplicate locations : {sel_stats['skipped_duplicate_location']}")
    if total_samples > 0:
        print(f"  Requested total samples     : {total_samples}")
    print(f"  Total samples collected     : {len(selected)}")

    if selected:
        # Distribution by scene.
        scene_counts: Dict[str, int] = defaultdict(int)
        for s in selected:
            scene_counts[s['source_scene']] += 1
        print(f"\n  Per-scene distribution:")
        for scene, count in sorted(scene_counts.items()):
            print(f"    {scene}: {count}")

        # Distribution of correct answer letters (sanity check for randomization).
        ans_counts: Dict[str, int] = defaultdict(int)
        for s in selected:
            ans_counts[s['correct_answer']] += 1
        print(f"\n  Correct-answer distribution:")
        for letter in OPTION_LETTERS:
            print(f"    {letter}: {ans_counts.get(letter, 0)}")

        # init->goal distance histogram (rough).
        dists = np.array([s['distance_init_goal'] for s in selected], dtype=np.float32)
        print(f"\n  init->goal distance (m): "
              f"min={dists.min():.2f}  mean={dists.mean():.2f}  "
              f"median={float(np.median(dists)):.2f}  max={dists.max():.2f}")

    merged_stats = dict(stats)
    merged_stats.update(sel_stats)
    return selected, merged_stats


# ============================================================
# CLI
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect sub-goal selection QA samples from raw camera trajectories",
    )

    # Discovery / output
    parser.add_argument(
        "--data_root", type=str, default="data",
        help="Root directory containing per-scene reconstruction folders (default: data)",
    )
    parser.add_argument(
        "--scenes", type=str, nargs="*",
        help="Scene names or glob patterns under --data_root (default: all)",
    )
    parser.add_argument(
        "--output", type=str, default="eval/subtask_subgoal_samples.json",
        help="Output JSON file path",
    )
    parser.add_argument(
        "--clean_data", action="store_true",
        help="Save only minimal sample fields; omit metadata/source/debug fields",
    )

    # Sampling
    parser.add_argument(
        "--min_distance", type=float, default=5.0,
        help="Minimum straight-line distance between init and goal (m)",
    )
    parser.add_argument(
        "--max_distance", type=float, default=25.0,
        help="Maximum straight-line distance between init and goal (m)",
    )
    parser.add_argument(
        "--min_frame_gap", type=int, default=10,
        help="Minimum frame index difference between init and goal",
    )
    parser.add_argument(
        "--max_frame_gap", type=int, default=100,
        help="Maximum frame index difference between init and goal (-1 for no limit)",
    )
    parser.add_argument(
        "--max_view_angle", type=float, default=90.0,
        help="Max angle (deg) between init forward, goal forward, and init->goal direction",
    )
    parser.add_argument(
        "--random_rotation", type=float, default=0.0,
        help="Max yaw perturbation (deg) applied to init/goal rotations around their up axis",
    )
    parser.add_argument(
        "--mid_low_frac", type=float, default=0.4,
        help="Lower bound (fraction in [0, 0.5]) for the sub-goal index inside [init, goal]",
    )
    parser.add_argument(
        "--mid_high_frac", type=float, default=0.6,
        help="Upper bound (fraction in [0.5, 1]) for the sub-goal index inside [init, goal]",
    )
    parser.add_argument(
        "--end_gap", type=int, default=10,
        help="Required buffer (in trajectory frames) before init and after goal for distractor sampling",
    )
    parser.add_argument(
        "--max_distractor_distance", type=float, default=10.0,
        help="Max distance (m) of a distractor to either init or goal position",
    )
    parser.add_argument(
        "--max_pairs_per_scene", type=int, default=-1,
        help="Maximum candidate samples to collect per scene (-1 for unlimited)",
    )
    parser.add_argument(
        "--pair_search_attempts", type=int, default=3,
        help="Random attempts per (init, goal) pair when constructing a valid sample",
    )
    parser.add_argument(
        "--total_samples", type=int, default=-1,
        help="Desired total samples after balancing across scenes (-1 for all)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed",
    )

    args = parser.parse_args()

    samples, stats = collect_samples(
        data_root=args.data_root,
        scenes=args.scenes,
        min_distance=args.min_distance,
        max_distance=args.max_distance,
        min_frame_gap=args.min_frame_gap,
        max_frame_gap=args.max_frame_gap,
        max_view_angle=args.max_view_angle,
        random_rotation=args.random_rotation,
        mid_low_frac=args.mid_low_frac,
        mid_high_frac=args.mid_high_frac,
        end_gap=args.end_gap,
        max_distractor_distance=args.max_distractor_distance,
        max_pairs_per_scene=args.max_pairs_per_scene,
        pair_search_attempts=args.pair_search_attempts,
        total_samples=args.total_samples,
        seed=args.seed,
    )

    if not samples:
        print("\n[Error] No samples collected. Check your --data_root / --scenes / thresholds.")
        return

    if args.clean_data:
        output_data = {
            'samples': [make_clean_sample(s) for s in samples],
        }
    else:
        output_data = {
            'metadata': {
                'data_root': args.data_root,
                'scene_patterns': parse_multi_patterns(args.scenes),
                'min_distance': args.min_distance,
                'max_distance': args.max_distance,
                'max_view_angle': args.max_view_angle,
                'random_rotation': args.random_rotation,
                'mid_low_frac': args.mid_low_frac,
                'mid_high_frac': args.mid_high_frac,
                'end_gap': args.end_gap,
                'max_distractor_distance': args.max_distractor_distance,
                'max_pairs_per_scene': args.max_pairs_per_scene,
                'pair_search_attempts': args.pair_search_attempts,
                'requested_total_samples': args.total_samples,
                'total_samples': len(samples),
                'seed': args.seed,
                'option_letters': OPTION_LETTERS,
                'task_description': (
                    "Given the init image and goal image, select the correct "
                    "sub-goal image (an intermediate viewpoint along the path "
                    "from init to goal) from 4 candidates."
                ),
                'collection_stats': dict(stats),
            },
            'samples': samples,
        }

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\nSaved {len(samples)} samples -> {args.output}")


if __name__ == "__main__":
    main()
