#!/usr/bin/env python3
"""
Collect distance-perception sub-task samples from navigation rollout trajectories.

Given trajectory JSON files from VLM navigation rollouts, this script creates
multiple-choice QA samples for evaluating VLM's navigation distance / spatial
perception ability. Each sample presents:

  - A goal image (defined by a goal pose: position + Rwc rotation), i.e. the
    view the navigation agent is trying to reach.
  - A sequence of N images (default 5), each with its own pose, captured
    along the navigation trajectory.

Two question types (stored in ``task_type``):

  1. ``trend``      -- How does the distance to the goal change across the
                       sequence? Choose one of four labels:
                         * approach         (gradually getting closer)
                         * recede           (gradually getting further)
                         * approach_recede  (V-shape, mid frame closest)
                         * recede_approach  (Lambda-shape, mid frame furthest)
                       Always 4 options (A/B/C/D).

  2. ``selection``  -- Which frame in the sequence is closest / furthest to
                       the goal view's camera position. ``sub_type`` is either
                       ``closest`` or ``farthest``. Always N options
                       (A/B/.../letter[N-1]) corresponding to the N frames.

Two sampling modes are supported:

  - **Default (pose-pool mode)**: aggregate all trajectory poses for a scene
    into a single pool, then pick goals and per-goal frame sequences from
    that pool (described below).

  - **Keypoint-goal mode** (``--use_keypoint``): use the scene's keypoint
    poses (e.g. ``outputs/<scene>/cases_random/keypoints/<uid>/pose.json``) as
    goals. For each trajectory, the keypoint whose UID matches ``init_uid``
    or ``goal_uid`` is used. Trajectory points within
    ``--keypoint_max_distance`` of the keypoint location form the candidate
    pool, interpolated (linear position + slerp rotation) when fewer than
    ``--num_frames`` qualify. Each frame's rotation passes the same angle
    check as in default mode (otherwise it falls back to the goal rotation
    perturbed around its up axis). With ``--success_only``, a trajectory is
    accepted as long as at least one point lies inside the distance threshold.

Sampling strategy (default pose-pool mode, per scene, all trajectories aggregated):

  1. Sample a goal pose (location + rotation) from any trajectory point.
  2. Pre-filter candidate poses whose rotation is within
     ``frame_goal_angle_max`` of the goal rotation; otherwise the original
     rotation is unusable but the candidate location may still be used by
     replacing its rotation with goal_rotation + a small random perturbation
     around the up axis.
  3. Build the sequence according to the requested pattern / selection while
     enforcing:
       * monotonicity / V / Lambda margin between consecutive frame distances
       * min margin between the extremum frame and the rest (selection task)
       * pairwise frame rotation angle <= ``pairwise_angle_max``
       * spatial continuity: consecutive frame positions within
         ``max_consecutive_step``
       * (optional, ``--stay_back``) every sampled frame is "behind" the
         goal -- the (frame -> goal) vector makes an angle <=
         ``--stay_back_angle_max`` (default 90 deg) with the goal's forward
         direction. This prevents ambiguous samples that move away from the
         goal's location along its line of sight (visually getting closer to
         objects in the goal image even though geometric distance grows).

Images are NOT saved here; they will be rendered on-the-fly during VLM eval.

Usage:
    python scripts/collect_subtask_distance_samples.py \
        --results_root outputs \
        --scenes 24_Clark 28_Garland \
        --results_dir results \
        --models qwen3.5_27b \
        --cases cases_random \
        --output eval/subtask_distance_samples.json \
        --num_frames 5 \
        --balance_task_type \
        --clean_data \
        --seed 42 \
        --use_keypoint \
        --keypoint_subdir cases_random/keypoints \
        --keypoint_max_distance 15.0 \
        --stay_back \
        --total_samples 1000 \
        --success_only \
"""

import argparse
import glob
import json
import os
import random
import string
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


# ============================================================
# Constants
# ============================================================

VALID_ACTIONS = ['W', 'S', 'A', 'D', 'Q', 'E']
VALID_ACTIONS_SET = set(VALID_ACTIONS)

TASK_TYPES = ['trend', 'selection']

TREND_PATTERNS = ['approach', 'recede', 'approach_recede', 'recede_approach']

TREND_DESCRIPTIONS = {
    'approach':
        'The navigation agent gradually moves closer to the goal across the sequence.',
    'recede':
        'The navigation agent gradually moves further away from the goal across the sequence.',
    'approach_recede':
        'The navigation agent first approaches the goal and then moves away (the middle frame is closest to the goal).',
    'recede_approach':
        'The navigation agent first moves away from the goal and then approaches it again (the middle frame is furthest from the goal).',
}

SELECTION_DESCRIPTIONS = {
    'closest': "Select the frame whose camera position is the CLOSEST to the goal image's camera position.",
    'farthest': "Select the frame whose camera position is the FURTHEST from the goal image's camera position.",
}


# ============================================================
# Pose helpers (rotations / camera axes / single action)
# ============================================================

def local_axes_from_Rwc(Rwc: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (right, up, forward) axes in world coords from Rwc."""
    Rc2w = Rwc.T
    right = Rc2w[:, 0].astype(np.float32)
    up = Rc2w[:, 1].astype(np.float32)
    forward = Rc2w[:, 2].astype(np.float32)
    return right, up, forward


def apply_single_action(
    C: np.ndarray, Rwc: np.ndarray, action: str,
    step_meters: float = 1.0, turn_angle_degrees: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply a single navigation action to a pose (mirrors prediction script)."""
    right, up, fwd = local_axes_from_Rwc(Rwc)
    C_new = C.copy()
    Rwc_new = Rwc.copy()
    action = action.upper()

    if action == 'W':
        C_new = C + step_meters * fwd
    elif action == 'S':
        C_new = C - step_meters * fwd
    elif action in ('A', 'D', 'Q', 'E'):
        angle_map = {'A': -45, 'D': 45, 'Q': -turn_angle_degrees, 'E': turn_angle_degrees}
        angle = angle_map[action]
        quat = Rotation.from_matrix(Rwc.T)
        delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
        Rwc_new = (delta * quat).as_matrix().T.astype(np.float32)
    elif action == 'Z':
        C_new = C + 0.5 * step_meters * up
    elif action == 'C':
        C_new = C - 0.5 * step_meters * up

    return C_new.astype(np.float32), Rwc_new


def replay_full_rotations(
    init_Rwc: np.ndarray, actions: List[str],
    step_meters: float = 1.0, turn_angle_degrees: float = 15.0,
) -> List[np.ndarray]:
    """Replay actions from *init_Rwc* and return Rwc after each action."""
    Rwc = init_Rwc.copy()
    out = []
    for act in actions:
        if act.upper() in VALID_ACTIONS_SET:
            _, Rwc = apply_single_action(np.zeros(3), Rwc, act.upper(),
                                         step_meters, turn_angle_degrees)
        out.append(Rwc.copy())
    return out


def rotation_angle_between(R1: np.ndarray, R2: np.ndarray) -> float:
    """Geodesic angle (degrees) between two rotation matrices."""
    R_diff = R1 @ R2.T
    trace = np.clip(np.trace(R_diff), -1.0, 3.0)
    cos_a = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def goal_forward_world(goal_R_Rwc: np.ndarray) -> np.ndarray:
    """World-space forward direction (camera +Z in world coords) of a goal Rwc."""
    return goal_R_Rwc.T[:, 2].astype(np.float32)


def stay_back_mask(
    goal_pos: np.ndarray,
    goal_R_Rwc: np.ndarray,
    positions: np.ndarray,
    angle_max_deg: float = 90.0,
) -> np.ndarray:
    """Return a bool mask over ``positions`` selecting points 'behind' the goal.

    A point ``P`` is considered behind the goal when the vector ``(T - P)``
    (pointing from the candidate to the goal) makes an angle <=
    ``angle_max_deg`` with the goal's forward direction. Equivalently, the
    goal's optical axis points away from the candidate, so moving away from
    ``T`` along ``forward_t`` would not visually approach scene objects in the
    goal image.

    Degenerate points coincident with the goal are filtered out.
    """
    fwd = goal_forward_world(goal_R_Rwc)
    fwd_norm = float(np.linalg.norm(fwd))
    if fwd_norm < 1e-6:
        return np.ones(len(positions), dtype=bool)

    diff = goal_pos[None, :] - positions  # (N, 3) pointing from each candidate -> goal
    dist = np.linalg.norm(diff, axis=1)
    cos_thresh = float(np.cos(np.deg2rad(np.clip(angle_max_deg, 0.0, 180.0))))
    with np.errstate(invalid='ignore', divide='ignore'):
        cos_a = np.where(dist > 1e-6, (diff @ fwd) / (dist * fwd_norm), -1.0)
    return cos_a >= cos_thresh


def is_behind_goal(
    goal_pos: np.ndarray,
    goal_R_Rwc: np.ndarray,
    point_pos: np.ndarray,
    angle_max_deg: float = 90.0,
) -> bool:
    """Scalar version of :func:`stay_back_mask` for a single position."""
    diff = goal_pos - point_pos
    dn = float(np.linalg.norm(diff))
    if dn < 1e-6:
        return False
    fwd = goal_forward_world(goal_R_Rwc)
    fn = float(np.linalg.norm(fwd))
    if fn < 1e-6:
        return True
    cos_a = float(np.clip(np.dot(diff, fwd) / (dn * fn), -1.0, 1.0))
    return cos_a >= float(np.cos(np.deg2rad(np.clip(angle_max_deg, 0.0, 180.0))))


# ============================================================
# Generic utilities (mirroring prediction / action scripts)
# ============================================================

def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    return v


def is_successful_trajectory(traj_data: Dict, threshold: float = 5.0) -> bool:
    goal_distance_opt = safe_float(traj_data.get("goal_distance_opt"))
    if goal_distance_opt is not None and goal_distance_opt < threshold:
        return True

    final_goal_distance = safe_float(traj_data.get("goal_distance"))
    if final_goal_distance is None:
        gds = traj_data.get("goal_distances", [])
        if isinstance(gds, list) and gds:
            final_goal_distance = safe_float(gds[-1])
    return final_goal_distance is not None and final_goal_distance < threshold


def parse_multi_patterns(values: Optional[List[str]]) -> List[str]:
    if not values:
        return ["*"]
    patterns = []
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if item:
                patterns.append(item)
    return patterns or ["*"]


def sanitize_id_part(value: str) -> str:
    return str(value or "unknown").replace(os.sep, "_").replace("/", "_")


def parse_case_context(case_dir: str, results_root: str, results_dir: str = "results") -> Dict[str, str]:
    abs_case_dir = os.path.abspath(case_dir)
    abs_results_root = os.path.abspath(results_root)

    scene = "unknown_scene"
    model = "unknown_model"
    case_name = os.path.basename(abs_case_dir.rstrip(os.sep)) or "unknown_case"

    try:
        rel_parts = os.path.relpath(abs_case_dir, abs_results_root).split(os.sep)
        if len(rel_parts) >= 4 and rel_parts[1] == results_dir:
            scene, model, case_name = rel_parts[0], rel_parts[2], rel_parts[3]
            return {"scene": scene, "model": model, "case": case_name}
    except ValueError:
        pass

    parts = abs_case_dir.split(os.sep)
    if results_dir in parts:
        idx = parts.index(results_dir)
        if idx > 0 and idx + 2 < len(parts):
            scene = parts[idx - 1]
            model = parts[idx + 1]
            case_name = parts[idx + 2]

    return {"scene": scene, "model": model, "case": case_name}


def discover_case_dirs(
    results_root: str,
    results_dir: str = "results",
    scenes: Optional[List[str]] = None,
    models: Optional[List[str]] = None,
    cases: Optional[List[str]] = None,
    traj_dirs: Optional[List[str]] = None,
) -> List[str]:
    if traj_dirs:
        case_dirs = []
        for traj_dir in traj_dirs:
            for item in parse_multi_patterns([traj_dir]):
                matches = glob.glob(item)
                case_dirs.extend(matches if matches else [item])
        return sorted({path for path in case_dirs if os.path.isdir(path)})

    case_dirs = []
    for scene in parse_multi_patterns(scenes):
        for model in parse_multi_patterns(models):
            for case in parse_multi_patterns(cases):
                pattern = os.path.join(results_root, scene, results_dir, model, case)
                case_dirs.extend(glob.glob(pattern))

    return sorted({path for path in case_dirs if os.path.isdir(path)})


def find_trajectory_files(case_dir: str) -> List[str]:
    patterns = [
        os.path.join(case_dir, "renders_*", "trajectory.json"),
        os.path.join(case_dir, "*", "renders_*", "trajectory.json"),
        os.path.join(case_dir, "**", "renders_*", "trajectory.json"),
    ]
    traj_files = []
    for pattern in patterns:
        traj_files.extend(glob.glob(pattern, recursive=True))
    return sorted(set(traj_files))


def position_location_key(position, precision: int = 3) -> Tuple[float, ...]:
    return tuple(round(float(value), precision) for value in position)


def load_trajectory(traj_path: str) -> Optional[Dict]:
    try:
        with open(traj_path, 'r') as f:
            data = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"  [Warning] Failed to load {traj_path}: {e}")
        return None

    for field in ('trajectory', 'actions'):
        if field not in data:
            print(f"  [Warning] Missing '{field}' in {traj_path}")
            return None

    if not data['trajectory'] or not data['actions']:
        print(f"  [Warning] Empty trajectory in {traj_path}")
        return None

    return data


def resolve_keypoint_path(
    traj_data: Dict,
    case_dir: str,
    keypoint_path: Optional[str],
    results_root: str,
    keypoint_dir_name: str,
    context: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Pick the most appropriate keypoint root for a trajectory."""
    if keypoint_path:
        return keypoint_path

    if context:
        scene = context.get("scene", "")
        if scene and scene != "unknown_scene":
            candidate = os.path.join(results_root, scene, keypoint_dir_name)
            if os.path.isdir(candidate):
                return candidate

    parent = os.path.abspath(case_dir)
    for _ in range(5):
        parent = os.path.dirname(parent)
        if not parent or parent == os.path.dirname(parent):
            break
        candidate = os.path.join(parent, keypoint_dir_name)
        if os.path.isdir(candidate):
            return candidate

    return None


def recover_init_rotation(
    traj_data: Dict, keypoint_path: Optional[str] = None,
) -> np.ndarray:
    """Recover the initial Rwc (world-to-camera) rotation."""
    if 'init_rotation' in traj_data and traj_data['init_rotation'] is not None:
        return np.array(traj_data['init_rotation'], dtype=np.float32)

    if keypoint_path:
        init_uid = traj_data.get('init_uid', '')
        pose_path = os.path.join(keypoint_path, init_uid, 'pose.json')
        if os.path.exists(pose_path):
            try:
                with open(pose_path) as f:
                    pose = json.load(f)
                Rcw = np.array(pose['rotation'], dtype=np.float32)
                return Rcw.T  # Rwc
            except (KeyError, json.JSONDecodeError):
                pass

    stored_rots = traj_data.get('rotations', [])
    actions = traj_data.get('actions', [])
    if stored_rots and actions:
        if actions[0].upper() in ('W', 'S', 'Z', 'C'):
            return np.array(stored_rots[0], dtype=np.float32)

    return np.eye(3, dtype=np.float32)


def build_full_pose_sequence(
    traj_data: Dict, keypoint_path: Optional[str] = None,
) -> Optional[Tuple[List[np.ndarray], List[np.ndarray]]]:
    """
    Build aligned (all_positions, all_rotations) including the initial pose.

    Returns *None* when the trajectory lacks ``init_location``.
    """
    positions = traj_data['trajectory']
    raw_actions = traj_data['actions']
    stored_rots = traj_data.get('rotations', [])
    init_loc = traj_data.get('init_location')

    if init_loc is None:
        return None

    all_positions = [np.array(init_loc, dtype=np.float32)] + \
                    [np.array(p, dtype=np.float32) for p in positions]

    init_Rwc = recover_init_rotation(traj_data, keypoint_path)

    if stored_rots and len(stored_rots) == len(positions):
        all_rotations = [init_Rwc] + \
                        [np.array(r, dtype=np.float32) for r in stored_rots]
    else:
        replayed = replay_full_rotations(init_Rwc, raw_actions)
        all_rotations = [init_Rwc] + replayed[:len(positions)]

    return all_positions, all_rotations


# ============================================================
# Pose pool construction (per scene, across trajectories)
# ============================================================

class PosePool:
    """Aggregated pose pool for one scene."""

    def __init__(self, scene: str):
        self.scene = scene
        self.positions: List[np.ndarray] = []
        self.rotations: List[np.ndarray] = []
        # Per-pose source meta: trajectory path, model, case, index inside trajectory
        self.sources: List[Dict[str, Any]] = []
        # Quick lookup back to scene-level traj_data (for model_path / checkpoint)
        self.traj_meta: Dict[str, Dict[str, Any]] = {}
        self.seen_locations: set = set()

    def __len__(self) -> int:
        return len(self.positions)

    def add_trajectory(
        self,
        traj_path: str,
        traj_data: Dict[str, Any],
        all_positions: List[np.ndarray],
        all_rotations: List[np.ndarray],
        context: Dict[str, str],
        skip_init: bool = True,
    ) -> None:
        # Skip the init pose entry (idx 0) when init_rotation is unreliable.
        start_idx = 1 if skip_init else 0
        for i in range(start_idx, len(all_positions)):
            if i >= len(all_rotations):
                break
            pos = np.asarray(all_positions[i], dtype=np.float32)
            pos_key = position_location_key(pos)
            if pos_key in self.seen_locations:
                continue
            self.seen_locations.add(pos_key)
            self.positions.append(pos)
            self.rotations.append(np.asarray(all_rotations[i], dtype=np.float32))
            self.sources.append({
                'trajectory': traj_path,
                'model': context.get('model', 'unknown_model'),
                'case': context.get('case', 'unknown_case'),
                'pose_index': i,
                'init_uid': traj_data.get('init_uid', ''),
                'goal_uid': traj_data.get('goal_uid', ''),
            })

        self.traj_meta[traj_path] = {
            'model_path': traj_data.get('model_path', ''),
            'gaussian_checkpoint': traj_data.get('gaussian_checkpoint', ''),
            'init_uid': traj_data.get('init_uid', ''),
            'goal_uid': traj_data.get('goal_uid', ''),
            'context': context,
        }


def build_scene_pose_pools(
    case_dirs: List[str],
    results_root: str,
    results_dir: str,
    keypoint_path: Optional[str],
    keypoint_dir_name: str,
    success_only: bool,
    stats: Dict[str, int],
) -> Dict[str, PosePool]:
    """Aggregate poses by scene from all discovered trajectories."""
    case_contexts = {
        case_dir: parse_case_context(case_dir, results_root, results_dir)
        for case_dir in case_dirs
    }

    pools: Dict[str, PosePool] = {}

    for case_dir in case_dirs:
        context = case_contexts[case_dir]
        scene = context.get('scene', 'unknown_scene')
        for traj_path in find_trajectory_files(case_dir):
            stats['total_trajectories'] = stats.get('total_trajectories', 0) + 1
            traj_data = load_trajectory(traj_path)
            if traj_data is None:
                stats['skipped_load_error'] = stats.get('skipped_load_error', 0) + 1
                continue

            if success_only and not is_successful_trajectory(traj_data):
                stats['skipped_unsuccessful'] = stats.get('skipped_unsuccessful', 0) + 1
                continue

            traj_keypoint_path = resolve_keypoint_path(
                traj_data=traj_data,
                case_dir=case_dir,
                keypoint_path=keypoint_path,
                results_root=results_root,
                keypoint_dir_name=keypoint_dir_name,
                context=context,
            )

            result = build_full_pose_sequence(traj_data, traj_keypoint_path)
            if result is None:
                stats['skipped_no_init'] = stats.get('skipped_no_init', 0) + 1
                continue
            all_positions, all_rotations = result

            if scene not in pools:
                pools[scene] = PosePool(scene)
            pools[scene].add_trajectory(
                traj_path=traj_path,
                traj_data=traj_data,
                all_positions=all_positions,
                all_rotations=all_rotations,
                context=context,
                skip_init=True,
            )
            stats['valid_trajectories'] = stats.get('valid_trajectories', 0) + 1

    return pools


# ============================================================
# Rotation selection per frame
# ============================================================

def perturb_rotation_around_up(
    base_R: np.ndarray, rng: random.Random, perturb_deg: float = 15.0,
) -> np.ndarray:
    """Rotate *base_R* by a uniform random angle in [-perturb_deg, +perturb_deg] around its up axis."""
    if perturb_deg <= 0:
        return base_R.copy()
    _, up, _ = local_axes_from_Rwc(base_R)
    angle_deg = rng.uniform(-perturb_deg, perturb_deg)
    delta = Rotation.from_rotvec(np.deg2rad(angle_deg) * up)
    quat = Rotation.from_matrix(base_R.T)
    return (delta * quat).as_matrix().T.astype(np.float32)


def pick_rotation_for_frame(
    goal_R: np.ndarray,
    traj_R: np.ndarray,
    rng: random.Random,
    max_angle: float = 45.0,
    perturb_deg: float = 15.0,
) -> Tuple[np.ndarray, str]:
    """
    Choose a rotation for one sequence frame.

    1) If the trajectory rotation is within ``max_angle`` of *goal_R*, use it.
    2) Otherwise, fall back to *goal_R* perturbed by ``+/- perturb_deg`` around
       its up axis.

    Returns ``(rotation, source)`` where ``source`` is ``trajectory`` or
    ``goal_perturbed``.
    """
    if traj_R is not None and rotation_angle_between(goal_R, traj_R) < max_angle:
        return traj_R.astype(np.float32), 'trajectory'
    return perturb_rotation_around_up(goal_R, rng, perturb_deg), 'goal_perturbed'


# ============================================================
# Pattern construction helpers
# ============================================================

def _bin_indices_by_distance(
    sorted_indices: List[int],
    distances: np.ndarray,
    num_bins: int,
    rng: random.Random,
) -> Optional[List[int]]:
    """
    Split *sorted_indices* (already sorted by ascending distance) into
    *num_bins* roughly equal contiguous bins, then return one randomly
    chosen index per bin (in ascending-distance order). Returns None if
    any bin is empty.
    """
    n = len(sorted_indices)
    if n < num_bins:
        return None

    # Compute bin boundaries via floor division
    boundaries = [int(round(i * n / num_bins)) for i in range(num_bins + 1)]
    picked: List[int] = []
    for b in range(num_bins):
        lo, hi = boundaries[b], boundaries[b + 1]
        if hi <= lo:
            return None
        chosen = sorted_indices[rng.randrange(lo, hi)]
        picked.append(chosen)

    return picked  # ascending distance order


def _check_distance_margin(distances_in_order: List[float], min_step: float) -> bool:
    """Check that consecutive distances differ by at least *min_step* (signed delta)."""
    for i in range(1, len(distances_in_order)):
        if abs(distances_in_order[i] - distances_in_order[i - 1]) < min_step:
            return False
    return True


def _check_pairwise_rotation(
    rotations: List[np.ndarray],
    pairwise_angle_max: float,
) -> bool:
    for i in range(len(rotations)):
        for j in range(i + 1, len(rotations)):
            if rotation_angle_between(rotations[i], rotations[j]) > pairwise_angle_max:
                return False
    return True


def _check_consecutive_step(
    positions: List[np.ndarray],
    max_consecutive_step: float,
) -> bool:
    if max_consecutive_step <= 0:
        return True
    for i in range(1, len(positions)):
        d = float(np.linalg.norm(positions[i] - positions[i - 1]))
        if d > max_consecutive_step:
            return False
    return True


def _arrange_by_pattern(
    ascending: List[Tuple[int, float]],
    pattern: str,
    num_frames: int,
) -> Optional[List[Tuple[int, float]]]:
    """
    Re-arrange the ascending-distance list (smallest -> largest) into the
    desired display order for *pattern*.

    Input: list of (pool_index, distance) sorted ascending by distance,
           length == num_frames.
    Output: list of length num_frames in display order.
    """
    if len(ascending) != num_frames:
        return None

    asc = list(ascending)             # smallest -> largest
    desc = list(reversed(asc))        # largest -> smallest

    if pattern == 'approach':
        # large -> small distance (gradually getting closer)
        return desc
    if pattern == 'recede':
        # small -> large distance
        return asc
    if pattern == 'approach_recede':
        # V-shape: large ... smallest ... large
        # Place smallest at center; alternate sides going outward.
        # We need num_frames frames, with the min at index N//2.
        center = num_frames // 2
        order: List[Optional[Tuple[int, float]]] = [None] * num_frames
        order[center] = asc[0]
        # Distribute remaining (asc[1..]) so distances grow outward
        remaining = asc[1:]
        # Split remaining into left (before center) and right (after center)
        n_left = center
        n_right = num_frames - center - 1
        # Put the largest distances at the extremes; smaller ones near center.
        # Allocate alternately, starting from the smaller side.
        left_part: List[Tuple[int, float]] = []
        right_part: List[Tuple[int, float]] = []
        # Iterate remaining in ascending order; alternate sides starting with whichever
        # has more capacity.
        side = 0  # 0=left, 1=right
        for item in remaining:
            placed = False
            for _ in range(2):
                if side == 0 and len(left_part) < n_left:
                    left_part.append(item)
                    placed = True
                    side = 1
                    break
                elif side == 1 and len(right_part) < n_right:
                    right_part.append(item)
                    placed = True
                    side = 0
                    break
                else:
                    side = 1 - side
            if not placed:
                return None
        # left_part contains items with smaller distances first; we want growing distance
        # going outward from center, so reverse left_part so it reads center->extreme.
        # Final left order (index 0..center-1) should be: largest -> smaller (toward center)
        # left_part right now: in ascending distance, but they sit between center and start.
        # We want index 0 = largest of left, index center-1 = smallest of left.
        left_seq = list(reversed(left_part))   # largest -> smallest
        right_seq = list(right_part)           # smallest -> largest
        for i, item in enumerate(left_seq):
            order[i] = item
        for i, item in enumerate(right_seq):
            order[center + 1 + i] = item
        if any(o is None for o in order):
            return None
        return order  # type: ignore[return-value]

    if pattern == 'recede_approach':
        # Lambda-shape: small ... largest ... small
        center = num_frames // 2
        order: List[Optional[Tuple[int, float]]] = [None] * num_frames
        order[center] = desc[0]  # largest
        remaining = desc[1:]     # descending order, second-largest first
        n_left = center
        n_right = num_frames - center - 1
        left_part: List[Tuple[int, float]] = []
        right_part: List[Tuple[int, float]] = []
        side = 0
        for item in remaining:
            placed = False
            for _ in range(2):
                if side == 0 and len(left_part) < n_left:
                    left_part.append(item)
                    placed = True
                    side = 1
                    break
                elif side == 1 and len(right_part) < n_right:
                    right_part.append(item)
                    placed = True
                    side = 0
                    break
                else:
                    side = 1 - side
            if not placed:
                return None
        # left_part: descending (large->small), we want index 0 = smallest, center-1 = largest (toward center)
        left_seq = list(reversed(left_part))  # smallest -> largest
        right_seq = list(right_part)          # largest -> smallest
        for i, item in enumerate(left_seq):
            order[i] = item
        for i, item in enumerate(right_seq):
            order[center + 1 + i] = item
        if any(o is None for o in order):
            return None
        return order  # type: ignore[return-value]

    return None


def _materialize_sequence(
    candidate_indices: Sequence[int],
    pool: PosePool,
    goal_R: np.ndarray,
    rng: random.Random,
    rotation_max_angle: float,
    perturb_deg: float,
    pairwise_angle_max: float,
    max_consecutive_step: float,
) -> Optional[Dict[str, Any]]:
    """
    Build the sequence: pick rotations per frame, validate pairwise angle and
    spatial step. Returns a dict with positions / rotations / sources / ... or
    None if validation fails.
    """
    positions: List[np.ndarray] = []
    rotations: List[np.ndarray] = []
    rotation_sources: List[str] = []

    for idx in candidate_indices:
        pos = pool.positions[idx]
        traj_R = pool.rotations[idx]
        rot, src = pick_rotation_for_frame(
            goal_R, traj_R, rng,
            max_angle=rotation_max_angle,
            perturb_deg=perturb_deg,
        )
        positions.append(pos)
        rotations.append(rot)
        rotation_sources.append(src)

    if not _check_pairwise_rotation(rotations, pairwise_angle_max):
        return None
    if not _check_consecutive_step(positions, max_consecutive_step):
        return None

    return {
        'positions': positions,
        'rotations': rotations,
        'rotation_sources': rotation_sources,
        'pool_indices': list(candidate_indices),
    }


# ============================================================
# Trend / selection sequence builders
# ============================================================

def find_trend_sequence(
    pool: PosePool,
    sorted_indices: List[int],
    sorted_dists: List[float],
    goal_R: np.ndarray,
    pattern: str,
    num_frames: int,
    rng: random.Random,
    min_distance_step: float,
    rotation_max_angle: float,
    perturb_deg: float,
    pairwise_angle_max: float,
    max_consecutive_step: float,
    num_search_attempts: int,
) -> Optional[Dict[str, Any]]:
    """
    Try to build a sequence for *pattern* by random K-attempt sampling.

    Strategy: sort candidates by distance, partition into ``num_frames`` bins,
    randomly draw one from each bin, then arrange by pattern. Validate
    distance margin / pairwise rotation / spatial step. Repeat up to
    ``num_search_attempts``.
    """
    n = len(sorted_indices)
    if n < num_frames:
        return None

    # Need a min total spread so that adjacent bins can differ by min_distance_step
    total_spread = sorted_dists[-1] - sorted_dists[0]
    if total_spread < min_distance_step * (num_frames - 1):
        return None

    for _ in range(num_search_attempts):
        # Random bin sampling on sorted list
        n_bins = num_frames
        boundaries = [int(round(i * n / n_bins)) for i in range(n_bins + 1)]
        picked_pairs: List[Tuple[int, float]] = []
        ok = True
        for b in range(n_bins):
            lo, hi = boundaries[b], boundaries[b + 1]
            if hi <= lo:
                ok = False
                break
            choice = rng.randrange(lo, hi)
            picked_pairs.append((sorted_indices[choice], sorted_dists[choice]))
        if not ok:
            continue

        # picked_pairs is in ascending distance order. Arrange per pattern.
        ordered = _arrange_by_pattern(picked_pairs, pattern, num_frames)
        if ordered is None:
            continue

        ordered_distances = [d for _, d in ordered]
        if not _check_distance_margin(ordered_distances, min_distance_step):
            continue

        # Verify pattern monotonicity properties explicitly
        if not _verify_pattern(ordered_distances, pattern):
            continue

        ordered_pool_idx = [pi for pi, _ in ordered]
        seq = _materialize_sequence(
            ordered_pool_idx, pool, goal_R, rng,
            rotation_max_angle=rotation_max_angle,
            perturb_deg=perturb_deg,
            pairwise_angle_max=pairwise_angle_max,
            max_consecutive_step=max_consecutive_step,
        )
        if seq is None:
            continue

        seq['distances_to_goal'] = ordered_distances
        seq['pattern'] = pattern
        return seq

    return None


def _verify_pattern(distances: List[float], pattern: str) -> bool:
    n = len(distances)
    if pattern == 'approach':
        return all(distances[i] > distances[i + 1] for i in range(n - 1))
    if pattern == 'recede':
        return all(distances[i] < distances[i + 1] for i in range(n - 1))
    if pattern == 'approach_recede':
        center = n // 2
        if any(distances[i] <= distances[i + 1] for i in range(center)):
            return False
        if any(distances[i] >= distances[i + 1] for i in range(center, n - 1)):
            return False
        # Ensure mid is strict minimum
        return all(distances[i] > distances[center] for i in range(n) if i != center)
    if pattern == 'recede_approach':
        center = n // 2
        if any(distances[i] >= distances[i + 1] for i in range(center)):
            return False
        if any(distances[i] <= distances[i + 1] for i in range(center, n - 1)):
            return False
        return all(distances[i] < distances[center] for i in range(n) if i != center)
    return False


def find_selection_sequence(
    pool: PosePool,
    sorted_indices: List[int],
    sorted_dists: List[float],
    goal_R: np.ndarray,
    sub_type: str,
    num_frames: int,
    rng: random.Random,
    min_selection_margin: float,
    rotation_max_angle: float,
    perturb_deg: float,
    pairwise_angle_max: float,
    max_consecutive_step: float,
    num_search_attempts: int,
) -> Optional[Dict[str, Any]]:
    """
    Build a selection sequence.

    Choose a frame whose distance is the global min (closest) or max (farthest)
    among the chosen N frames, with margin >= ``min_selection_margin`` against
    the others. Other frames are sampled from the remaining pool.
    """
    n = len(sorted_indices)
    if n < num_frames:
        return None

    sorted_dists_arr = np.array(sorted_dists)

    if sub_type == 'closest':
        extremum_local_idx = 0  # smallest distance
        # other frames must have distance >= extremum + margin
        threshold = sorted_dists_arr[extremum_local_idx] + min_selection_margin
        eligible_local = np.where(sorted_dists_arr >= threshold)[0].tolist()
    elif sub_type == 'farthest':
        extremum_local_idx = len(sorted_dists_arr) - 1  # largest distance
        threshold = sorted_dists_arr[extremum_local_idx] - min_selection_margin
        eligible_local = np.where(sorted_dists_arr <= threshold)[0].tolist()
    else:
        return None

    if len(eligible_local) < num_frames - 1:
        return None

    extremum_pool_idx = sorted_indices[extremum_local_idx]
    extremum_dist = float(sorted_dists[extremum_local_idx])

    for _ in range(num_search_attempts):
        if len(eligible_local) < num_frames - 1:
            return None
        chosen_local = rng.sample(eligible_local, num_frames - 1)
        # Insert extremum at a random position
        all_local = list(chosen_local)
        insert_pos = rng.randrange(0, num_frames)
        all_local.insert(insert_pos, extremum_local_idx)

        ordered_pool_idx = [sorted_indices[li] for li in all_local]
        ordered_distances = [float(sorted_dists[li]) for li in all_local]

        # Sanity-check the extremum holds
        if sub_type == 'closest':
            min_idx = int(np.argmin(ordered_distances))
            if min_idx != insert_pos:
                continue
            others = [d for i, d in enumerate(ordered_distances) if i != insert_pos]
            if any(d - extremum_dist < min_selection_margin for d in others):
                continue
        else:
            max_idx = int(np.argmax(ordered_distances))
            if max_idx != insert_pos:
                continue
            others = [d for i, d in enumerate(ordered_distances) if i != insert_pos]
            if any(extremum_dist - d < min_selection_margin for d in others):
                continue

        seq = _materialize_sequence(
            ordered_pool_idx, pool, goal_R, rng,
            rotation_max_angle=rotation_max_angle,
            perturb_deg=perturb_deg,
            pairwise_angle_max=pairwise_angle_max,
            max_consecutive_step=max_consecutive_step,
        )
        if seq is None:
            continue

        seq['distances_to_goal'] = ordered_distances
        seq['extremum_index'] = insert_pos
        seq['sub_type'] = sub_type
        return seq

    return None


# ============================================================
# Sample assembly
# ============================================================

def _option_letters(n: int) -> List[str]:
    if n <= 26:
        return list(string.ascii_uppercase[:n])
    return [f"O{i + 1}" for i in range(n)]


def _build_trend_options(
    correct_pattern: str, rng: random.Random,
) -> Tuple[Dict[str, str], str, Dict[str, str]]:
    """Return (options, correct_letter, label_to_letter)."""
    patterns = list(TREND_PATTERNS)
    rng.shuffle(patterns)
    letters = ['A', 'B', 'C', 'D']
    options: Dict[str, str] = {}
    label_to_letter: Dict[str, str] = {}
    for letter, pat in zip(letters, patterns):
        options[letter] = TREND_DESCRIPTIONS[pat]
        label_to_letter[pat] = letter
    return options, label_to_letter[correct_pattern], label_to_letter


def _build_selection_options(
    num_frames: int, correct_index: int, rng: random.Random,
) -> Tuple[Dict[str, Dict[str, int]], str]:
    """
    For selection task, options are letters mapped to frame indices in the
    sequence. We keep a stable identity mapping (A->frame 0, B->frame 1, ...)
    so that the question can refer to the displayed frame numbers directly.
    The correct answer is determined by the sequence's extremum index.
    """
    letters = _option_letters(num_frames)
    options: Dict[str, Dict[str, int]] = {}
    for i, letter in enumerate(letters):
        options[letter] = {'frame_index': i}
    return options, letters[correct_index]


def _select_goal_indices(
    pool: PosePool,
    rng: random.Random,
    max_goals: int,
) -> List[int]:
    n = len(pool)
    indices = list(range(n))
    rng.shuffle(indices)
    if max_goals > 0:
        return indices[:max_goals]
    return indices


def extract_samples_from_scene(
    pool: PosePool,
    rng: random.Random,
    num_frames: int,
    task_types: List[str],
    max_goals_per_scene: int,
    max_samples_per_goal: int,
    min_distance_step: float,
    min_selection_margin: float,
    max_consecutive_step: float,
    frame_goal_angle_max: float,
    rotation_use_max_angle: float,
    rotation_perturb_deg: float,
    pairwise_angle_max: float,
    num_search_attempts: int,
    skip_self_distance: float = 0.05,
    inner_stats: Optional[Dict[str, int]] = None,
    stay_back: bool = False,
    stay_back_angle_max: float = 90.0,
) -> List[Dict[str, Any]]:
    """Generate distance samples for one scene from its pose pool."""
    inner_stats = inner_stats if inner_stats is not None else {}

    samples: List[Dict[str, Any]] = []
    if len(pool) < num_frames + 1:
        return samples

    # Pre-compute positions array for fast distance queries
    pos_array = np.stack(pool.positions, axis=0).astype(np.float32)  # (N, 3)
    rot_array = np.stack(pool.rotations, axis=0).astype(np.float32)  # (N, 3, 3)

    goal_indices = _select_goal_indices(pool, rng, max_goals_per_scene)

    for t_idx in goal_indices:
        goal_pos = pool.positions[t_idx]
        goal_rot = pool.rotations[t_idx]

        # Compute distances from this goal to all pool entries
        diffs = pos_array - goal_pos[None, :]
        dists = np.linalg.norm(diffs, axis=1)

        # Vectorized rotation angle computation
        R_diffs = np.matmul(goal_rot, rot_array.transpose(0, 2, 1))
        traces = np.trace(R_diffs, axis1=1, axis2=2)
        traces = np.clip(traces, -1.0, 3.0)
        cos_a = np.clip((traces - 1.0) / 2.0, -1.0, 1.0)
        angles = np.degrees(np.arccos(cos_a))

        # Use fast boolean indexing to construct candidate indices instead of python loop
        valid_mask = dists >= skip_self_distance
        valid_mask[t_idx] = False
        if stay_back:
            valid_mask &= stay_back_mask(
                goal_pos=goal_pos,
                goal_R_Rwc=goal_rot,
                positions=pos_array,
                angle_max_deg=stay_back_angle_max,
            )
        candidate_indices_arr = np.where(valid_mask)[0]

        if len(candidate_indices_arr) < num_frames:
            inner_stats['skipped_too_few_candidates'] = inner_stats.get(
                'skipped_too_few_candidates', 0) + 1
            continue

        candidate_distances = dists[candidate_indices_arr]
        
        # Argsort ONCE per goal instead of inside every search attempt
        order = np.argsort(candidate_distances)
        sorted_indices = candidate_indices_arr[order].tolist()
        sorted_dists = candidate_distances[order].tolist()

        goal_samples_count = 0

        rng.shuffle(task_types)
        for task_type in task_types:
            if max_samples_per_goal > 0 and goal_samples_count >= max_samples_per_goal:
                break

            if task_type == 'trend':
                patterns = list(TREND_PATTERNS)
                rng.shuffle(patterns)
                for pattern in patterns:
                    if max_samples_per_goal > 0 and goal_samples_count >= max_samples_per_goal:
                        break
                    seq = find_trend_sequence(
                        pool=pool,
                        sorted_indices=sorted_indices,
                        sorted_dists=sorted_dists,
                        goal_R=goal_rot,
                        pattern=pattern,
                        num_frames=num_frames,
                        rng=rng,
                        min_distance_step=min_distance_step,
                        rotation_max_angle=rotation_use_max_angle,
                        perturb_deg=rotation_perturb_deg,
                        pairwise_angle_max=pairwise_angle_max,
                        max_consecutive_step=max_consecutive_step,
                        num_search_attempts=num_search_attempts,
                    )
                    if seq is None:
                        inner_stats[f'failed_trend_{pattern}'] = inner_stats.get(
                            f'failed_trend_{pattern}', 0) + 1
                        continue

                    sample = _build_sample(
                        pool=pool, t_idx=t_idx,
                        goal_pos=goal_pos, goal_rot=goal_rot,
                        seq=seq,
                        task_type='trend',
                        sub_type=None,
                        gt_label=pattern,
                        rng=rng,
                    )
                    samples.append(sample)
                    goal_samples_count += 1

            elif task_type == 'selection':
                sub_types = ['closest', 'farthest']
                rng.shuffle(sub_types)
                for sub_type in sub_types:
                    if max_samples_per_goal > 0 and goal_samples_count >= max_samples_per_goal:
                        break
                    seq = find_selection_sequence(
                        pool=pool,
                        sorted_indices=sorted_indices,
                        sorted_dists=sorted_dists,
                        goal_R=goal_rot,
                        sub_type=sub_type,
                        num_frames=num_frames,
                        rng=rng,
                        min_selection_margin=min_selection_margin,
                        rotation_max_angle=rotation_use_max_angle,
                        perturb_deg=rotation_perturb_deg,
                        pairwise_angle_max=pairwise_angle_max,
                        max_consecutive_step=max_consecutive_step,
                        num_search_attempts=num_search_attempts,
                    )
                    if seq is None:
                        inner_stats[f'failed_selection_{sub_type}'] = inner_stats.get(
                            f'failed_selection_{sub_type}', 0) + 1
                        continue

                    sample = _build_sample(
                        pool=pool, t_idx=t_idx,
                        goal_pos=goal_pos, goal_rot=goal_rot,
                        seq=seq,
                        task_type='selection',
                        sub_type=sub_type,
                        gt_label=int(seq['extremum_index']),
                        rng=rng,
                    )
                    samples.append(sample)
                    goal_samples_count += 1

    return samples


def _build_sample(
    pool: PosePool,
    t_idx: int,
    goal_pos: np.ndarray,
    goal_rot: np.ndarray,
    seq: Dict[str, Any],
    task_type: str,
    sub_type: Optional[str],
    gt_label: Any,
    rng: random.Random,
) -> Dict[str, Any]:
    """Assemble the JSON-serializable sample dict."""
    goal_meta = pool.sources[t_idx]
    goal_traj = goal_meta['trajectory']
    goal_traj_meta = pool.traj_meta.get(goal_traj, {})
    context = goal_traj_meta.get('context', {})

    scene = pool.scene
    model = context.get('model', goal_meta.get('model', 'unknown_model'))
    case_name = context.get('case', goal_meta.get('case', 'unknown_case'))
    trajectory_name = os.path.basename(os.path.dirname(goal_traj))

    if task_type == 'trend':
        options, correct_answer, label_map = _build_trend_options(gt_label, rng)
        gt_label_value = gt_label
        sub_type_str = None
    elif task_type == 'selection':
        options, correct_answer = _build_selection_options(
            num_frames=len(seq['positions']),
            correct_index=int(gt_label),
            rng=rng,
        )
        gt_label_value = int(gt_label)
        sub_type_str = sub_type
    else:
        raise ValueError(f"Unknown task_type: {task_type}")

    # Per-frame source meta (kept only in full mode -- caller may strip it)
    frame_sources: List[Dict[str, Any]] = []
    for pi in seq['pool_indices']:
        src = pool.sources[pi]
        frame_sources.append({
            'trajectory': src['trajectory'],
            'pose_index': src['pose_index'],
            'model': src['model'],
            'case': src['case'],
        })

    sample_id_parts = [
        sanitize_id_part(scene),
        sanitize_id_part(model),
        sanitize_id_part(case_name),
        sanitize_id_part(trajectory_name),
        sanitize_id_part(goal_meta.get('init_uid', 'unknown')),
        sanitize_id_part(goal_meta.get('goal_uid', 'unknown')),
        f"t{t_idx}",
        task_type,
        (sub_type_str or str(gt_label_value)),
    ]

    sample: Dict[str, Any] = {
        'sample_id': "_".join(sample_id_parts),
        'source_scene': scene,
        'source_model': model,
        'source_case': case_name,
        'source_trajectory': goal_traj,
        'goal_uid': goal_meta.get('goal_uid', ''),
        'init_uid': goal_meta.get('init_uid', ''),
        'model_path': goal_traj_meta.get('model_path', ''),
        'gaussian_checkpoint': goal_traj_meta.get('gaussian_checkpoint', ''),
        'task_type': task_type,
        'sub_type': sub_type_str,
        'num_frames': len(seq['positions']),
        'goal_position': goal_pos.tolist(),
        'goal_rotation': goal_rot.tolist(),
        'positions': [p.tolist() for p in seq['positions']],
        'rotations': [r.tolist() for r in seq['rotations']],
        'rotation_sources': list(seq['rotation_sources']),
        'distances_to_goal': [float(d) for d in seq['distances_to_goal']],
        'frame_sources': frame_sources,
        'options': options,
        'correct_answer': correct_answer,
        'gt_label': gt_label_value,
    }
    return sample


# ============================================================
# Balanced selection across (scene, model, case) groups
# ============================================================

def interleave_by_key(
    samples: List[Dict[str, Any]], key_fn, rng: random.Random,
) -> List[Dict[str, Any]]:
    buckets: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        buckets[key_fn(sample)].append(sample)

    keys = list(buckets.keys())
    rng.shuffle(keys)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    output = []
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


def _sample_task_key(sample: Dict[str, Any]) -> str:
    if sample['task_type'] == 'trend':
        return f"trend:{sample['gt_label']}"
    if sample['task_type'] == 'selection':
        return f"selection:{sample.get('sub_type')}"
    return sample['task_type']


def _projected_task_balance_score(
    sample: Dict[str, Any],
    task_counts: Dict[str, int],
    rng: random.Random,
) -> Tuple[int, int, float]:
    key = _sample_task_key(sample)
    projected = dict(task_counts)
    projected[key] = projected.get(key, 0) + 1
    counts = list(projected.values())
    return (
        max(counts) - min(counts),
        projected[key],
        rng.random(),
    )


def balanced_select_samples(
    candidates: List[Dict[str, Any]],
    total_samples: int,
    rng: random.Random,
    balance_task_type: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Round-robin across (scene, model, case) groups, optionally task-balanced."""
    stats = {
        'candidate_samples': len(candidates),
        'skipped_duplicate_goal_location': 0,
    }
    if not candidates:
        return [], stats

    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for sample in candidates:
        group_key = (
            sample.get('source_scene', 'unknown_scene'),
            sample.get('source_model', 'unknown_model'),
            sample.get('source_case', 'unknown_case'),
        )
        groups[group_key].append(sample)

    group_keys = list(groups.keys())
    rng.shuffle(group_keys)
    for key in group_keys:
        groups[key] = interleave_by_key(
            groups[key],
            key_fn=lambda sample: sample['source_trajectory'],
            rng=rng,
        )

    goal = len(candidates) if total_samples <= 0 else total_samples
    selected: List[Dict[str, Any]] = []
    used_goal_keys_by_scene: Dict[str, set] = defaultdict(set)
    selected_task_counts: Dict[str, int] = defaultdict(int)
    group_indices = {key: 0 for key in group_keys}

    while len(selected) < goal:
        added_this_round = False
        for key in group_keys:
            if len(selected) >= goal:
                break
            group = groups[key]
            idx = group_indices[key]
            chosen = None

            if balance_task_type:
                invalid_indices = []
                best_idx = None
                best_score = None
                for cand_idx in range(idx, len(group)):
                    candidate = group[cand_idx]
                    scene = candidate.get('source_scene', 'unknown_scene')
                    goal_loc_key = position_location_key(candidate['goal_position'])
                    if goal_loc_key in used_goal_keys_by_scene[scene]:
                        invalid_indices.append(cand_idx)
                        stats['skipped_duplicate_goal_location'] += 1
                        continue
                    score = _projected_task_balance_score(candidate, selected_task_counts, rng)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_idx = cand_idx
                if best_idx is not None:
                    chosen = group[best_idx]
                    scene = chosen.get('source_scene', 'unknown_scene')
                    used_goal_keys_by_scene[scene].add(
                        position_location_key(chosen['goal_position'])
                    )
                remove_indices = set(invalid_indices)
                if best_idx is not None:
                    remove_indices.add(best_idx)
                for ri in sorted(remove_indices, reverse=True):
                    del group[ri]
                group_indices[key] = idx
            else:
                while idx < len(group):
                    candidate = group[idx]
                    idx += 1
                    scene = candidate.get('source_scene', 'unknown_scene')
                    goal_loc_key = position_location_key(candidate['goal_position'])
                    if goal_loc_key in used_goal_keys_by_scene[scene]:
                        stats['skipped_duplicate_goal_location'] += 1
                        continue
                    chosen = candidate
                    used_goal_keys_by_scene[scene].add(goal_loc_key)
                    break
                group_indices[key] = idx

            if chosen is not None:
                selected.append(chosen)
                selected_task_counts[_sample_task_key(chosen)] += 1
                added_this_round = True

        if not added_this_round:
            break

    return selected, stats


# ============================================================
# Clean output
# ============================================================

def make_clean_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only fields needed for rendering / evaluation."""
    cleaned: Dict[str, Any] = {
        'global_id': sample['global_id'],
        'source_scene': sample.get('source_scene', ''),
        'model_path': sample.get('model_path', ''),
        'gaussian_checkpoint': sample.get('gaussian_checkpoint', ''),
        'task_type': sample['task_type'],
        'sub_type': sample.get('sub_type'),
        'num_frames': sample['num_frames'],
        'goal_position': sample['goal_position'],
        'goal_rotation': sample['goal_rotation'],
        'positions': sample['positions'],
        'rotations': sample['rotations'],
        'distances_to_goal': sample['distances_to_goal'],
        'options': sample['options'],
        'correct_answer': sample['correct_answer'],
        'gt_label': sample['gt_label'],
    }
    return cleaned


# ============================================================
# Keypoint-goal mode (use scene keypoints as goal poses)
# ============================================================

def load_scene_keypoints(
    results_root: str,
    scene: str,
    keypoint_subdir: str,
) -> Dict[str, Dict[str, Any]]:
    """Load all keypoint goals for a scene.

    Each keypoint lives at ``<results_root>/<scene>/<keypoint_subdir>/<uid>/pose.json``
    with at least ``location`` (world-space camera position) and ``rotation``
    (Rcw, world-to-camera) fields.
    """
    keypoint_root = os.path.join(results_root, scene, keypoint_subdir)
    if not os.path.isdir(keypoint_root):
        return {}

    keypoints: Dict[str, Dict[str, Any]] = {}
    for uid in sorted(os.listdir(keypoint_root)):
        pose_path = os.path.join(keypoint_root, uid, 'pose.json')
        if not os.path.isfile(pose_path):
            continue
        try:
            with open(pose_path, 'r') as f:
                pose = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        loc = pose.get('location')
        rot = pose.get('rotation')
        if loc is None or rot is None:
            continue
        try:
            location = np.asarray(loc, dtype=np.float32).reshape(3)
            Rcw = np.asarray(rot, dtype=np.float32).reshape(3, 3)
        except (TypeError, ValueError):
            continue

        keypoints[uid] = {
            'location': location,
            'rotation_Rwc': Rcw.T.astype(np.float32),
            'pose_path': pose_path,
        }
    return keypoints


def slerp_Rwc(R1: np.ndarray, R2: np.ndarray, t: float) -> np.ndarray:
    """Spherical interpolation between two rotation matrices (any consistent convention)."""
    from scipy.spatial.transform import Slerp
    rots = Rotation.from_matrix(np.stack([R1, R2], axis=0))
    return Slerp([0.0, 1.0], rots)(float(t)).as_matrix().astype(np.float32)


def gather_keypoint_candidates(
    goal_loc: np.ndarray,
    all_positions: List[np.ndarray],
    all_rotations: List[np.ndarray],
    max_goal_distance: float,
    skip_self_distance: float = 0.05,
    goal_R_Rwc: Optional[np.ndarray] = None,
    stay_back: bool = False,
    stay_back_angle_max: float = 90.0,
) -> List[Dict[str, Any]]:
    """Collect trajectory points within ``max_goal_distance`` of ``goal_loc``.

    When ``stay_back`` is set and ``goal_R_Rwc`` is provided, also drop any
    candidate where the (candidate -> goal) vector makes an angle larger than
    ``stay_back_angle_max`` with the goal's forward direction (i.e., the
    point is in front of the goal rather than behind it).
    """
    candidates: List[Dict[str, Any]] = []
    n = min(len(all_positions), len(all_rotations))
    if n == 0:
        return candidates

    fwd = goal_forward_world(goal_R_Rwc) if (stay_back and goal_R_Rwc is not None) else None
    fwd_norm = float(np.linalg.norm(fwd)) if fwd is not None else 0.0
    cos_thresh = float(np.cos(np.deg2rad(np.clip(stay_back_angle_max, 0.0, 180.0))))

    for i in range(n):
        pos = np.asarray(all_positions[i], dtype=np.float32)
        d = float(np.linalg.norm(pos - goal_loc))
        if d < skip_self_distance or d > max_goal_distance:
            continue
        if fwd is not None and fwd_norm > 1e-6:
            diff = goal_loc - pos
            cos_a = float(np.dot(diff, fwd) / (d * fwd_norm))
            if cos_a < cos_thresh:
                continue
        candidates.append({
            'position': pos,
            'rotation': np.asarray(all_rotations[i], dtype=np.float32),
            'distance': d,
            'pose_index': i,
            'interpolated': False,
        })
    return candidates


def interpolate_candidates(
    candidates: List[Dict[str, Any]],
    goal_loc: np.ndarray,
    num_required: int,
) -> List[Dict[str, Any]]:
    """Pad candidate list (sorted by ascending distance) up to ``num_required``.

    New points are inserted at the largest distance gap by lerping positions and
    slerping rotations between the two neighbors; they are flagged as
    ``interpolated=True`` and have ``pose_index=-1``.
    Returns the input untouched (just sorted) when fewer than 2 base points
    exist (interpolation cannot disambiguate a direction).
    """
    sorted_c = sorted(candidates, key=lambda c: c['distance'])
    if len(sorted_c) >= num_required or len(sorted_c) < 2:
        return sorted_c

    while len(sorted_c) < num_required:
        gaps = [(i, sorted_c[i + 1]['distance'] - sorted_c[i]['distance'])
                for i in range(len(sorted_c) - 1)]
        if not gaps:
            break
        i, _ = max(gaps, key=lambda g: g[1])
        a = sorted_c[i]
        b = sorted_c[i + 1]
        mid_pos = ((a['position'] + b['position']) / 2.0).astype(np.float32)
        mid_rot = slerp_Rwc(a['rotation'], b['rotation'], 0.5)
        mid_dist = float(np.linalg.norm(mid_pos - goal_loc))
        sorted_c.append({
            'position': mid_pos,
            'rotation': mid_rot,
            'distance': mid_dist,
            'pose_index': -1,
            'interpolated': True,
        })
        sorted_c.sort(key=lambda c: c['distance'])
    return sorted_c


def _bin_sample_candidates(
    candidates_sorted_asc: List[Dict[str, Any]],
    num_frames: int,
    rng: random.Random,
) -> Optional[List[Dict[str, Any]]]:
    """Pick ``num_frames`` candidates by splitting the sorted list into equal bins."""
    n = len(candidates_sorted_asc)
    if n < num_frames:
        return None
    if n == num_frames:
        return list(candidates_sorted_asc)
    boundaries = [int(round(i * n / num_frames)) for i in range(num_frames + 1)]
    picked: List[Dict[str, Any]] = []
    for b in range(num_frames):
        lo, hi = boundaries[b], boundaries[b + 1]
        if hi <= lo:
            return None
        picked.append(candidates_sorted_asc[rng.randrange(lo, hi)])
    return picked


def _materialize_keypoint_sequence(
    selected_in_order: List[Dict[str, Any]],
    goal_R: np.ndarray,
    rng: random.Random,
    rotation_max_angle: float,
    perturb_deg: float,
    pairwise_angle_max: float,
    max_consecutive_step: float,
) -> Optional[Dict[str, Any]]:
    """Pick rotations per frame and validate pairwise angle / spatial step."""
    positions: List[np.ndarray] = []
    rotations: List[np.ndarray] = []
    rotation_sources: List[str] = []
    pool_indices: List[int] = []
    interpolated_flags: List[bool] = []

    for c in selected_in_order:
        rot, src = pick_rotation_for_frame(
            goal_R, c['rotation'], rng,
            max_angle=rotation_max_angle,
            perturb_deg=perturb_deg,
        )
        positions.append(c['position'])
        rotations.append(rot)
        rotation_sources.append(f"interpolated_{src}" if c['interpolated'] else src)
        pool_indices.append(int(c['pose_index']))
        interpolated_flags.append(bool(c['interpolated']))

    if not _check_pairwise_rotation(rotations, pairwise_angle_max):
        return None
    if not _check_consecutive_step(positions, max_consecutive_step):
        return None

    return {
        'positions': positions,
        'rotations': rotations,
        'rotation_sources': rotation_sources,
        'pool_indices': pool_indices,
        'interpolated_flags': interpolated_flags,
    }


def find_keypoint_trend_sequence(
    candidates_sorted_asc: List[Dict[str, Any]],
    goal_R: np.ndarray,
    pattern: str,
    num_frames: int,
    rng: random.Random,
    min_distance_step: float,
    rotation_max_angle: float,
    perturb_deg: float,
    pairwise_angle_max: float,
    max_consecutive_step: float,
    num_search_attempts: int,
) -> Optional[Dict[str, Any]]:
    """Trend sequence over a per-trajectory candidate set sorted by distance."""
    n = len(candidates_sorted_asc)
    if n < num_frames:
        return None

    # If we have only num_frames candidates, sampling is deterministic --
    # one attempt is enough; otherwise try multiple bin samplings.
    attempts = 1 if n == num_frames else max(1, num_search_attempts)

    for _ in range(attempts):
        picked = _bin_sample_candidates(candidates_sorted_asc, num_frames, rng)
        if picked is None:
            return None

        pairs = [(i, c['distance']) for i, c in enumerate(picked)]
        ordered_pairs = _arrange_by_pattern(pairs, pattern, num_frames)
        if ordered_pairs is None:
            continue
        ordered_distances = [d for _, d in ordered_pairs]
        if not _check_distance_margin(ordered_distances, min_distance_step):
            continue
        if not _verify_pattern(ordered_distances, pattern):
            continue

        ordered_selected = [picked[i] for i, _ in ordered_pairs]
        seq = _materialize_keypoint_sequence(
            ordered_selected, goal_R, rng,
            rotation_max_angle=rotation_max_angle,
            perturb_deg=perturb_deg,
            pairwise_angle_max=pairwise_angle_max,
            max_consecutive_step=max_consecutive_step,
        )
        if seq is None:
            continue

        seq['distances_to_goal'] = ordered_distances
        seq['pattern'] = pattern
        return seq

    return None


def find_keypoint_selection_sequence(
    candidates_sorted_asc: List[Dict[str, Any]],
    goal_R: np.ndarray,
    sub_type: str,
    num_frames: int,
    rng: random.Random,
    min_selection_margin: float,
    rotation_max_angle: float,
    perturb_deg: float,
    pairwise_angle_max: float,
    max_consecutive_step: float,
    num_search_attempts: int,
) -> Optional[Dict[str, Any]]:
    """Selection sequence (closest / farthest) over per-trajectory candidates."""
    n = len(candidates_sorted_asc)
    if n < num_frames:
        return None

    distances = [c['distance'] for c in candidates_sorted_asc]

    if sub_type == 'closest':
        extremum_local_idx = 0
        threshold = distances[extremum_local_idx] + min_selection_margin
        eligible_local = [i for i, d in enumerate(distances) if d >= threshold]
    elif sub_type == 'farthest':
        extremum_local_idx = n - 1
        threshold = distances[extremum_local_idx] - min_selection_margin
        eligible_local = [i for i, d in enumerate(distances) if d <= threshold]
    else:
        return None

    if len(eligible_local) < num_frames - 1:
        return None

    extremum_dist = float(distances[extremum_local_idx])

    for _ in range(max(1, num_search_attempts)):
        chosen_local = rng.sample(eligible_local, num_frames - 1)
        all_local = list(chosen_local)
        insert_pos = rng.randrange(0, num_frames)
        all_local.insert(insert_pos, extremum_local_idx)
        ordered_distances = [float(distances[li]) for li in all_local]

        if sub_type == 'closest':
            if int(np.argmin(ordered_distances)) != insert_pos:
                continue
            others = [d for i, d in enumerate(ordered_distances) if i != insert_pos]
            if any(d - extremum_dist < min_selection_margin for d in others):
                continue
        else:
            if int(np.argmax(ordered_distances)) != insert_pos:
                continue
            others = [d for i, d in enumerate(ordered_distances) if i != insert_pos]
            if any(extremum_dist - d < min_selection_margin for d in others):
                continue

        ordered_selected = [candidates_sorted_asc[li] for li in all_local]
        seq = _materialize_keypoint_sequence(
            ordered_selected, goal_R, rng,
            rotation_max_angle=rotation_max_angle,
            perturb_deg=perturb_deg,
            pairwise_angle_max=pairwise_angle_max,
            max_consecutive_step=max_consecutive_step,
        )
        if seq is None:
            continue

        seq['distances_to_goal'] = ordered_distances
        seq['extremum_index'] = insert_pos
        seq['sub_type'] = sub_type
        return seq

    return None


def _build_keypoint_sample(
    keypoint_uid: str,
    keypoint_role: str,
    goal_pos: np.ndarray,
    goal_rot: np.ndarray,
    traj_path: str,
    traj_data: Dict[str, Any],
    context: Dict[str, str],
    seq: Dict[str, Any],
    task_type: str,
    sub_type: Optional[str],
    gt_label: Any,
    rng: random.Random,
) -> Dict[str, Any]:
    """Assemble a JSON-serializable sample dict for keypoint-goal mode."""
    scene = context.get('scene', 'unknown_scene')
    model = context.get('model', 'unknown_model')
    case_name = context.get('case', 'unknown_case')
    trajectory_name = os.path.basename(os.path.dirname(traj_path))

    if task_type == 'trend':
        options, correct_answer, _ = _build_trend_options(gt_label, rng)
        gt_label_value: Any = gt_label
        sub_type_str: Optional[str] = None
    elif task_type == 'selection':
        options, correct_answer = _build_selection_options(
            num_frames=len(seq['positions']),
            correct_index=int(gt_label),
            rng=rng,
        )
        gt_label_value = int(gt_label)
        sub_type_str = sub_type
    else:
        raise ValueError(f"Unknown task_type: {task_type}")

    interp_flags = list(seq.get('interpolated_flags', [False] * len(seq['positions'])))

    frame_sources: List[Dict[str, Any]] = []
    for i, pi in enumerate(seq['pool_indices']):
        frame_sources.append({
            'trajectory': traj_path,
            'pose_index': int(pi),
            'model': model,
            'case': case_name,
            'interpolated': bool(interp_flags[i]) if i < len(interp_flags) else False,
        })

    sample_id_parts = [
        sanitize_id_part(scene),
        sanitize_id_part(model),
        sanitize_id_part(case_name),
        sanitize_id_part(trajectory_name),
        sanitize_id_part(traj_data.get('init_uid', 'unknown')),
        sanitize_id_part(traj_data.get('goal_uid', 'unknown')),
        f"kp{sanitize_id_part(keypoint_uid)}-{keypoint_role.replace('_uid','')}",
        task_type,
        (sub_type_str or str(gt_label_value)),
    ]

    return {
        'sample_id': "_".join(sample_id_parts),
        'source_scene': scene,
        'source_model': model,
        'source_case': case_name,
        'source_trajectory': traj_path,
        'goal_uid': traj_data.get('goal_uid', ''),
        'init_uid': traj_data.get('init_uid', ''),
        'model_path': traj_data.get('model_path', ''),
        'gaussian_checkpoint': traj_data.get('gaussian_checkpoint', ''),
        'task_type': task_type,
        'sub_type': sub_type_str,
        'num_frames': len(seq['positions']),
        'goal_position': goal_pos.tolist(),
        'goal_rotation': goal_rot.tolist(),
        'positions': [p.tolist() for p in seq['positions']],
        'rotations': [r.tolist() for r in seq['rotations']],
        'rotation_sources': list(seq['rotation_sources']),
        'distances_to_goal': [float(d) for d in seq['distances_to_goal']],
        'frame_sources': frame_sources,
        'options': options,
        'correct_answer': correct_answer,
        'gt_label': gt_label_value,
        'keypoint_uid': keypoint_uid,
        'keypoint_role': keypoint_role,
        'interpolated_flags': interp_flags,
    }


def collect_keypoint_samples(
    case_dirs: List[str],
    results_root: str,
    results_dir: str,
    keypoint_subdir: str,
    rng: random.Random,
    num_frames: int,
    task_types: List[str],
    keypoint_max_distance: float,
    max_samples_per_goal: int,
    min_distance_step: float,
    min_selection_margin: float,
    max_consecutive_step: float,
    rotation_use_max_angle: float,
    rotation_perturb_deg: float,
    pairwise_angle_max: float,
    num_search_attempts: int,
    success_only: bool,
    stats: Dict[str, int],
    stay_back: bool = False,
    stay_back_angle_max: float = 90.0,
) -> List[Dict[str, Any]]:
    """Generate samples using scene keypoints as goals (one per init_uid / goal_uid match)."""
    case_contexts = {
        case_dir: parse_case_context(case_dir, results_root, results_dir)
        for case_dir in case_dirs
    }

    scene_keypoints_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
    samples: List[Dict[str, Any]] = []

    for case_dir in case_dirs:
        context = case_contexts[case_dir]
        scene = context.get('scene', 'unknown_scene')

        if scene not in scene_keypoints_cache:
            scene_keypoints_cache[scene] = load_scene_keypoints(
                results_root=results_root,
                scene=scene,
                keypoint_subdir=keypoint_subdir,
            )
        keypoints = scene_keypoints_cache[scene]
        if not keypoints:
            stats['skipped_no_scene_keypoints'] = stats.get('skipped_no_scene_keypoints', 0) + 1
            continue

        traj_keypoint_root = os.path.join(results_root, scene, keypoint_subdir)
        traj_keypoint_root = traj_keypoint_root if os.path.isdir(traj_keypoint_root) else None

        for traj_path in find_trajectory_files(case_dir):
            stats['total_trajectories'] = stats.get('total_trajectories', 0) + 1
            traj_data = load_trajectory(traj_path)
            if traj_data is None:
                stats['skipped_load_error'] = stats.get('skipped_load_error', 0) + 1
                continue

            result = build_full_pose_sequence(traj_data, traj_keypoint_root)
            if result is None:
                stats['skipped_no_init'] = stats.get('skipped_no_init', 0) + 1
                continue
            all_positions, all_rotations = result

            init_uid = traj_data.get('init_uid', '') or ''
            goal_uid = traj_data.get('goal_uid', '') or ''
            goal_specs: List[Tuple[str, str, Dict[str, Any]]] = []
            for role, uid in (('init_uid', init_uid), ('goal_uid', goal_uid)):
                if uid and uid in keypoints:
                    goal_specs.append((role, uid, keypoints[uid]))
            if not goal_specs:
                stats['skipped_no_matching_keypoint'] = stats.get('skipped_no_matching_keypoint', 0) + 1
                continue

            stats['valid_trajectories_kp'] = stats.get('valid_trajectories_kp', 0) + 1

            for role, uid, kp in goal_specs:
                goal_loc = kp['location']
                goal_rot = kp['rotation_Rwc']

                candidates = gather_keypoint_candidates(
                    goal_loc=goal_loc,
                    all_positions=all_positions,
                    all_rotations=all_rotations,
                    max_goal_distance=keypoint_max_distance,
                    goal_R_Rwc=goal_rot,
                    stay_back=stay_back,
                    stay_back_angle_max=stay_back_angle_max,
                )

                if success_only and len(candidates) == 0:
                    stats['skipped_no_close_point'] = stats.get('skipped_no_close_point', 0) + 1
                    continue

                if len(candidates) < 2:
                    stats['skipped_too_few_candidates_kp'] = stats.get(
                        'skipped_too_few_candidates_kp', 0) + 1
                    continue

                if len(candidates) < num_frames:
                    candidates = interpolate_candidates(candidates, goal_loc, num_frames)

                candidates_sorted = sorted(candidates, key=lambda c: c['distance'])
                if len(candidates_sorted) < num_frames:
                    stats['skipped_interp_failed'] = stats.get('skipped_interp_failed', 0) + 1
                    continue

                goal_samples_count = 0
                shuffled_task_types = list(task_types)
                rng.shuffle(shuffled_task_types)

                for task_type in shuffled_task_types:
                    if max_samples_per_goal > 0 and goal_samples_count >= max_samples_per_goal:
                        break

                    if task_type == 'trend':
                        patterns = list(TREND_PATTERNS)
                        rng.shuffle(patterns)
                        for pattern in patterns:
                            if (max_samples_per_goal > 0
                                    and goal_samples_count >= max_samples_per_goal):
                                break
                            seq = find_keypoint_trend_sequence(
                                candidates_sorted_asc=candidates_sorted,
                                goal_R=goal_rot,
                                pattern=pattern,
                                num_frames=num_frames,
                                rng=rng,
                                min_distance_step=min_distance_step,
                                rotation_max_angle=rotation_use_max_angle,
                                perturb_deg=rotation_perturb_deg,
                                pairwise_angle_max=pairwise_angle_max,
                                max_consecutive_step=max_consecutive_step,
                                num_search_attempts=num_search_attempts,
                            )
                            if seq is None:
                                stats[f'failed_trend_{pattern}_kp'] = stats.get(
                                    f'failed_trend_{pattern}_kp', 0) + 1
                                continue
                            samples.append(_build_keypoint_sample(
                                keypoint_uid=uid,
                                keypoint_role=role,
                                goal_pos=goal_loc,
                                goal_rot=goal_rot,
                                traj_path=traj_path,
                                traj_data=traj_data,
                                context=context,
                                seq=seq,
                                task_type='trend',
                                sub_type=None,
                                gt_label=pattern,
                                rng=rng,
                            ))
                            goal_samples_count += 1

                    elif task_type == 'selection':
                        sub_types_local = ['closest', 'farthest']
                        rng.shuffle(sub_types_local)
                        for sub_type in sub_types_local:
                            if (max_samples_per_goal > 0
                                    and goal_samples_count >= max_samples_per_goal):
                                break
                            seq = find_keypoint_selection_sequence(
                                candidates_sorted_asc=candidates_sorted,
                                goal_R=goal_rot,
                                sub_type=sub_type,
                                num_frames=num_frames,
                                rng=rng,
                                min_selection_margin=min_selection_margin,
                                rotation_max_angle=rotation_use_max_angle,
                                perturb_deg=rotation_perturb_deg,
                                pairwise_angle_max=pairwise_angle_max,
                                max_consecutive_step=max_consecutive_step,
                                num_search_attempts=num_search_attempts,
                            )
                            if seq is None:
                                stats[f'failed_selection_{sub_type}_kp'] = stats.get(
                                    f'failed_selection_{sub_type}_kp', 0) + 1
                                continue
                            samples.append(_build_keypoint_sample(
                                keypoint_uid=uid,
                                keypoint_role=role,
                                goal_pos=goal_loc,
                                goal_rot=goal_rot,
                                traj_path=traj_path,
                                traj_data=traj_data,
                                context=context,
                                seq=seq,
                                task_type='selection',
                                sub_type=sub_type,
                                gt_label=int(seq['extremum_index']),
                                rng=rng,
                            ))
                            goal_samples_count += 1

    return samples


# ============================================================
# Main collection pipeline
# ============================================================

def collect_samples(
    results_root: str = "outputs",
    results_dir: str = "results",
    traj_dirs: Optional[List[str]] = None,
    scenes: Optional[List[str]] = None,
    models: Optional[List[str]] = None,
    cases: Optional[List[str]] = None,
    num_frames: int = 5,
    task_types: Optional[List[str]] = None,
    total_samples: int = -1,
    max_goals_per_scene: int = -1,
    max_samples_per_goal: int = -1,
    min_distance_step: float = 0.5,
    min_selection_margin: float = 1.0,
    max_consecutive_step: float = 3.0,
    frame_goal_angle_max: float = 45.0,
    rotation_use_max_angle: float = 45.0,
    rotation_perturb_deg: float = 15.0,
    pairwise_angle_max: float = 90.0,
    num_search_attempts: int = 30,
    keypoint_path: Optional[str] = None,
    keypoint_dir_name: str = "keypoint",
    success_only: bool = False,
    balance_task_type: bool = False,
    seed: int = 42,
    use_keypoint: bool = False,
    keypoint_subdir: str = "cases_random/keypoints",
    keypoint_max_distance: float = 10.0,
    stay_back: bool = False,
    stay_back_angle_max: float = 90.0,
) -> List[Dict[str, Any]]:
    """Collect distance QA samples from one or more rollout case directories."""
    if num_frames < 3:
        raise ValueError("--num_frames must be >= 3 (need a meaningful trend / selection)")

    task_types = task_types or list(TASK_TYPES)
    for tt in task_types:
        if tt not in TASK_TYPES:
            raise ValueError(f"Unknown task_type {tt}; must be in {TASK_TYPES}")

    rng = random.Random(seed)
    np.random.seed(seed)

    case_dirs = discover_case_dirs(
        results_root=results_root,
        results_dir=results_dir,
        scenes=scenes,
        models=models,
        cases=cases,
        traj_dirs=traj_dirs,
    )

    if not case_dirs:
        print("[Error] No case directories found.")
        return []

    print(f"Found {len(case_dirs)} case directories")

    stats: Dict[str, int] = defaultdict(int)
    candidate_samples: List[Dict[str, Any]] = []
    inner_stats: Dict[str, int] = defaultdict(int)
    pools: Dict[str, PosePool] = {}

    if use_keypoint:
        print(f"[Keypoint mode] Using scene keypoints under <scene>/{keypoint_subdir} as goals "
              f"(max distance: {keypoint_max_distance:.1f}m)"
              + (f", stay_back<= {stay_back_angle_max:.1f} deg" if stay_back else ""))
        candidate_samples = collect_keypoint_samples(
            case_dirs=case_dirs,
            results_root=results_root,
            results_dir=results_dir,
            keypoint_subdir=keypoint_subdir,
            rng=rng,
            num_frames=num_frames,
            task_types=list(task_types),
            keypoint_max_distance=keypoint_max_distance,
            max_samples_per_goal=max_samples_per_goal,
            min_distance_step=min_distance_step,
            min_selection_margin=min_selection_margin,
            max_consecutive_step=max_consecutive_step,
            rotation_use_max_angle=rotation_use_max_angle,
            rotation_perturb_deg=rotation_perturb_deg,
            pairwise_angle_max=pairwise_angle_max,
            num_search_attempts=num_search_attempts,
            success_only=success_only,
            stats=stats,
            stay_back=stay_back,
            stay_back_angle_max=stay_back_angle_max,
        )
    else:
        pools = build_scene_pose_pools(
            case_dirs=case_dirs,
            results_root=results_root,
            results_dir=results_dir,
            keypoint_path=keypoint_path,
            keypoint_dir_name=keypoint_dir_name,
            success_only=success_only,
            stats=stats,
        )

        if not pools:
            print("[Error] No pose pools could be built.")
            return []

        print(f"Built pose pools for {len(pools)} scene(s):")
        for scene, pool in sorted(pools.items()):
            print(f"  {scene}: {len(pool)} poses across {len(pool.traj_meta)} trajectories")

        for scene, pool in pools.items():
            scene_samples = extract_samples_from_scene(
                pool=pool,
                rng=rng,
                num_frames=num_frames,
                task_types=list(task_types),
                max_goals_per_scene=max_goals_per_scene,
                max_samples_per_goal=max_samples_per_goal,
                min_distance_step=min_distance_step,
                min_selection_margin=min_selection_margin,
                max_consecutive_step=max_consecutive_step,
                frame_goal_angle_max=frame_goal_angle_max,
                rotation_use_max_angle=rotation_use_max_angle,
                rotation_perturb_deg=rotation_perturb_deg,
                pairwise_angle_max=pairwise_angle_max,
                num_search_attempts=num_search_attempts,
                inner_stats=inner_stats,
                stay_back=stay_back,
                stay_back_angle_max=stay_back_angle_max,
            )
            candidate_samples.extend(scene_samples)

    all_samples, selection_stats = balanced_select_samples(
        candidate_samples,
        total_samples=total_samples,
        rng=rng,
        balance_task_type=balance_task_type,
    )

    for i, sample in enumerate(all_samples):
        sample['global_id'] = i

    print(f"\n{'=' * 55}")
    print("Collection Statistics")
    print(f"{'=' * 55}")
    print(f"  Case directories found       : {len(case_dirs)}")
    print(f"  Total trajectories found     : {stats.get('total_trajectories', 0)}")
    print(f"  Valid trajectories           : {stats.get('valid_trajectories', 0)}")
    print(f"  Skipped (load error)         : {stats.get('skipped_load_error', 0)}")
    print(f"  Skipped (no init_location)   : {stats.get('skipped_no_init', 0)}")
    print(f"  Skipped (unsuccessful)       : {stats.get('skipped_unsuccessful', 0)}")
    if use_keypoint:
        print(f"  Keypoint mode                : ON  (subdir={keypoint_subdir}, "
              f"max_dist={keypoint_max_distance:.1f}m)")
        print(f"  Trajectories matched keypoint: {stats.get('valid_trajectories_kp', 0)}")
        print(f"  Skipped (no scene keypoints) : {stats.get('skipped_no_scene_keypoints', 0)}")
        print(f"  Skipped (uid not in keypts)  : {stats.get('skipped_no_matching_keypoint', 0)}")
        print(f"  Skipped (no close point)     : {stats.get('skipped_no_close_point', 0)}")
        print(f"  Skipped (<2 candidates)      : {stats.get('skipped_too_few_candidates_kp', 0)}")
        print(f"  Skipped (interp failed)      : {stats.get('skipped_interp_failed', 0)}")
    else:
        print(f"  Scenes with pose pool        : {len(pools)}")
    print(f"  Total candidate samples      : {selection_stats['candidate_samples']}")
    print(f"  Skipped duplicate goal loc : {selection_stats['skipped_duplicate_goal_location']}")
    if total_samples > 0:
        print(f"  Requested total samples      : {total_samples}")
    print(f"  Total samples collected      : {len(all_samples)}")

    if inner_stats:
        print(f"\n  Per-goal build failures:")
        for k in sorted(inner_stats.keys()):
            print(f"    {k}: {inner_stats[k]}")

    if use_keypoint:
        kp_failure_keys = sorted(k for k in stats.keys()
                                 if k.startswith('failed_') and k.endswith('_kp'))
        if kp_failure_keys:
            print(f"\n  Per-(trajectory, goal) build failures (keypoint mode):")
            for k in kp_failure_keys:
                print(f"    {k}: {stats[k]}")

    if all_samples:
        # Source distribution
        source_counts: Dict[Tuple[str, str, str], int] = defaultdict(int)
        for s in all_samples:
            source_counts[(s.get('source_scene', ''), s.get('source_model', ''), s.get('source_case', ''))] += 1
        print(f"\n  Source distribution:")
        for (scene, model, case_name), count in sorted(source_counts.items()):
            print(f"    {scene} / {model} / {case_name}: {count}")

        # task_type distribution
        task_dist: Dict[str, int] = defaultdict(int)
        for s in all_samples:
            task_dist[_sample_task_key(s)] += 1
        print(f"\n  Task / sub-type distribution:")
        for k in sorted(task_dist):
            cnt = task_dist[k]
            print(f"    {k:30s}: {cnt:>5d}  ({100 * cnt / len(all_samples):.1f}%)")

        # rotation_sources distribution
        rot_dist: Dict[str, int] = defaultdict(int)
        for s in all_samples:
            for rs in s['rotation_sources']:
                rot_dist[rs] += 1
        total_frames = sum(rot_dist.values())
        print(f"\n  Rotation source distribution (frames):")
        for k in sorted(rot_dist):
            cnt = rot_dist[k]
            pct = 100 * cnt / total_frames if total_frames else 0.0
            print(f"    {k:30s}: {cnt:>6d}  ({pct:.1f}%)")

        # distances_to_goal rough histogram
        all_dists = [d for s in all_samples for d in s['distances_to_goal']]
        if all_dists:
            arr = np.array(all_dists)
            print(f"\n  Distance-to-goal stats (m): "
                  f"min={arr.min():.2f}  mean={arr.mean():.2f}  "
                  f"median={np.median(arr):.2f}  max={arr.max():.2f}")

        # correct_answer distribution per task_type
        ca_dist: Dict[Tuple[str, str], int] = defaultdict(int)
        for s in all_samples:
            ca_dist[(s['task_type'], s['correct_answer'])] += 1
        print(f"\n  Correct-answer distribution (task_type, letter):")
        for (tt, letter), cnt in sorted(ca_dist.items()):
            print(f"    {tt:12s} {letter}: {cnt}")

    return all_samples


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Collect distance-perception QA samples from navigation rollouts",
    )

    # Common discovery / output args (mirroring action / prediction scripts)
    parser.add_argument("--results_root", type=str, default="outputs",
                        help="Root outputs directory containing <scene>/<results_dir>/<model>/<case>")
    parser.add_argument("--results_dir", type=str, default="results",
                        help="Results folder name under each scene directory")
    parser.add_argument("--traj_dir", type=str, nargs="*",
                        help="Explicit case directories. Overrides --scenes/--models/--cases.")
    parser.add_argument("--scenes", type=str, nargs="*",
                        help="Scene names or glob patterns under --results_root")
    parser.add_argument("--models", "--vlm_models", dest="models", type=str, nargs="*",
                        help="VLM model folder names or glob patterns under --results_dir")
    parser.add_argument("--cases", "--case_dirs", dest="cases", type=str, nargs="*",
                        help="Case folder names or glob patterns")
    parser.add_argument("--output", type=str, default="eval/subtask_distance_samples.json",
                        help="Output JSON file path")
    parser.add_argument("--keypoint_path", type=str, default=None,
                        help="Single keypoints directory for loading init rotations from pose.json")
    parser.add_argument("--keypoint_dir_name", type=str, default="keypoint",
                        help="Per-scene keypoint folder name when --keypoint_path is not given")
    parser.add_argument("--success_only", action="store_true",
                        help="Only sample trajectories with goal_distance_opt < 5m or final goal_distance < 5m")
    parser.add_argument("--clean_data", action="store_true",
                        help="Save only minimal sample fields; omit metadata/source/debug fields")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    # Sample-shape parameters
    parser.add_argument("--num_frames", type=int, default=5,
                        help="Number of sequence frames per sample (default: 5)")
    parser.add_argument("--task_types", type=str, nargs="*", default=None,
                        choices=TASK_TYPES,
                        help=f"Which task types to generate (default: all of {TASK_TYPES})")

    # Quantity / balancing
    parser.add_argument("--total_samples", type=int, default=-1,
                        help="Desired total samples across all selected data (-1 for unlimited)")
    parser.add_argument("--max_goals_per_scene", type=int, default=-1,
                        help="Max number of goal poses sampled per scene (-1 for all)")
    parser.add_argument("--max_samples_per_goal", type=int, default=1,
                        help="Max samples generated per goal pose (default: 1)")
    parser.add_argument("--balance_task_type", action="store_true",
                        help="Try to make selected task_type / pattern / sub_type distribution uniform")

    # Distance / angle thresholds
    parser.add_argument("--min_distance_step", type=float, default=1.0,
                        help="Min distance margin between consecutive frames in trend task (m)")
    parser.add_argument("--min_selection_margin", type=float, default=1.0,
                        help="Min distance margin between extremum frame and the rest in selection task (m)")
    parser.add_argument("--max_consecutive_step", type=float, default=3.0,
                        help="Max spatial distance between consecutive frames in the displayed sequence (m)")
    parser.add_argument("--frame_goal_angle_max", type=float, default=45.0,
                        help="Max allowed rotation angle (deg) between goal rotation and a frame's "
                             "trajectory rotation; if exceeded, the frame falls back to perturbed R_t")
    parser.add_argument("--rotation_use_max_angle", type=float, default=None,
                        help="Override threshold for using a candidate's trajectory rotation directly. "
                             "If None, uses --frame_goal_angle_max.")
    parser.add_argument("--rotation_perturb_deg", type=float, default=15.0,
                        help="Perturbation magnitude (deg) around up axis when falling back to R_t")
    parser.add_argument("--pairwise_angle_max", type=float, default=90.0,
                        help="Max pairwise rotation angle (deg) between any two frames in the sequence")
    parser.add_argument("--num_search_attempts", type=int, default=30,
                        help="Random search attempts when constructing each (goal, task) sequence")

    # Keypoint-goal mode
    parser.add_argument("--use_keypoint", action="store_true",
                        help="Use scene keypoints (e.g. <scene>/cases_random/keypoints/<uid>/pose.json) "
                             "as the goal. For each trajectory, the keypoint matching its init_uid or "
                             "goal_uid is used; trajectory points within --keypoint_max_distance form "
                             "the candidate pool (interpolated when fewer than --num_frames). With "
                             "--success_only, the trajectory only needs >=1 point inside the threshold.")
    parser.add_argument("--keypoint_subdir", type=str, default="cases_random/keypoints",
                        help="Per-scene subdirectory containing keypoint folders (each with pose.json) "
                             "when --use_keypoint is set (default: cases_random/keypoints)")
    parser.add_argument("--keypoint_max_distance", type=float, default=10.0,
                        help="Upper distance threshold (m) for trajectory points to qualify as candidates "
                             "around a keypoint goal in --use_keypoint mode (default: 10.0)")

    # Direction-consistency filter
    parser.add_argument("--stay_back", action="store_true",
                        help="Require every sampled frame to lie 'behind' the goal: the vector from "
                             "the frame's position to the goal must make an angle <= "
                             "--stay_back_angle_max with the goal's forward direction. This avoids "
                             "ambiguous samples where the camera moves further from the goal's "
                             "location along its line of sight (visually getting closer to objects in "
                             "the goal image).")
    parser.add_argument("--stay_back_angle_max", type=float, default=90.0,
                        help="Max allowed angle (deg) between the (frame -> goal) direction and the "
                             "goal's forward direction when --stay_back is set (default: 90.0)")

    args = parser.parse_args()

    rotation_use_max_angle = (
        args.rotation_use_max_angle
        if args.rotation_use_max_angle is not None
        else args.frame_goal_angle_max
    )

    samples = collect_samples(
        results_root=args.results_root,
        results_dir=args.results_dir,
        traj_dirs=args.traj_dir,
        scenes=args.scenes,
        models=args.models,
        cases=args.cases,
        num_frames=args.num_frames,
        task_types=args.task_types,
        total_samples=args.total_samples,
        max_goals_per_scene=args.max_goals_per_scene,
        max_samples_per_goal=args.max_samples_per_goal,
        min_distance_step=args.min_distance_step,
        min_selection_margin=args.min_selection_margin,
        max_consecutive_step=args.max_consecutive_step,
        frame_goal_angle_max=args.frame_goal_angle_max,
        rotation_use_max_angle=rotation_use_max_angle,
        rotation_perturb_deg=args.rotation_perturb_deg,
        pairwise_angle_max=args.pairwise_angle_max,
        num_search_attempts=args.num_search_attempts,
        keypoint_path=args.keypoint_path,
        keypoint_dir_name=args.keypoint_dir_name,
        success_only=args.success_only,
        balance_task_type=args.balance_task_type,
        seed=args.seed,
        use_keypoint=args.use_keypoint,
        keypoint_subdir=args.keypoint_subdir,
        keypoint_max_distance=args.keypoint_max_distance,
        stay_back=args.stay_back,
        stay_back_angle_max=args.stay_back_angle_max,
    )

    if not samples:
        print("\n[Error] No samples collected. Check your trajectory directory.")
        return

    case_dirs = discover_case_dirs(
        results_root=args.results_root,
        results_dir=args.results_dir,
        scenes=args.scenes,
        models=args.models,
        cases=args.cases,
        traj_dirs=args.traj_dir,
    )

    if args.clean_data:
        output_data = {
            'samples': [make_clean_sample(sample) for sample in samples],
        }
    else:
        output_data = {
            'metadata': {
                'results_root': args.results_root,
                'results_dir': args.results_dir,
                'source_dirs': case_dirs,
                'scene_patterns': parse_multi_patterns(args.scenes),
                'model_patterns': parse_multi_patterns(args.models),
                'case_patterns': parse_multi_patterns(args.cases),
                'num_frames': args.num_frames,
                'task_types': args.task_types or list(TASK_TYPES),
                'requested_total_samples': args.total_samples,
                'total_samples': len(samples),
                'max_goals_per_scene': args.max_goals_per_scene,
                'max_samples_per_goal': args.max_samples_per_goal,
                'min_distance_step': args.min_distance_step,
                'min_selection_margin': args.min_selection_margin,
                'max_consecutive_step': args.max_consecutive_step,
                'frame_goal_angle_max': args.frame_goal_angle_max,
                'rotation_use_max_angle': rotation_use_max_angle,
                'rotation_perturb_deg': args.rotation_perturb_deg,
                'pairwise_angle_max': args.pairwise_angle_max,
                'num_search_attempts': args.num_search_attempts,
                'success_only': args.success_only,
                'success_threshold_m': 5.0,
                'balance_task_type': args.balance_task_type,
                'keypoint_path': args.keypoint_path,
                'keypoint_dir_name': args.keypoint_dir_name,
                'use_keypoint': args.use_keypoint,
                'keypoint_subdir': args.keypoint_subdir,
                'keypoint_max_distance': args.keypoint_max_distance,
                'stay_back': args.stay_back,
                'stay_back_angle_max': args.stay_back_angle_max,
                'seed': args.seed,
                'trend_descriptions': TREND_DESCRIPTIONS,
                'selection_descriptions': SELECTION_DESCRIPTIONS,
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
