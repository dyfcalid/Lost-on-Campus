#!/usr/bin/env python3
"""
Collect observation-prediction sub-task samples from navigation rollout trajectories.

Given trajectory JSON files from VLM navigation rollouts, this script creates
multiple-choice QA samples for evaluating VLM spatial reasoning (implicit world
model ability).

Each sample presents:
  - A starting observation pose (position + rotation)
  - An action sequence (e.g., ["W", "Q"])
  - Four candidate observation options (A/B/C/D), each defined by a pose
    (position + rotation). Only ONE is the correct result after executing
    the action sequence from the start pose.

Images are NOT saved here -- they will be rendered on-the-fly during VLM evaluation.

Distractor generation (3 wrong options per sample, mixed strategy):
  1. action_perturbation -- Modify one action in the GT sequence (substitute or
     reverse direction), compute the resulting pose.
  2. nearby_rollout     -- An actual pose from a different step in the same
     trajectory (visually plausible but wrong).
  3. random_actions     -- A fully random action sequence of the same length,
     compute the resulting pose.

All distractors are checked for discriminability against GT and each other
(min positional distance or min rotation angle difference).

Usage:
    # Batch over multiple scenes / models / cases
    python scripts/collect_subtask_prediction_samples.py \
        --results_root outputs \
        --scenes 24_Clark 28_Garland \
        --results_dir results \
        --models qwen3.5_27b \
        --cases cases_random \
        --output eval/subtask_prediction_samples.json \
        --min_actions 1 \
        --max_actions 5 \
        --stride 3 \
        --seed 42 \
        --clean_data \
        --total_samples 1000 \


    # Or collect from explicit case directories:
    python scripts/collect_subtask_prediction_samples.py \
        --traj_dir outputs/24_Clark/results/qwen3.5_27b/cases_random \
        --output eval/subtask_prediction_samples.json \
        --keypoint_path outputs/24_Clark/keypoint
"""

import argparse
import glob
import json
import os
import random
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


# ============================================================
# Constants
# ============================================================

# Valid navigation actions (excluding X=stop)
VALID_ACTIONS = ['W', 'S', 'A', 'D', 'Q', 'E']
VALID_ACTIONS_SET = set(VALID_ACTIONS)

ACTION_DESCRIPTIONS = {
    'W': 'Move forward 1 meter',
    'S': 'Move backward 1 meter',
    'A': 'Turn left 45 degrees',
    'D': 'Turn right 45 degrees',
    'Q': 'Turn left 15 degrees',
    'E': 'Turn right 15 degrees',
}

# Opposite action mapping (maximises visual contrast for perturbation)
OPPOSITE_ACTIONS = {
    'W': 'S', 'S': 'W',
    'A': 'D', 'D': 'A',
    'Q': 'E', 'E': 'Q',
}


# ============================================================
# Action Simulation  (pure NumPy/SciPy, no GPU)
# ============================================================

def local_axes_from_Rwc(Rwc: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (right, up, forward) axes in world coords from Rwc (world-to-camera)."""
    Rc2w = Rwc.T
    right   = Rc2w[:, 0].astype(np.float32)
    up      = Rc2w[:, 1].astype(np.float32)
    forward = Rc2w[:, 2].astype(np.float32)
    return right, up, forward


def apply_single_action(
    C: np.ndarray, Rwc: np.ndarray, action: str,
    step_meters: float = 1.0, turn_angle_degrees: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply a single action to a pose.

    Replicates ActionSimulator._apply_action / render_vlm.py action mechanics:
      W/S  -- translate +/-1 m along camera forward
      A/D  -- rotate -/+45 degrees around local up
      Q/E  -- rotate -/+15 degrees around local up
    """
    right, up, fwd = local_axes_from_Rwc(Rwc)
    C_new   = C.copy()
    Rwc_new = Rwc.copy()
    action  = action.upper()

    if action == 'W':
        C_new = C + step_meters * fwd
    elif action == 'S':
        C_new = C - step_meters * fwd
    elif action in ('A', 'D', 'Q', 'E'):
        angle_map = {'A': -45, 'D': 45, 'Q': -turn_angle_degrees, 'E': turn_angle_degrees}
        angle = angle_map[action]
        quat  = Rotation.from_matrix(Rwc.T)
        delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
        Rwc_new = (delta * quat).as_matrix().T.astype(np.float32)
    elif action == 'Z':
        C_new = C + 0.5 * step_meters * up
    elif action == 'C':
        C_new = C - 0.5 * step_meters * up

    return C_new.astype(np.float32), Rwc_new


def apply_action_sequence(
    C: np.ndarray, Rwc: np.ndarray, actions: List[str],
    step_meters: float = 1.0, turn_angle_degrees: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply a list of actions sequentially and return the final (position, Rwc)."""
    C_curr   = C.copy()
    Rwc_curr = Rwc.copy()
    for act in actions:
        C_curr, Rwc_curr = apply_single_action(
            C_curr, Rwc_curr, act, step_meters, turn_angle_degrees
        )
    return C_curr, Rwc_curr


def replay_full_rotations(
    init_Rwc: np.ndarray, actions: List[str],
    step_meters: float = 1.0, turn_angle_degrees: float = 15.0,
) -> List[np.ndarray]:
    """Replay actions starting from *init_Rwc* and return Rwc **after** each action."""
    Rwc = init_Rwc.copy()
    out = []
    for act in actions:
        if act.upper() in VALID_ACTIONS_SET:
            _, Rwc = apply_single_action(np.zeros(3), Rwc, act.upper(),
                                         step_meters, turn_angle_degrees)
        out.append(Rwc.copy())
    return out


# ============================================================
# Pose discrimination helpers
# ============================================================

def rotation_angle_between(R1: np.ndarray, R2: np.ndarray) -> float:
    """Geodesic angle (degrees) between two rotation matrices."""
    R_diff = R1 @ R2.T
    trace  = np.clip(np.trace(R_diff), -1.0, 3.0)
    cos_a  = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def poses_discriminable(
    pos1, rot1, pos2, rot2,
    min_pose_dist: float = 2.0,
    min_angle_dist: float = 30.0,
) -> bool:
    """True when two poses are sufficiently different."""
    d_pos = float(np.linalg.norm(np.asarray(pos1) - np.asarray(pos2)))
    d_ang = rotation_angle_between(np.asarray(rot1), np.asarray(rot2))
    return d_pos >= min_pose_dist or d_ang >= min_angle_dist


# ============================================================
# Generic utilities
# ============================================================

def safe_float(value: Any) -> Optional[float]:
    """Convert numeric JSON values to finite floats."""
    if value is None:
        return None
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value_float):
        return None
    return value_float


def is_successful_trajectory(traj_data: Dict, threshold: float = 5.0) -> bool:
    """
    Return True if the trajectory reaches the goal within threshold meters.

    Successful when either goal_distance_opt is below the threshold, or the
    final recorded goal distance is below threshold.
    """
    goal_distance_opt = safe_float(traj_data.get("goal_distance_opt"))
    if goal_distance_opt is not None and goal_distance_opt < threshold:
        return True

    final_goal_distance = safe_float(traj_data.get("goal_distance"))
    if final_goal_distance is None:
        goal_distances = traj_data.get("goal_distances", [])
        if isinstance(goal_distances, list) and goal_distances:
            final_goal_distance = safe_float(goal_distances[-1])

    return final_goal_distance is not None and final_goal_distance < threshold


def parse_multi_patterns(values: Optional[List[str]]) -> List[str]:
    """Parse space-separated and comma-separated CLI patterns."""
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
    """Keep sample IDs readable while avoiding path separators."""
    return str(value or "unknown").replace(os.sep, "_").replace("/", "_")


def parse_case_context(case_dir: str, results_root: str, results_dir: str = "results") -> Dict[str, str]:
    """Infer scene/model/case names from outputs/<scene>/<results_dir>/<model>/<case>."""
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
    """Discover case directories to sample from."""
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
    """Find trajectory.json files under one case directory."""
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
    """Quantize a position for same-scene location de-duplication."""
    return tuple(round(float(value), precision) for value in position)


def sample_location_keys(sample: Dict[str, Any]) -> List[Tuple[float, ...]]:
    """Location keys used to dedup samples in the same scene."""
    keys = [position_location_key(sample["start_position"])]
    gt_end = sample.get("gt_end_position")
    if gt_end is not None:
        keys.append(position_location_key(gt_end))
    return keys


def projected_action_balance_score(
    sample: Dict[str, Any],
    action_counts: Dict[str, int],
    rng: random.Random,
) -> Tuple[int, int, int, float]:
    """Lower score means selecting this sample keeps action counts more uniform."""
    projected = {action: action_counts.get(action, 0) for action in VALID_ACTIONS}
    for action in sample["action_sequence"]:
        projected[action] = projected.get(action, 0) + 1

    counts = [projected[action] for action in VALID_ACTIONS]
    sample_current_count = sum(action_counts.get(action, 0) for action in sample["action_sequence"])
    return (
        max(counts) - min(counts),
        max(counts),
        sample_current_count,
        rng.random(),
    )


# ============================================================
# Trajectory loading & rotation recovery
# ============================================================

def load_trajectory(traj_path: str) -> Optional[Dict]:
    """Load and validate a trajectory JSON file."""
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
    """
    Pick the most appropriate keypoint root for a trajectory.

    Priority:
      1. Explicit ``--keypoint_path`` if provided.
      2. ``<results_root>/<scene>/<keypoint_dir_name>`` from parsed context.
      3. Walk up from the case directory looking for a ``<keypoint_dir_name>`` sibling.
    """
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
    """
    Recover the initial Rwc (world-to-camera) rotation.

    Priority:
      1. ``init_rotation`` field in the trajectory JSON
      2. Keypoint ``pose.json`` via *keypoint_path* / init_uid
      3. Back-compute from first stored rotation when first action is translation
      4. Identity matrix (fallback)
    """
    if 'init_rotation' in traj_data and traj_data['init_rotation'] is not None:
        return np.array(traj_data['init_rotation'], dtype=np.float32)

    if keypoint_path:
        init_uid  = traj_data.get('init_uid', '')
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
    actions     = traj_data.get('actions', [])
    if stored_rots and actions:
        if actions[0].upper() in ('W', 'S', 'Z', 'C'):
            return np.array(stored_rots[0], dtype=np.float32)

    return np.eye(3, dtype=np.float32)


def build_full_pose_sequence(
    traj_data: Dict, keypoint_path: Optional[str] = None,
) -> Optional[Tuple[List[np.ndarray], List[np.ndarray], List[str]]]:
    """
    Build aligned sequences ``(all_positions, all_rotations, raw_actions)``.

    * ``all_positions[0]``  = init_location  (before any action)
    * ``all_positions[i+1]``= position after executing ``raw_actions[i]``
    * ``all_rotations``     follows the same indexing

    Returns *None* when the trajectory lacks ``init_location``.
    """
    positions   = traj_data['trajectory']
    raw_actions = traj_data['actions']
    stored_rots = traj_data.get('rotations', [])
    init_loc    = traj_data.get('init_location')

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

    return all_positions, all_rotations, raw_actions


# ============================================================
# Distractor generation
# ============================================================

def perturb_action_sequence(
    gt_actions: List[str], rng: random.Random,
) -> List[str]:
    """
    Create a perturbed copy of *gt_actions* by substituting one action.

    Uses the opposite action (W<->S, Q<->E, A<->D) with 50% probability,
    otherwise a random alternative. Guarantees the result differs from GT.
    """
    actions = list(gt_actions)
    pos = rng.randint(0, len(actions) - 1)
    original = actions[pos]

    if rng.random() < 0.5 and original in OPPOSITE_ACTIONS:
        actions[pos] = OPPOSITE_ACTIONS[original]
    else:
        alts = [a for a in VALID_ACTIONS if a != original]
        actions[pos] = rng.choice(alts)

    if actions == list(gt_actions):
        alts = [a for a in VALID_ACTIONS if a != original]
        actions[pos] = rng.choice(alts)

    return actions


def random_action_sequence(
    num_actions: int, gt_actions: List[str], rng: random.Random,
    max_retries: int = 30,
) -> List[str]:
    """Generate a random action sequence guaranteed to differ from *gt_actions*."""
    for _ in range(max_retries):
        seq = [rng.choice(VALID_ACTIONS) for _ in range(num_actions)]
        if seq != list(gt_actions):
            return seq
    seq = list(gt_actions)
    pos = rng.randint(0, len(seq) - 1)
    alts = [a for a in VALID_ACTIONS if a != seq[pos]]
    seq[pos] = rng.choice(alts)
    return seq


def sample_nearby_rollout_pose(
    all_positions: List[np.ndarray],
    all_rotations: List[np.ndarray],
    gt_end_idx: int,
    gt_pos: np.ndarray,
    gt_rot: np.ndarray,
    min_steps_away: int = 2,
    min_pose_dist: float = 2.0,
    min_angle_dist: float = 30.0,
    rng: random.Random = None,
    max_candidates: int = 30,
) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    """Sample a discriminable pose from a different step in the same trajectory."""
    n = len(all_positions)
    candidates = [
        i for i in range(n)
        if abs(i - gt_end_idx) >= min_steps_away and i < len(all_rotations)
    ]
    if not candidates:
        candidates = [
            i for i in range(n) if i != gt_end_idx and i < len(all_rotations)
        ]
    if not candidates:
        return None

    rng = rng or random.Random()
    rng.shuffle(candidates)

    for idx in candidates[:max_candidates]:
        pos = all_positions[idx]
        rot = all_rotations[idx]
        if poses_discriminable(gt_pos, gt_rot, pos, rot, min_pose_dist, min_angle_dist):
            return pos, rot, idx

    return None


def generate_distractors(
    start_pos: np.ndarray,
    start_rot: np.ndarray,
    gt_actions: List[str],
    gt_end_pos: np.ndarray,
    gt_end_rot: np.ndarray,
    gt_end_idx: int,
    all_positions: List[np.ndarray],
    all_rotations: List[np.ndarray],
    min_pose_dist: float = 2.0,
    min_angle_dist: float = 30.0,
    rng: random.Random = None,
    max_retries: int = 15,
) -> List[Dict]:
    """Generate up to 3 distractors using a mixed strategy."""
    rng = rng or random.Random()
    distractors: List[Dict] = []
    used_poses: List[Tuple[np.ndarray, np.ndarray]] = [(gt_end_pos, gt_end_rot)]

    def is_unique(pos, rot):
        for p, r in used_poses:
            if not poses_discriminable(p, r, pos, rot, min_pose_dist, min_angle_dist):
                return False
        return True

    for _ in range(max_retries):
        perturbed = perturb_action_sequence(gt_actions, rng)
        pos, rot = apply_action_sequence(start_pos, start_rot, perturbed)
        if is_unique(pos, rot):
            distractors.append({
                'position': pos.tolist(),
                'rotation': rot.tolist(),
                'action_sequence': perturbed,
                'distractor_type': 'action_perturbation',
            })
            used_poses.append((pos, rot))
            break

    result = sample_nearby_rollout_pose(
        all_positions, all_rotations, gt_end_idx,
        gt_end_pos, gt_end_rot,
        min_steps_away=2,
        min_pose_dist=min_pose_dist,
        min_angle_dist=min_angle_dist,
        rng=rng,
    )
    if result is not None:
        pos, rot, src_idx = result
        if is_unique(pos, rot):
            distractors.append({
                'position': pos.tolist(),
                'rotation': rot.tolist(),
                'action_sequence': None,
                'distractor_type': 'nearby_rollout',
                'source_index': src_idx,
            })
            used_poses.append((pos, rot))

    for _ in range(max_retries):
        rand_seq = random_action_sequence(len(gt_actions), gt_actions, rng)
        pos, rot = apply_action_sequence(start_pos, start_rot, rand_seq)
        if is_unique(pos, rot):
            distractors.append({
                'position': pos.tolist(),
                'rotation': rot.tolist(),
                'action_sequence': rand_seq,
                'distractor_type': 'random_actions',
            })
            used_poses.append((pos, rot))
            break

    attempts = 0
    while len(distractors) < 3 and attempts < max_retries * 3:
        attempts += 1
        rand_seq = [rng.choice(VALID_ACTIONS) for _ in range(len(gt_actions))]
        pos, rot = apply_action_sequence(start_pos, start_rot, rand_seq)
        if is_unique(pos, rot):
            distractors.append({
                'position': pos.tolist(),
                'rotation': rot.tolist(),
                'action_sequence': rand_seq,
                'distractor_type': 'fallback_random',
            })
            used_poses.append((pos, rot))

    return distractors


# ============================================================
# Sample extraction (sliding window with random num_actions)
# ============================================================

def extract_samples_from_trajectory(
    traj_data: Dict,
    traj_path: str,
    all_positions: List[np.ndarray],
    all_rotations: List[np.ndarray],
    min_actions: int = 1,
    max_actions: int = 1,
    stride: int = 1,
    max_samples: int = -1,
    min_pose_dist: float = 2.0,
    min_angle_dist: float = 30.0,
    rng: Optional[random.Random] = None,
    source_context: Optional[Dict[str, str]] = None,
) -> List[Dict]:
    """
    Extract observation-prediction QA samples with a sliding window.

    For each window starting position (advanced by ``stride``), draw a random
    ``num_actions`` in ``[min_actions, max_actions]`` (capped by what is
    actually available) and create a sample with 4 options (1 GT + 3
    distractors).
    """
    assert min_actions >= 1, "Need at least 1 action to form a sample"
    assert max_actions >= min_actions, "max_actions must be >= min_actions"

    rng = rng or random.Random()
    source_context = source_context or {}
    raw_actions = traj_data['actions']

    valid_indices: List[int] = []
    valid_actions: List[str] = []
    for i, act in enumerate(raw_actions):
        if act.upper() in VALID_ACTIONS_SET:
            valid_indices.append(i)
            valid_actions.append(act.upper())

    if len(valid_actions) < min_actions:
        return []

    segments: List[Tuple[int, int]] = []
    seg_start = 0
    for i in range(1, len(valid_indices)):
        if valid_indices[i] != valid_indices[i - 1] + 1:
            if i - seg_start >= min_actions:
                segments.append((seg_start, i))
            seg_start = i
    if len(valid_indices) - seg_start >= min_actions:
        segments.append((seg_start, len(valid_indices)))

    samples: List[Dict] = []

    scene = source_context.get("scene", "unknown_scene")
    model = source_context.get("model", "unknown_model")
    case_name = source_context.get("case", "unknown_case")
    trajectory_name = os.path.basename(os.path.dirname(traj_path))

    for seg_s, seg_e in segments:
        seg_len = seg_e - seg_s

        for win_off in range(0, seg_len - min_actions + 1, stride):
            if 0 < max_samples <= len(samples):
                break

            max_available = min(max_actions, seg_len - win_off)
            if max_available < min_actions:
                continue
            num_actions = rng.randint(min_actions, max_available)

            action_slice = list(range(seg_s + win_off, seg_s + win_off + num_actions))
            first_global = valid_indices[action_slice[0]]

            start_idx = first_global
            end_idx   = first_global + num_actions

            if end_idx >= len(all_positions) or end_idx >= len(all_rotations):
                continue
            if start_idx >= len(all_rotations):
                continue

            start_pos = all_positions[start_idx]
            start_rot = all_rotations[start_idx]
            end_pos   = all_positions[end_idx]
            end_rot   = all_rotations[end_idx]

            if start_rot is None or end_rot is None:
                continue

            gt_action_seq = [valid_actions[ai] for ai in action_slice]

            dist_list = generate_distractors(
                start_pos=start_pos,
                start_rot=start_rot,
                gt_actions=gt_action_seq,
                gt_end_pos=end_pos,
                gt_end_rot=end_rot,
                gt_end_idx=end_idx,
                all_positions=all_positions,
                all_rotations=all_rotations,
                min_pose_dist=min_pose_dist,
                min_angle_dist=min_angle_dist,
                rng=rng,
            )

            if len(dist_list) < 3:
                continue

            gt_option = {
                'position': end_pos.tolist(),
                'rotation': end_rot.tolist(),
                'action_sequence': gt_action_seq,
                'distractor_type': 'gt',
            }
            all_opts = [gt_option] + dist_list[:3]
            rng.shuffle(all_opts)

            labels = ['A', 'B', 'C', 'D']
            options_dict = {}
            correct_answer = None
            for lbl, opt in zip(labels, all_opts):
                options_dict[lbl] = opt
                if opt['distractor_type'] == 'gt':
                    correct_answer = lbl

            sample = {
                'sample_id': "_".join([
                    sanitize_id_part(scene),
                    sanitize_id_part(model),
                    sanitize_id_part(case_name),
                    sanitize_id_part(trajectory_name),
                    sanitize_id_part(traj_data.get('init_uid', 'unknown')),
                    sanitize_id_part(traj_data.get('goal_uid', 'unknown')),
                    f"s{start_idx}",
                    f"{num_actions}a",
                ]),
                'source_trajectory': traj_path,
                'source_scene': scene,
                'source_model': model,
                'source_case': case_name,
                'goal_uid': traj_data.get('goal_uid', ''),
                'init_uid': traj_data.get('init_uid', ''),
                'model_path': traj_data.get('model_path', ''),
                'gaussian_checkpoint': traj_data.get('gaussian_checkpoint', ''),
                'start_position': start_pos.tolist(),
                'start_rotation': start_rot.tolist(),
                'action_sequence': gt_action_seq,
                'num_actions': num_actions,
                'correct_answer': correct_answer,
                'options': options_dict,
                'start_index': start_idx,
                'end_index': end_idx,
                'gt_end_position': end_pos.tolist(),
            }
            samples.append(sample)

        if 0 < max_samples <= len(samples):
            break

    if max_samples > 0 and len(samples) > max_samples:
        rng.shuffle(samples)
        samples = samples[:max_samples]

    return samples


# ============================================================
# Balanced selection across (scene, model, case) groups
# ============================================================

def interleave_by_key(
    samples: List[Dict[str, Any]],
    key_fn,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Shuffle each bucket, then round-robin buckets to avoid one source dominating."""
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


def balanced_select_samples(
    candidates: List[Dict[str, Any]],
    total_samples: int,
    rng: random.Random,
    balance_action: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Select samples as evenly as possible across scene/model/case groups.

    Samples that include any already-used quantized location in the same scene
    are skipped to prevent duplicate spatial points within a scene. When
    ``balance_action`` is True, within each per-group round we additionally
    pick the candidate that keeps the overall GT action distribution most
    uniform across ``VALID_ACTIONS``.
    """
    stats = {
        "candidate_samples": len(candidates),
        "skipped_duplicate_location": 0,
    }
    if not candidates:
        return [], stats

    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for sample in candidates:
        group_key = (
            sample.get("source_scene", "unknown_scene"),
            sample.get("source_model", "unknown_model"),
            sample.get("source_case", "unknown_case"),
        )
        groups[group_key].append(sample)

    group_keys = list(groups.keys())
    rng.shuffle(group_keys)
    for key in group_keys:
        groups[key] = interleave_by_key(
            groups[key],
            key_fn=lambda sample: sample["source_trajectory"],
            rng=rng,
        )

    target = len(candidates) if total_samples <= 0 else total_samples
    selected: List[Dict[str, Any]] = []
    used_locations_by_scene: Dict[str, set] = defaultdict(set)
    selected_action_counts: Dict[str, int] = {action: 0 for action in VALID_ACTIONS}
    group_indices = {key: 0 for key in group_keys}

    while len(selected) < target:
        added_this_round = False
        for key in group_keys:
            if len(selected) >= target:
                break

            group = groups[key]
            idx = group_indices[key]
            chosen = None
            if balance_action:
                invalid_indices = []
                best_idx = None
                best_score = None
                for candidate_idx in range(idx, len(group)):
                    candidate = group[candidate_idx]
                    scene = candidate.get("source_scene", "unknown_scene")
                    loc_keys = sample_location_keys(candidate)
                    if any(loc_key in used_locations_by_scene[scene] for loc_key in loc_keys):
                        invalid_indices.append(candidate_idx)
                        stats["skipped_duplicate_location"] += 1
                        continue

                    score = projected_action_balance_score(candidate, selected_action_counts, rng)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_idx = candidate_idx

                if best_idx is not None:
                    chosen = group[best_idx]
                    scene = chosen.get("source_scene", "unknown_scene")
                    used_locations_by_scene[scene].update(sample_location_keys(chosen))

                remove_indices = set(invalid_indices)
                if best_idx is not None:
                    remove_indices.add(best_idx)
                for remove_idx in sorted(remove_indices, reverse=True):
                    del group[remove_idx]
                group_indices[key] = idx
            else:
                while idx < len(group):
                    candidate = group[idx]
                    idx += 1
                    scene = candidate.get("source_scene", "unknown_scene")
                    loc_keys = sample_location_keys(candidate)
                    if any(loc_key in used_locations_by_scene[scene] for loc_key in loc_keys):
                        stats["skipped_duplicate_location"] += 1
                        continue
                    chosen = candidate
                    used_locations_by_scene[scene].update(loc_keys)
                    break

                group_indices[key] = idx

            if chosen is not None:
                selected.append(chosen)
                for action in chosen["action_sequence"]:
                    selected_action_counts[action] = selected_action_counts.get(action, 0) + 1
                added_this_round = True

        if not added_this_round:
            break

    return selected, stats


# ============================================================
# Clean output
# ============================================================

def make_clean_option(options: Dict[str, Any]) -> Dict[str, Any]:
    return {
        lbl: {
            'position': opt.get('position'),
            'rotation': opt.get('rotation'),
            'distractor_type': opt.get('distractor_type'),
        }
        for lbl, opt in options.items()
    }

def make_clean_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only the minimal fields needed for rendering/evaluation."""
    return {
        'global_id': sample['global_id'],
        'source_scene': sample.get('source_scene', ''),
        'model_path': sample.get('model_path', ''),
        'gaussian_checkpoint': sample.get('gaussian_checkpoint', ''),
        'num_actions': sample['num_actions'],
        'start_position': sample['start_position'],
        'start_rotation': sample['start_rotation'],
        'action_sequence': sample['action_sequence'],
        'correct_answer': sample['correct_answer'],
        'options': make_clean_option(sample['options']),
    }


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
    min_actions: int = 1,
    max_actions: int = 1,
    stride: int = 1,
    max_samples_per_traj: int = -1,
    total_samples: int = -1,
    min_pose_dist: float = 2.0,
    min_angle_dist: float = 30.0,
    keypoint_path: Optional[str] = None,
    keypoint_dir_name: str = "keypoint",
    success_only: bool = False,
    balance_action: bool = False,
    seed: int = 42,
) -> List[Dict]:
    """Collect prediction QA samples from one or more rollout case directories."""
    if min_actions < 1:
        raise ValueError("--min_actions must be >= 1")
    if max_actions < min_actions:
        raise ValueError("--max_actions must be >= --min_actions")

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

    case_contexts = {
        case_dir: parse_case_context(case_dir, results_root, results_dir)
        for case_dir in case_dirs
    }
    traj_records = []
    for case_dir in case_dirs:
        for traj_path in find_trajectory_files(case_dir):
            traj_records.append((traj_path, case_dir, case_contexts[case_dir]))

    if not traj_records:
        print("[Error] No trajectory files found in selected case directories.")
        return []

    print(f"Found {len(traj_records)} trajectory files")

    candidate_samples: List[Dict] = []
    stats = {
        'total_case_dirs': len(case_dirs),
        'total_trajectories': len(traj_records),
        'valid_trajectories': 0,
        'skipped_load_error': 0,
        'skipped_no_init': 0,
        'skipped_unsuccessful': 0,
        'skipped_too_short': 0,
        'rotation_stored': 0,
        'rotation_replayed': 0,
    }

    for traj_path, case_dir, context in traj_records:
        traj_data = load_trajectory(traj_path)
        if traj_data is None:
            stats['skipped_load_error'] += 1
            continue

        if success_only and not is_successful_trajectory(traj_data):
            stats['skipped_unsuccessful'] += 1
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
            stats['skipped_no_init'] += 1
            continue
        all_positions, all_rotations, _ = result

        has_stored = 'rotations' in traj_data and len(traj_data.get('rotations', [])) > 0
        stats['rotation_stored' if has_stored else 'rotation_replayed'] += 1

        traj_samples = extract_samples_from_trajectory(
            traj_data=traj_data,
            traj_path=traj_path,
            all_positions=all_positions,
            all_rotations=all_rotations,
            min_actions=min_actions,
            max_actions=max_actions,
            stride=stride,
            max_samples=max_samples_per_traj,
            min_pose_dist=min_pose_dist,
            min_angle_dist=min_angle_dist,
            rng=rng,
            source_context=context,
        )

        if not traj_samples:
            stats['skipped_too_short'] += 1
            continue

        stats['valid_trajectories'] += 1
        candidate_samples.extend(traj_samples)

    all_samples, selection_stats = balanced_select_samples(
        candidate_samples,
        total_samples=total_samples,
        rng=rng,
        balance_action=balance_action,
    )

    for i, sample in enumerate(all_samples):
        sample['global_id'] = i

    # ---- Report ----
    print(f"\n{'=' * 55}")
    print("Collection Statistics")
    print(f"{'=' * 55}")
    print(f"  Case directories found      : {stats['total_case_dirs']}")
    print(f"  Total trajectories found    : {stats['total_trajectories']}")
    print(f"  Valid trajectories          : {stats['valid_trajectories']}")
    print(f"  Skipped (load error)        : {stats['skipped_load_error']}")
    print(f"  Skipped (no init_location)  : {stats['skipped_no_init']}")
    print(f"  Skipped (unsuccessful)      : {stats['skipped_unsuccessful']}")
    print(f"  Skipped (too short)         : {stats['skipped_too_short']}")
    print(f"  Rotation from stored data   : {stats['rotation_stored']}")
    print(f"  Rotation replayed (computed): {stats['rotation_replayed']}")
    print(f"  Candidate samples           : {selection_stats['candidate_samples']}")
    print(f"  Skipped duplicate locations : {selection_stats['skipped_duplicate_location']}")
    if total_samples > 0:
        print(f"  Requested total samples     : {total_samples}")
    print(f"  Total samples collected     : {len(all_samples)}")

    if all_samples:
        # Source distribution
        source_counts: Dict[Tuple[str, str, str], int] = {}
        for s in all_samples:
            key = (s.get('source_scene', ''), s.get('source_model', ''), s.get('source_case', ''))
            source_counts[key] = source_counts.get(key, 0) + 1
        print(f"\n  Source distribution:")
        for (scene, model, case_name), count in sorted(source_counts.items()):
            print(f"    {scene} / {model} / {case_name}: {count}")

        # Correct-answer distribution
        ans_dist: Dict[str, int] = {}
        for s in all_samples:
            ans_dist[s['correct_answer']] = ans_dist.get(s['correct_answer'], 0) + 1
        print(f"\n  Correct-answer distribution:")
        for k in sorted(ans_dist):
            print(f"    {k}: {ans_dist[k]:>5d}  ({100 * ans_dist[k] / len(all_samples):.1f}%)")

        # GT action distribution
        act_dist: Dict[str, int] = {}
        for s in all_samples:
            for a in s['action_sequence']:
                act_dist[a] = act_dist.get(a, 0) + 1
        print(f"\n  GT action distribution:")
        for a in sorted(act_dist):
            print(f"    {a} ({ACTION_DESCRIPTIONS.get(a, '?'):30s}): {act_dist[a]}")

        # Distractor-type distribution
        dt_dist: Dict[str, int] = {}
        for s in all_samples:
            for opt in s['options'].values():
                dt = opt['distractor_type']
                dt_dist[dt] = dt_dist.get(dt, 0) + 1
        print(f"\n  Distractor-type distribution:")
        for dt in sorted(dt_dist):
            print(f"    {dt:25s}: {dt_dist[dt]}")

        # num_actions distribution
        na_dist: Dict[int, int] = {}
        for s in all_samples:
            na_dist[s['num_actions']] = na_dist.get(s['num_actions'], 0) + 1
        print(f"\n  num_actions distribution:")
        for na in sorted(na_dist):
            print(f"    {na} actions: {na_dist[na]}")

    return all_samples


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Collect observation-prediction QA samples from navigation rollouts",
    )
    parser.add_argument(
        "--results_root", type=str, default="outputs",
        help="Root outputs directory containing <scene>/<results_dir>/<model>/<case>",
    )
    parser.add_argument(
        "--results_dir", type=str, default="results",
        help="Results folder name under each scene directory",
    )
    parser.add_argument(
        "--traj_dir", type=str, nargs="*",
        help="One or more explicit case directories. Overrides --scenes/--models/--cases discovery.",
    )
    parser.add_argument(
        "--scenes", type=str, nargs="*",
        help="Scene names or glob patterns under --results_root, e.g. 24_Clark 28_Garland",
    )
    parser.add_argument(
        "--models", "--vlm_models", dest="models", type=str, nargs="*",
        help="VLM model folder names or glob patterns under --results_dir, e.g. qwen3.5_27b",
    )
    parser.add_argument(
        "--cases", "--case_dirs", dest="cases", type=str, nargs="*",
        help="Case folder names or glob patterns, e.g. cases_random",
    )
    parser.add_argument(
        "--output", type=str, default="eval/subtask_prediction_samples.json",
        help="Output JSON file path (default: eval/subtask_prediction_samples.json)",
    )
    parser.add_argument(
        "--num_actions", type=int, default=None,
        help="Convenience: set both --min_actions and --max_actions to this value",
    )
    parser.add_argument(
        "--min_actions", type=int, default=1,
        help="Minimum number of actions per sample (>= 1)",
    )
    parser.add_argument(
        "--max_actions", type=int, default=1,
        help="Maximum number of actions per sample",
    )
    parser.add_argument(
        "--stride", type=int, default=1,
        help="Sliding-window stride (default: 1)",
    )
    parser.add_argument(
        "--max_samples_per_traj", type=int, default=-1,
        help="Max samples per trajectory (-1 for unlimited)",
    )
    parser.add_argument(
        "--total_samples", type=int, default=-1,
        help="Desired total samples across all selected data (-1 for unlimited)",
    )
    parser.add_argument(
        "--min_pose_dist", type=float, default=2.0,
        help="Min position distance (m) between any two options (default: 2.0)",
    )
    parser.add_argument(
        "--min_angle_dist", type=float, default=30.0,
        help="Min rotation angle (deg) between any two options (default: 30.0)",
    )
    parser.add_argument(
        "--keypoint_path", type=str, default=None,
        help="Single keypoints directory for loading init rotations from pose.json. "
             "If unset, falls back to <results_root>/<scene>/<keypoint_dir_name>",
    )
    parser.add_argument(
        "--keypoint_dir_name", type=str, default="keypoint",
        help="Per-scene keypoint folder name when --keypoint_path is not given",
    )
    parser.add_argument(
        "--success_only", action="store_true",
        help="Only sample trajectories with final goal distance < 5m or goal_distance_opt < 5m",
    )
    parser.add_argument(
        "--balance_action", action="store_true",
        help="Try to make selected GT action distribution as uniform as possible",
    )
    parser.add_argument(
        "--clean_data", action="store_true",
        help="Save only minimal sample fields; omit metadata/source/debug fields",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )

    args = parser.parse_args()

    # Resolve action range
    min_actions = args.min_actions
    max_actions = args.max_actions
    if args.num_actions is not None:
        min_actions = args.num_actions
        max_actions = args.num_actions

    total_samples = args.total_samples

    samples = collect_samples(
        results_root=args.results_root,
        results_dir=args.results_dir,
        traj_dirs=args.traj_dir,
        scenes=args.scenes,
        models=args.models,
        cases=args.cases,
        min_actions=min_actions,
        max_actions=max_actions,
        stride=args.stride,
        max_samples_per_traj=args.max_samples_per_traj,
        total_samples=total_samples,
        min_pose_dist=args.min_pose_dist,
        min_angle_dist=args.min_angle_dist,
        keypoint_path=args.keypoint_path,
        keypoint_dir_name=args.keypoint_dir_name,
        success_only=args.success_only,
        balance_action=args.balance_action,
        seed=args.seed,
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
                'min_actions': min_actions,
                'max_actions': max_actions,
                'num_actions': min_actions if min_actions == max_actions else None,
                'stride': args.stride,
                'requested_total_samples': total_samples,
                'total_samples': len(samples),
                'min_pose_dist': args.min_pose_dist,
                'min_angle_dist': args.min_angle_dist,
                'success_only': args.success_only,
                'success_threshold_m': 5.0,
                'balance_action': args.balance_action,
                'keypoint_path': args.keypoint_path,
                'keypoint_dir_name': args.keypoint_dir_name,
                'seed': args.seed,
                'action_space': ACTION_DESCRIPTIONS,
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
