"""
Collect localization sub-task samples from navigation rollout trajectories
combined with original reconstruction camera poses.

Task description
----------------
Given partial ego-centric observations, the VLM must place itself (init) or
its target (goal) onto a Bird's-Eye-View (BEV) map by selecting from 4 marker
locations. Two task types are produced per (init, goal) pair:

  * ``init_localization``  - Given the init image, locate the init pose on the 
    BEV among 4 candidate marker locations.

  * ``goal_localization``  - Given the init image and the goal image (with the
    init's location already drawn on the BEV), locate the goal pose on the
    BEV among 4 candidate marker locations.

This evaluates the VLM's capability for global localization from an
ego-centric image and its self-awareness about its own / target location.

Sampling strategy (per scene)
-----------------------------
For each navigation trajectory under
``<results_root>/<scene>/<results_dir>/<model>/<case>/.../trajectory.json``:

  1. Use ``trajectory["goal_location"]`` as the goal position. Goal heading is
     randomly rotated around the up axis (full 360 deg) until the angle
     constraints below hold.
  2. Pick another pose on the rollout trajectory as the init pose, using its
     recorded rotation.
  3. The pair must satisfy:
       * ``min_distance <= |init - goal| <= max_distance``
       * angle(init_fwd, init->goal direction) <= ``--max_view_angle``
       * angle(goal_fwd, init->goal direction) <= ``--max_view_angle``
       * angle(init_fwd, goal_fwd)             <= ``--max_view_angle``

For each successful pair both task types are produced:

  * ``init_localization`` (4 options):
      - correct  : init position+rotation
      - same_traj: a point on the same rollout trajectory (in distance range)
      - recon_traj x2: two points from the original reconstruction trajectory

  * ``goal_localization`` (4 options):
      - correct  : goal position+random rotation (the marker the VLM picks)
      - same_traj : a point on the same rollout trajectory (in distance range)
      - recon_traj: a point from the original reconstruction trajectory
      - goal_offset: ``goal_position`` perturbed by a random horizontal offset

All option positions are spaced at least ``--min_option_distance`` apart.

The script does NOT render any images; only QA metadata is written. The BEV
rendering and image cropping are handled later by the evaluation pipeline.

Usage
-----
    python scripts/collect_subtask_localization_samples.py \
        --results_root outputs \
        --data_root data \
        --scenes 24_Clark 28_Garland \
        --models qwen3.5_27b \
        --cases cases_random \
        --output eval/subtask_localization_samples.json \
        --min_distance 5.0 \
        --max_distance 25.0 \
        --min_option_distance 10.0 \
        --seed 42 \
        --clean_data \
        --total_samples 1000 \
        --success_only \

    # Or specify trajectory case directories explicitly:
    python scripts/collect_subtask_localization_samples.py \
        --traj_dir outputs/24_Clark/results/qwen3.5_27b/cases_random \
        --data_root data \
        --output eval/subtask_localization_samples.json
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
from scipy.spatial.transform import Rotation


# ============================================================
# COLMAP loader bootstrapping (mirrors collect_subtask_subgoal_samples.py)
# ============================================================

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

OPTION_LETTERS = ['A', 'B', 'C', 'D']
NUM_OPTIONS = len(OPTION_LETTERS)

TASK_INIT = 'init_localization'
TASK_GOAL = 'goal_localization'
TASK_TYPES = (TASK_INIT, TASK_GOAL)


# ============================================================
# Camera view container & loaders (CPU-only, no rendering)
# ============================================================

@dataclass
class SimpleView:
    """Minimal camera view container loaded from the original reconstruction."""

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
    """Return (right, up, forward) world-space axes from world->camera R."""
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


def perturb_rotation_around_up(
    R_wc: np.ndarray, perturb_deg: float, rng: random.Random,
) -> np.ndarray:
    """Rotate ``R_wc`` by a uniform random angle in [-perturb_deg, perturb_deg] around its up axis."""
    if perturb_deg <= 0:
        return R_wc.copy()
    _, up, _ = local_axes_from_Rwc(R_wc)
    angle = rng.uniform(-perturb_deg, perturb_deg)
    delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
    quat = Rotation.from_matrix(R_wc.T)
    return (delta * quat).as_matrix().T.astype(np.float32)


def random_rotation_around_up(R_wc: np.ndarray, rng: random.Random) -> np.ndarray:
    """Replace yaw with a uniform random value in [-180, 180] around the up axis."""
    return perturb_rotation_around_up(R_wc, 180.0, rng)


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


def randomize_goal_rotation(
    init_pos: np.ndarray,
    init_R: np.ndarray,
    goal_pos: np.ndarray,
    base_R: np.ndarray,
    rng: random.Random,
    max_view_angle: float,
    max_attempts: int = 60,
) -> Optional[np.ndarray]:
    """Pick a random yaw for the goal rotation that satisfies the angle constraints.

    The goal heading is randomized (full [-180, 180] yaw around the up axis,
    starting from ``base_R``). Returns ``None`` if no rotation is found within
    ``max_attempts`` tries.
    """
    for _ in range(max_attempts):
        cand_R = random_rotation_around_up(base_R, rng)
        if check_pair_directions(init_pos, init_R, goal_pos, cand_R, max_view_angle):
            return cand_R.astype(np.float32)
    return None


def to_rotation_matrix(value: Any) -> Optional[np.ndarray]:
    """Convert a JSON-serialized rotation (list of lists) to a 3x3 numpy matrix."""
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        return None
    return arr


# ============================================================
# Trajectory loading helpers (mirrors collect_subtask_action_samples.py)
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


def load_trajectory(traj_path: str) -> Optional[Dict]:
    """Load and validate a navigation trajectory JSON file."""
    try:
        with open(traj_path, 'r') as f:
            data = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"[Warning] Failed to load {traj_path}: {e}")
        return None

    required_fields = ['trajectory', 'rotations', 'goal_location']
    for field in required_fields:
        if field not in data:
            print(f"[Warning] Missing field '{field}' in {traj_path}")
            return None
    if not data['trajectory'] or not data['rotations']:
        return None
    return data


def is_successful_trajectory(traj_data: Dict, threshold: float = 5.0) -> bool:
    """Return True if the rollout reaches the goal within ``threshold`` meters."""
    goal_distance_opt = safe_float(traj_data.get("goal_distance_opt"))
    if goal_distance_opt is not None and goal_distance_opt < threshold:
        return True

    final_goal_distance = safe_float(traj_data.get("goal_distance"))
    if final_goal_distance is None:
        goal_distances = traj_data.get("goal_distances", [])
        if isinstance(goal_distances, list) and goal_distances:
            final_goal_distance = safe_float(goal_distances[-1])

    return final_goal_distance is not None and final_goal_distance < threshold


# ============================================================
# Discovery helpers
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
        case_dirs: List[str] = []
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
    """Find ``trajectory.json`` files under one case directory."""
    patterns = [
        os.path.join(case_dir, "renders_*", "trajectory.json"),
        os.path.join(case_dir, "*", "renders_*", "trajectory.json"),
        os.path.join(case_dir, "**", "renders_*", "trajectory.json"),
    ]
    traj_files: List[str] = []
    for pattern in patterns:
        traj_files.extend(glob.glob(pattern, recursive=True))
    return sorted(set(traj_files))


# ============================================================
# Reconstruction view caching
# ============================================================

class ReconstructionViewCache:
    """Lazily load and cache original reconstruction views per scene."""

    def __init__(self, data_root: str):
        self.data_root = data_root
        self._cache: Dict[str, Optional[Tuple[List[SimpleView], np.ndarray]]] = {}

    def get(self, scene: str) -> Optional[Tuple[List[SimpleView], np.ndarray]]:
        if scene in self._cache:
            return self._cache[scene]

        scene_path = os.path.join(self.data_root, scene)
        if not os.path.isdir(scene_path):
            print(f"  [Warning] Original reconstruction not found for scene '{scene}': {scene_path}")
            self._cache[scene] = None
            return None
        try:
            views = load_views_from_source(scene_path)
        except Exception as exc:
            print(f"  [Warning] Failed to load reconstruction views for '{scene}': {exc}")
            self._cache[scene] = None
            return None
        if not views:
            self._cache[scene] = None
            return None

        positions = np.stack([get_camera_position(v) for v in views], axis=0).astype(np.float32)
        self._cache[scene] = (views, positions)
        return self._cache[scene]


# ============================================================
# Distractor sampling
# ============================================================

def positions_min_distance_ok(
    new_pos: np.ndarray,
    existing: List[np.ndarray],
    min_distance: float,
) -> bool:
    """Return True if ``new_pos`` is at least ``min_distance`` from every existing point."""
    if min_distance <= 0:
        return True
    for pos in existing:
        if float(np.linalg.norm(new_pos - pos)) < min_distance:
            return False
    return True


def pick_traj_distractor(
    traj_positions: np.ndarray,
    traj_rotations: np.ndarray,
    forbidden_indices: Sequence[int],
    anchor_pos: np.ndarray,
    min_distance: float,
    max_distance: float,
    existing_options: List[np.ndarray],
    min_option_distance: float,
    rng: random.Random,
    max_attempts: int = 50,
) -> Optional[Tuple[int, np.ndarray, np.ndarray]]:
    """Pick a point along the rollout trajectory inside [min_distance, max_distance] of the anchor.

    Returns (index, position, rotation) on success.
    """
    n = len(traj_positions)
    if n == 0:
        return None

    forbidden = set(int(i) for i in forbidden_indices)
    diffs = traj_positions - anchor_pos[None, :]
    dists = np.linalg.norm(diffs, axis=-1)
    eligible = np.where((dists >= min_distance) & (dists <= max_distance))[0].tolist()
    eligible = [int(i) for i in eligible if int(i) not in forbidden]
    if not eligible:
        return None

    rng.shuffle(eligible)
    for idx in eligible[:max_attempts]:
        pos = traj_positions[idx]
        rot = traj_rotations[idx]
        if positions_min_distance_ok(pos, existing_options, min_option_distance):
            return int(idx), pos.astype(np.float32), rot.astype(np.float32)
    return None


def pick_recon_distractor(
    recon_positions: np.ndarray,
    recon_views: List[SimpleView],
    anchor_pos: np.ndarray,
    min_distance: float,
    max_distance: float,
    existing_options: List[np.ndarray],
    min_option_distance: float,
    rng: random.Random,
    max_attempts: int = 80,
) -> Optional[Tuple[int, np.ndarray, np.ndarray]]:
    """Pick a point from the original reconstruction trajectory.

    Distance to ``anchor_pos`` is constrained to [min_distance, max_distance];
    the returned position must also be at least ``min_option_distance`` away
    from every option already chosen.
    """
    if recon_positions.size == 0:
        return None

    diffs = recon_positions - anchor_pos[None, :]
    dists = np.linalg.norm(diffs, axis=-1)
    eligible = np.where((dists >= min_distance) & (dists <= max_distance))[0].tolist()
    if not eligible:
        return None

    rng.shuffle(eligible)
    for idx in eligible[:max_attempts]:
        pos = recon_positions[idx]
        if positions_min_distance_ok(pos, existing_options, min_option_distance):
            view = recon_views[idx]
            rot = get_camera_Rwc(view)
            return int(idx), pos.astype(np.float32), rot.astype(np.float32)
    return None


def pick_offset_distractor(
    base_pos: np.ndarray,
    base_R: np.ndarray,
    rng: random.Random,
    offset_min: float,
    offset_max: float,
    existing_options: List[np.ndarray],
    min_option_distance: float,
    max_attempts: int = 40,
    horizontal_only: bool = True,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Generate ``base_pos`` plus a random horizontal offset in [offset_min, offset_max].

    Rotation is randomized around the up axis. The offset position must be
    well-separated from existing options.
    """
    _, up, _ = local_axes_from_Rwc(base_R)
    up_norm = float(np.linalg.norm(up))
    up_unit = up / up_norm if up_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)

    for _ in range(max_attempts):
        magnitude = rng.uniform(offset_min, offset_max)
        direction = np.array([rng.gauss(0.0, 1.0) for _ in range(3)], dtype=np.float32)
        if horizontal_only:
            direction = direction - np.dot(direction, up_unit) * up_unit
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            continue
        direction /= norm
        candidate_pos = (base_pos + direction * magnitude).astype(np.float32)
        if not positions_min_distance_ok(candidate_pos, existing_options, min_option_distance):
            continue
        candidate_R = random_rotation_around_up(base_R, rng)
        return candidate_pos, candidate_R.astype(np.float32)
    return None


# ============================================================
# Sample construction (per (init, goal) pair)
# ============================================================

def _shuffle_and_label_options(
    raw_options: List[Dict[str, Any]],
    rng: random.Random,
) -> Tuple[Dict[str, Dict[str, Any]], str]:
    """Shuffle options into A/B/C/D and return (options dict, correct letter)."""
    order = list(range(len(raw_options)))
    rng.shuffle(order)
    options: Dict[str, Dict[str, Any]] = {}
    correct_letter = ''
    for new_pos, original_idx in enumerate(order):
        letter = OPTION_LETTERS[new_pos]
        opt = raw_options[original_idx]
        options[letter] = {
            'distractor_type': opt['distractor_type'],
            'position': [float(x) for x in opt['position']],
            'rotation': [[float(v) for v in row] for row in opt['rotation']],
            'is_correct': bool(opt['is_correct']),
        }
        if opt['is_correct']:
            correct_letter = letter
    return options, correct_letter


def build_init_localization_sample(
    init_pos: np.ndarray,
    init_R: np.ndarray,
    goal_pos: np.ndarray,
    goal_R: np.ndarray,
    init_traj_idx: int,
    traj_positions: np.ndarray,
    traj_rotations: np.ndarray,
    recon_views: List[SimpleView],
    recon_positions: np.ndarray,
    rng: random.Random,
    *,
    distractor_min_distance: float,
    distractor_max_distance: float,
    min_option_distance: float,
) -> Optional[Dict[str, Any]]:
    """Build options for the ``init_localization`` task type.

    Distractors:
      * 1 from the same rollout trajectory (within distance window of init)
      * 2 from the original reconstruction trajectory (within distance window
        of init)
    """
    raw_options: List[Dict[str, Any]] = [{
        'distractor_type': 'correct_init',
        'position': init_pos,
        'rotation': init_R,
        'is_correct': True,
    }]
    used_positions: List[np.ndarray] = [init_pos.astype(np.float32)]

    same = pick_traj_distractor(
        traj_positions=traj_positions,
        traj_rotations=traj_rotations,
        forbidden_indices=[init_traj_idx],
        anchor_pos=init_pos,
        min_distance=distractor_min_distance,
        max_distance=distractor_max_distance,
        existing_options=used_positions,
        min_option_distance=min_option_distance,
        rng=rng,
    )
    if same is None:
        return None
    _, same_pos, same_rot = same
    raw_options.append({
        'distractor_type': 'same_traj',
        'position': same_pos,
        'rotation': same_rot,
        'is_correct': False,
    })
    used_positions.append(same_pos)

    for _ in range(2):
        recon = pick_recon_distractor(
            recon_positions=recon_positions,
            recon_views=recon_views,
            anchor_pos=init_pos,
            min_distance=distractor_min_distance,
            max_distance=distractor_max_distance,
            existing_options=used_positions,
            min_option_distance=min_option_distance,
            rng=rng,
        )
        if recon is None:
            return None
        _, r_pos, r_rot = recon
        raw_options.append({
            'distractor_type': 'recon_traj',
            'position': r_pos,
            'rotation': r_rot,
            'is_correct': False,
        })
        used_positions.append(r_pos)

    options, correct_letter = _shuffle_and_label_options(raw_options, rng)
    return {
        'options': options,
        'correct_answer': correct_letter,
    }


def build_goal_localization_sample(
    init_pos: np.ndarray,
    init_R: np.ndarray,
    goal_pos: np.ndarray,
    goal_R: np.ndarray,
    init_traj_idx: int,
    traj_positions: np.ndarray,
    traj_rotations: np.ndarray,
    recon_views: List[SimpleView],
    recon_positions: np.ndarray,
    rng: random.Random,
    *,
    distractor_min_distance: float,
    distractor_max_distance: float,
    min_option_distance: float,
    offset_min: float,
    offset_max: float,
) -> Optional[Dict[str, Any]]:
    """Build options for the ``goal_localization`` task type.

    Distractors:
      * 1 from the same rollout trajectory (within distance window of goal)
      * 1 from the original reconstruction trajectory (within distance window
        of goal)
      * 1 = goal_position + random horizontal offset
    """
    raw_options: List[Dict[str, Any]] = [{
        'distractor_type': 'correct_goal',
        'position': goal_pos,
        'rotation': goal_R,
        'is_correct': True,
    }]
    used_positions: List[np.ndarray] = [goal_pos.astype(np.float32), init_pos.astype(np.float32)]

    same = pick_traj_distractor(
        traj_positions=traj_positions,
        traj_rotations=traj_rotations,
        forbidden_indices=[init_traj_idx],
        anchor_pos=goal_pos,
        min_distance=distractor_min_distance,
        max_distance=distractor_max_distance,
        existing_options=used_positions,
        min_option_distance=min_option_distance,
        rng=rng,
    )
    if same is None:
        return None
    _, same_pos, same_rot = same
    raw_options.append({
        'distractor_type': 'same_traj',
        'position': same_pos,
        'rotation': same_rot,
        'is_correct': False,
    })
    used_positions.append(same_pos)

    recon = pick_recon_distractor(
        recon_positions=recon_positions,
        recon_views=recon_views,
        anchor_pos=goal_pos,
        min_distance=distractor_min_distance,
        max_distance=distractor_max_distance,
        existing_options=used_positions,
        min_option_distance=min_option_distance,
        rng=rng,
    )
    if recon is None:
        return None
    _, r_pos, r_rot = recon
    raw_options.append({
        'distractor_type': 'recon_traj',
        'position': r_pos,
        'rotation': r_rot,
        'is_correct': False,
    })
    used_positions.append(r_pos)

    offset = pick_offset_distractor(
        base_pos=goal_pos,
        base_R=goal_R,
        rng=rng,
        offset_min=offset_min,
        offset_max=offset_max,
        existing_options=used_positions,
        min_option_distance=min_option_distance,
    )
    if offset is None:
        return None
    o_pos, o_rot = offset
    raw_options.append({
        'distractor_type': 'goal_offset',
        'position': o_pos,
        'rotation': o_rot,
        'is_correct': False,
    })
    used_positions.append(o_pos)

    options, correct_letter = _shuffle_and_label_options(raw_options, rng)
    return {
        'options': options,
        'correct_answer': correct_letter,
    }


# ============================================================
# Per-trajectory sample extraction
# ============================================================

def extract_init_candidates(traj_data: Dict) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Extract candidate init poses (position+rotation) from a rollout trajectory.

    Returns (positions, rotations, source_indices). Rotations missing or invalid
    are skipped. Includes ``init_location``+``init_rotation`` when both are
    present (as index ``-1``); otherwise only on-trajectory poses are used.
    """
    positions: List[np.ndarray] = []
    rotations: List[np.ndarray] = []
    source_indices: List[int] = []

    init_loc = traj_data.get('init_location')
    init_rot = to_rotation_matrix(traj_data.get('init_rotation'))
    if init_loc is not None and init_rot is not None:
        try:
            arr = np.asarray(init_loc, dtype=np.float32).reshape(3)
            if np.all(np.isfinite(arr)):
                positions.append(arr)
                rotations.append(init_rot.astype(np.float32))
                source_indices.append(-1)
        except (TypeError, ValueError):
            pass

    saved_positions = traj_data.get('trajectory', [])
    saved_rotations = traj_data.get('rotations', [])
    for i, (pos, rot) in enumerate(zip(saved_positions, saved_rotations)):
        try:
            pos_arr = np.asarray(pos, dtype=np.float32).reshape(3)
        except (TypeError, ValueError):
            continue
        rot_mat = to_rotation_matrix(rot)
        if rot_mat is None or not np.all(np.isfinite(pos_arr)):
            continue
        positions.append(pos_arr)
        rotations.append(rot_mat.astype(np.float32))
        source_indices.append(i)

    if not positions:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3, 3), dtype=np.float32),
            [],
        )

    return (
        np.stack(positions, axis=0).astype(np.float32),
        np.stack(rotations, axis=0).astype(np.float32),
        source_indices,
    )


def extract_localization_samples_from_trajectory(
    traj_data: Dict,
    traj_path: str,
    recon_views: List[SimpleView],
    recon_positions: np.ndarray,
    rng: random.Random,
    *,
    source_context: Dict[str, str],
    min_distance: float,
    max_distance: float,
    distractor_min_distance: float,
    distractor_max_distance: float,
    min_option_distance: float,
    max_view_angle: float,
    goal_rotation_attempts: int,
    pair_attempts: int,
    samples_per_traj: int,
    offset_min: float,
    offset_max: float,
    task_types: Sequence[str],
) -> List[Dict[str, Any]]:
    """Generate localization samples from a single rollout trajectory."""
    goal_loc_raw = traj_data.get('goal_location')
    if goal_loc_raw is None:
        return []
    try:
        goal_pos = np.asarray(goal_loc_raw, dtype=np.float32).reshape(3)
    except (TypeError, ValueError):
        return []
    if not np.all(np.isfinite(goal_pos)):
        return []

    init_positions, init_rotations, init_source_indices = extract_init_candidates(traj_data)
    if init_positions.shape[0] == 0:
        return []

    # The base rotation for randomizing the goal: use the latest trajectory
    # rotation as a reasonable up-axis donor, falling back to the init rotation.
    if init_rotations.shape[0] > 0:
        base_goal_R = init_rotations[-1].astype(np.float32)
    else:
        return []

    # Distance filter for valid init candidates.
    diffs = goal_pos[None, :] - init_positions
    dists = np.linalg.norm(diffs, axis=-1)
    eligible = np.where((dists >= min_distance) & (dists <= max_distance))[0].tolist()
    if not eligible:
        return []

    rng.shuffle(eligible)

    samples: List[Dict[str, Any]] = []
    attempts = 0
    target = max(1, samples_per_traj)

    for cand_idx in eligible:
        if len(samples) >= target:
            break
        attempts += 1
        if attempts > pair_attempts * target:
            break

        init_pos = init_positions[cand_idx]
        init_R = init_rotations[cand_idx]
        init_src_idx = init_source_indices[cand_idx]

        goal_R = randomize_goal_rotation(
            init_pos=init_pos,
            init_R=init_R,
            goal_pos=goal_pos,
            base_R=base_goal_R,
            rng=rng,
            max_view_angle=max_view_angle,
            max_attempts=goal_rotation_attempts,
        )
        if goal_R is None:
            continue

        # Build one sample per requested task type for this (init, goal) pair.
        scene = source_context.get('scene', 'unknown_scene')
        model = source_context.get('model', 'unknown_model')
        case_name = source_context.get('case', 'unknown_case')
        trajectory_name = os.path.basename(os.path.dirname(traj_path))

        common = {
            'source_trajectory': traj_path,
            'source_scene': scene,
            'source_model': model,
            'source_case': case_name,
            'goal_uid': traj_data.get('goal_uid', ''),
            'init_uid': traj_data.get('init_uid', ''),
            'model_path': traj_data.get('model_path', ''),
            'gaussian_checkpoint': traj_data.get('gaussian_checkpoint', ''),
            'init_position': [float(x) for x in init_pos],
            'init_rotation': [[float(v) for v in row] for row in init_R],
            'goal_position': [float(x) for x in goal_pos],
            'goal_rotation': [[float(v) for v in row] for row in goal_R],
            'init_source_index': int(init_src_idx),
            'distance_init_goal': float(np.linalg.norm(goal_pos - init_pos)),
            'max_view_angle': float(max_view_angle),
        }

        produced_for_pair: List[Dict[str, Any]] = []
        for task_type in task_types:
            if task_type == TASK_INIT:
                built = build_init_localization_sample(
                    init_pos=init_pos,
                    init_R=init_R,
                    goal_pos=goal_pos,
                    goal_R=goal_R,
                    init_traj_idx=int(init_src_idx),
                    traj_positions=init_positions,
                    traj_rotations=init_rotations,
                    recon_views=recon_views,
                    recon_positions=recon_positions,
                    rng=rng,
                    distractor_min_distance=distractor_min_distance,
                    distractor_max_distance=distractor_max_distance,
                    min_option_distance=min_option_distance,
                )
            elif task_type == TASK_GOAL:
                built = build_goal_localization_sample(
                    init_pos=init_pos,
                    init_R=init_R,
                    goal_pos=goal_pos,
                    goal_R=goal_R,
                    init_traj_idx=int(init_src_idx),
                    traj_positions=init_positions,
                    traj_rotations=init_rotations,
                    recon_views=recon_views,
                    recon_positions=recon_positions,
                    rng=rng,
                    distractor_min_distance=distractor_min_distance,
                    distractor_max_distance=distractor_max_distance,
                    min_option_distance=min_option_distance,
                    offset_min=offset_min,
                    offset_max=offset_max,
                )
            else:
                continue

            if built is None:
                produced_for_pair = []
                break

            sample = dict(common)
            sample.update(built)
            sample['task_type'] = task_type
            sample['sample_id'] = "_".join([
                sanitize_id_part(scene),
                sanitize_id_part(model),
                sanitize_id_part(case_name),
                sanitize_id_part(trajectory_name),
                f"src{int(init_src_idx)}",
                task_type,
            ])
            produced_for_pair.append(sample)

        samples.extend(produced_for_pair)

    return samples


# ============================================================
# Balanced selection
# ============================================================

def position_location_key(position, precision: int = 3) -> Tuple[float, ...]:
    """Quantize a position for de-duplication within a scene."""
    return tuple(round(float(v), precision) for v in position)


def interleave_by_key(
    samples: List[Dict[str, Any]],
    key_fn,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Round-robin interleave samples grouped by ``key_fn`` after shuffling each bucket."""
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
    balance_task: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Round-robin across (scene, model, case) groups.

    De-duplicates samples whose init or goal location collide with an
    already-selected sample's init/goal in the same scene + task type, and
    optionally balances the per-task-type counts.
    """
    stats = {
        'candidate_samples': len(candidates),
        'skipped_duplicate_location': 0,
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
            key_fn=lambda s: (s.get('source_trajectory', ''), s.get('task_type', '')),
            rng=rng,
        )

    target = len(candidates) if total_samples <= 0 else total_samples
    selected: List[Dict[str, Any]] = []
    used_init_keys: Dict[Tuple[str, str], set] = defaultdict(set)
    used_goal_keys: Dict[Tuple[str, str], set] = defaultdict(set)
    task_counts: Dict[str, int] = defaultdict(int)
    group_indices = {key: 0 for key in group_keys}

    while len(selected) < target:
        added_this_round = False
        for key in group_keys:
            if len(selected) >= target:
                break
            group = groups[key]
            idx = group_indices[key]
            chosen = None

            best_idx = None
            best_score: Optional[Tuple[Any, ...]] = None
            invalid = []

            search_idx = idx
            while search_idx < len(group):
                candidate = group[search_idx]
                scene = candidate.get('source_scene', 'unknown_scene')
                task_type = candidate.get('task_type', 'unknown_task')
                init_key = position_location_key(candidate['init_position'])
                goal_key = position_location_key(candidate['goal_position'])
                slot = (scene, task_type)
                if init_key in used_init_keys[slot] or goal_key in used_goal_keys[slot]:
                    invalid.append(search_idx)
                    stats['skipped_duplicate_location'] += 1
                    search_idx += 1
                    continue

                if balance_task:
                    score = (task_counts[task_type], rng.random())
                    if best_score is None or score < best_score:
                        best_score = score
                        best_idx = search_idx
                    search_idx += 1
                else:
                    chosen = candidate
                    used_init_keys[slot].add(init_key)
                    used_goal_keys[slot].add(goal_key)
                    search_idx += 1
                    break

            if balance_task and best_idx is not None:
                chosen = group[best_idx]
                scene = chosen.get('source_scene', 'unknown_scene')
                task_type = chosen.get('task_type', 'unknown_task')
                slot = (scene, task_type)
                used_init_keys[slot].add(position_location_key(chosen['init_position']))
                used_goal_keys[slot].add(position_location_key(chosen['goal_position']))
                # Remove invalids and the chosen one from the group.
                remove = set(invalid)
                remove.add(best_idx)
                for r_idx in sorted(remove, reverse=True):
                    del group[r_idx]
                group_indices[key] = idx
            else:
                # Sequential mode: advance past invalids and (optionally) the chosen one.
                group_indices[key] = search_idx

            if chosen is not None:
                selected.append(chosen)
                task_counts[chosen.get('task_type', 'unknown_task')] += 1
                added_this_round = True

        if not added_this_round:
            break

    return selected, stats


# ============================================================
# Top-level pipeline
# ============================================================

def collect_samples(
    *,
    results_root: str = "outputs",
    results_dir: str = "results",
    data_root: str = "data",
    traj_dirs: Optional[List[str]] = None,
    scenes: Optional[List[str]] = None,
    models: Optional[List[str]] = None,
    cases: Optional[List[str]] = None,
    task_types: Sequence[str] = TASK_TYPES,
    min_distance: float = 5.0,
    max_distance: float = 25.0,
    distractor_min_distance: float = 5.0,
    distractor_max_distance: float = 25.0,
    min_option_distance: float = 3.0,
    max_view_angle: float = 90.0,
    goal_rotation_attempts: int = 60,
    pair_attempts: int = 8,
    samples_per_traj: int = 1,
    offset_min: float = 5.0,
    offset_max: float = 15.0,
    total_samples: int = -1,
    require_rotation: bool = True,
    success_only: bool = False,
    success_threshold_m: float = 5.0,
    balance_task: bool = True,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Collect localization samples across discovered case directories."""
    if min_distance <= 0:
        raise ValueError("--min_distance must be > 0")
    if max_distance < min_distance:
        raise ValueError("--max_distance must be >= --min_distance")
    if distractor_min_distance < 0 or distractor_max_distance < distractor_min_distance:
        raise ValueError("--distractor_min/max_distance must satisfy 0 <= min <= max")
    if offset_min < 0 or offset_max < offset_min:
        raise ValueError("--offset_min/max must satisfy 0 <= offset_min <= offset_max")
    invalid_tasks = [t for t in task_types if t not in TASK_TYPES]
    if invalid_tasks:
        raise ValueError(f"Invalid task type(s): {invalid_tasks}; expected one of {TASK_TYPES}")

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
        return [], {}

    print(f"Found {len(case_dirs)} case directories")

    case_contexts = {
        case_dir: parse_case_context(case_dir, results_root, results_dir)
        for case_dir in case_dirs
    }

    traj_records: List[Tuple[str, Dict[str, str]]] = []
    for case_dir in case_dirs:
        for traj_path in find_trajectory_files(case_dir):
            traj_records.append((traj_path, case_contexts[case_dir]))

    if not traj_records:
        print("[Error] No trajectory files found in selected case directories.")
        return [], {}

    print(f"Found {len(traj_records)} trajectory files")

    view_cache = ReconstructionViewCache(data_root=data_root)
    candidate_samples: List[Dict[str, Any]] = []
    stats: Dict[str, int] = defaultdict(int)
    stats['total_case_dirs'] = len(case_dirs)
    stats['total_trajectories'] = len(traj_records)

    for traj_path, context in traj_records:
        traj_data = load_trajectory(traj_path)
        if traj_data is None:
            stats['skipped_load_error'] += 1
            continue

        if success_only and not is_successful_trajectory(traj_data, threshold=success_threshold_m):
            stats['skipped_unsuccessful'] += 1
            continue

        rotations = traj_data.get('rotations', [])
        if require_rotation and (not rotations or len(rotations) < 1):
            stats['skipped_no_rotation'] += 1
            continue

        scene = context.get('scene', 'unknown_scene')
        recon = view_cache.get(scene)
        if recon is None:
            stats['skipped_no_recon'] += 1
            continue
        recon_views, recon_positions = recon

        traj_samples = extract_localization_samples_from_trajectory(
            traj_data=traj_data,
            traj_path=traj_path,
            recon_views=recon_views,
            recon_positions=recon_positions,
            rng=rng,
            source_context=context,
            min_distance=min_distance,
            max_distance=max_distance,
            distractor_min_distance=distractor_min_distance,
            distractor_max_distance=distractor_max_distance,
            min_option_distance=min_option_distance,
            max_view_angle=max_view_angle,
            goal_rotation_attempts=goal_rotation_attempts,
            pair_attempts=pair_attempts,
            samples_per_traj=samples_per_traj,
            offset_min=offset_min,
            offset_max=offset_max,
            task_types=task_types,
        )

        if not traj_samples:
            stats['skipped_no_valid_pair'] += 1
            continue

        stats['valid_trajectories'] += 1
        candidate_samples.extend(traj_samples)

    selected, sel_stats = balanced_select_samples(
        candidate_samples,
        total_samples=total_samples,
        rng=rng,
        balance_task=balance_task,
    )

    for i, sample in enumerate(selected):
        sample['global_id'] = i

    # ----- Print summary -----
    print(f"\n{'=' * 55}")
    print("Collection Statistics")
    print(f"{'=' * 55}")
    print(f"  Case directories found       : {stats['total_case_dirs']}")
    print(f"  Trajectory files found       : {stats['total_trajectories']}")
    print(f"  Valid trajectories           : {stats.get('valid_trajectories', 0)}")
    print(f"  Skipped (load error)         : {stats.get('skipped_load_error', 0)}")
    print(f"  Skipped (unsuccessful)       : {stats.get('skipped_unsuccessful', 0)}")
    print(f"  Skipped (no rotation)        : {stats.get('skipped_no_rotation', 0)}")
    print(f"  Skipped (no reconstruction)  : {stats.get('skipped_no_recon', 0)}")
    print(f"  Skipped (no valid pair)      : {stats.get('skipped_no_valid_pair', 0)}")
    print(f"  Candidate samples            : {sel_stats['candidate_samples']}")
    print(f"  Skipped duplicate locations  : {sel_stats['skipped_duplicate_location']}")
    if total_samples > 0:
        print(f"  Requested total samples      : {total_samples}")
    print(f"  Total samples collected      : {len(selected)}")

    if selected:
        scene_counts: Dict[str, int] = defaultdict(int)
        task_counts: Dict[str, int] = defaultdict(int)
        ans_counts: Dict[str, int] = defaultdict(int)
        for s in selected:
            scene_counts[s['source_scene']] += 1
            task_counts[s['task_type']] += 1
            ans_counts[s['correct_answer']] += 1

        print(f"\n  Per-scene distribution:")
        for scene, count in sorted(scene_counts.items()):
            print(f"    {scene}: {count}")

        print(f"\n  Task-type distribution:")
        for task in TASK_TYPES:
            print(f"    {task}: {task_counts.get(task, 0)}")

        print(f"\n  Correct-answer distribution:")
        for letter in OPTION_LETTERS:
            print(f"    {letter}: {ans_counts.get(letter, 0)}")

        dists = np.array([s['distance_init_goal'] for s in selected], dtype=np.float32)
        print(f"\n  init->goal distance (m): "
              f"min={dists.min():.2f}  mean={dists.mean():.2f}  "
              f"median={float(np.median(dists)):.2f}  max={dists.max():.2f}")

    merged_stats = dict(stats)
    merged_stats.update(sel_stats)
    return selected, merged_stats


# ============================================================
# Output cleaning
# ============================================================

def make_clean_options(options: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {
        letter: {
            'distractor_type': opt.get('distractor_type'),
            'position': opt.get('position'),
            'rotation': opt.get('rotation'),
        }
        for letter, opt in options.items()
    }


def make_clean_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only fields needed for VLM rendering / evaluation."""
    return {
        'global_id': sample['global_id'],
        'source_scene': sample.get('source_scene', ''),
        'model_path': sample.get('model_path', ''),
        'gaussian_checkpoint': sample.get('gaussian_checkpoint', ''),
        'task_type': sample['task_type'],
        'init_position': sample['init_position'],
        'init_rotation': sample['init_rotation'],
        'goal_position': sample['goal_position'],
        'goal_rotation': sample['goal_rotation'],
        'distance_init_goal': sample['distance_init_goal'],
        'options': make_clean_options(sample['options']),
        'correct_answer': sample['correct_answer'],
    }


# ============================================================
# CLI
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect BEV localization sub-task samples from navigation rollouts",
    )

    # Discovery / output
    parser.add_argument(
        "--results_root", type=str, default="outputs",
        help="Root outputs directory containing <scene>/<results_dir>/<model>/<case>",
    )
    parser.add_argument(
        "--results_dir", type=str, default="results",
        help="Results folder name under each scene directory",
    )
    parser.add_argument(
        "--data_root", type=str, default="data",
        help="Root directory of original reconstruction scenes (for distractor poses)",
    )
    parser.add_argument(
        "--traj_dir", type=str, nargs="*",
        help="One or more explicit case directories. Overrides --scenes/--models/--cases discovery.",
    )
    parser.add_argument(
        "--scenes", type=str, nargs="*",
        help="Scene names or glob patterns under --results_root (and --data_root)",
    )
    parser.add_argument(
        "--models", "--vlm_models", dest="models", type=str, nargs="*",
        help="VLM model folder names or glob patterns under --results_dir",
    )
    parser.add_argument(
        "--cases", "--case_dirs", dest="cases", type=str, nargs="*",
        help="Case folder names or glob patterns",
    )
    parser.add_argument(
        "--output", type=str, default="eval/subtask_localization_samples.json",
        help="Output JSON file path",
    )
    parser.add_argument(
        "--clean_data", action="store_true",
        help="Save only minimal sample fields; omit metadata/source/debug fields",
    )

    # Task selection
    parser.add_argument(
        "--task_types", type=str, nargs="*", default=list(TASK_TYPES),
        choices=list(TASK_TYPES),
        help="Which task types to generate per valid pair",
    )

    # Distance / angle constraints
    parser.add_argument(
        "--min_distance", type=float, default=5.0,
        help="Minimum straight-line distance between init and goal (m)",
    )
    parser.add_argument(
        "--max_distance", type=float, default=25.0,
        help="Maximum straight-line distance between init and goal (m)",
    )
    parser.add_argument(
        "--distractor_min_distance", type=float, default=5.0,
        help="Min distance from anchor (init or goal) for trajectory/recon distractors",
    )
    parser.add_argument(
        "--distractor_max_distance", type=float, default=25.0,
        help="Max distance from anchor (init or goal) for trajectory/recon distractors",
    )
    parser.add_argument(
        "--min_option_distance", type=float, default=3.0,
        help="Minimum mutual distance between any pair of option positions (m)",
    )
    parser.add_argument(
        "--max_view_angle", type=float, default=90.0,
        help="Max angle (deg) between init forward, goal forward, and init->goal direction",
    )
    parser.add_argument(
        "--offset_min", type=float, default=5.0,
        help="Min magnitude of the random horizontal offset for the goal_offset distractor (m)",
    )
    parser.add_argument(
        "--offset_max", type=float, default=15.0,
        help="Max magnitude of the random horizontal offset for the goal_offset distractor (m)",
    )

    # Search budgets
    parser.add_argument(
        "--goal_rotation_attempts", type=int, default=60,
        help="Random goal-rotation attempts before declaring a pair infeasible",
    )
    parser.add_argument(
        "--pair_attempts", type=int, default=8,
        help="Pair search attempts multiplier per requested sample per trajectory",
    )
    parser.add_argument(
        "--samples_per_traj", type=int, default=1,
        help="Target number of (init, goal) pair samples per trajectory",
    )

    # Filtering / balancing
    parser.add_argument(
        "--require_rotation", action="store_true", default=True,
        help="Require trajectory rotations (default: True)",
    )
    parser.add_argument(
        "--success_only", action="store_true",
        help="Only sample trajectories with final goal distance < success threshold",
    )
    parser.add_argument(
        "--success_threshold_m", type=float, default=5.0,
        help="Goal-distance threshold (m) used to mark a rollout as successful",
    )
    parser.add_argument(
        "--no_balance_task", dest="balance_task", action="store_false",
        help="Disable task-type balancing during selection",
    )
    parser.set_defaults(balance_task=True)
    parser.add_argument(
        "--total_samples", type=int, default=-1,
        help="Desired total samples across all selected data (-1 for unlimited)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed",
    )

    args = parser.parse_args()

    samples, stats = collect_samples(
        results_root=args.results_root,
        results_dir=args.results_dir,
        data_root=args.data_root,
        traj_dirs=args.traj_dir,
        scenes=args.scenes,
        models=args.models,
        cases=args.cases,
        task_types=tuple(args.task_types),
        min_distance=args.min_distance,
        max_distance=args.max_distance,
        distractor_min_distance=args.distractor_min_distance,
        distractor_max_distance=args.distractor_max_distance,
        min_option_distance=args.min_option_distance,
        max_view_angle=args.max_view_angle,
        goal_rotation_attempts=args.goal_rotation_attempts,
        pair_attempts=args.pair_attempts,
        samples_per_traj=args.samples_per_traj,
        offset_min=args.offset_min,
        offset_max=args.offset_max,
        total_samples=args.total_samples,
        require_rotation=args.require_rotation,
        success_only=args.success_only,
        success_threshold_m=args.success_threshold_m,
        balance_task=args.balance_task,
        seed=args.seed,
    )

    if not samples:
        print("\n[Error] No samples collected. Check your --results_root / --data_root / thresholds.")
        return

    if args.clean_data:
        output_data = {
            'samples': [make_clean_sample(s) for s in samples],
        }
    else:
        case_dirs = discover_case_dirs(
            results_root=args.results_root,
            results_dir=args.results_dir,
            scenes=args.scenes,
            models=args.models,
            cases=args.cases,
            traj_dirs=args.traj_dir,
        )
        output_data = {
            'metadata': {
                'results_root': args.results_root,
                'results_dir': args.results_dir,
                'data_root': args.data_root,
                'source_dirs': case_dirs,
                'scene_patterns': parse_multi_patterns(args.scenes),
                'model_patterns': parse_multi_patterns(args.models),
                'case_patterns': parse_multi_patterns(args.cases),
                'task_types': list(args.task_types),
                'min_distance': args.min_distance,
                'max_distance': args.max_distance,
                'distractor_min_distance': args.distractor_min_distance,
                'distractor_max_distance': args.distractor_max_distance,
                'min_option_distance': args.min_option_distance,
                'max_view_angle': args.max_view_angle,
                'offset_min': args.offset_min,
                'offset_max': args.offset_max,
                'goal_rotation_attempts': args.goal_rotation_attempts,
                'pair_attempts': args.pair_attempts,
                'samples_per_traj': args.samples_per_traj,
                'requested_total_samples': args.total_samples,
                'total_samples': len(samples),
                'require_rotation': args.require_rotation,
                'success_only': args.success_only,
                'success_threshold_m': args.success_threshold_m,
                'balance_task': args.balance_task,
                'seed': args.seed,
                'option_letters': OPTION_LETTERS,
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
