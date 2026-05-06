"""
Collect spatial reasoning sub-task samples from navigation rollout trajectories.

Given trajectory JSON files from VLM navigation rollouts, this script extracts
consecutive observation subsequences as evaluation samples. Each sample consists
of a random number of consecutive poses in [min_frames, max_frames], yielding
num_frames - 1 ground-truth actions between them.

Images are NOT saved here; they will be rendered on-the-fly during VLM
evaluation.

Usage:
    python scripts/collect_subtask_action_samples.py \
        --results_root outputs \
        --scenes 24_Clark 28_Garland \
        --results_dir results \
        --models qwen3.5_27b \
        --cases cases_random \
        --output eval/subtask_action_samples.json \
        --min_frames 2 \
        --max_frames 5 \
        --seed 42 \
        --clean_data \
        --total_samples 1000

    # Or collect from explicit case directories:
    python scripts/collect_subtask_action_samples.py \
        --traj_dir outputs/24_Clark/results/qwen3.5_27b/cases_random \
        --output eval/subtask_action_samples.json
"""

import argparse
import glob
import json
import os
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# Valid navigation actions (excluding X=stop)
VALID_ACTIONS = {'W', 'S', 'A', 'D', 'Q', 'E'}

# Action descriptions for reference
ACTION_DESCRIPTIONS = {
    'W': 'Move forward 1 meter',
    'S': 'Move backward 1 meter',
    'A': 'Turn left 45 degrees',
    'D': 'Turn right 45 degrees',
    'Q': 'Turn left 15 degrees',
    'E': 'Turn right 15 degrees',
}


def load_trajectory(traj_path: str) -> Optional[Dict]:
    """Load and validate a trajectory JSON file."""
    try:
        with open(traj_path, 'r') as f:
            data = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"[Warning] Failed to load {traj_path}: {e}")
        return None

    # Validate required fields
    required_fields = ['trajectory', 'actions', 'goal_uid', 'init_uid']
    for field in required_fields:
        if field not in data:
            print(f"[Warning] Missing field '{field}' in {traj_path}")
            return None

    # Validate consistency: len(actions) should be len(trajectory) or len(trajectory)+1
    # In the current format, actions include the final X, 
    # and trajectory records positions AFTER each movement action
    n_positions = len(data['trajectory'])
    n_actions = len(data['actions'])

    if n_positions == 0 or n_actions == 0:
        print(f"[Warning] Empty trajectory in {traj_path}")
        return None

    return data


def has_rotation_data(traj_data: Dict) -> bool:
    """Check if trajectory contains rotation data."""
    return 'rotations' in traj_data and len(traj_data['rotations']) > 0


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

    A trajectory is successful when either goal_distance_opt is present and
    below the threshold, or the final recorded goal distance is below threshold.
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


def position_location_key(position: List[float], precision: int = 3) -> Tuple[float, ...]:
    """Quantize a position for same-scene location de-duplication."""
    return tuple(round(float(value), precision) for value in position)


def sample_location_keys(sample: Dict[str, Any]) -> List[Tuple[float, ...]]:
    return [position_location_key(position) for position in sample["positions"]]


def projected_action_balance_score(
    sample: Dict[str, Any],
    action_counts: Dict[str, int],
    rng: random.Random,
) -> Tuple[int, int, int, float]:
    """Lower score means selecting this sample keeps action counts more uniform."""
    projected = {action: action_counts.get(action, 0) for action in VALID_ACTIONS}
    for action in sample["gt_actions"]:
        projected[action] = projected.get(action, 0) + 1

    counts = [projected[action] for action in VALID_ACTIONS]
    sample_current_count = sum(action_counts.get(action, 0) for action in sample["gt_actions"])
    return (
        max(counts) - min(counts),
        max(counts),
        sample_current_count,
        rng.random(),
    )


def extract_samples_from_trajectory(
    traj_data: Dict,
    traj_path: str,
    min_frames: int = 2,
    max_frames: int = 2,
    stride: int = 1,
    max_samples: int = -1,
    require_rotation: bool = True,
    rng: Optional[random.Random] = None,
    source_context: Optional[Dict[str, str]] = None,
) -> List[Dict]:
    """
    Extract sub-task samples from a single trajectory.
    
    Each sample contains a random number of consecutive poses in
    [min_frames, max_frames] and `num_frames - 1` ground-truth actions.
    
    Args:
        traj_data: Parsed trajectory JSON data
        traj_path: Path to the trajectory JSON (for reference)
        min_frames: Minimum number of consecutive frames per sample (>= 2)
        max_frames: Maximum number of consecutive frames per sample
        max_samples: Maximum samples per trajectory (-1 for unlimited)
        require_rotation: If True, skip trajectories without rotation data
        rng: Random generator used for frame-count sampling
        source_context: Parsed scene/model/case context for this trajectory
        
    Returns:
        List of sample dicts
    """
    assert min_frames >= 2, "Need at least 2 frames to form a sample"
    assert max_frames >= min_frames, "max_frames must be >= min_frames"

    rng = rng or random.Random()
    source_context = source_context or {}

    saved_positions = traj_data['trajectory']
    actions = traj_data['actions']
    saved_rotations = traj_data.get('rotations', [])
    init_location = traj_data.get('init_location', None)
    init_rotation = traj_data.get('init_rotation', None)

    # save_everything() stores trajectory/rotations AFTER each executed movement
    # action. The initial location is stored separately, but initial rotation is
    # usually absent, so samples cannot start from init unless init_rotation exists.
    movement_steps = []
    pose_cursor = 0
    for action_idx, action in enumerate(actions):
        action = str(action).upper()
        if action not in VALID_ACTIONS:
            continue
        if pose_cursor >= len(saved_positions):
            break
        movement_steps.append({
            "action": action,
            "action_idx": action_idx,
            "saved_pose_idx": pose_cursor,
        })
        pose_cursor += 1

    saved_positions = saved_positions[:pose_cursor]
    saved_rotations = saved_rotations[:pose_cursor] if saved_rotations else []

    if require_rotation and len(saved_rotations) < len(saved_positions):
        return []

    can_use_init_pose = init_location is not None and init_rotation is not None
    if can_use_init_pose:
        all_positions = [init_location] + saved_positions
        all_rotations = [init_rotation] + saved_rotations if saved_rotations else []
    else:
        all_positions = saved_positions
        all_rotations = saved_rotations

    transitions = []
    if can_use_init_pose:
        for step_idx, step in enumerate(movement_steps):
            transitions.append({
                "action": step["action"],
                "action_idx": step["action_idx"],
                "start_pose_idx": step_idx,
            })
    else:
        # Without init_rotation, the first saved pose has no preceding renderable
        # pose. The transition from saved pose j-1 to j corresponds to movement
        # action j, when those movement actions are consecutive in the raw log.
        for step_idx in range(1, len(movement_steps)):
            prev_step = movement_steps[step_idx - 1]
            step = movement_steps[step_idx]
            if step["action_idx"] != prev_step["action_idx"] + 1:
                continue
            transitions.append({
                "action": step["action"],
                "action_idx": step["action_idx"],
                "start_pose_idx": step_idx - 1,
            })

    if len(transitions) < min_frames - 1:
        # Not enough movement actions for even one sample
        return []

    # Build contiguous transition segments. We need adjacent pose indices and no
    # gaps in the original action log.
    segments = []
    current_segment_start = 0

    for i in range(1, len(transitions)):
        prev_transition = transitions[i - 1]
        transition = transitions[i]
        is_contiguous = (
            transition["start_pose_idx"] == prev_transition["start_pose_idx"] + 1
            and transition["action_idx"] == prev_transition["action_idx"] + 1
        )
        if not is_contiguous:
            if i - current_segment_start >= min_frames - 1:
                segments.append((current_segment_start, i))
            current_segment_start = i

    # Close the last segment
    if len(transitions) - current_segment_start >= min_frames - 1:
        segments.append((current_segment_start, len(transitions)))
    
    samples = []
    
    for seg_start, seg_end in segments:
        seg_length = seg_end - seg_start  # number of valid transitions in segment
        
        # Sliding window over this segment.
        for window_start in range(0, seg_length - (min_frames - 1) + 1, stride):
            max_available_frames = min(max_frames, seg_length - window_start + 1)
            if max_available_frames < min_frames:
                continue
            num_frames = rng.randint(min_frames, max_available_frames)
            
            transition_indices = list(range(seg_start + window_start, seg_start + window_start + num_frames - 1))
            window_transitions = [transitions[ti] for ti in transition_indices]
            first_pose_idx = window_transitions[0]["start_pose_idx"]
            position_indices = list(range(first_pose_idx, first_pose_idx + num_frames))
            
            # Validate position indices are within bounds
            if position_indices[-1] >= len(all_positions):
                continue
            
            # Extract poses
            sample_positions = [all_positions[pi] for pi in position_indices]
            sample_actions = [transition["action"] for transition in window_transitions]
            
            # Extract rotations if available
            sample_rotations = []
            if all_rotations:
                try:
                    sample_rotations = [all_rotations[pi] for pi in position_indices]
                    if any(r is None for r in sample_rotations):
                        if require_rotation:
                            continue  # Skip if any rotation is missing
                        sample_rotations = []
                except IndexError:
                    if require_rotation:
                        continue
                    sample_rotations = []
            elif require_rotation:
                continue  # Skip if rotations required but not available
            
            scene = source_context.get("scene", "unknown_scene")
            model = source_context.get("model", "unknown_model")
            case_name = source_context.get("case", "unknown_case")
            trajectory_name = os.path.basename(os.path.dirname(traj_path))
            sample = {
                'sample_id': "_".join([
                    sanitize_id_part(scene),
                    sanitize_id_part(model),
                    sanitize_id_part(case_name),
                    sanitize_id_part(trajectory_name),
                    sanitize_id_part(traj_data.get('init_uid', 'unknown')),
                    sanitize_id_part(traj_data.get('goal_uid', 'unknown')),
                    str(window_start),
                    f"{num_frames}f",
                ]),
                'source_trajectory': traj_path,
                'source_scene': scene,
                'source_model': model,
                'source_case': case_name,
                'goal_uid': traj_data.get('goal_uid', ''),
                'init_uid': traj_data.get('init_uid', ''),
                'model_path': traj_data.get('model_path', ''),
                'num_frames': num_frames,
                'positions': sample_positions,
                'rotations': sample_rotations,
                'gt_actions': sample_actions,
                'position_indices': position_indices,  # For debugging/tracing
                'gaussian_checkpoint': traj_data.get('gaussian_checkpoint', ''),
            }
            
            samples.append(sample)

    if max_samples > 0 and len(samples) > max_samples:
        rng.shuffle(samples)
        samples = samples[:max_samples]
    
    return samples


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
    are skipped to prevent duplicate spatial points within a scene.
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
                for action in chosen["gt_actions"]:
                    selected_action_counts[action] = selected_action_counts.get(action, 0) + 1
                added_this_round = True

        if not added_this_round:
            break

    return selected, stats


def make_clean_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only the minimal fields needed for rendering/evaluation."""
    return {
        'global_id': sample['global_id'],
        'source_scene': sample.get('source_scene', ''),
        'model_path': sample.get('model_path', ''),
        'gaussian_checkpoint': sample.get('gaussian_checkpoint', ''),
        'num_frames': sample['num_frames'],
        'positions': sample['positions'],
        'rotations': sample['rotations'],
        'gt_actions': sample['gt_actions'],
    }


def collect_samples(
    results_root: str = "outputs",
    results_dir: str = "results",
    traj_dirs: Optional[List[str]] = None,
    scenes: Optional[List[str]] = None,
    models: Optional[List[str]] = None,
    cases: Optional[List[str]] = None,
    min_frames: int = 2,
    max_frames: int = 2,
    stride: int = 1,
    max_samples_per_traj: int = -1,
    total_samples: int = -1,
    require_rotation: bool = False,
    success_only: bool = False,
    balance_action: bool = False,
    seed: int = 42,
) -> List[Dict]:
    """
    Collect sub-task samples from one or more rollout case directories.
    
    Args:
        results_root: Root outputs directory containing <scene>/<results_dir>/<model>/<case>
        results_dir: Results folder name under each scene directory
        traj_dirs: Explicit case directories. If set, scene/model/case discovery is skipped
        scenes: Scene names or glob patterns
        models: VLM model names or glob patterns
        cases: Case folder names or glob patterns
        min_frames: Minimum number of consecutive frames per sample
        max_frames: Maximum number of consecutive frames per sample
        max_samples_per_traj: Max samples per trajectory (-1 for unlimited)
        total_samples: Desired total samples across all data (-1 for unlimited)
        require_rotation: Whether to require rotation data
        success_only: Only sample from successful trajectories
        balance_action: Try to make selected action distribution uniform
        seed: Random seed for reproducibility
        
    Returns:
        List of all collected samples
    """
    if min_frames < 2:
        raise ValueError("--min_frames must be >= 2")
    if max_frames < min_frames:
        raise ValueError("--max_frames must be >= --min_frames")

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
    
    candidate_samples = []
    stats = {
        'total_case_dirs': len(case_dirs),
        'total_trajectories': len(traj_records),
        'valid_trajectories': 0,
        'skipped_no_rotation': 0,
        'skipped_unsuccessful': 0,
        'skipped_too_short': 0,
        'skipped_load_error': 0,
    }
    
    for traj_path, _case_dir, context in traj_records:
        traj_data = load_trajectory(traj_path)
        if traj_data is None:
            stats['skipped_load_error'] += 1
            continue

        if success_only and not is_successful_trajectory(traj_data):
            stats['skipped_unsuccessful'] += 1
            continue
        
        # Check rotation availability
        has_rot = has_rotation_data(traj_data)
        if require_rotation and not has_rot:
            stats['skipped_no_rotation'] += 1
            continue
        
        samples = extract_samples_from_trajectory(
            traj_data=traj_data,
            traj_path=traj_path,
            min_frames=min_frames,
            max_frames=max_frames,
            stride=stride,
            max_samples=max_samples_per_traj,
            require_rotation=require_rotation,
            rng=rng,
            source_context=context,
        )
        
        if not samples:
            stats['skipped_too_short'] += 1
            continue
        
        stats['valid_trajectories'] += 1
        candidate_samples.extend(samples)

    all_samples, selection_stats = balanced_select_samples(
        candidate_samples,
        total_samples=total_samples,
        rng=rng,
        balance_action=balance_action,
    )

    # Assign global unique IDs
    for i, sample in enumerate(all_samples):
        sample['global_id'] = i
    
    print(f"\n=== Collection Statistics ===")
    print(f"Case directories found: {stats['total_case_dirs']}")
    print(f"Total trajectories found: {stats['total_trajectories']}")
    print(f"Valid trajectories: {stats['valid_trajectories']}")
    print(f"Skipped (no rotation): {stats['skipped_no_rotation']}")
    print(f"Skipped (unsuccessful): {stats['skipped_unsuccessful']}")
    print(f"Skipped (too short): {stats['skipped_too_short']}")
    print(f"Skipped (load error): {stats['skipped_load_error']}")
    print(f"Candidate samples: {selection_stats['candidate_samples']}")
    print(f"Skipped duplicate locations: {selection_stats['skipped_duplicate_location']}")
    if total_samples > 0:
        print(f"Requested total samples: {total_samples}")
    print(f"Total samples collected: {len(all_samples)}")

    # Source distribution
    source_counts = {}
    for sample in all_samples:
        key = (sample['source_scene'], sample['source_model'], sample['source_case'])
        source_counts[key] = source_counts.get(key, 0) + 1
    if source_counts:
        print(f"\nSource distribution:")
        for (scene, model, case_name), count in sorted(source_counts.items()):
            print(f"  {scene} / {model} / {case_name}: {count}")
    
    # Action distribution
    action_counts = {}
    for sample in all_samples:
        for action in sample['gt_actions']:
            action_counts[action] = action_counts.get(action, 0) + 1
    print(f"\nAction distribution:")
    for action in sorted(action_counts.keys()):
        desc = ACTION_DESCRIPTIONS.get(action, 'Unknown')
        print(f"  {action} ({desc}): {action_counts[action]}")
    
    # Sequence length distribution
    frame_counts = {}
    for sample in all_samples:
        frame_counts[sample['num_frames']] = frame_counts.get(sample['num_frames'], 0) + 1
    if frame_counts:
        print(f"\nFrame-count distribution:")
        for frame_count in sorted(frame_counts):
            print(f"  {frame_count} frames: {frame_counts[frame_count]}")
    
    return all_samples


def main():
    parser = argparse.ArgumentParser(
        description="Collect spatial reasoning sub-task samples from navigation rollouts"
    )
    parser.add_argument(
        "--results_root", type=str, default="outputs",
        help="Root outputs directory containing <scene>/<results_dir>/<model>/<case>"
    )
    parser.add_argument(
        "--results_dir", type=str, default="results",
        help="Results folder name under each scene directory"
    )
    parser.add_argument(
        "--traj_dir", type=str, nargs="*",
        help="One or more explicit case directories. Overrides --scenes/--models/--cases discovery."
    )
    parser.add_argument(
        "--scenes", type=str, nargs="*",
        help="Scene names or glob patterns under --results_root, e.g. 24_Clark 28_Garland"
    )
    parser.add_argument(
        "--models", "--vlm_models", dest="models", type=str, nargs="*",
        help="VLM model folder names or glob patterns under --results_dir, e.g. qwen3.5_27b"
    )
    parser.add_argument(
        "--cases", "--case_dirs", dest="cases", type=str, nargs="*",
        help="Case folder names or glob patterns, e.g. cases_random"
    )
    parser.add_argument(
        "--output", type=str, default="eval/subtask_samples.json",
        help="Output JSON file path for collected samples"
    )
    parser.add_argument(
        "--min_frames", type=int, default=2,
        help="Minimum number of consecutive frames per sample (>= 2)"
    )
    parser.add_argument(
        "--max_frames", type=int, default=2,
        help="Maximum number of consecutive frames per sample"
    )
    parser.add_argument(
        "--stride", type=int, default=1,
        help="Stride for the sliding window when extracting samples"
    )
    parser.add_argument(
        "--max_samples_per_traj", type=int, default=-1,
        help="Max samples per trajectory (-1 for unlimited)"
    )
    parser.add_argument(
        "--total_samples", type=int, default=-1,
        help="Desired total samples across all selected data (-1 for unlimited)"
    )
    parser.add_argument(
        "--require_rotation", action="store_true",
        help="Only include samples with rotation data"
    )
    parser.add_argument(
        "--success_only", action="store_true",
        help="Only sample trajectories with final goal distance < 5m or goal_distance_opt < 5m"
    )
    parser.add_argument(
        "--balance_action", action="store_true",
        help="Try to make selected GT action distribution as uniform as possible"
    )
    parser.add_argument(
        "--clean_data", action="store_true",
        help="Save only minimal sample fields; omit metadata/source/debug fields"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()

    total_samples = args.total_samples
    
    samples = collect_samples(
        results_root=args.results_root,
        results_dir=args.results_dir,
        traj_dirs=args.traj_dir,
        scenes=args.scenes,
        models=args.models,
        cases=args.cases,
        min_frames=args.min_frames,
        max_frames=args.max_frames,
        stride=args.stride,
        max_samples_per_traj=args.max_samples_per_traj,
        total_samples=total_samples,
        require_rotation=args.require_rotation,
        success_only=args.success_only,
        balance_action=args.balance_action,
        seed=args.seed,
    )
    
    if not samples:
        print("[Error] No samples collected. Check your trajectory directory.")
        return
    
    # Save output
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
                'min_frames': args.min_frames,
                'max_frames': args.max_frames,
                'requested_total_samples': total_samples,
                'total_samples': len(samples),
                'require_rotation': args.require_rotation,
                'success_only': args.success_only,
                'success_threshold_m': 5.0,
                'balance_action': args.balance_action,
                'seed': args.seed,
                'action_space': ACTION_DESCRIPTIONS,
            },
            'samples': samples,
        }
    
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\nSaved {len(samples)} samples to {args.output}")


if __name__ == "__main__":
    main()
