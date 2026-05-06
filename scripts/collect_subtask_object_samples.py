#!/usr/bin/env python3
"""
Collect object spatial-temporal reasoning sub-task samples from navigation rollouts.

Each sample is a short consecutive front-view sequence rendered from a 3DGS scene.
The first frame highlights ONE landmark object detected by a VLM (bbox + label).
The QA presents 4 multiple-choice options, each composed of two parts:

    "After this image sequence, the target object is still visible / no longer visible
     in the camera view, and {motion description | 3D position description}."

For one sample the second half is EITHER all-motion OR all-position (never mixed):

  * visibility + motion  -- chosen only when horizontal motion is clear in image space.
    Motion labels: left_to_right, right_to_left, left_to_right_to_left, right_to_left_to_right.
    The 4 options use 4 distinct motion labels.
  * visibility + position -- always available (must be inferred even when invisible).
    Position labels: 8 compass sectors around the camera at the final frame.
    Distractor sectors exclude immediate neighbours of the GT to avoid overlap.

In every QA the visibility prefixes are split 2 visible / 2 invisible across the 4 options;
exactly one option matches the ground truth.

Pipeline (per trajectory window):
1. Render the FIRST frame (front RGB + depth) at the start pose.
2. Use a VLM to detect prominent landmark objects with bboxes and tags.
3. Convert (bbox + depth) into a robust 3D world position for one selected object.
4. Compute the object's relative geometry across all frames in the window.
5. Optionally re-render the LAST frame depth to verify visibility (occlusion check).
6. Emit a QA-ready JSON sample (no image files are saved here).

Two CLI modes:

    Batch mode (recommended):
        python scripts/collect_subtask_object_samples.py \
            --results_root outputs --data_root data \
            --scenes 24_Clark 28_Garland \
            --models qwen3.5_27b \
            --cases cases_random \
            --output eval/subtask_object_samples.json \
            --base_url http://localhost:8010/v1 \
            --model_name Qwen/Qwen/Qwen3.5-27B \
            --frames_per_sample 5 \
            --window_stride 3 \
            --down_sampling 1 \
            --seed 42 \
            --clean_data \
            --total_samples 1000 \
            --success_only

    Single-scene mode (explicit -s/-m):
        python scripts/collect_subtask_object_samples.py \
            -s data/24_Clark -m outputs/24_Clark \
            --traj_dir outputs/24_Clark/results/qwen3.5_27b/cases_random \
            --output eval/subtask_object_samples.json \
            --iteration 40000 \
            --base_url http://localhost:8010/v1 \
            --model_name Qwen/Qwen/Qwen3.5-27B
"""

import os
import sys
import io
import gc
import re
import json
import time
import glob
import random
import base64
import argparse
from argparse import Namespace
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from arguments import GroupParams, ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import Scene
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import fov2focal
from navigation.utils import make_cubemap_from_base_orientation, RT_from_center, local_axes_from_Rwc

from openai import OpenAI


# ============================================================
# Constants
# ============================================================

VALID_ACTIONS = {'W', 'S', 'A', 'D', 'Q', 'E'}

ACTION_DESCRIPTIONS = {
    "W": "Move forward 1 meter",
    "S": "Move backward 1 meter",
    "A": "Turn left 45 degrees",
    "D": "Turn right 45 degrees",
    "Q": "Turn left 15 degrees",
    "E": "Turn right 15 degrees",
}

BLACKLIST_TAGS = {
    "sky", "cloud", "sun", "moon",
    "grass", "lawn", "ground", "road", "path",
    "floor", "wall", "ceiling",
    "sidewalk", "pavement", "background", "scene",
    "image", "photo", "picture", "view",
}

# Visibility prefix bank (first half of every option).
VISIBILITY_PREFIX = {
    "visible":   "The target object is visible in the last frame",
    "invisible": "The target object is no longer visible in the last frame",
}

# Horizontal in-image motion across the full sequence (second half for motion-type QA).
MOTION_OPTIONS = {
    "left_to_right":         "and over the sequence it moves from left to right in the image",
    "right_to_left":         "and over the sequence it moves from right to left in the image",
    "left_to_right_to_left": "and over the sequence it first moves from left to right, then back from right to left",
    "right_to_left_to_right":"and over the sequence it first moves from right to left, then back from left to right",
}

# 3D position relative to the camera at the FINAL frame (second half for position-type QA).
POSITION_OPTIONS = {
    "front":       "and it is directly in front of the camera",
    "front_left":  "and it is in the front-left of the camera",
    "left":        "and it is on the left side of the camera",
    "back_left":   "and it is in the back-left of the camera",
    "back":        "and it is directly behind the camera",
    "back_right":  "and it is in the back-right of the camera",
    "right":       "and it is on the right side of the camera",
    "front_right": "and it is in the front-right of the camera",
}

# Adjacent-direction conflicts: a distractor labelled with one of these is forbidden
# when the GT is the dict key (e.g. GT="front" forbids "front_left"/"front_right").
POSITION_CONFLICTS = {
    "front":       {"front_left", "front_right"},
    "front_left":  {"front", "left"},
    "left":        {"front_left", "back_left"},
    "back_left":   {"left", "back"},
    "back":        {"back_left", "back_right"},
    "back_right":  {"back", "right"},
    "right":       {"back_right", "front_right"},
    "front_right": {"right", "front"},
}


# ============================================================
# Generic helpers
# ============================================================

def encode_image_to_base64(image: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def is_successful_trajectory(traj_data: Dict, threshold: float = 5.0) -> bool:
    goal_distance_opt = safe_float(traj_data.get("goal_distance_opt"))
    if goal_distance_opt is not None and goal_distance_opt < threshold:
        return True

    final_goal_distance = safe_float(traj_data.get("goal_distance"))
    if final_goal_distance is None:
        gd = traj_data.get("goal_distances", [])
        if isinstance(gd, list) and gd:
            final_goal_distance = safe_float(gd[-1])
    return final_goal_distance is not None and final_goal_distance < threshold


def parse_multi_patterns(values: Optional[List[str]]) -> List[str]:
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
            return {"scene": rel_parts[0], "model": rel_parts[2], "case": rel_parts[3]}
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
    patterns = [
        os.path.join(case_dir, "renders_*", "trajectory.json"),
        os.path.join(case_dir, "*", "renders_*", "trajectory.json"),
        os.path.join(case_dir, "**", "renders_*", "trajectory.json"),
    ]
    traj_files: List[str] = []
    for p in patterns:
        traj_files.extend(glob.glob(p, recursive=True))
    return sorted(set(traj_files))


def position_location_key(position, precision: int = 3) -> Tuple[float, ...]:
    return tuple(round(float(v), precision) for v in position)


# ============================================================
# Trajectory loading + pose recovery
# ============================================================

def load_trajectory(traj_path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(traj_path, "r") as f:
            data = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return None
    for field in ("trajectory", "actions", "init_uid", "goal_uid", "init_location"):
        if field not in data:
            return None
    if not isinstance(data["trajectory"], list) or not isinstance(data["actions"], list):
        return None
    if len(data["trajectory"]) == 0:
        return None
    return data


def is_valid_rotation_matrix(mat: Any) -> bool:
    try:
        arr = np.array(mat, dtype=np.float32)
    except Exception:
        return False
    return arr.shape == (3, 3)


def resolve_keypoint_path(
    case_dir: str,
    keypoint_path: Optional[str],
    results_root: str,
    keypoint_dir_name: str,
    context: Optional[Dict[str, str]] = None,
) -> Optional[str]:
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


def recover_init_rotation(traj_data: Dict[str, Any], keypoint_path: Optional[str]) -> np.ndarray:
    if "init_rotation" in traj_data and traj_data["init_rotation"] is not None:
        if is_valid_rotation_matrix(traj_data["init_rotation"]):
            return np.array(traj_data["init_rotation"], dtype=np.float32)

    if keypoint_path:
        init_uid = traj_data.get("init_uid", "")
        pose_path = os.path.join(keypoint_path, init_uid, "pose.json")
        if os.path.exists(pose_path):
            try:
                with open(pose_path, "r") as f:
                    pose = json.load(f)
                Rcw = np.array(pose["rotation"], dtype=np.float32)
                if Rcw.shape == (3, 3):
                    return Rcw.T
            except Exception:
                pass

    stored = traj_data.get("rotations", [])
    actions = [str(a).strip().upper() for a in traj_data.get("actions", [])]
    if isinstance(stored, list) and len(stored) > 0 and is_valid_rotation_matrix(stored[0]):
        if len(actions) == 0 or actions[0] in {"W", "S", "Z", "C", "F", "B", "X"}:
            return np.array(stored[0], dtype=np.float32)

    return np.eye(3, dtype=np.float32)


def apply_rotation_action(Rwc: np.ndarray, action: str, turn_angle_degrees: float = 15.0) -> np.ndarray:
    action = action.upper()
    if action not in VALID_ACTIONS:
        return Rwc
    angle_map = {
        "A": -45.0, "D": 45.0,
        "Q": -turn_angle_degrees, "E": turn_angle_degrees,
        "J": -90.0, "K": 90.0,
    }
    if action not in angle_map:
        return Rwc

    _, up, _ = local_axes_from_Rwc(Rwc)
    quat = Rotation.from_matrix(Rwc.T)
    delta = Rotation.from_rotvec(np.deg2rad(angle_map[action]) * up)
    return (delta * quat).as_matrix().T.astype(np.float32)


def build_full_pose_sequence(
    traj_data: Dict[str, Any], keypoint_path: Optional[str],
) -> Optional[Tuple[List[np.ndarray], List[np.ndarray], List[str]]]:
    """all_positions[0] == init_location ; all_positions[i+1] == position after actions[i]."""
    init_loc = traj_data.get("init_location", None)
    if init_loc is None:
        return None

    positions = [np.array(init_loc, dtype=np.float32)]
    positions.extend(np.array(p, dtype=np.float32) for p in traj_data.get("trajectory", []))

    actions = [str(a).strip().upper() for a in traj_data.get("actions", [])]
    stored_rots = traj_data.get("rotations", [])
    init_rwc = recover_init_rotation(traj_data, keypoint_path)

    if (
        isinstance(stored_rots, list)
        and len(stored_rots) == len(traj_data.get("trajectory", []))
        and all(is_valid_rotation_matrix(r) for r in stored_rots)
    ):
        all_rotations = [init_rwc] + [np.array(r, dtype=np.float32) for r in stored_rots]
    else:
        all_rotations = [init_rwc]
        current_rwc = init_rwc.copy()
        target_len = len(positions) - 1
        for action in actions:
            if action == "X":
                break
            current_rwc = apply_rotation_action(current_rwc, action)
            all_rotations.append(current_rwc.copy())
            if len(all_rotations) - 1 >= target_len:
                break
        while len(all_rotations) < len(positions):
            all_rotations.append(current_rwc.copy())

    if len(all_rotations) > len(positions):
        all_rotations = all_rotations[: len(positions)]

    return positions, all_rotations, actions


# ============================================================
# VLM detection (improved prompt + post-processing)
# ============================================================

def extract_first_json_value(text: str) -> Optional[Any]:
    if not text:
        return None
    text = text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, (dict, list)):
            return parsed
    except json.JSONDecodeError:
        pass

    start_obj = text.find("{")
    start_arr = text.find("[")
    starts = [s for s in (start_obj, start_arr) if s >= 0]
    if not starts:
        return None
    start = min(starts)

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, (dict, list)):
                        return parsed
                except json.JSONDecodeError:
                    return None
    return None


def is_blacklisted_tag(tag: str) -> bool:
    if tag in BLACKLIST_TAGS:
        return True
    tokens = [t for t in re.split(r"[^a-z0-9]+", tag) if t]
    return any(tok in BLACKLIST_TAGS for tok in tokens)


def clip_bbox_xyxy(bbox: List[float], width: int, height: int) -> Optional[List[int]]:
    if len(bbox) != 4:
        return None
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width - 1, x2))
    y2 = max(0, min(height - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def normalize_bbox_coords(
    bbox: List[float],
    width: int,
    height: int,
    coord_mode: str = "auto",
) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    max_abs = max(abs(x1), abs(y1), abs(x2), abs(y2))
    max_x = max(x1, x2)
    max_y = max(y1, y2)

    if coord_mode == "relative_1000":
        x1, y1, x2, y2 = x1 * (width / 1000.0), y1 * (height / 1000.0), x2 * (width / 1000.0), y2 * (height / 1000.0)
    elif max_abs <= 1.5:
        x1, y1, x2, y2 = x1 * width, y1 * height, x2 * width, y2 * height
    elif max_abs <= 120.0 and (max_x > width * 1.05 or max_y > height * 1.05):
        x1, y1, x2, y2 = x1 * (width / 100.0), y1 * (height / 100.0), x2 * (width / 100.0), y2 * (height / 100.0)
    elif 200.0 <= max_abs <= 1200.0 and (max_x > width * 1.05 or max_y > height * 1.05):
        x1, y1, x2, y2 = x1 * (width / 1000.0), y1 * (height / 1000.0), x2 * (width / 1000.0), y2 * (height / 1000.0)

    left, right = sorted([x1, x2])
    top, bottom = sorted([y1, y2])
    return [left, top, right, bottom]


def bbox_iou(a: List[int], b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def parse_detection_objects(
    response_text: str,
    width: int,
    height: int,
    max_objects: int,
    min_area_ratio: float,
    max_area_ratio: float,
    max_aspect_ratio: float,
    nms_iou_threshold: float,
) -> List[Dict[str, Any]]:
    data = extract_first_json_value(response_text)
    if data is None:
        return []

    raw_objects = None
    if isinstance(data, list):
        raw_objects = data
    elif isinstance(data, dict):
        for key in ("objects", "detections", "instances", "results"):
            if key in data and isinstance(data[key], list):
                raw_objects = data[key]
                break
        if raw_objects is None and any(k in data for k in ("bbox_2d", "bbox", "box", "bounding_box")):
            raw_objects = [data]

    if not isinstance(raw_objects, list):
        return []

    parsed: List[Dict[str, Any]] = []
    min_area = max(4, int(width * height * float(min_area_ratio)))
    max_area_ratio = float(max(0.0, min(1.0, max_area_ratio)))
    max_area = max(min_area, int(width * height * max_area_ratio))
    aspect_cap = float(max(1.5, max_aspect_ratio))

    for item in raw_objects:
        if not isinstance(item, dict):
            continue
        tag = item.get("label") or item.get("tag") or item.get("name") or item.get("object")
        if not isinstance(tag, str):
            continue
        tag = re.sub(r"\s+", " ", tag.strip().lower())
        if not tag:
            continue

        coord_mode = "auto"
        bbox = item.get("bbox_2d")
        if bbox is not None:
            coord_mode = "relative_1000"
        if bbox is None:
            bbox = item.get("bbox") or item.get("box") or item.get("bounding_box")
        if isinstance(bbox, dict):
            if all(k in bbox for k in ("x1", "y1", "x2", "y2")):
                bbox = [bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]]
            elif all(k in bbox for k in ("x", "y", "w", "h")):
                bbox = [bbox["x"], bbox["y"], bbox["x"] + bbox["w"], bbox["y"] + bbox["h"]]

        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        try:
            bbox = [float(v) for v in bbox]
        except (TypeError, ValueError):
            continue

        bbox = normalize_bbox_coords(bbox, width=width, height=height, coord_mode=coord_mode)
        bbox_int = clip_bbox_xyxy(bbox, width, height)
        if bbox_int is None:
            continue

        x1, y1, x2, y2 = bbox_int
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        area = bw * bh
        if area < min_area or area > max_area:
            continue
        aspect = max(bw / bh, bh / bw)
        if aspect > aspect_cap:
            continue

        score = item.get("score", item.get("confidence", 1.0))
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = 1.0

        parsed.append({"tag": tag, "bbox": bbox_int, "score": score, "area": area})

    parsed = [obj for obj in parsed if not is_blacklisted_tag(obj["tag"])]
    parsed.sort(key=lambda x: (x["score"], x["area"]), reverse=True)

    # Greedy NMS on overlapping boxes (regardless of label).
    kept: List[Dict[str, Any]] = []
    for obj in parsed:
        overlap = False
        for k in kept:
            if bbox_iou(obj["bbox"], k["bbox"]) > nms_iou_threshold:
                overlap = True
                break
        if not overlap:
            kept.append(obj)
        if len(kept) >= max_objects:
            break

    return kept


class VLMObjectDetector:
    def __init__(
        self,
        client: OpenAI,
        model_name: str,
        max_retries: int = 3,
        sleep_on_retry: float = 1.0,
        temperature: Optional[float] = 0.0,
    ) -> None:
        self.client = client
        self.model_name = model_name
        self.max_retries = max_retries
        self.sleep_on_retry = sleep_on_retry
        self.temperature = temperature

    def detect(
        self,
        image: Image.Image,
        max_objects: int = 8,
        min_area_ratio: float = 0.005,
        max_area_ratio: float = 0.55,
        max_aspect_ratio: float = 5.0,
        nms_iou_threshold: float = 0.55,
    ) -> Tuple[List[Dict[str, Any]], str]:
        width, height = image.size
        b64 = encode_image_to_base64(image)

        system_text = (
            "You are a precise visual-grounding detector for outdoor navigation landmarks. "
            "Return JSON only - no markdown, no commentary. "
            "Detect prominent concrete objects useful for re-identification and localization."
            "Do NOT detect surfaces or large background regions: sky, clouds, grass, road, "
            "sidewalk, ground, walls, ceilings, floors, water.\n"
            "Output format (exactly):\n"
            "[{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"object_name\"}]\n"
            "Rules:\n"
            "- bbox_2d uses INTEGER relative coordinates in [0, 1000].\n"
            "- (0, 0) is top-left and (1000, 1000) is bottom-right.\n"
            "- x1 < x2 and y1 < y2.\n"
            "- Boxes should be tight around a SINGLE object, not collections.\n"
            "- Avoid extremely large boxes covering most of the image.\n"
            "- Avoid duplicate boxes for the same object."
        )
        user_text = (
            f"Image size is width={width}, height={height}. "
            f"Detect up to {max_objects} distinct, prominent landmark objects with concise labels. "
            "Use only the JSON array format described above."
        )

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_text}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64}",
                            "detail": "high",
                            "name": "first_frame_front",
                        },
                    },
                ],
            },
        ]

        last_text = ""
        for attempt in range(self.max_retries):
            try:
                kwargs: Dict[str, Any] = {"model": self.model_name, "messages": messages}
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                if self.temperature is not None:
                    kwargs["temperature"] = self.temperature
                response = self.client.chat.completions.create(**kwargs)
                last_text = response.choices[0].message.content or ""
                objs = parse_detection_objects(
                    response_text=last_text,
                    width=width,
                    height=height,
                    max_objects=max_objects,
                    min_area_ratio=min_area_ratio,
                    max_area_ratio=max_area_ratio,
                    max_aspect_ratio=max_aspect_ratio,
                    nms_iou_threshold=nms_iou_threshold,
                )
                if objs:
                    return objs, last_text
            except Exception:
                pass
            if attempt < self.max_retries - 1:
                time.sleep(self.sleep_on_retry)
        return [], last_text


# ============================================================
# 3DGS rendering
# ============================================================

class SceneRenderer:
    """Render front-view RGB and (optionally) depth at arbitrary world poses."""

    def __init__(
        self,
        gaussians: GaussianModel,
        pipeline: Any,
        background: torch.Tensor,
        depth_scale: float,
        base_camera: Camera,
        ape_code: int = -1000,
        face_size: int = 512,
    ) -> None:
        self.gaussians = gaussians
        self.pipeline = pipeline
        self.background = background
        self.depth_scale = depth_scale
        self.base_camera = base_camera
        self.ape_code = ape_code
        self.face_size = face_size

    def make_camera_from_pose(self, position: List[float], rotation: List[List[float]]) -> Camera:
        Rwc = np.array(rotation, dtype=np.float32)
        C = np.array(position, dtype=np.float32)
        R_np, T_np = RT_from_center(Rwc, C)

        cam = Camera(
            colmap_id=-1,
            R=R_np.transpose(),
            T=T_np,
            FoVx=self.base_camera.FoVx,
            FoVy=self.base_camera.FoVy,
            image=torch.zeros_like(self.base_camera.original_image),
            gt_alpha_mask=None,
            gt_non_transient_mask=None,
            gt_sky_mask=None,
            image_name="collect_object_samples",
            resolution_scale=1.0,
            uid=999,
            trans=getattr(self.base_camera, "trans", np.array([0.0, 0.0, 0.0])),
            scale=float(getattr(self.base_camera, "scale", 1.0)),
        )
        cam.camera_center = torch.tensor(C, dtype=torch.float32).cuda()
        return cam

    def _render_face(self, position: List[float], rotation: List[List[float]]) -> Tuple[Camera, Dict[str, Any]]:
        cam = self.make_camera_from_pose(position, rotation)
        faces = make_cubemap_from_base_orientation(cam, face_size=self.face_size, use_base_as="F")
        face_cam = faces["F"]
        xyzs, vertices, normals, colors, geovalues, visible_mask = self.gaussians.generate_neural_gaussians(
            face_cam, ape_code=self.ape_code, scaling_modifier=1.0
        )
        render_pkg = render(
            face_cam,
            (xyzs, vertices, normals, colors, geovalues, visible_mask),
            self.pipeline,
            self.background,
        )
        return face_cam, render_pkg

    def render_front_rgbd(
        self, position: List[float], rotation: List[List[float]],
    ) -> Tuple[Image.Image, np.ndarray, Camera]:
        face_cam, render_pkg = self._render_face(position, rotation)
        alpha_mask = (render_pkg["rend_alpha"] > 0.1).float()
        depth = render_pkg["surf_depth"] * alpha_mask * self.depth_scale
        image = torch.clamp(render_pkg["render"], 0.0, 1.0)
        rgb_np = (image.permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
        depth_np = depth.squeeze().detach().cpu().numpy().astype(np.float32)
        return Image.fromarray(rgb_np), depth_np, face_cam

    def render_front_depth(
        self, position: List[float], rotation: List[List[float]],
    ) -> Tuple[np.ndarray, Camera]:
        face_cam, render_pkg = self._render_face(position, rotation)
        alpha_mask = (render_pkg["rend_alpha"] > 0.1).float()
        depth = render_pkg["surf_depth"] * alpha_mask * self.depth_scale
        depth_np = depth.squeeze().detach().cpu().numpy().astype(np.float32)
        return depth_np, face_cam


# ============================================================
# 3D position estimation (improved with depth clustering & sanity checks)
# ============================================================

def estimate_object_point_from_depth(
    depth_map: np.ndarray,
    bbox: List[int],
    camera: Camera,
    image_size: Tuple[int, int],
    min_depth: float,
    max_depth: float,
    min_valid_pixels: int,
    cluster_band_pct: float = 25.0,
    max_cluster_spread_m: float = 8.0,
) -> Optional[Dict[str, Any]]:
    """
    Robust 3D point estimation from a depth map inside an axis-aligned bbox.

    Strategy:
      1. Collect valid foreground pixels inside the bbox.
      2. Build a histogram of valid depths and pick the densest depth cluster
         (helps reject background bleed-through that a percentile would average in).
      3. Keep pixels within `cluster_band_pct` % of the cluster center (capped by
         `max_cluster_spread_m`) and fall back to the densest sub-window crop if
         needed for sparse boxes.
      4. Compute the cluster's centroid in image space and average 3D point.
      5. Reproject the world point back to the original image and report the
         residual to the bbox center for downstream filtering.
    """
    width, height = image_size
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width - 1, int(x1)))
    x2 = max(0, min(width, int(x2)))
    y1 = max(0, min(height - 1, int(y1)))
    y2 = max(0, min(height, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None

    def collect_valid(xs: int, xe: int, ys: int, ye: int):
        crop = depth_map[ys:ye, xs:xe]
        if crop.size == 0:
            return np.array([]), np.array([]), np.array([]), 0
        yy, xx = np.mgrid[ys:ye, xs:xe]
        mask = np.isfinite(crop) & (crop > min_depth) & (crop < max_depth)
        if not np.any(mask):
            return np.array([]), np.array([]), np.array([]), int(crop.size)
        return (
            xx[mask].astype(np.float32),
            yy[mask].astype(np.float32),
            crop[mask].astype(np.float32),
            int(crop.size),
        )

    valid_x, valid_y, valid_d, total_pixels = collect_valid(x1, x2, y1, y2)
    if valid_d.size < min_valid_pixels:
        # Fallback to the central 50%x50% to avoid background pollution.
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        cx1 = x1 + bw // 4
        cx2 = x2 - bw // 4
        cy1 = y1 + bh // 4
        cy2 = y2 - bh // 4
        if cx2 > cx1 and cy2 > cy1:
            valid_x, valid_y, valid_d, _ = collect_valid(cx1, cx2, cy1, cy2)

    if valid_d.size < min_valid_pixels:
        return None

    # Find densest depth cluster via 32-bin histogram inside the valid range.
    d_lo = float(np.min(valid_d))
    d_hi = float(np.max(valid_d))
    spread = max(0.5, d_hi - d_lo)
    nbins = int(min(48, max(8, valid_d.size // 8)))
    hist, edges = np.histogram(valid_d, bins=nbins, range=(d_lo, d_hi + 1e-3))
    if hist.sum() == 0:
        cluster_center = float(np.median(valid_d))
        band = max(1.0, spread * (cluster_band_pct / 100.0))
    else:
        peak_bin = int(np.argmax(hist))
        cluster_center = 0.5 * (edges[peak_bin] + edges[peak_bin + 1])
        band = min(max_cluster_spread_m, max(0.8, spread * (cluster_band_pct / 100.0)))

    # Keep pixels within the cluster band; widen band if too sparse.
    mask = np.abs(valid_d - cluster_center) <= band
    support_min = max(8, min_valid_pixels // 2)
    while int(mask.sum()) < support_min and band < max_cluster_spread_m * 2.0:
        band *= 1.5
        mask = np.abs(valid_d - cluster_center) <= band

    if int(mask.sum()) < support_min:
        # Last resort: nearest-N pixels around cluster_center.
        order = np.argsort(np.abs(valid_d - cluster_center))[:max(support_min, valid_d.size // 4)]
        sx = valid_x[order]; sy = valid_y[order]; sd = valid_d[order]
    else:
        sx = valid_x[mask]; sy = valid_y[mask]; sd = valid_d[mask]

    depth_value = float(np.median(sd))

    fx = float(fov2focal(camera.FoVx, width))
    fy = float(fov2focal(camera.FoVy, height))
    cx = width / 2.0
    cy = height / 2.0

    x_cam = (sx - cx) / fx * sd
    y_cam = -(sy - cy) / fy * sd
    z_cam = sd
    point_cam = np.array([x_cam.mean(), y_cam.mean(), z_cam.mean()], dtype=np.float32)

    Rwc = np.array(camera.R, dtype=np.float32).T
    C = camera.camera_center.detach().cpu().numpy().astype(np.float32)
    Rc2w = Rwc.T
    point_world = C + Rc2w @ point_cam

    # Sanity check: reproject back to first frame, residual to bbox center.
    bbox_cx = 0.5 * (x1 + x2)
    bbox_cy = 0.5 * (y1 + y2)
    proj_uv: Optional[List[float]] = None
    proj_residual_px: Optional[float] = None
    if point_cam[2] > 1e-3:
        proj_u = float(fx * point_cam[0] / point_cam[2] + cx)
        proj_v = float(-fy * point_cam[1] / point_cam[2] + cy)
        proj_uv = [proj_u, proj_v]
        proj_residual_px = float(
            np.hypot(proj_u - bbox_cx, proj_v - bbox_cy)
        )

    return {
        "point_world": point_world.astype(np.float32),
        "point_cam": point_cam.astype(np.float32),
        "depth_m": depth_value,
        "depth_cluster_center": float(cluster_center),
        "depth_cluster_band_m": float(band),
        "valid_pixels": int(valid_d.size),
        "support_pixels": int(sd.size),
        "total_pixels": int(total_pixels),
        "centroid_uv": [float(sx.mean()), float(sy.mean())],
        "reprojected_uv": proj_uv,
        "reprojection_residual_px": proj_residual_px,
    }


# ============================================================
# Per-frame relative geometry & motion / position classification
# ============================================================

def classify_bearing_sector(bearing_deg: float) -> str:
    """Classify bearing angle into one of 8 compass sectors around the camera.

    Convention: bearing_deg = atan2(x_cam, z_cam), so 0 deg points forward,
    +90 is right, +/-180 is behind, -90 is left. arctan2 wraps naturally so
    objects behind the camera (z_cam < 0) fall into the back-* sectors.
    """
    angle = float((bearing_deg + 180.0) % 360.0 - 180.0)
    if -22.5 <= angle < 22.5:
        return "front"
    if 22.5 <= angle < 67.5:
        return "front_right"
    if 67.5 <= angle < 112.5:
        return "right"
    if 112.5 <= angle < 157.5:
        return "back_right"
    if angle >= 157.5 or angle < -157.5:
        return "back"
    if -157.5 <= angle < -112.5:
        return "back_left"
    if -112.5 <= angle < -67.5:
        return "left"
    return "front_left"


def compute_relative_info(
    object_world: np.ndarray,
    end_position: np.ndarray,
    end_rotation: np.ndarray,
    image_size: Tuple[int, int],
    fovx: float,
    fovy: float,
) -> Dict[str, Any]:
    vec_world = object_world - end_position
    vec_cam = end_rotation @ vec_world
    x, y, z = [float(v) for v in vec_cam]

    dist = float(np.linalg.norm(vec_world))
    bearing_deg = float(np.degrees(np.arctan2(x, z)))
    elevation_deg = float(np.degrees(np.arctan2(y, np.sqrt(x * x + z * z) + 1e-8)))

    width, height = image_size
    fx = float(fov2focal(fovx, width))
    fy = float(fov2focal(fovy, height))
    cx = width / 2.0
    cy = height / 2.0

    proj_u, proj_v = None, None
    in_frame = False
    if z > 1e-6:
        proj_u = float(fx * x / z + cx)
        proj_v = float(-fy * y / z + cy)
        in_frame = (0.0 <= proj_u < float(width)) and (0.0 <= proj_v < float(height))

    visible_in_frustum = bool(z > 1e-6 and in_frame)
    bearing_sector = classify_bearing_sector(bearing_deg)

    return {
        "vector_world": vec_world.astype(float).tolist(),
        "vector_camera": vec_cam.astype(float).tolist(),
        "distance_m": dist,
        "bearing_deg": bearing_deg,
        "elevation_deg": elevation_deg,
        "bearing_sector": bearing_sector,
        "behind": bool(z <= 0.0),
        "projected_uv": [proj_u, proj_v],
        "in_frame": bool(in_frame),
        "visible_in_frustum": visible_in_frustum,
        "z_cam": float(z),
    }


def verify_visibility_with_render(
    renderer: SceneRenderer,
    position: np.ndarray,
    rotation: np.ndarray,
    rel_info: Dict[str, Any],
    occlusion_tolerance_m: float,
    margin_px: int,
) -> bool:
    """Render the depth at this pose and check the projected pixel matches z_cam."""
    if not rel_info["visible_in_frustum"]:
        return False
    proj_uv = rel_info["projected_uv"]
    if proj_uv is None or proj_uv[0] is None:
        return False

    try:
        depth_np, _ = renderer.render_front_depth(position.tolist(), rotation.tolist())
    except Exception:
        return rel_info["visible_in_frustum"]

    h, w = depth_np.shape[:2]
    u = int(round(proj_uv[0]))
    v = int(round(proj_uv[1]))
    if u < margin_px or v < margin_px or u >= (w - margin_px) or v >= (h - margin_px):
        return False

    u0 = max(0, u - margin_px)
    u1 = min(w, u + margin_px + 1)
    v0 = max(0, v - margin_px)
    v1 = min(h, v + margin_px + 1)
    patch = depth_np[v0:v1, u0:u1]
    valid = patch[(patch > 0.0) & np.isfinite(patch)]
    if valid.size == 0:
        return False
    rendered_depth = float(np.median(valid))
    return abs(rendered_depth - rel_info["z_cam"]) <= occlusion_tolerance_m


def classify_horizontal_motion(
    frame_relations: List[Dict[str, Any]],
    visibility_flags: List[bool],
    min_total_change_deg: float,
    min_round_trip_leg_deg: float,
) -> str:
    """Return one of MOTION_OPTIONS keys or 'ambiguous' (only-position can be asked).

    Considers the bearings while the object is in the camera frustum (or, if it is
    only briefly visible, falls back to the full sequence so monotonic exits are
    still detectable).
    """
    if not frame_relations:
        return "ambiguous"

    bearings_all = np.array(
        [float(fr["bearing_deg"]) for fr in frame_relations], dtype=np.float64
    )
    if len(bearings_all) < 2:
        return "ambiguous"

    visible_idx = [i for i, v in enumerate(visibility_flags) if v]
    if len(visible_idx) >= 2:
        seq = bearings_all[visible_idx]
    else:
        seq = bearings_all

    seq = np.rad2deg(np.unwrap(np.deg2rad(seq)))

    total_change = float(seq[-1] - seq[0])
    apex_idx = int(np.argmax(seq))
    nadir_idx = int(np.argmin(seq))
    apex_val = float(seq[apex_idx])
    nadir_val = float(seq[nadir_idx])

    # Round-trip detection: apex (or nadir) is in the interior, both legs > leg threshold.
    if 0 < apex_idx < len(seq) - 1:
        rise = apex_val - float(seq[0])
        fall = apex_val - float(seq[-1])
        if rise >= min_round_trip_leg_deg and fall >= min_round_trip_leg_deg:
            return "left_to_right_to_left"
    if 0 < nadir_idx < len(seq) - 1:
        rise = float(seq[0]) - nadir_val
        fall = float(seq[-1]) - nadir_val
        if rise >= min_round_trip_leg_deg and fall >= min_round_trip_leg_deg:
            return "right_to_left_to_right"

    if total_change >= min_total_change_deg:
        return "left_to_right"
    if total_change <= -min_total_change_deg:
        return "right_to_left"
    return "ambiguous"


# ============================================================
# QA construction (visibility + motion XOR position)
# ============================================================

def _option_text(visibility_label: str, second_half: str) -> str:
    return f"{VISIBILITY_PREFIX[visibility_label]}, {second_half}."


def build_visibility_motion_qa(
    correct_visibility: str,
    correct_motion: str,
    rng: random.Random,
) -> Dict[str, Any]:
    if correct_motion not in MOTION_OPTIONS:
        raise ValueError(f"Unknown motion label: {correct_motion}")
    if correct_visibility not in VISIBILITY_PREFIX:
        raise ValueError(f"Unknown visibility label: {correct_visibility}")

    motions = list(MOTION_OPTIONS.keys())
    other_motions = [m for m in motions if m != correct_motion]
    rng.shuffle(other_motions)

    opposite_vis = "invisible" if correct_visibility == "visible" else "visible"
    distractor_vis = [opposite_vis, opposite_vis, correct_visibility]
    rng.shuffle(distractor_vis)

    options_pairs: List[Tuple[str, str]] = [(correct_visibility, correct_motion)]
    for vis, mot in zip(distractor_vis, other_motions):
        options_pairs.append((vis, mot))
    rng.shuffle(options_pairs)

    option_ids = ["A", "B", "C", "D"]
    options: List[Dict[str, str]] = []
    correct_option = "A"
    for oid, (vis, mot) in zip(option_ids, options_pairs):
        text = _option_text(vis, MOTION_OPTIONS[mot])
        label = f"{vis}+{mot}"
        options.append({"id": oid, "label": label, "text": text})
        if vis == correct_visibility and mot == correct_motion:
            correct_option = oid

    return {
        "question_type": "visibility_and_motion",
        "question": (
            "After this image sequence, is the highlighted target object still visible in the last camera view? "
            "And how does it move horizontally across the sequence in image space? "
            "(reason about it even if it is no longer visible)? "
            "Pick the single option whose visibility AND motion description both match."
        ),
        "options": options,
        "correct_option": correct_option,
        "answer_label": f"{correct_visibility}+{correct_motion}",
        "answer_text": _option_text(correct_visibility, MOTION_OPTIONS[correct_motion]),
    }


def build_visibility_position_qa(
    correct_visibility: str,
    correct_position: str,
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    if correct_position not in POSITION_OPTIONS:
        raise ValueError(f"Unknown position label: {correct_position}")
    if correct_visibility not in VISIBILITY_PREFIX:
        raise ValueError(f"Unknown visibility label: {correct_visibility}")

    forbidden = POSITION_CONFLICTS.get(correct_position, set()) | {correct_position}
    eligible = [p for p in POSITION_OPTIONS.keys() if p not in forbidden]
    if len(eligible) < 3:
        return None

    rng.shuffle(eligible)
    distractor_positions = eligible[:3]

    opposite_vis = "invisible" if correct_visibility == "visible" else "visible"
    distractor_vis = [opposite_vis, opposite_vis, correct_visibility]
    rng.shuffle(distractor_vis)

    options_pairs: List[Tuple[str, str]] = [(correct_visibility, correct_position)]
    for vis, pos in zip(distractor_vis, distractor_positions):
        options_pairs.append((vis, pos))
    rng.shuffle(options_pairs)

    option_ids = ["A", "B", "C", "D"]
    options: List[Dict[str, str]] = []
    correct_option = "A"
    for oid, (vis, pos) in zip(option_ids, options_pairs):
        text = _option_text(vis, POSITION_OPTIONS[pos])
        label = f"{vis}+{pos}"
        options.append({"id": oid, "label": label, "text": text})
        if vis == correct_visibility and pos == correct_position:
            correct_option = oid

    return {
        "question_type": "visibility_and_position",
        "question": (
            "After this image sequence, is the highlighted target object still visible in last the camera view? "
            "And what is its 3D direction relative to the camera at the final frame "
            "(reason about it even if it is no longer visible)? "
            "Pick the single option whose visibility AND direction both match."
        ),
        "options": options,
        "correct_option": correct_option,
        "answer_label": f"{correct_visibility}+{correct_position}",
        "answer_text": _option_text(correct_visibility, POSITION_OPTIONS[correct_position]),
    }


# ============================================================
# Window candidate construction (cheap; no rendering)
# ============================================================

def build_window_candidates_for_traj(
    traj_data: Dict[str, Any],
    traj_path: str,
    keypoint_path: Optional[str],
    frames_per_sample: int,
    window_stride: int,
    down_sampling: int,
    context: Dict[str, str],
) -> List[Dict[str, Any]]:
    built = build_full_pose_sequence(traj_data, keypoint_path)
    if built is None:
        return []
    all_positions, all_rotations, actions = built
    
    required_length = (frames_per_sample - 1) * down_sampling + 1
    if len(all_positions) < required_length:
        return []

    stride = max(1, int(window_stride))
    windows: List[Dict[str, Any]] = []
    max_start = len(all_positions) - required_length
    for start_idx in range(0, max_start + 1, stride):
        windows.append({
            "traj_path": traj_path,
            "context": context,
            "traj_data": traj_data,
            "positions": all_positions,
            "rotations": all_rotations,
            "actions": actions,
            "start_idx": int(start_idx),
            "end_idx": int(start_idx + required_length - 1),
            "down_sampling": down_sampling,
        })
    return windows


# ============================================================
# Per-scene loading (batch mode)
# ============================================================

def _maybe_eval_namespace(text: str) -> Optional[Namespace]:
    try:
        return eval(text)  # cfg_args files are written by the trainer as Namespace(...)
    except Exception:
        return None


def build_dataset_for_scene(
    scene_name: str,
    results_root: str,
    data_root: str,
    args: Namespace,
    model_params: ModelParams,
) -> Optional[GroupParams]:
    """Construct a per-scene dataset by reading the scene's cfg_args file."""
    model_path = os.path.join(results_root, scene_name)
    source_path = os.path.join(data_root, scene_name)

    cfg_path = os.path.join(model_path, "cfg_args")
    if not os.path.exists(cfg_path):
        print(f"  [Warning] No cfg_args at {cfg_path}; cannot load scene '{scene_name}'.")
        return None
    with open(cfg_path, "r") as f:
        cfg_ns = _maybe_eval_namespace(f.read())
    if cfg_ns is None:
        return None

    merged = vars(cfg_ns).copy()
    merged["source_path"] = os.path.abspath(source_path)
    merged["model_path"] = model_path
    merged["_source_path"] = os.path.abspath(source_path)
    merged["_model_path"] = model_path
    # Keep CLI-level overrides for fields we explicitly handle here.
    for k, v in vars(args).items():
        if k in ("source_path", "model_path", "_source_path", "_model_path"):
            continue
        if k in merged and v is not None:
            # Do not overwrite cfg-only loading parameters; preserve whatever
            # value was used at training time.
            continue
        if v is not None and k not in merged:
            merged[k] = v
    merged_ns = Namespace(**merged)
    return model_params.extract(merged_ns)


def load_scene_renderer(
    dataset: GroupParams,
    pipeline: Any,
    iteration: int,
    init_viewpoint: int,
    face_size: int,
    ape_code: int,
) -> Optional[SceneRenderer]:
    gaussians = GaussianModel(dataset)
    try:
        scene = Scene(
            dataset,
            gaussians,
            load_iteration=iteration,
            shuffle=False,
            resolution_scales=dataset.resolution_scales,
            load_images=False,
        )
    except Exception as exc:
        print(f"  [Warning] Failed to load Scene at {dataset.model_path}: {exc}")
        return None
    gaussians.eval()

    bg_color = [1.0, 1.0, 1.0] if getattr(dataset, "white_background", True) else [0.0, 0.0, 0.0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    train_cameras = scene.getTrainCameras()
    if not train_cameras:
        print(f"  [Warning] Scene at {dataset.model_path} has no train cameras.")
        return None
    base_idx = max(0, min(int(init_viewpoint), len(train_cameras) - 1))
    base_camera = train_cameras[base_idx]

    return SceneRenderer(
        gaussians=gaussians,
        pipeline=pipeline,
        background=background,
        depth_scale=scene.coordinate_inv_scaling,
        base_camera=base_camera,
        ape_code=ape_code,
        face_size=face_size,
    )


def release_scene(renderer: Optional[SceneRenderer]) -> None:
    if renderer is None:
        return
    try:
        del renderer.gaussians
        del renderer.background
        del renderer.base_camera
    except Exception:
        pass
    torch.cuda.empty_cache()
    gc.collect()


# ============================================================
# Per-scene sample collection
# ============================================================

def materialize_sample_from_window(
    window: Dict[str, Any],
    renderer: SceneRenderer,
    detector: VLMObjectDetector,
    scene_name: str,
    *,
    frames_per_sample: int,
    max_detections_first_frame: int,
    min_depth: float,
    max_depth: float,
    min_valid_depth_pixels: int,
    min_bbox_area_ratio: float,
    max_bbox_area_ratio: float,
    max_bbox_aspect_ratio: float,
    nms_iou_threshold: float,
    max_reprojection_residual_px: float,
    motion_total_change_deg: float,
    motion_round_trip_leg_deg: float,
    visibility_render_check: bool,
    occlusion_tolerance_m: float,
    occlusion_margin_px: int,
    rng: random.Random,
    motion_count: int,
    position_count: int,
    sample_index: int,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Render + detect + classify + build one QA sample for the given window.

    Returns (sample_dict, status). status describes why a sample was skipped if any.
    """
    traj_data = window["traj_data"]
    all_positions = window["positions"]
    all_rotations = window["rotations"]
    actions = window["actions"]
    start_idx = int(window["start_idx"])
    end_idx = int(window["end_idx"])
    down_sampling = int(window.get("down_sampling", 1))
    context = window["context"]

    seq_positions = all_positions[start_idx : end_idx + 1 : down_sampling]
    seq_rotations = all_rotations[start_idx : end_idx + 1 : down_sampling]
    if len(seq_positions) != frames_per_sample or len(seq_rotations) != frames_per_sample:
        return None, "bad_window_length"

    first_position = seq_positions[0]
    first_rotation = seq_rotations[0]
    final_position = seq_positions[-1]
    final_rotation = seq_rotations[-1]

    with torch.no_grad():
        try:
            first_rgb, first_depth, first_front_cam = renderer.render_front_rgbd(
                position=first_position.tolist(),
                rotation=first_rotation.tolist(),
            )
        except Exception:
            return None, "render_failed"

    image_w, image_h = first_rgb.size
    detected, raw_response = detector.detect(
        image=first_rgb,
        max_objects=max_detections_first_frame,
        min_area_ratio=min_bbox_area_ratio,
        max_area_ratio=max_bbox_area_ratio,
        max_aspect_ratio=max_bbox_aspect_ratio,
        nms_iou_threshold=nms_iou_threshold,
    )
    if not detected:
        return None, "no_detections"

    det_indices = list(range(len(detected)))
    rng.shuffle(det_indices)

    fovx = float(first_front_cam.FoVx)
    fovy = float(first_front_cam.FoVy)
    image_size = (image_w, image_h)

    selected_idx = -1
    selected_obj: Optional[Dict[str, Any]] = None
    selected_projection: Optional[Dict[str, Any]] = None
    selected_visibility: Optional[str] = None
    selected_motion: Optional[str] = None
    selected_position_label: Optional[str] = None
    selected_frame_relations: List[Dict[str, Any]] = []

    for det_idx in det_indices:
        obj = detected[det_idx]
        projection = estimate_object_point_from_depth(
            depth_map=first_depth,
            bbox=obj["bbox"],
            camera=first_front_cam,
            image_size=image_size,
            min_depth=min_depth,
            max_depth=max_depth,
            min_valid_pixels=min_valid_depth_pixels,
        )
        if projection is None:
            continue

        residual = projection.get("reprojection_residual_px")
        if residual is not None and residual > max_reprojection_residual_px:
            continue

        object_world = projection["point_world"]

        # Per-frame relative info & visibility flags.
        # Per-frame visibility uses cheap frustum tests (no extra rendering)
        # because motion classification only needs in-image projections.
        frame_relations: List[Dict[str, Any]] = []
        visibility_flags: List[bool] = []
        for offset, (frame_pos, frame_rot) in enumerate(zip(seq_positions, seq_rotations)):
            rel = compute_relative_info(
                object_world=object_world,
                end_position=frame_pos,
                end_rotation=frame_rot,
                image_size=image_size,
                fovx=fovx,
                fovy=fovy,
            )
            frame_relations.append(rel)
            visibility_flags.append(bool(rel["visible_in_frustum"]))

        # Force the FIRST frame to be visible (the bbox came from it).
        if not visibility_flags[0]:
            visibility_flags[0] = True

        # Optional occlusion-aware verification ONLY for the final frame, which
        # determines the GT visibility label. This costs one extra depth render.
        if visibility_render_check and visibility_flags[-1]:
            try:
                visible_final = verify_visibility_with_render(
                    renderer=renderer,
                    position=seq_positions[-1],
                    rotation=seq_rotations[-1],
                    rel_info=frame_relations[-1],
                    occlusion_tolerance_m=occlusion_tolerance_m,
                    margin_px=occlusion_margin_px,
                )
                visibility_flags[-1] = bool(visible_final)
            except Exception:
                pass

        final_rel = frame_relations[-1]
        visibility_label = "visible" if visibility_flags[-1] else "invisible"
        position_label = final_rel["bearing_sector"]
        motion_label = classify_horizontal_motion(
            frame_relations=frame_relations,
            visibility_flags=visibility_flags,
            min_total_change_deg=motion_total_change_deg,
            min_round_trip_leg_deg=motion_round_trip_leg_deg,
        )

        selected_idx = det_idx
        selected_obj = obj
        selected_projection = projection
        selected_visibility = visibility_label
        selected_motion = motion_label
        selected_position_label = position_label
        selected_frame_relations = [
            {
                "frame_offset": i,
                "step_index": int(start_idx + i * down_sampling),
                "distance_m": float(rel["distance_m"]),
                "bearing_deg": float(rel["bearing_deg"]),
                "elevation_deg": float(rel["elevation_deg"]),
                "bearing_sector": rel["bearing_sector"],
                "behind": bool(rel["behind"]),
                "in_frame": bool(rel["in_frame"]),
                "visible_in_frustum": bool(rel["visible_in_frustum"]),
                "visible": bool(visibility_flags[i]),
                "z_cam": float(rel["z_cam"]),
            }
            for i, rel in enumerate(frame_relations)
        ]
        break

    if selected_obj is None or selected_projection is None:
        return None, "no_valid_object"

    # Decide question type to keep motion/position roughly 50/50.
    can_motion = selected_motion != "ambiguous"
    if not can_motion:
        question_type = "position"
    else:
        # Bias toward whichever is currently behind to keep balance.
        if motion_count <= position_count:
            question_type = "motion"
        else:
            question_type = "position"

    if question_type == "motion":
        qa = build_visibility_motion_qa(
            correct_visibility=selected_visibility,
            correct_motion=selected_motion,
            rng=rng,
        )
    else:
        qa = build_visibility_position_qa(
            correct_visibility=selected_visibility,
            correct_position=selected_position_label,
            rng=rng,
        )
        if qa is None:
            return None, "qa_build_failed"

    selected_tag = selected_obj["tag"]
    same_tag_rank = 1 + sum(1 for i in range(selected_idx) if detected[i]["tag"] == selected_tag)
    selected_tag_with_id = selected_tag if same_tag_rank == 1 else f"{selected_tag}_{same_tag_rank}"

    actions_between = [a for a in actions[start_idx:end_idx] if a in VALID_ACTIONS and a != "X"]

    first_frame_annotations = {
        "objects": [
            {
                "object_id": i,
                "tag": obj["tag"],
                "bbox_xyxy": obj["bbox"],
                "score": float(obj.get("score", 1.0)),
                "area": int(obj.get("area",
                    (obj["bbox"][2] - obj["bbox"][0]) * (obj["bbox"][3] - obj["bbox"][1]))),
            }
            for i, obj in enumerate(detected)
        ],
        "selected_object_id": int(selected_idx),
        "selected_tag": selected_tag_with_id,
        "selected_bbox_xyxy": selected_obj["bbox"],
    }

    object_world = selected_projection["point_world"]
    object_cam_start = selected_projection["point_cam"]
    sample_id = "_".join([
        sanitize_id_part(scene_name),
        sanitize_id_part(context.get("model", "unknown_model")),
        sanitize_id_part(context.get("case", "unknown_case")),
        sanitize_id_part(os.path.basename(os.path.dirname(window["traj_path"]))),
        sanitize_id_part(traj_data.get("init_uid", "init")),
        sanitize_id_part(traj_data.get("goal_uid", "goal")),
        f"s{start_idx}_e{end_idx}",
        f"i{sample_index}",
    ])

    sample = {
        "sample_id": sample_id,
        "global_id": -1,  # filled later after balanced selection
        "source_trajectory": window["traj_path"],
        "source_scene": scene_name,
        "source_model": context.get("model", "unknown_model"),
        "source_case": context.get("case", "unknown_case"),
        "model_path": traj_data.get("model_path", os.path.join("outputs", scene_name)),
        "gaussian_checkpoint": traj_data.get("gaussian_checkpoint", ""),
        "goal_uid": traj_data.get("goal_uid", ""),
        "init_uid": traj_data.get("init_uid", ""),
        "sequence": {
            "num_frames": frames_per_sample,
            "start_step_index": start_idx,
            "end_step_index": end_idx,
            "down_sampling": down_sampling,
            "actions_between": actions_between,
            "frames": [
                {
                    "frame_offset": i,
                    "step_index": int(start_idx + i * down_sampling),
                    "position": seq_positions[i].astype(float).tolist(),
                    "rotation": seq_rotations[i].astype(float).tolist(),
                }
                for i in range(frames_per_sample)
            ],
        },
        "first_frame_annotations": first_frame_annotations,
        "selected_object": {
            "tag": selected_tag_with_id,
            "raw_tag": selected_tag,
            "bbox_xyxy": selected_obj["bbox"],
            "bbox_area": int(
                (selected_obj["bbox"][2] - selected_obj["bbox"][0])
                * (selected_obj["bbox"][3] - selected_obj["bbox"][1])
            ),
            "bbox_center_uv": [
                float(0.5 * (selected_obj["bbox"][0] + selected_obj["bbox"][2])),
                float(0.5 * (selected_obj["bbox"][1] + selected_obj["bbox"][3])),
            ],
            "depth_m": float(selected_projection["depth_m"]),
            "depth_cluster_center": float(selected_projection["depth_cluster_center"]),
            "depth_cluster_band_m": float(selected_projection["depth_cluster_band_m"]),
            "depth_valid_pixels": int(selected_projection["valid_pixels"]),
            "depth_total_pixels": int(selected_projection["total_pixels"]),
            "depth_support_pixels": int(selected_projection["support_pixels"]),
            "foreground_centroid_uv": selected_projection["centroid_uv"],
            "reprojected_uv": selected_projection["reprojected_uv"],
            "reprojection_residual_px": (
                None if selected_projection["reprojection_residual_px"] is None
                else float(selected_projection["reprojection_residual_px"])
            ),
            "world_xyz": object_world.astype(float).tolist(),
            "camera_xyz_at_first": object_cam_start.astype(float).tolist(),
            "vlm_score": float(selected_obj.get("score", 1.0)),
        },
        "qa": qa,
        "relative_gt_per_frame": selected_frame_relations,
        "ground_truth_signals": {
            "visibility_label_final_frame": selected_visibility,
            "position_label_final_frame": selected_position_label,
            "horizontal_motion_label": selected_motion,
        },
        "camera_intrinsics": {
            "width": image_w,
            "height": image_h,
            "fovx": fovx,
            "fovy": fovy,
            "fx": float(fov2focal(fovx, image_w)),
            "fy": float(fov2focal(fovy, image_h)),
            "cx": image_w / 2.0,
            "cy": image_h / 2.0,
        },
        "debug": {
            "vlm_detection_raw": raw_response,
        },
    }
    return sample, "ok"


# ============================================================
# Cross-scene processing pipeline
# ============================================================

def interleave_by_key(samples: List[Dict[str, Any]], key_fn, rng: random.Random) -> List[Dict[str, Any]]:
    buckets: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for s in samples:
        buckets[key_fn(s)].append(s)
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


def process_scene(
    scene_name: str,
    windows: List[Dict[str, Any]],
    renderer: SceneRenderer,
    detector: VLMObjectDetector,
    target_count: int,
    *,
    frames_per_sample: int,
    max_detections_first_frame: int,
    min_depth: float,
    max_depth: float,
    min_valid_depth_pixels: int,
    min_bbox_area_ratio: float,
    max_bbox_area_ratio: float,
    max_bbox_aspect_ratio: float,
    nms_iou_threshold: float,
    max_reprojection_residual_px: float,
    motion_total_change_deg: float,
    motion_round_trip_leg_deg: float,
    visibility_render_check: bool,
    occlusion_tolerance_m: float,
    occlusion_margin_px: int,
    dedup_location_precision: int,
    rng: random.Random,
    stats: Dict[str, int],
) -> List[Dict[str, Any]]:
    """Walk windows for one scene with round-robin interleaving and stop at target_count."""
    if target_count <= 0:
        return []

    interleaved = interleave_by_key(windows, key_fn=lambda w: w["traj_path"], rng=rng)

    samples: List[Dict[str, Any]] = []
    motion_count = 0
    position_count = 0
    used_first_locations: set = set()

    for win in interleaved:
        if len(samples) >= target_count:
            break

        first_pos_key = position_location_key(win["positions"][win["start_idx"]],
                                              precision=dedup_location_precision)
        if first_pos_key in used_first_locations:
            stats["scene_skipped_duplicate_first_location"] = stats.get(
                "scene_skipped_duplicate_first_location", 0) + 1
            continue

        sample, status = materialize_sample_from_window(
            window=win,
            renderer=renderer,
            detector=detector,
            scene_name=scene_name,
            frames_per_sample=frames_per_sample,
            max_detections_first_frame=max_detections_first_frame,
            min_depth=min_depth,
            max_depth=max_depth,
            min_valid_depth_pixels=min_valid_depth_pixels,
            min_bbox_area_ratio=min_bbox_area_ratio,
            max_bbox_area_ratio=max_bbox_area_ratio,
            max_bbox_aspect_ratio=max_bbox_aspect_ratio,
            nms_iou_threshold=nms_iou_threshold,
            max_reprojection_residual_px=max_reprojection_residual_px,
            motion_total_change_deg=motion_total_change_deg,
            motion_round_trip_leg_deg=motion_round_trip_leg_deg,
            visibility_render_check=visibility_render_check,
            occlusion_tolerance_m=occlusion_tolerance_m,
            occlusion_margin_px=occlusion_margin_px,
            rng=rng,
            motion_count=motion_count,
            position_count=position_count,
            sample_index=len(samples),
        )

        if sample is None:
            stats[f"skipped_{status}"] = stats.get(f"skipped_{status}", 0) + 1
            continue

        if sample["qa"]["question_type"] == "visibility_and_motion":
            motion_count += 1
        else:
            position_count += 1

        used_first_locations.add(first_pos_key)
        samples.append(sample)

        if len(samples) % 10 == 0:
            print(
                f"    [{scene_name}] collected {len(samples)}/{target_count}  "
                f"(motion={motion_count} position={position_count})"
            )
        if (len(samples) % 50) == 0:
            torch.cuda.empty_cache()
            gc.collect()

    return samples


def collect_samples(
    *,
    results_root: str,
    results_dir: str,
    data_root: str,
    traj_dirs: Optional[List[str]],
    scenes: Optional[List[str]],
    models: Optional[List[str]],
    cases: Optional[List[str]],
    keypoint_path: Optional[str],
    keypoint_dir_name: str,
    frames_per_sample: int,
    window_stride: int,
    down_sampling: int,
    total_samples: int,
    success_only: bool,
    max_trajectories: int,
    max_windows_per_traj: int,
    seed: int,
    args_namespace: Namespace,
    model_params: ModelParams,
    pipeline_params: PipelineParams,
    detection_kwargs: Dict[str, Any],
    estimation_kwargs: Dict[str, Any],
    motion_kwargs: Dict[str, Any],
    visibility_kwargs: Dict[str, Any],
    dedup_location_precision: int,
    iteration: int,
    init_viewpoint: int,
    face_size: int,
    ape_code: int,
    api_key: str,
    base_url: str,
    model_name: str,
    detector_max_retries: int,
    detector_temperature: Optional[float],
    explicit_dataset: Optional[GroupParams] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Collect QA samples across one or many scenes."""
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

    case_contexts = {cd: parse_case_context(cd, results_root, results_dir) for cd in case_dirs}

    traj_records: List[Tuple[str, str, Dict[str, str]]] = []
    for cd in case_dirs:
        for tp in find_trajectory_files(cd):
            traj_records.append((tp, cd, case_contexts[cd]))

    if not traj_records:
        print("[Error] No trajectory files found in selected case directories.")
        return [], {}

    if max_trajectories > 0 and len(traj_records) > max_trajectories:
        rng.shuffle(traj_records)
        traj_records = sorted(traj_records[:max_trajectories], key=lambda r: r[0])

    print(f"Found {len(traj_records)} trajectory files")

    # Group windows by scene name.
    scene_windows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    pre_stats: Dict[str, int] = defaultdict(int)
    pre_stats["total_case_dirs"] = len(case_dirs)
    pre_stats["total_trajectories"] = len(traj_records)

    for traj_path, case_dir, ctx in traj_records:
        traj_data = load_trajectory(traj_path)
        if traj_data is None:
            pre_stats["skipped_load_error"] += 1
            continue

        if success_only and not is_successful_trajectory(traj_data):
            pre_stats["skipped_unsuccessful"] += 1
            continue

        traj_keypoint_path = resolve_keypoint_path(
            case_dir=case_dir,
            keypoint_path=keypoint_path,
            results_root=results_root,
            keypoint_dir_name=keypoint_dir_name,
            context=ctx,
        )

        windows = build_window_candidates_for_traj(
            traj_data=traj_data,
            traj_path=traj_path,
            keypoint_path=traj_keypoint_path,
            frames_per_sample=frames_per_sample,
            window_stride=window_stride,
            down_sampling=down_sampling,
            context=ctx,
        )
        if not windows:
            pre_stats["skipped_no_windows"] += 1
            continue

        if max_windows_per_traj > 0 and len(windows) > max_windows_per_traj:
            rng.shuffle(windows)
            windows = windows[:max_windows_per_traj]

        scene_name = ctx.get("scene", "unknown_scene")
        scene_windows[scene_name].extend(windows)
        pre_stats["valid_trajectories"] += 1
        pre_stats["candidate_windows"] += len(windows)

    if not scene_windows:
        print("[Error] No usable windows after filtering.")
        return [], dict(pre_stats)

    print(f"Constructed {pre_stats['candidate_windows']} candidate windows across "
          f"{len(scene_windows)} scenes")

    # Allocate per-scene budgets so the final selection is approximately balanced.
    scene_names = sorted(scene_windows.keys())
    rng.shuffle(scene_names)
    target = int(total_samples) if total_samples > 0 else pre_stats["candidate_windows"]
    base_quota = max(1, target // max(1, len(scene_names)))
    overflow = max(0, target - base_quota * len(scene_names))
    scene_targets: Dict[str, int] = {}
    for i, sn in enumerate(scene_names):
        scene_targets[sn] = base_quota + (1 if i < overflow else 0)

    # Initialise OpenAI client once.
    client = OpenAI(api_key=api_key, base_url=base_url)
    detector = VLMObjectDetector(
        client=client,
        model_name=model_name,
        max_retries=detector_max_retries,
        temperature=detector_temperature,
    )

    pipeline_extracted = pipeline_params.extract(args_namespace)

    all_samples: List[Dict[str, Any]] = []
    scene_stats: Dict[str, Dict[str, int]] = {}
    cached_explicit_renderer: Optional[SceneRenderer] = None

    for scene_name in scene_names:
        per_scene_target = scene_targets[scene_name]
        windows = scene_windows[scene_name]
        if not windows or per_scene_target <= 0:
            continue

        # Resolve per-scene dataset: in batch mode, use the per-scene cfg file.
        if explicit_dataset is not None:
            dataset = explicit_dataset
        else:
            dataset = build_dataset_for_scene(
                scene_name=scene_name,
                results_root=results_root,
                data_root=data_root,
                args=args_namespace,
                model_params=model_params,
            )
            if dataset is None:
                pre_stats["skipped_scene_load_error"] += 1
                print(f"  [Warning] Skipping scene '{scene_name}' (cannot build dataset).")
                continue

        print(f"\n=== Scene '{scene_name}' (target {per_scene_target}, "
              f"{len(windows)} candidate windows) ===")
        if explicit_dataset is not None and cached_explicit_renderer is not None:
            renderer = cached_explicit_renderer
        else:
            renderer = load_scene_renderer(
                dataset=dataset,
                pipeline=pipeline_extracted,
                iteration=iteration,
                init_viewpoint=init_viewpoint,
                face_size=face_size,
                ape_code=ape_code,
            )
            if explicit_dataset is not None:
                cached_explicit_renderer = renderer
        if renderer is None:
            pre_stats["skipped_scene_load_error"] += 1
            continue

        per_scene_stats: Dict[str, int] = defaultdict(int)
        try:
            scene_samples = process_scene(
                scene_name=scene_name,
                windows=windows,
                renderer=renderer,
                detector=detector,
                target_count=per_scene_target,
                frames_per_sample=frames_per_sample,
                max_detections_first_frame=detection_kwargs["max_detections"],
                min_depth=estimation_kwargs["min_depth"],
                max_depth=estimation_kwargs["max_depth"],
                min_valid_depth_pixels=estimation_kwargs["min_valid_pixels"],
                min_bbox_area_ratio=detection_kwargs["min_bbox_area_ratio"],
                max_bbox_area_ratio=detection_kwargs["max_bbox_area_ratio"],
                max_bbox_aspect_ratio=detection_kwargs["max_bbox_aspect_ratio"],
                nms_iou_threshold=detection_kwargs["nms_iou_threshold"],
                max_reprojection_residual_px=estimation_kwargs["max_reprojection_residual_px"],
                motion_total_change_deg=motion_kwargs["min_total_change_deg"],
                motion_round_trip_leg_deg=motion_kwargs["min_round_trip_leg_deg"],
                visibility_render_check=visibility_kwargs["render_check"],
                occlusion_tolerance_m=visibility_kwargs["occlusion_tolerance_m"],
                occlusion_margin_px=visibility_kwargs["occlusion_margin_px"],
                dedup_location_precision=dedup_location_precision,
                rng=rng,
                stats=per_scene_stats,
            )
        finally:
            if explicit_dataset is None:
                release_scene(renderer)

        scene_stats[scene_name] = dict(per_scene_stats)
        scene_stats[scene_name]["collected"] = len(scene_samples)
        all_samples.extend(scene_samples)
        print(f"  -> Scene '{scene_name}': collected {len(scene_samples)} / target {per_scene_target}")

    # Cross-scene round-robin to interleave the final order.
    final_samples = interleave_by_key(all_samples, key_fn=lambda s: s.get("source_scene", ""), rng=rng)
    if total_samples > 0 and len(final_samples) > total_samples:
        final_samples = final_samples[:total_samples]

    for i, s in enumerate(final_samples):
        s["global_id"] = i

    stats: Dict[str, Any] = dict(pre_stats)
    stats["scene_stats"] = scene_stats
    stats["total_collected"] = len(final_samples)
    stats["scene_targets"] = scene_targets
    return final_samples, stats


# ============================================================
# Stats / clean output
# ============================================================

def summarize_labels(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    qtype_dist: Dict[str, int] = defaultdict(int)
    answer_label_dist: Dict[str, int] = defaultdict(int)
    correct_option_dist: Dict[str, int] = defaultdict(int)
    visibility_dist: Dict[str, int] = defaultdict(int)
    motion_dist: Dict[str, int] = defaultdict(int)
    position_dist: Dict[str, int] = defaultdict(int)
    source_dist: Dict[str, int] = defaultdict(int)

    for s in samples:
        qa = s.get("qa", {})
        qtype_dist[qa.get("question_type", "unknown")] += 1
        answer_label_dist[qa.get("answer_label", "unknown")] += 1
        correct_option_dist[qa.get("correct_option", "?")] += 1

        gt = s.get("ground_truth_signals", {})
        visibility_dist[gt.get("visibility_label_final_frame", "unknown")] += 1
        motion_dist[gt.get("horizontal_motion_label", "unknown")] += 1
        position_dist[gt.get("position_label_final_frame", "unknown")] += 1
        source_dist[s.get("source_scene", "unknown")] += 1

    return {
        "question_type_distribution": dict(qtype_dist),
        "answer_label_distribution": dict(answer_label_dist),
        "correct_option_distribution": dict(correct_option_dist),
        "visibility_label_distribution": dict(visibility_dist),
        "motion_label_distribution": dict(motion_dist),
        "position_label_distribution": dict(position_dist),
        "per_scene_distribution": dict(source_dist),
    }


def make_clean_qa(qa: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "question_type": qa.get("question_type"),
        "question": qa.get("question"),
        "options": qa.get("options"),
        "correct_option": qa.get("correct_option"),
        "answer_label": qa.get("answer_label"),
    }


def make_clean_sequence(seq: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "num_frames": seq.get("num_frames"),
        "frames": [
            {
                "frame_offset": f.get("frame_offset"),
                "position": f.get("position"),
                "rotation": f.get("rotation"),
            }
            for f in seq.get("frames", [])
        ],
    }


def make_clean_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Minimal fields required by `eval_subtask_object_vlm.py`."""
    fa = sample.get("first_frame_annotations", {})
    cam = sample.get("camera_intrinsics", {})
    return {
        "global_id": sample.get("global_id"),
        "sample_id": sample.get("sample_id"),
        "source_scene": sample.get("source_scene", ""),
        "model_path": sample.get("model_path", ""),
        "gaussian_checkpoint": sample.get("gaussian_checkpoint", ""),
        "sequence": make_clean_sequence(sample.get("sequence", {})),
        "first_frame_annotations": {
            "selected_tag": fa.get("selected_tag"),
            "selected_bbox_xyxy": fa.get("selected_bbox_xyxy"),
        },
        "camera_intrinsics": {
            "width": cam.get("width"),
            "height": cam.get("height"),
        },
        "qa": make_clean_qa(sample.get("qa", {})),
    }


# ============================================================
# CLI
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect object spatial-temporal QA samples from navigation rollouts",
    )

    # 3DGS / pipeline parameters (used in single-scene mode and as fallback in batch mode).
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--ape", default=-1000, type=int)

    # Discovery (batch mode).
    parser.add_argument("--results_root", type=str, default="outputs",
                        help="Root containing <scene>/<results_dir>/<model>/<case>")
    parser.add_argument("--results_dir", type=str, default="results",
                        help="Results folder name under each scene")
    parser.add_argument("--data_root", type=str, default="data",
                        help="Root containing per-scene reconstruction folders (used in batch mode)")
    parser.add_argument("--traj_dir", type=str, nargs="*",
                        help="Explicit case directories (overrides scenes/models/cases discovery)")
    parser.add_argument("--scenes", type=str, nargs="*",
                        help="Scene names or glob patterns under --results_root")
    parser.add_argument("--models", "--vlm_models", dest="models", type=str, nargs="*",
                        help="VLM model folder names or glob patterns")
    parser.add_argument("--cases", "--case_dirs", dest="cases", type=str, nargs="*",
                        help="Case folder names or glob patterns")

    parser.add_argument("--keypoint_path", type=str, default=None,
                        help="Single keypoints directory used to recover init_rotation")
    parser.add_argument("--keypoint_dir_name", type=str, default="keypoint",
                        help="Per-scene keypoint folder name when --keypoint_path is not given")
    parser.add_argument("--output", type=str, default="eval/subtask_object_samples.json")

    # Sampling.
    parser.add_argument("--frames_per_sample", type=int, default=5,
                        help="Number of consecutive frames per sample (>= 2)")
    parser.add_argument("--window_stride", type=int, default=1,
                        help="Sliding-window stride")
    parser.add_argument("--down_sampling", type=int, default=1,
                        help="Downsampling interval for trajectory frames (1=no skip, 2=skip 1 frame, etc)")
    parser.add_argument("--total_samples", type=int, default=100,
                        help="Final number of samples to collect (use 0 or -1 for all candidates)")
    parser.add_argument("--max_trajectories", type=int, default=-1,
                        help="Max trajectories to consider (-1 for unlimited)")
    parser.add_argument("--max_windows_per_traj", type=int, default=-1,
                        help="Max candidate windows per trajectory (-1 for unlimited)")
    parser.add_argument("--success_only", action="store_true",
                        help="Only sample from successful trajectories")
    parser.add_argument("--clean_data", action="store_true",
                        help="Save only minimal sample fields needed for evaluation")
    parser.add_argument("--seed", type=int, default=42)

    # Detection / VLM.
    parser.add_argument("--max_detections_first_frame", type=int, default=10)
    parser.add_argument("--min_bbox_area_ratio", type=float, default=0.005)
    parser.add_argument("--max_bbox_area_ratio", type=float, default=0.55)
    parser.add_argument("--max_bbox_aspect_ratio", type=float, default=5.0,
                        help="Reject very thin / very tall boxes")
    parser.add_argument("--nms_iou_threshold", type=float, default=0.55)
    parser.add_argument("--detector_temperature", type=float, default=0.0)
    parser.add_argument("--max_retries", type=int, default=3)

    # 3D estimation.
    parser.add_argument("--min_depth", type=float, default=0.5)
    parser.add_argument("--max_depth", type=float, default=80.0)
    parser.add_argument("--min_valid_depth_pixels", type=int, default=25)
    parser.add_argument("--max_reprojection_residual_px", type=float, default=20.0,
                        help="Reject objects whose reprojected world point lands far from the bbox center")

    # Motion classification thresholds.
    parser.add_argument("--motion_min_total_change_deg", type=float, default=10.0,
                        help="Min net horizontal bearing change to call a sample 'left/right'")
    parser.add_argument("--motion_min_round_trip_leg_deg", type=float, default=8.0,
                        help="Min apex/nadir excursion required for a round-trip motion label")

    # Visibility verification.
    parser.add_argument("--no_visibility_render_check", action="store_true",
                        help="Disable rendering each frame's depth to verify occlusion")
    parser.add_argument("--occlusion_tolerance_m", type=float, default=2.0,
                        help="Allowed |rendered_depth - projected_depth| at the projected pixel")
    parser.add_argument("--occlusion_margin_px", type=int, default=2,
                        help="Pixel half-window around the projected (u,v) for occlusion check")

    # Rendering.
    parser.add_argument("--face_size", type=int, default=512)
    parser.add_argument("--init_viewpoint", type=int, default=500)

    # Misc.
    parser.add_argument("--dedup_location_precision", type=int, default=2,
                        help="Decimals when quantizing first-frame location for in-scene dedup")

    # API.
    parser.add_argument("--api_key", type=str, default="xxxx")
    parser.add_argument("--base_url", type=str, default="http://localhost:8010/v1")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen/Qwen3.5-27B")

    args = get_combined_args(parser)

    if args.frames_per_sample < 2:
        print("[Error] --frames_per_sample must be >= 2")
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Single-scene mode is selected when -s/-m are explicitly given AND no batch
    # discovery flags are present. The explicit dataset is reused for every scene
    # encountered (which is expected to be just one in this mode).
    explicit_dataset: Optional[GroupParams] = None
    if (
        getattr(args, "source_path", "") and getattr(args, "model_path", "")
        and not args.scenes
    ):
        explicit_dataset = model.extract(args)

    detection_kwargs = {
        "max_detections": int(args.max_detections_first_frame),
        "min_bbox_area_ratio": float(args.min_bbox_area_ratio),
        "max_bbox_area_ratio": float(args.max_bbox_area_ratio),
        "max_bbox_aspect_ratio": float(args.max_bbox_aspect_ratio),
        "nms_iou_threshold": float(args.nms_iou_threshold),
    }
    estimation_kwargs = {
        "min_depth": float(args.min_depth),
        "max_depth": float(args.max_depth),
        "min_valid_pixels": int(args.min_valid_depth_pixels),
        "max_reprojection_residual_px": float(args.max_reprojection_residual_px),
    }
    motion_kwargs = {
        "min_total_change_deg": float(args.motion_min_total_change_deg),
        "min_round_trip_leg_deg": float(args.motion_min_round_trip_leg_deg),
    }
    visibility_kwargs = {
        "render_check": not bool(args.no_visibility_render_check),
        "occlusion_tolerance_m": float(args.occlusion_tolerance_m),
        "occlusion_margin_px": int(args.occlusion_margin_px),
    }

    samples, stats = collect_samples(
        results_root=args.results_root,
        results_dir=args.results_dir,
        data_root=args.data_root,
        traj_dirs=args.traj_dir,
        scenes=args.scenes,
        models=args.models,
        cases=args.cases,
        keypoint_path=args.keypoint_path,
        keypoint_dir_name=args.keypoint_dir_name,
        frames_per_sample=int(args.frames_per_sample),
        window_stride=int(args.window_stride),
        down_sampling=int(args.down_sampling),
        total_samples=int(args.total_samples),
        success_only=bool(args.success_only),
        max_trajectories=int(args.max_trajectories),
        max_windows_per_traj=int(args.max_windows_per_traj),
        seed=int(args.seed),
        args_namespace=args,
        model_params=model,
        pipeline_params=pipeline,
        detection_kwargs=detection_kwargs,
        estimation_kwargs=estimation_kwargs,
        motion_kwargs=motion_kwargs,
        visibility_kwargs=visibility_kwargs,
        dedup_location_precision=int(args.dedup_location_precision),
        iteration=int(args.iteration),
        init_viewpoint=int(args.init_viewpoint),
        face_size=int(args.face_size),
        ape_code=int(args.ape),
        api_key=args.api_key,
        base_url=args.base_url,
        model_name=args.model_name,
        detector_max_retries=int(args.max_retries),
        detector_temperature=(None if args.detector_temperature is None
                              else float(args.detector_temperature)),
        explicit_dataset=explicit_dataset,
    )

    if not samples:
        print("[Error] No samples collected.")
        if stats:
            print("Stats:", json.dumps({k: v for k, v in stats.items() if k != "scene_stats"}, indent=2))
        return

    label_stats = summarize_labels(samples)

    if args.clean_data:
        output_data: Dict[str, Any] = {
            "samples": [make_clean_sample(s) for s in samples],
        }
    else:
        output_data = {
            "metadata": {
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "task_type": "object_visibility_motion_or_position_qa",
                "results_root": args.results_root,
                "results_dir": args.results_dir,
                "data_root": args.data_root,
                "scene_patterns": parse_multi_patterns(args.scenes),
                "model_patterns": parse_multi_patterns(args.models),
                "case_patterns": parse_multi_patterns(args.cases),
                "frames_per_sample": int(args.frames_per_sample),
                "window_stride": int(args.window_stride),
                "requested_total_samples": int(args.total_samples),
                "total_samples": len(samples),
                "success_only": bool(args.success_only),
                "success_threshold_m": 5.0,
                "max_trajectories": int(args.max_trajectories),
                "max_windows_per_traj": int(args.max_windows_per_traj),
                "iteration": int(args.iteration),
                "face_size": int(args.face_size),
                "model_name": args.model_name,
                "detection_kwargs": detection_kwargs,
                "estimation_kwargs": estimation_kwargs,
                "motion_kwargs": motion_kwargs,
                "visibility_kwargs": visibility_kwargs,
                "dedup_location_precision": int(args.dedup_location_precision),
                "seed": int(args.seed),
                "qa_schema": {
                    "visibility_prefix": list(VISIBILITY_PREFIX.keys()),
                    "motion_options": list(MOTION_OPTIONS.keys()),
                    "position_options": list(POSITION_OPTIONS.keys()),
                    "position_conflicts": {k: sorted(v) for k, v in POSITION_CONFLICTS.items()},
                },
                "action_space": ACTION_DESCRIPTIONS,
            },
            "statistics": {
                **{k: v for k, v in stats.items() if k != "scene_stats"},
                **label_stats,
                "scene_stats": stats.get("scene_stats", {}),
            },
            "samples": samples,
        }

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2)

    print("\n=== Collection Finished ===")
    for k, v in stats.items():
        if k == "scene_stats":
            continue
        print(f"{k}: {v}")
    print("question_type_distribution:")
    for k in sorted(label_stats["question_type_distribution"].keys()):
        print(f"  {k}: {label_stats['question_type_distribution'][k]}")
    print("visibility_label_distribution:")
    for k in sorted(label_stats["visibility_label_distribution"].keys()):
        print(f"  {k}: {label_stats['visibility_label_distribution'][k]}")
    print("motion_label_distribution:")
    for k in sorted(label_stats["motion_label_distribution"].keys()):
        print(f"  {k}: {label_stats['motion_label_distribution'][k]}")
    print("position_label_distribution:")
    for k in sorted(label_stats["position_label_distribution"].keys()):
        print(f"  {k}: {label_stats['position_label_distribution'][k]}")
    print("correct_option_distribution:")
    for k in sorted(label_stats["correct_option_distribution"].keys()):
        print(f"  {k}: {label_stats['correct_option_distribution'][k]}")
    print(f"\nSaved {len(samples)} samples -> {args.output}")

    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
