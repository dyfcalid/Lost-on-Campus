#!/usr/bin/env python3
"""
Evaluate VLM distance-perception ability on sub-task samples.

Given collected distance samples (goal pose + sequence of N frame poses
captured along a navigation trajectory), render front-view images from the
3DGS scene, present the **Goal Image** and the N image frames to the
VLM, and ask one of two question types:

  1. ``trend``      -- Which of the 4 options describes how the distance from
                       the agent to the goal changes across the
                       sequence (approach, recede, approach_recede,
                       recede_approach)?
  2. ``selection``  -- Which frame in the image sequence is closest /
                       farthest to the goal image's camera position?
                       (sub_type ∈ {closest, farthest}; N options
                       A/B/.../letter[N-1].)

Samples are batched per source scene; the corresponding 3DGS scene is loaded
on demand, evaluated, then released. Metrics are reported overall and per
scene, and per task_type / sub_type.

Usage:
    python scripts/eval_subtask_distance_vlm.py \
        --samples_json eval/subtask_distance_samples.json \
        --output_dir outputs_subtask/distance \
        --base_url http://localhost:8011/v1 \
        --model_name Qwen/Qwen3.5-27B
"""

import os
import sys
import io
import gc
import json
import time
import random
import re
import string
import base64
import argparse
import copy
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter, defaultdict
from tqdm import tqdm

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import Scene
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel
from navigation.utils import make_cubemap_from_base_orientation, RT_from_center

from openai import OpenAI
from scripts.eval_vlm_provider import (
    answer_schema,
    apply_structured_output,
    make_client,
    sanitize_messages,
)


# ============================================================
# Constants
# ============================================================

TASK_TYPES = {'trend', 'selection'}
SUB_TYPES = {'closest', 'farthest'}

TREND_PATTERNS = ['approach', 'recede', 'approach_recede', 'recede_approach']
TREND_DESCRIPTIONS = {
    'approach':
        'The agent gradually moves closer to the goal across the sequence.',
    'recede':
        'The agent gradually moves further away from the goal across the sequence.',
    'approach_recede':
        'The agent first approaches the goal and then moves away (the middle frame is closest to the goal).',
    'recede_approach':
        'The agent first moves away from the goal and then approaches it again (the middle frame is furthest from the goal).',
}

SELECTION_DESCRIPTIONS = {
    'closest':
        "Select the frame whose **camera position** is the **CLOSEST** to the goal image's camera position.",
    'farthest':
        "Select the frame whose **camera position** is the **FURTHEST** from the goal image's camera position.",
}


def _option_letters(n: int) -> List[str]:
    if n <= 26:
        return list(string.ascii_uppercase[:n])
    return [f"O{i + 1}" for i in range(n)]


# Guided decoding regex (built dynamically based on number of options)
def _guided_regex(option_letters: List[str], use_cot: bool) -> str:
    """Return a regex matching {"Thought": "...", "Answer": "X"} or {"Answer": "X"}."""
    letters_re = "(" + "|".join(re.escape(l) for l in option_letters) + ")"
    if use_cot:
        return r'\{"Thought":\s*"[^"]*",\s*"Answer":\s*"' + letters_re + r'"\}'
    return r'\{"Answer":\s*"' + letters_re + r'"\}'


# ============================================================
# Rendering (front view only)
# ============================================================

class SceneRenderer:
    """Renders front-view observations from a 3DGS scene at given poses."""

    def __init__(self, gaussians, pipeline, background, base_camera,
                 ape_code=-1000, face_size=256):
        self.gaussians = gaussians
        self.pipeline = pipeline
        self.background = background
        self.base_camera = base_camera
        self.ape_code = ape_code
        self.face_size = face_size

    def make_camera_from_pose(self, position: List[float],
                              rotation: List[List[float]]) -> Camera:
        """Create a Camera object from a world-space position and Rwc rotation matrix."""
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
            image_name="eval_distance",
            resolution_scale=1.0,
            uid=999,
            trans=getattr(self.base_camera, "trans", np.array([0., 0., 0.])),
            scale=float(getattr(self.base_camera, "scale", 1.0)),
        )
        cam.camera_center = torch.tensor(C, dtype=torch.float32).cuda()
        return cam

    def render_front(self, position: List[float],
                     rotation: List[List[float]]) -> Image.Image:
        """Render the front-view RGB image at a given pose."""
        cam = self.make_camera_from_pose(position, rotation)
        faces = make_cubemap_from_base_orientation(cam, face_size=self.face_size, use_base_as="F")
        face_cam = faces["F"]

        xyzs, vertices, normals, colors, geovalues, visible_mask = \
            self.gaussians.generate_neural_gaussians(
                face_cam, ape_code=self.ape_code, scaling_modifier=1.)
        render_pkg = render(
            face_cam,
            (xyzs, vertices, normals, colors, geovalues, visible_mask),
            self.pipeline,
            self.background,
        )
        rendering = torch.clamp(render_pkg["render"], 0.0, 1.0)
        img_np = (rendering.permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
        return Image.fromarray(img_np)


# ============================================================
# Image utilities
# ============================================================

def encode_image_to_base64(image: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def annotate_image(img: Image.Image, label: str, label_bar_h: int = 32) -> Image.Image:
    """Draw a label bar at the top of the image without changing size/resolution."""
    img = img.copy()
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()

    draw.rectangle([(0, 0), (img.width, label_bar_h)], fill=(0, 0, 0))
    bbox = font.getbbox(label)
    text_width = bbox[2] - bbox[0]
    text_x = max(0, (img.width - text_width) // 2)
    draw.text((text_x, 4), label, fill=(255, 255, 255), font=font)
    return img


# ============================================================
# Prompt Building
# ============================================================

def build_system_prompt(
    task_type: str,
    sub_type: Optional[str],
    num_frames: int,
    option_letters: List[str],
    use_cot: bool = True,
) -> List[dict]:
    """Build the system prompt for the distance-perception evaluation."""

    options_letters_str = ", ".join(option_letters)

    common_observation_format = (
        "**Observation Format:**\n"
        "All images are front-view renderings looking straight ahead from the agent's camera. "
        "You will receive:\n"
        "  1. A **Goal Image** (annotated as 'Goal Image'), captured at the goal camera pose.\n"
        f"  2. **{num_frames} sequence frames** (annotated as 'Frame 0', 'Frame 1', ..., "
        f"'Frame {num_frames - 1}') captured at consecutive camera poses along a trajectory.\n"
        "Note: only the camera **positions** matter for distance comparisons in this task; "
        "the goal image and each frame may be looking in slightly different directions, "
        "so reason about geometry from each camera's vantage point rather than 2D pixel similarity alone.\n"
    )

    if task_type == 'trend':
        task_description = (
            "**Task – Distance Trend:**\n"
            "You are an expert spatial-reasoning agent. You will be given a **Goal Image** and "
            f"a sequence of {num_frames} consecutive navigation frames captured along the agent's trajectory.\n"
            "Your job is to determine how the **3D distance from the agent's camera "
            "position to the goal image's camera position** changes across the sequence "
            f"(Frame 0 → Frame {num_frames - 1}).\n"
            "Pick the option (A/B/C/D) whose description best matches the observed trend.\n"
        )
        options_block = (
            "**Trend Options (one per letter):**\n"
            "Each option describes a possible distance pattern:\n"
            "  - 'approach'         : monotonically getting closer.\n"
            "  - 'recede'           : monotonically getting further.\n"
            "  - 'approach_recede'  : V-shape — closest in the middle.\n"
            "  - 'recede_approach'  : Lambda-shape — furthest in the middle.\n"
            "The exact letter↔pattern mapping is given in the user message.\n"
        )

    elif task_type == 'selection':
        if sub_type not in SUB_TYPES:
            raise ValueError(f"Unknown sub_type for selection: {sub_type}")

        what = "CLOSEST" if sub_type == 'closest' else "FURTHEST"
        task_description = (
            f"**Task – Distance Selection ({sub_type}):**\n"
            "You are an expert spatial-reasoning agent. You will be given a **Goal Image** and "
            f"a sequence of {num_frames} consecutive navigation frames captured along the agent's trajectory.\n"
            f"Your job is to identify the **single frame whose camera position is the {what} "
            "to the goal image's camera position** in 3D world space.\n"
            f"Pick the option ({options_letters_str}) corresponding to that frame.\n"
        )
        options_block = (
            "**Selection Options:**\n"
            f"Each option letter ({options_letters_str}) corresponds to one of the {num_frames} "
            "frames in chronological order: A → Frame 0, B → Frame 1, C → Frame 2, etc.\n"
        )
    else:
        raise ValueError(f"Unknown task_type: {task_type}")

    if use_cot:
        response_format = (
            "**Response Format (STRICT JSON):**\n"
            'You MUST respond with ONLY a valid JSON object in EXACTLY this format:\n'
            '{"Thought": "your detailed reasoning here", "Answer": "X"}\n'
            "- 'Thought': Your step-by-step spatial reasoning (escape quotes with backslash).\n"
            f"- 'Answer': Exactly one letter from {{{options_letters_str}}}.\n"
            "- Do NOT add any text before or after the JSON object.\n"
        )
    else:
        response_format = (
            "**Response Format (STRICT JSON):**\n"
            'You MUST respond with ONLY a valid JSON object in EXACTLY this format:\n'
            '{"Answer": "X"}\n'
            f"- 'Answer': Exactly one letter from {{{options_letters_str}}}.\n"
            "- Do NOT add any text before or after the JSON object.\n"
        )

    system_text = (
        f"{task_description}\n"
        f"{common_observation_format}\n"
        f"{options_block}\n"
        f"{response_format}"
    )

    return [{"role": "system", "content": [{"type": "text", "text": system_text}]}]


def build_user_prompt(
    task_type: str,
    sub_type: Optional[str],
    goal_image_b64: str,
    frame_images_b64: List[str],
    options: Dict[str, Any],
    option_letters: List[str],
) -> List[dict]:
    """
    Build the user message with the Goal Image and the N navigation frame
    observations, plus the per-option text (for trend) or option↔frame mapping
    (for selection).
    """
    content: List[dict] = []

    content.append({
        "type": "text",
        "text": (
            "**Goal Image** (the goal view the agent trying to reach; "
            "compare each navigation frame's camera position to this goal image's camera position):"
        ),
    })
    content.append({
        "type": "image_url",
        "image_url": {
            "url": f"data:image/jpeg;base64,{goal_image_b64}",
            "detail": "high",
            "name": "goal",
        },
    })

    num_frames = len(frame_images_b64)
    content.append({
        "type": "text",
        "text": (
            f"\n**Navigation Frames** ({num_frames} consecutive front-view observations "
            "captured by the agent along its trajectory, in chronological order):"
        ),
    })

    for i, b64 in enumerate(frame_images_b64):
        content.append({"type": "text", "text": f"Frame {i}:"})
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{b64}",
                "detail": "high",
                "name": f"frame_{i}",
            },
        })

    if task_type == 'trend':
        content.append({
            "type": "text",
            "text": "\n**Candidate Trend Descriptions:**",
        })
        for letter in option_letters:
            desc = options.get(letter, "")
            content.append({"type": "text", "text": f"Option **{letter}**: {desc}"})

        content.append({
            "type": "text",
            "text": (
                "\nWhich option best describes how the **3D distance from the agent's camera position "
                f"to the goal image's camera position** changes across Frame 0 → Frame {num_frames - 1}? "
                f"Answer with one of {{{', '.join(option_letters)}}}.\n"
                "**IMPORTANT: Respond with ONLY a valid JSON object, no other text.**"
            ),
        })

    elif task_type == 'selection':
        what = "CLOSEST" if sub_type == 'closest' else "FURTHEST"
        # Each option letter corresponds to a specific frame index. We display the mapping
        # explicitly so the model is unambiguous about which letter ↔ which frame.
        mapping_lines = []
        for letter in option_letters:
            opt = options.get(letter, {})
            frame_index = opt.get('frame_index') if isinstance(opt, dict) else None
            if frame_index is None:
                mapping_lines.append(f"  Option **{letter}** → (unknown frame)")
            else:
                mapping_lines.append(f"  Option **{letter}** → Frame {frame_index}")
        mapping_block = "\n".join(mapping_lines)

        content.append({
            "type": "text",
            "text": (
                "\n**Option ↔ Frame Mapping:**\n"
                f"{mapping_block}\n"
            ),
        })
        content.append({
            "type": "text",
            "text": (
                "Which option corresponds to the frame whose camera position is "
                f"the **{what}** to the goal image's camera position? "
                f"Answer with one of {{{', '.join(option_letters)}}}.\n"
                "**IMPORTANT: Respond with ONLY a valid JSON object, no other text.**"
            ),
        })
    else:
        raise ValueError(f"Unknown task_type: {task_type}")

    return [{"role": "user", "content": content}]


# ============================================================
# Response Parsing
# ============================================================

def extract_answer(llm_output: str, valid_letters: List[str]) -> Optional[str]:
    """Extract the predicted answer letter from VLM output."""
    if not llm_output:
        return None
    valid_set = set(valid_letters)
    text = llm_output.strip()

    # Strategy 1: Direct JSON parse
    try:
        data = json.loads(text)
        ans = str(data.get("Answer", data.get("answer", ""))).strip().upper()
        if ans in valid_set:
            return ans
    except (json.JSONDecodeError, TypeError, AttributeError):
        pass

    # Strategy 2: Find JSON in output
    json_match = re.search(r'\{[^{}]*"Answer"[^{}]*\}', text, re.DOTALL | re.IGNORECASE)
    if json_match:
        try:
            data = json.loads(json_match.group())
            ans = str(data.get("Answer", data.get("answer", ""))).strip().upper()
            if ans in valid_set:
                return ans
        except (json.JSONDecodeError, TypeError, AttributeError):
            pass

    letters_alt = "|".join(re.escape(l) for l in valid_letters)

    # Strategy 3: Regex for Answer field (allow O1, O2, ... letters too)
    m = re.search(rf'"Answer"\s*:\s*"({letters_alt})"', text, re.IGNORECASE)
    if m:
        ans = m.group(1).upper()
        if ans in valid_set:
            return ans

    # Strategy 4: Bare letter after "Answer" keyword
    m = re.search(rf'[Aa]nswer[:\s]+({letters_alt})(?:[^A-Za-z0-9]|$)', text)
    if m:
        ans = m.group(1).upper()
        if ans in valid_set:
            return ans

    return None


# ============================================================
# Visualization
# ============================================================

def visualize_distance_sample(
    goal_image: Image.Image,
    frame_images: List[Image.Image],
    task_type: str,
    sub_type: Optional[str],
    options: Dict[str, Any],
    option_letters: List[str],
    correct_answer: str,
    pred_answer: Optional[str],
    distances_to_goal: List[float],
    sample_id: str,
    save_path: str,
    cell_size: int = 256,
) -> None:
    """Create an annotated visualization for one distance sample."""
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        font_large = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except (IOError, OSError):
        font = ImageFont.load_default()
        font_large = font

    n_frames = len(frame_images)

    title_h = 32
    label_h = 28
    dist_h = 22
    options_h = 0
    if task_type == 'trend':
        options_h = 22 * len(option_letters) + 10

    n_cols = 1 + n_frames  # [goal | frame_0 | frame_1 | ...]
    canvas_w = n_cols * cell_size
    canvas_h = title_h + label_h + cell_size + label_h + dist_h + options_h

    canvas = Image.new('RGB', (canvas_w, canvas_h), color=(30, 30, 30))
    draw = ImageDraw.Draw(canvas)

    is_correct = (pred_answer == correct_answer) if pred_answer else False
    title_color = (100, 255, 100) if is_correct else (255, 100, 100)

    if task_type == 'trend':
        title = (f"{sample_id}  |  trend  |  GT: {correct_answer}  Pred: {pred_answer or '?'}")
    else:
        title = (f"{sample_id}  |  selection-{sub_type}  |  GT: {correct_answer}  Pred: {pred_answer or '?'}")
    draw.text((8, 6), title, fill=title_color, font=font)

    y_label_top = title_h
    y_img = title_h + label_h
    y_label_bot = y_img + cell_size
    y_dist = y_label_bot + 4

    # ---- Goal image ----
    img = goal_image.resize((cell_size, cell_size), Image.LANCZOS)
    canvas.paste(img, (0, y_img))
    draw.text((4, y_label_top + 4), "Goal Image", fill=(220, 220, 220), font=font_large)

    # ---- Frame images ----
    # For selection: highlight the option letter under each frame
    letter_to_frame: Dict[str, int] = {}
    if task_type == 'selection':
        for letter in option_letters:
            opt = options.get(letter, {})
            if isinstance(opt, dict) and 'frame_index' in opt:
                letter_to_frame[letter] = int(opt['frame_index'])
    frame_to_letter = {v: k for k, v in letter_to_frame.items()}

    correct_frame_idx: Optional[int] = None
    pred_frame_idx: Optional[int] = None
    if task_type == 'selection':
        correct_frame_idx = letter_to_frame.get(correct_answer)
        if pred_answer is not None:
            pred_frame_idx = letter_to_frame.get(pred_answer)

    for i, frame_img in enumerate(frame_images):
        x = (i + 1) * cell_size
        img = frame_img.resize((cell_size, cell_size), Image.LANCZOS)
        canvas.paste(img, (x, y_img))

        if task_type == 'selection':
            letter = frame_to_letter.get(i, '?')
            if letter == correct_answer:
                lbl_color = (100, 255, 100)
            elif letter == pred_answer:
                lbl_color = (255, 100, 100)
            else:
                lbl_color = (200, 200, 200)
            draw.text((x + 4, y_label_top + 4),
                      f"Frame {i} (Opt {letter})", fill=lbl_color, font=font_large)
        else:
            draw.text((x + 4, y_label_top + 4),
                      f"Frame {i}", fill=(200, 200, 200), font=font_large)

        if i < len(distances_to_goal):
            dist = distances_to_goal[i]
            draw.text((x + 4, y_dist),
                      f"d={dist:.2f}", fill=(180, 180, 220), font=font)

        # Highlight box
        if task_type == 'selection':
            if correct_frame_idx is not None and i == correct_frame_idx:
                for t in range(3):
                    draw.rectangle(
                        [x + t, y_img + t, x + cell_size - 1 - t, y_img + cell_size - 1 - t],
                        outline=(0, 255, 0))
            if pred_frame_idx is not None and i == pred_frame_idx and pred_frame_idx != correct_frame_idx:
                for t in range(3):
                    draw.rectangle(
                        [x + t, y_img + t, x + cell_size - 1 - t, y_img + cell_size - 1 - t],
                        outline=(255, 0, 0))

    # ---- Trend options legend ----
    if task_type == 'trend':
        y_opt = y_dist + dist_h
        for k, letter in enumerate(option_letters):
            desc = str(options.get(letter, ''))
            if len(desc) > canvas_w // 7:
                desc = desc[: canvas_w // 7] + "…"
            if letter == correct_answer:
                color = (100, 255, 100)
            elif letter == pred_answer:
                color = (255, 100, 100)
            else:
                color = (200, 200, 200)
            draw.text((8, y_opt + k * 22), f"{letter}: {desc}", fill=color, font=font)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path, quality=92)


# ============================================================
# Metrics
# ============================================================

def compute_metrics(all_results: List[Dict]) -> Dict[str, Any]:
    """Compute evaluation metrics for the distance task."""
    total = len(all_results)
    correct = sum(1 for r in all_results if r.get('correct', False))
    parse_failures = sum(1 for r in all_results if r.get('pred_answer') is None)

    # Per task_type
    per_task_total = Counter()
    per_task_correct = Counter()
    for r in all_results:
        tt = r.get('task_type', 'unknown')
        per_task_total[tt] += 1
        if r.get('correct', False):
            per_task_correct[tt] += 1

    # Per (task_type, sub_type) — sub_type only meaningful for selection.
    per_subtask_total = Counter()
    per_subtask_correct = Counter()
    for r in all_results:
        tt = r.get('task_type', 'unknown')
        st = r.get('sub_type') or '-'
        key = f"{tt}/{st}"
        per_subtask_total[key] += 1
        if r.get('correct', False):
            per_subtask_correct[key] += 1

    # Per gt_label (trend pattern name or selection frame index)
    per_label_total = Counter()
    per_label_correct = Counter()
    for r in all_results:
        tt = r.get('task_type', 'unknown')
        lbl = r.get('gt_label')
        key = f"{tt}:{lbl}"
        per_label_total[key] += 1
        if r.get('correct', False):
            per_label_correct[key] += 1

    # Per num_frames
    per_nf_total = Counter()
    per_nf_correct = Counter()
    for r in all_results:
        nf = r.get('num_frames', 0)
        per_nf_total[nf] += 1
        if r.get('correct', False):
            per_nf_correct[nf] += 1

    # Confusion (rows = GT letter, cols = Pred letter / None) per task_type
    confusion: Dict[str, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for r in all_results:
        tt = r.get('task_type', 'unknown')
        gt = r.get('correct_answer', '?')
        pred = r.get('pred_answer') or 'None'
        confusion[tt][gt][pred] += 1

    # Convert to nested plain dicts
    confusion_plain: Dict[str, Dict[str, Dict[str, int]]] = {}
    for tt, rows in confusion.items():
        confusion_plain[tt] = {gt: dict(pred_counts) for gt, pred_counts in rows.items()}

    metrics = {
        'total_samples': total,
        'correct': correct,
        'accuracy': correct / max(total, 1),
        'parse_failures': parse_failures,
        'parse_success_rate': 1.0 - parse_failures / max(total, 1),
        'per_task_accuracy': {
            tt: per_task_correct[tt] / max(per_task_total[tt], 1)
            for tt in sorted(per_task_total)
        },
        'per_task_count': dict(per_task_total),
        'per_subtask_accuracy': {
            k: per_subtask_correct[k] / max(per_subtask_total[k], 1)
            for k in sorted(per_subtask_total)
        },
        'per_subtask_count': dict(per_subtask_total),
        'per_gt_label_accuracy': {
            k: per_label_correct[k] / max(per_label_total[k], 1)
            for k in sorted(per_label_total)
        },
        'per_gt_label_count': dict(per_label_total),
        'per_num_frames_accuracy': {
            str(n): per_nf_correct[n] / max(per_nf_total[n], 1)
            for n in sorted(per_nf_total)
        },
        'per_num_frames_count': {str(n): c for n, c in per_nf_total.items()},
        'confusion_matrix': confusion_plain,
    }
    return metrics


def format_metrics_report(metrics: Dict) -> str:
    """Format metrics into a human-readable report."""
    lines = []
    lines.append("=" * 60)
    lines.append("DISTANCE PERCEPTION EVALUATION RESULTS")
    lines.append("=" * 60)

    lines.append(f"\nTotal samples:          {metrics['total_samples']}")
    lines.append(f"Correct:                {metrics['correct']}")
    lines.append(f"Accuracy:               {metrics['accuracy']:.4f}")
    lines.append(f"Parse failures:         {metrics['parse_failures']}")
    lines.append(f"Parse success rate:     {metrics['parse_success_rate']:.4f}")

    lines.append(f"\n--- Per Task Accuracy ---")
    for tt in sorted(metrics.get('per_task_accuracy', {})):
        acc = metrics['per_task_accuracy'][tt]
        cnt = metrics['per_task_count'].get(tt, 0)
        lines.append(f"  {tt:30s}: {acc:.4f}  (n={cnt})")

    lines.append(f"\n--- Per Task/Sub-Task Accuracy ---")
    for k in sorted(metrics.get('per_subtask_accuracy', {})):
        acc = metrics['per_subtask_accuracy'][k]
        cnt = metrics['per_subtask_count'].get(k, 0)
        lines.append(f"  {k:30s}: {acc:.4f}  (n={cnt})")

    lines.append(f"\n--- Per GT-Label Accuracy ---")
    for k in sorted(metrics.get('per_gt_label_accuracy', {})):
        acc = metrics['per_gt_label_accuracy'][k]
        cnt = metrics['per_gt_label_count'].get(k, 0)
        lines.append(f"  {k:30s}: {acc:.4f}  (n={cnt})")

    if metrics.get('per_num_frames_accuracy'):
        lines.append(f"\n--- Per Num-Frames Accuracy ---")
        for n in sorted(metrics['per_num_frames_accuracy'].keys(), key=int):
            acc = metrics['per_num_frames_accuracy'][n]
            cnt = metrics['per_num_frames_count'].get(n, 0)
            lines.append(f"  {n} frames: {acc:.4f}  (n={cnt})")

    lines.append(f"\n--- Confusion Matrices (rows = GT letter, cols = Pred letter) ---")
    for tt in sorted(metrics.get('confusion_matrix', {})):
        rows = metrics['confusion_matrix'][tt]
        if not rows:
            continue
        # Determine label set from rows + columns + 'None'
        all_pred_labels: set = set()
        for gt, pred_counts in rows.items():
            all_pred_labels.update(pred_counts.keys())
        gt_labels = sorted(rows.keys())
        col_labels = [l for l in gt_labels if l in all_pred_labels]
        # Add any extra pred-only labels (incl. 'None')
        extras = sorted([l for l in all_pred_labels if l not in col_labels])
        col_labels = col_labels + extras
        lines.append(f"\n  Task: {tt}")
        header = "      " + "  ".join([f"{l:>5s}" for l in col_labels])
        lines.append(header)
        for gt in gt_labels:
            pred_counts = rows[gt]
            row_vals = "  ".join([f"{pred_counts.get(p, 0):>5d}" for p in col_labels])
            lines.append(f"  {gt:>3s}:  {row_vals}")

    lines.append("=" * 60)
    return "\n".join(lines)


# ============================================================
# Main Evaluation Loop (per-scene)
# ============================================================

def evaluate_samples(
    samples: List[Dict],
    renderer: SceneRenderer,
    client: OpenAI,
    model_name: str,
    temperature: float = None,
    use_cot: bool = True,
    use_guided_decoding: bool = True,
    output_dir: str = None,
    save_images: bool = False,
    save_vis: bool = True,
    max_retries: int = 3,
    provider: str = 'vllm',
) -> Tuple[List[Dict], Dict]:
    """Run distance evaluation on all samples for a single scene/renderer."""
    # System-prompt cache keyed on (task_type, sub_type, num_frames, num_options)
    system_prompt_cache: Dict[Tuple[str, Optional[str], int, int], List[dict]] = {}
    # Guided regex / JSON-schema caches keyed on (num_options, use_cot)
    guided_regex_cache: Dict[Tuple[int, bool], str] = {}
    response_schema_cache: Dict[Tuple[int, bool], Dict[str, Any]] = {}

    vis_dir = None
    images_dir = None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        if save_vis:
            vis_dir = os.path.join(output_dir, "vis")
            os.makedirs(vis_dir, exist_ok=True)
        if save_images:
            images_dir = os.path.join(output_dir, "images")
            os.makedirs(images_dir, exist_ok=True)

    all_results: List[Dict] = []

    for sample_idx, sample in enumerate(tqdm(samples, desc="Evaluating distance samples")):
        sample_id      = sample.get('sample_id', f"sample_{sample.get('global_id', sample_idx)}")
        task_type      = sample['task_type']
        sub_type       = sample.get('sub_type')
        goal_pos       = sample['goal_position']
        goal_rot       = sample['goal_rotation']
        positions      = sample['positions']
        rotations      = sample['rotations']
        options        = sample['options']
        correct_answer = sample['correct_answer']
        gt_label       = sample.get('gt_label')
        num_frames     = sample.get('num_frames', len(positions))
        distances      = sample.get('distances_to_goal', [])

        option_letters = sorted(options.keys()) if options else _option_letters(num_frames)
        # For trend tasks the letters are always A/B/C/D; sorted() preserves that order.
        valid_letters = list(option_letters)

        if len(positions) != num_frames or len(rotations) != num_frames:
            print(f"[Warning] Sample {sample_id}: pose count mismatch, skipping")
            all_results.append({
                'sample_id': sample_id,
                'global_id': sample.get('global_id', sample_idx),
                'source_scene': sample.get('source_scene', ''),
                'task_type': task_type,
                'sub_type': sub_type,
                'num_frames': num_frames,
                'correct_answer': correct_answer,
                'pred_answer': None,
                'correct': False,
                'gt_label': gt_label,
                'options': options,
                'response_text': '',
                'error': 'pose_count_mismatch',
            })
            continue

        # ---- 1. Render Goal Image (front view, annotated) ----
        with torch.no_grad():
            goal_img = renderer.render_front(goal_pos, goal_rot)
        goal_img_annotated = annotate_image(goal_img, "Goal Image")
        goal_b64 = encode_image_to_base64(goal_img_annotated)

        # ---- 2. Render frame observations (annotated Frame 0..N-1) ----
        frame_imgs: List[Image.Image] = []
        frame_b64: List[str] = []
        for i in range(num_frames):
            with torch.no_grad():
                img = renderer.render_front(positions[i], rotations[i])
            img_annotated = annotate_image(img, f"Frame {i}")
            frame_imgs.append(img_annotated)
            frame_b64.append(encode_image_to_base64(img_annotated))

        if save_images and images_dir:
            s_dir = os.path.join(images_dir, sample_id)
            os.makedirs(s_dir, exist_ok=True)
            goal_img_annotated.save(os.path.join(s_dir, "goal.jpg"))
            for i, img in enumerate(frame_imgs):
                img.save(os.path.join(s_dir, f"frame_{i}.jpg"))

        # ---- 3. Build prompt ----
        cache_key = (task_type, sub_type, num_frames, len(option_letters))
        if cache_key not in system_prompt_cache:
            system_prompt_cache[cache_key] = build_system_prompt(
                task_type=task_type,
                sub_type=sub_type,
                num_frames=num_frames,
                option_letters=option_letters,
                use_cot=use_cot,
            )
        system_prompt = system_prompt_cache[cache_key]

        user_prompt = build_user_prompt(
            task_type=task_type,
            sub_type=sub_type,
            goal_image_b64=goal_b64,
            frame_images_b64=frame_b64,
            options=options,
            option_letters=option_letters,
        )
        messages = system_prompt + user_prompt

        # ---- 4. Query VLM ----
        regex_key = (len(option_letters), use_cot)
        if regex_key not in guided_regex_cache:
            guided_regex_cache[regex_key] = _guided_regex(option_letters, use_cot)
            response_schema_cache[regex_key] = answer_schema(option_letters, use_cot=use_cot)
        guided_regex = guided_regex_cache[regex_key]
        response_schema = response_schema_cache[regex_key]

        pred_answer: Optional[str] = None
        response_text = ""
        error = None

        for attempt in range(max_retries):
            try:
                request_kwargs = {
                    "model": model_name,
                    "messages": sanitize_messages(messages, provider),
                }
                apply_structured_output(
                    request_kwargs,
                    provider,
                    use_guided_decoding=use_guided_decoding,
                    regex=guided_regex,
                    schema=response_schema,
                    schema_name="answer_response",
                )
                if temperature is not None:
                    request_kwargs["temperature"] = temperature

                if provider in {"openai", "gemini"}:
                    request_kwargs["reasoning_effort"] = "low"

                response = client.chat.completions.create(**request_kwargs)
                response_text = response.choices[0].message.content
                pred_answer = extract_answer(response_text, valid_letters)

                if pred_answer is not None:
                    break
                else:
                    if attempt < max_retries - 1:
                        time.sleep(0.5)
            except Exception as e:
                error = str(e)
                if attempt < max_retries - 1:
                    time.sleep(1.0)

        is_correct = (pred_answer == correct_answer) if pred_answer else False

        result = {
            'sample_id': sample_id,
            'global_id': sample.get('global_id', sample_idx),
            'source_scene': sample.get('source_scene', ''),
            'task_type': task_type,
            'sub_type': sub_type,
            'num_frames': num_frames,
            'correct_answer': correct_answer,
            'pred_answer': pred_answer,
            'correct': is_correct,
            'gt_label': gt_label,
            'options': options,
            'distances_to_goal': distances,
            'response_text': response_text,
        }
        if error:
            result['error'] = error

        all_results.append(result)

        # ---- 5. Visualization ----
        if vis_dir:
            vis_path = os.path.join(vis_dir, f"{sample_id}.jpg")
            try:
                visualize_distance_sample(
                    goal_image=goal_img_annotated,
                    frame_images=frame_imgs,
                    task_type=task_type,
                    sub_type=sub_type,
                    options=options,
                    option_letters=option_letters,
                    correct_answer=correct_answer,
                    pred_answer=pred_answer,
                    distances_to_goal=distances,
                    sample_id=sample_id,
                    save_path=vis_path,
                )
            except Exception as e:
                print(f"  [Vis warning] {sample_id}: {e}")

        # ---- 6. Progress log ----
        running_correct = sum(1 for r in all_results if r.get('correct', False))
        evaluated = len(all_results)
        print(f"  [{sample_idx + 1}/{len(samples)}] "
              f"Acc: {running_correct}/{evaluated} "
              f"({100 * running_correct / max(evaluated, 1):.2f}%)")

        if (sample_idx + 1) % 50 == 0:
            torch.cuda.empty_cache()

    metrics = compute_metrics(all_results)
    return all_results, metrics


# ============================================================
# Multi-scene helpers (mirrors eval_subtask_prediction_vlm.py)
# ============================================================

def sanitize_path_component(value: str) -> str:
    """Make a string safe as a single path component."""
    value = str(value or "unknown")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "unknown"


def infer_iteration_from_checkpoint(checkpoint_path: str) -> Optional[int]:
    """Infer iteration number from paths like .../point_cloud/iteration_40000."""
    if not checkpoint_path:
        return None
    match = re.search(r"iteration_(\d+)", checkpoint_path)
    if not match:
        return None
    return int(match.group(1))


def load_cfg_args(model_path: str) -> Optional[argparse.Namespace]:
    """Load cfg_args from a 3DGS model directory when available."""
    if not model_path:
        return None
    cfg_path = os.path.join(model_path, "cfg_args")
    if not os.path.exists(cfg_path):
        return None
    try:
        with open(cfg_path, "r") as f:
            cfg_text = f.read()
        return eval(cfg_text, {"Namespace": argparse.Namespace})
    except Exception as exc:
        print(f"[Warning] Failed to load cfg_args from {cfg_path}: {exc}")
        return None


def first_nonempty(values: List[Any]) -> Optional[Any]:
    for value in values:
        if value:
            return value
    return None


def group_samples_by_scene(samples: List[Dict]) -> Dict[str, List[Dict]]:
    """Group samples by source_scene (or fallback fields)."""
    grouped = defaultdict(list)
    for sample in samples:
        group_key = (
            sample.get("source_scene")
            or sample.get("model_path")
            or sample.get("gaussian_checkpoint")
            or "default_scene"
        )
        grouped[group_key].append(sample)
    return dict(grouped)


def build_scene_args(
    args: argparse.Namespace,
    scene_name: str,
    scene_samples: List[Dict],
) -> argparse.Namespace:
    """Build a per-scene args namespace for loading the correct 3DGS scene."""
    sample_model_paths = sorted({s.get("model_path", "") for s in scene_samples if s.get("model_path")})
    if len(sample_model_paths) > 1:
        print(f"[Warning] Scene {scene_name} has multiple model_path values; using {sample_model_paths[0]}")

    model_path = first_nonempty([
        sample_model_paths[0] if sample_model_paths else "",
        getattr(args, "model_path", ""),
    ])

    scene_args = copy.copy(args)
    cfg_args = load_cfg_args(model_path)
    if cfg_args is not None:
        for key, value in vars(cfg_args).items():
            setattr(scene_args, key, value)

    if model_path:
        scene_args.model_path = model_path

    data_root = getattr(args, "data_root", "")
    source_from_data_root = os.path.join(data_root, scene_name) if data_root and scene_name != "default_scene" else ""
    if source_from_data_root and os.path.isdir(source_from_data_root):
        scene_args.source_path = source_from_data_root
    elif getattr(args, "source_path", ""):
        scene_args.source_path = args.source_path

    if getattr(args, "iteration", -1) >= 0:
        scene_args.iteration = args.iteration
    else:
        inferred_iteration = first_nonempty([
            infer_iteration_from_checkpoint(s.get("gaussian_checkpoint", ""))
            for s in scene_samples
        ])
        scene_args.iteration = inferred_iteration if inferred_iteration is not None else args.iteration

    return scene_args


def load_scene_renderer(
    args: argparse.Namespace,
    model_params: ModelParams,
    pipeline_params: PipelineParams,
    scene_name: str,
    scene_samples: List[Dict],
) -> Tuple[SceneRenderer, Any, Any]:
    """Load a SceneRenderer for one scene/sample group."""
    scene_args = build_scene_args(args, scene_name, scene_samples)
    print(f"\nLoading 3DGS scene: {scene_name}")
    print(f"  source_path: {getattr(scene_args, 'source_path', '')}")
    print(f"  model_path:  {getattr(scene_args, 'model_path', '')}")
    print(f"  iteration:   {getattr(scene_args, 'iteration', -1)}")

    dataset = model_params.extract(scene_args)
    gaussians = GaussianModel(dataset)
    scene = Scene(
        dataset,
        gaussians,
        load_iteration=scene_args.iteration,
        shuffle=False,
        resolution_scales=dataset.resolution_scales,
        load_images=False,
    )
    gaussians.eval()

    bg_color = [1.0, 1.0, 1.0] if dataset.white_background else [0.0, 0.0, 0.0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    train_cameras = scene.getTrainCameras()
    if not train_cameras:
        raise RuntimeError(f"No train cameras found for scene {scene_name}")
    base_idx = min(max(args.init_viewpoint, 0), len(train_cameras) - 1)
    base_camera = train_cameras[base_idx]

    renderer = SceneRenderer(
        gaussians=gaussians,
        pipeline=pipeline_params.extract(scene_args),
        background=background,
        base_camera=base_camera,
        ape_code=args.ape,
        face_size=args.face_size,
    )
    return renderer, scene, gaussians


# ============================================================
# Entry Point
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate VLM distance perception on sub-task samples"
    )

    # Model / Scene arguments
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--ape", default=-1000, type=int)

    # Evaluation arguments
    parser.add_argument("--samples_json", type=str, required=True,
                        help="Path to distance_samples JSON file")
    parser.add_argument("--output_dir", type=str, default="outputs_subtask/distance",
                        help="Directory for evaluation results")
    parser.add_argument("--data_root", type=str, default="data",
                        help="Root directory for scene source data; uses <data_root>/<source_scene> in batch mode")
    parser.add_argument("--task_type", type=str, default="all",
                        choices=["all", "trend", "selection"],
                        help="Only evaluate samples of this task_type")
    parser.add_argument("--sub_type", type=str, default="all",
                        choices=["all", "closest", "farthest"],
                        help="Only evaluate selection samples with this sub_type "
                             "(ignored unless task_type ∈ {all, selection})")
    parser.add_argument("--num_frames", type=int, default=-1,
                        help="Only evaluate samples with this num_frames (-1 = all)")
    parser.add_argument("--use_cot", action="store_true", default=True,
                        help="Use chain-of-thought reasoning")
    parser.add_argument("--no_cot", action="store_true",
                        help="Disable chain-of-thought reasoning")
    parser.add_argument("--use_guided_decoding", action="store_true", default=True,
                        help="Use guided (regex-constrained) decoding")
    parser.add_argument("--no_guided_decoding", action="store_true",
                        help="Disable guided decoding")
    parser.add_argument("--save_images", action="store_true",
                        help="Save all rendered images for debugging")
    parser.add_argument("--save_vis", action="store_true", default=True,
                        help="Save annotated visualizations")
    parser.add_argument("--no_vis", action="store_true",
                        help="Disable visualization saving")
    parser.add_argument("--max_samples", type=int, default=-1,
                        help="Max samples to evaluate (-1 = all)")
    parser.add_argument("--init_viewpoint", default=500, type=int,
                        help="Base camera viewpoint index")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--face_size", type=int, default=256,
                        help="Rendered face size in pixels (default: 256)")

    # API
    parser.add_argument("--api_key", type=str, default=None,
                       help="API key. Falls back to OPENAI_API_KEY / GEMINI_API_KEY env vars by provider.")
    parser.add_argument("--base_url", type=str, default=None,
                       help="API base URL. Defaults to provider-specific URL (vLLM: http://localhost:8010/v1).")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3.5-27B")
    parser.add_argument("--provider", type=str, default=None, choices=["vllm", "openai", "gemini"],
                       help="Override the auto-detected provider.")
    parser.add_argument("--temperature", type=float, default=None)

    try:
        args = get_combined_args(parser)
    except FileNotFoundError:
        # Batch evaluation infers model_path from samples_json, so -m is optional.
        args = parser.parse_args()

    use_cot = not args.no_cot
    use_guided_decoding = not args.no_guided_decoding
    save_vis = not args.no_vis

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- Load samples ----
    print(f"Loading samples from {args.samples_json}")
    with open(args.samples_json, 'r') as f:
        samples_data = json.load(f)

    if isinstance(samples_data, list):
        samples = samples_data
    else:
        samples = samples_data['samples']

    if args.task_type != "all":
        samples = [s for s in samples if s.get('task_type') == args.task_type]
        print(f"Filtered to task_type={args.task_type}: {len(samples)} samples")

    if args.sub_type != "all":
        samples = [
            s for s in samples
            if s.get('task_type') != 'selection' or s.get('sub_type') == args.sub_type
        ]
        print(f"Filtered selection sub_type={args.sub_type}: {len(samples)} samples")

    if args.num_frames > 0:
        samples = [s for s in samples
                   if s.get('num_frames', len(s.get('positions', []))) == args.num_frames]
        print(f"Filtered num_frames={args.num_frames}: {len(samples)} samples")

    print(f"Loaded {len(samples)} samples")

    if args.max_samples > 0:
        samples = samples[:args.max_samples]
        print(f"Capped to {len(samples)} samples")

    if not samples:
        print("[Error] No samples found.")
        return

    # ---- OpenAI-compatible client (provider-aware) ----
    client, provider, resolved_base_url = make_client(
        model_name=args.model_name,
        provider=args.provider,
        api_key=args.api_key,
        base_url=args.base_url,
    )

    model_output_name = sanitize_path_component(args.model_name)
    args.output_dir = os.path.join(args.output_dir, model_output_name)

    print(f"\nStarting evaluation:")
    print(f"  View:               front")
    print(f"  CoT:                {use_cot}")
    print(f"  Guided decoding:    {use_guided_decoding}")
    print(f"  task_type filter:   {args.task_type}")
    print(f"  sub_type filter:    {args.sub_type}")
    print(f"  num_frames filter:  {args.num_frames if args.num_frames > 0 else 'all'}")
    print(f"  Total samples:      {len(samples)}")
    print(f"  Model:              {args.model_name}")
    print(f"  Provider:           {provider}")
    print(f"  Base URL:           {resolved_base_url}")
    print(f"  Face size:          {args.face_size}")
    print(f"  Save vis:           {save_vis}")
    print()

    scene_groups = group_samples_by_scene(samples)
    print(f"Evaluating {len(scene_groups)} scene group(s): {', '.join(scene_groups.keys())}")

    all_results: List[Dict] = []
    metrics_by_scene: Dict[str, Dict] = {}
    reports_by_scene: Dict[str, str] = {}

    for scene_name, scene_samples in scene_groups.items():
        scene_output_dir = os.path.join(args.output_dir, sanitize_path_component(scene_name))
        renderer = None
        scene = None
        gaussians = None
        try:
            renderer, scene, gaussians = load_scene_renderer(
                args=args,
                model_params=model,
                pipeline_params=pipeline,
                scene_name=scene_name,
                scene_samples=scene_samples,
            )

            print(f"Evaluating scene {scene_name}: {len(scene_samples)} samples")
            with torch.no_grad():
                scene_results, scene_metrics = evaluate_samples(
                    samples=scene_samples,
                    renderer=renderer,
                    client=client,
                    model_name=args.model_name,
                    temperature=args.temperature,
                    use_cot=use_cot,
                    use_guided_decoding=use_guided_decoding,
                    output_dir=scene_output_dir,
                    save_images=args.save_images,
                    save_vis=save_vis,
                    provider=provider,
                )

            all_results.extend(scene_results)
            metrics_by_scene[scene_name] = scene_metrics
            reports_by_scene[scene_name] = format_metrics_report(scene_metrics)
        finally:
            del renderer
            del scene
            del gaussians
            torch.cuda.empty_cache()
            gc.collect()

    metrics = compute_metrics(all_results)

    report_sections = [format_metrics_report(metrics)]
    if metrics_by_scene:
        for scene_name in sorted(metrics_by_scene):
            report_sections.append(f"\n\nSCENE: {scene_name}\n{reports_by_scene[scene_name]}")
    report = "\n".join(report_sections)
    print(report)

    # ---- Save results ----
    os.makedirs(args.output_dir, exist_ok=True)

    results_path = os.path.join(args.output_dir, "results.json")
    with open(results_path, 'w') as f:
        json.dump({
            'config': {
                'samples_json': args.samples_json,
                'model_name': args.model_name,
                'data_root': args.data_root,
                'task_type_filter': args.task_type,
                'sub_type_filter': args.sub_type,
                'num_frames_filter': args.num_frames,
                'view': 'front',
                'use_cot': use_cot,
                'use_guided_decoding': use_guided_decoding,
                'face_size': args.face_size,
            },
            'results': all_results,
        }, f, indent=2)
    print(f"Per-sample results saved to {results_path}")

    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump({
            'overall': metrics,
            'by_scene': metrics_by_scene,
        }, f, indent=2)
    print(f"Metrics saved to {metrics_path}")

    report_path = os.path.join(args.output_dir, "report.txt")
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Report saved to {report_path}")

    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
