#!/usr/bin/env python3
"""
Evaluate VLM observation-prediction ability on sub-task samples.

Given collected prediction samples (start pose, action sequence, 4 option poses),
render front-view images from the 3DGS scene, present the starting observation
and action sequence to the VLM with four candidate outcome images (A/B/C/D),
and ask it to pick which image would result from executing the actions.

This evaluates the VLM's implicit world model / spatial reasoning — can it
mentally simulate the effect of a sequence of actions?

Samples are batched per source scene; the corresponding 3DGS scene is loaded
on demand, evaluated, then released. Metrics are reported overall and per scene.

Usage:
    python scripts/eval_subtask_prediction_vlm.py \
        --samples_json eval/subtask_prediction_samples.json \
        --output_dir outputs_subtask/prediction \
        --base_url http://localhost:8010/v1 \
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

VALID_ANSWERS = {'A', 'B', 'C', 'D'}

ACTION_DESCRIPTIONS = {
    'W': 'Move forward 1 meter',
    'S': 'Move backward 1 meter',
    'A': 'Turn left 45 degrees',
    'D': 'Turn right 45 degrees',
    'Q': 'Turn left 15 degrees',
    'E': 'Turn right 15 degrees',
}

DISTRACTOR_TYPES = ['gt', 'action_perturbation', 'nearby_rollout', 'random_actions', 'fallback_random']

# Guided decoding regex for prediction task
# {"Thought": "...", "Answer": "A"}
GUIDED_PREDICTION_REGEX = r'\{"Thought":\s*"[^"]*",\s*"Answer":\s*"[ABCD]"\}'
# Simpler version without thought
GUIDED_PREDICTION_SIMPLE_REGEX = r'\{"Answer":\s*"[ABCD]"\}'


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
            image_name="eval_prediction",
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
    """Encode a PIL Image to base64 string."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def annotate_image(img: Image.Image, label: str, label_bar_h: int = 32) -> Image.Image:
    """
    Draw a label bar at the top of the image without changing size/resolution.
    """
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

def build_system_prompt(num_actions: int, use_cot: bool = True) -> List[dict]:
    """Build the system prompt for the observation-prediction evaluation."""

    action_space_text = "\n".join(
        [f"- '{k}': {v}" for k, v in ACTION_DESCRIPTIONS.items()]
    )

    task_description = (
        "**Task – Observation Prediction:**\n"
        "You are an expert spatial-reasoning agent navigating in a 3D environment.\n"
        "You will be given:\n"
        "  1. A **starting observation** (front view) captured at the current position.\n"
        f"  2. An **action sequence** of {num_actions} action(s) to be executed from that position.\n"
        "  3. **Four candidate observation images** labeled **A**, **B**, **C**, **D**.\n\n"
        "Your task is to determine which candidate image (A/B/C/D) would be observed "
        "**after executing the given action sequence** from the starting position.\n"
        "Only **one** candidate is correct — the other three are distractors.\n"
    )

    observation_format = (
        "**Observation Format:**\n"
        "All images are front-view renderings looking straight ahead from the camera. "
        "Each image is annotated at the top with its label (Start, A, B, C, or D).\n"
    )

    # reasoning_guidelines = (
    #     "**Reasoning Guidelines:**\n"
    #     "1. **Action Semantics**: Understand what each action does.\n"
    #     f"{action_space_text}\n"
    #     "2. **Spatial Simulation**: Mentally execute the action sequence starting from the current observation.\n"
    #     "   - **Translation** (W/S): Moving forward makes objects appear closer/larger; backward makes them farther/smaller.\n"
    #     "   - **Rotation** (A/D/Q/E): Turning changes which part of the scene is in front of you. "
    #     "A left turn makes objects that were on your left appear in front; objects in front shift to the right. Vice versa for right turns.\n"
    #     "   - **Magnitude**: W/S move by 1 meter. A/D rotate by 45°. Q/E rotate by 15°.\n"
    #     "3. **Candidate Comparison**: After mentally simulating the actions, compare the expected outcome "
    #     "with each candidate image. Look for consistent spatial relationships: "
    #     "is the correct building/object in the expected position? Does the perspective shift match?\n"
    #     "4. **Elimination**: Rule out candidates that clearly don't match. Distractors may show the same "
    #     "scene but from a wrong angle, the opposite direction, or a different position.\n"
    # )

    if use_cot:
        response_format = (
            "**Response Format (STRICT JSON):**\n"
            'You MUST respond with ONLY a valid JSON object in EXACTLY this format:\n'
            '{"Thought": "your detailed reasoning here", "Answer": "A"}\n'
            "- 'Thought': Your step-by-step spatial reasoning (escape quotes with backslash).\n"
            "- 'Answer': Exactly one letter — A, B, C, or D.\n"
            "- Do NOT add any text before or after the JSON object.\n"
        )
    else:
        response_format = (
            "**Response Format (STRICT JSON):**\n"
            'You MUST respond with ONLY a valid JSON object in EXACTLY this format:\n'
            '{"Answer": "A"}\n'
            "- 'Answer': Exactly one letter — A, B, C, or D.\n"
            "- Do NOT add any text before or after the JSON object.\n"
        )

    system_text = (
        f"{task_description}\n"
        f"**Available Actions:**\n{action_space_text}\n\n"
        f"{observation_format}\n"
        # f"{reasoning_guidelines}\n"
        f"{response_format}"
    )

    return [{"role": "system", "content": [{"type": "text", "text": system_text}]}]


def build_user_prompt(
    start_image_b64: str,
    action_sequence: List[str],
    option_images_b64: Dict[str, str],
) -> List[dict]:
    """
    Build the user message with the (annotated) starting observation, the action
    sequence, and the four (annotated) candidate images.
    """
    content: List[dict] = []

    content.append({
        "type": "text",
        "text": "**Starting Observation** (your current front view before taking any action):"
    })
    content.append({
        "type": "image_url",
        "image_url": {
            "url": f"data:image/jpeg;base64,{start_image_b64}",
            "detail": "high",
            "name": "start_front",
        },
    })

    num_actions = len(action_sequence)
    actions_text_parts = []
    for i, act in enumerate(action_sequence):
        desc = ACTION_DESCRIPTIONS.get(act, act)
        actions_text_parts.append(f"  Step {i + 1}: **{act}** — {desc}")
    actions_block = "\n".join(actions_text_parts)

    content.append({
        "type": "text",
        "text": (
            f"\n**Action Sequence** ({num_actions} action{'s' if num_actions > 1 else ''} "
            f"to execute from the starting position):\n{actions_block}\n"
        ),
    })

    content.append({
        "type": "text",
        "text": (
            "\n**Candidate Observations** — which image would you see "
            "after executing the action sequence above?\n"
        ),
    })

    for label in ['A', 'B', 'C', 'D']:
        if label in option_images_b64:
            content.append({"type": "text", "text": f"Option **{label}**:"})
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{option_images_b64[label]}",
                    "detail": "high",
                    "name": f"option_{label}",
                },
            })

    content.append({
        "type": "text",
        "text": (
            "\nBased on the starting observation and the action sequence, "
            "select the candidate (A, B, C, or D) that best matches the expected "
            "observation after executing all the actions.\n"
            "**IMPORTANT: Respond with ONLY a valid JSON object, no other text.**"
        ),
    })

    return [{"role": "user", "content": content}]


# ============================================================
# Response Parsing
# ============================================================

def extract_answer(llm_output: str) -> Optional[str]:
    """
    Extract the predicted answer (A/B/C/D) from VLM output.
    Tries JSON parse first, then regex fallback.
    """
    llm_output = llm_output.strip()

    # Strategy 1: Direct JSON parse
    try:
        data = json.loads(llm_output)
        ans = data.get("Answer", data.get("answer", "")).strip().upper()
        if ans in VALID_ANSWERS:
            return ans
    except (json.JSONDecodeError, TypeError, AttributeError):
        pass

    # Strategy 2: Find JSON in output
    json_match = re.search(r'\{[^{}]*"Answer"[^{}]*\}', llm_output, re.DOTALL | re.IGNORECASE)
    if json_match:
        try:
            data = json.loads(json_match.group())
            ans = data.get("Answer", data.get("answer", "")).strip().upper()
            if ans in VALID_ANSWERS:
                return ans
        except (json.JSONDecodeError, TypeError, AttributeError):
            pass

    # Strategy 3: Regex for Answer field
    m = re.search(r'"Answer"\s*:\s*"([ABCD])"', llm_output, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    # Strategy 4: Bare letter after "Answer" keyword
    m = re.search(r'[Aa]nswer[:\s]+([ABCD])(?:[^A-Za-z]|$)', llm_output)
    if m:
        return m.group(1).upper()

    return None


# ============================================================
# Visualization
# ============================================================

def visualize_prediction_sample(
    start_image: Image.Image,
    option_images: Dict[str, Image.Image],
    action_sequence: List[str],
    correct_answer: str,
    pred_answer: Optional[str],
    sample_id: str,
    save_path: str,
    cell_size: int = 256,
) -> None:
    """Create an annotated visualization for one prediction sample."""
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        font_large = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except (IOError, OSError):
        font = ImageFont.load_default()
        font_large = font

    title_h = 32
    label_h = 28
    # Layout: [start] | [A] [B] [C] [D]
    n_cols = 5
    canvas_w = n_cols * cell_size
    canvas_h = title_h + label_h + cell_size + label_h

    canvas = Image.new('RGB', (canvas_w, canvas_h), color=(30, 30, 30))
    draw = ImageDraw.Draw(canvas)

    is_correct = (pred_answer == correct_answer) if pred_answer else False
    title_color = (100, 255, 100) if is_correct else (255, 100, 100)
    actions_str = ",".join(action_sequence)
    title = f"{sample_id}  |  Actions: [{actions_str}]  |  GT: {correct_answer}  Pred: {pred_answer or '?'}"
    draw.text((8, 6), title, fill=title_color, font=font)

    y_label_top = title_h
    y_img = title_h + label_h
    y_label_bot = y_img + cell_size

    img = start_image.resize((cell_size, cell_size), Image.LANCZOS)
    canvas.paste(img, (0, y_img))
    draw.text((4, y_label_top + 4), "Start", fill=(200, 200, 200), font=font_large)

    for i, label in enumerate(['A', 'B', 'C', 'D']):
        x = (i + 1) * cell_size
        if label in option_images:
            img = option_images[label].resize((cell_size, cell_size), Image.LANCZOS)
            canvas.paste(img, (x, y_img))

        if label == correct_answer:
            lbl_color = (100, 255, 100)
        elif label == pred_answer:
            lbl_color = (255, 100, 100)
        else:
            lbl_color = (180, 180, 180)
        draw.text((x + 4, y_label_top + 4), f"Option {label}", fill=lbl_color, font=font_large)

        if label == correct_answer:
            for t in range(3):
                draw.rectangle([x + t, y_img + t, x + cell_size - 1 - t, y_img + cell_size - 1 - t],
                               outline=(0, 255, 0))
        if label == pred_answer and label != correct_answer:
            for t in range(3):
                draw.rectangle([x + t, y_img + t, x + cell_size - 1 - t, y_img + cell_size - 1 - t],
                               outline=(255, 0, 0))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path, quality=92)


# ============================================================
# Metrics
# ============================================================

def compute_metrics(all_results: List[Dict]) -> Dict[str, Any]:
    """Compute comprehensive evaluation metrics for the prediction task."""
    total = len(all_results)
    correct = sum(1 for r in all_results if r.get('correct', False))
    parse_failures = sum(1 for r in all_results if r.get('pred_answer') is None)

    per_label_total = Counter()
    per_label_correct = Counter()
    for r in all_results:
        gt = r['correct_answer']
        per_label_total[gt] += 1
        if r.get('correct', False):
            per_label_correct[gt] += 1

    per_action_total = Counter()
    per_action_correct = Counter()
    for r in all_results:
        key = ",".join(r.get('action_sequence', []))
        per_action_total[key] += 1
        if r.get('correct', False):
            per_action_correct[key] += 1

    per_num_actions_total = Counter()
    per_num_actions_correct = Counter()
    for r in all_results:
        n = r.get('num_actions', len(r.get('action_sequence', [])))
        per_num_actions_total[n] += 1
        if r.get('correct', False):
            per_num_actions_correct[n] += 1

    # Per-distractor-type analysis: among all options shown, which distractor
    # type was chosen most frequently?
    distractor_chosen = Counter()
    distractor_available = Counter()
    for r in all_results:
        options = r.get('options', {})
        for lbl, opt in options.items():
            dt = opt.get('distractor_type', 'unknown')
            if dt != 'gt':
                distractor_available[dt] += 1
                if r.get('pred_answer') == lbl:
                    distractor_chosen[dt] += 1

    confusion = {gt: {pred: 0 for pred in ['A', 'B', 'C', 'D', 'None']}
                 for gt in ['A', 'B', 'C', 'D']}
    for r in all_results:
        gt = r['correct_answer']
        pred = r.get('pred_answer') or 'None'
        if gt in confusion:
            confusion[gt][pred] += 1

    metrics = {
        'total_samples': total,
        'correct': correct,
        'accuracy': correct / max(total, 1),
        'parse_failures': parse_failures,
        'parse_success_rate': 1.0 - parse_failures / max(total, 1),
        'random_baseline': 0.25,
        'per_gt_label_accuracy': {
            lbl: per_label_correct[lbl] / max(per_label_total[lbl], 1)
            for lbl in sorted(per_label_total)
        },
        'per_gt_label_count': dict(per_label_total),
        'per_action_seq_accuracy': {
            k: per_action_correct[k] / max(per_action_total[k], 1)
            for k in sorted(per_action_total)
        },
        'per_action_seq_count': dict(per_action_total),
        'per_num_actions_accuracy': {
            str(n): per_num_actions_correct[n] / max(per_num_actions_total[n], 1)
            for n in sorted(per_num_actions_total)
        },
        'per_num_actions_count': {str(n): c for n, c in per_num_actions_total.items()},
        'distractor_confusion': {
            dt: distractor_chosen[dt] / max(distractor_available[dt], 1)
            for dt in sorted(distractor_available)
        },
        'distractor_chosen_count': dict(distractor_chosen),
        'distractor_available_count': dict(distractor_available),
        'confusion_matrix': confusion,
    }
    return metrics


def format_metrics_report(metrics: Dict) -> str:
    """Format metrics into a human-readable report."""
    lines = []
    lines.append("=" * 60)
    lines.append("OBSERVATION PREDICTION EVALUATION RESULTS")
    lines.append("=" * 60)

    lines.append(f"\nTotal samples:          {metrics['total_samples']}")
    lines.append(f"Correct:                {metrics['correct']}")
    lines.append(f"Accuracy:               {metrics['accuracy']:.4f}")
    lines.append(f"Random baseline:        {metrics['random_baseline']:.4f}")
    lines.append(f"Parse failures:         {metrics['parse_failures']}")
    lines.append(f"Parse success rate:     {metrics['parse_success_rate']:.4f}")

    lines.append(f"\n--- Per GT-Label Accuracy ---")
    for lbl in sorted(metrics.get('per_gt_label_accuracy', {})):
        acc = metrics['per_gt_label_accuracy'][lbl]
        cnt = metrics['per_gt_label_count'].get(lbl, 0)
        lines.append(f"  {lbl}: {acc:.4f}  (n={cnt})")

    if metrics.get('per_num_actions_accuracy'):
        lines.append(f"\n--- Per Num-Actions Accuracy ---")
        for n in sorted(metrics['per_num_actions_accuracy'].keys(), key=int):
            acc = metrics['per_num_actions_accuracy'][n]
            cnt = metrics['per_num_actions_count'].get(n, 0)
            lines.append(f"  {n} actions: {acc:.4f}  (n={cnt})")

    lines.append(f"\n--- Per Action-Sequence Accuracy ---")
    for seq_str in sorted(metrics.get('per_action_seq_accuracy', {})):
        acc = metrics['per_action_seq_accuracy'][seq_str]
        cnt = metrics['per_action_seq_count'].get(seq_str, 0)
        lines.append(f"  [{seq_str:10s}]: {acc:.4f}  (n={cnt})")

    lines.append(f"\n--- Distractor Confusion (rate chosen when present) ---")
    for dt in sorted(metrics.get('distractor_confusion', {})):
        rate = metrics['distractor_confusion'][dt]
        chosen = metrics['distractor_chosen_count'].get(dt, 0)
        avail  = metrics['distractor_available_count'].get(dt, 0)
        lines.append(f"  {dt:25s}: {rate:.4f}  ({chosen}/{avail})")

    lines.append(f"\n--- Confusion Matrix (rows = GT label, cols = Predicted) ---")
    labels = ['A', 'B', 'C', 'D', 'None']
    header = "      " + "  ".join([f"{l:>5s}" for l in labels])
    lines.append(header)
    for gt in ['A', 'B', 'C', 'D']:
        if gt in metrics.get('confusion_matrix', {}):
            row = metrics['confusion_matrix'][gt]
            vals = "  ".join([f"{row.get(p, 0):>5d}" for p in labels])
            lines.append(f"  {gt}:  {vals}")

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
    """
    Run prediction evaluation on all samples for a single scene/renderer.

    For each sample:
      1. Render annotated front-view starting observation
      2. Render annotated front-view for each of the 4 option poses
      3. Build prompt and query VLM
      4. Parse answer, record result
    """
    system_prompt_cache: Dict[int, List[dict]] = {}
    guided_regex = GUIDED_PREDICTION_REGEX if use_cot else GUIDED_PREDICTION_SIMPLE_REGEX
    response_schema = answer_schema(["A", "B", "C", "D"], use_cot=use_cot)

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

    for sample_idx, sample in enumerate(tqdm(samples, desc="Evaluating predictions")):
        sample_id      = sample.get('sample_id', f"sample_{sample.get('global_id', sample_idx)}")
        start_pos      = sample['start_position']
        start_rot      = sample['start_rotation']
        action_seq     = sample['action_sequence']
        correct_answer = sample['correct_answer']
        options        = sample['options']
        num_actions    = sample.get('num_actions', len(action_seq))

        # ---- 1. Render starting observation (front view, annotated) ----
        with torch.no_grad():
            start_img = renderer.render_front(start_pos, start_rot)
        start_img_annotated = annotate_image(start_img, "Start")
        start_b64 = encode_image_to_base64(start_img_annotated)

        # ---- 2. Render option front views (annotated A/B/C/D) ----
        option_b64: Dict[str, str] = {}
        option_pil: Dict[str, Image.Image] = {}
        for label in ['A', 'B', 'C', 'D']:
            opt = options[label]
            with torch.no_grad():
                opt_img = renderer.render_front(opt['position'], opt['rotation'])
            opt_img_annotated = annotate_image(opt_img, "Option " + label)
            option_pil[label] = opt_img_annotated
            option_b64[label] = encode_image_to_base64(opt_img_annotated)

        if save_images and images_dir:
            s_dir = os.path.join(images_dir, sample_id)
            os.makedirs(s_dir, exist_ok=True)
            start_img_annotated.save(os.path.join(s_dir, "start.jpg"))
            for label, img in option_pil.items():
                img.save(os.path.join(s_dir, f"option_{label}.jpg"))

        # ---- 3. Build prompt ----
        if num_actions not in system_prompt_cache:
            system_prompt_cache[num_actions] = build_system_prompt(
                num_actions=num_actions, use_cot=use_cot,
            )
        system_prompt = system_prompt_cache[num_actions]

        user_prompt = build_user_prompt(
            start_image_b64=start_b64,
            action_sequence=action_seq,
            option_images_b64=option_b64,
        )
        messages = system_prompt + user_prompt

        # ---- 4. Query VLM ----
        pred_answer = None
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
                pred_answer = extract_answer(response_text)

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
            'global_id': sample.get('global_id', sample_idx),
            'source_scene': sample.get('source_scene', ''),
            'num_actions': num_actions,
            'action_sequence': action_seq,
            'correct_answer': correct_answer,
            'pred_answer': pred_answer,
            'correct': is_correct,
            'response_text': response_text,
            'options': {k: {k2: v2 for k2, v2 in v.items() if k2 not in ('position', 'rotation')} for k, v in options.items()},
        }
        if error:
            result['error'] = error

        all_results.append(result)

        # ---- 5. Visualization ----
        if vis_dir:
            vis_path = os.path.join(vis_dir, f"{sample_id}.jpg")
            try:
                visualize_prediction_sample(
                    start_image=start_img_annotated,
                    option_images=option_pil,
                    action_sequence=action_seq,
                    correct_answer=correct_answer,
                    pred_answer=pred_answer,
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
# Multi-scene helpers (mirrors eval_subtask_action_vlm.py)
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
        description="Evaluate VLM observation-prediction on sub-task samples"
    )

    # Model / Scene arguments
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--ape", default=-1000, type=int)

    # Evaluation arguments
    parser.add_argument("--samples_json", type=str, required=True,
                        help="Path to prediction_samples JSON file")
    parser.add_argument("--output_dir", type=str, default="outputs_subtask/prediction",
                        help="Directory for evaluation results")
    parser.add_argument("--data_root", type=str, default="data",
                        help="Root directory for scene source data; uses <data_root>/<source_scene> in batch mode")
    parser.add_argument("--num_actions", type=int, default=-1,
                        help="Only evaluate samples with this num_actions (-1 = all)")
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
        # metadata = {}
    else:
        samples = samples_data['samples']
        # metadata = samples_data.get('metadata', {})

    if args.num_actions > 0:
        samples = [s for s in samples if s.get('num_actions', len(s.get('action_sequence', []))) == args.num_actions]
        print(f"Loaded {len(samples)} samples with num_actions == {args.num_actions}")
    else:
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
    print(f"  num_actions filter: {args.num_actions if args.num_actions > 0 else 'all'}")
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
                'num_actions_filter': args.num_actions,
                'view': 'front',
                'use_cot': use_cot,
                'use_guided_decoding': use_guided_decoding,
                'face_size': args.face_size,
            },
            # 'metadata': metadata,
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
