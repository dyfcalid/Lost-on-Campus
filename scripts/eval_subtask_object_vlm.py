#!/usr/bin/env python3
"""
Evaluate VLM on object spatial-temporal reasoning sequence QA samples.

Given collected object QA samples (sequence poses + first-frame bbox annotation +
multiple-choice question), this script renders sequence front-view images from a
3DGS scene, asks the VLM to answer the MCQ, and computes evaluation metrics.

Samples are batched per source scene; the corresponding 3DGS scene is loaded on
demand, evaluated, then released. Metrics are reported overall and per scene.

Usage (batch mode, recommended):
    python scripts/eval_subtask_object_vlm.py \
        --samples_json eval/subtask_object_samples.json \
        --output_dir outputs_subtask/object \
        --data_root data \
        --base_url http://localhost:8010/v1 \
        --model_name Qwen/Qwen3.5-27B

Usage (single-scene mode, explicit -s/-m):
    python scripts/eval_subtask_object_vlm.py \
        -s data/24_Clark -m outputs/24_Clark \
        --iteration 40000 \
        --samples_json eval/subtask_object_samples.json \
        --output_dir outputs_subtask/object \
        --base_url http://localhost:8010/v1 \
        --model_name Qwen/Qwen3.5-27B
"""

import os
import sys
import io
import gc
import re
import json
import time
import random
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

VALID_ANSWERS = {"A", "B", "C", "D"}

GUIDED_OBJECT_REGEX = r'\{"Thought":\s*"[^"]*",\s*"Answer":\s*"[ABCD]"\}'
GUIDED_OBJECT_SIMPLE_REGEX = r'\{"Answer":\s*"[ABCD]"\}'


# ============================================================
# Rendering (front view only)
# ============================================================

class SceneRenderer:
    """Renders front-view observations from a 3DGS scene at given poses."""

    def __init__(
        self,
        gaussians,
        pipeline,
        background,
        base_camera,
        ape_code: int = -1000,
        face_size: int = 512,
    ) -> None:
        self.gaussians = gaussians
        self.pipeline = pipeline
        self.background = background
        self.base_camera = base_camera
        self.ape_code = ape_code
        self.face_size = face_size

    def make_camera_from_pose(self, position, rotation) -> Camera:
        """Create a Camera object from world-space position and Rwc rotation matrix."""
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
            image_name="eval_object",
            resolution_scale=1.0,
            uid=999,
            trans=getattr(self.base_camera, "trans", np.array([0.0, 0.0, 0.0])),
            scale=float(getattr(self.base_camera, "scale", 1.0)),
        )
        cam.camera_center = torch.tensor(C, dtype=torch.float32).cuda()
        return cam

    def render_front(self, position, rotation) -> Image.Image:
        """Render front-view image for one pose and return a PIL Image."""
        cam = self.make_camera_from_pose(position, rotation)
        faces = make_cubemap_from_base_orientation(cam, face_size=self.face_size, use_base_as="F")
        face_cam = faces["F"]

        xyzs, vertices, normals, colors, geovalues, visible_mask = \
            self.gaussians.generate_neural_gaussians(face_cam, ape_code=self.ape_code, scaling_modifier=1.0)
        render_pkg = render(
            face_cam,
            (xyzs, vertices, normals, colors, geovalues, visible_mask),
            self.pipeline,
            self.background,
        )
        image = torch.clamp(render_pkg["render"], 0.0, 1.0)
        img_np = (image.permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
        return Image.fromarray(img_np)


# ============================================================
# Image helpers
# ============================================================

def encode_image_to_base64(image: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def normalize_options(qa: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize QA options to a sorted list by option id (A-D)."""
    opts = qa.get("options", [])

    if isinstance(opts, dict):
        normalized = []
        for key in sorted(opts.keys()):
            val = opts[key]
            if isinstance(val, dict):
                normalized.append(
                    {
                        "id": key,
                        "label": val.get("label", key),
                        "text": val.get("text", ""),
                    }
                )
            else:
                normalized.append({"id": key, "label": key, "text": str(val)})
        return normalized

    if isinstance(opts, list):
        normalized = []
        for item in opts:
            if not isinstance(item, dict):
                continue
            oid = str(item.get("id", "")).upper()
            if oid not in VALID_ANSWERS:
                continue
            normalized.append(
                {
                    "id": oid,
                    "label": item.get("label", oid),
                    "text": item.get("text", ""),
                }
            )
        normalized.sort(key=lambda x: x["id"])
        return normalized

    return []


def clip_bbox_xyxy(bbox: List[float], width: int, height: int) -> Optional[List[int]]:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None

    x1, y1, x2, y2 = bbox
    x1 = int(round(float(x1)))
    y1 = int(round(float(y1)))
    x2 = int(round(float(x2)))
    y2 = int(round(float(y2)))

    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width - 1, x2))
    y2 = max(0, min(height - 1, y2))

    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def scale_bbox_to_render(
    bbox: List[float],
    src_size: Tuple[int, int],
    dst_size: Tuple[int, int],
) -> Optional[List[int]]:
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    if src_w <= 0 or src_h <= 0:
        return clip_bbox_xyxy(bbox, dst_w, dst_h)

    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)
    scaled = [bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy]
    return clip_bbox_xyxy(scaled, dst_w, dst_h)


def draw_target_bbox(
    image: Image.Image,
    bbox: List[int],
    tag: str,
    color: Tuple[int, int, int] = (255, 64, 64),
) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except (IOError, OSError):
        font = ImageFont.load_default()

    x1, y1, x2, y2 = bbox
    for t in range(3):
        draw.rectangle([x1 + t, y1 + t, x2 - t, y2 - t], outline=color)

    label = f"target: {tag}"
    tw, th = draw.textbbox((0, 0), label, font=font)[2:]
    box_y1 = max(0, y1 - th - 8)
    box_y2 = box_y1 + th + 6
    box_x2 = min(out.width - 1, x1 + tw + 8)
    draw.rectangle([x1, box_y1, box_x2, box_y2], fill=color)
    draw.text((x1 + 4, box_y1 + 3), label, fill=(255, 255, 255), font=font)

    return out


# ============================================================
# Prompt Building
# ============================================================

def build_system_prompt(use_cot: bool = True) -> List[dict]:
    """Build system prompt for object-sequence QA."""

    task_desc = (
        "Task: You are given a short sequence of front-view observations from a navigation rollout. "
        "The first frame includes a highlighted target object (bounding box). "
        "Answer one multiple-choice question about how the target object changes relative to the camera."
    )

    reasoning = (
        "Reasoning Guidance:\n"
        "1. Track the highlighted target object from frame 0 across the sequence.\n"
        "2. Judge the object's camera-centric relative change (left/right/front/back/near/far), not the camera's ego-motion commands.\n"
        "3. If the object leaves the image, infer its likely 3D relative side from previous trend and geometry.\n"
        "4. For motion questions, describe how the object's relative state changes over time (trend), not only the final visibility state.\n"
        "5. Choose exactly one option from A/B/C/D."
    )

    if use_cot:
        response_format = (
            "Response Format (STRICT JSON):\n"
            "You MUST output ONLY a valid JSON object in exactly this format:\n"
            '{"Thought": "your concise reasoning", "Answer": "A"}\n'
            "- Answer must be one of A, B, C, D."
        )
    else:
        response_format = (
            "Response Format (STRICT JSON):\n"
            "You MUST output ONLY a valid JSON object in exactly this format:\n"
            '{"Answer": "A"}\n'
            "- Answer must be one of A, B, C, D."
        )

    system_text = f"{task_desc}\n\n{reasoning}\n\n{response_format}"

    return [{"role": "system", "content": [{"type": "text", "text": system_text}]}]


def build_user_prompt(
    sequence_images_b64: List[str],
    question: str,
    options: List[Dict[str, Any]],
    selected_tag: str,
) -> List[dict]:
    """Build user message with sequence images and MCQ options."""

    content: List[dict] = []
    content.append(
        {
            "type": "text",
            "text": (
                "Sequence Observations (front views):\n"
                "- Frame 0 includes a highlighted target bounding box.\n"
                f"- Target object label: {selected_tag}.\n"
                "- Important: reason about the target object's relative change with respect to the camera, "
                "not the camera's own motion.\n"
                "- The object may become out-of-view; infer its likely relative 3D side when needed."
            ),
        }
    )

    for i, b64 in enumerate(sequence_images_b64):
        if i == 0:
            label = "Frame 0 (target highlighted)"
        else:
            label = f"Frame {i}"

        content.append({"type": "text", "text": label})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{b64}",
                    "detail": "high",
                    "name": f"seq_{i}",
                },
            }
        )

    option_lines = []
    for opt in options:
        option_lines.append(f"{opt['id']}. {opt.get('text', '')}")
    options_block = "\n".join(option_lines)

    content.append(
        {
            "type": "text",
            "text": (
                f"\nQuestion:\n{question}\n\n"
                f"Options:\n{options_block}\n\n"
                "Select exactly one option (A/B/C/D).\n"
                "Do not answer by describing camera action; answer the target object's relative change.\n"
                "IMPORTANT: Respond with ONLY a valid JSON object, no extra text."
            ),
        }
    )

    return [{"role": "user", "content": content}]


# ============================================================
# Response Parsing
# ============================================================

def extract_answer(llm_output: str) -> Optional[str]:
    """Extract option letter from model output."""
    llm_output = (llm_output or "").strip()

    try:
        data = json.loads(llm_output)
        ans = str(data.get("Answer", data.get("answer", ""))).strip().upper()
        if ans in VALID_ANSWERS:
            return ans
    except (json.JSONDecodeError, TypeError, AttributeError):
        pass

    match = re.search(r'\{[^{}]*"Answer"[^{}]*\}', llm_output, re.DOTALL | re.IGNORECASE)
    if match:
        try:
            data = json.loads(match.group(0))
            ans = str(data.get("Answer", data.get("answer", ""))).strip().upper()
            if ans in VALID_ANSWERS:
                return ans
        except (json.JSONDecodeError, TypeError, AttributeError):
            pass

    m = re.search(r'"Answer"\s*:\s*"([ABCD])"', llm_output, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    m = re.search(r'[Aa]nswer[:\s]+([ABCD])(?:[^A-Za-z]|$)', llm_output)
    if m:
        return m.group(1).upper()

    return None


# ============================================================
# Visualization
# ============================================================

def visualize_object_sample(
    sequence_images: List[Image.Image],
    question_type: str,
    question: str,
    options: List[Dict[str, Any]],
    correct_answer: str,
    pred_answer: Optional[str],
    sample_id: str,
    save_path: str,
    cell_size: int = 256,
) -> None:
    """Create a compact visualization of one sequence sample with QA text."""
    if not sequence_images:
        return

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        font_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except (IOError, OSError):
        font = ImageFont.load_default()
        font_bold = font

    def wrap_text(draw_ctx: ImageDraw.ImageDraw, text: str, text_font: ImageFont.ImageFont, max_w: int) -> List[str]:
        text = (text or "").strip()
        if not text:
            return []
        words = text.split()
        lines: List[str] = []
        cur = ""
        for w in words:
            cand = w if not cur else f"{cur} {w}"
            bbox = draw_ctx.textbbox((0, 0), cand, font=text_font)
            w_cand = bbox[2] - bbox[0]
            if w_cand <= max_w or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    n = len(sequence_images)
    title_h = 34
    label_h = 24
    canvas_w = n * cell_size

    temp_img = Image.new("RGB", (canvas_w, 200), color=(0, 0, 0))
    temp_draw = ImageDraw.Draw(temp_img)
    max_text_w = max(200, canvas_w - 16)
    qa_lines: List[Tuple[str, ImageFont.ImageFont]] = []
    qa_lines.append(("Question:", font_bold))
    for line in wrap_text(temp_draw, question, font, max_text_w):
        qa_lines.append((line, font))
    qa_lines.append(("Options:", font_bold))
    for opt in options:
        line0 = f"{opt.get('id', '?')}. {opt.get('text', '')}".strip()
        wrapped = wrap_text(temp_draw, line0, font, max_text_w)
        for i, line in enumerate(wrapped):
            if i == 0:
                qa_lines.append((line, font))
            else:
                qa_lines.append(("    " + line, font))

    line_h = 18
    text_panel_h = 14 + len(qa_lines) * line_h + 10
    canvas_h = title_h + label_h + cell_size + text_panel_h

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(30, 30, 30))
    draw = ImageDraw.Draw(canvas)

    is_correct = (pred_answer == correct_answer) if pred_answer else False
    title_color = (100, 255, 100) if is_correct else (255, 100, 100)
    title = f"{sample_id} | {question_type} | GT={correct_answer} Pred={pred_answer or '?'}"
    draw.text((8, 8), title, fill=title_color, font=font)

    y_img = title_h + label_h
    for i, img in enumerate(sequence_images):
        x = i * cell_size
        draw.text((x + 4, title_h + 4), f"Frame {i}", fill=(200, 200, 200), font=font_bold)
        canvas.paste(img.resize((cell_size, cell_size), Image.LANCZOS), (x, y_img))

    panel_y = y_img + cell_size
    draw.rectangle([0, panel_y, canvas_w, canvas_h], fill=(18, 18, 18))
    ty = panel_y + 8
    for line, line_font in qa_lines:
        draw.text((8, ty), line, fill=(220, 220, 220), font=line_font)
        ty += line_h

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path, quality=92)


# ============================================================
# Metrics
# ============================================================

def compute_metrics(all_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(all_results)
    correct = sum(1 for r in all_results if r.get("correct", False))
    parse_failures = sum(1 for r in all_results if r.get("pred_answer") is None)

    per_qtype_total = Counter()
    per_qtype_correct = Counter()
    per_answer_label_total = Counter()
    per_answer_label_correct = Counter()
    per_correct_option_total = Counter()
    per_correct_option_correct = Counter()

    confusion = {gt: {pred: 0 for pred in ["A", "B", "C", "D", "None"]} for gt in ["A", "B", "C", "D"]}

    for r in all_results:
        q_type = r.get("question_type", "unknown")
        gt = r.get("correct_answer", "")
        pred = r.get("pred_answer") or "None"
        label = r.get("answer_label", "unknown")

        per_qtype_total[q_type] += 1
        per_answer_label_total[label] += 1
        if gt in VALID_ANSWERS:
            per_correct_option_total[gt] += 1

        if r.get("correct", False):
            per_qtype_correct[q_type] += 1
            per_answer_label_correct[label] += 1
            if gt in VALID_ANSWERS:
                per_correct_option_correct[gt] += 1

        if gt in confusion and pred in confusion[gt]:
            confusion[gt][pred] += 1

    metrics = {
        "total_samples": total,
        "correct": correct,
        "accuracy": correct / max(total, 1),
        "parse_failures": parse_failures,
        "parse_success_rate": 1.0 - parse_failures / max(total, 1),
        "random_baseline": 0.25,
        "per_question_type_accuracy": {
            k: per_qtype_correct[k] / max(per_qtype_total[k], 1) for k in sorted(per_qtype_total)
        },
        "per_question_type_count": dict(per_qtype_total),
        "per_answer_label_accuracy": {
            k: per_answer_label_correct[k] / max(per_answer_label_total[k], 1) for k in sorted(per_answer_label_total)
        },
        "per_answer_label_count": dict(per_answer_label_total),
        "per_correct_option_accuracy": {
            k: per_correct_option_correct[k] / max(per_correct_option_total[k], 1)
            for k in sorted(per_correct_option_total)
        },
        "per_correct_option_count": dict(per_correct_option_total),
        "confusion_matrix": confusion,
    }
    return metrics


def format_metrics_report(metrics: Dict[str, Any]) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append("OBJECT SEQUENCE QA EVALUATION RESULTS")
    lines.append("=" * 60)

    lines.append(f"\nTotal samples:          {metrics['total_samples']}")
    lines.append(f"Correct:                {metrics['correct']}")
    lines.append(f"Accuracy:               {metrics['accuracy']:.4f}")
    lines.append(f"Random baseline:        {metrics['random_baseline']:.4f}")
    lines.append(f"Parse failures:         {metrics['parse_failures']}")
    lines.append(f"Parse success rate:     {metrics['parse_success_rate']:.4f}")

    lines.append("\n--- Per Question-Type Accuracy ---")
    for k in sorted(metrics.get("per_question_type_accuracy", {})):
        acc = metrics["per_question_type_accuracy"][k]
        cnt = metrics["per_question_type_count"].get(k, 0)
        lines.append(f"  {k:30s}: {acc:.4f}  (n={cnt})")

    lines.append("\n--- Per GT-Option Accuracy ---")
    for k in sorted(metrics.get("per_correct_option_accuracy", {})):
        acc = metrics["per_correct_option_accuracy"][k]
        cnt = metrics["per_correct_option_count"].get(k, 0)
        lines.append(f"  {k}: {acc:.4f}  (n={cnt})")

    lines.append("\n--- Per Answer-Label Accuracy ---")
    for k in sorted(metrics.get("per_answer_label_accuracy", {})):
        acc = metrics["per_answer_label_accuracy"][k]
        cnt = metrics["per_answer_label_count"].get(k, 0)
        lines.append(f"  {k:30s}: {acc:.4f}  (n={cnt})")

    lines.append("\n--- Confusion Matrix (rows = GT, cols = Pred) ---")
    labels = ["A", "B", "C", "D", "None"]
    header = "      " + "  ".join([f"{l:>5s}" for l in labels])
    lines.append(header)
    for gt in ["A", "B", "C", "D"]:
        row = metrics.get("confusion_matrix", {}).get(gt, {})
        vals = "  ".join([f"{row.get(p, 0):>5d}" for p in labels])
        lines.append(f"  {gt}:  {vals}")

    lines.append("=" * 60)
    return "\n".join(lines)


# ============================================================
# Main Evaluation Loop (per-scene)
# ============================================================

def evaluate_samples(
    samples: List[Dict[str, Any]],
    renderer: SceneRenderer,
    client: OpenAI,
    model_name: str,
    temperature: float = None,
    use_cot: bool = True,
    use_guided_decoding: bool = True,
    draw_first_frame_bbox: bool = True,
    output_dir: Optional[str] = None,
    save_images: bool = False,
    save_vis: bool = True,
    max_retries: int = 3,
    provider: str = 'vllm',
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Evaluate object-sequence QA samples for a single scene/renderer."""

    system_prompt = build_system_prompt(use_cot=use_cot)
    guided_regex = GUIDED_OBJECT_REGEX if use_cot else GUIDED_OBJECT_SIMPLE_REGEX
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

    all_results: List[Dict[str, Any]] = []

    for sample_idx, sample in enumerate(tqdm(samples, desc="Evaluating object samples")):
        sample_id = sample.get("sample_id", f"sample_{sample.get('global_id', sample_idx)}")
        qa = sample.get("qa", {})
        question = qa.get("question", "")
        options = normalize_options(qa)
        correct_answer = str(qa.get("correct_option", "")).strip().upper()
        question_type = qa.get("question_type", "unknown")
        answer_label = qa.get("answer_label", "unknown")

        base_record = {
            "sample_id": sample_id,
            "global_id": sample.get("global_id", sample_idx),
            "source_scene": sample.get("source_scene", ""),
            "question_type": question_type,
            "answer_label": answer_label,
            "correct_answer": correct_answer,
            "pred_answer": None,
            "correct": False,
            "response_text": "",
            "question": question,
            "options": options,
        }

        if not question or not options or correct_answer not in VALID_ANSWERS:
            err_record = dict(base_record)
            err_record["error"] = "invalid_sample_schema"
            all_results.append(err_record)
            continue

        seq = sample.get("sequence", {})
        frames = seq.get("frames", [])
        if not frames:
            err_record = dict(base_record)
            err_record["error"] = "missing_sequence_frames"
            all_results.append(err_record)
            continue

        # ---- 1) Render sequence ----
        sequence_images: List[Image.Image] = []
        try:
            with torch.no_grad():
                for frame in frames:
                    img = renderer.render_front(
                        position=frame["position"],
                        rotation=frame["rotation"],
                    )
                    sequence_images.append(img)
        except Exception as e:
            err_record = dict(base_record)
            err_record["error"] = f"render_failed: {e}"
            all_results.append(err_record)
            continue

        if not sequence_images:
            err_record = dict(base_record)
            err_record["error"] = "render_returned_empty"
            all_results.append(err_record)
            continue

        # ---- 2) Overlay selected bbox on first frame ----
        selected_tag = sample.get("first_frame_annotations", {}).get(
            "selected_tag", sample.get("selected_object", {}).get("tag", "target")
        )
        bbox = sample.get("first_frame_annotations", {}).get(
            "selected_bbox_xyxy", sample.get("selected_object", {}).get("bbox_xyxy")
        )

        src_w = int(sample.get("camera_intrinsics", {}).get("width", sequence_images[0].width))
        src_h = int(sample.get("camera_intrinsics", {}).get("height", sequence_images[0].height))
        dst_w, dst_h = sequence_images[0].size

        if draw_first_frame_bbox and bbox is not None:
            bbox_render = scale_bbox_to_render(bbox, (src_w, src_h), (dst_w, dst_h))
            if bbox_render is not None:
                sequence_images[0] = draw_target_bbox(sequence_images[0], bbox_render, selected_tag)

        # ---- 3) Prepare prompt ----
        sequence_b64 = [encode_image_to_base64(img) for img in sequence_images]
        user_prompt = build_user_prompt(
            sequence_images_b64=sequence_b64,
            question=question,
            options=options,
            selected_tag=selected_tag,
        )
        messages = system_prompt + user_prompt

        if save_images and images_dir:
            sample_img_dir = os.path.join(images_dir, sample_id)
            os.makedirs(sample_img_dir, exist_ok=True)
            for i, img in enumerate(sequence_images):
                img.save(os.path.join(sample_img_dir, f"frame_{i}.jpg"))

        # ---- 4) Query VLM ----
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
                response_text = response.choices[0].message.content or ""
                pred_answer = extract_answer(response_text)
                if pred_answer is not None:
                    break
                if attempt < max_retries - 1:
                    time.sleep(0.5)
            except Exception as e:
                error = str(e)
                if attempt < max_retries - 1:
                    time.sleep(1.0)

        is_correct = (pred_answer == correct_answer) if pred_answer else False

        result = dict(base_record)
        result["pred_answer"] = pred_answer
        result["correct"] = is_correct
        result["response_text"] = response_text
        if error:
            result["error"] = error

        all_results.append(result)

        # ---- 5) Visualization ----
        if vis_dir:
            vis_path = os.path.join(vis_dir, f"{sample_id}.jpg")
            try:
                visualize_object_sample(
                    sequence_images=sequence_images,
                    question_type=question_type,
                    question=question,
                    options=options,
                    correct_answer=correct_answer,
                    pred_answer=pred_answer,
                    sample_id=sample_id,
                    save_path=vis_path,
                )
            except Exception as e:
                print(f"  [Vis warning] {sample_id}: {e}")

        # ---- 6) Progress ----
        running_correct = sum(1 for r in all_results if r.get("correct", False))
        evaluated = len(all_results)
        print(
            f"  [{sample_idx + 1}/{len(samples)}] "
            f"Acc: {running_correct}/{evaluated} "
            f"({100 * running_correct / max(evaluated, 1):.2f}%)"
        )

        if (sample_idx + 1) % 50 == 0:
            torch.cuda.empty_cache()

    metrics = compute_metrics(all_results)
    return all_results, metrics


# ============================================================
# Multi-scene helpers (mirrors eval_subtask_action / prediction)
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


def group_samples_by_scene(samples: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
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
    scene_samples: List[Dict[str, Any]],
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
    scene_samples: List[Dict[str, Any]],
    face_size: int,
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
        face_size=face_size,
    )
    return renderer, scene, gaussians


# ============================================================
# Entry Point
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate VLM on object-sequence multiple-choice QA"
    )

    # Model / Scene arguments
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--ape", default=-1000, type=int)

    # Evaluation arguments
    parser.add_argument("--samples_json", type=str, required=True,
                        help="Path to object_samples JSON file")
    parser.add_argument("--output_dir", type=str, default="outputs_subtask/object",
                        help="Directory for evaluation results")
    parser.add_argument("--data_root", type=str, default="data",
                        help="Root directory for scene source data; uses <data_root>/<source_scene> in batch mode")
    parser.add_argument("--question_types", type=str, nargs="+", default=[],
                        help="Optional filter, e.g. visibility_and_motion visibility_and_position")
    parser.add_argument("--use_cot", action="store_true", default=True,
                        help="Use chain-of-thought reasoning")
    parser.add_argument("--no_cot", action="store_true",
                        help="Disable chain-of-thought reasoning")
    parser.add_argument("--use_guided_decoding", action="store_true", default=True,
                        help="Use guided (regex-constrained) decoding")
    parser.add_argument("--no_guided_decoding", action="store_true",
                        help="Disable guided decoding")
    parser.add_argument("--save_images", action="store_true",
                        help="Save rendered sequence images for debugging")
    parser.add_argument("--save_vis", action="store_true", default=True,
                        help="Save visualization images")
    parser.add_argument("--no_vis", action="store_true",
                        help="Disable visualization saving")
    parser.add_argument("--max_samples", type=int, default=-1,
                        help="Max samples to evaluate (-1 = all)")
    parser.add_argument("--init_viewpoint", default=500, type=int,
                        help="Base camera viewpoint index")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--face_size", type=int, default=-1,
                        help="Rendered face size in pixels (-1 = use metadata face_size or default 512)")
    parser.add_argument("--max_retries", type=int, default=3,
                        help="Max API retries per sample")
    parser.add_argument("--no_draw_first_frame_bbox", action="store_true",
                        help="Disable drawing target bbox on frame-0 during evaluation")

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

    # Robust compatibility with get_combined_args merge behavior.
    if not hasattr(args, "question_types") or args.question_types is None:
        args.question_types = []
    if not hasattr(args, "no_draw_first_frame_bbox"):
        args.no_draw_first_frame_bbox = False

    use_cot = not args.no_cot
    use_guided_decoding = not args.no_guided_decoding
    save_vis = not args.no_vis
    draw_first_frame_bbox = not args.no_draw_first_frame_bbox

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- Load samples ----
    print(f"Loading samples from {args.samples_json}")
    with open(args.samples_json, "r") as f:
        samples_data = json.load(f)

    if isinstance(samples_data, list):
        samples = samples_data
        metadata: Dict[str, Any] = {}
    else:
        samples = samples_data.get("samples", [])
        metadata = samples_data.get("metadata", {})

    print(
        f"Loaded {len(samples)} samples "
        f"(task: {metadata.get('task_type', '?')}, frames: {metadata.get('frames_per_sample', '?')})"
    )

    if args.question_types:
        allowed = set(args.question_types)
        before = len(samples)
        samples = [s for s in samples if s.get("qa", {}).get("question_type") in allowed]
        print(f"Question-type filter: {before} -> {len(samples)}")

    if args.max_samples > 0:
        samples = samples[:args.max_samples]
        print(f"Capped to {len(samples)} samples")

    if not samples:
        print("[Error] No samples found.")
        return

    meta_face_size = int(metadata.get("face_size", 512)) if metadata else 512
    face_size = int(args.face_size) if int(args.face_size) > 0 else meta_face_size

    # ---- OpenAI-compatible client (provider-aware) ----
    client, provider, resolved_base_url = make_client(
        model_name=args.model_name,
        provider=args.provider,
        api_key=args.api_key,
        base_url=args.base_url,
    )

    model_output_name = sanitize_path_component(args.model_name)
    args.output_dir = os.path.join(args.output_dir, model_output_name)

    print("\nStarting evaluation:")
    print(f"  CoT:                {use_cot}")
    print(f"  Guided decoding:    {use_guided_decoding}")
    print(f"  Total samples:      {len(samples)}")
    print(f"  Model:              {args.model_name}")
    print(f"  Provider:           {provider}")
    print(f"  Base URL:           {resolved_base_url}")
    print(f"  Face size:          {face_size}")
    print(f"  Save vis:           {save_vis}")
    print(f"  Draw frame-0 bbox:  {draw_first_frame_bbox}")
    if args.question_types:
        print(f"  Question types:     {args.question_types}")
    print()

    scene_groups = group_samples_by_scene(samples)
    print(f"Evaluating {len(scene_groups)} scene group(s): {', '.join(scene_groups.keys())}")

    all_results: List[Dict[str, Any]] = []
    metrics_by_scene: Dict[str, Dict[str, Any]] = {}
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
                face_size=face_size,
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
                    draw_first_frame_bbox=draw_first_frame_bbox,
                    output_dir=scene_output_dir,
                    save_images=args.save_images,
                    save_vis=save_vis,
                    max_retries=args.max_retries,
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
    with open(results_path, "w") as f:
        json.dump(
            {
                "config": {
                    "samples_json": args.samples_json,
                    "model_name": args.model_name,
                    "data_root": args.data_root,
                    "question_types": args.question_types,
                    "use_cot": use_cot,
                    "use_guided_decoding": use_guided_decoding,
                    "draw_first_frame_bbox": draw_first_frame_bbox,
                    "face_size": face_size,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                },
                "metadata": metadata,
                "results": all_results,
            },
            f,
            indent=2,
        )
    print(f"Per-sample results saved to {results_path}")

    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "overall": metrics,
                "by_scene": metrics_by_scene,
            },
            f,
            indent=2,
        )
    print(f"Metrics saved to {metrics_path}")

    report_path = os.path.join(args.output_dir, "report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"Report saved to {report_path}")

    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
