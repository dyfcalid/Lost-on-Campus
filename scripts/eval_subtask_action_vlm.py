"""
Evaluate VLM spatial reasoning on sub-task samples.

Given collected sub-task samples (positions, rotations, gt_actions),
render images from the 3DGS scene at each pose, build prompts for VLM,
predict actions, and compute evaluation metrics.

Usage:
    python scripts/eval_subtask_action_vlm.py \
        --samples_json eval/subtask_action_samples.json \
        --output_dir outputs_subtask \
        --mode sequential \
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
import base64
import argparse
import copy
import re
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter, defaultdict
from tqdm import tqdm

import torch

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import Scene
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel
from navigation.utils import make_cubemap_from_base_orientation, RT_from_center

from openai import OpenAI
from scripts.eval_vlm_provider import (
    actions_schema,
    apply_structured_output,
    make_client,
    sanitize_messages,
)

# ============================================================
# Constants
# ============================================================

VALID_ACTIONS = {'W', 'S', 'A', 'D', 'Q', 'E'}

ACTION_DESCRIPTIONS = {
    'W': 'Move forward 1 meter',
    'S': 'Move backward 1 meter',
    'A': 'Turn left 45 degrees',
    'D': 'Turn right 45 degrees',
    'Q': 'Turn left 15 degrees',
    'E': 'Turn right 15 degrees',
}

# Action categories for grouped metrics
ACTION_CATEGORIES = {
    'translation': {'W', 'S'},
    'rotation_coarse': {'A', 'D'},
    'rotation_fine': {'Q', 'E'},
    'forward': {'W'},
    'backward': {'S'},
    'left': {'A', 'Q'},
    'right': {'D', 'E'},
}

# Guided decoding regex: {"Thought": "...", "Actions": ["W", "A", ...]}
GUIDED_SUBTASK_REGEX = r'\{"Thought":\s*"[^"]*",\s*"Actions":\s*\[("[WASDQE]")(,\s*"[WASDQE]")*\]\}'
# Simpler version without thought
GUIDED_SUBTASK_SIMPLE_REGEX = r'\{"Actions":\s*\[("[WASDQE]")(,\s*"[WASDQE]")*\]\}'


# ============================================================
# Rendering
# ============================================================

class SceneRenderer:
    """Renders observations from 3DGS scene at given poses."""
    
    def __init__(self, gaussians, pipeline, background, base_camera, ape_code=-1000, face_size=256):
        self.gaussians = gaussians
        self.pipeline = pipeline
        self.background = background
        self.base_camera = base_camera
        self.ape_code = ape_code
        self.face_size = face_size
    
    def make_camera_from_pose(self, position: List[float], rotation: List[List[float]]) -> Camera:
        """
        Create a Camera object from a world-space position and Rwc rotation matrix.
        
        Args:
            position: [x, y, z] camera center in world coordinates
            rotation: 3x3 Rwc (rotation world-to-camera-frame, columns = camera axes in world)
        """
        Rwc = np.array(rotation, dtype=np.float32)
        C = np.array(position, dtype=np.float32)
        R_np, T_np = RT_from_center(Rwc, C)
        
        cam = Camera(
            colmap_id=-1,
            R=R_np.transpose(),  # Camera expects Rcw stored as R
            T=T_np,
            FoVx=self.base_camera.FoVx,
            FoVy=self.base_camera.FoVy,
            image=torch.zeros_like(self.base_camera.original_image),
            gt_alpha_mask=None,
            gt_non_transient_mask=None,
            gt_sky_mask=None,
            image_name="eval_subtask",
            resolution_scale=1.0,
            uid=999,
            trans=getattr(self.base_camera, "trans", np.array([0., 0., 0.])),
            scale=float(getattr(self.base_camera, "scale", 1.0)),
        )
        cam.camera_center = torch.tensor(C, dtype=torch.float32).cuda()
        return cam
    
    def render_at_pose(self, position: List[float], rotation: List[List[float]]) -> Dict[str, Any]:
        """Render the front-view RGB image at a given pose."""
        cam = self.make_camera_from_pose(position, rotation)
        faces = make_cubemap_from_base_orientation(cam, face_size=self.face_size, use_base_as="F")
        face_cam = faces["F"]

        xyzs, vertices, normals, colors, geovalues, visible_mask = \
            self.gaussians.generate_neural_gaussians(face_cam, ape_code=self.ape_code, scaling_modifier=1.)
        render_pkg = render(
            face_cam,
            (xyzs, vertices, normals, colors, geovalues, visible_mask),
            self.pipeline,
            self.background,
        )
        rendering = torch.clamp(render_pkg["render"], 0.0, 1.0)
        img_np = (rendering.permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)

        return {'images': {'F': Image.fromarray(img_np)}}


# ============================================================
# Prompt Building
# ============================================================

def encode_image_to_base64(image: Image.Image, format="JPEG") -> str:
    """Encode a PIL Image to base64 string."""
    buffered = io.BytesIO()
    image.save(buffered, format=format)
    return base64.b64encode(buffered.getvalue()).decode('utf-8')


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


def build_history_grid(frames: List[Dict], cols: int = 3, cell_size: int = 256) -> Image.Image:
    """
    Build a grid image from a list of frame observations.
    
    Args:
        frames: List of dicts with keys 'image' (PIL), 'step' (int), 'action' (str or None)
        cols: Number of columns in the grid
        cell_size: Size of each cell in pixels
    
    Returns:
        PIL Image of the grid
    """
    n = len(frames)
    rows = (n + cols - 1) // cols
    
    # Annotation height
    anno_h = 30
    total_cell_h = cell_size + anno_h
    
    grid_w = cols * cell_size
    grid_h = rows * total_cell_h
    
    grid = Image.new('RGB', (grid_w, grid_h), color=(40, 40, 40))
    draw = ImageDraw.Draw(grid)
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except (IOError, OSError):
        font = ImageFont.load_default()
    
    for i, frame in enumerate(frames):
        row = i // cols
        col = i % cols
        x = col * cell_size
        y = row * total_cell_h
        
        # Resize and paste image
        img = frame['image'].resize((cell_size, cell_size), Image.LANCZOS)
        grid.paste(img, (x, y))
        
        # Draw annotation
        step_text = f"Step {frame['step']}"
        if frame.get('action'):
            step_text += f" | Act: {frame['action']}"
        
        # Background for text
        draw.rectangle([x, y + cell_size, x + cell_size, y + total_cell_h], fill=(20, 20, 20))
        draw.text((x + 5, y + cell_size + 5), step_text, fill=(255, 255, 255), font=font)
    
    return grid


def build_system_prompt(num_frames: int, use_cot: bool = True, mode: str = 'sequential') -> List[dict]:
    """
    Build the system prompt for the sub-task evaluation.
    
    Args:
        num_frames: Number of frames in the sequence
        use_cot: Whether to use chain-of-thought reasoning
        mode: 'sequential' or 'grid'
    """
    num_actions = num_frames - 1
    action_space_text = "\n".join([f"- '{k}': {v}" for k, v in ACTION_DESCRIPTIONS.items()])
    
    if mode == 'grid':
        observation_format = (
            "**Observation Format:**\n"
            f"You will receive a **grid image** showing {num_frames} consecutive observations in chronological order (left-to-right, top-to-bottom). "
            "Each cell is annotated with its step number. "
            f"The first cell (Step 0) is the starting observation, and the last cell (Step {num_frames - 1}) is the ending observation. "
            "Between each pair of consecutive observations, exactly ONE action was taken.\n"
        )
    else:
        observation_format = (
            "**Observation Format:**\n"
            f"You will receive {num_frames} consecutive observations labeled Step 0 to Step {num_frames - 1}. "
            "Each observation is a front-view image captured by a camera looking straight ahead from the agent's position.\n"
            "Between each pair of consecutive observations (Step i → Step i+1), exactly ONE action was taken.\n"
        )
    
    task_description = (
        "**Task – Action Analysis:**\n"
        "You are a spatial reasoning agent. You are given a sequence of observations captured at consecutive positions along a navigation trajectory in a 3D environment.\n"
        f"Your task is to infer the **{num_actions} action(s)** that were taken between consecutive observations.\n"
        "Specifically, predict the action between Step i and Step i+1 for i = 0, 1, ..., N.\n"
    )
    
    # reasoning_guidelines = (
    #     "**Reasoning Guidelines:**\n"
    #     "1. **Spatial Analysis**: Compare each pair of consecutive observations. Look at how the scene changes — "
    #     "objects moving left/right indicate rotation; objects getting closer/farther indicate translation.\n"
    #     "2. **Perspective Shift**: If the viewpoint rotates, objects on one side will shift to the other. "
    #     "A left turn (A/Q) makes objects appear to move right; a right turn (D/E) makes them move left.\n"
    #     "3. **Depth Change**: Forward movement (W) makes objects appear larger/closer; backward movement (S) makes them smaller/farther.\n"
    #     "4. **Rotation Magnitude**: A 45° turn (A/D) produces a large perspective shift, while a 15° turn (Q/E) produces a subtle shift.\n"
    #     "5. **Sequential Consistency**: Consider the entire sequence holistically — each action transforms the observation to the next one.\n"
    # )
    
    if use_cot:
        response_format = (
            "**Response Format (STRICT JSON):**\n"
            "You MUST respond with a valid JSON object in EXACTLY this format:\n"
            '{"Thought": "your step-by-step spatial reasoning here", '
            '"Actions": ["action_0", "action_1", ..., "action_N"]}\n'
            f"- 'Thought': Your detailed spatial analysis comparing consecutive observations (escape quotes with backslash)\n"
            f"- 'Actions': An array of EXACTLY {num_actions} action letter(s), each quoted separately\n"
            f"- Valid actions: {', '.join(sorted(VALID_ACTIONS))}\n"
            "- Do NOT include 'X' (stop) as this is not a navigation decision task\n"
            "- Do NOT add any text before or after the JSON object\n"
        )
    else:
        response_format = (
            "**Response Format (STRICT JSON):**\n"
            "You MUST respond with a valid JSON object in EXACTLY this format:\n"
            '{"Actions": ["action_0", "action_1", ..., "action_N"]}\n'
            f"- 'Actions': An array of EXACTLY {num_actions} action letter(s)\n"
            f"- Valid actions: {', '.join(sorted(VALID_ACTIONS))}\n"
            "- Do NOT add any text before or after the JSON object\n"
        )
    
    system_text = (
        f"{task_description}\n"
        f"**Available Actions:**\n{action_space_text}\n\n"
        f"{observation_format}\n"
        # f"{reasoning_guidelines}\n"
        f"{response_format}"
    )
    
    return [{"role": "system", "content": [{"type": "text", "text": system_text}]}]


def build_user_prompt_sequential(rendered_frames: List[Dict]) -> List[dict]:
    """
    Build user prompt with images added sequentially.
    
    Args:
        rendered_frames: List of dicts with 'step' and front-view image.
    """
    content = []
    content.append({
        "type": "text",
        "text": f"Here are {len(rendered_frames)} consecutive observations from a navigation trajectory:"
    })
    
    for frame in rendered_frames:
        step = frame['step']
        content.append({
            "type": "text",
            "text": f"**Step {step}:**"
        })
        
        if 'F' in frame['images']:
            b64 = encode_image_to_base64(annotate_image(frame['images']['F'], f"Step {step}"))
            content.extend([
                {"type": "text", "text": f"<front view>"},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{b64}", 
                    "detail": "high",
                    "name": f"step_{step}_front"
                }},
            ])
    
    num_actions = len(rendered_frames) - 1
    content.append({
        "type": "text",
        "text": (
            f"Based on the {len(rendered_frames)} observations above, predict the {num_actions} action(s) "
            f"taken between each consecutive pair of observations.\n"
            "**IMPORTANT: Respond with ONLY a valid JSON object, no other text.**"
        )
    })
    
    return [{"role": "user", "content": content}]


def build_user_prompt_grid(rendered_frames: List[Dict], grid_cols: int = 4) -> List[dict]:
    """
    Build user prompt with a single grid image.
    
    Args:
        rendered_frames: List of dicts with 'step' and front-view image.
        grid_cols: Number of columns in the grid
    """
    # Build grid from front views
    grid_data = []
    for frame in rendered_frames:
        grid_data.append({
            'image': frame['images'].get('F', Image.new('RGB', (256, 256), (128, 128, 128))),
            'step': frame['step'],
            'action': None,  # We don't know the action — that's what we're predicting
        })
    
    grid_image = build_history_grid(grid_data, cols=grid_cols)
    b64_grid = encode_image_to_base64(grid_image)
    
    num_actions = len(rendered_frames) - 1
    
    content = [
        {
            "type": "text",
            "text": (
                f"Below is a grid showing {len(rendered_frames)} consecutive front-view observations "
                "from a navigation trajectory (left-to-right, top-to-bottom in chronological order). "
                "Each cell is annotated with its step number."
            )
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{b64_grid}",
                "detail": "high",
                "name": "observation_grid"
            }
        },
        {
            "type": "text",
            "text": (
                f"Predict the {num_actions} action(s) taken between each consecutive pair of observations "
                "(Step 0→1, Step 1→2, ..., Step N-1 → N).\n"
                "**IMPORTANT: Respond with ONLY a valid JSON object, no other text.**"
            )
        }
    ]
    
    return [{"role": "user", "content": content}]


# ============================================================
# Visualization
# ============================================================

def visualize_sample(
    rendered_frames: List[Dict],
    gt_actions: List[str],
    pred_actions: List[str],
    sample_id: str,
    save_path: str,
    layout: str = 'horizontal',
    grid_cols: int = 4,
    cell_size: int = 256,
) -> None:
    """
    Create an annotated visualization image for one evaluation sample.

    Renders front-view images side by side (or in a grid), with GT and
    predicted actions annotated below each pair of consecutive frames.
    Predicted action text is green if correct, red if wrong.

    Args:
        rendered_frames: List of dicts with 'step' and 'images' (containing 'F').
        gt_actions: Ground-truth action list (len = num_frames - 1).
        pred_actions: Predicted action list (may be shorter or empty).
        sample_id: Used in the title bar.
        save_path: Where to save the .jpg.
        layout: 'horizontal' or 'grid'.
        grid_cols: Columns when layout='grid'.
        cell_size: Pixel size of each image cell.
    """
    n_frames = len(rendered_frames)
    n_actions = n_frames - 1

    # Load fonts
    try:
        font_large = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        font_small = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    except (IOError, OSError):
        font_large = ImageFont.load_default()
        font_small = font_large

    # Annotation area heights
    title_h = 28          # top title bar
    step_label_h = 24     # "Step X" above image
    action_anno_h = 48    # GT + Pred lines below image
    total_cell_h = step_label_h + cell_size + action_anno_h

    # Determine grid dimensions
    if layout == 'grid':
        cols = min(grid_cols, n_frames)
    else:  # horizontal
        cols = n_frames
    rows = (n_frames + cols - 1) // cols

    canvas_w = cols * cell_size
    canvas_h = title_h + rows * total_cell_h

    canvas = Image.new('RGB', (canvas_w, canvas_h), color=(30, 30, 30))
    draw = ImageDraw.Draw(canvas)

    # ---- Title bar ----
    seq_correct = (pred_actions == gt_actions) if pred_actions else False
    title_color = (100, 255, 100) if seq_correct else (255, 100, 100)
    title_text = f"{sample_id}   |   GT: {gt_actions}   Pred: {pred_actions}"
    draw.text((8, 4), title_text, fill=title_color, font=font_small)

    for i, frame in enumerate(rendered_frames):
        row = i // cols
        col = i % cols
        x0 = col * cell_size
        y0 = title_h + row * total_cell_h

        # Step label
        draw.rectangle([x0, y0, x0 + cell_size, y0 + step_label_h], fill=(50, 50, 50))
        draw.text((x0 + 5, y0 + 3), f"Step {frame['step']}", fill=(220, 220, 220), font=font_small)

        # Image
        img = frame['images'].get('F', Image.new('RGB', (cell_size, cell_size), (80, 80, 80)))
        img = img.resize((cell_size, cell_size), Image.LANCZOS)
        canvas.paste(img, (x0, y0 + step_label_h))

        # Action annotation (below the image, between frame i and i+1)
        anno_y = y0 + step_label_h + cell_size
        draw.rectangle([x0, anno_y, x0 + cell_size, anno_y + action_anno_h], fill=(20, 20, 20))

        if i < n_actions:
            gt_a = gt_actions[i]
            gt_desc = ACTION_DESCRIPTIONS.get(gt_a, gt_a)
            pred_a = pred_actions[i] if i < len(pred_actions) else '?'
            pred_desc = ACTION_DESCRIPTIONS.get(pred_a, pred_a)
            is_correct = (pred_a == gt_a)

            draw.text((x0 + 4, anno_y + 2),
                      f"GT:   {gt_a} ({gt_desc})",
                      fill=(200, 200, 200), font=font_small)
            pred_color = (0, 220, 0) if is_correct else (255, 50, 50)
            draw.text((x0 + 4, anno_y + 22),
                      f"Pred: {pred_a} ({pred_desc})",
                      fill=pred_color, font=font_small)
        # Last frame has no outgoing action — leave blank

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path, quality=92)


# ============================================================
# Response Parsing
# ============================================================

def extract_actions(llm_output: str, expected_count: int) -> List[str]:
    """
    Extract predicted actions from VLM output.
    
    Args:
        llm_output: Raw VLM response text
        expected_count: Expected number of actions
    
    Returns:
        List of action strings, possibly empty if parsing fails
    """
    llm_output = llm_output.strip()
    
    # Strategy 1: Direct JSON parse
    try:
        parsed = json.loads(llm_output)
        if isinstance(parsed, dict) and "Actions" in parsed:
            actions = parsed["Actions"]
            if isinstance(actions, list):
                result = [str(a).strip().upper() for a in actions if str(a).strip().upper() in VALID_ACTIONS]
                return result
    except (json.JSONDecodeError, TypeError):
        pass
    
    # Strategy 2: Find JSON in output
    json_match = __import__('re').search(r'\{[^{}]*"Actions"[^{}]*\}', llm_output, __import__('re').DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            if isinstance(parsed, dict) and "Actions" in parsed:
                actions = parsed["Actions"]
                if isinstance(actions, list):
                    return [str(a).strip().upper() for a in actions if str(a).strip().upper() in VALID_ACTIONS]
        except (json.JSONDecodeError, TypeError):
            pass
    
    # Strategy 3: Also try "Action" key (compatibility)
    for key in ["Action", "actions", "action"]:
        try:
            parsed = json.loads(llm_output)
            if isinstance(parsed, dict) and key in parsed:
                actions = parsed[key]
                if isinstance(actions, list):
                    return [str(a).strip().upper() for a in actions if str(a).strip().upper() in VALID_ACTIONS]
        except:
            pass
    
    # Strategy 4: Extract array directly
    import re
    array_match = re.search(r'"Actions"\s*:\s*\[([^\]]+)\]', llm_output, re.IGNORECASE)
    if array_match:
        actions = re.findall(r'"([WASDQE])"', array_match.group(1).upper())
        if actions:
            return actions
    
    return []


# ============================================================
# Metrics
# ============================================================

def compute_metrics(all_results: List[Dict]) -> Dict[str, Any]:
    """
    Compute comprehensive evaluation metrics.
    
    Args:
        all_results: List of dicts, each with:
            - 'gt_actions': List[str]
            - 'pred_actions': List[str]
            - 'sample_id': str
    
    Returns:
        Dict of metrics
    """
    total_actions = 0
    correct_actions = 0
    total_sequences = len(all_results)
    correct_sequences = 0  # Exact match of full sequence
    
    # Per-action accuracy
    per_action_correct = Counter()
    per_action_total = Counter()
    
    # Category-level metrics
    category_correct = {cat: 0 for cat in ACTION_CATEGORIES}
    category_total = {cat: 0 for cat in ACTION_CATEGORIES}
    
    # Confusion matrix
    confusion = {}  # confusion[gt][pred] = count
    for a in VALID_ACTIONS:
        confusion[a] = Counter()
    
    # Per-position accuracy (for multi-step sequences)
    position_correct = Counter()
    position_total = Counter()

    # Per-frame-count metrics
    frame_count_samples = Counter()
    frame_count_seq_correct = Counter()
    frame_count_action_correct = Counter()
    frame_count_action_total = Counter()
    
    parse_failures = 0
    length_mismatches = 0
    
    for result in all_results:
        gt = result['gt_actions']
        pred = result['pred_actions']
        frame_count = result.get('num_frames', len(gt) + 1)
        frame_count_samples[frame_count] += 1
        
        if not pred:
            parse_failures += 1
            # Count all GT actions as wrong
            for i, g in enumerate(gt):
                per_action_total[g] += 1
                position_total[i] += 1
                total_actions += 1
                frame_count_action_total[frame_count] += 1
                for cat, cat_actions in ACTION_CATEGORIES.items():
                    if g in cat_actions:
                        category_total[cat] += 1
            continue
        
        if len(pred) != len(gt):
            length_mismatches += 1
        
        # Compare element-wise (truncate or pad as needed)
        seq_correct = True
        for i in range(len(gt)):
            total_actions += 1
            frame_count_action_total[frame_count] += 1
            per_action_total[gt[i]] += 1
            position_total[i] += 1
            
            for cat, cat_actions in ACTION_CATEGORIES.items():
                if gt[i] in cat_actions:
                    category_total[cat] += 1
            
            if i < len(pred):
                confusion[gt[i]][pred[i]] += 1
                if pred[i] == gt[i]:
                    correct_actions += 1
                    frame_count_action_correct[frame_count] += 1
                    per_action_correct[gt[i]] += 1
                    position_correct[i] += 1
                    for cat, cat_actions in ACTION_CATEGORIES.items():
                        if gt[i] in cat_actions:
                            category_correct[cat] += 1
                else:
                    seq_correct = False
            else:
                seq_correct = False
        
        if seq_correct and len(pred) == len(gt):
            correct_sequences += 1
            frame_count_seq_correct[frame_count] += 1
    
    # Compute aggregated metrics
    metrics = {
        'total_samples': total_sequences,
        'total_actions': total_actions,
        'parse_failures': parse_failures,
        'length_mismatches': length_mismatches,
        'parse_success_rate': 1.0 - parse_failures / max(total_sequences, 1),
        
        # Overall accuracy
        'action_accuracy': correct_actions / max(total_actions, 1),
        'sequence_exact_match': correct_sequences / max(total_sequences, 1),
        
        # Per-action accuracy
        'per_action_accuracy': {
            action: per_action_correct[action] / max(per_action_total[action], 1)
            for action in sorted(VALID_ACTIONS)
        },
        'per_action_count': {
            action: per_action_total[action]
            for action in sorted(VALID_ACTIONS)
        },
        
        # Per-category accuracy
        'per_category_accuracy': {
            cat: category_correct[cat] / max(category_total[cat], 1)
            for cat in sorted(ACTION_CATEGORIES.keys())
        },
        'per_category_count': {
            cat: category_total[cat]
            for cat in sorted(ACTION_CATEGORIES.keys())
        },
        
        # Per-position accuracy (useful for multi-step)
        'per_position_accuracy': {
            str(pos): position_correct[pos] / max(position_total[pos], 1)
            for pos in sorted(position_total.keys())
        },
        'per_num_frames': {
            str(num_frames): {
                'samples': frame_count_samples[num_frames],
                'actions': frame_count_action_total[num_frames],
                'action_accuracy': frame_count_action_correct[num_frames] / max(frame_count_action_total[num_frames], 1),
                'sequence_exact_match': frame_count_seq_correct[num_frames] / max(frame_count_samples[num_frames], 1),
            }
            for num_frames in sorted(frame_count_samples.keys())
        },
        
        # Confusion matrix
        'confusion_matrix': {
            gt: dict(pred_counts) for gt, pred_counts in confusion.items()
        },
    }
    
    # Direction-level accuracy: translation vs rotation
    trans_correct = category_correct.get('translation', 0)
    trans_total = category_total.get('translation', 0)
    rot_correct = category_correct.get('rotation_coarse', 0) + category_correct.get('rotation_fine', 0)
    rot_total = category_total.get('rotation_coarse', 0) + category_total.get('rotation_fine', 0)
    
    metrics['translation_accuracy'] = trans_correct / max(trans_total, 1)
    metrics['rotation_accuracy'] = rot_correct / max(rot_total, 1)
    
    return metrics


def format_metrics_report(metrics: Dict) -> str:
    """Format metrics into a human-readable report."""
    lines = []
    lines.append("=" * 60)
    lines.append("SPATIAL REASONING EVALUATION RESULTS")
    lines.append("=" * 60)
    
    lines.append(f"\nTotal samples:         {metrics['total_samples']}")
    lines.append(f"Total actions:         {metrics['total_actions']}")
    lines.append(f"Parse failures:        {metrics['parse_failures']}")
    lines.append(f"Length mismatches:      {metrics['length_mismatches']}")
    lines.append(f"Parse success rate:    {metrics['parse_success_rate']:.4f}")
    
    lines.append(f"\n--- Overall ---")
    lines.append(f"Action Accuracy:       {metrics['action_accuracy']:.4f}")
    lines.append(f"Sequence Exact Match:  {metrics['sequence_exact_match']:.4f}")
    lines.append(f"Translation Accuracy:  {metrics['translation_accuracy']:.4f}")
    lines.append(f"Rotation Accuracy:     {metrics['rotation_accuracy']:.4f}")
    
    lines.append(f"\n--- Per-Action Accuracy ---")
    for action in sorted(VALID_ACTIONS):
        acc = metrics['per_action_accuracy'].get(action, 0)
        cnt = metrics['per_action_count'].get(action, 0)
        desc = ACTION_DESCRIPTIONS.get(action, '')
        lines.append(f"  {action} ({desc:30s}): {acc:.4f}  (n={cnt})")
    
    lines.append(f"\n--- Per-Category Accuracy ---")
    for cat in sorted(metrics['per_category_accuracy'].keys()):
        acc = metrics['per_category_accuracy'][cat]
        cnt = metrics['per_category_count'][cat]
        lines.append(f"  {cat:20s}: {acc:.4f}  (n={cnt})")
    
    if len(metrics['per_position_accuracy']) > 1:
        lines.append(f"\n--- Per-Position Accuracy ---")
        for pos in sorted(metrics['per_position_accuracy'].keys(), key=int):
            acc = metrics['per_position_accuracy'][pos]
            lines.append(f"  Position {pos}: {acc:.4f}")

    if metrics.get('per_num_frames'):
        lines.append(f"\n--- Per-Num-Frames Accuracy ---")
        for num_frames in sorted(metrics['per_num_frames'].keys(), key=int):
            item = metrics['per_num_frames'][num_frames]
            lines.append(
                f"  {num_frames} frames: "
                f"action_acc={item['action_accuracy']:.4f}, "
                f"seq_em={item['sequence_exact_match']:.4f}, "
                f"samples={item['samples']}, actions={item['actions']}"
            )
    
    lines.append(f"\n--- Confusion Matrix (rows=GT, cols=Pred) ---")
    actions_sorted = sorted(VALID_ACTIONS)
    header = "      " + "  ".join([f"{a:>5s}" for a in actions_sorted])
    lines.append(header)
    for gt in actions_sorted:
        row_data = metrics['confusion_matrix'].get(gt, {})
        row_vals = [str(row_data.get(p, 0)).rjust(5) for p in actions_sorted]
        lines.append(f"  {gt}:  {'  '.join(row_vals)}")
    
    lines.append("=" * 60)
    return "\n".join(lines)


# ============================================================
# Main Evaluation Loop
# ============================================================

def evaluate_samples(
    samples: List[Dict],
    renderer: SceneRenderer,
    client: OpenAI,
    model_name: str,
    temperature: float = None,
    mode: str = 'sequential',
    use_cot: bool = True,
    use_guided_decoding: bool = True,
    grid_cols: int = 3,
    output_dir: str = None,
    save_images: bool = False,
    save_vis: bool = True,
    vis_layout: str = 'horizontal',
    max_retries: int = 3,
    provider: str = 'vllm',
) -> Tuple[List[Dict], Dict]:
    """
    Run evaluation on all samples.
    
    Args:
        samples: List of sample dicts from collect_subtask_samples.py
        renderer: SceneRenderer instance
        client: OpenAI client
        model_name: Model name for API
        mode: 'sequential' or 'grid'
        use_cot: Whether to use chain-of-thought
        use_guided_decoding: Whether to use regex-constrained decoding
        grid_cols: Grid columns (for grid mode)
        output_dir: Directory to save results
        save_images: Whether to save rendered images for debugging
        max_retries: Number of API retries
    
    Returns:
        Tuple of (all_results, metrics)
    """
    system_prompt_cache = {}
    
    # Select guided decoding regex / JSON schema
    if use_cot:
        guided_regex = GUIDED_SUBTASK_REGEX
    else:
        guided_regex = GUIDED_SUBTASK_SIMPLE_REGEX
    response_schema = actions_schema(use_cot=use_cot)

    all_results = []
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        images_dir = os.path.join(output_dir, "images") if save_images else None
        if images_dir:
            os.makedirs(images_dir, exist_ok=True)
        vis_dir = os.path.join(output_dir, "vis") if save_vis else None
        if vis_dir:
            os.makedirs(vis_dir, exist_ok=True)
    else:
        vis_dir = None
    
    for sample_idx, sample in enumerate(tqdm(samples, desc="Evaluating samples")):
        positions = sample['positions']
        rotations = sample['rotations']
        gt_actions = sample['gt_actions']
        sample_id = sample.get('sample_id', f"sample_{sample.get('global_id', sample_idx)}")
        num_frames = sample.get('num_frames', len(positions))
        
        # Validate
        if len(positions) != num_frames or len(rotations) != num_frames or len(gt_actions) != num_frames - 1:
            print(f"[Warning] Sample {sample_id}: position/rotation count mismatch, skipping")
            all_results.append({
                'sample_id': sample_id,
                'global_id': sample.get('global_id', sample_idx),
                'source_scene': sample.get('source_scene', ''),
                'num_frames': num_frames,
                'gt_actions': gt_actions,
                'pred_actions': [],
                'response_text': '',
                'error': 'pose_count_mismatch',
            })
            continue
        
        # Render all frames
        rendered_frames = []
        for frame_idx in range(num_frames):
            with torch.no_grad():
                render_result = renderer.render_at_pose(
                    position=positions[frame_idx],
                    rotation=rotations[frame_idx],
                )
            
            rendered_frames.append({
                'step': frame_idx,
                'images': render_result['images'],
            })
            
            # Optionally save images
            if save_images and images_dir:
                sample_img_dir = os.path.join(images_dir, sample_id)
                os.makedirs(sample_img_dir, exist_ok=True)
                if 'F' in render_result['images']:
                    annotated = annotate_image(render_result['images']['F'], f"Step {frame_idx}")
                    annotated.save(os.path.join(sample_img_dir, f"step_{frame_idx}_F.jpg"))

        if num_frames not in system_prompt_cache:
            system_prompt_cache[num_frames] = build_system_prompt(
                num_frames=num_frames,
                use_cot=use_cot,
                mode=mode,
            )
        
        # Build prompt
        if mode == 'grid':
            user_prompt = build_user_prompt_grid(rendered_frames, grid_cols=grid_cols)
        else:
            user_prompt = build_user_prompt_sequential(rendered_frames)
        
        messages = system_prompt_cache[num_frames] + user_prompt
        
        # Query VLM
        pred_actions = []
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
                    schema_name="action_response",
                )
                if temperature is not None:
                    request_kwargs["temperature"] = temperature
                
                if provider in {"openai", "gemini"}:
                    request_kwargs["reasoning_effort"] = "low"

                response = client.chat.completions.create(**request_kwargs)
                response_text = response.choices[0].message.content
                
                pred_actions = extract_actions(response_text, expected_count=num_frames - 1)
                
                if pred_actions:
                    break
                else:
                    if attempt < max_retries - 1:
                        time.sleep(0.5)
                        
            except Exception as e:
                error = str(e)
                if attempt < max_retries - 1:
                    time.sleep(1)
        
        result = {
            'sample_id': sample_id,
            'global_id': sample.get('global_id', sample_idx),
            'source_scene': sample.get('source_scene', ''),
            'source_model': sample.get('source_model', ''),
            'source_case': sample.get('source_case', ''),
            'source_trajectory': sample.get('source_trajectory', ''),
            'num_frames': num_frames,
            'gt_actions': gt_actions,
            'pred_actions': pred_actions,
            'response_text': response_text,
            'correct': pred_actions == gt_actions if pred_actions else False,
        }
        if error:
            result['error'] = error
        
        all_results.append(result)
        
        # Save visualization
        if vis_dir and rendered_frames:
            vis_path = os.path.join(vis_dir, f"{sample_id}.jpg")
            try:
                visualize_sample(
                    rendered_frames=rendered_frames,
                    gt_actions=gt_actions,
                    pred_actions=pred_actions,
                    sample_id=sample_id,
                    save_path=vis_path,
                    layout=vis_layout,
                    grid_cols=grid_cols,
                )
            except Exception as e:
                print(f"[Warning] Visualization failed for {sample_id}: {e}")
        
        # Log progress periodically
        running_correct = sum(1 for r in all_results if r.get('correct', False))
        running_action_correct = sum(
                sum(1 for g, p in zip(r['gt_actions'], r['pred_actions']) if g == p)
                for r in all_results if r['pred_actions']
        )
        running_action_total = sum(len(r['gt_actions']) for r in all_results)
        evaluated_samples = len(all_results)
        seq_acc = running_correct / max(evaluated_samples, 1)
        action_acc = running_action_correct / max(running_action_total, 1)
        print(f"  [{sample_idx + 1}/{len(samples)}] "
              f"Seq EM: {running_correct}/{evaluated_samples} ({seq_acc:.4f}) "
              f"Act Acc: {running_action_correct}/{running_action_total} ({action_acc:.4f})")
        
        # Cleanup GPU memory periodically
        if (sample_idx + 1) % 50 == 0:
            torch.cuda.empty_cache()
    
    # Compute metrics
    metrics = compute_metrics(all_results)
    
    return all_results, metrics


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
    )
    return renderer, scene, gaussians


# ============================================================
# Entry Point
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate VLM spatial reasoning on sub-task samples")
    
    # Model / Scene arguments (reuse from project)
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--ape", default=-1000, type=int)
    
    # Evaluation arguments
    parser.add_argument("--samples_json", type=str, required=True,
                       help="Path to collected samples JSON file")
    parser.add_argument("--output_dir", type=str, default="eval/subtask_results",
                       help="Directory for evaluation results")
    parser.add_argument("--num_frames", type=int, default=-1,
                       help="Only evaluate samples with this frame count (-1 for all)")
    parser.add_argument("--data_root", type=str, default="data",
                       help="Root directory for scene source data; uses <data_root>/<source_scene> in batch mode")
    parser.add_argument("--mode", type=str, default="sequential", choices=["sequential", "grid"],
                       help="Prompt mode: 'sequential' (images one by one) or 'grid' (single grid image)")
    parser.add_argument("--use_cot", action="store_true", default=True,
                       help="Use chain-of-thought reasoning")
    parser.add_argument("--no_cot", action="store_true",
                       help="Disable chain-of-thought reasoning")
    parser.add_argument("--use_guided_decoding", action="store_true", default=True,
                       help="Use guided (regex-constrained) decoding")
    parser.add_argument("--no_guided_decoding", action="store_true",
                       help="Disable guided decoding")
    parser.add_argument("--grid_cols", type=int, default=3,
                       help="Number of columns in grid mode")
    parser.add_argument("--save_images", action="store_true",
                       help="Save rendered images for debugging")
    parser.add_argument("--save_vis", action="store_true", default=True,
                       help="Save annotated visualization images comparing GT vs Pred")
    parser.add_argument("--no_vis", action="store_true",
                       help="Disable visualization saving")
    parser.add_argument("--vis_layout", type=str, default="horizontal",
                       choices=["horizontal", "grid"],
                       help="Visualization layout: 'horizontal' (all frames in a row) or 'grid'")
    parser.add_argument("--max_samples", type=int, default=-1,
                       help="Maximum number of samples to evaluate (-1 for all)")
    parser.add_argument("--init_viewpoint", default=500, type=int,
                       help="Base camera viewpoint index")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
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
        # Batch evaluation can infer model_path from samples_json, so -m is optional.
        args = parser.parse_args()
    
    # Handle boolean flags
    use_cot = True if not args.no_cot else False
    use_guided_decoding = True if not args.no_guided_decoding else False
    save_vis = True if not args.no_vis else False
    
    # Seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    print(f"Loading samples from {args.samples_json}")
    with open(args.samples_json, 'r') as f:
        samples_data = json.load(f)
    
    if isinstance(samples_data, list):
        samples = samples_data
        # metadata = {}
    else:
        samples = samples_data['samples']
        # metadata = samples_data.get('metadata', {})
    
    # Filter by num_frames if requested. New sample files can contain mixed lengths.
    if args.num_frames > 0:
        samples = [s for s in samples if s['num_frames'] == args.num_frames]
        print(f"Loaded {len(samples)} samples with {args.num_frames} frames")
    else:
        print(f"Loaded {len(samples)} samples")
    
    if args.max_samples > 0:
        samples = samples[:args.max_samples]
        print(f"Capped to {len(samples)} samples")
    
    if not samples:
        print("[Error] No matching samples found.")
        return
    
    # Initialize OpenAI-compatible client (provider-aware)
    client, provider, resolved_base_url = make_client(
        model_name=args.model_name,
        provider=args.provider,
        api_key=args.api_key,
        base_url=args.base_url,
    )
    print(f"  Provider:         {provider}")
    print(f"  Base URL:         {resolved_base_url}")

    model_output_name = sanitize_path_component(args.model_name)
    args.output_dir = os.path.join(args.output_dir, model_output_name)
    
    # Run evaluation
    print(f"\nStarting evaluation:")
    print(f"  Mode:             {args.mode}")
    print(f"  View:             front")
    print(f"  CoT:              {use_cot}")
    print(f"  Guided decoding:  {use_guided_decoding}")
    print(f"  Num frames:       {args.num_frames if args.num_frames > 0 else 'all'}")
    print(f"  Total samples:    {len(samples)}")
    print(f"  Model:            {args.model_name}")
    print(f"  Save vis:         {save_vis}  (layout: {args.vis_layout})")
    print()

    scene_groups = group_samples_by_scene(samples)
    print(f"Evaluating {len(scene_groups)} scene group(s): {', '.join(scene_groups.keys())}")

    all_results = []
    metrics_by_scene = {}
    reports_by_scene = {}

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
                    mode=args.mode,
                    use_cot=use_cot,
                    use_guided_decoding=use_guided_decoding,
                    grid_cols=args.grid_cols,
                    output_dir=scene_output_dir,
                    save_images=args.save_images,
                    save_vis=save_vis,
                    vis_layout=args.vis_layout,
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

    # Print report
    report_sections = [format_metrics_report(metrics)]
    if len(metrics_by_scene) > 0:
        for scene_name in sorted(metrics_by_scene):
            report_sections.append(f"\n\nSCENE: {scene_name}\n{reports_by_scene[scene_name]}")
    report = "\n".join(report_sections)
    print(report)
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save per-sample results
    results_path = os.path.join(args.output_dir, "results.json")
    with open(results_path, 'w') as f:
        json.dump({
            'config': {
                'samples_json': args.samples_json,
                'model_name': args.model_name,
                'num_frames': args.num_frames,
                'data_root': args.data_root,
                'mode': args.mode,
                'view': 'front',
                'use_cot': use_cot,
                'use_guided_decoding': use_guided_decoding,
            },
            # 'metadata': metadata,
            'results': all_results,
        }, f, indent=2)
    print(f"Per-sample results saved to {results_path}")
    
    # Save metrics
    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump({
            'overall': metrics,
            'by_scene': metrics_by_scene,
        }, f, indent=2)
    print(f"Metrics saved to {metrics_path}")
    
    # Save report
    report_path = os.path.join(args.output_dir, "report.txt")
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Report saved to {report_path}")
    
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
