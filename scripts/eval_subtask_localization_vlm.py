#!/usr/bin/env python3
"""
Evaluate VLM global self-localization ability on sub-task samples.

Two task types are evaluated, both produced by
``scripts/collect_subtask_localization_samples.py``:

  * ``init_localization``: Given the agent's ego-centric init observation
    (front view; optionally also the left and right side views), select the
    init's correct location on a Bird's-Eye-View (BEV) map among 4 candidate
    points (A/B/C/D).

  * ``goal_localization``: Given the init observation AND the goal
    observation, with the init position already drawn on the BEV, select the
    goal's correct location on the BEV among 4 candidates (A/B/C/D).

The BEV rendering is done ONCE per scene (using the entire set of
reconstruction camera poses to compute the global view, mirroring
``scripts/visualize_reconstruction.py``). For each sample, the candidate
positions are projected onto the BEV and marked with prominent colored
circles labeled ``A``/``B``/``C``/``D``. For ``goal_localization``, the init
position is additionally drawn with a distinctive marker (green star), and
the agent's heading is shown with a small arrow.

Usage:
    python scripts/eval_subtask_localization_vlm.py \
        --samples_json eval/subtask_localization_samples.json \
        --output_dir outputs_subtask/localization \
        --base_url http://localhost:8011/v1 \
        --model_name Qwen/Qwen3.5-27B \
        --use_surrounding_view
"""

import argparse
import base64
import copy
import gc
import io
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from navigation.utils import RT_from_center, make_cubemap_from_base_orientation
from openai import OpenAI
from scripts.eval_vlm_provider import (
    answer_schema,
    apply_structured_output,
    make_client,
    sanitize_messages,
)
from scene import Scene
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel
from utils.visualize_utils import (
    bev_world_to_pixel,
    build_bev_projection_meta,
    camera_heading_from_rotation,
    render_bird_eye_view,
)


# ============================================================
# Constants
# ============================================================

VALID_ANSWERS = {'A', 'B', 'C', 'D'}

TASK_INIT = 'init_localization'
TASK_GOAL = 'goal_localization'

GUIDED_LOC_REGEX = r'\{"Thought":\s*"[^"]*",\s*"Answer":\s*"[ABCD]"\}'
GUIDED_LOC_SIMPLE_REGEX = r'\{"Answer":\s*"[ABCD]"\}'

# Marker colors (A/B/C/D) and the special init marker.
OPTION_MARKER_COLORS = {
    'A': (255, 64, 64),    # red
    'B': (255, 200, 0),    # yellow / amber
    'C': (64, 200, 255),   # cyan / blue
    'D': (180, 64, 255),   # purple
}
INIT_MARKER_COLOR = (0, 220, 60)  # bright green for init


# ============================================================
# Front / surrounding view rendering from a 3DGS scene
# ============================================================

class SceneRenderer:
    """Renders a small set of cubemap faces (front + optional left/right)."""

    def __init__(self, gaussians, pipeline, background, base_camera,
                 ape_code: int = -1000, face_size: int = 256):
        self.gaussians = gaussians
        self.pipeline = pipeline
        self.background = background
        self.base_camera = base_camera
        self.ape_code = ape_code
        self.face_size = face_size

    def make_camera_from_pose(self, position: List[float],
                              rotation: List[List[float]]) -> Camera:
        """Build a Camera at world position ``C`` with world-to-camera ``Rwc``."""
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
            image_name="eval_localization",
            resolution_scale=1.0,
            uid=999,
            trans=getattr(self.base_camera, "trans", np.array([0., 0., 0.])),
            scale=float(getattr(self.base_camera, "scale", 1.0)),
        )
        cam.camera_center = torch.tensor(C, dtype=torch.float32).cuda()
        return cam

    def _render_face_cam(self, face_cam) -> Image.Image:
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

    def render_views(self, position: List[float], rotation: List[List[float]],
                     face_names: Tuple[str, ...] = ("F",)) -> Dict[str, Image.Image]:
        """Render the requested cubemap faces at the given pose.

        ``face_names`` is any subset of {"F", "L", "R", "B", "U", "D"} per
        :func:`make_cubemap_from_base_orientation`.
        """
        cam = self.make_camera_from_pose(position, rotation)
        faces = make_cubemap_from_base_orientation(
            cam, face_size=self.face_size, use_base_as="F",
        )
        out: Dict[str, Image.Image] = {}
        for name in face_names:
            if name not in faces:
                continue
            out[name] = self._render_face_cam(faces[name])
        return out


# ============================================================
# BEV rendering / cropping helpers (mirrors visualize_reconstruction.py)
# ============================================================

def _camera_center_np(camera) -> np.ndarray:
    center = camera.camera_center
    if isinstance(center, torch.Tensor):
        center = center.detach().cpu().numpy()
    return np.asarray(center, dtype=np.float32)


def _auto_detect_up_axis(traj_points: np.ndarray) -> str:
    """Pick an up-axis from the trajectory's smallest-spread axis."""
    if traj_points is None or len(traj_points) < 2:
        return "Z"
    pts = np.asarray(traj_points, dtype=np.float32)
    x_range = pts[:, 0].max() - pts[:, 0].min()
    y_range = pts[:, 1].max() - pts[:, 1].min()
    z_range = pts[:, 2].max() - pts[:, 2].min()
    ranges = {"X": x_range, "Y": y_range, "Z": z_range}
    min_axis = min(ranges, key=ranges.get)
    return "Y" if min_axis == "Y" else "Z"


def _build_reconstruction_mask(alpha_map: np.ndarray, alpha_threshold: float = 0.1) -> np.ndarray:
    """Build a coarse, denoised reconstruction mask from the BEV alpha image.

    A self-contained simplified version of the helper in
    ``scripts/visualize_reconstruction.py`` (used purely for cropping).
    """
    from scipy import ndimage

    mask = (alpha_map >= float(alpha_threshold))
    if mask.any():
        mask = ndimage.binary_closing(mask, structure=np.ones((9, 9), dtype=bool))
        mask = ndimage.binary_fill_holes(mask)
        mask = ndimage.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    return mask.astype(bool)


def _compute_mask_bbox(mask: np.ndarray, padding_px: int = 32) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    h, w = mask.shape[:2]
    x0 = max(0, int(xs.min()) - padding_px)
    x1 = min(w, int(xs.max()) + padding_px + 1)
    y0 = max(0, int(ys.min()) - padding_px)
    y1 = min(h, int(ys.max()) + padding_px + 1)
    return x0, y0, x1, y1


def _crop_bounds(bounds, img_shape, crop_box, flip_y: bool = True):
    x_min, x_max, y_min, y_max = bounds
    h, w = img_shape[:2]
    x0, y0, x1, y1 = crop_box
    span_x = x_max - x_min
    span_y = y_max - y_min
    cropped_x_min = x_min + (x0 / max(w, 1)) * span_x
    cropped_x_max = x_min + (x1 / max(w, 1)) * span_x
    if flip_y:
        cropped_y_max = y_max - (y0 / max(h, 1)) * span_y
        cropped_y_min = y_max - (y1 / max(h, 1)) * span_y
    else:
        cropped_y_min = y_min + (y0 / max(h, 1)) * span_y
        cropped_y_max = y_min + (y1 / max(h, 1)) * span_y
    return (cropped_x_min, cropped_x_max, cropped_y_min, cropped_y_max)


class BEVMap:
    """Pre-rendered BEV image + projection metadata for one scene."""

    def __init__(self, image_np: np.ndarray, bounds, up_axis: str, map_meta,
                 flip_y: bool = True):
        if image_np.dtype != np.uint8:
            if image_np.max() <= 1.0:
                image_np = (image_np * 255).astype(np.uint8)
            else:
                image_np = image_np.astype(np.uint8)
        self.image_np = np.ascontiguousarray(image_np)
        self.bounds = tuple(float(b) for b in bounds)
        self.up_axis = up_axis
        self.map_meta = map_meta
        self.flip_y = bool(flip_y)

    @property
    def image(self) -> Image.Image:
        return Image.fromarray(self.image_np)

    @property
    def shape(self):
        return self.image_np.shape

    def world_to_pixel(self, world_pos) -> Tuple[float, float]:
        return bev_world_to_pixel(
            np.asarray(world_pos, dtype=np.float32),
            self.bounds,
            self.image_np.shape,
            up_axis=self.up_axis,
            flip_y=self.flip_y,
            map_meta=self.map_meta,
        )


def render_scene_bev(
    args: argparse.Namespace,
    gaussians,
    pipeline_params: PipelineParams,
    background,
    cameras: List,
    bev_resolution: int = 1024,
    bev_target_fov_deg: float = 30.0,
    crop_padding_px: int = 32,
) -> BEVMap:
    """Render a global BEV map for the given Gaussian scene + reconstruction cameras.

    The BEV is computed once per scene from the union of all reconstruction
    camera poses; no trajectory or other annotations are drawn here. Markers
    are added later, per sample.
    """
    if not cameras:
        raise RuntimeError("No reconstruction cameras provided for BEV rendering.")

    traj_points = np.asarray(
        [_camera_center_np(cam) for cam in cameras], dtype=np.float32
    )
    up_axis = (
        _auto_detect_up_axis(traj_points)
        if str(args.bev_up_axis).lower() == "auto"
        else args.bev_up_axis.upper()
    )
    print(f"  [BEV] up_axis = {up_axis}, n_cameras = {len(cameras)}")

    center = traj_points.mean(axis=0)
    pipeline = pipeline_params.extract(args)

    with torch.no_grad():
        map_img, bounds, _, _, map_aux = render_bird_eye_view(
            gaussians,
            pipeline,
            background,
            center,
            traj_points=traj_points,
            key_points=[traj_points[0], traj_points[-1]],
            size_meters=args.bev_size_meters,
            resolution=bev_resolution,
            focus_on_trajectory=True,
            padding_factor=args.bev_padding_factor,
            target_fov_deg=bev_target_fov_deg,
            up_axis=up_axis,
            return_aux=True,
        )

    alpha_map = np.squeeze(np.asarray(map_aux["alpha"], dtype=np.float32))
    crop_box = _compute_mask_bbox(_build_reconstruction_mask(alpha_map),
                                  padding_px=max(0, crop_padding_px))
    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        original_shape = map_img.shape
        map_img = map_img[y0:y1, x0:x1]
        bounds = _crop_bounds(bounds, original_shape, crop_box, flip_y=True)

    map_meta = build_bev_projection_meta(
        bounds, traj_points, up_axis=up_axis, target_fov_deg=bev_target_fov_deg,
    )
    return BEVMap(image_np=map_img, bounds=bounds, up_axis=up_axis, map_meta=map_meta)


# ============================================================
# Image utilities
# ============================================================

def encode_image_to_base64(image: Image.Image, fmt: str = "JPEG") -> str:
    """Encode a PIL Image to base64 string."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def annotate_image(img: Image.Image, label: str, label_bar_h: int = 32) -> Image.Image:
    """Draw a top label bar without changing the image resolution."""
    img = img.copy()
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    draw.rectangle([(0, 0), (img.width, label_bar_h)], fill=(0, 0, 0))
    bbox = font.getbbox(label)
    text_w = bbox[2] - bbox[0]
    draw.text((max(0, (img.width - text_w) // 2), 4), label,
              fill=(255, 255, 255), font=font)
    return img


def stack_images_horizontally(images: List[Image.Image], gap: int = 4,
                              bg: Tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    """Concatenate equal-height images horizontally with a small gap."""
    if len(images) == 1:
        return images[0]
    h = max(im.height for im in images)
    resized = [im if im.height == h else im.resize((int(im.width * h / im.height), h),
                                                   Image.LANCZOS)
               for im in images]
    total_w = sum(im.width for im in resized) + gap * max(0, len(resized) - 1)
    canvas = Image.new('RGB', (total_w, h), color=bg)
    x = 0
    for im in resized:
        canvas.paste(im, (x, 0))
        x += im.width + gap
    return canvas


# ============================================================
# BEV annotation: draw option markers (and optional init marker)
# ============================================================

def _load_marker_fonts() -> Tuple[ImageFont.FreeTypeFont, ImageFont.FreeTypeFont]:
    try:
        font_letter = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
        font_small = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except OSError:
        font_letter = ImageFont.load_default()
        font_small = ImageFont.load_default()
    return font_letter, font_small


def _draw_text_with_outline(draw: ImageDraw.ImageDraw, xy: Tuple[float, float],
                            text: str, font, fill=(255, 255, 255),
                            outline=(0, 0, 0), outline_width: int = 3) -> None:
    x, y = xy
    for dx in range(-outline_width, outline_width + 1):
        for dy in range(-outline_width, outline_width + 1):
            if dx == 0 and dy == 0:
                continue
            draw.text((x + dx, y + dy), text, font=font, fill=outline)
    draw.text((x, y), text, font=font, fill=fill)


def _draw_option_marker(draw: ImageDraw.ImageDraw, px: float, py: float,
                        letter: str, color, font_letter,
                        radius: int = 18, label_offset: Tuple[int, int] = (22, -22)) -> None:
    """Draw a filled circle for one option, with an outlined letter beside it."""
    # Outer outline ring (white) + inner colored circle
    draw.ellipse((px - radius - 3, py - radius - 3,
                  px + radius + 3, py + radius + 3),
                 fill=(255, 255, 255), outline=(0, 0, 0), width=2)
    draw.ellipse((px - radius, py - radius, px + radius, py + radius),
                 fill=color, outline=(0, 0, 0), width=2)
    # Centered dot for visibility
    draw.ellipse((px - 3, py - 3, px + 3, py + 3),
                 fill=(0, 0, 0))
    # Letter offset to top-right with black halo for readability on any BG
    lx = px + label_offset[0]
    ly = py + label_offset[1]
    _draw_text_with_outline(draw, (lx, ly), letter, font_letter,
                            fill=(255, 255, 255), outline=(0, 0, 0),
                            outline_width=3)


def _draw_init_marker(draw: ImageDraw.ImageDraw, px: float, py: float,
                      heading_px: Optional[Tuple[float, float]],
                      font_small,
                      radius: int = 16) -> None:
    """Draw the agent's init position with a distinctive marker (green star + heading)."""
    star = _star_polygon((px, py), r_out=radius + 8, r_in=(radius + 8) * 0.45, points=5)
    # White halo first
    draw.polygon(star, fill=(255, 255, 255), outline=(0, 0, 0))
    # Inner green star
    star_inner = _star_polygon((px, py), r_out=radius + 3, r_in=(radius + 3) * 0.45, points=5)
    draw.polygon(star_inner, fill=INIT_MARKER_COLOR, outline=(0, 70, 0))
    # Heading arrow (if provided)
    if heading_px is not None:
        hx, hy = heading_px
        # Outline first
        draw.line([(px, py), (hx, hy)], fill=(0, 0, 0), width=6)
        draw.line([(px, py), (hx, hy)], fill=INIT_MARKER_COLOR, width=3)
        _draw_arrow_head(draw, (px, py), (hx, hy),
                         color=INIT_MARKER_COLOR, outline=(0, 0, 0))
    _draw_text_with_outline(
        draw, (px + 22, py + 16), "Init", font_small,
        fill=(255, 255, 255), outline=(0, 0, 0), outline_width=3,
    )


def _star_polygon(center: Tuple[float, float], r_out: float, r_in: float,
                  points: int = 5, rotation_deg: float = -90.0) -> List[Tuple[float, float]]:
    cx, cy = center
    pts: List[Tuple[float, float]] = []
    for i in range(points * 2):
        r = r_out if i % 2 == 0 else r_in
        ang = math.radians(rotation_deg + i * (360.0 / (points * 2)))
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _draw_arrow_head(draw: ImageDraw.ImageDraw, p_from: Tuple[float, float],
                     p_to: Tuple[float, float], color, outline=(0, 0, 0),
                     size: float = 12.0) -> None:
    fx, fy = p_from
    tx, ty = p_to
    angle = math.atan2(ty - fy, tx - fx)
    a1 = angle + math.radians(155)
    a2 = angle - math.radians(155)
    p1 = (tx + size * math.cos(a1), ty + size * math.sin(a1))
    p2 = (tx + size * math.cos(a2), ty + size * math.sin(a2))
    poly = [(tx, ty), p1, p2]
    draw.polygon(poly, fill=color, outline=outline)


def annotate_bev_with_options(
    bev: BEVMap,
    options: Dict[str, Dict[str, Any]],
    init_pos: Optional[List[float]] = None,
    init_rotation: Optional[List[List[float]]] = None,
    *,
    title: Optional[str] = None,
    show_init_heading: bool = True,
) -> Image.Image:
    """Annotate the BEV with option markers (A/B/C/D) and optional init marker.

    Coordinates are projected through the per-scene ``bev`` projection meta.
    Args:
        show_init_heading: If True, draw heading arrow for init position (default: True).
    """
    bev_image = bev.image.convert('RGB').copy()
    draw = ImageDraw.Draw(bev_image, 'RGBA')
    font_letter, font_small = _load_marker_fonts()

    base = max(bev_image.width, bev_image.height)
    radius = max(12, int(base * 0.012))

    # Init marker (only when provided -- e.g. goal_localization task)
    if init_pos is not None:
        ipx, ipy = bev.world_to_pixel(init_pos)
        head_px = None
        if show_init_heading and init_rotation is not None:
            try:
                heading = camera_heading_from_rotation(
                    np.asarray(init_rotation, dtype=np.float32).T,
                    up_axis=bev.up_axis,
                )
            except Exception:
                heading = None
            if heading is not None:
                arrow_len_world = max(1.0, 0.04 * (bev.bounds[1] - bev.bounds[0]))
                head_world = np.asarray(init_pos, dtype=np.float32) + heading * arrow_len_world
                head_px = bev.world_to_pixel(head_world)
        _draw_init_marker(
            draw, ipx, ipy, heading_px=head_px,
            font_small=font_small, radius=radius,
        )

    for letter in ['A', 'B', 'C', 'D']:
        if letter not in options:
            continue
        pos = options[letter]['position']
        px, py = bev.world_to_pixel(pos)
        _draw_option_marker(
            draw, px, py, letter,
            color=OPTION_MARKER_COLORS.get(letter, (255, 64, 64)),
            font_letter=font_letter,
            radius=radius,
            label_offset=(int(radius * 1.5), int(-radius * 1.5)),
        )

    if title:
        bev_image = annotate_image(bev_image, title)

    return bev_image


# ============================================================
# Prompt building
# ============================================================

def _surrounding_view_clause(use_surrounding: bool) -> str:
    if not use_surrounding:
        return "an **init front-view image** captured at the starting position"
    return (
        "the agent's **init observations** captured at the starting position "
        "(front view; left side view; right side view -- three images side by side)"
    )


def build_system_prompt(task_type: str, use_cot: bool = True,
                        use_surrounding_view: bool = False) -> List[dict]:
    """Build the system prompt for the localization task."""
    if task_type == TASK_INIT:
        task_description = (
            "**Task -- Self Localization:**\n"
            "You are an expert spatial-reasoning agent in a 3D environment.\n"
            "You will be given:\n"
            f"  1. {_surrounding_view_clause(use_surrounding_view)}.\n"
            "  2. A **Bird's-Eye-View (BEV) map** of the entire scene with four "
            "candidate locations marked **A**, **B**, **C**, **D**.\n\n"
            "Your task is to determine which candidate (A/B/C/D) corresponds to "
            "the agent's actual position on the BEV map, based ONLY on the "
            "ego-centric init observation(s).\n"
        )
    else:  # goal_localization
        task_description = (
            "**Task -- Goal Localization:**\n"
            "You are an expert spatial-reasoning agent in a 3D environment.\n"
            "You will be given:\n"
            f"  1. {_surrounding_view_clause(use_surrounding_view)}.\n"
            "  2. A **goal observation** (front view at the target position).\n"
            "  3. A **Bird's-Eye-View (BEV) map** with the agent's current "
            "**Init position already marked (green star) along with its "
            "heading**, and four candidate goal locations marked "
            "**A**, **B**, **C**, **D**.\n\n"
            "Your task is to determine which candidate (A/B/C/D) corresponds to "
            "the goal's actual position on the BEV map, based on what is "
            "visible in the goal observation and the spatial relationship "
            "with the init position.\n"
        )

    observation_format = (
        "**Observation Format:**\n"
        "Ego-centric images are front-view (and optional side-view) renderings "
        "looking straight ahead from the camera. Each ego-centric image is "
        "annotated with its label (Init / Init-Left / Init-Right / Goal). "
        "The BEV map is an orthographic top-down image of the entire scene; "
        "candidate locations are large colored circles labeled A/B/C/D directly "
        "on the map.\n"
    )

    if use_cot:
        response_format = (
            "**Response Format (STRICT JSON):**\n"
            'You MUST respond with ONLY a valid JSON object in EXACTLY this format:\n'
            '{"Thought": "your detailed spatial reasoning here", "Answer": "A"}\n'
            "- 'Thought': Your step-by-step reasoning (escape quotes with backslash).\n"
            "- 'Answer': Exactly one letter -- A, B, C, or D.\n"
            "- Do NOT add any text before or after the JSON object.\n"
        )
    else:
        response_format = (
            "**Response Format (STRICT JSON):**\n"
            'You MUST respond with ONLY a valid JSON object in EXACTLY this format:\n'
            '{"Answer": "A"}\n'
            "- 'Answer': Exactly one letter -- A, B, C, or D.\n"
            "- Do NOT add any text before or after the JSON object.\n"
        )

    system_text = (
        f"{task_description}\n"
        f"{observation_format}\n"
        f"{response_format}"
    )
    return [{"role": "system", "content": [{"type": "text", "text": system_text}]}]


def _image_part(b64: str, name: str) -> dict:
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/jpeg;base64,{b64}",
            "detail": "high",
            "name": name,
        },
    }


def build_user_prompt(
    *,
    task_type: str,
    init_views_b64: Dict[str, str],
    bev_b64: str,
    goal_image_b64: Optional[str] = None,
) -> List[dict]:
    """Build the user message for one localization sample.

    ``init_views_b64`` is a dict like ``{"F": ..., "L": ..., "R": ...}`` whose
    presence depends on ``--use_surrounding_view``.
    """
    content: List[dict] = []

    if 'F' in init_views_b64:
        content.append({"type": "text",
                        "text": "**Init Observation -- front view:**"})
        content.append(_image_part(init_views_b64['F'], "init_front"))
    if 'L' in init_views_b64:
        content.append({"type": "text",
                        "text": "**Init Observation -- left side view:**"})
        content.append(_image_part(init_views_b64['L'], "init_left"))
    if 'R' in init_views_b64:
        content.append({"type": "text",
                        "text": "**Init Observation -- right side view:**"})
        content.append(_image_part(init_views_b64['R'], "init_right"))

    if task_type == TASK_GOAL:
        if goal_image_b64 is None:
            raise ValueError("goal_image_b64 is required for goal_localization")
        content.append({"type": "text",
                        "text": "\n**Goal Observation** (front view at the target position):"})
        content.append(_image_part(goal_image_b64, "goal_front"))

    if task_type == TASK_INIT:
        bev_caption = (
            "\n**BEV Map** with four candidate **init** locations "
            "(A/B/C/D). Pick the one that matches the agent's actual "
            "position based on the init observation(s) above."
        )
    else:
        bev_caption = (
            "\n**BEV Map** with the agent's current **init position marked "
            "as a green star** (with heading) and four candidate **goal** "
            "locations (A/B/C/D). Pick the one that matches the goal "
            "observation."
        )
    content.append({"type": "text", "text": bev_caption})
    content.append(_image_part(bev_b64, "bev_map"))

    final_q = (
        "\nWhich candidate (A, B, C, or D) is the correct "
        f"{'init' if task_type == TASK_INIT else 'goal'} location on the BEV map?\n"
        "**IMPORTANT: Respond with ONLY a valid JSON object, no other text.**"
    )
    content.append({"type": "text", "text": final_q})

    return [{"role": "user", "content": content}]


# ============================================================
# Response parsing
# ============================================================

def extract_answer(llm_output: str) -> Optional[str]:
    """Extract the predicted A/B/C/D from VLM output."""
    if not llm_output:
        return None
    txt = llm_output.strip()

    try:
        data = json.loads(txt)
        ans = str(data.get("Answer", data.get("answer", ""))).strip().upper()
        if ans in VALID_ANSWERS:
            return ans
    except (json.JSONDecodeError, TypeError, AttributeError):
        pass

    m = re.search(r'\{[^{}]*"Answer"[^{}]*\}', txt, re.DOTALL | re.IGNORECASE)
    if m:
        try:
            data = json.loads(m.group())
            ans = str(data.get("Answer", data.get("answer", ""))).strip().upper()
            if ans in VALID_ANSWERS:
                return ans
        except (json.JSONDecodeError, TypeError, AttributeError):
            pass

    m = re.search(r'"Answer"\s*:\s*"([ABCD])"', txt, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    m = re.search(r'[Aa]nswer[:\s]+([ABCD])(?:[^A-Za-z]|$)', txt)
    if m:
        return m.group(1).upper()

    return None


# ============================================================
# Per-sample debug visualization
# ============================================================

def visualize_localization_sample(
    *,
    init_view_strip: Image.Image,
    goal_image: Optional[Image.Image],
    bev_annotated: Image.Image,
    sample_id: str,
    task_type: str,
    correct_answer: str,
    pred_answer: Optional[str],
    distance_init_goal: float,
    save_path: str,
    cell_h: int = 320,
) -> None:
    """Save a single annotated visualization of one sample for debugging."""
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except (IOError, OSError):
        font = ImageFont.load_default()

    is_correct = (pred_answer == correct_answer) if pred_answer else False
    title_color = (100, 255, 100) if is_correct else (255, 100, 100)

    # Resize ego-centric strip to share height
    def _resize_h(img: Image.Image, h: int) -> Image.Image:
        if img.height == h:
            return img
        return img.resize((max(1, int(img.width * h / img.height)), h), Image.LANCZOS)

    parts: List[Image.Image] = [_resize_h(init_view_strip, cell_h)]
    if goal_image is not None:
        parts.append(_resize_h(goal_image, cell_h))
    parts.append(_resize_h(bev_annotated, cell_h))
    strip = stack_images_horizontally(parts, gap=6, bg=(20, 20, 20))

    title_h = 36
    canvas = Image.new('RGB', (strip.width, strip.height + title_h),
                       color=(20, 20, 20))
    canvas.paste(strip, (0, title_h))
    draw = ImageDraw.Draw(canvas)
    title_text = (
        f"{sample_id}  |  task: {task_type}  |  "
        f"init->goal: {distance_init_goal:.2f} m  |  "
        f"GT: {correct_answer}   Pred: {pred_answer or '?'}"
    )
    draw.text((8, 8), title_text, fill=title_color, font=font)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path, quality=92)


# ============================================================
# Metrics
# ============================================================

def _distance_bucket(distance: float) -> str:
    if distance < 5.0:
        return "<5m"
    if distance < 10.0:
        return "5-10m"
    if distance < 15.0:
        return "10-15m"
    if distance < 20.0:
        return "15-20m"
    return ">=20m"


def compute_metrics(all_results: List[Dict]) -> Dict[str, Any]:
    """Compute overall and breakdown metrics for the localization task."""
    total = len(all_results)
    correct = sum(1 for r in all_results if r.get('correct'))
    parse_failures = sum(1 for r in all_results if r.get('pred_answer') is None)

    per_task_total = Counter()
    per_task_correct = Counter()
    for r in all_results:
        t = r.get('task_type', 'unknown')
        per_task_total[t] += 1
        if r.get('correct'):
            per_task_correct[t] += 1

    per_label_total = Counter()
    per_label_correct = Counter()
    for r in all_results:
        gt = r['correct_answer']
        per_label_total[gt] += 1
        if r.get('correct'):
            per_label_correct[gt] += 1

    per_distance_total = Counter()
    per_distance_correct = Counter()
    for r in all_results:
        bucket = _distance_bucket(float(r.get('distance_init_goal', 0.0)))
        per_distance_total[bucket] += 1
        if r.get('correct'):
            per_distance_correct[bucket] += 1

    distractor_chosen = Counter()
    distractor_available = Counter()
    for r in all_results:
        gt = r['correct_answer']
        for lbl, opt in r.get('options', {}).items():
            if lbl == gt:
                continue
            kind = opt.get('distractor_type', 'unknown')
            distractor_available[kind] += 1
            if r.get('pred_answer') == lbl:
                distractor_chosen[kind] += 1

    confusion = {gt: {pred: 0 for pred in ['A', 'B', 'C', 'D', 'None']}
                 for gt in ['A', 'B', 'C', 'D']}
    for r in all_results:
        gt = r['correct_answer']
        pred = r.get('pred_answer') or 'None'
        if gt in confusion:
            confusion[gt][pred] += 1

    return {
        'total_samples': total,
        'correct': correct,
        'accuracy': correct / max(total, 1),
        'parse_failures': parse_failures,
        'parse_success_rate': 1.0 - parse_failures / max(total, 1),
        'random_baseline': 0.25,
        'per_task_accuracy': {
            t: per_task_correct[t] / max(per_task_total[t], 1)
            for t in sorted(per_task_total)
        },
        'per_task_count': dict(per_task_total),
        'per_gt_label_accuracy': {
            lbl: per_label_correct[lbl] / max(per_label_total[lbl], 1)
            for lbl in sorted(per_label_total)
        },
        'per_gt_label_count': dict(per_label_total),
        'per_distance_accuracy': {
            b: per_distance_correct[b] / max(per_distance_total[b], 1)
            for b in sorted(per_distance_total)
        },
        'per_distance_count': dict(per_distance_total),
        'distractor_confusion': {
            kind: distractor_chosen[kind] / max(distractor_available[kind], 1)
            for kind in sorted(distractor_available)
        },
        'distractor_chosen_count': dict(distractor_chosen),
        'distractor_available_count': dict(distractor_available),
        'confusion_matrix': confusion,
    }


def format_metrics_report(metrics: Dict) -> str:
    """Format metrics as a human-readable report."""
    lines = []
    lines.append("=" * 60)
    lines.append("BEV LOCALIZATION EVALUATION RESULTS")
    lines.append("=" * 60)
    lines.append(f"\nTotal samples:      {metrics['total_samples']}")
    lines.append(f"Correct:            {metrics['correct']}")
    lines.append(f"Accuracy:           {metrics['accuracy']:.4f}")
    lines.append(f"Random baseline:    {metrics['random_baseline']:.4f}")
    lines.append(f"Parse failures:     {metrics['parse_failures']}")
    lines.append(f"Parse success rate: {metrics['parse_success_rate']:.4f}")

    if metrics.get('per_task_accuracy'):
        lines.append("\n--- Per Task-Type Accuracy ---")
        for t in sorted(metrics['per_task_accuracy']):
            acc = metrics['per_task_accuracy'][t]
            cnt = metrics['per_task_count'].get(t, 0)
            lines.append(f"  {t:24s}: {acc:.4f}  (n={cnt})")

    lines.append("\n--- Per GT-Label Accuracy ---")
    for lbl in sorted(metrics.get('per_gt_label_accuracy', {})):
        acc = metrics['per_gt_label_accuracy'][lbl]
        cnt = metrics['per_gt_label_count'].get(lbl, 0)
        lines.append(f"  {lbl}: {acc:.4f}  (n={cnt})")

    if metrics.get('per_distance_accuracy'):
        lines.append("\n--- Per init->goal Distance Bucket Accuracy ---")
        for bucket in ["<5m", "5-10m", "10-15m", "15-20m", ">=20m"]:
            if bucket in metrics['per_distance_accuracy']:
                acc = metrics['per_distance_accuracy'][bucket]
                cnt = metrics['per_distance_count'].get(bucket, 0)
                lines.append(f"  {bucket:8s}: {acc:.4f}  (n={cnt})")

    lines.append("\n--- Distractor Confusion (rate chosen when present) ---")
    for kind in sorted(metrics.get('distractor_confusion', {})):
        rate = metrics['distractor_confusion'][kind]
        chosen = metrics['distractor_chosen_count'].get(kind, 0)
        avail = metrics['distractor_available_count'].get(kind, 0)
        lines.append(f"  {kind:20s}: {rate:.4f}  ({chosen}/{avail})")

    lines.append("\n--- Confusion Matrix (rows=GT, cols=Predicted) ---")
    labels = ['A', 'B', 'C', 'D', 'None']
    lines.append("      " + "  ".join([f"{l:>5s}" for l in labels]))
    for gt in ['A', 'B', 'C', 'D']:
        if gt in metrics.get('confusion_matrix', {}):
            row = metrics['confusion_matrix'][gt]
            vals = "  ".join([f"{row.get(p, 0):>5d}" for p in labels])
            lines.append(f"  {gt}:  {vals}")

    lines.append("=" * 60)
    return "\n".join(lines)


# ============================================================
# Per-scene evaluation loop
# ============================================================

def evaluate_samples(
    samples: List[Dict],
    renderer: SceneRenderer,
    bev: BEVMap,
    client: OpenAI,
    model_name: str,
    *,
    temperature: Optional[float] = None,
    use_cot: bool = True,
    use_guided_decoding: bool = True,
    use_surrounding_view: bool = False,
    show_init_heading: bool = True,
    output_dir: Optional[str] = None,
    save_images: bool = False,
    save_vis: bool = True,
    max_retries: int = 3,
    provider: str = 'vllm',
) -> Tuple[List[Dict], Dict]:
    """Run localization eval on all samples for a single scene/renderer/BEV."""

    guided_regex = GUIDED_LOC_REGEX if use_cot else GUIDED_LOC_SIMPLE_REGEX
    response_schema = answer_schema(["A", "B", "C", "D"], use_cot=use_cot)

    vis_dir = images_dir = None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        if save_vis:
            vis_dir = os.path.join(output_dir, "vis")
            os.makedirs(vis_dir, exist_ok=True)
        if save_images:
            images_dir = os.path.join(output_dir, "images")
            os.makedirs(images_dir, exist_ok=True)
        bev_save_path = os.path.join(output_dir, "scene_bev.jpg")
        try:
            bev.image.save(bev_save_path, quality=92)
        except Exception as exc:
            print(f"  [BEV save warning] {exc}")

    # Cache the system prompts (only depend on task_type & flags, not per sample).
    system_prompt_cache: Dict[Tuple[str, bool, bool], List[dict]] = {}

    init_face_names: Tuple[str, ...] = ("F", "L", "R") if use_surrounding_view else ("F",)

    all_results: List[Dict] = []

    for sample_idx, sample in enumerate(tqdm(samples, desc="Evaluating localization")):
        sample_id = sample.get('sample_id', f"sample_{sample.get('global_id', sample_idx)}")
        task_type = sample.get('task_type', TASK_INIT)
        init_pos = sample['init_position']
        init_rot = sample['init_rotation']
        goal_pos = sample['goal_position']
        goal_rot = sample['goal_rotation']
        correct_answer = sample['correct_answer']
        options = sample['options']
        distance_init_goal = float(sample.get('distance_init_goal', 0.0))

        # ---- 1. Render init ego-centric views ----
        with torch.no_grad():
            init_views = renderer.render_views(init_pos, init_rot,
                                               face_names=init_face_names)

        annotated_views: Dict[str, Image.Image] = {}
        view_label = {"F": "Init", "L": "Init-Left", "R": "Init-Right"}
        for face in init_face_names:
            if face in init_views:
                annotated_views[face] = annotate_image(
                    init_views[face], view_label.get(face, f"Init-{face}"),
                )
        init_views_b64 = {face: encode_image_to_base64(img)
                          for face, img in annotated_views.items()}

        # Strip used both for prompt (already encoded above) and visualization
        init_strip = stack_images_horizontally(
            [annotated_views[f] for f in init_face_names if f in annotated_views],
            gap=4,
        )

        # ---- 2. Goal image (only for goal_localization) ----
        goal_b64: Optional[str] = None
        goal_img_annotated: Optional[Image.Image] = None
        if task_type == TASK_GOAL:
            with torch.no_grad():
                goal_img = renderer.render_views(goal_pos, goal_rot,
                                                 face_names=("F",))["F"]
            goal_img_annotated = annotate_image(goal_img, "Goal")
            goal_b64 = encode_image_to_base64(goal_img_annotated)

        # ---- 3. Annotate the BEV with option markers (and init for goal task) ----
        if task_type == TASK_GOAL:
            bev_annotated = annotate_bev_with_options(
                bev,
                options=options,
                init_pos=init_pos,
                init_rotation=init_rot,
                show_init_heading=show_init_heading,
            )
        else:
            bev_annotated = annotate_bev_with_options(bev, options=options, show_init_heading=show_init_heading)
        bev_b64 = encode_image_to_base64(bev_annotated)

        # ---- 4. Save raw per-sample images if requested ----
        if save_images and images_dir:
            s_dir = os.path.join(images_dir, sample_id)
            os.makedirs(s_dir, exist_ok=True)
            for face, img in annotated_views.items():
                img.save(os.path.join(s_dir, f"init_{face}.jpg"), quality=92)
            if goal_img_annotated is not None:
                goal_img_annotated.save(os.path.join(s_dir, "goal.jpg"), quality=92)
            bev_annotated.save(os.path.join(s_dir, "bev_annotated.jpg"), quality=92)

        # ---- 5. Build prompt ----
        cache_key = (task_type, use_cot, use_surrounding_view)
        if cache_key not in system_prompt_cache:
            system_prompt_cache[cache_key] = build_system_prompt(
                task_type=task_type,
                use_cot=use_cot,
                use_surrounding_view=use_surrounding_view,
            )
        user_prompt = build_user_prompt(
            task_type=task_type,
            init_views_b64=init_views_b64,
            bev_b64=bev_b64,
            goal_image_b64=goal_b64,
        )
        messages = system_prompt_cache[cache_key] + user_prompt

        # ---- 6. Query VLM ----
        pred_answer: Optional[str] = None
        response_text = ""
        error: Optional[str] = None

        for attempt in range(max_retries):
            try:
                request_kwargs: Dict[str, Any] = {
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
                if attempt < max_retries - 1:
                    time.sleep(0.5)
            except Exception as e:
                error = str(e)
                if attempt < max_retries - 1:
                    time.sleep(1.0)

        is_correct = (pred_answer == correct_answer) if pred_answer else False

        result: Dict[str, Any] = {
            'sample_id': sample_id,
            'global_id': sample.get('global_id', sample_idx),
            'source_scene': sample.get('source_scene', ''),
            'task_type': task_type,
            'distance_init_goal': distance_init_goal,
            'correct_answer': correct_answer,
            'pred_answer': pred_answer,
            'correct': is_correct,
            'response_text': response_text,
            'options': {
                k: {k2: v2 for k2, v2 in v.items() if k2 not in ('position', 'rotation')}
                for k, v in options.items()
            },
        }
        if error:
            result['error'] = error
        all_results.append(result)

        # ---- 7. Visualization ----
        if vis_dir:
            vis_path = os.path.join(vis_dir, f"{sample_id}.jpg")
            try:
                visualize_localization_sample(
                    init_view_strip=init_strip,
                    goal_image=goal_img_annotated,
                    bev_annotated=bev_annotated,
                    sample_id=sample_id,
                    task_type=task_type,
                    correct_answer=correct_answer,
                    pred_answer=pred_answer,
                    distance_init_goal=distance_init_goal,
                    save_path=vis_path,
                )
            except Exception as e:
                print(f"  [Vis warning] {sample_id}: {e}")

        running_correct = sum(1 for r in all_results if r.get('correct'))
        evaluated = len(all_results)
        print(
            f"  [{sample_idx + 1}/{len(samples)}] task={task_type} "
            f"Acc: {running_correct}/{evaluated} "
            f"({100 * running_correct / max(evaluated, 1):.2f}%)"
        )

        if (sample_idx + 1) % 50 == 0:
            torch.cuda.empty_cache()

    return all_results, compute_metrics(all_results)


# ============================================================
# Multi-scene helpers (parallels eval_subtask_subgoal_vlm.py)
# ============================================================

def sanitize_path_component(value: str) -> str:
    value = str(value or "unknown")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "unknown"


def infer_iteration_from_checkpoint(checkpoint_path: str) -> Optional[int]:
    if not checkpoint_path:
        return None
    match = re.search(r"iteration_(\d+)", checkpoint_path)
    return int(match.group(1)) if match else None


def load_cfg_args(model_path: str) -> Optional[argparse.Namespace]:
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


def build_scene_args(args: argparse.Namespace, scene_name: str,
                     scene_samples: List[Dict]) -> argparse.Namespace:
    """Build a per-scene args namespace for loading the correct 3DGS scene."""
    sample_model_paths = sorted({s.get("model_path", "")
                                 for s in scene_samples if s.get("model_path")})
    if len(sample_model_paths) > 1:
        print(f"[Warning] Scene {scene_name} has multiple model_path values; "
              f"using {sample_model_paths[0]}")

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
    source_from_data_root = (
        os.path.join(data_root, scene_name)
        if data_root and scene_name != "default_scene" else ""
    )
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
        scene_args.iteration = (
            inferred_iteration if inferred_iteration is not None else args.iteration
        )

    return scene_args


def load_scene_renderer_and_bev(
    args: argparse.Namespace,
    model_params: ModelParams,
    pipeline_params: PipelineParams,
    scene_name: str,
    scene_samples: List[Dict],
) -> Tuple[SceneRenderer, BEVMap, Any, Any]:
    """Load a scene, build the SceneRenderer and the per-scene BEV map."""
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

    print(f"Rendering scene-level BEV ({len(train_cameras)} cameras) ...")
    bev = render_scene_bev(
        args=scene_args,
        gaussians=gaussians,
        pipeline_params=pipeline_params,
        background=background,
        cameras=train_cameras,
        bev_resolution=args.bev_resolution,
        bev_target_fov_deg=args.bev_target_fov_deg,
        crop_padding_px=args.bev_crop_padding_px,
    )

    return renderer, bev, scene, gaussians


# ============================================================
# Entry point
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate VLM global localization on BEV (init / goal)"
    )

    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--ape", default=-1000, type=int)

    parser.add_argument("--samples_json", type=str, required=True,
                        help="Path to localization samples JSON file")
    parser.add_argument("--output_dir", type=str, default="outputs_subtask/localization",
                        help="Directory for evaluation outputs")
    parser.add_argument("--data_root", type=str, default="data",
                        help="Root for source data; uses <data_root>/<source_scene> in batch mode")

    # Task / prompt switches
    parser.add_argument("--task_types", type=str, nargs="*",
                        default=[TASK_INIT, TASK_GOAL],
                        choices=[TASK_INIT, TASK_GOAL],
                        help="Which task types to evaluate (default: both)")
    parser.add_argument("--use_cot", action="store_true", default=True,
                        help="Use chain-of-thought reasoning")
    parser.add_argument("--no_cot", action="store_true",
                        help="Disable chain-of-thought reasoning")
    parser.add_argument("--use_guided_decoding", action="store_true", default=True,
                        help="Use guided (regex-constrained) decoding")
    parser.add_argument("--no_guided_decoding", action="store_true",
                        help="Disable guided decoding")
    parser.add_argument("--use_surrounding_view", action="store_true",
                        help="Also include left+right side views of the init pose")
    parser.add_argument("--show_init_heading", action="store_true", default=True,
                        help="Show heading arrow on BEV for init position (default: True)")
    parser.add_argument("--no_show_init_heading", action="store_true",
                        help="Hide heading arrow on BEV for init position")

    # Output / vis
    parser.add_argument("--save_images", action="store_true",
                        help="Save all rendered images for debugging")
    parser.add_argument("--save_vis", action="store_true", default=True,
                        help="Save annotated visualizations")
    parser.add_argument("--no_vis", action="store_true",
                        help="Disable visualization saving")

    # Sample / rendering knobs
    parser.add_argument("--max_samples", type=int, default=-1,
                        help="Max samples to evaluate (-1 = all)")
    parser.add_argument("--init_viewpoint", default=500, type=int,
                        help="Base camera viewpoint index")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--face_size", type=int, default=256,
                        help="Rendered ego-centric face size in pixels")

    # BEV knobs
    parser.add_argument("--bev_resolution", type=int, default=1024,
                        help="BEV map resolution (pixels)")
    parser.add_argument("--bev_target_fov_deg", type=float, default=30.0,
                        help="Top-down camera FOV used to render the BEV")
    parser.add_argument("--bev_size_meters", type=float, default=50.0,
                        help="Fallback BEV size if no points are available")
    parser.add_argument("--bev_padding_factor", type=float, default=0.2,
                        help="Padding factor around the trajectory for BEV bounds")
    parser.add_argument("--bev_crop_padding_px", type=int, default=32,
                        help="Padding (px) around the cropped BEV reconstruction mask")
    parser.add_argument("--bev_up_axis", type=str, default="auto",
                        choices=["auto", "Y", "Z"],
                        help="Up-axis for the BEV (auto-detected by default)")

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
    use_surrounding_view = bool(args.use_surrounding_view)
    show_init_heading = not args.no_show_init_heading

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

    if args.task_types:
        task_filter = set(args.task_types)
        samples = [s for s in samples if s.get('task_type', TASK_INIT) in task_filter]
        print(f"Loaded {len(samples)} samples (task_types = {sorted(task_filter)})")
    else:
        print(f"Loaded {len(samples)} samples")

    if args.max_samples > 0:
        samples = samples[:args.max_samples]
        print(f"Capped to {len(samples)} samples")

    if not samples:
        print("[Error] No samples found.")
        return

    client, provider, resolved_base_url = make_client(
        model_name=args.model_name,
        provider=args.provider,
        api_key=args.api_key,
        base_url=args.base_url,
    )

    model_output_name = sanitize_path_component(args.model_name)
    args.output_dir = os.path.join(args.output_dir, model_output_name)

    print("\nStarting evaluation:")
    print(f"  Surrounding view:    {use_surrounding_view}")
    print(f"  CoT:                 {use_cot}")
    print(f"  Guided decoding:     {use_guided_decoding}")
    print(f"  Show init heading:   {show_init_heading}")
    print(f"  Total samples:       {len(samples)}")
    print(f"  Model:               {args.model_name}")
    print(f"  Provider:            {provider}")
    print(f"  Base URL:            {resolved_base_url}")
    print(f"  Face size:           {args.face_size}")
    print(f"  BEV resolution:      {args.bev_resolution}")
    print(f"  Save vis:            {save_vis}")
    print()

    scene_groups = group_samples_by_scene(samples)
    print(f"Evaluating {len(scene_groups)} scene group(s): "
          f"{', '.join(scene_groups.keys())}")

    all_results: List[Dict] = []
    metrics_by_scene: Dict[str, Dict] = {}
    reports_by_scene: Dict[str, str] = {}

    for scene_name, scene_samples in scene_groups.items():
        scene_output_dir = os.path.join(
            args.output_dir, sanitize_path_component(scene_name)
        )
        renderer = scene = gaussians = bev = None
        try:
            renderer, bev, scene, gaussians = load_scene_renderer_and_bev(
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
                    bev=bev,
                    client=client,
                    model_name=args.model_name,
                    temperature=args.temperature,
                    use_cot=use_cot,
                    use_guided_decoding=use_guided_decoding,
                    use_surrounding_view=use_surrounding_view,
                    show_init_heading=show_init_heading,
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
            del bev
            torch.cuda.empty_cache()
            gc.collect()

    metrics = compute_metrics(all_results)

    report_sections = [format_metrics_report(metrics)]
    if metrics_by_scene:
        for scene_name in sorted(metrics_by_scene):
            report_sections.append(
                f"\n\nSCENE: {scene_name}\n{reports_by_scene[scene_name]}"
            )
    report = "\n".join(report_sections)
    print(report)

    os.makedirs(args.output_dir, exist_ok=True)

    results_path = os.path.join(args.output_dir, "results.json")
    with open(results_path, 'w') as f:
        json.dump({
            'config': {
                'samples_json': args.samples_json,
                'model_name': args.model_name,
                'data_root': args.data_root,
                'use_cot': use_cot,
                'use_guided_decoding': use_guided_decoding,
                'use_surrounding_view': use_surrounding_view,
                'task_types': list(args.task_types),
                'face_size': args.face_size,
                'bev_resolution': args.bev_resolution,
                'bev_target_fov_deg': args.bev_target_fov_deg,
                'bev_padding_factor': args.bev_padding_factor,
                'bev_up_axis': args.bev_up_axis,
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
