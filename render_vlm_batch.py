"""Batched VLM evaluation script.

Highlights / accelerations vs. ``render_vlm.py``:

* ``--scenes`` accepts multiple scenes; each is loaded once, then **all** of its
  cases are evaluated before the next scene is loaded.
* ``--batch_size`` cases are advanced **in lock-step**. At every navigation
  step the GPU rendering is done sequentially case-by-case (single-GPU
  constraint) but the (latency-dominated) VLM HTTP requests are issued
  **concurrently** via ``ThreadPoolExecutor``.
* Pose optimisation is **skipped** here (the expensive Adam loop). Run
  ``pose_opt_batch.py`` afterwards to apply pose-opt to every saved case in
  one go (per-scene Gaussian load, just like rendering).
* Only the cube-faces actually requested by ``observation_config`` are
  rendered; depth / panorama / back / up / down rendering is skipped when
  unused. (Default config of the original script only needs F/L/R, giving a
  ~2x rendering speedup per step on its own.)
* Goal images are cached to disk **and** in-memory per ``goal_uid`` so that
  cases sharing a goal pay the rendering cost only once.
* DINO similarity (single shared model) is computed sequentially but with a
  small per-case overhead.

Usage example::

    python render_vlm_batch.py \
        --outputs_root outputs \
        --data_root data \
        --scenes 24_Clark 28_Garland 30_Gilman \
        --VLM \
        --batch_size 8 \
        --uid_pth cases_random/uid_lst_generated.csv \
        --keypoint_subdir cases_random/keypoints \
        --render_name qwen3.5_27b/cases_random \
        --max_steps 100

The ``--outputs_root`` and ``--data_root`` arguments are used to automatically
compute ``model_path`` and ``source_path`` for each scene in ``--scenes``.
"""

import os
import io
import gc
import csv
import sys
import json
import math
import time
import copy
import threading
import subprocess
from os import makedirs
from argparse import ArgumentParser, Namespace
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import imageio
import torch
import torchvision
import py360convert as py360
from PIL import Image
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import Scene
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel

from navigation.similarity import DINO_Similarity
from navigation.simulation import ActionSimulator
from navigation.vlm import VLMAgent
from navigation.utils import (
    RT_from_center,
    local_axes_from_Rwc,
    make_cubemap_from_base_orientation,
    save_everything,
    vis_depth,
)


# ---------------------------------------------------------------------------
# CUDA device selection (mirrors render_vlm.py)
# ---------------------------------------------------------------------------
_cmd = 'nvidia-smi -q -d Memory |grep -A4 GPU|grep Used'
try:
    _result = subprocess.run(_cmd, shell=True, stdout=subprocess.PIPE).stdout.decode().split('\n')
    _used = [int(x.split()[2]) for x in _result[:-1]]
    if _used:
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(int(np.argmin(_used))))
except Exception:
    pass
os.system('echo CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES')


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
import random
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Logging helper (one log file per case; flushed immediately)
# ---------------------------------------------------------------------------
_log_locks: Dict[str, threading.Lock] = {}
_log_locks_lock = threading.Lock()


def _get_log_lock(path: str) -> threading.Lock:
    with _log_locks_lock:
        lock = _log_locks.get(path)
        if lock is None:
            lock = threading.Lock()
            _log_locks[path] = lock
        return lock


def log(path: str, *message):
    with _get_log_lock(path):
        text = "".join(map(str, message))
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


# ---------------------------------------------------------------------------
# Scene loading helpers
# ---------------------------------------------------------------------------
def _read_scene_cfg(scene_model_path: str) -> Namespace:
    cfg_path = os.path.join(scene_model_path, "cfg_args")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"cfg_args not found at {cfg_path}")
    with open(cfg_path, "r") as f:
        text = f.read()
    return eval(text)


def _make_dataset_for_scene(template_args: Namespace, scene_model_path: str, scene_source_path: str) -> Namespace:
    """Build a per-scene argparse Namespace by merging the global CLI args
    with the scene-specific ``cfg_args`` file."""
    scene_cfg = _read_scene_cfg(scene_model_path)
    merged = vars(scene_cfg).copy()
    for k, v in vars(template_args).items():
        if v is not None or k not in merged:
            merged[k] = v
    merged["model_path"] = scene_model_path
    merged["_model_path"] = scene_model_path
    merged["source_path"] = scene_source_path
    merged["_source_path"] = scene_source_path
    return Namespace(**merged)


def _build_dataset_params(scene_args: Namespace):
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    PipelineParams(parser)
    return model.extract(scene_args)


def load_scene(scene_model_path: str, scene_source_path: str, template_args: Namespace, iteration: int):
    """Load Gaussian model + Scene for one map. Returns
    ``(dataset, gaussians, scene_obj, background, depth_scale)``."""
    scene_args = _make_dataset_for_scene(template_args, scene_model_path, scene_source_path)
    dataset = _build_dataset_params(scene_args)

    gaussians = GaussianModel(dataset)
    scene_obj = Scene(
        dataset,
        gaussians,
        load_iteration=iteration,
        shuffle=False,
        resolution_scales=dataset.resolution_scales,
        load_images=False,
    )
    gaussians.eval()

    if dataset.random_background:
        bg_color = [np.random.random(), np.random.random(), np.random.random()]
    elif dataset.white_background:
        bg_color = [1.0, 1.0, 1.0]
    else:
        bg_color = [0.0, 0.0, 0.0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    if not os.path.exists(dataset.model_path):
        os.makedirs(dataset.model_path)

    return dataset, gaussians, scene_obj, background, scene_obj.coordinate_inv_scaling


# ---------------------------------------------------------------------------
# Per-case state container
# ---------------------------------------------------------------------------
@dataclass
class CaseState:
    init_uid: str
    goal_uid: str

    view: Camera
    init_view: Camera

    goal_image: Image.Image
    b64_goal: str
    goal_location: np.ndarray
    init_pose: dict

    vlm_agent: VLMAgent
    action_simulator: Optional[ActionSimulator]

    render_path: str
    log_path: str

    case_start_T: float

    idx: int = 0
    angle_total: float = 0.0
    cmd: Optional[str] = None
    traj_length: float = 0.0

    action_history: List[str] = field(default_factory=list)
    traj_history: List[list] = field(default_factory=list)
    rotation_history: List[list] = field(default_factory=list)
    similarity_scores: List[float] = field(default_factory=list)
    goal_distances: List[float] = field(default_factory=list)
    video_frames: List[Image.Image] = field(default_factory=list)

    pending_actions: List[str] = field(default_factory=list)
    pending_response_text: str = ""
    pending_model_input: Any = None

    img_front: Optional[Image.Image] = None
    last_step_info: Optional[dict] = None

    finished: bool = False
    finish_reason: str = ""
    vlm_call_count: int = 0


# ---------------------------------------------------------------------------
# Rendering helpers (only requested cube faces)
# ---------------------------------------------------------------------------
def _required_faces(obs_config: Dict[str, bool]) -> List[str]:
    """Return the cube-face keys that actually need to be rendered for
    a given observation_config dict. ``F`` is always included (front-view
    needed for video / DINO / history grid)."""
    if obs_config.get('include_pano', False):
        return ['R', 'L', 'U', 'D', 'F', 'B']  # py360 needs all six
    needed = ['F']
    if obs_config.get('include_left_view', True):
        needed.append('L')
    if obs_config.get('include_right_view', True):
        needed.append('R')
    if obs_config.get('include_back_view', False):
        needed.append('B')
    if obs_config.get('include_up_view', False):
        needed.append('U')
    if obs_config.get('include_down_view', False):
        needed.append('D')
    return needed


def _render_face(value, gaussians, pipeline, background, ape_code, depth_scale, want_depth):
    """Render a single face. Returns (rgb_pil, depth_np_or_None)."""
    xyzs, vertices, normals, colors, geovalues, visible_mask = \
        gaussians.generate_neural_gaussians(value, ape_code=ape_code, scaling_modifier=1.0)
    render_pkg = render(
        value, (xyzs, vertices, normals, colors, geovalues, visible_mask), pipeline, background
    )
    rendering = torch.clamp(render_pkg["render"], 0.0, 1.0)
    rgb_np = rendering.permute(1, 2, 0).detach().cpu().numpy()
    rgb_pil = Image.fromarray((rgb_np * 255).astype(np.uint8))

    depth_np = None
    if want_depth:
        alpha_mask = (render_pkg["rend_alpha"] > 0.1).float()
        depth = render_pkg["surf_depth"] * alpha_mask * depth_scale
        depth[depth == 0] = 100.0
        depth_np = depth.squeeze().cpu().numpy()
    return rgb_pil, depth_np, rgb_np


# ---------------------------------------------------------------------------
# Goal image cache (per scene)
# ---------------------------------------------------------------------------
class _GoalCache:
    def __init__(self, gaussians, pipeline, background, ape_code: int, keypoint_path: str, ref_view: Camera):
        self.gaussians = gaussians
        self.pipeline = pipeline
        self.background = background
        self.ape_code = ape_code
        self.keypoint_path = keypoint_path
        self.ref_view = ref_view
        self._mem: Dict[str, Tuple[Image.Image, str, np.ndarray, dict]] = {}

    def get(self, goal_uid: str) -> Tuple[Image.Image, str, np.ndarray, dict]:
        if goal_uid in self._mem:
            return self._mem[goal_uid]

        goal_dir = os.path.join(self.keypoint_path, goal_uid)
        with open(os.path.join(goal_dir, "pose.json"), "r") as fp:
            goal_pose = json.load(fp)
        goal_location = np.array(goal_pose["location"], dtype=np.float32)

        front_path = os.path.join(goal_dir, "front.png")
        if os.path.exists(front_path):
            goal_image = Image.open(front_path).convert("RGB")
        else:
            goal_image = self._render_goal_image(goal_pose)
            try:
                goal_image.save(front_path)
            except OSError:
                pass

        b64_goal = VLMAgent.encode_image_to_base64(goal_image)
        self._mem[goal_uid] = (goal_image, b64_goal, goal_location, goal_pose)
        return self._mem[goal_uid]

    def _render_goal_image(self, goal_pose: dict) -> Image.Image:
        view = self.ref_view
        goal_R = np.array(goal_pose["rotation"], dtype=np.float32)
        goal_T = np.array(goal_pose["translation"], dtype=np.float32)
        goal_C = np.array(goal_pose["location"], dtype=np.float32)
        device = view.data_device if hasattr(view, "data_device") else torch.device("cuda")
        device = torch.device(device)
        camera = Camera(
            colmap_id=-1,
            R=goal_R, T=goal_T,
            FoVx=math.pi / 2.0, FoVy=math.pi / 2.0,
            image=torch.zeros((3, 512, 512), dtype=torch.float32, device=device),
            gt_alpha_mask=None, gt_non_transient_mask=None, gt_sky_mask=None,
            image_name="goal", resolution_scale=1.0, uid=111,
            trans=getattr(view, "trans", np.array([0., 0., 0.])),
            scale=float(getattr(view, "scale", 1.0)),
            data_device=str(device),
        )
        camera.camera_center = torch.tensor(goal_C, dtype=torch.float32, device=device)
        with torch.no_grad():
            xyzs, vertices, normals, colors, geovalues, visible_mask = \
                self.gaussians.generate_neural_gaussians(camera, ape_code=self.ape_code, scaling_modifier=1.0)
            pkg = render(camera, (xyzs, vertices, normals, colors, geovalues, visible_mask),
                         self.pipeline, self.background)
        rgb = torch.clamp(pkg["render"], 0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy()
        return Image.fromarray((rgb * 255).astype(np.uint8))


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------
class BatchVLMRunner:
    """Runs a batch of cases in lock-step on a single Gaussian scene."""

    def __init__(
        self,
        *,
        model_path: str,
        results_dir: str,
        iteration: int,
        ref_view: Camera,
        gaussians,
        pipeline,
        background,
        depth_scale,
        ape_code: int,
        keypoint_path: str,
        uid_pth: str,
        api_config: dict,
        prompt_flags: dict,
        verification: bool,
        max_steps: int,
        history_length: int,
        execute_steps: int,
        render_name: str,
        batch_size: int,
        max_concurrent_vlm: Optional[int],
        dino_sim: DINO_Similarity,
        face_size: int = 512,
        step_meters: float = 1.0,
        turn_angle_degrees: float = 15.0,
        skip_existing: bool = True,
    ):
        self.model_path = model_path
        self.results_dir = results_dir
        self.iteration = iteration
        self.ref_view = ref_view
        self.gaussians = gaussians
        self.pipeline = pipeline
        self.background = background
        self.depth_scale = depth_scale
        self.ape_code = ape_code
        self.keypoint_path = keypoint_path
        self.uid_pth = uid_pth
        self.api_config = api_config
        self.prompt_flags = prompt_flags
        self.verification = verification
        self.max_steps = max_steps
        self.history_length = history_length
        self.execute_steps = execute_steps
        self.render_name = render_name
        self.batch_size = max(1, int(batch_size))
        self.max_concurrent_vlm = int(max_concurrent_vlm) if max_concurrent_vlm else self.batch_size
        self.dino_sim = dino_sim
        self.face_size = face_size
        self.step_meters = step_meters
        self.turn_angle_degrees = turn_angle_degrees
        self.skip_existing = skip_existing

        self.goal_cache = _GoalCache(gaussians, pipeline, background, ape_code, keypoint_path, ref_view)

        # Pre-build VLM config template (each case gets its own VLMAgent)
        self.vlm_config_template = {
            'api_key': api_config.get('api_key', 'xxxx'),
            'base_url': api_config.get('base_url', 'http://localhost:8002/v1'),
            'model_name': api_config.get('model_name', 'Qwen/Qwen3.5-27B'),
            'temperature': api_config.get('temperature', None),
            'history_length': history_length,
            'msg_multi_turn': 1,
            'use_guided_decoding': True,
            'use_similarity': False,
            'use_stitch_image': False,
            'use_annotate_image': True,
            'system_prompt_config': {
                'use_principles': prompt_flags.get('use_principles', True),
                'use_thought': prompt_flags.get('use_thought', True),
                'use_cot': prompt_flags.get('use_cot', True),
                'use_history': prompt_flags.get('use_history', True),
                'use_grid': True,
                'use_verification': verification,
            },
            'observation_config': {
                'include_front_view': True,
                'include_left_view': True,
                'include_right_view': True,
                'include_pano': False,
                'include_back_view': False,
                'include_up_view': False,
                'include_down_view': False,
                'include_depth': False,
            },
        }
        self.required_faces = _required_faces(self.vlm_config_template['observation_config'])
        self.want_depth = self.vlm_config_template['observation_config'].get('include_depth', False) or \
                          self.vlm_config_template['observation_config'].get('include_pano', False)
        self.want_pano = self.vlm_config_template['observation_config'].get('include_pano', False)

    # ------------------------------------------------------------------
    # Initialisation of one case
    # ------------------------------------------------------------------
    def _build_case_view(self, init_pose: dict) -> Camera:
        """Build a fresh per-case camera from ``init_pose``. We don't share /
        mutate the scene's ``ref_view`` because cases run concurrently."""
        ref = self.ref_view
        device = ref.data_device if hasattr(ref, "data_device") else torch.device("cuda")
        R = np.array(init_pose["rotation"], dtype=np.float32)
        T = np.array(init_pose["translation"], dtype=np.float32)
        C = np.array(init_pose["location"], dtype=np.float32)
        H = int(getattr(ref, "image_height", self.face_size))
        W = int(getattr(ref, "image_width", self.face_size))
        view = Camera(
            colmap_id=-1,
            R=R, T=T,
            FoVx=ref.FoVx, FoVy=ref.FoVy,
            image=torch.zeros((3, H, W), dtype=torch.float32, device=device),
            gt_alpha_mask=None, gt_non_transient_mask=None, gt_sky_mask=None,
            image_name=f"case_init",
            resolution_scale=1.0,
            uid=999,
            trans=getattr(ref, "trans", np.array([0., 0., 0.])),
            scale=float(getattr(ref, "scale", 1.0)),
            data_device=str(device),
        )
        view.camera_center = torch.tensor(C, dtype=torch.float32, device="cuda")
        return view

    def _init_case(self, init_uid: str, goal_uid: str) -> Optional[CaseState]:
        if init_uid == goal_uid:
            return None
        render_path = os.path.join(self.model_path, self.results_dir, self.render_name,
                                   f"renders_{init_uid}_{goal_uid}")
        if self.skip_existing and os.path.exists(os.path.join(render_path, "trajectory.json")):
            print(f"[skip] {init_uid}->{goal_uid}: trajectory.json already exists")
            return None
        makedirs(render_path, exist_ok=True)
        log_path = os.path.join(render_path, "render_log.txt")
        logging_fn = partial(log, log_path)

        try:
            goal_image, b64_goal, goal_location, _ = self.goal_cache.get(goal_uid)
        except Exception as e:
            logging_fn(f"[ERROR] Failed to load goal {goal_uid}: {e}")
            return None

        init_path = os.path.join(self.keypoint_path, init_uid, "pose.json")
        if not os.path.exists(init_path):
            logging_fn(f"[ERROR] Missing init pose {init_path}")
            return None
        with open(init_path, "r") as fp:
            init_pose = json.load(fp)

        view = self._build_case_view(init_pose)
        init_view = self._build_case_view(init_pose)

        case_start_T = time.time()
        logging_fn(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(case_start_T))}] Case Start")
        logging_fn(f"Evaluating keypoint: init: {init_uid} ===> goal: {goal_uid}")
        logging_fn("Init rotation:\n", view.R)
        logging_fn("Init translation:\n", view.T)
        logging_fn("Init location: ", view.camera_center.detach().cpu().numpy())
        logging_fn("Goal location: ", goal_location, "\n")
        try:
            goal_image.save(os.path.join(render_path, "goal_image.jpg"))
        except OSError:
            pass

        vlm_config = copy.deepcopy(self.vlm_config_template)
        vlm_agent = VLMAgent(vlm_config, logging_fn=logging_fn)
        vlm_agent.set_goal_image(goal_image)

        action_simulator = None
        if self.verification:
            action_simulator = ActionSimulator(
                gaussians=self.gaussians,
                pipeline=self.pipeline,
                background=self.background,
                depth_scale=self.depth_scale,
                logging_fn=logging_fn,
            )

        return CaseState(
            init_uid=init_uid,
            goal_uid=goal_uid,
            view=view,
            init_view=init_view,
            goal_image=goal_image,
            b64_goal=b64_goal,
            goal_location=goal_location,
            init_pose=init_pose,
            vlm_agent=vlm_agent,
            action_simulator=action_simulator,
            render_path=render_path,
            log_path=log_path,
            case_start_T=case_start_T,
        )

    # ------------------------------------------------------------------
    # Per-step rendering for one case (sequential GPU usage)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _render_observation(self, case: CaseState) -> dict:
        faces = make_cubemap_from_base_orientation(case.view, face_size=self.face_size, use_base_as="F")

        rendered_faces_np: Dict[str, np.ndarray] = {}
        rendered_depths: Dict[str, np.ndarray] = {}
        b64_faces: Dict[str, str] = {}
        b64_depths: Dict[str, str] = {}
        img_front = img_left = img_right = None

        for key in self.required_faces:
            value = faces[key]
            rgb_pil, depth_np, rgb_np = _render_face(
                value, self.gaussians, self.pipeline, self.background,
                self.ape_code, self.depth_scale, want_depth=self.want_depth,
            )
            rendered_faces_np[key] = rgb_np
            b64_faces[key] = VLMAgent.encode_image_to_base64(rgb_pil)
            if depth_np is not None:
                rendered_depths[key] = depth_np
                b64_depths[key] = VLMAgent.encode_image_to_base64(Image.fromarray(vis_depth(depth_np)))
            if key == 'F':
                img_front = rgb_pil
                case.video_frames.append(rgb_pil)
                if case.idx == 0:
                    try:
                        rgb_pil.save(os.path.join(case.render_path, "init_imge.jpg"))
                    except OSError:
                        pass
            elif key == 'L':
                img_left = rgb_pil
            elif key == 'R':
                img_right = rgb_pil

        b64_panorama = b64_pano_depth = None
        if self.want_pano and len(rendered_faces_np) == 6:
            pano = py360.c2e(rendered_faces_np, 512, 1024, cube_format='dict', mode='cubic')
            pano = (np.clip(pano, 0, 1) * 255).astype(np.uint8)
            b64_panorama = VLMAgent.encode_image_to_base64(Image.fromarray(pano))
            if rendered_depths:
                pano_depth = py360.c2e(rendered_depths, 512, 1024, cube_format='dict', mode='cubic')
                b64_pano_depth = VLMAgent.encode_image_to_base64(Image.fromarray(vis_depth(pano_depth)))

        step_info = {
            'iteration': case.idx,
            'last_action': case.cmd,
            'b64_faces': b64_faces,
            'b64_depths': b64_depths,
            'b64_panorama': b64_panorama,
            'b64_pano_depth': b64_pano_depth,
            'b64_goal': case.b64_goal,
            'img_front': img_front,
            'img_left': img_left,
            'img_right': img_right,
            'similarity_score': 0.0,  # filled in later
            '_faces_camera_F': faces['F'],
        }
        case.img_front = img_front
        case.last_step_info = step_info
        return step_info

    # ------------------------------------------------------------------
    # Action execution (CPU only - quick, sequential is fine)
    # ------------------------------------------------------------------
    def _execute_action(self, case: CaseState, cmd: str, step_info: dict) -> bool:
        """Apply ``cmd`` to ``case.view``. Returns True if the case has
        finished (X / unrecognised stop)."""
        face_F: Camera = step_info['_faces_camera_F']
        C = face_F.camera_center.detach().cpu().numpy()
        Rwc = face_F.R.transpose()
        right, up, fwd = local_axes_from_Rwc(face_F.R.transpose())

        C_new = C.copy()
        Rwc_new = Rwc.copy()

        logging_fn = partial(log, case.log_path)

        if cmd == 'X':
            logging_fn("[Stop]")
            case.view = face_F
            if not case.traj_history:
                case.traj_history.append(C.tolist())
                case.rotation_history.append(Rwc.tolist())
                case.goal_distances.append(float(np.linalg.norm(C - case.goal_location)))
            case.vlm_agent.history_manager.create_and_add_step(
                step_idx=case.idx,
                observation=step_info,
                action=cmd,
                response_text=case.pending_response_text,
                model_input=case.pending_model_input,
                position=C, rotation=Rwc,
                similarity=case.similarity_scores[-1] if case.similarity_scores else 0.0,
                collision_risk=False,
            )
            case.finished = True
            case.finish_reason = "stop"
            return True

        if cmd == 'W':
            C_new = C + self.step_meters * fwd
        elif cmd == 'S':
            C_new = C - self.step_meters * fwd
        elif cmd in ('A', 'D'):
            angle = 45 if cmd == 'D' else -45
            case.angle_total += angle
            quat = Rotation.from_matrix(Rwc.T)
            delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
            Rwc_new = (delta * quat).as_matrix().T
        elif cmd in ('Q', 'E'):
            angle = self.turn_angle_degrees if cmd == 'E' else -self.turn_angle_degrees
            case.angle_total += angle
            quat = Rotation.from_matrix(Rwc.T)
            delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
            Rwc_new = (delta * quat).as_matrix().T
        elif cmd == 'Z':
            C_new = C + 0.5 * self.step_meters * up
        elif cmd == 'C':
            C_new = C - 0.5 * self.step_meters * up
        else:
            logging_fn(f"Unrecognized command from VLM output: {cmd!r}. Skipping.\n")
            return False

        R_np, T_np = RT_from_center(Rwc_new, C_new)
        view = Camera(
            colmap_id=-1,
            R=R_np.transpose(), T=T_np,
            FoVx=face_F.FoVx, FoVy=face_F.FoVy,
            image=torch.zeros_like(face_F.original_image),
            gt_alpha_mask=None, gt_non_transient_mask=None, gt_sky_mask=None,
            image_name=face_F.image_name,
            resolution_scale=1.0, uid=999,
            trans=getattr(face_F, "trans", np.array([0., 0., 0.])),
            scale=float(getattr(face_F, "scale", 1.0)),
        )
        view.camera_center = torch.tensor(C_new, dtype=torch.float32, device="cuda")
        case.view = view

        case.vlm_agent.history_manager.create_and_add_step(
            step_idx=case.idx,
            observation=step_info,
            action=cmd,
            response_text=case.pending_response_text,
            model_input=case.pending_model_input,
            position=C, rotation=Rwc,
            similarity=case.similarity_scores[-1] if case.similarity_scores else 0.0,
            collision_risk=False,
        )

        logging_fn(f"[Step]: {case.idx + 1}  cmd={cmd}")
        logging_fn("location: ", C_new)
        d_goal = float(np.linalg.norm(C_new - case.goal_location))
        logging_fn("([TEST ONLY] distance to goal (m): {:.4f})".format(d_goal))

        case.action_history.append(cmd)
        case.traj_history.append(C_new.tolist())
        case.rotation_history.append(Rwc_new.tolist())
        case.goal_distances.append(d_goal)
        case.cmd = cmd
        if cmd in ('W', 'S'):
            case.traj_length += self.step_meters
        elif cmd in ('Z', 'C'):
            case.traj_length += 0.5 * self.step_meters

        case.idx += 1
        if case.idx >= self.max_steps:
            case.finished = True
            case.finish_reason = "max_steps"
            return True
        return False

    # ------------------------------------------------------------------
    # Concurrent VLM dispatch
    # ------------------------------------------------------------------
    def _dispatch_vlm(self, cases_needing_vlm: List[Tuple[CaseState, dict]]) -> None:
        if not cases_needing_vlm:
            return

        def _run_one(case: CaseState, step_info: dict):
            try:
                t0 = time.time()
                vlm_result = case.vlm_agent.get_action(step_info)
                vlm_dt = time.time() - t0
                verify_result = None
                if vlm_result and self.verification and case.action_simulator is not None:
                    actions = vlm_result.get('action_list') or []
                    if actions:
                        max_sim = min(3, len(actions))
                        sim_steps = case.action_simulator.simulate_action_sequence(
                            current_view=case.view,
                            action_sequence=[a.upper() for a in actions[:max_sim]],
                            step_meters=self.step_meters,
                            turn_angle_degrees=self.turn_angle_degrees,
                        )
                        verify_result = case.vlm_agent.verify_action(step_info, sim_steps)
                return vlm_result, verify_result, vlm_dt, None
            except Exception as e:
                return None, None, 0.0, e

        # NOTE: ActionSimulator.simulate_action_sequence renders gaussians on
        # the GPU. Running multiple of those in parallel from threads on a
        # single GPU is racy and may corrupt state, so when ``verification``
        # is on we issue requests one-at-a-time. The pure VLM HTTP path is
        # safe to parallelise via threads.
        max_workers = 1 if self.verification else min(self.max_concurrent_vlm, len(cases_needing_vlm))
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {
                ex.submit(_run_one, c, si): (c, si) for c, si in cases_needing_vlm
            }
            for fut in as_completed(futures):
                case, step_info = futures[fut]
                vlm_result, verify_result, vlm_dt, err = fut.result()
                logging_fn = partial(log, case.log_path)
                if err is not None or not vlm_result:
                    logging_fn(f"[ERROR] VLM call failed: {err}")
                    case.pending_actions = ['X']  # bail out gracefully
                    case.pending_response_text = f"<error: {err}>"
                    case.pending_model_input = None
                    continue
                case.vlm_call_count += 1
                command_list = list(vlm_result.get('action_list') or [])
                logging_fn(f"VLM dt={vlm_dt:.2f}s  proposed={command_list}")

                if verify_result is not None:
                    vlist = verify_result.get('action_list') or []
                    if vlist and vlist != command_list:
                        logging_fn(f"Corrected action: {command_list} --> {vlist}")
                        command_list = vlist

                actions_to_execute = [a.upper() for a in command_list]
                if len(actions_to_execute) > 1 and actions_to_execute[-1] == 'X':
                    actions_to_execute = actions_to_execute[:-1]
                if self.execute_steps == -1 or self.execute_steps >= len(actions_to_execute):
                    case.pending_actions = actions_to_execute
                else:
                    case.pending_actions = actions_to_execute[:self.execute_steps]
                case.pending_response_text = vlm_result.get('response_text', '')
                case.pending_model_input = vlm_result.get('model_input')

    # ------------------------------------------------------------------
    # Per-case finalisation (NO pose optimisation here)
    # ------------------------------------------------------------------
    def _finalize(self, case: CaseState) -> dict:
        logging_fn = partial(log, case.log_path)

        try:
            stats = case.vlm_agent.history_manager.get_trajectory_stats()
            logging_fn("Final Trajectory Statistics:")
            logging_fn(json.dumps(stats, indent=2))
        except Exception as e:
            logging_fn(f"Could not compute trajectory stats: {e}")

        logging_fn("Action history: ", case.action_history)
        logging_fn("Trajectory length (m): ", case.traj_length)
        logging_fn("VLM call count: ", case.vlm_call_count)

        final_similarity = case.similarity_scores[-1] if case.similarity_scores else None
        if final_similarity is not None:
            logging_fn("Final similarity score: {:.4f}".format(final_similarity))
        else:
            logging_fn("Final similarity score: N/A")

        final_C = case.view.camera_center.detach().cpu().numpy()
        final_distance_to_goal = float(np.linalg.norm(final_C - case.goal_location))
        logging_fn("Final distance to goal (m): {:.4f}".format(final_distance_to_goal))
        if final_distance_to_goal < 2.5:
            logging_fn("=== SUCCESS ===\n")
        elif final_distance_to_goal < 5.0:
            logging_fn("=== PARTIAL SUCCESS ===\n")
        else:
            logging_fn("=== FAIL ===\n")

        if case.img_front is not None:
            try:
                case.img_front.save(os.path.join(case.render_path, "final.jpg"))
            except OSError:
                pass
        try:
            video_path = os.path.join(case.render_path, "render_trajectory.mp4")
            tmp_path = os.path.join(case.render_path, "render_temp.mp4")
            imageio.mimwrite(tmp_path, case.video_frames, fps=10)
            os.replace(tmp_path, video_path)
            logging_fn(f"Video saved to {video_path}\n")
        except Exception as e:
            logging_fn(f"Could not write video: {e}")

        # Save trajectory metadata + bird-eye-view map.
        try:
            save_everything(
                model_path=self.model_path,
                iteration=self.iteration,
                keypoint_path=self.keypoint_path,
                uid_path=self.uid_pth,
                init_uid=case.init_uid,
                goal_uid=case.goal_uid,
                init_location=case.init_pose["location"],
                goal_location=case.goal_location.tolist(),
                traj_length=case.traj_length,
                traj_history=case.traj_history,
                rotation_history=case.rotation_history,
                action_history=[s.action for s in case.vlm_agent.history_manager.steps],
                vlm_name=self.api_config.get("model_name"),
                vlm_call_count=case.vlm_call_count,
                vllm_outputs=[s.response_text for s in case.vlm_agent.history_manager.steps],
                render_path=case.render_path,
                logging=logging_fn,
                gaussians=self.gaussians,
                pipeline=self.pipeline,
                background=self.background,
                goal_distances=case.goal_distances,
                goal_distance_opt=None,
                similarity_scores=case.similarity_scores,
                final_similarity_opt=None,
            )
        except Exception as e:
            logging_fn(f"[ERROR] save_everything failed: {e}")

        case_time = time.time() - case.case_start_T
        logging_fn("Case Time: {:.2f}s\n".format(case_time))

        # Free heavy memory holders
        case.video_frames.clear()
        case.vlm_agent.msg_history.clear()
        case.vlm_agent.history_manager.steps.clear()
        case.last_step_info = None
        return {
            'init_uid': case.init_uid, 'goal_uid': case.goal_uid,
            'final_distance_to_goal': final_distance_to_goal,
            'case_time': case_time,
        }

    # ------------------------------------------------------------------
    # Top-level: run all uid pairs
    # ------------------------------------------------------------------
    def run(self, uid_lst: List[List[str]]) -> List[dict]:
        pending = list(uid_lst)
        active: List[CaseState] = []
        results: List[dict] = []

        all_start_T = time.time()

        def _refill(pbar):
            """Fill ``active`` up to batch_size. Skipped cases (None) advance
            the progress bar so the total stays meaningful."""
            while len(active) < self.batch_size and pending:
                init_uid, goal_uid = pending.pop(0)
                case = self._init_case(init_uid, goal_uid)
                if case is None:
                    if pbar is not None:
                        pbar.update(1)
                    continue
                active.append(case)

        with tqdm(total=len(uid_lst), desc=f"[{os.path.basename(self.model_path)}] cases") as pbar:
            _refill(pbar)
            global_step = 0
            while active:
                global_step += 1
                # --- 1) Render observations sequentially on the GPU
                step_infos: List[dict] = []
                for case in active:
                    si = self._render_observation(case)
                    step_infos.append(si)

                # --- 2) DINO similarity (sequential GPU)
                for case, si in zip(active, step_infos):
                    try:
                        score = float(self.dino_sim.compare(case.goal_image, si['img_front']))
                    except Exception:
                        score = 0.0
                    case.similarity_scores.append(score)
                    si['similarity_score'] = score
                    log(case.log_path,
                        "Step {:04d} Similarity with Goal Image: {:.4f}".format(case.idx, score))

                # --- 3) Concurrent VLM calls for cases without queued actions
                cases_needing_vlm = [(c, si) for c, si in zip(active, step_infos) if not c.pending_actions]
                self._dispatch_vlm(cases_needing_vlm)

                # --- 4) Execute next action for each active case
                finished_now: List[CaseState] = []
                for case, si in zip(active, step_infos):
                    if not case.pending_actions:
                        # All retries failed (we set ['X']) or refused: stop case.
                        case.finished = True
                        case.finish_reason = "no_action"
                        finished_now.append(case)
                        continue
                    cmd = case.pending_actions.pop(0)
                    finished = self._execute_action(case, cmd, si)
                    if finished:
                        finished_now.append(case)

                # --- 5) Finalize finished cases and refill batch
                for case in finished_now:
                    res = self._finalize(case)
                    results.append(res)
                    active.remove(case)
                    pbar.update(1)
                if finished_now:
                    torch.cuda.empty_cache()
                _refill(pbar)

        all_time = time.time() - all_start_T
        n = len(results)
        avg = (sum(r['case_time'] for r in results) / n) if n else 0.0
        print(f"[{os.path.basename(self.model_path)}] Total: {all_time:.1f}s  AvgCaseTime: {avg:.1f}s  Cases: {n}")
        return results


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------
def _resolve_keypoint_path(scene_model_path: str, override: Optional[str], subdir: Optional[str],
                           scene: Optional[str] = None) -> str:
    """Resolve the keypoint directory for a scene.

    Priority (first hit wins):
      1. ``--keypoint_path`` if absolute
      2. ``--keypoint_path`` with a ``{scene}`` placeholder
      3. ``--keypoint_path`` interpreted relative to ``scene_model_path``
      4. ``--keypoint_subdir`` interpreted relative to ``scene_model_path``
      5. ``<scene_model_path>/keypoint`` as last-resort default
    """
    if override:
        if scene and "{scene}" in override:
            return override.format(scene=scene)
        if os.path.isabs(override):
            return override
        return os.path.join(scene_model_path, override)
    if subdir:
        if scene and "{scene}" in subdir:
            return subdir.format(scene=scene)
        return os.path.join(scene_model_path, subdir)
    return os.path.join(scene_model_path, "keypoint")


def _resolve_uid_pth(uid_pth: str, scene_model_path: str, scene: Optional[str]) -> Optional[str]:
    """Resolve a per-scene uid CSV path.

    Accepted patterns:
      * absolute path to a CSV (used as-is)
      * path containing ``{scene}`` placeholder (e.g.
        ``outputs/{scene}/cases_random/uid_lst_generated.csv``)
      * path to a directory containing ``<scene>.csv``
      * a relative subpath that exists under each ``<scene_model_path>/``
        (e.g. default ``cases_random/uid_lst_generated.csv``)
      * an existing top-level CSV (the same file used for every scene)
    """
    if scene and "{scene}" in uid_pth:
        candidate = uid_pth.format(scene=scene)
        return candidate if os.path.isfile(candidate) else None

    if os.path.isabs(uid_pth):
        if os.path.isfile(uid_pth):
            return uid_pth
        if scene and os.path.isdir(uid_pth):
            cand = os.path.join(uid_pth, f"{scene}.csv")
            return cand if os.path.isfile(cand) else None
        return None

    # Relative path: try per-scene first, then as-is, then as a directory.
    if scene_model_path:
        per_scene = os.path.join(scene_model_path, uid_pth)
        if os.path.isfile(per_scene):
            return per_scene
    if os.path.isfile(uid_pth):
        return uid_pth
    if os.path.isdir(uid_pth) and scene:
        cand = os.path.join(uid_pth, f"{scene}.csv")
        if os.path.isfile(cand):
            return cand
    return None


def _load_uid_lst(uid_pth: str, scene_model_path: str, scene: Optional[str] = None) -> List[List[str]]:
    """Load a uid list for ``scene`` from ``uid_pth``.

    See :func:`_resolve_uid_pth` for the supported path patterns.
    """
    path = _resolve_uid_pth(uid_pth, scene_model_path, scene)
    if not path:
        return []
    out = []
    with open(path, "r") as fp:
        reader = csv.reader(fp)
        next(reader, None)  # header
        for row in reader:
            if len(row) >= 2:
                out.append([row[0], row[1]])
    return out


def main():
    parser = ArgumentParser(description="Batched VLM evaluation across scenes")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--ape", default=-1000, type=int)
    parser.add_argument("--init_viewpoint", default=500, type=int)
    parser.add_argument("--quiet", action="store_true")

    # Multi-scene
    parser.add_argument("--scenes", nargs="+", required=True,
                        help="List of scene names under outputs_root")
    parser.add_argument("--outputs_root", default="outputs", type=str,
                        help="Directory containing per-scene folders")
    parser.add_argument("--data_root", default="data", type=str,
                        help="Directory containing per-scene source data")

    # Batching
    parser.add_argument("--batch_size", default=4, type=int,
                        help="Max number of cases evaluated concurrently")
    parser.add_argument("--max_concurrent_vlm", default=None, type=int,
                        help="Override concurrent VLM HTTP requests (defaults to batch_size, or 1 if --verification)")

    # VLM / nav params (mirrored from render_vlm.py)
    parser.add_argument("--VLM", action="store_true",
                        help="(kept for compatibility; this script always runs VLM)")
    parser.add_argument("--verification", action="store_true")
    parser.add_argument("--execute_steps", default=-1, type=int)
    parser.add_argument("--max_steps", default=100, type=int)
    parser.add_argument("--render_name", default="qwen3.5_27b_batch", type=str)
    parser.add_argument("--history_length", default=100, type=int)
    parser.add_argument("--uid_pth", default="cases_random/uid_lst_generated.csv", type=str,
                        help="Per-scene uid CSV. Resolved as (in order): "
                             "absolute path, '{scene}' placeholder, path under "
                             "<scene_model_path>/, top-level CSV, or directory of "
                             "<scene>.csv files. Default: <scene>/cases_random/uid_lst_generated.csv")
    parser.add_argument("--keypoint_path", default=None, type=str,
                        help="Optional override. Supports absolute path, "
                             "'{scene}' placeholder, or a relative subpath "
                             "applied under each <scene_model_path>/.")
    parser.add_argument("--keypoint_subdir", default="cases_random/keypoints", type=str,
                        help="Per-scene keypoint subdir under <scene_model_path>/ "
                             "(e.g. 'cases_random/keypoints' or 'keypoint'). "
                             "Ignored when --keypoint_path is set.")
    parser.add_argument("--api_key", default=None, type=str,
                        help="API key. Falls back to OPENAI_API_KEY / GEMINI_API_KEY env vars by provider.")
    parser.add_argument("--base_url", default=None, type=str,
                        help="API base URL. Defaults to provider-specific URL (vLLM: http://localhost:8002/v1).")
    parser.add_argument("--model_name", default="Qwen/Qwen3.5-27B", type=str)
    parser.add_argument("--temperature", default=None, type=float)
    parser.add_argument("--no_thought", action="store_true")
    parser.add_argument("--no_cot", action="store_true")
    parser.add_argument("--no_principles", action="store_true")
    parser.add_argument("--no_history", action="store_true")
    parser.add_argument("--results_dir", default="results", type=str)
    parser.add_argument("--no_skip_existing", action="store_true",
                        help="Re-evaluate cases even if trajectory.json already exists")
    parser.add_argument("--face_size", default=512, type=int)

    args = get_combined_args(parser)
    print("Batched VLM rendering, scenes =", args.scenes)

    api_config = {
        'api_key': args.api_key, 'base_url': args.base_url,
        'model_name': args.model_name, 'temperature': args.temperature,
    }
    prompt_flags = {
        'use_thought': not args.no_thought,
        'use_cot': (not args.no_cot) and (not args.no_thought),
        'use_principles': not args.no_principles,
        'use_history': not args.no_history,
    }

    # Build the list of scenes (paths)
    scene_specs = [(s, os.path.join(args.outputs_root, s), os.path.join(args.data_root, s)) for s in args.scenes]

    # Single shared DINO across scenes (model load is expensive)
    dino_sim = DINO_Similarity()

    overall_results: Dict[str, List[dict]] = {}
    template_args = args  # used to merge with each scene's cfg_args
    for scene_name, scene_model_path, scene_source_path in scene_specs:
        if not os.path.isdir(scene_model_path):
            print(f"[skip] scene path not found: {scene_model_path}")
            continue
        uid_csv = _resolve_uid_pth(args.uid_pth, scene_model_path, scene_name)
        uid_lst = _load_uid_lst(args.uid_pth, scene_model_path, scene=scene_name)
        if not uid_lst:
            print(f"[{scene_name}] No uid list found (looked for {args.uid_pth!r} under {scene_model_path})")
            continue
        print(f"\n========== SCENE {scene_name} ({len(uid_lst)} cases) ==========")
        print(f"  uid_csv       = {uid_csv}")

        keypoint_path = _resolve_keypoint_path(
            scene_model_path, args.keypoint_path, args.keypoint_subdir, scene=scene_name
        )
        print(f"  keypoint_path = {keypoint_path}")

        # Load scene's gaussian model
        try:
            dataset, gaussians, scene_obj, background, depth_scale = load_scene(
                scene_model_path, scene_source_path, template_args, args.iteration
            )
        except Exception as e:
            print(f"[ERROR] Failed to load scene {scene_name}: {e}")
            continue

        train_cams = scene_obj.getTrainCameras()
        if not train_cams:
            print(f"[{scene_name}] No train cameras found, skipping.")
            continue
        ref_view = train_cams[min(args.init_viewpoint, len(train_cams) - 1)]

        runner = BatchVLMRunner(
            model_path=dataset.model_path,
            results_dir=args.results_dir,
            iteration=scene_obj.loaded_iter,
            ref_view=ref_view,
            gaussians=gaussians,
            pipeline=pipeline.extract(args),
            background=background,
            depth_scale=depth_scale,
            ape_code=args.ape,
            keypoint_path=keypoint_path,
            uid_pth=uid_csv or args.uid_pth,
            api_config=api_config,
            prompt_flags=prompt_flags,
            verification=args.verification,
            max_steps=args.max_steps,
            history_length=args.history_length,
            execute_steps=args.execute_steps,
            render_name=args.render_name,
            batch_size=args.batch_size,
            max_concurrent_vlm=args.max_concurrent_vlm,
            dino_sim=dino_sim,
            face_size=args.face_size,
            skip_existing=not args.no_skip_existing,
        )
        overall_results[scene_name] = runner.run(uid_lst)

        # Free GPU memory before loading the next scene
        del runner, scene_obj, gaussians, background, dataset
        gc.collect()
        torch.cuda.empty_cache()

    # Top-level summary
    print("\n========== SUMMARY ==========")
    for scene_name, res in overall_results.items():
        n = len(res)
        if not n:
            print(f"  {scene_name}: 0 cases")
            continue
        avg_dist = sum(r['final_distance_to_goal'] for r in res) / n
        avg_t = sum(r['case_time'] for r in res) / n
        print(f"  {scene_name}: {n} cases  avg_dist={avg_dist:.2f}m  avg_time={avg_t:.1f}s")
    print(
        "\nNext step: run pose_opt_batch.py to apply pose optimisation across "
        "all saved cases."
    )


if __name__ == "__main__":
    main()
