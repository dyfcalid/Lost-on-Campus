"""Batched pose-optimisation pass.

Reads ``trajectory.json`` files written by ``render_vlm_batch.py`` (or the
plain ``render_vlm.py`` without ``--pose_opt``) and runs the differentiable
pose optimiser for each case. The Gaussian model is loaded **once per
scene**, so all cases for a scene share the same heavyweight load.

Per case it:

* loads the saved trajectory + final pose from ``trajectory.json``
* loads (or re-renders) the goal image
* reconstructs an initial ``Camera`` from the final saved pose
* runs ``PoseOptimizer.optimize_pose``
* renders the optimised front view, computes DINO similarity vs goal
* writes ``final_opt.jpg``, ``render_pose_optimization.mp4``
* updates ``trajectory.json`` in-place with ``goal_distance_opt`` and
  ``final_similarity_opt`` (and optimised final position / rotation)

Usage::

    python pose_opt_batch.py \
        --scenes 24_Clark 28_Garland \
        --outputs_root outputs \
        --data_root data \
        --results_dir results \
        --render_name qwen3.5_27b/cases_random \
        --max_iterations 500 \
        --max_distance 10.0
"""

import os
import gc
import sys
import json
import math
import time
import subprocess
from argparse import ArgumentParser, Namespace
from typing import List, Optional, Tuple

import numpy as np
import imageio
import torch
from PIL import Image
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import Scene
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel

from navigation.pose import PoseOptimizer
from navigation.similarity import DINO_Similarity
from navigation.utils import RT_from_center, local_axes_from_Rwc

# Reuse the scene-loading helpers from the batch renderer.
from render_vlm_batch import load_scene  # type: ignore


# ---------------------------------------------------------------------------
# CUDA selection (mirrors render_vlm_batch.py)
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
# Discovery: find every saved case directory for a scene.
# ---------------------------------------------------------------------------
def discover_cases(scene_model_path: str, results_dir: str, render_name: Optional[str]) -> List[str]:
    """Return list of absolute paths to case directories (those containing
    a ``trajectory.json``)."""
    out = []
    results_root = os.path.join(scene_model_path, results_dir)
    if not os.path.isdir(results_root):
        return out

    if render_name:
        candidates_models = [render_name]
    else:
        candidates_models = sorted(os.listdir(results_root))

    for model_name in candidates_models:
        model_dir = os.path.join(results_root, model_name)
        if not os.path.isdir(model_dir):
            continue
        for entry in sorted(os.listdir(model_dir)):
            case_dir = os.path.join(model_dir, entry)
            if not os.path.isdir(case_dir) or not entry.startswith("renders_"):
                continue
            if os.path.isfile(os.path.join(case_dir, "trajectory.json")):
                out.append(case_dir)
    return out


# ---------------------------------------------------------------------------
# Camera reconstruction
# ---------------------------------------------------------------------------
def _build_camera_from_pose(
    R_wc: np.ndarray,
    C_world: np.ndarray,
    ref_view: Camera,
    image_size: int = 512,
) -> Camera:
    """Build a 90° FoV cube-front Camera at the given (R_wc, C_world)."""
    R_np, T_np = RT_from_center(R_wc, C_world)
    device = torch.device("cuda")
    cam = Camera(
        colmap_id=-1,
        R=R_np.transpose(),  # Camera expects R_c2w in its constructor's `.R`
        T=T_np,
        FoVx=math.pi / 2.0, FoVy=math.pi / 2.0,
        image=torch.zeros((3, image_size, image_size), dtype=torch.float32, device=device),
        gt_alpha_mask=None, gt_non_transient_mask=None, gt_sky_mask=None,
        image_name="opt_init",
        resolution_scale=1.0, uid=999,
        trans=getattr(ref_view, "trans", np.array([0., 0., 0.])),
        scale=float(getattr(ref_view, "scale", 1.0)),
        data_device=str(device),
    )
    cam.camera_center = torch.tensor(C_world.astype(np.float32), dtype=torch.float32, device=device)
    return cam


# ---------------------------------------------------------------------------
# Goal image loading
# ---------------------------------------------------------------------------
def _load_goal_image(case_dir: str, keypoint_path: str, goal_uid: str) -> Optional[Image.Image]:
    # 1) Saved next to the trajectory:
    p = os.path.join(case_dir, "goal_image.jpg")
    if os.path.isfile(p):
        return Image.open(p).convert("RGB")
    # 2) From the keypoint dir:
    p = os.path.join(keypoint_path, goal_uid, "front.png")
    if os.path.isfile(p):
        return Image.open(p).convert("RGB")
    return None


# ---------------------------------------------------------------------------
# Per-case optimisation
# ---------------------------------------------------------------------------
@torch.no_grad()
def _render_view(camera: Camera, gaussians, pipeline, background, ape_code) -> Image.Image:
    xyzs, vertices, normals, colors, geovalues, visible_mask = \
        gaussians.generate_neural_gaussians(camera, ape_code=ape_code, scaling_modifier=1.0)
    pkg = render(camera, (xyzs, vertices, normals, colors, geovalues, visible_mask),
                 pipeline, background)
    rgb = torch.clamp(pkg["render"], 0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy()
    return Image.fromarray((rgb * 255).astype(np.uint8))


def optimise_case(
    *,
    case_dir: str,
    scene_model_path: str,
    keypoint_path: str,
    pose_optimizer: PoseOptimizer,
    gaussians,
    pipeline,
    background,
    ape_code: int,
    ref_view: Camera,
    dino_sim: Optional[DINO_Similarity],
    max_iterations: int,
    max_distance: float,
    overwrite: bool,
    save_video: bool,
) -> Optional[dict]:
    traj_path = os.path.join(case_dir, "trajectory.json")
    if not os.path.isfile(traj_path):
        return None

    with open(traj_path, "r") as f:
        meta = json.load(f)

    if not overwrite and meta.get("goal_distance_opt") is not None:
        return {"case_dir": case_dir, "skipped": True, "reason": "already_optimised"}

    traj = meta.get("trajectory") or []
    rotations = meta.get("rotations") or []
    goal_location = meta.get("goal_location")
    goal_uid = meta.get("goal_uid")
    if not traj or not rotations or goal_location is None:
        return {"case_dir": case_dir, "skipped": True, "reason": "incomplete_trajectory"}

    final_C = np.array(traj[-1], dtype=np.float32)
    final_Rwc = np.array(rotations[-1], dtype=np.float32)
    goal_loc = np.array(goal_location, dtype=np.float32)

    final_distance = float(np.linalg.norm(final_C - goal_loc))
    if max_distance > 0 and final_distance > max_distance:
        return {"case_dir": case_dir, "skipped": True,
                "reason": f"too_far ({final_distance:.2f} > {max_distance})"}

    goal_image = _load_goal_image(case_dir, keypoint_path, goal_uid or "")
    if goal_image is None:
        return {"case_dir": case_dir, "skipped": True, "reason": "missing_goal_image"}

    initial_camera = _build_camera_from_pose(final_Rwc, final_C, ref_view, image_size=goal_image.size[1])
    _, up, _ = local_axes_from_Rwc(final_Rwc)

    goal_np = np.array(goal_image, dtype=np.float32) / 255.0
    goal_tensor = torch.from_numpy(goal_np).permute(2, 0, 1).float()

    t0 = time.time()
    optimised_camera, loss_history, frames = pose_optimizer.optimize_pose(
        initial_camera=initial_camera,
        goal_image_tensor=goal_tensor,
        max_iterations=max_iterations,
        world_up_axis=up,
    )
    opt_dt = time.time() - t0

    if save_video and frames:
        try:
            video_path = os.path.join(case_dir, "render_pose_optimization.mp4")
            imageio.mimwrite(video_path, frames, fps=25)
        except Exception as e:
            print(f"[warn] could not write opt video for {case_dir}: {e}")

    final_pil = _render_view(optimised_camera, gaussians, pipeline, background, ape_code)
    try:
        final_pil.save(os.path.join(case_dir, "final_opt.jpg"))
    except OSError:
        pass

    if dino_sim is not None:
        try:
            sim_opt = float(dino_sim.compare(goal_image, final_pil))
        except Exception:
            sim_opt = None
    else:
        sim_opt = None

    C_opt = optimised_camera.camera_center.detach().cpu().numpy().astype(np.float32)
    R_opt_c2w = np.asarray(optimised_camera.R, dtype=np.float32)
    R_opt_wc = R_opt_c2w.T
    distance_opt = float(np.linalg.norm(C_opt - goal_loc))

    meta["goal_distance_opt"] = distance_opt
    if sim_opt is not None:
        meta["final_similarity_opt"] = sim_opt
    meta["pose_opt"] = {
        "before_distance": final_distance,
        "after_distance": distance_opt,
        "before_position": final_C.tolist(),
        "after_position": C_opt.tolist(),
        "after_rotation_wc": R_opt_wc.tolist(),
        "iterations": len(loss_history),
        "final_loss": float(loss_history[-1]) if loss_history else None,
        "opt_time_s": opt_dt,
    }
    with open(traj_path, "w") as f:
        json.dump(meta, f, indent=4)

    return {
        "case_dir": case_dir,
        "skipped": False,
        "before": final_distance,
        "after": distance_opt,
        "sim_opt": sim_opt,
        "opt_time_s": opt_dt,
    }


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------
def main():
    parser = ArgumentParser(description="Batched pose optimisation for saved VLM trajectories")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--ape", default=-1000, type=int)
    parser.add_argument("--init_viewpoint", default=500, type=int)

    parser.add_argument("--scenes", nargs="+", required=True,
                        help="Scenes to process.")
    parser.add_argument("--outputs_root", default="outputs", type=str)
    parser.add_argument("--data_root", default="data", type=str)
    parser.add_argument("--results_dir", default="results", type=str)
    parser.add_argument("--render_name", default=None, type=str,
                        help="Restrict to one model directory under results_dir; "
                             "if omitted, all model dirs are processed.")
    parser.add_argument("--keypoint_path", default=None, type=str)
    parser.add_argument("--keypoint_subdir", default="keypoint", type=str)
    parser.add_argument("--max_iterations", default=500, type=int)
    parser.add_argument("--max_distance", default=10.0, type=float,
                        help="Skip cases whose final distance is greater than this. <=0 disables.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-run optimisation even if goal_distance_opt is already in trajectory.json")
    parser.add_argument("--no_video", action="store_true",
                        help="Skip writing the optimisation video (faster).")
    parser.add_argument("--no_dino", action="store_true",
                        help="Skip DINO similarity computation after optimisation.")

    args = get_combined_args(parser)

    scene_specs = [(s, os.path.join(args.outputs_root, s), os.path.join(args.data_root, s)) for s in args.scenes]

    dino_sim = None if args.no_dino else DINO_Similarity()

    grand_total = 0
    grand_skip = 0
    grand_improved = 0

    for scene_name, scene_model_path, scene_source_path in scene_specs:
        if not os.path.isdir(scene_model_path):
            print(f"[skip] scene path not found: {scene_model_path}")
            continue

        case_dirs = discover_cases(scene_model_path, args.results_dir, args.render_name)
        if not case_dirs:
            print(f"[{scene_name}] no case dirs found under {args.results_dir}/{args.render_name or '*'}")
            continue
        print(f"\n========== POSE OPT: SCENE {scene_name} ({len(case_dirs)} cases) ==========")

        keypoint_path = (args.keypoint_path
                         if args.keypoint_path and os.path.isabs(args.keypoint_path)
                         else os.path.join(scene_model_path, args.keypoint_subdir))
        print(f"  keypoint_path = {keypoint_path}")

        # Load Gaussian scene once
        try:
            dataset, gaussians, scene_obj, background, _ = load_scene(
                scene_model_path, scene_source_path, args, args.iteration
            )
        except Exception as e:
            print(f"[ERROR] Failed to load scene {scene_name}: {e}")
            continue
        train_cams = scene_obj.getTrainCameras()
        if not train_cams:
            print(f"[{scene_name}] no train cameras, skipping")
            del scene_obj, gaussians, background, dataset
            torch.cuda.empty_cache()
            continue
        ref_view = train_cams[min(args.init_viewpoint, len(train_cams) - 1)]

        pipeline_params = pipeline.extract(args)
        pose_optimizer = PoseOptimizer(
            gaussians=gaussians,
            pipeline=pipeline_params,
            background=background,
        )

        scene_skip = scene_done = scene_improved = 0
        scene_t0 = time.time()
        for case_dir in tqdm(case_dirs, desc=f"[{scene_name}] pose-opt"):
            try:
                res = optimise_case(
                    case_dir=case_dir,
                    scene_model_path=scene_model_path,
                    keypoint_path=keypoint_path,
                    pose_optimizer=pose_optimizer,
                    gaussians=gaussians,
                    pipeline=pipeline_params,
                    background=background,
                    ape_code=args.ape,
                    ref_view=ref_view,
                    dino_sim=dino_sim,
                    max_iterations=args.max_iterations,
                    max_distance=args.max_distance,
                    overwrite=args.overwrite,
                    save_video=not args.no_video,
                )
            except Exception as e:
                print(f"[ERROR] {case_dir}: {e}")
                continue
            if res is None or res.get("skipped"):
                scene_skip += 1
                if res is not None:
                    print(f"  skip {os.path.basename(case_dir)}: {res.get('reason')}")
            else:
                scene_done += 1
                improvement = res["before"] - res["after"]
                if improvement > 0:
                    scene_improved += 1
                print(f"  {os.path.basename(case_dir)}: "
                      f"{res['before']:.2f} -> {res['after']:.2f} m  "
                      f"sim_opt={res['sim_opt']!s}  ({res['opt_time_s']:.1f}s)")
            torch.cuda.empty_cache()

        print(f"[{scene_name}] done={scene_done} skip={scene_skip} improved={scene_improved} "
              f"in {time.time() - scene_t0:.1f}s")
        grand_total += scene_done
        grand_skip += scene_skip
        grand_improved += scene_improved

        del pose_optimizer, scene_obj, gaussians, background, dataset
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n========== POSE OPT SUMMARY ==========")
    print(f"  optimised: {grand_total}")
    print(f"  improved : {grand_improved}")
    print(f"  skipped  : {grand_skip}")


if __name__ == "__main__":
    main()
