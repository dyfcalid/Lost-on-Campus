import os
import math
import numpy as np
import torch
import imageio
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from scene.cameras import Camera
import json
import time
from typing import List, Dict, Any
from utils.visualize_utils import render_bird_eye_view, visualize_trajectory_on_map

def weighted_percentile(x, w, ps, assume_sorted=False):
    """Compute the weighted percentile(s) of a single vector."""
    x = x.reshape([-1])
    w = w.reshape([-1])
    if not assume_sorted:
        sortidx = np.argsort(x)
        x, w = x[sortidx], w[sortidx]
    acc_w = np.cumsum(w)
    return np.interp(np.array(ps) * (acc_w[-1] / 100), acc_w, x)

def vis_depth(depth):
    """Visualize the depth map with colormap.
       Rescales the values so that depth_min and depth_max map to 0 and 1,
       respectively.
    """
    import matplotlib

    percentile = 99
    eps = 1e-10

    lo_auto, hi_auto = weighted_percentile(
        depth, np.ones_like(depth), [50 - percentile / 2, 50 + percentile / 2])
    lo = None or (lo_auto - eps)
    hi = None or (hi_auto + eps)
    curve_fn = lambda x: 1/(x + eps)

    depth, lo, hi = [curve_fn(x) for x in [depth, lo, hi]]
    depth = np.nan_to_num(
            np.clip((depth - np.minimum(lo, hi)) / np.abs(hi - lo), 0, 1))
    colorized = matplotlib.colormaps['turbo'](depth)[:, :, :3]

    # return np.uint8(colorized[..., ::-1] * 255)
    return np.uint8(colorized * 255)

def save_depth(depth_pred, output_dir_tif, pred_name_base):
    # depth_pred = (100 * depth_pred)
    depth_pred = depth_pred.squeeze().cpu().detach()
    # normalize depth to 0-1
    depth_pred = (depth_pred-torch.min(depth_pred))/(torch.max(depth_pred)-torch.min(depth_pred))
    depth_pred_np = depth_pred.numpy()
    colormap = plt.get_cmap('Spectral')  # Use "Spectral" colormap
    depth_colored = colormap(depth_pred_np)  # Returns RGBA (H, W, 4)
    depth_colored = (depth_colored[:, :, :3] * 255).astype('uint8')
    imageio.imsave(os.path.join(output_dir_tif, pred_name_base + '-depth.png'), depth_colored)

def Rx(theta):
    c,s = math.cos(theta), math.sin(theta)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]], dtype=np.float32)

def Ry(theta):
    c,s = math.cos(theta), math.sin(theta)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]], dtype=np.float32)

def Rz(theta):
    c,s = math.cos(theta), math.sin(theta)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]], dtype=np.float32)

def camera_center_from_RT(R_wc, T_wc):
    return (-R_wc.T @ T_wc)

def RT_from_center(R_wc, C_world):
    """Given R_wc (3x3) and desired center C_world (3,), return updated (R_wc, T_wc)."""
    T = -R_wc @ C_world.reshape(3)
    return R_wc.astype(np.float32), T.astype(np.float32)

def world2cam_from_c2w(R_c2w, C_world):
    """Given camera->world rotation and camera center, return (R_wc, T_wc)."""
    R_wc = R_c2w.T
    T_wc = -R_wc @ C_world.reshape(3)
    return R_wc.astype(np.float32), T_wc.astype(np.float32)

def local_axes_from_Rwc(R_wc):
    """Return (right, up, forward) in world coords from world->camera R."""
    Rc2w = R_wc.T
    right   = Rc2w[:, 0]
    up      = Rc2w[:, 1]
    forward = Rc2w[:, 2]
    return right.astype(np.float32), up.astype(np.float32), forward.astype(np.float32)

def make_cubemap_from_base_orientation(
    base_cam,
    face_size=256,
    use_base_as="F",
):

    device = base_cam.data_device if hasattr(base_cam, "data_device") else torch.device("cuda")

    # Base extrinsics (world->camera) and center
    R_wc_base = base_cam.R
    R_wc_base = R_wc_base.transpose()
    # T_wc_base = base_cam.T
    # C = camera_center_from_RT(R_wc_base, T_wc_base)  # (3,)
    C = base_cam.camera_center.detach().cpu().numpy()   # (3,)

    # Base camera-to-world rotation
    R_c2w_base = R_wc_base.T

    # 90° FOV for cubemap faces
    FoVx = FoVy = math.pi / 2.0

    rel = {
        "F": np.eye(3, dtype=np.float32),       # forward
        "B": Ry(math.pi) ,                      # back (yaw 180°)
        "R": Ry(+math.pi/2),                    # right (yaw +90°)
        "L": Ry(-math.pi/2),                    # left  (yaw -90°)
        "U": Rx(+math.pi/2),                    # up    (pitch +90°)
        "D": Rx(-math.pi/2),                    # down  (pitch -90°)
    }

    order = ["R","L","U","D","F","B"]

    blank = torch.zeros(3, face_size, face_size, device=device)

    faces_out = {}
    for i, name in enumerate(order):
        # Relative rotation in camera frame
        R_rel_cam = rel[name]
        # Face orientation in world frame
        R_c2w_face = (R_c2w_base @ rel[use_base_as].T) @ R_rel_cam

        # Convert back to world->camera and T using same center
        R_wc_face, T_wc_face = world2cam_from_c2w(R_c2w_face, C)

        cam = Camera(
            colmap_id=-1,
            R=R_wc_face.transpose(), T=T_wc_face,
            FoVx=FoVx, FoVy=FoVy,
            image=blank.clone(),
            gt_alpha_mask=None,
            gt_non_transient_mask=None,
            gt_sky_mask=None,
            image_name=f"cube_{name}",
            resolution_scale=1.0,
            uid=int(base_cam.uid)*10 + i if hasattr(base_cam,"uid") else i,
            trans=getattr(base_cam, "trans", np.array([0.,0.,0.])),
            scale=float(getattr(base_cam, "scale", 1.0)),
            data_device=str(device)
        )
        cam.image_width  = face_size
        cam.image_height = face_size
        cam.camera_center = base_cam.camera_center # to avoid drift
        faces_out[name] = cam

    return faces_out

def rotation_matrix_from_axis_angle(axis, angle_rad):
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    x, y, z = axis
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    C = 1.0 - c
    return np.array([
        [c + x*x*C,     x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s,   c + y*y*C,   y*z*C - x*s],
        [z*x*C - y*s,   z*y*C + x*s, c + z*z*C  ]
        ], dtype=np.float32)

def determine_collision(depth, output_dir_tif, pred_name_base, threshold=0.5, sky_value=100., percentage=5., min_area=50, save_img=True):
    # Validity mask
    mask = np.isfinite(depth) & (depth > 0)
    mask &= (depth < sky_value)
    num_valid = int(np.count_nonzero(mask))

    # imageio.imsave(os.path.join(output_dir_tif, pred_name_base + '-valid.png'), mask.astype('uint8')*255)
    danger = mask & (depth < threshold)
    # imageio.imsave(os.path.join(output_dir_tif, pred_name_base + '-danger.png'), danger.astype('uint8')*255)

    # percentage threshold
    num_danger = int(np.count_nonzero(danger))
    hit_pct = 100.0 * (num_danger / num_valid)

    # max connected component
    max_count = 0
    danger_uint = danger.astype(np.uint8)
    n, labels = cv2.connectedComponents(danger_uint, connectivity=8)
    if n > 1:
        counts = np.bincount(labels.ravel())[1:]  # skip background
        max_count = int(counts.max()) if counts.size else 0

    collide = (hit_pct >= percentage) or (max_count >= min_area)
    # print(f'{hit_pct} % of depth is smaller than step size {threshold}')
    print(f'hit_pct: {hit_pct} %, max_area: {max_count}')
    if collide and save_img:
        imageio.imsave(os.path.join(output_dir_tif, pred_name_base + '-valid.png'), mask.astype('uint8')*255)
        imageio.imsave(os.path.join(output_dir_tif, pred_name_base + '-danger.png'), danger.astype('uint8')*255)
    return collide

def save_img_f32(depthmap, pth):
  """Save an image (probably a depthmap) to disk as a float32 TIFF."""
  with open(pth, 'wb') as f:
    Image.fromarray(np.nan_to_num(depthmap).astype(np.float32)).save(f, 'TIFF')



def save_everything(
    model_path,
    iteration,
    keypoint_path,
    uid_path,
    init_uid,
    goal_uid,
    init_location,
    goal_location,
    traj_length,
    traj_history,
    rotation_history,
    action_history,
    vlm_name,
    vlm_call_count,
    vllm_outputs,
    render_path,
    logging,
    gaussians,
    pipeline,
    background,
    goal_distances=None,
    goal_distance_opt=None,
    similarity_scores=None,
    final_similarity_opt=None,
    # world_up_axis=None,
):

    # ================= SAVE TRAJECTORY METADATA =================
    metadata = {
        "model_path": model_path,
        "gaussian_checkpoint": os.path.join(model_path, "point_cloud", f"iteration_{iteration}"),
        "keypoint_path": keypoint_path,
        "uid_path": uid_path,
        "init_uid": init_uid,
        "goal_uid": goal_uid,
        "vlm_name": vlm_name,
        "vlm_call_count": vlm_call_count,
        "action_length": len(action_history),
        "traj_length": traj_length,
        "actions": action_history,
        "trajectory": traj_history,
        "rotations": rotation_history,
        "init_location": init_location,
        "goal_location": goal_location,
        "vllm_outputs": vllm_outputs,
    }

    # Optionally store per-step distance-to-goal if provided
    if goal_distances is not None:
        metadata["goal_distances"] = goal_distances

    if goal_distance_opt is not None:
        metadata["goal_distance_opt"] = float(goal_distance_opt)

    if similarity_scores is not None:
        metadata["similarity_scores"] = [float(sim) for sim in similarity_scores]

    if final_similarity_opt is not None:
        metadata["final_similarity_opt"] = float(final_similarity_opt)

    os.makedirs(render_path, exist_ok=True)
    traj_json_path = os.path.join(render_path, "trajectory.json")
    with open(traj_json_path, "w") as f:
        json.dump(metadata, f, indent=4)
    logging(f"Saved trajectory metadata → {traj_json_path}")

    # ================= AUTO-GENERATE NAV MAP =================
    if len(traj_history) > 0:
        traj_array = np.array(traj_history, dtype=np.float32)
        center = (traj_array.min(axis=0) + traj_array.max(axis=0)) / 2
    else:
        # Fallback to initial position if no trajectory
        center = np.array(init_location, dtype=np.float32)
    
    init_point = init_location
    # save map image
    key_points = []
    if goal_location is not None: key_points.append(goal_location)
    key_points.extend(traj_history)
    map_image, bounds, scale, traj_bounds = render_bird_eye_view(
        gaussians, pipeline, background, center,
        traj_points=traj_history,
        key_points=key_points, 
        size_meters=50, 
        resolution=1024,
        focus_on_trajectory=True, 
        padding_factor=1.0,
        # world_up_axis=world_up_axis,
        )
    visualize_trajectory_on_map(
        map_image, traj_history,
        bounds=bounds,
        scale=scale,
        traj_bounds=traj_bounds,
        save_path=os.path.join(render_path, "map.jpg"),
        init_point=init_point,
        goal_point=goal_location,
    )


def sanitize_messages_for_log(messages: List[Dict[str, Any]]) -> str:
    """
    Sanitizes VLM messages for logging by replacing image data with [image_name] placeholders.
    
    Args:
        messages: List of message dictionaries containing role and content
        
    Returns:
        str: A formatted string representation of messages with images replaced by placeholders
    """
    result = []
    
    for msg in messages:
        role = msg.get('role', 'unknown')
        content = msg.get('content', [])
        
        result.append(f"{'-'*50}")
        result.append(f"Message - Role: {role.upper()}")
        result.append(f"{'-'*50}")
        
        # Handle string content
        if isinstance(content, str):
            result.append(content)
            continue
        
        # Handle list of content items
        if isinstance(content, list):
            content_parts = []
            for item in content:
                if isinstance(item, dict):
                    item_type = item.get('type', 'unknown')
                    
                    if item_type == 'text':
                        text = item.get('text', '')
                        content_parts.append(text)
                    
                    elif item_type == 'image_url':
                        image_url_data = item.get('image_url', {})
                        name = image_url_data.get('name', 'image')
                        content_parts.append(f"[img:{name}]")
                
                elif isinstance(item, str):
                    content_parts.append(item)
            
            result.append(''.join(content_parts))
    
    result.append(f"{'-'*50}\n")
    
    return '\n'.join(result)