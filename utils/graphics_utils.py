#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import open3d as o3d
import torch
import math
import numpy as np
from typing import NamedTuple

class BasicPointCloud(NamedTuple):
    points : np.array
    colors : np.array
    normals : np.array

def geom_transform_points(points, transf_matrix):
    P, _ = points.shape
    ones = torch.ones(P, 1, dtype=points.dtype, device=points.device)
    points_hom = torch.cat([points, ones], dim=1)
    points_out = torch.matmul(points_hom, transf_matrix.unsqueeze(0))

    denom = points_out[..., 3:] + 0.0000001
    return (points_out[..., :3] / denom).squeeze(dim=0)

def getWorld2View(R, t):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0
    return np.float32(Rt)

def getWorld2View2(R, t, translate=np.array([.0, .0, .0]), scale=1.0):
    cam_center = -R @ t
    cam_center = (cam_center + translate) * scale

    Rt = np.zeros((4, 4))
    R_wc = R.transpose()
    Rt[:3, :3] = R_wc
    Rt[:3, 3] = -R_wc @ cam_center
    Rt[3, 3] = 1.0

    return np.float32(Rt)

def getProjectionMatrix(znear, zfar, fovX, fovY):
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P

def fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))

def focal2fov(focal, pixels):
    return 2*math.atan(pixels/(2*focal))

def construct_intrinsics(focal_x, focal_y, offset_x, offset_y, width, height, normalize=True, sk=0):
    if normalize:
        focal_x = focal_x / width
        focal_y = focal_y / height
        offset_x = offset_x / width
        offset_y = offset_y / height
    if not isinstance(focal_x, torch.Tensor):
        return torch.tensor([[focal_x, sk, offset_x], [0, focal_y, offset_y], [0, 0, 1]])
    intrinsics = torch.zeros((3, 3), device=focal_x.device, dtype=focal_x.dtype, requires_grad=False)
    intrinsics[0, 0] = focal_x
    intrinsics[0, 1] = sk
    intrinsics[0, 2] = offset_x
    intrinsics[1, 1] = focal_y
    intrinsics[1, 2] = offset_y
    intrinsics[2, 2] = 1.
    return intrinsics

def construct_rays_by_uv(cam2world_matrix, intrinsics, uv, unit_dirs=False):
    N, M = cam2world_matrix.shape[0], uv.shape[0]
    cam_locs_world = cam2world_matrix[:, :3, 3]
    fx = intrinsics[:, 0, 0]
    fy = intrinsics[:, 1, 1]
    cx = intrinsics[:, 0, 2]
    cy = intrinsics[:, 1, 2]
    sk = intrinsics[:, 0, 1]

    uv = uv.unsqueeze(0)

    x_cam = uv[:, :, 0].view(N, -1)
    y_cam = uv[:, :, 1].view(N, -1)
    z_cam = -torch.ones((N, M), device=cam2world_matrix.device)

    x_lift = (x_cam - cx.unsqueeze(-1) + cy.unsqueeze(-1)*sk.unsqueeze(-1)/fy.unsqueeze(-1) - sk.unsqueeze(-1)*y_cam/fy.unsqueeze(-1)) / fx.unsqueeze(-1) * z_cam
    y_lift = (y_cam - cy.unsqueeze(-1)) / fy.unsqueeze(-1) * z_cam

    cam_rel_points = torch.stack((x_lift, y_lift, z_cam, torch.ones_like(z_cam)), dim=-1) # (B, M, 4)
    world_rel_points = torch.bmm(cam2world_matrix, cam_rel_points.permute(0, 2, 1)).permute(0, 2, 1)[:, :, :3] # (B, N, 3)

    ray_dirs = world_rel_points - cam_locs_world[:, None, :]
    # print(ray_dirs)
    if unit_dirs:
        ray_dirs = torch.nn.functional.normalize(ray_dirs, dim=2)
    else:
        ray_dirs = torch.bmm(cam2world_matrix[:, :3, :3].permute(0, 2, 1), ray_dirs.permute(0, 2, 1)).permute(0, 2, 1)
        ray_dirs = -ray_dirs / ray_dirs[..., 2:] # Certain Convention
        ray_dirs = torch.bmm(cam2world_matrix[:, :3, :3], ray_dirs.permute(0, 2, 1)).permute(0, 2, 1)
    # print(ray_dirs)
    ray_origins = cam_locs_world.unsqueeze(1)

    return ray_origins[0], ray_dirs[0]

def estimateQuaternion(u: torch.Tensor, v: torch.Tensor):
    xyz = torch.cross(u, v, dim=-1)
    w = torch.linalg.vector_norm(u, ord=2, dim=-1, keepdim=True) * torch.linalg.vector_norm(v, ord=2, dim=-1, keepdim=True) + (u * v).sum(dim=-1, keepdim=True)
    return torch.cat((w, xyz), dim=-1)

@torch.no_grad()
def estimateTangentPlane(xyz: torch.Tensor):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(xyz.cpu().numpy() if isinstance(xyz, torch.Tensor) else np.asarray(xyz))
    pc.estimate_normals()
    normals = torch.from_numpy(np.asarray(pc.normals)).float().cuda()
    from_normals = torch.zeros_like(normals)
    from_normals[:, -1] = 1
    return estimateQuaternion(from_normals, normals)