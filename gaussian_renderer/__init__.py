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
import torch
import math
from diff_surfel_rasterization import TriangleRasterizationSettings, TriangleRasterizer

from utils.point_utils import depth_to_normal

def render(viewpoint_camera, splat_list, pipe, bg_color : torch.Tensor, scaling_modifier=1.0, retain_grad=False, ape_code=-1):
    if len(splat_list) == 8:
        xyz, verticesABC, normals, color, geovalue, neural_geovalue, mask, anchor_visible_mask = splat_list
    else:
        xyz, verticesABC, normals, color, geovalue, anchor_visible_mask = splat_list
        neural_geovalue = mask = None

    screenspace_points = torch.zeros((len(verticesABC), 4), requires_grad=True, device="cuda") + 0
    if retain_grad:
        try:
            screenspace_points.retain_grad()
        except:
            pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = TriangleRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=0,
        campos=viewpoint_camera.camera_center,
        prefiltered=False, 
        debug=False
    )

    rasterizer = TriangleRasterizer(raster_settings=raster_settings)

    rendered_image, radii, count_accum, weight_accum, allmap = rasterizer(
        means3D = xyz,
        means2D = screenspace_points,
        vertexA = verticesABC[:, 0, :], 
        vertexB = verticesABC[:, 1, :], 
        vertexC = verticesABC[:, 2, :], 
        geovalues = geovalue,
        sigmas = torch.zeros_like(geovalue), # dummy variable
        normals = normals, 
        shs = None,
        colors_precomp = color,
        transMat_precomp = None
    )
    
    rets =  {"render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "anchor_visibility_filter": anchor_visible_mask, 
        "radii": radii,
        "selection_mask": mask,
        "neural_geovalue": neural_geovalue,
        "count_accum": count_accum, 
        "weight_accum": weight_accum
    }

    # additional regularizations
    render_alpha = allmap[1:2]

    # get normal map
    # transform normal from view space to world space
    render_normal = allmap[2:5]
    render_normal = (render_normal.permute(1,2,0) @ (viewpoint_camera.world_view_transform[:3,:3].T)).permute(2,0,1)
    
    # get median depth map
    render_depth_median = allmap[5:6]
    render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)

    # get expected depth map
    render_depth_expected = allmap[0:1]
    # render_depth_expected = (render_depth_expected / render_alpha)
    # render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)

    render_depth_expected = (render_depth_expected / render_alpha.clamp_min(1E-8))
    
    # get depth distortion map
    render_dist = allmap[6:7]

    # psedo surface attributes
    # surf depth is either median or expected by setting depth_ratio to 1 or 0
    # for bounded scene, use median depth, i.e., depth_ratio = 1; 
    # for unbounded scene, use expected depth, i.e., depth_ration = 0, to reduce disk anliasing.
    surf_depth = render_depth_expected * (1-pipe.depth_ratio) + (pipe.depth_ratio) * render_depth_median
    
    # assume the depth points form the 'surface' and generate psudo surface normal for regularizations.
    surf_normal = depth_to_normal(viewpoint_camera, surf_depth)
    surf_normal = surf_normal.permute(2,0,1)
    # remember to multiply with accum_alpha since render_normal is unnormalized.
    surf_normal = surf_normal * (render_alpha).detach()

    rend_error = allmap[7:8]
    
    rets.update({
            'rend_alpha': render_alpha,
            'rend_normal': render_normal,
            'rend_dist': render_dist,
            'surf_depth': surf_depth,
            'surf_normal': surf_normal,
            'rend_error': rend_error
    })

    return rets


def prefilter_voxel(viewpoint_camera, pc):
    xyz = pc.get_anchor[pc._anchor_mask]
    xyzw = torch.cat((xyz, torch.ones_like(xyz[:, :1])), dim=-1)
    xyzw = xyzw @ viewpoint_camera.full_proj_transform
    xyz = xyzw[:, :3] / xyzw[:, 3:]
    mask = torch.logical_and(
        torch.logical_and(xyz[:, 0] > -1., xyz[:, 0] < 1.), 
        torch.logical_and(xyz[:, 1] > -1., xyz[:, 1] < 1.)
    )
    mask = torch.logical_and(mask, xyz[:, 2] > 0.2)
    
    visible_mask = pc._anchor_mask.clone()
    visible_mask[pc._anchor_mask] = mask
    return visible_mask
