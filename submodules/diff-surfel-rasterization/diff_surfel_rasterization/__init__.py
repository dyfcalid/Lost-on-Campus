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

from typing import NamedTuple
import torch.nn as nn
import torch
from . import _C

def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.cpu().clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]
    return tuple(copied_tensors)

def rasterize_triangles(
    means3D,
    means2D,
    vertexA, 
    vertexB,
    vertexC,
    geovalues, 
    sigmas, 
    normals, 
    shs,
    colors_precomp,
    transMat_precomp, 
    raster_settings, 
):
    return _RasterizeTriangles.apply(
        means3D,
        means2D,
        vertexA, 
        vertexB,
        vertexC,
        geovalues, 
        sigmas, 
        normals, 
        shs,
        colors_precomp,
        transMat_precomp, 
        raster_settings, 
    )

class _RasterizeTriangles(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        vertexA, 
        vertexB,
        vertexC,
        geovalues, 
        sigmas, 
        normals, 
        shs,
        colors_precomp,
        transMat_precomp, 
        raster_settings, 
    ):

        # Restructure arguments the way that the C++ lib expects them
        args = (
            raster_settings.bg, 
            means3D,
            vertexA, 
            vertexB, 
            vertexC, 
            colors_precomp,
            geovalues,
            sigmas, 
            normals, 
            transMat_precomp, 
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            shs,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                num_rendered, color, others, radii, count_accum, weight_accum, geomBuffer, binningBuffer, imgBuffer = _C.rasterize_triangles(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            num_rendered, color, others, radii, count_accum, weight_accum, geomBuffer, binningBuffer, imgBuffer = _C.rasterize_triangles(*args)

        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.save_for_backward(means3D, means2D, vertexA, vertexB, vertexC, geovalues, sigmas, normals, shs, colors_precomp, transMat_precomp, radii, geomBuffer, binningBuffer, imgBuffer)
        return color, radii, count_accum, weight_accum, others

    @staticmethod
    def backward(ctx, grad_out_color, grad_radii, grad_count_accum, grad_weight_accum, grad_out_others):

        # Restore necessary values from context
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        means3D, means2D, vertexA, vertexB, vertexC, geovalues, sigmas, normals, shs, colors_precomp, transMat_precomp, radii, geomBuffer, binningBuffer, imgBuffer = ctx.saved_tensors

        # Restructure args as C++ method expects them
        args = (raster_settings.bg,
                means3D, 
                vertexA, 
                vertexB, 
                vertexC, 
                radii, 
                colors_precomp, 
                sigmas, 
                normals, 
                transMat_precomp, 
                raster_settings.viewmatrix, 
                raster_settings.projmatrix, 
                raster_settings.tanfovx, 
                raster_settings.tanfovy, 
                grad_out_color,
                grad_out_others,
                shs, 
                raster_settings.sh_degree, 
                raster_settings.campos,
                geomBuffer,
                num_rendered,
                binningBuffer,
                imgBuffer,
                raster_settings.debug)

        # Compute gradients for relevant tensors by invoking backward method
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                grad_means2D, grad_colors_precomp, grad_geovalues, grad_means3D, grad_vertexA, grad_vertexB, grad_vertexC, grad_transMat, grad_sh, grad_sigmas, grad_normals = _C.rasterize_triangles_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
            grad_means2D, grad_colors_precomp, grad_geovalues, grad_means3D, grad_vertexA, grad_vertexB, grad_vertexC, grad_transMat, grad_sh, grad_sigmas, grad_normals = _C.rasterize_triangles_backward(*args)

        grads = (
            torch.nan_to_num(grad_means3D), 
            torch.nan_to_num(grad_means2D), 
            torch.nan_to_num(grad_vertexA), 
            torch.nan_to_num(grad_vertexB), 
            torch.nan_to_num(grad_vertexC), 
            torch.nan_to_num(grad_geovalues), 
            torch.nan_to_num(grad_sigmas), 
            torch.nan_to_num(grad_normals), 
            torch.nan_to_num(grad_sh), 
            torch.nan_to_num(grad_colors_precomp), 
            torch.nan_to_num(grad_transMat), 
            None,
        )

        return grads

class TriangleRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int 
    tanfovx : float
    tanfovy : float
    bg : torch.Tensor
    viewmatrix : torch.Tensor
    projmatrix : torch.Tensor
    sh_degree : int
    campos : torch.Tensor
    prefiltered : bool
    debug : bool

class TriangleRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        # Mark visible points (based on frustum culling for camera) with a boolean 
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(
                positions,
                raster_settings.viewmatrix,
                raster_settings.projmatrix)
            
        return visible

    def forward(self, means3D, means2D, vertexA, vertexB, vertexC, geovalues, sigmas, normals, shs = None, colors_precomp = None, transMat_precomp = None):
        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')
        
        if shs is None:
            shs = torch.Tensor([]).cuda()
        if colors_precomp is None:
            colors_precomp = torch.Tensor([]).cuda()

        if transMat_precomp is None:
            transMat_precomp = torch.Tensor([]).cuda()
        
        # Invoke C++/CUDA rasterization routine
        return rasterize_triangles(
            means3D,
            means2D,
            vertexA, 
            vertexB,
            vertexC,
            geovalues, 
            sigmas, 
            normals, 
            shs,
            colors_precomp,
            transMat_precomp, 
            raster_settings, 
        )
