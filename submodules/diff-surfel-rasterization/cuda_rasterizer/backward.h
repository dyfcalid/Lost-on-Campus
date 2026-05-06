/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CUDA_RASTERIZER_BACKWARD_H_INCLUDED
#define CUDA_RASTERIZER_BACKWARD_H_INCLUDED

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace BACKWARD
{
	void render(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		float focal_x, float focal_y,
		const float* bg_color,
		const float2* means2D,
		const float* sigmas, 
		const float4* normal_geovalue,
		const float* colors,
		const float* transMats,
		const float4* depths,
		const float* final_Ts,
		const uint32_t* n_contrib,
		const float* dL_dpixels,
		const float* dL_dothers,
		float4* dL_ddepth, 
		float* dL_dtransMat,
		float4* dL_dmean2D,
		float* dL_dnormal3D,
		float* dL_dgeovalue,
		float* dL_dcolors, 
		float* dL_dsigmas);

	void preprocess(
		int P, int D, int M,
		const float3* means,
		const float3* vertexA, 
		const float3* vertexB, 
		const float3* vertexC, 
		const float3* normals, 
		const int* radii,
		const float* shs,
		const bool* clamped,
		const float* transMats,
		const bool transMats_precomp, 
		const float* view,
		const float* proj,
		const float focal_x, const float focal_y,
		const float tan_fovx, const float tan_fovy,
		const glm::vec3* campos,
		float4* dL_dmean2D,
		float3* dL_dnormal3D,
		float* dL_dtransMat,
		float* dL_dcolor,
		float* dL_dsh,
		glm::vec3* dL_dmeans, 
		glm::vec3* dL_dvertexA, 
		glm::vec3* dL_dvertexB, 
		glm::vec3* dL_dvertexC, 
		glm::vec4* dL_ddepth);
}

#endif
