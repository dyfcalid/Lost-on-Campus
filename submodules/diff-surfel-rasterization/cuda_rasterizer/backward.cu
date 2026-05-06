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

#include "backward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Backward version of the rendering procedure.
template <uint32_t C>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	float focal_x, float focal_y,
	const float* __restrict__ bg_color,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ sigmas, 
	const float4* __restrict__ normal_geovalue,
	const float* __restrict__ colors,
	const float* __restrict__ transMats,
	const float4* __restrict__ depths,
	const float* __restrict__ final_Ts,
	const uint32_t* __restrict__ n_contrib,
	const float* __restrict__ dL_dpixels,
	const float* __restrict__ dL_dothers,
	float4* __restrict__ dL_ddepths, 
	float * __restrict__ dL_dtransMat,
	float4* __restrict__ dL_dmean2D,
	float* __restrict__ dL_dnormal3D,
	float* __restrict__ dL_dgeovalue,
	float* __restrict__ dL_dcolors, 
	float* __restrict__ dL_dsigmas)
{
	// We rasterize again. Compute necessary block info.
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	const uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = {(float)pix.x, (float)pix.y};

	const bool inside = pix.x < W&& pix.y < H;
	const uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];

	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

	bool done = !inside;
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float4 collected_normal_geovalue[BLOCK_SIZE];
	__shared__ float4 collected_depth_sigma[BLOCK_SIZE];
	__shared__ float collected_colors[C * BLOCK_SIZE];
	
	__shared__ glm::vec3 collected_Ta[BLOCK_SIZE];
	__shared__ glm::vec3 collected_Tb[BLOCK_SIZE];
	__shared__ glm::vec3 collected_Tc[BLOCK_SIZE];
	__shared__ glm::vec3 collected_Tw[BLOCK_SIZE];
	// __shared__ float collected_depths[BLOCK_SIZE];

	// In the forward, we stored the final value for T, the
	// product of all (1 - alpha) factors. 
	const float T_final = inside ? final_Ts[pix_id] : 0;
	float T = T_final;

	// We start from the back. The ID of the last contributing
	// Triangle is known from each pixel from the forward.
	uint32_t contributor = toDo;
	const int last_contributor = inside ? n_contrib[pix_id] : 0;

	float accum_rec[C] = { 0 };
	float dL_dpixel[C];

#if RENDER_AXUTILITY
	float dL_dreg;
	float dL_ddepth;
	float dL_daccum;
	float dL_dnormal2D[3];
	const int median_contributor = inside ? n_contrib[pix_id + H * W] : 0;
	float dL_dmedian_depth;
	float dL_dmax_dweight;
	float dL_derror;

	if (inside) {
		dL_ddepth = dL_dothers[DEPTH_OFFSET * H * W + pix_id];
		dL_daccum = dL_dothers[ALPHA_OFFSET * H * W + pix_id];
		dL_dreg = dL_dothers[DISTORTION_OFFSET * H * W + pix_id];
		for (int i = 0; i < 3; i++) 
			dL_dnormal2D[i] = dL_dothers[(NORMAL_OFFSET + i) * H * W + pix_id];

		dL_dmedian_depth = dL_dothers[MIDDEPTH_OFFSET * H * W + pix_id];
		dL_derror = dL_dothers[ERROR_OFFSET * H * W + pix_id];
		// dL_dmax_dweight = dL_dothers[MEDIAN_WEIGHT_OFFSET * H * W + pix_id];
	}

	// for compute gradient with respect to depth and normal
	float last_depth = 0;
	float last_normal[3] = { 0 };
	float accum_depth_rec = 0;
	float accum_alpha_rec = 0;
	float accum_normal_rec[3] = {0};
	// for compute gradient with respect to the distortion map
	const float final_D = inside ? final_Ts[pix_id + H * W] : 0;
	const float final_D2 = inside ? final_Ts[pix_id + 2 * H * W] : 0;
	const float final_A = 1 - T_final;
	float last_dL_dT = 0;
#endif

	if (inside){
		for (int i = 0; i < C; i++)
			dL_dpixel[i] = dL_dpixels[i * H * W + pix_id];
	}

	float last_alpha = 0;
	float last_color[C] = { 0 };

	// Traverse all Triangles
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// Load auxiliary data into shared memory, start in the BACK
		// and load them in revers order.
		block.sync();
		const int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			const int coll_id = point_list[range.y - progress - 1];
			collected_id[block.thread_rank()] = coll_id;
			collected_normal_geovalue[block.thread_rank()] = normal_geovalue[coll_id];
			collected_depth_sigma[block.thread_rank()] = {depths[coll_id].y, depths[coll_id].z, depths[coll_id].w, sigmas[coll_id]};

			collected_Ta[block.thread_rank()] = glm::vec3(transMats[12 * coll_id+0], transMats[12 * coll_id+1], transMats[12 * coll_id+2]);
			collected_Tb[block.thread_rank()] = glm::vec3(transMats[12 * coll_id+3], transMats[12 * coll_id+4], transMats[12 * coll_id+5]);
			collected_Tc[block.thread_rank()] = glm::vec3(transMats[12 * coll_id+6], transMats[12 * coll_id+7], transMats[12 * coll_id+8]);
			collected_Tw[block.thread_rank()] = glm::vec3(transMats[12 * coll_id+9], transMats[12 * coll_id+10], transMats[12 * coll_id+11]);
			for (int i = 0; i < C; i++)
				collected_colors[i * BLOCK_SIZE + block.thread_rank()] = colors[coll_id * C + i];
				// collected_depths[block.thread_rank()] = depths[coll_id];
		}
		block.sync();

		// Iterate over Triangles
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current Triangle ID. Skip, if this one
			// is behind the last contributor for this pixel.
			contributor--;
			if (contributor >= last_contributor)
				continue;
			
			const int global_id = collected_id[j];
			const auto Ta = collected_Ta[j];
			const auto Tb = collected_Tb[j];
			const auto Tc = collected_Tc[j];
			const auto Tw = collected_Tw[j];
			const float4 nor_o = collected_normal_geovalue[j];
			const float4 dep_s = collected_depth_sigma[j];

			const glm::mat3 mT = glm::mat3x3(Ta, Tb, Tc);
			const glm::vec3 x = glm::vec3(pixf.x, pixf.y, 1.0F);
			auto raw_perspective_incorrect_barycentric = (mT * x);
			auto raw_barycentric = Tw * raw_perspective_incorrect_barycentric;
			if ( raw_barycentric.x < 0.0f || raw_barycentric.y < 0.0f || raw_barycentric.z < 0.0f )
				continue;
			
			auto one_over_sum = 1.0F / (raw_barycentric.x + raw_barycentric.y + raw_barycentric.z);
			auto barycentric = raw_barycentric * one_over_sum;

			// compute depth
			float c_d = dep_s.x * barycentric.x + dep_s.y * barycentric.y + dep_s.z * barycentric.z;
			float sigma = dep_s.w;
			if (c_d < near_n) continue;
			
			float normal[3] = {nor_o.x, nor_o.y, nor_o.z};
			float geovalue = nor_o.w;
			float rho = 3.0f * min(barycentric.x, min(barycentric.y, barycentric.z));
			float G = (M_E / (M_E - 1.0f)) * (expf(-(1.0f - rho) * (1.0f - rho)) - 1.0f / M_E);
			float alpha = min(0.99f, footprint_activation(geovalue * G));
			if (alpha < 1.0f / 255.0f)
				continue;

			T = T / (1.f - alpha);
			const float dchannel_dcolor = alpha * T;
			const float w = alpha * T;
			// Propagate gradients to per-Triangle colors and keep
			// gradients w.r.t. alpha (blending factor for a Triangle/pixel
			// pair).
			float dL_dalpha = 0.0f;
			
			for (int ch = 0; ch < C; ch++)
			{
				const float c = collected_colors[ch * BLOCK_SIZE + j];
				// Update last color (to be used in the next iteration)
				accum_rec[ch] = last_alpha * last_color[ch] + (1.f - last_alpha) * accum_rec[ch];
				last_color[ch] = c;

				const float dL_dchannel = dL_dpixel[ch];
				dL_dalpha += (c - accum_rec[ch]) * dL_dchannel;
				// Update the gradients w.r.t. color of the Triangle. 
				// Atomic, since this pixel is just one of potentially
				// many that were affected by this Triangle.
				atomicAdd(&(dL_dcolors[global_id * C + ch]), dchannel_dcolor * dL_dchannel);
			}

			float dL_dz = 0.0f;
			float dL_dweight = 0;
#if RENDER_AXUTILITY
			const float m_d = far_n / (far_n - near_n) * (1 - near_n / c_d);
			const float dmd_dd = (far_n * near_n) / ((far_n - near_n) * c_d * c_d);
			if (contributor == median_contributor-1) {
				dL_dz += dL_dmedian_depth;
				// dL_dweight += dL_dmax_dweight;
			}
#if DETACH_WEIGHT 
			// if not detached weight, sometimes 
			// it will bia toward creating extragated 2D Triangles near front
			dL_dweight += 0;
#else
			dL_dweight += (final_D2 + m_d * m_d * final_A - 2 * m_d * final_D) * dL_dreg;
#endif
			dL_dalpha += dL_dweight - last_dL_dT;
			// propagate the current weight W_{i} to next weight W_{i-1}
			last_dL_dT = dL_dweight * alpha + (1 - alpha) * last_dL_dT;
			const float dL_dmd = 2.0f * (T * alpha) * (m_d * final_A - final_D) * dL_dreg;
			dL_dz += dL_dmd * dmd_dd;

			// Propagate gradients w.r.t ray-splat depths
			accum_depth_rec = last_alpha * last_depth + (1.f - last_alpha) * accum_depth_rec;
			last_depth = c_d;
			dL_dalpha += (c_d - accum_depth_rec) * dL_ddepth;
#if RENDER_AXUTILITY
			dL_dz += alpha * T * dL_ddepth; 
#endif
			// Propagate gradients w.r.t. color ray-splat alphas
			accum_alpha_rec = last_alpha * 1.0 + (1.f - last_alpha) * accum_alpha_rec;
			dL_dalpha += (1 - accum_alpha_rec) * dL_daccum;

			// Propagate gradients to per-Triangle normals
			for (int ch = 0; ch < 3; ch++) {
				accum_normal_rec[ch] = last_alpha * last_normal[ch] + (1.f - last_alpha) * accum_normal_rec[ch];
				last_normal[ch] = normal[ch];
				dL_dalpha += (normal[ch] - accum_normal_rec[ch]) * dL_dnormal2D[ch];
				atomicAdd((&dL_dnormal3D[global_id * 3 + ch]), alpha * T * dL_dnormal2D[ch]);
			}
#endif

			dL_dalpha *= T;
			// Update last alpha (to be used in the next iteration)
			last_alpha = alpha;

			// Account for fact that alpha also influences how much of
			// the background color is added if nothing left to blend
			float bg_dot_dpixel = 0;
			for (int i = 0; i < C; i++)
				bg_dot_dpixel += bg_color[i] * dL_dpixel[i];
			dL_dalpha += (-T_final / (1.f - alpha)) * bg_dot_dpixel;

			dL_dalpha *= dfootprint_activation(geovalue * G);
			// Helpful reusable temporary variables
			const float dL_dG = nor_o.w * dL_dalpha;
			
			// Should back-prop dL_dG, dL_dz
			glm::vec3 dL_dbarycentric = glm::vec3( dL_dz * dep_s.x, dL_dz * dep_s.y, dL_dz * dep_s.z );
			const float dL_drho = dL_dG * (M_E / (M_E - 1.0f)) * expf(-(1.0f - rho) * (1.0f - rho)) * (2.0F * (1.0F - rho));
			if ( barycentric.x <= barycentric.y && barycentric.x <= barycentric.z )
				dL_dbarycentric.x += dL_drho * 3.0F;
			else if ( barycentric.y <= barycentric.x && barycentric.y <= barycentric.z )
				dL_dbarycentric.y += dL_drho * 3.0F;
			else
				dL_dbarycentric.z += dL_drho * 3.0F;
			
			const glm::vec3 dL_draw_barycentric = one_over_sum * dL_dbarycentric - one_over_sum * one_over_sum * glm::dot(dL_dbarycentric, raw_barycentric);

			const glm::vec3 dL_dTw = dL_draw_barycentric * raw_perspective_incorrect_barycentric;
			const glm::mat3 dL_dT = glm::outerProduct(dL_draw_barycentric * Tw, x);
			const glm::vec3 dL_dTa = dL_dT[0];
			const glm::vec3 dL_dTb = dL_dT[1];
			const glm::vec3 dL_dTc = dL_dT[2];

			atomicAdd(&dL_dtransMat[global_id * 12 + 0],  dL_dTa.x);
			atomicAdd(&dL_dtransMat[global_id * 12 + 1],  dL_dTa.y);
			atomicAdd(&dL_dtransMat[global_id * 12 + 2],  dL_dTa.z);
			atomicAdd(&dL_dtransMat[global_id * 12 + 3],  dL_dTb.x);
			atomicAdd(&dL_dtransMat[global_id * 12 + 4],  dL_dTb.y);
			atomicAdd(&dL_dtransMat[global_id * 12 + 5],  dL_dTb.z);
			atomicAdd(&dL_dtransMat[global_id * 12 + 6],  dL_dTc.x);
			atomicAdd(&dL_dtransMat[global_id * 12 + 7],  dL_dTc.y);
			atomicAdd(&dL_dtransMat[global_id * 12 + 8],  dL_dTc.z);
			atomicAdd(&dL_dtransMat[global_id * 12 + 9],  dL_dTw.x);
			atomicAdd(&dL_dtransMat[global_id * 12 +10],  dL_dTw.y);
			atomicAdd(&dL_dtransMat[global_id * 12 +11],  dL_dTw.z);

			atomicAdd(&(dL_ddepths[global_id].y), dL_dz * barycentric.x);
			atomicAdd(&(dL_ddepths[global_id].z), dL_dz * barycentric.y);
			atomicAdd(&(dL_ddepths[global_id].w), dL_dz * barycentric.z);

			atomicAdd(&(dL_dgeovalue[global_id]), G * dL_dalpha);
			// atomicAdd(&(dL_dsigmas[global_id]), dL_dG * G * logf(rho));

			atomicAdd(&(dL_dmean2D[global_id].x), dL_derror * w);
		}
	}
}

template<int C>
__global__ void preprocessCUDA(
	int P, int D, int M,
	const float3* means3D,
	const float3* vertexA, 
	const float3* vertexB, 
	const float3* vertexC, 
	const float3* normals, 
	const int* radii,
	const float* shs,
	const bool* clamped,
	const float* transMats,
	const bool transMats_precomp, 
	const float* viewmatrix,
	const float* projmatrix,
	const float focal_x, 
	const float focal_y,
	const float tan_fovx,
	const float tan_fovy,
	const glm::vec3* campos, 
	// grad input
	float* dL_dtransMats,
	glm::vec3* dL_dnormal3Ds,
	float* dL_dcolors,
	float* dL_dshs,
	float4* dL_dmean2Ds,
	glm::vec3* dL_dmean3Ds,
	glm::vec3* dL_dvertexA, 
	glm::vec3* dL_dvertexB, 
	glm::vec3* dL_dvertexC, 
	glm::vec4* dL_ddepth)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;
	
	const int W = int(focal_x * tan_fovx * 2);
	const int H = int(focal_y * tan_fovy * 2);
	
	// Transform point by projecting
#define TRANSFORM_POINT(name, var) \
	float3 orig_##name = { var[idx].x, var[idx].y, var[idx].z }; \
	float3 view_##name = transformPoint4x3(orig_##name, viewmatrix); \
	float4 homo_##name = transformPoint4x4(orig_##name, projmatrix); \
	float  invw_##name = 1.0f / (homo_##name.w + 0.0000001f); \
	float2 proj_##name = { homo_##name.x * invw_##name, homo_##name.y * invw_##name }; \
	float2 scrn_##name = { ndc2Pix(proj_##name.x, W), ndc2Pix(proj_##name.y, H) };

	TRANSFORM_POINT(p, means3D);
	TRANSFORM_POINT(A, vertexA);
	TRANSFORM_POINT(B, vertexB);
	TRANSFORM_POINT(C, vertexC);
	
	// Propagate dL_ddepth, dL_dnormal3Ds, dL_dtransMats
	// Update dL_dmean2Ds
	dL_dmean3Ds[idx] += transformVec4x3Transpose(make_float3( 0.0F, 0.0F, dL_ddepth[idx].x ), viewmatrix);
	dL_dvertexA[idx] += transformVec4x3Transpose(make_float3( 0.0F, 0.0F, dL_ddepth[idx].y ), viewmatrix);
	dL_dvertexB[idx] += transformVec4x3Transpose(make_float3( 0.0F, 0.0F, dL_ddepth[idx].z ), viewmatrix);
	dL_dvertexC[idx] += transformVec4x3Transpose(make_float3( 0.0F, 0.0F, dL_ddepth[idx].w ), viewmatrix);

	dL_dnormal3Ds[idx] = transformVec4x3Transpose( dL_dnormal3Ds[idx], viewmatrix );

#if DUAL_VISIBLE
	float3 normal = transformVec4x3(((float3*)normals)[idx], viewmatrix);
	float cos = -sumf3(view_p * normal);
	if (fabs(cos) < 1E-8F) return;
	float multiplier = cos > 0 ? 1: -1;
	dL_dnormal3Ds[idx] *= multiplier;
#endif

	if ( !transMats_precomp ) {
		glm::mat4x3 transMat = ((glm::mat4x3*)transMats)[idx];
		glm::mat4x3 dL_dtransMat = ((glm::mat4x3*)dL_dtransMats)[idx];
		const auto dL_dscrn = - glm::transpose(glm::mat3x3(transMat[0], transMat[1], transMat[2])) * glm::mat3x3(dL_dtransMat[0], dL_dtransMat[1], dL_dtransMat[2]) * glm::transpose(glm::mat3x3(transMat[0], transMat[1], transMat[2]));
		auto dL_dproj = glm::mat3x2(
			glm::vec2(dL_dscrn[0].x * 0.5F * W, dL_dscrn[0].y * 0.5F * H), 
			glm::vec2(dL_dscrn[1].x * 0.5F * W, dL_dscrn[1].y * 0.5F * H), 
			glm::vec2(dL_dscrn[2].x * 0.5F * W, dL_dscrn[2].y * 0.5F * H)
		);
		auto dL_dxyzw = glm::mat3x4(
			glm::vec4(dL_dproj[0].x * invw_A, dL_dproj[0].y * invw_A, 0.0F, (dL_dtransMat[3].x + dL_dproj[0].x * homo_A.x + dL_dproj[0].y * homo_A.y) * (-invw_A * invw_A)), 
			glm::vec4(dL_dproj[1].x * invw_B, dL_dproj[1].y * invw_B, 0.0F, (dL_dtransMat[3].y + dL_dproj[1].x * homo_B.x + dL_dproj[1].y * homo_B.y) * (-invw_B * invw_B)), 
			glm::vec4(dL_dproj[2].x * invw_C, dL_dproj[2].y * invw_C, 0.0F, (dL_dtransMat[3].z + dL_dproj[2].x * homo_C.x + dL_dproj[2].y * homo_C.y) * (-invw_C * invw_C))
		);
		dL_dvertexA[idx] += transformVec4x4Transpose(dL_dxyzw[0], projmatrix);
		dL_dvertexB[idx] += transformVec4x4Transpose(dL_dxyzw[1], projmatrix);
		dL_dvertexC[idx] += transformVec4x4Transpose(dL_dxyzw[2], projmatrix);

		// hack the gradient here for densitification
		// dL_dmean2Ds[idx].x = (1.F/3.F) * (dL_dproj[0].x * view_A.z + dL_dproj[1].x * view_B.z + dL_dproj[2].x * view_C.z);
		// dL_dmean2Ds[idx].y = (1.F/3.F) * (dL_dproj[0].y * view_A.z + dL_dproj[1].y * view_B.z + dL_dproj[2].y * view_C.z);
		// dL_dmean2Ds[idx].z = (1.F/3.F) * (fabs(dL_dproj[0].x * view_A.z) + fabs(dL_dproj[1].x * view_B.z) + fabs(dL_dproj[2].x * view_C.z));
		// dL_dmean2Ds[idx].w = (1.F/3.F) * (fabs(dL_dproj[0].y * view_A.z) + fabs(dL_dproj[1].y * view_B.z) + fabs(dL_dproj[2].y * view_C.z));
	}
}


void BACKWARD::preprocess(
	int P, int D, int M,
	const float3* means3D,
	const float3* vertexA, 
	const float3* vertexB, 
	const float3* vertexC, 
	const float3* normals, 
	const int* radii,
	const float* shs,
	const bool* clamped,
	const float* transMats,
	const bool transMats_precomp, 
	const float* viewmatrix,
	const float* projmatrix,
	const float focal_x, const float focal_y,
	const float tan_fovx, const float tan_fovy,
	const glm::vec3* campos, 
	float4* dL_dmean2Ds,
	float3* dL_dnormal3Ds,
	float* dL_dtransMats,
	float* dL_dcolors,
	float* dL_dshs,
	glm::vec3* dL_dmean3Ds,
	glm::vec3* dL_dvertexA, 
	glm::vec3* dL_dvertexB, 
	glm::vec3* dL_dvertexC, 
	glm::vec4* dL_ddepth)
{	
	preprocessCUDA<NUM_CHANNELS><< <(P + 255) / 256, 256 >> > (
		P, D, M,
		means3D,
		vertexA, 
		vertexB, 
		vertexC, 
		normals, 
		radii,
		shs,
		clamped,
		transMats,
		transMats_precomp, 
		viewmatrix,
		projmatrix,
		focal_x, 
		focal_y,
		tan_fovx,
		tan_fovy,
		campos,	
		dL_dtransMats,
		(glm::vec3*)dL_dnormal3Ds,
		dL_dcolors,
		dL_dshs,
		dL_dmean2Ds,
		dL_dmean3Ds,
		dL_dvertexA, 
		dL_dvertexB, 
		dL_dvertexC, 
		dL_ddepth
	);
}

void BACKWARD::render(
	const dim3 grid, const dim3 block,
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
	float* dL_dsigmas)
{
	renderCUDA<NUM_CHANNELS> << <grid, block >> >(
		ranges,
		point_list,
		W, H,
		focal_x, focal_y,
		bg_color,
		means2D,
		sigmas, 
		normal_geovalue,
		colors,
		transMats,
		depths,
		final_Ts,
		n_contrib,
		dL_dpixels,
		dL_dothers,
		dL_ddepth, 
		dL_dtransMat,
		dL_dmean2D,
		dL_dnormal3D,
		dL_dgeovalue,
		dL_dcolors, 
		dL_dsigmas
		);
}
