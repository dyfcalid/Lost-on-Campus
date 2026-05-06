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

#include "forward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Perform initial steps for each Triangle prior to rasterization.
template<int C>
__global__ void preprocessCUDA(int P, int D, int M,
	const float* orig_points,
	const float* vertexA, 
	const float* vertexB, 
	const float* vertexC, 
	const float* normals, 
	const float* sigmas, 
	const float* geovalues,
	const float* shs,
	bool* clamped,
	const float* transMat_precomp,
	const float* colors_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const glm::vec3* cam_pos,
	const int W, int H,
	const float tan_fovx, const float tan_fovy,
	const float focal_x, const float focal_y,
	int* radii,
	float2* points_xy_image,
	float4* depths,
	float* transMats,
	float* rgb,
	float4* normal_geovalue,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Initialize radius and touched tiles to 0. If this isn't changed,
	// this Triangle will not be processed further.
	radii[idx] = 0;
	tiles_touched[idx] = 0;

	// Perform near culling, quit if outside.
	float3 p_view;
	float sigma = sigmas[idx];
	float geovalue = geovalues[idx];
	if (!in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view) || geovalue < cutoff)
		return;
	
	// Transform point by projecting
#define TRANSFORM_POINT(name, var) \
	float3 orig_##name = { var[3 * idx], var[3 * idx + 1], var[3 * idx + 2] }; \
	float3 view_##name = transformPoint4x3(orig_##name, viewmatrix); \
	float4 homo_##name = transformPoint4x4(orig_##name, projmatrix); \
	float  invw_##name = 1.0f / (homo_##name.w + 0.0000001f); \
	float2 proj_##name = { homo_##name.x * invw_##name, homo_##name.y * invw_##name }; \
	float2 scrn_##name = { ndc2Pix(proj_##name.x, W), ndc2Pix(proj_##name.y, H) };

	TRANSFORM_POINT(p, orig_points);
	TRANSFORM_POINT(A, vertexA);
	TRANSFORM_POINT(B, vertexB);
	TRANSFORM_POINT(C, vertexC);

	if ( !in_frustum_by_ndc(proj_p) && !in_frustum_by_ndc(proj_A) && !in_frustum_by_ndc(proj_B) && !in_frustum_by_ndc(proj_C) || view_A.z <= 0.2f || view_B.z <= 0.2f || view_C.z <= 0.2f )
		return;
	
	// Compute transformation matrix
	glm::mat4x3 T;
	float3 normal = transformVec4x3(((float3*)normals)[idx], viewmatrix);
	if (transMat_precomp == nullptr)
	{
		const auto tmp = glm::inverse(glm::mat3(
			glm::vec3(scrn_A.x, scrn_A.y, 1.0F), 
			glm::vec3(scrn_B.x, scrn_B.y, 1.0F), 
			glm::vec3(scrn_C.x, scrn_C.y, 1.0F)
		));
		T = glm::mat4x3(
			tmp[0], tmp[1], tmp[2], 
			glm::vec3(invw_A, invw_B, invw_C)
		);
		float3 *T_ptr = (float3*)transMats;
		T_ptr[idx * 4 + 0] = {T[0][0], T[0][1], T[0][2]};
		T_ptr[idx * 4 + 1] = {T[1][0], T[1][1], T[1][2]};
		T_ptr[idx * 4 + 2] = {T[2][0], T[2][1], T[2][2]};
		T_ptr[idx * 4 + 3] = {T[3][0], T[3][1], T[3][2]};
	} else {
		glm::vec3 *T_ptr = (glm::vec3*)transMat_precomp;
		T = glm::mat4x3(
			T_ptr[idx * 4 + 0], 
			T_ptr[idx * 4 + 1],
			T_ptr[idx * 4 + 2], 
			T_ptr[idx * 4 + 3]
		);
	}

#if DUAL_VISIBLE
	float cos = -sumf3(p_view * normal);
	if (fabs(cos) < 1E-8F) return;
	float multiplier = cos > 0 ? 1: -1;
	normal = multiplier * normal;
#endif

	// Compute center and radius
	float2 point_image = scrn_p;
	float radius = sqrtf(max(0.0F, -logf((1.0F - 1.0F / M_E) * cutoff / geovalue + 1.0F / M_E))) * max(dist(scrn_p, scrn_A), max(dist(scrn_p, scrn_B), dist(scrn_p, scrn_C)));
	radius = max(ceil(radius), 1.0F);

	uint2 rect_min, rect_max;
	getRect(point_image, radius, rect_min, rect_max, grid);
	if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) <= 0)
		return;

	// Compute colors 
	// if (colors_precomp == nullptr) {
	// 	glm::vec3 result = computeColorFromSH(idx, D, M, (glm::vec3*)orig_points, *cam_pos, shs, clamped);
	// 	rgb[idx * C + 0] = result.x;
	// 	rgb[idx * C + 1] = result.y;
	// 	rgb[idx * C + 2] = result.z;
	// }

	depths[idx] = { view_p.z, view_A.z, view_B.z, view_C.z };
	radii[idx] = (int)radius;
	points_xy_image[idx] = point_image;
	normal_geovalue[idx] = {normal.x, normal.y, normal.z, geovalue};
	tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
}

// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching 
// and rasterizing data.
template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	float focal_x, float focal_y,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ sigmas, 
	const float* __restrict__ features,
	const float* __restrict__ transMats,
	const float4* __restrict__ depths,
	const float4* __restrict__ normal_geovalue,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	float* __restrict__ out_others, 
	int* __restrict__ count_accum, 
	float* __restrict__ weight_accum)
{
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y};

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W&& pix.y < H;
	// Done threads can help with fetching, but don't rasterize
	bool done = !inside;

	// Load start/end range of IDs to process in bit sorted list.
	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float4 collected_normal_geovalue[BLOCK_SIZE];
	__shared__ float4 collected_depth_sigma[BLOCK_SIZE];
	__shared__ glm::vec3 collected_Ta[BLOCK_SIZE];
	__shared__ glm::vec3 collected_Tb[BLOCK_SIZE];
	__shared__ glm::vec3 collected_Tc[BLOCK_SIZE];
	__shared__ glm::vec3 collected_Tw[BLOCK_SIZE];

	// Initialize helper variables
	float T = 1.0f;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };


#if RENDER_AXUTILITY
	// render axutility ouput
	float N[3] = {0};
	float D = { 0 };
	float M1 = {0};
	float M2 = {0};
	float distortion = {0};
	float median_depth = {0};
	// float median_weight = {0};
	float median_contributor = {-1};

#endif

	// Iterate over batches until all done or range is complete
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// End if entire block votes that it is done rasterizing
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Collectively fetch per-Triangle data from global to shared
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_normal_geovalue[block.thread_rank()] = normal_geovalue[coll_id];
			collected_depth_sigma[block.thread_rank()] = {depths[coll_id].y, depths[coll_id].z, depths[coll_id].w, sigmas[coll_id]};

			collected_Ta[block.thread_rank()] = glm::vec3(transMats[12 * coll_id+0], transMats[12 * coll_id+1], transMats[12 * coll_id+2]);
			collected_Tb[block.thread_rank()] = glm::vec3(transMats[12 * coll_id+3], transMats[12 * coll_id+4], transMats[12 * coll_id+5]);
			collected_Tc[block.thread_rank()] = glm::vec3(transMats[12 * coll_id+6], transMats[12 * coll_id+7], transMats[12 * coll_id+8]);
			collected_Tw[block.thread_rank()] = glm::vec3(transMats[12 * coll_id+9], transMats[12 * coll_id+10], transMats[12 * coll_id+11]);
		}
		block.sync();

		// Iterate over current batch
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current position in range
			contributor++;

			const glm::vec3 Ta = collected_Ta[j];
			const glm::vec3 Tb = collected_Tb[j];
			const glm::vec3 Tc = collected_Tc[j];
			const glm::vec3 Tw = collected_Tw[j];
			const float4 nor_o = collected_normal_geovalue[j];
			const float4 dep_s = collected_depth_sigma[j];

			const glm::mat3 mT = glm::mat3x3(Ta, Tb, Tc);
			const glm::vec3 x = glm::vec3(pixf.x, pixf.y, 1.0F);

			auto raw_barycentric = mT * x;
			if ( raw_barycentric.x < 0.0f || raw_barycentric.y < 0.0f || raw_barycentric.z < 0.0f )
				continue;
			
			auto barycentric = Tw * raw_barycentric;
			barycentric = barycentric / (barycentric.x + barycentric.y + barycentric.z);

			// compute depth
			float depth = dep_s.x * barycentric.x + dep_s.y * barycentric.y + dep_s.z * barycentric.z;
			float sigma = dep_s.w;
			if (depth < near_n) continue;
			
			float normal[3] = {nor_o.x, nor_o.y, nor_o.z};
			float geovalue = nor_o.w;
			float rho = 3.0f * min(barycentric.x, min(barycentric.y, barycentric.z));
			float G = (M_E / (M_E - 1.0f)) * (expf(-(1.0f - rho) * (1.0f - rho)) - 1.0f / M_E);
			float alpha = min(0.99f, footprint_activation(geovalue * G));
			if (alpha < 1.0f / 255.0f)
				continue;
			float test_T = T * (1 - alpha);
			if (test_T < 0.0001f)
			{
				done = true;
				continue;
			}

			float w = alpha * T;
#if RENDER_AXUTILITY
			// Render depth distortion map
			// Efficient implementation of distortion loss, see 2DGS' paper appendix.
			float A = 1-T;
			float m = far_n / (far_n - near_n) * (1 - near_n / depth);
			distortion += (m * m * A + M2 - 2 * m * M1) * w;
			D  += depth * w;
			M1 += m * w;
			M2 += m * m * w;


			if (T > 0.5) {
				median_depth = depth;
				// median_weight = w;
				median_contributor = contributor;
			}
			// Render normal map
			for (int ch=0; ch<3; ch++) N[ch] += normal[ch] * w;

			atomicAdd(&count_accum[collected_id[j]], 1);
			atomicAdd(&weight_accum[collected_id[j]], w);
#endif

			// Eq. (3) from 3D Triangle splatting paper.
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += features[collected_id[j] * CHANNELS + ch] * w;
			T = test_T;

			// Keep track of last range entry to update this
			// pixel.
			last_contributor = contributor;
		}
	}

	// All threads that treat valid pixel write out their final
	// rendering data to the frame and auxiliary buffers.
	if (inside)
	{
		final_T[pix_id] = T;
		n_contrib[pix_id] = last_contributor;
		for (int ch = 0; ch < CHANNELS; ch++)
			out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];

#if RENDER_AXUTILITY
		n_contrib[pix_id + H * W] = median_contributor;
		final_T[pix_id + H * W] = M1;
		final_T[pix_id + 2 * H * W] = M2;
		out_others[pix_id + DEPTH_OFFSET * H * W] = D;
		out_others[pix_id + ALPHA_OFFSET * H * W] = 1 - T;
		for (int ch=0; ch<3; ch++) out_others[pix_id + (NORMAL_OFFSET+ch) * H * W] = N[ch];
		out_others[pix_id + MIDDEPTH_OFFSET * H * W] = median_depth;
		out_others[pix_id + DISTORTION_OFFSET * H * W] = distortion;
		// out_others[pix_id + MEDIAN_WEIGHT_OFFSET * H * W] = median_weight;
#endif
	}
}

void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	float focal_x, float focal_y,
	const float2* means2D,
	const float* sigmas, 
	const float* colors,
	const float* transMats,
	const float4* depths,
	const float4* normal_geovalue,
	float* final_T,
	uint32_t* n_contrib,
	const float* bg_color,
	float* out_color,
	float* out_others, 
	int* count_accum, 
	float* weight_accum)
{
	renderCUDA<NUM_CHANNELS> << <grid, block >> > (
		ranges,
		point_list,
		W, H,
		focal_x, focal_y,
		means2D,
		sigmas, 
		colors,
		transMats,
		depths,
		normal_geovalue,
		final_T,
		n_contrib,
		bg_color,
		out_color,
		out_others, 
		count_accum, 
		weight_accum);
}

void FORWARD::preprocess(int P, int D, int M,
	const float* means3D,
	const float* vertexA, 
	const float* vertexB, 
	const float* vertexC, 
	const float* normals, 
	const float* sigmas, 
	const float* geovalues,
	const float* shs,
	bool* clamped,
	const float* transMat_precomp,
	const float* colors_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const glm::vec3* cam_pos,
	const int W, const int H,
	const float focal_x, const float focal_y,
	const float tan_fovx, const float tan_fovy,
	int* radii,
	float2* means2D,
	float4* depths,
	float* transMats,
	float* rgb,
	float4* normal_geovalue,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	preprocessCUDA<NUM_CHANNELS> << <(P + 255) / 256, 256 >> > (
		P, D, M,
		means3D,
		vertexA, 
		vertexB, 
		vertexC, 
		normals, 
		sigmas, 
		geovalues,
		shs,
		clamped,
		transMat_precomp,
		colors_precomp,
		viewmatrix, 
		projmatrix,
		cam_pos,
		W, H,
		tan_fovx, tan_fovy,
		focal_x, focal_y,
		radii,
		means2D,
		depths,
		transMats,
		rgb,
		normal_geovalue,
		grid,
		tiles_touched,
		prefiltered
		);
}
