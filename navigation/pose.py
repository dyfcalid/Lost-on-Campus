import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from diff_surfel_rasterization import TriangleRasterizationSettings, TriangleRasterizer
from scene.cameras import Camera
from utils.loss_utils import ssim
import lpips


# 3-DoF Pose Optimization
class PoseOptimizer:
    def __init__(self, gaussians, pipeline, background, device='cuda'):
        self.gaussians = gaussians
        self.pipeline = pipeline
        self.background = background
        self.device = device
        self.l1_loss = nn.L1Loss()
        self.lpips_loss = lpips.LPIPS(net='vgg').to(device)

    def _ssim_loss(self, img1, img2):
        return 1.0 - ssim(img1, img2)
    
    def _lpips_loss(self, img1, img2):
        img1_norm = img1 * 2.0 - 1.0
        img2_norm = img2 * 2.0 - 1.0
        return self.lpips_loss(img1_norm, img2_norm).mean()

    def _get_projection_matrix_raw(self, znear, zfar, fovX, fovY):
        tanHalfFovY = math.tan(fovY / 2)
        tanHalfFovX = math.tan(fovX / 2)
        top = tanHalfFovY * znear
        bottom = -top
        right = tanHalfFovX * znear
        left = -right
        P = torch.zeros(4, 4, device=self.device, dtype=torch.float32)
        z_sign = 1.0
        P[0, 0] = 2.0 * znear / (right - left)
        P[1, 1] = 2.0 * znear / (top - bottom)
        P[0, 2] = (right + left) / (right - left)
        P[1, 2] = (top + bottom) / (top - bottom)
        P[3, 2] = z_sign
        P[2, 2] = z_sign * zfar / (zfar - znear)
        P[2, 3] = -(zfar * znear) / (zfar - znear)
        return P

    def optimize_pose(
        self,
        initial_camera,
        goal_image_tensor,
        max_iterations=500,
        lr_translation=0.05,
        lr_rotation=0.01,
        lambda_l1=0.8,
        lambda_ssim=0.2,
        lambda_lpips=1.0,
        logging_fn=print,
        world_up_axis=torch.tensor([0., 0., 1.]),
    ):
        # Init
        R_wc_init = torch.from_numpy(initial_camera.R.transpose()).float().to(self.device)
        T_wc_init = torch.from_numpy(initial_camera.T).float().to(self.device)
        
        R_c2w_init = R_wc_init.T
        C_init = -torch.matmul(R_c2w_init, T_wc_init)
        
        # Optimize parameters: [0] = Left/Right (X), [1] = Forward/Backward (Z)
        translation_delta = nn.Parameter(torch.zeros(2, device=self.device))
        # Optimize parameters: [0] = Horizontal Rotation (Yaw)
        yaw_delta = nn.Parameter(torch.zeros(1, device=self.device))

        optimizer = torch.optim.Adam([
            {'params': [translation_delta], 'lr': lr_translation},
            {'params': [yaw_delta], 'lr': lr_rotation}
        ])
        
        goal_image = goal_image_tensor.to(self.device)
        if not isinstance(world_up_axis, torch.Tensor):
            world_up_axis = torch.tensor(world_up_axis, dtype=torch.float32)
        world_up = F.normalize(world_up_axis.to(self.device), dim=0)

        # Projection matrix
        # FoVx, FoVy = initial_camera.FoVx, initial_camera.FoVy
        FoVx, FoVy = 1.5708, 1.5708  # 90 degrees TODO
        H, W = int(initial_camera.image_height), int(initial_camera.image_width)
        
        # Create expanded FOV camera for better optimization
        expanded_fov_camera = Camera(
            colmap_id=initial_camera.colmap_id,
            R=initial_camera.R,
            T=initial_camera.T,
            FoVx=min(FoVx * 1.5, math.pi * 0.95),
            FoVy=min(FoVy * 1.5, math.pi * 0.95),
            image=initial_camera.original_image,
            gt_alpha_mask=None,
            gt_non_transient_mask=None,
            gt_sky_mask=None,
            image_name=initial_camera.image_name,
            resolution_scale=initial_camera.resolution_scale,
            uid=initial_camera.uid,
            trans=getattr(initial_camera, "trans", np.array([0.,0.,0.])),
            scale=float(getattr(initial_camera, "scale", 1.0)),
            data_device=str(initial_camera.data_device) if hasattr(initial_camera, 'data_device') else 'cuda'
        )

        # Gaussians
        with torch.no_grad():
            splat_list = self.gaussians.generate_neural_gaussians(
                # initial_camera, ape_code=-1000, scaling_modifier=1.0
                expanded_fov_camera, ape_code=-1000, scaling_modifier=1.0
            )
            if len(splat_list) == 8:
                xyz_world, verticesABC_world, normals_world, color, geovalue, _, _, _ = splat_list
            else:
                xyz_world, verticesABC_world, normals_world, color, geovalue, _ = splat_list
            
            xyz_world = xyz_world.detach()
            verticesABC_world = verticesABC_world.detach()
            normals_world = normals_world.detach()
            color = color.detach()
            if geovalue.dim() == 1: 
                geovalue = geovalue.unsqueeze(1)
            geovalue = geovalue.detach()
        
        # Use identity matrix as view matrix (transformations are handled externally)
        identity_view = torch.eye(4, device=self.device).transpose(0, 1)
        proj_matrix_raw = self._get_projection_matrix_raw(0.01, 100.0, FoVx, FoVy)
        full_proj_transform = proj_matrix_raw.transpose(0, 1)

        loss_history = []
        optimization_frames = []
        goal_pil = Image.fromarray((goal_image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))

        logging_fn(f"Optimization Start. Init Pos: {C_init.cpu().numpy()}")
        logging_fn(f"Total Gaussians: {xyz_world.shape[0]}")

        for iteration in range(max_iterations):
            optimizer.zero_grad()
            
            # --- Pose calculation start ---
            # 1. Rotation (Yaw around world_up)
            theta = yaw_delta[0]
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            
            # Rodrigues formula for rotation matrix around world_up
            k = world_up
            K_mat = torch.tensor([
                [0, -k[2], k[1]],
                [k[2], 0, -k[0]],
                [-k[1], k[0], 0]
            ], device=self.device)
            
            R_yaw = torch.eye(3, device=self.device) + \
                    sin_t * K_mat + \
                    (1 - cos_t) * torch.matmul(K_mat, K_mat)
            
            # Apply yaw rotation to initial camera rotation
            R_c2w = torch.matmul(R_yaw, R_c2w_init)
            
            # 2. Translation (Local X and Z axes)
            # R_c2w columns: 0=Right, 1=Down, 2=Forward
            vec_right = R_c2w[:, 0]
            vec_forward = R_c2w[:, 2]
            
            local_translation = translation_delta[0] * vec_right + translation_delta[1] * vec_forward
            C_world = C_init + local_translation
            
            # 3. Convert back to W2C for rendering
            R_w2c = R_c2w.T
            t_w2c = -torch.matmul(R_w2c, C_world)
            # --- Pose calculation end ---
            
            # point
            xyz_cam = torch.matmul(xyz_world, R_w2c.T) + t_w2c
            
            # vertices
            N = xyz_world.shape[0]
            v_flat = verticesABC_world.view(-1, 3)
            v_cam = torch.matmul(v_flat, R_w2c.T) + t_w2c
            verticesABC_cam = v_cam.view(N, 3, 3)
            
            # normals
            normals_cam = torch.matmul(normals_world, R_w2c.T)
            
            # Rasterizer settings
            raster_settings = TriangleRasterizationSettings(
                image_height=H, 
                image_width=W,
                tanfovx=math.tan(FoVx*0.5), 
                tanfovy=math.tan(FoVy*0.5),
                bg=self.background,
                viewmatrix=identity_view,       
                projmatrix=full_proj_transform,
                sh_degree=0,
                campos=torch.zeros(3, device=self.device),
                prefiltered=False, 
                debug=False
            )
            
            rasterizer = TriangleRasterizer(raster_settings=raster_settings)
            means2D_dummy = torch.zeros((N, 4), device=self.device, requires_grad=True)
            
            # Rendering
            try:
                rendered_image, _, _, _, _ = rasterizer(
                    means3D=xyz_cam,
                    means2D=means2D_dummy,
                    vertexA=verticesABC_cam[:, 0, :],
                    vertexB=verticesABC_cam[:, 1, :],
                    vertexC=verticesABC_cam[:, 2, :],
                    geovalues=geovalue,
                    sigmas=torch.zeros_like(geovalue),
                    normals=normals_cam,
                    shs=None,
                    colors_precomp=color,
                    transMat_precomp=None
                )
                rendered_image = torch.clamp(rendered_image, 0.0, 1.0)
            except Exception as e:
                logging_fn(f"Rasterizer error: {e}")
                break

            # Save rendered frames
            if iteration % 5 == 0 or iteration == max_iterations - 1:
                with torch.no_grad():
                    rendered_np = rendered_image.permute(1, 2, 0).cpu().numpy()
                    rendered_pil = Image.fromarray((rendered_np * 255).astype(np.uint8))
                    
                    if rendered_pil.size != goal_pil.size:
                        rendered_pil = rendered_pil.resize(goal_pil.size, Image.BILINEAR)
                    
                    comparison = Image.new('RGB', (goal_pil.width * 2, goal_pil.height))
                    comparison.paste(rendered_pil, (0, 0))
                    comparison.paste(goal_pil, (goal_pil.width, 0))
                    
                    draw = ImageDraw.Draw(comparison)
                    try:
                        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
                    except:
                        font = ImageFont.load_default()
                    
                    current_loss_text = f"Loss: {loss_history[-1]:.4f}" if loss_history else "Loss: N/A"
                    draw.text((10, 10), f"Iter {iteration}", fill=(255, 255, 0), font=font)
                    draw.text((10, 40), current_loss_text, fill=(255, 255, 0), font=font)
                    draw.text((goal_pil.width + 10, 10), "Goal", fill=(0, 255, 0), font=font)
                    
                    optimization_frames.append(comparison)

            # Loss calculation
            if rendered_image.shape != goal_image.shape:
                goal_resized = F.interpolate(
                    goal_image.unsqueeze(0), 
                    size=rendered_image.shape[1:], 
                    mode='bilinear'
                ).squeeze(0)
            else:
                goal_resized = goal_image
            
            loss_l1 = self.l1_loss(rendered_image, goal_resized)
            loss_ssim = self._ssim_loss(rendered_image.unsqueeze(0), goal_resized.unsqueeze(0))
            loss_lpips = self._lpips_loss(rendered_image.unsqueeze(0), goal_resized.unsqueeze(0))

            total_loss = lambda_l1 * loss_l1 + lambda_ssim * loss_ssim + lambda_lpips * loss_lpips
            
            # dummy loss
            dummy_loss = 0.0 * (translation_delta.sum() + yaw_delta.sum())
            total_loss = total_loss + dummy_loss
            
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_([translation_delta, yaw_delta], max_norm=1.0)
            
            optimizer.step()
            loss_history.append(total_loss.item())
            
            if iteration % 50 == 0 or iteration == max_iterations - 1:
                logging_fn(f"Iter {iteration}: Loss {total_loss.item():.6f} (L1: {loss_l1.item():.6f}, SSIM: {loss_ssim.item():.6f}, LPIPS: {loss_lpips.item():.6f})")

        # Export optimized camera
        with torch.no_grad():
            theta = yaw_delta[0]
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            k = world_up
            K_mat = torch.tensor([
                [0, -k[2], k[1]],
                [k[2], 0, -k[0]],
                [-k[1], k[0], 0]
            ], device=self.device)
            R_yaw = torch.eye(3, device=self.device) + \
                    sin_t * K_mat + \
                    (1 - cos_t) * torch.matmul(K_mat, K_mat)
            
            final_R_c2w = torch.matmul(R_yaw, R_c2w_init)
            
            vec_right = final_R_c2w[:, 0]
            vec_forward = final_R_c2w[:, 2]
            final_C = C_init + translation_delta[0] * vec_right + translation_delta[1] * vec_forward
            
            final_R_wc = final_R_c2w.T
            final_T_wc = -torch.matmul(final_R_wc, final_C)
            
            optimized_camera = Camera(
                colmap_id=initial_camera.colmap_id,
                R=final_R_wc.T.cpu().numpy(),
                T=final_T_wc.cpu().numpy(),
                FoVx=initial_camera.FoVx,
                FoVy=initial_camera.FoVy,
                image=initial_camera.original_image,
                gt_alpha_mask=None,
                gt_non_transient_mask=None,
                gt_sky_mask=None,
                image_name=initial_camera.image_name,
                resolution_scale=initial_camera.resolution_scale,
                uid=initial_camera.uid,
                trans=getattr(initial_camera, "trans", np.array([0.,0.,0.])),
                scale=float(getattr(initial_camera, "scale", 1.0)),
                data_device=str(initial_camera.data_device) if hasattr(initial_camera, 'data_device') else 'cuda'
            )
            optimized_camera.camera_center = final_C.clone()
    
            # C_verify = -final_R_wc.T @ final_T_wc
            # logging_fn(f"\nFinal camera center: {final_C.cpu().numpy()}")
            # logging_fn(f"Verification: {C_verify.cpu().numpy()}")
            # logging_fn(f"Error: {torch.norm(C_verify - final_C).item():.6f}")
        
        return optimized_camera, loss_history, optimization_frames





## 6-DoF Pose Optimization
# class PoseOptimizer:
#     def __init__(self, gaussians, pipeline, background, device='cuda'):
#         self.gaussians = gaussians
#         self.pipeline = pipeline
#         self.background = background
#         self.device = device
#         self.l1_loss = nn.L1Loss()

#     def _ssim_loss(self, img1, img2):
#         return 1.0 - ssim(img1, img2)

#     def _matrix_to_quaternion(self, R):
#         trace = R[0, 0] + R[1, 1] + R[2, 2]
#         if trace > 0:
#             s = 0.5 / torch.sqrt(trace + 1.0)
#             w = 0.25 / s
#             x = (R[2, 1] - R[1, 2]) * s
#             y = (R[0, 2] - R[2, 0]) * s
#             z = (R[1, 0] - R[0, 1]) * s
#         elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
#             s = 2.0 * torch.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
#             w = (R[2, 1] - R[1, 2]) / s
#             x = 0.25 * s
#             y = (R[0, 1] + R[1, 0]) / s
#             z = (R[0, 2] + R[2, 0]) / s
#         elif R[1, 1] > R[2, 2]:
#             s = 2.0 * torch.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
#             w = (R[0, 2] - R[2, 0]) / s
#             x = (R[0, 1] + R[1, 0]) / s
#             y = 0.25 * s
#             z = (R[1, 2] + R[2, 1]) / s
#         else:
#             s = 2.0 * torch.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
#             w = (R[1, 0] - R[0, 1]) / s
#             x = (R[0, 2] + R[2, 0]) / s
#             y = (R[1, 2] + R[2, 1]) / s
#             z = 0.25 * s
#         return torch.stack([w, x, y, z])

#     def _quaternion_to_matrix(self, q):
#         w, x, y, z = q[0], q[1], q[2], q[3]
#         R = torch.zeros(3, 3, device=q.device, dtype=q.dtype)
#         R[0, 0] = 1 - 2*y*y - 2*z*z
#         R[0, 1] = 2*x*y - 2*w*z
#         R[0, 2] = 2*x*z + 2*w*y
#         R[1, 0] = 2*x*y + 2*w*z
#         R[1, 1] = 1 - 2*x*x - 2*z*z
#         R[1, 2] = 2*y*z - 2*w*x
#         R[2, 0] = 2*x*z - 2*w*y
#         R[2, 1] = 2*y*z + 2*w*x
#         R[2, 2] = 1 - 2*x*x - 2*y*y
#         return R

#     def _get_projection_matrix_raw(self, znear, zfar, fovX, fovY):
#         tanHalfFovY = math.tan(fovY / 2)
#         tanHalfFovX = math.tan(fovX / 2)
#         top = tanHalfFovY * znear
#         bottom = -top
#         right = tanHalfFovX * znear
#         left = -right
#         P = torch.zeros(4, 4, device=self.device, dtype=torch.float32)
#         z_sign = 1.0
#         P[0, 0] = 2.0 * znear / (right - left)
#         P[1, 1] = 2.0 * znear / (top - bottom)
#         P[0, 2] = (right + left) / (right - left)
#         P[1, 2] = (top + bottom) / (top - bottom)
#         P[3, 2] = z_sign
#         P[2, 2] = z_sign * zfar / (zfar - znear)
#         P[2, 3] = -(zfar * znear) / (zfar - znear)
#         return P

#     def optimize_pose(
#         self,
#         initial_camera,
#         goal_image_tensor,
#         max_iterations=200,
#         lr_translation=0.05,
#         lr_rotation=0.0025,
#         lambda_l1=0.8,
#         lambda_ssim=0.2,
#         logging_fn=print
#     ):
#         # Init
#         R_wc_init = torch.from_numpy(initial_camera.R.transpose()).float().to(self.device)
#         T_wc_init = torch.from_numpy(initial_camera.T).float().to(self.device)
        
#         R_c2w_init = R_wc_init.T
#         C_init = -torch.matmul(R_c2w_init, T_wc_init)
        
#         # Optimize parameters
#         translation_param = nn.Parameter(C_init.clone())
#         quaternion_param = nn.Parameter(self._matrix_to_quaternion(R_c2w_init))

#         optimizer = torch.optim.Adam([
#             {'params': [translation_param], 'lr': lr_translation},
#             {'params': [quaternion_param], 'lr': lr_rotation}
#         ])
        
#         goal_image = goal_image_tensor.to(self.device)

#         # Projection matrix
#         FoVx, FoVy = initial_camera.FoVx, initial_camera.FoVy
#         H, W = int(initial_camera.image_height), int(initial_camera.image_width)
        
#         # Create expanded FOV camera for better optimization
#         expanded_fov_camera = Camera(
#             colmap_id=initial_camera.colmap_id,
#             R=initial_camera.R,
#             T=initial_camera.T,
#             FoVx=min(FoVx * 1.5, math.pi * 0.95),
#             FoVy=min(FoVy * 1.5, math.pi * 0.95),
#             image=initial_camera.original_image,
#             gt_alpha_mask=None,
#             gt_non_transient_mask=None,
#             gt_sky_mask=None,
#             image_name=initial_camera.image_name,
#             resolution_scale=initial_camera.resolution_scale,
#             uid=initial_camera.uid,
#             trans=getattr(initial_camera, "trans", np.array([0.,0.,0.])),
#             scale=float(getattr(initial_camera, "scale", 1.0)),
#             data_device=str(initial_camera.data_device) if hasattr(initial_camera, 'data_device') else 'cuda'
#         )

#         # Gaussians
#         with torch.no_grad():
#             splat_list = self.gaussians.generate_neural_gaussians(
#                 expanded_fov_camera, ape_code=-1000, scaling_modifier=1.0
#             )
#             if len(splat_list) == 8:
#                 xyz_world, verticesABC_world, normals_world, color, geovalue, _, _, _ = splat_list
#             else:
#                 xyz_world, verticesABC_world, normals_world, color, geovalue, _ = splat_list
            
#             xyz_world = xyz_world.detach()
#             verticesABC_world = verticesABC_world.detach()
#             normals_world = normals_world.detach()
#             color = color.detach()
#             if geovalue.dim() == 1: 
#                 geovalue = geovalue.unsqueeze(1)
#             geovalue = geovalue.detach()
        
#         # Use identity matrix as view matrix (transformations are handled externally)
#         identity_view = torch.eye(4, device=self.device).transpose(0, 1)
#         proj_matrix_raw = self._get_projection_matrix_raw(0.01, 100.0, FoVx, FoVy)
#         full_proj_transform = proj_matrix_raw.transpose(0, 1)

#         loss_history = []
#         optimization_frames = []
#         goal_pil = Image.fromarray((goal_image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))

#         logging_fn(f"Optimization Start. Init Pos: {C_init.cpu().numpy()}")
#         logging_fn(f"Total Gaussians: {xyz_world.shape[0]}")

#         for iteration in range(max_iterations):
#             optimizer.zero_grad()
            
#             # pose
#             quat_norm = F.normalize(quaternion_param, dim=0)
#             R_c2w = self._quaternion_to_matrix(quat_norm)
#             C_world = translation_param
            
#             R_w2c = R_c2w.T
#             t_w2c = -torch.matmul(R_w2c, C_world)
            
#             # point
#             xyz_cam = torch.matmul(xyz_world, R_w2c.T) + t_w2c
            
#             # vertices
#             N = xyz_world.shape[0]
#             v_flat = verticesABC_world.view(-1, 3)
#             v_cam = torch.matmul(v_flat, R_w2c.T) + t_w2c
#             verticesABC_cam = v_cam.view(N, 3, 3)
            
#             # normals
#             normals_cam = torch.matmul(normals_world, R_w2c.T)
            
#             # # diagnostics (first iteration only)
#             # if iteration == 0:
#             #     z_min = xyz_cam[:, 2].min().item()
#             #     z_max = xyz_cam[:, 2].max().item()
#             #     z_mean = xyz_cam[:, 2].mean().item()
#             #     logging_fn(f"[Diagnostic] Camera Space Z-range: min={z_min:.2f}, max={z_max:.2f}, mean={z_mean:.2f}")
                
#             #     z_positive_ratio = (xyz_cam[:, 2] > 0).float().mean().item()
#             #     logging_fn(f"Points with Z>0: {z_positive_ratio*100:.1f}%")
                
#             #     if z_positive_ratio < 0.3:
#             #         logging_fn("WARNING: Most points behind camera!")
            
#             # Rasterizer settings
#             raster_settings = TriangleRasterizationSettings(
#                 image_height=H, 
#                 image_width=W,
#                 tanfovx=math.tan(FoVx*0.5), 
#                 tanfovy=math.tan(FoVy*0.5),
#                 bg=self.background,
#                 viewmatrix=identity_view,       
#                 projmatrix=full_proj_transform,
#                 sh_degree=0,
#                 campos=torch.zeros(3, device=self.device),
#                 prefiltered=False, 
#                 debug=False
#             )
            
#             rasterizer = TriangleRasterizer(raster_settings=raster_settings)
#             means2D_dummy = torch.zeros((N, 4), device=self.device, requires_grad=True)
            
#             # Rendering
#             try:
#                 rendered_image, _, _, _, _ = rasterizer(
#                     means3D=xyz_cam,
#                     means2D=means2D_dummy,
#                     vertexA=verticesABC_cam[:, 0, :],
#                     vertexB=verticesABC_cam[:, 1, :],
#                     vertexC=verticesABC_cam[:, 2, :],
#                     geovalues=geovalue,
#                     sigmas=torch.zeros_like(geovalue),
#                     normals=normals_cam,
#                     shs=None,
#                     colors_precomp=color,
#                     transMat_precomp=None
#                 )
#                 rendered_image = torch.clamp(rendered_image, 0.0, 1.0)
#             except Exception as e:
#                 logging_fn(f"Rasterizer error: {e}")
#                 break

#             # Save rendered frames
#             if iteration % 5 == 0 or iteration == max_iterations - 1:
#                 with torch.no_grad():
#                     rendered_np = rendered_image.permute(1, 2, 0).cpu().numpy()
#                     rendered_pil = Image.fromarray((rendered_np * 255).astype(np.uint8))
                    
#                     if rendered_pil.size != goal_pil.size:
#                         rendered_pil = rendered_pil.resize(goal_pil.size, Image.BILINEAR)
                    
#                     comparison = Image.new('RGB', (goal_pil.width * 2, goal_pil.height))
#                     comparison.paste(rendered_pil, (0, 0))
#                     comparison.paste(goal_pil, (goal_pil.width, 0))
                    
#                     draw = ImageDraw.Draw(comparison)
#                     try:
#                         font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
#                     except:
#                         font = ImageFont.load_default()
                    
#                     current_loss_text = f"Loss: {loss_history[-1]:.4f}" if loss_history else "Loss: N/A"
#                     draw.text((10, 10), f"Iter {iteration}", fill=(255, 255, 0), font=font)
#                     draw.text((10, 40), current_loss_text, fill=(255, 255, 0), font=font)
#                     draw.text((goal_pil.width + 10, 10), "Goal", fill=(0, 255, 0), font=font)
                    
#                     optimization_frames.append(comparison)

#             # Loss calculation
#             if rendered_image.shape != goal_image.shape:
#                 goal_resized = F.interpolate(
#                     goal_image.unsqueeze(0), 
#                     size=rendered_image.shape[1:], 
#                     mode='bilinear'
#                 ).squeeze(0)
#             else:
#                 goal_resized = goal_image
            
#             loss_l1 = self.l1_loss(rendered_image, goal_resized)
#             loss_ssim = self._ssim_loss(rendered_image.unsqueeze(0), goal_resized.unsqueeze(0))
#             total_loss = lambda_l1 * loss_l1 + lambda_ssim * loss_ssim
            
#             # dummy loss
#             dummy_loss = 0.0 * (translation_param.sum() + quaternion_param.sum())
#             total_loss = total_loss + dummy_loss
            
#             # if iteration == 0:
#             #     if rendered_image.grad_fn is None:
#             #         logging_fn("WARNING: Gradient graph DETACHED!")
#             #     else:
#             #         logging_fn("Gradient graph connected")
            
#             total_loss.backward()
            
#             # Gradient clipping
#             torch.nn.utils.clip_grad_norm_([translation_param, quaternion_param], max_norm=1.0)
            
#             optimizer.step()
#             loss_history.append(total_loss.item())
            
#             if iteration % 10 == 0:
#                 logging_fn(f"Iter {iteration}: Loss {total_loss.item():.6f} (L1: {loss_l1.item():.6f}, SSIM: {loss_ssim.item():.6f})")

#         # Export optimized camera
#         with torch.no_grad():
#             final_quat = F.normalize(quaternion_param, dim=0)
#             final_R_c2w = self._quaternion_to_matrix(final_quat)
#             final_C = translation_param
            
#             final_R_wc = final_R_c2w.T
#             final_T_wc = -torch.matmul(final_R_wc, final_C)
            
#             optimized_camera = Camera(
#                 colmap_id=initial_camera.colmap_id,
#                 R=final_R_wc.T.cpu().numpy(),
#                 T=final_T_wc.cpu().numpy(),
#                 FoVx=initial_camera.FoVx,
#                 FoVy=initial_camera.FoVy,
#                 image=initial_camera.original_image,
#                 gt_alpha_mask=None,
#                 gt_non_transient_mask=None,
#                 gt_sky_mask=None,
#                 image_name=initial_camera.image_name,
#                 resolution_scale=initial_camera.resolution_scale,
#                 uid=initial_camera.uid,
#                 trans=getattr(initial_camera, "trans", np.array([0.,0.,0.])),
#                 scale=float(getattr(initial_camera, "scale", 1.0)),
#                 data_device=str(initial_camera.data_device) if hasattr(initial_camera, 'data_device') else 'cuda'
#             )
            
#             optimized_camera.camera_center = final_C.clone()
            
#             C_verify = -final_R_wc.T @ final_T_wc
#             logging_fn(f"\nFinal camera center: {final_C.cpu().numpy()}")
#             logging_fn(f"Verification: {C_verify.cpu().numpy()}")
#             logging_fn(f"Error: {torch.norm(C_verify - final_C).item():.6f}")
        
#         return optimized_camera, loss_history, optimization_frames





## 6-DoF Pose Optimization with soft constraints
# class PoseOptimizer:
#     def __init__(self, gaussians, pipeline, background, device='cuda'):
#         self.gaussians = gaussians
#         self.pipeline = pipeline
#         self.background = background
#         self.device = device
#         self.l1_loss = nn.L1Loss()

#     def _ssim_loss(self, img1, img2):
#         return 1.0 - ssim(img1, img2)

#     def _matrix_to_quaternion(self, R):
#         trace = R[0, 0] + R[1, 1] + R[2, 2]
#         if trace > 0:
#             s = 0.5 / torch.sqrt(trace + 1.0)
#             w = 0.25 / s
#             x = (R[2, 1] - R[1, 2]) * s
#             y = (R[0, 2] - R[2, 0]) * s
#             z = (R[1, 0] - R[0, 1]) * s
#         elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
#             s = 2.0 * torch.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
#             w = (R[2, 1] - R[1, 2]) / s
#             x = 0.25 * s
#             y = (R[0, 1] + R[1, 0]) / s
#             z = (R[0, 2] + R[2, 0]) / s
#         elif R[1, 1] > R[2, 2]:
#             s = 2.0 * torch.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
#             w = (R[0, 2] - R[2, 0]) / s
#             x = (R[0, 1] + R[1, 0]) / s
#             y = 0.25 * s
#             z = (R[1, 2] + R[2, 1]) / s
#         else:
#             s = 2.0 * torch.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
#             w = (R[1, 0] - R[0, 1]) / s
#             x = (R[0, 2] + R[2, 0]) / s
#             y = (R[1, 2] + R[2, 1]) / s
#             z = 0.25 * s
#         return torch.stack([w, x, y, z])

#     def _quaternion_to_matrix(self, q):
#         w, x, y, z = q[0], q[1], q[2], q[3]
#         R = torch.zeros(3, 3, device=q.device, dtype=q.dtype)
#         R[0, 0] = 1 - 2*y*y - 2*z*z
#         R[0, 1] = 2*x*y - 2*w*z
#         R[0, 2] = 2*x*z + 2*w*y
#         R[1, 0] = 2*x*y + 2*w*z
#         R[1, 1] = 1 - 2*x*x - 2*z*z
#         R[1, 2] = 2*y*z - 2*w*x
#         R[2, 0] = 2*x*z - 2*w*y
#         R[2, 1] = 2*y*z + 2*w*x
#         R[2, 2] = 1 - 2*x*x - 2*y*y
#         return R
        
#     def _batch_rodrigues(self, rot_vecs):
#         # rot_vecs: (3,)
#         theta = torch.norm(rot_vecs)
#         if theta < 1e-6:
#             return torch.eye(3, device=rot_vecs.device)
        
#         k = rot_vecs / theta
#         K = torch.tensor([
#             [0, -k[2], k[1]],
#             [k[2], 0, -k[0]],
#             [-k[1], k[0], 0]
#         ], device=rot_vecs.device)
        
#         R = torch.eye(3, device=rot_vecs.device) + torch.sin(theta) * K + (1 - torch.cos(theta)) * torch.matmul(K, K)
#         return R

#     def _get_projection_matrix_raw(self, znear, zfar, fovX, fovY):
#         tanHalfFovY = math.tan(fovY / 2)
#         tanHalfFovX = math.tan(fovX / 2)
#         top = tanHalfFovY * znear
#         bottom = -top
#         right = tanHalfFovX * znear
#         left = -right
#         P = torch.zeros(4, 4, device=self.device, dtype=torch.float32)
#         z_sign = 1.0
#         P[0, 0] = 2.0 * znear / (right - left)
#         P[1, 1] = 2.0 * znear / (top - bottom)
#         P[0, 2] = (right + left) / (right - left)
#         P[1, 2] = (top + bottom) / (top - bottom)
#         P[3, 2] = z_sign
#         P[2, 2] = z_sign * zfar / (zfar - znear)
#         P[2, 3] = -(zfar * znear) / (zfar - znear)
#         return P

#     def optimize_pose(
#         self,
#         initial_camera,
#         goal_image_tensor,
#         max_iterations=200,
#         lr_translation=0.05,
#         lr_rotation=0.01,
#         lambda_l1=0.8,
#         lambda_ssim=0.2,
#         lambda_constraint=100.0,
#         logging_fn=print,
#         world_up_axis=torch.tensor([0., 0., 1.])
#     ):
#         # Init
#         R_wc_init = torch.from_numpy(initial_camera.R.transpose()).float().to(self.device)
#         T_wc_init = torch.from_numpy(initial_camera.T).float().to(self.device)
        
#         R_c2w_init = R_wc_init.T
#         C_init = -torch.matmul(R_c2w_init, T_wc_init)
        
#         # 1. Translation Parameters (3D)
#         # [0]=Right(Main), [1]=Down/Up(Aux), [2]=Forward(Main)
#         translation_delta = nn.Parameter(torch.zeros(3, device=self.device))
        
#         # 2. Rotation Parameters
#         # Main: Yaw around World Up
#         yaw_delta = nn.Parameter(torch.zeros(1, device=self.device))
#         # Aux: Local small rotation (Pitch, Roll, small Yaw adjustment)
#         local_rot_delta = nn.Parameter(torch.zeros(3, device=self.device))

#         optimizer = torch.optim.Adam([
#             {'params': [translation_delta], 'lr': lr_translation},
#             {'params': [yaw_delta], 'lr': lr_rotation},
#             {'params': [local_rot_delta], 'lr': lr_rotation}
#         ])
        
#         goal_image = goal_image_tensor.to(self.device)
#         world_up = F.normalize(world_up_axis.to(self.device), dim=0)

#         # Projection matrix
#         FoVx, FoVy = initial_camera.FoVx, initial_camera.FoVy
#         H, W = int(initial_camera.image_height), int(initial_camera.image_width)
        
#         # Create expanded FOV camera
#         expanded_fov_camera = Camera(
#             colmap_id=initial_camera.colmap_id,
#             R=initial_camera.R,
#             T=initial_camera.T,
#             FoVx=min(FoVx * 1.5, math.pi * 0.95),
#             FoVy=min(FoVy * 1.5, math.pi * 0.95),
#             image=initial_camera.original_image,
#             gt_alpha_mask=None,
#             gt_non_transient_mask=None,
#             gt_sky_mask=None,
#             image_name=initial_camera.image_name,
#             resolution_scale=initial_camera.resolution_scale,
#             uid=initial_camera.uid,
#             trans=getattr(initial_camera, "trans", np.array([0.,0.,0.])),
#             scale=float(getattr(initial_camera, "scale", 1.0)),
#             data_device=str(initial_camera.data_device) if hasattr(initial_camera, 'data_device') else 'cuda'
#         )

#         # Gaussians
#         with torch.no_grad():
#             splat_list = self.gaussians.generate_neural_gaussians(
#                 expanded_fov_camera, ape_code=-1000, scaling_modifier=1.0
#             )
#             if len(splat_list) == 8:
#                 xyz_world, verticesABC_world, normals_world, color, geovalue, _, _, _ = splat_list
#             else:
#                 xyz_world, verticesABC_world, normals_world, color, geovalue, _ = splat_list
            
#             xyz_world = xyz_world.detach()
#             verticesABC_world = verticesABC_world.detach()
#             normals_world = normals_world.detach()
#             color = color.detach()
#             if geovalue.dim() == 1: 
#                 geovalue = geovalue.unsqueeze(1)
#             geovalue = geovalue.detach()
        
#         identity_view = torch.eye(4, device=self.device).transpose(0, 1)
#         proj_matrix_raw = self._get_projection_matrix_raw(0.01, 100.0, FoVx, FoVy)
#         full_proj_transform = proj_matrix_raw.transpose(0, 1)

#         loss_history = []
#         optimization_frames = []
#         goal_pil = Image.fromarray((goal_image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))

#         logging_fn(f"Optimization Start with Soft Constraints. Init Pos: {C_init.cpu().numpy()}")

#         for iteration in range(max_iterations):
#             optimizer.zero_grad()
            
#             # --- Pose Calculation Logic ---
#             # A. Rotation: 
#             # 1. Main Global Yaw
#             R_world_yaw = self._batch_rodrigues(world_up * yaw_delta[0])
            
#             # 2. Aux Local Rotation (Perturbation)
#             R_local_perturb = self._batch_rodrigues(local_rot_delta)
            
#             # 3. Combine: R_new = R_world_yaw * R_init * R_local_perturb
#             # Logic: Apply global navigation turn first, then original pose, then local camera shake/tilt
#             R_c2w = torch.matmul(torch.matmul(R_world_yaw, R_c2w_init), R_local_perturb)
            
#             # B. Translation:
#             # Apply translation along the NEW local axes
#             # [0]=Right, [1]=Down/Up, [2]=Forward
#             vec_right = R_c2w[:, 0]
#             vec_down  = R_c2w[:, 1]
#             vec_fwd   = R_c2w[:, 2]
            
#             local_translation = (translation_delta[0] * vec_right + 
#                                  translation_delta[1] * vec_down + 
#                                  translation_delta[2] * vec_fwd)
            
#             C_world = C_init + local_translation
            
#             # Convert to W2C
#             R_w2c = R_c2w.T
#             t_w2c = -torch.matmul(R_w2c, C_world)
            
#             # --- Rendering Prep ---
#             xyz_cam = torch.matmul(xyz_world, R_w2c.T) + t_w2c
            
#             N = xyz_world.shape[0]
#             v_flat = verticesABC_world.view(-1, 3)
#             v_cam = torch.matmul(v_flat, R_w2c.T) + t_w2c
#             verticesABC_cam = v_cam.view(N, 3, 3)
#             normals_cam = torch.matmul(normals_world, R_w2c.T)
            
#             raster_settings = TriangleRasterizationSettings(
#                 image_height=H, 
#                 image_width=W,
#                 tanfovx=math.tan(FoVx*0.5), 
#                 tanfovy=math.tan(FoVy*0.5),
#                 bg=self.background,
#                 viewmatrix=identity_view,       
#                 projmatrix=full_proj_transform,
#                 sh_degree=0,
#                 campos=torch.zeros(3, device=self.device),
#                 prefiltered=False, 
#                 debug=False
#             )
            
#             rasterizer = TriangleRasterizer(raster_settings=raster_settings)
#             means2D_dummy = torch.zeros((N, 4), device=self.device, requires_grad=True)
            
#             # Rendering
#             try:
#                 rendered_image, _, _, _, _ = rasterizer(
#                     means3D=xyz_cam,
#                     means2D=means2D_dummy,
#                     vertexA=verticesABC_cam[:, 0, :],
#                     vertexB=verticesABC_cam[:, 1, :],
#                     vertexC=verticesABC_cam[:, 2, :],
#                     geovalues=geovalue,
#                     sigmas=torch.zeros_like(geovalue),
#                     normals=normals_cam,
#                     shs=None,
#                     colors_precomp=color,
#                     transMat_precomp=None
#                 )
#                 rendered_image = torch.clamp(rendered_image, 0.0, 1.0)
#             except Exception as e:
#                 logging_fn(f"Rasterizer error: {e}")
#                 break

#             # Save frames
#             if iteration % 5 == 0 or iteration == max_iterations - 1:
#                 with torch.no_grad():
#                     rendered_np = rendered_image.permute(1, 2, 0).cpu().numpy()
#                     rendered_pil = Image.fromarray((rendered_np * 255).astype(np.uint8))
#                     if rendered_pil.size != goal_pil.size:
#                         rendered_pil = rendered_pil.resize(goal_pil.size, Image.BILINEAR)
#                     comparison = Image.new('RGB', (goal_pil.width * 2, goal_pil.height))
#                     comparison.paste(rendered_pil, (0, 0))
#                     comparison.paste(goal_pil, (goal_pil.width, 0))
#                     draw = ImageDraw.Draw(comparison)
#                     try:
#                         font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
#                     except:
#                         font = ImageFont.load_default()
#                     draw.text((10, 10), f"Iter {iteration}", fill=(255, 255, 0), font=font)
#                     draw.text((10, 40), f"Loss: {loss_history[-1] if loss_history else 0:.4f}", fill=(255, 255, 0), font=font)
#                     optimization_frames.append(comparison)

#             # Loss Calculation
#             if rendered_image.shape != goal_image.shape:
#                 goal_resized = F.interpolate(goal_image.unsqueeze(0), size=rendered_image.shape[1:], mode='bilinear').squeeze(0)
#             else:
#                 goal_resized = goal_image
            
#             # 1. Image Loss
#             loss_l1 = self.l1_loss(rendered_image, goal_resized)
#             loss_ssim = self._ssim_loss(rendered_image.unsqueeze(0), goal_resized.unsqueeze(0))
#             img_loss = lambda_l1 * loss_l1 + lambda_ssim * loss_ssim
            
#             # 2. Constraint Loss (Regularization)
#             # Penalize: 
#             #  - Translation Y (Vertical movement): translation_delta[1]
#             #  - Local Rotation (Pitch/Roll/Tilt): local_rot_delta magnitude
#             reg_loss_trans_y = translation_delta[1] ** 2
#             reg_loss_rot_aux = torch.sum(local_rot_delta ** 2)
            
#             constraint_loss = lambda_constraint * (reg_loss_trans_y + reg_loss_rot_aux)
            
#             total_loss = img_loss + constraint_loss
            
#             total_loss.backward()
#             torch.nn.utils.clip_grad_norm_([translation_delta, yaw_delta, local_rot_delta], max_norm=1.0)
#             optimizer.step()
#             loss_history.append(img_loss.item()) # Log only image loss for readability
            
#             if iteration % 10 == 0:
#                 logging_fn(f"Iter {iteration}: ImgLoss {img_loss.item():.5f} | RegLoss {constraint_loss.item():.5f}")

#         # Export
#         with torch.no_grad():
#             R_world_yaw = self._batch_rodrigues(world_up * yaw_delta[0])
#             R_local_perturb = self._batch_rodrigues(local_rot_delta)
#             final_R_c2w = torch.matmul(torch.matmul(R_world_yaw, R_c2w_init), R_local_perturb)
            
#             vec_right = final_R_c2w[:, 0]
#             vec_down  = final_R_c2w[:, 1]
#             vec_fwd   = final_R_c2w[:, 2]
            
#             final_C = C_init + (translation_delta[0] * vec_right + 
#                                 translation_delta[1] * vec_down + 
#                                 translation_delta[2] * vec_fwd)
            
#             final_R_wc = final_R_c2w.T
#             final_T_wc = -torch.matmul(final_R_wc, final_C)
            
#             optimized_camera = Camera(
#                 colmap_id=initial_camera.colmap_id,
#                 R=final_R_wc.T.cpu().numpy(),
#                 T=final_T_wc.cpu().numpy(),
#                 FoVx=initial_camera.FoVx,
#                 FoVy=initial_camera.FoVy,
#                 image=initial_camera.original_image,
#                 gt_alpha_mask=None,
#                 gt_non_transient_mask=None,
#                 gt_sky_mask=None,
#                 image_name=initial_camera.image_name,
#                 resolution_scale=initial_camera.resolution_scale,
#                 uid=initial_camera.uid,
#                 trans=getattr(initial_camera, "trans", np.array([0.,0.,0.])),
#                 scale=float(getattr(initial_camera, "scale", 1.0)),
#                 data_device=str(initial_camera.data_device) if hasattr(initial_camera, 'data_device') else 'cuda'
#             )
#             optimized_camera.camera_center = final_C.clone()
            
#             C_verify = -final_R_wc.T @ final_T_wc
#             logging_fn(f"\nFinal C: {final_C.cpu().numpy()}")
#             logging_fn(f"Delta: {translation_delta.data.cpu().numpy()}")
        
#         return optimized_camera, loss_history, optimization_frames