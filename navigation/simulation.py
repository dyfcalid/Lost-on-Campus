import numpy as np
import torch
from PIL import Image
from scene.cameras import Camera
from scipy.spatial.transform import Rotation
from gaussian_renderer import render
from navigation.utils import RT_from_center, local_axes_from_Rwc, determine_collision


class ActionSimulator:
    """
    Simulates action sequences in the 3DGS environment and renders
    the resulting observations for VLM verification.
    """
    
    def __init__(self, gaussians, pipeline, background, depth_scale, logging_fn=print):
        self.gaussians = gaussians
        self.pipeline = pipeline
        self.background = background
        self.depth_scale = depth_scale
        self.logging_fn = logging_fn
    
    @torch.no_grad()
    def simulate_action_sequence(self, current_view, action_sequence, 
                                  step_meters=1.0, turn_angle_degrees=15):
        """
        Simulates executing a sequence of actions and returns the rendered observations
        at each step.
        
        Args:
            current_view: Current Camera object
            action_sequence: List of action strings (e.g., ['W', 'Q', 'W'])
            step_meters: Distance to move per forward/backward action
            turn_angle_degrees: Angle to turn per Q/E action
            
        Returns:
            List of dicts, each containing:
            - 'action': The action taken
            - 'camera': The resulting Camera object
            - 'rendered_front': Front view PIL Image
            - 'similarity': Similarity score (if available)
            - 'collision_risk': Boolean indicating collision
        """
        simulated_steps = []
        
        # Start from current state
        C = current_view.camera_center.detach().cpu().numpy()
        Rwc = current_view.R.transpose()
        
        for action in action_sequence:
            # Compute new position/orientation
            C_new, Rwc_new = self._apply_action(C, Rwc, action, 
                                                 step_meters, turn_angle_degrees)
            
            # Create simulated camera
            R_np, T_np = RT_from_center(Rwc_new, C_new)
            sim_view = Camera(
                colmap_id=-1,
                R=R_np.transpose(), T=T_np,
                FoVx=current_view.FoVx, FoVy=current_view.FoVy,
                image=torch.zeros_like(current_view.original_image),
                gt_alpha_mask=None,
                gt_non_transient_mask=None,
                gt_sky_mask=None,
                image_name=f"sim_{action}",
                resolution_scale=1.0,
                uid=999,
                trans=getattr(current_view, "trans", np.array([0.,0.,0.])),
                scale=float(getattr(current_view, "scale", 1.0)),
            )
            sim_view.camera_center = torch.tensor(C_new, dtype=torch.float32).cuda()
            
            # Render front view
            rendered_front, depth_front = self._render_single_view(sim_view)
            
            # # Check collision
            # collision_risk = determine_collision(
            #     depth_front, "", "", threshold=2.0, save_img=False
            # )
            
            simulated_steps.append({
                'action': action,
                'camera': sim_view,
                'rendered_front': rendered_front,
                'depth_front': depth_front,
                # 'collision_risk': collision_risk,
                'position': C_new.copy(),
                'rotation': Rwc_new.copy()
            })
            
            # Update for next iteration
            C = C_new
            Rwc = Rwc_new
        
        return simulated_steps
    
    def _apply_action(self, C, Rwc, action, step_meters, turn_angle_degrees):
        """Apply a single action to current state."""
        right, up, fwd = local_axes_from_Rwc(Rwc)
        C_new = C.copy()
        Rwc_new = Rwc.copy()
        
        if action == 'W':
            C_new = C + step_meters * fwd
        elif action == 'S':
            C_new = C - step_meters * fwd
        elif action == 'A':
            angle = -45
            quat = Rotation.from_matrix(Rwc.T)
            delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
            Rwc_new = (delta * quat).as_matrix().T
        elif action == 'D':
            angle = 45
            quat = Rotation.from_matrix(Rwc.T)
            delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
            Rwc_new = (delta * quat).as_matrix().T
        elif action == 'Q':
            angle = -turn_angle_degrees
            quat = Rotation.from_matrix(Rwc.T)
            delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
            Rwc_new = (delta * quat).as_matrix().T
        elif action == 'E':
            angle = turn_angle_degrees
            quat = Rotation.from_matrix(Rwc.T)
            delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
            Rwc_new = (delta * quat).as_matrix().T
        elif action == 'Z':
            C_new = C + 0.5 * step_meters * up
        elif action == 'C':
            C_new = C - 0.5 * step_meters * up
        
        return C_new, Rwc_new
    
    def _render_single_view(self, view):
        """Render a single view and return PIL Image and depth."""
        xyzs, vertices, normals, colors, geovalues, visible_mask = \
            self.gaussians.generate_neural_gaussians(view, ape_code=-1000, scaling_modifier=1.)
        render_pkg = render(view, (xyzs, vertices, normals, colors, geovalues, visible_mask), 
                           self.pipeline, self.background)
        sky = self.gaussians.generate_sky(view, ape_code=-1000)
        alpha_mask = (render_pkg["rend_alpha"] > 0.1).float()
        depth = render_pkg["surf_depth"] * alpha_mask * self.depth_scale
        image = render_pkg["render"]
        
        rendering = torch.clamp(image, 0.0, 1.0)
        rendered_np = rendering.permute(1,2,0).detach().cpu().numpy()
        rendered_img = Image.fromarray((rendered_np * 255).astype(np.uint8))
        
        depth[depth==0] = 100.
        depth_np = depth.squeeze().detach().cpu().numpy()
        
        return rendered_img, depth_np
