import os
from os import makedirs
import io
import re
import ast
import math
import json
import time
import base64
import random
import string
import subprocess
from tqdm import tqdm
import numpy as np
import cv2
import imageio
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from argparse import ArgumentParser
from functools import partial
from scipy.spatial.transform import Rotation
import py360convert as py360

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render, prefilter_voxel
from scene import Scene
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel
from utils.general_utils import safe_state
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
from utils.loss_utils import ssim

from navigation.similarity import DINO_Similarity
from navigation.simulation import ActionSimulator
from navigation.vlm import VLMAgent
from navigation.pose import PoseOptimizer
from navigation.utils import save_depth, vis_depth, make_cubemap_from_base_orientation, RT_from_center, local_axes_from_Rwc, determine_collision, save_everything

import gc 
import csv

try:
    from IPython import get_ipython
    if get_ipython() is not None:
        from IPython.display import display, Markdown
        IN_NOTEBOOK = True
    else:
        IN_NOTEBOOK = False
        Markdown = None
except ImportError:
    IN_NOTEBOOK = False
    Markdown = None 

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

_cmd = 'nvidia-smi -q -d Memory |grep -A4 GPU|grep Used'
_result = subprocess.run(_cmd, shell=True, stdout=subprocess.PIPE).stdout.decode().split('\n')
os.environ['CUDA_VISIBLE_DEVICES']=str(np.argmin([int(x.split()[2]) for x in _result[:-1]]))
os.system('echo $CUDA_VISIBLE_DEVICES')



def render_set(model_path, name, iteration, views, gaussians, pipeline, background, show_level, ape_code, depth_scale, init_viewpoint: int = 500):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    makedirs(render_path, exist_ok=True)

    logging = partial(log, os.path.join(render_path, "render_log.txt"))
    
    t_list = []
    per_view_dict = {}
    # per_view_level_dict = {}
    # for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
    view = views[init_viewpoint]
    # view = views[0]
    idx = 0
    step_meters = 1
    turn_angle_degrees = 15 # 22.5
    angle_total = 0.0
    action_history = []
    traj_history = []
    traj_length = 0.0

    # # LOAD INITIAL POSITION FROM JSON
    # uid = "skjCSm"
    # init_path = os.path.join(model_path, "keypoint", uid , "pose.json")
    # with open(init_path, 'r') as fp:
    #     init_pose = json.load(fp)
    # view.R = np.array(init_pose["rotation"], dtype=np.float32)
    # view.T = np.array(init_pose["translation"], dtype=np.float32)
    # C = np.array(init_pose["location"], dtype=np.float32)
    # # C = camera_center_from_RT(view.R.transpose(), view.T)
    # view.camera_center = torch.tensor(C, dtype=torch.float32).cuda()

    logging("Init rotation:\n", view.R)
    logging("Init translation:\n", view.T)
    logging("Init location: ", view.camera_center.detach().cpu().numpy(), "\n")
    init_view = view

    while True:
        faces = make_cubemap_from_base_orientation(view, face_size=256, use_base_as="F")
        
        rendered_faces = {}
        rendered_depths = {}
        for key, value in faces.items():
            
            torch.cuda.synchronize(); t0 = time.time()

            # gaussians.set_anchor_mask(value.camera_center, iteration, value.resolution_scale)
            # voxel_visible_mask = prefilter_voxel(value, gaussians, pipeline, background)
            # render_pkg = render(value, gaussians, pipeline, background, visible_mask=voxel_visible_mask, ape_code=ape_code)

            xyzs, vertices, normals, colors, geovalues, visible_mask = gaussians.generate_neural_gaussians(value, ape_code=ape_code, scaling_modifier=1.)
            render_pkg = render(value, (xyzs, vertices, normals, colors, geovalues, visible_mask), pipeline, background)
            sky = gaussians.generate_sky(value, ape_code=ape_code)
            alpha_mask = (render_pkg["rend_alpha"] > 0.1).float()
            depth = render_pkg["surf_depth"] * alpha_mask * depth_scale
            image = render_pkg["render"]

            # alpha_mask = (render_pkg["rend_alpha"] > 0.5).float()
            # if key in ['D']:
            #     image = render_pkg["render"]
            # elif key in ['U']:
            #     image = render_pkg["render"] * alpha_mask + sky * (1. - alpha_mask)
            # else:
            #     alpha_mask[:, alpha_mask.shape[1]//2:, :] = 1.0
            #     image = render_pkg["render"] * alpha_mask + sky * (1. - alpha_mask)
            
            torch.cuda.synchronize(); t1 = time.time()
            t_list.append(t1-t0)

            # rendering = torch.clamp(render_pkg["render"], 0.0, 1.0)
            rendering = torch.clamp(image, 0.0, 1.0)
            visible_count = render_pkg["visibility_filter"].sum()  
            per_view_dict['{0:04d}'.format(idx)+".png"] = visible_count.item()

            depth[depth==0] = 100.
            if 'F' in key:
                latest_img_save_path = os.path.join(render_path, '{0:04d}'.format(idx) + key + '.png')
                logging(f"Current observation saved to {latest_img_save_path}")
            torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:04d}'.format(idx) + key + ".png"))
            # save_img_f32(depth.squeeze().cpu().numpy(), os.path.join(depth_path, '{0:04d}'.format(idx) + key + ".tiff"))
            # save_depth(depth, render_path, '{0:04d}'.format(idx) + key)
            depth = depth.squeeze().cpu().numpy()
            depth_map = vis_depth(depth)
            imageio.imsave(os.path.join(render_path, '{0:04d}'.format(idx)+ key +"_depth.png"), depth_map)
            rendered_faces[key] = rendering.permute(1,2,0).detach().cpu().numpy()
            rendered_depths[key] = depth
        
        pano = py360.c2e(rendered_faces, 512, 1024, cube_format='dict', mode='cubic')
        pano = (np.clip(pano, 0, 1) * 255).astype(np.uint8)
        imageio.imsave(os.path.join(render_path, '{0:04d}'.format(idx) + "pano.png"), pano)

        pano_depth = py360.c2e(rendered_depths, 512, 1024, cube_format='dict', mode='cubic')
        depth_map = vis_depth(pano_depth)
        imageio.imsave(os.path.join(render_path, '{0:04d}'.format(idx) + "pano_depth.png"), depth_map)

        C = faces["F"].camera_center
        C = C.detach().cpu().numpy()
        Rwc = faces["F"].R.transpose()

        right, up, fwd = local_axes_from_Rwc(faces["F"].R.transpose())
        print(f"right:{right} up:{up} fwd:{fwd}")

        C_new = C.copy()
        Rwc_new = Rwc.copy()

        # cmd = input("Enter action [f/b/r/l/tr/tl/q]: ").strip().lower()
        cmd = input("Enter action [W/A/S/D/Q/E/Z/C/X]: ").strip().upper()
        if cmd == 'X':
            logging("[Stop]")
            break

        collide = determine_collision(rendered_depths["F"], render_path, '{0:04d}'.format(idx) + 'F', threshold=2.0)
        if collide:
            logging("[Warning] Collision detected!\n")

        if cmd == 'W':          # forward
            # collide = determine_collision(rendered_depths["F"], render_path, '{0:04d}'.format(idx) + 'F', threshold=2.0)
            C_new = C + step_meters * fwd
        elif cmd == 'S':        # backward
            C_new = C - step_meters * fwd
        elif cmd == 'D':        # right
            C_new = C + step_meters * right
        elif cmd == 'A':        # left
            C_new = C - step_meters * right
        elif cmd in ('Q', 'E'): # turn left / right
            angle = turn_angle_degrees if cmd == 'E' else -turn_angle_degrees
            angle_total += angle
            # R_axis = rotation_matrix_from_axis_angle(up, np.deg2rad(angle))
            # Rcw = Rwc.T
            # Rcw_new = R_axis @ Rcw
            # Rwc_new = Rcw_new.T
            quat = Rotation.from_matrix(Rwc.T)
            delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
            Rwc_new = (delta * quat).as_matrix().T
        elif cmd == 'Z':        # down
            C_new = C + 0.5 * step_meters * up
        elif cmd == 'C':        # up
            C_new = C - 0.5 * step_meters * up
        elif cmd == 'R':        # record
            uid = ''.join(random.choices(string.ascii_letters, k=6))
            save_path = os.path.join(model_path, "keypoint", uid)
            os.makedirs(save_path, exist_ok=True)
            R_np, T_np = RT_from_center(Rwc_new, C_new)
            pose = {
                "rotation": R_np.transpose().tolist(),
                "translation": T_np.tolist(),
                "location": C_new.tolist()
            }
            with open(os.path.join(save_path, "pose.json"), 'w') as fp:
                json.dump(pose, fp, indent=True)
            imageio.imsave(os.path.join(save_path, "pano.png"), pano)
            imageio.imsave(os.path.join(save_path, "front.png"), (rendered_faces['F'] * 255).astype(np.uint8))
            logging("Record Keypoint [", uid, "] Successfully!\n")
            continue
        else:
            print("Unrecognized command. Use W/A/S/D/Q/E/Z/C/X.")
            continue
        
        R_np, T_np = RT_from_center(Rwc_new, C_new)
        
        view = Camera(
            colmap_id=-1,
            R=R_np.transpose(), T=T_np,
            FoVx=faces["F"].FoVx, FoVy=faces["F"].FoVy,
            image=torch.zeros_like(faces["F"].original_image),
            gt_alpha_mask=None,
            gt_non_transient_mask=None,
            gt_sky_mask=None,
            image_name=f"cube_{name}",
            resolution_scale=1.0,
            uid=999,
            trans=getattr(faces["F"], "trans", np.array([0.,0.,0.])),
            scale=float(getattr(faces["F"], "scale", 1.0)),
            # data_device=str(torch.device("cuda"))
        )
        view.camera_center = torch.tensor(C_new, dtype=torch.float32).cuda() # to avoid drift

        logging("[Step]: ", idx+1, "\t[Command]: ", cmd)
        logging("rotation:\n", view.R)
        logging("translation:\n", view.T)
        logging("location: ", C_new)
        logging("angle from start (deg): {:.2f}".format(angle_total))
        logging("distance from start (m): {:.4f}".format(np.linalg.norm(C_new - init_view.camera_center.detach().cpu().numpy())), "\n")

        action_history.append(cmd)
        traj_history.append(C_new.tolist())
        if cmd in ('W','A','S','D'):
            traj_length += step_meters
        elif cmd in ('Z','C'):
            traj_length += 0.5 * step_meters

        idx += 1
    
    t = np.array(t_list[5:])
    fps = 1.0 / t.mean()
    logging(f'Test FPS: {fps:.5f}')

    logging("Trajectory history: ", traj_history)
    logging("Action history: ", action_history)
    logging("Trajectory length (m): ", traj_length)

    with open(os.path.join(model_path, name, "ours_{}".format(iteration), "per_view_count.json"), 'w') as fp:
        json.dump(per_view_dict, fp, indent=True)   


def render_set_vlm(model_path, name, iteration, views, gaussians, pipeline, background, show_level, ape_code, depth_scale, 
                   pose_opt, verification, max_steps: int, render_name: str, history_length: int, uid_lst:list, uid_pth: str, api_config: dict, keypoint_path: str,
                   execute_steps: int = 1, init_viewpoint: int = 500, prompt_flags: dict = None):
    if prompt_flags is None:
        prompt_flags = {}
    all_start_T = time.time()
    case_time_sum = 0.0
    case_n = 0

    for uid_init in uid_lst:
        init_uid, goal_uid = uid_init[0], uid_init[1]
        if goal_uid == init_uid:
            continue
        # ========== GOAL SETUP ==========
        view = views[init_viewpoint]

        goal_pose_json_path = os.path.join(keypoint_path, goal_uid, "pose.json")
        with open(goal_pose_json_path, 'r') as fp:
            goal_pose = json.load(fp)
        goal_location = goal_pose["location"]

        goal_front_path = os.path.join(keypoint_path, goal_uid, "front.png")
        if os.path.exists(goal_front_path):
            goal_image = Image.open(goal_front_path).convert("RGB")
        else:
            goal_rotation = np.array(goal_pose["rotation"], dtype=np.float32)
            goal_translation = np.array(goal_pose["translation"], dtype=np.float32)
            goal_resolution = 512
            goal_device = view.data_device if hasattr(view, "data_device") else torch.device("cuda")
            goal_device = torch.device(goal_device)
            goal_camera = Camera(
                colmap_id=-1,
                R=goal_rotation,
                T=goal_translation,
                FoVx=math.pi / 2.0,
                FoVy=math.pi / 2.0,
                image=torch.zeros((3, goal_resolution, goal_resolution), dtype=torch.float32, device=goal_device),
                gt_alpha_mask=None,
                gt_non_transient_mask=None,
                gt_sky_mask=None,
                image_name=f"goal_{goal_uid}",
                resolution_scale=1.0,
                uid=111,
                trans=getattr(view, "trans", np.array([0.0, 0.0, 0.0])),
                scale=float(getattr(view, "scale", 1.0)),
                data_device=str(goal_device),
            )
            goal_camera.camera_center = torch.tensor(np.array(goal_location, dtype=np.float32), dtype=torch.float32, device=goal_device)

            with torch.no_grad():
                xyzs, vertices, normals, colors, geovalues, visible_mask = gaussians.generate_neural_gaussians(goal_camera, ape_code=ape_code, scaling_modifier=1.0)
                goal_render_pkg = render(goal_camera, (xyzs, vertices, normals, colors, geovalues, visible_mask), pipeline, background)
            goal_rendering = torch.clamp(goal_render_pkg["render"], 0.0, 1.0)
            goal_img = goal_rendering.permute(1, 2, 0).detach().cpu().numpy()
            goal_image = Image.fromarray((goal_img * 255).astype(np.uint8))
            try:
                goal_image.save(goal_front_path)
            except OSError:
                pass

        b64_goal = VLMAgent.encode_image_to_base64(goal_image) # Use static method

        idx = 0
        step_meters = 1
        turn_angle_degrees = 15 # 22.5
        angle_total = 0.0
        action_history = []
        traj_history = []
        rotation_history = []
        traj_length = 0.0
        video_frames = []
        goal_distances = []
        similarity_scores = []
        vlm_call_count = 0

        pending_actions = []
        current_response_text = ""
        current_model_input = None

        # LOAD INITIAL POSITION FROM JSON
        init_path = os.path.join(keypoint_path, init_uid, "pose.json")
        with open(init_path, 'r') as fp:
            init_pose = json.load(fp)
        view.R = np.array(init_pose["rotation"], dtype=np.float32)
        view.T = np.array(init_pose["translation"], dtype=np.float32)
        C = np.array(init_pose["location"], dtype=np.float32)
        view.camera_center = torch.tensor(C, dtype=torch.float32).cuda()
        init_view = view

        # render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "{}_max_steps_{}".format(render_name, max_steps), "renders_{}_{}".format(init_uid, goal_uid))
        render_path = os.path.join(model_path, name, render_name, "renders_{}_{}".format(init_uid, goal_uid))
        if os.path.exists(render_path):
            if os.path.exists(os.path.join(render_path, "map.jpg")):
                print(f"Render path {render_path} already exists and map.jpg exists, skipping...")
                continue
        makedirs(render_path, exist_ok=True)
        logging = partial(log, os.path.join(render_path, "render_log.txt"))
        temp_video_path = os.path.join(render_path, "render_temp.mp4")
        final_video_path = os.path.join(render_path, "render_trajectory.mp4")
        case_start_T = time.time()
        logging("\n[{}] Case Start".format(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(case_start_T))))
        logging(f"Evaluating keypoint: init: {init_uid} ===> goal: {goal_uid}")
        logging("Init rotation:\n", view.R)
        logging("Init translation:\n", view.T)
        logging("Init location: ", view.camera_center.detach().cpu().numpy())
        logging("Goal location: ", goal_location, "\n")
        goal_image.save(os.path.join(render_path, "goal_image.jpg"))

        # ========== VLM AGENT CONFIGURATION ==========
        # All VLM parameters are now set in this configuration dictionary
        vlm_config = {
            'api_key': api_config.get('api_key', 'xxxx'), # Your API key
            'base_url': api_config.get('base_url', 'http://localhost:8002/v1'), # vLLM endpoint
            'model_name': api_config.get('model_name', 'Qwen/Qwen3-VL-32B-Instruct'),
            'temperature': api_config.get('temperature', None),

            'history_length': history_length, # Max number of past steps to retain in structured history
            'msg_multi_turn': 1, # Number of past turns (user + assistant) messages to include in prompt
            'use_guided_decoding': True, # Enable guided decoding for action generation
            'use_similarity': False, # Include similarity hints in prompt and grid annotations
            'use_stitch_image': False, # Disable stitching images for the VLM prompt
            'use_annotate_image': True, # Enable annotated image observations for the VLM
            
            # Configure the system prompt
            'system_prompt_config': {
                'use_principles': prompt_flags.get('use_principles', True), # Include the detailed "Core Principles"
                'use_thought': prompt_flags.get('use_thought', True), # Whether the response includes a "Thought" field at all
                'use_cot': prompt_flags.get('use_cot', True), # Use structured Chain-of-Thought response format
                'use_history': prompt_flags.get('use_history', True), # Include Navigation History (action seq + history grid)
                'use_grid': True, # Include the Navigation History Grid in the prompt
                'use_verification': verification, # Enable the Verification & Correction module
            },
            
            # Configure which observations to send to the VLM
            'observation_config': {
                'include_front_view': True,
                'include_left_view': True,
                'include_right_view': True,
                'include_pano': False,
                'include_back_view': False, # Example: easily disable views
                'include_up_view': False,
                'include_down_view': False,
                'include_depth': False, # Set to True to send depth maps
            },
        }
        
        # Initialize the VLM Agent
        vlm_agent = VLMAgent(vlm_config, logging_fn=logging)
        cmd = None # Last executed command
        dino_sim = DINO_Similarity()
        vlm_agent.set_goal_image(goal_image)

        action_simulator = ActionSimulator(
            gaussians=gaussians,
            pipeline=pipeline,
            background=background,
            depth_scale=depth_scale,
            logging_fn=logging
        )

        pose_optimizer = PoseOptimizer(
            gaussians=gaussians,
            pipeline=pipeline,
            background=background
        )

        img_front = None
        with torch.no_grad():
            while idx < max_steps:
                faces = make_cubemap_from_base_orientation(view, face_size=512, use_base_as="F")
                
                rendered_faces = {}
                rendered_depths = {}
                b64_faces = {}
                b64_depths = {}
                img_front = None
                img_left = None
                img_right = None
                
                # ========== RENDER OBSERVATIONS ==========
                for key, value in faces.items():
                    
                    xyzs, vertices, normals, colors, geovalues, visible_mask = gaussians.generate_neural_gaussians(value, ape_code=ape_code, scaling_modifier=1.)
                    render_pkg = render(value, (xyzs, vertices, normals, colors, geovalues, visible_mask), pipeline, background)
                    sky = gaussians.generate_sky(value, ape_code=ape_code)
                    alpha_mask = (render_pkg["rend_alpha"] > 0.1).float()
                    depth = render_pkg["surf_depth"] * alpha_mask * depth_scale
                    image = render_pkg["render"]
                    
                    rendering = torch.clamp(image, 0.0, 1.0)

                    # Get numpy array for image
                    rendered_faces[key] = rendering.permute(1,2,0).detach().cpu().numpy()
                    rendered_img = Image.fromarray((rendered_faces[key] * 255).astype(np.uint8))
                    b64_faces[key] = VLMAgent.encode_image_to_base64(rendered_img)

                    # Get numpy array for depth
                    depth[depth==0] = 100.
                    depth_np = depth.squeeze().cpu().numpy()
                    rendered_depths[key] = depth_np
                    depth_img = Image.fromarray(vis_depth(depth_np))
                    b64_depths[key] = VLMAgent.encode_image_to_base64(depth_img)

                    if key == 'F':
                        video_frames.append(rendered_img)
                        # rendered_img.save(os.path.join(render_path, '{0:04d}'.format(idx)+"_F.jpg"))
                        if idx == 0:
                            rendered_img.save(os.path.join(render_path, "init_imge.jpg"))
                        img_front = rendered_img
                    elif key == 'L':
                        img_left = rendered_img
                    elif key == 'R':
                        img_right = rendered_img
                    
                score = float(dino_sim.compare(goal_image, Image.fromarray((rendered_faces['F'] * 255).astype(np.uint8))))
                similarity_scores.append(score)
                logging("Step {:04d} Similarity with Goal Image: {:.4f}\n".format(idx, score))

                # Render Panorama
                pano = py360.c2e(rendered_faces, 512, 1024, cube_format='dict', mode='cubic')
                pano = (np.clip(pano, 0, 1) * 255).astype(np.uint8)
                # if idx % 5 == 0:
                #     imageio.imsave(os.path.join(render_path, '{0:04d}'.format(idx) + "_pano.jpg"), pano)
                panorama_image = Image.fromarray(pano)
                b64_panorama = VLMAgent.encode_image_to_base64(panorama_image)

                # Render Panorama Depth
                pano_depth = py360.c2e(rendered_depths, 512, 1024, cube_format='dict', mode='cubic')
                pano_depth_map = vis_depth(pano_depth)
                # imageio.imsave(os.path.join(render_path, '{0:04d}'.format(idx) + "_pano_depth.jpg"), pano_depth_map)
                pano_depth_img = Image.fromarray(pano_depth_map)
                b64_pano_depth = VLMAgent.encode_image_to_base64(pano_depth_img)


                # ========== VLM ACTION PLANNING ==========
                # 1. Collate all step information
                step_info = {
                    'iteration': idx,
                    'last_action': cmd,
                    'b64_faces': b64_faces,
                    'b64_depths': b64_depths,
                    'b64_panorama': b64_panorama,
                    'b64_pano_depth': b64_pano_depth,
                    'b64_goal': b64_goal,
                    'img_front': img_front,
                    'img_left': img_left,
                    'img_right': img_right,
                    'similarity_score': score,
                }
                # # store the initial state
                # if idx == 0:
                #     vlm_agent.history_manager.create_and_add_step(
                #         step_idx=0,
                #         observation=step_info,
                #         action="START",
                #         response_text="",
                #         model_input=None,
                #     )
                if not pending_actions:
                    # 2. Get action from VLM Agent
                    # All VLM logic (prompting, history, API call) is inside this function
                    vlm_result = vlm_agent.get_action(step_info)
                    vlm_call_count += 1
                    
                    if not vlm_result.get('action_list'):
                        logging("Failed to get valid action from VLM. Try again.\n")
                        continue
                    # 3. Process the extracted command
                    command_list = vlm_result['action_list']
                    current_response_text = vlm_result['response_text']
                    current_model_input = vlm_result['model_input']
                    
                    logging(f"Proposed action sequence: {command_list}")

                    # cmd = command_list[0].upper()
                    
                    # if False:
                    if verification and idx % 1 == 0:
                        # ========== SIMULATE PROPOSED ACTIONS ==========
                        # Simulate the proposed action sequence (limited to first 3-5 actions)
                        max_simulation_steps = min(3, len(command_list))
                        actions_to_simulate = [a.upper() for a in command_list[:max_simulation_steps]]
                        
                        logging(f"Simulating actions: {actions_to_simulate}")
                        simulated_steps = action_simulator.simulate_action_sequence(
                            current_view=view,
                            action_sequence=actions_to_simulate,
                            step_meters=step_meters,
                            turn_angle_degrees=turn_angle_degrees
                        )

                        # # ========== VISUALIZATION ==========
                        # for sim_idx, sim_step in enumerate(simulated_steps):
                        #     sim_front = sim_step['rendered_front']
                        #     # sim_depth = sim_step['depth_front']
                        #     sim_action = sim_step['action']
                        #     sim_score = dino_sim.compare(goal_image, sim_front)
                            
                        #     sim_front_img = sim_front
                        #     sim_front_img.save(os.path.join(render_path, f'sim_{idx:04d}_step{sim_idx+1}_{sim_action}_front.jpg'))
                            
                        #     # sim_depth_img = Image.fromarray(vis_depth(sim_depth.squeeze()))
                        #     # sim_depth_img.save(os.path.join(render_path, f'sim_{idx:04d}_step{sim_idx+1}_{sim_action}_depth.jpg'))
                            
                        #     logging(f" Simulated Step {sim_idx+1}: Action={sim_action}, Similarity={sim_score:.4f}")
                        
                        # ========== VLM VERIFICATION & CORRECTION ==========
                        verification_result = vlm_agent.verify_action(step_info, simulated_steps)
                        
                        # # Determine final action to execute
                        # if verification_result['action_list'] == []:
                        #     logging(f"Executing original action: {cmd}\n")
                        # elif command_list == verification_result['action_list']:
                        #     logging(f"Executing approved action: {cmd}\n")
                        # else:
                        #     cmd = verification_result['action_list'][0].upper()
                        #     logging(f"Corrected action: {command_list} --> {verification_result['action_list']}")
                        #     logging(f"Executing corrected action: {cmd}\n")
                        if verification_result['action_list'] and verification_result['action_list'] != command_list:
                            logging(f"Corrected action: {command_list} --> {verification_result['action_list']}")
                            command_list = verification_result['action_list']
                    
                    # Process command list
                    actions_to_execute = [a.upper() for a in command_list]
                    if len(actions_to_execute) > 1 and actions_to_execute[-1] == 'X':
                        # Multiple actions end with X, remove the trailing X
                        actions_to_execute = actions_to_execute[:-1]
                        logging(f"Action sequence ends with X, executing up to: {actions_to_execute}")
                    
                    # Determine actual number of steps to execute based on execute_steps parameter
                    if execute_steps == -1 or execute_steps >= len(actions_to_execute):
                        # Execute all actions
                        pending_actions = actions_to_execute
                    else:
                        # Execute specified number of actions
                        pending_actions = actions_to_execute[:execute_steps]
                    
                    pending_response_text = current_response_text
                    pending_model_input = current_model_input
                    # logging(f"Actions to execute this round: {pending_actions}")
                else:
                    # Use cached VLM response
                    current_response_text = pending_response_text
                    current_model_input = pending_model_input
                    # logging(f"Continuing execution, remaining actions: {pending_actions}")
                
                # Pop the next action to execute from the queue
                cmd = pending_actions.pop(0)
                logging(f"Executing action: {cmd}")

                # ========== EXECUTE ACTION ==========

                C = faces["F"].camera_center
                C = C.detach().cpu().numpy()
                Rwc = faces["F"].R.transpose()
                right, up, fwd = local_axes_from_Rwc(faces["F"].R.transpose())

                C_new = C.copy()
                Rwc_new = Rwc.copy()
                
                if cmd == 'X':
                    logging("[Stop]")
                    
                    view = faces["F"]
                    if len(traj_history) == 0:
                        traj_history.append(C.tolist())
                        rotation_history.append(Rwc.tolist())
                        goal_distances.append(float(np.linalg.norm(C - np.array(goal_location, dtype=np.float32))))
                    
                    vlm_agent.history_manager.create_and_add_step(
                        step_idx=idx,
                        observation=step_info, # Store the full step_info as observation
                        action=cmd,
                        response_text=current_response_text,
                        model_input=current_model_input,
                        position=C,
                        rotation=Rwc,
                        similarity=score,
                        collision_risk=False # TODO: plug in collision detection if available
                    )
                    break

                if cmd == 'W':          # forward
                    C_new = C + step_meters * fwd
                elif cmd == 'S':        # backward
                    C_new = C - step_meters * fwd
                elif cmd in ('A', 'D'): # 45 left / right
                    angle = 45 if cmd == 'D' else -45
                    angle_total += angle
                    quat = Rotation.from_matrix(Rwc.T)
                    delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
                    Rwc_new = (delta * quat).as_matrix().T
                elif cmd in ('Q', 'E'): # turn left / right
                    angle = turn_angle_degrees if cmd == 'E' else -turn_angle_degrees
                    angle_total += angle
                    quat = Rotation.from_matrix(Rwc.T)
                    delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
                    Rwc_new = (delta * quat).as_matrix().T
                elif cmd == 'Z':        # down
                    C_new = C + 0.5 * step_meters * up
                elif cmd == 'C':        # up
                    C_new = C - 0.5 * step_meters * up
                elif cmd == 'R':        # reset (manual override)
                    C_new = init_view.camera_center.detach().cpu().numpy()
                    Rwc_new = init_view.R.transpose()
                    angle_total = 0.0
                    logging("Reset to initial position.\n")
                    continue
                elif cmd == 'F':        # fast forward (manual override)
                    C_new = C + 5.0 * step_meters * fwd
                    logging("Fast forward 5m.\n")
                elif cmd == 'B':        # fast backward (manual override)
                    C_new = C - 5.0 * step_meters * fwd
                    logging("Fast backward 5m.\n")
                elif cmd == 'J':        # turn left 90 (manual override)
                    angle = -90.0
                    angle_total += angle
                    quat = Rotation.from_matrix(Rwc.T)
                    delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
                    Rwc_new = (delta * quat).as_matrix().T
                    logging("Turn left 90 degrees.\n")
                elif cmd == 'K':        # turn right 90 (manual override)
                    angle = 90.0 # Corrected from -90.0
                    angle_total += angle
                    quat = Rotation.from_matrix(Rwc.T)
                    delta = Rotation.from_rotvec(np.deg2rad(angle) * up)
                    Rwc_new = (delta * quat).as_matrix().T
                    logging("Turn right 90 degrees.\n")
                else:
                    print("Unrecognized command from vLLM output. Try again.\n")
                    continue
                
                R_np, T_np = RT_from_center(Rwc_new, C_new)

                view = Camera(
                    colmap_id=-1,
                    R=R_np.transpose(), T=T_np,
                    FoVx=faces["F"].FoVx, FoVy=faces["F"].FoVy,
                    image=torch.zeros_like(faces["F"].original_image),
                    gt_alpha_mask=None,
                    gt_non_transient_mask=None,
                    gt_sky_mask=None,
                    image_name=f"cube_{name}",
                    resolution_scale=1.0,
                    uid=999,
                    trans=getattr(faces["F"], "trans", np.array([0.,0.,0.])),
                    scale=float(getattr(faces["F"], "scale", 1.0)),
                )
                view.camera_center = torch.tensor(C_new, dtype=torch.float32).cuda() # to avoid drift

                # # Visualize history grid
                # if idx > 0 and idx % 5 == 0:
                #     history_grid = vlm_agent.history_manager.create_history_grid(
                #         current_image=img_front,
                #         current_step=idx,
                #         current_similarity=score,
                #         goal_image=goal_image,
                #         # show_similarity=vlm_agent.use_similarity,
                #         show_similarity=True, # for visualization only
                #     )
                #     history_grid.save(os.path.join(render_path, f'{idx:04d}_history_grid.jpg'))

                # Update structured history
                vlm_agent.history_manager.create_and_add_step(
                    step_idx=idx,
                    observation=step_info, # Store the full step_info as observation
                    action=cmd,
                    response_text=current_response_text,
                    model_input=current_model_input,
                    position=C,
                    rotation=Rwc,
                    similarity=score,
                    collision_risk=False # TODO: plug in collision detection if available
                )

                # After action execution logging
                logging("[Step]: ", idx+1)
                logging("rotation:\n", view.R)
                logging("translation:\n", view.T)
                logging("location: ", C_new)
                logging("angle from start (deg): {:.2f}".format(angle_total))
                logging("distance from start (m): {:.4f}".format(np.linalg.norm(C_new - init_view.camera_center.detach().cpu().numpy())))
                distance_to_goal = float(np.linalg.norm(C_new - np.array(goal_location, dtype=np.float32)))
                logging("([TEST ONLY] distance to goal (m): {:.4f})".format(distance_to_goal), "\n")

                action_history.append(cmd)
                traj_history.append(C_new.tolist())
                rotation_history.append(Rwc_new.tolist())
                if cmd in ('W','S'): # Corrected from W,A,S,D
                    traj_length += step_meters
                elif cmd in ('Z','C'):
                    traj_length += 0.5 * step_meters
                elif cmd in ('F','B'):
                    traj_length += 5.0 * step_meters
                
                goal_distances.append(distance_to_goal)
                idx += 1

                if idx % 5 == 0:
                    imageio.mimwrite(temp_video_path, video_frames, fps=10) # quality=8
        
        # ========== END OF TRAJECTORY ==========
        # Log final trajectory statistics
        final_stats = vlm_agent.history_manager.get_trajectory_stats()
        logging("Final Trajectory Statistics:")
        logging(json.dumps(final_stats, indent=2))

        logging("Trajectory history: ", traj_history)
        logging("Action history: ", action_history)
        logging("Trajectory length (m): ", traj_length)
        logging("VLM call count: ", vlm_call_count)

        final_similarity = similarity_scores[-1] if len(similarity_scores) > 0 else None
        if final_similarity is not None:
            logging("Final similarity score: {:.4f}".format(final_similarity))
        else:
            logging("Final similarity score: N/A")

        final_camera_center = view.camera_center.detach().cpu().numpy()
        final_distance_to_goal = float(np.linalg.norm(final_camera_center - np.array(goal_location, dtype=np.float32)))
        logging("Final distance to goal (m): {:.4f}".format(final_distance_to_goal))

        # success
        if final_distance_to_goal < 2.5:
            logging("=== SUCCESS: Reached the goal! ===\n")
        elif final_distance_to_goal < 5.0:
            logging("=== PARTIAL SUCCESS: Close to the goal! ===\n")
        else:  
            logging("=== FAIL: Did not reach the goal! ===\n")
        
        if img_front is not None:
            img_front.save(os.path.join(render_path, "final.jpg"))

        imageio.mimwrite(temp_video_path, video_frames, fps=10) # quality=8
        os.replace(temp_video_path, final_video_path)
        logging(f"Video saved to {final_video_path}\n")
        


        if pose_opt and final_distance_to_goal < 10.0:
            # ========== POSE OPTIMIZATION PHASE ==========
            # Load goal image as tensor
            goal_image_np = np.array(goal_image) / 255.0
            goal_image_tensor = torch.from_numpy(goal_image_np).permute(2, 0, 1).float()
            
            # Optimize pose
            t = time.time()
            optimized_camera, loss_history, optimization_frames = pose_optimizer.optimize_pose(
                initial_camera=view,
                goal_image_tensor=goal_image_tensor,
                # max_iterations=500,
                world_up_axis=up,
            )
            logging(f"Pose optimization completed in {time.time() - t:.2f} seconds.\n")

            # Save optimization process video
            if optimization_frames:
                optimization_video_path = os.path.join(render_path, 'render_pose_optimization.mp4')
                imageio.mimwrite(optimization_video_path, optimization_frames, fps=25)
                logging(f"Pose optimization video saved to {optimization_video_path}\n")
            
            with torch.no_grad():
                # Render final optimized front view for post-optimization similarity evaluation.
                xyzs, vertices, normals, colors, geovalues, visible_mask = \
                    gaussians.generate_neural_gaussians(optimized_camera, ape_code=ape_code, scaling_modifier=1.)
                final_render_pkg = render(
                    optimized_camera,
                    (xyzs, vertices, normals, colors, geovalues, visible_mask),
                    pipeline,
                    background
                )
            final_rendering = torch.clamp(final_render_pkg["render"], 0.0, 1.0)
            final_img = final_rendering.permute(1, 2, 0).detach().cpu().numpy()
            final_pil = Image.fromarray((final_img * 255).astype(np.uint8))
            final_pil.save(os.path.join(render_path, "final_opt.jpg"))

            final_similarity_opt = float(dino_sim.compare(goal_image, final_pil))
            logging("Final optimized similarity score: {:.4f}".format(final_similarity_opt))
            
            # Record final pose
            C_final = optimized_camera.camera_center.detach().cpu().numpy()
            goal_distance_opt = float(np.linalg.norm(C_final - np.array(goal_location, dtype=np.float32)))
            logging("Final optimized location:", C_final)
            logging("Final optimized Distance to goal:", goal_distance_opt)

            if goal_distance_opt < 2.5:
                logging("=== SUCCESS: Reached the goal after optimization! ===\n")
            elif goal_distance_opt < 5.0:
                logging("=== PARTIAL SUCCESS: Close to the goal after optimization! ===\n")
            else:  
                logging("=== FAIL: Did not reach the goal after optimization! ===\n")
        else:
            goal_distance_opt = None
            final_similarity_opt = None

        #  ======== save everything ========
        save_everything(
            model_path=model_path,
            iteration=iteration,
            keypoint_path=keypoint_path,
            uid_path=uid_pth,
            init_uid=init_uid,
            goal_uid=goal_uid,
            init_location=init_pose["location"],
            goal_location=goal_location,
            traj_length=traj_length,
            traj_history=traj_history,
            rotation_history=rotation_history,
            action_history=[s.action for s in vlm_agent.history_manager.steps],
            vlm_name=vlm_config.get("model_name"),
            vlm_call_count=vlm_call_count,
            vllm_outputs=[s.response_text for s in vlm_agent.history_manager.steps],
            render_path=render_path,
            logging=logging,
            gaussians=gaussians,
            pipeline=pipeline,
            background=background,
            goal_distances=goal_distances,
            goal_distance_opt=goal_distance_opt,
            similarity_scores=similarity_scores,
            final_similarity_opt=final_similarity_opt,
        )
        torch.cuda.empty_cache()

        case_time = time.time() - case_start_T
        case_time_sum += case_time
        case_n += 1
        logging("Case Time: {:.2f}s\n".format(case_time))

    all_time = time.time() - all_start_T
    avg_time = (case_time_sum / case_n) if case_n > 0 else 0.0
    print("Total Time: {:.2f}s, Avg Time: {:.2f}s, Cases: {}".format(all_time, avg_time, case_n))

    torch.cuda.empty_cache()
    gc.collect()

def render_set_orig(model_path, name, iteration, views, gaussians, pipeline, background, show_level, ape_code):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    makedirs(render_path, exist_ok=True)
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    makedirs(gts_path, exist_ok=True)
    if show_level:
        render_level_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders_level")
        makedirs(render_level_path, exist_ok=True)
    
    t_list = []
    per_view_dict = {}
    per_view_level_dict = {}
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        
        torch.cuda.synchronize(); t0 = time.time()

        gaussians.set_anchor_mask(view.camera_center, iteration, view.resolution_scale)
        voxel_visible_mask = prefilter_voxel(view, gaussians, pipeline, background)
        render_pkg = render(view, gaussians, pipeline, background, visible_mask=voxel_visible_mask, ape_code=ape_code)
        
        torch.cuda.synchronize(); t1 = time.time()
        t_list.append(t1-t0)

        rendering = torch.clamp(render_pkg["render"], 0.0, 1.0)
        visible_count = render_pkg["visibility_filter"].sum()  
        per_view_dict['{0:04d}'.format(idx)+".png"] = visible_count.item()

        gt = view.original_image[0:3, :, :]
        # torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:04d}'.format(idx) + key +".png"))
        # # ^^^ Bug in original code: 'key' is not defined here. Correcting:
        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:04d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:04d}'.format(idx) + ".png"))
        if show_level:
            for cur_level in range(gaussians.levels):
                gaussians.set_anchor_mask_perlevel(view.camera_center, view.resolution_scale, cur_level)
                voxel_visible_mask = prefilter_voxel(view, gaussians, pipeline, background)
                render_pkg = render(view, gaussians, pipeline, background, visible_mask=voxel_visible_mask, ape_code=ape_code)
                
                rendering = render_pkg["render"]
                visible_count = render_pkg["visibility_filter"].sum()
                
                torchvision.utils.save_image(rendering, os.path.join(render_level_path, '{0:04d}_LOD{1:d}'.format(idx, cur_level) + ".png"))
                per_view_level_dict['{0:04d}_LOD{1:d}'.format(idx, cur_level) + ".png"] = visible_count.item()

    t = np.array(t_list[5:])
    fps = 1.0 / t.mean()
    print(f'Test FPS: \033[1;35m{fps:.5f}\033[0m')

    with open(os.path.join(model_path, name, "ours_{}".format(iteration), "per_view_count.json"), 'w') as fp:
        json.dump(per_view_dict, fp, indent=True) 
    if show_level:
        with open(os.path.join(model_path, name, "ours_{}".format(iteration), "per_view_count_level.json"), 'w') as fp:
            json.dump(per_view_level_dict, fp, indent=True)     


def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, show_level : bool, ape_code : int, 
                WM : bool, VLM: bool, pose_opt: bool, verification: bool, max_steps: int, render_name: str, history_length: int, uid_lst:list, uid_pth: str, api_config: dict, keypoint_path: str,
                execute_steps: int = 1, init_viewpoint: int = 500, prompt_flags: dict = None, results_dir: str = "results" ):
    # with torch.no_grad():
    gaussians = GaussianModel(dataset)
    load_images = not (WM or VLM)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False, resolution_scales=dataset.resolution_scales, load_images=load_images)
    gaussians.eval()

    if dataset.random_background:
        bg_color = [np.random.random(),np.random.random(),np.random.random()] 
    elif dataset.white_background:
        bg_color = [1.0, 1.0, 1.0]
    else:
        bg_color = [0.0, 0.0, 0.0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    if not os.path.exists(dataset.model_path):
        os.makedirs(dataset.model_path)

    if WM:
        with torch.no_grad():
            render_set(dataset.model_path, results_dir, scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, show_level, ape_code, scene.coordinate_inv_scaling,init_viewpoint)
    
    if VLM:
        render_set_vlm(dataset.model_path, results_dir, scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, show_level, ape_code, scene.coordinate_inv_scaling, 
                       pose_opt, verification, max_steps, render_name, history_length, uid_lst, uid_pth, api_config, keypoint_path, execute_steps, init_viewpoint, prompt_flags)

    # if not skip_train:
    #         render_set_orig(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, show_level, ape_code)

    # if not skip_test:
    #         render_set_orig(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, show_level, ape_code)


def log(path="render_log.txt", *message):
    print(*message, flush=True)
    with open(path, "a", encoding="utf-8") as log_file:
        log_text = "".join(map(str, message))
        log_file.write(log_text + "\n")


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--ape", default=-1000, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--init_viewpoint", default=500, type=int, help="Initial view index to start from")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--show_level", action="store_true")
    parser.add_argument("--WM", action="store_true")
    parser.add_argument("--VLM", action="store_true")
    parser.add_argument("--verification", action="store_true")
    parser.add_argument("--pose_opt", action="store_true")
    parser.add_argument("--execute_steps", default=-1, type=int, help="Number of actions to execute per VLM call. 1=single step, -1=execute all")
    parser.add_argument("--max_steps", default=100, type=int)
    parser.add_argument("--render_name", default="qwen3_vl_32b_instruct", type=str)
    parser.add_argument("--history_length", default=100, type=int)
    parser.add_argument("--uid_pth", default="eval/uid_lst.csv", type=str)
    parser.add_argument("--keypoint_path", default="outputs/24_Clark/keypoint", type=str)
    parser.add_argument("--api_key", default=None, type=str,
                        help="API key. Falls back to OPENAI_API_KEY / GEMINI_API_KEY env vars by provider.")
    parser.add_argument("--base_url", default=None, type=str,
                        help="API base URL. Defaults to provider-specific URL (vLLM: http://localhost:8002/v1).")
    parser.add_argument("--model_name", default="Qwen/Qwen3-VL-32B-Instruct", type=str)
    parser.add_argument("--temperature", default=None, type=float)
    parser.add_argument("--no_thought", action="store_true", help="Disable the Thought field entirely, output Action only")
    parser.add_argument("--no_cot", action="store_true", help="Disable the structured Chain-of-Thought reasoning")
    parser.add_argument("--no_principles", action="store_true", help="Do not include Core Principles in the system prompt")
    parser.add_argument("--no_history", action="store_true", help="Do not include Navigation History in the user prompt")
    parser.add_argument("--results_dir", default="results", type=str)
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # # Initialize system state (RNG)
    # safe_state(args.quiet)
    uid_lst = []
    # csv: init_uid, goal_uid
    with open(args.uid_pth, 'r') as fp:
        reader = csv.reader(fp)
        # skip header
        next(reader)
        for row in reader:
            uid_lst.append([row[0], row[1]])
    api_config = {'api_key': args.api_key, 'base_url': args.base_url, 'model_name': args.model_name, 'temperature': args.temperature}
    prompt_flags = {
        'use_thought': not args.no_thought,
        # If thought is disabled, CoT is implicitly off as well.
        'use_cot': (not args.no_cot) and (not args.no_thought),
        'use_principles': not args.no_principles,
        'use_history': not args.no_history,
    }
    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, args.show_level, args.ape, 
                args.WM, args.VLM, args.pose_opt, args.verification, args.max_steps, args.render_name, args.history_length, uid_lst, args.uid_pth, api_config, args.keypoint_path, args.execute_steps, args.init_viewpoint, prompt_flags, args.results_dir)