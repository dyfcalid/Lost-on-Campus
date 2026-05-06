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

import os
import sys
from PIL import Image
from tqdm import tqdm
from typing import NamedTuple
from colorama import Fore, init, Style
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.graphics_utils import BasicPointCloud
import concurrent.futures

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    mask: np.array
    sky_mask: np.array
    image_path: str
    image_name: str
    width: int
    height: int

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str
    
def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate * 0., "radius": radius}

def fetchPly(path):
    if not path.endswith('.ply'):
        ply_path = os.path.join(os.path.dirname(path), os.path.splitext(os.path.basename(path))[0] + '.ply')
        print(ply_path)
        if not os.path.exists(ply_path):
            try:
                xyz, rgb, _ = read_points3D_binary(path)
            except:
                xyz, rgb, _ = read_points3D_text(path)
            storePly(ply_path, xyz, rgb)
        path = ply_path
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    try:
        colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    except:
        colors = np.random.rand(positions.shape[0], positions.shape[1])
    try:
        normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    except:
        normals = np.random.rand(positions.shape[0], positions.shape[1])
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def readWRIVACamerasFromTransforms(path, transformsfile, extension=".png"):
    cam_infos = []
    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)

        frames = contents["frames"]
        # check if filename already contain postfix
        if frames[0]["file_path"].split('.')[-1] in ['jpg', 'jpeg', 'JPG', 'png']:
            extension = ""

        def process_frame(idx, frame):
            # Process each frame and append cam_info to cam_infos list
            cam_name = frame["file_path"] + extension
            msk_name = frame["mask_path"] if 'mask_path' in frame else ''
            sky_name = msk_name.replace('masks', 'skyseg_output_resized')
            image_path = os.path.join(path, cam_name) if not os.path.isabs(cam_name) else cam_name
            mask_path = os.path.join(path, msk_name) if not os.path.isabs(msk_name) else msk_name
            sky_path = os.path.join(path, sky_name) if not os.path.isabs(sky_name) else sky_name
            if not os.path.exists(image_path):
                return None
            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])

            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)

            R = np.transpose(
                w2c[:3, :3]
            )  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_name = Path(cam_name).stem
            image = Image.open(image_path)
            mask = Image.open(mask_path) if os.path.exists(mask_path) and os.path.isfile(mask_path) else None
            sky = Image.open(sky_path) if os.path.exists(sky_path) and os.path.isfile(sky_path) else None

            # given focal in pixel unit
            FovY = focal2fov(frame["fl_y"], frame["h"])
            FovX = focal2fov(frame["fl_x"], frame["w"])

            width = image.size[0]
            height = image.size[1]

            cy = frame["cy"] / frame["h"] * height
            cx = frame["cx"] / frame["w"] * width

            def process(img):
                if img is None:
                    return None
                img = np.array(img)
                H, W = img.shape[:2]
                W2 = min((W - cx), cx)
                H2 = min((H - cy), cy)
                crop_box = (
                    int(cx-W2),     # left
                    int(cx+W2),     # upper
                    int(cy-H2),     # right
                    int(cy+H2)      # lower
                )
                new_image = img[crop_box[2]:crop_box[3], crop_box[0]:crop_box[1]]
                return Image.fromarray(new_image)

            image = process(image)
            mask = process(mask)
            sky = process(sky)

            return CameraInfo(
                uid=idx,
                R=R,
                T=T,
                FovY=FovY,
                FovX=FovX,
                image=image,
                mask=mask, 
                sky_mask=sky, 
                image_path=image_path,
                image_name=image_name,
                width=image.size[0],
                height=image.size[1],
            )
        ct = 0
        progress_bar = tqdm(frames, desc="Loading dataset")

        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = [executor.submit(process_frame, idx, frame) for idx, frame in enumerate(frames)]

            for future in concurrent.futures.as_completed(futures):
                cam_info = future.result()
                if cam_info is not None:
                    cam_infos.append(cam_info)
                
                ct+=1
                progress_bar.set_postfix({"num": Fore.YELLOW+f"{ct}/{len(frames)}"+Style.RESET_ALL})
                progress_bar.update(1)

            progress_bar.close()
    
    cam_infos = sorted(cam_infos, key = lambda x : x.image_name)
    return cam_infos

def readWRIVAInfo(path, eval, extension=".png", warmup_ply_path=None):
    print("Reading Training Transforms")
    train_cam_infos = readWRIVACamerasFromTransforms(path, "transforms_train.json", extension)
    print("Reading Test Transforms")
    try:
        test_cam_infos = readWRIVACamerasFromTransforms(path, "transforms.json", extension)
    except Exception as e:
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)
    print("Radius:", nerf_normalization)
    assert warmup_ply_path is not None
    
    pcd = fetchPly(warmup_ply_path)
    ply_path = warmup_ply_path

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder, load_images=True):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        # sys.stdout.write('\r')
        # # the exact output you're looking for:
        # sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        # sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        # if intr.model=="SIMPLE_PINHOLE":
        if intr.model=="SIMPLE_PINHOLE" or intr.model == "SIMPLE_RADIAL":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"
        
        # print(f'FovX: {FovX}, FovY: {FovY}')

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]
        
        if load_images:
            image = Image.open(image_path)
            sky_path = os.path.dirname(images_folder)+'/'+'skyseg_output_resized'+'/'+os.path.basename(extr.name)
            sky = Image.open(sky_path) if os.path.exists(sky_path) and os.path.isfile(sky_path) else None
        else:
            image = None
            sky = None

        # print(f'image: {image.size}')

        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, mask=None, sky_mask=sky, 
                              image_path=image_path, image_name=image_name, width=width, height=height)
        cam_infos.append(cam_info)
    sys.stdout.write("Reading {} cameras".format(len(cam_extrinsics)))
    sys.stdout.write('\n')
    return cam_infos


def readColmapSceneInfo(path, images, eval, ds, llffhold=8, load_images=True):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = "images" if ds == 1 else f"images_{ds}"
    cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir), load_images=load_images)
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)
    # breakpoint()
    if eval:
        # @yanyuan
        tsf = os.path.join(path, "test_list.txt")
        if not os.path.exists(tsf):
            print(f"Test split file {tsf} not found, using all cameras as training set.")
            train_cam_infos = cam_infos
            test_cam_infos = []
        else:
            with open(tsf) as f:
                test_files = set(line.strip() for line in f)
            train_cam_infos = []
            test_cam_infos = []
            for idx, c in enumerate(cam_infos):
                if c.image_name+".jpg" in test_files or c.image_name+".png" in test_files:
                    test_cam_infos.append(c)
                else:
                    train_cam_infos.append(c)
        # train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        # test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "sparse/0/points3D.ply")
    bin_path = os.path.join(path, "sparse/0/points3D.bin")
    txt_path = os.path.join(path, "sparse/0/points3D.txt")
    if not os.path.exists(ply_path):
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        try:
            xyz, rgb, _ = read_points3D_binary(bin_path)
        except:
            xyz, rgb, _ = read_points3D_text(txt_path)
        storePly(ply_path, xyz, rgb)
    # try:
    print(f'start fetching data from ply file')
    pcd = fetchPly(ply_path)

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

sceneLoadTypeCallbacks = {
    "WRIVA": readWRIVAInfo,
    "Colmap": readColmapSceneInfo,
}