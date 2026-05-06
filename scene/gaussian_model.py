#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact george.drettakis@inria.fr
#

import time
import torch
from functools import reduce
import numpy as np
from torch_scatter import scatter_max
from gaussian_renderer import prefilter_voxel
from utils.general_utils import inverse_sigmoid, get_expon_lr_func
from torch import nn
import os
from utils.graphics_utils import construct_rays_by_uv
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from scene.embedding import Embedding
from einops import repeat
import math
from itertools import chain
from arguments import *

class ScaledTanh(torch.nn.Module):
    def __init__(self, scale: float = 1.):
        super().__init__()
        self.scale = scale
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * torch.tanh(x)

class GaussianModel:

    def setup_functions(self):
        self.scaling_activation = lambda x: torch.exp(x).clamp_max(1.)
        self.inverse_scaling_activation = lambda y: torch.log(y.clamp_max(0.99))

        self.geovalue_activation = lambda x: self.geovalue_mul * (torch.tanh(x) if isinstance(x, torch.Tensor) else math.tanh(x))
        self.inverse_geovalue_activation = lambda y: (torch.atanh if isinstance(y, torch.Tensor) else math.atanh)(y / self.geovalue_mul)

    def __init__(self, dataset):
        self.feat_dim = dataset.feat_dim
        self.n_offsets = dataset.n_offsets
        self.fork = dataset.fork

        self.appearance_dim = dataset.appearance_dim
        self.embedding_appearance = None
        self.progressive = dataset.progressive
        self.geovalue_mul = dataset.geovalue_mul

        # Octree
        self.sub_pos_offsets = torch.tensor([[i % dataset.fork, (i // dataset.fork) % dataset.fork, i // (dataset.fork * dataset.fork)] for i in range(dataset.fork**3)]).float().cuda()
        self.extend = dataset.extend
        self.visible_threshold = dataset.visible_threshold
        self.dist2level = dataset.dist2level
        self.base_layer = dataset.base_layer
        
        self.start_step = 0
        self.end_step = 0

        self._anchor = torch.empty(0)
        self._level = torch.empty(0)
        self._offset = torch.empty(0)
        self._scaling = torch.empty(0)
        self._anchor_feat = torch.empty(0)
        
        self.opacity_accum = torch.empty(0)
        self.offset_error_accum = torch.empty(0)
        self.offset_denom = torch.empty(0)
        self.anchor_demon = torch.empty(0)
        self.anchor_count = torch.empty(0)
        self.anchor_weight = torch.empty(0)
                
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()
            
        self.mlp_geovalue = nn.Sequential(
            nn.Linear(self.feat_dim, self.feat_dim),
            nn.ReLU(True),
            nn.Linear(self.feat_dim, self.n_offsets),
            ScaledTanh(self.geovalue_mul)
        ).cuda()
        torch.nn.init.zeros_(self.mlp_geovalue[-2].weight.data)
        torch.nn.init.constant_(self.mlp_geovalue[-2].bias.data, self.inverse_geovalue_activation(inverse_footprint_activation(0.01)))
        
        self.mlp_verticesAB = nn.Sequential(
            nn.Linear(self.feat_dim, self.feat_dim),
            nn.ReLU(True),
            nn.Linear(self.feat_dim, 6*self.n_offsets),
            nn.Tanh()
        ).cuda()
        torch.nn.init.uniform_(self.mlp_verticesAB[-2].bias.data, -1., 1.)
        
        self.mlp_color = nn.Sequential(
            nn.Linear(self.feat_dim+self.appearance_dim, self.feat_dim),
            nn.ReLU(True),
            nn.Linear(self.feat_dim, 3*self.n_offsets),
            nn.Sigmoid()
        ).cuda()

        # Sky Box
        self.sky_res = dataset.sky_res
        self.sky_sphere_radius = dataset.sky_sphere_radius
        self.sky_feature_map = torch.nn.Parameter(torch.zeros(1, self.feat_dim, self.sky_res, self.sky_res * 2).float().cuda())
        self.mlp_sky = nn.Sequential(
            nn.Linear(self.feat_dim+self.appearance_dim, self.feat_dim),
            nn.Softplus(),
            nn.Linear(self.feat_dim, self.feat_dim), 
            nn.Softplus(), 
            nn.Linear(self.feat_dim, self.feat_dim), 
            nn.Softplus(), 
            nn.Linear(self.feat_dim, 3),
            nn.Sigmoid()
        ).cuda()
        torch.nn.init.zeros_(self.mlp_sky[-2].weight.data)
        torch.nn.init.constant_(self.mlp_sky[-2].bias.data, 4.6)

    def eval(self):
        self.mlp_geovalue.eval()
        self.mlp_verticesAB.eval()
        self.mlp_color.eval()
        self.mlp_sky.eval()
        if self.appearance_dim > 0:
            self.embedding_appearance.eval()

    def train(self):
        self.mlp_geovalue.train()
        self.mlp_verticesAB.train()
        self.mlp_color.train()
        self.mlp_sky.train()
        if self.appearance_dim > 0:
            self.embedding_appearance.train()

    def capture(self):
        return (
            self._anchor,
            self._level,
            self._offset,
            self._scaling, 
            self._local,
            self.sky_feature_map, 
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._anchor, 
        self._level,
        self._offset,
        self._scaling, 
        self._local,
        self.sky_feature_map, 
        denom,
        opt_dict, 
        self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_appearance(self):
        return self.embedding_appearance

    @property
    def get_anchor(self):
        return self._anchor
    
    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_level(self):
        return self._level
    
    @property
    def get_extra_level(self):
        return self._extra_level
    
    @property
    def get_anchor_feat(self):
        return self._anchor_feat
    
    @property
    def get_geovalue_mlp(self):
        return self.mlp_geovalue   

    @property
    def get_verticesAB_mlp(self):
        return self.mlp_verticesAB
    
    @property
    def get_color_mlp(self):
        return self.mlp_color
    
    def set_appearance(self, num_cameras):
        if self.appearance_dim > 0:
            self.embedding_appearance = Embedding(num_cameras, self.appearance_dim).cuda()

    def set_coarse_interval(self, coarse_iter, coarse_factor):
        self.coarse_intervals = []
        num_level = self.levels - 1 - self.init_level
        if num_level > 0:
            q = 1/coarse_factor
            a1 = coarse_iter*(1-q)/(1-q**num_level)
            temp_interval = 0
            for i in range(num_level):
                interval = a1 * q ** i + temp_interval
                temp_interval = interval
                self.coarse_intervals.append(interval)

    def set_level(self, points, cameras, scales, dist_ratio=0.95, init_level=-1, levels=-1):
        all_dist = torch.tensor([]).cuda()
        self.cam_infos = torch.empty(0, 4).float().cuda()
        for scale in scales:
            for cam in cameras[scale]:
                cam_center = cam.camera_center
                cam_info = torch.tensor([cam_center[0], cam_center[1], cam_center[2], scale]).float().cuda()
                self.cam_infos = torch.cat((self.cam_infos, cam_info.unsqueeze(dim=0)), dim=0)
                dist = torch.sqrt(torch.sum((points - cam_center)**2, dim=1))
                dist_max = torch.quantile(dist, dist_ratio)
                dist_min = torch.quantile(dist, 1 - dist_ratio)
                new_dist = torch.tensor([dist_min, dist_max]).float().cuda()
                new_dist = new_dist * scale
                all_dist = torch.cat((all_dist, new_dist), dim=0)
        dist_max = torch.quantile(all_dist, dist_ratio)
        dist_min = torch.quantile(all_dist, 1 - dist_ratio)
        self.standard_dist = dist_max
        if levels == -1:
            self.levels = torch.round(torch.log2(dist_max/dist_min)/math.log2(self.fork)).int().item() + 1
        else:
            self.levels = levels
        if init_level == -1:
            self.init_level = int(self.levels/2)
        else:
            self.init_level = init_level
            
    def octree_sample(self, data, init_pos):
        torch.cuda.synchronize(); t0 = time.time()
        self.positions = torch.empty(0, 3).float().cuda()
        self._level = torch.empty(0).int().cuda() 
        for cur_level in range(self.levels):
            cur_size = self.voxel_size/(float(self.fork) ** cur_level)
            new_positions = torch.unique(torch.round((data - init_pos) / cur_size), dim=0) * cur_size + init_pos
            new_level = torch.ones(new_positions.shape[0], dtype=torch.int, device="cuda") * cur_level
            self.positions = torch.concat((self.positions, new_positions), dim=0)
            self._level = torch.concat((self._level, new_level), dim=0)
        torch.cuda.synchronize(); t1 = time.time()
        time_diff = t1 - t0
        print(f"Building octree time: {int(time_diff // 60)} min {time_diff % 60} sec")

    def create_from_pcd(self, points, coordinate_scaling, logger=None):
        self.spatial_lr_scale = 10.
        points = points * coordinate_scaling

        # if len(points) > 200_000:
        #     print(f"Downsample Points ({len(points)}) to 200000...")
        #     points = points[np.random.choice(len(points), 200_000, replace=False)]

        box_min = torch.min(points)*self.extend
        box_max = torch.max(points)*self.extend
        box_d = box_max - box_min
        if self.base_layer < 0:
            default_voxel_size = 0.02
            self.base_layer = torch.round(torch.log2(box_d/default_voxel_size)).int().item()-(self.levels//2)+1
        self.voxel_size = box_d/(float(self.fork) ** self.base_layer)
        self.init_pos = torch.tensor([box_min, box_min, box_min]).float().cuda()
        self.octree_sample(points, self.init_pos)

        if self.visible_threshold < 0:
            self.visible_threshold = 0.0
            self.positions, self._level, self.visible_threshold, _ = self.weed_out(self.positions, self._level)
        self.positions, self._level, _, _ = self.weed_out(self.positions, self._level)

        print(f'Branches of Tree: {self.fork}')
        print(f'Base Layer of Tree: {self.base_layer}')
        print(f'Visible Threshold: {self.visible_threshold}')
        print(f'Appearance Embedding Dimension: {self.appearance_dim}') 
        print(f'LOD Levels: {self.levels}')
        print(f'Initial Levels: {self.init_level}')
        print(f'Initial Voxel Number: {self.positions.shape[0]}')
        print(f'Min Voxel Size: {self.voxel_size/(2.0 ** (self.levels - 1))}')
        print(f'Max Voxel Size: {self.voxel_size}')
        logger.info(f'Branches of Tree: {self.fork}')
        logger.info(f'Base Layer of Tree: {self.base_layer}')
        logger.info(f'Visible Threshold: {self.visible_threshold}')
        logger.info(f'Appearance Embedding Dimension: {self.appearance_dim}')
        logger.info(f'LOD Levels: {self.levels}')
        logger.info(f'Initial Levels: {self.init_level}')
        logger.info(f'Initial Voxel Number: {self.positions.shape[0]}')
        logger.info(f'Min Voxel Size: {self.voxel_size/(2.0 ** (self.levels - 1))}')
        logger.info(f'Max Voxel Size: {self.voxel_size}')

        offsets = torch.zeros((self.positions.shape[0], self.n_offsets, 3)).float().cuda()
        anchors_feat = torch.zeros((self.positions.shape[0], self.feat_dim)).float().cuda()

        dist2 = torch.clamp_min(distCUDA2(self.positions).float().cuda(), 0.0000001)
        dist2 = torch.sqrt(dist2)
        scales = self.inverse_scaling_activation(dist2)[...,None].repeat(1, 6)

        self._anchor = nn.Parameter(self.positions.requires_grad_(True))
        self._offset = nn.Parameter(offsets.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._anchor_feat = nn.Parameter(anchors_feat.requires_grad_(True))
        self._level = self._level.unsqueeze(dim=1)
        self._extra_level = torch.zeros(self._anchor.shape[0], dtype=torch.float, device="cuda")
        self._anchor_mask = torch.ones(self._anchor.shape[0], dtype=torch.bool, device="cuda")

    def map_to_int_level(self, pred_level, cur_level):
        if self.dist2level=='floor':
            int_level = torch.floor(pred_level).int()
            int_level = torch.clamp(int_level, min=0, max=cur_level)
        elif self.dist2level=='round':
            int_level = torch.round(pred_level).int()
            int_level = torch.clamp(int_level, min=0, max=cur_level)
        elif self.dist2level=='ceil':
            int_level = torch.ceil(pred_level).int()
            int_level = torch.clamp(int_level, min=0, max=cur_level)
        elif self.dist2level=='progressive':
            pred_level = torch.clamp(pred_level+1.0, min=0.9999, max=cur_level + 0.9999)
            int_level = torch.floor(pred_level).int()
            self._prog_ratio = torch.frac(pred_level).unsqueeze(dim=1)
            self.transition_mask = (self._level.squeeze(dim=1) == int_level)
        else:
            raise ValueError(f"Unknown dist2level: {self.dist2level}")
        
        return int_level

    def weed_out(self, anchor_positions, anchor_levels):
        visible_count = torch.zeros(anchor_positions.shape[0], dtype=torch.int, device="cuda")
        for cam in self.cam_infos:
            cam_center, scale = cam[:3], cam[3]
            dist = torch.sqrt(torch.sum((anchor_positions - cam_center)**2, dim=1)) * scale
            pred_level = torch.log2(self.standard_dist/dist)/math.log2(self.fork)   
            int_level = self.map_to_int_level(pred_level, self.levels - 1)
            visible_count += (anchor_levels <= int_level).int()
        visible_count = visible_count/len(self.cam_infos)
        weed_mask = (visible_count > self.visible_threshold)
        mean_visible = torch.mean(visible_count)
        return anchor_positions[weed_mask], anchor_levels[weed_mask], mean_visible, weed_mask

    def set_anchor_mask(self, cam_center, iteration, resolution_scale):
        anchor_pos = self._anchor + (self.voxel_size/2) / (float(self.fork) ** self._level)
        dist = torch.sqrt(torch.sum((anchor_pos - cam_center)**2, dim=1)) * resolution_scale
        pred_level = torch.log2(self.standard_dist/dist)/math.log2(self.fork) + self._extra_level
        
        is_training = self.get_color_mlp.training
        if self.progressive and is_training:
            coarse_index = np.searchsorted(self.coarse_intervals, iteration) + 1 + self.init_level
        else:
            coarse_index = self.levels

        int_level = self.map_to_int_level(pred_level, coarse_index - 1)
        self._anchor_mask = (self._level.squeeze(dim=1) <= int_level)

    def set_anchor_mask_perlevel(self, cam_center, resolution_scale, cur_level):
        anchor_pos = self._anchor + (self.voxel_size/2) / (float(self.fork) ** self._level)
        dist = torch.sqrt(torch.sum((anchor_pos - cam_center)**2, dim=1)) * resolution_scale
        pred_level = torch.log2(self.standard_dist/dist)/math.log2(self.fork) + self._extra_level
        int_level = self.map_to_int_level(pred_level, cur_level)
        self._anchor_mask = (self._level.squeeze(dim=1) <= int_level)

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense

        self.opacity_accum = torch.zeros((self.get_anchor.shape[0], 1), device="cuda")

        self.offset_error_accum = torch.zeros((self.get_anchor.shape[0]*self.n_offsets, 1), device="cuda")
        self.offset_denom = torch.zeros((self.get_anchor.shape[0]*self.n_offsets, 1), device="cuda")
        self.anchor_demon = torch.zeros((self.get_anchor.shape[0], 1), device="cuda")
        self.anchor_count = torch.zeros((self.get_anchor.shape[0], 1), device="cuda")
        self.anchor_weight = torch.zeros((self.get_anchor.shape[0], 1), device="cuda")
        
        l = [
            {'params': [self._anchor], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "anchor"},
            {'params': [self._offset], 'lr': training_args.offset_lr_init * self.spatial_lr_scale, "name": "offset"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"}, 
            {'params': [self._anchor_feat], 'lr': training_args.feature_lr, "name": "anchor_feat"},
            {'params': [self.sky_feature_map], 'lr': training_args.feature_lr, "name": "sky_feature_map"},
            {'params': self.mlp_geovalue.parameters(), 'lr': training_args.mlp_geovalue_lr_init, "name": "mlp_geovalue"},
            {'params': self.mlp_verticesAB.parameters(), 'lr': training_args.mlp_verticesAB_lr_init, "name": "mlp_verticesAB"},
            {'params': chain(self.mlp_color.parameters(), self.mlp_sky.parameters()), 'lr': training_args.mlp_color_lr_init, "name": "mlp_color"},

        ]
        if self.appearance_dim > 0:
            l.append({'params': self.embedding_appearance.parameters(), 'lr': training_args.appearance_lr_init, "name": "embedding_appearance"})

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.anchor_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
        self.offset_scheduler_args = get_expon_lr_func(lr_init=training_args.offset_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.offset_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.offset_lr_delay_mult,
                                                    max_steps=training_args.offset_lr_max_steps)
        
        self.mlp_geovalue_scheduler_args = get_expon_lr_func(lr_init=training_args.mlp_geovalue_lr_init,
                                                    lr_final=training_args.mlp_geovalue_lr_final,
                                                    lr_delay_mult=training_args.mlp_geovalue_lr_delay_mult,
                                                    max_steps=training_args.mlp_geovalue_lr_max_steps)
        
        self.mlp_verticesAB_scheduler_args = get_expon_lr_func(lr_init=training_args.mlp_verticesAB_lr_init,
                                                    lr_final=training_args.mlp_verticesAB_lr_final,
                                                    lr_delay_mult=training_args.mlp_verticesAB_lr_delay_mult,
                                                    max_steps=training_args.mlp_verticesAB_lr_max_steps)
        
        self.mlp_color_scheduler_args = get_expon_lr_func(lr_init=training_args.mlp_color_lr_init,
                                                    lr_final=training_args.mlp_color_lr_final,
                                                    lr_delay_mult=training_args.mlp_color_lr_delay_mult,
                                                    max_steps=training_args.mlp_color_lr_max_steps)
        
        if self.appearance_dim > 0:
            self.appearance_scheduler_args = get_expon_lr_func(lr_init=training_args.appearance_lr_init,
                                                        lr_final=training_args.appearance_lr_final,
                                                        lr_delay_mult=training_args.appearance_lr_delay_mult,
                                                        max_steps=training_args.appearance_lr_max_steps)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "offset":
                lr = self.offset_scheduler_args(iteration)
                param_group['lr'] = lr
            if param_group["name"] == "anchor":
                lr = self.anchor_scheduler_args(iteration)
                param_group['lr'] = lr
            if param_group["name"] == "mlp_geovalue":
                lr = self.mlp_geovalue_scheduler_args(iteration)
                param_group['lr'] = lr
            if param_group["name"] == "mlp_verticesAB":
                lr = self.mlp_verticesAB_scheduler_args(iteration)
                param_group['lr'] = lr
            if param_group["name"] == "mlp_color":
                lr = self.mlp_color_scheduler_args(iteration)
                param_group['lr'] = lr
            if self.appearance_dim > 0 and param_group["name"] == "embedding_appearance":
                lr = self.appearance_scheduler_args(iteration)
                param_group['lr'] = lr
            
    def construct_list_of_attributes(self):
        l = []
        l.append('x')
        l.append('y')
        l.append('z')
        l.append('level')
        l.append('extra_level')
        l.append('info')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._offset.shape[1]*self._offset.shape[2]):
            l.append('f_offset_{}'.format(i))
        for i in range(self._anchor_feat.shape[1]):
            l.append('f_anchor_feat_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        anchor = self._anchor.detach().cpu().numpy()
        levels = self._level.detach().cpu().numpy()
        extra_levels = self._extra_level.unsqueeze(dim=1).detach().cpu().numpy()
        infos = np.zeros_like(levels, dtype=np.float32)
        infos[0, 0] = self.voxel_size
        infos[1, 0] = self.standard_dist

        anchor_feats = self._anchor_feat.detach().cpu().numpy()
        scales = self._scaling.detach().cpu().numpy()
        offsets = self._offset.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(anchor.shape[0], dtype=dtype_full)
        attributes = np.concatenate((anchor, levels, extra_levels, infos, scales, offsets, anchor_feats), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def plot_levels(self):
        for level in range(self.levels):
            level_mask = (self._level == level).squeeze(dim=1)
            print(f'Level {level}: {torch.sum(level_mask).item()}, Ratio: {torch.sum(level_mask).item()/self._level.shape[0]}')

    def load_ply_sparse_gaussian(self, path):
        plydata = PlyData.read(path)

        anchor = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1).astype(np.float32)
        
        levels = np.asarray(plydata.elements[0]["level"])[... ,np.newaxis].astype(np.int_)
        extra_levels = np.asarray(plydata.elements[0]["extra_level"])[... ,np.newaxis].astype(np.float32)
        self.voxel_size = torch.tensor(plydata.elements[0]["info"][0]).float()
        self.standard_dist = torch.tensor(plydata.elements[0]["info"][1]).float()

        # anchor_feat
        anchor_feat_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_anchor_feat")]
        anchor_feat_names = sorted(anchor_feat_names, key = lambda x: int(x.split('_')[-1]))
        anchor_feats = np.zeros((anchor.shape[0], len(anchor_feat_names)))
        for idx, attr_name in enumerate(anchor_feat_names):
            anchor_feats[:, idx] = np.asarray(plydata.elements[0][attr_name]).astype(np.float32)
        
        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((anchor.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name]).astype(np.float32)

        offset_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_offset")]
        offset_names = sorted(offset_names, key = lambda x: int(x.split('_')[-1]))
        offsets = np.zeros((anchor.shape[0], len(offset_names)))
        for idx, attr_name in enumerate(offset_names):
            offsets[:, idx] = np.asarray(plydata.elements[0][attr_name]).astype(np.float32)
        offsets = offsets.reshape((offsets.shape[0], 3, -1))
        
        self._anchor_feat = nn.Parameter(torch.tensor(anchor_feats, dtype=torch.float, device="cuda").requires_grad_(True))
        self._level = torch.tensor(levels, dtype=torch.int, device="cuda")
        self._extra_level = torch.tensor(extra_levels, dtype=torch.float, device="cuda").squeeze(dim=1)
        self._offset = nn.Parameter(torch.tensor(offsets, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._anchor = nn.Parameter(torch.tensor(anchor, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._anchor_mask = torch.ones(self._anchor.shape[0], dtype=torch.bool, device="cuda")
        self.levels = torch.max(self._level) - torch.min(self._level) + 1

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors


    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if  'mlp' in group['name'] or \
                'feat_base' in group['name'] or \
                'embedding' in group['name'] or \
                'sky' in group['name']:
                continue
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    # statis grad information to guide liftting. 
    def training_statis(self, viewspace_point_tensor, geovalue, update_filter, offset_selection_mask, anchor_visible_mask):
        # update opacity stats
        temp_opacity = footprint_activation(geovalue.clamp_min(0.)).clone().view(-1).detach()
        temp_opacity = temp_opacity.view([-1, self.n_offsets])
        self.opacity_accum[anchor_visible_mask] += temp_opacity.sum(dim=1, keepdim=True)
        
        # update anchor visiting statis
        self.anchor_demon[anchor_visible_mask] += 1

        # update neural gaussian statis
        anchor_visible_mask = anchor_visible_mask.unsqueeze(dim=1).repeat([1, self.n_offsets]).view(-1)
        combined_mask = torch.zeros_like(self.offset_error_accum, dtype=torch.bool).squeeze(dim=1)
        combined_mask[anchor_visible_mask] = offset_selection_mask
        temp_mask = combined_mask.clone()
        combined_mask[temp_mask] = update_filter
        
        error = viewspace_point_tensor.grad[update_filter,:1]
        # self.offset_error_accum[combined_mask] += error
        self.offset_error_accum[combined_mask] = torch.maximum(self.offset_error_accum[combined_mask], error)
        self.offset_denom[combined_mask] += 1
        
    def _prune_anchor_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if  'mlp' in group['name'] or \
                'feat_base' in group['name'] or \
                'embedding' in group['name'] or \
                'sky' in group['name']:
                continue

            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
            
        return optimizable_tensors

    def prune_anchor(self,mask):
        valid_points_mask = ~mask

        optimizable_tensors = self._prune_anchor_optimizer(valid_points_mask)

        self._anchor = optimizable_tensors["anchor"]
        self._offset = optimizable_tensors["offset"]
        self._scaling = optimizable_tensors["scaling"]
        self._anchor_feat = optimizable_tensors["anchor_feat"]
        self._level = self._level[valid_points_mask]
        self._extra_level = self._extra_level[valid_points_mask]
    
    def get_remove_duplicates(self, grid_coords, selected_grid_coords_unique, use_chunk = True):
        if use_chunk:
            chunk_size = 4096
            max_iters = grid_coords.shape[0] // chunk_size + (1 if grid_coords.shape[0] % chunk_size != 0 else 0)
            remove_duplicates_list = []
            for i in range(max_iters):
                cur_remove_duplicates = (selected_grid_coords_unique.unsqueeze(1) == grid_coords[i*chunk_size:(i+1)*chunk_size, :]).all(-1).any(-1).view(-1)
                remove_duplicates_list.append(cur_remove_duplicates)
            remove_duplicates = reduce(torch.logical_or, remove_duplicates_list)
        else:
            remove_duplicates = (selected_grid_coords_unique.unsqueeze(1) == grid_coords).all(-1).any(-1).view(-1)
        return remove_duplicates
    
    def anchor_growing(self, iteration, errors, threshold, update_ratio, extra_ratio, extra_up, offset_mask):
        init_length = self.get_anchor.shape[0]
        errors[~offset_mask] = 0.0
        anchor_errors = torch.sum(errors.reshape(-1, self.n_offsets), dim=-1) / (torch.sum(offset_mask.reshape(-1, self.n_offsets), dim=-1) + 1e-6)
        for cur_level in range(self.levels):
            update_value = self.fork ** update_ratio
            level_mask = (self.get_level == cur_level).squeeze(dim=1)
            level_ds_mask = (self.get_level == cur_level + 1).squeeze(dim=1)
            if torch.sum(level_mask) == 0:
                continue
            cur_size = self.voxel_size / (float(self.fork) ** cur_level)
            ds_size = cur_size / self.fork
            # update threshold
            cur_threshold = threshold * (update_value ** cur_level)
            ds_threshold = cur_threshold * update_value
            extra_threshold = cur_threshold * extra_ratio
            # mask from grad threshold
            candidate_mask = (errors >= cur_threshold) & (errors < ds_threshold)
            candidate_ds_mask = (errors >= ds_threshold)
            candidate_extra_mask = (anchor_errors >= extra_threshold)

            length_inc = self.get_anchor.shape[0] - init_length
            if length_inc > 0 :
                candidate_mask = torch.cat([candidate_mask, torch.zeros(length_inc * self.n_offsets, dtype=torch.bool, device='cuda')], dim=0)
                candidate_ds_mask = torch.cat([candidate_ds_mask, torch.zeros(length_inc * self.n_offsets, dtype=torch.bool, device='cuda')], dim=0)
                candidate_extra_mask = torch.cat([candidate_extra_mask, torch.zeros(length_inc, dtype=torch.bool, device='cuda')], dim=0)   
            
            repeated_mask = repeat(level_mask, 'n -> (n k)', k=self.n_offsets)
            candidate_mask = torch.logical_and(candidate_mask, repeated_mask)
            candidate_ds_mask = torch.logical_and(candidate_ds_mask, repeated_mask)
            if ~self.progressive or iteration > self.coarse_intervals[-1]:
                self._extra_level += extra_up * candidate_extra_mask.float()    

            all_xyz = self.get_anchor.unsqueeze(dim=1) + self._offset * self.get_scaling[:,:3].unsqueeze(dim=1)

            grid_coords = torch.round((self.get_anchor[level_mask]-self.init_pos)/cur_size).int()
            selected_xyz = all_xyz.view([-1, 3])[candidate_mask]
            selected_grid_coords = torch.round((selected_xyz-self.init_pos)/cur_size).int()
            selected_grid_coords_unique, inverse_indices = torch.unique(selected_grid_coords, return_inverse=True, dim=0)
            if selected_grid_coords_unique.shape[0] > 0 and grid_coords.shape[0] > 0:
                remove_duplicates = self.get_remove_duplicates(grid_coords, selected_grid_coords_unique)
                remove_duplicates = ~remove_duplicates
                candidate_anchor = selected_grid_coords_unique[remove_duplicates]*cur_size+self.init_pos
                new_level = torch.ones(candidate_anchor.shape[0], dtype=torch.int, device='cuda') * cur_level
                candidate_anchor, new_level, _, weed_mask = self.weed_out(candidate_anchor, new_level)
                remove_duplicates_clone = remove_duplicates.clone()
                remove_duplicates[remove_duplicates_clone] = weed_mask
            else:
                candidate_anchor = torch.zeros([0, 3], dtype=torch.float, device='cuda')
                remove_duplicates = torch.ones([0], dtype=torch.bool, device='cuda')
                new_level = torch.zeros([0], dtype=torch.int, device='cuda')

            if (~self.progressive or iteration > self.coarse_intervals[-1]) and cur_level < self.levels - 1:
                grid_coords_ds = torch.round((self.get_anchor[level_ds_mask]-self.init_pos)/ds_size).int()
                selected_xyz_ds = all_xyz.view([-1, 3])[candidate_ds_mask]
                selected_grid_coords_ds = torch.round((selected_xyz_ds-self.init_pos)/ds_size).int()
                selected_grid_coords_unique_ds, inverse_indices_ds = torch.unique(selected_grid_coords_ds, return_inverse=True, dim=0)
                if selected_grid_coords_unique_ds.shape[0] > 0 and grid_coords_ds.shape[0] > 0:
                    remove_duplicates_ds = self.get_remove_duplicates(grid_coords_ds, selected_grid_coords_unique_ds)
                    remove_duplicates_ds = ~remove_duplicates_ds
                    candidate_anchor_ds = selected_grid_coords_unique_ds[remove_duplicates_ds]*ds_size+self.init_pos
                    new_level_ds = torch.ones(candidate_anchor_ds.shape[0], dtype=torch.int, device='cuda') * (cur_level + 1)
                    candidate_anchor_ds, new_level_ds, _, weed_ds_mask = self.weed_out(candidate_anchor_ds, new_level_ds)
                    remove_duplicates_ds_clone = remove_duplicates_ds.clone()
                    remove_duplicates_ds[remove_duplicates_ds_clone] = weed_ds_mask
                else:
                    candidate_anchor_ds = torch.zeros([0, 3], dtype=torch.float, device='cuda')
                    remove_duplicates_ds = torch.ones([0], dtype=torch.bool, device='cuda')
                    new_level_ds = torch.zeros([0], dtype=torch.int, device='cuda')
            else:
                candidate_anchor_ds = torch.zeros([0, 3], dtype=torch.float, device='cuda')
                remove_duplicates_ds = torch.ones([0], dtype=torch.bool, device='cuda')
                new_level_ds = torch.zeros([0], dtype=torch.int, device='cuda')

            if candidate_anchor.shape[0] + candidate_anchor_ds.shape[0] > 0:
                
                new_anchor = torch.cat([candidate_anchor, candidate_anchor_ds], dim=0)
                new_level = torch.cat([new_level, new_level_ds]).unsqueeze(dim=1).float().cuda()
                
                new_feat = self._anchor_feat.unsqueeze(dim=1).repeat([1, self.n_offsets, 1]).view([-1, self.feat_dim])[candidate_mask]
                new_feat = scatter_max(new_feat, inverse_indices.unsqueeze(1).expand(-1, new_feat.size(1)), dim=0)[0][remove_duplicates]
                new_feat_ds = torch.zeros([candidate_anchor_ds.shape[0], self.feat_dim], dtype=torch.float, device='cuda')
                new_feat = torch.cat([new_feat, new_feat_ds], dim=0)

                new_scaling = torch.ones_like(candidate_anchor).repeat([1,2]).float().cuda()*cur_size # *0.05
                new_scaling_ds = torch.ones_like(candidate_anchor_ds).repeat([1,2]).float().cuda()*ds_size # *0.05
                new_scaling = torch.cat([new_scaling, new_scaling_ds], dim=0)
                new_scaling = self.inverse_scaling_activation(new_scaling)
                
                new_offsets = torch.zeros_like(candidate_anchor).unsqueeze(dim=1).repeat([1,self.n_offsets,1]).float().cuda()
                new_offsets_ds = torch.zeros_like(candidate_anchor_ds).unsqueeze(dim=1).repeat([1,self.n_offsets,1]).float().cuda()
                new_offsets = torch.cat([new_offsets, new_offsets_ds], dim=0)

                new_extra_level = torch.zeros(candidate_anchor.shape[0], dtype=torch.float, device='cuda')
                new_extra_level_ds = torch.zeros(candidate_anchor_ds.shape[0], dtype=torch.float, device='cuda')
                new_extra_level = torch.cat([new_extra_level, new_extra_level_ds])
                
                d = {
                    "anchor": new_anchor,
                    "scaling": new_scaling,
                    "anchor_feat": new_feat,
                    "offset": new_offsets,
                }   

                self.anchor_demon = torch.cat([self.anchor_demon, torch.zeros([candidate_anchor.shape[0] + candidate_anchor_ds.shape[0], 1], device='cuda').float()], dim=0)

                self.anchor_count = torch.cat([self.anchor_count, torch.ones([candidate_anchor.shape[0] + candidate_anchor_ds.shape[0], 1], device='cuda').float()], dim=0)

                self.anchor_weight = torch.cat([self.anchor_weight, torch.ones([candidate_anchor.shape[0] + candidate_anchor_ds.shape[0], 1], device='cuda').float()], dim=0)

                self.opacity_accum = torch.cat([self.opacity_accum, torch.zeros([candidate_anchor.shape[0] + candidate_anchor_ds.shape[0], 1], device='cuda').float()], dim=0)

                torch.cuda.empty_cache()
                
                optimizable_tensors = self.cat_tensors_to_optimizer(d)
                self._anchor = optimizable_tensors["anchor"]
                self._scaling = optimizable_tensors["scaling"]
                self._anchor_feat = optimizable_tensors["anchor_feat"]
                self._offset = optimizable_tensors["offset"]
                self._level = torch.cat([self._level, new_level], dim=0)
                self._extra_level = torch.cat([self._extra_level, new_extra_level], dim=0)

    def adjust_anchor(self, iteration, check_interval=100, success_threshold=0.8, error_threshold=0.1, max_percent=0.1, densify_max_primitives=2e6, update_ratio=0.5, extra_ratio=4.0, extra_up=0.25, min_opacity=0.05):
        # # adding anchors
        errors = self.offset_error_accum.squeeze() # (self.offset_error_accum / self.offset_denom).squeeze() # [N*k, 1]
        errors[errors.isnan()] = 0.0
        offset_mask = (self.offset_denom > check_interval*success_threshold*0.5).squeeze(dim=1)
        anchor_errors = torch.sum(errors.reshape(-1, self.n_offsets), dim=-1) / (torch.sum(offset_mask.reshape(-1, self.n_offsets), dim=-1) + 1e-6)

        sorted_errors = torch.sort(anchor_errors).values
        error_threshold = max(torch.quantile(sorted_errors, 1 - max_percent).item(), sorted_errors[int(min(max(-densify_max_primitives+len(sorted_errors), -len(sorted_errors)), -1))], error_threshold)
        print(f"Densify with threshold {error_threshold} and budget {densify_max_primitives - len(self.get_anchor)} ...")

        self.anchor_growing(iteration, errors, error_threshold, update_ratio, extra_ratio, extra_up, offset_mask)
        
        # update offset_denom
        self.offset_denom[offset_mask] = 0
        padding_offset_demon = torch.zeros([self.get_anchor.shape[0]*self.n_offsets - self.offset_denom.shape[0], 1],
                                           dtype=torch.int32, 
                                           device=self.offset_denom.device)
        self.offset_denom = torch.cat([self.offset_denom, padding_offset_demon], dim=0)

        self.offset_error_accum[offset_mask] = 0
        padding_offset_error_accum = torch.zeros([self.get_anchor.shape[0]*self.n_offsets - self.offset_error_accum.shape[0], 1],
                                           dtype=torch.int32, 
                                           device=self.offset_error_accum.device)
        self.offset_error_accum = torch.cat([self.offset_error_accum, padding_offset_error_accum], dim=0)
        self.remove_anchor(min_opacity, check_interval, success_threshold)
    
    def prune_by_mask(self, prune_mask):
        # update offset_denom
        offset_denom = self.offset_denom.view([-1, self.n_offsets])[~prune_mask]
        offset_denom = offset_denom.view([-1, 1])
        del self.offset_denom
        self.offset_denom = offset_denom

        offset_error_accum = self.offset_error_accum.view([-1, self.n_offsets])[~prune_mask]
        offset_error_accum = offset_error_accum.view([-1, 1])
        del self.offset_error_accum
        self.offset_error_accum = offset_error_accum
        
        temp_opacity_accum = self.opacity_accum[~prune_mask]
        del self.opacity_accum
        self.opacity_accum = temp_opacity_accum

        temp_anchor_demon = self.anchor_demon[~prune_mask]
        del self.anchor_demon
        self.anchor_demon = temp_anchor_demon

        temp_anchor_count = self.anchor_count[~prune_mask]
        del self.anchor_count
        self.anchor_count = temp_anchor_count

        self.anchor_weight = self.anchor_weight[~prune_mask]

        if prune_mask.shape[0] > 0:
            self.prune_anchor(prune_mask)
    
    def prune_low_weight(self):
        prune_mask = (self.anchor_weight < 0.01).squeeze(dim=1)
        print(f"Prune {prune_mask.sum().item()}/{len(prune_mask)} low weight.")

        self.prune_by_mask(prune_mask)
        
        self.anchor_weight = torch.zeros_like(self.anchor_weight)
    
    def prune_unused(self):
        prune_mask = (self.anchor_count < 1).squeeze(dim=1)
        print(f"Prune {prune_mask.sum().item()}/{len(prune_mask)} unused.")

        self.prune_by_mask(prune_mask)
        
        self.anchor_count = torch.zeros_like(self.anchor_count)
    
    def remove_anchor(self, min_opacity, check_interval, success_threshold):
        # # prune anchors
        prune_mask = (self.opacity_accum < min_opacity*self.anchor_demon).squeeze(dim=1)
        anchors_mask = (self.anchor_demon > check_interval*success_threshold).squeeze(dim=1) # [N, 1]
        prune_mask = torch.logical_and(prune_mask, anchors_mask) # [N] 
        
        # update opacity accum 
        if anchors_mask.sum()>0:
            self.opacity_accum[anchors_mask] = torch.zeros([anchors_mask.sum(), 1], device='cuda').float()
            self.anchor_demon[anchors_mask] = torch.zeros([anchors_mask.sum(), 1], device='cuda').float()
        
        self.prune_by_mask(prune_mask)

    def save_mlp_checkpoints(self, path, mode = 'split'):#split or unite
        mkdir_p(os.path.dirname(path))
        if mode == 'split':
            self.eval()
            torch.save(self.sky_feature_map, os.path.join(path, 'sky_feature_map.pth'))
            geovalue_mlp = torch.jit.trace(self.mlp_geovalue, (torch.rand(1, self.feat_dim).cuda()))
            geovalue_mlp.save(os.path.join(path, 'geovalue_mlp.pt'))
            verticesAB_mlp = torch.jit.trace(self.mlp_verticesAB, (torch.rand(1, self.feat_dim).cuda()))
            verticesAB_mlp.save(os.path.join(path, 'verticesAB_mlp.pt'))
            color_mlp = torch.jit.trace(self.mlp_color, (torch.rand(1, self.feat_dim+self.appearance_dim).cuda()))
            color_mlp.save(os.path.join(path, 'color_mlp.pt'))
            sky_mlp = torch.jit.trace(self.mlp_sky, (torch.rand(1, self.feat_dim + self.appearance_dim).cuda()))
            sky_mlp.save(os.path.join(path, "sky_mlp.pt"))
            if self.appearance_dim > 0:
                emd = torch.jit.trace(self.embedding_appearance, (torch.zeros((1,), dtype=torch.long).cuda()))
                emd.save(os.path.join(path, 'embedding_appearance.pt'))
            self.train()
        elif mode == 'unite':
            param_dict = {}
            param_dict['sky'] = self.sky_feature_map.clone()
            param_dict['geovalue_mlp'] = self.mlp_geovalue.state_dict()
            param_dict['verticesAB_mlp'] = self.mlp_verticesAB.state_dict()
            param_dict['color_mlp'] = self.mlp_color.state_dict()
            param_dict['sky_mlp'] = self.mlp_sky.state_dict()
            if self.appearance_dim > 0:
                param_dict['appearance'] = self.embedding_appearance.state_dict()
            torch.save(param_dict, os.path.join(path, 'checkpoints.pth'))
        else:
            raise NotImplementedError


    def load_mlp_checkpoints(self, path, mode = 'split'):#split or unite
        if mode == 'split':
            self.sky_feature_map = torch.load(os.path.join(path, 'sky_feature_map.pth'))
            self.mlp_geovalue = torch.jit.load(os.path.join(path, 'geovalue_mlp.pt')).cuda()
            self.mlp_verticesAB = torch.jit.load(os.path.join(path, 'verticesAB_mlp.pt')).cuda()
            self.mlp_color = torch.jit.load(os.path.join(path, 'color_mlp.pt')).cuda()
            self.mlp_sky = torch.jit.load(os.path.join(path, 'sky_mlp.pt'))
            if self.appearance_dim > 0:
                self.embedding_appearance = torch.jit.load(os.path.join(path, 'embedding_appearance.pt')).cuda()
        elif mode == 'unite':
            checkpoint = torch.load(os.path.join(path, 'checkpoints.pth'))
            self.sky_feature_map = checkpoint["sky"]
            self.mlp_geovalue.load_state_dict(checkpoint['geovalue_mlp'])
            self.mlp_verticesAB.load_state_dict(checkpoint['verticesAB_mlp'])
            self.mlp_color.load_state_dict(checkpoint['color_mlp'])
            self.mlp_sky.load_state_dict(checkpoint['sky_mlp'])
            if self.appearance_dim > 0:
                self.embedding_appearance.load_state_dict(checkpoint['appearance'])
        else:
            raise NotImplementedError
    
    def generate_sky(self, viewpoint_camera, ape_code=-1):
        if self.appearance_dim > 0:
            if ape_code == -1000:
                appearance = torch.zeros((1, self.appearance_dim)).cuda()
            elif ape_code < 0:
                camera_indicies = torch.ones((1, )).cuda().long() * viewpoint_camera.uid
                appearance = self.get_appearance(camera_indicies)
            else:
                camera_indicies = torch.ones((1, )).cuda().long() * ape_code#[0]
                appearance = self.get_appearance(camera_indicies)
        h, w = viewpoint_camera.image_height, viewpoint_camera.image_width
        sky = torch.ones((h * w, 3)).cuda()
        uv = torch.stack(torch.meshgrid(
            torch.arange(h, dtype=torch.float32) * (1./h) + (0.5/h), 
            torch.arange(w, dtype=torch.float32) * (1./w) + (0.5/w), 
        indexing='ij')).cuda()
        uv = uv.flip(0).reshape(2, -1).transpose(1, 0) # (H * W, 2)
        ray_origins, ray_dirs = construct_rays_by_uv((viewpoint_camera.view_world_transform).T[None, ...], (viewpoint_camera.intrinsics).T[None, ...], uv, unit_dirs=True)
        ray_dirs = -ray_dirs

        # ||o + dl|| = r
        # r^2 = (o_x + d_x l)^2 + (o_y + d_y l)^2 + (o_z + d_z l)^2
        # r^2 = (d_x^2 + d_y^2 + d_z^2)l^2 + 2(o_x d_x + o_y d_y + o_z d_z)l + (o_x^2 + o_y^2 + o_z^2)
        # r^2 = l^2 + 2(o_x d_x + o_y d_y + o_z d_z)l + (o_x^2 + o_y^2 + o_z^2)
        quadratic_eqn_a = 1
        quadratic_eqn_b = 2 * (ray_origins * ray_dirs).sum(dim=-1)
        quadratic_eqn_c = (ray_origins * ray_origins).sum(dim=-1) - self.sky_sphere_radius ** 2

        quadratic_eqn_delta = quadratic_eqn_b ** 2 - 4 * quadratic_eqn_c
        valid_mask = torch.logical_and(quadratic_eqn_delta >= 0, quadratic_eqn_c < 0) # (H * W)
        valid_quadratic_solution = 0.5 * (-quadratic_eqn_b[valid_mask] + torch.sqrt(quadratic_eqn_delta[valid_mask]))
        valid_sphere_pts = ray_origins + ray_dirs[valid_mask] * valid_quadratic_solution[:, None]
        valid_sphere_pts = valid_sphere_pts / self.sky_sphere_radius

        x, y, z = valid_sphere_pts.unbind(dim=-1)
        theta = (2 / np.pi) * torch.atan(x / -z) # (N, ) in [-1, 1]
        phi = (2 * (1 / np.pi) * torch.arccos(y) - 1) # (N, ) in [-1, 1]
        coords = torch.stack([ phi, theta ], dim=-1)[None, :, None, :] # (1, N, 1, 2)
        # print(coords[0, :, 0, :].min(dim=0).values, coords[0, :, 0, :].max(dim=0).values)
        # assert not torch.isnan(coords).any().item()
        feat = torch.nn.functional.grid_sample(self.sky_feature_map, coords, mode='bilinear', align_corners=False).view(-1, len(theta)).permute(1, 0) # (N, F)
        if self.appearance_dim > 0:
            color = self.mlp_sky(torch.cat((feat, appearance.expand(len(feat), -1)), dim=-1)) # (N, 3)
        else:
            color = self.mlp_sky(feat) # (N, 3)
        sky[valid_mask] = color

        return sky.reshape(h, w, 3).permute(2, 0, 1)

    def generate_neural_gaussians(self, viewpoint_camera, visible_mask=None, is_training=False,  ape_code=-1, min_geovalue=0., scaling_modifier=1.):
        ## view frustum filtering for acceleration    
        if visible_mask is None:
            if viewpoint_camera is not None:
                visible_mask = prefilter_voxel(viewpoint_camera, self)
            else:
                visible_mask = torch.ones(len(self.get_anchor), device=self.get_anchor.device).bool()

        anchor = self.get_anchor[visible_mask]
        feat = self.get_anchor_feat[visible_mask]
        grid_offsets = self._offset[visible_mask]
        grid_scaling = self.get_scaling[visible_mask]

        if self.appearance_dim > 0:
            if ape_code == -1000:
                appearance = torch.zeros((len(feat), self.appearance_dim)).cuda()
            elif ape_code < 0:
                camera_indicies = torch.ones_like(feat[:,0], dtype=torch.long, device=feat.device) * viewpoint_camera.uid 
                appearance = self.get_appearance(camera_indicies) 
            else:
                camera_indicies = torch.ones_like(feat[:,0], dtype=torch.long, device=feat.device) * ape_code#[0]
                appearance = self.get_appearance(camera_indicies)
                
        # get offset's geovalue
        neural_geovalue = self.get_geovalue_mlp(feat)
        
        if self.dist2level=="progressive":
            prog = self._prog_ratio[visible_mask]
            transition_mask = self.transition_mask[visible_mask]
            prog[~transition_mask] = 1.0
            neural_geovalue = neural_geovalue * prog

        # geovalue mask generation
        neural_geovalue = neural_geovalue.reshape([-1, 1])
        mask = (neural_geovalue>min_geovalue)
        mask = mask.view(-1)

        # select geovalue 
        geovalue = neural_geovalue[mask]

        # get offset's color
        if self.appearance_dim > 0:
            color = self.get_color_mlp(torch.cat([feat, appearance], dim=1))
        else:
            color = self.get_color_mlp(feat)
        color = color.reshape([anchor.shape[0]*self.n_offsets, 3])# [mask]

        # get offset's vertices
        verticesAB = self.get_verticesAB_mlp(feat)
        verticesAB = verticesAB.reshape([anchor.shape[0]*self.n_offsets, 6]) # [mask]
        verticesC = - verticesAB[:, :3] - verticesAB[:, 3:]
        verticesABC = torch.cat((verticesAB, verticesC), dim=-1)
        
        # offsets
        offsets = grid_offsets.view([-1, 3]) # [mask]
        
        # combine for parallel masking
        concatenated = torch.cat([grid_scaling, anchor], dim=-1)
        concatenated_repeated = repeat(concatenated, 'n (c) -> (n k) (c)', k=self.n_offsets)
        concatenated_all = torch.cat([concatenated_repeated, color, verticesABC, offsets], dim=-1)
        masked = concatenated_all[mask]
        scaling_repeat, repeat_anchor, color, verticesABC, offsets = masked.split([6, 3, 3, 9, 3], dim=-1)
        
        # post-process offsets to get centers for gaussians
        xyz = repeat_anchor + offsets * scaling_repeat[:,:3]
        verticesABC = verticesABC.reshape(-1, 3, 3) * scaling_repeat[:, None, 3:] * scaling_modifier + xyz[:, None, :]

        v0 = verticesABC[:, 1, :] - verticesABC[:, 0, :]
        v1 = verticesABC[:, 2, :] - verticesABC[:, 0, :]
        cross_prod = torch.cross(v0, v1, dim=-1)
        normals = torch.nn.functional.normalize(cross_prod, dim=-1)

        if is_training:
            return xyz, verticesABC, normals, color, geovalue, neural_geovalue, mask, visible_mask
        else:
            return xyz, verticesABC, normals, color, geovalue, visible_mask