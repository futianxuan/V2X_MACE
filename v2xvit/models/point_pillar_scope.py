from numpy import record
import torch.nn as nn

from v2xvit.models.sub_modules.pillar_vfe import PillarVFE
from v2xvit.models.sub_modules.point_pillar_scatter import PointPillarScatter
from v2xvit.models.sub_modules.base_bev_backbone import BaseBEVBackbone
from v2xvit.models.sub_modules.base_bev_backbone_resnet import ResNetBEVBackbone
from v2xvit.models.sub_modules.downsample_conv import DownsampleConv
from v2xvit.models.sub_modules.naive_compress import NaiveCompressor
from v2xvit.models.sub_modules.temporal_late_fusion import LateFusion
from v2xvit.models.sub_modules.temporal_fusion_lstm import TemporalFusion_lstm
import torch
from v2xvit.models.sub_modules.torch_transformation_utils import (
    warp_affine, warp_affine_simple)
from v2xvit.models.mace_modules import CameraBEVEncoder, V2XMACE

def transform_feature(feature_list,matrix_list,downsample_rate,discrete_ratio):
    B = len(feature_list[0])
    _, C, H, W = feature_list[0][0].shape
    new_list =[]
    for i in range(0,len(matrix_list)):
        pairwise_t_matrix = matrix_list[i]
        pairwise_t_matrix = pairwise_t_matrix[:,:,:,[0, 1],:][:,:,:,:,[0, 1, 3]] # [B, L, L, 2, 3]
        pairwise_t_matrix[...,0,1] = pairwise_t_matrix[...,0,1] * H / W
        pairwise_t_matrix[...,1,0] = pairwise_t_matrix[...,1,0] * W / H
        pairwise_t_matrix[...,0,2] = pairwise_t_matrix[...,0,2] / (downsample_rate * discrete_ratio * W) * 2
        pairwise_t_matrix[...,1,2] = pairwise_t_matrix[...,1,2] / (downsample_rate * discrete_ratio * H) * 2
        new_list.append(pairwise_t_matrix)
        
    temporal_list = []
    for b in range(B):
        input = [x[b][0:1,:] for x in feature_list]
        input = torch.cat(input,dim=0)
        
        history_matrix = [m[b,0:1,1:2,:,:] for m in new_list]
        history_matrix = torch.cat(history_matrix[1:],dim=1).squeeze(0)
        history_matrix = torch.cat([new_list[0][b,0,0:1,:,:],history_matrix],dim=0)
        
        history_feature = warp_affine_simple(input,history_matrix,(H,W))
        temporal_list.append(history_feature)
    
    return temporal_list

class PointPillarScope(nn.Module):
    def __init__(self, args):
        super(PointPillarScope, self).__init__()

        # PIllar VFE
        self.pillar_vfe = PillarVFE(args['pillar_vfe'],
                                    num_point_features=4,
                                    voxel_size=args['voxel_size'],
                                    point_cloud_range=args['lidar_range'])
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])
        if 'resnet' in args['base_bev_backbone']:
            self.backbone = ResNetBEVBackbone(args['base_bev_backbone'], 64)
        else:
            self.backbone = BaseBEVBackbone(args['base_bev_backbone'], 64)
            
        # used to downsample the feature map for efficient computation
        self.shrink_flag = False
        if 'shrink_header' in args:
            self.shrink_flag = True
            self.shrink_conv = DownsampleConv(args['shrink_header'])
        self.compression = False

        if args['compression'] > 0:
            self.compression = True
            self.naive_compressor = NaiveCompressor(256, args['compression'])

        self.dcn = False
        if 'dcn' in args:
            self.dcn = True
            self.dcn_net = DCNNet(args['dcn'])

        # V2X-MACE: paper modules can be disabled to reproduce the SCOPE baseline.
        mace_args = args.get('mace', {})
        self.use_mace = mace_args.get('enabled', False)
        if self.use_mace:
            self.fusion_net = None
        else:
            # Lazy import: the original SCOPE path needs its compiled CUDA
            # deformable-attention extension; V2X-MACE does not.
            from v2xvit.models.fuse_modules.scope_attn import SCOPE
            self.fusion_net = SCOPE(args['fusion_args'])
        camera_args = args.get('camera', {})
        self.use_camera = self.use_mace and camera_args.get('enabled', False)
        self.camera_strict = camera_args.get('strict', False)
        if self.use_camera:
            self.camera_encoder = CameraBEVEncoder(
                channels=256,
                heads=camera_args.get('heads', 8),
                blocks=camera_args.get('blocks', 3),
                max_views=camera_args.get('max_views', 8),
                image_tokens=tuple(camera_args.get('image_tokens', [8, 14])),
                query_grid=tuple(camera_args.get('query_grid', [25, 88])),
                dropout=camera_args.get('dropout', 0.0))
        if self.use_mace:
            lidar_range = args['lidar_range']
            dhff_resolution = mace_args.get('bev_resolution', [0.8, 0.8])
            self.mace_bev_resolution = tuple(dhff_resolution)
            self.mace = V2XMACE(
                channels=256,
                anchor_number=args['anchor_number'],
                history=mace_args.get('pffa_history', 2),
                threshold=mace_args.get('ecst_threshold', 0.01),
                heads=mace_args.get('dhff_heads', 8),
                samples=mace_args.get('dhff_samples', 15),
                gmu_kernel=mace_args.get('gmu_kernel', 7),
                window=mace_args.get('local_window', 4),
                origin=(lidar_range[0], lidar_range[1]),
                resolution=tuple(dhff_resolution),
                heights=tuple(mace_args.get('agent_heights', [1.5, 0.0, 1.5])),
                ablation=mace_args.get('ablation', {}))
        self.frame = args['fusion_args']['frame']
        self.discrete_ratio = args['fusion_args']['voxel_size'][0]  # voxel_size[0]=0.4    
        self.downsample_rate = args['fusion_args']['downsample_rate']  # 2/4, downsample rate from original feature map [200, 704]
        if not self.use_mace:
            self.temporal_fusion = TemporalFusion_lstm(args['fusion_args'])
            self.late_fusion = LateFusion(args['fusion_args']['communication'])
        self.multi_scale = args['fusion_args']['multi_scale']

        self.cls_head = nn.Conv2d(128 * 2, args['anchor_number'],
                                  kernel_size=1)
        self.reg_head = nn.Conv2d(128 * 2, 7 * args['anchor_number'],
                                  kernel_size=1)
        # Zero-initialized residual localization head. At initialization
        # it produces exactly zero, preserving the loaded checkpoint output.
        self.high_iou_refine = None
        if self.use_mace and mace_args.get('high_iou_refinement', False):
            refine_channels = int(
                mace_args.get('high_iou_refine_channels', 64))
            self.high_iou_refine = nn.Sequential(
                nn.Conv2d(
                    128 * 2,
                    refine_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False),
                nn.GroupNorm(8, refine_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    refine_channels,
                    7 * args['anchor_number'],
                    kernel_size=1))
            nn.init.zeros_(self.high_iou_refine[-1].weight)
            nn.init.zeros_(self.high_iou_refine[-1].bias)

        if args['backbone_fix']:
            self.backbone_fix()


        self.localization_finetune = bool(
            mace_args.get('localization_finetune', False))

        if self.localization_finetune:
            if self.high_iou_refine is None:
                raise ValueError(
                    'mace.localization_finetune requires '
                    'mace.high_iou_refinement=true')
            self._freeze_for_localization()
    def _freeze_for_localization(self):
        # Freeze the complete epoch checkpoint and train only the new
        # zero-residual localization refinement head.
        for parameter in self.parameters():
            parameter.requires_grad = False

        for parameter in self.high_iou_refine.parameters():
            parameter.requires_grad = True

    def train(self, mode=True):
        super(PointPillarScope, self).train(mode)

        if mode and getattr(self, 'localization_finetune', False):
            for name, module in self.named_children():
                if name != 'high_iou_refine':
                    module.eval()
            self.high_iou_refine.train(True)

        return self

    def backbone_fix(self):
        """
        Fix the parameters of backbone during finetune on timedelay。
        """
        for p in self.pillar_vfe.parameters():
            p.requires_grad = False

        for p in self.scatter.parameters():
            p.requires_grad = False

        for p in self.backbone.parameters():
            p.requires_grad = False

        if self.compression:
            for p in self.naive_compressor.parameters():
                p.requires_grad = False
        if self.shrink_flag:
            for p in self.shrink_conv.parameters():
                p.requires_grad = False

        for p in self.cls_head.parameters():
            p.requires_grad = False
        for p in self.reg_head.parameters():
            p.requires_grad = False
    
    def regroup(self, x, record_len):
        cum_sum_len = torch.cumsum(record_len, dim=0)
        split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
        return split_x

    @staticmethod
    def _replace_ego_lidar_with_camera(nodes, camera_bev, camera_valid):
        """Use camera BEV for the ego branch while keeping collaborator LiDAR."""
        if camera_bev is None or not bool(camera_valid):
            return nodes
        return torch.cat((camera_bev, nodes[1:]), dim=0)

    @staticmethod
    def _align_history_by_agent(current_nodes, current_ids, history_nodes,
                                history_ids):
        """Align a history tensor to current agent order and report validity."""
        rows, valid = [], []
        history_lookup = {str(agent_id): index
                          for index, agent_id in enumerate(history_ids)}
        for index, agent_id in enumerate(current_ids):
            history_index = history_lookup.get(str(agent_id))
            if history_index is None or history_index >= history_nodes.shape[0]:
                rows.append(current_nodes[index:index + 1].detach())
                valid.append(False)
            else:
                rows.append(history_nodes[history_index:history_index + 1])
                valid.append(True)
        return torch.cat(rows, dim=0), torch.tensor(valid,
                                                     device=current_nodes.device,
                                                     dtype=torch.bool)

    def _warp_camera_history_to_current(self, camera_bev, transform):
        """Apply historical-ego to current-ego motion compensation in BEV."""
        if camera_bev is None or transform is None:
            return camera_bev
        identity = torch.eye(4, device=transform.device,
                             dtype=transform.dtype).unsqueeze(0)
        identity = identity.expand(transform.shape[0], -1, -1)
        if bool(torch.allclose(transform, identity, atol=1e-6, rtol=0.0)):
            return camera_bev
        height, width = camera_bev.shape[-2:]
        # x1_to_x2() returns a source-to-destination metric transform.
        # warp_affine() accepts the same direction and performs the inverse
        # sampling transform internally. Convert metre translation to cells.
        matrix = transform[:, [0, 1], :][:, :, [0, 1, 3]].clone().float()
        matrix[:, 0, 2] /= float(self.mace_bev_resolution[0])
        matrix[:, 1, 2] /= float(self.mace_bev_resolution[1])
        warped = warp_affine(camera_bev.float(), matrix, (height, width),
                             align_corners=True)
        return warped.to(camera_bev.dtype)
        

    def forward(self, data_dict_list):
        batch_dict_list = [] 
        feature_list = []  
        feature_2d_list = []  
        matrix_list = []
        regroup_feature_list = []  
        regroup_feature_list_large = []  
        prior_encoding_list = []
        agent_ids_list = []
        camera_bev_list = []
        camera_valid_list = []
        pffa_target_groups = None
        for origin_data in data_dict_list:  
            data_dict = origin_data['ego']
            voxel_features = data_dict['processed_lidar']['voxel_features']
            voxel_coords = data_dict['processed_lidar']['voxel_coords']
            voxel_num_points = data_dict['processed_lidar']['voxel_num_points']
            record_len = data_dict['record_len']

            pairwise_t_matrix = data_dict['pairwise_t_matrix']
            batch_dict = {'voxel_features': voxel_features,
                        'voxel_coords': voxel_coords,
                        'voxel_num_points': voxel_num_points,
                        'record_len': record_len}
            batch_dict = self.pillar_vfe(batch_dict)
            batch_dict = self.scatter(batch_dict)
            batch_dict = self.backbone(batch_dict)
            spatial_features_2d = batch_dict['spatial_features_2d']
            
            # downsample feature to reduce memory
            if self.shrink_flag:
                spatial_features_2d = self.shrink_conv(spatial_features_2d)
            # compressor
            if self.compression:
                spatial_features_2d = self.naive_compressor(spatial_features_2d)
            # dcn
            if self.dcn:
                spatial_features_2d = self.dcn_net(spatial_features_2d)
                
            batch_dict_list.append(batch_dict)
            spatial_features = batch_dict['spatial_features']
            feature_list.append(spatial_features)
            feature_2d_list.append(spatial_features_2d)
            matrix_list.append(pairwise_t_matrix)  
            prior_encoding_list.append(data_dict.get('prior_encoding'))
            regroup_feature_list.append(self.regroup(spatial_features_2d,record_len))  
            regroup_feature_list_large.append(self.regroup(spatial_features,record_len))
            agent_ids_list.append(data_dict.get('agent_ids'))
            if self.use_camera and 'camera_inputs' in data_dict:
                camera_bev = self.camera_encoder(
                    data_dict['camera_inputs'], spatial_features_2d.shape[-2:])
                camera_bev = self._warp_camera_history_to_current(
                    camera_bev, data_dict.get('ego_history_transform'))
                camera_bev_list.append(camera_bev)
                camera_valid_list.append(data_dict.get(
                    'camera_valid', torch.ones(record_len.shape[0],
                                               device=record_len.device,
                                               dtype=torch.bool)))
            else:
                if self.use_camera and self.camera_strict:
                    raise KeyError('camera.enabled is true but camera_inputs are missing')
                camera_bev_list.append(None)
                camera_valid_list.append(None)

            if self.use_mace and len(feature_list) == 1 and \
                    'pffa_target_lidar' in data_dict:
                target_data = data_dict['pffa_target_lidar']
                target_batch = {
                    'voxel_features': target_data['voxel_features'],
                    'voxel_coords': target_data['voxel_coords'],
                    'voxel_num_points': target_data['voxel_num_points'],
                    'record_len': record_len}
                # The future/current feature is a self-supervision target only.
                with torch.no_grad():
                    target_batch = self.pillar_vfe(target_batch)
                    target_batch = self.scatter(target_batch)
                    target_batch = self.backbone(target_batch)
                    target_feature = target_batch['spatial_features_2d']
                    if self.shrink_flag:
                        target_feature = self.shrink_conv(target_feature)
                    if self.compression:
                        target_feature = self.naive_compressor(target_feature)
                    if self.dcn:
                        target_feature = self.dcn_net(target_feature)
                pffa_target_groups = self.regroup(target_feature, record_len)
        
        pairwise_t_matrix = matrix_list[0].clone().detach()  
        if not self.use_mace and self.frame > 0: 
            history_feature = transform_feature(regroup_feature_list_large,matrix_list,self.downsample_rate,self.discrete_ratio)
            history_feature_2d = transform_feature(regroup_feature_list,matrix_list,self.downsample_rate,self.discrete_ratio)
            fusion_list = []
            for b in range(len(history_feature)):
                fusion_list.append(self.temporal_fusion(history_feature_2d[b]))
            temporal_output = torch.cat(fusion_list,dim=0)  # B,C,H,W
            psm_temporal = self.cls_head(temporal_output)
            rm_temporal = self.reg_head(temporal_output)        
        
        spatial_features = feature_list[0]
        spatial_features_2d = feature_2d_list[0]
        batch_dict = batch_dict_list[0]
        record_len = batch_dict['record_len']
        
        
        # These logits also drive ECST.  Keep the small dense heads in FP32 so
        # a finite backbone feature cannot overflow in an FP16 1x1 conv and
        # poison every downstream MACE output.
        # These auxiliary maps only provide a detached ECST confidence signal
        # and logging output; the final fused heads train the shared weights.
        # Avoid retaining an otherwise unused second dense-head graph.
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=False):
                psm_single = self.cls_head(spatial_features_2d.float())
                rm_single = self.reg_head(spatial_features_2d.float())

        if self.use_mace:
            # V2X-MACE: histories are ordered oldest -> newest for recurrent motion.
            current_groups = regroup_feature_list[0]
            history_indices = list(reversed(range(1, len(regroup_feature_list))))
            confidence_groups = self.regroup(psm_single, record_len)
            mace_features, aux_values = [], []
            for b, current_nodes in enumerate(current_groups):
                current_ids = (agent_ids_list[0][b] if agent_ids_list[0] is not None
                               else [str(i) for i in range(current_nodes.shape[0])])
                # The current camera decides the ego modality for the complete
                # MEM sequence.  If it is absent, all frames use ego LiDAR;
                # this prevents camera/LiDAR feature mixing inside the GMU.
                use_camera_for_ego = (
                    camera_bev_list[0] is not None and
                    camera_valid_list[0] is not None and
                    bool(camera_valid_list[0][b]))
                current_nodes = self._replace_ego_lidar_with_camera(
                    current_nodes,
                    None if camera_bev_list[0] is None else camera_bev_list[0][b:b + 1],
                    use_camera_for_ego)
                histories, history_valid = [], []
                for frame_index in history_indices:
                    history_nodes = regroup_feature_list[frame_index][b]
                    history_ids = (agent_ids_list[frame_index][b]
                                   if agent_ids_list[frame_index] is not None
                                   else [str(i) for i in range(history_nodes.shape[0])])
                    history_nodes = self._replace_ego_lidar_with_camera(
                        history_nodes,
                        None if camera_bev_list[frame_index] is None else
                        camera_bev_list[frame_index][b:b + 1],
                        use_camera_for_ego and
                        camera_valid_list[frame_index] is not None and
                        bool(camera_valid_list[frame_index][b]))
                    aligned, valid = self._align_history_by_agent(
                        current_nodes, current_ids, history_nodes, history_ids)
                    if use_camera_for_ego and (
                            camera_valid_list[frame_index] is None or
                            not bool(camera_valid_list[frame_index][b])):
                        # Missing camera history is skipped by MEM instead of
                        # injecting a LiDAR feature into a camera sequence.
                        valid[0] = False
                    histories.append(aligned)
                    history_valid.append(valid)
                prior = prior_encoding_list[0]
                if prior is None:
                    infra_flags = torch.zeros(current_nodes.shape[0], device=current_nodes.device)
                    delta_t = None
                else:
                    infra_flags = prior[b, :current_nodes.shape[0], 2]
                    delta_t = prior[b, :current_nodes.shape[0], 1].abs()
                # Keep the memory/alignment/sparse-fusion path in FP32.  The
                # PointPillar and camera encoders still run under outer AMP,
                # so this avoids the full-model FP32 memory peak while giving
                # MACE the dynamic range required by recurrent fusion.
                mace_target = (None if pffa_target_groups is None else
                               pffa_target_groups[b].float())
                with torch.cuda.amp.autocast(enabled=False):
                    feature, aux = self.mace(
                        current_nodes.float(),
                        [history.float() for history in histories],
                        confidence_groups[b].float(), infra_flags, delta_t,
                        history_valid, mace_target)
                mace_features.append(feature)
                aux_values.append(aux)
            fused_feature = torch.cat(mace_features, dim=0)
            communication_rates = torch.stack([x['comm_rate'] for x in aux_values]).mean()
            result_dict = {
                'flow_loss': torch.stack([x['flow_loss'] for x in aux_values]).mean(),
                'exclusive_loss': torch.stack([x['exclusive_loss'] for x in aux_values]).mean()
            }
            result_dict['comm_bytes'] = torch.stack(
                [x['comm_bytes'] for x in aux_values]).mean()
        elif self.multi_scale:
            fused_feature, communication_rates, result_dict = self.fusion_net(spatial_features,
                                            psm_single,
                                            record_len,
                                            pairwise_t_matrix, 
                                            self.backbone,
                                            [self.shrink_conv, self.cls_head, self.reg_head])
            if self.shrink_flag:
                fused_feature = self.shrink_conv(fused_feature)
        else: 
            fused_feature, communication_rates, result_dict = self.fusion_net(spatial_features_2d,
                                            psm_single,
                                            record_len,
                                            pairwise_t_matrix)
                 
        split_psm_single = self.regroup(psm_single, record_len)
        split_rm_single = self.regroup(rm_single, record_len)
        psm_single_v = []
        psm_single_i = []
        rm_single_v = []
        rm_single_i = []
        for b in range(len(split_psm_single)):
            psm_single_v.append(split_psm_single[b][0:1])
            psm_single_i.append(split_psm_single[b][1:2] if
                                split_psm_single[b].shape[0] > 1 else
                                torch.zeros_like(split_psm_single[b][0:1]))
            rm_single_v.append(split_rm_single[b][0:1])
            rm_single_i.append(split_rm_single[b][1:2] if
                               split_rm_single[b].shape[0] > 1 else
                               torch.zeros_like(split_rm_single[b][0:1]))
        psm_single_v = torch.cat(psm_single_v, dim=0)
        psm_single_i = torch.cat(psm_single_i, dim=0)
        rm_single_v = torch.cat(rm_single_v, dim=0)
        rm_single_i = torch.cat(rm_single_i, dim=0)
        
        # For MACE these duplicate predictions are not consumed by the final
        # output or late fusion.  Avoiding them also leaves headroom for the
        # FP32 MACE path on 24 GB GPUs.
        if not self.use_mace:
            psm_cross = self.cls_head(fused_feature)
            rm_cross = self.reg_head(fused_feature)
        
        if self.use_mace:
            # DHFF already returns the final paper representation.
            final_feature = fused_feature
        elif self.frame > 0:
            ego_feature_list = [x[0:1,:] for x in regroup_feature_list[0]]
            ego_feature = torch.cat(ego_feature_list,dim=0)
            final_feature = self.late_fusion(
                [temporal_output,ego_feature,fused_feature],
                psm_temporal,psm_single_v,psm_cross)
        else:
            final_feature = fused_feature
        
        if self.use_mace:
            # Do not cast the stable FP32 fused representation back to FP16
            # immediately before the dense heads.
            with torch.cuda.amp.autocast(enabled=False):
                psm = self.cls_head(final_feature.float())
                rm = self.reg_head(final_feature.float())
                if self.high_iou_refine is not None:
                    rm = rm + self.high_iou_refine(
                        final_feature.float())
        else:
            psm = self.cls_head(final_feature)
            rm = self.reg_head(final_feature)

        output_dict = {'psm': psm,
                    'rm': rm
                    }
        output_dict.update(result_dict)
        
        output_dict.update({'psm_single_v': psm_single_v,
                       'psm_single_i': psm_single_i,
                       'rm_single_v': rm_single_v,
                       'rm_single_i': rm_single_i,
                       'comm_rate': communication_rates
                       })
        return output_dict
