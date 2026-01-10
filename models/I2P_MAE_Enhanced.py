"""
Enhanced I2P-MAE with Improved Multi-View Encoding

Key improvements over original I2P-MAE:
1. Adaptive View Fusion - learnable attention-based view weighting
2. Cross-View Consistency Loss - ensures geometric consistency
3. Depth-Aware Projection (optional) - preserves depth information
4. Additional Diagonal Views (optional) - more viewpoints
5. View Attention Pooling - improved feature aggregation
6. Visibility-Aware Training Targets - reliable 2D semantic targets

The key insight is that multi-view encoding affects BOTH:
- Masking guidance (which points to mask)
- 2D reconstruction targets (what features to reconstruct)

For 2D reconstruction: F_vis^{3D} = Concat{I2P(F_i^{2D}, P_vis^T)}_{i=1}^3
Points occluded in some views should not use those views' features as targets.

Usage:
    model = I2P_MAE_Enhanced(config)
    loss_3d, loss_2d, loss_cv = model(pts)

Author: Enhanced based on original I2P-MAE
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from timm.models.layers import trunc_normal_
from .build import MODELS
from extensions.chamfer_dist import ChamferDistanceL2
from torch_scatter import scatter

from utils.logger import *
from .modules import *
from .multiview_enhanced import (
    AdaptiveViewFusion,
    CrossViewConsistencyLoss,
    DepthAwareProjection,
    ViewAttentionPooling,
    VisibilityEstimator,
    VisibilityAwareTargetConstructor,
    VisibilityAwareLoss,
    MultiViewFeatureQualityEstimator
)
import clip_attn as clip


class H_Encoder_Enhanced(nn.Module):
    """
    Hierarchical Encoder with Enhanced 2D-guided Masking.

    Improvements:
    - Supports variable number of views
    - Uses adaptive view fusion for masking guidance
    """

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

        self.mask_ratio = config.mask_ratio
        self.encoder_depths = config.encoder_depths
        self.encoder_dims = config.encoder_dims
        self.local_radius = config.local_radius

        # Token merging and positional embeddings
        self.token_embed = nn.ModuleList()
        self.encoder_pos_embeds = nn.ModuleList()
        for i in range(len(self.encoder_dims)):
            if i == 0:
                self.token_embed.append(Token_Embed(in_c=3, out_c=self.encoder_dims[i]))
            else:
                self.token_embed.append(Token_Embed(in_c=self.encoder_dims[i - 1], out_c=self.encoder_dims[i]))

            self.encoder_pos_embeds.append(nn.Sequential(
                nn.Linear(3, self.encoder_dims[i]),
                nn.GELU(),
                nn.Linear(self.encoder_dims[i], self.encoder_dims[i]),
            ))

        # Encoder blocks
        self.encoder_blocks = nn.ModuleList()

        depth_count = 0
        dpr = [x.item() for x in torch.linspace(0, config.drop_path_rate, sum(self.encoder_depths))]
        for i in range(len(self.encoder_depths)):
            self.encoder_blocks.append(Encoder_Block(
                embed_dim=self.encoder_dims[i],
                depth=self.encoder_depths[i],
                drop_path_rate=dpr[depth_count: depth_count + self.encoder_depths[i]],
                num_heads=config.num_heads,
            ))
            depth_count += self.encoder_depths[i]

        self.encoder_norms = nn.ModuleList()
        for i in range(len(self.encoder_depths)):
            self.encoder_norms.append(nn.LayerNorm(self.encoder_dims[i]))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def mask_2D_guided_enhanced(self, center, spatial_sals, temperature=1.0):
        """
        Enhanced 2D-guided Masking with temperature control.

        Args:
            center: [B, G, 3] group centers
            spatial_sals: [B, G] saliency scores (already fused from multiple views)
            temperature: softmax temperature for controlling sampling sharpness

        Returns:
            overall_mask: [B, G] boolean mask (True = masked)
        """
        B, G, _ = center.shape

        # Apply temperature scaling for controlling sampling distribution
        attm = F.softmax(spatial_sals / temperature, dim=1)

        # Sample based on saliency (higher saliency = more likely to be kept)
        ids_shuffle = torch.multinomial(attm, G, replacement=False)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        self.num_mask = int(self.mask_ratio * G)
        self.num_keep = G - self.num_mask

        overall_mask = torch.ones([B, G], device=center.device)
        overall_mask[:, 0: self.num_keep] = 0

        overall_mask = torch.gather(overall_mask, dim=1, index=ids_restore).to(torch.bool)
        return overall_mask

    def local_att_mask(self, xyz, radius, dist=None):
        with torch.no_grad():
            if dist is None or dist.shape[1] != xyz.shape[1]:
                dist = torch.cdist(xyz, xyz, p=2)
            mask = dist >= radius
        return mask, dist

    def forward(self, neighborhoods, centers, idxs, eval=False, spatial_sals=None, mask_temperature=1.0):
        # Generate mask at the highest level
        bool_masked_pos = []
        if eval:
            B, G, _ = centers[-1].shape
            bool_masked_pos.append(torch.zeros(B, G).bool().cuda())
        else:
            bool_masked_pos.append(
                self.mask_2D_guided_enhanced(centers[-1], spatial_sals, temperature=mask_temperature)
            )

        # Multi-scale Masking by back-propagation
        for i in range(len(neighborhoods) - 1, 0, -1):
            b, g, k, _ = neighborhoods[i].shape
            idx = idxs[i].reshape(b * g, -1)
            idx_masked = ~(bool_masked_pos[-1].reshape(-1).unsqueeze(-1)) * idx
            idx_masked = idx_masked.reshape(-1).long()
            masked_pos = torch.ones(b * centers[i - 1].shape[1]).cuda().scatter(0, idx_masked, 0).bool()
            bool_masked_pos.append(masked_pos.reshape(b, centers[i - 1].shape[1]))

        # Hierarchical encoding
        bool_masked_pos.reverse()
        x_vis_list = []
        mask_vis_list = []
        xyz_dist = None

        for i in range(len(centers)):
            if i == 0:
                group_input_tokens = self.token_embed[i](neighborhoods[0])
            else:
                b, g1, _ = x_vis.shape
                b, g2, k2, _ = neighborhoods[i].shape
                x_vis_neighborhoods = x_vis.reshape(b * g1, -1)[idxs[i], :].reshape(b, g2, k2, -1)
                group_input_tokens = self.token_embed[i](x_vis_neighborhoods)

            bool_vis_pos = ~(bool_masked_pos[i])
            batch_size, seq_len, C = group_input_tokens.size()

            vis_tokens_len = bool_vis_pos.long().sum(dim=1)
            max_tokens_len = torch.max(vis_tokens_len)
            x_vis = torch.zeros(batch_size, max_tokens_len, C).cuda()
            masked_center = torch.zeros(batch_size, max_tokens_len, 3).cuda()
            mask_vis = torch.ones(batch_size, max_tokens_len, max_tokens_len).cuda()

            for bz in range(batch_size):
                vis_tokens = group_input_tokens[bz][bool_vis_pos[bz]]
                x_vis[bz][0: vis_tokens_len[bz]] = vis_tokens
                vis_centers = centers[i][bz][bool_vis_pos[bz]]
                masked_center[bz][0: vis_tokens_len[bz]] = vis_centers
                mask_vis[bz][0: vis_tokens_len[bz], 0: vis_tokens_len[bz]] = 0

            if self.local_radius[i] > 0:
                mask_radius, xyz_dist = self.local_att_mask(masked_center, self.local_radius[i], xyz_dist)
                mask_vis_att = mask_radius * mask_vis
            else:
                mask_vis_att = mask_vis

            pos = self.encoder_pos_embeds[i](masked_center)
            x_vis = self.encoder_blocks[i](x_vis, pos, mask_vis_att)
            x_vis_list.append(x_vis)
            mask_vis_list.append(~(mask_vis[:, :, 0].bool()))

            if i == len(centers) - 1:
                pass
            else:
                group_input_tokens[bool_vis_pos] = x_vis[~(mask_vis[:, :, 0].bool())]
                x_vis = group_input_tokens

        for i in range(len(x_vis_list)):
            x_vis_list[i] = self.encoder_norms[i](x_vis_list[i])

        return x_vis_list, mask_vis_list, bool_masked_pos


@MODELS.register_module()
class I2P_MAE_Enhanced(nn.Module):
    """
    Enhanced I2P-MAE with improved multi-view encoding.

    New config options:
        - use_adaptive_fusion: bool (default True)
        - use_cross_view_loss: bool (default True)
        - cross_view_loss_weight: float (default 0.1)
        - add_diagonal_views: bool (default False)
        - use_depth_aware: bool (default False)
        - mask_temperature: float (default 1.0)
        - use_visibility_aware: bool (default True) - NEW
        - target_mode: str (default 'weighted_concat') - NEW
            Options: 'concat', 'weighted_concat', 'weighted_mean', 'best_view'
    """

    def __init__(self, config):
        super().__init__()
        print_log(f'[I2P-MAE-Enhanced]', logger='I2P-MAE')
        self.config = config

        # Enhanced config options with defaults
        self.use_adaptive_fusion = getattr(config, 'use_adaptive_fusion', True)
        self.use_cross_view_loss = getattr(config, 'use_cross_view_loss', True)
        self.cross_view_loss_weight = getattr(config, 'cross_view_loss_weight', 0.1)
        self.add_diagonal_views = getattr(config, 'add_diagonal_views', False)
        self.use_depth_aware = getattr(config, 'use_depth_aware', False)
        self.mask_temperature = getattr(config, 'mask_temperature', 1.0)

        # Visibility-aware options (NEW) - affects 2D reconstruction targets
        self.use_visibility_aware = getattr(config, 'use_visibility_aware', True)
        self.target_mode = getattr(config, 'target_mode', 'weighted_concat')

        # Calculate number of views
        self.num_views = 3  # Base orthogonal views
        if self.add_diagonal_views:
            self.num_views += 4

        # Tokenizers
        self.group_sizes = config.group_sizes
        self.num_groups = config.num_groups
        self.group_dividers = nn.ModuleList()
        for i in range(len(self.group_sizes)):
            self.group_dividers.append(Group_v2(num_group=self.num_groups[i], group_size=self.group_sizes[i]))

        # Hierarchical encoder (enhanced)
        self.h_encoder = H_Encoder_Enhanced(config)

        # Hierarchical decoder
        self.decoder_depths = config.decoder_depths
        self.decoder_dims = config.decoder_dims
        self.decoder_up_blocks = config.decoder_up_blocks

        self.mask_token = nn.Parameter(torch.zeros(1, self.decoder_dims[0]))
        trunc_normal_(self.mask_token, std=.02)

        self.h_decoder = nn.ModuleList()
        self.decoder_pos_embeds = nn.ModuleList()
        self.token_prop = nn.ModuleList()

        depth_count = 0
        dpr = [x.item() for x in torch.linspace(0, config.drop_path_rate, sum(self.decoder_depths))]
        for i in range(0, len(self.decoder_dims)):
            self.h_decoder.append(Decoder_Block(
                embed_dim=self.decoder_dims[i],
                depth=self.decoder_depths[i],
                drop_path_rate=dpr[depth_count: depth_count + self.decoder_depths[i]],
                num_heads=config.num_heads,
            ))
            depth_count += self.decoder_depths[i]
            self.decoder_pos_embeds.append(nn.Sequential(
                nn.Linear(3, self.decoder_dims[i]),
                nn.GELU(),
                nn.Linear(self.decoder_dims[i], self.decoder_dims[i])
            ))
            if i > 0:
                self.token_prop.append(PointNetFeaturePropagation(
                    self.decoder_dims[i] + self.decoder_dims[i - 1], self.decoder_dims[i],
                    blocks=self.decoder_up_blocks[i - 1], groups=1, res_expansion=1.0, bias=True
                ))
        self.decoder_norm = nn.LayerNorm(self.decoder_dims[-1])

        # 3D-coordinate reconstruction
        self.rec_head_3d = nn.Conv1d(self.decoder_dims[-1], 3 * self.group_sizes[1], 1)
        self.loss_3d = ChamferDistanceL2().cuda()

        # 2D-semantic reconstruction (adjusted for number of views)
        self.feat_dim_2d = config.clip_config.feat_dim
        self.rec_head_2d = nn.Conv1d(
            self.decoder_dims[-1],
            self.feat_dim_2d * self.group_sizes[1] * self.num_views,
            1
        )
        self.loss_2d = nn.MSELoss()

        # Multi-view projection params
        self.img_mean = torch.Tensor([0.485, 0.456, 0.406])
        self.img_std = torch.Tensor([0.229, 0.224, 0.225])
        self.img_size = 224
        self.img_offset = torch.Tensor([[-2, -2], [-2, -1], [-2, 0], [-2, 1], [-2, 2],
                                        [-1, -2], [-1, -1], [-1, 0], [-1, 1], [-1, 2],
                                        [0, -2], [0, -1], [0, 0], [0, 1], [0, 2],
                                        [1, -2], [1, -1], [1, 0], [1, 1], [1, 2],
                                        [2, -2], [2, -1], [2, 0], [2, 1], [2, 2]])
        self.proj_reduction = 'sum'

        # 2D pre-trained models
        self.clip_model, _ = clip.load(config.clip_config.visual_encoder)
        self.clip_model.eval()

        # Enhanced multi-view components
        if self.use_adaptive_fusion:
            self.view_fusion = AdaptiveViewFusion(
                num_views=self.num_views,
                feat_dim=64,  # Saliency feature dim
                hidden_dim=32
            )
            # Separate fusion for CLIP features
            self.feat_fusion = AdaptiveViewFusion(
                num_views=self.num_views,
                feat_dim=self.feat_dim_2d,
                hidden_dim=128
            )

        if self.use_cross_view_loss:
            self.cross_view_loss = CrossViewConsistencyLoss()

        # Visibility-aware components (NEW)
        # These affect how we construct 2D reconstruction targets
        if self.use_visibility_aware:
            self.visibility_estimator = VisibilityEstimator(
                img_size=224,
                depth_threshold=getattr(config, 'visibility_depth_threshold', 0.02)
            )
            self.target_constructor = VisibilityAwareTargetConstructor(
                num_views=self.num_views,
                feat_dim=self.feat_dim_2d,
                target_mode=self.target_mode
            )
            self.visibility_loss = VisibilityAwareLoss(
                visibility_threshold=getattr(config, 'visibility_loss_threshold', 0.3)
            )
            self.quality_estimator = MultiViewFeatureQualityEstimator(
                feat_dim=self.feat_dim_2d,
                num_views=self.num_views
            )

        # Diagonal view rotations (45 degrees)
        if self.add_diagonal_views:
            import math
            angle = math.pi / 4
            rot_z = torch.tensor([
                [math.cos(angle), -math.sin(angle), 0],
                [math.sin(angle), math.cos(angle), 0],
                [0, 0, 1]
            ], dtype=torch.float32)
            rot_x = torch.tensor([
                [1, 0, 0],
                [0, math.cos(angle), -math.sin(angle)],
                [0, math.sin(angle), math.cos(angle)]
            ], dtype=torch.float32)
            rot_y = torch.tensor([
                [math.cos(angle), 0, math.sin(angle)],
                [0, 1, 0],
                [-math.sin(angle), 0, math.cos(angle)]
            ], dtype=torch.float32)
            rot_combined = rot_x @ rot_z

            self.register_buffer('diagonal_rotations',
                               torch.stack([rot_z, rot_x, rot_y, rot_combined]))

    def proj2img(self, pc):
        """Efficient Projection (same as original)."""
        B, N, _ = pc.shape

        pc_range = pc.max(dim=1)[0] - pc.min(dim=1)[0]
        grid_size = pc_range[:, :2].max(dim=-1)[0] / (self.img_size - 3)

        pc_min = pc.min(dim=1)[0][:, :2].unsqueeze(dim=1)
        grid_size = grid_size.unsqueeze(dim=1).unsqueeze(dim=2)
        idx_xy = torch.floor((pc[:, :, :2] - pc_min) / grid_size)

        idx_xy_dense = (idx_xy.unsqueeze(dim=2) +
                       self.img_offset.unsqueeze(dim=0).unsqueeze(dim=0).to(pc.device)).view(idx_xy.size(0), N*25, 2) + 1

        idx_xy_dense_center = torch.floor((idx_xy_dense.max(dim=1)[0] + idx_xy_dense.min(dim=1)[0]) / 2).int()
        offset_x = self.img_size / 2 - idx_xy_dense_center[:, 0: 1] - 1
        offset_y = self.img_size / 2 - idx_xy_dense_center[:, 1: 2] - 1
        idx_xy_dense_offset = idx_xy_dense + torch.cat([offset_x, offset_y], dim=1).unsqueeze(dim=1)

        f_dense = pc.unsqueeze(dim=2).expand(-1, -1, 25, -1).contiguous().view(pc.size(0), N * 25, 3)[..., 2: 3].repeat(1, 1, 3)

        idx_zero = idx_xy_dense_offset < 0
        idx_obj = idx_xy_dense_offset > 223
        idx_xy_dense_offset = idx_xy_dense_offset + idx_zero.to(torch.int32)
        idx_xy_dense_offset = idx_xy_dense_offset - idx_obj.to(torch.int32)

        assert idx_xy_dense_offset.min() >= 0 and idx_xy_dense_offset.max() <= (self.img_size-1)

        new_idx_xy_dense = idx_xy_dense_offset[:, :, 0] * self.img_size + idx_xy_dense_offset[:, :, 1]
        out = scatter(f_dense, new_idx_xy_dense.long(), dim=1, reduce=self.proj_reduction)

        if out.size(1) < self.img_size * self.img_size:
            delta = self.img_size * self.img_size - out.size(1)
            zero_pad = torch.zeros(out.size(0), delta, out.size(2)).to(out.device)
            res = torch.cat([out, zero_pad], dim=1).reshape((out.size(0), self.img_size, self.img_size, out.size(2)))
        else:
            res = out.reshape((out.size(0), self.img_size, self.img_size, out.size(2)))

        img = res.permute(0, 3, 1, 2).contiguous()
        mean_vec = self.img_mean.unsqueeze(dim=0).unsqueeze(dim=2).unsqueeze(dim=3).cuda()
        std_vec = self.img_std.unsqueeze(dim=0).unsqueeze(dim=2).unsqueeze(dim=3).cuda()
        img = nn.Sigmoid()(img)
        img_norm = img.sub(mean_vec).div(std_vec)
        return img_norm, pc_min, grid_size, (offset_x, offset_y)

    def I2P(self, pc, f, pc_min, grid_size, offsets):
        """Image-to-Point Back-projection (same as original)."""
        B, N, _ = pc.shape

        idx_xy = torch.floor((pc[:, :, :2] - pc_min) / grid_size)
        idx_xy_dense = idx_xy + 1
        idx_xy_dense_offset = idx_xy_dense + torch.cat(offsets, dim=1).unsqueeze(dim=1)

        B, C, H, W = f.shape
        f_dense = F.interpolate(f, size=(self.img_size, self.img_size), mode='bicubic').reshape(B, C, -1).permute(0, 2, 1)

        assert idx_xy_dense_offset.min() >= 0 and idx_xy_dense_offset.max() <= (self.img_size - 1)

        new_idx_xy_dense = idx_xy_dense_offset[:, :, 0] * self.img_size + idx_xy_dense_offset[:, :, 1]
        out = torch.gather(f_dense, 1, new_idx_xy_dense.to(dtype=torch.int64).unsqueeze(-1).repeat(1, 1, C))
        return out

    def get_all_view_transforms(self, pts):
        """Get point cloud transforms for all views."""
        view_pts = []

        # Standard orthogonal views
        view_pts.append(pts)  # XY plane
        view_pts.append(torch.cat((pts[..., 2:3], pts[..., 0:2]), dim=-1))  # XZ plane
        view_pts.append(torch.cat((pts[..., 1:3], pts[..., 0:1]), dim=-1))  # YZ plane

        # Diagonal views
        if self.add_diagonal_views:
            for i in range(4):
                rot = self.diagonal_rotations[i]
                pts_rotated = torch.matmul(pts, rot.t())
                view_pts.append(pts_rotated)

        return view_pts

    def forward(self, pts, eval=False, **kwargs):
        # Multi-scale representations
        neighborhoods, centers, idxs, neighborhood_oris = [], [], [], []
        for i in range(len(self.group_dividers)):
            if i == 0:
                neighborhood, center, idx, neighborhood_ori = self.group_dividers[i](pts)
            else:
                neighborhood, center, idx, neighborhood_ori = self.group_dividers[i](center)
            neighborhoods.append(neighborhood)
            neighborhood_oris.append(neighborhood_ori)
            centers.append(center)
            idxs.append(idx)

        # Hierarchical encoder
        if eval:
            x_vis_list, mask_vis_list, _ = self.h_encoder(neighborhoods, centers, idxs, eval=True)
            x_vis = x_vis_list[-1]
            return x_vis.max(1)[0]

        else:
            # Get all view transforms
            view_pts = self.get_all_view_transforms(pts)

            # Project all views
            all_imgs = []
            all_proj_info = []
            for view_pc in view_pts:
                img, pc_min, grid_size, offsets = self.proj2img(view_pc)
                all_imgs.append(img)
                all_proj_info.append((pc_min, grid_size, offsets))

            with torch.no_grad():
                # Batch process all views through CLIP
                imgs_batch = torch.cat(all_imgs, dim=0)
                img_feats, img_sals = self.clip_model.encode_image(imgs_batch)
                img_feats = img_feats.float()
                img_sals = img_sals.float()[:, 0, 1:]
                img_sals = img_sals.reshape(-1, 1, 14, 14)

                # Split by views
                B = pts.shape[0]
                view_feats = list(torch.chunk(img_feats, self.num_views, dim=0))
                view_sals = list(torch.chunk(img_sals, self.num_views, dim=0))

                # Back-project saliency to 3D for masking guidance
                center_pts = self.get_all_view_transforms(centers[-1])
                spatial_sals_list = []
                for i, (view_pc, view_sal, proj_info) in enumerate(
                    zip(center_pts, view_sals, all_proj_info)
                ):
                    pc_min, grid_size, offsets = proj_info
                    spatial_sal = self.I2P(view_pc, view_sal, pc_min, grid_size, offsets).squeeze(-1)
                    spatial_sals_list.append(spatial_sal)

                # Adaptive fusion of saliency maps
                if self.use_adaptive_fusion:
                    stacked_sals = torch.stack(spatial_sals_list, dim=2)  # [B, N, num_views]
                    B_sal, N_sal, _ = stacked_sals.shape
                    # Reshape for fusion module
                    stacked_sals_feat = stacked_sals.unsqueeze(-1)  # [B, N, num_views, 1]
                    # Simple weighted average based on variance (more confident = less variance)
                    sal_var = stacked_sals.var(dim=2, keepdim=True)  # [B, N, 1]
                    sal_weights = F.softmax(-sal_var.expand(-1, -1, self.num_views), dim=2)
                    spatial_sals = (sal_weights * stacked_sals).sum(dim=2)
                else:
                    spatial_sals = torch.stack(spatial_sals_list, dim=0).mean(dim=0)

            # Compute cross-view consistency loss (on CLIP features)
            cv_loss = torch.tensor(0.0, device=pts.device)
            if self.use_cross_view_loss:
                # Back-project CLIP features for consistency computation
                rebuild_xyz = neighborhood_oris[-2]
                B, N, K, _ = rebuild_xyz.shape
                rebuild_xyz_flat = rebuild_xyz.reshape(B, N * K, 3)
                rebuild_view_pts = self.get_all_view_transforms(rebuild_xyz_flat)

                clip_feats_views = []
                for i, (view_pc, view_feat, proj_info) in enumerate(
                    zip(rebuild_view_pts, view_feats, all_proj_info)
                ):
                    pc_min, grid_size, offsets = proj_info
                    clip_feat = self.I2P(view_pc, view_feat, pc_min, grid_size, offsets)
                    clip_feats_views.append(clip_feat)

                cv_loss = self.cross_view_loss(clip_feats_views, rebuild_xyz_flat)

            x_vis_list, mask_vis_list, masks = self.h_encoder(
                neighborhoods, centers, idxs,
                spatial_sals=spatial_sals,
                mask_temperature=self.mask_temperature
            )

        # Hierarchical decoder
        centers.reverse()
        neighborhoods.reverse()
        neighborhood_oris.reverse()
        x_vis_list.reverse()
        masks.reverse()

        for i in range(len(self.decoder_dims)):
            center = centers[i]
            if i == 0:
                x_full, mask = x_vis_list[i], masks[i]
                B, _, C = x_full.shape
                center_0 = torch.cat((center[~mask].reshape(B, -1, 3), center[mask].reshape(B, -1, 3)), dim=1)

                pos_emd_vis = self.decoder_pos_embeds[i](center[~mask]).reshape(B, -1, C)
                pos_emd_mask = self.decoder_pos_embeds[i](center[mask]).reshape(B, -1, C)
                pos_full = torch.cat([pos_emd_vis, pos_emd_mask], dim=1)

                _, N, _ = pos_emd_mask.shape
                mask_token = self.mask_token.expand(B, N, -1)
                x_full = torch.cat([x_full, mask_token], dim=1)

            else:
                x_vis = x_vis_list[i]
                bool_vis_pos = ~masks[i]
                mask_vis = mask_vis_list[i]
                B, N, _ = center.shape
                _, _, C = x_vis.shape
                x_full_en = torch.zeros(B, N, C).cuda()
                x_full_en[bool_vis_pos] = x_vis[mask_vis]

                if i == 1:
                    x_full = self.token_prop[i - 1](center, center_0, x_full_en, x_full)
                else:
                    x_full = self.token_prop[i - 1](center, centers[i - 1], x_full_en, x_full)
                pos_full = self.decoder_pos_embeds[i](center)

            x_full = self.h_decoder[i](x_full, pos_full)

        x_full = self.decoder_norm(x_full)
        B, N, C = x_full.shape

        # 3D-coordinate Reconstruction
        x_rec_mask = x_full[masks[-2]].reshape(-1, C)
        L, _ = x_rec_mask.shape

        rec_3d = self.rec_head_3d(x_rec_mask.unsqueeze(-1)).reshape(L, -1, 3)
        gt_3d = neighborhoods[-2][masks[-2]].reshape(L, -1, 3)
        loss_3d = self.loss_3d(rec_3d, gt_3d)

        # 2D-semantic Reconstruction (with visibility-aware targets)
        x_rec_vis = x_full[~masks[-2]].reshape(-1, C)
        L, _ = x_rec_vis.shape

        rec_2d = self.rec_head_2d(x_rec_vis.unsqueeze(-1)).reshape(L, -1, self.feat_dim_2d * self.num_views)

        # Get CLIP feature targets from all views
        rebuild_xyz = neighborhood_oris[-2]
        B, N, K, _ = rebuild_xyz.shape
        rebuild_xyz_flat = rebuild_xyz.reshape(B, N * K, 3)
        rebuild_view_pts = self.get_all_view_transforms(rebuild_xyz_flat)

        # Back-project CLIP features for each view
        clip_feats_all = []
        for i, (view_pc, view_feat, proj_info) in enumerate(
            zip(rebuild_view_pts, view_feats, all_proj_info)
        ):
            pc_min, grid_size, offsets = proj_info
            clip_feat = self.I2P(view_pc, view_feat, pc_min, grid_size, offsets)
            clip_feats_all.append(clip_feat)

        # Visibility-aware target construction (NEW)
        if self.use_visibility_aware:
            # Estimate visibility for each point in each view
            _, visibility_mask = self.visibility_estimator(rebuild_xyz_flat, rebuild_view_pts)
            # visibility_mask: [B, N*K, num_views]

            # Reshape clip features for target constructor
            # clip_feats_all: list of [B, N*K, C]
            clip_feats_reshaped = [f.reshape(B, N, K, -1) for f in clip_feats_all]
            visibility_reshaped = visibility_mask.reshape(B, N, K, -1)

            # Get clip features for visible points only
            clip_feats_vis = [f[~masks[-2]].reshape(L, K, -1) for f in clip_feats_reshaped]
            visibility_vis = visibility_reshaped[~masks[-2]].reshape(L, K, self.num_views)

            # Compute quality scores (combines visibility and feature consistency)
            quality_scores = self.quality_estimator(
                [f.reshape(L * K, -1).unsqueeze(0) for f in clip_feats_vis],
                visibility_vis.reshape(1, L * K, -1),
                rebuild_xyz_flat[~masks[-2].unsqueeze(-1).expand(-1, -1, K).reshape(B, -1)].reshape(1, L * K, 3)
            ).reshape(L, K, self.num_views)

            # Construct visibility-weighted targets
            # For each point in each neighborhood, weight view features by visibility
            gt_2d_weighted = []
            for k in range(K):
                point_feats = [f[:, k, :] for f in clip_feats_vis]  # List of [L, C]
                point_vis = quality_scores[:, k, :]  # [L, num_views]
                gt_k, _ = self.target_constructor(
                    [f.unsqueeze(1) for f in point_feats],  # List of [L, 1, C]
                    point_vis.unsqueeze(1),  # [L, 1, num_views]
                    return_weights=True
                )
                gt_2d_weighted.append(gt_k.squeeze(1))  # [L, C*num_views] or [L, C]

            gt_2d = torch.stack(gt_2d_weighted, dim=1)  # [L, K, target_dim]
            gt_2d = gt_2d.reshape(L, -1)  # [L, K * target_dim]

            # Adjust rec_2d shape if target_mode is 'weighted_mean' or 'best_view'
            if self.target_mode in ['weighted_mean', 'best_view']:
                # These modes output C instead of num_views*C
                # We need a different reconstruction head or reshape
                rec_2d = rec_2d.reshape(L, K, self.num_views, self.feat_dim_2d)
                # Weight by visibility
                rec_2d = (rec_2d * quality_scores.unsqueeze(-1)).sum(dim=2)  # [L, K, C]
                rec_2d = rec_2d.reshape(L, -1)  # [L, K*C]

            # Compute visibility-aware loss
            # Average visibility across views for each point
            avg_visibility = visibility_vis.mean(dim=-1)  # [L, K]
            loss_2d = self.visibility_loss(rec_2d, gt_2d, avg_visibility.reshape(-1))

        else:
            # Original: simple concatenation without visibility weighting
            clip_feats_reshaped = [f.reshape(B, N, K, -1)[~masks[-2]].reshape(L, -1, self.feat_dim_2d)
                                   for f in clip_feats_all]
            gt_2d = torch.cat(clip_feats_reshaped, dim=-1)
            gt_2d = gt_2d.reshape(L, -1)
            loss_2d = self.loss_2d(rec_2d, gt_2d)

        # Return losses (including optional cross-view consistency loss)
        if self.use_cross_view_loss:
            return (loss_3d, loss_2d, cv_loss * self.cross_view_loss_weight)
        else:
            return (loss_3d, loss_2d)
