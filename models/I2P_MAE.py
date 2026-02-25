import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from timm.models.layers import trunc_normal_
from .build import MODELS
import random
from extensions.chamfer_dist import ChamferDistanceL2
from torch_scatter import scatter

from utils.logger import *
from .modules import *
import clip_attn as clip


''' Hierarchical Encoder with 2D-guided Masking '''
class H_Encoder(nn.Module):

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

        self.mask_ratio = config.mask_ratio 
        self.encoder_depths = config.encoder_depths
        self.encoder_dims =  config.encoder_dims
        self.local_radius = config.local_radius

        # token merging and positional embeddings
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

        # encoder blocks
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

    def rand_mask(self, center):
        B, G, _ = center.shape
        self.num_mask = int(self.mask_ratio * G)
        overall_mask = np.zeros([B, G])
        for i in range(B):
            mask = np.hstack([
                np.zeros(G-self.num_mask),
                np.ones(self.num_mask),
            ])
            np.random.shuffle(mask)
            overall_mask[i, :] = mask
        overall_mask = torch.from_numpy(overall_mask).to(torch.bool)
        return overall_mask.to(center.device) # B G

    ''' 2D-guided Masking '''
    def mask_2D_guided(self, center, spatial_sals=None):
        B, G, _ = center.shape
        
        attm = F.softmax(spatial_sals, dim=1)  
        ids_shuffle = torch.multinomial(attm, G, replacement=False)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        self.num_mask = int(self.mask_ratio * G)
        self.num_keep = G - self.num_mask

        overall_mask = torch.ones([B, G], device=center.device)
        overall_mask[:, 0: self.num_keep] = 0
        
        overall_mask = torch.gather(overall_mask, dim=1, index=ids_restore).to(torch.bool)
        return overall_mask  # B G

    def local_att_mask(self, xyz, radius, dist=None):
        with torch.no_grad():
            if dist is None or dist.shape[1] != xyz.shape[1]:
                dist = torch.cdist(xyz, xyz, p=2)
            # entries that are True in the mask do not contribute to self-attention
            # so points outside the radius are not considered
            mask = dist >= radius
        return mask, dist

    def forward(self, neighborhoods, centers, idxs, eval=False, spatial_sals=None):
        # generate mask at the highest level
        bool_masked_pos = []
        if eval:
            # no mask
            B, G, _ = centers[-1].shape
            bool_masked_pos.append(torch.zeros(B, G).bool().cuda())
        else:
            # mask_index: 1, mask; 0, vis
            bool_masked_pos.append(self.mask_2D_guided(centers[-1], spatial_sals=spatial_sals))

        # Multi-scale Masking by back-propagation
        for i in range(len(neighborhoods) - 1, 0, -1):
            b, g, k, _ = neighborhoods[i].shape
            idx = idxs[i].reshape(b * g, -1)
            idx_masked = ~(bool_masked_pos[-1].reshape(-1).unsqueeze(-1)) * idx
            idx_masked = idx_masked.reshape(-1).long()
            masked_pos = torch.ones(b * centers[i - 1].shape[1]).cuda().scatter(0, idx_masked, 0).bool()
            bool_masked_pos.append(masked_pos.reshape(b, centers[i - 1].shape[1]))

        # hierarchical encoding
        bool_masked_pos.reverse()
        x_vis_list = []
        mask_vis_list = []
        xyz_dist = None
        for i in range(len(centers)):
            # 1st-layer encoder, conduct token embedding
            if i == 0:
                group_input_tokens = self.token_embed[i](neighborhoods[0])
            # intermediate layers, conduct token merging
            else:
                b, g1, _ = x_vis.shape
                b, g2, k2, _ = neighborhoods[i].shape
                x_vis_neighborhoods = x_vis.reshape(b * g1, -1)[idxs[i], :].reshape(b, g2, k2, -1)
                group_input_tokens = self.token_embed[i](x_vis_neighborhoods)

            # visible_index
            bool_vis_pos = ~(bool_masked_pos[i])
            batch_size, seq_len, C = group_input_tokens.size()

            # Due to Multi-scale Masking different, samples of a batch have varying numbers of visible tokens
            # find the longest visible sequence in the batch
            vis_tokens_len = bool_vis_pos.long().sum(dim=1)
            max_tokens_len = torch.max(vis_tokens_len)
            # use the longest length (max_tokens_len) to construct tensors
            x_vis = torch.zeros(batch_size, max_tokens_len, C).cuda()
            masked_center = torch.zeros(batch_size, max_tokens_len, 3).cuda()
            mask_vis = torch.ones(batch_size, max_tokens_len, max_tokens_len).cuda()
            
            for bz in range(batch_size):
                # inject valid visible tokens
                vis_tokens = group_input_tokens[bz][bool_vis_pos[bz]]
                x_vis[bz][0: vis_tokens_len[bz]] = vis_tokens
                # inject valid visible centers
                vis_centers = centers[i][bz][bool_vis_pos[bz]]
                masked_center[bz][0: vis_tokens_len[bz]] = vis_centers
                # the mask for valid visible tokens/centers
                mask_vis[bz][0: vis_tokens_len[bz], 0: vis_tokens_len[bz]] = 0
            
            if self.local_radius[i] > 0:
                mask_radius, xyz_dist = self.local_att_mask(masked_center, self.local_radius[i], xyz_dist)
                # disabled for pre-training, this step would not change mask_vis by *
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
class I2P_MAE(nn.Module):

    def __init__(self, config):
        super().__init__()
        print_log(f'[I2P-MAE]', logger ='I2P-MAE')
        self.config = config

        # tokenizers
        self.group_sizes = config.group_sizes
        self.num_groups = config.num_groups
        self.group_dividers = nn.ModuleList()
        for i in range(len(self.group_sizes)):
            self.group_dividers.append(Group_v2(num_group=self.num_groups[i], group_size=self.group_sizes[i]))

        # hierarchical encoder
        self.h_encoder = H_Encoder(config)

        # hierarchical decoder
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
            # decoder block
            self.h_decoder.append(Decoder_Block(
                        embed_dim=self.decoder_dims[i],
                        depth=self.decoder_depths[i],
                        drop_path_rate=dpr[depth_count: depth_count + self.decoder_depths[i]],
                        num_heads=config.num_heads,
                    ))
            depth_count += self.decoder_depths[i]
            # decoder's positional embeddings
            self.decoder_pos_embeds.append(nn.Sequential(
                        nn.Linear(3, self.decoder_dims[i]),
                        nn.GELU(),
                        nn.Linear(self.decoder_dims[i], self.decoder_dims[i])
                    ))
            # token propagation
            if i > 0:
                self.token_prop.append(PointNetFeaturePropagation(
                                self.decoder_dims[i] + self.decoder_dims[i - 1], self.decoder_dims[i],
                                blocks=self.decoder_up_blocks[i - 1], groups=1, res_expansion=1.0, bias=True
                            ))  
        self.decoder_norm = nn.LayerNorm(self.decoder_dims[-1])

        # 3D-coordinate reconstruction                        
        self.rec_head_3d = nn.Conv1d(self.decoder_dims[-1], 3 * self.group_sizes[1], 1)
        self.loss_3d = ChamferDistanceL2().cuda()
        
        # 2D-semantic reconstruction
        self.feat_dim_2d = config.clip_config.feat_dim
        self.rec_head_2d = nn.Conv1d(self.decoder_dims[-1], self.feat_dim_2d * self.group_sizes[1] * 3, 1)
        self.loss_2d = nn.MSELoss()

        # multi-view projection via 3D voxelization (ref: Point Transformer series)
        self.voxel_res = getattr(config, 'voxel_res', 64)
        self.voxel_dilation = getattr(config, 'voxel_dilation', 1)  # hole filling kernel radius
        self.register_buffer('img_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('img_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.img_size = 224

        # monitoring counters
        self._voxel_log_steps = 0
        self._voxel_log_max = 10

        # 2D pre-trained models, clip by default
        self.clip_model, _ = clip.load(config.clip_config.visual_encoder)
        self.clip_model.eval()

    def _fill_projection_holes(self, img_2d):
        """用非零邻域均值填充投影中的空洞像素。

        原始方法使用 5×5 点膨胀填充间隙，这里改为在 V×V 分辨率上
        用占用率加权的邻域均值填充空像素，计算量更小。
        """
        if self.voxel_dilation <= 0:
            return img_2d

        k = 2 * self.voxel_dilation + 1  # kernel size: dilation=1 → 3×3
        p = self.voxel_dilation

        occ = (img_2d != 0).float()       # B, V, V
        img_4d = img_2d.unsqueeze(1)       # B, 1, V, V
        occ_4d = occ.unsqueeze(1)          # B, 1, V, V

        # 只对非零像素求和 / 计数
        kernel = torch.ones(1, 1, k, k, device=img_2d.device)
        value_sum = F.conv2d(img_4d, kernel, padding=p)   # 邻域内所有值之和
        count_sum = F.conv2d(occ_4d, kernel, padding=p)   # 邻域内非零像素数量
        avg_fill = value_sum / count_sum.clamp(min=1)      # 非零邻域均值

        # 有值的像素保持不变，空洞用邻域均值填充
        filled = torch.where(occ_4d > 0, img_4d, avg_fill)
        return filled.squeeze(1)

    ''' 3D Voxelization + Multi-axis Projection (ref: Point Transformer series) '''
    def voxel_proj2img(self, pc):
        B, N, _ = pc.shape
        V = self.voxel_res

        # PT-style voxel coordinate computation
        pc_min_3d = pc.min(dim=1, keepdim=True)[0]  # B, 1, 3
        pc_max_3d = pc.max(dim=1, keepdim=True)[0]  # B, 1, 3
        pc_range_3d = pc_max_3d - pc_min_3d  # B, 1, 3

        # Cubic voxel: use max range across all 3 axes
        voxel_size = pc_range_3d.max(dim=2, keepdim=True)[0] / (V - 1)  # B, 1, 1
        voxel_size = voxel_size.clamp(min=1e-8)

        # grid_coord = trunc((coord - coord.min()) / voxel_size)
        voxel_coords = torch.div(pc - pc_min_3d, voxel_size, rounding_mode='trunc').long()  # B, N, 3

        # Center the object in the voxel grid
        vc_min = voxel_coords.min(dim=1, keepdim=True)[0]  # B, 1, 3
        vc_max = voxel_coords.max(dim=1, keepdim=True)[0]  # B, 1, 3
        vc_center = torch.div(vc_min + vc_max, 2, rounding_mode='trunc')  # B, 1, 3
        offset_3d = V // 2 - vc_center  # B, 1, 3
        voxel_coords = (voxel_coords + offset_3d).clamp(0, V - 1)

        # Bound check
        assert voxel_coords.min() >= 0 and voxel_coords.max() < V, \
            f"[VoxelMonitor] voxel coord out of [0, {V}): [{voxel_coords.min()}, {voxel_coords.max()}]"

        # Scatter to 3D grid: features are (x, y, z)
        flat_idx = voxel_coords[..., 0] * V * V + voxel_coords[..., 1] * V + voxel_coords[..., 2]  # B, N
        grid_3d = scatter(pc, flat_idx, dim=1, dim_size=V * V * V, reduce='sum')  # B, V³, 3
        grid_3d = grid_3d.reshape(B, V, V, V, 3)  # B, X, Y, Z, feat

        # Project along 3 axes
        # XY: sum along Z-axis, z-feature (ch 2) → view looking down Z
        img_xy = grid_3d[..., 2].sum(dim=3)  # B, V, V
        # ZX: sum along Y-axis, y-feature (ch 1), transpose → view looking down Y
        img_zx = grid_3d[..., 1].sum(dim=2).permute(0, 2, 1)  # B, V, V
        # YZ: sum along X-axis, x-feature (ch 0) → view looking down X
        img_yz = grid_3d[..., 0].sum(dim=1)  # B, V, V

        # NaN/Inf safety
        for name, img in [('XY', img_xy), ('ZX', img_zx), ('YZ', img_yz)]:
            if torch.isnan(img).any() or torch.isinf(img).any():
                print_log(f'[VoxelMonitor] ERROR: {name} projection contains NaN/Inf!', logger='I2P-MAE')
        img_xy = torch.nan_to_num(img_xy, nan=0.0, posinf=1.0, neginf=0.0)
        img_zx = torch.nan_to_num(img_zx, nan=0.0, posinf=1.0, neginf=0.0)
        img_yz = torch.nan_to_num(img_yz, nan=0.0, posinf=1.0, neginf=0.0)

        # Hole filling: 用非零邻域均值填充空洞（替代原 5×5 点膨胀）
        pre_fill_nonzero = (img_xy != 0).float().mean().item() if self.training and self._voxel_log_steps < self._voxel_log_max else 0
        img_xy = self._fill_projection_holes(img_xy)
        img_zx = self._fill_projection_holes(img_zx)
        img_yz = self._fill_projection_holes(img_yz)

        # Expand to 3 channels, upsample to 224×224, sigmoid + ImageNet normalize
        imgs = []
        for img_2d in [img_xy, img_zx, img_yz]:
            img_3ch = img_2d.unsqueeze(1).expand(-1, 3, -1, -1).float()  # B, 3, V, V
            img_up = F.interpolate(img_3ch, size=self.img_size, mode='bicubic', align_corners=False)
            img_sig = torch.sigmoid(img_up)
            img_norm = (img_sig - self.img_mean) / self.img_std
            imgs.append(img_norm)

        # Monitoring: detailed logging for first N training steps
        if self.training and self._voxel_log_steps < self._voxel_log_max:
            self._voxel_log_steps += 1
            occupancy = flat_idx[0].unique().numel() / (V ** 3) * 100
            post_fill_nonzero = (img_xy != 0).float().mean().item()
            stats = {
                'voxel_size': voxel_size.mean().item(),
                'occupancy%': f'{occupancy:.2f}',
                'img_xy_pre_fill%': f'{pre_fill_nonzero * 100:.2f}',
                'img_xy_post_fill%': f'{post_fill_nonzero * 100:.2f}',
                'img_xy_mean': f'{img_xy.mean().item():.4f}',
                'img_zx_mean': f'{img_zx.mean().item():.4f}',
                'img_yz_mean': f'{img_yz.mean().item():.4f}',
            }
            print_log(f'[VoxelMonitor] step {self._voxel_log_steps}: {stats}', logger='I2P-MAE')
            if occupancy < 0.1 or occupancy > 50:
                print_log(f'[VoxelMonitor] WARNING: occupancy={occupancy:.2f}%, V={V}', logger='I2P-MAE')

        voxel_meta = {
            'pc_min_3d': pc_min_3d,   # B, 1, 3
            'voxel_size': voxel_size,  # B, 1, 1
            'offset_3d': offset_3d,    # B, 1, 3
        }
        return imgs[0], imgs[1], imgs[2], voxel_meta

    ''' Image-to-Point Back-projection via grid_sample '''
    def I2P(self, query_pts, f, voxel_meta, proj_axes):
        B, N, _ = query_pts.shape
        V = self.voxel_res

        pc_min_3d = voxel_meta['pc_min_3d']   # B, 1, 3
        voxel_size = voxel_meta['voxel_size']  # B, 1, 1
        offset_3d = voxel_meta['offset_3d']    # B, 1, 3

        # Compute 3D voxel coordinates for query points (PT formula)
        voxel_coords = torch.div(query_pts - pc_min_3d, voxel_size, rounding_mode='trunc').float()
        voxel_coords = voxel_coords + offset_3d.float()

        # Select the 2 axes for this projection
        row_axis, col_axis = proj_axes
        row_coord = voxel_coords[..., row_axis]  # B, N
        col_coord = voxel_coords[..., col_axis]  # B, N

        # Normalize to [-1, 1] for grid_sample (align_corners=False)
        row_norm = 2.0 * (row_coord + 0.5) / V - 1.0
        col_norm = 2.0 * (col_coord + 0.5) / V - 1.0

        # grid_sample: grid[..., 0] = W (col), grid[..., 1] = H (row)
        grid = torch.stack([col_norm, row_norm], dim=-1)  # B, N, 2
        grid = grid.unsqueeze(1)  # B, 1, N, 2

        # Monitoring
        if grid.abs().max() > 1.5:
            print_log(f'[VoxelMonitor] WARNING: grid_sample coord out of range: [{grid.min():.4f}, {grid.max():.4f}]', logger='I2P-MAE')

        out = F.grid_sample(f, grid, mode='bicubic', padding_mode='zeros', align_corners=False)  # B, C, 1, N
        out = out.squeeze(2).permute(0, 2, 1)  # B, N, C

        # NaN safety
        if torch.isnan(out).any():
            print_log(f'[VoxelMonitor] ERROR: I2P output contains NaN!', logger='I2P-MAE')
            out = torch.nan_to_num(out, nan=0.0)

        return out

    def forward(self, pts, eval=False, **kwargs):
        # multi-scale representations of point clouds
        neighborhoods, centers, idxs, neighborhood_oris = [], [], [], []
        for i in range(len(self.group_dividers)):
            if i == 0:
                neighborhood, center, idx, neighborhood_ori = self.group_dividers[i](pts)
            else:
                neighborhood, center, idx, neighborhood_ori = self.group_dividers[i](center)
            neighborhoods.append(neighborhood)
            # original 3D coordinates without normalization by centers
            neighborhood_oris.append(neighborhood_ori)
            centers.append(center)
            idxs.append(idx)  # neighbor indices

        # hierarchical encoder
        if eval:
            # for linear svm
            x_vis_list, mask_vis_list, _ = self.h_encoder(neighborhoods, centers, idxs, eval=True)
            x_vis = x_vis_list[-1]
            return x_vis.max(1)[0]

        else:
            ''' 3D Voxelization + Multi-axis Projection '''
            imgs_1, imgs_2, imgs_3, voxel_meta = self.voxel_proj2img(pts)

            with torch.no_grad():
                
                ''' 2D Representations Extraction '''
                imgs = torch.cat((imgs_1, imgs_2, imgs_3), dim=0)
                img_feats, img_sals = self.clip_model.encode_image(imgs)  # b, c, h, w
                img_feats = img_feats.float()
                img_sals = img_sals.float()[:, 0, 1:]  # b, 196
                
                ''' 2D Visual Features '''
                B, _, _, _ = img_feats.shape
                img_feats_1 = img_feats[0: B // 3]
                img_feats_2 = img_feats[B // 3: B // 3 * 2]
                img_feats_3 = img_feats[B // 3 * 2: ]
                
                ''' 2D Attention Maps '''
                img_sals = img_sals.reshape(-1, 1, 14, 14)  # b, 1, 14, 14
                img_sals_1 = img_sals[0: B // 3]
                img_sals_2 = img_sals[B // 3: B // 3 * 2]
                img_sals_3 = img_sals[B // 3 * 2: ]

                '''' Spatial Attention Cloud '''
                pts_center = centers[-1]  # B, 64, 3
                spatial_sals_1 = self.I2P(pts_center, img_sals_1, voxel_meta, proj_axes=(0, 1)).squeeze()
                spatial_sals_2 = self.I2P(pts_center, img_sals_2, voxel_meta, proj_axes=(2, 0)).squeeze()
                spatial_sals_3 = self.I2P(pts_center, img_sals_3, voxel_meta, proj_axes=(1, 2)).squeeze()
                spatial_sals = (spatial_sals_1 + spatial_sals_2 + spatial_sals_3) / 3

            x_vis_list, mask_vis_list, masks = self.h_encoder(neighborhoods, centers, idxs, spatial_sals=spatial_sals)

        # hierarchical decoder
        centers.reverse()
        neighborhoods.reverse()
        neighborhood_oris.reverse()
        x_vis_list.reverse()
        masks.reverse()

        for i in range(len(self.decoder_dims)):
            center = centers[i]
            # 1st-layer decoder, concatenate visible and masked tokens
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

                # token propagation
                if i == 1:
                    x_full = self.token_prop[i - 1](center, center_0, x_full_en, x_full)
                else:
                    x_full = self.token_prop[i - 1](center, centers[i - 1], x_full_en, x_full)
                pos_full = self.decoder_pos_embeds[i](center)

            x_full = self.h_decoder[i](x_full, pos_full)
            
            
        x_full  = self.decoder_norm(x_full)
        B, N, C = x_full.shape

        ''' 3D-coordinate Reconstruction '''
        x_rec_mask = x_full[masks[-2]].reshape(-1, C)
        L, _ = x_rec_mask.shape

        rec_3d = self.rec_head_3d(x_rec_mask.unsqueeze(-1)).reshape(L, -1, 3)
        gt_3d = neighborhoods[-2][masks[-2]].reshape(L, -1, 3)
        loss_3d = self.loss_3d(rec_3d, gt_3d)

        ''' 2D-semantic Reconstruction '''
        x_rec_vis = x_full[~masks[-2]].reshape(-1, C)
        L, _ = x_rec_vis.shape

        rec_2d = self.rec_head_2d(x_rec_vis.unsqueeze(-1)).reshape(L, -1, self.feat_dim_2d * 3)
        
        # 2D-semantic targets
        rebuild_xyz = neighborhood_oris[-2]
        B, N, K, _ = rebuild_xyz.shape
        rebuild_xyz = rebuild_xyz.reshape(B, N * K, 3)
        
        clip_feats_1 = self.I2P(rebuild_xyz, img_feats_1, voxel_meta, proj_axes=(0, 1))
        clip_feats_1 = clip_feats_1.reshape(B, N, K, -1)[~masks[-2]].reshape(L, -1, self.feat_dim_2d)

        clip_feats_2 = self.I2P(rebuild_xyz, img_feats_2, voxel_meta, proj_axes=(2, 0))
        clip_feats_2 = clip_feats_2.reshape(B, N, K, -1)[~masks[-2]].reshape(L, -1, self.feat_dim_2d)

        clip_feats_3 = self.I2P(rebuild_xyz, img_feats_3, voxel_meta, proj_axes=(1, 2))
        clip_feats_3 = clip_feats_3.reshape(B, N, K, -1)[~masks[-2]].reshape(L, -1, self.feat_dim_2d)

        loss_2d = self.loss_2d(rec_2d, torch.cat((clip_feats_1, clip_feats_2, clip_feats_3), dim=-1))

        # Loss monitoring
        for name, loss_val in [('loss_3d', loss_3d), ('loss_2d', loss_2d)]:
            if torch.isnan(loss_val) or torch.isinf(loss_val):
                print_log(f'[VoxelMonitor] CRITICAL: {name} is {loss_val.item()}!', logger='I2P-MAE')
            elif loss_val.item() > 100:
                print_log(f'[VoxelMonitor] WARNING: {name} unusually large: {loss_val.item():.4f}', logger='I2P-MAE')

        return (loss_3d, loss_2d)
