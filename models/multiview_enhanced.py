"""
Enhanced Multi-View Encoding Module for I2P-MAE

This module provides improvements to the original multi-view encoding:
1. Adaptive View Fusion - learnable attention-based view weighting
2. Cross-View Consistency Loss - ensures geometric consistency across views
3. Depth-Aware Projection - preserves depth information during projection
4. Additional Diagonal Views - more viewpoints for better coverage

Author: Enhanced based on original I2P-MAE implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch_scatter import scatter


class AdaptiveViewFusion(nn.Module):
    """
    Adaptive fusion of multi-view features using attention mechanism.

    Instead of simple averaging: (f1 + f2 + f3) / 3
    We learn view-specific weights: w1*f1 + w2*f2 + w3*f3
    where weights are conditioned on the point cloud geometry.
    """

    def __init__(self, num_views=3, feat_dim=64, hidden_dim=32):
        super().__init__()
        self.num_views = num_views

        # Lightweight attention network for view weighting
        self.view_attention = nn.Sequential(
            nn.Linear(feat_dim * num_views, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_views),
            nn.Softmax(dim=-1)
        )

        # Optional: per-point view confidence prediction
        self.point_view_confidence = nn.Sequential(
            nn.Linear(3, hidden_dim),  # 3D coordinates as input
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_views),
            nn.Softmax(dim=-1)
        )

    def forward(self, view_features, point_coords=None):
        """
        Args:
            view_features: list of [B, N, C] tensors from each view
            point_coords: [B, N, 3] original 3D coordinates (optional)

        Returns:
            fused_features: [B, N, C] adaptively fused features
            view_weights: [B, N, num_views] attention weights for analysis
        """
        B, N, C = view_features[0].shape

        # Stack features: [B, N, num_views, C]
        stacked = torch.stack(view_features, dim=2)

        # Compute attention weights based on feature content
        # [B, N, num_views * C] -> [B, N, num_views]
        concat_feats = stacked.reshape(B, N, -1)
        content_weights = self.view_attention(concat_feats)

        # If point coordinates provided, also compute geometry-based weights
        if point_coords is not None:
            geo_weights = self.point_view_confidence(point_coords)
            # Combine content and geometry weights
            view_weights = (content_weights + geo_weights) / 2
        else:
            view_weights = content_weights

        # Apply weighted fusion: [B, N, num_views, 1] * [B, N, num_views, C]
        fused_features = (view_weights.unsqueeze(-1) * stacked).sum(dim=2)

        return fused_features, view_weights


class CrossViewConsistencyLoss(nn.Module):
    """
    Cross-view consistency loss to ensure features from different views
    that correspond to the same 3D point are similar.

    This helps mitigate geometric information loss during projection.
    """

    def __init__(self, margin=0.1, temperature=0.07):
        super().__init__()
        self.margin = margin
        self.temperature = temperature

    def forward(self, view_features, point_coords):
        """
        Args:
            view_features: list of [B, N, C] tensors from each view
            point_coords: [B, N, 3] 3D point coordinates

        Returns:
            consistency_loss: scalar tensor
        """
        num_views = len(view_features)
        B, N, C = view_features[0].shape

        total_loss = 0.0
        num_pairs = 0

        # Compute pairwise consistency between views
        for i in range(num_views):
            for j in range(i + 1, num_views):
                # Normalize features for cosine similarity
                f_i = F.normalize(view_features[i], dim=-1)
                f_j = F.normalize(view_features[j], dim=-1)

                # Same point from different views should have similar features
                # [B, N] cosine similarity
                similarity = (f_i * f_j).sum(dim=-1)

                # Contrastive loss: maximize similarity for same point
                loss = -torch.log(
                    torch.exp(similarity / self.temperature) /
                    (torch.exp(similarity / self.temperature) +
                     torch.exp((1 - similarity) / self.temperature))
                ).mean()

                total_loss += loss
                num_pairs += 1

        return total_loss / num_pairs if num_pairs > 0 else 0.0


class DepthAwareProjection(nn.Module):
    """
    Depth-aware projection that preserves depth information during 2D projection.

    Key improvements:
    1. Uses depth as an additional channel instead of just RGB
    2. Applies depth-weighted feature aggregation
    3. Maintains depth ordering for occlusion handling
    """

    def __init__(self, img_size=224, num_channels=4):
        super().__init__()
        self.img_size = img_size
        self.num_channels = num_channels  # RGB + Depth

        # Learnable depth encoding
        self.depth_encoder = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 16)
        )

        # ImageNet normalization params
        self.register_buffer('img_mean', torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer('img_std', torch.tensor([0.229, 0.224, 0.225]))

        # Point densification offsets (5x5 neighborhood)
        offsets = []
        for i in range(-2, 3):
            for j in range(-2, 3):
                offsets.append([i, j])
        self.register_buffer('img_offset', torch.tensor(offsets, dtype=torch.float32))

    def forward(self, pc, return_depth_map=False):
        """
        Args:
            pc: [B, N, 3] point cloud (x, y, z)
            return_depth_map: whether to return separate depth map

        Returns:
            img_norm: [B, 3, H, W] normalized image
            depth_map: [B, 1, H, W] depth map (optional)
            projection_info: dict with projection parameters
        """
        B, N, _ = pc.shape
        device = pc.device

        # Calculate range and grid size
        pc_range = pc.max(dim=1)[0] - pc.min(dim=1)[0]  # [B, 3]
        grid_size = pc_range[:, :2].max(dim=-1)[0] / (self.img_size - 3)  # [B]

        # Point indexing
        pc_min = pc.min(dim=1)[0][:, :2].unsqueeze(1)  # [B, 1, 2]
        grid_size = grid_size.unsqueeze(1).unsqueeze(2)  # [B, 1, 1]
        idx_xy = torch.floor((pc[:, :, :2] - pc_min) / grid_size)  # [B, N, 2]

        # Point densification
        idx_xy_dense = (idx_xy.unsqueeze(2) +
                       self.img_offset.unsqueeze(0).unsqueeze(0)).view(B, N * 25, 2) + 1

        # Center object in image
        idx_xy_dense_center = torch.floor(
            (idx_xy_dense.max(dim=1)[0] + idx_xy_dense.min(dim=1)[0]) / 2
        ).int()
        offset_x = self.img_size / 2 - idx_xy_dense_center[:, 0:1] - 1
        offset_y = self.img_size / 2 - idx_xy_dense_center[:, 1:2] - 1
        idx_xy_dense_offset = idx_xy_dense + torch.cat([offset_x, offset_y], dim=1).unsqueeze(1)

        # Extract depth (z-coordinate) and normalize
        z_values = pc[:, :, 2:3]  # [B, N, 1]
        z_min = z_values.min(dim=1, keepdim=True)[0]
        z_max = z_values.max(dim=1, keepdim=True)[0]
        z_normalized = (z_values - z_min) / (z_max - z_min + 1e-8)  # [0, 1]

        # Expand features with depth information
        # RGB channels use normalized depth, depth channel uses raw normalized depth
        f_dense_rgb = z_normalized.repeat(1, 1, 3)  # [B, N, 3]
        f_dense_rgb = f_dense_rgb.unsqueeze(2).expand(-1, -1, 25, -1).reshape(B, N * 25, 3)

        f_dense_depth = z_normalized.unsqueeze(2).expand(-1, -1, 25, -1).reshape(B, N * 25, 1)

        # Boundary handling
        idx_xy_dense_offset = idx_xy_dense_offset.clamp(0, self.img_size - 1)

        # Convert to 1D index
        new_idx = (idx_xy_dense_offset[:, :, 0] * self.img_size +
                   idx_xy_dense_offset[:, :, 1]).long()

        # Scatter aggregate RGB features
        img_rgb = scatter(f_dense_rgb, new_idx, dim=1, reduce='mean',
                          dim_size=self.img_size * self.img_size)

        # Scatter aggregate depth (use min for front-most depth)
        img_depth = scatter(f_dense_depth, new_idx, dim=1, reduce='min',
                           dim_size=self.img_size * self.img_size)

        # Handle empty pixels in depth map
        img_depth = torch.where(img_depth == 0,
                               torch.ones_like(img_depth),
                               img_depth)

        # Reshape to image format
        img_rgb = img_rgb.reshape(B, self.img_size, self.img_size, 3).permute(0, 3, 1, 2)
        img_depth = img_depth.reshape(B, self.img_size, self.img_size, 1).permute(0, 3, 1, 2)

        # Normalize RGB image
        img_rgb = torch.sigmoid(img_rgb)
        mean_vec = self.img_mean.view(1, 3, 1, 1)
        std_vec = self.img_std.view(1, 3, 1, 1)
        img_norm = (img_rgb - mean_vec) / std_vec

        projection_info = {
            'pc_min': pc_min,
            'grid_size': grid_size,
            'offsets': (offset_x, offset_y),
            'z_range': (z_min.squeeze(), z_max.squeeze())
        }

        if return_depth_map:
            return img_norm, img_depth, projection_info
        else:
            return img_norm, projection_info


class MultiViewEncoder(nn.Module):
    """
    Enhanced multi-view encoder with:
    1. Configurable number of views (3 orthogonal + optional diagonal)
    2. Adaptive view fusion
    3. Cross-view consistency
    4. Depth-aware projection
    """

    def __init__(self,
                 img_size=224,
                 num_orthogonal_views=3,
                 add_diagonal_views=True,
                 use_adaptive_fusion=True,
                 use_depth_aware=True,
                 feat_dim=512):
        super().__init__()

        self.img_size = img_size
        self.num_orthogonal_views = num_orthogonal_views
        self.add_diagonal_views = add_diagonal_views
        self.use_adaptive_fusion = use_adaptive_fusion
        self.use_depth_aware = use_depth_aware

        # Calculate total number of views
        self.num_views = num_orthogonal_views
        if add_diagonal_views:
            self.num_views += 4  # 4 diagonal views

        # Diagonal view rotation matrices (45 degrees)
        if add_diagonal_views:
            self.register_buffer('diagonal_rotations', self._create_diagonal_rotations())

        # Projection module
        if use_depth_aware:
            self.projector = DepthAwareProjection(img_size)
        else:
            self.projector = None

        # Adaptive fusion module
        if use_adaptive_fusion:
            self.view_fusion = AdaptiveViewFusion(
                num_views=self.num_views,
                feat_dim=feat_dim,
                hidden_dim=128
            )

        # Cross-view consistency loss
        self.consistency_loss = CrossViewConsistencyLoss()

        # ImageNet normalization (for non-depth-aware projection)
        self.register_buffer('img_mean', torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer('img_std', torch.tensor([0.229, 0.224, 0.225]))

        # Point densification offsets
        offsets = []
        for i in range(-2, 3):
            for j in range(-2, 3):
                offsets.append([i, j])
        self.register_buffer('img_offset', torch.tensor(offsets, dtype=torch.float32))

    def _create_diagonal_rotations(self):
        """Create rotation matrices for 4 diagonal views (45 degrees)."""
        angle = math.pi / 4  # 45 degrees
        rotations = []

        # Rotation around Z-axis by 45 degrees
        rot_z = torch.tensor([
            [math.cos(angle), -math.sin(angle), 0],
            [math.sin(angle), math.cos(angle), 0],
            [0, 0, 1]
        ])
        rotations.append(rot_z)

        # Rotation around X-axis by 45 degrees
        rot_x = torch.tensor([
            [1, 0, 0],
            [0, math.cos(angle), -math.sin(angle)],
            [0, math.sin(angle), math.cos(angle)]
        ])
        rotations.append(rot_x)

        # Rotation around Y-axis by 45 degrees
        rot_y = torch.tensor([
            [math.cos(angle), 0, math.sin(angle)],
            [0, 1, 0],
            [-math.sin(angle), 0, math.cos(angle)]
        ])
        rotations.append(rot_y)

        # Combined rotation (isometric-like view)
        rot_combined = rot_x @ rot_z
        rotations.append(rot_combined)

        return torch.stack(rotations)  # [4, 3, 3]

    def get_view_transforms(self, pts):
        """
        Generate transformed point clouds for all views.

        Args:
            pts: [B, N, 3] original point cloud

        Returns:
            view_pts: list of [B, N, 3] transformed point clouds
        """
        view_pts = []

        # Orthogonal views (standard I2P-MAE approach)
        # View 1: XY plane (project along Z)
        view_pts.append(pts)

        # View 2: XZ plane (project along Y)
        pts_xz = torch.cat((pts[..., 2:3], pts[..., 0:2]), dim=-1)
        view_pts.append(pts_xz)

        # View 3: YZ plane (project along X)
        pts_yz = torch.cat((pts[..., 1:3], pts[..., 0:1]), dim=-1)
        view_pts.append(pts_yz)

        # Diagonal views (if enabled)
        if self.add_diagonal_views:
            for i in range(4):
                rot_matrix = self.diagonal_rotations[i]  # [3, 3]
                # Apply rotation: [B, N, 3] @ [3, 3]^T = [B, N, 3]
                pts_rotated = torch.matmul(pts, rot_matrix.t())
                view_pts.append(pts_rotated)

        return view_pts

    def proj2img_simple(self, pc):
        """Standard projection (non-depth-aware)."""
        B, N, _ = pc.shape
        device = pc.device

        # Calculate range
        pc_range = pc.max(dim=1)[0] - pc.min(dim=1)[0]
        grid_size = pc_range[:, :2].max(dim=-1)[0] / (self.img_size - 3)

        # Point index
        pc_min = pc.min(dim=1)[0][:, :2].unsqueeze(1)
        grid_size = grid_size.unsqueeze(1).unsqueeze(2)
        idx_xy = torch.floor((pc[:, :, :2] - pc_min) / grid_size)

        # Point densify
        idx_xy_dense = (idx_xy.unsqueeze(2) +
                       self.img_offset.unsqueeze(0).unsqueeze(0).to(device)).view(B, N * 25, 2) + 1

        # Center object
        idx_xy_dense_center = torch.floor(
            (idx_xy_dense.max(dim=1)[0] + idx_xy_dense.min(dim=1)[0]) / 2
        ).int()
        offset_x = self.img_size / 2 - idx_xy_dense_center[:, 0:1] - 1
        offset_y = self.img_size / 2 - idx_xy_dense_center[:, 1:2] - 1
        idx_xy_dense_offset = idx_xy_dense + torch.cat([offset_x, offset_y], dim=1).unsqueeze(1)

        # Feature expansion (use z-coordinate as intensity)
        f_dense = pc[:, :, 2:3].repeat(1, 1, 3)
        f_dense = f_dense.unsqueeze(2).expand(-1, -1, 25, -1).reshape(B, N * 25, 3)

        # Boundary handling
        idx_xy_dense_offset = idx_xy_dense_offset.clamp(0, self.img_size - 1)

        # 1D index
        new_idx = (idx_xy_dense_offset[:, :, 0] * self.img_size +
                   idx_xy_dense_offset[:, :, 1]).long()

        # Scatter
        img = scatter(f_dense, new_idx, dim=1, reduce='sum',
                     dim_size=self.img_size * self.img_size)
        img = img.reshape(B, self.img_size, self.img_size, 3).permute(0, 3, 1, 2)

        # Normalize
        img = torch.sigmoid(img)
        mean_vec = self.img_mean.view(1, 3, 1, 1)
        std_vec = self.img_std.view(1, 3, 1, 1)
        img_norm = (img - mean_vec) / std_vec

        return img_norm, pc_min, grid_size, (offset_x, offset_y)

    def I2P(self, pc, f, pc_min, grid_size, offsets):
        """Image-to-Point back-projection."""
        B, N, _ = pc.shape

        # Point index
        idx_xy = torch.floor((pc[:, :, :2] - pc_min) / grid_size)
        idx_xy_dense = idx_xy + 1

        # Apply offsets
        idx_xy_dense_offset = idx_xy_dense + torch.cat(offsets, dim=1).unsqueeze(1)

        # Expand image features
        B, C, H, W = f.shape
        f_dense = F.interpolate(f, size=(self.img_size, self.img_size), mode='bicubic')
        f_dense = f_dense.reshape(B, C, -1).permute(0, 2, 1)

        # Boundary check
        idx_xy_dense_offset = idx_xy_dense_offset.clamp(0, self.img_size - 1)

        # 1D index
        new_idx = (idx_xy_dense_offset[:, :, 0] * self.img_size +
                   idx_xy_dense_offset[:, :, 1]).long()

        # Gather features
        out = torch.gather(f_dense, 1, new_idx.unsqueeze(-1).expand(-1, -1, C))
        return out

    def forward(self, pts, clip_model):
        """
        Full multi-view encoding pipeline.

        Args:
            pts: [B, N, 3] input point cloud
            clip_model: pre-trained CLIP model for feature extraction

        Returns:
            spatial_features: [B, N, C] back-projected features
            spatial_saliency: [B, N] attention-weighted saliency
            view_weights: [B, N, num_views] view fusion weights
            consistency_loss: cross-view consistency loss
        """
        B, N, _ = pts.shape

        # Get all view transforms
        view_pts = self.get_view_transforms(pts)

        # Project all views and extract features
        all_imgs = []
        all_proj_info = []

        for view_pc in view_pts:
            if self.use_depth_aware and self.projector is not None:
                img, proj_info = self.projector(view_pc)
            else:
                img, pc_min, grid_size, offsets = self.proj2img_simple(view_pc)
                proj_info = {
                    'pc_min': pc_min,
                    'grid_size': grid_size,
                    'offsets': offsets
                }
            all_imgs.append(img)
            all_proj_info.append(proj_info)

        # Batch all images for CLIP
        imgs_batch = torch.cat(all_imgs, dim=0)  # [num_views * B, 3, 224, 224]

        with torch.no_grad():
            img_feats, img_sals = clip_model.encode_image(imgs_batch)
            img_feats = img_feats.float()  # [num_views * B, C, H, W]
            img_sals = img_sals.float()[:, 0, 1:]  # [num_views * B, 196]
            img_sals = img_sals.reshape(-1, 1, 14, 14)

        # Split by views
        view_feats = torch.chunk(img_feats, self.num_views, dim=0)
        view_sals = torch.chunk(img_sals, self.num_views, dim=0)

        # Back-project to 3D for each view
        spatial_feats_list = []
        spatial_sals_list = []

        for i, (view_pc, view_feat, view_sal, proj_info) in enumerate(
            zip(view_pts, view_feats, view_sals, all_proj_info)
        ):
            # Back-project features
            spatial_feat = self.I2P(
                view_pc, view_feat,
                proj_info['pc_min'], proj_info['grid_size'], proj_info['offsets']
            )
            spatial_feats_list.append(spatial_feat)

            # Back-project saliency
            spatial_sal = self.I2P(
                view_pc, view_sal,
                proj_info['pc_min'], proj_info['grid_size'], proj_info['offsets']
            )
            spatial_sals_list.append(spatial_sal.squeeze(-1))

        # Compute cross-view consistency loss
        cv_loss = self.consistency_loss(spatial_feats_list, pts)

        # Adaptive fusion
        if self.use_adaptive_fusion:
            # Fuse features
            fused_feats, feat_weights = self.view_fusion(spatial_feats_list, pts)

            # Fuse saliency using same weights
            stacked_sals = torch.stack(spatial_sals_list, dim=2)  # [B, N, num_views]
            fused_sals = (feat_weights * stacked_sals).sum(dim=-1)  # [B, N]

            view_weights = feat_weights
        else:
            # Simple average (original approach)
            fused_feats = torch.stack(spatial_feats_list, dim=0).mean(dim=0)
            fused_sals = torch.stack(spatial_sals_list, dim=0).mean(dim=0)
            view_weights = None

        return fused_feats, fused_sals, view_weights, cv_loss


class ViewAttentionPooling(nn.Module):
    """
    Attention-based pooling across views for final feature aggregation.

    This provides an alternative to averaging or max pooling when combining
    features from multiple views.
    """

    def __init__(self, feat_dim, num_views, num_heads=4):
        super().__init__()
        self.num_views = num_views
        self.num_heads = num_heads

        # Cross-view attention
        self.view_attention = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=num_heads,
            batch_first=True
        )

        # Learnable view tokens
        self.view_tokens = nn.Parameter(torch.randn(1, num_views, feat_dim) * 0.02)

        # Output projection
        self.output_proj = nn.Linear(feat_dim, feat_dim)
        self.norm = nn.LayerNorm(feat_dim)

    def forward(self, view_features):
        """
        Args:
            view_features: list of [B, N, C] tensors from each view

        Returns:
            pooled_features: [B, N, C] view-attentioned features
        """
        B, N, C = view_features[0].shape

        # Stack views: [B, N, num_views, C]
        stacked = torch.stack(view_features, dim=2)

        # Reshape for attention: [B*N, num_views, C]
        stacked = stacked.reshape(B * N, self.num_views, C)

        # Add view tokens
        view_tokens = self.view_tokens.expand(B * N, -1, -1)

        # Cross-attention: query with view tokens, key/value from features
        attended, _ = self.view_attention(view_tokens, stacked, stacked)

        # Average attended views
        pooled = attended.mean(dim=1)  # [B*N, C]

        # Project and normalize
        pooled = self.output_proj(pooled)
        pooled = self.norm(pooled)

        # Reshape back: [B, N, C]
        pooled = pooled.reshape(B, N, C)

        return pooled


# Utility function to integrate with existing I2P-MAE
def create_enhanced_multiview_encoder(config):
    """
    Factory function to create enhanced multi-view encoder.

    Args:
        config: model configuration with optional multiview settings

    Returns:
        MultiViewEncoder instance
    """
    # Default settings
    settings = {
        'img_size': 224,
        'num_orthogonal_views': 3,
        'add_diagonal_views': getattr(config, 'add_diagonal_views', False),
        'use_adaptive_fusion': getattr(config, 'use_adaptive_fusion', True),
        'use_depth_aware': getattr(config, 'use_depth_aware', False),
        'feat_dim': getattr(config.clip_config, 'feat_dim', 512)
    }

    return MultiViewEncoder(**settings)
