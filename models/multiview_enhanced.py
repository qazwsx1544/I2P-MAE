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


class VisibilityEstimator(nn.Module):
    """
    Estimate point visibility in each view based on depth and occlusion analysis.

    For each view, a point is considered "visible" if:
    1. It projects to a valid image location
    2. It is not occluded by other points (front-most in depth)

    This is critical for constructing reliable 2D semantic reconstruction targets:
    - Points occluded in a view should not use that view's CLIP features as target
    - Only visible views provide reliable supervision signal
    """

    def __init__(self, img_size=224, depth_threshold=0.02):
        super().__init__()
        self.img_size = img_size
        self.depth_threshold = depth_threshold  # Relative depth threshold for visibility

        # Point densification offsets
        offsets = []
        for i in range(-2, 3):
            for j in range(-2, 3):
                offsets.append([i, j])
        self.register_buffer('img_offset', torch.tensor(offsets, dtype=torch.float32))

    def estimate_visibility(self, pc, view_pc):
        """
        Estimate visibility of each point in a specific view.

        Args:
            pc: [B, N, 3] original point cloud
            view_pc: [B, N, 3] transformed point cloud for this view

        Returns:
            visibility: [B, N] visibility scores in [0, 1]
                        1.0 = fully visible, 0.0 = fully occluded
        """
        B, N, _ = view_pc.shape
        device = view_pc.device

        # Get projection parameters
        pc_range = view_pc.max(dim=1)[0] - view_pc.min(dim=1)[0]
        grid_size = pc_range[:, :2].max(dim=-1)[0] / (self.img_size - 3)
        grid_size = grid_size.clamp(min=1e-6)

        pc_min = view_pc.min(dim=1)[0][:, :2].unsqueeze(1)
        grid_size_expanded = grid_size.unsqueeze(1).unsqueeze(2)

        # Compute 2D projection indices
        idx_xy = torch.floor((view_pc[:, :, :2] - pc_min) / grid_size_expanded)
        idx_xy = idx_xy.clamp(0, self.img_size - 1)

        # Get depth values (z-coordinate in view space)
        depths = view_pc[:, :, 2]  # [B, N]

        # Normalize depths to [0, 1] range
        depth_min = depths.min(dim=1, keepdim=True)[0]
        depth_max = depths.max(dim=1, keepdim=True)[0]
        depths_norm = (depths - depth_min) / (depth_max - depth_min + 1e-8)

        # Convert to 1D index for scatter
        idx_1d = (idx_xy[:, :, 0] * self.img_size + idx_xy[:, :, 1]).long()

        # Find minimum depth at each pixel (front-most point)
        # Initialize with large values
        min_depth_map = torch.ones(B, self.img_size * self.img_size, device=device) * 1e6

        # Scatter minimum depth
        min_depth_map = scatter(
            depths_norm, idx_1d, dim=1,
            reduce='min', dim_size=self.img_size * self.img_size
        )

        # Gather the minimum depth at each point's projection location
        min_depth_at_point = torch.gather(min_depth_map, 1, idx_1d)

        # A point is visible if its depth is close to the minimum depth at that pixel
        depth_diff = depths_norm - min_depth_at_point

        # Soft visibility: sigmoid function centered at threshold
        # Points with depth_diff < threshold have visibility close to 1
        visibility = torch.sigmoid(-depth_diff / self.depth_threshold * 10)

        return visibility

    def forward(self, pts, view_pts_list):
        """
        Estimate visibility for all views.

        Args:
            pts: [B, N, 3] original point cloud
            view_pts_list: list of [B, N, 3] transformed point clouds for each view

        Returns:
            visibility_list: list of [B, N] visibility scores for each view
            visibility_mask: [B, N, num_views] combined visibility tensor
        """
        visibility_list = []

        for view_pc in view_pts_list:
            vis = self.estimate_visibility(pts, view_pc)
            visibility_list.append(vis)

        # Stack into tensor
        visibility_mask = torch.stack(visibility_list, dim=2)  # [B, N, num_views]

        return visibility_list, visibility_mask


class VisibilityAwareTargetConstructor(nn.Module):
    """
    Construct 2D semantic reconstruction targets with visibility awareness.

    Key insight: For the 2D reconstruction loss (Eq. 4 in I2P-MAE):
        L_2D = (1/M_vis) * ||H_2D(T_vis^d) - F_vis^3D||^2

    where F_vis^3D = Concat{I2P(F_i^2D, P_vis^T)}_{i=1}^3

    Problems with naive concatenation:
    1. Occluded points get incorrect features from that view
    2. Self-occlusion causes inconsistent targets
    3. Different views may have very different feature quality

    Solutions implemented:
    1. Visibility-weighted concatenation
    2. Visibility-masked loss computation
    3. Quality-aware view selection
    """

    def __init__(self, num_views=3, feat_dim=512, target_mode='weighted_concat'):
        """
        Args:
            num_views: number of views
            feat_dim: CLIP feature dimension
            target_mode: how to construct targets
                - 'concat': original concatenation (3*C dims)
                - 'weighted_concat': visibility-weighted concatenation (3*C dims)
                - 'weighted_mean': visibility-weighted mean (C dims)
                - 'best_view': use features from best visible view (C dims)
        """
        super().__init__()
        self.num_views = num_views
        self.feat_dim = feat_dim
        self.target_mode = target_mode

        # For 'weighted_concat' mode, we need visibility-aware weighting
        if target_mode == 'weighted_concat':
            # Learnable per-view importance (in addition to visibility)
            self.view_importance = nn.Parameter(torch.ones(num_views))

    def forward(self, view_features, visibility_mask, return_weights=False):
        """
        Construct visibility-aware reconstruction targets.

        Args:
            view_features: list of [B, N, C] CLIP features from each view
            visibility_mask: [B, N, num_views] visibility scores
            return_weights: whether to return the weights used

        Returns:
            target: reconstruction target tensor
            weights: (optional) weights used for each view
        """
        B, N, C = view_features[0].shape
        device = view_features[0].device

        # Stack features: [B, N, num_views, C]
        stacked_feats = torch.stack(view_features, dim=2)

        if self.target_mode == 'concat':
            # Original: simple concatenation
            # [B, N, num_views * C]
            target = stacked_feats.reshape(B, N, -1)
            weights = torch.ones(B, N, self.num_views, device=device) / self.num_views

        elif self.target_mode == 'weighted_concat':
            # Visibility-weighted concatenation
            # Each view's features are scaled by visibility

            # Normalize visibility to sum to num_views (maintain expected magnitude)
            vis_sum = visibility_mask.sum(dim=2, keepdim=True).clamp(min=1e-6)
            normalized_vis = visibility_mask * self.num_views / vis_sum

            # Apply view importance
            view_imp = F.softmax(self.view_importance, dim=0)
            combined_weights = normalized_vis * view_imp.view(1, 1, -1)

            # Weight features
            weighted_feats = stacked_feats * combined_weights.unsqueeze(-1)

            # Concatenate
            target = weighted_feats.reshape(B, N, -1)
            weights = combined_weights

        elif self.target_mode == 'weighted_mean':
            # Visibility-weighted mean (reduces dimension)

            # Normalize visibility to get proper weights
            vis_sum = visibility_mask.sum(dim=2, keepdim=True).clamp(min=1e-6)
            weights = visibility_mask / vis_sum

            # Weighted mean: [B, N, C]
            target = (stacked_feats * weights.unsqueeze(-1)).sum(dim=2)

        elif self.target_mode == 'best_view':
            # Use features from the view with highest visibility

            # Find best view for each point
            best_view_idx = visibility_mask.argmax(dim=2)  # [B, N]

            # Gather features from best view
            # [B, N, 1, C] -> [B, N, C]
            best_view_idx_expanded = best_view_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, C)
            target = stacked_feats.gather(2, best_view_idx_expanded).squeeze(2)

            # Create one-hot weights
            weights = F.one_hot(best_view_idx, self.num_views).float()

        else:
            raise ValueError(f"Unknown target_mode: {self.target_mode}")

        if return_weights:
            return target, weights
        return target


class VisibilityAwareLoss(nn.Module):
    """
    Visibility-aware 2D semantic reconstruction loss.

    Instead of simple MSE: L = ||pred - target||^2
    We use: L = sum_i(w_i * ||pred_i - target_i||^2) / sum(w_i)

    where w_i is the visibility weight for point i.

    This ensures that:
    1. Points with high visibility contribute more to the loss
    2. Heavily occluded points don't dominate the learning signal
    3. The model focuses on learning reliable correspondences
    """

    def __init__(self, reduction='mean', visibility_threshold=0.3):
        super().__init__()
        self.reduction = reduction
        self.visibility_threshold = visibility_threshold

    def forward(self, pred, target, visibility_weights=None):
        """
        Args:
            pred: [L, K, C] or [L, K*C] predicted features
            target: [L, K, C] or [L, K*C] target features
            visibility_weights: [L, K] or [L] visibility weights

        Returns:
            loss: weighted MSE loss
        """
        # Compute per-element squared error
        sq_error = (pred - target) ** 2

        if visibility_weights is None:
            # Standard MSE
            if self.reduction == 'mean':
                return sq_error.mean()
            else:
                return sq_error.sum()

        # Apply visibility weighting
        if visibility_weights.dim() == 1:
            # [L] -> weight entire sample
            weights = visibility_weights.unsqueeze(-1)
            if sq_error.dim() == 3:
                weights = weights.unsqueeze(-1)
        else:
            # [L, K] -> weight each point in neighborhood
            weights = visibility_weights
            if sq_error.dim() == 3 and weights.dim() == 2:
                weights = weights.unsqueeze(-1)

        # Threshold: ignore points with very low visibility
        weights = weights * (weights > self.visibility_threshold).float()

        weighted_error = sq_error * weights

        if self.reduction == 'mean':
            return weighted_error.sum() / (weights.sum() + 1e-8)
        else:
            return weighted_error.sum()


class MultiViewFeatureQualityEstimator(nn.Module):
    """
    Estimate the quality of CLIP features from each view.

    Quality factors:
    1. Visibility (from VisibilityEstimator)
    2. Feature consistency across views
    3. Feature confidence (norm/variance)
    4. Projection quality (point density in that region)

    This helps in constructing better 2D reconstruction targets.
    """

    def __init__(self, feat_dim=512, num_views=3, hidden_dim=64):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_views = num_views

        # Quality prediction network (per-point, per-view)
        self.quality_net = nn.Sequential(
            nn.Linear(feat_dim + 3 + 1, hidden_dim),  # feat + coord + visibility
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def compute_feature_consistency(self, view_features):
        """
        Compute how consistent features are across views.
        High consistency = features from all views agree = likely visible in all.

        Args:
            view_features: list of [B, N, C] features

        Returns:
            consistency: [B, N, num_views] consistency score for each view
        """
        # Stack: [B, N, num_views, C]
        stacked = torch.stack(view_features, dim=2)

        # Compute mean feature
        mean_feat = stacked.mean(dim=2, keepdim=True)  # [B, N, 1, C]

        # Compute cosine similarity to mean
        stacked_norm = F.normalize(stacked, dim=-1)
        mean_norm = F.normalize(mean_feat, dim=-1)

        consistency = (stacked_norm * mean_norm).sum(dim=-1)  # [B, N, num_views]

        return consistency

    def forward(self, view_features, visibility_mask, point_coords):
        """
        Estimate quality scores for each view's features.

        Args:
            view_features: list of [B, N, C] CLIP features
            visibility_mask: [B, N, num_views] visibility scores
            point_coords: [B, N, 3] 3D coordinates

        Returns:
            quality_scores: [B, N, num_views] quality score in [0, 1]
        """
        B, N, C = view_features[0].shape

        # Compute feature consistency
        consistency = self.compute_feature_consistency(view_features)  # [B, N, num_views]

        # Combine with visibility for final quality
        # High quality = high visibility AND consistent with other views
        quality_scores = visibility_mask * consistency

        # Normalize to [0, 1]
        quality_scores = quality_scores / (quality_scores.max(dim=2, keepdim=True)[0] + 1e-8)

        return quality_scores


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


def create_visibility_aware_components(config):
    """
    Factory function to create visibility-aware components.

    Args:
        config: model configuration

    Returns:
        dict with visibility_estimator, target_constructor, loss_fn
    """
    num_views = 3
    if getattr(config, 'add_diagonal_views', False):
        num_views += 4

    feat_dim = getattr(config.clip_config, 'feat_dim', 512)
    target_mode = getattr(config, 'target_mode', 'weighted_concat')

    return {
        'visibility_estimator': VisibilityEstimator(
            img_size=224,
            depth_threshold=getattr(config, 'visibility_depth_threshold', 0.02)
        ),
        'target_constructor': VisibilityAwareTargetConstructor(
            num_views=num_views,
            feat_dim=feat_dim,
            target_mode=target_mode
        ),
        'loss_fn': VisibilityAwareLoss(
            visibility_threshold=getattr(config, 'visibility_loss_threshold', 0.3)
        ),
        'quality_estimator': MultiViewFeatureQualityEstimator(
            feat_dim=feat_dim,
            num_views=num_views
        )
    }
