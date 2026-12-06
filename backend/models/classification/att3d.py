"""
backend/models/classification/att3d.py
=======================================
Att3DNet — Lightweight 3D CNN with 3D Spatial Attention and differentiable
mid-level Grad-CAM for Contrastive Explainability Learning (CEL-3D) and
mask-guided attention regularization.

Architecture (32^3 input crops):
  - Block 1: Conv3d(1 -> 16, 3x3x3, pad=1) + BN + ReLU + MaxPool3d(2)   -> (B, 16, 16, 16, 16)
  - Block 2: Conv3d(16 -> 32, 3x3x3, pad=1) + BN + ReLU + MaxPool3d(2)  -> (B, 32, 8, 8, 8)
  - Optional SpatialAttention3D (avg + max channel pool -> Conv3d(2->1, k=7) -> Sigmoid)
  - Block 3: Conv3d(32 -> 64, 3x3x3, pad=1) + BN + ReLU + MaxPool3d(2)  -> (B, 64, 4, 4, 4)
  - Block 4: Conv3d(64 -> 128, 3x3x3, pad=1) + BN + ReLU + MaxPool3d(2) -> (B, 128, 2, 2, 2)
  - Global Average Pool -> Linear(128, 256) + ReLU + Dropout(0.3) + Linear(256, 2)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttention3D(nn.Module):
    """3D spatial attention: channel avg + max concat -> 3D conv -> sigmoid."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv3d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        attn = self.sigmoid(self.conv(concat))
        return x * attn, attn


class ConvBlock3D(nn.Module):
    """3D Conv + BatchNorm + ReLU + MaxPool3d(2)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.relu(self.bn(self.conv(x))))


class Att3DNet(nn.Module):
    """3D CNN with optional mid-level 3D spatial attention for 32^3 nodule crops."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        use_attention: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.use_attention = use_attention
        self.block1 = ConvBlock3D(in_channels, 16)
        self.block2 = ConvBlock3D(16, 32)
        self.spatial_attn = SpatialAttention3D(kernel_size=7) if use_attention else None
        self.block3 = ConvBlock3D(32, 64)
        self.block4 = ConvBlock3D(64, 128)
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x1 = self.block1(x)
        x2 = self.block2(x1)
        if self.spatial_attn is not None:
            x2_att, attn_map = self.spatial_attn(x2)
        else:
            x2_att = x2
            attn_map = torch.ones((x2.shape[0], 1, *x2.shape[2:]), device=x2.device, dtype=x2.dtype)
        x3 = self.block3(x2_att)
        x4 = self.block4(x3)
        feat = self.gap(x4).flatten(1)
        logits = self.classifier(feat)
        return logits, {"mid_feat": x2_att, "attn_map": attn_map, "last_feat": x4}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


def compute_differentiable_gradcam3d(
    logits: torch.Tensor,
    feature_map: torch.Tensor,
    target_class: int = 1,
    create_graph: bool = True,
) -> torch.Tensor:
    """
    Computes per-sample differentiable 3D Grad-CAM from a mid-level feature map.
    Returns tensor of shape (B, D, H, W) normalized per-sample to [0, 1].
    """
    target_scores = logits[:, target_class].sum()
    grads = torch.autograd.grad(
        outputs=target_scores,
        inputs=feature_map,
        create_graph=create_graph,
        retain_graph=True,
    )[0]
    weights = grads.mean(dim=(2, 3, 4), keepdim=True)
    cam = F.relu((weights * feature_map).sum(dim=1))
    # Per-sample min-max normalization
    b = cam.shape[0]
    flat = cam.view(b, -1)
    c_min = flat.min(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
    c_max = flat.max(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
    return (cam - c_min) / (c_max - c_min + 1e-6)


def cel_contrastive_loss(
    cams: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.7,
    max_pairs: int = 8,
) -> torch.Tensor:
    """
    Contrastive Explainability Learning (CEL) loss adapted to 3D Grad-CAM maps:
      - Downsamples maps to 4x4x4 and L2-normalizes per sample.
      - Positive-positive / negative-negative pairs are pulled closer;
        positive-negative pairs are pushed apart up to `margin`.
    """
    pos_idx = torch.where(labels == 1)[0]
    neg_idx = torch.where(labels == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return cams.new_tensor(0.0)

    down = F.adaptive_avg_pool3d(cams.unsqueeze(1), (4, 4, 4)).flatten(1)
    normed = F.normalize(down + 1e-8, p=2, dim=1)

    losses = []
    # Cross-class pairs (push apart up to margin)
    n_cross = min(max_pairs, len(pos_idx), len(neg_idx))
    for i in range(n_cross):
        dist = torch.norm(normed[pos_idx[i]] - normed[neg_idx[i]], p=2)
        losses.append(F.relu(margin - dist) ** 2)

    # Same-class positive pairs (pull together)
    if len(pos_idx) >= 2:
        n_same = min(max_pairs, len(pos_idx) - 1)
        for i in range(n_same):
            dist = torch.norm(normed[pos_idx[i]] - normed[pos_idx[i + 1]], p=2)
            losses.append(dist ** 2)

    if not losses:
        return cams.new_tensor(0.0)
    return torch.stack(losses).mean()


def mask_guided_attention_loss(
    cams: torch.Tensor,
    nodule_masks: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    Penalizes Grad-CAM activation mass falling outside the annotated nodule sphere
    on positive crops (`nodule_masks` in {0, 1} at input 32^3 or cam resolution).
    """
    pos_idx = torch.where(labels == 1)[0]
    if len(pos_idx) == 0:
        return cams.new_tensor(0.0)

    pos_cams = cams[pos_idx]
    pos_masks = nodule_masks[pos_idx].float()
    if pos_masks.shape[1:] != pos_cams.shape[1:]:
        pos_masks = F.interpolate(
            pos_masks.unsqueeze(1),
            size=pos_cams.shape[1:],
            mode="nearest",
        ).squeeze(1)

    outside = (1.0 - pos_masks) * pos_cams
    total_mass = pos_cams.sum(dim=(1, 2, 3)) + 1e-6
    outside_ratio = outside.sum(dim=(1, 2, 3)) / total_mass
    return outside_ratio.mean()
