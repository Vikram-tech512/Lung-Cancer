"""
backend/models/segmentation/unet3d/model.py
============================================
3D U-Net for volumetric lung field and pulmonary nodule segmentation.

Architecture (Ronneberger et al., 2015 — 3D extension):
  Encoder: 4 resolution levels, channels [base_ch, 2*base_ch, 4*base_ch, 8*base_ch]
  Bottleneck: 16*base_ch channels with 3D spatial dropout
  Decoder: 4 upsampling levels with skip connections
  Output: raw logits of shape (B, num_classes, D, H, W)

Target contract (default num_classes=3):
  Class 0: background
  Class 1: lung_field
  Class 2: pulmonary_nodule

Binary mode (num_classes=1) is also supported for single-target checkpoints.

NOTE: An initialized model with random weights is NOT trained and does NOT
produce clinically meaningful segmentation. Load a validated checkpoint via
`load_checkpoint_strict()` before inference.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


SEGMENTATION_CLASS_BACKGROUND = 0
SEGMENTATION_CLASS_LUNG = 1
SEGMENTATION_CLASS_NODULE = 2

SEGMENTATION_CLASS_NAMES: Tuple[str, ...] = (
    "background",
    "lung_field",
    "pulmonary_nodule",
)

SEGMENTATION_CLASS_MAP: Dict[int, str] = {
    SEGMENTATION_CLASS_BACKGROUND: "background",
    SEGMENTATION_CLASS_LUNG: "lung_field",
    SEGMENTATION_CLASS_NODULE: "pulmonary_nodule",
}


# ─────────────────────────────────────────────────────────────
#  Building blocks (preserved)
# ─────────────────────────────────────────────────────────────

class ConvBnRelu3d(nn.Module):
    """Conv3d → BatchNorm3d → ReLU (pre-activation friendly)."""
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3,
                 stride: int = 1, padding: int = 1, bias: bool = False):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel, stride=stride,
                      padding=padding, bias=bias),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DoubleConv3d(nn.Module):
    """Two consecutive ConvBnRelu3d blocks (standard U-Net unit)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvBnRelu3d(in_ch, out_ch),
            ConvBnRelu3d(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EncoderBlock(nn.Module):
    """MaxPool3d(2,2,2) → DoubleConv3d."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.conv = DoubleConv3d(in_ch, out_ch)

    def forward(self, x: torch.Tensor):
        pooled = self.pool(x)
        out = self.conv(pooled)
        return out


class DecoderBlock(nn.Module):
    """Trilinear upsample ×2 → concat skip → DoubleConv3d."""
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True)
        self.conv = DoubleConv3d(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad if spatial dims mismatch (odd input dimensions at boundaries)
        diff = [skip.shape[i] - x.shape[i] for i in range(2, 5)]
        x = F.pad(x, [0, diff[2], 0, diff[1], 0, diff[0]])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# ─────────────────────────────────────────────────────────────
#  3D U-Net
# ─────────────────────────────────────────────────────────────

class UNet3D(nn.Module):
    """3D U-Net for volumetric CT segmentation.

    Args:
        in_channels: Input channels (1 for CT).
        num_classes: 1 → sigmoid binary; 3 → softmax (background, lung_field, pulmonary_nodule).
        base_ch:     Channel count at the first encoder level (default 32).
        dropout_p:   Spatial dropout probability in bottleneck.
    """

    CHANNEL_MULTIPLIERS = (1, 2, 4, 8)   # relative to base_ch
    CLASS_NAMES = SEGMENTATION_CLASS_NAMES

    def __init__(self, in_channels: int = 1, num_classes: int = 3,
                 base_ch: int = 32, dropout_p: float = 0.2):
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")
        if base_ch < 1:
            raise ValueError(f"base_ch must be >= 1, got {base_ch}")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_ch = base_ch
        self.is_trained = False
        self.checkpoint_path: Optional[str] = None

        c = base_ch
        ch = [c * m for m in self.CHANNEL_MULTIPLIERS]

        # Encoder
        self.enc0 = DoubleConv3d(in_channels, ch[0])     # full res
        self.enc1 = EncoderBlock(ch[0], ch[1])
        self.enc2 = EncoderBlock(ch[1], ch[2])
        self.enc3 = EncoderBlock(ch[2], ch[3])

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.MaxPool3d(2, 2),
            DoubleConv3d(ch[3], ch[3] * 2),
            nn.Dropout3d(p=dropout_p),
        )

        # Decoder
        self.dec3 = DecoderBlock(ch[3] * 2, ch[3], ch[3])
        self.dec2 = DecoderBlock(ch[3], ch[2], ch[2])
        self.dec1 = DecoderBlock(ch[2], ch[1], ch[1])
        self.dec0 = DecoderBlock(ch[1], ch[0], ch[0])

        # Segmentation head
        self.head = nn.Conv3d(ch[0], num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 5:
            raise ValueError(
                f"UNet3D expects a 5D tensor (B, C, D, H, W), got shape {tuple(x.shape)}"
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"UNet3D expected {self.in_channels} input channel(s), got {x.shape[1]}"
            )
        if min(x.shape[2], x.shape[3], x.shape[4]) < 16:
            raise ValueError(
                f"UNet3D spatial dimensions must be >= 16 due to 4 pooling levels, "
                f"got {tuple(x.shape[2:])}"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input(x)
        s0 = self.enc0(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)

        b = self.bottleneck(s3)

        d3 = self.dec3(b, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        d0 = self.dec0(d1, s0)

        out = self.head(d0)
        if out.shape != (x.shape[0], self.num_classes, x.shape[2], x.shape[3], x.shape[4]):
            raise RuntimeError(
                f"UNet3D output shape mismatch: expected "
                f"{(x.shape[0], self.num_classes, x.shape[2], x.shape[3], x.shape[4])}, "
                f"got {tuple(out.shape)}"
            )
        return out

    @torch.no_grad()
    def predict_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Return sigmoid probabilities (num_classes=1) or softmax probabilities (num_classes>1)."""
        logits = self.forward(x)
        if self.num_classes == 1:
            return torch.sigmoid(logits)
        return torch.softmax(logits, dim=1)

    @torch.no_grad()
    def predict_mask(self, x: torch.Tensor,
                     threshold: float = 0.5) -> torch.Tensor:
        """Inference helper: returns integer mask of shape (B, 1, D, H, W)."""
        if not (0.0 < threshold < 1.0):
            raise ValueError(f"threshold must be in (0, 1), got {threshold}")
        probs = self.predict_probabilities(x)
        if self.num_classes == 1:
            return (probs > threshold).long()
        return torch.argmax(probs, dim=1, keepdim=True)

    @torch.no_grad()
    def predict_class_masks(
        self,
        x: torch.Tensor,
        threshold: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        """Return per-class binary masks keyed by class name."""
        mask = self.predict_mask(x, threshold=threshold).squeeze(1)  # (B, D, H, W)
        if self.num_classes == 1:
            return {
                "background": (mask == 0).long(),
                "foreground": (mask == 1).long(),
            }
        out: Dict[str, torch.Tensor] = {}
        for cls_idx in range(self.num_classes):
            name = SEGMENTATION_CLASS_MAP.get(cls_idx, f"class_{cls_idx}")
            out[name] = (mask == cls_idx).long()
        return out

    def load_checkpoint_strict(
        self,
        checkpoint_path: Union[str, Path],
        map_location: Union[str, torch.device] = "cpu",
    ) -> Dict[str, object]:
        """Strictly load a compatible checkpoint; raises on any mismatch.

        Refuses to silently ignore missing, unexpected, or mismatched-shape keys.
        """
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        state = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
        if isinstance(state, dict):
            sd = state.get("model_state_dict", state.get("state_dict", state))
            meta_classes = state.get("num_classes")
            meta_in_ch = state.get("in_channels")
            meta_base_ch = state.get("base_ch")
            if meta_classes is not None and int(meta_classes) != self.num_classes:
                raise RuntimeError(
                    f"Checkpoint num_classes mismatch: checkpoint={meta_classes}, model={self.num_classes}"
                )
            if meta_in_ch is not None and int(meta_in_ch) != self.in_channels:
                raise RuntimeError(
                    f"Checkpoint in_channels mismatch: checkpoint={meta_in_ch}, model={self.in_channels}"
                )
            if meta_base_ch is not None and int(meta_base_ch) != self.base_ch:
                raise RuntimeError(
                    f"Checkpoint base_ch mismatch: checkpoint={meta_base_ch}, model={self.base_ch}"
                )
        else:
            raise RuntimeError(
                f"Unsupported checkpoint payload type: {type(state).__name__}"
            )

        if not isinstance(sd, dict):
            raise RuntimeError("Checkpoint state_dict is not a dictionary")

        # Strict load raises RuntimeError on any missing/unexpected/shape-mismatched key
        self.load_state_dict(sd, strict=True)
        self.is_trained = True
        self.checkpoint_path = str(ckpt_path)
        return {
            "checkpoint_path": str(ckpt_path),
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "base_ch": self.base_ch,
        }


# ─────────────────────────────────────────────────────────────
#  Segmentation Losses (binary and multi-class, no MONAI dependency)
# ─────────────────────────────────────────────────────────────

class DiceLoss3D(nn.Module):
    """Soft Dice loss supporting both binary (C=1) and multi-class (C>1) logits."""

    def __init__(self, smooth: float = 1.0, include_background: bool = False):
        super().__init__()
        if smooth <= 0.0:
            raise ValueError(f"smooth must be > 0, got {smooth}")
        self.smooth = smooth
        self.include_background = include_background

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 5:
            raise ValueError(f"Expected 5D logits (B, C, D, H, W), got shape {tuple(logits.shape)}")

        num_classes = logits.shape[1]
        if num_classes == 1:
            if targets.ndim == 4:
                targets = targets.unsqueeze(1)
            if targets.shape != logits.shape:
                raise ValueError(
                    f"Binary target shape {tuple(targets.shape)} does not match logits {tuple(logits.shape)}"
                )
            probs = torch.sigmoid(logits)
            tgt = targets.float()
            flat_p = probs.reshape(probs.shape[0], -1)
            flat_t = tgt.reshape(tgt.shape[0], -1)
            intersection = (flat_p * flat_t).sum(dim=1)
            dice = (2.0 * intersection + self.smooth) / (
                flat_p.sum(dim=1) + flat_t.sum(dim=1) + self.smooth
            )
            return 1.0 - dice.mean()

        # Multi-class soft Dice
        probs = torch.softmax(logits, dim=1)
        if targets.ndim == 5 and targets.shape[1] == 1:
            targets_idx = targets.squeeze(1).long()
        elif targets.ndim == 4:
            targets_idx = targets.long()
        elif targets.ndim == 5 and targets.shape == logits.shape:
            targets_one_hot = targets.float()
            targets_idx = None
        else:
            raise ValueError(
                f"Multi-class target shape {tuple(targets.shape)} incompatible with logits {tuple(logits.shape)}"
            )

        if targets_idx is not None:
            targets_one_hot = F.one_hot(targets_idx, num_classes=num_classes).permute(0, 4, 1, 2, 3).float()

        start_ch = 0 if self.include_background else 1
        probs_sel = probs[:, start_ch:]
        tgt_sel = targets_one_hot[:, start_ch:]

        dims = (0, 2, 3, 4)
        intersection = (probs_sel * tgt_sel).sum(dim=dims)
        denom = probs_sel.sum(dim=dims) + tgt_sel.sum(dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return 1.0 - dice_per_class.mean()


class DiceCELoss3D(nn.Module):
    """Combined Soft Dice + CrossEntropy loss for binary (C=1) and multi-class (C>1) 3D segmentation."""

    def __init__(
        self,
        dice_weight: float = 0.5,
        ce_weight: float = 0.5,
        smooth: float = 1.0,
        include_background: bool = False,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.dice = DiceLoss3D(smooth=smooth, include_background=include_background)
        self.bce = nn.BCEWithLogitsLoss()
        self.register_buffer("class_weights", class_weights if class_weights is not None else None)
        self.dw = dice_weight
        self.cw = ce_weight

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        dice_term = self.dice(logits, targets)
        if logits.shape[1] == 1:
            tgt_bce = targets.unsqueeze(1) if targets.ndim == 4 else targets
            ce_term = self.bce(logits, tgt_bce.float())
        else:
            if targets.ndim == 5 and targets.shape[1] == 1:
                tgt_idx = targets.squeeze(1).long()
            elif targets.ndim == 4:
                tgt_idx = targets.long()
            else:
                tgt_idx = torch.argmax(targets, dim=1).long()
            ce_term = F.cross_entropy(logits, tgt_idx, weight=self.class_weights)
        return self.dw * dice_term + self.cw * ce_term


def evaluate_per_class_segmentation(
    pred_labels: "torch.Tensor | object",
    gt_labels: "torch.Tensor | object",
    num_classes: int = 3,
    voxel_spacing_mm: Optional[Tuple[float, ...]] = None,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Evaluate per-class binary metrics using `compute_segmentation_quality_metrics`."""
    import numpy as np
    from backend.evaluation.segmentation_quality import compute_segmentation_quality_metrics

    pred_np = pred_labels.detach().cpu().numpy() if isinstance(pred_labels, torch.Tensor) else np.asarray(pred_labels)
    gt_np = gt_labels.detach().cpu().numpy() if isinstance(gt_labels, torch.Tensor) else np.asarray(gt_labels)

    if pred_np.shape != gt_np.shape:
        raise ValueError(f"Shape mismatch: pred={pred_np.shape}, gt={gt_np.shape}")

    results: Dict[str, Dict[str, Optional[float]]] = {}
    for cls_idx in range(num_classes):
        cls_name = SEGMENTATION_CLASS_MAP.get(cls_idx, f"class_{cls_idx}")
        pred_bin = (pred_np == cls_idx).astype(np.uint8)
        gt_bin = (gt_np == cls_idx).astype(np.uint8)
        results[cls_name] = compute_segmentation_quality_metrics(
            pred_bin, gt_bin, voxel_spacing_mm=voxel_spacing_mm
        )
    return results


# ─────────────────────────────────────────────────────────────
#  Smoke test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = UNet3D(in_channels=1, num_classes=3, base_ch=32)
    x = torch.randn(1, 1, 64, 64, 64)
    out = model(x)
    print(f"UNet3D output: {out.shape} (is_trained={model.is_trained})")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")
