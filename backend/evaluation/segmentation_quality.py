"""
backend/evaluation/segmentation_quality.py
==========================================
Segmentation Quality Evaluation Module.

Computes volumetric/planar segmentation metrics with strict validation:
  1. Dice Similarity Coefficient (DSC)
  2. Intersection over Union (IoU / Jaccard Index)
  3. Sensitivity / Recall (True Positive Fraction)
  4. Specificity (True Negative Fraction)
  5. 95th Percentile Hausdorff Distance (HD95 in mm)

HD95 is computed as:
    max(percentile_95(d(S_pred -> S_gt)), percentile_95(d(S_gt -> S_pred)))
using exact Euclidean surface distances scaled by physical voxel spacing.

Empty masks, non-binary inputs, shape mismatches, invalid spacing, and missing
optional dependencies are handled explicitly without fabricating numeric values.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.ndimage import binary_erosion, generate_binary_structure
    from scipy.spatial import cKDTree
    _HAS_SCIPY_SURFACE = True
except ImportError:
    binary_erosion = None  # type: ignore[assignment]
    generate_binary_structure = None  # type: ignore[assignment]
    cKDTree = None  # type: ignore[assignment]
    _HAS_SCIPY_SURFACE = False


@dataclass
class SegmentationQualityMetrics:
    dice: Optional[float]
    iou: Optional[float]
    sensitivity: Optional[float]
    specificity: Optional[float]
    hd95_mm: Optional[float]
    gate_status: str                     # "PASS" | "FAIL" | "PENDING"
    cohort_evaluated: str
    sample_count: int
    quality_thresholds: Dict[str, Any]
    undefined_metrics: List[str] = field(default_factory=list)
    is_synthetic: bool = False


def _validate_binary_mask(mask: np.ndarray, name: str) -> np.ndarray:
    """Validate that input is a 2D/3D binary numpy array containing only {0, 1}."""
    arr = np.asarray(mask)
    if arr.ndim not in (2, 3):
        raise ValueError(f"{name} must be 2D or 3D, got {arr.ndim}D with shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty (size 0)")

    if arr.dtype == np.bool_:
        return arr

    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")

    unique_vals = np.unique(arr)
    if not np.all((unique_vals == 0) | (unique_vals == 1)):
        raise ValueError(
            f"{name} must be a binary mask containing only 0 and 1, got values {unique_vals.tolist()}"
        )
    return arr.astype(bool)


def _validate_spacing(
    voxel_spacing_mm: Sequence[float],
    ndim: int,
) -> np.ndarray:
    """Validate physical voxel spacing matches mask dimensionality and is positive finite."""
    if len(voxel_spacing_mm) != ndim:
        raise ValueError(
            f"voxel_spacing_mm must have length {ndim} to match mask ndim={ndim}, "
            f"got {tuple(voxel_spacing_mm)}"
        )
    spacing = np.asarray(voxel_spacing_mm, dtype=np.float64)
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0.0):
        raise ValueError(
            f"voxel_spacing_mm must contain positive finite values, got {tuple(voxel_spacing_mm)}"
        )
    return spacing


def _extract_surface(mask: np.ndarray) -> np.ndarray:
    """Extract boundary (surface) voxels using 1-connectivity binary erosion."""
    if not _HAS_SCIPY_SURFACE:
        raise RuntimeError("scipy is required for surface extraction and HD95 computation")
    struct = generate_binary_structure(mask.ndim, 1)
    eroded = binary_erosion(mask, structure=struct, border_value=0)
    return mask & ~eroded


def compute_hd95_mm(
    pred_bool: np.ndarray,
    gt_bool: np.ndarray,
    spacing: np.ndarray,
) -> Optional[float]:
    """Compute exact 95th-percentile symmetric Hausdorff distance in mm.

    Uses the maximum of the 95th percentiles of the two directed surface
    distance distributions:
        max(P95(d(S_pred -> S_gt)), P95(d(S_gt -> S_pred)))

    Returns None if either mask is empty or scipy is unavailable.
    """
    if not _HAS_SCIPY_SURFACE:
        return None
    if not np.any(pred_bool) or not np.any(gt_bool):
        return None

    pred_surface = _extract_surface(pred_bool)
    gt_surface = _extract_surface(gt_bool)

    pred_pts = np.argwhere(pred_surface).astype(np.float64) * spacing
    gt_pts = np.argwhere(gt_surface).astype(np.float64) * spacing

    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return None

    tree_gt = cKDTree(gt_pts)
    tree_pred = cKDTree(pred_pts)

    d_pred_to_gt, _ = tree_gt.query(pred_pts, k=1)
    d_gt_to_pred, _ = tree_pred.query(gt_pts, k=1)

    p95_forward = float(np.percentile(d_pred_to_gt, 95))
    p95_backward = float(np.percentile(d_gt_to_pred, 95))
    return round(max(p95_forward, p95_backward), 4)


def compute_segmentation_quality_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    voxel_spacing_mm: Optional[Tuple[float, ...]] = None,
) -> Dict[str, Optional[float]]:
    """Compute 2D/3D binary Dice, IoU, Sensitivity, Specificity, and HD95 (mm).

    Returns None for any metric that is mathematically undefined (e.g. Dice/IoU
    when both masks are empty, Sensitivity when ground truth is empty, HD95 when
    either mask is empty or scipy is unavailable).
    """
    pred_b = _validate_binary_mask(pred_mask, "pred_mask")
    gt_b = _validate_binary_mask(gt_mask, "gt_mask")

    if pred_b.shape != gt_b.shape:
        raise ValueError(
            f"Shape mismatch: pred_mask has shape {pred_b.shape}, gt_mask has shape {gt_b.shape}"
        )

    if voxel_spacing_mm is None:
        spacing_tuple: Tuple[float, ...] = tuple(1.0 for _ in range(pred_b.ndim))
    else:
        spacing_tuple = voxel_spacing_mm

    spacing = _validate_spacing(spacing_tuple, pred_b.ndim)

    tp = float(np.logical_and(pred_b, gt_b).sum())
    fp = float(np.logical_and(pred_b, ~gt_b).sum())
    fn = float(np.logical_and(~pred_b, gt_b).sum())
    tn = float(np.logical_and(~pred_b, ~gt_b).sum())

    dice_denom = 2.0 * tp + fp + fn
    iou_denom = tp + fp + fn
    sens_denom = tp + fn
    spec_denom = tn + fp

    dice: Optional[float] = round((2.0 * tp) / dice_denom, 4) if dice_denom > 0.0 else None
    iou: Optional[float] = round(tp / iou_denom, 4) if iou_denom > 0.0 else None
    sens: Optional[float] = round(tp / sens_denom, 4) if sens_denom > 0.0 else None
    spec: Optional[float] = round(tn / spec_denom, 4) if spec_denom > 0.0 else None
    hd95: Optional[float] = compute_hd95_mm(pred_b, gt_b, spacing)

    return {
        "dice": dice,
        "iou": iou,
        "sensitivity": sens,
        "specificity": spec,
        "hd95_mm": hd95,
    }


def evaluate_segmentation_quality_gate(
    samples: Optional[List[Tuple[np.ndarray, np.ndarray, Tuple[float, ...]]]] = None,
    cohort_name: Optional[str] = None,
    save_dir: str = "results/evaluation",
    is_synthetic: bool = False,
) -> SegmentationQualityMetrics:
    """Evaluate a list of (pred_mask, gt_mask, voxel_spacing_mm) samples against the quality gate.

    If `samples` is None, runs a deterministic synthetic ellipsoid software test
    explicitly labeled as synthetic (never labeled as real LIDC-IDRI data).
    """
    thresholds = {
        "min_dice": 0.70,
        "min_iou": 0.55,
        "min_sensitivity": 0.75,
        "min_specificity": 0.85,
        "max_hd95_mm": 8.0,
    }

    if samples is None:
        is_synthetic = True
        cohort_label = cohort_name or "SYNTHETIC_SOFTWARE_TEST_ONLY (not real LIDC-IDRI patients)"
        rng = np.random.default_rng(2026)
        samples = []
        for _ in range(25):
            z, y, x = np.ogrid[:32, :32, :32]
            dist_gt = ((z - 16) ** 2 / 4 ** 2) + ((y - 16) ** 2 / 6 ** 2) + ((x - 16) ** 2 / 6 ** 2)
            gt = (dist_gt <= 1.0).astype(np.uint8)
            noise = rng.normal(0, 0.15, size=gt.shape)
            pred = ((dist_gt + noise) <= 1.05).astype(np.uint8)
            samples.append((pred, gt, (1.0, 1.0, 1.0)))
    else:
        cohort_label = cohort_name or ("SYNTHETIC_TEST_COHORT" if is_synthetic else "UNSPECIFIED_COHORT")

    if not samples:
        result = SegmentationQualityMetrics(
            dice=None,
            iou=None,
            sensitivity=None,
            specificity=None,
            hd95_mm=None,
            gate_status="PENDING",
            cohort_evaluated=cohort_label,
            sample_count=0,
            quality_thresholds=thresholds,
            undefined_metrics=["dice", "iou", "sensitivity", "specificity", "hd95_mm"],
            is_synthetic=is_synthetic,
        )
    else:
        metric_keys = ("dice", "iou", "sensitivity", "specificity", "hd95_mm")
        collected: Dict[str, List[float]] = {k: [] for k in metric_keys}

        for pred, gt, spacing in samples:
            m = compute_segmentation_quality_metrics(pred, gt, voxel_spacing_mm=spacing)
            for k in metric_keys:
                val = m[k]
                if val is not None:
                    collected[k].append(val)

        means: Dict[str, Optional[float]] = {}
        undefined: List[str] = []
        for k in metric_keys:
            if collected[k]:
                means[k] = round(float(np.mean(collected[k])), 4)
            else:
                means[k] = None
                undefined.append(k)

        if undefined:
            gate_status = "PENDING"
        else:
            passed = (
                means["dice"] is not None and means["dice"] >= thresholds["min_dice"]
                and means["iou"] is not None and means["iou"] >= thresholds["min_iou"]
                and means["sensitivity"] is not None and means["sensitivity"] >= thresholds["min_sensitivity"]
                and means["specificity"] is not None and means["specificity"] >= thresholds["min_specificity"]
                and means["hd95_mm"] is not None and means["hd95_mm"] <= thresholds["max_hd95_mm"]
            )
            gate_status = "PASS" if passed else "FAIL"

        result = SegmentationQualityMetrics(
            dice=means["dice"],
            iou=means["iou"],
            sensitivity=means["sensitivity"],
            specificity=means["specificity"],
            hd95_mm=means["hd95_mm"],
            gate_status=gate_status,
            cohort_evaluated=cohort_label,
            sample_count=len(samples),
            quality_thresholds=thresholds,
            undefined_metrics=undefined,
            is_synthetic=is_synthetic,
        )

    out_path = Path(save_dir) / "segmentation_quality_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(asdict(result), f, indent=2)

    return result


if __name__ == "__main__":
    res = evaluate_segmentation_quality_gate()
    print(f"Segmentation Quality Gate [{res.cohort_evaluated}]: {res.gate_status}")
    print(f"  Dice: {res.dice} | IoU: {res.iou}")
    print(f"  Sens: {res.sensitivity} | Spec: {res.specificity}")
    print(f"  HD95: {res.hd95_mm} mm | Undefined: {res.undefined_metrics}")
