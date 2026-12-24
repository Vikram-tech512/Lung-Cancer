"""
backend/pipeline/stage_adapters.py
==================================
Concrete stage adapters for PipelineOrchestrator execution.
Bridges dataset formats, missing files, and synthetic fallbacks
to enable end-to-end execution of the 11-stage pipeline DAG.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np

from backend.monitoring import get_logger
from backend.pipeline.orchestrator import PipelineContext, PipelineStage

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# 1. DICOM QA Adapter
# ---------------------------------------------------------------------------
class DicomQAStage:
    """
    Adapter for DICOM series quality assurance.
    Handles missing DICOM directories by returning a skipped result.
    If no DICOM files exist but a synthetic .npy volume is present,
    marks the check passed with a perfect score.
    Otherwise delegates to DICOMValidator.validate_series.
    """

    def run(self, ctx: PipelineContext) -> Dict[str, Any]:
        from backend.dicom.validator import DICOMValidator

        dicom_path = getattr(ctx, "dicom_dir", None)
        p = Path(dicom_path) if dicom_path else None

        # Check for synthetic .npy volume in context or directory
        npy_in_ctx = ctx.get("raw_volume") is not None
        npy_file_exists = False
        if p:
            if p.is_file() and p.suffix == ".npy":
                npy_file_exists = True
            elif p.is_dir():
                npy_file_exists = len(list(p.glob("*.npy"))) > 0

        if npy_in_ctx or npy_file_exists:
            return {
                "passed": None,
                "score": None,
                "status": "SYNTHETIC",
                "findings": ["Synthetic volume detected; DICOM quality validation was not performed."],
                "slice_count": 32,
                "is_synthetic": True,
            }

        # Check for actual DICOM files
        has_dcm = False
        if p and p.exists():
            if p.is_file() and p.suffix in (".dcm", ".ima"):
                has_dcm = True
            elif p.is_dir():
                has_dcm = len(list(p.glob("*.dcm"))) > 0 or len(list(p.glob("*"))) > 0

        if not has_dcm:
            return {
                "passed": None,
                "score": None,
                "status": "SKIPPED",
                "findings": ["No DICOM directory or files found; skipped QA validation."],
                "slice_count": 0,
                "is_skipped": True,
            }

        try:
            res = DICOMValidator.validate_series(p)
            return {
                "passed": res.status != "REJECT",
                "score": None,
                "status": res.status,
                "findings": res.findings,
                "slice_count": res.slice_count,
                "modality": res.modality,
                "slice_thickness_mm": res.slice_thickness_mm,
                "pixel_spacing_mm": list(res.pixel_spacing_mm),
            }
        except Exception as exc:
            log.warning("dicom_qa_failed", error=str(exc))
            return {
                "passed": False,
                "score": 0.0,
                "status": "ERROR",
                "findings": [f"DICOM validation error: {exc}"],
            }


# ---------------------------------------------------------------------------
# 2. CT Preprocessing Adapter
# ---------------------------------------------------------------------------
class CTPreprocessingPipeline:
    """
    Adapter for CT volume loading, windowing, and resampling.
    Loads volume from a .npy file, in-context raw volume, or DICOM series,
    and returns {"volume": ndarray, "spacing": tuple, "shape": tuple}.
    """

    def __init__(self, device: str = "cpu", target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)):
        self.device = device
        self.target_spacing = target_spacing

    def run(self, ctx: PipelineContext) -> Dict[str, Any]:
        from backend.preprocessing.ct_pipeline import CTPipeline
        pipeline = CTPipeline(target_spacing=self.target_spacing)

        vol = ctx.get("raw_volume")
        spacing = (1.0, 1.0, 1.0)

        dicom_path = getattr(ctx, "dicom_dir", None)
        p = Path(dicom_path) if dicom_path else None

        if vol is None and p and p.exists():
            if p.is_file() and p.suffix == ".npy":
                vol = np.load(str(p))
            elif p.is_dir():
                npy_files = list(p.glob("*.npy"))
                if npy_files:
                    vol = np.load(str(npy_files[0]))
                else:
                    try:
                        from backend.dicom.loader import DICOMLoader
                        vol, spacing = DICOMLoader.load_series(p)
                    except Exception as e:
                        log.warning("dicom_load_failed", error=str(e))

        if vol is None:
            return {
                "volume": None,
                "raw_volume": None,
                "spacing": None,
                "shape": None,
                "status": "not_available",
                "is_synthetic": False,
            }

        norm_vol = pipeline.apply_window(vol.astype(np.float32))
        return {
            "volume": norm_vol,
            "raw_volume": vol,
            "spacing": spacing,
            "shape": list(norm_vol.shape),
        }


# ---------------------------------------------------------------------------
# 3. Segmentation Adapter (Shared across orchestrator & job_queue)
# ---------------------------------------------------------------------------
def segment_candidates_3d(
    volume_hu: np.ndarray,
    candidates: list[Dict[str, Any]],
    spacing_zyx_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    origin_zyx_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    hu_min: float = -300.0,
    hu_max: float = 400.0,
    max_radius_mm: float = 20.0,
    max_diameter_mm: float = 40.0,
) -> list[Dict[str, Any]]:
    """Run candidate-specific 3D region growing for each detected nodule candidate.

    Retains each candidate's original ID and returns individual masks + metrics
    (never merging candidates into one mask prior to computing volume/diameter).
    """
    from backend.segmentation.morphology import physical_to_voxel_zyx, region_grow_3d

    results: list[Dict[str, Any]] = []
    if volume_hu is None or volume_hu.ndim != 3:
        return results

    D, H, W = volume_hu.shape
    for idx, cand in enumerate(candidates or []):
        cand_id = str(cand.get("nodule_id") or cand.get("candidate_id") or f"CAND-{idx + 1:02d}")
        seed_zyx: Optional[Tuple[int, int, int]] = None
        coord_source = "missing"

        # Prefer explicit physical centroid if provided
        if cand.get("centroid_zyx_mm") is not None:
            try:
                p = cand["centroid_zyx_mm"]
                seed_zyx = physical_to_voxel_zyx(
                    (float(p[0]), float(p[1]), float(p[2])),
                    origin_zyx_mm=origin_zyx_mm,
                    spacing_zyx_mm=spacing_zyx_mm,
                )
                coord_source = "physical_centroid_zyx_mm"
            except Exception as exc:
                results.append({
                    "candidate_id": cand_id,
                    "mask": None,
                    "bbox_zyx": None,
                    "volume_mm3": None,
                    "equivalent_diameter_mm": None,
                    "voxel_count": 0,
                    "status": "INVALID_SEED",
                    "is_valid": False,
                    "is_oversized": False,
                    "method": "region_growing_3d",
                    "is_deep_learning": False,
                    "reason": f"Invalid physical centroid: {exc}",
                })
                continue
        elif cand.get("centroid_zyx") is not None:
            c = cand["centroid_zyx"]
            seed_zyx = (int(round(c[0])), int(round(c[1])), int(round(c[2])))
            coord_source = "centroid_zyx"
        elif cand.get("center_zyx") is not None:
            c = cand["center_zyx"]
            seed_zyx = (int(round(c[0])), int(round(c[1])), int(round(c[2])))
            coord_source = "center_zyx"
        elif cand.get("bbox_zyx") is not None and len(cand["bbox_zyx"]) == 6:
            z1, y1, x1, z2, y2, x2 = cand["bbox_zyx"]
            seed_zyx = (
                int(round((z1 + z2) / 2.0)),
                int(round((y1 + y2) / 2.0)),
                int(round((x1 + x2) / 2.0)),
            )
            coord_source = "bbox_center"

        if seed_zyx is None:
            results.append({
                "candidate_id": cand_id,
                "mask": None,
                "bbox_zyx": None,
                "volume_mm3": None,
                "equivalent_diameter_mm": None,
                "voxel_count": 0,
                "status": "INVALID_SEED",
                "is_valid": False,
                "is_oversized": False,
                "method": "region_growing_3d",
                "is_deep_learning": False,
                "reason": "Candidate has no valid centroid or bbox coordinates",
            })
            continue

        z0, y0, x0 = seed_zyx
        if not (0 <= z0 < D and 0 <= y0 < H and 0 <= x0 < W):
            results.append({
                "candidate_id": cand_id,
                "seed_zyx": seed_zyx,
                "coord_source": coord_source,
                "mask": None,
                "bbox_zyx": None,
                "volume_mm3": None,
                "equivalent_diameter_mm": None,
                "voxel_count": 0,
                "status": "OUT_OF_BOUNDS",
                "is_valid": False,
                "is_oversized": False,
                "method": "region_growing_3d",
                "is_deep_learning": False,
                "reason": f"Seed {seed_zyx} outside volume shape {(D, H, W)}",
            })
            continue

        rg = region_grow_3d(
            volume_hu=volume_hu,
            seed_zyx=seed_zyx,
            spacing_zyx_mm=spacing_zyx_mm,
            hu_min=hu_min,
            hu_max=hu_max,
            max_radius_mm=max_radius_mm,
            max_diameter_mm=max_diameter_mm,
        )
        results.append({
            "candidate_id": cand_id,
            "seed_zyx": rg.seed_zyx,
            "coord_source": coord_source,
            "spacing_zyx_mm": rg.spacing_zyx_mm,
            "mask": rg.mask,
            "bbox_zyx": rg.bbox_zyx,
            "voxel_count": rg.voxel_count,
            "volume_mm3": rg.volume_mm3 if rg.is_valid else None,
            "equivalent_diameter_mm": rg.equivalent_diameter_mm if rg.is_valid else None,
            "max_extent_mm": rg.max_extent_mm,
            "status": rg.status,
            "is_valid": rg.is_valid,
            "is_oversized": rg.is_oversized,
            "hit_radius_limit": rg.hit_radius_limit,
            "method": "region_growing_3d",
            "is_deep_learning": False,
            "reason": rg.reason,
        })

    return results


class SegmentationInference:
    """
    Adapter for 3D thoracic lung-field and candidate-specific nodule segmentation.

    Clearly distinguishes segmentation method provenance:
      - trained_unet3d     : strictly loaded 3D U-Net checkpoint
      - trained_nnunet     : initialized nnU-Net v2 predictor
      - threshold_fallback : analytical HU thresholding [-950, -400] HU
      - region_growing_3d  : candidate-seeded 3D region growing
    """

    def __init__(self, checkpoint_dir: Path = Path("checkpoints"), device: str = "cpu"):
        self.checkpoint_dir = checkpoint_dir
        self.device = device

    def segment_lung_field(
        self,
        vol: Optional[np.ndarray],
        raw_vol: Optional[np.ndarray] = None,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> Dict[str, Any]:
        """Segment lung field using strict UNet3D -> nnU-Net -> HU threshold fallback."""
        if vol is None and raw_vol is None:
            return {
                "lung_mask": None,
                "nodule_mask": None,
                "lung_method": "not_available",
                "is_deep_learning": False,
                "status": "not_available",
            }

        lung_mask: Optional[np.ndarray] = None
        nodule_mask: Optional[np.ndarray] = None
        lung_method = "not_available"
        is_dl = False
        checkpoint_used: Optional[str] = None

        # 1. Attempt strictly loaded 3D U-Net checkpoint (never strict=False)
        if vol is not None:
            try:
                import torch
                from backend.models.segmentation.unet3d.model import (
                    SEGMENTATION_CLASS_LUNG,
                    SEGMENTATION_CLASS_NODULE,
                    UNet3D,
                )

                ckpt = self.checkpoint_dir / "unet3d_best.pt"
                if not ckpt.exists():
                    ckpt = Path("checkpoints_3d") / "unet3d_best.pt"

                if ckpt.exists():
                    raw_ckpt = torch.load(str(ckpt), map_location=self.device, weights_only=False)
                    num_classes = int(raw_ckpt.get("num_classes", 3)) if isinstance(raw_ckpt, dict) else 3
                    base_ch = int(raw_ckpt.get("base_ch", 32)) if isinstance(raw_ckpt, dict) else 32
                    model = UNet3D(in_channels=1, num_classes=num_classes, base_ch=base_ch)
                    model.load_checkpoint_strict(ckpt, map_location=self.device)
                    model = model.to(self.device).eval()

                    t_inp = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0).to(self.device)
                    if num_classes == 1:
                        probs = model.predict_probabilities(t_inp).squeeze().cpu().numpy()
                        lung_mask = (probs > 0.5).astype(np.uint8)
                        nodule_mask = None
                    else:
                        pred_lbl = model.predict_mask(t_inp).squeeze().cpu().numpy()
                        lung_mask = (pred_lbl == SEGMENTATION_CLASS_LUNG).astype(np.uint8)
                        nodule_mask = (pred_lbl == SEGMENTATION_CLASS_NODULE).astype(np.uint8)

                    lung_method = "trained_unet3d"
                    is_dl = True
                    checkpoint_used = str(ckpt)
            except Exception as exc:
                log.warning("unet3d_strict_inference_failed", error=str(exc))

        # 2. Attempt nnU-Net v2 predictor if available
        if lung_mask is None and raw_vol is not None:
            try:
                from backend.models.segmentation.nnunet.wrapper import NNUNetWrapper
                nnunet = NNUNetWrapper()
                if nnunet.is_available:
                    lung_mask = nnunet.predict_volume(raw_vol, spacing=spacing)
                    lung_method = "trained_nnunet"
                    is_dl = True
            except Exception as exc:
                log.warning("nnunet_inference_failed", error=str(exc))

        # 3. Analytical HU threshold fallback (explicitly labeled non-DL)
        if lung_mask is None:
            if raw_vol is not None:
                lung_mask = ((raw_vol >= -950.0) & (raw_vol <= -400.0)).astype(np.uint8)
            else:
                lung_mask = ((vol >= 0.05) & (vol <= 0.65)).astype(np.uint8)  # type: ignore[operator]
            lung_method = "threshold_fallback"
            is_dl = False

        return {
            "lung_mask": lung_mask,
            "nodule_mask": nodule_mask,
            "lung_method": lung_method,
            "is_deep_learning": is_dl,
            "checkpoint": checkpoint_used,
            "spacing_zyx_mm": tuple(float(s) for s in spacing),
            "status": "SUCCESS",
        }

    def run(self, ctx: PipelineContext) -> Dict[str, Any]:
        prep = ctx.get(PipelineStage.PREPROCESSING) or {}
        det = ctx.get(PipelineStage.DETECTION) or {}
        vol = prep.get("volume")
        raw_vol = prep.get("raw_volume")
        spacing = tuple(prep.get("spacing") or (1.0, 1.0, 1.0))
        origin = tuple(prep.get("origin") or (0.0, 0.0, 0.0))

        base = self.segment_lung_field(vol=vol, raw_vol=raw_vol, spacing=spacing)
        candidates = det.get("candidates") or []
        nodule_segmentations: list[Dict[str, Any]] = []

        if candidates and raw_vol is not None:
            nodule_segmentations = segment_candidates_3d(
                volume_hu=raw_vol,
                candidates=candidates,
                spacing_zyx_mm=spacing,
                origin_zyx_mm=origin,
            )

        base["nodule_segmentations"] = nodule_segmentations
        base["nodule_segmentation_method"] = (
            "region_growing_3d" if nodule_segmentations else base["lung_method"]
        )
        base["candidate_count"] = len(nodule_segmentations)
        return base


# ---------------------------------------------------------------------------
# 4. Radiomics Extractor Adapter
# ---------------------------------------------------------------------------
class RadiomicsExtractor:
    """
    Adapter for PyRadiomics feature extraction.
    Runs the pipeline on the preprocessed volume, using the nodule mask
    and spacing from the context.
    """

    def __init__(self, use_cache: bool = False):
        self.use_cache = use_cache

    def run(self, ctx: PipelineContext) -> Dict[str, Any]:
        from backend.pipeline.radiomics.pipeline import RadiomicsPipeline
        pipe = RadiomicsPipeline(use_cache=self.use_cache)

        prep = ctx.get(PipelineStage.PREPROCESSING) or {}
        seg = ctx.get(PipelineStage.SEGMENTATION) or {}

        vol = prep.get("volume")
        mask = seg.get("nodule_mask")
        if vol is None or mask is None or not np.any(mask):
            return {
                "features": {},
                "feature_count": 0,
                "nodule_score": None,
                "malignancy_score": None,
                "status": "not_available",
            }

        spacing = prep.get("spacing", (1.0, 1.0, 1.0))
        try:
            features = pipe.extract(vol, mask, spacing=spacing)
        except RuntimeError:
            return {
                "features": None,
                "feature_count": None,
                "nodule_score": None,
                "status": "not_available",
            }
        return {
            "features": features,
            "feature_count": len(features),
            "nodule_score": None,
            "status": "COMPLETED",
        }


# ---------------------------------------------------------------------------
# 5. MC Dropout Adapter
# ---------------------------------------------------------------------------
class MCDropoutAdapter:
    """
    Adapter for Monte Carlo Dropout uncertainty estimation.
    Reads classification results from the context.
    Does not report a standard deviation unless an MC-dropout model is run.
    """

    def __init__(self, device: str = "cpu"):
        self.device = device

    def run(self, ctx: PipelineContext) -> Dict[str, Any]:
        cls_out = ctx.get(PipelineStage.CLASSIFICATION) or {}
        p_value = cls_out.get("consensus_prob")
        if p_value is None:
            return {
                "predictive_std": None,
                "entropy": None,
                "predictive_entropy": None,
                "tier": None,
                "status": "not_available",
            }
        p = min(max(float(p_value), 1e-6), 1.0 - 1e-6)

        # Binary predictive entropy: H(p) = -p log2(p) - (1-p) log2(1-p)
        entropy = float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))
        return {
            "predictive_std": None,
            "single_pass_entropy": round(entropy, 4),
            "predictive_entropy": None,
            "tier": None,
            "status": "mc_dropout_not_available",
        }


# ---------------------------------------------------------------------------
# 6. Temperature Scaler Adapter
# ---------------------------------------------------------------------------
class TemperatureScalerAdapter:
    """
    Adapter for post-hoc probability calibration via temperature scaling.
    Returns the raw probability as both calibrated and raw output with
    temperature set to 1.0.
    """

    def run(self, ctx: PipelineContext) -> Dict[str, Any]:
        ens_out = ctx.get(PipelineStage.ENSEMBLE) or {}
        cls_out = ctx.get(PipelineStage.CLASSIFICATION) or {}

        raw_prob = ens_out.get("nodule_prob", ens_out.get("malignant_prob", cls_out.get("consensus_prob")))
        return {
            "temperature": None,
            "optimal_temperature": None,
            "raw_probability": raw_prob,
            "calibrated_probability": None,
            "status": "not_available",
            "message": "A validation-fitted temperature scaler is not available.",
        }


# ---------------------------------------------------------------------------
# Orchestrator Aliases
# ---------------------------------------------------------------------------
DicomValidator = DicomQAStage
MCDropoutEstimator = MCDropoutAdapter
TemperatureScaler = TemperatureScalerAdapter
