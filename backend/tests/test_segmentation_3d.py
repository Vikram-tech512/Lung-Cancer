"""
backend/tests/test_segmentation_3d.py
======================================
Targeted unit tests for Stages 1-6 of 3D lung and nodule segmentation:
- segmentation_quality.py (Dice, IoU, Sensitivity, Specificity, exact HD95)
- UNet3D (3-class target contract, losses, strict checkpoint loading)
- morphology.py (region_grow_3d validation, anisotropic spacing, leakage)
- stage_adapters.py & orchestrator.py (candidate-specific segmentation, provenance)
- luna16.py (lazy LUNA16_DATA_DIR environment handling)

NOTE: All synthetic volumes in this file are for software testing ONLY.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from backend.datasets.luna16 import LUNA16Loader
from backend.evaluation.segmentation_quality import (
    compute_segmentation_quality_metrics,
    evaluate_segmentation_quality_gate,
)
from backend.models.segmentation.unet3d.model import (
    DiceCELoss3D,
    DiceLoss3D,
    SEGMENTATION_CLASS_NAMES,
    UNet3D,
    evaluate_per_class_segmentation,
)
from backend.pipeline.orchestrator import PipelineContext, PipelineOrchestrator, PipelineStage
from backend.pipeline.stage_adapters import SegmentationInference, segment_candidates_3d
from backend.segmentation.morphology import (
    physical_to_voxel_zyx,
    region_grow_3d,
    voxel_to_physical_zyx,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 1: Segmentation Quality Metrics & Exact HD95
# ─────────────────────────────────────────────────────────────────────────────
class TestSegmentationQuality:
    def test_perfect_match_3d(self):
        gt = np.zeros((16, 16, 16), dtype=np.uint8)
        gt[5:11, 5:11, 5:11] = 1
        m = compute_segmentation_quality_metrics(gt, gt, voxel_spacing_mm=(2.0, 1.0, 1.0))
        assert m["dice"] == 1.0
        assert m["iou"] == 1.0
        assert m["sensitivity"] == 1.0
        assert m["specificity"] == 1.0
        assert m["hd95_mm"] == 0.0

    def test_hd95_uses_95th_percentile_not_scaled_max_and_respects_spacing(self):
        gt = np.zeros((20, 20, 20), dtype=np.uint8)
        gt[4:16, 4:16, 4:16] = 1
        pred = gt.copy()
        # Add one single distant false-positive outlier far along z-axis
        pred[19, 10, 10] = 1

        # Anisotropic spacing: 3.0 mm along z, 1.0 mm along y, x
        m = compute_segmentation_quality_metrics(pred, gt, voxel_spacing_mm=(3.0, 1.0, 1.0))
        # The single outlier is ~4 slices * 3.0 mm = 12 mm away, while >95% of surface voxels are at 0 mm!
        # A buggy `0.95 * max_hd` would return ~11.4 mm instead of 0.0 mm.
        assert m["hd95_mm"] is not None
        assert m["hd95_mm"] < 2.0, f"Expected true P95 HD (~0), got {m['hd95_mm']}"

    def test_empty_masks_return_none_for_undefined_metrics(self):
        empty = np.zeros((8, 8, 8), dtype=np.uint8)
        non_empty = np.zeros((8, 8, 8), dtype=np.uint8)
        non_empty[2:5, 2:5, 2:5] = 1

        both_empty = compute_segmentation_quality_metrics(empty, empty)
        assert both_empty["dice"] is None
        assert both_empty["iou"] is None
        assert both_empty["sensitivity"] is None
        assert both_empty["specificity"] == 1.0
        assert both_empty["hd95_mm"] is None

        pred_empty = compute_segmentation_quality_metrics(empty, non_empty)
        assert pred_empty["dice"] == 0.0
        assert pred_empty["iou"] == 0.0
        assert pred_empty["sensitivity"] == 0.0
        assert pred_empty["hd95_mm"] is None

        gt_empty = compute_segmentation_quality_metrics(non_empty, empty)
        assert gt_empty["dice"] == 0.0
        assert gt_empty["iou"] == 0.0
        assert gt_empty["sensitivity"] is None
        assert gt_empty["hd95_mm"] is None

    def test_validation_errors(self):
        a = np.zeros((8, 8, 8), dtype=np.uint8)
        b = np.zeros((8, 8, 9), dtype=np.uint8)
        with pytest.raises(ValueError, match="Shape mismatch"):
            compute_segmentation_quality_metrics(a, b)

        non_bin = np.zeros((8, 8, 8), dtype=np.uint8)
        non_bin[0, 0, 0] = 2
        with pytest.raises(ValueError, match="binary"):
            compute_segmentation_quality_metrics(non_bin, a)

        with pytest.raises(ValueError, match="positive finite"):
            compute_segmentation_quality_metrics(a, a, voxel_spacing_mm=(1.0, 0.0, 1.0))

    def test_synthetic_gate_explicitly_labeled(self, tmp_path: Path):
        res = evaluate_segmentation_quality_gate(save_dir=str(tmp_path))
        assert res.is_synthetic is True
        assert "SYNTHETIC" in res.cohort_evaluated.upper()
        assert res.gate_status in ("PASS", "FAIL", "PENDING")


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 2: UNet3D Target Contract, Losses & Strict Checkpoint Loading
# ─────────────────────────────────────────────────────────────────────────────
class TestUNet3DImproved:
    def test_multiclass_contract_and_outputs(self):
        assert SEGMENTATION_CLASS_NAMES == ("background", "lung_field", "pulmonary_nodule")
        model = UNet3D(in_channels=1, num_classes=3, base_ch=8)
        assert model.is_trained is False
        model.eval()

        x = torch.randn(1, 1, 16, 16, 16)
        logits = model(x)
        assert logits.shape == (1, 3, 16, 16, 16)

        probs = model.predict_probabilities(x)
        assert torch.allclose(probs.sum(dim=1), torch.ones(1, 16, 16, 16), atol=1e-5)

        mask = model.predict_mask(x)
        assert mask.shape == (1, 1, 16, 16, 16)

        class_masks = model.predict_class_masks(x)
        assert set(class_masks.keys()) == {"background", "lung_field", "pulmonary_nodule"}

    def test_dice_and_dicece_losses_binary_and_multiclass(self):
        logits_bin = torch.randn(2, 1, 8, 8, 8, requires_grad=True)
        tgt_bin = torch.randint(0, 2, (2, 1, 8, 8, 8))
        loss_bin = DiceCELoss3D()(logits_bin, tgt_bin)
        assert torch.isfinite(loss_bin)
        loss_bin.backward()

        logits_mc = torch.randn(2, 3, 8, 8, 8, requires_grad=True)
        tgt_mc = torch.randint(0, 3, (2, 8, 8, 8))
        loss_d = DiceLoss3D()(logits_mc, tgt_mc)
        loss_mc = DiceCELoss3D()(logits_mc, tgt_mc)
        assert torch.isfinite(loss_d) and torch.isfinite(loss_mc)
        loss_mc.backward()

    def test_strict_checkpoint_rejects_mismatch(self, tmp_path: Path):
        model_3c = UNet3D(in_channels=1, num_classes=3, base_ch=8)
        ckpt_path = tmp_path / "unet_3c.pt"
        torch.save(
            {
                "model_state_dict": model_3c.state_dict(),
                "in_channels": 1,
                "num_classes": 3,
                "base_ch": 8,
            },
            ckpt_path,
        )

        # Compatible model loads strictly and marks is_trained=True
        reloaded = UNet3D(in_channels=1, num_classes=3, base_ch=8)
        reloaded.load_checkpoint_strict(ckpt_path)
        assert reloaded.is_trained is True

        # Incompatible model (1-class) must raise RuntimeError
        incompatible = UNet3D(in_channels=1, num_classes=1, base_ch=8)
        with pytest.raises(RuntimeError):
            incompatible.load_checkpoint_strict(ckpt_path)

    def test_per_class_evaluation(self):
        gt = np.zeros((10, 10, 10), dtype=np.uint8)
        gt[1:8, 1:8, 1:8] = 1
        gt[4:6, 4:6, 4:6] = 2
        res = evaluate_per_class_segmentation(gt, gt, num_classes=3, voxel_spacing_mm=(1.0, 1.0, 1.0))
        assert res["background"]["dice"] == 1.0
        assert res["lung_field"]["dice"] == 1.0
        assert res["pulmonary_nodule"]["dice"] == 1.0


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 3: 3D Region Growing & Coordinate Transforms
# ─────────────────────────────────────────────────────────────────────────────
class TestRegionGrow3D:
    def test_physical_voxel_round_trip(self):
        origin = (-150.0, -180.0, -170.0)
        spacing = (2.5, 0.75, 0.75)
        idx = (10, 40, 55)
        phys = voxel_to_physical_zyx(idx, origin_zyx_mm=origin, spacing_zyx_mm=spacing)
        back = physical_to_voxel_zyx(phys, origin_zyx_mm=origin, spacing_zyx_mm=spacing)
        assert back == idx

    def test_seed_outside_volume_and_invalid_spacing(self):
        vol = np.full((16, 16, 16), -800.0, dtype=np.float32)
        with pytest.raises(ValueError, match="outside volume bounds"):
            region_grow_3d(vol, (20, 5, 5))
        with pytest.raises(ValueError, match="strictly positive"):
            region_grow_3d(vol, (5, 5, 5), spacing_zyx_mm=(1.0, -0.5, 1.0))
        with pytest.raises(ValueError, match="finite"):
            region_grow_3d(vol, (5, 5, 5), spacing_zyx_mm=(1.0, float("nan"), 1.0))

    def test_empty_and_single_voxel_regions(self):
        vol = np.full((16, 16, 16), -800.0, dtype=np.float32)
        empty = region_grow_3d(vol, (8, 8, 8), hu_min=-300.0, hu_max=400.0)
        assert empty.status == "EMPTY"
        assert empty.is_valid is False
        assert empty.voxel_count == 0

        vol[8, 8, 8] = 50.0
        single = region_grow_3d(vol, (8, 8, 8), spacing_zyx_mm=(2.0, 1.0, 1.0), hu_min=-300.0, hu_max=400.0)
        assert single.status == "SUCCESS"
        assert single.is_valid is True
        assert single.voxel_count == 1
        assert math.isclose(single.volume_mm3, 2.0, rel_tol=1e-5)

    def test_synthetic_spherical_nodule_anisotropic_spacing(self):
        vol = np.full((24, 32, 32), -800.0, dtype=np.float32)
        spacing = (2.0, 0.5, 0.5)
        cz, cy, cx = 12, 16, 16
        radius_mm = 5.0
        z, y, x = np.ogrid[:24, :32, :32]
        dist_mm = np.sqrt(((z - cz) * spacing[0]) ** 2 + ((y - cy) * spacing[1]) ** 2 + ((x - cx) * spacing[2]) ** 2)
        vol[dist_mm <= radius_mm] = 40.0

        res = region_grow_3d(vol, (cz, cy, cx), spacing_zyx_mm=spacing, max_radius_mm=15.0, max_diameter_mm=20.0)
        assert res.status == "SUCCESS"
        assert res.is_valid is True
        assert res.is_oversized is False
        assert 7.5 <= res.equivalent_diameter_mm <= 12.0

    def test_leakage_flags_oversized(self):
        # Entire volume inside HU window -> guaranteed leakage to max_radius_mm
        vol = np.full((24, 24, 24), 50.0, dtype=np.float32)
        res = region_grow_3d(vol, (12, 12, 12), spacing_zyx_mm=(1.0, 1.0, 1.0), max_radius_mm=6.0, max_diameter_mm=15.0)
        assert res.status == "OVERSIZED"
        assert res.is_oversized is True
        assert res.is_valid is False
        assert res.hit_radius_limit is True


# ─────────────────────────────────────────────────────────────────────────────
#  Stages 4-6: Candidate Integration, Orchestrator Wiring & Env Config
# ─────────────────────────────────────────────────────────────────────────────
class TestPipelineIntegrationAndEnv:
    def test_candidate_specific_masks_not_merged(self):
        vol = np.full((24, 32, 32), -800.0, dtype=np.float32)
        vol[6:9, 6:9, 6:9] = 40.0
        vol[16:19, 20:23, 20:23] = 50.0

        candidates = [
            {"nodule_id": "CAND-A", "centroid_zyx": [7, 7, 7]},
            {"nodule_id": "CAND-B", "centroid_zyx": [17, 21, 21]},
            {"nodule_id": "CAND-OOB", "centroid_zyx": [99, 5, 5]},
        ]
        segs = segment_candidates_3d(vol, candidates, spacing_zyx_mm=(1.0, 1.0, 1.0))
        assert len(segs) == 3
        by_id = {s["candidate_id"]: s for s in segs}
        assert by_id["CAND-A"]["is_valid"] is True
        assert by_id["CAND-B"]["is_valid"] is True
        assert by_id["CAND-A"]["is_deep_learning"] is False
        assert by_id["CAND-A"]["method"] == "region_growing_3d"
        assert by_id["CAND-OOB"]["status"] == "OUT_OF_BOUNDS"
        # Masks must be strictly disjoint (not merged)
        assert not np.any(by_id["CAND-A"]["mask"] & by_id["CAND-B"]["mask"])

    def test_orchestrator_segmentation_runner_and_provenance(self, tmp_path: Path):
        orch = PipelineOrchestrator(checkpoint_dir=tmp_path)
        runner = orch._get_runner(PipelineStage.SEGMENTATION)
        assert isinstance(runner, SegmentationInference)

        vol = np.full((16, 16, 16), -700.0, dtype=np.float32)
        vol[6:10, 6:10, 6:10] = 30.0
        ctx = PipelineContext(case_id="TEST-01", dicom_dir=tmp_path)
        ctx.set(PipelineStage.PREPROCESSING, {"volume": vol, "raw_volume": vol, "spacing": (1.0, 1.0, 1.0)})
        ctx.set(PipelineStage.DETECTION, {"candidates": [{"nodule_id": "C1", "centroid_zyx": [8, 8, 8]}]})

        out = runner.run(ctx)
        assert out["lung_method"] == "threshold_fallback"
        assert out["is_deep_learning"] is False
        assert out["candidate_count"] == 1
        assert out["nodule_segmentations"][0]["candidate_id"] == "C1"

    def test_orchestrator_runs_second_segmentation_pass_after_detection(self, tmp_path: Path):
        import asyncio

        vol = np.full((24, 32, 32), -750.0, dtype=np.float32)
        vol[8:13, 12:17, 12:17] = 40.0

        orch = PipelineOrchestrator(
            checkpoint_dir=tmp_path,
            enabled_stages=[
                PipelineStage.PREPROCESSING,
                PipelineStage.SEGMENTATION,
                PipelineStage.DETECTION,
            ],
        )

        class _PrepStub:
            def run(self, ctx):
                return {"volume": vol, "raw_volume": vol, "spacing": (1.0, 1.0, 1.0)}

        class _DetStub:
            def run(self, ctx):
                return {
                    "candidates": [
                        {"nodule_id": "POST-DET-01", "centroid_zyx": [10, 14, 14]},
                    ],
                    "nodule_count": 1,
                }

        orch._stage_runners[PipelineStage.PREPROCESSING] = _PrepStub()
        orch._stage_runners[PipelineStage.DETECTION] = _DetStub()

        # Spy on SegmentationInference.run to confirm it runs twice (pre-detection + post-detection)
        calls = []
        real_seg = SegmentationInference(checkpoint_dir=tmp_path)
        orig_run = real_seg.run

        def _spy_run(ctx):
            res = orig_run(ctx)
            calls.append(res)
            return res

        real_seg.run = _spy_run
        orch._stage_runners[PipelineStage.SEGMENTATION] = real_seg

        report = asyncio.run(orch.run(dicom_dir=tmp_path, case_id="PASS2-TEST"))
        assert report.status == "success"
        assert len(calls) == 2
        assert calls[0]["candidate_count"] == 0
        assert calls[1]["candidate_count"] == 1
        assert calls[1]["nodule_segmentations"][0]["candidate_id"] == "POST-DET-01"
        assert calls[1]["nodule_segmentations"][0]["is_valid"] is True

    def test_luna16_loader_requires_env_when_omitted(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("LUNA16_DATA_DIR", raising=False)
        with pytest.raises(ValueError, match="LUNA16_DATA_DIR"):
            LUNA16Loader()
