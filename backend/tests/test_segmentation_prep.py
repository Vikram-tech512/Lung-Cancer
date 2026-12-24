"""
backend/tests/test_segmentation_prep.py
=========================================
Unit tests for Stage 8C dataset validation, physical coordinate alignment,
and patient-level split manifest integrity.

All synthetic volumes in this file are for software unit testing ONLY.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from backend.datasets.segmentation_prep import (
    audit_task_a_lung_masks,
    audit_task_b_lidc,
    build_task_split_manifest,
    get_lidc_data_dir,
    get_luna16_data_dir,
    validate_image_mask_pair,
    verify_split_manifest_integrity,
)


def _write_mhd(
    path: Path,
    array: np.ndarray,
    spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    direction: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
) -> Path:
    img = sitk.GetImageFromArray(array)
    img.SetSpacing(spacing_xyz)
    img.SetOrigin(origin_xyz)
    img.SetDirection(direction)
    sitk.WriteImage(img, str(path))
    return path


class TestDatasetEnvResolution:
    def test_missing_env_vars_raise_clear_errors(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("LUNA16_DATA_DIR", raising=False)
        monkeypatch.delenv("LIDC_IDRI_DIR", raising=False)
        with pytest.raises(ValueError, match="LUNA16_DATA_DIR"):
            get_luna16_data_dir()
        with pytest.raises(ValueError, match="LIDC_IDRI_DIR"):
            get_lidc_data_dir()


class TestImageMaskValidation:
    def test_valid_pair_passes(self, tmp_path: Path):
        ct = np.full((8, 16, 16), -800, dtype=np.int16)
        mask = np.zeros((8, 16, 16), dtype=np.uint8)
        mask[2:6, 4:12, 4:12] = 1
        img_p = _write_mhd(tmp_path / "scan1.mhd", ct, spacing_xyz=(0.7, 0.7, 1.25), origin_xyz=(-100.0, -90.0, -200.0))
        msk_p = _write_mhd(tmp_path / "scan1_mask.mhd", mask, spacing_xyz=(0.7, 0.7, 1.25), origin_xyz=(-100.0, -90.0, -200.0))

        res = validate_image_mask_pair(img_p, msk_p, series_uid="scan1")
        assert res.is_valid is True
        assert res.errors == []
        assert res.is_empty_mask is False
        assert res.mask_voxel_count == 4 * 8 * 8

    def test_dimension_spacing_origin_and_empty_mask_rejected(self, tmp_path: Path):
        ct = np.full((8, 16, 16), -800, dtype=np.int16)
        img_p = _write_mhd(tmp_path / "scan.mhd", ct, spacing_xyz=(0.7, 0.7, 1.25), origin_xyz=(0.0, 0.0, 0.0))

        # Dimension mismatch
        m_dim = np.ones((8, 16, 15), dtype=np.uint8)
        res_dim = validate_image_mask_pair(img_p, _write_mhd(tmp_path / "m_dim.mhd", m_dim))
        assert res_dim.is_valid is False
        assert any("Dimension mismatch" in e for e in res_dim.errors)

        # Spacing & origin mismatch
        m_ok = np.zeros((8, 16, 16), dtype=np.uint8)
        m_ok[2, 2, 2] = 1
        res_sp = validate_image_mask_pair(
            img_p,
            _write_mhd(tmp_path / "m_sp.mhd", m_ok, spacing_xyz=(1.0, 1.0, 2.0), origin_xyz=(5.0, 0.0, 0.0)),
        )
        assert res_sp.is_valid is False
        assert any("Spacing mismatch" in e for e in res_sp.errors)
        assert any("Origin mismatch" in e for e in res_sp.errors)

        # Empty mask
        m_empty = np.zeros((8, 16, 16), dtype=np.uint8)
        res_empty = validate_image_mask_pair(
            img_p,
            _write_mhd(tmp_path / "m_empty.mhd", m_empty, spacing_xyz=(0.7, 0.7, 1.25)),
        )
        assert res_empty.is_valid is False
        assert res_empty.is_empty_mask is True

    def test_corrupt_file_rejected(self, tmp_path: Path):
        ct = np.full((8, 8, 8), -800, dtype=np.int16)
        img_p = _write_mhd(tmp_path / "ok.mhd", ct)
        bad_p = tmp_path / "corrupt.mhd"
        bad_p.write_text("NOT A VALID MHD", encoding="utf-8")

        res = validate_image_mask_pair(img_p, bad_p)
        assert res.is_valid is False
        assert any("Corrupt" in e for e in res.errors)


class TestAuditsAndPatientSplits:
    def test_missing_datasets_report_unavailable_without_synthetic_fallback(self, tmp_path: Path):
        luna_dir = tmp_path / "luna"
        luna_dir.mkdir()
        res_a = audit_task_a_lung_masks(luna_root=luna_dir, lung_masks_dir=tmp_path / "missing_masks")
        assert res_a["status"] == "UNAVAILABLE"
        assert res_a["ground_truth_mask_count"] == 0

        res_b = audit_task_b_lidc(lidc_root=tmp_path / "missing_lidc")
        assert res_b["status"] == "UNAVAILABLE"
        assert res_b["nodule_annotation_count"] == 0

    def test_split_manifest_reproducible_groups_duplicate_patients_and_verifies_hash(self, tmp_path: Path):
        records = [
            {"patient_id": f"P{i:03d}", "series_uid": f"S{i:03d}_a"}
            for i in range(10)
        ] + [
            {"patient_id": "P000", "series_uid": "S000_b"},
            {"patient_id": "P001", "series_uid": "S001_b"},
        ]
        out1 = tmp_path / "split1.json"
        out2 = tmp_path / "split2.json"
        m1 = build_task_split_manifest(records, "Task A", out1, seed=42, excluded_records=[{"patient_id": "P999", "reason": "missing mask"}])
        m2 = build_task_split_manifest(records, "Task A", out2, seed=42, excluded_records=[{"patient_id": "P999", "reason": "missing mask"}])

        assert m1["split_hash_sha256"] == m2["split_hash_sha256"]
        assert m1["counts"]["excluded"] == 1
        assert verify_split_manifest_integrity(out1) is True

        # Ensure P000's two scans stayed in the exact same partition
        for part in ("train", "val", "test"):
            p000_scans = [r["series_uid"] for r in m1[part] if r["patient_id"] == "P000"]
            assert len(p000_scans) in (0, 2)

    def test_split_manifest_rejects_missing_patient_id_and_too_few_patients(self, tmp_path: Path):
        with pytest.raises(ValueError, match="patient_id"):
            build_task_split_manifest([{"series_uid": "S1"}], "Task A", tmp_path / "bad.json")

        with pytest.raises(ValueError, match="At least 3 unique patients"):
            build_task_split_manifest(
                [{"patient_id": "P1", "series_uid": "S1"}, {"patient_id": "P2", "series_uid": "S2"}],
                "Task A",
                tmp_path / "small.json",
            )
