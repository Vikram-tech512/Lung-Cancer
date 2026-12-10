"""
Tests for Phase 2 workstation endpoints:
  - Slice thumbnails per plane (caching, JPEG/PNG, finding_slice_indices)
  - Algorithmic lung-mask HU histograms split left/right at midline (and UNAVAILABLE)
  - Strictly allowlisted de-identified DICOM tags (no PII/dates/institution leakage)
  - Demo bundle derived from real results/ files
"""

import json
import os
from pathlib import Path

os.environ.setdefault("SECRET_KEY", "test-secret-key-workstation")

import numpy as np
from fastapi.testclient import TestClient

from backend.api.service import STUDY_STORE, app
from backend.api.workstation_data import (
    DICOM_TAG_ALLOWLIST,
    HISTOGRAM_CACHE,
    LATERALITY_CONVENTION,
    LUNG_HU_BIN_WIDTH,
    LUNG_HU_RANGE,
    THUMBNAIL_CACHE,
    build_demo_bundle,
)
from backend.dicom.volume_manager import StudyVolume, volume_manager

client = TestClient(app)


def _register_test_study(study_id: str, include_lung_mask: bool = True) -> None:
    shape = (24, 48, 48)
    vol = np.full(shape, 40.0, dtype=np.float32)  # soft tissue background
    mask = np.zeros(shape, dtype=bool)
    if include_lung_mask:
        # Right lung region (x in 8..20 -> image-left)
        vol[4:20, 12:36, 8:20] = -820.0
        mask[4:20, 12:36, 8:20] = True
        # Left lung region (x in 28..40 -> image-right)
        vol[4:20, 12:36, 28:40] = -680.0
        mask[4:20, 12:36, 28:40] = True
        # Nodule inside right lung at [12, 24, 14]
        vol[11:14, 23:26, 13:16] = 35.0

    sv = StudyVolume(study_id=study_id, volume_hu=vol, spacing_mm=(1.25, 0.7, 0.7), is_synthetic=True)
    volume_manager.register_volume(study_id, sv)
    STUDY_STORE[study_id] = {
        "study_id": study_id,
        "series_id": f"SERIES-{study_id}",
        "series_hash": sv.volume_hash,
        "modality": "CT",
        "slice_count": shape[0],
        "pixel_spacing": [0.7, 0.7],
        "slice_thickness": 1.25,
        "series_description": "CHEST LOW DOSE",
        # Sensitive fields that must NEVER be leaked by dicom-tags allowlist
        "patient_name": "SENSITIVE_NAME",
        "patient_id": "SENSITIVE_PID_999",
        "PatientName": "DO_NOT_LEAK",
        "PatientID": "DO_NOT_LEAK_ID",
        "PatientBirthDate": "1970-01-01",
        "birth_date": "1970-01-01",
        "InstitutionName": "SECRET_HOSPITAL",
        "institution": "SECRET_HOSPITAL",
        "StudyDate": "2026-01-15",
        "study_date": "2026-01-15",
        "dates": ["2026-01-15"],
        "nodules": [
            {
                "nodule_id": "NODULE-01",
                "center_zyx": [12, 24, 14],
                "diameter_mm": 6.5,
                "volume_mm3": 143.8,
                "lobe": "Right Upper Lobe (RUL)",
            }
        ],
    }
    if not include_lung_mask:
        STUDY_STORE[study_id]["lung_mask"] = None
    else:
        STUDY_STORE[study_id]["lung_mask"] = mask


def test_thumbnails_per_plane_caching_and_finding_indices():
    THUMBNAIL_CACHE.clear()
    sid = "TEST-THUMB-01"
    _register_test_study(sid, include_lung_mask=True)
    try:
        # Axial thumbnails: slice 12 has NODULE-01
        r1 = client.get(f"/api/v2/study/{sid}/thumbnails?plane=axial&size=64&window=lung&format=png")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["plane"] == "axial"
        assert d1["size"] == 64
        assert d1["format"] == "png"
        assert d1["cached"] is False
        assert 12 in d1["finding_slice_indices"]
        assert any(t["slice_index"] == 12 and t["has_finding"] for t in d1["thumbnails"])
        assert d1["thumbnails"][0]["image_data_url"].startswith("data:image/png;base64,")

        # Repeat with exact same parameters -> cached hit
        r2 = client.get(f"/api/v2/study/{sid}/thumbnails?plane=axial&size=64&window=lung&format=png")
        assert r2.status_code == 200
        assert r2.json()["cached"] is True

        # Change plane / window / format -> new cache entry
        r_cor = client.get(f"/api/v2/study/{sid}/thumbnails?plane=coronal&size=64&window=mediastinum&format=jpeg")
        assert r_cor.status_code == 200
        d_cor = r_cor.json()
        assert d_cor["cached"] is False
        assert 24 in d_cor["finding_slice_indices"]
        assert d_cor["thumbnails"][0]["image_data_url"].startswith("data:image/jpeg;base64,")

        # Direct binary thumbnail endpoint
        r_bin = client.get(f"/api/v2/study/{sid}/slice/12/thumbnail?plane=axial&size=64&format=jpeg")
        assert r_bin.status_code == 200
        assert r_bin.headers["content-type"] == "image/jpeg"
        assert len(r_bin.content) > 50
    finally:
        STUDY_STORE.pop(sid, None)


def test_lung_hu_histograms_split_midline_and_unavailable():
    HISTOGRAM_CACHE.clear()
    sid = "TEST-HIST-01"
    _register_test_study(sid, include_lung_mask=True)
    sid_no_mask = "TEST-HIST-NOMASK"
    _register_test_study(sid_no_mask, include_lung_mask=False)
    try:
        r1 = client.get(f"/api/v2/study/{sid}/lung-histograms")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["status"] == "AVAILABLE"
        assert d1["label"] == "algorithmic lung mask"
        assert d1["hu_range"] == [LUNG_HU_RANGE[0], LUNG_HU_RANGE[1]]
        assert d1["bin_width"] == LUNG_HU_BIN_WIDTH
        assert d1["convention"] == LATERALITY_CONVENTION
        assert d1["cached"] is False
        assert len(d1["bin_edges"]) == len(d1["patient_right"]["counts"]) + 1
        assert d1["patient_right"]["image_side"] == "left"
        assert d1["patient_left"]["image_side"] == "right"
        assert d1["patient_right"]["voxel_count"] > 0
        assert d1["patient_left"]["voxel_count"] > 0
        # Right lung was seeded at -820 HU, Left lung at -680 HU
        assert d1["patient_right"]["mean_hu"] < d1["patient_left"]["mean_hu"]

        # Repeat returns cached=True
        r2 = client.get(f"/api/v2/study/{sid}/lung-histograms")
        assert r2.status_code == 200
        assert r2.json()["cached"] is True

        # Study without lung mask returns UNAVAILABLE
        r_unavail = client.get(f"/api/v2/study/{sid_no_mask}/lung-histograms")
        assert r_unavail.status_code == 200
        assert r_unavail.json()["status"] == "UNAVAILABLE"
    finally:
        STUDY_STORE.pop(sid, None)
        STUDY_STORE.pop(sid_no_mask, None)


def test_dicom_tags_strict_allowlist_excludes_pii_and_dates():
    sid = "TEST-DICOM-ALLOW"
    _register_test_study(sid, include_lung_mask=True)
    try:
        r = client.get(f"/api/v2/study/{sid}/dicom-tags")
        assert r.status_code == 200
        data = r.json()
        assert set(data.keys()) == set(DICOM_TAG_ALLOWLIST)
        serialized = json.dumps(data)
        for forbidden_substr in (
            "SENSITIVE_NAME",
            "SENSITIVE_PID_999",
            "DO_NOT_LEAK",
            "SECRET_HOSPITAL",
            "1970-01-01",
            "2026-01-15",
            "patient_name",
            "patient_id",
            "birth_date",
            "institution",
            "study_date",
        ):
            assert forbidden_substr not in serialized
    finally:
        STUDY_STORE.pop(sid, None)


def test_demo_bundle_derived_from_real_results_files(tmp_path):
    r = client.get("/api/v2/demo/bundle")
    assert r.status_code == 200
    bundle = r.json()
    assert bundle["status"] == "AVAILABLE"
    assert len(bundle["source_files"]) > 0
    assert any("exp_01_metrics.json" in f for f in bundle["source_files"])

    # Verify numbers match real file on disk rather than fabricated constants
    exp_real = json.loads(Path("results/exp_01_metrics.json").read_text(encoding="utf-8"))
    assert bundle["benchmark_summary"]["roc_auc"] == exp_real["primary_metrics"]["roc_auc"]
    assert bundle["benchmark_summary"]["test_scans_total"] == exp_real["test_scans_total"]

    # Verify demo thumbnail & calibrated probability distribution equivalents from real results/
    assert "histogram_equivalent" not in bundle
    assert bundle["thumbnail_equivalent"]["status"] == "AVAILABLE"
    assert bundle["thumbnail_equivalent"]["planes"]["axial"].startswith("data:image/png;base64,")
    assert bundle["probability_distribution_equivalent"]["status"] == "AVAILABLE"
    assert bundle["probability_distribution_equivalent"]["kind"] == "calibrated_probability_distribution"
    assert sum(bundle["probability_distribution_equivalent"]["patient_right_counts"]) > 0

    # Empty directory -> UNAVAILABLE
    empty_bundle = build_demo_bundle(results_dir=tmp_path)
    assert empty_bundle["status"] == "UNAVAILABLE"


def test_lung_hu_histogram_flipped_orientation_and_out_of_range_counts():
    HISTOGRAM_CACHE.clear()
    sid_a = "TEST-HIST-FLIP-A"
    sid_b = "TEST-HIST-FLIP-B"
    shape = (12, 24, 24)
    vol_a = np.full(shape, 20.0, dtype=np.float32)
    mask_a = np.zeros(shape, dtype=bool)
    # Patient Right (image-left x: 2..8) -> -850 HU + 2 out-of-range low voxels
    vol_a[2:10, 4:20, 2:8] = -850.0
    vol_a[2, 4, 2] = -1500.0
    vol_a[3, 4, 2] = -1400.0
    mask_a[2:10, 4:20, 2:8] = True
    # Patient Left (image-right x: 16..22) -> -550 HU + 1 out-of-range high voxel
    vol_a[2:10, 4:20, 16:22] = -550.0
    vol_a[2, 4, 16] = 450.0
    mask_a[2:10, 4:20, 16:22] = True

    sv_a = StudyVolume(study_id=sid_a, volume_hu=vol_a, spacing_mm=(1.25, 0.7, 0.7), is_synthetic=True)
    volume_manager.register_volume(sid_a, sv_a)
    STUDY_STORE[sid_a] = {"study_id": sid_a, "series_hash": sv_a.volume_hash, "lung_mask": mask_a}

    # Flip horizontally along X axis
    vol_b = vol_a[:, :, ::-1].copy()
    mask_b = mask_a[:, :, ::-1].copy()
    sv_b = StudyVolume(study_id=sid_b, volume_hu=vol_b, spacing_mm=(1.25, 0.7, 0.7), is_synthetic=True)
    volume_manager.register_volume(sid_b, sv_b)
    STUDY_STORE[sid_b] = {"study_id": sid_b, "series_hash": sv_b.volume_hash, "lung_mask": mask_b}

    try:
        ha = client.get(f"/api/v2/study/{sid_a}/lung-histograms").json()
        hb = client.get(f"/api/v2/study/{sid_b}/lung-histograms").json()

        assert ha["out_of_range_voxels"] == {"below_min_hu": 2, "above_max_hu": 1, "total": 3}
        assert ha["patient_right"]["out_of_range_voxels"] == {"below_min_hu": 2, "above_max_hu": 0, "total": 2}
        assert ha["patient_left"]["out_of_range_voxels"] == {"below_min_hu": 0, "above_max_hu": 1, "total": 1}

        # Horizontal flip swaps patient_right <-> patient_left
        assert ha["patient_right"]["voxel_count"] == hb["patient_left"]["voxel_count"]
        assert ha["patient_left"]["voxel_count"] == hb["patient_right"]["voxel_count"]
        assert ha["patient_right"]["mean_hu"] == hb["patient_left"]["mean_hu"]
        assert ha["patient_left"]["mean_hu"] == hb["patient_right"]["mean_hu"]
        assert ha["patient_right"]["counts"] == hb["patient_left"]["counts"]
        assert ha["patient_left"]["counts"] == hb["patient_right"]["counts"]
        assert hb["patient_left"]["out_of_range_voxels"] == ha["patient_right"]["out_of_range_voxels"]
        assert hb["patient_right"]["out_of_range_voxels"] == ha["patient_left"]["out_of_range_voxels"]
    finally:
        STUDY_STORE.pop(sid_a, None)
        STUDY_STORE.pop(sid_b, None)


def test_demo_bundle_reads_frozen_threshold_from_exp_01_metrics(tmp_path):
    import json
    from pathlib import Path
    from backend.api.workstation_data import build_demo_bundle

    exp_path = Path("results/exp_01_metrics.json")
    if exp_path.is_file():
        expected = json.loads(exp_path.read_text(encoding="utf-8"))[
            "test_froc_subset3"
        ]["headline_validation_frozen_operating_points"]["target_1_0_fp_scan"]["threshold"]
        r = client.get("/api/v2/demo/bundle")
        assert r.status_code == 200
        assert r.json()["operating_threshold"] == expected

    # When metrics file has no threshold, operating_threshold must be None (never hardcoded)
    (tmp_path / "split_manifest.json").write_text('{"train": ["a"]}', encoding="utf-8")
    empty_bundle = build_demo_bundle(results_dir=tmp_path)
    assert empty_bundle["status"] == "AVAILABLE"
    assert empty_bundle["operating_threshold"] is None
