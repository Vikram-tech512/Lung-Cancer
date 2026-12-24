"""
backend/tests/test_detection_endpoint.py
========================================
Tests for POST /api/v1/detect-nodules, task auto-assignment,
clinician sign-off, and PDF report generation.
"""

import io
import zipfile
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.api.service import app, STUDY_STORE, REVIEW_ASSIGNMENTS
from backend.tests.test_hospital_interop import create_synthetic_slice


@pytest.fixture
def client():
    return TestClient(app)


def test_detect_nodules_missing_files(client):
    """POST /api/v1/detect-nodules without a file must return 400 with a clear message."""
    res = client.post("/api/v1/detect-nodules")
    assert res.status_code == 400
    assert "no dicom file" in res.json()["detail"].lower()


def test_detect_nodules_empty_zip(client):
    """Uploading an empty zip archive must return 400."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w"):
        pass
    buf.seek(0)
    res = client.post(
        "/api/v1/detect-nodules",
        files={"file": ("empty.zip", buf.getvalue(), "application/zip")},
    )
    assert res.status_code == 400


def test_detect_nodules_corrupted_dicom(client):
    """Uploading a zip with non-DICOM bytes must return 400."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("corrupt.dcm", b"NOT_A_VALID_DICOM_STREAM")
    buf.seek(0)
    res = client.post(
        "/api/v1/detect-nodules",
        files={"file": ("corrupt.zip", buf.getvalue(), "application/zip")},
    )
    assert res.status_code == 400
    assert "no readable dicom" in res.json()["detail"].lower()


def test_detect_nodules_happy_path_and_task_auto_assignment(client):
    """Uploading a valid CT archive returns nodules with coordinates and auto-assigns a review task."""
    subset0 = Path("data/LUNA16/subset0")
    mhd_files = sorted(subset0.glob("*.mhd"))
    if mhd_files and mhd_files[0].with_suffix(".raw").exists():
        mhd_path = mhd_files[0]
        raw_path = mhd_path.with_suffix(".raw")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(mhd_path, arcname=mhd_path.name)
            zf.write(raw_path, arcname=raw_path.name)
        buf.seek(0)
        upload_name = "luna16_detect.zip"
    else:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for i in range(16):
                ds = create_synthetic_slice(z_pos=i * 1.5, manufacturer="SIEMENS", slice_thickness=1.5)
                s_buf = io.BytesIO()
                ds.save_as(s_buf, write_like_original=False)
                zf.writestr(f"slice_{i:03d}.dcm", s_buf.getvalue())
        buf.seek(0)
        upload_name = "synthetic_detect.zip"

    res = client.post(
        "/api/v1/detect-nodules",
        files={"file": (upload_name, buf.getvalue(), "application/zip")},
    )
    assert res.status_code == 200
    data = res.json()
    study_id = data["study_id"]
    assert study_id in STUDY_STORE
    assert data["status"] == "PRELIMINARY — requires clinician review"
    assert isinstance(data["nodule_count"], int)
    assert isinstance(data["nodules"], list)
    assert data["processing_time_ms"] >= 0

    if data["nodules"]:
        first = data["nodules"][0]
        assert "world_coords_mm" in first and len(first["world_coords_mm"]) == 3
        assert "pixel_coords" in first and len(first["pixel_coords"]) == 2
        assert "slice_index" in first
        assert "diameter_mm" in first
        assert "confidence_score" in first
        assert first["model_version"] == "heuristic_log_dog_v1"

    # Verify task auto-assignment
    assert study_id in REVIEW_ASSIGNMENTS
    tq = client.get("/api/v2/task-queue")
    assert tq.status_code == 200
    task_ids = [t["study_id"] for t in tq.json()["tasks"]]
    assert study_id in task_ids

    # Reassign and sign off
    assign_res = client.post(
        f"/api/v2/study/{study_id}/assign",
        json={"assigned_reader": "Dr. James Park, MD", "priority": "URGENT_REVIEW", "status": "IN_PROGRESS"},
    )
    assert assign_res.status_code == 200
    assert assign_res.json()["assignment"]["assigned_reader"] == "Dr. James Park, MD"

    sign_res = client.post(
        f"/api/v2/study/{study_id}/report/sign-off",
        json={"lung_rads": "Lung-RADS 4A (Suspicious)", "reader_name": "Dr. James Park, MD", "clinician_impression": "Verified."},
    )
    assert sign_res.status_code == 200
    assert sign_res.json()["status"] == "SIGNED_OFF"
    assert REVIEW_ASSIGNMENTS[study_id]["status"] == "COMPLETED"

    pdf_res = client.get(f"/api/v2/study/{study_id}/report/pdf")
    assert pdf_res.status_code == 200
    assert len(pdf_res.content) > 0


def test_detect_nodules_folder_upload_and_trailing_slash(client):
    """Uploading multiple DICOM slices via `files` field (folder upload) to /api/v1/detect-nodules/ must succeed."""
    multipart_files = []
    for i in range(6):
        ds = create_synthetic_slice(z_pos=i * 2.0, manufacturer="GE", slice_thickness=2.0)
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.SamplesPerPixel = 1
        s_buf = io.BytesIO()
        ds.save_as(s_buf, write_like_original=False)
        multipart_files.append(("files", (f"study_folder/slice_{i:03d}.dcm", s_buf.getvalue(), "application/dicom")))

    res = client.post("/api/v1/detect-nodules/", files=multipart_files)
    assert res.status_code == 200
    data = res.json()
    assert data["detector_backend"] in ("heuristic_log_dog", "nndetection")
    assert data["status"] == "PRELIMINARY — requires clinician review"


def test_2d_image_uploads_rejected_with_http_400(client):
    """Uncalibrated 2D image uploads must be rejected with HTTP 400 on both upload endpoints."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("L", (32, 32), color=128).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    for ext, mime in [("slice.png", "image/png"), ("slice.jpg", "image/jpeg"), ("slice.bmp", "image/bmp"), ("slice.webp", "image/webp")]:
        res_det = client.post("/api/v2/detect-nodules", files={"file": (ext, png_bytes, mime)})
        assert res_det.status_code == 400, f"Expected 400 for {ext} on /detect-nodules"
        assert "uncalibrated 2d image" in res_det.json()["detail"].lower()

    import zipfile
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("slice.png", png_bytes)
    res_up = client.post("/api/v2/dicom/upload", files={"file": ("images.zip", zbuf.getvalue(), "application/zip")})
    assert res_up.status_code == 400
    assert "uncalibrated 2d image" in res_up.json()["detail"].lower()


def test_no_auto_assigned_lung_rads_in_reports_and_api(client):
    """AI must never auto-assign Lung-RADS; reports/APIs return null with an explanatory note."""
    import numpy as np
    from backend.api.service import STUDY_STORE
    from backend.pipeline.job_queue import JobQueueManager
    from backend.segmentation.morphology import analyze_nodule_morphology

    sid = "TEST-NO-AUTOLR"
    STUDY_STORE[sid] = {
        "study_id": sid,
        "patient_id": "ANON-LR",
        "slice_count": 10,
        "qc_status": "PASS",
        "nodules": [{"nodule_id": "N1", "raw_probability": 0.91}],
        "report": {},
    }
    try:
        fhir = client.get(f"/api/v2/dicom/fhir/report/{sid}")
        assert fhir.status_code == 200
        conclusion = fhir.json()["conclusion"]
        assert "not auto-assigned" in conclusion.lower()
        assert "lung-rads 4a" not in conclusion.lower()
        assert "lung-rads 2" not in conclusion.lower()

        long_res = client.get("/api/v2/patient/ANON-LR/longitudinal")
        assert long_res.status_code == 200
        item = [h for h in long_res.json()["history"] if h["study_id"] == sid][0]
        assert item["lung_rads"] is None
        assert "not auto-assigned" in item["lung_rads_note"].lower()
    finally:
        STUDY_STORE.pop(sid, None)

    jq = JobQueueManager()
    lr_stub = jq._determine_lung_rads(12.0, 0.95)
    assert lr_stub["category"] is None
    assert "not auto-assigned" in lr_stub["note"].lower()

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    hm = np.zeros((64, 64), dtype=np.float32)
    hm[20:40, 20:40] = 1.0
    morph = analyze_nodule_morphology(img, hm, predicted_class="Malignant")
    assert morph["lung_rads"] is None
    assert "not auto-assigned" in morph["lung_rads_note"].lower()

