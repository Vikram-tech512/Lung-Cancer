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
    """POST /api/v2/detect-nodules without a file must return 400 with a clear message."""
    res = client.post("/api/v2/detect-nodules")
    assert res.status_code == 400
    assert "no dicom file" in res.json()["detail"].lower()


def test_detect_nodules_empty_zip(client):
    """Uploading an empty zip archive must return 400."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w"):
        pass
    buf.seek(0)
    res = client.post(
        "/api/v2/detect-nodules",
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
        "/api/v2/detect-nodules",
        files={"file": ("corrupt.zip", buf.getvalue(), "application/zip")},
    )
    assert res.status_code == 400
    assert "no readable dicom" in res.json()["detail"].lower()


def test_detect_nodules_happy_path_and_task_auto_assignment(client, tmp_path, monkeypatch):
    """Uploading a valid CT archive returns nodules with coordinates and auto-assigns a review task."""
    from backend.reports.generator import ReportGenerator
    orig_init = ReportGenerator.__init__
    monkeypatch.setattr(
        ReportGenerator,
        "__init__",
        lambda self, output_dir=None: orig_init(self, output_dir=str(tmp_path / "reports")),
    )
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
        "/api/v2/detect-nodules",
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
        json={"assigned_reader": "REVIEWER-SLOT-02", "priority": "URGENT_REVIEW", "status": "IN_PROGRESS"},
    )
    assert assign_res.status_code == 200
    assert assign_res.json()["assignment"]["assigned_reader"] == "REVIEWER-SLOT-02"

    sign_res = client.post(
        f"/api/v2/study/{study_id}/report/sign-off",
        json={"lung_rads": "Lung-RADS 4A (Suspicious)", "reader_name": "REVIEWER-SLOT-02", "clinician_impression": "Verified."},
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


def test_detect_nodules_auth_and_cors(client, monkeypatch):
    """/api/v2/detect-nodules enforces API_ACCESS_TOKEN and responds to CORS preflight."""
    monkeypatch.setenv("API_ACCESS_TOKEN", "detect-secret-123")
    res_unauth = client.post("/api/v2/detect-nodules")
    assert res_unauth.status_code == 401

    res_auth = client.post("/api/v2/detect-nodules", headers={"X-API-Key": "detect-secret-123"})
    assert res_auth.status_code == 400  # passed auth, missing file

    opt_res = client.options(
        "/api/v2/detect-nodules",
        headers={"Origin": "https://my-app.vercel.app", "Access-Control-Request-Method": "POST"},
    )
    assert opt_res.status_code in (200, 204)
    assert "access-control-allow-origin" in opt_res.headers


def test_detector_naming_honest_fallback(client):
    """Requesting nnDetection when unavailable must report the fallback detector that actually ran."""
    ds = create_synthetic_slice(z_pos=0.0, manufacturer="SIEMENS", slice_thickness=2.0)
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.SamplesPerPixel = 1
    s_buf = io.BytesIO()
    ds.save_as(s_buf, write_like_original=False)

    res = client.post(
        "/api/v2/detect-nodules",
        files={"file": ("slice_000.dcm", s_buf.getvalue(), "application/dicom")},
        data={"requested_detector": "nndetection"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["detector_backend"] == "heuristic_log_dog"
    assert "Heuristic" in data["detector_display_name"]


def test_annotated_luna16_scan_localization():
    """Detector centroid on an annotated LUNA16 scan matches known ground-truth world coordinates."""
    import csv
    import math
    from backend.dicom.loader import DICOMLoader
    from backend.pipeline.stages.detection import DetectionStage

    series_uid = "1.3.6.1.4.1.14519.5.2.1.6279.6001.134996872583497382954024478441"
    mhd_path = Path(f"data/LUNA16/subset0/{series_uid}.mhd")
    ann_path = Path("data/LUNA16/annotations.csv")
    if not mhd_path.is_file() or not ann_path.is_file():
        pytest.skip("LUNA16 subset0 sample or annotations.csv not on disk")

    with open(ann_path, "r", encoding="utf-8") as f:
        gt_rows = [r for r in csv.DictReader(f) if r["seriesuid"] == series_uid]
    assert len(gt_rows) > 0
    gt_xyz = (float(gt_rows[0]["coordX"]), float(gt_rows[0]["coordY"]), float(gt_rows[0]["coordZ"]))

    vol_hu, spacing_zyx, meta = DICOMLoader.load_mhd(mhd_path)
    origin_xyz = meta["OriginXYZ"]
    detector = DetectionStage(max_candidates=100)
    cands = detector.detect_candidates(volume=vol_hu, raw_volume=vol_hu, spacing=spacing_zyx)
    assert len(cands) > 0

    dists = []
    for c in cands:
        cz, cy, cx = c["centroid_zyx"]
        wx = origin_xyz[0] + cx * spacing_zyx[2]
        wy = origin_xyz[1] + cy * spacing_zyx[1]
        wz = origin_xyz[2] + cz * spacing_zyx[0]
        dists.append(math.sqrt((wx - gt_xyz[0]) ** 2 + (wy - gt_xyz[1]) ** 2 + (wz - gt_xyz[2]) ** 2))
    assert min(dists) < 5.0


def test_review_assignment_empty_db_migration_and_no_pii(tmp_path, monkeypatch):
    """Startup migration creates review_assignments on an empty DB and READERS contains no PII."""
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("SECRET_KEY", "test-secret")
    from sqlalchemy import create_engine, inspect
    from sqlalchemy.orm import sessionmaker
    from backend.database.models import ReviewAssignment, ensure_review_assignment_schema
    from backend.api.service import READERS

    for r in READERS:
        assert "@" not in r
        assert not r.startswith("Dr.")

    db_path = tmp_path / "empty.db"
    eng = create_engine(f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False})
    ensure_review_assignment_schema(eng)

    inspector = inspect(eng)
    assert "review_assignments" in inspector.get_table_names()

    Session = sessionmaker(bind=eng)
    with Session() as db:
        row = ReviewAssignment(study_id="CASE-EMPTY-DB", assigned_reader=READERS[0], status="PENDING_REVIEW")
        db.add(row)
        db.commit()
        fetched = db.query(ReviewAssignment).filter_by(study_id="CASE-EMPTY-DB").first()
        assert fetched is not None
        assert fetched.assigned_reader == READERS[0]


def test_folder_upload_validation_limits(client):
    """Folder upload rejects path traversal, unsupported file types, and >500 files."""
    res_trav = client.post(
        "/api/v2/detect-nodules",
        files=[("files", ("../../etc/passwd.dcm", b"dummy", "application/dicom"))],
    )
    assert res_trav.status_code == 400
    assert "path traversal" in res_trav.json()["detail"].lower()

    res_bad_ext = client.post(
        "/api/v2/detect-nodules",
        files=[("files", ("study/notes.txt", b"not a dicom", "text/plain"))],
    )
    assert res_bad_ext.status_code == 400
    assert "unsupported file type" in res_bad_ext.json()["detail"].lower()

    many_files = [("files", (f"study/slice_{i:03d}.dcm", b"x", "application/dicom")) for i in range(501)]
    res_count = client.post("/api/v2/detect-nodules", files=many_files)
    assert res_count.status_code == 400
    assert "too many files" in res_count.json()["detail"].lower()


def test_detect_nodules_image_upload(client):
    """Uploading single or multi-slice CT image files (PNG/JPEG) registers a study cleanly."""
    from PIL import Image
    import numpy as np

    # Create a 128x128 synthetic chest-like grayscale image: lung parenchyma dark oval + bright focal lesion
    arr = np.full((128, 128), 180, dtype=np.uint8)
    y, x = np.ogrid[:128, :128]
    arr[((x - 40) ** 2 + (y - 64) ** 2) <= 22 ** 2] = 35
    arr[((x - 88) ** 2 + (y - 64) ** 2) <= 22 ** 2] = 35
    arr[((x - 40) ** 2 + (y - 64) ** 2) <= 5 ** 2] = 195
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    png_bytes = buf.getvalue()

    res = client.post(
        "/api/v2/detect-nodules",
        files={"file": ("ct_slice.png", png_bytes, "image/png")},
    )
    assert res.status_code == 200
    data = res.json()
    sid = data["study_id"]
    assert sid in STUDY_STORE
    assert STUDY_STORE[sid]["slice_count"] == 1
    assert STUDY_STORE[sid]["qc_status"] == "WARNING"
    assert len(data["nodules"]) >= 1

    tags_res = client.get(f"/api/v2/study/{sid}/dicom-tags")
    assert tags_res.status_code == 200
    assert tags_res.json()["voxel_spacing"] is None

    nod_res = client.get(f"/api/v2/nodules/{sid}")
    assert nod_res.status_code == 200
    nod_data = nod_res.json()
    assert nod_data["slice_thickness"] is None
    assert nod_data["pixel_spacing"] is None
    assert len(nod_data["nodules"]) >= 1

    # Multi-slice image stack via `files`
    res_multi = client.post(
        "/api/v2/detect-nodules",
        files=[
            ("files", ("slice_001.png", png_bytes, "image/png")),
            ("files", ("slice_002.png", png_bytes, "image/png")),
        ],
    )
    assert res_multi.status_code == 200
    sid_multi = res_multi.json()["study_id"]
    assert STUDY_STORE[sid_multi]["slice_count"] == 2


