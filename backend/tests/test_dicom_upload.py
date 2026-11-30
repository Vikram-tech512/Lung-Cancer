"""
backend/tests/test_dicom_upload.py
====================================
Tests for genuine DICOM upload, archive inspection, multi-vendor checking,
quality validation, and data integrity safeguards.
"""

import io
import zipfile
import pytest
from pathlib import Path
from fastapi.testclient import TestClient
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian
import numpy as np

from backend.api.service import app, STUDY_STORE
from backend.tests.test_hospital_interop import create_synthetic_slice


@pytest.fixture
def client():
    return TestClient(app)


def test_upload_missing_file_returns_400(client):
    """Uploading without a file payload must be rejected with 400."""
    res = client.post("/api/v2/dicom/upload")
    assert res.status_code == 400
    assert "No DICOM file or archive provided" in res.json()["detail"]


def test_upload_empty_file_returns_400(client):
    """Uploading an empty file must be rejected with 400."""
    files = {"file": ("empty.dcm", b"", "application/octet-stream")}
    res = client.post("/api/v2/dicom/upload", files=files)
    assert res.status_code == 400
    assert "empty" in res.json()["detail"].lower()


def test_upload_non_dicom_archive_returns_400(client):
    """Uploading a zip with text files must report no readable DICOM files."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("notes.txt", "This is not a DICOM file")
    buf.seek(0)

    files = {"file": ("corrupt.zip", buf.getvalue(), "application/zip")}
    res = client.post("/api/v2/dicom/upload", files=files)
    assert res.status_code == 400
    assert "no readable dicom files" in res.json()["detail"].lower()


def test_upload_genuine_dicom_zip_success(client):
    """Uploading a genuine zip of DICOM slices must compute real slice counts,
    extract real vendor metadata, perform de-identification, and mark is_synthetic=False.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(10):
            ds = create_synthetic_slice(
                z_pos=i * 2.0,
                manufacturer="TOSHIBA",
                slice_thickness=2.0
            )
            slice_buf = io.BytesIO()
            ds.save_as(slice_buf, write_like_original=False)
            zf.writestr(f"slice_{i:03d}.dcm", slice_buf.getvalue())
    buf.seek(0)

    files = {"file": ("toshiba_study.zip", buf.getvalue(), "application/zip")}
    res = client.post("/api/v2/dicom/upload", files=files)
    assert res.status_code == 200
    data = res.json()

    assert "study_id" in data
    study_id = data["study_id"]
    assert study_id in STUDY_STORE

    stored = STUDY_STORE[study_id]
    # Verify metadata is genuinely extracted, NOT hardcoded GE Apex / 196 slices!
    assert stored["is_synthetic"] is False
    assert stored["slice_count"] == 10
    assert stored["slice_thickness"] == 2.0
    assert stored["compatibility_report"]["vendor"] == "CANON/TOSHIBA"
    assert stored["deidentification_audit"]["stage_status"] == "PASS"
    assert stored["patient_id"].startswith("ANON-")
    assert stored["nodules"] == []


def test_upload_mhd_raw_archive_success(client):
    """Uploading a zip containing a .mhd/.raw pair must successfully ingest and register the volume."""
    subset0 = Path("data/LUNA16/subset0")
    mhd_files = list(subset0.glob("*.mhd"))
    if not mhd_files:
        pytest.skip("No LUNA16 .mhd files found on disk.")

    mhd_path = mhd_files[0]
    raw_path = mhd_path.with_suffix(".raw")
    if not raw_path.exists():
        pytest.skip(f"Accompanying raw file {raw_path} not found.")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(mhd_path, arcname=mhd_path.name)
        zf.write(raw_path, arcname=raw_path.name)
    buf.seek(0)

    files = {"file": ("luna16_sample.zip", buf.getvalue(), "application/zip")}
    res = client.post("/api/v2/dicom/upload", files=files)
    assert res.status_code == 200
    data = res.json()
    assert "study_id" in data
    study_id = data["study_id"]
    assert study_id in STUDY_STORE
    stored = STUDY_STORE[study_id]
    assert stored["is_synthetic"] is False
    assert stored["modality"] == "CT"
    assert stored["slice_count"] > 0
    assert stored["mhd_file"] is not None

def test_list_examples_when_env_unset(client, monkeypatch):
    monkeypatch.delenv("LUNA16_DATA_DIR", raising=False)
    res = client.get("/api/v2/examples")
    assert res.status_code == 200
    data = res.json()
    assert data["examples"] == []
    assert "not configured" in data["message"].lower() or "unset" in data["message"].lower()


def test_load_example_rejects_path_traversal(client):
    for bad_name in ["../secret.mhd", "..\\secret.mhd", "subset0/scan.mhd", "sub/../scan.mhd"]:
        res = client.post("/api/v2/examples", json={"filename": bad_name})
        assert res.status_code == 400
        assert "path separators" in res.json()["detail"].lower() or "traversal" in res.json()["detail"].lower()


def test_load_example_missing_file_returns_404(client, monkeypatch, tmp_path):
    monkeypatch.setenv("LUNA16_DATA_DIR", str(tmp_path))
    res = client.post("/api/v2/examples", json={"filename": "non_existent_scan.mhd"})
    assert res.status_code == 404
    assert "not found" in res.json()["detail"].lower()


# ==============================================================================
# Security & Deployment Safeguards (Task 1 & Task 5)
# ==============================================================================

def test_api_access_token_enforcement(client, monkeypatch):
    """
    When API_ACCESS_TOKEN is configured:
    - Protected endpoints require X-API-Key with constant-time matching.
    - Missing or incorrect key yields HTTP 401.
    - Health and documentation endpoints remain strictly exempt.
    """
    test_secret = "secret-token-deploy-check-8899"
    monkeypatch.setenv("API_ACCESS_TOKEN", test_secret)

    # 1. Protected endpoint without token -> 401
    res_no_token = client.get("/api/v2/cases")
    assert res_no_token.status_code == 401
    assert "invalid or missing api key" in res_no_token.json()["detail"].lower()

    # 2. Protected endpoint with invalid token -> 401
    res_bad_token = client.get("/api/v2/cases", headers={"X-API-Key": "incorrect-token-value"})
    assert res_bad_token.status_code == 401

    # 3. Protected endpoint with valid token via X-API-Key -> 200
    res_valid_key = client.get("/api/v2/cases", headers={"X-API-Key": test_secret})
    assert res_valid_key.status_code == 200

    # 4. Protected endpoint with valid token via Authorization: Bearer -> 200
    res_bearer = client.get("/api/v2/cases", headers={"Authorization": f"Bearer {test_secret}"})
    assert res_bearer.status_code == 200

    # 5. Exempt endpoints: /health, /health/ready, /health/live, /api/v2/health without token -> 200
    assert client.get("/health").status_code == 200
    assert client.get("/health/ready").status_code == 200
    assert client.get("/health/live").status_code == 200
    assert client.get("/api/v2/health").status_code == 200

    # 6. Exempt endpoints: /docs and /openapi.json without token
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200

    # 7. Exempt preflight OPTIONS request
    opt_res = client.options("/api/v2/cases", headers={
        "Origin": "https://my-app.vercel.app",
        "Access-Control-Request-Method": "GET"
    })
    assert opt_res.status_code in (200, 204)


def test_api_access_token_disabled_by_default(client, monkeypatch):
    """When API_ACCESS_TOKEN is unset or empty, authentication is disabled."""
    monkeypatch.delenv("API_ACCESS_TOKEN", raising=False)
    res = client.get("/api/v2/cases")
    assert res.status_code == 200


def test_cors_middleware_origin_validation():
    """
    Verifies CORS filtering:
    - Allowed origins receive Access-Control-Allow-Origin header.
    - Disallowed origins do NOT receive Access-Control-Allow-Origin.
    """
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.testclient import TestClient

    # Construct test app with specific CORS origins and regex
    test_app = FastAPI()
    test_app.add_middleware(
        CORSMiddleware,
        allow_origins=["https://allowed-frontend.vercel.app"],
        allow_origin_regex=r"^https://.*\.trycloudflare\.com$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @test_app.get("/test")
    def ping():
        return {"status": "ok"}

    tc = TestClient(test_app)

    # Allowed exact origin
    res_allowed = tc.get("/test", headers={"Origin": "https://allowed-frontend.vercel.app"})
    assert res_allowed.headers.get("access-control-allow-origin") == "https://allowed-frontend.vercel.app"

    # Allowed regex origin (trycloudflare)
    res_tunnel = tc.get("/test", headers={"Origin": "https://random-subdomain.trycloudflare.com"})
    assert res_tunnel.headers.get("access-control-allow-origin") == "https://random-subdomain.trycloudflare.com"

    # Disallowed origin
    res_disallowed = tc.get("/test", headers={"Origin": "https://malicious-site.example.com"})
    assert "access-control-allow-origin" not in res_disallowed.headers


def test_list_examples_with_split_manifest(client, tmp_path, monkeypatch):
    """GET /api/v2/examples labels split from split_manifest.json and sorts test scans first."""
    import json
    manifest = json.loads(Path("results/split_manifest.json").read_text(encoding="utf-8"))
    train_uid = manifest["scans"]["train_scans"][0]
    val_uid = manifest["scans"]["val_scans"][0]
    test_uid = manifest["scans"]["test_scans"][0]

    for sub, uid in [("subset0", train_uid), ("subset2", val_uid), ("subset3", test_uid), ("subset0", "unknown_scan_uid")]:
        d = tmp_path / sub
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{uid}.mhd").write_text("ObjectType = Image\n", encoding="utf-8")

    monkeypatch.setenv("LUNA16_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("SPLIT_MANIFEST_PATH", raising=False)
    monkeypatch.delenv("API_ACCESS_TOKEN", raising=False)

    res = client.get("/api/v2/examples")
    assert res.status_code == 200
    examples = res.json()["examples"]
    assert len(examples) == 4
    assert examples[0]["seriesuid"] == test_uid
    assert examples[0]["split"] == "test"
    splits_by_uid = {e["seriesuid"]: e["split"] for e in examples}
    assert splits_by_uid[val_uid] == "validation"
    assert splits_by_uid[train_uid] == "train"
    assert splits_by_uid["unknown_scan_uid"] == "unknown"


def test_list_examples_without_split_manifest(client, tmp_path, monkeypatch):
    """When split_manifest.json is missing, GET /api/v2/examples sets split='unknown'."""
    d = tmp_path / "subset3"
    d.mkdir(parents=True, exist_ok=True)
    (d / "sample_scan.mhd").write_text("ObjectType = Image\n", encoding="utf-8")

    monkeypatch.setenv("LUNA16_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SPLIT_MANIFEST_PATH", str(tmp_path / "missing_manifest.json"))
    monkeypatch.delenv("API_ACCESS_TOKEN", raising=False)

    res = client.get("/api/v2/examples")
    assert res.status_code == 200
    examples = res.json()["examples"]
    assert len(examples) == 1
    assert examples[0]["split"] == "unknown"


def test_slice_render_access_key_enforcement(client, monkeypatch):
    """Slice render endpoint returns 401 without X-API-Key and 200 with it when API_ACCESS_TOKEN is set."""
    from backend.dicom.volume_manager import StudyVolume, volume_manager

    study_id = "CASE-SLICE-AUTH-TEST"
    vol = np.full((4, 32, 32), -700.0, dtype=np.float32)
    STUDY_STORE[study_id] = {"study_id": study_id, "slice_count": 4, "is_synthetic": True, "nodules": []}
    volume_manager.register_volume(study_id, StudyVolume(study_id=study_id, volume_hu=vol, spacing_mm=(1.25, 0.7, 0.7)))

    try:
        monkeypatch.setenv("API_ACCESS_TOKEN", "slice-secret-token")
        res_unauth = client.get(f"/api/v2/study/{study_id}/slice/0/render")
        assert res_unauth.status_code == 401

        res_auth = client.get(
            f"/api/v2/study/{study_id}/slice/0/render",
            headers={"X-API-Key": "slice-secret-token"},
        )
        assert res_auth.status_code == 200
        assert res_auth.headers.get("content-type") == "image/png"

        monkeypatch.delenv("API_ACCESS_TOKEN", raising=False)
        res_open = client.get(f"/api/v2/study/{study_id}/slice/0/render")
        assert res_open.status_code == 200
    finally:
        STUDY_STORE.pop(study_id, None)
