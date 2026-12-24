"""
backend/datasets/segmentation_prep.py
=====================================
Stage 8C — Dataset Verification, Coordinate Alignment & Patient-Level Split
Preparation for Independent 3D Lung-Field (Task A) and Pulmonary Nodule (Task B)
Segmentation.

STRICT RULES:
  - Never hardcodes local dataset paths (resolves lazily from env vars).
  - Never silently falls back to synthetic data.
  - Never silently resizes or transposes masks to force dimension matches.
  - Never converts LUNA16 candidate coordinates into segmentation ground truth.
  - Never converts missing annotations into negative samples.
  - Never trains models or modifies checkpoints.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    sitk = None  # type: ignore[assignment]
    HAS_SITK = False

from backend.datasets.lidc_idri import (
    consensus_mask_from_annotator_masks,
    patient_level_split,
)
from backend.datasets.patient_split import _verify_no_overlap


# ─────────────────────────────────────────────────────────────────────────────
#  Lazy Environment Path Resolution
# ─────────────────────────────────────────────────────────────────────────────

def get_luna16_data_dir(explicit: Optional[str | Path] = None) -> Path:
    """Resolve LUNA16 root lazily from argument or $env:LUNA16_DATA_DIR."""
    if explicit is not None:
        return Path(explicit)
    val = os.environ.get("LUNA16_DATA_DIR")
    if not val:
        raise ValueError(
            "LUNA16_DATA_DIR environment variable is not set. "
            "Set $env:LUNA16_DATA_DIR to your local LUNA16 root directory."
        )
    return Path(val)


def get_lung_masks_dir(explicit: Optional[str | Path] = None) -> Path:
    """Resolve genuine lung-field masks directory (e.g. seg-lungs-LUNA16)."""
    if explicit is not None:
        return Path(explicit)
    val = os.environ.get("LUNG_MASKS_DIR")
    if val:
        return Path(val)
    luna_env = os.environ.get("LUNA16_DATA_DIR")
    if luna_env:
        return Path(luna_env) / "seg-lungs-LUNA16"
    raise ValueError(
        "LUNG_MASKS_DIR (or LUNA16_DATA_DIR containing seg-lungs-LUNA16) is not set."
    )


def get_lidc_data_dir(explicit: Optional[str | Path] = None) -> Path:
    """Resolve LIDC-IDRI root lazily from argument or $env:LIDC_IDRI_DIR."""
    if explicit is not None:
        return Path(explicit)
    val = os.environ.get("LIDC_IDRI_DIR")
    if not val:
        raise ValueError(
            "LIDC_IDRI_DIR environment variable is not set. "
            "Set $env:LIDC_IDRI_DIR to your local LIDC-IDRI DICOM directory."
        )
    return Path(val)


# ─────────────────────────────────────────────────────────────────────────────
#  Image / Mask Coordinate & Integrity Validation
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PairValidationResult:
    series_uid: str
    image_path: str
    mask_path: str
    is_valid: bool
    image_size_xyz: Optional[Tuple[int, int, int]] = None
    mask_size_xyz: Optional[Tuple[int, int, int]] = None
    image_spacing_xyz: Optional[Tuple[float, float, float]] = None
    mask_spacing_xyz: Optional[Tuple[float, float, float]] = None
    image_origin_xyz: Optional[Tuple[float, float, float]] = None
    mask_origin_xyz: Optional[Tuple[float, float, float]] = None
    direction_match: Optional[bool] = None
    unique_labels: List[int] = field(default_factory=list)
    mask_voxel_count: int = 0
    is_empty_mask: Optional[bool] = None
    errors: List[str] = field(default_factory=list)


def validate_image_mask_pair(
    image_path: str | Path,
    mask_path: str | Path,
    series_uid: Optional[str] = None,
    valid_labels: Sequence[int] = (0, 1),
    spacing_tol: float = 1e-4,
    origin_tol: float = 1e-3,
    direction_tol: float = 1e-4,
) -> PairValidationResult:
    """Strictly validate that a CT image and mask match in physical space.

    Does NOT resize, transpose, or resample either array.
    """
    img_p = Path(image_path)
    msk_p = Path(mask_path)
    uid = series_uid or img_p.stem
    errors: List[str] = []

    if not HAS_SITK:
        return PairValidationResult(
            series_uid=uid,
            image_path=str(img_p),
            mask_path=str(msk_p),
            is_valid=False,
            errors=["SimpleITK is required for physical coordinate validation."],
        )

    if not img_p.exists():
        errors.append(f"Image file not found: {img_p}")
    if not msk_p.exists():
        errors.append(f"Mask file not found: {msk_p}")
    if errors:
        return PairValidationResult(uid, str(img_p), str(msk_p), False, errors=errors)

    try:
        img = sitk.ReadImage(str(img_p))
    except Exception as exc:
        return PairValidationResult(
            uid, str(img_p), str(msk_p), False, errors=[f"Corrupt or unreadable image: {exc}"]
        )

    try:
        msk = sitk.ReadImage(str(msk_p))
    except Exception as exc:
        return PairValidationResult(
            uid, str(img_p), str(msk_p), False, errors=[f"Corrupt or unreadable mask: {exc}"]
        )

    img_size = tuple(int(v) for v in img.GetSize())
    msk_size = tuple(int(v) for v in msk.GetSize())
    img_spacing = tuple(float(v) for v in img.GetSpacing())
    msk_spacing = tuple(float(v) for v in msk.GetSpacing())
    img_origin = tuple(float(v) for v in img.GetOrigin())
    msk_origin = tuple(float(v) for v in msk.GetOrigin())
    img_dir = np.asarray(img.GetDirection(), dtype=np.float64)
    msk_dir = np.asarray(msk.GetDirection(), dtype=np.float64)

    if len(img_size) != 3 or len(msk_size) != 3:
        errors.append(f"Expected 3D volumes, got image={img_size}, mask={msk_size}")

    if img_size != msk_size:
        errors.append(f"Dimension mismatch: image_size={img_size} != mask_size={msk_size}")

    if not np.allclose(img_spacing, msk_spacing, atol=spacing_tol, rtol=0.0):
        errors.append(f"Spacing mismatch: image_spacing={img_spacing} != mask_spacing={msk_spacing}")

    if not np.allclose(img_origin, msk_origin, atol=origin_tol, rtol=0.0):
        errors.append(f"Origin mismatch: image_origin={img_origin} != mask_origin={msk_origin}")

    direction_match = bool(
        img_dir.shape == msk_dir.shape and np.allclose(img_dir, msk_dir, atol=direction_tol, rtol=0.0)
    )
    if not direction_match:
        errors.append("Direction cosine matrix mismatch between image and mask.")

    msk_arr = sitk.GetArrayFromImage(msk)
    uniq = sorted(int(v) for v in np.unique(msk_arr))
    allowed = set(int(v) for v in valid_labels)
    invalid_vals = [v for v in uniq if v not in allowed]
    if invalid_vals:
        errors.append(f"Invalid mask label values {invalid_vals}; allowed={sorted(allowed)}")

    nonzero_count = int(np.count_nonzero(msk_arr))
    is_empty = nonzero_count == 0
    if is_empty:
        errors.append("Mask is empty (0 foreground voxels).")

    return PairValidationResult(
        series_uid=uid,
        image_path=str(img_p),
        mask_path=str(msk_p),
        is_valid=len(errors) == 0,
        image_size_xyz=img_size if len(img_size) == 3 else None,
        mask_size_xyz=msk_size if len(msk_size) == 3 else None,
        image_spacing_xyz=img_spacing if len(img_spacing) == 3 else None,
        mask_spacing_xyz=msk_spacing if len(msk_spacing) == 3 else None,
        image_origin_xyz=img_origin if len(img_origin) == 3 else None,
        mask_origin_xyz=msk_origin if len(msk_origin) == 3 else None,
        direction_match=direction_match,
        unique_labels=uniq,
        mask_voxel_count=nonzero_count,
        is_empty_mask=is_empty,
        errors=errors,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Task A & Task B Audits
# ─────────────────────────────────────────────────────────────────────────────

def audit_task_a_lung_masks(
    luna_root: Optional[str | Path] = None,
    lung_masks_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Audit Task A (seg-lungs-LUNA16) availability and image/mask alignment."""
    l_root = get_luna16_data_dir(luna_root)
    m_dir = get_lung_masks_dir(lung_masks_dir)

    ct_files = sorted(l_root.rglob("subset*/*.mhd")) if l_root.exists() else []
    seen_uids: Dict[str, Path] = {}
    duplicates: List[str] = []
    for f in ct_files:
        if f.stem in seen_uids:
            duplicates.append(f.stem)
        else:
            seen_uids[f.stem] = f

    if not m_dir.exists():
        return {
            "task": "Task A — Lung-Field Segmentation",
            "dataset_source": "seg-lungs-LUNA16",
            "status": "UNAVAILABLE",
            "luna_root": str(l_root),
            "lung_masks_dir": str(m_dir),
            "ct_scan_count": len(seen_uids),
            "duplicate_scan_count": len(duplicates),
            "ground_truth_mask_count": 0,
            "valid_pair_count": 0,
            "excluded_cases": [],
            "reason": (
                f"Genuine lung-field mask directory not found at {m_dir}. "
                "HU-threshold masks are baseline-only and are NOT counted as ground truth."
            ),
        }

    mask_files = sorted(m_dir.rglob("*.mhd"))
    mask_by_uid = {f.stem: f for f in mask_files}

    valid_pairs: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    spacings_z: List[float] = []
    spacings_xy: List[float] = []

    for uid, ct_path in sorted(seen_uids.items()):
        m_path = mask_by_uid.get(uid)
        if m_path is None:
            excluded.append({"series_uid": uid, "reason": "Missing lung-field mask"})
            continue
        res = validate_image_mask_pair(ct_path, m_path, series_uid=uid, valid_labels=(0, 3, 4, 5))
        if res.is_valid:
            valid_pairs.append(asdict(res))
            if res.image_spacing_xyz:
                spacings_xy.append(res.image_spacing_xyz[0])
                spacings_z.append(res.image_spacing_xyz[2])
        else:
            excluded.append({"series_uid": uid, "reason": "; ".join(res.errors)})

    return {
        "task": "Task A — Lung-Field Segmentation",
        "dataset_source": "seg-lungs-LUNA16",
        "status": "AVAILABLE" if valid_pairs else "BLOCKED",
        "luna_root": str(l_root),
        "lung_masks_dir": str(m_dir),
        "ct_scan_count": len(seen_uids),
        "duplicate_scan_count": len(duplicates),
        "ground_truth_mask_count": len(mask_by_uid),
        "valid_pair_count": len(valid_pairs),
        "excluded_count": len(excluded),
        "excluded_cases": excluded,
        "spacing_z_mm_range": [min(spacings_z), max(spacings_z)] if spacings_z else None,
        "spacing_xy_mm_range": [min(spacings_xy), max(spacings_xy)] if spacings_xy else None,
    }


def audit_task_b_lidc(
    lidc_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Audit Task B (LIDC-IDRI) availability without fabricating annotations."""
    try:
        import pylidc  # noqa: F401
        pylidc_installed = True
    except ImportError:
        pylidc_installed = False

    pylidcrc_path = Path.home() / ".pylidcrc"
    pylidcrc_exists = pylidcrc_path.exists()

    root_path: Optional[Path] = None
    root_exists = False
    if lidc_root is not None:
        root_path = Path(lidc_root)
        root_exists = root_path.exists() and any(root_path.iterdir())
    elif os.environ.get("LIDC_IDRI_DIR"):
        root_path = Path(os.environ["LIDC_IDRI_DIR"])
        root_exists = root_path.exists() and any(root_path.iterdir())

    missing_items: List[str] = []
    if not pylidc_installed:
        missing_items.append("pylidc package not installed")
    if not pylidcrc_exists:
        missing_items.append(f"pylidc config file missing: {pylidcrc_path}")
    if not root_exists:
        missing_items.append(
            f"LIDC-IDRI directory unavailable ({root_path or 'LIDC_IDRI_DIR not set'})"
        )

    if missing_items:
        return {
            "task": "Task B — Pulmonary Nodule Segmentation",
            "dataset_source": "LIDC-IDRI",
            "status": "UNAVAILABLE",
            "pylidc_installed": pylidc_installed,
            "pylidcrc_exists": pylidcrc_exists,
            "lidc_root": str(root_path) if root_path else None,
            "patient_count": 0,
            "ct_scan_count": 0,
            "nodule_annotation_count": 0,
            "missing_requirements": missing_items,
            "consensus_protocol": (
                "consensus_mask_from_annotator_masks(agreement_frac=0.5) "
                "preserving individual radiologist masks separately."
            ),
        }

    return {
        "task": "Task B — Pulmonary Nodule Segmentation",
        "dataset_source": "LIDC-IDRI",
        "status": "READY_FOR_ANNOTATION_SCAN",
        "pylidc_installed": True,
        "pylidcrc_exists": True,
        "lidc_root": str(root_path),
        "consensus_protocol": (
            "consensus_mask_from_annotator_masks(agreement_frac=0.5) "
            "preserving individual radiologist masks separately."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Reproducible Patient-Level Split Manifest Builder
# ─────────────────────────────────────────────────────────────────────────────

def build_task_split_manifest(
    records: List[Dict[str, Any]],
    task_name: str,
    out_path: str | Path,
    seed: int = 42,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    excluded_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build and persist a deterministic patient-level split manifest.

    Every record must contain a non-empty `patient_id`.
    Multiple scans from the same patient are always grouped into the same split.
    Verifies zero patient overlap and stores a SHA-256 hash of the partition lists.
    """
    if not records:
        raise ValueError(f"Cannot build split manifest for {task_name}: no valid records provided.")

    by_patient: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        pid = str(rec.get("patient_id") or "").strip()
        if not pid:
            raise ValueError("Every record in split manifest must include a non-empty 'patient_id'.")
        by_patient.setdefault(pid, []).append(rec)

    patient_ids = sorted(by_patient.keys())
    if len(patient_ids) < 3:
        raise ValueError(
            f"At least 3 unique patients are required for train/val/test splitting, got {len(patient_ids)}."
        )

    train_pids, val_pids, test_pids = patient_level_split(
        patient_ids, val_frac=val_frac, test_frac=test_frac, seed=seed
    )
    _verify_no_overlap(train_pids, val_pids, test_pids)

    def _collect(pids: List[str]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for pid in sorted(pids):
            out.extend(by_patient[pid])
        return out

    train_recs = _collect(train_pids)
    val_recs = _collect(val_pids)
    test_recs = _collect(test_pids)

    hash_payload = json.dumps(
        {"train": sorted(train_pids), "val": sorted(val_pids), "test": sorted(test_pids)},
        sort_keys=True,
    )
    split_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()

    manifest = {
        "task": task_name,
        "PATIENT_LEVEL_SPLIT_VERIFIED": True,
        "seed": seed,
        "val_frac": val_frac,
        "test_frac": test_frac,
        "split_hash_sha256": split_hash,
        "counts": {
            "train_patients": len(train_pids),
            "val_patients": len(val_pids),
            "test_patients": len(test_pids),
            "train_scans": len(train_recs),
            "val_scans": len(val_recs),
            "test_scans": len(test_recs),
            "excluded": len(excluded_records or []),
        },
        "patient_ids": {
            "train": sorted(train_pids),
            "val": sorted(val_pids),
            "test": sorted(test_pids),
        },
        "train": train_recs,
        "val": val_recs,
        "test": test_recs,
        "excluded": excluded_records or [],
    }

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def verify_split_manifest_integrity(manifest_path: str | Path) -> bool:
    """Verify SHA-256 hash and zero patient overlap of a saved split manifest."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not data.get("PATIENT_LEVEL_SPLIT_VERIFIED"):
        raise ValueError("Manifest missing PATIENT_LEVEL_SPLIT_VERIFIED flag.")

    train_pids = sorted({str(r["patient_id"]) for r in data["train"]})
    val_pids = sorted({str(r["patient_id"]) for r in data["val"]})
    test_pids = sorted({str(r["patient_id"]) for r in data["test"]})

    _verify_no_overlap(train_pids, val_pids, test_pids)

    hash_payload = json.dumps(
        {"train": train_pids, "val": val_pids, "test": test_pids},
        sort_keys=True,
    )
    recomputed = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()
    if recomputed != data.get("split_hash_sha256"):
        raise ValueError(
            f"Split manifest hash mismatch: stored={data.get('split_hash_sha256')}, "
            f"recomputed={recomputed}"
        )
    return True


if __name__ == "__main__":
    report: Dict[str, Any] = {}
    try:
        report["task_a"] = audit_task_a_lung_masks()
    except Exception as exc:
        report["task_a"] = {"status": "UNAVAILABLE", "error": str(exc)}
    report["task_b"] = audit_task_b_lidc()
    print(json.dumps(report, indent=2))
