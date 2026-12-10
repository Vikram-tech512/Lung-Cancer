"""
backend/api/workstation_data.py
===============================
Modular Phase 2 backend helpers for:
  - Cached slice thumbnails per plane with finding slice indices
  - Algorithmic lung-mask HU histograms split left/right at mask midline
  - Strict allowlist de-identified DICOM tag projection
  - Precomputed demo bundle derived strictly from real `results/` files
"""

from __future__ import annotations

import base64
import io
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from backend.dicom.volume_manager import WINDOW_LEVEL_PRESETS, StudyVolume
from backend.preprocessing.ct_pipeline import CTPipeline

# ─── Lung HU Histogram Constants & Orientation Convention ────────────────────
LUNG_HU_RANGE: Tuple[float, float] = (-1200.0, 200.0)
LUNG_HU_BIN_WIDTH: float = 50.0
LATERALITY_CONVENTION: str = (
    "Standard DICOM LPS axial convention: image-left (x < midline_x) is Patient Right lung; "
    "image-right (x >= midline_x) is Patient Left lung. Midline is (mask_x_min + mask_x_max) / 2.0."
)

# ─── Strict De-Identified DICOM Tag Allowlist ────────────────────────────────
DICOM_TAG_ALLOWLIST: Tuple[str, ...] = (
    "study_id",
    "modality",
    "voxel_spacing",
    "series_description",
)

# Bounded LRU caches keyed cleanly by series/rendering parameters
_MAX_CACHE_ENTRIES = 64
THUMBNAIL_CACHE: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
SINGLE_THUMB_CACHE: "OrderedDict[Tuple[Any, ...], bytes]" = OrderedDict()
HISTOGRAM_CACHE: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()


def _lru_set(cache: OrderedDict, key: Tuple[Any, ...], value: Any) -> None:
    if key in cache:
        cache.move_to_end(key)
    cache[key] = value
    while len(cache) > _MAX_CACHE_ENTRIES:
        cache.popitem(last=False)


def _get_total_slices_for_plane(vol: StudyVolume, plane: str) -> int:
    p = plane.lower()
    if p == "coronal":
        return vol.height
    if p == "sagittal":
        return vol.width
    return vol.total_slices


def _get_finding_slices_for_plane(
    nodules: List[Dict[str, Any]],
    plane: str,
    total_slices: int,
) -> Dict[int, List[str]]:
    """Map slice index along the requested plane to list of nodule IDs."""
    p = plane.lower()
    axis_idx = 0 if p == "axial" else 1 if p == "coronal" else 2
    by_slice: Dict[int, List[str]] = {}
    for n in nodules or []:
        center = n.get("center_zyx")
        if not isinstance(center, (list, tuple)) or len(center) < 3:
            continue
        try:
            idx = int(round(float(center[axis_idx])))
        except (TypeError, ValueError):
            continue
        idx = max(0, min(max(0, total_slices - 1), idx))
        nid = str(n.get("nodule_id") or "")
        by_slice.setdefault(idx, [])
        if nid and nid not in by_slice[idx]:
            by_slice[idx].append(nid)
    return by_slice


def render_slice_thumbnail_bytes(
    vol: StudyVolume,
    study_id: str,
    plane: str = "axial",
    slice_idx: int = 0,
    size: int = 64,
    window: str = "lung",
    fmt: str = "png",
    wl: Optional[float] = None,
    ww: Optional[float] = None,
) -> Tuple[bytes, bool]:
    """Render and cache a single small slice thumbnail keyed by (study_id, series_hash, plane, size, window, fmt, slice_idx, wl, ww)."""
    p = plane.lower()
    w = window.lower()
    fmt_norm = "jpeg" if fmt.lower() in ("jpg", "jpeg") else "png"
    safe_size = max(16, min(256, int(size)))
    total = _get_total_slices_for_plane(vol, p)
    clamped_idx = max(0, min(max(0, total - 1), int(slice_idx)))

    cache_key = (study_id, vol.volume_hash, p, safe_size, w, fmt_norm, clamped_idx, wl, ww)
    if cache_key in SINGLE_THUMB_CACHE:
        SINGLE_THUMB_CACHE.move_to_end(cache_key)
        return SINGLE_THUMB_CACHE[cache_key], True

    raw_slice = vol.get_slice(p, clamped_idx)
    if wl is not None and ww is not None:
        w_level, w_width = float(wl), float(ww)
    else:
        w_level, w_width = WINDOW_LEVEL_PRESETS.get(w, WINDOW_LEVEL_PRESETS["lung"])

    lower = w_level - (w_width / 2.0)
    upper = w_level + (w_width / 2.0)
    clipped = np.clip(raw_slice, lower, upper)
    norm = (clipped - lower) / max(upper - lower, 1e-4)
    uint8_img = (norm * 255.0).astype(np.uint8)

    img = Image.fromarray(uint8_img, mode="L").resize((safe_size, safe_size), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    if fmt_norm == "jpeg":
        img.convert("RGB").save(buf, format="JPEG", quality=82, optimize=True)
    else:
        img.save(buf, format="PNG", optimize=True)
    data = buf.getvalue()
    _lru_set(SINGLE_THUMB_CACHE, cache_key, data)
    return data, False


def build_study_thumbnails(
    vol: StudyVolume,
    study: Dict[str, Any],
    plane: str = "axial",
    size: int = 64,
    window: str = "lung",
    fmt: str = "png",
    max_items: int = 24,
    wl: Optional[float] = None,
    ww: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Build cached slice thumbnails for a study and plane, always including any slices
    that contain findings, and returning `finding_slice_indices`.
    """
    study_id = str(study.get("study_id") or vol.study_id)
    p = plane.lower()
    if p not in ("axial", "coronal", "sagittal"):
        p = "axial"
    w = window.lower()
    fmt_norm = "jpeg" if fmt.lower() in ("jpg", "jpeg") else "png"
    safe_size = max(16, min(256, int(size)))
    safe_max = max(4, min(64, int(max_items)))
    series_hash = str(study.get("series_hash") or vol.volume_hash)

    total = _get_total_slices_for_plane(vol, p)
    nodules = study.get("nodules") or []
    finding_map = _get_finding_slices_for_plane(nodules, p, total)
    finding_slice_indices = sorted(finding_map.keys())

    cache_key = (study_id, series_hash, p, safe_size, w, fmt_norm, safe_max, tuple(finding_slice_indices), wl, ww)
    if cache_key in THUMBNAIL_CACHE:
        THUMBNAIL_CACHE.move_to_end(cache_key)
        cached_payload = dict(THUMBNAIL_CACHE[cache_key])
        cached_payload["cached"] = True
        return cached_payload

    # Sample evenly across the volume while guaranteeing all finding slices are included
    if total <= safe_max:
        chosen = set(range(total))
    else:
        chosen = set(int(round(v)) for v in np.linspace(0, total - 1, safe_max))
    chosen.update(finding_slice_indices)
    ordered_indices = sorted(chosen)

    mime = "image/jpeg" if fmt_norm == "jpeg" else "image/png"
    thumbnails: List[Dict[str, Any]] = []
    for idx in ordered_indices:
        raw_bytes, _ = render_slice_thumbnail_bytes(
            vol=vol,
            study_id=study_id,
            plane=p,
            slice_idx=idx,
            size=safe_size,
            window=w,
            fmt=fmt_norm,
            wl=wl,
            ww=ww,
        )
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        nids = finding_map.get(idx, [])
        thumbnails.append({
            "slice_index": idx,
            "has_finding": len(nids) > 0,
            "nodule_ids": nids,
            "image_data_url": f"data:{mime};base64,{b64}",
        })

    payload: Dict[str, Any] = {
        "study_id": study_id,
        "series_hash": series_hash,
        "plane": p,
        "size": safe_size,
        "window": w,
        "format": fmt_norm,
        "total_slices": total,
        "finding_slice_indices": finding_slice_indices,
        "thumbnails": thumbnails,
        "cached": False,
    }
    _lru_set(THUMBNAIL_CACHE, cache_key, payload)
    return payload


def compute_lung_hu_histograms(
    vol: Optional[StudyVolume],
    study: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compute cached HU histograms from the study's algorithmic lung mask, split into
    patient_right (image-left, x < midline_x) and patient_left (image-right, x >= midline_x).
    Returns status="UNAVAILABLE" if no lung mask is present or extracted.
    """
    study_id = str(study.get("study_id") or (vol.study_id if vol else ""))
    if "lung_mask" in study and study["lung_mask"] is None:
        return {
            "status": "UNAVAILABLE",
            "study_id": study_id,
            "label": "algorithmic lung mask",
            "reason": "No lung mask is available for this study.",
            "hu_range": list(LUNG_HU_RANGE),
            "bin_width": LUNG_HU_BIN_WIDTH,
            "convention": LATERALITY_CONVENTION,
        }

    if vol is None:
        return {
            "status": "UNAVAILABLE",
            "study_id": study_id,
            "label": "algorithmic lung mask",
            "reason": "Volumetric CT array unavailable.",
            "hu_range": list(LUNG_HU_RANGE),
            "bin_width": LUNG_HU_BIN_WIDTH,
            "convention": LATERALITY_CONVENTION,
        }

    series_hash = str(study.get("series_hash") or vol.volume_hash)
    cache_key = (study_id, series_hash, LUNG_HU_RANGE, LUNG_HU_BIN_WIDTH)
    if cache_key in HISTOGRAM_CACHE:
        HISTOGRAM_CACHE.move_to_end(cache_key)
        res = dict(HISTOGRAM_CACHE[cache_key])
        res["cached"] = True
        return res

    explicit_mask = study.get("lung_mask")
    if explicit_mask is not None:
        mask = np.asarray(explicit_mask, dtype=bool)
        if mask.shape != vol.volume_hu.shape:
            return {
                "status": "UNAVAILABLE",
                "study_id": study_id,
                "label": "algorithmic lung mask",
                "reason": "Stored lung mask shape does not match volume shape.",
                "hu_range": list(LUNG_HU_RANGE),
                "bin_width": LUNG_HU_BIN_WIDTH,
                "convention": LATERALITY_CONVENTION,
            }
    else:
        mask = CTPipeline().extract_lung_mask(vol.volume_hu)

    if not np.any(mask):
        return {
            "status": "UNAVAILABLE",
            "study_id": study_id,
            "label": "algorithmic lung mask",
            "reason": "No lung mask voxels extracted for this study.",
            "hu_range": list(LUNG_HU_RANGE),
            "bin_width": LUNG_HU_BIN_WIDTH,
            "convention": LATERALITY_CONVENTION,
        }

    xs = np.where(mask)[2]
    midline_x = float(xs.min() + xs.max()) / 2.0
    x_grid = np.arange(mask.shape[2], dtype=np.float32)[None, None, :]
    right_mask = mask & (x_grid < midline_x)
    left_mask = mask & (x_grid >= midline_x)

    bin_edges = np.arange(LUNG_HU_RANGE[0], LUNG_HU_RANGE[1] + LUNG_HU_BIN_WIDTH, LUNG_HU_BIN_WIDTH, dtype=np.float32)

    right_vals = vol.volume_hu[right_mask]
    left_vals = vol.volume_hu[left_mask]

    right_counts, _ = np.histogram(right_vals, bins=bin_edges)
    left_counts, _ = np.histogram(left_vals, bins=bin_edges)

    def _oor_stats(vals: np.ndarray) -> Dict[str, int]:
        if vals.size == 0:
            return {"below_min_hu": 0, "above_max_hu": 0, "total": 0}
        below = int(np.sum(vals < LUNG_HU_RANGE[0]))
        above = int(np.sum(vals > LUNG_HU_RANGE[1]))
        return {"below_min_hu": below, "above_max_hu": above, "total": below + above}

    right_oor = _oor_stats(right_vals)
    left_oor = _oor_stats(left_vals)
    total_oor = {
        "below_min_hu": right_oor["below_min_hu"] + left_oor["below_min_hu"],
        "above_max_hu": right_oor["above_max_hu"] + left_oor["above_max_hu"],
        "total": right_oor["total"] + left_oor["total"],
    }

    payload: Dict[str, Any] = {
        "status": "AVAILABLE",
        "study_id": study_id,
        "series_hash": series_hash,
        "label": "algorithmic lung mask",
        "hu_range": [float(LUNG_HU_RANGE[0]), float(LUNG_HU_RANGE[1])],
        "bin_width": float(LUNG_HU_BIN_WIDTH),
        "bin_edges": [float(v) for v in bin_edges.tolist()],
        "midline_x": round(midline_x, 2),
        "convention": LATERALITY_CONVENTION,
        "out_of_range_voxels": total_oor,
        "patient_right": {
            "image_side": "left",
            "voxel_count": int(right_vals.size),
            "mean_hu": round(float(np.mean(right_vals)), 1) if right_vals.size > 0 else None,
            "counts": [int(c) for c in right_counts.tolist()],
            "out_of_range_voxels": right_oor,
        },
        "patient_left": {
            "image_side": "right",
            "voxel_count": int(left_vals.size),
            "mean_hu": round(float(np.mean(left_vals)), 1) if left_vals.size > 0 else None,
            "counts": [int(c) for c in left_counts.tolist()],
            "out_of_range_voxels": left_oor,
        },
        "cached": False,
    }
    _lru_set(HISTOGRAM_CACHE, cache_key, payload)
    return payload


def extract_allowlisted_dicom_tags(study: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return strictly allowlisted de-identified DICOM metadata:
      - study_id (pseudonymous)
      - modality
      - voxel_spacing
      - series_description
    Never returns patient name, patient ID, birth date, institution, or any dates.
    """
    px = study.get("pixel_spacing")
    st_raw = study.get("slice_thickness")
    voxel_spacing: Optional[Dict[str, Any]] = None
    if isinstance(px, (list, tuple)) and len(px) >= 2 and isinstance(st_raw, (int, float)):
        dy = float(px[0])
        dx = float(px[1])
        st = float(st_raw)
        voxel_spacing = {
            "slice_thickness_mm": round(st, 3),
            "pixel_spacing_mm": [round(dy, 3), round(dx, 3)],
        }

    series_desc = (
        study.get("series_description")
        or study.get("compatibility_report", {}).get("kernel")
        or study.get("series_id")
        or "Thoracic CT"
    )
    # Construct strictly from DICOM_TAG_ALLOWLIST
    raw = {
        "study_id": str(study.get("study_id") or "N/A"),
        "modality": str(study.get("modality") or "CT"),
        "voxel_spacing": voxel_spacing,
        "series_description": str(series_desc),
    }
    return {k: raw[k] for k in DICOM_TAG_ALLOWLIST}


def build_demo_bundle(results_dir: Path = Path("results")) -> Dict[str, Any]:
    """
    Build a precomputed demo workstation bundle strictly from real `results/` files.
    Never invents synthetic evaluation metrics.
    """
    exp_path = results_dir / "exp_01_metrics.json"
    cr_path = results_dir / "benchmark_continuous_reporting.json"
    summary_path = results_dir / "master_summary.json"
    split_path = results_dir / "split_manifest.json"

    loaded_files: List[str] = []
    exp_data: Dict[str, Any] = {}
    cr_data: Dict[str, Any] = {}
    summary_data: Dict[str, Any] = {}
    split_data: Dict[str, Any] = {}

    for p, target in (
        (exp_path, "exp"),
        (cr_path, "cr"),
        (summary_path, "summary"),
        (split_path, "split"),
    ):
        if p.is_file():
            try:
                parsed = json.loads(p.read_text(encoding="utf-8"))
                loaded_files.append(p.as_posix())
                if target == "exp":
                    exp_data = parsed
                elif target == "cr":
                    cr_data = parsed
                elif target == "summary":
                    summary_data = parsed
                else:
                    split_data = parsed
            except Exception:
                pass

    if not loaded_files:
        return {
            "status": "UNAVAILABLE",
            "reason": "No completed files found in results/.",
            "source_files": [],
        }

    primary = exp_data.get("primary_metrics", {}) if isinstance(exp_data, dict) else {}
    froc_s3 = (
        exp_data.get("test_froc_subset3") or exp_data.get("froc_subset3") or {}
        if isinstance(exp_data, dict)
        else {}
    )
    headline_1fp = (
        froc_s3.get("headline_validation_frozen_operating_points", {}).get("target_1_0_fp_scan", {})
        if isinstance(froc_s3, dict)
        else {}
    )
    operating_threshold: Optional[float] = None
    try:
        # Read frozen validation operating threshold from results/exp_01_metrics.json
        val_t = headline_1fp.get("threshold")
        if isinstance(val_t, (int, float)) and np.isfinite(float(val_t)):
            operating_threshold = float(val_t)
    except Exception:
        pass

    fast_triage = cr_data.get("fast_triage_mode", {}) if isinstance(cr_data, dict) else {}
    full_mode = cr_data.get("full_mode", {}) if isinstance(cr_data, dict) else {}
    seg_summary = summary_data.get("phase5_segmentation", {}) if isinstance(summary_data, dict) else {}
    scans_evaluated = cr_data.get("data_provenance", {}).get("scans_evaluated", []) if isinstance(cr_data, dict) else []

    split_counts: Dict[str, int] = {}
    if isinstance(split_data, dict):
        for k, v in split_data.items():
            if isinstance(v, list):
                split_counts[k] = len(v)

    thumbnail_eq: Dict[str, Any] = {"status": "UNAVAILABLE", "reason": "No cached candidate coordinates in results/."}
    prob_dist_eq: Dict[str, Any] = {
        "status": "UNAVAILABLE",
        "kind": "calibrated_probability_distribution",
        "reason": "No calibrated probability distribution in results/.",
    }

    # Tracked fallback from results/exp_01_metrics.json (works without untracked .npz files)
    tier_strat = (
        exp_data.get("uncertainty_mc_dropout", {})
        .get("luna16_candidates", {})
        .get("luna16_candidates", {})
        .get("tier_stratification", {})
        if isinstance(exp_data, dict)
        else {}
    )
    if tier_strat:
        prob_dist_eq = {
            "status": "AVAILABLE",
            "kind": "calibrated_probability_distribution",
            "source_file": exp_path.as_posix(),
            "note": "Calibrated uncertainty stratification from tracked results/exp_01_metrics.json (not a lung HU histogram).",
            "tier_counts": {
                k: int(v.get("count", 0)) for k, v in tier_strat.items() if isinstance(v, dict)
            },
        }

    cache_npz = results_dir / "test_stream_cache.npz"
    if cache_npz.is_file():
        try:
            with np.load(cache_npz, allow_pickle=False) as npz:
                coords = npz["coords"]
                probs = npz["probs"][:, 1]
                scan_ids = npz["scan_ids"]
            loaded_files.append(cache_npz.as_posix())
            if coords.shape[0] > 0:
                first_scan = str(scan_ids[0])
                scan_mask = scan_ids == scan_ids[0]
                sc_coords = coords[scan_mask]
                sc_probs = probs[scan_mask]

                def _render_proj_64(axis_a: int, axis_b: int) -> str:
                    grid = np.zeros((64, 64), dtype=np.float32)
                    a_vals = sc_coords[:, axis_a]
                    b_vals = sc_coords[:, axis_b]
                    a_span = max(1e-3, float(a_vals.max() - a_vals.min()))
                    b_span = max(1e-3, float(b_vals.max() - b_vals.min()))
                    ai = np.clip(((a_vals - a_vals.min()) / a_span * 63.0).astype(int), 0, 63)
                    bi = np.clip(((b_vals - b_vals.min()) / b_span * 63.0).astype(int), 0, 63)
                    for r_idx, c_idx, p_val in zip(ai, bi, sc_probs):
                        val = float(p_val)
                        if val > grid[r_idx, c_idx]:
                            grid[r_idx, c_idx] = val
                    img = Image.fromarray(np.clip(grid * 255.0, 0, 255).astype(np.uint8), mode="L")
                    buf = io.BytesIO()
                    img.save(buf, format="PNG", optimize=True)
                    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

                pos_mask = (
                    sc_probs >= operating_threshold
                    if operating_threshold is not None
                    else np.zeros_like(sc_probs, dtype=bool)
                )
                finding_z = sorted({int(round(abs(v))) % 64 for v in sc_coords[pos_mask, 2]}) if np.any(pos_mask) else []
                thumbnail_eq = {
                    "status": "AVAILABLE",
                    "source_file": cache_npz.as_posix(),
                    "scan_id": first_scan,
                    "size": 64,
                    "format": "png",
                    "finding_slice_indices": finding_z,
                    "planes": {
                        "axial": _render_proj_64(1, 0),
                        "coronal": _render_proj_64(2, 0),
                        "sagittal": _render_proj_64(2, 1),
                    },
                }

                # Calibrated probability distribution derived from test_stream_cache.npz (not a lung HU histogram)
                x_vals = coords[:, 0]
                med_x = float(np.median(x_vals))
                right_probs = probs[x_vals < med_x]
                left_probs = probs[x_vals >= med_x]
                prob_edges = np.linspace(0.0, 1.0, 11)
                rcounts, _ = np.histogram(right_probs, bins=prob_edges)
                lcounts, _ = np.histogram(left_probs, bins=prob_edges)
                prob_dist_eq = {
                    "status": "AVAILABLE",
                    "kind": "calibrated_probability_distribution",
                    "note": "Precomputed calibrated probability distribution split at median X (not a CT lung HU histogram).",
                    "source_file": cache_npz.as_posix(),
                    "metric": "positive_class_probability",
                    "bin_edges": [round(float(e), 2) for e in prob_edges.tolist()],
                    "split_midline_world_x": round(med_x, 2),
                    "patient_right_count": int(right_probs.size),
                    "patient_left_count": int(left_probs.size),
                    "patient_right_counts": [int(c) for c in rcounts.tolist()],
                    "patient_left_counts": [int(c) for c in lcounts.tolist()],
                }
        except Exception:
            pass

    return {
        "status": "AVAILABLE",
        "source_files": loaded_files,
        "operating_threshold": operating_threshold,
        "results_validation_threshold": operating_threshold,
        "thumbnail_equivalent": thumbnail_eq,
        "probability_distribution_equivalent": prob_dist_eq,
        "benchmark_summary": {
            "experiment_id": exp_data.get("experiment_id"),
            "model_architecture": exp_data.get("model_architecture"),
            "split_hash": exp_data.get("split_hash"),
            "roc_auc": primary.get("roc_auc"),
            "average_precision": primary.get("average_precision"),
            "cpm_nodule_froc": primary.get("cpm_nodule_froc"),
            "test_scans_total": exp_data.get("test_scans_total"),
            "test_positives_total": exp_data.get("test_positives_total"),
            "fast_triage_median_ms": fast_triage.get("median_wall_time_ms"),
            "fast_triage_p95_ms": fast_triage.get("p95_wall_time_ms"),
            "full_mode_wall_time_ms": full_mode.get("wall_time_ms"),
            "segmentation_dice": seg_summary.get("dice"),
            "segmentation_iou": seg_summary.get("iou"),
            "scans_evaluated": scans_evaluated,
            "split_counts": split_counts,
        },
    }
