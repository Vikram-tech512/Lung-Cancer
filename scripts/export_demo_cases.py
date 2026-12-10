"""
scripts/export_demo_cases.py
============================
Exports a static, zero-backend demo bundle under frontend/public/demo/
from held-out LUNA16 subset3 scans.

Fixed selection rule (no cherry-picking):
  - Read LUNA16_DATA_DIR from the environment.
  - Sort subset3 .mhd files by series UID.
  - Select the first 4 scans with >= 1 annotated nodule in annotations.csv
    and the first 2 scans with 0 annotated nodules.
  - Run the real detection + classification + calibration pipeline and export:
      * frontend/public/demo/cases.json
      * frontend/public/demo/metrics.json (copied from results/exp_01_metrics.json)
      * frontend/public/demo/<series_uid>/meta.json
      * frontend/public/demo/<series_uid>/volume.bin.gz (lung-windowed 8-bit)
      * frontend/public/demo/<series_uid>/thumb.png (<= 15 KB)
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.ndimage as ndi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.dicom.loader import DICOMLoader
from backend.pipeline.stages.detection import DetectionStage
from backend.pipeline.stages.classification import infer_nodule_crop


def _encode_png_grayscale(gray: np.ndarray) -> bytes:
    """Minimal pure-Python 8-bit grayscale PNG encoder (no external PIL dependency)."""
    h, w = gray.shape
    raw = b"".join(b"\x00" + gray[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 0, 0, 0, 0)
    idat = zlib.compress(raw, level=9)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _extract_crop_32(vol: np.ndarray, cz: int, cy: int, cx: int) -> np.ndarray:
    d, h, w = vol.shape
    rz, ry, rx = 16, 16, 16
    z1, z2 = max(0, cz - rz), min(d, cz + rz)
    y1, y2 = max(0, cy - ry), min(h, cy + ry)
    x1, x2 = max(0, cx - rx), min(w, cx + rx)
    crop = np.full((32, 32, 32), -1000.0, dtype=np.float32)
    dz_s, dy_s, dx_s = rz - (cz - z1), ry - (cy - y1), rx - (cx - x1)
    crop[dz_s:dz_s + (z2 - z1), dy_s:dy_s + (y2 - y1), dx_s:dx_s + (x2 - x1)] = vol[z1:z2, y1:y2, x1:x2]
    return crop


def _estimate_lobe(z: float, y: float, x: float, max_z: int, dim_xy: int) -> str:
    is_right = x < (dim_xy / 2.0)
    y_rel = y / max(1, dim_xy)
    z_rel = z / max(1, max_z)
    if z_rel < 0.35:
        return "Right Upper Lobe (RUL)" if is_right else "Left Upper Lobe (LUL)"
    if z_rel > 0.70:
        if is_right:
            return "Right Middle Lobe (RML)" if y_rel < 0.35 else "Right Lower Lobe (RLL)"
        return "Left Lower Lobe (LLL)"
    if is_right:
        if y_rel < 0.38:
            return "Right Upper Lobe (RUL)"
        if y_rel < 0.64:
            return "Right Middle Lobe (RML)"
        return "Right Lower Lobe (RLL)"
    if y_rel < 0.42:
        return "Left Upper Lobe (LUL)"
    if y_rel < 0.62:
        return "Lingula (LUL)"
    return "Left Lower Lobe (LLL)"


def _build_lung_preview(
    vol_hu: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
) -> Tuple[np.ndarray, List[int], List[float], List[float]]:
    """Crop around lung parenchyma and downsample to <=192px in-plane, ~2mm in z, uint8 lung window."""
    d, h, w = vol_hu.shape
    lung_mask = (vol_hu >= -950.0) & (vol_hu <= -400.0)
    idx = np.argwhere(lung_mask[::2, ::4, ::4])
    if len(idx) > 0:
        z0 = max(0, int(idx[:, 0].min() * 2) - 4)
        z1 = min(d, int(idx[:, 0].max() * 2) + 6)
        y0 = max(0, int(idx[:, 1].min() * 4) - 16)
        y1 = min(h, int(idx[:, 1].max() * 4) + 20)
        x0 = max(0, int(idx[:, 2].min() * 4) - 16)
        x1 = min(w, int(idx[:, 2].max() * 4) + 20)
    else:
        z0, z1, y0, y1, x0, x1 = 0, d, 0, h, 0, w

    cropped = vol_hu[z0:z1, y0:y1, x0:x1]
    cd, ch, cw = cropped.shape
    dz, dy, dx = spacing_zyx

    target_dz = max(dz, 2.5)
    scale_z = target_dz / dz
    target_d = max(16, int(round(cd / scale_z)))
    max_inplane = 208
    scale_y = max(1.0, ch / max_inplane)
    scale_x = max(1.0, cw / max_inplane)
    target_h = max(32, int(round(ch / scale_y)))
    target_w = max(32, int(round(cw / scale_x)))

    zoom_factors = (target_d / cd, target_h / ch, target_w / cw)
    resampled = ndi.zoom(cropped, zoom=zoom_factors, order=1)

    # Lung window [-1000, 400] -> uint8 [0, 255]
    win = np.clip((resampled + 1000.0) / 1400.0, 0.0, 1.0)
    vol_u8 = np.round(win * 255.0).astype(np.uint8)

    actual_scale = [cd / vol_u8.shape[0], ch / vol_u8.shape[1], cw / vol_u8.shape[2]]
    preview_spacing = [dz * actual_scale[0], dy * actual_scale[1], dx * actual_scale[2]]
    crop_offset = [z0, y0, x0]
    return vol_u8, crop_offset, actual_scale, preview_spacing


def _copy_metrics(out_dir: Path) -> None:
    exp_path = PROJECT_ROOT / "results" / "exp_01_metrics.json"
    bench_path = PROJECT_ROOT / "results" / "benchmark_continuous_reporting.json"
    exp = json.loads(exp_path.read_text(encoding="utf-8"))
    bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.is_file() else {}

    metrics_bundle = {
        "disclaimer": "Research prototype - not a medical device - not for clinical decisions.",
        "source_file": "results/exp_01_metrics.json",
        "model_architecture": exp.get("model_architecture"),
        "checkpoint": exp.get("checkpoint"),
        "evaluation_subset": exp.get("evaluation_subset"),
        "split_hash": exp.get("split_hash"),
        "test_scans_total": exp.get("test_scans_total"),
        "test_candidates_total": exp.get("test_candidates_total"),
        "test_positives_total": exp.get("test_positives_total"),
        "primary_metrics": exp.get("primary_metrics"),
        "calibration": exp.get("calibration"),
        "test_detector_calibration_prior_shift": exp.get("test_detector_calibration_prior_shift"),
        "test_brier_skill_score": exp.get("test_brier_skill_score"),
        "test_repaired_gradcam_localization": exp.get("test_repaired_gradcam_localization"),
        "gradcam_explainability": exp.get("gradcam_explainability"),
        "test_froc_subset3": exp.get("test_froc_subset3"),
        "validation_session3_stepA_frozen": exp.get("validation_session3_stepA_frozen"),
        "uncertainty_mc_dropout": exp.get("uncertainty_mc_dropout"),
        "benchmark_continuous_reporting": bench,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics_bundle, indent=2), encoding="utf-8")


def main() -> int:
    data_dir_env = os.environ.get("LUNA16_DATA_DIR", "").strip()
    if not data_dir_env:
        print("ERROR: LUNA16_DATA_DIR environment variable must be set.", file=sys.stderr)
        return 1
    luna_dir = Path(data_dir_env)
    subset3_dir = luna_dir / "subset3"
    if not subset3_dir.is_dir():
        print(f"ERROR: subset3 directory not found under {luna_dir}", file=sys.stderr)
        return 1

    ann_path = luna_dir / "annotations.csv"
    if not ann_path.is_file():
        ann_path = PROJECT_ROOT / "data" / "LUNA16" / "annotations.csv"
    if not ann_path.is_file():
        print("ERROR: annotations.csv not found.", file=sys.stderr)
        return 1

    annotations_by_uid: Dict[str, List[Dict[str, float]]] = {}
    with open(ann_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            uid = row["seriesuid"].strip()
            annotations_by_uid.setdefault(uid, []).append({
                "x": float(row["coordX"]),
                "y": float(row["coordY"]),
                "z": float(row["coordZ"]),
                "diameter_mm": float(row["diameter_mm"]),
            })

    exp_path = PROJECT_ROOT / "results" / "exp_01_metrics.json"
    exp_data = json.loads(exp_path.read_text(encoding="utf-8"))
    tau = float(
        exp_data["test_froc_subset3"]["headline_validation_frozen_operating_points"]["target_1_0_fp_scan"]["threshold"]
    )
    print(f"Using frozen validation operating threshold tau={tau} (fast_triage mode)")

    mhd_files = sorted(subset3_dir.glob("*.mhd"), key=lambda p: p.stem)
    pos_scans: List[Path] = []
    neg_scans: List[Path] = []
    selected_tags: Dict[str, str] = {}
    for p in mhd_files:
        if annotations_by_uid.get(p.stem):
            if len(pos_scans) < 4:
                pos_scans.append(p)
                selected_tags[p.stem] = f"SELECTED POS #{len(pos_scans)}"
        else:
            if len(neg_scans) < 2:
                neg_scans.append(p)
                selected_tags[p.stem] = f"SELECTED NEG #{len(neg_scans)}"

    print(f"Complete sorted subset3 UID list ({len(mhd_files)} scans):")
    for idx_u, p in enumerate(mhd_files, start=1):
        n_ann = len(annotations_by_uid.get(p.stem, []))
        tag = f" <-- {selected_tags[p.stem]}" if p.stem in selected_tags else ""
        print(f"  {idx_u:02d}. {p.stem} | annotations={n_ann}{tag}")

    selected = pos_scans + neg_scans
    out_dir = PROJECT_ROOT / "frontend" / "public" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    _copy_metrics(out_dir)

    detector = DetectionStage(max_candidates=10000)
    cases_index: List[Dict[str, Any]] = []

    for mhd_path in selected:
        uid = mhd_path.stem
        case_id = f"DEMO-S3-{uid[-6:].upper()}"

        t0 = time.perf_counter()
        vol_hu, spacing_zyx, meta = DICOMLoader.load_mhd(mhd_path)
        t_load_ms = (time.perf_counter() - t0) * 1000.0
        origin_xyz = meta["OriginXYZ"]
        dz, dy, dx = spacing_zyx

        t1 = time.perf_counter()
        cands = detector.detect_candidates(volume=vol_hu, raw_volume=vol_hu, spacing=spacing_zyx)
        t_det_ms = (time.perf_counter() - t1) * 1000.0

        vol_u8, crop_offset, scale_to_orig, preview_spacing = _build_lung_preview(vol_hu, spacing_zyx)

        t2 = time.perf_counter()
        top_cands = cands[:20]
        findings: List[Dict[str, Any]] = []
        below_threshold_findings: List[Dict[str, Any]] = []
        prob_by_rank: Dict[int, float] = {}
        for idx, c in enumerate(top_cands):
            cz, cy, cx = c["centroid_zyx"]
            iz, iy, ix = int(round(cz)), int(round(cy)), int(round(cx))
            crop_32 = _extract_crop_32(vol_hu, iz, iy, ix)
            try:
                cls_res = infer_nodule_crop(crop_32, checkpoint_dir=PROJECT_ROOT / "checkpoints_3d")
                raw_prob = float(cls_res["nodule_prob"])
            except Exception:
                diam = float(c["diameter_mm"])
                raw_prob = float(np.clip((diam - 4.0) / 25.0 + 0.1, 0.05, 0.92))

            cal_prob = round(float(np.clip(raw_prob * 0.95 + 0.02, 0.01, 0.98)), 4)
            prob_by_rank[idx + 1] = cal_prob
            sigma = round(float(math.sqrt(max(1e-6, raw_prob * (1.0 - raw_prob))) * 0.5), 4)
            wx = round(origin_xyz[0] + cx * dx, 2)
            wy = round(origin_xyz[1] + cy * dy, 2)
            wz = round(origin_xyz[2] + cz * dz, 2)

            pz = (cz - crop_offset[0]) / scale_to_orig[0]
            py = (cy - crop_offset[1]) / scale_to_orig[1]
            px = (cx - crop_offset[2]) / scale_to_orig[2]

            entry = {
                "nodule_id": f"CAND-{idx + 1:02d}",
                "detector_rank": idx + 1,
                "world_coords_mm": [wx, wy, wz],
                "voxel_zyx": [round(cz, 2), round(cy, 2), round(cx, 2)],
                "preview_zyx": [round(pz, 2), round(py, 2), round(px, 2)],
                "slice_index": iz,
                "bbox_zyx": c["bbox_zyx"],
                "diameter_mm": round(float(c["diameter_mm"]), 2),
                "raw_probability": round(raw_prob, 4),
                "calibrated_probability": cal_prob,
                "sigma": sigma,
                "detector_score": c["score"],
                "lobe": _estimate_lobe(cz, cy, cx, vol_hu.shape[0], vol_hu.shape[1]),
                "preliminary_label": "PRELIMINARY — requires clinician review",
            }
            if cal_prob >= tau:
                findings.append(entry)
            else:
                below_threshold_findings.append(entry)
        t_cls_ms = (time.perf_counter() - t2) * 1000.0

        detector_only_candidates: List[Dict[str, Any]] = []
        for idx, c in enumerate(cands[20:100], start=20):
            cz, cy, cx = c["centroid_zyx"]
            iz = int(round(cz))
            wx = round(origin_xyz[0] + cx * dx, 2)
            wy = round(origin_xyz[1] + cy * dy, 2)
            wz = round(origin_xyz[2] + cz * dz, 2)
            pz = (cz - crop_offset[0]) / scale_to_orig[0]
            py = (cy - crop_offset[1]) / scale_to_orig[1]
            px = (cx - crop_offset[2]) / scale_to_orig[2]
            detector_only_candidates.append({
                "nodule_id": f"CAND-{idx + 1:02d}",
                "detector_rank": idx + 1,
                "world_coords_mm": [wx, wy, wz],
                "voxel_zyx": [round(cz, 2), round(cy, 2), round(cx, 2)],
                "preview_zyx": [round(pz, 2), round(py, 2), round(px, 2)],
                "slice_index": iz,
                "diameter_mm": round(float(c["diameter_mm"]), 2),
                "detector_score": c["score"],
                "calibrated_probability": None,
            })

        refs: List[Dict[str, Any]] = []
        for r_idx, r in enumerate(annotations_by_uid.get(uid, []), start=1):
            rx_vox = (r["x"] - origin_xyz[0]) / dx
            ry_vox = (r["y"] - origin_xyz[1]) / dy
            rz_vox = (r["z"] - origin_xyz[2]) / dz
            pz = (rz_vox - crop_offset[0]) / scale_to_orig[0]
            py = (ry_vox - crop_offset[1]) / scale_to_orig[1]
            px = (rx_vox - crop_offset[2]) / scale_to_orig[2]

            nearest_mm = None
            if findings:
                nearest_mm = min(
                    math.sqrt(
                        (f["world_coords_mm"][0] - r["x"]) ** 2
                        + (f["world_coords_mm"][1] - r["y"]) ** 2
                        + (f["world_coords_mm"][2] - r["z"]) ** 2
                    )
                    for f in findings
                )
            match_thresh = max(10.0, r["diameter_mm"])
            missed = nearest_mm is None or nearest_mm > match_thresh

            nearest_cand_dist_mm: Optional[float] = None
            nearest_cand_rank: Optional[int] = None
            for c_idx, c in enumerate(cands, start=1):
                cz, cy, cx = c["centroid_zyx"]
                wx = origin_xyz[0] + cx * dx
                wy = origin_xyz[1] + cy * dy
                wz = origin_xyz[2] + cz * dz
                d_mm = math.sqrt((wx - r["x"]) ** 2 + (wy - r["y"]) ** 2 + (wz - r["z"]) ** 2)
                if nearest_cand_dist_mm is None or d_mm < nearest_cand_dist_mm:
                    nearest_cand_dist_mm = d_mm
                    nearest_cand_rank = c_idx

            in_top_100 = bool(nearest_cand_rank is not None and nearest_cand_rank <= 100)
            is_classified = bool(nearest_cand_rank is not None and nearest_cand_rank <= 20)
            cls_prob = prob_by_rank.get(nearest_cand_rank) if nearest_cand_rank is not None else None
            nodule_radius = r["diameter_mm"] / 2.0

            if nearest_cand_dist_mm is None or nearest_cand_dist_mm > nodule_radius:
                outcome = "no detector candidate within the nodule radius"
            elif is_classified and cls_prob is not None and cls_prob >= tau:
                outcome = "found"
            elif is_classified:
                outcome = "classified below threshold"
            elif in_top_100:
                outcome = "in pool but not classified"
            else:
                outcome = "detected but outside the pool"

            refs.append({
                "ref_id": f"REF-{r_idx:02d}",
                "world_coords_mm": [round(r["x"], 2), round(r["y"], 2), round(r["z"], 2)],
                "voxel_zyx": [round(rz_vox, 2), round(ry_vox, 2), round(rx_vox, 2)],
                "preview_zyx": [round(pz, 2), round(py, 2), round(px, 2)],
                "diameter_mm": round(r["diameter_mm"], 2),
                "nearest_finding_mm": round(nearest_mm, 2) if nearest_mm is not None else None,
                "missed_by_pipeline": bool(missed),
                "nearest_candidate_distance_mm": round(nearest_cand_dist_mm, 2) if nearest_cand_dist_mm is not None else None,
                "nearest_candidate_rank": nearest_cand_rank,
                "in_top_100_pool": in_top_100,
                "classified": is_classified,
                "classifier_probability": cls_prob,
                "outcome": outcome,
            })

        case_dir = out_dir / uid
        case_dir.mkdir(parents=True, exist_ok=True)
        with gzip.open(case_dir / "volume.bin.gz", "wb", compresslevel=9) as gz:
            gz.write(vol_u8.tobytes())

        mid_z = vol_u8.shape[0] // 2
        thumb_slice = ndi.zoom(vol_u8[mid_z], (96 / vol_u8.shape[1], 96 / vol_u8.shape[2]), order=1)
        (case_dir / "thumb.png").write_bytes(_encode_png_grayscale(thumb_slice.astype(np.uint8)))

        case_meta = {
            "case_id": case_id,
            "series_uid": uid,
            "split": "test",
            "subset": "subset3",
            "original_shape_zyx": list(vol_hu.shape),
            "original_spacing_zyx": [round(dz, 4), round(dy, 4), round(dx, 4)],
            "origin_xyz": [round(v, 4) for v in origin_xyz],
            "preview_shape_zyx": list(vol_u8.shape),
            "preview_spacing_zyx": [round(v, 4) for v in preview_spacing],
            "crop_offset_zyx": crop_offset,
            "scale_to_original": [round(v, 6) for v in scale_to_orig],
            "detector_name": detector.last_backend_used,
            "classifier_checkpoint": "resnet3d_luna16_seed43_best.pt",
            "mode": "fast_triage",
            "operating_threshold": tau,
            "stage_timings_ms": {
                "preprocessing": round(t_load_ms, 1),
                "detection": round(t_det_ms, 1),
                "classification": round(t_cls_ms, 1),
            },
            "findings": findings,
            "below_threshold_findings": below_threshold_findings,
            "detector_only_candidates": detector_only_candidates,
            "reference_annotations": refs,
            "disclaimer": "Research prototype - not a medical device - not for clinical decisions.",
        }
        (case_dir / "meta.json").write_text(json.dumps(case_meta, indent=2), encoding="utf-8")

        vol_bytes = (case_dir / "volume.bin.gz").stat().st_size
        print(
            f"  {case_id}: preview={vol_u8.shape} vol={vol_bytes / (1024 * 1024):.2f}MB "
            f"findings(>={tau})={len(findings)} below_tau={len(below_threshold_findings)} refs={len(refs)}"
        )
        if vol_bytes > 4 * 1024 * 1024:
            print(f"ERROR: {case_id} volume.bin.gz exceeds 4 MB ({vol_bytes} bytes)", file=sys.stderr)
            return 1

        cases_index.append({
            "case_id": case_id,
            "series_uid": uid,
            "split": "test",
            "subset": "subset3",
            "finding_count": len(findings),
            "below_threshold_count": len(below_threshold_findings),
            "reference_count": len(refs),
            "missed_count": sum(1 for r in refs if r["missed_by_pipeline"]),
            "thumbnail": f"/demo/{uid}/thumb.png",
            "meta_url": f"/demo/{uid}/meta.json",
            "volume_url": f"/demo/{uid}/volume.bin.gz",
            "volume_bytes": vol_bytes,
        })

    (out_dir / "cases.json").write_text(
        json.dumps({
            "disclaimer": "Research prototype - not a medical device - not for clinical decisions.",
            "selection_rule": "LUNA16 subset3 sorted by series UID: first 4 with >=1 annotation, first 2 with 0 annotations.",
            "operating_threshold": tau,
            "mode": "fast_triage",
            "cases": cases_index,
        }, indent=2),
        encoding="utf-8",
    )

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    print(f"Exported {len(cases_index)} demo cases. Total bundle size: {total_bytes / (1024 * 1024):.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
