"""
scripts/smoke_test_detection.py
================================
Phase 1 smoke test: loads one MHD series from data/LUNA16/subset0,
runs DetectionStage.detect_candidates(), and prints detected nodule
coordinates, diameters, and confidence scores.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.pipeline.stages.detection import DetectionStage


def main() -> int:
    subset_dir = PROJECT_ROOT / "data" / "LUNA16" / "subset0"
    mhd_files = sorted(subset_dir.glob("*.mhd"))
    if not mhd_files:
        print(f"ERROR: No .mhd files found in {subset_dir}")
        return 1

    target_mhd = mhd_files[0]
    print(f"Loading sample LUNA16 series: {target_mhd.name}")

    img = sitk.ReadImage(str(target_mhd))
    volume_hu = sitk.GetArrayFromImage(img).astype(np.float32)
    spacing_xyz = img.GetSpacing()  # (dx, dy, dz)
    origin_xyz = img.GetOrigin()    # (ox, oy, oz)
    spacing_zyx = (float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0]))

    print(f"Volume shape (Z, Y, X): {volume_hu.shape}, spacing (dz, dy, dx) mm: {spacing_zyx}")

    detector = DetectionStage(max_candidates=100)
    candidates = detector.detect_candidates(
        volume=volume_hu,
        raw_volume=volume_hu,
        spacing=spacing_zyx,
    )

    print(f"Detected {len(candidates)} candidate(s) (PRELIMINARY — requires clinician review):")
    for idx, cand in enumerate(candidates[:10], start=1):
        cz, cy, cx = cand["centroid_zyx"]
        wx = origin_xyz[0] + cx * spacing_xyz[0]
        wy = origin_xyz[1] + cy * spacing_xyz[1]
        wz = origin_xyz[2] + cz * spacing_xyz[2]
        print(
            f"  #{idx:02d} voxel(z,y,x)=({cz:.1f}, {cy:.1f}, {cx:.1f}) "
            f"world_mm=({wx:.1f}, {wy:.1f}, {wz:.1f}) "
            f"diam={cand['diameter_mm']:.2f}mm score={cand['score']:.4f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
