# Stage 8C dataset audit

**Audit scope:** locally accessible data in `C:\LUNA16_DATA` and the project workspace.  
**Branch observed:** `feature/clinical-dashboard`.  
**Training:** not started. No checkpoints or source files were changed for this audit.

## Task A — LUNA16 lung-field segmentation

| Check | Result |
|---|---|
| LUNA16 CT headers | 356 across `subset0` through `subset3` (89 each) |
| Matching raw files | 356; all headers have a corresponding raw file |
| Raw payload length | All 356 match `DimSize` × 16-bit voxel storage |
| CT dimensions | 184 distinct dimensions; every scan is 512 × 512 × Z |
| Spacing range | X/Y: 0.48828125–0.97656202 mm; Z: 0.5–2.50000024 mm |
| Header transform variants | 5; counts 329, 9, 8, 8, 2 |
| Genuine lung-field masks | 0 found; no `seg-lungs-*` folder and no mask-named files |
| Accepted image/mask pairs | 0; no mask available for coordinate comparison |
| Patient-level split | Not generated; no verified patient identity manifest |

The local folder is a partial LUNA16 collection: it has four subset folders rather than the full set of ten; the official challenge describes 888 CT scans in total. The headers and raw payload sizes passed the read-only consistency check. This does not verify image decoding, anatomical validity, or physical-coordinate alignment to masks. `annotations.csv` has 1,186 rows and `candidates_V2.csv` has 754,975 rows; these are nodule annotation/candidate tables and are **not** lung-field masks or voxel-level segmentation ground truth.

## Task B — LIDC-IDRI nodule segmentation

No LIDC-IDRI directory was found under the project data folder. `LIDC_IDRI_DIR` is unset, `~/.pylidcrc` is absent, and `pylidc` is not installed. CT scans, XML contours, radiologist agreement, annotation coordinates, and consensus masks could not be inspected. No nodule split was generated.

## Validation limitations and stop conditions

The current project virtual environment does not contain `numpy`, `SimpleITK`, or `pylidc`. A second checkout has these packages, but importing its audit module triggers backend logger setup that attempts to write `logs/platform.log` in that read-only checkout and fails with `PermissionError`. I did not alter the second checkout or redirect its application logging. Physical-space verification of dimensions, spacing, origin, direction, labels, and annotation alignment therefore remains pending. No masks were resized, transposed, resampled, synthesized, or inferred from HU thresholds.

No manifests were created because neither task has a verified annotation cohort with reliable patient identities. The current LUNA16 subset UIDs alone do not establish a patient-level cohort or justify train/validation/test counts.

## Reproduction commands

Run in PowerShell from the repository root after the project dependencies are installed in the active environment:

```powershell
$env:LUNA16_DATA_DIR = 'C:\LUNA16_DATA'
$env:LIDC_IDRI_DIR = 'D:\datasets\LIDC-IDRI' # change to the actual TCIA download folder
$env:LUNG_MASKS_DIR = 'D:\datasets\seg-lungs-LUNA16' # change to the actual mask folder
python -m backend.datasets.segmentation_prep
python -m pytest backend/tests/test_segmentation_prep.py -q
```

The LIDC and lung-mask paths above are examples for configuration only; those folders were not found or accessed during this audit. Do not generate split manifests until genuine annotations are present and pass coordinate checks.

## Acquisition references

- LUNA16 distribution and license information: <https://luna16.grand-challenge.org/Download/>. The challenge describes 888 scans and CC BY 4.0 for LUNA16 data: <https://luna16.grand-challenge.org/Data/>.
- TCIA LIDC-IDRI collection: <https://www.cancerimagingarchive.net/collection/lidc-idri/>. TCIA lists DICOM images, collection download through TCIA Data Retriever, and associated XML annotation metadata. Download the current manifest and verify the downloaded series and XML files rather than relying on a guessed archive layout.
- The requested `seg-lungs-LUNA16` mask set was not present locally. Any acquired mask distribution must be checked for provenance, licensing, patient/series identifiers, and physical-coordinate alignment before being treated as ground truth.
