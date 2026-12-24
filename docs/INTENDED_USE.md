# Intended Use, Model Card, and Datasheet

## Research prototype notice

This repository contains a research prototype for lung CT review workflows. It has not been clinically validated and is not cleared or approved for diagnosis, triage, or treatment decisions. No result from this software replaces an independent clinician interpretation. A clinician must review and edit any draft before use; the system does not diagnose, prescribe, or sign reports.

## Intended users and research decisions

| User | Research workflow decision supported | Current limit |
|---|---|---|
| Radiologist | Review a candidate, inspect its location and available measurements, and accept, edit, or reject it while preparing an editable draft. | The viewer includes synthetic demo content. Clinical workflow integration and decision performance are not validated. |
| Pulmonologist | Review a radiologist-assessed candidate and its available measurements when discussing a case. | No treatment, biopsy, or follow-up recommendation has been validated by this software. |
| Tumour-board member | Inspect a case presentation and available candidate information. | Longitudinal growth and treatment response are not established capabilities. |
| Non-specialist physician where a radiologist is unavailable | Use the prototype only in supervised research to identify information that needs specialist review. | It must not be used to rule out disease or to communicate a diagnosis. |

## Workflow placement

The intended research workflow is a second-reader review after the clinician has formed an initial impression. The clinician reviews the CT, records an impression, then may inspect candidate information and record an accept, edit, or reject action. The current worklist and viewer contain synthetic demonstration content; they are not connected to a production PACS or RIS worklist. The prototype must not auto-clear a study, assign a diagnosis, finalize or sign a report, or replace a clinician's review.

DICOM intake, a staged processing pipeline, viewer panels, report-draft code, and interop modules are present in the repository. Their end-to-end behavior with clinical systems has not been verified here. Model probabilities, calibrated confidence bands, out-of-distribution cutoffs, clinical recommendations, and longitudinal growth are unavailable unless a corresponding validated result file is produced.

## Out-of-scope use and review conditions

Do not use this prototype for paediatric imaging, non-chest CT, diagnosis, screening, autonomous triage, treatment planning, or report sign-off. Do not assume that contrast phase, slice thickness, reconstruction kernel, scanner vendor, or acquisition settings are supported: the local training distribution has not been verified. If acquisition characteristics are missing or outside a subsequently verified research cohort, the output must be treated as unavailable and reviewed by a qualified clinician.

## Model card

| Field | Current evidence |
|---|---|
| System | FastAPI backend and React/TypeScript frontend; see `backend/` and `frontend/`. |
| Model code | 3D classification, detection, segmentation, radiomics, uncertainty, calibration, and attribution modules are present. Presence of code does not establish a trained or evaluated model. |
| Intended task | Research on CT nodule-candidate review. LUNA16 candidate labels do not establish cancer diagnosis or malignancy. |
| Weights | Local checkpoints exist in the workspace, including a synthetic dry run; no checkpoint is treated here as a clinically evaluated model. Weights are not included in the source repository. |
| Evaluation cohort and size | Not available from a verified real-data run in this workspace. |
| Split | Code supports `--split-mode subset`: subsets 0 and 1 for training, subset 2 for validation, subset 3 for test. Actual cohort membership and split hash must come from a run result. |
| Performance and calibration | Not available. No clinical performance claim is supported. |
| Known limits | Dataset-level labels are nodule-candidate labels, not pathology-confirmed malignancy outcomes. External generalization, subgroup performance, calibration, abstention thresholds, and reader benefit are not established. |
| Human oversight | Required for every case and every draft. No autonomous decision or sign-off. |

## Datasheet

- **Source described by the loader:** LUNA16 candidate CSV files and CT volumes in MetaImage format; see `backend/datasets/luna16.py`.
- **Local dataset files:** Not available in the repository's `data/` directory. A real cohort size cannot be reported from the current checkout.
- **Labels:** Candidate positive versus candidate negative. These labels are not malignancy or pathology labels.
- **Partition code:** Fixed subset partitioning is implemented in `backend/datasets/luna16.py`; the exact SHA-256 split hash and sample counts are run-specific and must be read from a result file.
- **Sampling:** Negative subsampling is applied to training data by the loader; validation and test candidate distributions are retained from the loaded source cohort.
- **Biases and missingness:** Scanner, demographic, acquisition, and subgroup coverage have not been assessed from a local real-data cohort. Treat them as unknown.
- **Synthetic artifacts:** Dry-run checkpoints and generated demo cases are synthetic and must remain visibly labelled `SYNTHETIC` wherever displayed.

