
# RESEARCH USE ONLY (RUO) — NOT A MEDICAL DEVICE

> [!CAUTION]
> **RESEARCH USE ONLY (RUO) — NOT A MEDICAL DEVICE**
> This repository and research platform are strictly intended for academic research, algorithm benchmarking, and clinical decision-support methodology exploration. This platform is **NOT a certified medical device** (FDA 510(k), CE-MDR), has not undergone clinical diagnostic validation, and must **NEVER** be used as a primary diagnostic tool, autonomous triage system, or substitute for licensed radiological evaluation. Pipeline verified end-to-end; model validation in progress.

# Lung Cancer AI Research Platform — v2.0


A modular research platform for 3D volumetric thoracic CT candidate analysis.
Built with 3D Deep Learning (UNet3D, nnUNet, ResNet3D, DenseNet3D, Swin Transformer 3D), multi-scale LoG/DoG heuristic candidate detection,
IBSI-compliant Radiomics, Multimodal Ensemble models, Explainable AI (3D Grad-CAM, Integrated Gradients,
Attention Rollout), Monte Carlo Dropout uncertainty estimation, and an observability stack
(Prometheus + Grafana).

---

## Repository Structure

```text
Lung-Cancer/
├── backend/                            # FastAPI clinical backend service
│   ├── main.py                         # Application entry point
│   ├── api/                            # REST API routing layer
│   │   ├── service.py                  # Clinical endpoints, DICOM upload, /metrics, /health/*
│   │   └── v2/                         # API version 2 package namespace
│   ├── monitoring/                     # Centralized observability & telemetry
│   │   ├── logger.py                   # Structured JSON logger (structlog)
│   │   ├── metrics.py                  # Prometheus counters, histograms, and gauges
│   │   ├── health.py                   # Async health checker (disk, DB, GPU, MLflow)
│   │   ├── middleware.py               # ObservabilityMiddleware (request telemetry)
│   │   └── grafana.py                  # Grafana dashboard JSON generator
│   ├── pipeline/                       # Master ML pipeline layer (11-stage DAG)
│   │   ├── orchestrator.py             # PipelineOrchestrator DAG coordinating Stages 0–10
│   │   ├── stages/                     # Individual stage execution runners
│   │   │   ├── detection.py            # Stage 3: Multi-scale LoG/DoG candidate generation
│   │   │   ├── classification.py       # Stage 4: ResNet3D / DenseNet3D / Swin3D backbone
│   │   │   ├── ensemble.py             # Stage 6: Multimodal fusion (DL + Radiomics + Clinical)
│   │   │   ├── xai.py                  # Stage 7: Grad-CAM, Integrated Gradients, Attention
│   │   │   └── report.py               # Stage 10: Lung-RADS v2022 clinical JSON generation
│   │   ├── data/                       # Data engineering & partitioning
│   │   │   ├── augmentation.py         # 3D CT volumetric spatial & intensity transforms
│   │   │   ├── splitter.py             # Patient-stratified train/val/test & k-fold splitter
│   │   │   └── loader_factory.py       # DataLoaderFactory (weighted sampling, collate)
│   │   ├── train/                      # Training subsystem
│   │   │   ├── trainer.py              # Unified trainer (AMP mixed precision, grad-accum)
│   │   │   ├── scheduler.py            # Cosine annealing & OneCycleLR schedulers
│   │   │   ├── early_stopping.py       # Validation metric patience monitoring
│   │   │   └── checkpoint_manager.py   # Versioned weights with SHA-256 verification
│   │   ├── evaluate/                   # Statistical evaluation subsystem
│   │   │   ├── evaluator.py            # Classification & segmentation metrics (AUC, F1, MCC)
│   │   │   ├── calibration_eval.py     # ECE, MCE, Brier score, reliability diagrams
│   │   │   ├── curves.py               # ROC and PR curve generation with bootstrap CIs
│   │   │   └── statistical_tests.py    # McNemar's test & Fast DeLong AUC comparison
│   │   └── radiomics/                  # Quantitative feature pipeline
│   │       ├── pipeline.py             # IBSI-compliant feature extraction with SQLite cache
│   │       └── feature_selector.py     # Variance, LASSO, RFE, and Mutual Information selection
│   ├── models/                         # 3D deep learning architectures
│   │   ├── classification/             # ResNet3D, DenseNet3D, Swin3D, and HybridViT placeholder
│   │   ├── segmentation/               # 3D U-Net and nnU-Net wrapper
│   │   ├── detection/                  # Package namespace; Stage 3 uses a heuristic detector
│   │   ├── radiomics/                  # PyRadiomics feature extractor
│   │   └── ensemble/                   # Multimodal Ensemble Engine
│   ├── dicom/                          # DICOM processing & clinical interop
│   │   ├── loader.py                   # Pydicom volumetric series reader
│   │   ├── validator.py                # SOP Class, slice spacing, and metadata QA
│   │   ├── deidentifier.py             # DICOM header de-identification
│   │   ├── compatibility.py            # Multi-vendor scanner adaptation (GE, Siemens, Philips)
│   │   └── pacs_service.py             # DICOMweb / PACS C-STORE and C-FIND service
│   ├── preprocessing/                  # Volumetric CT normalization (ct_pipeline.py)
│   ├── explainability/                 # 3D Explainable AI (gradcam3d.py, integrated_gradients.py, attention_viz3d.py)
│   ├── uncertainty/                    # Bayesian approximation (mc_dropout.py)
│   ├── calibration/                    # Post-hoc probability calibration (temperature_scaling.py)
│   ├── robustness/                     # Clinical stress-testing (ct_perturbations.py)
│   ├── datasets/                       # LUNA16/LIDC-IDRI, synthetic volumes, split, and download helpers
│   ├── experiments/                    # Experiment tracking & model registry (models_registry.json, model_registry.py)
│   ├── database/                       # Relational database persistence (database.py, models.py)
│   ├── core/                           # Platform core configuration (config.py, constants.py, clinical_gate.py)
│   ├── training/                       # Dedicated model training scripts (train_luna16_3d.py, train_classifier.py)
│   ├── tests/                          # Automated pytest test suites
│   ├── requirements.txt                # Python backend dependencies
│   └── Dockerfile                      # Backend container definition
│
├── frontend/                           # React + TypeScript clinical workstation UI
│   ├── src/                            # Application source (App.tsx, main.tsx, index.css, panels/, components/, services/)
│   ├── public/                         # Static assets and reference sample cases
│   ├── Dockerfile                      # Multi-stage production container build
│   ├── nginx.conf                      # Production Nginx reverse-proxy configuration
│   ├── package.json                    # Frontend dependencies and Vite build scripts
│   └── vite.config.ts                  # Vite build and dev server configuration
│
├── deploy/                             # Cloudflare deployment and observability configuration
│   ├── cloudflare-tunnel/              # Docker Compose tunnel for the backend
│   ├── prometheus/                     # Prometheus metrics scrape configuration
│   ├── grafana/provisioning/           # Automated dashboard and datasource provisioning
│   └── start-free-online.ps1           # Local launcher with a Cloudflare quick tunnel
│
├── experiments/                        # Scientific benchmark experiments
│   └── run_ieee_experiments.py         # IEEE benchmark evaluation runner
│
├── paper/                              # IEEE manuscript & documentation
│   ├── ieee_lung_cancer_paper.tex      # IEEE conference / journal manuscript
│   ├── robust_explainable_hybrid_vit.tex
│   ├── template.tex
│   ├── references.bib                  # BibTeX bibliography
│   └── figures/                        # Generated figures and evaluation charts
│
├── scripts/                            # Automation scripts
│   └── run_all.py                      # Master platform test and verification suite
│
├── data/                               # Local datasets (gitignored; preserves .gitkeep)
├── checkpoints/                        # Model weights (gitignored; preserves .gitkeep)
├── results/                            # Experimental findings & reports (gitignored; preserves .gitkeep)
├── logs/                               # Runtime logs (gitignored; preserves .gitkeep)
├── docker-compose.yml                  # Full-stack orchestrator: backend + frontend + Prometheus + Grafana
├── pyproject.toml                      # Unified Python build tooling, ruff, mypy, pytest config
├── Makefile                            # Developer commands (dev, test, lint, docker-up, run-all)
├── .gitignore                          # Repository gitignore definitions
└── README.md                           # Master project documentation
```

## Model status

| Component | Trained? | Evaluated? | Evidence (results file) |
|---|---|---|---|
| ResNet3D-18 Half | Yes | Yes | `results/table1_test_metrics.csv`, `results/exp_01_metrics.json` |
| ResNet3D-50 | not trained | not evaluated | — |
| DenseNet3D-121 | not trained | not evaluated | — |
| Swin Transformer 3D | not trained | not evaluated | — |
| HybridViT placeholder | not trained | not evaluated | — |
| 3D U-Net | not trained | not evaluated | — |
| nnU-Net wrapper | not trained | not evaluated | — |
| Multimodal ensemble | not trained | not evaluated | — |
| Stage 3 heuristic candidate detector | No (heuristic) | Yes (pipeline-level) | `results/exp_01_metrics.json` |

Evaluation status here means a corresponding result artifact is present; it does not imply clinical validation.

---

## Quick Start

### Docker Compose (Full Observability Stack)

Copy `.env.example` to `.env` and set `GF_SECURITY_ADMIN_PASSWORD`:
```bash
cp .env.example .env
docker compose up --build -d
```

| Service    | URL                                          |
|------------|----------------------------------------------|
| Frontend   | http://localhost:3000                        |
| Backend API (Swagger) | http://localhost:8000/docs      |
| Prometheus | http://localhost:9090                        |
| Grafana    | http://localhost:3001 (auth via GF_SECURITY_ADMIN_PASSWORD) |

---

### Local Development

```bash
# Backend
pip install -r backend/requirements.txt
python -m backend.main --reload

# Frontend
cd frontend && npm install && npm run dev
```

Or use the Makefile:
```bash
make install          # install all Python deps
make dev-backend      # hot-reload FastAPI on :8000
make dev-frontend     # Vite dev server on :5173
make docker-up        # full observability stack
make run-all          # master platform validation suite
```

---

### Run Locally and Expose Over HTTPS with Cloudflared

You can run the platform locally and expose it over HTTPS using `cloudflared`:

1. **Start local services**:
   ```bash
   # Start backend API (port 8000)
   python -m backend.main --reload

   # In a separate terminal, start frontend client (port 5173 or 3000)
   cd frontend && npm run dev
   ```

2. **Launch Cloudflare Tunnel**:
   ```bash
   # Expose local API server over a quick tunnel
   cloudflared tunnel --url http://localhost:8000
   ```
   `cloudflared` outputs an ephemeral HTTPS URL (e.g. `https://<random-subdomain>.trycloudflare.com`).

3. **Configure CORS & Remote Checkpoints in `.env`**:
   Add the assigned tunnel origin to `CORS_ORIGINS` in your `.env` file:
   ```bash
   CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173,https://<random-subdomain>.trycloudflare.com
   ```
   *(Optional)* If model weights are missing from `checkpoints_3d`, specify `WEIGHTS_URL_ORIGINAL` and `WEIGHTS_URL_FINETUNED` in `.env` so the backend auto-downloads and verifies them on startup.

> [!WARNING]
> **Public Upload Security Notice**: When tunneling with `cloudflared`, all endpoints and DICOM study uploads are publicly accessible on the internet unless protected by Cloudflare Access / Zero Trust authentication. Do not upload confidential Patient Health Information (PHI) over unauthenticated tunnels.

---

## Testing

```bash
# All tests
make test

# With coverage
make test-cov

# Smoke tests (architecture tensor shape verification)
make smoke-test

# Pipeline tests only
python -m pytest backend/tests/test_pipeline.py -v
```

### Smoke tests

The architecture smoke test suite verifies tensor dimension contracts, layer forward passes, and gradient backward propagation across all 3D volumetric models:

```text
backend/tests/test_models.py::test_unet3d_forward PASSED
backend/tests/test_models.py::test_resnet3d_forward PASSED
backend/tests/test_models.py::test_densenet3d_forward PASSED
backend/tests/test_models.py::test_swin3d_forward PASSED
backend/tests/test_models.py::test_ensemble_forward PASSED
```

---


### Stage 3 Candidate Detection Status (Preliminary Heuristic Benchmark)

Stage 3 uses an optimized, rule-based heuristic detector; no trained deep-learning detector checkpoint is present. The detector is:
- **Segmentation Constraint**: Restricts candidate search strictly within the segmented lung parenchyma mask.
- **Multi-Scale Blob Detection**: 3D Difference of Gaussians (DoG) evaluated across scales $\sigma \in [1.2, 2.5, 4.2]\text{ mm}$ on downsampled volumes ($2\times$ subsampling for sub-2s execution latency).
- **Vessel-Likeness & Morphological Filtering**: Rejects elongated tubular pulmonary blood vessels and pleural sheets using 3D spatial covariance eigenvalues (elongation ratio $\sqrt{\lambda_1 / \lambda_2} > 4.5$ or flatness $> 6.0$).
- **Size Bounds**: Filters equivalent spherical diameter between $2.5\text{ mm} \le D \le 35.0\text{ mm}$.
- **Preliminary Held-out Test Split Benchmark ($N=5$ Scans, $N=17$ Nodules)**:
  - **800 cands/scan**: 64.7% Recall (11/17 nodules; 95% Wilson CI: [41.3%, 82.7%]) | Median Error: 1.65 mm | P90: 5.57 mm.
  - **500 cands/scan**: 52.9% Recall (9/17 nodules; 95% Wilson CI: [31.0%, 73.8%]) | Median Error: 1.48 mm | P90: 6.27 mm.
  - **300 cands/scan**: 41.2% Recall (7/17 nodules; 95% Wilson CI: [21.6%, 64.0%]) | Median Error: 1.48 mm | P90: 3.88 mm.
  - **200 cands/scan**: 29.4% Recall (5/17 nodules; 95% Wilson CI: [13.3%, 53.1%]) | Median Error: 1.47 mm | P90: 3.44 mm.
  - *(Notice: Only 10 LUNA16 scans present on disk across subsets, fewer than the 89 scans of full subset 3 test set; partitioned into 5 validation scans for parameter tuning and 5 held-out test scans for preliminary evaluation. Tuning-split numbers are not reported as performance).*
- **Preliminary End-to-End FROC (Detector + ResNet3D-18 Fine-Tuned Classifier on Held-Out Test Scans, $N=5$ scans, $N=17$ nodules)**:
  - **1.0 FP/scan Target**: Achieved at actual 0.40 FP/scan — 23.5% Sensitivity (4/17 nodules; 95% Wilson CI: [9.6%, 47.3%]; probability threshold: 0.9982).
  - **2.0 FP/scan Target**: Achieved at actual 1.60 FP/scan — 29.4% Sensitivity (5/17 nodules; 95% Wilson CI: [13.3%, 53.1%]; probability threshold: 0.9849).
  - **4.0 FP/scan Target**: Closest actual is 1.60 FP/scan — 29.4% Sensitivity (5/17 nodules; 95% Wilson CI: [13.3%, 53.1%]; probability threshold: 0.9849).
  - **8.0 FP/scan Target**: **Unreachable** (maximum achievable false positive rate is 1.60 FP/scan with current candidate pool; closest operating point is actual 1.60 FP/scan).
- **Latency & Compute Benchmarks (3 Sequential Runs on Real Full-Size CT Series, 197 Slices via `benchmark_continuous_reporting.json` — preliminary: measured on battery/Balanced power plan; re-measure plugged in)**:
  - Fast Triage Pipeline Total (ranges across 3 runs; >25% variance observed on battery): Cold `1.08–12.37 s` (median `8.32 s`, `8320.8 ms`), Warm Median `1.18–10.26 s` (median `1.28 s`, `1277.2 ms`), Warm P95 `1.75–12.67 s` (median `1.77 s`, `1769.4 ms`) -- within the < 15.0s budget (100% SLA compliance).
  - Full Pipeline Mode Total: `16.93–109.18 s` (median `17.22 s`; median-triage run `16.93 s`, `16933.2 ms`).
  - Peak Memory RSS: `805.9–827.7 MB` median (`825.9–848.3 MB` P95; Budget: < 10,000 MB).
  - Estimated Compute Cost: `$0.000016–$0.000137` per fast triage scan (`$0.000017` on median run; `$0.048/CPU-hr` basis).
  - Candidate Volume Distinction: Fast triage classifies the top-20 prioritized candidates (`top_k = 20`) to maintain real-time clinical responsiveness (< 15.0s budget), whereas standalone Stage 3 evaluation benchmarks recall across budgets of up to 400 candidates/scan to characterize the detector ceiling.

## Observability Endpoints

| Endpoint          | Description                               |
|-------------------|-------------------------------------------|
| `GET /metrics`    | Prometheus text exposition (scrape target)|
| `GET /health/live`| Liveness probe (process alive)            |
| `GET /health/ready`| Readiness probe (all subsystems)         |

Prometheus Metrics exposed:
- `lung_cancer_inference_latency_ms` — histogram per model
- `lung_cancer_inference_total` — counter per model x outcome
- `lung_cancer_model_accuracy` — AUC / Sensitivity / Specificity gauges
- `lung_cancer_training_epoch_loss` — per model per split
- `lung_cancer_training_epoch_auc` — per model per split
- `lung_cancer_gpu_memory_bytes` — per CUDA device
- `lung_cancer_dicom_validation_total` — QA gate outcomes
- `lung_cancer_radiomics_duration_seconds` — PyRadiomics timing

---

## ML Pipeline Stages

The `PipelineOrchestrator` runs 11 stages as an async DAG:

| Stage Number | Stage Name | Module |
|---|-------|--------|
| 0 | DICOM QA | `dicom/validator.py` |
| 1 | CT Preprocessing | `preprocessing/ct_pipeline.py` |
| 2 | Segmentation | `pipeline/stages/segmentation.py` (`segmentation/morphology.py`) |
| 3 | Detection | `pipeline/stages/detection.py` |
| 4 | Classification | `pipeline/stages/classification.py` |
| 5 | Radiomics | `pipeline/radiomics/pipeline.py` |
| 6 | Ensemble | `pipeline/stages/ensemble.py` |
| 7 | XAI | `pipeline/stages/xai.py` |
| 8 | Uncertainty | `uncertainty/mc_dropout.py` |
| 9 | Calibration | `calibration/temperature_scaling.py` |
| 10 | Report | `pipeline/stages/report.py` (Lung-RADS) |

Usage:
```python
from backend.pipeline import PipelineOrchestrator

orch = PipelineOrchestrator.from_config()
report = await orch.run("/data/cases/CASE_001")
print(report.to_dict())
```

---

## Continuous Reporting & Inference Modes

To support clinical radiologist workflows on standard laptop CPUs (16 GB RAM) as well as GPU workstations, the pipeline features two operational inference modes managed by an asynchronous bounded job queue (`JobQueueManager`):

1. **Fast Triage Mode (Default)**:
   - Latency measured via results/benchmark_continuous_reporting.json (3 runs; preliminary: measured on battery/Balanced power plan; re-measure plugged in): 1.18–10.26s warm median (median 1.28s; cold 1.08–12.37s, P95 1.75–12.67s) on CPU, within the 15.0s clinical budget (full mode: 16.93–109.18s). Cost range: $0.000016–$0.000137 per fast triage scan ($0.048/CPU-hr basis).
   - Candidate Volume: Evaluates top-20 candidate crops (`top_k = 20`) prioritized by morphological score from the heuristic detector pool (distinct from the standalone detector benchmark which evaluates up to 800 candidates/scan).
   - Stages executed: DICOM QA, Resampling & Lung Bounding-Box Cropping, Candidate Generation (reduced resolution), Fast 3D Backbone (ResNet3D-18 Half) on top-K candidate crops (32³), Calibrated Probabilities, and Draft Lung-RADS Classification.
   - Eliminates heavy bottlenecks: skips full-volume Swin3D/DenseNet, Radiomics extraction, and pre-computed XAI.
   - Immediate draft report returned to the radiologist without blocking subsequent study uploads.

2. **Full Analysis Mode (Background)**:
   - Runs heavier analytical stages asynchronously in the background: Multimodal Ensemble, Radiomics, and MC Dropout uncertainty estimation on borderline candidates.
   - Fully fills in secondary diagnostic attributes without making the doctor wait.

3. **On-Demand Explainability (XAI)**:
   - 3D Grad-CAM is computed strictly on-demand when a clinician selects a specific candidate nodule (targeting its exact 32³ ROI crop).
   - Results are cached in-memory and rendered as an interactive, alpha-blended heatmap overlay on real CT slices.

4. **Bounded Concurrency & Job Queue**:
   - `JobQueueManager` runs a bounded worker pool (default: 1 active scan, max 2 concurrent) to guarantee memory RSS stays well below the 10 GB budget (measured peak RSS: 842.1 MB).
   - `POST /api/v2/jobs` returns a job ticket with queue position immediately.
   - `GET /api/v2/jobs/{job_id}/stream` streams real-time Server-Sent Events (SSE) detailing stage progress (Stage 0 through 10).

---

## Compute Metering & Usage Transparency

Every study execution is instrumented via `ScanMeteringTracker` (`backend/monitoring/metering.py`):
- **Wall Time**: Measured per pipeline stage in milliseconds.
- **CPU / GPU Utilization**: Total CPU seconds and device resource allocation.
- **Peak Memory RSS**: Tracked before and after inference to ensure safety limits.
- **Voxel & Crop Accounting**: Exact input volume voxels and candidate 3D patches processed.
- **Cost Estimation**: Computed using configurable hourly rates (default: $0.048/CPU-hr; measured ~$0.000043 per fast triage scan).
- **Truthful LLM Accounting**: If no external LLM is invoked for report generation, the system explicitly records `tokens_used: 0` and `"no LLM tokens used"` rather than placeholder metrics.
- Exposed in the UI **Usage Drawer**, in `GET /api/v2/study/{study_id}/metering`, and integrated into Prometheus `/metrics`.

---

## Human-in-the-Loop & Audit Trail

- **Clinician Review Actions**: For every candidate finding, radiologists can Accept, Reject, or Adjust diameter/bounding box and attach clinical notes (`POST /api/v2/findings/{nodule_id}/review`).
- **Audit Persistence**: Every decision, clinician identity, timestamp, and modification is persisted to the relational SQLite database (`RadiologistReview` table) for forensic reproducibility and continual learning.
- **Longitudinal Tracking**: `GET /api/v2/patient/{patient_id}/longitudinal` compares current findings against prior historical scans to compute volumetric growth and Volume Doubling Time (VDT).
- **Research Safeguards**: The visible `RESEARCH USE ONLY — Not Cleared for Standalone Diagnostic Decisions` clinical gate banner remains active across all views.

---

## Core Capabilities

1. **Intake & QA Gate** — Automated 10-point DICOM check (slice thickness, gantry tilt, HU range, spatial resolution)
2. **Real Multi-Planar Volume Viewer** — Scroll through real uploaded CT volumes (Axial, Coronal, Sagittal) with window/level presets (Lung, Mediastinum, Bone, Soft Tissue), real-time HU readout under cursor, and slice hash verification.
3. **On-Demand 3D XAI** — Dynamic 3D Grad-CAM calculated strictly on inspected nodule crops.
4. **Multimodal Ensemble** — Combines DL representations with IBSI PyRadiomics features and clinical metadata
5. **Epistemic Uncertainty** — MC Dropout estimation with predictive variance and temperature-scaled calibration
6. **Continuous Reporting Queue** — Asynchronous SSE job stream with bounded concurrency.
7. **Centralized Observability** — Structured JSON logs -> Prometheus metrics -> Grafana dashboards
8. **Statistical Evaluation & Audit Trail** — Bootstrap AUC CI, McNemar test, Fast DeLong paired AUC comparison, and clinician review logs.

---

## Cloud Deployment (Cloudflare Workers Static Assets + Cloudflare Tunnel)

### Architecture
- **Frontend**: React 18 + Vite SPA deployed on **Cloudflare Workers** (`lung-nodule.senti-ai.workers.dev`) as static assets via [wrangler.jsonc](frontend/wrangler.jsonc) (`assets.directory = "./dist"`, `not_found_handling = "single-page-application"`), with strict Content Security Policy and security headers in `frontend/public/_headers` (copied into `dist/_headers` at build time).
- **Backend**: Containerized or local Python FastAPI with 3D PyTorch (`ResNet3D18Half` / `Att3DNet`, SimpleITK, 3D Convolutions) exposed via **Cloudflare Tunnel** (`cloudflared`).

### 1. Frontend on Cloudflare Workers

1. In **Cloudflare Dashboard -> Workers & Pages -> `lung-nodule` -> Settings -> Builds**:
   - **Root directory**: `frontend`
   - **Build command**: `npm ci && npm run build`
   - **Deploy command**: `npx wrangler deploy`
2. Security headers and CSP are configured in `frontend/public/_headers` (automatically copied to `dist/_headers` by Vite). `connect-src` permits `'self'`, `blob:`, `https://*.trycloudflare.com`, `https://*.cloudflare.com`, `https://*.workers.dev`, `https:`, `http://localhost:*`, and `http://127.0.0.1:*` so users can connect any HTTPS backend or local API endpoint, while `img-src` allows `data:` and `blob:` images and `style-src` allows inline styles.
3. Configure the backend endpoint via `VITE_API_BASE_URL` or directly in the web UI header settings (resolution order: `localStorage` > `VITE_API_BASE_URL` > relative `/api/v2`).
4. Set `LUNA16_DATA_DIR` in the backend environment (read strictly from `os.environ`, never hardcoded).

### 2. Backend via Cloudflare Tunnel
Standard Cloudflare Workers run in V8 isolates and cannot execute native PyTorch C++ binaries. Expose your Python FastAPI backend over HTTPS using `cloudflared`:

- **Option A: Free Quick Tunnel (Testing & Demos)**:
  1. Start the backend on port 8000 with CORS configured for the deployed Cloudflare Workers origin:
     ```powershell
     $env:CORS_ORIGINS="https://lung-nodule.senti-ai.workers.dev,http://localhost:5173,http://127.0.0.1:5173"
     python -m backend.main --reload
     ```
  2. Start the quick tunnel in another terminal:
     ```powershell
     cloudflared tunnel --url http://localhost:8000
     ```
     Cloudflare outputs an HTTPS URL (`https://<subdomain>.trycloudflare.com`). Paste it into the web UI backend settings.
  3. **Quick-Tunnel Limits**:
     - **No SSE**: Server-Sent Events are not supported cleanly; use polling for job status.
     - **200 in-flight requests** limit per quick tunnel.
     - **New hostname per restart**: Each `cloudflared` restart assigns a new `trycloudflare.com` subdomain.
     - **100 MB upload limit** per HTTP request.

- **Option B: Production Named Cloudflare Tunnel (Custom Domain)**:
  1. In Cloudflare Zero Trust -> Networks -> Tunnels, create a tunnel and assign public hostname `api.yourdomain.com` to `backend:8000`.
  2. Set `CORS_ORIGINS=https://lung-nodule.senti-ai.workers.dev` (plus your custom domain) and launch with Docker Compose:
     ```bash
     export TUNNEL_TOKEN="<your_cloudflare_tunnel_token>"
     docker compose -f deploy/cloudflare-tunnel/docker-compose.tunnel.yml up -d
     ```
  3. Includes read-only mounts for model checkpoints and dataset directories, configurable `CORS_ORIGINS`, `CORS_ORIGIN_REGEX`, and optional `API_ACCESS_TOKEN` (`X-API-Key`).

---

## Pipeline Verification Status

Pipeline verified end-to-end; model validation in progress.

> [!NOTE]
> All unit and integration tests verify code execution, input/output tensor shape compliance, and interface contracts. Model weights are experimental benchmark checkpoints awaiting full cross-validation before clinical promotion. Not for clinical decisions.

---

## End-to-End Nodule Detection Flow

```mermaid
flowchart LR
  A["DICOM .zip / Folder / LUNA16 .mhd"] --> B["POST /api/v1/detect-nodules + De-identification"]
  B --> C["DetectionStage (nnDetection if installed, else LoG/DoG fallback)"]
  C --> D["LungNoduleOverlay (coordinateTransforms.ts)"]
  C --> E["auto_assign_review -> Task Queue"]
  E --> F["VerdictPanel: Accept/Reject, Lung-RADS, Sign-Off & PDF"]
```

### 1. DICOM Upload & Sample Fallback
- **Upload Endpoint**: `POST /api/v1/detect-nodules` accepts multipart/form-data containing a `.zip` archive of DICOM slices, a `.dcm` file, or a `.mhd`/`.raw` MetaImage archive (max 500 MB; uncalibrated 2D images are rejected with HTTP 400).
- **UI Intake**: In `IntakePanel.tsx`, drag & drop or select `.zip`, `.dcm`, `.tar.gz`, or `.mhd` and click **Run Detection** (or **Run Quality Gate & Ingest**).
- **Sample Data Fallback**: If no user DICOM archive is available, click **Load Example Scan** to load a verified volumetric CT series directly from `data/LUNA16/subset0` (`LUNA16_DATA_DIR`), or run the standalone smoke test:
  ```bash
  python scripts/smoke_test_detection.py
  ```

### 2. Detection Backend (nnDetection Adapter & Honest Fallback)
- `DetectionStage` (`backend/pipeline/stages/detection.py`) includes `NnDetectionAdapter`, which checks for the `nndet` Python package and weights under `NNDET_MODEL_DIR` or `checkpoints_3d/nndet`.
- When `nndet` or weights are absent, it logs the fallback and runs the heuristic multi-scale LoG/DoG detector (`"detector_backend": "heuristic_log_dog"`).

### 3. Nodule Overlay & Multi-Planar Navigation
- Detected candidates include `series_instance_uid`, `sop_instance_uid`, `world_coords_mm` `[x, y, z]`, `pixel_coords` `[x, y]`, `slice_index`, `diameter_mm`, `confidence_score`, and `model_version`.
- `CTViewerPanel.tsx` uses `frontend/src/utils/coordinateTransforms.ts` to render semi-transparent overlays on Axial, Coronal, and Sagittal slices, with a show/hide toggle, confidence threshold slider, and click-to-center finding list.

### 3. Automated Task Assignment & Clinician Reporting
- Every completed detection or pipeline run automatically assigns a review task to the least-loaded radiologist in `READER_POOL` (`REVIEW_ASSIGNMENTS` / `ReviewAssignment`).
- Tasks pending longer than `REVIEW_ESCALATION_MINUTES` (default: 30 minutes) escalate to `URGENT_REVIEW`.
- **Workstation Task Queue** (`WorkstationPanel.tsx`): Lists pending/in-progress cases via `GET /api/v2/task-queue` with **Claim & Open** and **Reassign** controls (`POST /api/v2/study/{study_id}/assign`).
- **Structured Report & Sign-Off** (`VerdictPanel.tsx`): Radiologists can Accept/Reject individual findings (`POST /api/v2/findings/{nodule_id}/review`), assign a reader, select Lung-RADS v2022 category, sign off (`POST /api/v2/study/{study_id}/report/sign-off`), and export JSON or PDF (`GET /api/v2/study/{study_id}/report/pdf`).

> [!IMPORTANT]
> **RESEARCH USE ONLY — Investigational Prototype — Not Cleared for Standalone Diagnostic Decisions.**
> All AI-generated nodule locations and risk scores are labeled `PRELIMINARY — requires clinician review` and require licensed clinician verification before any report is finalized.
