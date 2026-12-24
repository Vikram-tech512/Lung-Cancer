# Clinical Reader-Study Protocol: Multi-Reader Multi-Case (MRMC) Evaluation

> **DOCUMENT STATUS: RESEARCH PROTOCOL ONLY**  
> **NO CLINICAL READER STUDY HAS BEEN CONDUCTED TO DATE.**  
> This protocol describes the prospective methodology for assessing the clinical decision-support utility of the 3D thoracic CT software. No clinician behavior, times, or diagnostic outcomes have been simulated or fabricated.

---

## 1. Study Purpose & Objectives

### 1.1 Objective
To prospectively evaluate whether providing decision-support assistance (nodule detection, calibrated malignancy probability, MC-dropout epistemic uncertainty bands, and volumetric measurements) improves reader diagnostic sensitivity, diagnostic confidence, and reading efficiency without increasing false-positive recalls or automation bias.

### 1.2 Primary Hypotheses
1. **Hypothesis 1 (Sensitivity Non-Inferiority & Superiority):** AI-assisted reading achieves superior nodule detection sensitivity compared to unassisted reading without a statistically significant increase in false positive detections per scan.
2. **Hypothesis 2 (Calibration & Diagnostic Confidence):** Presenting calibrated probabilities and epistemic uncertainty intervals reduces reader overconfidence on borderline/out-of-distribution nodules.

---

## 2. Study Design & Schema

### 2.1 Design Architecture
A Multi-Reader Multi-Case (MRMC) fully crossed, randomized crossover study design with a mandatory 4-week washout period between reading sessions.

```
                  Enriched Test Cohort (N = 120 Scans)
                                   |
         +-------------------------+-------------------------+
         |                                                   |
     Session 1                                           Session 1
  Group A Readers (N=6)                               Group B Readers (N=6)
  Arm: Unassisted                                     Arm: AI-Assisted (Blinded-First)
         |                                                   |
         +--------------------+------------------------------+
                              |
                     4-Week Washout Period
                              |
         +--------------------+------------------------------+
         |                                                   |
     Session 2                                           Session 2
  Group A Readers (N=6)                               Group B Readers (N=6)
  Arm: AI-Assisted (AI-First)                         Arm: Unassisted
```

### 2.2 Workflow Interventions (Blinded-First vs AI-First)
To measure and mitigate automation bias (automation complacency and anchoring):
- **Arm 2A (Blinded-First):** The clinician reviews the native CT series and marks preliminary findings first. The system's predictions, calibrated scores, and segmentations are revealed only upon clinician request or after recording initial impressions.
- **Arm 2B (AI-First):** The system's findings, bounding boxes, and scores are presented immediately upon loading the study.

---

## 3. Reader & Case Cohorts

### 3.1 Reader Cohort (N = 12 Readers)
To represent real-world clinical diversity:
- **Cohort R1 (Thoracic Subspecialists):** 4 fellowship-trained thoracic radiologists (>5 years experience).
- **Cohort R2 (General Radiologists):** 4 board-certified diagnostic radiologists reading chest CT in routine practice.
- **Cohort R3 (Pulmonologists / Clinicians):** 4 pulmonologists or oncology physicians assessing lung nodule clinic referrals.

### 3.2 Case Cohort (N = 120 CT Studies)
Cases will be randomly selected from an independently curated, held-out cohort with biopsy-proven or 2-year stability ground truth:
- **Normal Scans (N = 30):** Non-nodular chest CTs confirmed negative by expert consensus.
- **Benign Solid Nodules (N = 30):** Biopsy-proven benign or stable over >=2 years.
- **Primary Lung Malignancies (N = 30):** Histopathology-confirmed adenocarcinoma, squamous cell carcinoma, or small cell carcinoma.
- **Challenging/Subtle Lesions (N = 30):** Sub-solid / ground-glass nodules (GGNs), juxta-pleural nodules, apical scarring, and vascular mimics.

---

## 4. Endpoints & Metrics

### 4.1 Primary Endpoints
1. **Nodule-Level Detection Sensitivity:**
   $$\text{Sensitivity} = \frac{\text{True Positive Detections}}{\text{Total Ground Truth Nodules}}$$
2. **False Positive Count per Scan (FP/scan):**
   $$\text{FP/scan} = \frac{\text{Total False Positive Findings}}{\text{Total Scans Read}}$$

### 4.2 Secondary Endpoints
1. **Per-Case Malignancy AUC:** Evaluated from reader-assigned suspicion scores (1 to 5 scale).
2. **Reading Time per Study:** Total elapsed time (seconds) from scan load to final signature.
3. **Inter-Reader Agreement:** Multi-rater Fleiss' Kappa ($\kappa$) and intraclass correlation coefficient (ICC) across reader cohorts.
4. **Diagnostic Confidence:** 5-point Likert scale reported by readers per finding.

### 4.3 Automation Bias & Disagreement Endpoints
1. **Anchoring Error Rate:** Proportion of cases where a reader switched from a correct initial judgment to an incorrect final judgment after viewing an incorrect AI suggestion.
2. **AI-Abstain Acceptance Rate:** Reader action when the system flags "Needs Human Review" (uncertainty/OOD trigger).
3. **Accept / Edit / Reject Logging:** Cumulative audit counts of clinician modifications to AI contour segmentations and risk classifications.

---

## 5. Statistical Power & Sample Size Justification

Sample size calculations are based on the Obuchowski-Rockette / Dorfman-Berbaum-Metz (DBM) MRMC methodology for diagnostic imaging studies:
- **Parameters:**
  - Desired power ($1 - \beta$): 0.85
  - Significance level ($\alpha$): 0.05 (two-tailed)
  - Anticipated baseline reader sensitivity: 0.78
  - Target sensitivity improvement with AI: $\Delta = +0.07$ (to 0.85)
  - Intraclass correlation among readers ($R$): 0.35
  - Inter-case correlation ($C$): 0.40
- **Result:** A minimum of 10 readers and 100 cases (50 positive, 50 negative) is required. To accommodate a 10% reader dropout or uninterpretable scan rate, the study protocol enrolls **12 readers and 120 cases**.

---

## 6. Ethics, Governance & Regulatory Compliance

1. **IRB / Ethics Approval:** A prospective Institutional Review Board (IRB) or Research Ethics Committee (REC) application must be approved prior to reader recruitment.
2. **De-Identification Protocol:** All DICOM headers must be scrubbed according to the DICOM PS 3.15 Annex E standard (Safe Harbor method). No PHI may reside in case logs, export files, or workstation caches.
3. **Software Labeling:** Workstation interfaces will maintain persistent visual indications:
   - `RESEARCH USE ONLY - NOT FOR DIAGNOSTIC USE`
   - `DEMO / NON-COMMISSIONED CLINICAL PROTOTYPE`
4. **Clinical Trial Registration:** The protocol will be registered on ClinicalTrials.gov or an equivalent registry before study initiation.

---

## 7. Statistical Analysis Plan (SAP)

1. **Primary Analysis:** Linear mixed-effects model (LMM) with reader and case as crossed random effects, and study arm (Assisted vs Unassisted) as the fixed effect.
2. **Hypothesis Testing:** Wald test for non-inferiority margin of $-0.03$ sensitivity, followed by testing for superiority at $\alpha = 0.05$.
3. **Missing Data Handling:** Incomplete reading sessions will be excluded using complete-case analysis; sensitivity analyses will test multiple imputation.
