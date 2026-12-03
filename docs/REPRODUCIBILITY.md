# Reproducibility & Technical Reference Guide

This document provides the complete English methodological specification, exact parameter tables, and step-by-step reproduction commands for all experiments reported in *"Cross-Lead Perturbation Structure Changes Robustness Evaluation of 12-Lead ECG Classifiers"*.

All published manuscript numbers correspond to the frozen submission snapshot `92f4b61`. This English guide and the post-submission zero-retraining ablation checks in [`rebuttal_ablation/`](../rebuttal_ablation/ABLATION_REPORT.md) leave all archived artifacts untouched.

---

## 1. Environment & Determinism Policy

- **Python:** `>=3.10` (reference runs used Python `3.10.19` with `torch 2.5.1+cu121`, `numpy 2.2.6`, `scipy 1.15.3`, `pandas 2.3.3`, `scikit-learn 1.7.2`, `wfdb 4.3.1`, `PyYAML 6.0.3`, `pyarrow 21.0.0`).
- **Deterministic FP32 Policy:** Every training and inference stage enforces:
  - `CUBLAS_WORKSPACE_CONFIG=:4096:8`
  - `torch.use_deterministic_algorithms(True)`
  - `torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`
  - `torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`
  - No AMP / mixed precision; `float32` inputs and model weights throughout.
- **CPU Thread Control (statistical reanalyses):** Set `PYTHONDONTWRITEBYTECODE=1` and `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=1`.

---

## 2. Ideal Electrode-to-Lead Map & Subspace Projection

Implemented in [`phase1_ecg_robustness/src/lead_matrix.py`](../phase1_ecg_robustness/src/lead_matrix.py).

- **Electrode order (9 diagnostic electrodes; RL excluded):** `RA, LA, LL, V1, V2, V3, V4, V5, V6`
- **Output lead order (12 leads):** `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`
- **Rank & Nullspace:** $\operatorname{rank}(A) = 8$, $A \mathbf{1}_9 = \mathbf{0}$ (common potential offset cancels).
- **Projector:** $P = A A^\dagger$ computed in `float64` (`rcond=1e-12`), satisfying symmetry error $1.24 \times 10^{-15}$, idempotence error $1.24 \times 10^{-15}$, $\operatorname{rank}(P)=8$, and $\|(I_{12}-P)A\|_F = 2.28 \times 10^{-15}$.
- **Projected-Exposure Identity (evaluated per record in `float64` on actual post-addition `float32` residuals):**
  $$q(V) = \frac{\|(I_{12}-P)V\|_F^2}{\|V\|_F^2}, \qquad \mathrm{SNR}_P(X, N) = 10 \log_{10}\frac{\|PX\|_F^2}{\|PN\|_F^2} = \mathrm{SNR}_T(X, N) + 10\log_{10}\frac{1 - q(X)}{1 - q(N)}.$$

---

## 3. Exact Frozen Signed-Control Vectors

Source file: [`signed_control_mechanism/inputs/sign_controls.json`](../signed_control_mechanism/inputs/sign_controls.json) (frozen before signed-control scoring).

- **RNG:** `numpy.random.Generator(numpy.random.PCG64(2026092001))`
- **Selection constraints:** Lead `I` fixed to `+1`; remaining 11 entries drawn i.i.d. uniform from `{-1, +1}`; accept the first 5 distinct candidates with `4 <= negative_count <= 7` and relative covariance change $\|S_k C S_k^\top - C\|_F / \|C\|_F > 10^{-10}$ (zero performance screening).

| Mode | Cand # | Lead Signs (`I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`) | Neg Count | Rel. Cov. Change | Off-Diag Sign Flips | Nominal 0 dB Mean $\mathrm{SNR}_P$ (dB) |
|---|---:|---|---:|---:|---:|---:|
| `S_00` | 1 | `[+1, -1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1]` | 7 | 1.178469 | 30 | 2.620 |
| `S_01` | 2 | `[+1, -1, -1, +1, -1, -1, -1, +1, +1, -1, +1, +1]` | 6 | 0.992639 | 28 | 1.637 |
| `S_02` | 5 | `[+1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, -1]` | 6 | 0.845748 | 18 | 1.145 |
| `S_03` | 8 | `[+1, +1, +1, -1, -1, -1, -1, -1, +1, +1, -1, +1]` | 6 | 1.295422 | 30 | 3.526 |
| `S_04` | 10 | `[+1, +1, -1, -1, +1, +1, +1, -1, -1, +1, -1, -1]` | 6 | 1.227244 | 32 | 3.005 |

**Verified empirical float32 residual accuracy across all 2,158 ECGs × 3 SNRs × 6 noise bases** ([`signed_control_mechanism/reports/signed_control_final_report.md`](../signed_control_mechanism/reports/signed_control_final_report.md)):
- Max SNR error: $\le 1.44 \times 10^{-7}\text{ dB}$ (gate: $10^{-4}\text{ dB}$)
- Max per-lead RMS relative error: $\le 4.24 \times 10^{-8}$ (gate: $10^{-6}$)
- Max peak-normalized per-lead periodogram bin error ($E$ vs. $S_k$): $\le 3.68 \times 10^{-7}$ (gate: $10^{-6}$)

---

## 4. Electrode Support Configurations (Phase 2 Augmentation Experiment)

All supports are defined in [`phase2/configs/phase2_train_electrode_combos.json`](../phase2/configs/phase2_train_electrode_combos.json) and [`phase2/configs/phase2_test_electrode_combos.json`](../phase2/configs/phase2_test_electrode_combos.json).

- **Training supports (10 supports; 50% clean / 50% augmented split equally at 20 and 10 dB):**
  - `RA+LA+LL` ($p = 1/4$)
  - Single precordial electrodes: `V1`, `V2`, `V3`, `V4`, `V5`, `V6` ($p = 1/12$ each)
  - Limb pairs: `RA+LA`, `LA+LL`, `RA+LL` ($p = 1/12$ each)
- **Disjoint held-out test supports (10 supports; evaluated at 15 and 5 dB across 5 noise bases `20001–20005`):**
  - Single limb: `RA`, `LA`, `LL`
  - 2-electrode limb+precordial: `RA+V1`, `LA+V6`, `LL+V4`
  - 3-electrode: `RA+V2+V5`, `LA+V3+V6`, `LL+V1+V4`
  - 4-electrode: `RA+LA+V1+V6`
- **Training seeds:** `17, 29, 43, 101, 202` (paired initialization and record order across strategies).

---

## 5. Statistical Aggregation & Uncertainty Protocol

- **Metric order:** Paired contrasts (e.g., $E - S_k$, $E - I$, $g_E$, $g_I$, $\Gamma$) are computed **within** each checkpoint, noise realization, mode/support, and bootstrap draw before averaging across modes/supports, noises, and training seeds. Predicted probabilities are never averaged across checkpoints or modes.
- **Patient-cluster bootstrap:** 2,000 common patient-cluster draws over the 1,877 test patients, retaining every ECG of each sampled patient with multiplicity. Percentile 95% intervals condition on fixed checkpoints, noises, and modes/supports; training-seed sample SD (`ddof=1`) is reported separately.
- **Calibration metric (ECE):** Macro average of five classwise positive-probability ECEs with 15 equal-width bins. Positive $\Delta\text{ECE}$ denotes worse calibration under the first condition.

---

## 6. End-to-End Reproduction Commands

### Stage 1: Data Preparation & Phase-1 Clean-Only Baselines
```bash
cd phase1_ecg_robustness
python -m src.download_ptbxl --nstdb --nstdb-dir data/raw/nstdb --workers 6
python -m src.prepare_ptbxl --require-all
python -u -m src.run_experiment --config configs/phase1_full.yaml
```
Main outputs: `phase1_ecg_robustness/results/tables/dataset_summary.csv`, `phase1_ecg_robustness/results/checkpoints/full/`, and `phase1_ecg_robustness/results/tables/full/`.

### Stage 2: Phase-2 Paired Augmentation Experiment (5 Seeds)
From the repository root (a fresh run passes the pilot gate before full execution):
```bash
python -u -m phase2.src.run_phase2 --config phase2/configs/phase2_main.yaml --stage all
```
Main outputs: `phase2/results/tables/full/` and `phase2/reports/phase2_final_report.md`.

### Stage 3: Methodology Supplement (Multi-Seed Noise, Frequency Bands, Sub-Matrices)
From the repository root:
```bash
python -m methodology_supplement.prepare --config methodology_supplement/configs/minimal_five.json --stage full
python -m methodology_supplement.infer --config methodology_supplement/configs/minimal_five.json --stage full --model resnet --shard-index 0 --shard-count 2
python -m methodology_supplement.infer --config methodology_supplement/configs/minimal_five.json --stage full --model resnet --shard-index 1 --shard-count 2
python -m methodology_supplement.infer --config methodology_supplement/configs/minimal_five.json --stage full --model tcn --shard-index 0 --shard-count 1
python -m methodology_supplement.merge --config methodology_supplement/configs/minimal_five.json --stage full
python -m methodology_supplement.analyse_new --config methodology_supplement/configs/minimal_five.json --stage full
```
Main outputs: [`methodology_supplement/results/tables/full/new_summary.csv`](../methodology_supplement/results/tables/full/new_summary.csv).

### Stage 4: Rank- and Spectrum-Preserving Signed-Control Mechanism Study
From the repository root:
```bash
python -m signed_control_mechanism.prepare --config signed_control_mechanism/configs/signed_control_full.json --stage full
python -m signed_control_mechanism.infer --config signed_control_mechanism/configs/signed_control_full.json --stage full --model resnet --shard-index 0 --shard-count 2
python -m signed_control_mechanism.infer --config signed_control_mechanism/configs/signed_control_full.json --stage full --model resnet --shard-index 1 --shard-count 2
python -m signed_control_mechanism.infer --config signed_control_mechanism/configs/signed_control_full.json --stage full --model tcn --shard-index 0 --shard-count 1
python -m signed_control_mechanism.merge --config signed_control_mechanism/configs/signed_control_full.json --stage full
python -m signed_control_mechanism.analyse --config signed_control_mechanism/configs/signed_control_full.json --stage full
python -m signed_control_mechanism.verify --config signed_control_mechanism/configs/signed_control_full.json --stage full
```
Main outputs: [`signed_control_mechanism/tables/full/signed_control_summary.csv`](../signed_control_mechanism/tables/full/signed_control_summary.csv), [`signed_control_mechanism/tables/full/signed_mode_summary.csv`](../signed_control_mechanism/tables/full/signed_mode_summary.csv), and [`signed_control_mechanism/tables/full/subspace_diagnostics_summary.csv`](../signed_control_mechanism/tables/full/subspace_diagnostics_summary.csv).

### Stage 5: Audited Paired DiD & Projected-SNR Reanalysis (Zero New Training/Inference)
From the repository root (with `PYTHONDONTWRITEBYTECODE=1` and single-thread BLAS):
```bash
python -B -m overnight_supplements_v2.did.pipeline --run
python -B -m overnight_supplements_v2.snrp.run --run
python -B -m overnight_supplements_v2.qa.did_recompute
python -B -m overnight_supplements_v2.qa.snrp_recompute
python -B -m overnight_supplements_v2.freeze.finalize_sources --verify
```
Main outputs: [`overnight_supplements_v2/did/did_summary.csv`](../overnight_supplements_v2/did/did_summary.csv), [`overnight_supplements_v2/snrp/geometry_summary.csv`](../overnight_supplements_v2/snrp/geometry_summary.csv), and [`overnight_supplements_v2/snrp/auroc_overlay.csv`](../overnight_supplements_v2/snrp/auroc_overlay.csv).

---

## 7. Mapping Manuscript Results to Tracked Tables

| Manuscript Result | Tracked Source File |
|---|---|
| Dataset split counts (Sec. 3.1) | [`phase1_ecg_robustness/results/tables/dataset_summary.csv`](../phase1_ecg_robustness/results/tables/dataset_summary.csv) |
| Signed-control 0/5/10 dB AUROC, F1, ECE (Sec. 4.1, 4.4, Fig. 1B) | [`signed_control_mechanism/tables/full/signed_control_summary.csv`](../signed_control_mechanism/tables/full/signed_control_summary.csv) |
| Per-mode signed-control contrasts (Sec. 4.1) | [`signed_control_mechanism/tables/full/signed_mode_summary.csv`](../signed_control_mechanism/tables/full/signed_mode_summary.csv) |
| Clean-only absolute AUROC (Table 2) | [`signed_control_mechanism/tables/full/absolute_metrics.csv`](../signed_control_mechanism/tables/full/absolute_metrics.csv) |
| Subspace $q(v)$ & projected SNR $\mathrm{SNR}_P$ (Sec. 4.2, Fig. 1C) | [`overnight_supplements_v2/snrp/geometry_summary.csv`](../overnight_supplements_v2/snrp/geometry_summary.csv) |
| Paired training-strategy DiD $\Gamma$ & support reversal (Table 1, Fig. 2) | [`overnight_supplements_v2/did/did_summary.csv`](../overnight_supplements_v2/did/did_summary.csv) |
| MIT-BIH NSTDB replay sensitivity (Sec. 4.4) | [`phase1_ecg_robustness/results/tables/full/`](../phase1_ecg_robustness/results/tables/full/) |
