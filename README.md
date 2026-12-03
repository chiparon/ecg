# Cross-Lead Perturbation Structure Changes Robustness Evaluation of 12-Lead ECG Classifiers

Official code, configurations, audited result tables, and verification routines for the ICASSP 2027 submission **"Cross-Lead Perturbation Structure Changes Robustness Evaluation of 12-Lead ECG Classifiers"**.

> **Provenance note:** All numerical results in the submitted manuscript correspond to the frozen submission snapshot [`92f4b61`](https://github.com/chiparon/ecg/commit/92f4b61). Subsequent commits add this English README, the reproduction guide ([`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)), and an isolated zero-retraining projected-SNR ablation check ([`rebuttal_ablation/`](rebuttal_ablation/ABLATION_REPORT.md)) without modifying any archived configurations, predictions, or result tables. Detailed working logs and original phase reports written in Chinese are preserved verbatim for auditability; all model specifications, data splits, perturbation parameters, and reproduction commands are documented in English below and in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## 1. Overview

Matching conventional noise statistics—total SNR, per-lead RMS, covariance rank/eigenvalues, and single-lead periodograms—does **not** uniquely specify a 12-lead ECG stress test. Because standard 12-lead ECGs are formed from 9 diagnostic electrode potentials via an ideal rank-8 linear map $A \in \mathbb{R}^{12 \times 9}$ (Ein­thoven/Goldberger limb relations and the Wilson central terminal for V1–V6), electrode-induced disturbances ($N_E = \alpha A D \varepsilon$) create structured cross-lead dependencies that differ from independent output-lead noise ($N_I$) and sign-flipped controls ($N_{S_k} = S_k N_E$).

This repository contains the complete, audited pipeline for:
1. **Matched-Statistic Signed-Control Analysis** (`signed_control_mechanism/`): Paired comparison of electrode-induced noise ($E$), per-lead RMS-matched independent noise ($I$), and five diagonal signed controls frozen before signed-control scoring ($S_{00}\text{--}S_{04}$) that preserve rank, eigenvalues, per-lead RMS, and per-lead periodograms while altering cross-lead dependency signs.
2. **Projected Exposure Analysis** (`overnight_supplements_v2/snrp/`): Direct float64 subspace projection ($P = A A^\dagger$) quantifying projected signal-to-noise ratio ($\mathrm{SNR}_P$) inside the ideal lead-consistency subspace.
3. **Paired Augmentation Protocol Comparison** (`phase2/`, `overnight_supplements_v2/did/`): Difference-in-differences ($\Gamma = g_E - g_I$) across 10 disjoint held-out electrode supports showing test-structure-dependent ranking reversal for TCN at 5 dB.
4. **Recorded-Noise Sensitivity & Controls** (`phase1_ecg_robustness/`, `methodology_supplement/`): Ancillary replay with MIT-BIH Noise Stress Test recordings (`bw`, `ma`, `em`), frequency-band ablations, and limb-only vs. precordial-only evaluations.

---

## 2. Key Results Summary

### Clean-Only Macro-AUROC & Signed-Control Contrasts at 0 dB

Paired metric differences ($\Delta = E - \bar{S}$ and $E - I$, in percentage points, pp) averaged over 6 noise realizations, 5 equal-weight signed modes, and 3 clean-only training seeds (`17, 29, 43`). Conditional 95% intervals use 2,000 shared patient-cluster bootstrap draws (1,877 test patients, 2,158 ECGs); training-seed sample SD ($n=3$) is reported separately.

| Model | Clean (%) | E at 0 dB (%) | I at 0 dB (%) | S mean at 0 dB (%) | E − S (pp) | 95% Patient CI (pp) | Seed SD (pp) | E − I (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ResNet1D** | 90.783 ± 0.091 | 81.506 ± 1.639 | 83.419 ± 1.360 | 83.118 ± 1.362 | **−1.613** | [−1.771, −1.446] | 0.282 | −1.913 |
| **TCN** | 91.886 ± 0.273 | 87.871 ± 0.900 | 89.119 ± 0.620 | 89.189 ± 0.631 | **−1.319** | [−1.495, −1.149] | 0.500 | −1.248 |

#### Classwise E − S AUROC Breakdown at 0 dB (pp)

Recomputed directly from the archived predictions indexed in [`signed_control_mechanism/tables/full/prediction_index.csv`](signed_control_mechanism/tables/full/prediction_index.csv) (every class is negative for both architectures):

| Model | NORM | MI | STTC | CD | HYP | Macro Mean |
|---|---:|---:|---:|---:|---:|---:|
| **ResNet1D** | −1.810 | −2.579 | −2.271 | −1.130 | −0.275 | −1.613 |
| **TCN** | −1.169 | −1.477 | −1.693 | −1.364 | −0.892 | −1.319 |

### Projected Exposure at Nominal 0 dB Total SNR

| Condition | Mean $\mathrm{SNR}_P$ (dB) | 5th–95th Percentile (dB) | Mean $q(N)$ |
|---|---:|---:|---:|
| **E** (electrode) | −0.000006 | [−0.000013, −0.000001] | $6.19 \times 10^{-16}$ |
| **I** (independent-RMS) | 2.038 | [1.937, 2.138] | 0.374 |
| **$S_{00}\text{--}S_{04}$** (five signed modes) | 2.620 / 1.637 / 1.145 / 3.526 / 3.005 | see [`geometry_summary.csv`](overnight_supplements_v2/snrp/geometry_summary.csv) | 0.232–0.556 |

### Paired Training-Strategy-by-Test-Structure Interaction (5 Seeds, 10 Held-Out Supports)

| Model | SNR (dB) | $M_{EE}$ (%) | $M_{IE}$ (%) | $M_{EI}$ (%) | $M_{II}$ (%) | $g_E$ (pp) | $g_I$ (pp) | $\Gamma = g_E - g_I$ (pp) | Seed SD | 95% Patient CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet1D | 15 | 90.803 | 90.699 | 90.825 | 90.755 | +0.104 | +0.070 | +0.034 | 0.032 | [+0.016, +0.055] |
| ResNet1D | 5 | 89.404 | 89.099 | 89.835 | 89.750 | +0.304 | +0.086 | +0.218 | 0.163 | [+0.164, +0.273] |
| TCN | 15 | 91.643 | 91.694 | 91.666 | 91.721 | −0.051 | −0.055 | +0.004 | 0.008 | [−0.005, +0.013] |
| TCN | 5 | 90.844 | 90.685 | 91.157 | 91.238 | **+0.159** | **−0.081** | **+0.240** | 0.061 | [+0.198, +0.287] |

---

## 3. Dataset, Label Mapping & Split Distribution

- **Dataset:** PTB-XL v1.0.3 (12-lead, 100 Hz, 10 s, 1,000 samples/lead), accessed via PhysioNet. Lead order: `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`.
- **SCP-to-Superclass Mapping** ([`phase1_ecg_robustness/src/prepare_ptbxl.py`](phase1_ecg_robustness/src/prepare_ptbxl.py)): Follows the official PTB-XL all-keys diagnostic policy. Every SCP key in `scp_codes` with `diagnostic == 1` in `scp_statements.csv` sets its mapped superclass bit among `{NORM, MI, STTC, CD, HYP}`, including keys with likelihood `0` (unknown likelihood, not absence). All applicable superclass bits are retained simultaneously (multilabel binary target; **508 / 2,158 test ECGs** carry $\ge 2$ positive superclasses). Records with no diagnostic superclass (411 ECGs) are excluded.
- **Preprocessing:** WFDB physical unit conversion to mV, lead reordering, and per-record per-lead demeaning only. Perturbations are added in mV; both clean and noisy inputs are scaled by one global training-set RMS divisor (`0.2254905872 mV`). No additional filtering, clipping, or per-lead standardization is applied.

#### Split-Wise Superclass Positive Counts ([`dataset_summary.csv`](phase1_ecg_robustness/results/tables/dataset_summary.csv))

Because ECGs can carry multiple simultaneous diagnostic superclasses, class positive counts sum above the record count per split.

| Split | Official Folds | Records | Unique Patients | NORM | MI | STTC | CD | HYP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Train** | 1–8 | 17,084 | 14,823 | 7,596 | 4,379 | 4,186 | 3,907 | 2,119 |
| **Validation** | 9 | 2,146 | 1,917 | 955 | 540 | 528 | 495 | 268 |
| **Test** | 10 | 2,158 | 1,877 | 963 | 550 | 521 | 496 | 262 |
| **All Retained** | 1–10 | 21,388 | 18,617 | 9,514 | 5,469 | 5,235 | 4,898 | 2,649 |

---

## 4. Model Architectures & Training Specifications

Both compact baselines are defined in [`phase1_ecg_robustness/src/models.py`](phase1_ecg_robustness/src/models.py) to compare a strided residual CNN against a dilated temporal convolutional network with batch-independent normalization:

| Specification | 1D ResNet (`ResNet1D`) | Dilated TCN (`TCN`) |
|---|---|---|
| Parameters | 545,717 | 134,885 |
| Stem / Input | Conv1d(12→24, k=7, s=2, p=3) + BN + ReLU + MaxPool(k=3, s=2, p=1) | Direct 12-channel input to block 1 |
| Blocks | 8 residual blocks (`[2, 2, 2, 2]` across 4 stages) | 6 dilated residual temporal blocks |
| Kernel Size (blocks) | 3 (with 1×1 projection shortcut on downsample/width change) | 3 (left-padded causal Conv1d, two convs/block) |
| Channel Progression | `24 → 48 → 96 → 192` (`base_channels=24`) | `24 → 24 → 48 → 48 → 96 → 96` (`base_channels=24`) |
| Strides / Dilations | Stage entry strides `1, 2, 2, 2`; dilation `1` | Stride `1`; dilations `1, 2, 4, 8, 16, 32` (convolutional RF = 253 samples; GroupNorm spans full 10-s window) |
| Normalization & Dropout | `BatchNorm1d`, dropout `0.0` | `GroupNorm(1, C)`, dropout `0.1` |
| Head | `AdaptiveAvgPool1d(1)` + `Linear(192→5)` | `AdaptiveAvgPool1d(1)` + `Linear(96→5)` |
| Loss / Optimizer | Multilabel `BCEWithLogitsLoss`, `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), no scheduler, no grad clip | Same |
| Batch Size & Epochs | Batch size `128`, `25` epochs; best checkpoint selected by max clean-validation macro-AUROC (earliest-epoch tie-breaking) | Same |
| Precision | Deterministic FP32 (`amp=False`, `tf32=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`) | Same |

### Why Two Different Training-Seed Counts Are Used
- **Structure & Signed-Control Analysis (3 seeds: `17, 29, 43`)**: Reuses the exact three Phase-1 clean-only checkpoints per architecture without retraining, evaluated across all 9 electrodes (`D = I_9`), 6 Gaussian noise bases (`8128, 101, 202, 303, 404, 505`), and 3 SNRs (`0, 5, 10 dB`).
- **Augmentation Protocol Comparison (5 seeds: `17, 29, 43, 101, 202`)**: Separate Phase-2 training experiment pairing initialization and record order across strategies (`clean_only`, `independent_rms`, `electrode`, `mixed`), evaluated on 10 held-out electrode supports across 5 noise bases (`20001–20005`) at 15 and 5 dB.

---

## 5. Perturbation & Control Details

Full technical details, frozen sign vectors, electrode support lists, and step-by-step commands are documented in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

- **Frequency Mask (`bandpass_gaussian` in [`noise_generators.py`](phase1_ecg_robustness/src/noise_generators.py)):** Independent zero-mean Gaussian streams ($T=1000$, $f_s=100\text{ Hz}$) are filtered with a rectangular real-FFT mask retaining Fourier bins strictly satisfying $0.5 \le f \le 40.0\text{ Hz}$ (and $f > 0$), inverted with `irfft`, and demeaned.
- **Signed Controls Frozen Before Signed-Control Scoring ([`sign_controls.json`](signed_control_mechanism/inputs/sign_controls.json)):** Drawn with `numpy.random.Generator(PCG64(2026092001))` prior to signed-control scoring. Lead `I` is fixed to `+1` (removing global sign equivalence); remaining 11 signs are drawn uniformly from `{-1, +1}`; the first five unique candidates with 4–7 negative signs and relative covariance change $\|S_k C S_k^\top - C\|_F / \|C\|_F > 10^{-10}$ are accepted without metric screening:
  - `S_00` (cand #1): `[+1, -1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1]`
  - `S_01` (cand #2): `[+1, -1, -1, +1, -1, -1, -1, +1, +1, -1, +1, +1]`
  - `S_02` (cand #5): `[+1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, -1]`
  - `S_03` (cand #8): `[+1, +1, +1, -1, -1, -1, -1, -1, +1, +1, -1, +1]`
  - `S_04` (cand #10): `[+1, +1, -1, -1, +1, +1, +1, -1, -1, +1, -1, -1]`

---

## 6. Repository Map

| Directory | Contents | Key Outputs / Entrypoints |
|---|---|---|
| [`docs/`](docs/) | English reproduction guide and full parameter reference | [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) |
| [`phase1_ecg_robustness/`](phase1_ecg_robustness/) | PTB-XL & NSTDB data download/prep, models, noise generators, Phase-1 clean-only training & evaluation | [`src/models.py`](phase1_ecg_robustness/src/models.py), [`src/prepare_ptbxl.py`](phase1_ecg_robustness/src/prepare_ptbxl.py), [`src/noise_generators.py`](phase1_ecg_robustness/src/noise_generators.py), [`configs/phase1_full.yaml`](phase1_ecg_robustness/configs/phase1_full.yaml) |
| [`phase2/`](phase2/) | Paired 5-seed augmentation training & held-out support evaluation | [`configs/phase2_main.yaml`](phase2/configs/phase2_main.yaml), [`configs/phase2_train_electrode_combos.json`](phase2/configs/phase2_train_electrode_combos.json), [`configs/phase2_test_electrode_combos.json`](phase2/configs/phase2_test_electrode_combos.json) |
| [`methodology_supplement/`](methodology_supplement/) | Multi-noise-seed, frequency-band, limb/precordial, and random-matrix robustness supplements | [`configs/minimal_five.json`](methodology_supplement/configs/minimal_five.json), [`results/tables/full/new_summary.csv`](methodology_supplement/results/tables/full/new_summary.csv) |
| [`signed_control_mechanism/`](signed_control_mechanism/) | Rank- and spectrum-preserving signed-control mechanism study & subspace $q(v)$ diagnostics | [`configs/signed_control_full.json`](signed_control_mechanism/configs/signed_control_full.json), [`inputs/sign_controls.json`](signed_control_mechanism/inputs/sign_controls.json), [`tables/full/signed_control_summary.csv`](signed_control_mechanism/tables/full/signed_control_summary.csv) |
| [`overnight_supplements_v2/`](overnight_supplements_v2/) | Audited paired DiD ($\Gamma$) and direct float64 projected-SNR ($\mathrm{SNR}_P$) reanalysis | [`did/did_summary.csv`](overnight_supplements_v2/did/did_summary.csv), [`snrp/geometry_summary.csv`](overnight_supplements_v2/snrp/geometry_summary.csv), [`snrp/auroc_overlay.csv`](overnight_supplements_v2/snrp/auroc_overlay.csv) |
| [`rebuttal_ablation/`](rebuttal_ablation/) | Post-submission projected-SNR ablations (A1 precordial commuting flips, A2 projected-SNR rescaling) and 3-seed InceptionTime replication | [`ABLATION_REPORT.md`](rebuttal_ablation/ABLATION_REPORT.md), [`ablation_results.json`](rebuttal_ablation/ablation_results.json), [`inceptiontime_results.json`](rebuttal_ablation/inceptiontime/inceptiontime_results.json) |

> Raw PTB-XL / MIT-BIH waveforms, trained checkpoint weights, and per-record prediction caches are excluded from Git via [`.gitignore`](.gitignore) and can be regenerated deterministically from PhysioNet using the commands in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## 7. Quick Start

```bash
# 1. Create environment and install dependencies (install CUDA-matched PyTorch first)
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r phase1_ecg_robustness/requirements.txt

# 2. Run unit tests
pytest phase1_ecg_robustness/tests phase2/tests -q

# 3. Download and prepare PTB-XL v1.0.3 (100 Hz) and MIT-BIH NSTDB v1.0.0
cd phase1_ecg_robustness
python -m src.download_ptbxl --nstdb --nstdb-dir data/raw/nstdb --workers 6
python -m src.prepare_ptbxl --require-all

# 4. Run Phase-1 clean-only training & evaluation (3 seeds)
python -u -m src.run_experiment --config configs/phase1_full.yaml
```

For full Phase-2, Signed-Control, and Projected-SNR reproduction commands, see [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## 8. Ethical Compliance & License

This work reuses publicly available, de-identified datasets: **PTB-XL v1.0.3** (CC BY 4.0; institutional ethics approval PTB-2020-1 reported by the dataset authors) and **MIT-BIH Noise Stress Test Database v1.0.0** (ODC Attribution 1.0). No new human participants were recruited.
