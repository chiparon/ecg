# Rebuttal Mechanism Ablation Report (Zero Retraining, 0 dB)

Isolated post-submission ablation addressing Reviewer B272 (*"does not show ablation with isolate cross-lead structure from projected exposure"*) and Reviewer BDBC (*"the causal interpretation of projected exposure needs more careful framing"*).

- **Scripts:** [`run_inference.py`](run_inference.py) (deterministic FP32 CUDA, `torch 2.5.1+cu121`, `numpy 2.2.6`, RTX 4070), [`analyse_ablations.py`](analyse_ablations.py) (exact frozen 2,000 common patient-cluster bootstrap draws).
- **Source integrity:** Zero mutations to any historical experiment files or predictions.

## 1. Calibration & Statistical Reproduction Gates

1. **Forward-pass calibration (`E`, 0 dB, noise 8128 vs. archived `.npz`):**
   - TCN (`seeds 17, 29, 43`): `max_abs_diff = 0.0` (exact bit-for-bit equality).
   - ResNet (`seeds 17, 29, 43`): `max_abs_diff <= 2.53e-7` (cross-GPU FP32 ULP tolerance).
2. **Bootstrap reproduction of published 0 dB contrasts:**
   - ResNet `E − S`: `-1.613 pp` (`[-1.771, -1.446]`, seed SD `0.282`) — exact match.
   - TCN `E − S`: `-1.319 pp` (`[-1.495, -1.149]`, seed SD `0.500`) — exact match.
   - ResNet `E − I`: `-1.913 pp` (`[-2.113, -1.702]`, seed SD `0.284`) — exact match.
   - TCN `E − I`: `-1.248 pp` (`[-1.419, -1.080]`, seed SD `0.417`) — exact match.

## 2. Ablation Designs & Geometry Audits

### A1 — Subspace-Preserving Precordial Signed Controls (`prec_signed`)
- **Construction:** Exhaustive enumeration of all 10 balanced precordial-only sign flips with limb leads fixed (`I..aVF = +1`), `V1 = +1`, and exactly 3 negatives among `V2..V6` (`P_00..P_09`). Note: limb–limb dependencies remain unchanged because only precordial sign flips commute with $P$.
- **Mathematical property:** Because $P = A A^\dagger = \operatorname{diag}(P_B, I_6)$, every $S_k$ strictly commutes with $P$ ($\|S_k P - P S_k\|_F \le 1.45 \times 10^{-15}$).
- **Verified invariants (all 10 modes, actual float32 residuals):**
  - Rank `8`, singular-value error `0.0`, eigenvalue error `0.0`, diagonal error `0.0`, relative covariance change `0.3402` (18 off-diagonal sign flips across precordial Wilson-reference correlations).
  - Matched to `E` at nominal `0 dB`: actual $\mathrm{SNR}_T \approx 0.000000\text{ dB}$ (`max |err| < 2.3e-8 dB`), actual $\mathrm{SNR}_P \approx -5.93 \times 10^{-6}\text{ dB}$ (matching `E` within `1.5e-8 dB`; the `-5.93e-6 dB` offset comes from the clean ECG's tiny out-of-subspace component $q(X) \approx 1.37 \times 10^{-6}$), direct $\|(I-P)N\|_F^2/\|N\|_F^2 < 9.7 \times 10^{-16}$ across all 6 noise bases, max lead RMS relative error `1.08e-8`, max peak-normalized periodogram error `1.48e-7`.

### A2 — Projected-SNR-Equalized Original Controls (`eq_snrp`)
- **Construction:** Keep `E` unchanged; rescale each record's noise in `I` and original `S_00..S_04` by $g_i = \|P N_E\|_F / \|P N_c\|_F$ so actual projected SNR matches `E` at nominal `0 dB` (within `4e-8 dB` across all 6 noise bases), retaining out-of-subspace noise $Q N_c$.
- **Trade-off (explicitly audited):** Matching $\mathrm{SNR}_P$ amplifies total, projected, and out-of-subspace noise relative to the original controls by mean gains `1.26×` (`I`) and `1.14–1.50×` (`S_00..S_04`), lowering total $\mathrm{SNR}_T$ to `-2.04 dB` (`I`) and `-1.14` to `-3.52 dB` (`S_00..S_04`) and changing absolute per-lead RMS and spectral power. Therefore A2 cannot isolate which component drove the reversal.

### A3 — Subspace-Projected Rescaled Controls (`proj_only`, diagnostic only)
- Applying $P$ directly to original `S_00..S_04` and rescaling to 0 dB removes $Q N$ ($q < 1.2 \times 10^{-15}$), **but** severely shifts limb-vs-precordial energy allocation (e.g., for `S_03`, limb energy share drops from `56.8%` in `E` to `2.6%`, concentrating `97.4%` of noise in V1–V6). Hence A3 breaks per-lead RMS matching and is reported below purely as a diagnostic alongside A1 and A2.

## 3. Complete Quantitative Results (0 dB, Macro-AUROC Contrasts in pp)

| Model | Contrast | Mean (pp) | 95% Patient CI (pp) | Seed SD (pp) | Individual Seeds (`17 / 29 / 43`) |
|---|---|---:|---|---:|---|
| **ResNet** | Original `E − S` (5 modes, matched $\mathrm{SNR}_T$) | −1.613 | [−1.771, −1.446] | 0.282 | −1.924 / −1.542 / −1.373 |
| **ResNet** | Original `E − I` (matched $\mathrm{SNR}_T$) | −1.913 | [−2.113, −1.702] | 0.284 | −2.175 / −1.953 / −1.611 |
| **ResNet** | **A1 `E − S_prec`** (10 modes, matched $\mathrm{SNR}_T$ & $\mathrm{SNR}_P$ to `E`, $q<10^{-15}$) | **+0.116** | **[+0.013, +0.221]** | **0.242** | −0.074 / +0.389 / +0.034 |
| **ResNet** | **A2 `E − S_eqP`** (5 modes, matched $\mathrm{SNR}_P$ to `E`; relaxes $\mathrm{SNR}_T$/RMS) | **+2.837** | **[+2.610, +3.066]** | **0.600** | +2.344 / +3.504 / +2.662 |
| **ResNet** | **A2 `E − I_eqP`** (matched $\mathrm{SNR}_P$ to `E`; relaxes $\mathrm{SNR}_T$/RMS) | **+1.862** | **[+1.627, +2.105]** | **0.529** | +1.363 / +2.417 / +1.807 |
| **ResNet** | A3 `E − S_proj0` (diagnostic; breaks limb/precordial RMS) | −1.051 | [−1.206, −0.898] | 0.403 | −1.345 / −1.215 / −0.592 |
| **ResNet** | A3 `E − I_proj0` (diagnostic; breaks limb/precordial RMS) | −0.982 | [−1.173, −0.786] | 0.179 | −1.136 / −1.024 / −0.785 |
| **TCN** | Original `E − S` (5 modes, matched $\mathrm{SNR}_T$) | −1.319 | [−1.495, −1.149] | 0.500 | −0.789 / −1.783 / −1.385 |
| **TCN** | Original `E − I` (matched $\mathrm{SNR}_T$) | −1.248 | [−1.419, −1.080] | 0.417 | −0.828 / −1.661 / −1.256 |
| **TCN** | **A1 `E − S_prec`** (10 modes, matched $\mathrm{SNR}_T$ & $\mathrm{SNR}_P$ to `E`, $q<10^{-15}$) | **−0.171** | **[−0.220, −0.119]** | **0.069** | −0.096 / −0.231 / −0.186 |
| **TCN** | **A2 `E − S_eqP`** (5 modes, matched $\mathrm{SNR}_P$ to `E`; relaxes $\mathrm{SNR}_T$/RMS) | **+0.467** | **[+0.344, +0.592]** | **0.559** | +1.010 / +0.498 / −0.107 |
| **TCN** | **A2 `E − I_eqP`** (matched $\mathrm{SNR}_P$ to `E`; relaxes $\mathrm{SNR}_T$/RMS) | **+0.320** | **[+0.182, +0.461]** | **0.374** | +0.619 / +0.440 / −0.099 |
| **TCN** | A3 `E − S_proj0` (diagnostic; breaks limb/precordial RMS) | −1.065 | [−1.197, −0.930] | 0.273 | −0.804 / −1.349 / −1.040 |
| **TCN** | A3 `E − I_proj0` (diagnostic; breaks limb/precordial RMS) | −0.855 | [−0.995, −0.708] | 0.264 | −0.610 / −1.134 / −0.820 |

## 4. Scientific Takeaway (Strictly Qualified)

1. **A1 (precordial-only commuting sign flips)** tests cross-lead sign changes within V1–V6 while holding all original invariants and both total and projected SNR matched to `E` (`q < 1e-15`). It yields smaller contrasts: `+0.116 pp` for ResNet (mixed seed signs) and `−0.171 pp` for TCN (all three seeds negative). Because limb–limb signs are unchanged in A1, A1 does not partition the original `−1.613 / −1.319 pp` gap into additive causal shares.
2. **A2 (projected-SNR rescaling of the original controls)** reverses the mean contrasts to `+2.837 pp` for ResNet and `+0.467 pp` for TCN (with TCN seed 43 remaining negative at `−0.107 pp`), while necessarily altering total SNR, per-lead RMS, and spectral power. It therefore does not identify a single causal component, but establishes that **matching projected SNR alone also fails to yield identical robustness outcomes**.
3. Together, A1 and A2 show that **matching either total SNR or projected SNR alone still permits different robustness outcomes; reproducible ECG stress tests must specify perturbation structure alongside exposure quantities.**

---

## 5. Third-Architecture Replication: InceptionTime (3 Seeds, Post-Submission Verification)

To address reviewer concerns regarding narrow architectural scope (two compact models), we replicated the exact Phase-1 clean-only training protocol and 0-dB evaluation grid on a third, substantially stronger standard ECG architecture: **6-module 1D InceptionTime** ([`inceptiontime/train_and_eval.py`](inceptiontime/train_and_eval.py), [`inceptiontime/analyse_inceptiontime.py`](inceptiontime/analyse_inceptiontime.py)).

- **Topology:** 6 `InceptionModule1D` blocks (`457,605` parameters), 32 bottleneck/branch filters, parallel odd kernels `39 / 19 / 9` + `MaxPool1d(3)→1×1` branch (128 concatenated channels), residual shortcuts every 3 modules, global average pooling, linear `128→5` logits.
- **Protocol parity:** Exact frozen PTB-XL patient-disjoint splits (`train/val/test` SHA-256 verified against `overnight_supplements_v2/third_architecture/gate0_manifest.json`; test waveforms/labels verified bit-identical to `clean.npy`/`cohort.npz`), exact global training RMS divisor (`0.2254905872 mV`), deterministic FP32 CUDA, `AdamW(lr=1e-3, wd=1e-4)`, batch size `128`, `25` epochs, best clean-validation macro-AUROC checkpoint selection, seeds `17, 29, 43`, and the exact same 6 noise bases (`8128, 101, 202, 303, 404, 505`) and 2,000 shared patient-cluster bootstrap draws.

### InceptionTime Results at 0 dB ([`inceptiontime_results.json`](inceptiontime/inceptiontime_results.json))

- **Clean test macro-AUROC (%):** **`92.505 ± 0.221`** (`seed 17: 92.617`, `seed 29: 92.250`, `seed 43: 92.648`) — higher clean performance than both ResNet (`90.783%`) and TCN (`91.886%`).
- **0 dB `E` absolute macro-AUROC (%):** `82.168 ± 2.184`.
- **Classwise 0 dB `E − S` (pp):** NORM `−2.040`, MI `−2.172`, STTC `−3.297`, CD `−2.489`, HYP `−1.240` (**all 5 classes negative**).

| Contrast (InceptionTime, 0 dB) | Mean (pp) | 95% Patient CI (pp) | Seed SD (pp) | Individual Seeds (`17 / 29 / 43`) |
|---|---:|---|---:|---|
| **Original `E − S`** (5 modes, matched $\mathrm{SNR}_T$) | **−2.247** | **[−2.441, −2.040]** | **1.018** | −2.224 / −3.277 / −1.242 |
| **Original `E − I`** (matched $\mathrm{SNR}_T$) | **−2.272** | **[−2.472, −2.075]** | **0.637** | −2.036 / −2.992 / −1.786 |
| **A1 `E − S_prec`** (10 precordial modes, matched $\mathrm{SNR}_T$ & $\mathrm{SNR}_P$) | **−0.208** | **[−0.271, −0.142]** | **0.237** | −0.459 / +0.012 / −0.176 |
| **A2 `E − S_eqP`** (5 modes, matched $\mathrm{SNR}_P$; relaxes $\mathrm{SNR}_T$/RMS) | **+2.176** | **[+1.926, +2.413]** | **0.555** | +2.219 / +1.601 / +2.708 |
| **A2 `E − I_eqP`** (matched $\mathrm{SNR}_P$; relaxes $\mathrm{SNR}_T$/RMS) | **+1.350** | **[+1.143, +1.552]** | **0.120** | +1.488 / +1.284 / +1.277 |

Every core empirical pattern—negative 0-dB `E − S` across all seeds and all five diagnostic superclasses, sharp shrinkage under subspace-preserving precordial flips (A1), and mean reversal under projected-SNR rescaling (A2)—replicates directly on the stronger multi-scale InceptionTime architecture.
