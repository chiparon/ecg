"""Paired patient-cluster bootstrap analysis for rebuttal ablations (base Python).

Uses the exact frozen cohort, 2,000 common patient-cluster draws, and archived
0-dB E/I/S predictions to compute paired contrasts for:
  - Baseline reproduction check (Original E-S, E-I at 0 dB)
  - A1 (prec_signed): 10 exhaustive balanced precordial-only sign flips (SNR_T=SNR_P=0 dB, q=0)
  - A2 (eq_snrp): Original I and S_00..S_04 rescaled to matched SNR_P=0 dB (retains Q N)
  - A3 (proj_only): Subspace-projected P N rescaled to SNR_T=SNR_P=0 dB (q=0)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

WORKSPACE = Path(__file__).resolve().parent.parent


class _PreparedAUC:
    """Verbatim tie-correct AUC evaluator from phase1_ecg_robustness.src.supplemental_statistics."""

    def __init__(self, y, scores):
        y, scores = np.asarray(y), np.asarray(scores)
        self.order = np.argsort(scores, kind="stable")
        ordered = scores[self.order]
        self.starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
        self.positive = y[self.order].astype(np.float64)
        self.negative = 1.0 - self.positive

    def evaluate(self, weights):
        ordered = weights[:, self.order]
        positive = np.add.reduceat(ordered * self.positive, self.starts, axis=1)
        negative = np.add.reduceat(ordered * self.negative, self.starts, axis=1)
        denominator = positive.sum(axis=1) * negative.sum(axis=1)
        numerator = np.sum(
            positive * (np.cumsum(negative, axis=1) - 0.5 * negative), axis=1
        )
        result = np.full(len(weights), np.nan, dtype=np.float64)
        np.divide(numerator, denominator, out=result, where=denominator > 0)
        return result


def cluster_auc_distribution(y, p, patient_inverse, multiplicities, batch_size=128):
    y, p = np.asarray(y), np.asarray(p)
    inverse = np.asarray(patient_inverse)
    multiplicities = np.asarray(multiplicities)
    prepared = [_PreparedAUC(y[:, j], p[:, j]) for j in range(y.shape[1])]
    result = np.empty((len(multiplicities) + 1, y.shape[1] + 1))
    unit = np.ones((1, len(y)), dtype=np.float64)
    for j, auc in enumerate(prepared, start=1):
        result[0, j] = auc.evaluate(unit)[0]
    for start in range(0, len(multiplicities), batch_size):
        stop = min(start + batch_size, len(multiplicities))
        weights = multiplicities[start:stop, inverse].astype(np.float64)
        for j, auc in enumerate(prepared, start=1):
            result[start + 1 : stop + 1, j] = auc.evaluate(weights)
    result[:, 0] = result[:, 1:].mean(axis=1)
    return result

OUT_ROOT = WORKSPACE / "rebuttal_ablation"
PRED_DIR = OUT_ROOT / "predictions"
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
MODELS = ("resnet", "tcn")
TRAIN_SEEDS = (17, 29, 43)
NOISE_SEEDS = (8128, 101, 202, 303, 404, 505)
ORIG_MODES = ("S_00", "S_01", "S_02", "S_03", "S_04")
PREC_MODES = tuple(f"P_{i:02d}" for i in range(10))


def load_archived_0db(idx_df: pd.DataFrame) -> dict[tuple[str, int, str, int], np.ndarray]:
    sub = idx_df[idx_df["snr"] == 0]
    out = {}
    for _, r in sub.iterrows():
        cond = str(r["condition"])
        if cond not in ("E", "I", *ORIG_MODES):
            continue
        p = np.load(WORKSPACE / r["prediction_path"], allow_pickle=False)["p"]
        out[(str(r["model"]), int(r["seed"]), cond, int(r["noise_seed"]))] = p
    return out


def compute_draw_aucs(
    probs_dict: dict[tuple[str, int, str, int], np.ndarray],
    y: np.ndarray,
    patient_inverse: np.ndarray,
    draws: np.ndarray,
) -> dict[tuple[str, int, str, int], np.ndarray]:
    """Return array of shape (n_draws + 1,) with index 0 = full-cohort point estimate."""
    out = {}
    for key, p in probs_dict.items():
        # cluster_auc_distribution returns shape (n_draws + 1, 6): col 0 is macro_auroc, cols 1..5 are classes?
        # Wait: let's verify col 0 is macro_auroc directly.
        dist = cluster_auc_distribution(y, p, patient_inverse, draws, batch_size=64)
        out[key] = dist[:, 0]
    return out


def summarize_paired_contrast(
    e_aucs: dict,
    other_aucs: dict,
    model: str,
    other_conds: tuple[str, ...],
) -> dict:
    """Compute E - mean(other_conds) in percentage points (pp) following exact paper aggregation."""
    # Inside each draw, seed, noise: diff = E - mean_m(other_m)
    seed_curves = []
    mode_point_diffs = {c: [] for c in other_conds}
    for seed in TRAIN_SEEDS:
        noise_curves = []
        for n_seed in NOISE_SEEDS:
            e_vec = e_aucs[(model, seed, "E", n_seed)]
            mode_vecs = []
            for c in other_conds:
                o_vec = other_aucs[(model, seed, c, n_seed)]
                mode_vecs.append(e_vec - o_vec)
                mode_point_diffs[c].append(float(e_vec[0] - o_vec[0]))
            noise_curves.append(np.mean(mode_vecs, axis=0))
        seed_curves.append(np.mean(noise_curves, axis=0))

    seed_curves = np.stack(seed_curves, axis=0)  # (3, n_draws + 1)
    agg = np.mean(seed_curves, axis=0)  # (n_draws + 1,)
    point_pp = float(agg[0] * 100.0)
    seed_points_pp = [float(seed_curves[i, 0] * 100.0) for i in range(len(TRAIN_SEEDS))]
    seed_sd_pp = float(np.std(seed_points_pp, ddof=1))
    boot_draws = agg[1:]
    valid = ~np.isnan(boot_draws)
    ci_low_pp = float(np.percentile(boot_draws[valid], 2.5) * 100.0)
    ci_high_pp = float(np.percentile(boot_draws[valid], 97.5) * 100.0)

    # Absolute AUROC (%) of other_conds
    abs_seeds = []
    for seed in TRAIN_SEEDS:
        vals = [
            float(other_aucs[(model, seed, c, n_seed)][0])
            for n_seed in NOISE_SEEDS
            for c in other_conds
        ]
        abs_seeds.append(np.mean(vals) * 100.0)

    per_mode_pp = {c: float(np.mean(mode_point_diffs[c]) * 100.0) for c in other_conds}
    return {
        "mean_pp": point_pp,
        "seed_sd_pp": seed_sd_pp,
        "ci_low_pp": ci_low_pp,
        "ci_high_pp": ci_high_pp,
        "n_invalid_draws": int((~valid).sum()),
        "seed_points_pp": dict(zip(map(str, TRAIN_SEEDS), seed_points_pp)),
        "other_abs_auroc_pct": float(np.mean(abs_seeds)),
        "other_abs_seed_sd_pct": float(np.std(abs_seeds, ddof=1)),
        "per_mode_pp": per_mode_pp,
    }


def classwise_diff_pp(
    e_probs: dict, other_probs: dict, y: np.ndarray, model: str, other_conds: tuple[str, ...]
) -> dict[str, float]:
    seed_diffs = []
    for seed in TRAIN_SEEDS:
        noise_diffs = []
        for n_seed in NOISE_SEEDS:
            e_auc = np.array([roc_auc_score(y[:, c], e_probs[(model, seed, "E", n_seed)][:, c]) for c in range(5)])
            m_aucs = []
            for cond in other_conds:
                p = other_probs[(model, seed, cond, n_seed)]
                m_aucs.append([roc_auc_score(y[:, c], p[:, c]) for c in range(5)])
            noise_diffs.append(e_auc - np.mean(m_aucs, axis=0))
        seed_diffs.append(np.mean(noise_diffs, axis=0))
    mean_pp = np.mean(seed_diffs, axis=0) * 100.0
    return {CLASSES[c]: float(mean_pp[c]) for c in range(5)}


def main() -> None:
    t0 = time.perf_counter()
    cohort = np.load(WORKSPACE / "methodology_supplement/results/test_inputs/full/cohort.npz", allow_pickle=False)
    y = cohort["y"]
    patient_inverse = cohort["patient_inverse"]
    draws = np.load(WORKSPACE / "methodology_supplement/results/test_inputs/full/patient_draws.npy", allow_pickle=False)
    assert draws.shape == (2000, 1877)

    idx_df = pd.read_csv(WORKSPACE / "signed_control_mechanism/tables/full/prediction_index.csv")
    arch_probs = load_archived_0db(idx_df)

    # Load new ablation predictions
    new_probs = {"prec_signed": {}, "eq_snrp": {}, "proj_only": {}}
    for n_seed in NOISE_SEEDS:
        for mode in PREC_MODES:
            d = np.load(PRED_DIR / f"prec_signed__{mode}__n{n_seed}.npz", allow_pickle=False)
            for m in MODELS:
                for seed in TRAIN_SEEDS:
                    new_probs["prec_signed"][(m, seed, mode, n_seed)] = d[f"{m}__seed_{seed}"]
        for fam in ("eq_snrp", "proj_only"):
            for cond in ("I", *ORIG_MODES):
                d = np.load(PRED_DIR / f"{fam}__{cond}__n{n_seed}.npz", allow_pickle=False)
                for m in MODELS:
                    for seed in TRAIN_SEEDS:
                        new_probs[fam][(m, seed, cond, n_seed)] = d[f"{m}__seed_{seed}"]

    print("Computing patient-cluster bootstrap distributions (2,000 draws)...", flush=True)
    arch_aucs = compute_draw_aucs(arch_probs, y, patient_inverse, draws)
    prec_aucs = compute_draw_aucs(new_probs["prec_signed"], y, patient_inverse, draws)
    eq_aucs = compute_draw_aucs(new_probs["eq_snrp"], y, patient_inverse, draws)
    proj_aucs = compute_draw_aucs(new_probs["proj_only"], y, patient_inverse, draws)

    results = {}
    for m in MODELS:
        res_m = {
            "orig_E_minus_S": summarize_paired_contrast(arch_aucs, arch_aucs, m, ORIG_MODES),
            "orig_E_minus_I": summarize_paired_contrast(arch_aucs, arch_aucs, m, ("I",)),
            "A1_E_minus_S_prec10": summarize_paired_contrast(arch_aucs, prec_aucs, m, PREC_MODES),
            "A2_E_minus_S_eqP": summarize_paired_contrast(arch_aucs, eq_aucs, m, ORIG_MODES),
            "A2_E_minus_I_eqP": summarize_paired_contrast(arch_aucs, eq_aucs, m, ("I",)),
            "A3_E_minus_S_proj0": summarize_paired_contrast(arch_aucs, proj_aucs, m, ORIG_MODES),
            "A3_E_minus_I_proj0": summarize_paired_contrast(arch_aucs, proj_aucs, m, ("I",)),
        }
        # Add classwise diffs
        res_m["orig_E_minus_S"]["classwise_pp"] = classwise_diff_pp(arch_probs, arch_probs, y, m, ORIG_MODES)
        res_m["A1_E_minus_S_prec10"]["classwise_pp"] = classwise_diff_pp(arch_probs, new_probs["prec_signed"], y, m, PREC_MODES)
        res_m["A2_E_minus_S_eqP"]["classwise_pp"] = classwise_diff_pp(arch_probs, new_probs["eq_snrp"], y, m, ORIG_MODES)
        res_m["A2_E_minus_I_eqP"]["classwise_pp"] = classwise_diff_pp(arch_probs, new_probs["eq_snrp"], y, m, ("I",))
        res_m["A3_E_minus_S_proj0"]["classwise_pp"] = classwise_diff_pp(arch_probs, new_probs["proj_only"], y, m, ORIG_MODES)
        res_m["A3_E_minus_I_proj0"]["classwise_pp"] = classwise_diff_pp(arch_probs, new_probs["proj_only"], y, m, ("I",))

        # Check E absolute AUROC
        e_abs = [
            np.mean([float(arch_aucs[(m, s, "E", n)][0]) for n in NOISE_SEEDS]) * 100.0
            for s in TRAIN_SEEDS
        ]
        res_m["E_abs_auroc_pct"] = float(np.mean(e_abs))
        res_m["E_abs_seed_sd_pct"] = float(np.std(e_abs, ddof=1))
        results[m] = res_m

    # Verify baseline reproduction matches published numbers exactly
    assert abs(results["resnet"]["orig_E_minus_S"]["mean_pp"] - (-1.613)) < 0.001
    assert abs(results["tcn"]["orig_E_minus_S"]["mean_pp"] - (-1.319)) < 0.001
    assert abs(results["resnet"]["orig_E_minus_I"]["mean_pp"] - (-1.913)) < 0.001
    assert abs(results["tcn"]["orig_E_minus_I"]["mean_pp"] - (-1.248)) < 0.001

    out_json = OUT_ROOT / "ablation_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Print clean summary table
    print("\n=== REBUTTAL ABLATION SUMMARY (0 dB, paired macro-AUROC diffs in pp) ===")
    for m in MODELS:
        print(f"\n--- {m.upper()} (E abs AUROC = {results[m]['E_abs_auroc_pct']:.3f} +/- {results[m]['E_abs_seed_sd_pct']:.3f}%) ---")
        for key in (
            "orig_E_minus_S",
            "orig_E_minus_I",
            "A1_E_minus_S_prec10",
            "A2_E_minus_S_eqP",
            "A2_E_minus_I_eqP",
            "A3_E_minus_S_proj0",
            "A3_E_minus_I_proj0",
        ):
            r = results[m][key]
            print(
                f"  {key:22s}: {r['mean_pp']:+7.3f} pp | 95% CI [{r['ci_low_pp']:+7.3f}, {r['ci_high_pp']:+7.3f}] | "
                f"seed SD {r['seed_sd_pp']:.3f} | seeds { {k: round(v,3) for k,v in r['seed_points_pp'].items()} }"
            )
            if len(r["per_mode_pp"]) > 1:
                vals = list(r["per_mode_pp"].values())
                print(f"      mode range: [{min(vals):+.3f}, {max(vals):+.3f}] pp | modes: { {k: round(v,3) for k,v in r['per_mode_pp'].items()} }")
    print(f"\nElapsed: {time.perf_counter()-t0:.1f}s. Saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
