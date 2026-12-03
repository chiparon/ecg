"""Paired 2,000-draw patient-cluster bootstrap analysis for InceptionTime (0 dB).

Uses the exact frozen PTB-XL test cohort and 2,000 shared patient_draws.npy,
with multiprocessing across cells for fast exact computation.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from sklearn.metrics import roc_auc_score

WORKSPACE = Path(__file__).resolve().parent.parent.parent
OUT_ROOT = WORKSPACE / "rebuttal_ablation" / "inceptiontime"
PRED_DIR = OUT_ROOT / "predictions"
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
TRAIN_SEEDS = (17, 29, 43)
NOISE_SEEDS = (8128, 101, 202, 303, 404, 505)
ORIG_MODES = ("S_00", "S_01", "S_02", "S_03", "S_04")
PREC_MODES = tuple(f"P_{i:02d}" for i in range(10))


class _PreparedAUC:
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
        numerator = np.sum(positive * (np.cumsum(negative, axis=1) - 0.5 * negative), axis=1)
        result = np.full(len(weights), np.nan, dtype=np.float64)
        np.divide(numerator, denominator, out=result, where=denominator > 0)
        return result


_G_Y = None
_G_INV = None
_G_DRAWS = None


def _init_worker(y_path: str, draws_path: str) -> None:
    global _G_Y, _G_INV, _G_DRAWS
    c = np.load(y_path, allow_pickle=False)
    _G_Y = c["y"]
    _G_INV = c["patient_inverse"]
    _G_DRAWS = np.load(draws_path, allow_pickle=False)


def _eval_npz_file(task: tuple[str, str]) -> tuple[str, dict[int, np.ndarray]]:
    tag, path_str = task
    z = np.load(path_str, allow_pickle=False)
    out = {}
    unit = np.ones((1, len(_G_Y)), dtype=np.float64)
    for seed in TRAIN_SEEDS:
        p = z[f"seed_{seed}"]
        prepared = [_PreparedAUC(_G_Y[:, j], p[:, j]) for j in range(5)]
        res = np.empty((len(_G_DRAWS) + 1, 6), dtype=np.float64)
        for j, auc in enumerate(prepared, start=1):
            res[0, j] = auc.evaluate(unit)[0]
        for start in range(0, len(_G_DRAWS), 128):
            stop = min(start + 128, len(_G_DRAWS))
            w = _G_DRAWS[start:stop, _G_INV].astype(np.float64)
            for j, auc in enumerate(prepared, start=1):
                res[start + 1 : stop + 1, j] = auc.evaluate(w)
        res[:, 0] = res[:, 1:].mean(axis=1)
        out[seed] = res[:, 0]
    return tag, out


def summarize_contrast(
    aucs: dict[str, dict[int, np.ndarray]],
    other_prefix: str,
    other_conds: tuple[str, ...],
) -> dict:
    seed_curves = []
    mode_points = {c: [] for c in other_conds}
    for seed in TRAIN_SEEDS:
        noise_curves = []
        for ns in NOISE_SEEDS:
            e_vec = aucs[f"orig__E__n{ns}"][seed]
            m_vecs = []
            for c in other_conds:
                o_vec = aucs[f"{other_prefix}__{c}__n{ns}"][seed]
                m_vecs.append(e_vec - o_vec)
                mode_points[c].append(float(e_vec[0] - o_vec[0]))
            noise_curves.append(np.mean(m_vecs, axis=0))
        seed_curves.append(np.mean(noise_curves, axis=0))

    seed_curves = np.stack(seed_curves, axis=0)
    agg = np.mean(seed_curves, axis=0)
    seed_pts = [float(seed_curves[i, 0] * 100.0) for i in range(3)]
    boot = agg[1:]
    valid = ~np.isnan(boot)
    abs_seeds = [
        float(np.mean([aucs[f"{other_prefix}__{c}__n{ns}"][seed][0] for ns in NOISE_SEEDS for c in other_conds]) * 100.0)
        for seed in TRAIN_SEEDS
    ]
    return {
        "mean_pp": float(agg[0] * 100.0),
        "seed_sd_pp": float(np.std(seed_pts, ddof=1)),
        "ci_low_pp": float(np.percentile(boot[valid], 2.5) * 100.0),
        "ci_high_pp": float(np.percentile(boot[valid], 97.5) * 100.0),
        "n_invalid_draws": int((~valid).sum()),
        "seed_points_pp": dict(zip(map(str, TRAIN_SEEDS), seed_pts)),
        "other_abs_auroc_pct": float(np.mean(abs_seeds)),
        "other_abs_seed_sd_pct": float(np.std(abs_seeds, ddof=1)),
        "per_mode_pp": {c: float(np.mean(mode_points[c]) * 100.0) for c in other_conds},
    }


def classwise_diff(y: np.ndarray, other_prefix: str, other_conds: tuple[str, ...]) -> dict[str, float]:
    seed_diffs = []
    for seed in TRAIN_SEEDS:
        n_diffs = []
        for ns in NOISE_SEEDS:
            pe = np.load(PRED_DIR / f"orig__E__n{ns}.npz", allow_pickle=False)[f"seed_{seed}"]
            e_auc = np.array([roc_auc_score(y[:, c], pe[:, c]) for c in range(5)])
            o_aucs = []
            for cond in other_conds:
                po = np.load(PRED_DIR / f"{other_prefix}__{cond}__n{ns}.npz", allow_pickle=False)[f"seed_{seed}"]
                o_aucs.append([roc_auc_score(y[:, c], po[:, c]) for c in range(5)])
            n_diffs.append(e_auc - np.mean(o_aucs, axis=0))
        seed_diffs.append(np.mean(n_diffs, axis=0))
    mean_pp = np.mean(seed_diffs, axis=0) * 100.0
    return {CLASSES[c]: float(mean_pp[c]) for c in range(5)}


def main() -> None:
    t0 = time.perf_counter()
    cohort_path = WORKSPACE / "methodology_supplement/results/test_inputs/full/cohort.npz"
    draws_path = WORKSPACE / "methodology_supplement/results/test_inputs/full/patient_draws.npy"
    y = np.load(cohort_path, allow_pickle=False)["y"]

    tasks = [("clean", str(PRED_DIR / "clean.npz"))]
    for ns in NOISE_SEEDS:
        for c in ("E", "I", *ORIG_MODES):
            tasks.append((f"orig__{c}__n{ns}", str(PRED_DIR / f"orig__{c}__n{ns}.npz")))
        for c in PREC_MODES:
            tasks.append((f"prec_signed__{c}__n{ns}", str(PRED_DIR / f"prec_signed__{c}__n{ns}.npz")))
        for c in ("I", *ORIG_MODES):
            tasks.append((f"eq_snrp__{c}__n{ns}", str(PRED_DIR / f"eq_snrp__{c}__n{ns}.npz")))

    print(f"Running 2,000-draw patient-cluster bootstrap over {len(tasks)} files (6 workers)...", flush=True)
    aucs = {}
    with ProcessPoolExecutor(
        max_workers=6, initializer=_init_worker, initargs=(str(cohort_path), str(draws_path))
    ) as pool:
        for tag, res in pool.map(_eval_npz_file, tasks):
            aucs[tag] = res

    clean_pts = [float(aucs["clean"][s][0] * 100.0) for s in TRAIN_SEEDS]
    e_pts = [float(np.mean([aucs[f"orig__E__n{ns}"][s][0] for ns in NOISE_SEEDS]) * 100.0) for s in TRAIN_SEEDS]

    results = {
        "clean_abs_auroc_pct": float(np.mean(clean_pts)),
        "clean_abs_seed_sd_pct": float(np.std(clean_pts, ddof=1)),
        "clean_seed_points_pct": dict(zip(map(str, TRAIN_SEEDS), clean_pts)),
        "E_abs_auroc_pct": float(np.mean(e_pts)),
        "E_abs_seed_sd_pct": float(np.std(e_pts, ddof=1)),
        "orig_E_minus_S": summarize_contrast(aucs, "orig", ORIG_MODES),
        "orig_E_minus_I": summarize_contrast(aucs, "orig", ("I",)),
        "A1_E_minus_S_prec10": summarize_contrast(aucs, "prec_signed", PREC_MODES),
        "A2_E_minus_S_eqP": summarize_contrast(aucs, "eq_snrp", ORIG_MODES),
        "A2_E_minus_I_eqP": summarize_contrast(aucs, "eq_snrp", ("I",)),
    }
    results["orig_E_minus_S"]["classwise_pp"] = classwise_diff(y, "orig", ORIG_MODES)
    results["A1_E_minus_S_prec10"]["classwise_pp"] = classwise_diff(y, "prec_signed", PREC_MODES)
    results["A2_E_minus_S_eqP"]["classwise_pp"] = classwise_diff(y, "eq_snrp", ORIG_MODES)

    out_json = OUT_ROOT / "inceptiontime_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("\n=== INCEPTIONTIME (3 SEEDS, 0 dB) SUMMARY ===")
    print(f"  Clean abs AUROC: {results['clean_abs_auroc_pct']:.3f} +/- {results['clean_abs_seed_sd_pct']:.3f}%  { {k: round(v,3) for k,v in results['clean_seed_points_pct'].items()} }")
    print(f"  E 0dB abs AUROC: {results['E_abs_auroc_pct']:.3f} +/- {results['E_abs_seed_sd_pct']:.3f}%")
    for key in ("orig_E_minus_S", "orig_E_minus_I", "A1_E_minus_S_prec10", "A2_E_minus_S_eqP", "A2_E_minus_I_eqP"):
        r = results[key]
        print(
            f"  {key:20s}: {r['mean_pp']:+7.3f} pp | 95% CI [{r['ci_low_pp']:+7.3f}, {r['ci_high_pp']:+7.3f}] | "
            f"seed SD {r['seed_sd_pp']:.3f} | seeds { {k: round(v,3) for k,v in r['seed_points_pp'].items()} }"
        )
    print("  orig E-S classwise (pp):", {k: round(v, 3) for k, v in results["orig_E_minus_S"]["classwise_pp"].items()})
    print(f"\nElapsed: {time.perf_counter()-t0:.1f}s. Saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
