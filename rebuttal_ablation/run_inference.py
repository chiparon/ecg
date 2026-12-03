"""Isolated rebuttal ablation inference (zero training, deterministic FP32 CUDA).

Runs three complementary 0-dB mechanism ablations using the exact frozen
PTB-XL test cohort, cached noise bases, and six Phase-1 clean-only checkpoints:
  - A1 (prec_signed): Exhaustive 10 balanced precordial-only sign flips (limbs=+1, V1=+1,
    3 negatives in V2-V6). Commutes with projector P=AA+, preserving rank, eigenvalues,
    per-lead RMS, per-lead periodograms, total SNR=0 dB, AND projected SNR=0 dB (q=0).
  - A2 (eq_snrp): Rescales original I and S_00..S_04 per record so ||P N||_F == ||P N_E||_F,
    matching projected SNR to E (~0 dB) while retaining out-of-subspace noise Q N.
  - A3 (proj_only): Projects original I and S_00..S_04 onto P (removing Q N) and rescales
    each record to ||P N||_F == ||N_E||_F, matching both SNR_T=0 dB and SNR_P=0 dB with q=0.

Does NOT mutate any existing repository files. All outputs stay inside rebuttal_ablation/.
"""

from __future__ import annotations

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))

from phase1_ecg_robustness.src.lead_matrix import LEADS, get_lead_matrix
from phase1_ecg_robustness.src.models import build_model

OUT_ROOT = WORKSPACE / "rebuttal_ablation"
PRED_DIR = OUT_ROOT / "predictions"
NOISE_SEEDS = (8128, 101, 202, 303, 404, 505)
MODELS = ("resnet", "tcn")
TRAIN_SEEDS = (17, 29, 43)
BATCH_SIZE = 128


def set_deterministic_fp32() -> None:
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float32)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


@torch.inference_mode()
def predict_probs(
    model: torch.nn.Module, x: np.ndarray, scale_mv: float, device: torch.device
) -> np.ndarray:
    chunks = []
    for start in range(0, len(x), BATCH_SIZE):
        batch = np.ascontiguousarray(x[start : start + BATCH_SIZE], dtype=np.float32)
        tensor = torch.from_numpy(batch).to(device) / scale_mv
        chunks.append(torch.sigmoid(model(tensor)).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def build_precordial_sign_modes() -> list[dict]:
    """Exhaustive 10 balanced precordial-only sign flips (limbs=+1, V1=+1, 3 negs in V2..V6)."""
    A = get_lead_matrix()
    C = A @ A.T
    P = A @ np.linalg.pinv(A, rcond=1e-12)
    sv_ref = np.linalg.svd(A, compute_uv=False)
    eig_ref = np.linalg.eigvalsh(C)

    modes = []
    for idx, neg_indices in enumerate(itertools.combinations(range(7, 12), 3)):
        s = np.ones(12, dtype=np.int64)
        for j in neg_indices:
            s[j] = -1
        S = np.diag(s.astype(np.float64))
        SA = S @ A
        SC = S @ C @ S.T
        sv = np.linalg.svd(SA, compute_uv=False)
        eig = np.linalg.eigvalsh(SC)
        comm_err = float(np.linalg.norm(S @ P - P @ S, ord="fro"))
        sv_err = float(np.max(np.abs(sv - sv_ref)))
        eig_err = float(np.max(np.abs(eig - eig_ref)))
        diag_err = float(np.max(np.abs(np.diag(SC) - np.diag(C))))
        cov_rel_change = float(np.linalg.norm(SC - C, ord="fro") / np.linalg.norm(C, ord="fro"))
        off_sign_flips = int(np.sum(np.sign(SC) != np.sign(C)))
        rank = int(np.linalg.matrix_rank(SA))

        assert rank == 8, f"Rank changed: {rank}"
        assert comm_err < 1e-13, f"Does not commute with P: {comm_err}"
        assert sv_err < 1e-12, f"SV error: {sv_err}"
        assert eig_err < 1e-12, f"Eig error: {eig_err}"
        assert diag_err < 1e-12, f"Diag error: {diag_err}"
        assert cov_rel_change > 0.1, f"Cov unchanged: {cov_rel_change}"

        modes.append(
            {
                "mode": f"P_{idx:02d}",
                "sign_vector": s.tolist(),
                "flipped_leads": [LEADS[j] for j in neg_indices],
                "rank": rank,
                "commutator_fro": comm_err,
                "sv_max_err": sv_err,
                "eig_max_err": eig_err,
                "diag_max_err": diag_err,
                "cov_rel_change": cov_rel_change,
                "off_diag_sign_flips": off_sign_flips,
            }
        )
    assert len(modes) == 10
    return modes


def audit_residual_geometry(
    clean: np.ndarray,
    noisy: np.ndarray,
    P: np.ndarray,
    ref_noise_f32: np.ndarray | None = None,
    check_psd: bool = False,
) -> dict:
    """Float64 audit of actual post-addition float32 residual."""
    x = clean.astype(np.float64)
    r = noisy.astype(np.float64) - x
    px = np.einsum("ij,njt->nit", P, x)
    pr = np.einsum("ij,njt->nit", P, r)

    x_pow = np.sum(x * x, axis=(1, 2))
    r_pow = np.sum(r * r, axis=(1, 2))
    px_pow = np.sum(px * px, axis=(1, 2))
    pr_pow = np.sum(pr * pr, axis=(1, 2))
    qr_pow = np.maximum(r_pow - pr_pow, 0.0)

    snr_t = 10.0 * np.log10(x_pow / r_pow)
    snr_p = 10.0 * np.log10(px_pow / pr_pow)
    q_r = qr_pow / r_pow

    info = {
        "snr_t_mean_db": float(np.mean(snr_t)),
        "snr_t_min_db": float(np.min(snr_t)),
        "snr_t_max_db": float(np.max(snr_t)),
        "snr_p_mean_db": float(np.mean(snr_p)),
        "snr_p_min_db": float(np.min(snr_p)),
        "snr_p_max_db": float(np.max(snr_p)),
        "snr_p_max_abs_db": float(np.max(np.abs(snr_p))),
        "q_mean": float(np.mean(q_r)),
        "q_max": float(np.max(q_r)),
    }

    if ref_noise_f32 is not None:
        ref = ref_noise_f32.astype(np.float64)
        rms_r = np.sqrt(np.mean(r * r, axis=2))
        rms_ref = np.sqrt(np.mean(ref * ref, axis=2))
        info["max_lead_rms_rel_err"] = float(np.max(np.abs(rms_r - rms_ref) / rms_ref))
        if check_psd:
            # Peak-normalized per-lead one-sided periodogram max bin difference
            psd_r = np.abs(np.fft.rfft(r, axis=2)) ** 2
            psd_ref = np.abs(np.fft.rfft(ref, axis=2)) ** 2
            peak = np.max(psd_ref, axis=2, keepdims=True)
            info["max_lead_psd_err"] = float(np.max(np.abs(psd_r - psd_ref) / peak))
    return info


def main() -> None:
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA required"
    set_deterministic_fp32()
    device = torch.device("cuda:0")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen projector, clean signals, original sign controls, checkpoints
    A = get_lead_matrix()
    P = A @ np.linalg.pinv(A, rcond=1e-12)
    assert np.linalg.norm(P - P.T, "fro") < 1e-12
    assert np.linalg.norm(P @ P - P, "fro") < 1e-12
    assert np.linalg.matrix_rank(P) == 8
    assert np.linalg.norm((np.eye(12) - P) @ A, "fro") < 1e-12

    clean_path = WORKSPACE / "methodology_supplement/results/test_inputs/full/clean.npy"
    clean = np.load(clean_path, allow_pickle=False)
    assert clean.dtype == np.float32 and clean.shape == (2158, 12, 1000)

    sign_cfg = json.loads(
        (WORKSPACE / "signed_control_mechanism/inputs/sign_controls.json").read_text(encoding="utf-8")
    )
    orig_signs = {item["mode"]: np.asarray(item["sign_vector"], dtype=np.float32) for item in sign_cfg["controls"]}
    orig_modes = tuple(sorted(orig_signs.keys()))
    assert orig_modes == ("S_00", "S_01", "S_02", "S_03", "S_04")

    prec_modes = build_precordial_sign_modes()

    # Load all 6 checkpoints
    models = {}
    ckpt_dir = WORKSPACE / "methodology_supplement/results/test_inputs/full/checkpoints"
    for m_name in MODELS:
        for seed in TRAIN_SEEDS:
            ckpt_path = ckpt_dir / f"{m_name}__seed_{seed}.pt"
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            net = build_model(ckpt["model_name"], **ckpt["model_kwargs"])
            net.load_state_dict(ckpt["model_state"])
            net.to(device).eval()
            models[(m_name, seed)] = {
                "model": net,
                "scale_mv": float(ckpt["scale_mv"]),
            }

    # 2. Calibration Gate: verify exact reproduction of archived E (0 dB, noise 8128)
    print("=== Calibration Gate: verifying E (0 dB, noise 8128) against archived predictions ===", flush=True)
    noise_dir = WORKSPACE / "methodology_supplement/results/test_inputs/full/noise"
    base_e_8128 = np.load(noise_dir / "standard__n8128__electrode__0db.npy", allow_pickle=False)
    noisy_e_8128 = clean + base_e_8128
    cal_results = {}
    for (m_name, seed), state in models.items():
        p_new = predict_probs(state["model"], noisy_e_8128, state["scale_mv"], device)
        arch_path = (
            WORKSPACE
            / f"methodology_supplement/results/predictions/full/{m_name}/seed_{seed}/standard__n8128__electrode__snr0.npz"
        )
        p_arch = np.load(arch_path, allow_pickle=False)["p"]
        max_diff = float(np.max(np.abs(p_new - p_arch)))
        exact_eq = bool(np.array_equal(p_new, p_arch))
        cal_results[f"{m_name}__seed_{seed}"] = {"max_abs_diff": max_diff, "exact_equal": exact_eq}
        print(f"  {m_name} seed={seed}: max_abs_diff={max_diff:.3e}, exact_equal={exact_eq}", flush=True)
        assert max_diff < 1e-5, f"Calibration gate FAILED for {m_name} seed {seed}: {max_diff}"
    del base_e_8128, noisy_e_8128

    def run_all_models_and_save(family: str, cond: str, noise_seed: int, noisy_arr: np.ndarray) -> None:
        out_path = PRED_DIR / f"{family}__{cond}__n{noise_seed}.npz"
        payload = {}
        for (m_name, seed), state in models.items():
            payload[f"{m_name}__seed_{seed}"] = predict_probs(
                state["model"], noisy_arr, state["scale_mv"], device
            )
        np.savez(out_path, **payload)

    audit = {
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "calibration_gate": cal_results,
        "precordial_modes": prec_modes,
        "geometry_audits": {"prec_signed": {}, "eq_snrp": {}, "proj_only": {}},
    }

    # Precompute clean projected energy once in float64
    clean_f64 = clean.astype(np.float64)
    px_clean = np.einsum("ij,njt->nit", P, clean_f64)
    px_pow = np.sum(px_clean * px_clean, axis=(1, 2))
    del px_clean, clean_f64

    total_cases = len(NOISE_SEEDS) * (len(prec_modes) + 6 + 6)
    done_cases = 0

    for n_seed in NOISE_SEEDS:
        t_seed = time.perf_counter()
        base_e = np.load(noise_dir / f"standard__n{n_seed}__electrode__0db.npy", allow_pickle=False)
        base_i = np.load(noise_dir / f"standard__n{n_seed}__independent_rms__0db.npy", allow_pickle=False)
        assert base_e.dtype == np.float32 and base_i.dtype == np.float32

        # Reference norms in float64 for E
        be_f64 = base_e.astype(np.float64)
        p_be = np.einsum("ij,njt->nit", P, be_f64)
        norm_e_total = np.sqrt(np.sum(be_f64 * be_f64, axis=(1, 2)))
        norm_p_e = np.sqrt(np.sum(p_be * p_be, axis=(1, 2)))
        del be_f64, p_be

        # --- Family A1: prec_signed (10 canonical balanced precordial-only sign modes) ---
        for pm in prec_modes:
            mode = pm["mode"]
            signs = np.asarray(pm["sign_vector"], dtype=np.float32)
            noisy = clean + (base_e * signs[None, :, None])
            if n_seed == 8128:
                audit["geometry_audits"]["prec_signed"][mode] = audit_residual_geometry(
                    clean, noisy, P, ref_noise_f32=base_e, check_psd=True
                )
            run_all_models_and_save("prec_signed", mode, n_seed, noisy)
            done_cases += 1

        # --- Families A2 (eq_snrp) & A3 (proj_only) for I and S_00..S_04 ---
        orig_conds = [("I", base_i)] + [
            (m, base_e * orig_signs[m][None, :, None]) for m in orig_modes
        ]
        for cond_name, noise_f32 in orig_conds:
            n_f64 = noise_f32.astype(np.float64)
            p_n = np.einsum("ij,njt->nit", P, n_f64)
            norm_p_n = np.sqrt(np.sum(p_n * p_n, axis=(1, 2)))

            # A2: match projected noise norm ||P N||_F to ||P N_E||_F (keeps Q N)
            gain_eq = norm_p_e / norm_p_n
            noise_eq = (n_f64 * gain_eq[:, None, None]).astype(np.float32)
            noisy_eq = clean + noise_eq
            if n_seed == 8128:
                g_info = audit_residual_geometry(clean, noisy_eq, P)
                g_info["gain_mean"] = float(np.mean(gain_eq))
                g_info["gain_min"] = float(np.min(gain_eq))
                g_info["gain_max"] = float(np.max(gain_eq))
                audit["geometry_audits"]["eq_snrp"][cond_name] = g_info
            run_all_models_and_save("eq_snrp", cond_name, n_seed, noisy_eq)
            done_cases += 1

            # A3: project onto P (removes Q N) and rescale to ||N_E||_F (matches both SNR_T and SNR_P = 0 dB)
            gain_proj = norm_e_total / norm_p_n
            noise_proj = (p_n * gain_proj[:, None, None]).astype(np.float32)
            noisy_proj = clean + noise_proj
            if n_seed == 8128:
                g_info = audit_residual_geometry(clean, noisy_proj, P)
                g_info["gain_mean"] = float(np.mean(gain_proj))
                audit["geometry_audits"]["proj_only"][cond_name] = g_info
            run_all_models_and_save("proj_only", cond_name, n_seed, noisy_proj)
            done_cases += 1

            del n_f64, p_n, noise_eq, noisy_eq, noise_proj, noisy_proj

        print(
            f"Completed noise_seed={n_seed} ({done_cases}/{total_cases} cases) in {time.perf_counter()-t_seed:.1f}s",
            flush=True,
        )

    audit["elapsed_seconds"] = float(time.perf_counter() - t0)
    (OUT_ROOT / "inference_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"ALL DONE in {audit['elapsed_seconds']:.1f}s. Audit written to {OUT_ROOT / 'inference_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
