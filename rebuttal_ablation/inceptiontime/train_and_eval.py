"""Third-architecture clean-only training and 0-dB evaluation: InceptionTime (3 seeds).

Strictly mirrors Phase-1 training/evaluation protocol (deterministic FP32 CUDA,
exact frozen PTB-XL patient-disjoint splits and global RMS scale divisor, AdamW
lr=1e-3, wd=1e-4, batch=128, 25 epochs, best clean-validation macro-AUROC checkpoint
with earliest-epoch tie-breaking, seeds 17/29/43), then evaluates on the exact frozen
0-dB E, I, S_00..S_04, A1 (10 precordial commuting sign flips), and A2 (projected-SNR
rescaled controls) across all 6 noise bases.

Runs in the CUDA PyTorch + NumPy environment (no sklearn dependency).
"""

from __future__ import annotations

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import hashlib
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

WORKSPACE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(WORKSPACE))

from phase1_ecg_robustness.src.lead_matrix import LEADS, get_lead_matrix

OUT_ROOT = WORKSPACE / "rebuttal_ablation" / "inceptiontime"
CKPT_DIR = OUT_ROOT / "checkpoints"
PRED_DIR = OUT_ROOT / "predictions"
TRAIN_SEEDS = (17, 29, 43)
NOISE_SEEDS = (8128, 101, 202, 303, 404, 505)
BATCH_SIZE = 128
EPOCHS = 25
LR = 1e-3
WEIGHT_DECAY = 1e-4


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


class InceptionModule1D(nn.Module):
    """Standard 1D Inception module (Fawaz et al. 2020 / tsai topology)."""

    def __init__(self, in_channels: int, nf: int = 32, ks: tuple[int, ...] = (39, 19, 9)):
        super().__init__()
        self.bottleneck = (
            nn.Conv1d(in_channels, nf, kernel_size=1, bias=False)
            if in_channels > 1
            else nn.Identity()
        )
        b_in = nf if in_channels > 1 else in_channels
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(b_in, nf, kernel_size=k, padding=k // 2, bias=False)
                for k in ks
            ]
        )
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.pool_conv = nn.Conv1d(in_channels, nf, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(nf * (len(ks) + 1))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xb = self.bottleneck(x)
        branches = [conv(xb) for conv in self.convs]
        branches.append(self.pool_conv(self.maxpool(x)))
        return self.act(self.bn(torch.cat(branches, dim=1)))


class InceptionTime1D(nn.Module):
    """Single 6-module InceptionTime network (32 filters/branch, kernels 39/19/9, residual every 3)."""

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        nf: int = 32,
        depth: int = 6,
        ks: tuple[int, ...] = (39, 19, 9),
    ):
        super().__init__()
        out_ch = nf * (len(ks) + 1)
        self.modules_list = nn.ModuleList(
            [InceptionModule1D(in_channels if d == 0 else out_ch, nf=nf, ks=ks) for d in range(depth)]
        )
        self.shortcuts = nn.ModuleList()
        for d in range(depth):
            if d % 3 == 2:
                ni = in_channels if d == 2 else out_ch
                if ni == out_ch:
                    self.shortcuts.append(nn.BatchNorm1d(out_ch))
                else:
                    self.shortcuts.append(
                        nn.Sequential(
                            nn.Conv1d(ni, out_ch, kernel_size=1, bias=False),
                            nn.BatchNorm1d(out_ch),
                        )
                    )
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(out_ch, num_classes)
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        for d, mod in enumerate(self.modules_list):
            x = mod(x)
            if d % 3 == 2:
                x = self.act(x + self.shortcuts[d // 3](res))
                res = x
        return self.classifier(self.pool(x).squeeze(-1))


def _init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Conv1d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


def exact_binary_auc_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Tie-exact ROC AUC matching sklearn.metrics.roc_auc_score to float64 precision."""
    order = np.argsort(scores, kind="stable")
    ordered_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1]
    pos = y_true[order].astype(np.float64)
    neg = 1.0 - pos
    p_grp = np.add.reduceat(pos, starts)
    n_grp = np.add.reduceat(neg, starts)
    denom = float(p_grp.sum() * n_grp.sum())
    if denom <= 0.0:
        return float("nan")
    num = float(np.sum(p_grp * (np.cumsum(n_grp) - 0.5 * n_grp)))
    return num / denom


def macro_auroc_np(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([exact_binary_auc_np(y[:, c], p[:, c]) for c in range(y.shape[1])]))


@torch.inference_mode()
def predict_probs(
    model: nn.Module, x_mv: np.ndarray, scale_mv: float, device: torch.device
) -> np.ndarray:
    model.eval()
    chunks = []
    for start in range(0, len(x_mv), BATCH_SIZE):
        batch = np.ascontiguousarray(x_mv[start : start + BATCH_SIZE], dtype=np.float32)
        tensor = torch.from_numpy(batch).to(device) / scale_mv
        chunks.append(torch.sigmoid(model(tensor)).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def build_precordial_sign_modes() -> list[dict]:
    modes = []
    for idx, neg_indices in enumerate(itertools.combinations(range(7, 12), 3)):
        s = np.ones(12, dtype=np.float32)
        for j in neg_indices:
            s[j] = -1.0
        modes.append({"mode": f"P_{idx:02d}", "sign_vector": s, "flipped_leads": [LEADS[j] for j in neg_indices]})
    return modes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 1-batch deterministic smoke test only")
    args = parser.parse_args()

    t_global = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float32)
    device = torch.device("cuda:0")

    if args.smoke:
        seed_everything(17)
        net = InceptionTime1D().to(device)
        n_params = sum(p.numel() for p in net.parameters())
        x = torch.randn(8, 12, 1000, device=device)
        y = torch.randint(0, 2, (8, 5), device=device).float()
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        loss = nn.BCEWithLogitsLoss()(net(x), y)
        loss.backward()
        opt.step()
        print(f"SMOKE PASSED: InceptionTime1D params={n_params:,}, loss={loss.item():.5f}", flush=True)
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load exact frozen splits & scale_mv from Phase-1 reference checkpoint
    ref_ckpt = torch.load(
        WORKSPACE / "phase1_ecg_robustness/results/checkpoints/full/resnet/seed_17.pt",
        map_location="cpu",
        weights_only=False,
    )
    train_idx = np.asarray(ref_ckpt["train_indices"], dtype=np.int64)
    val_idx = np.asarray(ref_ckpt["val_indices"], dtype=np.int64)
    test_idx = np.asarray(ref_ckpt["test_indices"], dtype=np.int64)
    scale_mv = float(ref_ckpt["scale_mv"])
    del ref_ckpt

    assert len(train_idx) == 17084 and len(val_idx) == 2146 and len(test_idx) == 2158
    assert abs(scale_mv - 0.2254905871835822) < 1e-12

    # Verify split SHA-256 matches gate0_manifest.json
    gate0 = json.loads(
        (WORKSPACE / "overnight_supplements_v2/third_architecture/gate0_manifest.json").read_text(encoding="utf-8")
    )
    assert array_sha256(train_idx) == gate0["planned_patient_split"]["split_sha256"]["train"]
    assert array_sha256(val_idx) == gate0["planned_patient_split"]["split_sha256"]["val"]
    assert array_sha256(test_idx) == gate0["planned_patient_split"]["split_sha256"]["test"]
    print("Split SHA-256 verification PASSED against gate0_manifest.json.", flush=True)

    # Load prepared PTB-XL signals and labels; verify test cohort bit-equality with frozen clean.npy
    signals_mmap = np.load(WORKSPACE / "phase1_ecg_robustness/data/processed/signals.npy", mmap_mode="r")
    labels_all = np.load(WORKSPACE / "phase1_ecg_robustness/data/processed/labels.npy", allow_pickle=False)
    clean_test = np.load(WORKSPACE / "methodology_supplement/results/test_inputs/full/clean.npy", allow_pickle=False)
    cohort = np.load(WORKSPACE / "methodology_supplement/results/test_inputs/full/cohort.npz", allow_pickle=False)
    assert np.array_equal(signals_mmap[test_idx], clean_test), "Test signals mismatch clean.npy!"
    assert np.array_equal(labels_all[test_idx], cohort["y"]), "Test labels mismatch cohort.npz!"
    print("Cohort waveform & label bit-equality verification PASSED.", flush=True)

    # Pre-scale train and val arrays in RAM (identical division by float scale_mv)
    train_x = np.ascontiguousarray(signals_mmap[train_idx], dtype=np.float32) / scale_mv
    train_y = np.ascontiguousarray(labels_all[train_idx], dtype=np.float32)
    val_x = np.ascontiguousarray(signals_mmap[val_idx], dtype=np.float32) / scale_mv
    val_y = np.ascontiguousarray(labels_all[val_idx], dtype=np.float32)
    del signals_mmap, labels_all

    train_ds = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
    val_ds = TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y))

    # 2. Train 3 clean-only InceptionTime models (seeds 17, 29, 43)
    trained_states = {}
    train_summary = {}
    for seed in TRAIN_SEEDS:
        t_s = time.perf_counter()
        seed_everything(seed)
        gen = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=gen, num_workers=0, pin_memory=True
        )
        val_loader = DataLoader(
            val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True
        )
        model = InceptionTime1D().to(device)
        n_params = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        criterion = nn.BCEWithLogitsLoss()

        best_val_auc = -math.inf
        best_epoch = None
        best_state = None
        epoch_log = []

        for epoch in range(1, EPOCHS + 1):
            model.train()
            tr_loss = 0.0
            for bx, by in train_loader:
                bx = bx.to(device, non_blocking=True)
                by = by.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(bx)
                loss = criterion(logits, by)
                assert torch.isfinite(loss), f"Non-finite loss seed={seed} epoch={epoch}"
                loss.backward()
                optimizer.step()
                tr_loss += float(loss.item()) * len(by)
            tr_loss /= len(train_ds)

            model.eval()
            val_probs = []
            val_loss = 0.0
            with torch.inference_mode():
                for bx, by in val_loader:
                    bx = bx.to(device, non_blocking=True)
                    by = by.to(device, non_blocking=True)
                    logits = model(bx)
                    val_loss += float(criterion(logits, by).item()) * len(by)
                    val_probs.append(torch.sigmoid(logits).cpu().numpy())
            val_loss /= len(val_ds)
            val_p = np.concatenate(val_probs, axis=0)
            val_auc = macro_auroc_np(val_y, val_p)
            epoch_log.append(
                {"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss, "val_macro_auroc": val_auc}
            )
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if epoch in (1, 5, 10, 15, 20, 25):
                print(
                    f"InceptionTime seed={seed} epoch={epoch:02d}/{EPOCHS} "
                    f"tr_loss={tr_loss:.4f} val_loss={val_loss:.4f} val_auroc={val_auc:.5f} "
                    f"(best={best_val_auc:.5f}@{best_epoch}) elapsed={time.perf_counter()-t_s:.1f}s",
                    flush=True,
                )

        ckpt_path = CKPT_DIR / f"inceptiontime__seed_{seed}.pt"
        torch.save(
            {
                "model_name": "inceptiontime",
                "model_kwargs": {"in_channels": 12, "num_classes": 5, "nf": 32, "depth": 6, "ks": [39, 19, 9]},
                "parameter_count": n_params,
                "seed": seed,
                "scale_mv": scale_mv,
                "best_epoch": best_epoch,
                "best_val_macro_auroc": best_val_auc,
                "model_state": best_state,
                "epoch_log": epoch_log,
            },
            ckpt_path,
        )
        model.load_state_dict(best_state)
        model.eval()
        trained_states[seed] = model
        train_summary[str(seed)] = {
            "parameter_count": n_params,
            "best_epoch": best_epoch,
            "best_val_macro_auroc": best_val_auc,
            "train_seconds": float(time.perf_counter() - t_s),
        }

    del train_x, train_y, val_x, val_y, train_ds, val_ds

    # 3. Deterministic 0-dB inference on Clean, E, I, S_00..S_04, A1 (10 modes), A2 (5 modes + I)
    print("\n=== Running 0-dB evaluation for all 3 InceptionTime checkpoints ===", flush=True)
    seed_everything(0)

    def eval_and_save(tag: str, arr_mv: np.ndarray) -> None:
        payload = {f"seed_{s}": predict_probs(trained_states[s], arr_mv, scale_mv, device) for s in TRAIN_SEEDS}
        np.savez(PRED_DIR / f"{tag}.npz", **payload)

    # Clean test
    eval_and_save("clean", clean_test)
    clean_p = np.load(PRED_DIR / "clean.npz", allow_pickle=False)
    clean_aucs = {str(s): macro_auroc_np(cohort["y"], clean_p[f"seed_{s}"]) * 100.0 for s in TRAIN_SEEDS}
    print("Clean test macro-AUROC (%):", {k: round(v, 3) for k, v in clean_aucs.items()}, flush=True)

    A = get_lead_matrix()
    P = A @ np.linalg.pinv(A, rcond=1e-12)
    sign_cfg = json.loads(
        (WORKSPACE / "signed_control_mechanism/inputs/sign_controls.json").read_text(encoding="utf-8")
    )
    orig_signs = {item["mode"]: np.asarray(item["sign_vector"], dtype=np.float32) for item in sign_cfg["controls"]}
    orig_modes = tuple(sorted(orig_signs.keys()))
    prec_modes = build_precordial_sign_modes()
    noise_dir = WORKSPACE / "methodology_supplement/results/test_inputs/full/noise"

    for n_seed in NOISE_SEEDS:
        t_n = time.perf_counter()
        base_e = np.load(noise_dir / f"standard__n{n_seed}__electrode__0db.npy", allow_pickle=False)
        base_i = np.load(noise_dir / f"standard__n{n_seed}__independent_rms__0db.npy", allow_pickle=False)

        be_f64 = base_e.astype(np.float64)
        p_be = np.einsum("ij,njt->nit", P, be_f64)
        norm_p_e = np.sqrt(np.sum(p_be * p_be, axis=(1, 2)))
        del be_f64, p_be

        # E and I
        eval_and_save(f"orig__E__n{n_seed}", clean_test + base_e)
        eval_and_save(f"orig__I__n{n_seed}", clean_test + base_i)

        # Original S_00..S_04
        for m in orig_modes:
            eval_and_save(f"orig__{m}__n{n_seed}", clean_test + (base_e * orig_signs[m][None, :, None]))

        # A1: 10 precordial commuting sign flips
        for pm in prec_modes:
            eval_and_save(
                f"prec_signed__{pm['mode']}__n{n_seed}",
                clean_test + (base_e * pm["sign_vector"][None, :, None]),
            )

        # A2: Projected-SNR rescaled I and S_00..S_04
        for cname, nf32 in [("I", base_i)] + [(m, base_e * orig_signs[m][None, :, None]) for m in orig_modes]:
            nf64 = nf32.astype(np.float64)
            p_n = np.einsum("ij,njt->nit", P, nf64)
            gain = norm_p_e / np.sqrt(np.sum(p_n * p_n, axis=(1, 2)))
            eval_and_save(f"eq_snrp__{cname}__n{n_seed}", clean_test + (nf64 * gain[:, None, None]).astype(np.float32))
            del nf64, p_n

        print(f"Completed 0-dB inference for noise_seed={n_seed} in {time.perf_counter()-t_n:.1f}s", flush=True)

    meta = {
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "architecture": "InceptionTime1D (6 modules, 32 filters/branch, kernels 39/19/9, residual every 3)",
        "scale_mv": scale_mv,
        "train_summary": train_summary,
        "clean_test_macro_auroc_pct": clean_aucs,
        "total_elapsed_seconds": float(time.perf_counter() - t_global),
    }
    (OUT_ROOT / "train_eval_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"ALL DONE in {meta['total_elapsed_seconds']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
