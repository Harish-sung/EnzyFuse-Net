#!/usr/bin/env python3
"""
EnzyFuse-Net V5 — 12K Reviewer-Proof Statistical Audit (Colab Fast Cell)
========================================================================
Reuses the cached 12,000-protein Swiss-Prot CSV, CD-HIT <40% clusters, and
pre-extracted ESM-2 embeddings in `enzyfuse_journal_cache/` (~45s on T4 GPU) to
compute every reviewer-requested statistical verification:

1. 5-Seed Stability (Seeds 42-46) + 95% Wilson CI (Dual-Branch vs. GELU vs. SupCon)
2. Per-Class Precision, Recall, F1-Score, and OvR ROC-AUC on <40% Test (N=1,725)
3. Exact Paired McNemar Chi-Square Tests WITH Discordant Counts (n01, n10)
   against Standalone GELU, Standalone SupCon (CLEAN), and 20-D AAC Random Forest
4. Fusion Parameter Sensitivity Sweep over alpha (weight) and gamma (temperature)

Exports:
- audit_12k_5seed_summary.csv
- audit_12k_per_class.csv
- audit_12k_mcnemar_discordant.csv
- audit_12k_alpha_gamma_sensitivity.csv
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Constants (matching enzyfuse_journal_upgrade.py)
# ---------------------------------------------------------------------------
SEEDS = [42, 43, 44, 45, 46]
SPLIT_SEED = 42
NUM_CLASSES = 8
BATCH_SIZE = 32
EPOCHS = 40
LR = 1e-3
WEIGHT_DECAY = 1e-3
LABEL_SMOOTHING = 0.05
SUPCON_TAU = 0.1
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"

EC_CLASS_NAMES = {
    0: "EC 1: Oxidoreductases",
    1: "EC 2: Transferases",
    2: "EC 3: Hydrolases",
    3: "EC 4: Lyases",
    4: "EC 5: Isomerases",
    5: "EC 6: Ligases",
    6: "EC 7: Translocases",
    7: "Non-Enzyme (Control)",
}

BACKBONE_FILES = [
    ("ESM-2 8M", "emb_esm2_8m.npy"),
    ("ESM-2 35M", "emb_esm2_35m.npy"),
    ("ESM-2 150M", "emb_esm2_150m.npy"),
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Reconstruct Exact CD-HIT <40% Split from Cached .clstr
# ---------------------------------------------------------------------------
def load_cached_cdhit40_split(csv_path: Path, work_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    clstr_path = work_dir / "cdhit40.fasta.clstr"
    if not clstr_path.exists():
        raise FileNotFoundError(
            f"Missing {clstr_path}. Run `enzyfuse_journal_upgrade.py` first."
        )

    acc_to_cid: Dict[str, int] = {}
    cid = -1
    with clstr_path.open() as f:
        for line in f:
            if line.startswith(">Cluster"):
                cid = int(line.split()[1])
            elif ">" in line:
                acc = line.split(">")[1].split("...")[0].strip()
                acc_to_cid[acc] = cid

    df["cluster_id"] = df["accession"].astype(str).map(acc_to_cid).fillna(-1).astype(int)
    rng = np.random.default_rng(SPLIT_SEED)
    meta = [
        (int(c), int(g["label"].mode().iloc[0]), len(g))
        for c, g in df.groupby("cluster_id")
    ]
    rng.shuffle(meta)

    targets = {"train": 0.70, "val": 0.15, "test": 0.15}
    totals = df["label"].value_counts().to_dict()
    counts = {k: {"train": 0, "val": 0, "test": 0} for k in totals}
    cmap: Dict[int, str] = {}

    for c, lbl, sz in meta:
        deficits = {
            sp: targets[sp] * totals[lbl] - counts[lbl][sp]
            for sp in ("train", "val", "test")
        }
        chosen = max(deficits, key=deficits.get)
        cmap[c] = chosen
        counts[lbl][chosen] += sz

    df["split"] = df["cluster_id"].map(cmap)
    print(f"[Split] Reconstructed exact CD-HIT <40% split: {df['split'].value_counts().to_dict()}")
    return df


# ---------------------------------------------------------------------------
# Model Heads (identical to EnzyFuse-Net V5)
# ---------------------------------------------------------------------------
class DiscriminativeGELUHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SupConProjectionHead(nn.Module):
    def __init__(self, in_dim: int, proj_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class SupervisedContrastiveLoss(nn.Module):
    def __init__(self, tau: float = SUPCON_TAU):
        super().__init__()
        self.tau = tau

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        sim = torch.matmul(z, z.T) / self.tau
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        n = labels.size(0)
        eye = torch.eye(n, device=z.device, dtype=torch.bool)
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
        exp_sim = torch.exp(sim) * (~eye).float()
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)
        pos_cnt = pos_mask.sum(dim=1)
        valid = pos_cnt > 0
        if not valid.any():
            return torch.tensor(0.0, device=z.device, requires_grad=True)
        mean_log_pos = (pos_mask.float() * log_prob).sum(dim=1)[valid] / pos_cnt[valid].float()
        return -mean_log_pos.mean()


def fit_and_eval_seed(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    seed: int,
    device: torch.device,
) -> Dict[str, object]:
    set_seed(seed)
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + 1e-6
    X_tr = ((X_train - mean) / std).astype(np.float32)
    X_va = ((X_val - mean) / std).astype(np.float32)
    X_te = ((X_test - mean) / std).astype(np.float32)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_train).long()),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    X_tr_t = torch.from_numpy(X_tr).to(device)
    X_va_t = torch.from_numpy(X_va).to(device)
    X_te_t = torch.from_numpy(X_te).to(device)

    # Branch 4A: GELU
    gelu = DiscriminativeGELUHead(X_tr.shape[1]).to(device)
    opt_a = torch.optim.AdamW(gelu.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sch_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=EPOCHS)
    crit_a = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    best_acc, best_state = -1.0, None
    for _ in range(EPOCHS):
        gelu.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt_a.zero_grad()
            crit_a(gelu(xb), yb).backward()
            opt_a.step()
        sch_a.step()
        gelu.eval()
        with torch.no_grad():
            acc = accuracy_score(y_val, gelu(X_va_t).argmax(dim=-1).cpu().numpy())
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.cpu().clone() for k, v in gelu.state_dict().items()}
    gelu.load_state_dict(best_state)
    gelu.eval()

    # Branch 4B: SupCon
    supcon = SupConProjectionHead(X_tr.shape[1]).to(device)
    opt_b = torch.optim.AdamW(supcon.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=EPOCHS)
    crit_b = SupervisedContrastiveLoss(SUPCON_TAU)
    for _ in range(EPOCHS):
        supcon.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt_b.zero_grad()
            crit_b(supcon(xb), yb).backward()
            opt_b.step()
        sch_b.step()
    supcon.eval()

    with torch.no_grad():
        z_tr = supcon(X_tr_t).cpu().numpy()
        z_va = supcon(X_va_t).cpu().numpy()
        z_te = supcon(X_te_t).cpu().numpy()
        p_gelu_va = F.softmax(gelu(X_va_t), dim=-1).cpu().numpy()
        p_gelu_te = F.softmax(gelu(X_te_t), dim=-1).cpu().numpy()

    centroids = np.zeros((NUM_CLASSES, z_tr.shape[1]), dtype=np.float32)
    for k in range(NUM_CLASSES):
        m = y_train == k
        c = z_tr[m].mean(axis=0)
        centroids[k] = c / (np.linalg.norm(c) + 1e-12)

    def sc_probs(z: np.ndarray) -> np.ndarray:
        logits = (z @ centroids.T) / SUPCON_TAU
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    p_sc_va = sc_probs(z_va)
    p_sc_te = sc_probs(z_te)

    best_fuse, best_gamma, best_alpha = -1.0, 1.0, 0.45
    for gamma in (0.35, 0.5, 0.75, 1.0, 1.25):
        p_cal = np.power(np.clip(p_sc_va, 1e-12, 1.0), gamma)
        p_cal /= p_cal.sum(axis=1, keepdims=True)
        for alpha in np.arange(0.10, 0.91, 0.05):
            pf = (1.0 - alpha) * p_gelu_va + alpha * p_cal
            acc = accuracy_score(y_val, pf.argmax(axis=1))
            if acc > best_fuse:
                best_fuse, best_gamma, best_alpha = acc, float(gamma), float(round(alpha, 2))

    p_sc_te_cal = np.power(np.clip(p_sc_te, 1e-12, 1.0), best_gamma)
    p_sc_te_cal /= p_sc_te_cal.sum(axis=1, keepdims=True)
    p_dual_te = (1.0 - best_alpha) * p_gelu_te + best_alpha * p_sc_te_cal

    return {
        "p_gelu_va": p_gelu_va,
        "p_sc_va": p_sc_va,
        "p_gelu_te": p_gelu_te,
        "p_sc_te": p_sc_te,
        "p_dual_te": p_dual_te,
        "alpha": best_alpha,
        "gamma": best_gamma,
    }


# ---------------------------------------------------------------------------
# Statistical Helpers (Wilson 95% CI, Paired McNemar with Discordant Counts)
# ---------------------------------------------------------------------------
def wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    z = 1.96
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round((center - half) * 100.0, 2), round((center + half) * 100.0, 2)


def mcnemar_exact_stats(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, object]:
    """
    n10: A correct, B wrong
    n01: A wrong, B correct
    Continuity-corrected chi2 = (|n10 - n01| - 1)^2 / (n10 + n01)
    """
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n11 = int(np.sum(a_ok & b_ok))
    n10 = int(np.sum(a_ok & (~b_ok)))
    n01 = int(np.sum((~a_ok) & b_ok))
    n00 = int(np.sum((~a_ok) & (~b_ok)))
    denom = n10 + n01
    if denom == 0:
        stat, pval = 0.0, 1.0
    else:
        stat = ((abs(n10 - n01) - 1.0) ** 2) / denom if abs(n10 - n01) > 0 else 0.0
        pval = float(chi2.sf(stat, df=1))
    return {
        "both_correct_n11": n11,
        "modelA_only_n10": n10,
        "modelB_only_n01": n01,
        "both_wrong_n00": n00,
        "mcnemar_chi2": round(stat, 4),
        "p_value": f"{pval:.3e}",
    }


def compute_aac_features(sequences: List[str]) -> np.ndarray:
    feats = np.zeros((len(sequences), 20), dtype=np.float32)
    for i, seq in enumerate(sequences):
        L = max(len(seq), 1)
        for j, aa in enumerate(AA_ORDER):
            feats[i, j] = seq.count(aa) / L
    return feats


# ---------------------------------------------------------------------------
# Main Audit
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="12K EnzyFuse-Net V5 Statistical Audit")
    parser.add_argument("--csv", type=Path, default=Path("uniprot_enzyfuse_benchmark_accessions.csv"))
    parser.add_argument("--work-dir", type=Path, default=Path("enzyfuse_journal_cache"))
    args, _ = parser.parse_known_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Audit] Device: {device}")

    df = load_cached_cdhit40_split(args.csv, args.work_dir)
    train_idx = df.index[df["split"] == "train"].to_numpy()
    val_idx = df.index[df["split"] == "val"].to_numpy()
    test_idx = df.index[df["split"] == "test"].to_numpy()
    y_train = df.loc[train_idx, "label"].to_numpy()
    y_val = df.loc[val_idx, "label"].to_numpy()
    y_test = df.loc[test_idx, "label"].to_numpy()
    n_test = len(y_test)

    # Fast 20-D AAC Random Forest baseline on the exact same 12K <40% split
    aac = compute_aac_features(df["sequence"].tolist())
    rf_aac = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf_aac.fit(aac[train_idx], y_train)
    pred_aac = rf_aac.predict(aac[test_idx])
    print(f"[Baseline] 20-D AAC RF on 12K <40% Test: Acc={accuracy_score(y_test, pred_aac)*100:.2f}%")

    summary_rows = []
    per_class_rows = []
    mcnemar_rows = []
    sens_rows = []

    for bb_name, npy_name in BACKBONE_FILES:
        npy_path = args.work_dir / npy_name
        if not npy_path.exists():
            print(f"[Skip] {npy_path} not found.")
            continue

        embs = np.load(npy_path)
        print(f"\n{'='*72}\n5-SEED AUDIT: {bb_name} (dim={embs.shape[1]}, N_test={n_test})\n{'='*72}")

        metrics_by_branch = {
            "Dual-Branch V5": {"acc": [], "mf1": [], "mcc": [], "auc": []},
            "GELU Only": {"acc": [], "mf1": [], "mcc": [], "auc": []},
            "SupCon Only": {"acc": [], "mf1": [], "mcc": [], "auc": []},
        }

        seed42_out = None
        for sd in SEEDS:
            out = fit_and_eval_seed(
                embs[train_idx], y_train, embs[val_idx], y_val, embs[test_idx], sd, device
            )
            if sd == 42:
                seed42_out = out

            for bname, probs in [
                ("Dual-Branch V5", out["p_dual_te"]),
                ("GELU Only", out["p_gelu_te"]),
                ("SupCon Only", out["p_sc_te"]),
            ]:
                preds = probs.argmax(axis=1)
                metrics_by_branch[bname]["acc"].append(accuracy_score(y_test, preds) * 100.0)
                metrics_by_branch[bname]["mf1"].append(f1_score(y_test, preds, average="macro") * 100.0)
                metrics_by_branch[bname]["mcc"].append(matthews_corrcoef(y_test, preds))
                metrics_by_branch[bname]["auc"].append(
                    roc_auc_score(y_test, probs, multi_class="ovr", average="macro") * 100.0
                )

        # 1. 5-Seed Summary + Wilson 95% CI (Seed 42)
        for bname, m in metrics_by_branch.items():
            s42_probs = (
                seed42_out["p_dual_te"]
                if bname == "Dual-Branch V5"
                else (seed42_out["p_gelu_te"] if bname == "GELU Only" else seed42_out["p_sc_te"])
            )
            s42_tp = int(np.sum(s42_probs.argmax(axis=1) == y_test))
            ci_lo, ci_hi = wilson_ci_95(s42_tp, n_test)
            summary_rows.append(
                {
                    "backbone": bb_name,
                    "branch": bname,
                    "acc_mean_pct": round(float(np.mean(m["acc"])), 2),
                    "acc_sd_pct": round(float(np.std(m["acc"], ddof=1)), 2),
                    "wilson_95ci": f"[{ci_lo:.2f}%, {ci_hi:.2f}%]",
                    "mf1_mean_pct": round(float(np.mean(m["mf1"])), 2),
                    "mcc_mean": round(float(np.mean(m["mcc"])), 4),
                    "roc_auc_mean_pct": round(float(np.mean(m["auc"])), 2),
                }
            )

        # 2. Per-Class Metrics on Seed 42 Dual-Branch
        p_dual = seed42_out["p_dual_te"]
        pred_dual = p_dual.argmax(axis=1)
        prec, rec, f1, sup = precision_recall_fscore_support(
            y_test, pred_dual, labels=list(range(NUM_CLASSES)), zero_division=0
        )
        for k in range(NUM_CLASSES):
            y_bin = (y_test == k).astype(int)
            auc_k = roc_auc_score(y_bin, p_dual[:, k]) * 100.0
            per_class_rows.append(
                {
                    "backbone": bb_name,
                    "class": EC_CLASS_NAMES[k],
                    "support": int(sup[k]),
                    "precision_pct": round(float(prec[k]) * 100.0, 2),
                    "recall_pct": round(float(rec[k]) * 100.0, 2),
                    "f1_pct": round(float(f1[k]) * 100.0, 2),
                    "ovr_auc_pct": round(float(auc_k), 2),
                }
            )

        # 3. Exact Paired McNemar Tests WITH Discordant Counts (n10, n01)
        pred_gelu = seed42_out["p_gelu_te"].argmax(axis=1)
        pred_sc = seed42_out["p_sc_te"].argmax(axis=1)
        for comp_name, comp_pred in [
            ("Dual-V5 vs. GELU Only", pred_gelu),
            ("Dual-V5 vs. SupCon Only", pred_sc),
            ("Dual-V5 vs. 20-D AAC RF", pred_aac),
        ]:
            mc = mcnemar_exact_stats(y_test, pred_dual, comp_pred)
            mcnemar_rows.append({"backbone": bb_name, "comparison": comp_name, **mc})

        # 4. Alpha x Gamma Fusion Sensitivity Grid (Seed 42)
        for gamma in (0.35, 0.50, 0.75, 1.00, 1.25):
            p_va_cal = np.power(np.clip(seed42_out["p_sc_va"], 1e-12, 1.0), gamma)
            p_va_cal /= p_va_cal.sum(axis=1, keepdims=True)
            p_te_cal = np.power(np.clip(seed42_out["p_sc_te"], 1e-12, 1.0), gamma)
            p_te_cal /= p_te_cal.sum(axis=1, keepdims=True)
            for alpha in (0.10, 0.25, 0.45, 0.65, 0.85):
                val_acc = accuracy_score(
                    y_val, ((1.0 - alpha) * seed42_out["p_gelu_va"] + alpha * p_va_cal).argmax(axis=1)
                ) * 100.0
                test_acc = accuracy_score(
                    y_test, ((1.0 - alpha) * seed42_out["p_gelu_te"] + alpha * p_te_cal).argmax(axis=1)
                ) * 100.0
                sens_rows.append(
                    {
                        "backbone": bb_name,
                        "gamma": gamma,
                        "alpha": alpha,
                        "val_acc_pct": round(val_acc, 2),
                        "test_acc_pct": round(test_acc, 2),
                    }
                )

    df_sum = pd.DataFrame(summary_rows)
    df_cls = pd.DataFrame(per_class_rows)
    df_mc = pd.DataFrame(mcnemar_rows)
    df_sens = pd.DataFrame(sens_rows)

    df_sum.to_csv("audit_12k_5seed_summary.csv", index=False)
    df_cls.to_csv("audit_12k_per_class.csv", index=False)
    df_mc.to_csv("audit_12k_mcnemar_discordant.csv", index=False)
    df_sens.to_csv("audit_12k_alpha_gamma_sensitivity.csv", index=False)

    print("\n" + "=" * 78 + "\n1. 5-SEED STABILITY & 95% WILSON CI (12K <40% CD-HIT)\n" + "=" * 78)
    print(df_sum.to_string(index=False))

    print("\n" + "=" * 78 + "\n2. EXACT MCNEMAR DISCORDANT COUNTS (n10, n01)\n" + "=" * 78)
    print(df_mc.to_string(index=False))

    print("\n" + "=" * 78 + "\n3. PER-CLASS METRICS (ESM-2 35M, 12K <40% TEST)\n" + "=" * 78)
    print(df_cls[df_cls["backbone"] == "ESM-2 35M"].to_string(index=False))

    print("\n" + "=" * 78 + "\n4. ALPHA x GAMMA SENSITIVITY (ESM-2 35M, TEST ACC %)\n" + "=" * 78)
    piv = df_sens[df_sens["backbone"] == "ESM-2 35M"].pivot(
        index="gamma", columns="alpha", values="test_acc_pct"
    )
    print(piv.to_string())


if __name__ == "__main__":
    main()