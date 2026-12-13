#!/usr/bin/env python3
"""
EnzyFuse-Net V6.6 Companion Analysis — Router E-Value Sweep & Biological Case Studies
=====================================================================================
Fast (~3 min on Kaggle GPU) companion script that reuses the cached V6.6 files in
`/kaggle/working/v6_4digit_work/`:
  - emb_esm35m_all12_split100.npy
  - emb_esm35m_all12_new392.npy
  - emb_esm35m_all12_price149.npy
  - blast_split100_new392_hits.tsv
  - blast_split100_price149_hits.tsv

Trains Seed 42 (`L12 Only` and `L1-L12 Full-Depth Mix`) with the exact V6.6 setup and outputs:
  1. BLASTp Router E-Value Sensitivity Sweep (`1e-3` -> `1e-100` -> Standalone) for both
     `L1-L12 ASL + BLASTp` and `L1-L12 Dual-Branch + BLASTp` on `New-392` and `Price-149`.
  2. Concrete Biological Case Studies (UniProt IDs, true EC4, BLASTp %id & E-value):
     - Category A (Double Rescue): L1-L12 exact EC4 Top-1 hit while BOTH L12 Only & BLASTp fail.
     - Category C (BLASTp Homolog Trap): E <= 1e-10 BLASTp hit is WRONG while L1-L12 is RIGHT.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

NUM_ESM_LAYERS = 12
HIDDEN_DIM = 480


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_persistent_work_dir(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
    elif Path("/kaggle/working").exists():
        p = Path("/kaggle/working/v6_4digit_work")
    elif Path("/content/drive/MyDrive").exists():
        p = Path("/content/drive/MyDrive/EnzyFuse_V6")
    else:
        p = Path("v6_4digit_work")
    p.mkdir(parents=True, exist_ok=True)
    return p


def find_existing_cache(filename: str, work_dir: Path) -> Optional[Path]:
    candidates = [work_dir / filename, Path("v6_4digit_work") / filename, Path(filename)]
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        candidates.extend(kaggle_in.rglob(filename))
    for c in candidates:
        if c.exists() and c.stat().st_size > 100:
            return c
    return None


def parse_ec_list(ec_raw: str) -> List[str]:
    ecs = []
    for tok in str(ec_raw).replace(",", ";").split(";"):
        t = tok.strip()
        parts = t.split(".")
        if len(parts) == 4 and parts[0].isdigit() and 1 <= int(parts[0]) <= 7:
            ecs.append(t)
    return sorted(set(ecs))


def load_clean_table(csv_path: Path) -> pd.DataFrame:
    first_line = csv_path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    sep = "\t" if "\t" in first_line else ","
    df = pd.read_csv(csv_path, sep=sep)
    col_map = {}
    for c in df.columns:
        cl = c.strip().lower()
        if cl in ("entry", "accession", "id", "protein_id", "uniprot_id"):
            col_map[c] = "accession"
        elif "ec" in cl:
            col_map[c] = "ec_raw"
        elif "seq" in cl:
            col_map[c] = "sequence"
    df = df.rename(columns=col_map)
    df["accession"] = df["accession"].astype(str).str.strip()
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
    df["ec_list"] = df["ec_raw"].apply(parse_ec_list)
    return df[(df["ec_list"].map(len) > 0) & (df["sequence"].str.len() >= 20)].reset_index(drop=True)


def load_blastp_rich_hits(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    work_dir: Path,
    split_tag: str,
    test_tag: str,
) -> Tuple[List[List[str]], np.ndarray, np.ndarray, List[str]]:
    acc_to_ecs = dict(zip(df_train["accession"], df_train["ec_list"]))
    hit_name = f"blast_{split_tag}_{test_tag}_hits.tsv"
    tsv_path = find_existing_cache(hit_name, work_dir)
    if tsv_path is None:
        raise FileNotFoundError(f"Cached BLASTp hits not found: {hit_name}. Run V6.6 first.")

    top_hit: Dict[str, Tuple[str, float, float]] = {}
    with tsv_path.open() as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 5 and parts[0] not in top_hit:
                top_hit[parts[0]] = (parts[1], float(parts[2]), float(parts[3]))

    preds: List[List[str]] = []
    pidents = np.zeros(len(df_test), dtype=np.float64)
    evalues = np.full(len(df_test), np.inf, dtype=np.float64)
    hit_accs: List[str] = []

    for i, acc in enumerate(df_test["accession"]):
        if acc in top_hit:
            sacc, pid, ev = top_hit[acc]
            preds.append(acc_to_ecs.get(sacc, []))
            pidents[i] = pid
            evalues[i] = ev
            hit_accs.append(sacc)
        else:
            preds.append([])
            hit_accs.append("NONE")
    return preds, pidents, evalues, hit_accs


class IndexedMultiLabelECDataset(Dataset):
    def __init__(self, X_mm, indices, ec_lists, ec4_to_idx, ec3_to_idx):
        self.X_mm = X_mm
        self.indices = indices
        self.ec4_indices = [[ec4_to_idx[e] for e in ec_lists[i] if e in ec4_to_idx] for i in indices]
        self.ec3_indices = [
            sorted({ec3_to_idx[".".join(e.split(".")[:3])] for e in ec_lists[i] if ".".join(e.split(".")[:3]) in ec3_to_idx})
            for i in indices
        ]
        self.num_ec4 = len(ec4_to_idx)
        self.num_ec3 = len(ec3_to_idx)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int):
        row_idx = int(self.indices[pos])
        x = torch.from_numpy(np.array(self.X_mm[row_idx], dtype=np.float32))
        y4 = torch.zeros(self.num_ec4, dtype=torch.float32)
        if self.ec4_indices[pos]:
            y4[self.ec4_indices[pos]] = 1.0
        y3 = torch.zeros(self.num_ec3, dtype=torch.float32)
        if self.ec3_indices[pos]:
            y3[self.ec3_indices[pos]] = 1.0
        return x, y4, y3


class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 0.0, clip: float = 0.05, eps: float = 1e-8):
        super().__init__()
        self.gamma_neg, self.gamma_pos, self.clip, self.eps = gamma_neg, gamma_pos, clip, eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        xs_pos = torch.sigmoid(logits)
        xs_neg = (1.0 - xs_pos + self.clip).clamp(max=1.0) if self.clip > 0 else (1.0 - xs_pos)
        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt = xs_pos * targets + xs_neg * (1.0 - targets)
            gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            loss = loss * torch.pow(1.0 - pt, gamma)
        return -loss.sum(dim=1).mean()


class MultiLabelCosFaceLoss(nn.Module):
    def __init__(self, scale: float = 20.0, margin: float = 0.20):
        super().__init__()
        self.scale, self.margin = scale, margin

    def forward(self, cos_sim: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = self.scale * (cos_sim - self.margin * targets)
        log_probs = F.log_softmax(logits, dim=-1)
        pos_cnt = targets.sum(dim=-1).clamp(min=1.0)
        return -((targets * log_probs).sum(dim=-1) / pos_cnt).mean()


class EnzyFuseV6Scoped(nn.Module):
    def __init__(self, num_ec4: int, num_ec3: int, layer_scope: str = "l1_12", hidden_dim: int = HIDDEN_DIM, proj_dim: int = 256):
        super().__init__()
        self.layer_scope = layer_scope
        self.layer_weights = nn.Parameter(torch.zeros(NUM_ESM_LAYERS)) if layer_scope == "l1_12" else None
        self.shared_norm = nn.LayerNorm(hidden_dim)
        self.asl_branch = nn.Sequential(
            nn.Linear(hidden_dim, 512), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(512, 512), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(512, num_ec4),
        )
        self.proto_encoder = nn.Sequential(
            nn.Linear(hidden_dim, 512), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(512, proj_dim),
        )
        self.ec4_prototypes = nn.Parameter(torch.randn(num_ec4, proj_dim) * 0.02)
        self.ec3_prototypes = nn.Parameter(torch.randn(num_ec3, proj_dim) * 0.02)

    def forward(self, x_12layers: torch.Tensor):
        if self.layer_scope == "l1_12":
            w = torch.softmax(self.layer_weights, dim=0).view(1, NUM_ESM_LAYERS, 1)
            x = torch.sum(w * x_12layers, dim=1)
        else:
            x = x_12layers[:, -1, :]
        x = self.shared_norm(x)
        logits_asl = self.asl_branch(x)
        z = F.normalize(self.proto_encoder(x), dim=-1)
        w4 = F.normalize(self.ec4_prototypes, dim=-1)
        w3 = F.normalize(self.ec3_prototypes, dim=-1)
        return logits_asl, torch.matmul(z, w4.T), torch.matmul(z, w3.T), z


def decode_calibrated_multilabel(scores_row: np.ndarray, idx_to_ec4: List[str], rel_ratio: float = 0.65, max_labels: int = 3) -> List[str]:
    k = min(max_labels, len(scores_row))
    top_idx = np.argpartition(-scores_row, k - 1)[:k]
    top_idx = top_idx[np.argsort(-scores_row[top_idx])]
    top1 = float(scores_row[top_idx[0]])
    out = [idx_to_ec4[top_idx[0]]]
    for j in top_idx[1:]:
        if float(scores_row[j]) >= rel_ratio * top1:
            out.append(idx_to_ec4[j])
    return out


def evaluate_4digit_clean_metrics(true_lists: List[List[str]], pred_lists: List[List[str]]) -> Dict[str, float]:
    all_ecs = sorted({e for lst in true_lists for e in lst})
    ec_support = Counter(e for lst in true_lists for e in lst)
    total_support = sum(ec_support.values())
    tp_c, fp_c, fn_c = Counter(), Counter(), Counter()
    micro_tp = micro_fp = micro_fn = 0
    hits_l = {1: 0, 2: 0, 3: 0, 4: 0}

    for t_lst, p_lst in zip(true_lists, pred_lists):
        t_set, p_set = set(t_lst), set(p_lst)
        inter = t_set & p_set
        micro_tp += len(inter)
        micro_fp += len(p_set - t_set)
        micro_fn += len(t_set - p_set)
        for e in inter:
            tp_c[e] += 1
        for e in (p_set - t_set):
            fp_c[e] += 1
        for e in (t_set - p_set):
            fn_c[e] += 1
        if p_lst:
            top1 = p_lst[0].split(".")
            for lvl in (1, 2, 3, 4):
                t_pref = {".".join(e.split(".")[:lvl]) for e in t_set}
                if ".".join(top1[:lvl]) in t_pref:
                    hits_l[lvl] += 1

    w_prec = w_rec = w_f1 = 0.0
    for e in all_ecs:
        sup = ec_support[e]
        tp, fp, fn = tp_c[e], fp_c[e], fn_c[e]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        w_prec += (sup / total_support) * p
        w_rec += (sup / total_support) * r
        w_f1 += (sup / total_support) * f1

    micro_p = micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) > 0 else 0.0
    micro_r = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    n = max(1, len(true_lists))
    return {
        "w_prec_pct": round(100.0 * w_prec, 2),
        "w_rec_pct": round(100.0 * w_rec, 2),
        "w_f1_pct": round(100.0 * w_f1, 2),
        "micro_f1_pct": round(100.0 * micro_f1, 2),
        "l1_hit1_pct": round(100.0 * hits_l[1] / n, 2),
        "l3_hit1_pct": round(100.0 * hits_l[3] / n, 2),
        "l4_hit1_pct": round(100.0 * hits_l[4] / n, 2),
    }


@torch.no_grad()
def infer_indexed(model, X_mm, indices, device, batch_size=256, need_logits=True):
    model.eval()
    ls, c4s, zs = [], [], []
    for i in range(0, len(indices), batch_size):
        batch_idx = indices[i : i + batch_size]
        xb = torch.from_numpy(np.array(X_mm[batch_idx], dtype=np.float32)).to(device)
        l_asl, cos4, _, z = model(xb)
        zs.append(z.cpu().numpy())
        if need_logits:
            ls.append(l_asl.cpu().numpy())
            c4s.append(cos4.cpu().numpy())
    return (
        np.concatenate(ls, axis=0) if need_logits else None,
        np.concatenate(c4s, axis=0) if need_logits else None,
        np.concatenate(zs, axis=0),
    )


def compute_empirical_centroids(tr_z, all_ec_lists, tr_indices, ec4_to_idx):
    protos = np.zeros((len(ec4_to_idx), tr_z.shape[1]), dtype=np.float32)
    counts = np.zeros(len(ec4_to_idx), dtype=np.float32)
    for pos, row_i in enumerate(tr_indices):
        for e in all_ec_lists[int(row_i)]:
            idx = ec4_to_idx.get(e)
            if idx is not None:
                protos[idx] += tr_z[pos]
                counts[idx] += 1.0
    valid = counts > 0
    protos[valid] /= counts[valid, None]
    protos /= np.clip(np.linalg.norm(protos, axis=1, keepdims=True), 1e-12, None)
    return protos


def train_seed42(X_tr_mm, all_tr_ecs, tr_sub_idx, val_idx, test_mms, ec4_to_idx, ec3_to_idx, idx_to_ec4, layer_scope, epochs, batch_size, device):
    set_seed(42)
    ds = IndexedMultiLabelECDataset(X_tr_mm, tr_sub_idx, all_tr_ecs, ec4_to_idx, ec3_to_idx)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    model = EnzyFuseV6Scoped(len(ec4_to_idx), len(ec3_to_idx), layer_scope=layer_scope).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    asl_loss = AsymmetricLoss(gamma_neg=4.0, gamma_pos=0.0, clip=0.05)
    cos4_loss = MultiLabelCosFaceLoss(scale=20.0, margin=0.20)
    cos3_loss = MultiLabelCosFaceLoss(scale=16.0, margin=0.15)

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for xb, y4, y3 in loader:
            xb, y4, y3 = xb.to(device, non_blocking=True), y4.to(device, non_blocking=True), y3.to(device, non_blocking=True)
            opt.zero_grad()
            l_asl_out, cos4, cos3, _ = model(xb)
            loss = asl_loss(l_asl_out, y4) + cos4_loss(cos4, y4) + 0.35 * cos3_loss(cos3, y3)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += loss.item()
        sched.step()
        if ep in (1, 15, epochs):
            print(f"  [{layer_scope} seed=42] Epoch {ep:02d}/{epochs} | loss={tot_loss / len(loader):.4f}")

    _, _, tr_z = infer_indexed(model, X_tr_mm, tr_sub_idx, device, need_logits=False)
    va_asl_l, va_cos4, va_z = infer_indexed(model, X_tr_mm, val_idx, device, need_logits=True)
    emp_protos = compute_empirical_centroids(tr_z, all_tr_ecs, tr_sub_idx, ec4_to_idx)
    val_ec = [all_tr_ecs[int(i)] for i in val_idx]

    va_p_asl = 1.0 / (1.0 + np.exp(-np.clip(va_asl_l, -20.0, 20.0)))
    va_p_proto = torch.softmax(torch.from_numpy(14.0 * (0.5 * va_cos4 + 0.5 * (va_z @ emp_protos.T))), dim=-1).numpy()

    best_wf1, best_cfg = -1.0, (0.65, 0.55)
    for w_asl in (0.50, 0.65, 0.75, 0.85):
        fused_va = w_asl * va_p_asl + (1.0 - w_asl) * va_p_proto
        for rr in (0.55, 0.65, 0.75):
            preds_va = [decode_calibrated_multilabel(fused_va[i], idx_to_ec4, rel_ratio=rr) for i in range(len(val_idx))]
            wf1 = evaluate_4digit_clean_metrics(val_ec, preds_va)["w_f1_pct"]
            if wf1 > best_wf1:
                best_wf1 = wf1
                best_cfg = (w_asl, rr)

    w_asl_opt, rr_opt = best_cfg
    out_preds: Dict[str, Dict[str, List[List[str]]]] = {}
    for ds_name, X_te_mm in test_mms.items():
        te_idx = np.arange(len(X_te_mm))
        te_asl_l, te_cos4, te_z = infer_indexed(model, X_te_mm, te_idx, device, need_logits=True)
        te_p_asl = 1.0 / (1.0 + np.exp(-np.clip(te_asl_l, -20.0, 20.0)))
        te_p_proto = torch.softmax(torch.from_numpy(14.0 * (0.5 * te_cos4 + 0.5 * (te_z @ emp_protos.T))), dim=-1).numpy()
        te_fused = w_asl_opt * te_p_asl + (1.0 - w_asl_opt) * te_p_proto
        out_preds[ds_name] = {
            "ASL": [decode_calibrated_multilabel(te_p_asl[i], idx_to_ec4, rel_ratio=rr_opt) for i in range(len(te_idx))],
            "Dual": [decode_calibrated_multilabel(te_fused[i], idx_to_ec4, rel_ratio=rr_opt) for i in range(len(te_idx))],
        }
    return out_preds, best_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="EnzyFuse-Net V6.6 Companion: Router Sweep & Case Studies")
    parser.add_argument("--work_dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    args, _ = parser.parse_known_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_dir = detect_persistent_work_dir(args.work_dir)
    print(f"[V6.6 Companion Analysis] Device: {device} | Dir: {work_dir}")

    df_tr = load_clean_table(find_existing_cache("split100.csv", work_dir))
    test_dfs = {
        "new392": load_clean_table(find_existing_cache("new.csv", work_dir)),
        "price149": load_clean_table(find_existing_cache("Price-149.csv", work_dir)),
    }

    all_test_seqs = set(test_dfs["new392"]["sequence"]) | set(test_dfs["price149"]["sequence"])
    df_tr = df_tr[~df_tr["sequence"].isin(all_test_seqs)].reset_index(drop=True)

    ec4_vocab = sorted({e for lst in df_tr["ec_list"] for e in lst})
    ec3_vocab = sorted({".".join(e.split(".")[:3]) for e in ec4_vocab})
    ec4_to_idx = {e: i for i, e in enumerate(ec4_vocab)}
    ec3_to_idx = {e: i for i, e in enumerate(ec3_vocab)}

    X_tr_mm = np.load(find_existing_cache("emb_esm35m_all12_split100.npy", work_dir), mmap_mode="r")
    test_mms = {
        "new392": np.load(find_existing_cache("emb_esm35m_all12_new392.npy", work_dir), mmap_mode="r"),
        "price149": np.load(find_existing_cache("emb_esm35m_all12_price149.npy", work_dir), mmap_mode="r"),
    }

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(df_tr))
    n_val = min(4000, max(500, int(0.05 * len(df_tr))))
    val_idx, tr_sub_idx = perm[:n_val], perm[n_val:]
    all_tr_ecs = df_tr["ec_list"].tolist()

    blast_rich = {
        ds_name: load_blastp_rich_hits(df_tr, tdf, work_dir, "split100", ds_name)
        for ds_name, tdf in test_dfs.items()
    }

    p_l12, _ = train_seed42(X_tr_mm, all_tr_ecs, tr_sub_idx, val_idx, test_mms, ec4_to_idx, ec3_to_idx, ec4_vocab, "l12", args.epochs, args.batch_size, device)
    p_l1_12, cfg_full = train_seed42(X_tr_mm, all_tr_ecs, tr_sub_idx, val_idx, test_mms, ec4_to_idx, ec3_to_idx, ec4_vocab, "l1_12", args.epochs, args.batch_size, device)
    print(f"[Val Config L1-L12 Seed 42] w_asl={cfg_full[0]}, rel_ratio={cfg_full[1]}")

    # -----------------------------------------------------------------------
    # 1. BLASTp Router E-Value Sensitivity Sweep (ASL & Dual-Branch)
    # -----------------------------------------------------------------------
    thresholds = [
        ("1e-3", 1e-3),
        ("1e-10", 1e-10),
        ("1e-20", 1e-20),
        ("1e-30", 1e-30),
        ("1e-50", 1e-50),
        ("1e-80", 1e-80),
        ("1e-100", 1e-100),
        ("Standalone (No BLAST)", -1.0),
    ]
    sweep_rows = []
    for ds_name, tdf in test_dfs.items():
        true_te = tdf["ec_list"].tolist()
        bl_preds, bl_pids, bl_evs, _ = blast_rich[ds_name]
        for branch in ("ASL", "Dual"):
            nn_preds = p_l1_12[ds_name][branch]
            for label, eth in thresholds:
                if eth < 0:
                    routed = 0
                    hyb = nn_preds
                else:
                    hyb = []
                    routed = 0
                    for i in range(len(tdf)):
                        if len(bl_preds[i]) > 0 and bl_evs[i] <= eth:
                            hyb.append(bl_preds[i])
                            routed += 1
                        else:
                            hyb.append(nn_preds[i])
                m = evaluate_4digit_clean_metrics(true_te, hyb)
                sweep_rows.append({
                    "dataset": ds_name,
                    "branch": f"L1-L12 {branch}",
                    "evalue_thresh": label,
                    "blast_routed_pct": round(100.0 * routed / len(tdf), 1),
                    **m,
                })

    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(work_dir / "v66_router_evalue_sweep.csv", index=False)
    print("\n" + "=" * 116)
    print("1. BLASTp ROUTER E-VALUE SENSITIVITY SWEEP (SEED 42, SPLIT100)")
    print("=" * 116)
    print(df_sweep.to_string(index=False))

    # -----------------------------------------------------------------------
    # 2. Biological Case Studies (Double Rescues + BLASTp Homolog Traps)
    # -----------------------------------------------------------------------
    for ds_name, tdf in test_dfs.items():
        bl_preds, bl_pids, bl_evs, bl_hits = blast_rich[ds_name]
        rows = []
        for i in range(len(tdf)):
            true_set = set(tdf["ec_list"].iloc[i])
            p_dual = p_l1_12[ds_name]["Dual"][i]
            p_asl = p_l1_12[ds_name]["ASL"][i]
            p_12 = p_l12[ds_name]["Dual"][i]
            p_bl = bl_preds[i]

            ok_dual = bool(p_dual and p_dual[0] in true_set)
            ok_asl = bool(p_asl and p_asl[0] in true_set)
            ok_12 = bool(p_12 and p_12[0] in true_set)
            ok_bl = bool(p_bl and p_bl[0] in true_set)

            cat = None
            if (ok_dual or ok_asl) and (not ok_12) and (not ok_bl):
                cat = "A_DOUBLE_RESCUE (L1-12 Right | L12 & BLAST Wrong)"
            elif (ok_dual or ok_asl) and (not ok_bl) and bl_evs[i] <= 1e-10:
                cat = "C_BLAST_TRAP (L1-12 Right | E<=1e-10 BLAST Wrong)"

            if cat is not None:
                rows.append({
                    "category": cat,
                    "accession": tdf["accession"].iloc[i],
                    "seq_len": len(tdf["sequence"].iloc[i]),
                    "true_ec": ";".join(tdf["ec_list"].iloc[i]),
                    "l1_12_dual": p_dual[0] if p_dual else "NONE",
                    "l1_12_asl": p_asl[0] if p_asl else "NONE",
                    "l12_only": p_12[0] if p_12 else "NONE",
                    "blast_pred": p_bl[0] if p_bl else "NO_HIT",
                    "blast_pident": round(float(bl_pids[i]), 1),
                    "blast_evalue": f"{bl_evs[i]:.1e}" if np.isfinite(bl_evs[i]) else "NO_HIT",
                    "blast_hit_acc": bl_hits[i],
                })

        df_cases = pd.DataFrame(rows)
        df_cases.to_csv(work_dir / f"v66_case_studies_{ds_name}.csv", index=False)
        n_a = int((df_cases["category"].str.startswith("A_")).sum()) if len(df_cases) else 0
        n_c = int((df_cases["category"].str.startswith("C_")).sum()) if len(df_cases) else 0
        print("\n" + "=" * 116)
        print(f"2. BIOLOGICAL CASE STUDIES ON {ds_name.upper()} (Cat A Double Rescues={n_a} | Cat C BLAST Traps={n_c})")
        print("=" * 116)
        if len(df_cases):
            print(df_cases.to_string(index=False))
        else:
            print("(No matching cases found)")


if __name__ == "__main__":
    main()