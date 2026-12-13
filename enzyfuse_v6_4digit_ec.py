#!/usr/bin/env python3
"""
EnzyFuse-Net V6.6 (Final Q1 Benchmark Suite) — 3-Seed Split100 on New-392 & Price-149
=====================================================================================
Reuses cached `emb_esm35m_all12_split100.npy` and `emb_esm35m_all12_new392.npy`
in `/kaggle/working/v6_4digit_work/` (or `/kaggle/input/*/`) and runs the full
3-seed (`42, 100, 2024`) Q1 comparison on BOTH `New-392` and `Price-149` (~10 min on Kaggle):

  - NCBI BLASTp (split100 DB, E <= 1e-3)
  - L12 Only — Dual-Branch (V5-Style)
  - L9-L12 Upper-LayerMix — Dual-Branch
  - L1-L12 Full-Depth Mix — ASL Only
  - L1-L12 Full-Depth Mix — ProtoCosFace Only
  - L1-L12 Full-Depth Mix — Dual-Branch (V6.6)
  - L1-L12 Full-Depth Mix + BLASTp Hybrid (E <= 1e-10)

Exports directly to persistent `work_dir`:
  - `v66_3seed_split100_new392_summary.csv`
  - `v66_3seed_split100_price149_summary.csv`
  - `v66_3seed_12layer_weights_split100.csv`
  - `v66_mcnemar_split100.csv`
"""

from __future__ import annotations

import argparse
import gc
import math
import random
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import chi2
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ESM35_HF = "facebook/esm2_t12_35M_UR50D"
NUM_ESM_LAYERS = 12
HIDDEN_DIM = 480
MAX_AA_LEN = 1000
CHUNK_SIZE = 20_000
CLEAN_BASE_URL = "https://raw.githubusercontent.com/tttianhao/CLEAN/main/app/data"

PRICE149_URLS = [
    "https://raw.githubusercontent.com/biomed-AI/GraphEC/main/EC_number/data/datasets/Price-149.csv",
    "https://raw.githubusercontent.com/biomed-AI/GraphEC/master/EC_number/data/datasets/Price-149.csv",
    "https://raw.githubusercontent.com/tttianhao/CLEAN/main/app/data/price.csv",
    "https://raw.githubusercontent.com/tttianhao/CLEAN/main/data/price.csv",
]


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


def ensure_cli_tool(binary: str, apt_pkg: str) -> None:
    if shutil.which(binary) is not None:
        return
    if shutil.which("apt-get") is not None:
        subprocess.run(["apt-get", "-qq", "update"], check=True)
        subprocess.run(["apt-get", "-qq", "install", "-y", apt_pkg], check=True)
        if shutil.which(binary) is not None:
            return
    raise RuntimeError(f"`{binary}` not found. Run `!apt-get -qq install -y {apt_pkg}` first.")


# ---------------------------------------------------------------------------
# 1. Dataset Downloaders & Parsers (CLEAN splits + New-392 + Price-149)
# ---------------------------------------------------------------------------
def download_clean_csv(filename: str, work_dir: Path) -> Path:
    found = find_existing_cache(filename, work_dir)
    if found is not None:
        print(f"[Data] Using cached {found}")
        return found

    target = work_dir / filename
    url = f"{CLEAN_BASE_URL}/{filename}"
    print(f"[Data] Downloading {url} ...")
    resp = requests.get(url, timeout=180)
    resp.raise_for_status()
    target.write_bytes(resp.content)
    return target


def download_price149_csv(work_dir: Path) -> Optional[Path]:
    for fname in ("Price-149.csv", "price.csv", "price_149.csv"):
        found = find_existing_cache(fname, work_dir)
        if found is not None:
            print(f"[Data] Using cached Price-149: {found}")
            return found

    target = work_dir / "Price-149.csv"
    for url in PRICE149_URLS:
        try:
            resp = requests.get(url, timeout=60)
            if resp.status_code == 200 and len(resp.text) > 500:
                target.write_bytes(resp.content)
                print(f"[Data] Downloaded Price-149 from {url} -> {target}")
                return target
        except requests.RequestException:
            continue
    print("[Warn] Could not download Price-149 from mirrors; continuing with New-392 only.")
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


# ---------------------------------------------------------------------------
# 2. Resumable Chunked 12-Layer ESM-2 35M Extractor (Float16 + Memmap)
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_all12_layers_resumable(
    sequences: List[str],
    filename: str,
    work_dir: Path,
    device: torch.device,
    batch_size: int = 32,
    chunk_size: int = CHUNK_SIZE,
) -> np.ndarray:
    n_total = len(sequences)
    found = find_existing_cache(filename, work_dir)
    if found is not None:
        mm = np.load(found, mmap_mode="r")
        if mm.shape == (n_total, NUM_ESM_LAYERS, HIDDEN_DIM):
            print(f"[ESM-2 35M] Loaded cached 12-layer memmap: {found} {mm.shape}")
            return mm

    cache_npy = work_dir / filename
    chunk_dir = cache_npy.parent / f"{cache_npy.stem}_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    n_chunks = math.ceil(n_total / chunk_size)

    pending: List[Tuple[int, int, int, Path]] = []
    for c_idx in range(n_chunks):
        start = c_idx * chunk_size
        end = min(n_total, start + chunk_size)
        c_path = chunk_dir / f"chunk_{c_idx:03d}.npy"
        if c_path.exists():
            arr_check = np.load(c_path, mmap_mode="r")
            if arr_check.shape == (end - start, NUM_ESM_LAYERS, HIDDEN_DIM):
                continue
        pending.append((c_idx, start, end, c_path))

    if pending:
        print(f"[ESM-2 35M] Extracting {len(pending)}/{n_chunks} chunk(s) for {filename} ...")
        tokenizer = AutoTokenizer.from_pretrained(ESM35_HF)
        model = AutoModel.from_pretrained(ESM35_HF, output_hidden_states=True).to(device).eval()

        for c_idx, start, end, c_path in pending:
            sub_seqs = sequences[start:end]
            out_chunk = np.empty((len(sub_seqs), NUM_ESM_LAYERS, HIDDEN_DIM), dtype=np.float16)
            for i in tqdm(range(0, len(sub_seqs), batch_size), desc=f"{cache_npy.stem} [{c_idx + 1}/{n_chunks}]"):
                b_seqs = [s[:MAX_AA_LEN] for s in sub_seqs[i : i + batch_size]]
                enc = tokenizer(
                    b_seqs, return_tensors="pt", padding=True, truncation=True, max_length=MAX_AA_LEN + 2
                ).to(device)
                with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    hs = model(**enc).hidden_states[1 : 1 + NUM_ESM_LAYERS]
                mask = enc["attention_mask"].unsqueeze(-1).float()
                denom = mask.sum(dim=1).clamp(min=1.0)
                layer_means = [((h.float() * mask).sum(dim=1) / denom) for h in hs]
                out_chunk[i : i + len(b_seqs)] = torch.stack(layer_means, dim=1).cpu().numpy().astype(np.float16)

            tmp_path = c_path.with_suffix(".tmp.npy")
            np.save(tmp_path, out_chunk)
            tmp_path.replace(c_path)

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    final_mm = np.lib.format.open_memmap(
        str(cache_npy), mode="w+", dtype=np.float16, shape=(n_total, NUM_ESM_LAYERS, HIDDEN_DIM)
    )
    for c_idx in range(n_chunks):
        start = c_idx * chunk_size
        end = min(n_total, start + chunk_size)
        final_mm[start:end] = np.load(chunk_dir / f"chunk_{c_idx:03d}.npy")
    final_mm.flush()
    del final_mm
    shutil.rmtree(chunk_dir, ignore_errors=True)
    return np.load(cache_npy, mmap_mode="r")


# ---------------------------------------------------------------------------
# 3. Dataset, Losses & Layer-Scoped Model
# ---------------------------------------------------------------------------
class IndexedMultiLabelECDataset(Dataset):
    def __init__(
        self,
        X_mm: np.ndarray,
        indices: np.ndarray,
        ec_lists: List[List[str]],
        ec4_to_idx: Dict[str, int],
        ec3_to_idx: Dict[str, int],
    ):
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

    def __getitem__(self, pos: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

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
        self.scale = scale
        self.margin = margin

    def forward(self, cos_sim: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = self.scale * (cos_sim - self.margin * targets)
        log_probs = F.log_softmax(logits, dim=-1)
        pos_cnt = targets.sum(dim=-1).clamp(min=1.0)
        return -((targets * log_probs).sum(dim=-1) / pos_cnt).mean()


class EnzyFuseV6Scoped(nn.Module):
    def __init__(
        self,
        num_ec4: int,
        num_ec3: int,
        layer_scope: str = "l1_12",
        hidden_dim: int = HIDDEN_DIM,
        proj_dim: int = 256,
    ):
        super().__init__()
        self.layer_scope = layer_scope
        if layer_scope == "l9_12":
            self.layer_weights = nn.Parameter(torch.zeros(4))
        elif layer_scope == "l1_12":
            self.layer_weights = nn.Parameter(torch.zeros(NUM_ESM_LAYERS))
        else:
            self.layer_weights = None

        self.shared_norm = nn.LayerNorm(hidden_dim)
        self.asl_branch = nn.Sequential(
            nn.Linear(hidden_dim, 512),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(512, num_ec4),
        )
        self.proto_encoder = nn.Sequential(
            nn.Linear(hidden_dim, 512),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(512, proj_dim),
        )
        self.ec4_prototypes = nn.Parameter(torch.randn(num_ec4, proj_dim) * 0.02)
        self.ec3_prototypes = nn.Parameter(torch.randn(num_ec3, proj_dim) * 0.02)

    def forward(self, x_12layers: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.layer_scope == "l9_12":
            w = torch.softmax(self.layer_weights, dim=0).view(1, 4, 1)
            x = torch.sum(w * x_12layers[:, -4:, :], dim=1)
        elif self.layer_scope == "l1_12":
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


# ---------------------------------------------------------------------------
# 4. Decoding, Exact CLEAN Metrics & Paired McNemar (L4 Hit@1)
# ---------------------------------------------------------------------------
def decode_calibrated_multilabel(
    scores_row: np.ndarray,
    idx_to_ec4: List[str],
    rel_ratio: float = 0.65,
    max_labels: int = 3,
) -> List[str]:
    k = min(max_labels, len(scores_row))
    top_idx = np.argpartition(-scores_row, k - 1)[:k]
    top_idx = top_idx[np.argsort(-scores_row[top_idx])]
    top1 = float(scores_row[top_idx[0]])
    out = [idx_to_ec4[top_idx[0]]]
    for j in top_idx[1:]:
        if float(scores_row[j]) >= rel_ratio * top1:
            out.append(idx_to_ec4[j])
    return out


def evaluate_4digit_clean_metrics(
    true_lists: List[List[str]],
    pred_lists: List[List[str]],
) -> Dict[str, float]:
    all_ecs = sorted({e for lst in true_lists for e in lst})
    ec_support = Counter(e for lst in true_lists for e in lst)
    total_support = sum(ec_support.values())

    tp_c: Dict[str, int] = Counter()
    fp_c: Dict[str, int] = Counter()
    fn_c: Dict[str, int] = Counter()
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
        "w_prec_pct": 100.0 * w_prec,
        "w_rec_pct": 100.0 * w_rec,
        "w_f1_pct": 100.0 * w_f1,
        "micro_f1_pct": 100.0 * micro_f1,
        "l1_hit1_pct": 100.0 * hits_l[1] / n,
        "l2_hit1_pct": 100.0 * hits_l[2] / n,
        "l3_hit1_pct": 100.0 * hits_l[3] / n,
        "l4_hit1_pct": 100.0 * hits_l[4] / n,
    }


def paired_mcnemar_l4(
    true_lists: List[List[str]],
    preds_a: List[List[str]],
    preds_b: List[List[str]],
) -> Dict[str, float]:
    """Paired McNemar's test on exact 4-digit Top-1 hit (any predicted top-1 in true EC set)."""
    a_ok = np.array([bool(p and p[0] in set(t)) for t, p in zip(true_lists, preds_a)])
    b_ok = np.array([bool(p and p[0] in set(t)) for t, p in zip(true_lists, preds_b)])
    n11 = int(np.sum(a_ok & b_ok))
    n10 = int(np.sum(a_ok & ~b_ok))
    n01 = int(np.sum(~a_ok & b_ok))
    n00 = int(np.sum(~a_ok & ~b_ok))
    denom = n10 + n01
    if denom == 0:
        stat, pval = 0.0, 1.0
    else:
        stat = ((abs(n10 - n01) - 1.0) ** 2) / float(denom)
        pval = float(chi2.sf(stat, df=1))
    return {"n11": n11, "n10": n10, "n01": n01, "n00": n00, "chi2": round(stat, 4), "p_value": f"{pval:.3e}"}


# ---------------------------------------------------------------------------
# 5. BLASTp Helper (supports multiple test sets)
# ---------------------------------------------------------------------------
def run_blastp_4digit(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    work_dir: Path,
    split_tag: str,
    test_tag: str,
    evalue: float = 1e-3,
) -> Tuple[List[List[str]], np.ndarray]:
    acc_to_ecs = dict(zip(df_train["accession"], df_train["ec_list"]))
    hit_name = f"blast_{split_tag}_{test_tag}_hits.tsv"
    cached_tsv = find_existing_cache(hit_name, work_dir)
    out_tsv = cached_tsv if cached_tsv is not None else (work_dir / hit_name)

    if not out_tsv.exists():
        ensure_cli_tool("blastp", "ncbi-blast+")
        ensure_cli_tool("makeblastdb", "ncbi-blast+")
        train_fa = work_dir / f"blast_{split_tag}_train.fasta"
        db_prefix = work_dir / f"blast_{split_tag}_db"
        test_fa = work_dir / f"blast_{split_tag}_{test_tag}.fasta"

        if not Path(f"{db_prefix}.pin").exists():
            with train_fa.open("w") as f:
                for acc, seq in zip(df_train["accession"], df_train["sequence"]):
                    f.write(f">{acc}\n{seq}\n")
            subprocess.run(
                ["makeblastdb", "-in", str(train_fa), "-dbtype", "prot", "-out", str(db_prefix)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )

        with test_fa.open("w") as f:
            for acc, seq in zip(df_test["accession"], df_test["sequence"]):
                f.write(f">{acc}\n{seq}\n")
        print(f"[BLASTp] Querying {len(df_test):,} {test_tag} proteins against {split_tag} DB...")
        subprocess.run(
            [
                "blastp", "-query", str(test_fa), "-db", str(db_prefix),
                "-evalue", str(evalue), "-max_target_seqs", "1", "-max_hsps", "1",
                "-num_threads", "4", "-outfmt", "6 qseqid sseqid pident evalue bitscore",
                "-out", str(out_tsv),
            ],
            check=True,
        )
    else:
        print(f"[BLASTp] Reusing cached hits: {out_tsv}")

    top_hit: Dict[str, Tuple[str, float]] = {}
    with out_tsv.open() as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 5 and parts[0] not in top_hit:
                top_hit[parts[0]] = (parts[1], float(parts[3]))

    preds: List[List[str]] = []
    evalues = np.full(len(df_test), np.inf, dtype=np.float64)
    for i, acc in enumerate(df_test["accession"]):
        if acc in top_hit:
            sacc, ev = top_hit[acc]
            preds.append(acc_to_ecs.get(sacc, []))
            evalues[i] = ev
        else:
            preds.append([])
    return preds, evalues


# ---------------------------------------------------------------------------
# 6. Train & Evaluate One Scope/Seed Across Multiple External Benchmarks
# ---------------------------------------------------------------------------
@torch.no_grad()
def infer_indexed(
    model: EnzyFuseV6Scoped,
    X_mm: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    need_logits: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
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


def compute_empirical_centroids(
    tr_z: np.ndarray,
    all_ec_lists: List[List[str]],
    tr_indices: np.ndarray,
    ec4_to_idx: Dict[str, int],
) -> np.ndarray:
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


def train_and_eval_scope(
    X_tr_mm: np.ndarray,
    all_tr_ecs: List[List[str]],
    tr_sub_idx: np.ndarray,
    val_idx: np.ndarray,
    test_mms: Dict[str, np.ndarray],
    ec4_to_idx: Dict[str, int],
    ec3_to_idx: Dict[str, int],
    idx_to_ec4: List[str],
    layer_scope: str,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[Dict[str, Dict[str, List[List[str]]]], Optional[np.ndarray], Tuple[float, float]]:
    set_seed(seed)
    ds = IndexedMultiLabelECDataset(X_tr_mm, tr_sub_idx, all_tr_ecs, ec4_to_idx, ec3_to_idx)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)

    model = EnzyFuseV6Scoped(
        num_ec4=len(ec4_to_idx),
        num_ec3=len(ec3_to_idx),
        layer_scope=layer_scope,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    asl_loss = AsymmetricLoss(gamma_neg=4.0, gamma_pos=0.0, clip=0.05)
    cos4_loss = MultiLabelCosFaceLoss(scale=20.0, margin=0.20)
    cos3_loss = MultiLabelCosFaceLoss(scale=16.0, margin=0.15)

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for xb, y4, y3 in loader:
            xb = xb.to(device, non_blocking=True)
            y4 = y4.to(device, non_blocking=True)
            y3 = y3.to(device, non_blocking=True)
            opt.zero_grad()
            l_asl_out, cos4, cos3, _ = model(xb)
            loss = asl_loss(l_asl_out, y4) + cos4_loss(cos4, y4) + 0.35 * cos3_loss(cos3, y3)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += loss.item()
        sched.step()
        if ep in (1, 15, epochs):
            print(f"  [{layer_scope} seed={seed}] Epoch {ep:02d}/{epochs} | loss={tot_loss / len(loader):.4f}")

    _, _, tr_z = infer_indexed(model, X_tr_mm, tr_sub_idx, device, need_logits=False)
    va_asl_l, va_cos4, va_z = infer_indexed(model, X_tr_mm, val_idx, device, need_logits=True)

    emp_protos = compute_empirical_centroids(tr_z, all_tr_ecs, tr_sub_idx, ec4_to_idx)
    val_ec = [all_tr_ecs[int(i)] for i in val_idx]

    va_p_asl = 1.0 / (1.0 + np.exp(-np.clip(va_asl_l, -20.0, 20.0)))
    va_p_proto = torch.softmax(torch.from_numpy(14.0 * (0.5 * va_cos4 + 0.5 * (va_z @ emp_protos.T))), dim=-1).numpy()

    best_wf1, best_cfg = -1.0, (0.65, 0.65)
    for w_asl in (0.50, 0.65, 0.75, 0.85):
        fused_va = w_asl * va_p_asl + (1.0 - w_asl) * va_p_proto
        for rr in (0.55, 0.65, 0.75):
            preds_va = [decode_calibrated_multilabel(fused_va[i], idx_to_ec4, rel_ratio=rr) for i in range(len(val_idx))]
            wf1 = evaluate_4digit_clean_metrics(val_ec, preds_va)["w_f1_pct"]
            if wf1 > best_wf1:
                best_wf1 = wf1
                best_cfg = (w_asl, rr)

    w_asl_opt, rr_opt = best_cfg
    all_test_preds: Dict[str, Dict[str, List[List[str]]]] = {}
    for ds_name, X_te_mm in test_mms.items():
        te_idx = np.arange(len(X_te_mm))
        te_asl_l, te_cos4, te_z = infer_indexed(model, X_te_mm, te_idx, device, need_logits=True)
        te_p_asl = 1.0 / (1.0 + np.exp(-np.clip(te_asl_l, -20.0, 20.0)))
        te_p_proto = torch.softmax(torch.from_numpy(14.0 * (0.5 * te_cos4 + 0.5 * (te_z @ emp_protos.T))), dim=-1).numpy()
        te_fused = w_asl_opt * te_p_asl + (1.0 - w_asl_opt) * te_p_proto
        all_test_preds[ds_name] = {
            "ASL": [decode_calibrated_multilabel(te_p_asl[i], idx_to_ec4, rel_ratio=rr_opt) for i in range(len(te_idx))],
            "Proto": [decode_calibrated_multilabel(te_p_proto[i], idx_to_ec4, rel_ratio=rr_opt) for i in range(len(te_idx))],
            "Dual": [decode_calibrated_multilabel(te_fused[i], idx_to_ec4, rel_ratio=rr_opt) for i in range(len(te_idx))],
        }

    lw = torch.softmax(model.layer_weights.detach(), dim=0).cpu().numpy() if model.layer_weights is not None else None
    return all_test_preds, lw, best_cfg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="EnzyFuse-Net V6.6: 3-Seed Split100 on New-392 & Price-149")
    parser.add_argument("--split", type=str, default="split100", choices=["split10", "split30", "split50", "split70", "split100"])
    parser.add_argument("--work_dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--extract_bs", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2024])
    args, _ = parser.parse_known_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_dir = detect_persistent_work_dir(args.work_dir)
    print(f"[EnzyFuse-Net V6.6 Final Q1 Suite] Device: {device} | Split: {args.split} | Seeds: {args.seeds} | Dir: {work_dir}")

    tr_csv = download_clean_csv(f"{args.split}.csv", work_dir)
    new_csv = download_clean_csv("new.csv", work_dir)
    price_csv = download_price149_csv(work_dir)

    df_tr = load_clean_table(tr_csv)
    test_dfs: Dict[str, pd.DataFrame] = {"new392": load_clean_table(new_csv)}
    if price_csv is not None:
        df_price = load_clean_table(price_csv)
        if len(df_price) > 0:
            test_dfs["price149"] = df_price

    # Remove any exact sequence overlaps between train and external test sets
    all_test_seqs = set()
    for tdf in test_dfs.values():
        all_test_seqs.update(tdf["sequence"])
    before = len(df_tr)
    df_tr = df_tr[~df_tr["sequence"].isin(all_test_seqs)].reset_index(drop=True)
    print(f"[Data] Train ({args.split}): {len(df_tr):,} seqs (removed {before - len(df_tr)} overlaps) | Tests: { {k: len(v) for k, v in test_dfs.items()} }")

    ec4_vocab = sorted({e for lst in df_tr["ec_list"] for e in lst})
    ec3_vocab = sorted({".".join(e.split(".")[:3]) for e in ec4_vocab})
    ec4_to_idx = {e: i for i, e in enumerate(ec4_vocab)}
    ec3_to_idx = {e: i for i, e in enumerate(ec3_vocab)}

    X_tr_mm = extract_all12_layers_resumable(
        df_tr["sequence"].tolist(), f"emb_esm35m_all12_{args.split}.npy", work_dir, device, batch_size=args.extract_bs
    )
    test_mms = {
        ds_name: extract_all12_layers_resumable(
            tdf["sequence"].tolist(), f"emb_esm35m_all12_{ds_name}.npy", work_dir, device, batch_size=args.extract_bs
        )
        for ds_name, tdf in test_dfs.items()
    }

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(df_tr))
    n_val = min(4000, max(500, int(0.05 * len(df_tr))))
    val_idx, tr_sub_idx = perm[:n_val], perm[n_val:]
    all_tr_ecs = df_tr["ec_list"].tolist()

    blast_results = {
        ds_name: run_blastp_4digit(df_tr, tdf, work_dir, args.split, ds_name)
        for ds_name, tdf in test_dfs.items()
    }

    model_order = [
        "L12 Only — Dual-Branch (V5-Style)",
        "L9-L12 Upper-LayerMix — Dual-Branch",
        "L1-L12 Full-Depth Mix — ASL Only",
        "L1-L12 Full-Depth Mix — ProtoCosFace Only",
        "L1-L12 Full-Depth Mix — Dual-Branch (V6.6)",
        "L1-L12 Full-Depth Mix + BLASTp Hybrid (E<=1e-10)",
    ]
    records: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        ds_name: {m: [] for m in model_order} for ds_name in test_dfs
    }
    seed42_store: Dict[str, Dict[str, List[List[str]]]] = {ds_name: {} for ds_name in test_dfs}
    lw_full_all = []

    for seed in args.seeds:
        p_l12, _, _ = train_and_eval_scope(
            X_tr_mm, all_tr_ecs, tr_sub_idx, val_idx, test_mms, ec4_to_idx, ec3_to_idx, ec4_vocab,
            layer_scope="l12", seed=seed, epochs=args.epochs, batch_size=args.batch_size, device=device,
        )
        p_l9_12, _, _ = train_and_eval_scope(
            X_tr_mm, all_tr_ecs, tr_sub_idx, val_idx, test_mms, ec4_to_idx, ec3_to_idx, ec4_vocab,
            layer_scope="l9_12", seed=seed, epochs=args.epochs, batch_size=args.batch_size, device=device,
        )
        p_l1_12, lw_full, cfg_full = train_and_eval_scope(
            X_tr_mm, all_tr_ecs, tr_sub_idx, val_idx, test_mms, ec4_to_idx, ec3_to_idx, ec4_vocab,
            layer_scope="l1_12", seed=seed, epochs=args.epochs, batch_size=args.batch_size, device=device,
        )
        lw_full_all.append(lw_full)

        for ds_name, tdf in test_dfs.items():
            true_te = tdf["ec_list"].tolist()
            bl_preds, bl_evs = blast_results[ds_name]
            hyb_full = [
                bl_preds[i] if (len(bl_preds[i]) > 0 and bl_evs[i] <= 1e-10) else p_l1_12[ds_name]["Dual"][i]
                for i in range(len(tdf))
            ]
            seed_map = {
                "L12 Only — Dual-Branch (V5-Style)": p_l12[ds_name]["Dual"],
                "L9-L12 Upper-LayerMix — Dual-Branch": p_l9_12[ds_name]["Dual"],
                "L1-L12 Full-Depth Mix — ASL Only": p_l1_12[ds_name]["ASL"],
                "L1-L12 Full-Depth Mix — ProtoCosFace Only": p_l1_12[ds_name]["Proto"],
                "L1-L12 Full-Depth Mix — Dual-Branch (V6.6)": p_l1_12[ds_name]["Dual"],
                "L1-L12 Full-Depth Mix + BLASTp Hybrid (E<=1e-10)": hyb_full,
            }
            for m_name, preds in seed_map.items():
                records[ds_name][m_name].append(evaluate_4digit_clean_metrics(true_te, preds))
                if seed == args.seeds[0]:
                    seed42_store[ds_name][m_name] = preds
            if seed == args.seeds[0]:
                seed42_store[ds_name]["NCBI BLASTp"] = bl_preds

        print(
            f"  Seed {seed} (L1-12 val w_asl={cfg_full[0]:.2f}, rr={cfg_full[1]:.2f}) | "
            + " | ".join(
                f"{ds}: L12={records[ds]['L12 Only — Dual-Branch (V5-Style)'][-1]['w_f1_pct']:.2f}% "
                f"V6.6={records[ds]['L1-L12 Full-Depth Mix — Dual-Branch (V6.6)'][-1]['w_f1_pct']:.2f}% "
                f"Hyb={records[ds]['L1-L12 Full-Depth Mix + BLASTp Hybrid (E<=1e-10)'][-1]['w_f1_pct']:.2f}%"
                for ds in test_dfs
            )
        )

    # Export & Print Summary Tables per External Benchmark
    mc_rows = []
    for ds_name, tdf in test_dfs.items():
        true_te = tdf["ec_list"].tolist()
        bl_preds, _ = blast_results[ds_name]
        bl_m = evaluate_4digit_clean_metrics(true_te, bl_preds)
        rows = [
            {
                "model": f"NCBI BLASTp ({args.split} DB, E<=1e-3)",
                "w_prec_pct": f"{bl_m['w_prec_pct']:.2f}",
                "w_rec_pct": f"{bl_m['w_rec_pct']:.2f}",
                "w_f1_pct": f"{bl_m['w_f1_pct']:.2f}",
                "micro_f1_pct": f"{bl_m['micro_f1_pct']:.2f}",
                "l1_hit1_pct": f"{bl_m['l1_hit1_pct']:.2f}",
                "l3_hit1_pct": f"{bl_m['l3_hit1_pct']:.2f}",
                "l4_hit1_pct": f"{bl_m['l4_hit1_pct']:.2f}",
            }
        ]
        for m_name in model_order:
            m_list = records[ds_name][m_name]
            row = {"model": m_name}
            for k in ["w_prec_pct", "w_rec_pct", "w_f1_pct", "micro_f1_pct", "l1_hit1_pct", "l3_hit1_pct", "l4_hit1_pct"]:
                vals = np.array([m[k] for m in m_list], dtype=np.float64)
                row[k] = f"{vals.mean():.2f} +/- {vals.std(ddof=1):.2f}" if len(vals) > 1 else f"{vals.mean():.2f}"
            rows.append(row)

        sdf = pd.DataFrame(rows)
        out_csv = work_dir / f"v66_3seed_{args.split}_{ds_name}_summary.csv"
        sdf.to_csv(out_csv, index=False)

        print("\n" + "=" * 116)
        print(f"ENZYFUSE-NET V6.6 — {len(args.seeds)}-SEED {args.split.upper()} ON {ds_name.upper()} (N = {len(tdf)})")
        print("=" * 116)
        print(sdf.to_string(index=False))

        for a, b in [
            ("L1-L12 Full-Depth Mix — Dual-Branch (V6.6)", "L12 Only — Dual-Branch (V5-Style)"),
            ("L1-L12 Full-Depth Mix — Dual-Branch (V6.6)", "NCBI BLASTp"),
            ("L1-L12 Full-Depth Mix + BLASTp Hybrid (E<=1e-10)", "L12 Only — Dual-Branch (V5-Style)"),
            ("L1-L12 Full-Depth Mix + BLASTp Hybrid (E<=1e-10)", "NCBI BLASTp"),
        ]:
            mc = paired_mcnemar_l4(true_te, seed42_store[ds_name][a], seed42_store[ds_name][b])
            mc_rows.append({"dataset": ds_name, "comparison": f"{a} vs. {b}", **mc})

    lw_mat = np.stack(lw_full_all, axis=0)
    lw_df = pd.DataFrame(
        {
            "esm2_layer": [f"L{i}" for i in range(1, NUM_ESM_LAYERS + 1)],
            "mean_weight": np.round(lw_mat.mean(axis=0), 4),
            "sd_weight": np.round(lw_mat.std(axis=0, ddof=1) if len(lw_mat) > 1 else np.zeros(NUM_ESM_LAYERS), 4),
        }
    )
    lw_df.to_csv(work_dir / f"v66_3seed_12layer_weights_{args.split}.csv", index=False)

    mc_df = pd.DataFrame(mc_rows)
    mc_df.to_csv(work_dir / f"v66_mcnemar_{args.split}.csv", index=False)

    print("\n" + "=" * 62)
    print(f"{len(args.seeds)}-SEED ESM-2 35M 12-LAYER IMPORTANCE PROFILE ({args.split.upper()})")
    print("=" * 62)
    print(lw_df.to_string(index=False))
    print("\n" + "=" * 100)
    print("PAIRED MCNEMAR TESTS (SEED 42, EXACT 4-DIGIT TOP-1 HIT)")
    print("=" * 100)
    print(mc_df.to_string(index=False))


if __name__ == "__main__":
    main()