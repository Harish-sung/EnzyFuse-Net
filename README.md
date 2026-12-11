# EnzyFuse-Net V5

**Evolutionary Scale Modeling (ESM-2) Transfer Learning and Dual-Branch Neural-Contrastive Fusion for Remote-Homology Multi-Class Enzyme Classification**

**Authors:** Gopalsamy B\* (`gopalsamy.kit@gmail.com`), Swathi S (`swathisivakumar004@gmail.com`), Harish M (`harish20thc@gmail.com`), Kanagalakshmi S (`kanagalakshmis459@gmail.com`)  
**Affiliation:** Department of Biotechnology, KIT – Kalaignar Karunanidhi Institute of Technology, Coimbatore – 641402, Tamil Nadu, India  
*\*Corresponding Author*

---

## Overview

**EnzyFuse-Net V5** is a parameter-efficient, single-GPU transfer learning framework for multi-class and four-tier hierarchical Enzyme Commission (EC) prediction across all seven IUBMB catalytic classes (**EC 1–7**, including **EC 7 Translocases**) plus manually reviewed **Non-Enzyme** negative controls.

It pairs frozen **ESM-2** protein language model embeddings (`8M`, `35M`, `150M`) with two lightweight trainable projection heads:
- **Branch 4A (Discriminative GELU Head):** `Linear(d -> 256 -> 128 -> 8)` with `BatchNorm1d`, `GELU`, progressive dropout, and label-smoothed cross-entropy (`ε = 0.05`).
- **Branch 4B (Supervised Contrastive Prototype Head):** `Linear(d -> 256 -> 128)` with `LayerNorm` and `L2`-normalized class centroids (`τ = 0.1`), fused with Branch 4A via validation-tuned power scaling (`γ`) and convex combination (`α`).

All experiments run end-to-end on a single consumer **NVIDIA T4 GPU (≤ 1.75 GB peak VRAM)**.

---

## Key Verified Results

### 1. Core 8-Class & 4-Tier Hierarchy Benchmark (`N = 4,000`, `80–400 aa`)
| Evaluation Protocol (`N_test = 600`) | EnzyFuse-Net V5 | NCBI BLASTp (`E ≤ 1e-3`) | CLEAN (SupCon) | 3-mer Jaccard |
| :--- | :---: | :---: | :---: | :---: |
| Random Stratified Split (L1, `K=8`) | **83.17%** (`83.33 ± 0.68%` 5-seed) | 77.33% | 82.50% | 73.50% |
| Strict CD-HIT `<40%` Split (L1, `K=8`) | **76.50%** (`76.23 ± 0.35%` 5-seed) | 56.00% (`+20.50%`, `p = 5.22e-18`) | 74.50% | 50.50% |
| Strict `<40%` Level 4 All (`K=943`) | **43.33%** | 36.33% | 32.17% | 33.67% |
| Strict `<40%` Level 4 Dense (`≥10 seqs, K=58`) | **66.67%** | 48.31% | 46.05% | 49.44% |

### 2. Expanded Scaling & Zero-Overlap External Benchmarks (`N = 12,000`, `80–1,000 aa`, `<40%` CD-HIT)
Split sizes: **8,557 train / 1,718 validation / 1,725 test** (`cd-hit -c 0.40 -n 2`).

| ESM-2 Backbone | Trainable Params | `<40%` 5-Seed Acc (%) | `<40%` OvR AUC | New-392 (`N=366`) L1 Acc | Price-149 (`N=149`) L1 Acc | Speed / Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ESM-2 8M** (`320-D`) | 232,456 | 75.01 ± 0.69 | 94.33% | 77.05% | 69.13% | 16.36 ms / 1,742 MB |
| **ESM-2 35M** (`480-D`) | 314,376 | 80.54 ± 0.51 | 96.01% | **83.61%** | **73.15%** | 44.09 ms / 1,409 MB |
| **ESM-2 150M** (`640-D`) | 396,296 | **83.56 ± 0.70** | **96.65%** | 79.78% | 65.10% | 135.69 ms / 1,424 MB |

> **Key Finding:** While `ESM-2 150M` maximizes in-distribution `<40%` Swiss-Prot accuracy, intermediate **`ESM-2 35M`** achieves the strongest zero-overlap out-of-distribution generalization on **both** independent CLEAN benchmarks (`+3.83%` on New-392 and `+8.05%` on Price-149 over 150M) while running **3.1× faster** under **1.41 GB VRAM**.

### 3. Verified `<40%` Twilight-Zone Biological Case Studies (`BLASTp = NO_HIT`)
Across `N_test = 611` held-out `<40%` sequences, **129 genuine BLASTp-miss / EnzyFuse-win enzymes** were recovered, including:
- **`Q7Z5W3`** — *Homo sapiens* RNA 5'-monophosphate methyltransferase (`EC 2.1.1.-`, EC 2) — EnzyFuse confidence: **96.2%**
- **`Q53F39`** — *Homo sapiens* Metallophosphoesterase 1 (`EC 3.1.-.-`, EC 3) — EnzyFuse confidence: **96.1%**
- **`P51580`** — *Homo sapiens* Thiopurine S-methyltransferase (`EC 2.1.1.67`, EC 2) — EnzyFuse confidence: **96.0%**
- **`Q8NI37`** — *Homo sapiens* Protein phosphatase PTC7 homolog (`EC 3.1.3.16`, EC 3) — EnzyFuse confidence: **96.0%**
- **`Q2FWC5`** — *Staphylococcus aureus* L-aspartate--L-methionine ligase (`EC 6.3.2.-`, EC 6) — EnzyFuse confidence: **95.9%**

---

## Repository Contents

| File | Description |
| :--- | :--- |
| `enzyfuse_v5.py` | Core 4K (`80–400 aa`) 8-class, 6-class, 4-tier EC hierarchy (`L1–L4`), ablation, and baseline suite |
| `enzyfuse_journal_upgrade.py` | Expanded 12K (`80–1,000 aa`) ESM-2 `8M / 35M / 150M` scaling study + zero-overlap `New-392` & `Price-149` external validation |
| `enzyfuse_12k_stats_audit.py` | 5-seed stability (`Seeds 42–46`), 95% Wilson CIs, exact paired McNemar discordant counts (`n10`, `n01`), per-class AUC, and `α × γ` sensitivity sweep |
| `enzyfuse_twilight_case_study.py` | Strict `<40%` CD-HIT + NCBI BLASTp (`E ≤ 1e-3`) twilight-zone biological case-study extractor |
| `uniprot_enzyfuse_benchmark_accessions.csv` | Curated UniProtKB/Swiss-Prot accession manifest and labels |
| `journal_table_*.csv` & `audit_12k_*.csv` | Exported empirical result tables from live Colab T4 runs |
| `fig_esm2_scaling_pareto.png` | 300-DPI ESM-2 accuracy vs. inference latency and GPU VRAM Pareto figure |

---

## Quick Start (Google Colab / Local GPU)

```bash
# 1. Install dependencies (Colab T4 GPU)
apt-get -qq install -y cd-hit ncbi-blast+
pip install -q torch transformers scikit-learn scipy pandas numpy matplotlib tqdm requests

# 2. Run 12K ESM-2 scaling (8M / 35M / 150M) + New-392 & Price-149 external benchmarks
python3 enzyfuse_journal_upgrade.py --harvest-expanded --samples-per-class 1500 --max-aa 1000

# 3. Run 5-seed statistical audit, exact McNemar discordant counts & alpha-gamma sensitivity
python3 enzyfuse_12k_stats_audit.py
```

---

## Citation

If you use this codebase or benchmark manifests in your research, please cite:

```bibtex
@article{gopalsamy2026enzyfusenet,
  title   = {EnzyFuse-Net V5: Evolutionary Scale Modeling (ESM-2) Transfer Learning and Dual-Branch Neural-Contrastive Fusion for Remote-Homology Multi-Class Enzyme Classification},
  author  = {Gopalsamy, B. and Swathi, S. and Harish, M. and Kanagalakshmi, S.},
  year    = {2026},
  note    = {Department of Biotechnology, KIT -- Kalaignar Karunanidhi Institute of Technology, Coimbatore, India}
}
```

## License

This project is released under the **MIT License** — see the [LICENSE](https://www.google.com/search?q=LICENSE) file for details.
