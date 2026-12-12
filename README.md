# EnzyFuse-Net V5

**Evolutionary Scale Modeling (ESM-2) Transfer Learning and Dual-Branch Neural-Contrastive Fusion for Remote-Homology Multi-Class Enzyme Classification**

**Authors:** Gopalsamy B\* (`gopalsamy.kit@gmail.com`), Swathi S (`swathisivakumar004@gmail.com`), Harish M (`harish20thc@gmail.com`), Kanagalakshmi S (`kanagalakshmis459@gmail.com`)  
**Affiliation:** Department of Biotechnology, KIT – Kalaignar Karunanidhi Institute of Technology, Coimbatore – 641402, Tamil Nadu, India  
*\*Corresponding Author*

## Overview

**EnzyFuse-Net V5** is a parameter-efficient, single-GPU transfer learning framework for remote-homology multi-class Enzyme Commission (EC) prediction across all seven IUBMB catalytic classes (**EC 1–7**, including **EC 7 Translocases**) plus manually reviewed **Non-Enzyme** negative controls.

It pairs frozen **ESM-2** protein language model embeddings (`8M`, `35M`, `150M`) with two lightweight trainable projection heads (232K–396K trainable parameters):
- **Branch 4A (Discriminative GELU Head):** `Linear(d -> 256 -> 128 -> 8)` with `BatchNorm1d`, `GELU`, progressive dropout, and label-smoothed cross-entropy (`ε = 0.05`).
- **Branch 4B (Supervised Contrastive Prototype Head):** `Linear(d -> 256 -> 128)` with `LayerNorm` and `L2`-normalized class centroids (`τ = 0.1`), fused with Branch 4A via validation-tuned power scaling (`γ`) and convex combination (`α`).

All experiments run end-to-end on a single consumer **NVIDIA T4 GPU (≤ 1.75 GB peak VRAM)** and reproduce bit-for-bit across Google Colab and Kaggle GPU runtimes.

## Key Verified Results (`N = 12,000`, `80–1,000 aa`, `<40%` CD-HIT)

Partitioning via global `cd-hit -c 0.40 -n 2` yields **8,557 train / 1,718 validation / 1,725 test** sequences with zero train–test pairs sharing ≥40% sequence identity.

### 1. Alignment Baselines, Five-Seed ESM-2 Scaling & Zero-Overlap External Benchmarks
| Model / ESM-2 Backbone | Trainable Params | `<40%` Test / 5-Seed Acc | `<40%` OvR AUC | New-392 (`N=366`) L1 Acc | Price-149 (`N=149`) L1 Acc | Speed / Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 20-D AAC Random Forest | — | 37.45% | — | — | — | CPU |
| NCBI BLASTp (`E ≤ 1e-3`, `NO_HIT`=miss) | — | 72.41% (`1,249/1,725`) | — | — | — | CPU (`21.6% NO_HIT`) |
| **ESM-2 8M** (`320-D`) | 232,456 | 75.01 ± 0.69% | 94.33% | 77.05% | 69.13% | 16.36 ms / 1,742 MB |
| **ESM-2 35M** (`480-D`) | 314,376 | 80.54 ± 0.51% (`80.87%` S42) | 96.01% | **83.61%** | **73.15%** | 44.09 ms / 1,409 MB |
| **ESM-2 150M** (`640-D`) | 396,296 | **83.56 ± 0.70%** | **96.65%** | 79.78% | 65.10% | 135.69 ms / 1,424 MB |

> **Key Findings:**
> - **vs. NCBI BLASTp (`N_test = 1,725`):** `ESM-2 35M Dual-Branch V5` surpasses NCBI BLASTp by **`+8.46%`** (`80.87%` vs. `72.41%`; paired McNemar **`n10 = 239, n01 = 93, χ² = 63.33, p = 1.75 × 10⁻¹⁵`**).
> - **OOD Generalization Crossover:** While `ESM-2 150M` maximizes in-distribution `<40%` accuracy, intermediate **`ESM-2 35M`** achieves the strongest zero-overlap external accuracy on **both** CLEAN benchmarks (`+3.83%` on New-392 and `+8.05%` on Price-149 over 150M) while running **3.1× faster** under **1.41 GB VRAM**.

### 2. Branch Ablation & Exact Paired McNemar Tests (`N_test = 1,725`)
- **ESM-2 8M:** Dual-V5 `75.01 ± 0.69%` vs. GELU `74.68 ± 0.68%` (`n10=18, n01=9, p=0.124`) and SupCon `73.36 ± 0.84%` (`n10=70, n01=64, p=0.666`)
- **ESM-2 35M:** Dual-V5 `80.54 ± 0.51%` vs. GELU `79.83 ± 0.36%` (**`n10=49, n01=27, χ²=5.80, p=0.0160`**) and SupCon `79.98 ± 0.32%` (`n10=29, n01=23, p=0.488`)
- **ESM-2 150M:** Dual-V5 `83.56 ± 0.70%` vs. GELU `83.26 ± 0.66%` (`n10=28, n01=19, p=0.243`) and SupCon `82.63 ± 0.31%` (**`n10=46, n01=21, χ²=8.60, p=0.0034`**)

### 3. Per-Class Performance, Sensitivity & 109 Verified Twilight-Zone Recoveries (`ESM-2 35M`)
- **Top classes:** EC 7 Translocases (**94.83% F1**, **99.38% OvR AUC**), EC 1 Oxidoreductases (86.23% F1, 98.08% AUC), EC 6 Ligases (85.61% F1, 95.22% AUC), Non-Enzyme Control (84.14% F1, 97.42% AUC).
- **25-point `α × γ` sensitivity sweep:** Test accuracy stays within a tight **1.57% band** (`79.71%–81.28%`), peaking at **81.28%** (`α = 0.45, γ = 1.00`).
- **109 Verified `<40%` BLASTp-Miss / Dual-V5-Win Enzymes:** Includes *C. elegans* NADH-ubiquinone oxidoreductase chain 6 (`P24885`, EC 7.1.1.2, 88.92%), human RING finger protein 37 (`O94941`, EC 2.3.2.27, 87.74%), human CPPED1 phosphatase (`Q9BRF8`, EC 3.1.3.16, 87.12%), human guanidinoacetate N-methyltransferase (`Q14353`, EC 2.1.1.2, 86.81%), and 737-aa human muscle glycogen synthase (`P13807`, EC 2.4.1.11, 86.76%).

## Repository Contents

| File | Description |
| :--- | :--- |
| `enzyfuse_journal_upgrade.py` | 12K (`80–1,000 aa`) ESM-2 `8M / 35M / 150M` scaling study + zero-overlap `New-392` & `Price-149` external validation |
| `enzyfuse_12k_stats_audit.py` | Self-contained 5-seed stability (`Seeds 42–46`), 95% Wilson CIs, exact paired McNemar discordant counts (`n10`, `n01`), per-class AUC, and `α × γ` sensitivity sweep |
| `enzyfuse_12k_blastp_and_cm.py` | Self-contained 12K `<40%` NCBI BLASTp (`E ≤ 1e-3`) comparison, 8 × 8 confusion matrix, and UniProt-verified twilight-zone case-study audit |
| `uniprot_enzyfuse_benchmark_accessions.csv` | Curated 12,000-protein UniProtKB/Swiss-Prot accession manifest and labels |
| `journal_table_*.csv` & `audit_12k_*.csv` | Exported empirical result tables from live GPU runs |
| `fig_esm2_scaling_pareto.png` & `fig_12k_35m_confusion_matrix.png` | 300-DPI Pareto and 12K confusion matrix figures |

## Quick Start (Google Colab / Kaggle GPU)

```bash
# 1. Install dependencies
apt-get -qq install -y cd-hit ncbi-blast+
pip install -q torch transformers scikit-learn scipy pandas numpy matplotlib tqdm requests

# 2. Run 12K ESM-2 scaling (8M / 35M / 150M) + New-392 & Price-149 external benchmarks
python3 enzyfuse_journal_upgrade.py --harvest-expanded --samples-per-class 1500 --max-aa 1000

# 3. Run 5-seed statistical audit, exact McNemar discordant counts & alpha-gamma sensitivity
python3 enzyfuse_12k_stats_audit.py

# 4. Run 12K NCBI BLASTp baseline, 8x8 confusion matrix & twilight-zone biological audit
python3 enzyfuse_12k_blastp_and_cm.py
```

## License

Released under the [MIT License](https://www.google.com/search?q=LICENSE).
