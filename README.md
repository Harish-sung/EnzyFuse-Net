# EnzyFuse-Net V6: Full-Depth 12-LayerMix for Multi-Label 4-Digit EC Prediction

Official code, verified 3-seed `split100` benchmark tables, and 300-DPI figures for **EnzyFuse-Net V6** (*Full-Depth Layer Mixing in Compact Protein Language Models Uncovers Bimodal Catalytic Representations for Multi-Label 4-Digit Enzyme Commission Prediction*).

## Quick Run (Kaggle / Colab GPU)
```bash
pip install -q transformers torch scipy pandas tqdm requests
apt-get -qq install -y ncbi-blast+

# 1. Full 3-seed split100 suite on New-392 & Price-149
python3 enzyfuse_v6_4digit_ec.py --split split100 --seeds 42 100 2024

# 2. Companion E-value router sweep & 22 biological double-rescue case studies
python3 enzyfuse_v6_case_studies_and_sweep.py
```

## Contents
- `enzyfuse_v6_4digit_ec.py` — Main 3-seed `split100` training, layer-scope ablation (`L12`, `L9–L12`, `L1–L12`), branch ablation (`ASL`, `ProtoCosFace`, `Dual-Branch`), BLASTp Hybrid, and paired McNemar suite.
- `enzyfuse_v6_case_studies_and_sweep.py` — BLASTp E-value sensitivity sweep (`1e-3` to `1e-100` + Standalone) and per-protein biological case study extractor.
- `results/` — All 7 verified CSV result tables (`New-392`, `Price-149`, 12-layer weights, McNemar tests, E-value sweep, and rescued-enzyme case studies).
- `figures/` — 300-DPI publication figures (`fig1`–`fig4`) and ACS *JCIM* `3.25" x 1.75"` TOC graphic.
