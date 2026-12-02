# Project `CellGemma-Media`

**Single-GPU *in silico* screening of low-cost / food-grade cell culture media, bioreactor DAMP stress buffers, and discrete-time muscle co-culture modeling using Google DeepMind's `google/cellgemma-e4b`.**

> **Research-Only Disclaimer:** All predictions are *in silico* hypotheses requiring wet-lab validation (96-well plate proliferation/viability/RNA-seq).

---

## Architecture & Highlights

1. **Primary Human Skeletal Muscle Reference (`src/muscle_atlas.py`):**
   * Pseudobulked **183,161 cells** from the Human Skeletal Muscle Ageing Atlas (Kedlian et al., *Nature Aging* 2024; CZ CELLxGENE) into 5 tissue-engineering cell types (`MuSC_Myoblast` 20,215; `Myofiber_Myotube` 87,108; `Fibroblast_FAP` 28,767; `Endothelial` 9,508; `Adipocyte` 137) across **19,545 protein-coding genes**.
2. **Week 1 Zero-Retraining MVP Screen (`src/week1_media_screen.py`):**
   * Screened 4 gold-standard growth factors (`FGF2`, `IGF1`, `TGFB1`, `HGF`), 3 DAMP stress controls (`TNF`, `IL1B`, `HMGB1`), 12 low-cost/food-grade-scalable small molecules, natural-log dose ladders (`0.1 → 30 μM`), and all $\binom{5}{2} = 10$ pairwise combinations of the top 5 hits on `MuSC_Myoblast`.
   * **Top Week 1 hits:** `Taurine @ 30 μM` (`$0.008/g` bulk; `#1` upregulated `CCND1`, `+0.111` proliferation, `-0.071` apoptosis/ER stress), `SB431542 @ 10 μM` (`sim_igf1 = +0.177`), and `Beta-Hydroxybutyrate @ 0.3–1 μM` (`$0.05/g` bulk; `sim_igf1 = +0.207`). `DAMP_TNF` stress control ranked dead last (`-0.371`, suppressing proliferation `-0.124`).
   * **Key Phase 1 observation:** Zero-shot Stage 1 DEG lists on primary myoblasts using a cancer-line `mean_delta_global` are sparse for some commodity nutrients — directly motivating Phase 2 decoder calibration.
3. **Minimal Wet-Lab RNA-seq Calibration Panel (`docs/WETLAB_RNASEQ_PANEL.md`):**
   * Budget-minimized **24-sample bulk RNA-seq design** (8 conditions × 3 reps: basal, FGF2+IGF1, 15/40 mM L-lactate, 2/8 mM $\text{NH}_4^+$, lactate+$\text{NH}_4^+$ combo, homologous dead-cell lysate) to train a dedicated Bioprocess `ExpressionDecoder` MLP.
4. **Vivarium-Style Discrete-Time Co-Culture Engine (`src/vivarium_coculture.py`):**
   * Modular `ExtracellularMediaStore` + `CoCultureVivariumEngine` prototype coupling paracrine ligand secretion (`FGF2`, `IGF1`, `HGF`, `VEGFA`, `TGFB1`, `IL6`, `TNF`) and waste accumulation (`L-lactate`, `NH4+`) across discrete timesteps.

---

## Week 1 Visual Summary

![Week 1 Media Pareto Frontier](results/fig1_media_pareto_frontier.png)

## Workstream C: Multi-Cell-Type Muscle Atlas & 72h Vivarium Co-Culture

* Screened 7 key perturbations (`IGF1`, `FGF2`, `TGFB1`, `TNF`, `Taurine@30uM`, `SB431542@10uM`, `Beta_Hydroxybutyrate@1uM`) across 4 primary human skeletal muscle cell types (`MuSC_Myoblast`, `Myofiber_Myotube`, `Fibroblast_FAP`, `Endothelial`) — **28 runs** (`src/week2_multicell_vivarium.py`).
* **Textbook fibroblast biology validated:** `TGFB1` triggered `+0.075` fibrosis in `Fibroblast_FAP`, `TNF` suppressed proliferation (`-0.076`), and **`Taurine @ 30 μM`** (`$0.008/g` bulk food-grade) induced **`+0.036` paracrine growth-factor secretome output** in muscle fibroblasts (`+375` upregulated DEGs).
* Coupled real CellGemma cell-type outputs into `CoCultureVivariumEngine` for 72-hour discrete-time co-culture simulations (`tests/test_media_pipeline.py`: `4/4` passing).

![Multi-Cell-Type Atlas and Vivarium 72h Co-Culture](results/fig2_multicell_vivarium.png)
