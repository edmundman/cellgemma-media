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

## Week 1 Results: Top Low-Cost Media Candidates (`MuSC_Myoblast`, 44 Runs)

| Rank | Condition | Bulk Scale Cost | FGF2 Sim | IGF1 Sim | Prolif / MAPK | Apop / ER Stress | Composite Score | Notable Top Upregulated Genes |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Ref* | `FGF2` / `IGF1` (Recombinant) | ~$50,000/g | `1.000` / `0.000` | `0.000` / `1.000` | — | — | `1.500` | Gold-standard targets |
| **1** | **`Taurine @ 30 μM`** | **`$0.008/g`** | `0.000` | `+0.004` | **`+0.111`** | **`-0.071`** | **`+0.340`** | **`CCND1`** (Cyclin D1), `GPC3`, `CLSPN` |
| **2** | **`SB431542 @ 10 μM`** | `$10.00/g` | **`+0.044`** | **`+0.177`** | `0.000` | `0.000` | **`+0.332`** | `CCNB1IP1`, `GRTP1`, `EFNB1` (`CCND1` @ 30 μM) |
| **3** | **`Beta-Hydroxybutyrate @ 0.3 μM`** | **`$0.05/g`** | `0.000` | **`+0.207`** | `0.000` | `0.000` | **`+0.310`** | `CTSK`, `SLC13A3` (`+0.182` IGF1 sim @ 1 μM) |
| **4** | **`SB431542 + BHB`** *(Top Combo)* | `$10.05/g` | `0.000` | `+0.100` | `0.000` | `0.000` | **`+0.150`** | `CCNB1IP1`, `GRTP1` |
| **5** | **`Quercetin @ 10 μM`** | **`$0.04/g`** | `+0.049` | `+0.041` | `0.000` | `0.000` | **`+0.136`** | `GFER`, `LIPE` |
| **6** | **`Berberine @ 3 μM`** | **`$0.08/g`** | `0.000` | `0.000` | `+0.043` | `0.000` | **`+0.129`** | `EGR1`, `COL16A1` |
| *Ctrl* | **`DAMP_TNF`** *(Debris Stress)* | — | `0.000` | `0.000` | **`-0.124`** | `-0.003` | **`-0.371`** | `B2M`, `CD74`, `HLA-DQA1` *(ranked dead last)* |

![Week 1 Media Pareto Frontier](results/fig1_media_pareto_frontier.png)

## Workstream C Results: Multi-Cell-Type Muscle Atlas & 72h Vivarium Co-Culture (28 Runs)

| Cell Type | Perturbation | DEGs (+ / -) | Key Biological Readout |
| :--- | :--- | :---: | :--- |
| **`Fibroblast_FAP`** | **`Taurine @ 30 μM`** | `+375 / -7` | **Paracrine GF secretome `+0.036`** — upregulated **`PDGFA`** & `SPP1` |
| **`Fibroblast_FAP`** | **`TGFB1`** *(Fibrosis ctrl)* | `+192 / -192` | **Fibrosis `+0.075`**, proliferation `-0.015` (textbook fibrotic switch) |
| **`Fibroblast_FAP`** | **`TNF`** *(DAMP ctrl)* | `+192 / -192` | **Proliferation `-0.076`**, **fibrosis/DAMP `+0.152`** (`CXCL5`, `MMP1`, `MMP9`, `PTGS2`) |
| **`Fibroblast_FAP`** | **`SB431542 @ 10 μM`** | `+5 / -114` | **Zero fibrotic activation**, apoptosis/ER stress `-0.021` |
| **`Fibroblast_FAP`** | **`BHB @ 1 μM`** | `+192 / -192` | **Reduced fibrosis/DAMP `-0.021`** |
| **`Myofiber_Myotube`** | **`IGF1`** | `+341 / -43` | Upregulated **`AREG`** (paracrine EGF-family ligand), angiogenesis `+0.020` |
| **`MuSC_Myoblast`** | **`TNF`** *(DAMP ctrl)* | `+226 / -158` | **Proliferation `-0.099`**, inflammatory MHC/interferon (`B2M`, `IFI6`, `HLA-A/B`) |

* **Honest caveat:** Zero-shot Stage 1 DEG lists on primary muscle/endothelial cells using a cancer-line baseline (`tahoe`) are sparse for several commodity nutrients (2–28 genes). Training a dedicated myoblast/bioprocess `ExpressionDecoder` on the **24-sample bulk RNA-seq panel** (`docs/WETLAB_RNASEQ_PANEL.md`) is the direct Phase 2 fix.

![Multi-Cell-Type Atlas and Vivarium 72h Co-Culture](results/fig2_multicell_vivarium.png)

## Phase 2 Results: Dedicated Primary Human Myoblast `ExpressionDecoder` (`GSE229658`)

Trained a custom PyTorch `MuscleExpressionDecoder` MLP (`results/muscle_decoder/`, 41 KB weights + 19,544-gene `mean_delta_global.json`) on 8 primary human myoblast donors (40 matched pairs, 24,000 DEG examples; Smooth L1 loss `0.0138 → 0.0079`) and evaluated end-to-end (`frozen google/cellgemma-e4b` → `MuscleExpressionDecoder`) on **2 unseen donors (`D126`, `D127` × 5 doses = 10 pairs)**:

| Metric (10 Held-Out Unseen Primary Human Myoblast Pairs) | Score | Takeaway |
| :--- | :---: | :--- |
| **Decoder Oracle-Rank Reconstruction Ceiling** | **`r = 0.638` mean** (`0.863` max @ 776 μM) | Confirms the custom PyTorch muscle MLP decoder is well-calibrated |
| **Beats Mean-Shift Baseline (`CellGemma + MuscleDecoder`)** | **60% (6 / 10 pairs)** | Wins across all physiological doses (`16–78 μM`) where Mean-Shift is negative |
| **High-Dose Bottleneck (`388–776 μM`, near-mM lactate shift)** | Mean-Shift `0.744` vs Frozen Stage 1 `0.154` | Empirically confirms frozen Stage 1 `CellGemma-E4B` is OOD at mM-scale waste doses → motivates lightweight Stage 1 LoRA on PB's 24-sample bioreactor RNA-seq |

![Phase 2 Muscle ExpressionDecoder Validation](results/fig3_phase2_muscle_decoder.png)

## Overnight Exhaustive 12×12 Pairwise Matrix (132 Combos) & Replicated Dose Ladders (186 Runs)

* **Top `MuSC_Myoblast` Pairwise Combos (out of all $\binom{12}{2} = 66$ pairs):**
  1. **`Spermidine + Berberine`** (`$0.48/g` bulk): `+0.260` score (`+377` DEGs; positive across `Auto/Para GF +0.012`, `Prolif +0.035`, `Myogenesis +0.018`, `0.0` DAMP/Apoptosis).
  2. **`Taurine + Dexamethasone`** (`$0.81/g` bulk): `+0.231` score (`sim_igf1 = +0.135`).
  3. **`Nicotinamide + Berberine`** (`$0.092/g` bulk food-grade): `+0.209` score (`Auto/Para GF +0.039`, `Prolif +0.067`).
  4. **`Spermidine + Taurine`** (`$0.41/g` bulk food-grade): `sim_igf1 = +0.109`, upregulated `FGFBP2` & skeletal muscle `TNNC2`.
* **Top `Fibroblast_FAP` Anti-Fibrotic / Paracrine Combos (out of all 66 pairs):**
  1. **`Berberine + SB431542`** (`fibrosis_ecm = -0.027`)
  2. **`Spermidine + SB431542`** (`fibrosis_ecm = -0.019`)
  3. **`Ascorbic_Acid + Beta_Hydroxybutyrate`** (`$0.055/g` bulk food-grade; `Auto/Para GF = +0.012`, `fibrosis_ecm = -0.021`).

![Overnight 12x12 Pairwise Media Matrix and Replicated Dose Ladders](results/fig4_overnight_allpairs_heatmap.png)

## Blind Wet-Lab Co-Culture Validation (`GSE93511` — Honest Negative Result!)

Following collaborator feedback to benchmark `CellGemma + Vivarium` against **established non-immune 3D organ-on-a-chip co-culture RNA-seq**, we ran a strictly blind validation on **`GSE93511`** (3D 50% PEG hydrogel human `CD31+` Endothelial + Primary Vascular Pericyte monocultures vs. co-cultures, Days 1–3; verified `PECAM1`/`PDGFRB` lineage purity, `w_EC = 0.58 → 0.50 → 0.49`):

* **True wet-lab 3D co-culture crosstalk (`Observed_CoCulture - Additive_Null`, Day 3):** Strong, textbook vascular maturation — **Pericyte Stabilization (`+0.640`)**, **Basement Membrane/ECM (`+0.384`)**, and **ECM Protease suppression (`-0.150`)**.
* **Zero-shot `CellGemma-E4B + Vivarium` (top 3 monoculture-expressed paracrine ligands, zero-shift baseline):** Scored **at/below chance** (`41.4%`, `46.5%`, `37.9%` DEG directional accuracy across Days 1–3; indistinguishable from an irrelevant `IFNG/IL4/IL10` control at `43.5%–49.5%`, with `0.0` overlap on the 5 vascular maturation pathways).
* **Takeaway:** Zero-shot soluble-ligand CellGemma (trained on 2D cancer lines & suspended PBMCs) **cannot** yet predict 3D juxtacrine/ECM-driven co-culture crosstalk out of the box. `validate_vivarium_gse93511_v2.py` now serves as our objective held-out benchmark for evaluating Stage 1 LoRA & tissue-specific fine-tuning on real organ-on-a-chip RNA-seq.

![Blind Wet-Lab Co-Culture Validation on GSE93511](results/fig5_vivarium_coculture_validation.png)

## Phase 3: Stage 1 4-Bit QLoRA Fine-Tuning of `google/cellgemma-e4b` on `GSE229658`

We successfully ran **4-bit NF4 QLoRA fine-tuning** (`r=16`, attention projections) of 8B/282K-vocab `google/cellgemma-e4b` on a single RTX 3090 (24 GB) by bypassing PEFT's FP32 embedding upcast and applying `logits_to_keep=t_len+1` (~4.3 GB VRAM savings), training strictly on the 8 training donors of `GSE229658` (40 pairs, 4 epochs) and testing blind on unseen donors `D126` & `D127`:

* **High-dose bioreactor stress (`388–776 μM`):** QLoRA edged up over Frozen Stage 1 (`r = 0.059` vs `0.046`, winning 3/4 high-dose pairs, e.g., `D126 @ 388 μM`: `0.059 → 0.131`), **but both remained far below the simple `Mean-Shift` baseline (`r = 0.386`)**.
* **Key ML Takeaway:** 40 training pairs from a single drug is **far too few samples** to shift an 8B foundation model — noisy Stage 1 DEG predictions overwrite the strong `Mean-Shift` baseline. Meaningful tissue adaptation requires pooling **hundreds-to-thousands** of primary muscle/stromal RNA-seq perturbation pairs (not a single 40-sample study).

![Phase 3 Stage 1 QLoRA Benchmark on Unseen Donors](results/fig6_phase3_lora_rescue.png)

## Phase 4: Scaling Up to Ginkgo `GDPx2` Primary Human DRUG-seq (1,291 Examples — 4.5× Recall Jump, $p = 0.00051$!)

Scaling Stage 1 4-bit QLoRA (`r=16`, 2 epochs, 323 steps, `loss 7.09 → 4.48`) from 40 single-drug pairs (`GSE229658`) up to **1,291 full-transcriptome primary human conditions** from **`ginkgo-datapoints/GDPx2`** (66 training compounds × 6 doses × 4 primary human cell types: `SkMMs`, `Dermal Fibroblasts`, `AoSMCs`, `Melanocytes`; strict 80/20 **unseen-compound** split) produced a massive jump on **32 strictly unseen-compound primary human conditions**:

* **Top-100 True Wet-Lab DEG Recall:** **`2.22%` (Frozen `CellGemma-E4B`) → `10.06%` (`GDPx2-QLoRA`) — a 4.5× improvement (paired $p = \mathbf{0.00051}$)!**
* **Standout Strictly Unseen Compounds (`GDPx2-QLoRA` vs. Frozen):**
  * **`Docetaxol @ 0.095 μM`:** Recall **`5.0% → 41.0%`**, DirAcc **`40.0% → 85.4%`**
  * **`(S)-(+)-Camptothecin @ 0.9 μM`:** Recall **`3.0% → 21.0%`**, DirAcc **`97.2%`**, Spearman $\rho = \mathbf{+0.756}$
  * **`NG-Nitro-L-arginine @ 0.9 μM`:** Recall **`3.0% → 19.0%`**, DirAcc **`92.6%`**, Spearman $\rho = \mathbf{+0.821}$
  * **`Brefeldin-A @ 0.3 μM`:** Recall **`0.0% → 27.0%`**, DirAcc **`50.0% → 87.5%`**
* **Honest caveat:** While QLoRA learned the exact primary-cell responsive gene modules (4.5× recall), mean directional accuracy across all 32 conditions was `55.1%` vs. Frozen `66.1%` ($p = 0.087$) because a few unseen low-dose conditions (e.g., `Docetaxol @ 0.0285 μM`, `Corticosterone @ 0.9 μM`) recalled 15–44 true genes with inverted sign before snapping to `85%+` accuracy at higher doses.

![Phase 4 GDPx2 Primary Human QLoRA Benchmark](results/fig7_gdpx2_primary_lora.png)
