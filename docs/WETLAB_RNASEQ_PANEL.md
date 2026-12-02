# Minimal Low-Cost Bulk RNA-seq Panel for Training a Bioprocess `ExpressionDecoder`

**Purpose:** Calibrate `google/cellgemma-e4b` (frozen backbone) to mM-scale industrial bioreactor stressors (**L-lactate**, **ammonium**, **dead-cell debris**) and **muscle/fibroblast culture media** via a lightweight PyTorch `ExpressionDecoder` MLP.

**Total Budget:** **24 samples** (8 conditions × 3 biological replicates) → ~$2,500–$4,000 USD at standard commercial bulk RNA-seq pricing (20M paired-end 150 bp reads/sample, poly-A selection, strand-specific).

---

## 1. Recommended 24-Sample Experimental Matrix

**Cell context:** Primary human (or bovine/porcine with 1:1 human ortholog mapping) skeletal muscle myoblasts (proliferating, ~60–70% confluency in standardized basal serum-free medium, e.g., DMEM/F12 + basal salts/amino acids, 24 h exposure before harvest).

| # | Condition | Concentration / Treatment | Reps | Role in Training / Calibration |
| :-: | :--- | :--- | :-: | :--- |
| **1** | **Basal Unperturbed Control** | Basal serum-free medium (vehicle only) | 3 | Mandatory `Source:` baseline + LFC anchor |
| **2** | **Gold-Standard Growth Control** | Recombinant `FGF2` (10 ng/mL) + `IGF1` (50 ng/mL) | 3 | Positive proliferation/anabolic target anchor |
| **3** | **L-Lactate (Moderate)** | 15 mM Sodium L-lactate (pH-buffered to 7.4) | 3 | Early bioreactor accumulation response |
| **4** | **L-Lactate (High)** | 40 mM Sodium L-lactate (pH-buffered to 7.4) | 3 | High-density bioreactor stress ceiling |
| **5** | **Ammonium (Moderate)** | 2 mM $\text{NH}_4\text{Cl}$ | 3 | Early ammonia toxicity threshold |
| **6** | **Ammonium (High)** | 8 mM $\text{NH}_4\text{Cl}$ | 3 | Severe bioreactor ammonia stress |
| **7** | **Combined Waste Stress** | 30 mM L-lactate + 5 mM $\text{NH}_4\text{Cl}$ | 3 | Tests nonlinear waste-metabolite interaction |
| **8** | **Dead-Cell Debris / DAMP** | Sonicated/freeze-thaw homologous cell lysate (10% v/v equiv.) | 3 | Real sterile inflammatory/DAMP bioreactor debris |

### Optional +12-Sample Expansion (36 Samples Total — Highly Recommended if Budget Allows)
Add 4 high-value media/stress conditions (×3 reps each) to dramatically improve generalization:
* **9. Acidosis / Low-pH L-lactate:** 30 mM L-lactic acid (unbuffered, pH ~6.8) — decouples *lactate anion* signaling from *pH* stress.
* **10. Fibroblast Co-Culture / Conditioned Medium:** Fibroblast-conditioned basal medium — calibrates paracrine secretome crosstalk.
* **11–12. Two Cheap Small-Molecule Candidates** (from our Week 1 *in silico* screen, e.g., `Spermidine` 10 μM + top MAPK/anabolic mimic) — provides direct wet-lab ground truth for small-molecule transfer!

---

## 2. Minimal QC & Metadata Requirements (Critical for CellGemma Alignment)
1. **Sequencing depth:** $\ge 20\text{M}$ paired-end reads/sample (raw FASTQ + unnormalized gene-level raw count matrix via STAR + featureCounts or Salmon).
2. **Mandatory paired viability readout:** Measure cell count + viability (e.g., Trypan Blue / CellTiter-Glo / LDH) on matched parallel wells at 24 h so we can separate *viable stress adaptation* from *acute cytotoxicity*.
3. **Media chemistry log:** Record exact starting/ending pH, osmolarity (mOsm/kg), lactate, and $\text{NH}_4^+$ concentrations for each condition.
4. **Gene IDs:** Provide Ensembl IDs + HGNC symbols (if bovine/porcine, we apply deterministic Ensembl BioMart 1:1 human ortholog mapping and log mapping coverage).

---

## 3. How This Trains the Bioprocess `ExpressionDecoder`
* **Freeze `google/cellgemma-e4b`** (no expensive full-model fine-tuning required).
* Compute `mean_delta_global.json` across the 7 perturbed conditions relative to Condition 1 (Basal Control).
* Train the lightweight PyTorch `ExpressionDecoder` MLP (`BatchNorm1d` + `Linear/ReLU` + non-negative ELU-like delta head) using **leave-one-condition-out cross-validation** (~10 minutes on a single RTX 3090), verifying that it beats the mean-shift baseline (Pearson $\Delta$) on held-out conditions before running full-scale virtual media screens.
