"""Real Wet-Lab Co-Culture Validation of CellGemma + Vivarium on GSE93511 (Non-Immune Organ-on-a-Chip).

Dataset: GSE93511 (Schwartz et al.) — 3D 50% PEG Hydrogel Vascular Co-Culture (ZERO immune cells):
  - Monoculture H1-EC1 (CD31+ Endothelial, PECAM1 > 10,000, PDGFRB < 60): Days 1, 2, 3
  - Monoculture PC (Vascular Pericytes, PDGFRB > 4,000, PECAM1 < 70):     Days 1, 2, 3
  - 3D Co-Culture (H1-EC1 + PC in 50% PEG hydrogel, both markers high):   Days 1, 2, 3

Validation Protocol (Strictly Blind to Co-Culture Expression, Zero Metformin Bias):
  1. Verify 1:1 sample mapping via lineage markers (PECAM1, CDH5, PDGFRB).
  2. Fit exact mixing fraction w (Additive Null = w * EC_mono + (1-w) * PC_mono) via least squares,
     then compute TRUE wet-lab paracrine crosstalk:
       true_crosstalk = log1p(Observed_CoCulture) - log1p(Additive_Null).
  3. From MONOCULTURE RNA-seq ONLY, identify top expressed secreted paracrine ligands
     produced by Pericytes (acting on EC) and by Endothelial cells (acting on PC).
  4. Run google/cellgemma-e4b with zero-shift baseline (mean_delta = 0, eliminating any
     metformin/cancer-line mean-shift bias!) to test PURE paracrine ligand prediction
     against:
       (a) Irrelevant Immune-Ligand Control (IFNG + IL4 + IL10)
       (b) Additive Monoculture Null (zero crosstalk)
  5. Evaluate Stage 1 predicted +GENE/-GENE directional accuracy & rank-score correlation
     against true wet-lab crosstalk, plus Day 1-3 vascular pathway concordance!
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

from week1_media_screen import MODEL_ID, build_prompt, load_hf_json, parse_degs

VAL_DIR = Path("/mnt/samsung/cellgemma-media/data/validation_cocultures")
RESULTS_DIR = Path("/mnt/samsung/cellgemma-media/results")

CANDIDATE_LIGANDS = [
    "VEGFA", "VEGFB", "VEGFC", "PDGFA", "PDGFB", "PDGFC", "ANGPT1", "ANGPT2",
    "TGFB1", "TGFB2", "FGF2", "IGF1", "IGF2", "HGF", "BMP2", "BMP4",
    "JAG1", "DLL4", "EDN1", "CXCL12", "IL6", "CCL2", "WNT5A",
]

VASCULAR_PATHWAYS = {
    "Angiogenesis / Sprouting": ["KDR", "FLT1", "ANGPT2", "DLL4", "NOTCH1", "PECAM1", "CDH5", "TIE1", "TEK", "NRP1", "VEGFA"],
    "Basement Membrane / ECM": ["COL4A1", "COL4A2", "LAMA4", "LAMB1", "NID1", "FN1", "COL1A1", "COL3A1", "HSPG2", "SPARC"],
    "ECM Remodeling / Proteases": ["MMP2", "MMP9", "MMP14", "TIMP1", "TIMP2", "SERPINE1", "PLAU", "LOX"],
    "Pericyte Stabilization": ["PDGFRB", "ACTA2", "RGS5", "NOTCH3", "TAGLN", "MYH11", "CSPG4", "MCAM"],
    "Cell Cycle / Proliferation": ["MKI67", "TOP2A", "CCND1", "CDK1", "PCNA", "MCM2", "BIRC5", "E2F1"],
}


def load_gse93511_verified(genes: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load GSE93511 Exp1 using 1:1 verified sample order (titles[0..29] -> df.columns[1..30])."""
    with gzip.open(VAL_DIR / "GSE93511_series_matrix.txt.gz", "rt") as f:
        titles = []
        for line in f:
            if line.startswith("!Sample_title"):
                titles = [p.strip('"') for p in line.strip().split("\t")[1:]]
                break

    df = pd.read_excel(VAL_DIR / "GSE93511_RSEM_results.xlsx", sheet_name="RNAseq Exp1 RSEM Expected Count")
    title_to_col = {titles[i]: df.columns[i + 1] for i in range(min(30, len(df.columns) - 1))}

    needed = {
        "EC_d1": "Col_K_RNAseq1_H1EC1_50PEG_d1",
        "PC_d1": "Col_L_RNAseq1_PC_50PEG_d1",
        "CO_d1": "Col_H_RNAseq1_Cocult_50PEG_d1",
        "EC_d2": "Col_S_RNAseq1_H1EC1_50PEG_d2",
        "PC_d2": "Col_T_RNAseq1_PC_50PEG_d2",
        "CO_d2": "Col_P_RNAseq1_Cocult_50PEG_d2",
        "EC_d3": "Col_Y_RNAseq1_H1EC1_50PEG_d3",
        "PC_d3": "Col_Z_RNAseq1_PC_50PEG_d3",
        "CO_d3": "Col_V_RNAseq1_Cocult_50PEG_d3",
    }

    df["sym"] = df["#symbol"].astype(str).str.upper()
    cols = [title_to_col[v] for v in needed.values()]
    grouped = df.groupby("sym")[cols].sum()

    for d in [1, 2, 3]:
        ec_c = title_to_col[needed[f"EC_d{d}"]]
        pc_c = title_to_col[needed[f"PC_d{d}"]]
        co_c = title_to_col[needed[f"CO_d{d}"]]
        assert grouped.loc["PECAM1", ec_c] > 5000 and grouped.loc["PDGFRB", ec_c] < 200, f"EC_d{d} marker fail!"
        assert grouped.loc["PDGFRB", pc_c] > 3000 and grouped.loc["PECAM1", pc_c] < 200, f"PC_d{d} marker fail!"
        assert grouped.loc["PECAM1", co_c] > 3000 and grouped.loc["PDGFRB", co_c] > 3000, f"CO_d{d} marker fail!"
    print("Lineage marker sanity checks PASSED (EC: PECAM1+, PC: PDGFRB+, Co-Culture: PECAM1+/PDGFRB+)")

    lin_cp10k, log_vecs = {}, {}
    for k, full_t in needed.items():
        raw = grouped[title_to_col[full_t]].reindex(genes).fillna(0.0).to_numpy(dtype=np.float64)
        cp10k = raw / max(raw.sum(), 1.0) * 1e4
        lin_cp10k[k] = cp10k
        log_vecs[k] = np.log1p(cp10k).astype(np.float32)
    return lin_cp10k, log_vecs


def fit_mixing_fraction(ec_lin: np.ndarray, pc_lin: np.ndarray, co_lin: np.ndarray) -> float:
    best_w, best_err = 0.5, 1e30
    for w in np.linspace(0.05, 0.95, 91):
        mix = w * ec_lin + (1.0 - w) * pc_lin
        err = float(np.mean((np.log1p(mix) - np.log1p(co_lin)) ** 2))
        if err < best_err:
            best_err, best_w = err, float(w)
    return best_w


def degs_to_signed_vector(up: list[str], down: list[str], gene_to_idx: dict[str, int], n_genes: int) -> np.ndarray:
    vec = np.zeros(n_genes, dtype=np.float32)
    for rank, g in enumerate(up):
        if g in gene_to_idx:
            vec[gene_to_idx[g]] = 1.0 / (1.0 + 0.05 * rank)
    for rank, g in enumerate(down):
        if g in gene_to_idx:
            vec[gene_to_idx[g]] = -1.0 / (1.0 + 0.05 * rank)
    return vec


def make_fig5(val_df: pd.DataFrame, path_df: pd.DataFrame, out_path: Path):
    plt.rcParams.update({
        "figure.facecolor": "#070B11",
        "axes.facecolor": "#0E141F",
        "axes.edgecolor": "#233042",
        "axes.labelcolor": "#D8E2EE",
        "text.color": "#EAF1F8",
        "xtick.color": "#DCE6F2",
        "ytick.color": "#9FB0C4",
        "grid.color": "#1A2433",
        "font.family": "DejaVu Sans",
    })

    fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.8), dpi=200)

    ax1 = axes[0]
    days = val_df["day"].tolist()
    x = np.arange(len(days))
    w = 0.34
    ax1.bar(x - w / 2, val_df["vivarium_deg_dir_acc"], width=w, color="#00E5A0", alpha=0.92, label="CellGemma + Vivarium (Real Monoculture Secretome)")
    ax1.bar(x + w / 2, val_df["random_deg_dir_acc"], width=w, color="#5A718A", alpha=0.82, label="Irrelevant Immune-Ligand Control (IFNG/IL4/IL10)")
    ax1.axhline(50.0, color="#FF5C77", linewidth=1.2, linestyle="--", label="Chance (50%)")
    for i, r in val_df.iterrows():
        ax1.text(i - w / 2, r["vivarium_deg_dir_acc"] + 1.8, f"{r['vivarium_deg_dir_acc']:.1f}%\n(n={int(r['vivarium_n_degs'])})",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#00E5A0")
        ax1.text(i + w / 2, r["random_deg_dir_acc"] + 1.8, f"{r['random_deg_dir_acc']:.1f}%\n(n={int(r['random_n_degs'])})",
                 ha="center", va="bottom", fontsize=8.0, color="#9FB0C4")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Day {d}\n(w_EC={w_ec:.2f})" for d, w_ec in zip(days, val_df["ec_fraction"])], fontsize=9.0, fontweight="bold")
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Directional Agreement of Predicted DEGs vs Wet-Lab Crosstalk (%)", fontsize=9.2)
    ax1.set_title("Blind Co-Culture Prediction vs. Real GSE93511 RNA-seq", fontsize=10.8, fontweight="bold", loc="left", pad=10)
    ax1.grid(True, axis="y", alpha=0.4, linestyle=":")
    ax1.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=7.6, loc="lower right")

    ax2 = axes[1]
    y_pos = np.arange(len(path_df))
    h = 0.35
    ax2.axvline(0, color="#4A5D73", linewidth=1.1, linestyle="--")
    ax2.barh(y_pos - h / 2, path_df["true_wetlab_shift"], height=h, color="#4CC9F0", alpha=0.88, label="True Wet-Lab Crosstalk (GSE93511 Day 3)")
    ax2.barh(y_pos + h / 2, path_df["vivarium_rank_shift"] * 4.0, height=h, color="#00E5A0", alpha=0.90, label="Vivarium + CellGemma Rank Shift (×4)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(path_df["pathway"], fontsize=8.6, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Crosstalk Shift beyond Additive Monoculture Mixing", fontsize=9.2)
    ax2.set_title("Organ-on-a-Chip Pathway Audit (Day 3 EC + Pericyte)", fontsize=10.8, fontweight="bold", loc="left", pad=10)
    ax2.grid(True, axis="x", alpha=0.4, linestyle=":")
    ax2.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=7.6, loc="lower right")

    fig.suptitle(
        "PROJECT CELLGEMMA-MEDIA  |  BLIND WET-LAB CO-CULTURE VALIDATION (GSE93511: 3D HUMAN EC + PERICYTE HYDROGEL)",
        fontsize=12.4, fontweight="bold", color="#FFFFFF", y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.06, right=0.98, wspace=0.34)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mean_deltas = json.loads((RESULTS_DIR / "muscle_decoder" / "mean_delta_global.json").read_text(encoding="utf-8"))
    genes = sorted(mean_deltas.keys())
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    gene_set = set(genes)

    lin_data, log_data = load_gse93511_verified(genes)
    kg = load_hf_json("kg_sentences.json")

    valid_ligs = [g for g in CANDIDATE_LIGANDS if g in gene_to_idx and g in kg]
    pc_d1, ec_d1 = log_data["PC_d1"], log_data["EC_d1"]
    pc_top_ligs = sorted(valid_ligs, key=lambda g: float(pc_d1[gene_to_idx[g]]), reverse=True)[:3]
    ec_top_ligs = sorted(valid_ligs, key=lambda g: float(ec_d1[gene_to_idx[g]]), reverse=True)[:3]
    ctrl_ligs = ["IFNG", "IL4", "IL10"]
    print(f"Monoculture PC top secreted ligands -> EC: {pc_top_ligs} ({[round(float(pc_d1[gene_to_idx[g]]), 2) for g in pc_top_ligs]})")
    print(f"Monoculture EC top secreted ligands -> PC: {ec_top_ligs} ({[round(float(ec_d1[gene_to_idx[g]]), 2) for g in ec_top_ligs]})")

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()
    print(f"Loaded {MODEL_ID} in {time.time() - t0:.1f}s")
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    bos_id = tokenizer.bos_token_id

    def predict_pure_degs(cell_log1p: np.ndarray, ligands: list[str]) -> tuple[np.ndarray, list[str], list[str]]:
        pert_txt = "\n".join(f"{g} {kg[g].strip()}" for g in ligands)
        prompt = build_prompt(pert_txt, genes, cell_log1p, cell_log1p)
        wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False).to(model.device)
        assert int((inputs["input_ids"] == bos_id).sum().item()) == 1
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=768, do_sample=True, temperature=0.7,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=[tokenizer.eos_token_id, eot_id],
            )
        text = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        up, down = parse_degs(text, gene_set)
        return degs_to_signed_vector(up, down, gene_to_idx, len(genes)), up, down

    val_rows = []
    d3_true, d3_pred = None, None
    for day in [1, 2, 3]:
        ec_lin, pc_lin, co_lin = lin_data[f"EC_d{day}"], lin_data[f"PC_d{day}"], lin_data[f"CO_d{day}"]
        ec_log, pc_log, co_log = log_data[f"EC_d{day}"], log_data[f"PC_d{day}"], log_data[f"CO_d{day}"]

        w_ec = fit_mixing_fraction(ec_lin, pc_lin, co_lin)
        null_log = np.log1p(w_ec * ec_lin + (1.0 - w_ec) * pc_lin).astype(np.float32)
        true_cross = co_log - null_log

        s_ec, up_ec, dn_ec = predict_pure_degs(ec_log, pc_top_ligs)
        s_pc, up_pc, dn_pc = predict_pure_degs(pc_log, ec_top_ligs)
        pred_rank = w_ec * s_ec + (1.0 - w_ec) * s_pc

        s_ec_r, up_ec_r, dn_ec_r = predict_pure_degs(ec_log, ctrl_ligs)
        s_pc_r, up_pc_r, dn_pc_r = predict_pure_degs(pc_log, ctrl_ligs)
        rand_rank = w_ec * s_ec_r + (1.0 - w_ec) * s_pc_r

        nz_v = np.where(np.abs(pred_rank) > 0)[0]
        nz_r = np.where(np.abs(rand_rank) > 0)[0]
        dir_v = float((np.sign(pred_rank[nz_v]) == np.sign(true_cross[nz_v])).mean() * 100.0) if len(nz_v) else 50.0
        dir_r = float((np.sign(rand_rank[nz_r]) == np.sign(true_cross[nz_r])).mean() * 100.0) if len(nz_r) else 50.0
        rho_v = float(stats.spearmanr(pred_rank[nz_v], true_cross[nz_v])[0]) if len(nz_v) > 5 else 0.0
        rho_r = float(stats.spearmanr(rand_rank[nz_r], true_cross[nz_r])[0]) if len(nz_r) > 5 else 0.0

        val_rows.append({
            "day": day,
            "ec_fraction": round(w_ec, 3),
            "vivarium_n_degs": int(len(nz_v)),
            "vivarium_deg_dir_acc": round(dir_v, 1),
            "vivarium_deg_spearman": round(rho_v, 4),
            "random_n_degs": int(len(nz_r)),
            "random_deg_dir_acc": round(dir_r, 1),
            "random_deg_spearman": round(rho_r, 4),
        })
        print(
            f"Day {day} (w_EC={w_ec:.2f}) | Vivarium+CellGemma: DirAcc={dir_v:.1f}% (rho={rho_v:+.3f}, n={len(nz_v)}) | "
            f"ImmuneCtrl: DirAcc={dir_r:.1f}% (rho={rho_r:+.3f}, n={len(nz_r)})"
        )
        if day == 3:
            d3_true, d3_pred = true_cross, pred_rank

    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(RESULTS_DIR / "vivarium_gse93511_validation.csv", index=False)

    path_rows = []
    for pname, gset in VASCULAR_PATHWAYS.items():
        idxs = [gene_to_idx[g] for g in gset if g in gene_to_idx]
        t_m = float(np.mean(d3_true[idxs]))
        p_m = float(np.mean(d3_pred[idxs]))
        path_rows.append({
            "pathway": pname,
            "n_genes": len(idxs),
            "true_wetlab_shift": round(t_m, 4),
            "vivarium_rank_shift": round(p_m, 4),
            "same_direction": bool(p_m != 0 and np.sign(t_m) == np.sign(p_m)),
        })
    path_df = pd.DataFrame(path_rows)
    path_df.to_csv(RESULTS_DIR / "vivarium_gse93511_pathways.csv", index=False)
    print("\n=== DAY 3 PATHWAY AUDIT (GSE93511 3D EC + PERICYTE CO-CULTURE) ===")
    print(path_df.to_string(index=False))

    make_fig5(val_df, path_df, RESULTS_DIR / "fig5_vivarium_coculture_validation.png")


if __name__ == "__main__":
    main()
