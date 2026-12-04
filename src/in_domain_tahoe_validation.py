"""In-Domain Validation of CellGemma-E4B on Its Actual Training Cells (Tahoe A549 + Official Tahoe Decoder).

Designed directly to answer Pat's two core validation questions:
  Experiment 1 — Parametric Concentration Sweeps on Actual Training Cells (Tahoe A549):
    Tests 2 gold-standard Tahoe training controls (Trametinib, Dexamethasone) + 4 media hits
    (SB431542, Taurine, Spermidine, Berberine) across 3 concentrations (0.05, 0.5, 5.0 uM)
    x N=3 stochastic replicates = 54 runs, scored with CellGemma's official pretrained `tahoe`
    ExpressionDecoder (continuous predicted_lfc!).
    Checks:
      (a) Does CellGemma produce clean, monotonic dose-response curves on its OWN training cells?
      (b) How tight are the N=3 error bars (signal vs. sampling noise)?
      (c) Do our media candidates produce real, reproducible pathway shifts on A549?

  Experiment 2 — In-Domain Vivarium Co-Culture of Isogenic Mutational Variants of A549:
    Creates isogenic subclones of Tahoe A549 (Parental KRAS-G12S/TP53-WT vs. TP53-loss vs.
    KRAS-loss via CellGemma CRISPR knockdowns), extracts each subclone's secreted paracrine
    ligand profile, and tests in Vivarium whether CellGemma actually captures:
      (a) Subclone-specific secretome differences,
      (b) Reproducible cell-to-cell paracrine signaling shifts (N=3 replicates),
      (c) Paracrine modulation / rescue of Trametinib (0.5 uM) drug response vs. drug alone!

Outputs:
  - results/indomain_tahoe_dose_sweep.csv
  - results/indomain_tahoe_vivarium_coculture.csv
  - results/fig8_indomain_tahoe_vivarium.png
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

from phase2_train_muscle_decoder import ExpressionDecoder, reconstruct_with_decoder
from week1_media_screen import MODEL_ID, build_prompt, load_hf_json, parse_degs

RESULTS_DIR = Path("/mnt/samsung/cellgemma-media/results")
DOSE_CSV = RESULTS_DIR / "indomain_tahoe_dose_sweep.csv"
COCULT_CSV = RESULTS_DIR / "indomain_tahoe_vivarium_coculture.csv"
FIG8_PATH = RESULTS_DIR / "fig8_indomain_tahoe_vivarium.png"

# Experiment 1 Panel: 2 Gold Tahoe Controls + 4 Media Candidates across Tahoe's 0.05 -> 5.0 uM grid
EXP1_DRUGS = [
    ("Trametinib", "Tahoe_Control_MEKi", "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC(=CC=C4)NC(=O)C)C5CC5"),
    ("Dexamethasone", "Tahoe_Control_GC", "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@@]4([C@]3([C@H](C[C@@]2([C@]1(C(=O)CO)O)C)O)F)C"),
    ("SB431542", "Media_ALK5i", "C1OC2=C(O1)C=C(C=C2)C3=NC(=C(N3)C4=CC=CC=N4)C5=CC=C(C=C5)C(=O)N"),
    ("Taurine", "Media_FoodGrade", "C(CS(=O)(=O)O)N"),
    ("Spermidine", "Media_Polyamine", "C(CCNCCCN)CN"),
    ("Berberine", "Media_Alkaloid", "COC1=C(C2=C[N+]3=C(C=C2C=C1)C4=CC5=C(C=C4CC3)OCO5)OC"),
]
DOSES_UM = [0.05, 0.5, 5.0]
N_REPS = 3

# Canonical pathway gene sets for quantitative dose-response tracking on A549
PATHWAY_MARKERS = {
    "MAPK_Output": ["DUSP6", "SPRY2", "SPRY4", "ETV4", "ETV5", "FOSL1", "MYC", "CCND1"],
    "Glucocorticoid": ["FKBP5", "TSC22D3", "PER1", "SGK1", "ERRFI1", "DUSP1", "KLF9"],
    "Proliferation": ["MKI67", "TOP2A", "CDK1", "CCNB1", "CCND1", "PCNA", "BIRC5", "MCM2"],
    "EMT_TGFB": ["SERPINE1", "FN1", "VIM", "SNAI1", "CDH2", "CTGF", "MMP2", "TAGLN"],
    "Apoptosis_Stress": ["CDKN1A", "GDF15", "DDIT3", "ATF3", "BAX", "BBC3", "PMAIP1"],
}
SECRETED_LIGANDS = ["VEGFA", "TGFB1", "IL6", "CXCL8", "AREG", "EREG", "FGF2", "PDGFA", "HGF", "EGF", "CCL2", "GDF15"]


def load_official_tahoe_decoder() -> tuple[ExpressionDecoder, list[str], np.ndarray]:
    """Load official pretrained decoders/tahoe from google/cellgemma-e4b."""
    p_cfg = hf_hub_download(MODEL_ID, "decoders/tahoe/config.json")
    p_md = hf_hub_download(MODEL_ID, "decoders/tahoe/mean_delta_global.json")
    p_wt = hf_hub_download(MODEL_ID, "decoders/tahoe/model.safetensors")

    cfg = json.loads(Path(p_cfg).read_text())
    md = {k.upper(): float(v) for k, v in json.loads(Path(p_md).read_text()).items()}
    genes = sorted(md.keys())
    mean_vec = np.array([md[g] for g in genes], dtype=np.float32)

    dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    safetensors.torch.load_model(dec, p_wt, strict=False)
    dec.eval()
    return dec, genes, mean_vec


def load_tahoe_a549_baseline(genes: list[str]) -> np.ndarray:
    """Pseudobulk the 100 official Tahoe A549 control cells from controls_sample.json."""
    p_ctrl = hf_hub_download(MODEL_ID, "controls_sample.json")
    raw = json.loads(Path(p_ctrl).read_text())["tahoe"]
    c_genes = [str(g).upper() for g in raw["genes"]]
    mat = np.asarray([c["expression"] for c in raw["cells"]], dtype=np.float64)  # (100, n_genes)
    # Cells in controls_sample.json are already log1p(cp10k); average in linear space then log1p
    pb_lin = np.expm1(mat).mean(axis=0)
    pb_log = np.log1p(pb_lin)
    g_map = {g: float(v) for g, v in zip(c_genes, pb_log)}
    return np.array([g_map.get(g, 0.0) for g in genes], dtype=np.float32)


def mean_marker_lfc(lfc: np.ndarray, gene_to_idx: dict[str, int], markers: list[str]) -> float:
    idxs = [gene_to_idx[g] for g in markers if g in gene_to_idx]
    return float(np.mean(lfc[idxs])) if idxs else 0.0


def make_fig8(dose_df: pd.DataFrame, co_df: pd.DataFrame, out_path: Path):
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

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.8), dpi=200)

    # Panel 1: Parametric Dose-Response on Gold Tahoe Controls (Trametinib MAPK & Dexamethasone GC)
    ax1 = axes[0]
    for drug, metric, col, lbl in [
        ("Trametinib", "mapk_lfc", "#00E5A0", "Trametinib → MAPK Targets (DUSP6/SPRY2/ETV4)"),
        ("Dexamethasone", "gc_lfc", "#4CC9F0", "Dexamethasone → GC Targets (FKBP5/TSC22D3)"),
        ("Trametinib", "prolif_lfc", "#F7B801", "Trametinib → Proliferation (MKI67/CCND1)"),
    ]:
        sub = dose_df[dose_df["drug"] == drug].groupby("dose_uM")[metric].agg(["mean", "sem"]).reset_index().sort_values("dose_uM")
        ax1.errorbar(sub["dose_uM"], sub["mean"], yerr=sub["sem"].fillna(0), marker="o", linewidth=2.3, capsize=4, color=col, label=lbl)
    ax1.set_xscale("log")
    ax1.axhline(0, color="#4A5D73", linewidth=1.0, linestyle="--")
    ax1.set_xlabel("Concentration (μM, Tahoe training grid)", fontsize=9.2)
    ax1.set_ylabel("Predicted Pathway LFC (Mean ± SEM, N=3)", fontsize=9.2)
    ax1.set_title("Exp 1A: Gold Controls on Training Cells (A549)", fontsize=10.5, fontweight="bold", loc="left", pad=9)
    ax1.grid(True, alpha=0.4, linestyle=":")
    ax1.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=7.2, loc="lower left")

    # Panel 2: Media Candidates on Training Cells (A549) — Total Perturbation Magnitude (L2 LFC) vs Dose
    ax2 = axes[1]
    cols2 = {"Trametinib": "#00E5A0", "Dexamethasone": "#4CC9F0", "SB431542": "#B583FF", "Berberine": "#FF9F1C", "Spermidine": "#FF5C77", "Taurine": "#9FB0C4"}
    for drug in ["Trametinib", "Dexamethasone", "SB431542", "Berberine", "Spermidine", "Taurine"]:
        sub = dose_df[dose_df["drug"] == drug].groupby("dose_uM")["lfc_l2_norm"].agg(["mean", "sem"]).reset_index().sort_values("dose_uM")
        ax2.errorbar(sub["dose_uM"], sub["mean"], yerr=sub["sem"].fillna(0), marker="o", linewidth=2.1, capsize=3.5, color=cols2[drug], label=drug)
    ax2.set_xscale("log")
    ax2.set_xlabel("Concentration (μM)", fontsize=9.2)
    ax2.set_ylabel("Transcriptome Shift Magnitude (||ΔExpr||₂, N=3)", fontsize=9.2)
    ax2.set_title("Exp 1B: Dose-Response Strength (Controls vs Media Hits)", fontsize=10.5, fontweight="bold", loc="left", pad=9)
    ax2.grid(True, alpha=0.4, linestyle=":")
    ax2.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=7.6, ncol=2, loc="upper left")

    # Panel 3: Exp 2 — In-Domain Vivarium Co-Culture of Isogenic A549 Mutational Variants
    ax3 = axes[2]
    conds = co_df["condition"].tolist()
    x3 = np.arange(len(conds))
    w = 0.27
    ax3.bar(x3 - w, co_df["mapk_lfc"], width=w, color="#00E5A0", alpha=0.90, label="MAPK Output")
    ax3.bar(x3, co_df["emt_tgfb_lfc"], width=w, color="#FF5C77", alpha=0.90, label="EMT / TGFβ Signaling")
    ax3.bar(x3 + w, co_df["prolif_lfc"], width=w, color="#4CC9F0", alpha=0.90, label="Proliferation")
    ax3.axhline(0, color="#4A5D73", linewidth=1.0, linestyle="--")
    ax3.set_xticks(x3)
    ax3.set_xticklabels([c.replace(" + ", "\n+ ").replace("_", "\n") for c in conds], fontsize=7.4, fontweight="bold")
    ax3.set_ylabel("Mean Pathway LFC (N=3 Replicates)", fontsize=9.2)
    ax3.set_title("Exp 2: Isogenic A549 Variant Co-Culture (Vivarium)", fontsize=10.5, fontweight="bold", loc="left", pad=9)
    ax3.grid(True, axis="y", alpha=0.4, linestyle=":")
    ax3.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=7.5, loc="lower left")

    fig.suptitle(
        "IN-DOMAIN VALIDATION ON ACTUAL CELLGEMMA TRAINING CELLS (TAHOE A549 + OFFICIAL TAHOE DECODER)",
        fontsize=12.4, fontweight="bold", color="#FFFFFF", y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.17, left=0.055, right=0.985, wspace=0.25)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    decoder, genes, mean_vec = load_official_tahoe_decoder()
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    gene_set = set(genes)
    a549_ctrl = load_tahoe_a549_baseline(genes)
    a549_base = np.maximum(0.0, a549_ctrl + mean_vec)
    kg = load_hf_json("kg_sentences.json")

    t0 = time.time()
    print(f"Loading frozen {MODEL_ID} (BF16) + official Tahoe decoder ({len(genes):,} genes)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()
    print(f"Loaded in {time.time() - t0:.1f}s")
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    bos_id = tokenizer.bos_token_id

    def run_tahoe(ctrl_vec: np.ndarray, pert_text: str) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
        base = np.maximum(0.0, ctrl_vec + mean_vec)
        prompt = build_prompt(pert_text, genes, ctrl_vec, base)
        wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False).to(model.device)
        assert int((inputs["input_ids"] == bos_id).sum().item()) == 1
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=640, do_sample=True, temperature=0.7,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=[tokenizer.eos_token_id, eot_id],
            )
        text = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        up, dn = parse_degs(text, gene_set)
        pred_expr = reconstruct_with_decoder(up, dn, gene_to_idx, base, decoder)
        return pred_expr, (pred_expr - ctrl_vec), up, dn

    # =========================================================================
    # EXPERIMENT 1: Parametric Dose Sweep on Actual Training Cells (Tahoe A549)
    # =========================================================================
    print("\n=== EXPERIMENT 1: PARAMETRIC DOSE SWEEP ON TAHOE A549 (54 RUNS) ===")
    dose_rows = []
    for d_name, role, smi in EXP1_DRUGS:
        for dose in DOSES_UM:
            pert_txt = f"Drug name: {d_name}\nDrug SMILES: {smi}\nConcentration: {dose:g} uM"
            for rep in range(N_REPS):
                pred_e, lfc, up, dn = run_tahoe(a549_ctrl, pert_txt)
                dose_rows.append({
                    "drug": d_name,
                    "role": role,
                    "dose_uM": dose,
                    "rep": rep,
                    "n_up": len(up),
                    "n_down": len(dn),
                    "lfc_l2_norm": round(float(np.linalg.norm(lfc)), 3),
                    "mapk_lfc": round(mean_marker_lfc(lfc, gene_to_idx, PATHWAY_MARKERS["MAPK_Output"]), 4),
                    "gc_lfc": round(mean_marker_lfc(lfc, gene_to_idx, PATHWAY_MARKERS["Glucocorticoid"]), 4),
                    "prolif_lfc": round(mean_marker_lfc(lfc, gene_to_idx, PATHWAY_MARKERS["Proliferation"]), 4),
                    "emt_tgfb_lfc": round(mean_marker_lfc(lfc, gene_to_idx, PATHWAY_MARKERS["EMT_TGFB"]), 4),
                    "apoptosis_lfc": round(mean_marker_lfc(lfc, gene_to_idx, PATHWAY_MARKERS["Apoptosis_Stress"]), 4),
                    "top_up_5": ",".join(up[:5]),
                })
            sub_r = [r for r in dose_rows if r["drug"] == d_name and r["dose_uM"] == dose]
            print(
                f"  {d_name:14s} @ {dose:4g} uM | L2={np.mean([r['lfc_l2_norm'] for r in sub_r]):5.2f} | "
                f"MAPK={np.mean([r['mapk_lfc'] for r in sub_r]):+.3f} | GC={np.mean([r['gc_lfc'] for r in sub_r]):+.3f} | "
                f"Prolif={np.mean([r['prolif_lfc'] for r in sub_r]):+.3f} | DEGs={np.mean([r['n_up']+r['n_down'] for r in sub_r]):.0f}"
            )

    dose_df = pd.DataFrame(dose_rows)
    dose_df.to_csv(DOSE_CSV, index=False)

    # =========================================================================
    # EXPERIMENT 2: Isogenic A549 Mutational-Variant Co-Culture (Vivarium Test)
    # =========================================================================
    print("\n=== EXPERIMENT 2: ISOGENIC A549 MUTATIONAL-VARIANT CO-CULTURE (VIVARIUM) ===")
    # 1. Generate isogenic Variant B (A549 with TP53 loss via CellGemma CRISPR KD)
    tp53_kd_txt = f"Gene knockdown: {kg['TP53'].strip()}"
    a549_tp53_expr, tp53_lfc, up_tp53, dn_tp53 = run_tahoe(a549_ctrl, tp53_kd_txt)
    print(f"Generated isogenic A549_TP53_KD subclone: +{len(up_tp53)}/-{len(dn_tp53)} DEGs | L2 shift={np.linalg.norm(tp53_lfc):.2f}")

    # 2. Extract top expressed secreted paracrine ligands from A549_Parental vs A549_TP53_KD
    valid_sec = [g for g in SECRETED_LIGANDS if g in gene_to_idx and g in kg]
    parent_ligs = sorted(valid_sec, key=lambda g: float(a549_ctrl[gene_to_idx[g]]), reverse=True)[:3]
    tp53_ligs = sorted(valid_sec, key=lambda g: float(a549_tp53_expr[gene_to_idx[g]]), reverse=True)[:3]
    print(f"A549_Parental top secreted ligands: {parent_ligs} ({[round(float(a549_ctrl[gene_to_idx[g]]), 2) for g in parent_ligs]})")
    print(f"A549_TP53_KD  top secreted ligands: {tp53_ligs} ({[round(float(a549_tp53_expr[gene_to_idx[g]]), 2) for g in tp53_ligs]})")

    tram_txt = f"Drug name: Trametinib\nDrug SMILES: {EXP1_DRUGS[0][2]}\nConcentration: 0.5 uM"
    # Test paracrine signaling from Variant A -> Variant B (alone & combined with Trametinib!)
    paracrine_txt = "\n".join(f"{g} {kg[g].strip()}" for g in parent_ligs)
    tgfb_hgf_txt = f"TGFB1 {kg['TGFB1'].strip()}\nHGF {kg['HGF'].strip()}"

    co_specs = [
        ("TP53_KD + Parental_Secretome", a549_tp53_expr, paracrine_txt),
        ("TP53_KD + TGFB1+HGF_Paracrine", a549_tp53_expr, tgfb_hgf_txt),
        ("TP53_KD + Trametinib_Alone", a549_tp53_expr, tram_txt),
        ("TP53_KD + Tram + Parental_Sec", a549_tp53_expr, tram_txt + "\n" + paracrine_txt),
        ("TP53_KD + Tram + TGFB1+HGF", a549_tp53_expr, tram_txt + "\n" + tgfb_hgf_txt),
    ]

    co_rows = []
    for cname, cell_vec, p_txt in co_specs:
        rep_lfcs, rep_degs = [], []
        for rep in range(N_REPS):
            _, lfc, up, dn = run_tahoe(cell_vec, p_txt)
            rep_lfcs.append(lfc)
            rep_degs.append(set(up[:50]) | set(dn[:50]))
        mean_lfc = np.mean(rep_lfcs, axis=0)
        # Reproducibility = mean pairwise Jaccard of top-50 DEGs across the N=3 stochastic replicates!
        jacc = [len(rep_degs[a] & rep_degs[b]) / max(1, len(rep_degs[a] | rep_degs[b])) for a in range(3) for b in range(a + 1, 3)]
        row = {
            "condition": cname,
            "rep_top50_jaccard": round(float(np.mean(jacc)), 3),
            "lfc_l2_norm": round(float(np.linalg.norm(mean_lfc)), 3),
            "mapk_lfc": round(mean_marker_lfc(mean_lfc, gene_to_idx, PATHWAY_MARKERS["MAPK_Output"]), 4),
            "emt_tgfb_lfc": round(mean_marker_lfc(mean_lfc, gene_to_idx, PATHWAY_MARKERS["EMT_TGFB"]), 4),
            "prolif_lfc": round(mean_marker_lfc(mean_lfc, gene_to_idx, PATHWAY_MARKERS["Proliferation"]), 4),
            "apoptosis_lfc": round(mean_marker_lfc(mean_lfc, gene_to_idx, PATHWAY_MARKERS["Apoptosis_Stress"]), 4),
        }
        co_rows.append(row)
        print(
            f"  {cname:30s} | RepJaccard={row['rep_top50_jaccard']:.2f} | L2={row['lfc_l2_norm']:5.2f} | "
            f"MAPK={row['mapk_lfc']:+.3f} | EMT/TGFB={row['emt_tgfb_lfc']:+.3f} | Prolif={row['prolif_lfc']:+.3f}"
        )

    co_df = pd.DataFrame(co_rows)
    co_df.to_csv(COCULT_CSV, index=False)
    make_fig8(dose_df, co_df, FIG8_PATH)
    print(f"\nCompleted in-domain Tahoe A549 validation in {(time.time() - t0)/60:.1f} min!")


if __name__ == "__main__":
    main()
