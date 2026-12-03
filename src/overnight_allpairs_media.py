"""Overnight Exhaustive All-Pairs & Dose-Curve Screen for CellGemma-Media (186 Runs).

Directly fulfills PB's requests:
  1. ALL C(12,2) = 66 pairwise combinations of our 12 food-grade/scalable media compounds
     on primary human MuSC_Myoblast (66 runs).
  2. ALL C(12,2) = 66 pairwise combinations on Fibroblast_FAP to discover cheap combos
     that maximize paracrine growth-factor secretome output (PDGFA, FGF2, IGF1, HGF)
     while suppressing fibrotic drift (66 runs).
  3. N = 3 stochastic replicates across the 6-point natural-log dose ladder (0.1 -> 30 uM)
     for our top 3 hits (Taurine, SB431542, Beta_Hydroxybutyrate) on MuSC_Myoblast (54 runs).

Checkpointed live to results/overnight_186_media.jsonl.
Outputs:
  - results/overnight_allpairs_myoblast.csv
  - results/overnight_allpairs_fibroblast.csv
  - results/overnight_dose_curves.csv
  - results/fig4_overnight_allpairs_heatmap.png
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from media_library import (
    LN_DOSE_LADDER_UM,
    MEDIA_CANDIDATES,
    deg_jaccard_and_rank_sim,
    format_drug,
    score_ranked_degs,
)
from week1_media_screen import MODEL_ID, load_hf_json, run_one

DATA_DIR = Path("/mnt/samsung/cellgemma-media/data")
RESULTS_DIR = Path("/mnt/samsung/cellgemma-media/results")
ATLAS_NPZ = DATA_DIR / "muscle_celltypes_pseudobulk.npz"
WEEK1_JSONL = RESULTS_DIR / "week1_media_runs.jsonl"
OUT_JSONL = RESULTS_DIR / "overnight_186_media.jsonl"
FIG4_PATH = RESULTS_DIR / "fig4_overnight_allpairs_heatmap.png"

DRUG_NAMES = [c["name"] for c in MEDIA_CANDIDATES]
DRUG_BY_NAME = {c["name"]: c for c in MEDIA_CANDIDATES}
TOP3_LADDER = ["Taurine", "SB431542", "Beta_Hydroxybutyrate"]


def make_fig4(myo_df: pd.DataFrame, fib_df: pd.DataFrame, dose_df: pd.DataFrame, out_path: Path):
    plt.rcParams.update({
        "figure.facecolor": "#070B11",
        "axes.facecolor": "#0E141F",
        "axes.edgecolor": "#233042",
        "axes.labelcolor": "#D8E2EE",
        "text.color": "#EAF1F8",
        "xtick.color": "#DCE6F2",
        "ytick.color": "#DCE6F2",
        "grid.color": "#1A2433",
        "font.family": "DejaVu Sans",
    })

    fig = plt.figure(figsize=(17.2, 6.2), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0], wspace=0.28)
    n = len(DRUG_NAMES)
    short_names = [d.replace("Beta_Hydroxybutyrate", "BHB").replace("Ascorbic_Acid", "Ascorb").replace("Dexamethasone", "Dex").replace("Nicotinamide", "Niacin") for d in DRUG_NAMES]

    # Panel 1: 12x12 All-Pairs Composite Media Score on MuSC_Myoblast
    ax1 = fig.add_subplot(gs[0, 0])
    m1 = np.full((n, n), np.nan)
    name_to_i = {d: i for i, d in enumerate(DRUG_NAMES)}
    for _, r in myo_df.iterrows():
        i, j = name_to_i[r["drug_a"]], name_to_i[r["drug_b"]]
        m1[i, j] = m1[j, i] = r["media_score"]
    vmax1 = max(0.2, float(np.nanmax(np.abs(m1))))
    im1 = ax1.imshow(m1, cmap="viridis", vmin=min(0.0, float(np.nanmin(m1))), vmax=vmax1)
    ax1.set_xticks(np.arange(n))
    ax1.set_xticklabels(short_names, rotation=45, ha="right", fontsize=7.6, fontweight="bold")
    ax1.set_yticks(np.arange(n))
    ax1.set_yticklabels(short_names, fontsize=7.6, fontweight="bold")
    ax1.set_title("MuSC_Myoblast: All 66 Pairwise Media Scores", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.045, pad=0.03)
    cbar1.ax.tick_params(labelsize=7.5, colors="#9FB0C4")

    # Panel 2: 12x12 All-Pairs Paracrine GF Secretome - Fibrosis on Fibroblast_FAP
    ax2 = fig.add_subplot(gs[0, 1])
    m2 = np.full((n, n), np.nan)
    for _, r in fib_df.iterrows():
        i, j = name_to_i[r["drug_a"]], name_to_i[r["drug_b"]]
        m2[i, j] = m2[j, i] = r["paracrine_net_score"]
    vmax2 = max(0.05, float(np.nanmax(np.abs(m2))))
    im2 = ax2.imshow(m2, cmap="RdBu_r", vmin=-vmax2, vmax=vmax2)
    ax2.set_xticks(np.arange(n))
    ax2.set_xticklabels(short_names, rotation=45, ha="right", fontsize=7.6, fontweight="bold")
    ax2.set_yticks(np.arange(n))
    ax2.set_yticklabels(short_names, fontsize=7.6, fontweight="bold")
    ax2.set_title("Fibroblast_FAP: All 66 Pairs (Paracrine GF - Fibrosis)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.045, pad=0.03)
    cbar2.ax.tick_params(labelsize=7.5, colors="#9FB0C4")

    # Panel 3: Replicated (N=3) Natural-Log Dose-Response Curves on MuSC_Myoblast
    ax3 = fig.add_subplot(gs[0, 2])
    cols = ["#00E5A0", "#4CC9F0", "#B583FF"]
    for drug, col in zip(TOP3_LADDER, cols):
        sub = dose_df[dose_df["drug"] == drug].groupby("conc_uM")["media_score"].agg(["mean", "sem"]).reset_index().sort_values("conc_uM")
        ax3.errorbar(sub["conc_uM"], sub["mean"], yerr=sub["sem"].fillna(0.0), marker="o", linewidth=2.2, capsize=4, color=col, label=drug)
    ax3.set_xscale("log")
    ax3.axhline(0, color="#4A5D73", linewidth=1.0, linestyle="--")
    ax3.set_xlabel("Concentration (μM, natural-log ladder)", fontsize=9.2)
    ax3.set_ylabel("Media Score (Mean ± SEM, N=3)", fontsize=9.2)
    ax3.set_title("Replicated Natural-Log Dose Curves (N=3)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax3.grid(True, alpha=0.4, linestyle=":")
    ax3.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=8.0)

    fig.suptitle(
        "PROJECT CELLGEMMA-MEDIA  |  OVERNIGHT EXHAUSTIVE 12×12 PAIRWISE MATRIX (132 COMBOS) & REPLICATED DOSE LADDERS",
        fontsize=12.4, fontweight="bold", color="#FFFFFF", y=0.98,
    )
    fig.subplots_adjust(top=0.85, bottom=0.18, left=0.055, right=0.98)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(ATLAS_NPZ, allow_pickle=False)
    genes = [str(g).upper() for g in z["genes"]]
    gene_set = set(genes)
    cts = [str(c) for c in z["cell_types"]]
    ct_to_expr = {ct: z["expr"][:, i].astype(np.float32) for i, ct in enumerate(cts)}

    # Load Week 1 FGF2 & IGF1 gold references for consistent scoring
    w1_recs = [json.loads(l) for l in WEEK1_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    gf_refs = {r["run_id"]: r for r in w1_recs if r["run_id"] in ("REF_FGF2", "REF_IGF1")}

    md = {k.upper(): float(v) for k, v in load_hf_json("decoders/tahoe/mean_delta_global.json").items()}
    mean_vec = np.array([md.get(g, 0.0) for g in genes], dtype=np.float32)

    existing = {}
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing[r["job_key"]] = r

    # Build full 186-job queue
    jobs = []
    for ct in ("MuSC_Myoblast", "Fibroblast_FAP"):
        for ca, cb in itertools.combinations(MEDIA_CANDIDATES, 2):
            key = f"pair|{ct}|{ca['name']}+{cb['name']}"
            txt = format_drug(ca["name"], ca["smiles"], ca["default_uM"]) + "\n" + format_drug(cb["name"], cb["smiles"], cb["default_uM"])
            jobs.append((key, "pair", ct, ca["name"], cb["name"], ca["default_uM"] + cb["default_uM"], ca["price_bulk_food_usd_per_g"] + cb["price_bulk_food_usd_per_g"], 0, txt))
    for drug in TOP3_LADDER:
        c = DRUG_BY_NAME[drug]
        for dose in LN_DOSE_LADDER_UM:
            for rep in range(3):
                key = f"dose|MuSC_Myoblast|{drug}@{dose:g}uM|r{rep}"
                txt = format_drug(c["name"], c["smiles"], dose)
                jobs.append((key, "dose", "MuSC_Myoblast", drug, "", dose, c["price_bulk_food_usd_per_g"], rep, txt))

    print(f"Overnight Media Queue: {len(existing)} / {len(jobs)} already completed")

    if len(existing) < len(jobs):
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()
        print(f"Loaded {MODEL_ID} in {time.time() - t0:.1f}s")
        eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
        bos_id = tokenizer.bos_token_id

        done = len(existing)
        for job_key, kind, ct, da, db, conc, bulk_usd, rep, pert_text in jobs:
            if job_key in existing:
                continue
            c_expr = ct_to_expr[ct]
            c_base = np.maximum(0.0, c_expr + mean_vec)
            up, down, gen_s = run_one(model, tokenizer, bos_id, eot_id, pert_text, genes, gene_set, c_expr, c_base, max_new_tokens=768)
            sigs = score_ranked_degs(up, down)
            sim_fgf2 = deg_jaccard_and_rank_sim(up, down, gf_refs["REF_FGF2"]["up_all"], gf_refs["REF_FGF2"]["down_all"])
            sim_igf1 = deg_jaccard_and_rank_sim(up, down, gf_refs["REF_IGF1"]["up_all"], gf_refs["REF_IGF1"]["down_all"])
            media_score = (
                1.5 * sim_fgf2 + 1.5 * sim_igf1
                + 6.0 * sigs["autocrine_paracrine_gf"]
                + 3.0 * sigs["proliferation_mapk"]
                + 3.0 * sigs["myogenesis_hypertrophy"]
                - 4.0 * max(0.0, sigs["damp_inflammation"])
                - 5.0 * max(0.0, sigs["apoptosis_er_stress"])
            )
            paracrine_net = sigs["autocrine_paracrine_gf"] - 0.5 * sigs["fibrosis_ecm"] - 0.5 * max(0.0, sigs["damp_inflammation"])

            rec = {
                "job_key": job_key,
                "kind": kind,
                "cell_type": ct,
                "drug_a": da,
                "drug_b": db,
                "conc_uM": conc,
                "bulk_usd_g": round(bulk_usd, 4),
                "rep": rep,
                "n_up": len(up),
                "n_down": len(down),
                "sim_fgf2": sim_fgf2,
                "sim_igf1": sim_igf1,
                "autocrine_paracrine_gf": sigs["autocrine_paracrine_gf"],
                "proliferation_mapk": sigs["proliferation_mapk"],
                "myogenesis_hypertrophy": sigs["myogenesis_hypertrophy"],
                "fibrosis_ecm": sigs["fibrosis_ecm"],
                "damp_inflammation": sigs["damp_inflammation"],
                "apoptosis_er_stress": sigs["apoptosis_er_stress"],
                "media_score": round(media_score, 4),
                "paracrine_net_score": round(paracrine_net, 4),
                "top_up_5": ",".join(up[:5]),
                "gen_seconds": round(gen_s, 1),
            }
            with open(OUT_JSONL, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            existing[job_key] = rec
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"[MEDIA {done:3d}/{len(jobs)}] {job_key:48s} | score={media_score:+.3f} | para={paracrine_net:+.4f} | {gen_s:.1f}s")

    df = pd.DataFrame(existing.values())
    myo_df = df[(df["kind"] == "pair") & (df["cell_type"] == "MuSC_Myoblast")].sort_values("media_score", ascending=False)
    fib_df = df[(df["kind"] == "pair") & (df["cell_type"] == "Fibroblast_FAP")].sort_values("paracrine_net_score", ascending=False)
    dose_df = df[df["kind"] == "dose"].rename(columns={"drug_a": "drug"})

    myo_df.to_csv(RESULTS_DIR / "overnight_allpairs_myoblast.csv", index=False)
    fib_df.to_csv(RESULTS_DIR / "overnight_allpairs_fibroblast.csv", index=False)
    dose_df.to_csv(RESULTS_DIR / "overnight_dose_curves.csv", index=False)

    print("\n=== TOP 10 ALL-PAIRS MYOBLAST COMBOS ===")
    print(myo_df[["drug_a", "drug_b", "bulk_usd_g", "sim_fgf2", "sim_igf1", "autocrine_paracrine_gf", "media_score", "top_up_5"]].head(10).to_string(index=False))
    print("\n=== TOP 10 ALL-PAIRS FIBROBLAST PARACRINE COMBOS ===")
    print(fib_df[["drug_a", "drug_b", "bulk_usd_g", "autocrine_paracrine_gf", "fibrosis_ecm", "paracrine_net_score", "top_up_5"]].head(10).to_string(index=False))

    make_fig4(myo_df, fib_df, dose_df, FIG4_PATH)


if __name__ == "__main__":
    main()
