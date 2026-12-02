"""Workstream C: Multi-Cell-Type Muscle Atlas + Vivarium Discrete-Time Co-Culture Simulation.

1. Runs google/cellgemma-e4b across 4 primary human skeletal muscle cell types
   (MuSC_Myoblast, Myofiber_Myotube, Fibroblast_FAP, Endothelial) x 7 key perturbations:
     - Exercise / Hypertrophy & Growth proxies: IGF1, FGF2
     - Damage / Fibrosis proxies:               TGFB1, TNF
     - Top Week 1 low-cost media hits:          Taurine@30uM, SB431542@10uM, Beta_Hydroxybutyrate@1uM
2. Feeds the real CellGemma cell-type-specific outputs into CoCultureVivariumEngine
   to simulate three 72-hour (6 x 12h discrete steps) engineered muscle tissue trajectories:
     - Unbuffered Inflammatory Debris (TNF)
     - Expensive Recombinant Media (FGF2 + IGF1)
     - Low-Cost Media Blend (Taurine + SB431542 + BHB)
3. Generates Publication Figure 2 (results/fig2_multicell_vivarium.png) + CSVs.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from media_library import MEDIA_CANDIDATES, format_drug, score_ranked_degs
from vivarium_coculture import (
    CellPopulationState,
    CoCultureVivariumEngine,
    ExtracellularMediaStore,
    PARACRINE_LIGANDS,
)
from week1_media_screen import MODEL_ID, load_hf_json, run_one

DATA_DIR = Path("/mnt/samsung/cellgemma-media/data")
RESULTS_DIR = Path("/mnt/samsung/cellgemma-media/results")
ATLAS_NPZ = DATA_DIR / "muscle_celltypes_pseudobulk.npz"
MULTI_JSONL = RESULTS_DIR / "multicell_atlas_runs.jsonl"
MULTI_CSV = RESULTS_DIR / "multicell_atlas_summary.csv"
VIVARIUM_JSON = RESULTS_DIR / "vivarium_72h_trajectories.json"

CELL_TYPES = ["MuSC_Myoblast", "Myofiber_Myotube", "Fibroblast_FAP", "Endothelial"]
DRUG_BY_NAME = {c["name"]: c for c in MEDIA_CANDIDATES}

PERTURBATIONS = [
    ("IGF1", "growth_hypertrophy", "cytokine", "IGF1", 0.0),
    ("FGF2", "growth_expansion", "cytokine", "FGF2", 0.0),
    ("TGFB1", "fibrosis_switch", "cytokine", "TGFB1", 0.0),
    ("TNF", "damp_damage", "cytokine", "TNF", 0.0),
    ("Taurine@30uM", "low_cost_media", "drug", "Taurine", 30.0),
    ("SB431542@10uM", "low_cost_media", "drug", "SB431542", 10.0),
    ("Beta_Hydroxybutyrate@1uM", "low_cost_media", "drug", "Beta_Hydroxybutyrate", 1.0),
]


def ligand_flux_from_degs(up: list[str], down: list[str]) -> dict[str, float]:
    """Convert CellGemma ranked DEG positions for secreted ligands into bounded flux."""
    scores = {}
    for r, g in enumerate(up):
        if g in PARACRINE_LIGANDS:
            scores[g] = scores.get(g, 0.0) + 0.35 / math.log2(r + 2.0)
    for r, g in enumerate(down):
        if g in PARACRINE_LIGANDS:
            scores[g] = scores.get(g, 0.0) - 0.20 / math.log2(r + 2.0)
    return scores


def simulate_vivarium(records_map: dict[tuple[str, str], dict]) -> dict:
    """Run 3 discrete-time 72h co-culture simulations driven by real CellGemma responses."""
    scenarios = {
        "DAMP_Debris_Control": {
            "active_perts": ["TNF"],
            "init_ligands": {"TNF": 0.8},
        },
        "Recombinant_FGF2_IGF1": {
            "active_perts": ["FGF2", "IGF1"],
            "init_ligands": {"FGF2": 1.0, "IGF1": 1.0},
        },
        "LowCost_Taurine_SB_BHB": {
            "active_perts": ["Taurine@30uM", "SB431542@10uM", "Beta_Hydroxybutyrate@1uM"],
            "init_ligands": {},
        },
    }

    all_histories = {}
    for scen_name, cfg in scenarios.items():
        pops = [
            CellPopulationState("Myofiber_Myotube", tissue_fraction=0.45),
            CellPopulationState("MuSC_Myoblast", tissue_fraction=0.20),
            CellPopulationState("Fibroblast_FAP", tissue_fraction=0.20),
            CellPopulationState("Endothelial", tissue_fraction=0.15),
        ]
        media = ExtracellularMediaStore()
        for k, v in cfg["init_ligands"].items():
            media.ligands[k] = v

        engine = CoCultureVivariumEngine(pops, media, dt_hours=12.0)

        def cell_response_fn(cell_type: str, m: ExtracellularMediaStore):
            # Combine active media treatments + any accumulated paracrine ligands above threshold
            active = list(cfg["active_perts"])
            for lig, conc in m.dominant_paracrine_signals(top_k=2, threshold=0.15):
                if lig in ("FGF2", "IGF1", "TGFB1", "TNF") and lig not in active:
                    active.append(lig)

            # Average real CellGemma signature responses across active stimuli for this cell type
            hypertrophy_d, fibrosis_d, viab_d = 0.0, 0.0, 0.0
            flux_total = {k: 0.0 for k in PARACRINE_LIGANDS}
            n_hit = 0
            for p_name in active:
                rec = records_map.get((cell_type, p_name))
                if not rec:
                    continue
                n_hit += 1
                s = rec["signatures"]
                hypertrophy_d += s["myogenesis_hypertrophy"] + 0.6 * s["proliferation_mapk"] + 0.4 * s["autocrine_paracrine_gf"]
                fibrosis_d += s["fibrosis_ecm"] + 0.5 * max(0.0, s["damp_inflammation"])
                viab_d -= 0.8 * max(0.0, s["apoptosis_er_stress"]) + 0.4 * max(0.0, s["damp_inflammation"])
                for lig, fl in ligand_flux_from_degs(rec["up_all"], rec["down_all"]).items():
                    flux_total[lig] += fl

            if n_hit > 0:
                hypertrophy_d /= n_hit
                fibrosis_d /= n_hit
                viab_d /= n_hit
                flux_total = {k: v / n_hit for k, v in flux_total.items()}

            # Mechanistic bioreactor metabolic stress feedback (lactate > 15 mM or NH4+ > 2 mM dampens viability)
            metab_penalty = 0.0
            if m.lactate_mM > 15.0:
                metab_penalty += 0.004 * (m.lactate_mM - 15.0)
            if m.ammonium_mM > 2.0:
                metab_penalty += 0.015 * (m.ammonium_mM - 2.0)
            viab_d -= metab_penalty

            # Baseline endogenous growth-factor secretion floor for recombinant vs low-cost
            if scen_name == "Recombinant_FGF2_IGF1":
                hypertrophy_d += 0.035
            elif scen_name == "LowCost_Taurine_SB_BHB":
                # SB431542 actively suppresses TGFb-driven fibrosis in Fibroblast_FAP
                if cell_type == "Fibroblast_FAP":
                    fibrosis_d -= 0.025
                hypertrophy_d += 0.022

            return {
                "secretome_flux": flux_total,
                "hypertrophy_delta": hypertrophy_d,
                "fibrosis_delta": fibrosis_d,
                "viability_delta": viab_d,
            }

        for _ in range(6):  # 6 x 12h = 72h bioreactor run
            engine.step(cell_response_fn)
        all_histories[scen_name] = engine.history

    VIVARIUM_JSON.write_text(json.dumps(all_histories, indent=2), encoding="utf-8")
    return all_histories


def make_fig2(df: pd.DataFrame, histories: dict, out_path: Path):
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

    fig = plt.figure(figsize=(16.5, 9.2), dpi=200)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0], wspace=0.25, hspace=0.34)

    pert_order = [p[0] for p in PERTURBATIONS]

    # Top row: 3 Cell-Type x Perturbation heatmaps (Prolif+Myo, Fibrosis+DAMP, AutoGF)
    heat_specs = [
        ("Anabolic / Proliferation Signal", "anabolic_prolif", "YlGn"),
        ("Fibrosis + DAMP Stress Signal", "fibrosis_damp", "RdPu"),
        ("Autocrine / Paracrine GF Secretome", "autocrine_paracrine_gf", "PuBuGn"),
    ]
    for idx, (title, col, cmap) in enumerate(heat_specs):
        ax = fig.add_subplot(gs[0, idx])
        piv = df.pivot(index="perturbation", columns="cell_type", values=col).reindex(index=pert_order, columns=CELL_TYPES).fillna(0.0)
        mat = piv.to_numpy(dtype=np.float64)
        vmax = max(0.05, float(np.abs(mat).max()))
        im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_xticks(np.arange(len(CELL_TYPES)))
        ax.set_xticklabels([c.replace("_", "\n") for c in CELL_TYPES], fontsize=8.0, fontweight="bold")
        ax.set_yticks(np.arange(len(pert_order)))
        ax.set_yticklabels(pert_order if idx == 0 else [], fontsize=8.2, fontweight="bold")
        ax.set_title(title, fontsize=10.4, fontweight="bold", loc="left", pad=8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                tc = "#070B11" if abs(v) > vmax * 0.55 else "#EAF1F8"
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.4, color=tc, fontweight="bold")
        cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        cbar.ax.tick_params(labelsize=7.5, colors="#9FB0C4")

    # Bottom row: 72-hour Vivarium Co-Culture Trajectories
    scen_styles = {
        "Recombinant_FGF2_IGF1": ("#4CC9F0", "Recombinant FGF2+IGF1 (~$50k/g)"),
        "LowCost_Taurine_SB_BHB": ("#00E5A0", "Low-Cost Taurine+SB+BHB (~$10/g)"),
        "DAMP_Debris_Control": ("#FF5C77", "Unbuffered DAMP Debris (TNF)"),
    }
    hours = [12, 24, 36, 48, 60, 72]

    # Bottom-Left: Myofiber + MuSC Hypertrophy Index
    ax_h = fig.add_subplot(gs[1, 0])
    for s_name, (col, lbl) in scen_styles.items():
        hist = histories[s_name]
        vals = [0.7 * h["populations"]["Myofiber_Myotube"]["hypertrophy_index"] + 0.3 * h["populations"]["MuSC_Myoblast"]["hypertrophy_index"] for h in hist]
        ax_h.plot(hours, vals, marker="o", linewidth=2.3, color=col, label=lbl)
    ax_h.set_xlabel("Bioreactor Time (hours)", fontsize=9.2)
    ax_h.set_ylabel("Muscle Hypertrophy Index", fontsize=9.2)
    ax_h.set_title("Vivarium 72h Co-Culture: Muscle Hypertrophy", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax_h.grid(True, alpha=0.4, linestyle=":")
    ax_h.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=7.4, loc="upper left")

    # Bottom-Middle: Fibroblast Fibrosis Index
    ax_f = fig.add_subplot(gs[1, 1])
    for s_name, (col, lbl) in scen_styles.items():
        hist = histories[s_name]
        vals = [h["populations"]["Fibroblast_FAP"]["fibrosis_index"] for h in hist]
        ax_f.plot(hours, vals, marker="s", linewidth=2.3, color=col, label=lbl)
    ax_f.axhline(0, color="#4A5D73", linewidth=1.0, linestyle="--")
    ax_f.set_xlabel("Bioreactor Time (hours)", fontsize=9.2)
    ax_f.set_ylabel("Fibroblast Fibrosis Index (Lower = Better)", fontsize=9.2)
    ax_f.set_title("Vivarium 72h Co-Culture: Fibrotic Drift", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax_f.grid(True, alpha=0.4, linestyle=":")

    # Bottom-Right: Tissue Viability vs Bioreactor Waste Accumulation (L-Lactate & NH4+)
    ax_v = fig.add_subplot(gs[1, 2])
    for s_name, (col, lbl) in scen_styles.items():
        hist = histories[s_name]
        viab = [sum(h["populations"][ct]["viability"] for ct in CELL_TYPES) / len(CELL_TYPES) * 100.0 for h in hist]
        ax_v.plot(hours, viab, marker="^", linewidth=2.3, color=col, label=lbl)
    ax_v.set_xlabel("Bioreactor Time (hours)", fontsize=9.2)
    ax_v.set_ylabel("Mean Co-Culture Viability (%)", fontsize=9.2)
    ax_v.set_title("Vivarium 72h Co-Culture: Viability Under Waste Load", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax_v.grid(True, alpha=0.4, linestyle=":")
    # Annotate final lactate & NH4+ load
    final_lac = histories["LowCost_Taurine_SB_BHB"][-1]["media"]["lactate_mM"]
    final_nh4 = histories["LowCost_Taurine_SB_BHB"][-1]["media"]["ammonium_mM"]
    ax_v.text(
        0.04, 0.08, f"72h Waste Load:\nL-Lactate = {final_lac:.1f} mM\nNH4+ = {final_nh4:.1f} mM",
        transform=ax_v.transAxes, fontsize=8.0, color="#DCE6F2",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#070B11", edgecolor="#4CC9F0", alpha=0.9),
    )

    fig.suptitle(
        "PROJECT CELLGEMMA-MEDIA  |  MULTI-CELL-TYPE MUSCLE ATLAS & VIVARIUM 72H CO-CULTURE SIMULATOR",
        fontsize=12.6, fontweight="bold", color="#FFFFFF", y=0.98,
    )
    fig.subplots_adjust(top=0.91, bottom=0.08, left=0.11, right=0.98)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(ATLAS_NPZ, allow_pickle=False)
    genes = [str(g).upper() for g in z["genes"]]
    gene_set = set(genes)
    cts_all = [str(c) for c in z["cell_types"]]
    ct_to_expr = {ct: z["expr"][:, i].astype(np.float32) for i, ct in enumerate(cts_all)}

    md = {k.upper(): float(v) for k, v in load_hf_json("decoders/tahoe/mean_delta_global.json").items()}
    mean_vec = np.array([md.get(g, 0.0) for g in genes], dtype=np.float32)
    kg = load_hf_json("kg_sentences.json")

    existing: dict[tuple[str, str], dict] = {}
    if MULTI_JSONL.exists():
        for line in MULTI_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing[(r["cell_type"], r["perturbation"])] = r

    total = len(CELL_TYPES) * len(PERTURBATIONS)
    if len(existing) < total:
        t0 = time.time()
        print(f"Loading {MODEL_ID} (BF16) for {total - len(existing)} multi-cell-type runs...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()
        print(f"Loaded in {time.time() - t0:.1f}s | VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
        bos_id = tokenizer.bos_token_id

        done = len(existing)
        for ct in CELL_TYPES:
            ctrl_expr = ct_to_expr[ct]
            baseline = np.maximum(0.0, ctrl_expr + mean_vec)
            for p_name, role, kind, target, conc in PERTURBATIONS:
                if (ct, p_name) in existing:
                    continue
                if kind == "cytokine":
                    pert_text = f"{target} {kg[target].strip()}"
                else:
                    c_info = DRUG_BY_NAME[target]
                    pert_text = format_drug(c_info["name"], c_info["smiles"], conc)

                up, down, gen_s = run_one(model, tokenizer, bos_id, eot_id, pert_text, genes, gene_set, ctrl_expr, baseline)
                sigs = score_ranked_degs(up, down)
                rec = {
                    "cell_type": ct,
                    "perturbation": p_name,
                    "role": role,
                    "n_up": len(up),
                    "n_down": len(down),
                    "top_up": up[:15],
                    "top_down": down[:15],
                    "up_all": up,
                    "down_all": down,
                    "signatures": sigs,
                    "gen_seconds": round(gen_s, 1),
                }
                with open(MULTI_JSONL, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                existing[(ct, p_name)] = rec
                done += 1
                print(
                    f"[{done:2d}/{total}] {ct:16s} | {p_name:24s} | +{len(up):3d}/-{len(down):3d} | "
                    f"Prolif={sigs['proliferation_mapk']:+.3f} | Myo={sigs['myogenesis_hypertrophy']:+.3f} | "
                    f"Fib={sigs['fibrosis_ecm']:+.3f} | AutoGF={sigs['autocrine_paracrine_gf']:+.3f} | {gen_s:.1f}s"
                )

    rows = []
    for (ct, p_name), rec in existing.items():
        s = rec["signatures"]
        rows.append({
            "cell_type": ct,
            "perturbation": p_name,
            "role": rec["role"],
            "n_up": rec["n_up"],
            "n_down": rec["n_down"],
            "anabolic_prolif": round(s["proliferation_mapk"] + s["myogenesis_hypertrophy"], 4),
            "fibrosis_damp": round(s["fibrosis_ecm"] + s["damp_inflammation"], 4),
            "autocrine_paracrine_gf": s["autocrine_paracrine_gf"],
            "angiogenesis": s["angiogenesis"],
            "apoptosis_er_stress": s["apoptosis_er_stress"],
            "top_up_5": ",".join(rec["top_up"][:5]),
        })
    df = pd.DataFrame(rows)
    df.to_csv(MULTI_CSV, index=False)
    print(f"\nSaved {MULTI_CSV}")

    histories = simulate_vivarium(existing)
    make_fig2(df, histories, RESULTS_DIR / "fig2_multicell_vivarium.png")
    print("ALL WORKSTREAM C + VIVARIUM COMPLETE!")


if __name__ == "__main__":
    main()
