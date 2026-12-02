"""Week 1 MVP Screen for Project CellGemma-Media.

Runs google/cellgemma-e4b (Stage 1 zero-shot ranked residual DEGs) on primary human
skeletal muscle MuSC/Myoblasts (and Fibroblast_FAPs for paracrine crosstalk):
  1. Gold-standard recombinant growth factor references: FGF2, IGF1, TGFB1, HGF
  2. Dead-cell debris / DAMP stress controls: TNF, IL1B, HMGB1
  3. 12 low-cost & food-grade-scalable small-molecule media candidates
  4. Natural-log concentration ladder (0.1, 0.3, 1, 3, 10, 30 uM) on top 3 hits
  5. Pairwise combinations among top 5 hits (all C(5,2)=10 pairs)

Scores every run on:
  - Rank-weighted transcriptional mimicry of FGF2 & IGF1
  - Autocrine / paracrine growth-factor secretome output (PB Note 1!)
  - Proliferation/MAPK & Myogenesis/Hypertrophy programs
  - DAMP inflammation & Apoptosis/ER-stress safety gates
  - Bulk food-grade cost vs. reagent cost

Checkpointed live to results/week1_media_runs.jsonl.
"""

from __future__ import annotations

import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from media_library import (
    DAMP_STRESSORS,
    GOLD_GROWTH_FACTORS,
    LN_DOSE_LADDER_UM,
    MEDIA_CANDIDATES,
    deg_jaccard_and_rank_sim,
    format_drug,
    score_ranked_degs,
)

MODEL_ID = "google/cellgemma-e4b"
DATA_DIR = Path("/mnt/samsung/cellgemma-media/data")
RESULTS_DIR = Path("/mnt/samsung/cellgemma-media/results")
ATLAS_NPZ = DATA_DIR / "muscle_celltypes_pseudobulk.npz"
RUNS_JSONL = RESULTS_DIR / "week1_media_runs.jsonl"
LEADERBOARD_CSV = RESULTS_DIR / "week1_media_leaderboard.csv"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def load_hf_json(filename: str):
    path = hf_hub_download(MODEL_ID, filename)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text: str, genes: list[str], ctrl_expr: np.ndarray, baseline: np.ndarray) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )


def parse_degs(text: str, gene_set: set[str]) -> tuple[list[str], list[str]]:
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_set]
    down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_set]
    return up, down


def run_one(
    model,
    tokenizer,
    bos_id: int,
    eot_id: int,
    pert_text: str,
    genes: list[str],
    gene_set: set[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    max_new_tokens: int = 768,
) -> tuple[list[str], list[str], float]:
    prompt = build_prompt(pert_text, genes, ctrl_expr, baseline)
    wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False).to(model.device)
    assert int((inputs["input_ids"] == bos_id).sum().item()) == 1
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, eot_id],
        )
    gen_s = time.time() - t0
    text = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    up, down = parse_degs(text, gene_set)
    return up, down, gen_s


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(ATLAS_NPZ, allow_pickle=False)
    genes = [str(g).upper() for g in z["genes"]]
    gene_set = set(genes)
    cell_types = [str(c) for c in z["cell_types"]]
    expr_mat = z["expr"]  # (n_genes, n_cell_types)
    ct_to_expr = {ct: expr_mat[:, i].astype(np.float32) for i, ct in enumerate(cell_types)}
    print("Loaded muscle cell types:", cell_types)

    target_ct = "MuSC_Myoblast" if "MuSC_Myoblast" in ct_to_expr else cell_types[0]
    ctrl_expr = ct_to_expr[target_ct]

    # Use tahoe mean_delta_global as neutral zero-shot baseline for small-molecule prompt structure
    md = {k.upper(): float(v) for k, v in load_hf_json("decoders/tahoe/mean_delta_global.json").items()}
    mean_vec = np.array([md.get(g, 0.0) for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    kg = load_hf_json("kg_sentences.json")

    # Load checkpointed runs
    existing: dict[tuple[str, str], dict] = {}
    if RUNS_JSONL.exists():
        for line in RUNS_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[(rec["cell_type"], rec["run_id"])] = rec

    t0 = time.time()
    print(f"Loading {MODEL_ID} (BF16)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()
    print(f"Loaded in {time.time() - t0:.1f}s | VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    bos_id = tokenizer.bos_token_id

    def execute_and_save(cell_type: str, run_id: str, group: str, pert_text: str, extra: dict):
        key = (cell_type, run_id)
        if key in existing:
            return existing[key]
        c_expr = ct_to_expr[cell_type]
        c_base = np.maximum(0.0, c_expr + mean_vec)
        up, down, gen_s = run_one(model, tokenizer, bos_id, eot_id, pert_text, genes, gene_set, c_expr, c_base)
        sigs = score_ranked_degs(up, down)
        rec = {
            "cell_type": cell_type,
            "run_id": run_id,
            "group": group,
            "n_up": len(up),
            "n_down": len(down),
            "top_up": up[:20],
            "top_down": down[:20],
            "up_all": up,
            "down_all": down,
            "signatures": sigs,
            "gen_seconds": round(gen_s, 1),
            **extra,
        }
        with open(RUNS_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        existing[key] = rec
        print(
            f"[{cell_type:14s}] {run_id:28s} | +{len(up):3d}/-{len(down):3d} | "
            f"AutoGF={sigs['autocrine_paracrine_gf']:+.4f} | Prolif={sigs['proliferation_mapk']:+.4f} | "
            f"Myo={sigs['myogenesis_hypertrophy']:+.4f} | DAMP={sigs['damp_inflammation']:+.4f} | {gen_s:.1f}s"
        )
        return rec

    # 1. Gold-standard recombinant growth factors + DAMP controls on MuSC_Myoblast
    gf_refs = {}
    for gf in ["FGF2", "IGF1", "TGFB1", "HGF"]:
        if gf in kg:
            gf_refs[gf] = execute_and_save(
                target_ct, f"REF_{gf}", "gold_growth_factor", f"{gf} {kg[gf].strip()}", {"conc_uM": 0.0, "bulk_usd_g": 50000.0}
            )
    for damp in ["TNF", "IL1B", "HMGB1"]:
        if damp in kg:
            execute_and_save(
                target_ct, f"DAMP_{damp}", "damp_stress_control", f"{damp} {kg[damp].strip()}", {"conc_uM": 0.0, "bulk_usd_g": 0.0}
            )

    # 2. All 12 low-cost & food-grade-scalable small molecules at default dose
    cand_recs = []
    for c in MEDIA_CANDIDATES:
        pert_txt = format_drug(c["name"], c["smiles"], c["default_uM"])
        rec = execute_and_save(
            target_ct,
            f"{c['name']}@{c['default_uM']:g}uM",
            c["grade"],
            pert_txt,
            {
                "drug_name": c["name"],
                "conc_uM": c["default_uM"],
                "reagent_usd_g": c["price_reagent_usd_per_g"],
                "bulk_usd_g": c["price_bulk_food_usd_per_g"],
            },
        )
        cand_recs.append((c, rec))

    # Score individuals vs FGF2 & IGF1 reference signatures + autocrine/paracrine GF output
    def composite_media_score(rec: dict) -> dict:
        sim_fgf2 = deg_jaccard_and_rank_sim(rec["up_all"], rec["down_all"], gf_refs["FGF2"]["up_all"], gf_refs["FGF2"]["down_all"])
        sim_igf1 = deg_jaccard_and_rank_sim(rec["up_all"], rec["down_all"], gf_refs["IGF1"]["up_all"], gf_refs["IGF1"]["down_all"])
        sigs = rec["signatures"]
        # Reward: FGF2/IGF1 mimicry + autocrine/paracrine GF production + proliferation + myogenesis - DAMP - apoptosis
        score = (
            1.5 * sim_fgf2
            + 1.5 * sim_igf1
            + 6.0 * sigs["autocrine_paracrine_gf"]
            + 3.0 * sigs["proliferation_mapk"]
            + 3.0 * sigs["myogenesis_hypertrophy"]
            - 4.0 * max(0.0, sigs["damp_inflammation"])
            - 5.0 * max(0.0, sigs["apoptosis_er_stress"])
        )
        return {"sim_fgf2": sim_fgf2, "sim_igf1": sim_igf1, "media_score": round(score, 4)}

    ranked_cands = sorted(cand_recs, key=lambda x: composite_media_score(x[1])["media_score"], reverse=True)

    # 3. Natural-log concentration ladder (0.1, 0.3, 1, 3, 10, 30 uM) for top 3 single candidates (PB Note 1!)
    print("\n--- Running Natural-Log Concentration Ladders for Top 3 Candidates ---")
    for c, _ in ranked_cands[:3]:
        for dose in LN_DOSE_LADDER_UM:
            execute_and_save(
                target_ct,
                f"{c['name']}@{dose:g}uM",
                f"ln_dose_ladder_{c['name']}",
                format_drug(c["name"], c["smiles"], dose),
                {
                    "drug_name": c["name"],
                    "conc_uM": dose,
                    "reagent_usd_g": c["price_reagent_usd_per_g"],
                    "bulk_usd_g": c["price_bulk_food_usd_per_g"],
                },
            )

    # 4. Pairwise combinations among top 5 candidates (all C(5,2) = 10 pairs)
    print("\n--- Running All Pairwise Combinations Among Top 5 Candidates ---")
    top5 = [c for c, _ in ranked_cands[:5]]
    for ca, cb in itertools.combinations(top5, 2):
        combo_txt = (
            format_drug(ca["name"], ca["smiles"], ca["default_uM"])
            + "\n"
            + format_drug(cb["name"], cb["smiles"], cb["default_uM"])
        )
        execute_and_save(
            target_ct,
            f"{ca['name']}+{cb['name']}",
            "pairwise_combo",
            combo_txt,
            {
                "drug_name": f"{ca['name']}+{cb['name']}",
                "conc_uM": ca["default_uM"] + cb["default_uM"],
                "reagent_usd_g": ca["price_reagent_usd_per_g"] + cb["price_reagent_usd_per_g"],
                "bulk_usd_g": ca["price_bulk_food_usd_per_g"] + cb["price_bulk_food_usd_per_g"],
            },
        )

    # Build final leaderboard CSV
    rows = []
    for rec in existing.values():
        m = composite_media_score(rec)
        sigs = rec["signatures"]
        rows.append({
            "cell_type": rec["cell_type"],
            "run_id": rec["run_id"],
            "group": rec["group"],
            "conc_uM": rec.get("conc_uM", 0.0),
            "bulk_usd_g": rec.get("bulk_usd_g", 0.0),
            "sim_fgf2": m["sim_fgf2"],
            "sim_igf1": m["sim_igf1"],
            "autocrine_paracrine_gf": sigs["autocrine_paracrine_gf"],
            "proliferation_mapk": sigs["proliferation_mapk"],
            "myogenesis_hypertrophy": sigs["myogenesis_hypertrophy"],
            "fibrosis_ecm": sigs["fibrosis_ecm"],
            "damp_inflammation": sigs["damp_inflammation"],
            "apoptosis_er_stress": sigs["apoptosis_er_stress"],
            "media_score": m["media_score"],
            "top_up_5": ",".join(rec["top_up"][:5]),
        })
    df = pd.DataFrame(rows).sort_values("media_score", ascending=False).reset_index(drop=True)
    df.to_csv(LEADERBOARD_CSV, index=False)
    print("\n=== WEEK 1 CELLGEMMA-MEDIA TOP 15 ===")
    print(df.head(15).to_string(index=False))
    print(f"\nSaved full leaderboard to {LEADERBOARD_CSV}")


if __name__ == "__main__":
    main()
