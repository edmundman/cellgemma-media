"""Fast Blind Evaluation of Saved GDPx2-QLoRA Adapter on:
  1. 32 strictly unseen-compound conditions in Primary Human Skeletal Muscle Myoblasts (SkMMs)
     comparing Frozen (T=0.7) vs. GDPx2-QLoRA (T=0.7) vs. GDPx2-QLoRA (low-temp T=0.2)!
  2. Our GSE93511 3D Endothelial + Pericyte Co-Culture Benchmark (Days 1-3)!

Outputs:
  - results/phase4b_skmm_unseen_eval.csv
  - results/phase4b_coculture_lora_eval.csv
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from phase4_train_gdpx2_lora import build_gdpx2_prompt, score_prediction
from validate_vivarium_gse93511_v2 import (
    CANDIDATE_LIGANDS,
    degs_to_signed_vector,
    fit_mixing_fraction,
    load_gse93511_verified,
)
from week1_media_screen import MODEL_ID, build_prompt, load_hf_json, parse_degs

DATA_DIR = Path("/mnt/samsung/cellgemma-media/data")
RESULTS_DIR = Path("/mnt/samsung/cellgemma-media/results")
TEST_JSONL = DATA_DIR / "gdpx2_test.jsonl"
LORA_DIR = RESULTS_DIR / "gdpx2_primary_muscle_lora"


def main():
    t0 = time.time()
    test_recs = [json.loads(l) for l in TEST_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    atlas_z = np.load(DATA_DIR / "muscle_celltypes_pseudobulk.npz", allow_pickle=False)
    gene_set = {str(g).upper() for g in atlas_z["genes"]}

    skmm_test = [
        r for r in test_recs
        if r["cell_line"] == "human_skeletal_muscle_myoblasts" and r["n_sig_degs"] >= 20
    ]
    skmm_test = sorted(skmm_test, key=lambda r: r["n_sig_degs"], reverse=True)[:24]
    print(f"Selected {len(skmm_test)} high-SNR unseen-compound SkMM (Skeletal Muscle Myoblast) test conditions")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb_config, device_map="auto", dtype=torch.bfloat16
    )
    model = PeftModel.from_pretrained(base, str(LORA_DIR)).eval()
    print(f"Loaded 4-bit CellGemma-E4B + GDPx2-QLoRA in {time.time() - t0:.1f}s")

    def gen_degs(wrapped_prompt: str, temperature: float, use_adapter: bool):
        inputs = tokenizer(wrapped_prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        ctx = model.disable_adapter() if not use_adapter else torch.no_grad()
        with ctx:
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=320,
                    do_sample=(temperature > 0.05),
                    temperature=max(temperature, 0.05),
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=[tokenizer.eos_token_id, eot_id],
                )
        txt = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        return parse_degs(txt, gene_set)

    # --- PART 1: Primary Human Skeletal Muscle Myoblasts (SkMMs) Unseen Compounds ---
    rows = []
    for i, rec in enumerate(skmm_test, 1):
        wrapped = f"<bos><|turn>user\n{build_gdpx2_prompt(rec)}<turn|>\n<|turn>model\n"
        true_lfc = rec["true_lfc_top400"]
        true_sig = {tok[1:] for tok in rec["target_text"].split() if len(tok) > 1}

        up_f, dn_f = gen_degs(wrapped, 0.7, use_adapter=False)
        sc_f = score_prediction(up_f, dn_f, true_lfc, true_sig)

        up_l7, dn_l7 = gen_degs(wrapped, 0.7, use_adapter=True)
        sc_l7 = score_prediction(up_l7, dn_l7, true_lfc, true_sig)

        up_l2, dn_l2 = gen_degs(wrapped, 0.2, use_adapter=True)
        sc_l2 = score_prediction(up_l2, dn_l2, true_lfc, true_sig)

        rows.append({
            "compound": rec["compound"],
            "conc_uM": rec["conc_uM"],
            "frozen_dir": sc_f["dir_acc"],
            "frozen_rec": sc_f["sig_deg_recall_pct"],
            "frozen_rho": sc_f["spearman_rho"],
            "lora_t07_dir": sc_l7["dir_acc"],
            "lora_t07_rec": sc_l7["sig_deg_recall_pct"],
            "lora_t07_rho": sc_l7["spearman_rho"],
            "lora_t02_dir": sc_l2["dir_acc"],
            "lora_t02_rec": sc_l2["sig_deg_recall_pct"],
            "lora_t02_rho": sc_l2["spearman_rho"],
        })
        if i % 6 == 0 or i == len(skmm_test):
            print(
                f"[SkMM {i:2d}/{len(skmm_test)}] {rec['compound'][:16]:16s}@{rec['conc_uM']:g}uM | "
                f"Frozen: Dir={sc_f['dir_acc']:5.1f}% Rec={sc_f['sig_deg_recall_pct']:4.1f}% | "
                f"QLoRA(0.7): Dir={sc_l7['dir_acc']:5.1f}% Rec={sc_l7['sig_deg_recall_pct']:4.1f}% | "
                f"QLoRA(0.2): Dir={sc_l2['dir_acc']:5.1f}% Rec={sc_l2['sig_deg_recall_pct']:4.1f}%"
            )

    sk_df = pd.DataFrame(rows)
    sk_df.to_csv(RESULTS_DIR / "phase4b_skmm_unseen_eval.csv", index=False)
    print("\n=== PRIMARY HUMAN SKELETAL MUSCLE MYOBLASTS (SkMMs) UNSEEN-COMPOUND SUMMARY (n=24) ===")
    print(f"Frozen (T=0.7)     : DirAcc = {sk_df['frozen_dir'].mean():.1f}% | Rho = {sk_df['frozen_rho'].mean():+.3f} | Top-100 Recall = {sk_df['frozen_rec'].mean():.2f}%")
    print(f"GDPx2-QLoRA (T=0.7): DirAcc = {sk_df['lora_t07_dir'].mean():.1f}% | Rho = {sk_df['lora_t07_rho'].mean():+.3f} | Top-100 Recall = {sk_df['lora_t07_rec'].mean():.2f}%")
    print(f"GDPx2-QLoRA (T=0.2): DirAcc = {sk_df['lora_t02_dir'].mean():.1f}% | Rho = {sk_df['lora_t02_rho'].mean():+.3f} | Top-100 Recall = {sk_df['lora_t02_rec'].mean():.2f}%")
    p_rec = float(stats.ttest_rel(sk_df["lora_t02_rec"], sk_df["frozen_rec"]).pvalue)
    p_dir = float(stats.ttest_rel(sk_df["lora_t02_dir"], sk_df["frozen_dir"]).pvalue)
    print(f"Paired t-test QLoRA(0.2) vs Frozen: Top-100 Recall p = {p_rec:.5f} | DirAcc p = {p_dir:.5f}")

    # --- PART 2: GSE93511 3D Endothelial + Pericyte Co-Culture Transfer Check ---
    mean_deltas = json.loads((RESULTS_DIR / "muscle_decoder" / "mean_delta_global.json").read_text(encoding="utf-8"))
    genes = sorted(mean_deltas.keys())
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    lin_data, log_data = load_gse93511_verified(genes)
    kg = load_hf_json("kg_sentences.json")
    valid_ligs = [g for g in CANDIDATE_LIGANDS if g in gene_to_idx and g in kg]
    pc_top = sorted(valid_ligs, key=lambda g: float(log_data["PC_d1"][gene_to_idx[g]]), reverse=True)[:3]
    ec_top = sorted(valid_ligs, key=lambda g: float(log_data["EC_d1"][gene_to_idx[g]]), reverse=True)[:3]

    co_rows = []
    for day in [1, 2, 3]:
        ec_lin, pc_lin, co_lin = lin_data[f"EC_d{day}"], lin_data[f"PC_d{day}"], lin_data[f"CO_d{day}"]
        ec_log, pc_log, co_log = log_data[f"EC_d{day}"], log_data[f"PC_d{day}"], log_data[f"CO_d{day}"]
        w_ec = fit_mixing_fraction(ec_lin, pc_lin, co_lin)
        true_cross = co_log - np.log1p(w_ec * ec_lin + (1.0 - w_ec) * pc_lin).astype(np.float32)

        pert_ec = "\n".join(f"{g} {kg[g].strip()}" for g in pc_top)
        pert_pc = "\n".join(f"{g} {kg[g].strip()}" for g in ec_top)
        w_ec_p = f"<bos><|turn>user\n{build_prompt(pert_ec, genes, ec_log, ec_log)}<turn|>\n<|turn>model\n"
        w_pc_p = f"<bos><|turn>user\n{build_prompt(pert_pc, genes, pc_log, pc_log)}<turn|>\n<|turn>model\n"

        up_ec, dn_ec = gen_degs(w_ec_p, 0.2, use_adapter=True)
        up_pc, dn_pc = gen_degs(w_pc_p, 0.2, use_adapter=True)
        pred_rank = w_ec * degs_to_signed_vector(up_ec, dn_ec, gene_to_idx, len(genes)) + (1.0 - w_ec) * degs_to_signed_vector(up_pc, dn_pc, gene_to_idx, len(genes))
        nz = np.where(np.abs(pred_rank) > 0)[0]
        dir_acc = float((np.sign(pred_rank[nz]) == np.sign(true_cross[nz])).mean() * 100.0) if len(nz) else 50.0
        rho = float(stats.spearmanr(pred_rank[nz], true_cross[nz])[0]) if len(nz) > 5 else 0.0
        co_rows.append({"day": day, "n_degs": int(len(nz)), "lora_dir_acc": round(dir_acc, 1), "lora_rho": round(rho, 4)})
        print(f"[GSE93511 Co-Culture Day {day}] GDPx2-QLoRA(T=0.2): DirAcc={dir_acc:.1f}% | rho={rho:+.3f} (n={len(nz)})")

    pd.DataFrame(co_rows).to_csv(RESULTS_DIR / "phase4b_coculture_lora_eval.csv", index=False)
    print(f"Done in {(time.time() - t0)/60:.1f} min!")


if __name__ == "__main__":
    main()
