"""Phase 4: Stage 1 4-Bit QLoRA Fine-Tuning of google/cellgemma-e4b on Ginkgo GDPx2 Primary Human DRUG-seq.

Trains on 1,291 active full-transcriptome primary human perturbation conditions across
66 compounds x 6 doses x 4 primary human cell types:
  - human_skeletal_muscle_myoblasts (SkMMs)
  - human_dermal_fibroblast
  - human_aortic_smooth_muscle_cells (AoSMCs)
  - human_epithelial_melanocytes

Strict Zero-Leakage Unseen-Compound Evaluation:
  Evaluates Frozen google/cellgemma-e4b (adapter disabled) vs. GDPx2-QLoRA (adapter enabled)
  head-to-head on 32 active strictly UNSEEN-compound conditions in Primary Human Skeletal
  Muscle Myoblasts and Dermal Fibroblasts!

Outputs:
  - results/gdpx2_primary_muscle_lora/ (PEFT adapter weights)
  - results/phase4_gdpx2_lora_eval.csv
  - results/fig7_gdpx2_primary_lora.png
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
from peft import LoraConfig, get_peft_model
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from week1_media_screen import MODEL_ID, PREAMBLE, parse_degs

DATA_DIR = Path("/mnt/samsung/cellgemma-media/data")
RESULTS_DIR = Path("/mnt/samsung/cellgemma-media/results")
TRAIN_JSONL = DATA_DIR / "gdpx2_train.jsonl"
TEST_JSONL = DATA_DIR / "gdpx2_test.jsonl"
LORA_DIR = RESULTS_DIR / "gdpx2_primary_muscle_lora"
EVAL_CSV = RESULTS_DIR / "phase4_gdpx2_lora_eval.csv"
FIG7_PATH = RESULTS_DIR / "fig7_gdpx2_primary_lora.png"


def build_gdpx2_prompt(rec: dict) -> str:
    src = " ".join(rec["source_genes"][:1000])
    pert_block = (
        f"Drug name: {rec['compound']}\n"
        f"Drug SMILES: {rec['smiles']}\n"
        f"Concentration: {rec['conc_uM']:g} uM"
    )
    return f"{PREAMBLE}\n{pert_block}\nSource: {src}\nMean Global prediction: {src}\nTarget:"


def score_prediction(up: list[str], down: list[str], true_lfc: dict[str, float], true_sig_set: set[str]) -> dict:
    """Compute directional accuracy, top-DEG overlap, and Spearman rho against wet-lab GDPx2 LFC."""
    pred_pairs = [(g, 1.0 / (1.0 + 0.05 * r)) for r, g in enumerate(up)] + [
        (g, -1.0 / (1.0 + 0.05 * r)) for r, g in enumerate(down)
    ]
    matched_p, matched_t = [], []
    hits_sig = 0
    for g, score in pred_pairs:
        if g in true_lfc:
            matched_p.append(score)
            matched_t.append(true_lfc[g])
        if g in true_sig_set:
            hits_sig += 1

    n_pred = len(pred_pairs)
    n_matched = len(matched_p)
    dir_acc = (
        float((np.sign(matched_p) == np.sign(matched_t)).mean() * 100.0)
        if n_matched >= 3
        else 50.0
    )
    rho = float(stats.spearmanr(matched_p, matched_t)[0]) if n_matched >= 5 else 0.0
    if math.isnan(rho):
        rho = 0.0
    recall_sig = (hits_sig / max(1, len(true_sig_set))) * 100.0
    return {
        "n_pred": n_pred,
        "n_matched": n_matched,
        "dir_acc": round(dir_acc, 1),
        "spearman_rho": round(rho, 4),
        "sig_deg_recall_pct": round(recall_sig, 2),
        "sig_deg_hits": hits_sig,
    }


def make_fig7(df: pd.DataFrame, losses: list[float], out_path: Path):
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

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.6), dpi=200)

    # Panel 1: Training loss curve
    ax0 = axes[0]
    ax0.plot(np.arange(1, len(losses) + 1), losses, color="#4CC9F0", linewidth=2.0, alpha=0.92)
    ax0.set_xlabel("Optimizer Step (grad_accum=8)", fontsize=9.2)
    ax0.set_ylabel("Target-Masked Cross-Entropy Loss", fontsize=9.2)
    ax0.set_title("GDPx2 4-Bit QLoRA Training Loss (1,291 Examples)", fontsize=10.4, fontweight="bold", loc="left", pad=9)
    ax0.grid(True, alpha=0.4, linestyle=":")

    # Panel 2: Unseen-Compound Directional Accuracy by Primary Cell Type
    ax1 = axes[1]
    by_cl = df.groupby("cell_line")[["frozen_dir_acc", "lora_dir_acc"]].mean().reset_index()
    labels = [c.replace("human_", "").replace("_", "\n") for c in by_cl["cell_line"]]
    x = np.arange(len(labels))
    w = 0.34
    ax1.bar(x - w / 2, by_cl["frozen_dir_acc"], width=w, color="#FF5C77", alpha=0.88, label="Frozen CellGemma-E4B")
    ax1.bar(x + w / 2, by_cl["lora_dir_acc"], width=w, color="#00E5A0", alpha=0.94, label="GDPx2-QLoRA CellGemma (Ours)")
    ax1.axhline(50.0, color="#6C7F96", linewidth=1.1, linestyle="--", label="Chance (50%)")
    for i, r in by_cl.iterrows():
        ax1.text(i - w / 2, r["frozen_dir_acc"] + 1.5, f"{r['frozen_dir_acc']:.1f}%", ha="center", va="bottom", fontsize=8.4, color="#FF5C77", fontweight="bold")
        ax1.text(i + w / 2, r["lora_dir_acc"] + 1.5, f"{r['lora_dir_acc']:.1f}%", ha="center", va="bottom", fontsize=8.8, color="#00E5A0", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6, fontweight="bold")
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Unseen-Compound DEG Directional Accuracy (%)", fontsize=9.2)
    ax1.set_title("Blind Unseen-Compound Accuracy (SkMMs & Fibroblasts)", fontsize=10.4, fontweight="bold", loc="left", pad=9)
    ax1.grid(True, axis="y", alpha=0.4, linestyle=":")
    ax1.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=7.6, loc="lower right")

    # Panel 3: Top-100 Significant DEG Recall (%) & Paired Improvement
    ax2 = axes[2]
    ax2.bar([0, 1], [df["frozen_sig_recall"].mean(), df["lora_sig_recall"].mean()], width=0.48, color=["#FF5C77", "#00E5A0"], alpha=0.92)
    ax2.text(0, df["frozen_sig_recall"].mean() + 0.3, f"{df['frozen_sig_recall'].mean():.2f}%", ha="center", va="bottom", fontsize=9.5, color="#FF5C77", fontweight="bold")
    ax2.text(1, df["lora_sig_recall"].mean() + 0.3, f"{df['lora_sig_recall'].mean():.2f}%", ha="center", va="bottom", fontsize=9.5, color="#00E5A0", fontweight="bold")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Frozen\nCellGemma-E4B", "GDPx2-QLoRA\nCellGemma (Ours)"], fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("Mean Recall of True Top-100 Wet-Lab DEGs (%)", fontsize=9.2)
    ax2.set_title("Unseen-Compound True DEG Recall", fontsize=10.4, fontweight="bold", loc="left", pad=9)
    ax2.grid(True, axis="y", alpha=0.4, linestyle=":")

    p_dir = float(stats.ttest_rel(df["lora_dir_acc"], df["frozen_dir_acc"]).pvalue)
    fig.suptitle(
        f"PHASE 4  |  GINKGO GDPx2 PRIMARY HUMAN QLoRA (1,291 EXAMPLES)  |  UNSEEN COMPOUNDS: {df['frozen_dir_acc'].mean():.1f}% → {df['lora_dir_acc'].mean():.1f}% (p={p_dir:.4f})",
        fontsize=11.8, fontweight="bold", color="#FFFFFF", y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.055, right=0.985, wspace=0.26)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_recs = [json.loads(l) for l in TRAIN_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    test_recs = [json.loads(l) for l in TEST_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    atlas_z = np.load(DATA_DIR / "muscle_celltypes_pseudobulk.npz", allow_pickle=False)
    gene_set = {str(g).upper() for g in atlas_z["genes"]}

    # Select 32 high-SNR active unseen-compound test conditions in Skeletal Myoblasts & Dermal Fibroblasts
    test_active = [
        r for r in test_recs
        if r["cell_line"] in ("human_skeletal_muscle_myoblasts", "human_dermal_fibroblast") and r["n_sig_degs"] >= 20
    ]
    test_active = sorted(test_active, key=lambda r: r["n_sig_degs"], reverse=True)[:32]
    print(f"Loaded GDPx2 corpus: {len(train_recs):,} train examples | {len(test_active)} high-SNR unseen-compound test conditions")

    t0 = time.time()
    print(f"Loading 4-bit NF4 QLoRA {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    bos_id = tokenizer.bos_token_id

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb_config, device_map="auto", dtype=torch.bfloat16
    )
    for p in model.parameters():
        p.requires_grad = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    print(f"Loaded in {time.time() - t0:.1f}s")

    # Pre-tokenize all 1,291 training examples once
    train_tensors = []
    for rec in train_recs:
        prompt = build_gdpx2_prompt(rec)
        wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        target = rec["target_text"] + "<turn|>"
        p_ids = tokenizer(wrapped, add_special_tokens=False)["input_ids"]
        t_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
        if len(t_ids) < 3:
            continue
        train_tensors.append((torch.tensor([p_ids + t_ids], dtype=torch.long), torch.tensor([t_ids], dtype=torch.long)))
    print(f"Pre-tokenized {len(train_tensors):,} training examples (avg len = {np.mean([x[0].shape[1] for x in train_tensors]):.0f} toks)")

    # Train 2 epochs (grad_accum=8 -> ~322 optimizer steps)
    epochs = 2
    grad_accum = 8
    total_steps = math.ceil(len(train_tensors) * epochs / grad_accum)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=1e-5)

    model.train()
    model.config.use_cache = False
    rng = np.random.default_rng(42)
    step_losses = []
    t_tr = time.time()
    step = 0

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_tensors))
        optimizer.zero_grad()
        acc_loss = 0.0
        acc_n = 0
        for idx_i, s_idx in enumerate(order):
            inp, t_lab = train_tensors[s_idx]
            inp, t_lab = inp.to(model.device), t_lab.to(model.device)
            t_len = t_lab.shape[1]
            out = model(input_ids=inp, logits_to_keep=t_len + 1)
            shift_logits = out.logits[:, :-1, :].contiguous()
            loss_raw = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                t_lab.view(-1),
            )
            (loss_raw / grad_accum).backward()
            acc_loss += float(loss_raw.item())
            acc_n += 1
            if (idx_i + 1) % grad_accum == 0 or (idx_i + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                mean_l = acc_loss / max(1, acc_n)
                step_losses.append(mean_l)
                if step % 25 == 0 or step == total_steps:
                    print(f"[Ep {ep}/{epochs} | Step {step:3d}/{total_steps}] loss={mean_l:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | {time.time() - t_tr:.0f}s")
                acc_loss = 0.0
                acc_n = 0

    LORA_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(LORA_DIR))
    print(f"Saved GDPx2 Primary Human QLoRA adapter to {LORA_DIR} in {(time.time() - t_tr)/60:.1f} min!")

    # Strict Blind Head-to-Head Evaluation: Frozen (adapter disabled) vs GDPx2-QLoRA (adapter enabled)
    model.eval()
    model.config.use_cache = True
    eval_rows = []

    for i, rec in enumerate(test_active, 1):
        prompt = build_gdpx2_prompt(rec)
        wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False).to(model.device)
        true_lfc = rec["true_lfc_top400"]
        true_sig_set = {tok[1:] for tok in rec["target_text"].split() if len(tok) > 1}

        # 1. Frozen CellGemma-E4B (adapter disabled)
        with model.disable_adapter():
            with torch.no_grad():
                out_f = model.generate(
                    **inputs, max_new_tokens=320, do_sample=True, temperature=0.7,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=[tokenizer.eos_token_id, eot_id],
                )
        txt_f = tokenizer.decode(out_f[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        up_f, dn_f = parse_degs(txt_f, gene_set)
        sc_f = score_prediction(up_f, dn_f, true_lfc, true_sig_set)

        # 2. GDPx2-QLoRA CellGemma-E4B (adapter enabled)
        with torch.no_grad():
            out_l = model.generate(
                **inputs, max_new_tokens=320, do_sample=True, temperature=0.7,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=[tokenizer.eos_token_id, eot_id],
            )
        txt_l = tokenizer.decode(out_l[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        up_l, dn_l = parse_degs(txt_l, gene_set)
        sc_l = score_prediction(up_l, dn_l, true_lfc, true_sig_set)

        eval_rows.append({
            "cell_line": rec["cell_line"],
            "compound": rec["compound"],
            "conc_uM": rec["conc_uM"],
            "true_n_sig": rec["n_sig_degs"],
            "frozen_n_pred": sc_f["n_pred"],
            "frozen_dir_acc": sc_f["dir_acc"],
            "frozen_rho": sc_f["spearman_rho"],
            "frozen_sig_recall": sc_f["sig_deg_recall_pct"],
            "lora_n_pred": sc_l["n_pred"],
            "lora_dir_acc": sc_l["dir_acc"],
            "lora_rho": sc_l["spearman_rho"],
            "lora_sig_recall": sc_l["sig_deg_recall_pct"],
        })
        if i % 4 == 0 or i == len(test_active):
            print(
                f"[EVAL {i:2d}/{len(test_active)}] {rec['cell_line'][:14]:14s} {rec['compound'][:16]:16s}@{rec['conc_uM']:g}uM | "
                f"Frozen: Dir={sc_f['dir_acc']:5.1f}% Rec={sc_f['sig_deg_recall_pct']:4.1f}% | "
                f"QLoRA: Dir={sc_l['dir_acc']:5.1f}% Rec={sc_l['sig_deg_recall_pct']:4.1f}%"
            )

    df = pd.DataFrame(eval_rows)
    df.to_csv(EVAL_CSV, index=False)
    print("\n=== PHASE 4 GDPx2 UNSEEN-COMPOUND SUMMARY ===")
    print(f"Frozen CellGemma-E4B : Mean DirAcc = {df['frozen_dir_acc'].mean():.1f}% | Mean Rho = {df['frozen_rho'].mean():+.3f} | Mean Top-100 Recall = {df['frozen_sig_recall'].mean():.2f}%")
    print(f"GDPx2-QLoRA (Ours)   : Mean DirAcc = {df['lora_dir_acc'].mean():.1f}% | Mean Rho = {df['lora_rho'].mean():+.3f} | Mean Top-100 Recall = {df['lora_sig_recall'].mean():.2f}%")
    p_dir = float(stats.ttest_rel(df["lora_dir_acc"], df["frozen_dir_acc"]).pvalue)
    p_rec = float(stats.ttest_rel(df["lora_sig_recall"], df["frozen_sig_recall"]).pvalue)
    print(f"Paired t-test (QLoRA vs Frozen): DirAcc p = {p_dir:.5f} | Top-100 Recall p = {p_rec:.5f}")
    make_fig7(df, step_losses, FIG7_PATH)


if __name__ == "__main__":
    main()
