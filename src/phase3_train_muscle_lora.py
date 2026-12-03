"""Phase 3: Stage 1 QLoRA Fine-Tuning of google/cellgemma-e4b on Primary Human Myoblasts (GSE229658).

Directly tests whether lightweight 4-bit QLoRA adaptation of Stage 1 CellGemma-E4B on
8 primary human myoblast donors (40 dose-response pairs across 16 -> 776 uM) fixes the
high-dose OOD failure we discovered in Phase 2 on unseen donors D126 & D127!

Strict Zero-Leakage Protocol:
  - Train set: 8 donors (40 pairs: D105..D125 x 5 doses) — exact same train split as Phase 2.
  - Test set:  2 strictly unseen donors (10 pairs: D126, D127 x 5 doses, including 388 & 776 uM).
  - Prompt tokens masked with labels=-100 (loss computed strictly on +GENE/-GENE target tokens).
  - Evaluates Mean-Shift Baseline vs. Frozen CellGemma vs. QLoRA CellGemma (all decoded via
    our Phase 2 MuscleExpressionDecoder) on held-out D126 & D127!

Outputs:
  - results/muscle_lora_adapter/ (PEFT adapter weights)
  - results/phase3_lora_benchmark.csv
  - results/fig6_phase3_lora_rescue.png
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
import safetensors.torch
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from phase2_train_muscle_decoder import (
    DOSE_MAP,
    ExpressionDecoder,
    METFORMIN_SMILES,
    TEST_DONORS,
    TRAIN_DONORS,
    load_gse229658_normalized,
    reconstruct_with_decoder,
)
from week1_media_screen import MODEL_ID, build_prompt, parse_degs

RESULTS_DIR = Path("/mnt/samsung/cellgemma-media/results")
DECODER_DIR = RESULTS_DIR / "muscle_decoder"
LORA_DIR = RESULTS_DIR / "muscle_lora_adapter"
BENCH_CSV = RESULTS_DIR / "phase3_lora_benchmark.csv"
FIG6_PATH = RESULTS_DIR / "fig6_phase3_lora_rescue.png"


def make_residual_target_text(true_expr: np.ndarray, baseline: np.ndarray, genes: list[str], top_k: int = 120) -> str:
    """Format ground-truth residual DEGs (+GENE / -GENE) in exact CellGemma Stage 1 format."""
    res = true_expr - baseline
    # Rank by absolute residual magnitude (excluding tiny noise < 0.05)
    order = np.argsort(np.abs(res))[::-1]
    tokens = []
    for idx in order:
        if abs(float(res[idx])) < 0.05:
            break
        sign = "+" if res[idx] > 0 else "-"
        tokens.append(f"{sign}{genes[idx]}")
        if len(tokens) >= top_k:
            break
    return " ".join(tokens)


def make_fig6(df: pd.DataFrame, out_path: Path):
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

    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.8), dpi=200)

    # Panel 1: Pearson Δ by Dose (Mean-Shift vs Frozen CellGemma vs Stage 1 QLoRA CellGemma)
    ax1 = axes[0]
    by_dose = df.groupby("dose_uM")[["r_mean_shift", "r_frozen_cg", "r_lora_cg"]].mean().reset_index().sort_values("dose_uM")
    x = np.arange(len(by_dose))
    w = 0.26
    ax1.bar(x - w, by_dose["r_mean_shift"], width=w, color="#6C7F96", alpha=0.85, label="Mean-Shift Baseline")
    ax1.bar(x, by_dose["r_frozen_cg"], width=w, color="#FF5C77", alpha=0.88, label="Frozen Stage 1 CellGemma + Decoder")
    ax1.bar(x + w, by_dose["r_lora_cg"], width=w, color="#00E5A0", alpha=0.94, label="Stage 1 QLoRA CellGemma + Decoder (Ours)")
    for i, r in by_dose.iterrows():
        ax1.text(i + w, r["r_lora_cg"] + 0.02, f"{r['r_lora_cg']:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#00E5A0")
        ax1.text(i, r["r_frozen_cg"] + 0.02, f"{r['r_frozen_cg']:.2f}", ha="center", va="bottom", fontsize=7.6, color="#FF5C77")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{int(d)} μM" for d in by_dose["dose_uM"]], fontsize=9.0, fontweight="bold")
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("Held-Out Unseen Donor Pearson Δ (D126 & D127)", fontsize=9.4)
    ax1.set_title("Dose-Response Rescue on Unseen Human Myoblast Donors", fontsize=10.8, fontweight="bold", loc="left", pad=10)
    ax1.grid(True, axis="y", alpha=0.4, linestyle=":")
    ax1.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=7.8, loc="upper left")

    # Panel 2: Overall Summary Bars (All 10 pairs vs High-Dose 388-776 uM)
    ax2 = axes[1]
    hi = df[df["dose_uM"] >= 388]
    cats = ["All 10 Held-Out Pairs\n(16 → 776 μM)", "High-Dose Bioreactor Stress\n(388 & 776 μM)"]
    m_vals = [float(df["r_mean_shift"].mean()), float(hi["r_mean_shift"].mean())]
    f_vals = [float(df["r_frozen_cg"].mean()), float(hi["r_frozen_cg"].mean())]
    l_vals = [float(df["r_lora_cg"].mean()), float(hi["r_lora_cg"].mean())]
    x2 = np.arange(2)
    ax2.bar(x2 - w, m_vals, width=w, color="#6C7F96", alpha=0.85, label="Mean-Shift Baseline")
    ax2.bar(x2, f_vals, width=w, color="#FF5C77", alpha=0.88, label="Frozen Stage 1 CellGemma")
    ax2.bar(x2 + w, l_vals, width=w, color="#00E5A0", alpha=0.94, label="Stage 1 QLoRA CellGemma (Ours)")
    for i in range(2):
        ax2.text(i - w, m_vals[i] + 0.02, f"{m_vals[i]:.3f}", ha="center", va="bottom", fontsize=8.4, color="#9FB0C4", fontweight="bold")
        ax2.text(i, f_vals[i] + 0.02, f"{f_vals[i]:.3f}", ha="center", va="bottom", fontsize=8.4, color="#FF5C77", fontweight="bold")
        ax2.text(i + w, l_vals[i] + 0.02, f"{l_vals[i]:.3f}", ha="center", va="bottom", fontsize=8.8, color="#00E5A0", fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=9.2, fontweight="bold")
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel("Mean Held-Out Pearson Δ", fontsize=9.4)
    ax2.set_title("Does Stage 1 QLoRA Fix the High-Dose Failure?", fontsize=10.8, fontweight="bold", loc="left", pad=10)
    ax2.grid(True, axis="y", alpha=0.4, linestyle=":")
    ax2.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=7.8, loc="upper right")

    fig.suptitle(
        "PHASE 3  |  STAGE 1 QLoRA FINE-TUNING OF CELLGEMMA-E4B ON PRIMARY HUMAN MYOBLASTS (GSE229658)",
        fontsize=12.4, fontweight="bold", color="#FFFFFF", y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.06, right=0.98, wspace=0.25)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Load Phase 2 MuscleExpressionDecoder + exact gene ordering & mean_delta_global
    cfg = json.loads((DECODER_DIR / "config.json").read_text(encoding="utf-8"))
    mean_deltas = json.loads((DECODER_DIR / "mean_delta_global.json").read_text(encoding="utf-8"))
    genes = sorted(mean_deltas.keys())
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    gene_set = set(genes)
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)

    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    safetensors.torch.load_model(decoder, str(DECODER_DIR / "model.safetensors"), strict=False)
    decoder.eval()

    # Load GSE229658 exact train/test split (8 train donors, 2 strictly held-out test donors D126/D127)
    norm_df, gse_genes = load_gse229658_normalized()
    assert gse_genes == genes, "Gene ordering mismatch vs muscle_decoder!"
    train_pairs, test_pairs = [], []
    for d in TRAIN_DONORS:
        ctrl = norm_df[f"M0_{d}"].to_numpy(dtype=np.float32)
        for m_code, dose_uM in DOSE_MAP.items():
            train_pairs.append({"donor": d, "dose_uM": float(dose_uM), "ctrl": ctrl, "pert": norm_df[f"{m_code}_{d}"].to_numpy(dtype=np.float32)})
    for d in TEST_DONORS:
        ctrl = norm_df[f"M0_{d}"].to_numpy(dtype=np.float32)
        for m_code, dose_uM in DOSE_MAP.items():
            test_pairs.append({"donor": d, "dose_uM": float(dose_uM), "ctrl": ctrl, "pert": norm_df[f"{m_code}_{d}"].to_numpy(dtype=np.float32)})
    print(f"GSE229658 Split: {len(train_pairs)} train pairs ({TRAIN_DONORS}) | {len(test_pairs)} test pairs ({TEST_DONORS})")

    # Load existing Phase 2 frozen benchmark numbers for exact comparison
    p2_df = pd.read_csv(RESULTS_DIR / "phase2_muscle_decoder_eval.csv")
    p2_lookup = {(str(r["donor"]), float(r["dose_uM"])): (float(r["mean_shift_pearson"]), float(r["cellgemma_muscle_pearson"])) for _, r in p2_df.iterrows()}

    # 2. Load 4-bit NF4 QLoRA google/cellgemma-e4b
    t0 = time.time()
    print(f"Loading 4-bit QLoRA {MODEL_ID}...")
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
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    # Avoid prepare_model_for_kbit_training() upcasting Gemma 4's 282K-vocab embeddings to FP32 (+11 GB OOM!)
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
    print(f"Loaded QLoRA model in {time.time() - t0:.1f}s")

    # 3. Pre-tokenize all 40 training examples (strictly masking prompt tokens with -100!)
    train_samples = []
    for p in train_pairs:
        ctrl = p["ctrl"]
        pert = p["pert"]
        baseline = np.maximum(0.0, ctrl + mean_vec)
        pert_txt = f"Drug name: Metformin\nDrug SMILES: {METFORMIN_SMILES}\nConcentration: {p['dose_uM']:g} uM"
        prompt = build_prompt(pert_txt, genes, ctrl, baseline)
        wrapped_prompt = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        target_text = make_residual_target_text(pert, baseline, genes, top_k=120) + "<turn|>"

        p_ids = tokenizer(wrapped_prompt, add_special_tokens=False)["input_ids"]
        t_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]
        assert p_ids.count(bos_id) == 1
        full_ids = p_ids + t_ids
        train_samples.append((torch.tensor([full_ids], dtype=torch.long), torch.tensor([t_ids], dtype=torch.long)))

    avg_len = sum(x[0].shape[1] for x in train_samples) / len(train_samples)
    print(f"Pre-tokenized {len(train_samples)} training examples | avg seq len = {avg_len:.0f} tokens")

    # 4. Fine-tune QLoRA (4 epochs, grad_accum=4, cosine LR=2e-4)
    epochs = 4
    grad_accum = 4
    total_steps = math.ceil(len(train_samples) * epochs / grad_accum)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=1e-5)

    model.train()
    model.config.use_cache = False
    rng = np.random.default_rng(42)
    t_train = time.time()
    step = 0
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_samples))
        ep_loss = 0.0
        optimizer.zero_grad()
        for idx_i, s_idx in enumerate(order):
            inp, t_lab = train_samples[s_idx]
            inp, t_lab = inp.to(model.device), t_lab.to(model.device)
            t_len = t_lab.shape[1]
            # Only project lm_head on the last (t_len + 1) tokens -> saves ~4.3 GB VRAM on Gemma 4's 282K vocab!
            out = model(input_ids=inp, logits_to_keep=t_len + 1)
            shift_logits = out.logits[:, :-1, :].contiguous()
            loss_raw = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                t_lab.view(-1),
            )
            loss = loss_raw / grad_accum
            loss.backward()
            ep_loss += float(loss_raw.item())
            if (idx_i + 1) % grad_accum == 0 or (idx_i + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
        print(f"Epoch {ep}/{epochs} | train_loss = {ep_loss / len(order):.4f} | elapsed = {time.time() - t_train:.1f}s")

    LORA_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(LORA_DIR))
    print(f"Saved Stage 1 QLoRA adapter to {LORA_DIR}")

    # 5. Evaluate Stage 1 QLoRA + Phase 2 MuscleExpressionDecoder on strictly unseen donors D126 & D127!
    model.eval()
    model.config.use_cache = True
    eval_rows = []
    for p in test_pairs:
        ctrl = p["ctrl"]
        pert = p["pert"]
        baseline = np.maximum(0.0, ctrl + mean_vec)
        true_delta = pert - ctrl

        pert_txt = f"Drug name: Metformin\nDrug SMILES: {METFORMIN_SMILES}\nConcentration: {p['dose_uM']:g} uM"
        prompt = build_prompt(pert_txt, genes, ctrl, baseline)
        wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=512, do_sample=True, temperature=0.7,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=[tokenizer.eos_token_id, eot_id],
            )
        text = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        up, down = parse_degs(text, gene_set)
        pred_expr = reconstruct_with_decoder(up, down, gene_to_idx, baseline, decoder)
        pred_delta = pred_expr - ctrl

        r_lora = float(stats.pearsonr(pred_delta, true_delta)[0])
        r_ms, r_froz = p2_lookup[(p["donor"], float(p["dose_uM"]))]
        eval_rows.append({
            "donor": p["donor"],
            "dose_uM": p["dose_uM"],
            "n_degs_lora": len(up) + len(down),
            "r_mean_shift": round(r_ms, 4),
            "r_frozen_cg": round(r_froz, 4),
            "r_lora_cg": round(r_lora, 4),
            "lora_beats_frozen": bool(r_lora > r_froz),
            "lora_beats_mean_shift": bool(r_lora > r_ms),
        })
        print(
            f"Unseen {p['donor']} @ {p['dose_uM']:5g} uM | MeanShift={r_ms:.4f} | "
            f"FrozenCG={r_froz:.4f} | QLoRA_CG={r_lora:.4f} (DEGs={len(up)+len(down)})"
        )

    df = pd.DataFrame(eval_rows)
    df.to_csv(BENCH_CSV, index=False)
    print("\n=== PHASE 3 HELD-OUT BENCHMARK SUMMARY (UNSEEN DONORS D126 & D127) ===")
    print(df.to_string(index=False))
    print(f"Mean Pearson Δ -> MeanShift: {df['r_mean_shift'].mean():.4f} | FrozenCG: {df['r_frozen_cg'].mean():.4f} | QLoRA_CG: {df['r_lora_cg'].mean():.4f}")
    hi = df[df["dose_uM"] >= 388]
    print(f"High-Dose (388-776 uM) -> MeanShift: {hi['r_mean_shift'].mean():.4f} | FrozenCG: {hi['r_frozen_cg'].mean():.4f} | QLoRA_CG: {hi['r_lora_cg'].mean():.4f}")
    make_fig6(df, FIG6_PATH)


if __name__ == "__main__":
    main()
