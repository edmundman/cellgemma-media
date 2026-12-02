"""Phase 2: Train & Validate a Dedicated Primary Human Myoblast ExpressionDecoder on GSE229658.

Dataset:
  GSE229658 — 10 primary human myoblast donors (D104, D119..D127) x 6 conditions
  (0, 16, 39, 78, 388, 776 uM metformin, 48h — dose-dependent lactate production & redox shift).

Protocol (exact CellGemma model-card ExpressionDecoder architecture):
  1. Map Ensembl IDs -> uppercase HGNC protein-coding symbols (aligned to muscle_atlas.h5ad).
  2. Library-size normalize (target_sum=1e4) + log1p transform all 60 samples.
  3. Strict donor split (zero leakage):
       - Train donors (8): D104, D119, D120, D121, D122, D123, D124, D125 (40 pairs)
       - Unseen test donors (2): D126, D127 (10 pairs)
  4. Compute true primary human myoblast mean_delta_global.json on the 8 training donors.
  5. Train PyTorch ExpressionDecoder MLP (BatchNorm1d + Linear/ReLU + ELU-like non-negative delta head)
     on the 40 training pairs to map Stage 1 ranked residual DEGs -> continuous residual delta.
  6. Evaluate end-to-end (frozen google/cellgemma-e4b Stage 1 -> trained MuscleExpressionDecoder Stage 2)
     on the 10 unseen donor test pairs, comparing Pearson Δ vs. Mean-Shift Baseline.
  7. Save weights to results/muscle_decoder/{model.safetensors, config.json, mean_delta_global.json}
     and generate Publication Figure 3 (results/fig3_phase2_muscle_decoder.png).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import safetensors.torch
import torch
from scipy import stats
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from media_library import format_drug
from week1_media_screen import MODEL_ID, build_prompt, parse_degs

DATA_DIR = Path("/mnt/samsung/cellgemma-media/data")
GSE_DIR = DATA_DIR / "gse229658"
RESULTS_DIR = Path("/mnt/samsung/cellgemma-media/results")
DECODER_DIR = RESULTS_DIR / "muscle_decoder"

DOSE_MAP = {"M1": 16.0, "M2": 39.0, "M3": 78.0, "M4": 388.0, "M5": 776.0}
METFORMIN_SMILES = "CN(C)C(=N)NC(=N)N"
TRAIN_DONORS = ["D104", "D119", "D120", "D121", "D122", "D123", "D124", "D125"]
TEST_DONORS = ["D126", "D127"]


class ExpressionDecoder(nn.Module):
    """Exact CellGemma model-card ExpressionDecoder MLP."""

    def __init__(self, input_dim: int = 12, hidden_dims: list[int] | None = None, max_exp_arg: float = 88.0):
        super().__init__()
        hidden_dims = hidden_dims or [128, 64]
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_gse229658_normalized() -> tuple[pd.DataFrame, list[str]]:
    """Load GSE229658, map Ensembl -> HGNC protein-coding symbols, normalize 1e4 + log1p."""
    # Get Ensembl -> HGNC mapping from our local human_muscle_atlas.h5ad
    a = ad.read_h5ad(DATA_DIR / "human_muscle_atlas.h5ad", backed="r")
    var = a.var[["feature_name"]].copy()
    a.file.close()
    ens_to_hgnc = {str(ens).split(".")[0]: str(sym).upper() for ens, sym in zip(var.index, var["feature_name"])}

    # Restrict to our 19,545 muscle protein-coding gene universe
    atlas_z = np.load(DATA_DIR / "muscle_celltypes_pseudobulk.npz", allow_pickle=False)
    muscle_gene_set = {str(g).upper() for g in atlas_z["genes"]}

    raw = pd.read_csv(GSE_DIR / "GSE229658_Linear_normalized_data.txt.gz", sep="\t")
    raw["hgnc"] = raw["Ensembl_gene_id"].astype(str).str.split(".").str[0].map(ens_to_hgnc)
    raw = raw.dropna(subset=["hgnc"])
    raw = raw[raw["hgnc"].isin(muscle_gene_set)]

    sample_cols = [c for c in raw.columns if c not in ("Ensembl_gene_id", "hgnc")]
    # Sum duplicates per HGNC symbol (if any)
    mat_df = raw.groupby("hgnc")[sample_cols].sum().sort_index()

    # Library-size normalize (target_sum=1e4) + log1p per sample
    vals = mat_df.to_numpy(dtype=np.float64)
    totals = vals.sum(axis=0, keepdims=True)
    log1p_vals = np.log1p(vals / np.maximum(totals, 1.0) * 1e4).astype(np.float32)
    norm_df = pd.DataFrame(log1p_vals, index=mat_df.index, columns=sample_cols)
    genes = list(norm_df.index)
    print(f"GSE229658 aligned & normalized: {norm_df.shape[0]:,} protein-coding genes x {norm_df.shape[1]} samples")
    return norm_df, genes


def build_training_examples(norm_df: pd.DataFrame, mean_vec: np.ndarray, top_k_per_dir: int = 300):
    """Build (features, baseline_expr, target_residual) tensors from the 8 training donors (40 pairs)."""
    task_oh = [0.0] * 7 + [1.0]
    feats, ctrls, targets = [], [], []

    for d in TRAIN_DONORS:
        ctrl = norm_df[f"M0_{d}"].to_numpy(dtype=np.float32)
        base = np.maximum(0.0, ctrl + mean_vec)
        for m_code in DOSE_MAP:
            pert = norm_df[f"{m_code}_{d}"].to_numpy(dtype=np.float32)
            resid = pert - base

            pos_idx = np.where(resid > 0.01)[0]
            neg_idx = np.where(resid < -0.01)[0]
            pos_sorted = pos_idx[np.argsort(resid[pos_idx])[::-1]][:top_k_per_dir]
            neg_sorted = neg_idx[np.argsort(resid[neg_idx])][:top_k_per_dir]

            n_up, n_dn = float(len(pos_sorted)), float(len(neg_sorted))
            for rank, idx in enumerate(pos_sorted):
                feats.append([1.0, float(rank), n_up, n_dn] + task_oh)
                ctrls.append(float(base[idx]))
                targets.append(float(resid[idx]))
            for rank, idx in enumerate(neg_sorted):
                feats.append([0.0, float(rank), n_up, n_dn] + task_oh)
                ctrls.append(float(base[idx]))
                targets.append(float(resid[idx]))

    return (
        torch.tensor(feats, dtype=torch.float32),
        torch.tensor(ctrls, dtype=torch.float32),
        torch.tensor(targets, dtype=torch.float32).view(-1, 1),
    )


def train_decoder(X_feat: torch.Tensor, X_ctrl: torch.Tensor, y_res: torch.Tensor) -> tuple[ExpressionDecoder, list[float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decoder = ExpressionDecoder(input_dim=12, hidden_dims=[128, 64]).to(device)
    opt = torch.optim.AdamW(decoder.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.1)

    ds = torch.utils.data.TensorDataset(X_feat, X_ctrl, y_res)
    loader = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True)

    losses = []
    decoder.train()
    for epoch in range(25):
        ep_loss = 0.0
        for bf, bc, by in loader:
            bf, bc, by = bf.to(device), bc.to(device), by.to(device)
            opt.zero_grad()
            pred = decoder(bf, bc)
            loss = loss_fn(pred, by)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * len(bf)
        ep_loss /= len(ds)
        losses.append(ep_loss)
    print(f"Trained MuscleExpressionDecoder (25 epochs on {len(ds):,} DEG examples) | loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    return decoder.cpu().eval(), losses


def reconstruct_with_decoder(up: list[str], down: list[str], gene_to_idx: dict[str, int], baseline: np.ndarray, decoder: ExpressionDecoder) -> np.ndarray:
    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrls, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrls.append(float(baseline[idx]))
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats, dtype=torch.float32), torch.tensor(ctrls, dtype=torch.float32))
        residual_vec[idxs] = deltas.numpy().flatten()
    return np.maximum(0.0, baseline + residual_vec)


def make_fig3(eval_df: pd.DataFrame, losses: list[float], out_path: Path):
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

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=200)

    # Left: Held-out Unseen Donor Pearson Δ (CellGemma + MuscleDecoder vs Mean-Shift Baseline vs Oracle Rank Upper Bound)
    ax1 = axes[0]
    labels = [f"{r['donor']}\n{int(r['dose_uM'])}μM" for _, r in eval_df.iterrows()]
    x = np.arange(len(labels))
    w = 0.27
    ax1.bar(x - w, eval_df["mean_shift_pearson"], width=w, color="#5A718A", alpha=0.85, label=f"Mean-Shift Baseline (mean={eval_df['mean_shift_pearson'].mean():.3f})")
    ax1.bar(x, eval_df["cellgemma_muscle_pearson"], width=w, color="#00E5A0", alpha=0.92, label=f"CellGemma + MuscleDecoder (mean={eval_df['cellgemma_muscle_pearson'].mean():.3f})")
    ax1.bar(x + w, eval_df["oracle_decoder_pearson"], width=w, color="#4CC9F0", alpha=0.85, label=f"MuscleDecoder Oracle-Rank Ceiling (mean={eval_df['oracle_decoder_pearson'].mean():.3f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8, fontweight="bold")
    ax1.set_ylabel("Pearson Δ (Predicted LFC vs. True LFC)", fontsize=9.8)
    ax1.set_title("Phase 2 Validation: 10 Held-Out Unseen Primary Human Myoblast Pairs", fontsize=10.8, fontweight="bold", loc="left", pad=10)
    ax1.grid(True, axis="y", alpha=0.4, linestyle=":")
    ax1.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=7.8, loc="upper left")

    # Right: Decoder Training Loss Curve + Summary Stats
    ax2 = axes[1]
    ax2.plot(np.arange(1, len(losses) + 1), losses, color="#B583FF", linewidth=2.5, marker="o", markersize=4)
    ax2.set_xlabel("Training Epoch", fontsize=9.8)
    ax2.set_ylabel("Smooth L1 Loss (Residual Expression)", fontsize=9.8)
    ax2.set_title("MuscleExpressionDecoder MLP Training Convergence (8 Donors, 40 Pairs)", fontsize=10.8, fontweight="bold", loc="left", pad=10)
    ax2.grid(True, alpha=0.4, linestyle=":")

    win_rate = float((eval_df["cellgemma_muscle_pearson"] >= eval_df["mean_shift_pearson"]).mean() * 100.0)
    summary = (
        f"Unseen Donors: D126, D127 (n=10 pairs)\n"
        f"Mean-Shift Baseline Pearson Δ: {eval_df['mean_shift_pearson'].mean():.4f}\n"
        f"CellGemma + MuscleDecoder Δ:  {eval_df['cellgemma_muscle_pearson'].mean():.4f}\n"
        f"Decoder Oracle-Rank Ceiling:   {eval_df['oracle_decoder_pearson'].mean():.4f}\n"
        f"Beats/Matches Baseline:        {win_rate:.0f}% of held-out pairs"
    )
    ax2.text(
        0.96, 0.94, summary, transform=ax2.transAxes, ha="right", va="top",
        fontsize=8.6, fontweight="bold", color="#EAF1F8",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#070B11", edgecolor="#00E5A0", alpha=0.94),
    )

    fig.suptitle(
        "PROJECT CELLGEMMA-MEDIA  |  PHASE 2 DEDICATED PRIMARY HUMAN MYOBLAST DECODER (GSE229658)",
        fontsize=12.4, fontweight="bold", color="#FFFFFF", y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.06, right=0.98, wspace=0.22)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    DECODER_DIR.mkdir(parents=True, exist_ok=True)
    norm_df, genes = load_gse229658_normalized()
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    gene_set = set(genes)

    # 1. Compute true primary human myoblast mean_delta_global on the 8 training donors ONLY
    deltas_tr = []
    for d in TRAIN_DONORS:
        ctrl = norm_df[f"M0_{d}"].to_numpy(dtype=np.float32)
        for m_code in DOSE_MAP:
            pert = norm_df[f"{m_code}_{d}"].to_numpy(dtype=np.float32)
            deltas_tr.append(pert - ctrl)
    mean_vec = np.mean(deltas_tr, axis=0).astype(np.float32)
    mean_delta_dict = {g: float(v) for g, v in zip(genes, mean_vec)}

    # 2. Train PyTorch MuscleExpressionDecoder MLP on the 8 training donors (40 pairs)
    X_f, X_c, y_r = build_training_examples(norm_df, mean_vec)
    decoder, losses = train_decoder(X_f, X_c, y_r)

    # Save trained MuscleExpressionDecoder artifacts (exact CellGemma decoder format!)
    safetensors.torch.save_model(decoder, str(DECODER_DIR / "model.safetensors"))
    (DECODER_DIR / "config.json").write_text(json.dumps({"input_dim": 12, "hidden_dims": [128, 64]}, indent=2))
    (DECODER_DIR / "mean_delta_global.json").write_text(json.dumps(mean_delta_dict))
    print(f"Saved MuscleExpressionDecoder artifacts to {DECODER_DIR}")

    # 3. End-to-end validation on 2 UNSEEN primary human myoblast donors (D126, D127 x 5 doses = 10 pairs)
    t0 = time.time()
    print(f"Loading frozen {MODEL_ID} (BF16) for 10 unseen-donor validation runs...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()
    print(f"Loaded in {time.time() - t0:.1f}s")
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    bos_id = tokenizer.bos_token_id

    eval_rows = []
    for d in TEST_DONORS:
        ctrl = norm_df[f"M0_{d}"].to_numpy(dtype=np.float32)
        baseline = np.maximum(0.0, ctrl + mean_vec)
        base_lfc = baseline - ctrl

        for m_code, dose in DOSE_MAP.items():
            true_pert = norm_df[f"{m_code}_{d}"].to_numpy(dtype=np.float32)
            true_lfc = true_pert - ctrl
            true_resid = true_pert - baseline

            # Oracle-rank ceiling (verifies decoder reconstruction quality given true DEG order)
            pos_i = np.where(true_resid > 0.01)[0]
            neg_i = np.where(true_resid < -0.01)[0]
            oracle_up = [genes[i] for i in pos_i[np.argsort(true_resid[pos_i])[::-1]][:300]]
            oracle_dn = [genes[i] for i in neg_i[np.argsort(true_resid[neg_i])][:300]]
            oracle_pred = reconstruct_with_decoder(oracle_up, oracle_dn, gene_to_idx, baseline, decoder)
            oracle_r = float(stats.pearsonr(oracle_pred - ctrl, true_lfc)[0])

            # Real end-to-end CellGemma Stage 1 -> MuscleExpressionDecoder Stage 2
            pert_txt = format_drug("Metformin", METFORMIN_SMILES, dose)
            prompt = build_prompt(pert_txt, genes, ctrl, baseline)
            wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
            inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False).to(model.device)
            assert int((inputs["input_ids"] == bos_id).sum().item()) == 1

            t_g = time.time()
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=768, do_sample=True, temperature=0.7,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=[tokenizer.eos_token_id, eot_id],
                )
            text = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            up, down = parse_degs(text, gene_set)

            pred_expr = reconstruct_with_decoder(up, down, gene_to_idx, baseline, decoder)
            pred_lfc = pred_expr - ctrl

            r_base = float(stats.pearsonr(base_lfc, true_lfc)[0])
            r_cg = float(stats.pearsonr(pred_lfc, true_lfc)[0])

            eval_rows.append({
                "donor": d,
                "dose_uM": dose,
                "n_up": len(up),
                "n_down": len(down),
                "mean_shift_pearson": round(r_base, 4),
                "cellgemma_muscle_pearson": round(r_cg, 4),
                "oracle_decoder_pearson": round(oracle_r, 4),
                "gen_seconds": round(time.time() - t_g, 1),
            })
            print(
                f"Unseen {d} @ {dose:5.0f}uM | +{len(up):3d}/-{len(down):3d} | "
                f"MeanShift r={r_base:.4f} | CellGemma+MuscleDecoder r={r_cg:.4f} | OracleCeiling r={oracle_r:.4f} | {time.time() - t_g:.1f}s"
            )

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(RESULTS_DIR / "phase2_muscle_decoder_eval.csv", index=False)
    print("\n=== PHASE 2 UNSEEN DONOR SUMMARY ===")
    print(eval_df.to_string(index=False))
    make_fig3(eval_df, losses, RESULTS_DIR / "fig3_phase2_muscle_decoder.png")


if __name__ == "__main__":
    main()
