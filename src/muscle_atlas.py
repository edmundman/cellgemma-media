"""Build cell-type-resolved human skeletal muscle pseudobulks from Kedlian et al. (Nature Aging 2024).

Extracts clean baseline expression profiles for:
  - MuSC / Myoblast (satellite cells)
  - Myofiber / Myotube (skeletal muscle fibers)
  - Fibroblast / FAP (fibro-adipogenic progenitors & fibroblasts)
  - Vascular Endothelial
  - Adipocyte

Aligned to CellGemma's protein-coding gene universe (library-size norm target_sum=1e4 + log1p).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from scipy import sparse

DATA_DIR = Path("/mnt/samsung/cellgemma-media/data")
H5AD_PATH = DATA_DIR / "human_muscle_atlas.h5ad"
OUT_NPZ = DATA_DIR / "muscle_celltypes_pseudobulk.npz"
OUT_META = DATA_DIR / "muscle_celltypes_summary.csv"

# Canonical cell-type buckets matching PB's tissue engineering targets (order matters!)
def assign_bucket(label: str) -> str | None:
    low = str(label).lower()
    if "satellite" in low or "myoblast" in low:
        return "MuSC_Myoblast"
    if "smooth muscle" in low:
        return None
    if any(k in low for k in ["type i muscle", "type ii muscle", "myofiber", "myocyte", "myonucle"]) or low == "muscle cell":
        return "Myofiber_Myotube"
    if any(k in low for k in ["fibroblast", "fap", "tenocyte"]):
        return "Fibroblast_FAP"
    if any(k in low for k in ["endothelial", "capillary", "arterial", "venous", "vascular"]):
        return "Endothelial"
    if "adipocyte" in low:
        return "Adipocyte"
    return None

BUCKET_NAMES = ["MuSC_Myoblast", "Myofiber_Myotube", "Fibroblast_FAP", "Endothelial", "Adipocyte"]


def main():
    t0 = time.time()
    # Use tahoe's 19,720 protein-coding gene universe (superset covering growth factors & myogenic markers)
    md_path = hf_hub_download("google/cellgemma-e4b", "decoders/tahoe/mean_delta_global.json")
    mean_deltas = json.loads(Path(md_path).read_text(encoding="utf-8"))
    target_genes = sorted({k.upper() for k in mean_deltas})

    print(f"Opening {H5AD_PATH} in backed='r' mode...")
    adata = ad.read_h5ad(H5AD_PATH, backed="r")
    print(f"Atlas shape: {adata.n_obs:,} cells x {adata.n_vars:,} genes")

    obs = adata.obs.copy()
    var = adata.var.copy()
    ct_col = "cell_type" if "cell_type" in obs.columns else [c for c in obs.columns if "cell" in c.lower()][0]
    print(f"Using cell type column '{ct_col}'. Top raw cell types:")
    print(obs[ct_col].value_counts().head(15))

    obs["bucket"] = obs[ct_col].astype(str).map(assign_bucket)
    print("\nMapped tissue-engineering cell-type buckets:")
    print(obs["bucket"].value_counts(dropna=False))

    if "feature_name" in var.columns:
        var_syms = var["feature_name"].astype(str).str.upper().to_numpy()
    else:
        var_syms = var.index.astype(str).str.upper().to_numpy()

    sym_to_col = {}
    for i, s in enumerate(var_syms):
        if s not in sym_to_col:
            sym_to_col[s] = i

    matched_t, matched_v = [], []
    for ti, g in enumerate(target_genes):
        if g in sym_to_col:
            matched_t.append(ti)
            matched_v.append(sym_to_col[g])
    matched_t = np.array(matched_t, dtype=np.int64)
    matched_v = np.array(matched_v, dtype=np.int64)
    print(f"Matched {len(matched_t):,} / {len(target_genes):,} protein-coding genes")

    buckets = [b for b in BUCKET_NAMES if (obs["bucket"] == b).sum() >= 50]
    bucket_to_row = {b: i for i, b in enumerate(buckets)}
    codes = obs["bucket"].map(bucket_to_row).fillna(-1).astype(np.int64).to_numpy()

    # Check if raw counts exist in adata.raw.X or adata.X
    use_raw = adata.raw is not None
    print(f"Reading counts from {'adata.raw.X' if use_raw else 'adata.X'}...")
    counts = np.zeros((len(buckets), len(target_genes)), dtype=np.float64)

    chunk = 40_000
    for start in range(0, adata.n_obs, chunk):
        end = min(start + chunk, adata.n_obs)
        c_chunk = codes[start:end]
        keep = c_chunk >= 0
        if not keep.any():
            continue
        X_chunk = adata.raw.X[start:end] if use_raw else adata.X[start:end]
        X_sub = X_chunk[keep][:, matched_v]
        if not sparse.issparse(X_sub):
            X_sub = sparse.csr_matrix(np.asarray(X_sub))
        else:
            X_sub = X_sub.tocsr()
        c_keep = c_chunk[keep]
        uniq_b, inv = np.unique(c_keep, return_inverse=True)
        ind = sparse.csr_matrix(
            (np.ones(len(c_keep), dtype=np.float64), (inv, np.arange(len(c_keep)))),
            shape=(len(uniq_b), len(c_keep)),
        )
        counts[np.ix_(uniq_b, matched_t)] += np.asarray((ind @ X_sub).todense())
    adata.file.close()

    totals = counts.sum(axis=1, keepdims=True)
    expr_log1p = np.log1p(counts / np.maximum(totals, 1.0) * 1e4).astype(np.float32)

    np.savez_compressed(
        OUT_NPZ,
        expr=expr_log1p.T,  # (n_genes, n_buckets)
        genes=np.array(target_genes, dtype=str),
        cell_types=np.array(buckets, dtype=str),
    )

    summary = []
    for i, b in enumerate(buckets):
        summary.append({
            "cell_type": b,
            "n_cells": int((obs["bucket"] == b).sum()),
            "expressed_genes": int((expr_log1p[i] > 0).sum()),
            "max_log1p": round(float(expr_log1p[i].max()), 3),
        })
    sum_df = pd.DataFrame(summary)
    sum_df.to_csv(OUT_META, index=False)
    print(f"\nSaved {OUT_NPZ} in {time.time() - t0:.1f}s:")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()
