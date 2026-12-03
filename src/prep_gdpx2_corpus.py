"""Prepare Ginkgo Bioworks GDPx2 Primary Human DRUG-seq Corpus for CellGemma-E4B QLoRA.

Pulls all 2,136 full-transcriptome (cell_line, compound, concentration) conditions across:
  - human_skeletal_muscle_myoblasts (SkMMs)
  - human_dermal_fibroblast
  - human_aortic_smooth_muscle_cells (AoSMCs)
  - human_epithelial_melanocytes

Resolves canonical PubChem SMILES for all 89 compounds (cached locally), builds exact
CellGemma-E4B prompts (Source = top 1,000 expressed protein-coding genes per cell line;
Target = ranked +GENE/-GENE significant DEGs), and creates a STRICT ZERO-LEAKAGE
80/20 UNSEEN-COMPOUND split:
  - data/gdpx2_train.jsonl (~1,600 primary-cell examples across 71 training compounds)
  - data/gdpx2_test.jsonl  (strictly unseen 18 compounds in SkMMs + Dermal Fibroblasts)
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

DATA_DIR = Path("/mnt/samsung/cellgemma-media/data")
SMILES_CACHE = DATA_DIR / "gdpx2_smiles.json"
TRAIN_JSONL = DATA_DIR / "gdpx2_train.jsonl"
TEST_JSONL = DATA_DIR / "gdpx2_test.jsonl"
TOKEN_PATH = Path("/mnt/samsung/cellgemma-age/cache/hf/token")


def fetch_pubchem_smiles(name: str) -> str | None:
    """Resolve compound name -> canonical SMILES via PubChem REST API."""
    # Try exact name, then hyphen->space variant
    variants = [name, name.replace("-", " "), name.split("(")[0].strip()]
    for v in variants:
        if not v:
            continue
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            + urllib.parse.quote(v)
            + "/property/CanonicalSMILES,ConnectivitySMILES/JSON"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CellGemma-Media/1.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                props = data["PropertyTable"]["Properties"][0]
                smi = props.get("CanonicalSMILES") or props.get("ConnectivitySMILES") or props.get("SMILES")
                if smi:
                    return str(smi)
        except Exception:
            continue
    return None


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tok = TOKEN_PATH.read_text().strip()
    p_de = hf_hub_download("ginkgo-datapoints/GDPx2", "differential_expression.parquet", repo_type="dataset", token=tok)

    # Load protein-coding gene universe from our muscle atlas (19,545 HGNC symbols)
    atlas_z = np.load(DATA_DIR / "muscle_celltypes_pseudobulk.npz", allow_pickle=False)
    protein_coding = {str(g).upper() for g in atlas_z["genes"]}

    print("Reading GDPx2 differential_expression.parquet...")
    df = pd.read_parquet(p_de, columns=["cell_line", "compound", "concentration", "gene", "baseMean", "log2FoldChange", "pvalue"])
    df["gene"] = df["gene"].astype(str).str.upper()
    df = df[df["gene"].isin(protein_coding)].copy()
    print(f"Filtered to protein-coding genes: {len(df):,} rows across {df['gene'].nunique():,} genes")

    # 1. Resolve PubChem SMILES for all 89 compounds (cached)
    smiles_map: dict[str, str] = json.loads(SMILES_CACHE.read_text()) if SMILES_CACHE.exists() else {}
    compounds = sorted(df["compound"].dropna().unique().tolist())
    missing = [c for c in compounds if c not in smiles_map]
    if missing:
        print(f"Resolving PubChem SMILES for {len(missing)} compounds...")
        for i, c in enumerate(missing, 1):
            smi = fetch_pubchem_smiles(c)
            if smi:
                smiles_map[c] = smi
            time.sleep(0.18)
            if i % 20 == 0 or i == len(missing):
                print(f"  resolved {len(smiles_map)}/{len(compounds)} compounds...")
        SMILES_CACHE.write_text(json.dumps(smiles_map, indent=2))
    print(f"SMILES coverage: {len(smiles_map)} / {len(compounds)} compounds")

    # 2. Compute per-cell-line baseline top-1000 expressed genes (Source:) from mean baseMean
    cell_sources: dict[str, list[str]] = {}
    for cl, sub in df.groupby("cell_line"):
        g_mean = sub.groupby("gene")["baseMean"].mean().sort_values(ascending=False)
        cell_sources[str(cl)] = g_mean[g_mean > 0].head(1000).index.tolist()
        print(f"  {cl:35s}: top 5 baseline genes = {cell_sources[str(cl)][:5]}")

    # 3. Strict 80/20 Unseen-Compound Split (deterministic seed=42)
    valid_comps = sorted([c for c in compounds if c in smiles_map])
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(valid_comps))
    n_test = max(12, int(round(0.20 * len(valid_comps))))
    test_comps = set(valid_comps[i] for i in perm[:n_test])
    train_comps = set(valid_comps[i] for i in perm[n_test:])
    print(f"Compound split (ZERO LEAKAGE): {len(train_comps)} train compounds | {len(test_comps)} strictly unseen test compounds")

    # 4. Build CellGemma ranked +GENE/-GENE target records for every (cell_line, compound, concentration)
    train_recs, test_recs = [], []
    grouped = df.groupby(["cell_line", "compound", "concentration"])
    for (cl, comp, conc_nM), sub in grouped:
        if comp not in smiles_map:
            continue
        # Keep expressed genes with finite LFC
        sub = sub.dropna(subset=["log2FoldChange", "baseMean", "pvalue"])
        sub = sub[sub["baseMean"] >= 5.0]
        # Significant DEGs (pvalue < 0.05 & |LFC| >= 0.25), ranked by |LFC| descending (max 100)
        sig = sub[(sub["pvalue"] < 0.05) & (sub["log2FoldChange"].abs() >= 0.25)].copy()
        sig["abs_lfc"] = sig["log2FoldChange"].abs()
        sig = sig.sort_values("abs_lfc", ascending=False).head(100)
        if len(sig) < 5:
            # Skip inert / zero-response low-dose wells so LoRA learns real signal, EXCEPT keep in test for dose curves!
            if comp in train_comps:
                continue

        target_tokens = [f"{'+' if float(r.log2FoldChange) > 0 else '-'}{r.gene}" for r in sig.itertuples()]
        # Also store full top-300 gene->LFC dict for test evaluation
        eval_sub = sub.reindex(sub["log2FoldChange"].abs().sort_values(ascending=False).index).head(400)
        lfc_map = {str(r.gene): round(float(r.log2FoldChange), 4) for r in eval_sub.itertuples()}

        conc_uM = round(float(conc_nM) / 1000.0, 4)
        rec = {
            "cell_line": str(cl),
            "compound": str(comp),
            "smiles": smiles_map[str(comp)],
            "conc_nM": float(conc_nM),
            "conc_uM": conc_uM,
            "n_sig_degs": len(target_tokens),
            "target_text": " ".join(target_tokens),
            "source_genes": cell_sources[str(cl)],
        }
        if comp in train_comps:
            train_recs.append(rec)
        else:
            rec["true_lfc_top400"] = lfc_map
            test_recs.append(rec)

    with open(TRAIN_JSONL, "w", encoding="utf-8") as f:
        for r in train_recs:
            f.write(json.dumps(r) + "\n")
    with open(TEST_JSONL, "w", encoding="utf-8") as f:
        for r in test_recs:
            f.write(json.dumps(r) + "\n")

    print(f"\nSAVED GDPx2 QLoRA CORPUS:")
    print(f"  Train: {len(train_recs):,} primary-cell active conditions -> {TRAIN_JSONL}")
    print(f"  Test:  {len(test_recs):,} strictly unseen-compound conditions -> {TEST_JSONL}")


if __name__ == "__main__":
    main()
