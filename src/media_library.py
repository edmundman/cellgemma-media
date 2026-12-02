"""Curated Media Perturbation Library & Biological Scoring Signatures for CellGemma-Media.

Incorporates PB's requirements:
- Gold-standard expensive recombinant growth factors (FGF2, IGF1, TGFB1, EGF, HGF, PDGFB)
- Food-grade & bulk-scalable small molecules with BOTH reagent price and bulk commodity scale price
- Natural-log concentration ladders (e.g., 0.1, 0.3, 1, 3, 10, 30 uM)
- Autocrine & paracrine secretome output scoring (endogenous growth factor / hypertrophy signaling)
- Inflammatory dead-cell debris / DAMP stress signatures & tissue-specific hypertrophy/fibrosis/viability gates
"""

from __future__ import annotations

import math

# Expensive recombinant growth-factor reference targets (via kg_sentences.json)
GOLD_GROWTH_FACTORS = ["FGF2", "IGF1", "TGFB1", "EGF", "HGF", "PDGFB"]

# Inflammatory dead-cell debris / DAMP stress controls
DAMP_STRESSORS = ["TNF", "IL1B", "HMGB1", "S100A9"]

# Natural-log spaced dose ladder (approx e^0, e^1.1, e^2.2, e^3.4 -> 0.1, 0.3, 1, 3, 10, 30 uM)
LN_DOSE_LADDER_UM = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]

# Low-cost & food-grade-scalable small molecules (canonical PubChem SMILES)
# price_reagent_usd_per_g = current Sigma/medical-grade catalog ballpark
# price_bulk_food_usd_per_g = estimated commodity / food-grade mass-production scale
MEDIA_CANDIDATES = [
    {
        "name": "Spermidine",
        "smiles": "NCCCCNCCCN",
        "default_uM": 10.0,
        "grade": "food_grade_scalable",
        "mechanism": "Autophagy / translation initiation (eIF5A hypusination)",
        "price_reagent_usd_per_g": 45.0,
        "price_bulk_food_usd_per_g": 0.40,
    },
    {
        "name": "Creatine",
        "smiles": "CN(CC(=O)O)C(=N)N",
        "default_uM": 30.0,
        "grade": "commodity_food_grade",
        "mechanism": "Myoblast ATP buffering / IGF1 & myogenic hypertrophy support",
        "price_reagent_usd_per_g": 0.50,
        "price_bulk_food_usd_per_g": 0.015,
    },
    {
        "name": "Taurine",
        "smiles": "NCCS(=O)(=O)O",
        "default_uM": 30.0,
        "grade": "commodity_food_grade",
        "mechanism": "Osmoprotectant / antioxidant / ER-stress buffer",
        "price_reagent_usd_per_g": 0.40,
        "price_bulk_food_usd_per_g": 0.008,
    },
    {
        "name": "Nicotinamide",
        "smiles": "NC(=O)c1cccnc1",
        "default_uM": 30.0,
        "grade": "commodity_food_grade",
        "mechanism": "NAD+ precursor / sirtuin & mitochondrial homeostasis",
        "price_reagent_usd_per_g": 0.60,
        "price_bulk_food_usd_per_g": 0.012,
    },
    {
        "name": "Ascorbic_Acid",
        "smiles": "OC[C@H](O)[C@H]1OC(=O)C(O)=C1O",
        "default_uM": 30.0,
        "grade": "commodity_food_grade",
        "mechanism": "Antioxidant / ECM & collagen cofactor / myoblast proliferation",
        "price_reagent_usd_per_g": 0.30,
        "price_bulk_food_usd_per_g": 0.005,
    },
    {
        "name": "Beta_Hydroxybutyrate",
        "smiles": "CC(O)CC(=O)O",
        "default_uM": 30.0,
        "grade": "food_grade_scalable",
        "mechanism": "Endogenous ketone / class I HDAC inhibitor / anti-inflammasome",
        "price_reagent_usd_per_g": 8.0,
        "price_bulk_food_usd_per_g": 0.05,
    },
    {
        "name": "Ethanolamine",
        "smiles": "NCCO",
        "default_uM": 30.0,
        "grade": "commodity_food_grade",
        "mechanism": "Phospholipid precursor (key serum-free media component)",
        "price_reagent_usd_per_g": 0.25,
        "price_bulk_food_usd_per_g": 0.003,
    },
    {
        "name": "Quercetin",
        "smiles": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "default_uM": 10.0,
        "grade": "commodity_food_grade",
        "mechanism": "Plant flavonoid / anti-inflammatory DAMP & NF-kB buffer",
        "price_reagent_usd_per_g": 2.50,
        "price_bulk_food_usd_per_g": 0.04,
    },
    {
        "name": "Berberine",
        "smiles": "COc1ccc2cc3[n+](cc2c1OC)CCc1cc2c(cc1-3)OCO2",
        "default_uM": 3.0,
        "grade": "food_grade_scalable",
        "mechanism": "Plant alkaloid / insulin-mimetic / AMPK & glucose uptake",
        "price_reagent_usd_per_g": 5.0,
        "price_bulk_food_usd_per_g": 0.08,
    },
    {
        "name": "CHIR99021",
        "smiles": "Cc1cnc(-c2ccc(Cl)cc2Cl)n1CCNCc1ccc(C#N)cn1",
        "default_uM": 3.0,
        "grade": "scalable_small_molecule",
        "mechanism": "GSK3b inhibitor / canonical Wnt agonist (FGF2/expansion mimic)",
        "price_reagent_usd_per_g": 3500.0,
        "price_bulk_food_usd_per_g": 15.0,
    },
    {
        "name": "SB431542",
        "smiles": "NC(=O)c1ccc(-c2nc(-c3ccccn3)c(-c3ccc4c(c3)OCO4)[nH]2)cc1",
        "default_uM": 10.0,
        "grade": "scalable_small_molecule",
        "mechanism": "TGFbR/ALK5 inhibitor (blocks fibrotic drift, boosts myogenesis)",
        "price_reagent_usd_per_g": 1800.0,
        "price_bulk_food_usd_per_g": 10.0,
    },
    {
        "name": "Dexamethasone",
        "smiles": "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@@]3(F)[C@@H](O)C[C@]2(C)[C@@]1(O)C(=O)CO",
        "default_uM": 1.0,
        "grade": "off_patent_commodity",
        "mechanism": "Glucocorticoid / anti-DAMP & insulin-synergistic myogenesis",
        "price_reagent_usd_per_g": 30.0,
        "price_bulk_food_usd_per_g": 0.80,
    },
]

# Biological readout gene sets (PB's core targets!)
SIGNATURES = {
    # Autocrine & paracrine growth-factor/hypertrophy secretome (PB Note 1!)
    "autocrine_paracrine_gf": [
        "FGF2", "IGF1", "IGF2", "HGF", "VEGFA", "PDGFA", "PDGFB",
        "LIF", "EGF", "NRG1", "BMP4", "TGFB1",
    ],
    # Negative hypertrophy brake (myostatin & atrophy E3 ligases — want DOWN)
    "atrophy_brake": ["MSTN", "FBXO32", "TRIM63", "FOXO3"],
    # Proliferation / MAPK growth program (FGF2 target)
    "proliferation_mapk": ["MKI67", "TOP2A", "CCND1", "CDK4", "PCNA", "EGR1", "DUSP6", "FOS", "MYC"],
    # Myogenesis & skeletal muscle hypertrophy
    "myogenesis_hypertrophy": ["PAX7", "MYOD1", "MYF5", "MYOG", "MYH1", "MYH2", "MYH3", "ACTA1", "CKM", "DES", "PPARGC1A"],
    # Fibrosis / ECM stiffening (want controlled in co-culture)
    "fibrosis_ecm": ["COL1A1", "COL1A2", "COL3A1", "FN1", "ACTA2", "SERPINE1", "POSTN"],
    # Adipogenesis / marbling
    "adipogenesis": ["PPARG", "CEBPA", "FABP4", "ADIPOQ", "PLIN1", "LPL"],
    # Endothelial / angiogenesis
    "angiogenesis": ["PECAM1", "KDR", "FLT1", "CDH5", "VWF", "ANGPT2"],
    # Inflammatory DAMP / bioreactor stress & apoptosis / ER stress (want DOWN)
    "damp_inflammation": ["IL6", "IL1B", "CXCL8", "CCL2", "TNF", "NFKBIA", "PTGS2"],
    "apoptosis_er_stress": ["CASP3", "BAX", "BBC3", "DDIT3", "ATF4", "HSPA5", "CDKN1A"],
}


def format_drug(name: str, smiles: str, conc_uM: float) -> str:
    return f"Drug name: {name}\nDrug SMILES: {smiles}\nConcentration: {conc_uM:g} uM"


def score_ranked_degs(up: list[str], down: list[str]) -> dict[str, float]:
    """Rank-weighted enrichment score (pure Stage 1 zero-shot, immune to OOD linear scaling).
    Genes ranked earlier get higher weight: w(rank) = 1 / log2(rank + 2).
    """
    gene_score: dict[str, float] = {}
    for r, g in enumerate(up):
        gene_score[g] = gene_score.get(g, 0.0) + 1.0 / math.log2(r + 2.0)
    for r, g in enumerate(down):
        gene_score[g] = gene_score.get(g, 0.0) - 1.0 / math.log2(r + 2.0)

    out = {}
    for sig_name, gset in SIGNATURES.items():
        vals = [gene_score.get(g, 0.0) for g in gset]
        out[sig_name] = round(float(sum(vals) / max(len(gset), 1)), 5)
    return out


def deg_jaccard_and_rank_sim(up_a: list[str], down_a: list[str], up_b: list[str], down_b: list[str]) -> float:
    """Directional rank-weighted cosine similarity between two Stage 1 DEG lists."""
    va, vb = {}, {}
    for r, g in enumerate(up_a):
        va[g] = va.get(g, 0.0) + 1.0 / math.log2(r + 2.0)
    for r, g in enumerate(down_a):
        va[g] = va.get(g, 0.0) - 1.0 / math.log2(r + 2.0)
    for r, g in enumerate(up_b):
        vb[g] = vb.get(g, 0.0) + 1.0 / math.log2(r + 2.0)
    for r, g in enumerate(down_b):
        vb[g] = vb.get(g, 0.0) - 1.0 / math.log2(r + 2.0)

    common = set(va) & set(vb)
    if not common:
        return 0.0
    dot = sum(va[g] * vb[g] for g in common)
    na = math.sqrt(sum(v * v for v in va.values()))
    nb = math.sqrt(sum(v * v for v in vb.values()))
    return round(float(dot / (na * nb)), 5) if na > 0 and nb > 0 else 0.0
