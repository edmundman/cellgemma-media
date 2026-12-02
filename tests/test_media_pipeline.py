"""Unit tests for CellGemma-Media scoring, formatting, and Vivarium co-culture engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path("/mnt/samsung/cellgemma-media/src")))

from media_library import deg_jaccard_and_rank_sim, format_drug, score_ranked_degs
from vivarium_coculture import CellPopulationState, CoCultureVivariumEngine, ExtracellularMediaStore


def test_format_drug_exact_spec():
    txt = format_drug("Taurine", "NCCS(=O)(=O)O", 30.0)
    assert "Drug name: Taurine\n" in txt
    assert "Drug SMILES: NCCS(=O)(=O)O\n" in txt
    assert "Concentration: 30 uM" in txt


def test_score_ranked_degs_directionality():
    sigs = score_ranked_degs(up=["FGF2", "IGF1", "CCND1"], down=["CASP3", "BAX"])
    assert sigs["autocrine_paracrine_gf"] > 0
    assert sigs["proliferation_mapk"] > 0
    assert sigs["apoptosis_er_stress"] < 0


def test_deg_rank_similarity_bounds():
    same = deg_jaccard_and_rank_sim(["CCND1", "IGF1"], ["CASP3"], ["CCND1", "IGF1"], ["CASP3"])
    opp = deg_jaccard_and_rank_sim(["CCND1", "IGF1"], ["CASP3"], ["CASP3"], ["CCND1", "IGF1"])
    assert same == pytest.approx(1.0, abs=1e-5)
    assert opp == pytest.approx(-1.0, abs=1e-5)


def test_vivarium_coculture_step_updates_media_and_waste():
    pops = [
        CellPopulationState("Myofiber_Myotube", tissue_fraction=0.6),
        CellPopulationState("Fibroblast_FAP", tissue_fraction=0.4),
    ]
    media = ExtracellularMediaStore()
    eng = CoCultureVivariumEngine(pops, media, dt_hours=12.0)

    def dummy_resp(ct, m):
        return {
            "secretome_flux": {"IGF1": 0.5} if ct == "Fibroblast_FAP" else {},
            "hypertrophy_delta": 0.1,
            "fibrosis_delta": 0.02,
            "viability_delta": -0.01,
        }

    step1 = eng.step(dummy_resp)
    assert step1["media"]["ligands"]["IGF1"] == pytest.approx(0.2, abs=1e-4)
    assert step1["media"]["lactate_mM"] > 0
    assert step1["media"]["ammonium_mM"] > 0
    assert eng.media.time_hours == 12.0
