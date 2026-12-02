"""Vivarium-Inspired Discrete-Time Multi-Cell-Type Co-Culture Tissue Simulator (Prototype).

Answers PB's Note 3:
  "Could this be combined with mechanistic understanding in discrete time steps to alter
   the sum surroundings of each cell type for the next step? similar to how vivarium works
   for vEcoli by Covert lab?"

Architecture:
  - Shared ExtracellularMediaStore: tracks concentrations of paracrine ligands
    (FGF2, IGF1, HGF, VEGFA, TGFB1, IL6, TNF) + bioreactor metabolites (L-lactate, NH4+).
  - CellPopulationProcess (one per cell type: MuSC_Myoblast, Myofiber_Myotube,
    Fibroblast_FAP, Endothelial, Adipocyte):
      1. Reads dominant extracellular signals from ExtracellularMediaStore(t).
      2. Queries CellGemma-E4B (or cached/calibrated response table) for transcriptional shift.
      3. Computes bounded, damped secretome flux -> updates ExtracellularMediaStore(t + dt)
         weighted by each cell population's tissue fraction.
  - Guardrail: Damped relaxation toward baseline prevents autoregressive hallucination drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field


PARACRINE_LIGANDS = ["FGF2", "IGF1", "HGF", "VEGFA", "TGFB1", "IL6", "TNF"]


@dataclass
class ExtracellularMediaStore:
    """Shared bioreactor / tissue-microenvironment state at discrete timestep t."""
    time_hours: float = 0.0
    ligands: dict[str, float] = field(default_factory=lambda: {k: 0.0 for k in PARACRINE_LIGANDS})
    lactate_mM: float = 0.0
    ammonium_mM: float = 0.0
    added_small_molecules: dict[str, float] = field(default_factory=dict)

    def dominant_paracrine_signals(self, top_k: int = 2, threshold: float = 0.05) -> list[tuple[str, float]]:
        active = [(k, v) for k, v in self.ligands.items() if v >= threshold]
        active.sort(key=lambda kv: kv[1], reverse=True)
        return active[:top_k]


@dataclass
class CellPopulationState:
    cell_type: str
    tissue_fraction: float  # e.g., 0.55 Myofiber, 0.15 MuSC, 0.15 Fibroblast, 0.10 Endothelial, 0.05 Adipocyte
    viability: float = 1.0
    hypertrophy_index: float = 0.0
    fibrosis_index: float = 0.0


class CoCultureVivariumEngine:
    """Modular discrete-time tissue simulator coupling CellGemma responses with mechanistic media updates."""

    def __init__(
        self,
        populations: list[CellPopulationState],
        media: ExtracellularMediaStore,
        dt_hours: float = 12.0,
        ligand_decay_rate: float = 0.25,
        lactate_prod_mM_per_step: float = 3.5,
        ammonium_prod_mM_per_step: float = 0.5,
    ):
        self.populations = populations
        self.media = media
        self.dt_hours = dt_hours
        self.ligand_decay_rate = ligand_decay_rate
        self.lactate_prod = lactate_prod_mM_per_step
        self.ammonium_prod = ammonium_prod_mM_per_step
        self.history: list[dict] = []

    def step(self, cell_response_fn) -> dict:
        """Advance co-culture by dt_hours.

        Args:
            cell_response_fn: callable(cell_type, media_store) -> dict with:
                - 'secretome_flux': dict[ligand -> delta_secretion]
                - 'hypertrophy_delta': float
                - 'fibrosis_delta': float
                - 'viability_delta': float
        """
        new_ligand_flux = {k: 0.0 for k in PARACRINE_LIGANDS}
        step_log = {"time_hours": self.media.time_hours, "populations": {}}

        for pop in self.populations:
            resp = cell_response_fn(pop.cell_type, self.media)
            for lig, flux in resp.get("secretome_flux", {}).items():
                if lig in new_ligand_flux:
                    new_ligand_flux[lig] += pop.tissue_fraction * pop.viability * float(flux)
            pop.hypertrophy_index += float(resp.get("hypertrophy_delta", 0.0))
            pop.fibrosis_index += float(resp.get("fibrosis_delta", 0.0))
            pop.viability = max(0.0, min(1.0, pop.viability + float(resp.get("viability_delta", 0.0))))
            step_log["populations"][pop.cell_type] = {
                "viability": round(pop.viability, 4),
                "hypertrophy_index": round(pop.hypertrophy_index, 4),
                "fibrosis_index": round(pop.fibrosis_index, 4),
            }

        # Mechanistic compartment update: decay + cell-secreted paracrine flux + metabolic waste accumulation
        for lig in PARACRINE_LIGANDS:
            decayed = self.media.ligands[lig] * (1.0 - self.ligand_decay_rate)
            self.media.ligands[lig] = max(0.0, min(2.0, decayed + new_ligand_flux[lig]))

        total_live = sum(p.tissue_fraction * p.viability for p in self.populations)
        self.media.lactate_mM += self.lactate_prod * total_live
        self.media.ammonium_mM += self.ammonium_prod * total_live
        self.media.time_hours += self.dt_hours

        step_log["media"] = {
            "ligands": {k: round(v, 4) for k, v in self.media.ligands.items()},
            "lactate_mM": round(self.media.lactate_mM, 2),
            "ammonium_mM": round(self.media.ammonium_mM, 2),
        }
        self.history.append(step_log)
        return step_log
