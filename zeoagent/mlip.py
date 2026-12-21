"""MLIP screening with a committee of MACE foundation models.

The primary model relaxes every structure; the other committee members
evaluate the relaxed geometries. The spread of the predicted adsorption
energies across models is used as the uncertainty estimate: a site whose
models disagree is outside what the foundation models can be trusted for
and is sent to DFT.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE

DEFAULT_COMMITTEE = tuple(os.environ.get("ZEOAGENT_MODELS", "medium,small").split(","))


@lru_cache(maxsize=None)
def get_calc(model: str):
    """MACE-MP foundation model ('small', 'medium', 'large' or a file path)."""
    import warnings
    warnings.filterwarnings("ignore")
    from mace.calculators import mace_mp
    return mace_mp(model=model, default_dtype="float32", device="cpu")


def relax(atoms: Atoms, model: str, fmax: float = 0.05, steps: int = 400,
          cell: bool = False) -> tuple[Atoms, float, int]:
    """Relax positions (and optionally the cell). Returns (atoms, fmax, steps)."""
    a = atoms.copy()
    a.calc = get_calc(model)
    obj = FrechetCellFilter(a) if cell else a
    opt = FIRE(obj, logfile=None)
    opt.run(fmax=fmax, steps=steps)
    f = float(np.linalg.norm(a.get_forces(), axis=1).max())
    a.info.update(atoms.info)
    return a, f, opt.get_number_of_steps()


def energy(atoms: Atoms, model: str) -> float:
    a = atoms.copy()
    a.calc = get_calc(model)
    return float(a.get_potential_energy())


def adsorption_committee(site: Atoms, site_ads: Atoms, gas: Atoms,
                         committee=DEFAULT_COMMITTEE) -> dict:
    """E_ads = E(site+C2H4) - E(site) - E(C2H4) for every committee model."""
    out = {}
    for m in committee:
        g, _, _ = relax(gas, m, fmax=0.02)
        out[m] = energy(site_ads, m) - energy(site, m) - energy(g, m)
    vals = np.array(list(out.values()))
    return {"per_model": {k: round(v, 4) for k, v in out.items()},
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std(ddof=0)), 4),
            "spread": round(float(vals.max() - vals.min()), 4)}
