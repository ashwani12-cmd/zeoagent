"""Load zeolite frameworks as all-silica periodic cells.

Three sources, tried in order:
1. a local CIF path (e.g. downloaded from the IZA database),
2. a three-letter IZA code, fetched from the IZA-SC website and cached,
3. the built-in sodalite (SOD) generator, which needs no network and is
   used for offline tests.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read
from ase.neighborlist import neighbor_list

IZA_URL = "https://europe.iza-structure.org/IZA-SC/cif/{code}.cif"
CACHE = Path(os.environ.get("ZEOAGENT_CACHE", Path.home() / ".cache" / "zeoagent"))


def build_sod(a: float = 8.965, seed: int = 0) -> Atoms:
    """Idealised all-silica sodalite (Im-3m, 12 T + 24 O per cubic cell).

    T atoms sit on Wyckoff 12d; each O is placed at the midpoint of a T-T
    edge and displaced slightly so that a later relaxation can buckle the
    Si-O-Si angles away from 180 degrees.
    """
    base = [(.25, 0, .5), (.75, 0, .5), (.5, .25, 0),
            (.5, .75, 0), (0, .5, .25), (0, .5, .75)]
    frac = [np.array(p) for p in base] + [(np.array(p) + .5) % 1 for p in base]
    t = Atoms("Si12", scaled_positions=frac, cell=[a] * 3, pbc=True)
    i, j, D = neighbor_list("ijD", t, 3.4)
    rng = np.random.default_rng(seed)
    o_pos = []
    for ii, jj, dvec in zip(i, j, D):
        if ii < jj or (ii == jj):
            continue
        mid = t.positions[ii] + 0.5 * dvec
        o_pos.append(mid + rng.normal(0, 0.15, 3))
    # each edge appears twice (ii<jj and ii>jj); we kept only ii>jj
    framework = t + Atoms(f"O{len(o_pos)}", positions=o_pos)
    framework.wrap()
    assert len(framework) == 36, len(framework)
    return framework


def _silicify(atoms: Atoms) -> Atoms:
    """Map every tetrahedral cation to Si and drop extra-framework species."""
    keep = [a.index for a in atoms if a.symbol in ("Si", "Al", "P", "Ge", "B", "O")]
    atoms = atoms[keep]
    atoms.symbols = ["O" if s == "O" else "Si" for s in atoms.get_chemical_symbols()]
    atoms.pbc = True
    return atoms


def load_framework(source: str = "SOD") -> Atoms:
    """Return an all-silica framework from a CIF path, an IZA code, or SOD."""
    p = Path(source)
    if p.exists():
        return _silicify(read(p))
    code = source.upper()
    if code == "SOD":
        return build_sod()
    CACHE.mkdir(parents=True, exist_ok=True)
    cif = CACHE / f"{code}.cif"
    if not cif.exists():
        try:
            urllib.request.urlretrieve(IZA_URL.format(code=code), cif)
        except Exception as exc:  # network blocked, unknown code, ...
            raise FileNotFoundError(
                f"Could not fetch {code} from IZA ({exc}). Download the CIF from "
                f"https://europe.iza-structure.org/IZA-SC/ and pass its path."
            ) from exc
    return _silicify(read(cif))
