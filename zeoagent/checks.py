"""Physics checks that gate every step of the workflow.

A structure that fails any check is never sent to DFT; the agent is told
why, so it can rebuild the site or drop it.
"""
from __future__ import annotations

import numpy as np
from ase import Atoms

# minimum allowed distances (Angstrom) between element pairs; default 1.2
MIN_DIST = {("H", "H"): 0.7, ("C", "H"): 0.95, ("O", "H"): 0.85,
            ("Ni", "H"): 1.4, ("Ni", "O"): 1.65, ("Ni", "C"): 1.7}


def charge_balance(atoms: Atoms) -> int:
    """Net formal charge: Al3+ in a SiO2 framework is -1; Ni2+ +2, OH- -1."""
    sym = atoms.get_chemical_symbols()
    n_al, n_ni = sym.count("Al"), sym.count("Ni")
    n_h = sym.count("H") - 4 * (sym.count("C") // 2)  # H not in C2H4
    return -n_al + 2 * n_ni - n_h


def check_structure(atoms: Atoms, fmax: float | None = None) -> dict:
    """Return {"ok": bool, "problems": [...], "metrics": {...}}."""
    problems, metrics = [], {}
    sym = atoms.get_chemical_symbols()
    d = atoms.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    worst = (np.inf, None)
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            key = tuple(sorted((sym[i], sym[j])))
            lim = MIN_DIST.get(key, MIN_DIST.get(key[::-1], 1.2))
            if d[i, j] < lim and d[i, j] / lim < worst[0]:
                worst = (d[i, j] / lim, (i, j, sym[i], sym[j], float(d[i, j])))
    if worst[1]:
        i, j, a, b, dist = worst[1]
        problems.append(f"atoms {i}{a}-{j}{b} too close ({dist:.2f} A)")

    q = charge_balance(atoms)
    metrics["net_formal_charge"] = q
    if q != 0:
        problems.append(f"cell not charge neutral (formal charge {q:+d})")

    ni = [k for k, s in enumerate(sym) if s == "Ni"]
    if ni:
        k = ni[0]
        o_cn = int(sum(1 for m, s in enumerate(sym) if s == "O" and d[k, m] < 2.4))
        metrics["Ni_O_coordination"] = o_cn
        if o_cn < 1:
            problems.append("Ni has no O neighbour within 2.4 A (detached)")
        if "C" in sym:
            dc = min(d[k, m] for m, s in enumerate(sym) if s == "C")
            metrics["Ni_C_min"] = round(float(dc), 3)
            if dc > 3.0:
                problems.append(f"C2H4 desorbed from Ni (Ni-C {dc:.2f} A)")
        if "C" in sym:
            cc = [m for m, s in enumerate(sym) if s == "C"]
            dcc = float(d[cc[0], cc[1]])
            metrics["C_C"] = round(dcc, 3)
            if not 1.25 < dcc < 1.60:
                problems.append(f"C-C bond {dcc:.2f} A: ethylene broken/reacted")

    if fmax is not None:
        metrics["fmax"] = round(float(fmax), 4)
        if fmax > 0.10:
            problems.append(f"relaxation not converged (fmax {fmax:.3f} eV/A)")
    return {"ok": not problems, "problems": problems, "metrics": metrics}
