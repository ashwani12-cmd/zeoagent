"""Write Quantum ESPRESSO and VASP inputs, and read their results back.

Settings default to spin-polarised PBE-D3 for Ni-zeolite adsorption. Every
value can be overridden in ``dft_settings.json`` (see README).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write

QE_PSEUDOS = {  # SSSP-efficiency style file names; edit to match your library
    "Si": "Si.pbe-n-rrkjus_psl.1.0.0.UPF",
    "O": "O.pbe-n-kjpaw_psl.0.1.UPF",
    "Al": "Al.pbe-n-kjpaw_psl.1.0.0.UPF",
    "Ni": "ni_pbe_v1.4.uspp.F.UPF",
    "C": "C.pbe-n-kjpaw_psl.1.0.0.UPF",
    "H": "H.pbe-rrkjus_psl.1.0.0.UPF",
}
MAGMOM = {"Ni": 2.0}  # Ni2+ d8: start high-spin, let SCF decide

DEFAULTS = {
    "qe": {"ecutwfc": 50, "ecutrho": 400, "kspacing": 0.30, "vdw_corr": "dft-d3",
           "pseudo_dir": "./pseudo", "pseudopotentials": QE_PSEUDOS},
    "vasp": {"ENCUT": 520, "kspacing": 0.30, "IVDW": 12, "GGA": "PE",
             "potcar_map": {"Ni": "Ni_pv", "Al": "Al", "Si": "Si", "O": "O",
                            "C": "C", "H": "H"}},
}


def load_settings(path: str | None = None) -> dict:
    s = json.loads(json.dumps(DEFAULTS))
    p = Path(path or "dft_settings.json")
    if p.exists():
        user = json.loads(p.read_text())
        for code in s:
            s[code].update(user.get(code, {}))
    return s


def kgrid(atoms: Atoms, kspacing: float):
    """Monkhorst-Pack grid from a reciprocal-space spacing (2*pi/A units)."""
    if atoms.cell.volume > 2000 and all(atoms.cell.lengths() > 14):  # gas box
        return (1, 1, 1)
    rec = 2 * np.pi * np.linalg.norm(atoms.cell.reciprocal(), axis=1)
    return tuple(int(max(1, np.ceil(r / kspacing))) for r in rec)


def _magmoms(atoms):
    return [MAGMOM.get(s, 0.0) for s in atoms.get_chemical_symbols()]


# ------------------------------------------------------------------- QE
def write_qe(atoms: Atoms, job: Path, settings: dict, relax: bool = True) -> Path:
    job.mkdir(parents=True, exist_ok=True)
    q = settings["qe"]
    a = atoms.copy()
    a.set_initial_magnetic_moments(None)
    input_data = {
        "control": {"calculation": "relax" if relax else "scf", "prefix": job.name,
                    "pseudo_dir": q["pseudo_dir"], "outdir": "./tmp",
                    "tprnfor": True, "forc_conv_thr": 1e-3},
        "system": {"ecutwfc": q["ecutwfc"], "ecutrho": q["ecutrho"],
                   "occupations": "smearing", "smearing": "gaussian",
                   "degauss": 0.01, "nspin": 2, "vdw_corr": q["vdw_corr"]},
        "electrons": {"conv_thr": 1e-7, "mixing_beta": 0.3},
        "ions": {"ion_dynamics": "bfgs"},
    }
    species = sorted(set(a.get_chemical_symbols()))
    pseudos = {s: q["pseudopotentials"][s] for s in species}
    path = job / "pw.in"
    write(path, a, format="espresso-in", input_data=input_data,
          pseudopotentials=pseudos, kpts=kgrid(a, q["kspacing"]))
    _qe_set_magnetization(path, q.get("starting_magnetization", {"Ni": 0.5}))
    return path


def _qe_set_magnetization(path: Path, frac: dict):
    """Insert starting_magnetization(i) (fraction of valence, -1..1) per species.

    Written directly rather than through ASE, whose conversion from magnetic
    moments depends on whether the pseudopotential files are present.
    """
    lines = path.read_text().splitlines()
    lines = [l for l in lines if "starting_magnetization" not in l]
    # drop empty &FCP/&RISM namelists that pw.x < 7.0 rejects
    for nl in ("&FCP", "&RISM"):
        if nl in lines:
            i = lines.index(nl)
            if lines[i + 1].strip() == "/":
                del lines[i:i + 2]
    k = lines.index("ATOMIC_SPECIES")
    order = []
    for l in lines[k + 1:]:
        if not l.strip():
            break
        order.append(l.split()[0])
    new = [f"   starting_magnetization({i + 1}) = {frac[s]}"
           for i, s in enumerate(order) if s in frac]
    j = next(i for i, l in enumerate(lines) if l.strip().startswith("nspin"))
    if not new:  # closed-shell system (e.g. gas C2H4): pw.x needs nspin = 1
        lines[j] = "   nspin            = 1"
    path.write_text("\n".join(lines[:j + 1] + new + lines[j + 1:]) + "\n")


# ----------------------------------------------------------------- VASP
def write_vasp(atoms: Atoms, job: Path, settings: dict, relax: bool = True) -> Path:
    job.mkdir(parents=True, exist_ok=True)
    v = settings["vasp"]
    order = np.argsort(atoms.get_chemical_symbols(), kind="stable")
    a = atoms[order]
    write(job / "POSCAR", a, format="vasp", direct=True, sort=False)
    syms = a.get_chemical_symbols()
    species = list(dict.fromkeys(syms))
    mag = " ".join(f"{syms.count(s)}*{MAGMOM.get(s, 0.0)}" for s in species)
    incar = {
        "SYSTEM": job.name, "PREC": "Accurate", "ENCUT": v["ENCUT"], "GGA": v["GGA"],
        "IVDW": v["IVDW"], "ISPIN": 2 if any(MAGMOM.get(x) for x in species) else 1,
        "MAGMOM": mag, "ISMEAR": 0, "SIGMA": 0.05,
        "EDIFF": 1e-6, "EDIFFG": -0.02, "NELM": 200, "LREAL": "Auto",
        "LWAVE": ".FALSE.", "LCHARG": ".FALSE.",
        "IBRION": 2 if relax else -1, "NSW": 300 if relax else 0, "ISIF": 2,
    }
    (job / "INCAR").write_text("\n".join(f"{k} = {val}" for k, val in incar.items()) + "\n")
    k = kgrid(a, v["kspacing"])
    (job / "KPOINTS").write_text(f"auto\n0\nGamma\n{k[0]} {k[1]} {k[2]}\n0 0 0\n")
    pp_root = os.environ.get("VASP_PP_PATH")
    titles = [v["potcar_map"][s] for s in species]
    if pp_root:
        parts = []
        for t in titles:
            f = Path(pp_root) / "potpaw_PBE" / t / "POTCAR"
            parts.append(f.read_text())
        (job / "POTCAR").write_text("".join(parts))
    else:
        (job / "POTCAR.spec").write_text(
            "Set VASP_PP_PATH and rerun, or concatenate these PBE POTCARs in order:\n"
            + "\n".join(titles) + "\n")
    return job / "INCAR"


# ---------------------------------------------------------------- results
def read_result(job: Path) -> dict:
    """Final energy (eV) and structure from a finished QE or VASP job."""
    job = Path(job)
    if (job / "pw.out").exists():
        traj = read(job / "pw.out", index=":", format="espresso-out")
        code = "qe"
    elif (job / "OUTCAR").exists():
        traj = read(job / "OUTCAR", index=":", format="vasp-out")
        code = "vasp"
    else:
        raise FileNotFoundError(f"no pw.out or OUTCAR in {job}")
    final = traj[-1]
    return {"code": code, "energy": float(final.get_potential_energy()),
            "fmax": float(np.linalg.norm(final.get_forces(), axis=1).max()),
            "n_steps": len(traj), "atoms": final}
