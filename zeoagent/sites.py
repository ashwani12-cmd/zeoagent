"""Enumerate and build Ni active-site models in an all-silica framework.

Two site families, both charge-neutral in a periodic cell:

* ``Ni2+_6MR`` : two Al in one six-membered ring (Lowenstein-allowed, i.e.
  never Al-O-Al), compensated by a bare Ni2+ sitting above the ring.
* ``NiOH+_1Al``: one Al, compensated by a [Ni-OH]+ species bonded to two
  framework O atoms of that AlO4 tetrahedron.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field, asdict

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

T_O_CUT = 2.0  # T-O bond cutoff (Angstrom)


# --------------------------------------------------------------------- graph
def t_graph(fw: Atoms):
    """T-T connectivity through shared O, with periodic image offsets.

    Returns ``t_idx`` (framework indices of T atoms), ``t_neighbors``
    {t: [(t2, shift_vector), ...]} and ``t_oxygens`` {t: [o_idx, ...]}.
    """
    i, j, S = neighbor_list("ijS", fw, T_O_CUT)
    sym = np.array(fw.get_chemical_symbols())
    t_idx = [k for k, s in enumerate(sym) if s in ("Si", "Al")]
    t_oxygens = {t: [] for t in t_idx}
    o_to_t: dict[int, list] = {}
    for a, b, s in zip(i, j, S):
        if sym[a] in ("Si", "Al") and sym[b] == "O":
            t_oxygens[a].append(int(b))
            o_to_t.setdefault(int(b), []).append((int(a), -s))  # shift O->T
    t_neighbors = {t: [] for t in t_idx}
    for o, ts in o_to_t.items():
        for (t1, s1), (t2, s2) in itertools.permutations(ts, 2):
            # vector from t1 image to t2 image through this O
            t_neighbors[t1].append((t2, tuple((s2 - s1).astype(int))))
    return t_idx, t_neighbors, t_oxygens


def find_rings(fw: Atoms, size: int = 6):
    """Chord-free T rings of a given size (periodic graph, zero net shift)."""
    t_idx, nbr, _ = t_graph(fw)
    rings = set()
    for start in t_idx:
        stack = [(start, (0, 0, 0), [(start, (0, 0, 0))])]
        while stack:
            node, shift, path = stack.pop()
            if len(path) > size:
                continue
            for nxt, ds in nbr[node]:
                nshift = tuple(np.add(shift, ds))
                if nxt == start and nshift == (0, 0, 0) and len(path) == size:
                    rings.add(_canon(path))
                    continue
                if (nxt, nshift) in path or len(path) == size:
                    continue
                stack.append((nxt, nshift, path + [(nxt, nshift)]))
    # remove rings that contain a chord (two non-adjacent members bonded)
    good = []
    for ring in rings:
        members = list(ring)
        ok = True
        for a, b in itertools.combinations(range(size), 2):
            if (b - a) % size in (1, size - 1):
                continue
            (ta, sa), (tb, sb) = members[a], members[b]
            if any(n == tb and tuple(np.add(sa, ds)) == sb for n, ds in nbr[ta]):
                ok = False
                break
        if ok:
            good.append(members)
    return good


def _canon(path):
    """Canonical, translation- and rotation-invariant form of a cyclic path."""
    base = np.array(path[0][1])
    p = [(t, tuple(np.subtract(s, base))) for t, s in path]
    variants = []
    n = len(p)
    for seq in (p, p[::-1]):
        for k in range(n):
            rot = seq[k:] + seq[:k]
            b = np.array(rot[0][1])
            variants.append(tuple((t, tuple(np.subtract(s, b))) for t, s in rot))
    return min(variants)


# --------------------------------------------------------------- candidates
@dataclass
class SiteSpec:
    site_id: str
    kind: str                      # "Ni2+_6MR" or "NiOH+_1Al"
    al: list                       # framework indices substituted by Al
    ring: list = field(default_factory=list)  # [(t_idx, shift), ...] for 6MR
    label: str = ""                # human-readable class, e.g. "6MR para"

    def to_dict(self):
        d = asdict(self)
        d["ring"] = [[int(t), list(map(int, s))] for t, s in self.ring]
        return d


def enumerate_sites(fw: Atoms, max_per_class: int = 2):
    """Enumerate Lowenstein-allowed Ni2+ and [NiOH]+ sites.

    Candidates are grouped into classes (site kind and Al-Al separation in
    the ring); at most ``max_per_class`` representatives are kept per class.
    """
    t_idx, nbr, _ = t_graph(fw)
    adj = {t: {n for n, _ in nbr[t]} for t in t_idx}
    specs, counts = [], {}
    for r_i, ring in enumerate(find_rings(fw, 6)):
        n = len(ring)
        for a, b in itertools.combinations(range(n), 2):
            sep = min((b - a) % n, (a - b) % n)
            if sep == 1:
                continue  # Al-O-Al: violates Lowenstein's rule
            ta, tb = ring[a][0], ring[b][0]
            if tb in adj[ta] or ta == tb:
                continue
            label = {2: "6MR meta (Al-Si-Al)", 3: "6MR para (Al-Si-Si-Al)"}[sep]
            if counts.get(label, 0) >= max_per_class:
                continue
            counts[label] = counts.get(label, 0) + 1
            specs.append(SiteSpec(f"Ni6MR_{r_i}_{a}{b}", "Ni2+_6MR",
                                  [int(ta), int(tb)], list(ring), label))
    for t in t_idx:
        label = "isolated Al"
        if counts.get(label, 0) >= max_per_class:
            break
        counts[label] = counts.get(label, 0) + 1
        specs.append(SiteSpec(f"NiOH_T{t}", "NiOH+_1Al", [int(t)], [], label))
    return specs


# ------------------------------------------------------------------ builders
def open_direction(atoms: Atoms, center, r: float, exclude=(), n: int = 400):
    """Unit vector from ``center`` towards the most open space at radius r."""
    rng = np.random.default_rng(1)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    others = [k for k in range(len(atoms)) if k not in exclude]
    best, best_d = v[0], -1.0
    for u in v:
        probe = Atoms("X", positions=[center + r * u], cell=atoms.cell, pbc=True)
        test = atoms[others] + probe
        d = test.get_distances(len(test) - 1, list(range(len(others))), mic=True).min()
        if d > best_d:
            best, best_d = u, d
    return best, best_d


def build_site(fw: Atoms, spec: SiteSpec) -> Atoms:
    """Return framework + Al substitution + Ni species for one site spec."""
    atoms = fw.copy()
    for t in spec.al:
        atoms[t].symbol = "Al"
    _, _, t_ox = t_graph(atoms)
    if spec.kind == "Ni2+_6MR":
        ref = atoms.positions[spec.ring[0][0]]
        pts = []
        for t, _ in spec.ring:
            d = atoms.get_distance(spec.ring[0][0], t, mic=True, vector=True)
            pts.append(ref + d)
        pts = np.array(pts)
        c = pts.mean(axis=0)
        normal = np.linalg.svd(pts - c)[2][-1]
        # put Ni slightly off the ring plane, on the more open side
        side = []
        for sgn in (1, -1):
            p = c + sgn * 0.8 * normal
            probe = atoms + Atoms("X", positions=[p])
            side.append(probe.get_distances(len(probe) - 1, list(range(len(atoms))),
                                            mic=True).min())
        sgn = 1 if side[0] >= side[1] else -1
        atoms += Atoms("Ni", positions=[c + sgn * 0.8 * normal])
    else:  # NiOH+_1Al
        al = spec.al[0]
        o1, o2 = t_ox[al][:2]
        p_al = atoms.positions[al]
        p1 = p_al + atoms.get_distance(al, o1, mic=True, vector=True)
        p2 = p_al + atoms.get_distance(al, o2, mic=True, vector=True)
        m = 0.5 * (p1 + p2)
        u = (m - p_al) / np.linalg.norm(m - p_al)
        half = 0.5 * np.linalg.norm(p1 - p2)
        ni = m + u * np.sqrt(max(2.0 ** 2 - half ** 2, 0.5))
        atoms += Atoms("NiOH", positions=[ni, ni + 1.80 * u, ni + 2.77 * u])
    atoms.wrap()
    atoms.info.update(site_id=spec.site_id, kind=spec.kind, label=spec.label)
    return atoms


def add_ethylene(site: Atoms, ni_dist: float = 2.0) -> Atoms:
    """pi-bond C2H4 to Ni: C=C midpoint at ``ni_dist`` along the open direction."""
    ni = [a.index for a in site if a.symbol == "Ni"][0]
    c0 = site.positions[ni]
    u, _ = open_direction(site, c0, ni_dist + 0.8, exclude=(ni,))
    # C=C axis perpendicular to u
    w = np.cross(u, [0, 0, 1]) if abs(u[2]) < 0.9 else np.cross(u, [1, 0, 0])
    w /= np.linalg.norm(w)
    v = np.cross(u, w)
    mid = c0 + ni_dist * u
    c1, c2 = mid + 0.67 * w, mid - 0.67 * w
    hs = [c + s * 0.93 * w + t * 0.53 * v + 0.2 * u
          for c, s in ((c1, 1), (c2, -1)) for t in (1, -1)]
    out = site + Atoms("C2H4", positions=[c1, c2, *hs])
    out.wrap()
    out.info.update(site.info, adsorbate="C2H4")
    return out


def ethylene_gas(box: float = 15.0) -> Atoms:
    from ase.build import molecule
    m = molecule("C2H4")
    m.cell = [box] * 3
    m.center()
    m.pbc = True
    return m
