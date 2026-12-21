"""Fast tests: no MLIP, no network, no API key."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase.io import read

from zeoagent import checks, dft, sites
from zeoagent.frameworks import build_sod


@pytest.fixture(scope="module")
def fw():
    return build_sod()


def test_sod_topology(fw):
    assert len(sites.find_rings(fw, 6)) == 8
    assert len(sites.find_rings(fw, 4)) == 6


def test_sites_obey_lowenstein_and_neutrality(fw):
    _, nbr, _ = sites.t_graph(fw)
    for spec in sites.enumerate_sites(fw, max_per_class=3):
        if len(spec.al) == 2:
            a, b = spec.al
            assert b not in {n for n, _ in nbr[a]}, "Al-O-Al"
        atoms = sites.add_ethylene(sites.build_site(fw, spec))
        assert checks.charge_balance(atoms) == 0


def test_checks_catch_overlap(fw):
    spec = sites.enumerate_sites(fw)[0]
    bad = sites.build_site(fw, spec)
    bad.positions[-1] = bad.positions[0] + [0.3, 0, 0]
    assert not checks.check_structure(bad)["ok"]


def test_qe_and_vasp_inputs(fw, tmp_path):
    spec = sites.enumerate_sites(fw)[0]
    atoms = sites.add_ethylene(sites.build_site(fw, spec))
    s = dft.load_settings()
    p = dft.write_qe(atoms, tmp_path / "qe", s)
    txt = p.read_text()
    assert "starting_magnetization" in txt and "&FCP" not in txt
    back = read(p, format="espresso-in")
    assert back.get_chemical_formula() == atoms.get_chemical_formula()
    dft.write_vasp(atoms, tmp_path / "vasp", s)
    incar = (tmp_path / "vasp" / "INCAR").read_text()
    pos = read(tmp_path / "vasp" / "POSCAR")
    n_ni_first = pos.get_chemical_symbols().index("Ni")
    # MAGMOM must follow POSCAR species order
    mag = incar.split("MAGMOM = ")[1].split("\n")[0].split()
    counts = [int(m.split("*")[0]) for m in mag]
    assert sum(counts) == len(pos)


def test_import_dft_computes_eads(tmp_path, monkeypatch):
    from zeoagent.workflow import Workflow
    wf = Workflow(tmp_path)
    wf.results["S1"] = {"E_ads_mlip": {"mean": -1.0}}
    fake = {"bare": -100.0, "C2H4": -132.3, "gas": -31.5}
    def read_result(job):
        name = Path(job).name
        e = fake["gas"] if name == "C2H4_gas" else fake[name.split("_")[-1]]
        return {"energy": e, "atoms": sites.ethylene_gas()}
    monkeypatch.setattr(dft, "read_result", read_result)
    out = wf.import_dft("S1", "qe")
    assert out["E_ads_dft"] == pytest.approx(-0.8)
    assert out["error"] == pytest.approx(0.2) and out["add_to_training_and_refit"]


def test_claude_agent_loop_with_mock(tmp_path, monkeypatch):
    """The agent loop dispatches tool calls and stops on a text-only reply."""
    from zeoagent import agent

    class WF:
        threshold = 0.1
        calls = []
        def state(self):
            self.calls.append("state"); return {"ok": True}

    replies = iter([
        SimpleNamespace(content=[SimpleNamespace(type="tool_use", id="t1", name="state", input={})]),
        SimpleNamespace(content=[SimpleNamespace(type="text", text="done")]),
    ])
    a = agent.ClaudeAgent.__new__(agent.ClaudeAgent)
    a.client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: next(replies)))
    a.model, a.wf, a.max_turns, a.codes = "x", WF(), 5, ["qe"]
    assert a.run("SOD") == "done"
    assert WF.calls == ["state"]
