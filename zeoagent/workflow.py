"""Workflow state and the tools the agent can call.

Every tool returns a JSON-serialisable dict and appends a provenance record
(tool, arguments, result summary, model versions, time) to
``<run_dir>/provenance.jsonl``. Structures are written as extended XYZ so
every number in the final report can be traced back to a file.
"""
from __future__ import annotations

import datetime as dt
import json
import platform
from pathlib import Path

from ase import Atoms
from ase.io import write

from . import checks, dft, frameworks, mlip, sites

UNCERTAINTY_THRESHOLD = 0.10  # eV; committee spread above this -> send to DFT
DFT_MLIP_TOLERANCE = 0.10     # eV; DFT vs MLIP error above this -> retrain


class Workflow:
    def __init__(self, run_dir="runs/demo", committee=mlip.DEFAULT_COMMITTEE,
                 threshold=UNCERTAINTY_THRESHOLD, settings_file=None):
        self.run = Path(run_dir)
        (self.run / "structures").mkdir(parents=True, exist_ok=True)
        self.committee = tuple(committee)
        self.threshold = threshold
        self.settings = dft.load_settings(settings_file)
        self.fw: Atoms | None = None
        self.specs: dict[str, sites.SiteSpec] = {}
        self.results: dict[str, dict] = {}
        self._gas = sites.ethylene_gas()

    # -------------------------------------------------------------- utils
    def _log(self, tool, args, result):
        rec = {"time": dt.datetime.now().isoformat(timespec="seconds"),
               "tool": tool, "args": args, "result": result,
               "committee": list(self.committee),
               "env": {"python": platform.python_version()}}
        with open(self.run / "provenance.jsonl", "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        return result

    def save_state(self):
        slim = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                for k, v in self.results.items()}
        (self.run / "state.json").write_text(json.dumps(
            {"committee": self.committee, "threshold": self.threshold,
             "sites": {k: s.to_dict() for k, s in self.specs.items()},
             "results": slim}, indent=1, default=str))

    @classmethod
    def load(cls, run_dir, settings_file=None):
        """Reopen a finished run (e.g. to import DFT results later)."""
        from ase.io import read
        st = json.loads((Path(run_dir) / "state.json").read_text())
        wf = cls(run_dir, committee=st["committee"], threshold=st["threshold"],
                 settings_file=settings_file)
        wf.results = st["results"]
        for sid, r in wf.results.items():
            if "files" in r:
                r["_bare"] = read(r["files"]["bare"])
                r["_ads"] = read(r["files"]["ads"])
        return wf

    def _save(self, atoms, name):
        p = self.run / "structures" / f"{name}.extxyz"
        write(p, atoms.copy())  # copy drops calculator arrays
        return str(p)

    # -------------------------------------------------------------- tools
    def load_framework(self, source: str = "SOD") -> dict:
        fw = frameworks.load_framework(source)
        fw, fmax, steps = mlip.relax(fw, self.committee[0], fmax=0.02, steps=600,
                                     cell=True)
        self.fw = fw
        res = {"source": source, "formula": fw.get_chemical_formula(),
               "n_atoms": len(fw), "cell_lengths": [round(x, 3) for x in fw.cell.lengths()],
               "relax_fmax": round(fmax, 4), "relax_steps": steps,
               "file": self._save(fw, "framework")}
        return self._log("load_framework", {"source": source}, res)

    def enumerate_sites(self, max_per_class: int = 2) -> dict:
        if self.fw is None:
            return {"error": "load_framework first"}
        specs = sites.enumerate_sites(self.fw, max_per_class)
        self.specs = {s.site_id: s for s in specs}
        res = {"n_sites": len(specs),
               "sites": [{"site_id": s.site_id, "kind": s.kind, "label": s.label,
                          "al_indices": s.al} for s in specs]}
        return self._log("enumerate_sites", {"max_per_class": max_per_class}, res)

    def screen_site(self, site_id: str) -> dict:
        """Build the site, add C2H4, relax both with the MLIP, check, score."""
        if site_id not in self.specs:
            return {"error": f"unknown site {site_id}"}
        spec = self.specs[site_id]
        model = self.committee[0]
        bare0 = sites.build_site(self.fw, spec)
        bare, f1, _ = mlip.relax(bare0, model)
        ads0 = sites.add_ethylene(bare)
        ads, f2, _ = mlip.relax(ads0, model)
        c_bare = checks.check_structure(bare, f1)
        c_ads = checks.check_structure(ads, f2)
        e = mlip.adsorption_committee(bare, ads, self._gas, self.committee)
        passed = c_bare["ok"] and c_ads["ok"]
        uncertain = e["spread"] > self.threshold
        decision = ("rebuild_or_drop" if not passed else
                    "send_to_dft" if uncertain else "trust_mlip")
        res = {"site_id": site_id, "kind": spec.kind, "label": spec.label,
               "E_ads_mlip": e, "checks_bare": c_bare, "checks_ads": c_ads,
               "uncertain": uncertain, "decision": decision,
               "files": {"bare": self._save(bare, f"{site_id}_bare"),
                         "ads": self._save(ads, f"{site_id}_C2H4")}}
        self.results[site_id] = {**res, "_bare": bare, "_ads": ads}
        self.save_state()
        return self._log("screen_site", {"site_id": site_id}, res)

    def prepare_dft(self, site_id: str, codes=("qe", "vasp")) -> dict:
        r = self.results.get(site_id)
        if r is None:
            return {"error": "screen_site first"}
        if not (r["checks_bare"]["ok"] and r["checks_ads"]["ok"]):
            return self._log("prepare_dft", {"site_id": site_id},
                             {"refused": True, "reason": "structure failed physics checks",
                              "problems": r["checks_bare"]["problems"] + r["checks_ads"]["problems"]})
        jobs = []
        for code in codes:
            writer = dft.write_qe if code == "qe" else dft.write_vasp
            for tag, atoms in (("bare", r["_bare"]), ("C2H4", r["_ads"])):
                job = self.run / "dft" / code / f"{site_id}_{tag}"
                writer(atoms, job, self.settings)
                jobs.append(str(job))
            gas_job = self.run / "dft" / code / "C2H4_gas"
            if not gas_job.exists():
                writer(self._gas, gas_job, self.settings)
                jobs.append(str(gas_job))
        r["dft_jobs"] = jobs
        self.save_state()
        return self._log("prepare_dft", {"site_id": site_id, "codes": list(codes)},
                         {"site_id": site_id, "jobs": jobs})

    def import_dft(self, site_id: str, code: str = "qe") -> dict:
        """Read finished DFT jobs, compute E_ads, compare with the MLIP."""
        base = self.run / "dft" / code
        try:
            e = {t: dft.read_result(base / f"{site_id}_{t}") for t in ("bare", "C2H4")}
            g = dft.read_result(base / "C2H4_gas")
        except FileNotFoundError as exc:
            return {"site_id": site_id, "status": "pending", "detail": str(exc)}
        e_ads = e["C2H4"]["energy"] - e["bare"]["energy"] - g["energy"]
        mlip_mean = self.results.get(site_id, {}).get("E_ads_mlip", {}).get("mean")
        err = None if mlip_mean is None else round(e_ads - mlip_mean, 4)
        retrain = err is not None and abs(err) > DFT_MLIP_TOLERANCE
        # active-learning hook: DFT frames saved for MLIP fine-tuning
        ts = self.run / "training_set.extxyz"
        for res in (e["bare"], e["C2H4"], g):
            write(ts, res["atoms"], append=True)
        out = {"site_id": site_id, "code": code, "E_ads_dft": round(e_ads, 4),
               "E_ads_mlip_mean": mlip_mean, "error": err,
               "add_to_training_and_refit": retrain, "training_set": str(ts)}
        self.results.setdefault(site_id, {})["dft"] = out
        self.save_state()
        return self._log("import_dft", {"site_id": site_id, "code": code}, out)

    def rank_sites(self) -> dict:
        rows = []
        for sid, r in self.results.items():
            if "E_ads_mlip" not in r:
                continue
            dft_e = r.get("dft", {}).get("E_ads_dft")
            rows.append({"site_id": sid, "label": r["label"],
                         "E_ads_best": dft_e if dft_e is not None else r["E_ads_mlip"]["mean"],
                         "source": "DFT" if dft_e is not None else "MLIP",
                         "spread": r["E_ads_mlip"]["spread"], "decision": r["decision"]})
        rows.sort(key=lambda x: x["E_ads_best"])
        return self._log("rank_sites", {}, {"ranking": rows})

    def write_report(self, notes: str = "") -> dict:
        rank = self.rank_sites()["ranking"]
        lines = ["# Ni-zeolite C2H4 adsorption screening report", "",
                 f"Committee: {', '.join(self.committee)}  |  "
                 f"uncertainty threshold: {self.threshold} eV", "",
                 "| Rank | Site | Class | E_ads (eV) | Source | Committee spread (eV) | Decision |",
                 "|---|---|---|---|---|---|---|"]
        for i, r in enumerate(rank, 1):
            lines.append(f"| {i} | {r['site_id']} | {r['label']} | {r['E_ads_best']:.3f} | "
                         f"{r['source']} | {r['spread']:.3f} | {r['decision']} |")
        if notes:
            lines += ["", "## Agent notes", "", notes]
        lines += ["", "Every step is logged in `provenance.jsonl`; structures are in "
                  "`structures/`, DFT inputs in `dft/`."]
        p = self.run / "report.md"
        p.write_text("\n".join(lines) + "\n")
        self._plot(rank)
        return self._log("write_report", {}, {"report": str(p)})

    def _plot(self, rank):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if not rank:
            return
        fig, ax = plt.subplots(figsize=(6, 0.5 + 0.45 * len(rank)))
        y = range(len(rank))
        spreads = [r["spread"] for r in rank]
        colors = ["#c0392b" if r["decision"] == "send_to_dft" else
                  "#7f8c8d" if r["decision"] == "rebuild_or_drop" else "#2471a3" for r in rank]
        ax.barh(list(y), [r["E_ads_best"] for r in rank], xerr=[x / 2 for x in spreads], color=colors,
                capsize=3)
        ax.set_yticks(list(y), [f"{r['site_id']}\n{r['label']}" for r in rank], fontsize=7)
        ax.invert_yaxis()
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("C$_2$H$_4$ adsorption energy (eV); error bar = committee range")
        ax.set_title("blue: trust MLIP   red: send to DFT   grey: failed checks", fontsize=8)
        fig.tight_layout()
        fig.savefig(self.run / "ranking.png", dpi=150)
        plt.close(fig)

    def state(self) -> dict:
        return {"framework_loaded": self.fw is not None,
                "sites_enumerated": list(self.specs),
                "sites_screened": {k: v.get("decision") for k, v in self.results.items()},
                "dft_prepared": [k for k, v in self.results.items() if "dft_jobs" in v]}
