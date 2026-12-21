"""Two planners for the same tools.

* ``ClaudeAgent``: an LLM agent (Anthropic API, tool calling) that decides
  which sites to screen, reads the physics checks and committee spread, and
  chooses what goes to DFT. It can only act through the tools, and the tools
  enforce the physics checks, so a bad plan cannot produce a bad DFT job.
* ``RulePlanner``: a fixed, deterministic plan. It needs no API key and is
  the baseline the agent is compared against.
"""
from __future__ import annotations

import json
import os

from .workflow import Workflow

TOOLS = [
    {"name": "load_framework",
     "description": "Load and MLIP-relax an all-silica zeolite framework. "
                    "`source` is a CIF path, an IZA code (e.g. CHA, MFI) or SOD.",
     "input_schema": {"type": "object", "properties": {"source": {"type": "string"}},
                      "required": ["source"]}},
    {"name": "enumerate_sites",
     "description": "List Lowenstein-allowed Ni2+ (two Al in a 6-ring) and [NiOH]+ "
                    "(one Al) site candidates, grouped by class.",
     "input_schema": {"type": "object", "properties": {
         "max_per_class": {"type": "integer", "minimum": 1, "maximum": 10}}}},
    {"name": "screen_site",
     "description": "Build one site, adsorb C2H4, relax with the primary MLIP, run "
                    "physics checks and score E_ads with the MLIP committee. Returns "
                    "the committee spread and a suggested decision.",
     "input_schema": {"type": "object", "properties": {"site_id": {"type": "string"}},
                      "required": ["site_id"]}},
    {"name": "prepare_dft",
     "description": "Write QE and/or VASP inputs (site, site+C2H4, gas C2H4). "
                    "Refuses structures that failed the physics checks.",
     "input_schema": {"type": "object", "properties": {
         "site_id": {"type": "string"},
         "codes": {"type": "array", "items": {"enum": ["qe", "vasp"]}}},
         "required": ["site_id"]}},
    {"name": "import_dft",
     "description": "Read finished DFT jobs for a site, compute E_ads and compare "
                    "with the MLIP; flags sites whose data should retrain the MLIP.",
     "input_schema": {"type": "object", "properties": {
         "site_id": {"type": "string"}, "code": {"enum": ["qe", "vasp"]}},
         "required": ["site_id"]}},
    {"name": "rank_sites", "description": "Rank screened sites by E_ads.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "write_report",
     "description": "Write report.md and ranking.png. Put your reasoning in `notes`.",
     "input_schema": {"type": "object", "properties": {"notes": {"type": "string"}}}},
    {"name": "state", "description": "Current workflow state.",
     "input_schema": {"type": "object", "properties": {}}},
]

SYSTEM = """You run a computational screening workflow for Ni-exchanged zeolites \
for ethylene oligomerisation. Goal: find the Ni sites that bind C2H4 most \
strongly, using as few DFT calculations as possible.

Rules:
- Use only the tools. Never invent numbers; quote tool outputs.
- Screen every enumerated site class at least once.
- A site whose committee spread exceeds the threshold, or whose E_ads is \
within 0.1 eV of the best site, should go to DFT. Sites that the MLIP \
models agree on and that rank far from the top should not.
- If a structure fails physics checks, say why and do not send it to DFT.
- Finish with write_report, with notes that explain each DFT decision in one \
line and how many DFT jobs you saved compared with computing every site."""


def _dispatch(wf: Workflow, name: str, args: dict):
    fn = getattr(wf, name)
    if name == "prepare_dft" and "codes" in args:
        args = {**args, "codes": tuple(args["codes"])}
    return fn(**args)


class ClaudeAgent:
    def __init__(self, wf: Workflow, model: str | None = None, max_turns: int = 40,
                 dft_codes=("qe", "vasp")):
        import anthropic
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model or os.environ.get("ZEOAGENT_LLM", "claude-sonnet-5-5")
        self.wf, self.max_turns, self.codes = wf, max_turns, list(dft_codes)

    def run(self, framework: str = "SOD") -> str:
        msgs = [{"role": "user", "content":
                 f"Framework: {framework}. Uncertainty threshold: {self.wf.threshold} eV. "
                 f"DFT codes to prepare: {self.codes}. Start."}]
        for _ in range(self.max_turns):
            resp = self.client.messages.create(model=self.model, max_tokens=4000,
                                               system=SYSTEM, tools=TOOLS, messages=msgs)
            msgs.append({"role": "assistant", "content": resp.content})
            calls = [b for b in resp.content if b.type == "tool_use"]
            for b in resp.content:
                if b.type == "text" and b.text.strip():
                    print(f"[agent] {b.text.strip()}\n")
            if not calls:
                return "".join(b.text for b in resp.content if b.type == "text")
            results = []
            for c in calls:
                print(f"[tool] {c.name}({json.dumps(c.input)})")
                try:
                    out = _dispatch(self.wf, c.name, dict(c.input))
                except Exception as exc:  # report tool errors back to the agent
                    out = {"error": f"{type(exc).__name__}: {exc}"}
                results.append({"type": "tool_result", "tool_use_id": c.id,
                                "content": json.dumps(out, default=str)[:20000]})
            msgs.append({"role": "user", "content": results})
        return "stopped: max_turns reached"


class RulePlanner:
    """Deterministic baseline: screen all, DFT for uncertain or near-best sites."""

    def __init__(self, wf: Workflow, dft_codes=("qe", "vasp"), margin: float = 0.10):
        self.wf, self.codes, self.margin = wf, tuple(dft_codes), margin

    def run(self, framework: str = "SOD", max_per_class: int = 2) -> str:
        wf = self.wf
        print("[plan] load_framework", wf.load_framework(framework)["formula"])
        sites = wf.enumerate_sites(max_per_class)["sites"]
        print(f"[plan] {len(sites)} candidate sites")
        for s in sites:
            r = wf.screen_site(s["site_id"])
            print(f"[plan] {s['site_id']:<14} {s['label']:<24} "
                  f"E_ads={r['E_ads_mlip']['mean']:+.3f} eV  "
                  f"spread={r['E_ads_mlip']['spread']:.3f}  -> {r['decision']}")
        ok = [r for r in wf.results.values() if r["decision"] != "rebuild_or_drop"]
        best = min((r["E_ads_mlip"]["mean"] for r in ok), default=0.0)
        chosen, notes = [], []
        for sid, r in wf.results.items():
            if r["decision"] == "rebuild_or_drop":
                notes.append(f"- {sid}: failed checks ({'; '.join(r['checks_ads']['problems'])})")
                continue
            near_best = r["E_ads_mlip"]["mean"] - best < self.margin
            if r["uncertain"] or near_best:
                wf.prepare_dft(sid, self.codes)
                chosen.append(sid)
                why = "committee disagrees" if r["uncertain"] else "within 0.1 eV of best"
                notes.append(f"- {sid}: DFT ({why})")
            else:
                notes.append(f"- {sid}: MLIP trusted (spread {r['E_ads_mlip']['spread']:.3f} eV)")
        n_all = len(wf.results)
        notes.append(f"\nDFT requested for {len(chosen)} of {n_all} sites "
                     f"({n_all - len(chosen)} site calculations saved).")
        wf.write_report("Rule-based planner.\n\n" + "\n".join(notes))
        return "\n".join(notes)
