"""Command line: python -m zeoagent run --framework SOD --planner auto"""
import argparse
import os

from .agent import ClaudeAgent, RulePlanner
from .workflow import Workflow


def main():
    p = argparse.ArgumentParser(prog="zeoagent")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="screen Ni sites and prepare DFT")
    r.add_argument("--framework", default="SOD", help="CIF path, IZA code, or SOD")
    r.add_argument("--planner", choices=["auto", "claude", "rule"], default="auto",
                   help="auto = Claude if ANTHROPIC_API_KEY is set, else rule")
    r.add_argument("--run-dir", default="runs/demo")
    r.add_argument("--dft", default="qe,vasp", help="comma list: qe,vasp")
    r.add_argument("--models", default="medium,small", help="MACE-MP committee")
    r.add_argument("--threshold", type=float, default=0.10)
    r.add_argument("--max-per-class", type=int, default=2)
    r.add_argument("--llm", default=None, help="Anthropic model name")
    i = sub.add_parser("import", help="import finished DFT results and re-rank")
    i.add_argument("--run-dir", default="runs/demo")
    i.add_argument("--code", choices=["qe", "vasp"], default="qe")
    a = p.parse_args()

    if a.cmd == "run":
        wf = Workflow(a.run_dir, committee=a.models.split(","), threshold=a.threshold)
        codes = tuple(x for x in a.dft.split(",") if x)
        use_claude = a.planner == "claude" or (
            a.planner == "auto" and os.environ.get("ANTHROPIC_API_KEY"))
        if use_claude:
            print(ClaudeAgent(wf, model=a.llm, dft_codes=codes).run(a.framework))
        else:
            print(RulePlanner(wf, dft_codes=codes).run(a.framework, a.max_per_class))
        print(f"\nReport: {wf.run / 'report.md'}")
    else:
        wf = Workflow.load(a.run_dir)
        for sid, r in wf.results.items():
            if "dft_jobs" in r:
                print(wf.import_dft(sid, a.code))
        wf.write_report("Re-ranked after importing DFT results.")
        print(f"Report: {wf.run / 'report.md'}")


if __name__ == "__main__":
    main()
