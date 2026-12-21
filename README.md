# zeoagent: agentic MLIP + DFT screening of Ni sites in zeolites

A small, working prototype of an autonomous computational workflow for
Ni-catalysed ethylene oligomerisation. An agent (Claude, through tool
calling) builds Ni active sites in a zeolite, adsorbs ethylene, screens every
site with a committee of MACE foundation models, and uses the committee's
disagreement to decide which sites need DFT. It then writes ready-to-run
Quantum ESPRESSO and VASP inputs. Physics checks gate every step, and every
decision is logged.

```
framework (IZA CIF / code)
   │  load_framework     MACE relax of the all-silica cell
   ▼
enumerate_sites          Lowenstein-allowed Ni2+ (2 Al in a 6-ring) and [NiOH]+ (1 Al)
   │
screen_site  ──────────► build site → add C2H4 → MACE relax → physics checks
   │                     E_ads from each committee model → spread = uncertainty
   ▼
decision                 trust MLIP │ send to DFT │ rebuild/drop (failed checks)
   │
prepare_dft              QE pw.in + VASP POSCAR/INCAR/KPOINTS/POTCAR
   │   (you run DFT on your cluster)
import_dft               DFT E_ads, MLIP error, frames appended to training_set.extxyz
   ▼
rank_sites / write_report   report.md, ranking.png, provenance.jsonl
```

## What each part does

| Module | Role |
|---|---|
| `frameworks.py` | Loads a framework from a CIF path or an IZA code (cached), or builds sodalite offline |
| `sites.py` | T–T graph with periodic images, chord-free ring search, Lowenstein-allowed Al placement, Ni2+ and [NiOH]+ placement, π-bonded C2H4 |
| `checks.py` | Interatomic distances, charge neutrality, Ni–O coordination, C2H4 still bound and intact, force convergence |
| `mlip.py` | MACE-MP committee: relax with the primary model, score with every model, report spread |
| `dft.py` | Spin-polarised PBE-D3 inputs for QE and VASP; reads `pw.out` / `OUTCAR` back |
| `workflow.py` | The tools; state, provenance log, report, plot |
| `agent.py` | `ClaudeAgent` (LLM tool calling) and `RulePlanner` (deterministic baseline, no key needed) |

The agent can act only through the tools, and the tools enforce the checks.
For example, `prepare_dft` refuses a structure that failed them, so a bad
plan cannot produce a bad DFT job.

## Install

```bash
pip install -e .            # ase, mace-torch, torch<2.7, anthropic, matplotlib
```

MACE-MP weights download on first use (from GitHub).

## Run

```bash
# offline test on sodalite, deterministic planner (~6 min on 2 CPU cores)
python -m zeoagent run --framework SOD --planner rule --run-dir runs/sod_demo

# the LLM agent drives the same tools
export ANTHROPIC_API_KEY=...
python -m zeoagent run --framework CHA --planner claude --run-dir runs/cha

# a framework CIF you downloaded from https://europe.iza-structure.org/IZA-SC/
python -m zeoagent run --framework path/to/MFI.cif --run-dir runs/mfi
```

Useful options: `--models medium,small` (committee), `--threshold 0.10` (eV),
`--dft qe,vasp`, `--max-per-class 2`, `--llm <model name>`.

### DFT

Copy `dft_settings.example.json` to `dft_settings.json` and set the
pseudopotential directory (QE). For VASP, set `VASP_PP_PATH` so `POTCAR` is
assembled automatically; otherwise `POTCAR.spec` lists the files. Jobs are in
`runs/<name>/dft/{qe,vasp}/<site>_{bare,C2H4}` plus one `C2H4_gas` job.
When they finish:

```bash
python -m zeoagent import --run-dir runs/cha --code qe
```

This computes DFT adsorption energies, compares them with the MLIP, marks
sites where the error exceeds 0.1 eV, and appends every DFT frame to
`training_set.extxyz` for fine-tuning MACE. This is the active-learning hook.

## Example output (sodalite test run)

`runs/sod_demo/` holds a complete run: report, plot, relaxed structures,
provenance log, and QE + VASP inputs for the five sites selected for DFT.

## Limitations (read before using for science)

- **Sodalite is a test case.** Its cage is small for C2H4. Real runs should
  use CHA, FAU, MFI or the frameworks of interest.
- **The committee is weak.** MACE-MP small and medium share training data, so
  their agreement is not a calibrated error bar. Replace them with a committee
  fine-tuned on your own DFT data (`training_set.extxyz`) once you have it.
- **Site enumeration is heuristic.** Sites are grouped by class (Al–Al
  separation in the ring) without full symmetry reduction, and only
  six-membered rings and bidentate [NiOH]+ are built. Ni2+ spin state is
  only a starting guess (high-spin) for DFT.
- **DFT settings are starting points** (PBE-D3, 50/400 Ry, 520 eV, k-spacing
  0.30 Å⁻¹). Converge them for your system.
- **No real API calls were tested.** The Claude agent loop is unit-tested
  with a mocked API. Run it once with your key before relying on it.

## Tests

```bash
pytest -q tests     # no MLIP, network or API key needed
```
