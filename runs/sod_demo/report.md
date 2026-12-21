# Ni-zeolite C2H4 adsorption screening report

Committee: medium, small  |  uncertainty threshold: 0.1 eV

| Rank | Site | Class | E_ads (eV) | Source | Committee spread (eV) | Decision |
|---|---|---|---|---|---|---|
| 1 | Ni6MR_0_04 | 6MR meta (Al-Si-Al) | -1.014 | MLIP | 0.296 | send_to_dft |
| 2 | Ni6MR_0_02 | 6MR meta (Al-Si-Al) | -0.911 | MLIP | 0.263 | send_to_dft |
| 3 | Ni6MR_0_14 | 6MR para (Al-Si-Si-Al) | -0.743 | MLIP | 0.128 | send_to_dft |
| 4 | Ni6MR_0_03 | 6MR para (Al-Si-Si-Al) | -0.722 | MLIP | 0.121 | send_to_dft |
| 5 | NiOH_T0 | isolated Al | -0.244 | MLIP | 0.074 | trust_mlip |
| 6 | NiOH_T1 | isolated Al | -0.243 | MLIP | 0.130 | send_to_dft |

## Agent notes

Rule-based planner.

- Ni6MR_0_02: DFT (committee disagrees)
- Ni6MR_0_03: DFT (committee disagrees)
- Ni6MR_0_04: DFT (committee disagrees)
- Ni6MR_0_14: DFT (committee disagrees)
- NiOH_T0: MLIP trusted (spread 0.074 eV)
- NiOH_T1: DFT (committee disagrees)

DFT requested for 5 of 6 sites (1 site calculations saved).

Every step is logged in `provenance.jsonl`; structures are in `structures/`, DFT inputs in `dft/`.
