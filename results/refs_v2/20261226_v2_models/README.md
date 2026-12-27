# Relaxations of the other models on the replacement reference structures (2026-12-26)

Rule: Supplementary Information, "Replaced experimental structures". The three published MACE models are in `../20261226_v1/`.

| File | Content |
|---|---|
| `models.json` | 114 models with path, SHA-256, scope and the folders of the first version. No model file was missing. |
| `relax/<tag>.jsonl`, `relax/<tag>/<key>.extxyz` | relaxations (`scripts/refs_v2/relax_models.py`); `d` is the mean first-shell distance, `d_exp` the experimental one |
| `compare.json` | `control`: first-version entries run again; `rows`: old and new distances and errors per model and structure |
| `env_mace.txt` | packages of the MACE environment (it has no pip, so `env.txt` of its run records is empty) |
| `eos/`, `fc/`, `eos_control/`, `fc_control/`, `compare_props.json` | equations of state and force constants of the three published MACE models on the 12 vanadates, and the four first-version entries run again |
| `compare_control.json` | the control part alone (the check made before the new structures were relaxed) |

- Protocol: `fingerprint_relax.relax`, unchanged. The MACE models ran on the CPU in float64 (as `relax_mace.py`), the
  others on the laptop GPU (RTX 4060) in float32. Every record names its device.
- Scope (rule, section 6): published models and models that change shared weights relax all 13 new structures; an edit
  that changes only the Yb entries relaxes the two with Yb (`ctrl_Tm_emb`: TmVO4).
- Control: tolerance 0.002 A and the same convergence flag. The mixed-convention models, `E_emb_F`, `E_ref`,
  `E_emb_mpa_ext` and the transplants have no first-version relaxation of COD 1525187.
- `GdVO4_mullica1996` is a sensitivity check only.
- Run records: `logs/runs/2026-12-26/*_refs_v2_control_*` and `*_refs_v2_new_*`. Records with a non-zero exit code are
  runs that were stopped by hand: `032134Z` (eqV2 stalled because the GPU memory was full) and `0405*Z_refs_v2_new_mace`
  (they held the GPU of another job). Their finished structures were kept; the later runs did the rest. Two earlier GPU
  runs of the MACE controls were stopped after 15 relaxations; these were deleted with their records and run again.
- Result: 912 relaxations of 114 models, all converged. `E_ref`: run `044855Z` ended with exit code 1 because the model
  file holds parts that were saved on a GPU; `relax_models.py` now maps them to the CPU and a later run did the other 11
  structures. With that change its five controls gave the same distances as before (largest difference 2e-14 A).
- `eqv2_oms` depends on the start structure: CeVO4 +0.029 A and YbVO4 -0.024 A against the first version. The other
  models change by at most 0.004 A, so their errors change because the experimental distances changed.
- Equations of state and force constants: the four controls gave the first-version values. On the replaced structures V0
  changes by at most 0.0007 A^3/atom, B0 by at most 0.07 GPa and k_on by at most 0.055 eV/A^2. The number of imaginary
  modes does not change; the one imaginary mode of CeVO4 with `mace_mpa` moves from 160i to 128i cm-1.
