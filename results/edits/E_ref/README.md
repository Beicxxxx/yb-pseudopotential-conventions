# E_ref runs in the edit stage layout

- `s20261106`: the initial-edit run (OVH A10, 2026-11-08). Its relaxations and single points are copies of
  `results/edits_initial/relax/mace_E_ref*` and `results/edits_initial/sp/{E_ref,labels}`; the model file (not in git) is
  `mlcdrive:edits_initial/ovh/edits_initial-ref-ovh-20261108-093443/E_ref/E_ref.model`. With these copies
  `scripts/edits/analyse_variants.py` gives rho 1.0356, rise_test -1264.6, rise_val -379.9 and Yb-free rise
  +41.75 meV/A, the values of `results/edits_initial/analysis.json`.
- `s20261110` to `s20261113`: extra seeds (author, 2026-12-10), Kaggle T4 through the edit stage queue
  (`results/edits/queue/jobs_eref_seeds.json`): the arguments of `scripts/ovh/ovh_task12_ref.sh` with only
  `--seed` and the output folders changed. The replay set `edits_data/edits_initial/replay.extxyz` was rebuilt by step 4 of
  `scripts/edits_initial_prepare.py` (CPU, float64; SHA-256 b9989bf95d62b5af2e29f42ed676517de10a9f6a2ea88c4411be9dbe01467555);
  with seed 20261106 it gives the same 2,316/257 replay split and the same initial errors as the initial-edit run.
