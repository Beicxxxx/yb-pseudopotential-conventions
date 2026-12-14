# Ytterbium-specific edits largely remove the Yb(III) bond-length excess that foundation potentials inherit from pseudopotential conventions

Code, data and results of the paper by Beichen Li (Faculty of Information Technology, Monash University).

The DFT databases behind foundation machine-learned interatomic potentials treat ytterbium differently: MPtrj
uses the divalent `Yb_2` pseudopotential and OMat24 the trivalent `Yb_3`. In five model pairs, `Yb_2`-trained
models make Yb(III) bonds about 0.08 Å too long in 11 lanthanide series, whereas `Yb_3`-trained models make most
Yb(II) bonds too short; Quantum ESPRESSO relaxations with divalent and trivalent Yb cores reproduce this difference
in six of seven compounds. Training only ytterbium-specific weights on `Yb_3` labels largely removes the Yb(III)
excess in three models and leaves Yb-free predictions unchanged; fine-tuning fits Yb forces better but alters
those predictions. This repository holds the structure selections, the scripts, the result files with their
SHA-256 sums, the generated tables and figures, and the LaTeX sources of the paper and its Supplementary
Information.

## Folder map

| Folder | Content |
|---|---|
| `data/raw/` | Unmodified downloads: COD CIFs and query responses (`cod/`), the Alexandria POTCAR list; provenance and licences in `data/raw/PROVENANCE.md` |
| `data/processed/` | Structure selections (`selections/`), DFT anchor structures (`anchors/`), the cleaned framework structures (`mof/`), the evaluation sets of the edits (`edits/`); change logs and `SHA256SUMS` |
| `results/fingerprint/` | Published-model read-outs: relaxations of the selected structures with MACE, eqV2, Nequix and SevenNet models, inputs and first-shell pair lists, DFT anchors, the analysis (`analysis.json`) |
| `results/explore/` | Further published models (exploratory pairs) |
| `results/edits_initial/` | First edit runs: alignment, the four edits of MACE-MP-0, their relaxations and single points, the seed replicates (`seeds/`) |
| `results/edits/` | Edits, controls, fine-tuning baselines and their read-outs (one folder per variant, `s<seed>/` per run), the evaluation on the non-oxide series (`eval/`), the same-structure DFT test (`qe_core/`) |
| `results/si/` | Post hoc read-outs of the Supplementary Information and `EDITED_WEIGHTS.sha256` |
| `scripts/` | Selection builders, relaxation and analysis scripts (`fingerprint_*`, `edits_initial_*`), the edit stage (`scripts/edits/`, see `scripts/edits/TRAINING.md`), table generators (`si_gen/`, `si_tables.py`) and figure scripts |
| `envs/` | Locked package lists (`requirements.lock.txt`) and the SHA-256 of the model weights (`WEIGHTS.sha256`) of the four environments |
| `paper/` | `main.tex`, `sections/`, `si/` (SI source and generated tables), `figures/`, `refs.bib`, the built `main.pdf` and `si.pdf`; `FIGURE_SOURCES.md` lists the result keys of every figure |

## Reproduction

Run every command from the repository root. The scripts were run with Python 3.12.9 on Windows 11 and Linux.

### Environments

Four environments, one per model family. Create each with its lock file, for example

```
python -m venv envs/mace/.venv
envs/mace/.venv/Scripts/python -m pip install -r envs/mace/requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

and the same for `envs/fairchem` (PyTorch 2.4.1 with CUDA 12.4: `.../whl/cu124`), `envs/nequix` and `envs/sevennet`.
On Linux the interpreter is `envs/<name>/.venv/bin/python`. The MACE environment runs the selection builders,
the MACE relaxations, the edits and all read-outs, tables and figures. The eqV2 models ran in
`envs/fairchem` (fairchem-core 1.10.0), the Nequix models in `envs/nequix` and the SevenNet models in
`envs/sevennet`.

### Model weights

Weights are not in the repository. `scripts/download_weights.py` downloads the MACE checkpoints (MACE-OMAT-0 only
with `--accept-asl`, since it is under the Academic Software License); `scripts/download_fairchem_weights.py`
downloads the eqV2 checkpoints after the OMat24 License has been accepted on Hugging Face. The Nequix
checkpoints come from the GitHub repository `atomicarchitects/nequix`, and the SevenNet checkpoints are
downloaded by `sevenn` into its environment. Every expected SHA-256 is in `envs/*/WEIGHTS.sha256`.

### Large external data

The OMat24 Yb frames and MPtrj are not in the repository. The scripts read them from `external_data/` in the
repository root (or from the folder named by the environment variables `EDITS_INITIAL_DATA` and `EDITS_DATA`):
`scripts/omat24_extract_yb.py` writes the OMat24 Yb subsets, and MPtrj 2022.9 comes from figshare (article
23713842; source and SHA-256 in `data/raw/PROVENANCE.md`). The SHA-256 of every derived large file is in
`data/processed/omat24_SHA256SUMS`, `data/processed/CHANGELOG.md` and `results/edits/prep/*/SHA256SUMS`.

### Order of the scripts

1. Selections (MACE environment): `cod_feasibility.py`, `build_cod_sets.py`, `fetch_cod_cifs.py`,
   `clean_mof.py`, `mp_yb_check.py` and `mp_yb_pairs.py` (Materials Project API key needed),
   `omat24_extract_yb.py`, `build_anchor_set.py`, `build_probe_set.py`, `build_edit_sets.py`. Outputs and
   implementation choices: `data/processed/CHANGELOG.md`.
2. Published models: `fingerprint_inputs.py`, then `fingerprint_relax.py --model <model>` in the environment of
   each model, `fingerprint_sensitivity.py` and `fingerprint_calib_compare.py`, then `fingerprint_analyse.py`,
   `fingerprint_h2_residual.py` and `fingerprint_anchor_excess.py`. The exploratory pairs: `explore_analyse.py`.
3. First edit runs: `edits_initial_prepare.py`, `edits_initial_train_masked.py` (driver
   `edits_initial_local_train.sh`), `edits_initial_relax.py` and `edits_initial_forces.py` (driver
   `edits_initial_local_eval.sh`), `edits_initial_assemble.py`, then `edits_initial_analyse.py`,
   `edits_initial_audit.py` and `edits_initial_collateral_detail.py`; seed replicates: `edits_initial_seeds.sh`
   and `edits_initial_seeds_summary.py`. Unit test: `test_edits_initial_masks.py`.
4. Edits, controls and baselines: the commands are in `scripts/edits/TRAINING.md` (alignment, reverse set,
   training of every variant, dose path, Nequix edit, transplants, relaxations and single points); the exact
   command line of every run is recorded in its summary file below `results/edits/`. Read-outs:
   `analyse_variants.py`, `convergence_audit.py`, `compound_readout.py`, `confirm_readout.py`,
   `transplant_readout.py`, `sval_parent_disjoint.py`.
5. Evaluation on the non-oxide series (`scripts/edits/eval_*.py`): `eval_cod_survey.py`,
   `eval_cod_families.py`, `eval_build_sets.py`, `eval_inputs.py`, then `eval_calib.py`, `eval_relax.py`,
   `eval_eos.py`, `eval_fc.py`, `eval_energy.py` and `eval_coord_continue.py` per model, then `eval_readout.py`,
   `coord_readout.py` and `divalent_ln_readout.py`; Materials Project r2SCAN pairs: `mp_yb_r2scan_pairs.py`.
6. Same-structure DFT test: the Quantum ESPRESSO inputs, outputs and generated potentials are in
   `results/edits/qe_core/`; `scripts/edits/qe_core_readout.py` and `qe_checks_readout.py` read them out.
7. Supplementary read-outs, tables and figures: `si_extra_readouts.py`, then `si_stat_readouts.py` (it also
   rewrites `results/si/SHA256SUMS`), `si_tables.py`, `si_gen/gen_all.py`, `make_figures.py`,
   `make_figures_edits.py`; the schematic of Figure 1 (no data): `make_fig_overview.py`. Python packages for
   the figures and tables: `requirements-paper.txt`.
8. Paper: in `paper/`, `latexmk -pdf si/si.tex` and `latexmk -pdf main.tex`, twice in this order (the two
   documents cross-reference each other).

The relaxations and trainings need the model weights and, for the edits, the external data. The read-outs of
steps 4 to 7 run from the files of this repository alone and reproduce the shipped result files byte for byte,
with three remarks. For the edited models, `eval_readout.py` takes `--parent`, the parent model whose
relaxations stand for the Yb-free structures of a masked edit (for example `--a mace_mp --b mace_omat --edits
E_emb,E_elem,FT_naive --parent mace_mp`). `convergence_audit.py` now also lists the three `nequix_split` runs,
which are not trainings; the shipped file was written before they existed and holds the 81 training runs.
`si_stat_readouts.py` rewrites `results/si/SHA256SUMS` with its own two files only. `edits_initial_analyse.py`
needs the external data.

### Checks

Each `SHA256SUMS` file lists files below its folder. `data/processed/SHA256SUMS` and
`results/fingerprint/SHA256SUMS` give paths from the repository root (run `sha256sum -c` there); the others give
paths relative to their own folder. The `SHA256SUMS` files in `results/edits/prep/edit_nequix/parent_relax/`, `.../edit_nequix/parent_sp/`,
`.../edit_mpa/parent_sp/` and `.../ref_nequix_omat/` list the parent-model inputs that the read-outs use;
`results/edits/prep/SHA256SUMS` lists those files. Other lists record files that are not in the repository
(`envs/*/WEIGHTS.sha256`, `results/si/EDITED_WEIGHTS.sha256`, `data/processed/omat24_SHA256SUMS`, and the
prepared training sets in `results/edits/prep/*/SHA256SUMS`, of which only `edit_mpa/S_val_aligned.extxyz` is
included). The files are stored byte for byte (`.gitattributes`: no line-ending conversion), so
`sha256sum -c SHA256SUMS` passes on every platform.

## Not included

- Model weights (third-party checkpoints keep their licences; SHA-256 in `envs/*/WEIGHTS.sha256`).
- The edited weights. Their SHA-256 are in `results/si/EDITED_WEIGHTS.sha256` and, per run, in the key
  `model_sha256` of `results/edits/<label>/s<seed>/train/<label>_summary.json`; the training logs are included.
- The OMat24 and MPtrj frames and the prepared training sets (see "Large external data").

## Licences

The code (`scripts/`, `envs/`) is under the MIT License (`LICENSE`). The data, result files and figures made in this
work are under CC BY 4.0 (`LICENSE-DATA.md`). Third-party files keep the licences of their sources
(`data/raw/PROVENANCE.md`; the COD files are in the public domain, CC0).

## How to cite

Cite the paper and this repository.

- Paper (preprint): B. Li, "Ytterbium-specific edits largely remove the Yb(III) bond-length excess that foundation potentials inherit from pseudopotential conventions," *ChemRxiv*, 2026. DOI [10.26434/chemrxiv.15013887/v1](https://doi.org/10.26434/chemrxiv.15013887/v1).
- Code and data: this repository (`CITATION.cff`), archived at Zenodo, concept DOI [10.5281/zenodo.24785584](https://doi.org/10.5281/zenodo.24785584), which always resolves to the latest version.

```bibtex
@article{li2026ytterbium,
  author  = {Li, Beichen},
  title   = {Ytterbium-specific edits largely remove the Yb(III) bond-length excess that foundation potentials inherit from pseudopotential conventions},
  journal = {ChemRxiv},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15013887/v1},
  note    = {Preprint}
}
```
