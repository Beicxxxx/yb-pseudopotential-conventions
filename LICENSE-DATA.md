# Licence of the data, result files and figures

The code of this repository (`scripts/`, `envs/`) is under the MIT License (`LICENSE`).

The data, result files and figures made in this work are under the Creative Commons Attribution 4.0
International licence (CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/legalcode>). This covers
`data/processed/`, `results/`, `paper/figures/` and the text of `paper/`.

Third-party files keep the licences of their sources. `data/raw/PROVENANCE.md` lists the
source and the licence of each file. In particular:

- `data/raw/cod/`: Crystallography Open Database entries, public domain (CC0).
- Frames taken from OMat24 and MPtrj: the licences of those datasets, as recorded in
  `data/raw/PROVENANCE.md`.
- OMat24 frames (`results/edits/prep/edit_mpa/S_val_aligned.extxyz`): OMat24 dataset, CC BY 4.0
  (Barroso-Luque et al., 2024).
- Structures and data from the Materials Project and from Alexandria (`data/processed/`,
  `data/raw/alexandria_potcar_pbe.dat`): CC BY 4.0, from those databases.
- Pseudopotential files (`.UPF`) inside the archives of `results/edits/qe_core/`: generated with
  `ld1.x` from pslibrary inputs (commit in `results/edits/qe_core/pslibrary_commit.txt`); pslibrary is
  under the GNU General Public License, version 2 or later.

Model weights are not in the repository. Each third-party checkpoint has its own licence
(`envs/*/WEIGHTS.sha256`, SI Section S17 of the paper).
