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

The trained Yb-indexed weights in `release/trained_yb_weights/` are under the MIT License (derived from MACE-MP-0 and
MACE-MPA-0; notice in `LICENSE-MACE` of that folder) or CC BY 4.0 (derived from nequix-mp-1).

Published model weights are not in the repository. Each third-party checkpoint has its own licence
(`envs/*/WEIGHTS.sha256`, SI Section S17 of the paper).
