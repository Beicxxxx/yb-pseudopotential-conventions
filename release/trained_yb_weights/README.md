# Trained ytterbium weights

## Content

`RUNS.json` lists the 52 archived training runs, each with its parent model and the SHA-256 of the edited model file.
There is one `.npz` file per run. It holds only the entries that differ from the published parent: the trained
Yb-indexed weights and the Yb reference energy, which the label alignment set. No parent weight is copied.

| Runs | Parent | Entries trained | Number of runs |
|---|---|---|---|
| `E_emb` | MACE-MP-0 | Yb embedding row, 128 | 5 |
| `E_elem` | MACE-MP-0 | all Yb-indexed weights and the Yb reference energy, 47,489 | 5 |
| `E_emb_boot`, `E_emb_cap10`, `E_emb_cap20` | MACE-MP-0 | 128 | 9 |
| `E_emb_n1`, `E_emb_n10`, `E_emb_n100` | MACE-MP-0 | 128 | 9 |
| `site_int0`, `site_int1`, `site_prod0`, `site_prod1` | MACE-MP-0 | 16,384; 16,384; 11,008; 3,584 | 12 |
| `E_emb_mpa` | MACE-MPA-0 | 128 | 3 |
| `N_emb`, `N_emb_nbr`, `N_emb_skip` | nequix-mp-1 | 345; 89; 256 | 9 |

## Use

Download the parent model from its publisher, then run

    python -I scripts/trained_yb_weights.py apply --parent PARENT --npz E_emb_s20261106.npz --out edited.model

The script checks that the parent is the right one and that the result equals the edited model of the paper in every
tensor entry. `SHA256SUMS` lists the hash of each `.npz` file.

These weights were trained on labels made with the trivalent Yb pseudopotential. They improve the equilibrium bond
lengths of the Yb(III) compounds tested, but they also move the bond lengths of some Yb(II) compounds. See the paper
before using them for Yb(II) or for structures far from equilibrium.

## Licences

Read on the pages below on 2026-12-26.

| Source | Licence | Where it is stated | Consequence |
|---|---|---|---|
| MACE-MP-0, MACE-MPA-0 | MIT, copyright 2024 MACE-MP | model table and `LICENSE` of <https://github.com/ACEsuit/mace-foundations> | derived weights may be shared; keep the notice |
| nequix-mp-1 | checkpoint CC BY 4.0; repository MIT, copyright 2025 Teddy Koker | <https://matbench-discovery.materialsproject.org/models/nequix-mp-1>; `LICENSE` of <https://github.com/atomicarchitects/nequix> | derived weights may be shared; give credit and state the change |
| OMat24 (training labels) | CC BY 4.0 | <https://huggingface.co/datasets/facebook/OMAT24> | give credit |

Files derived from MACE-MP-0 and MACE-MPA-0 are offered under the MIT License. Files derived from nequix-mp-1 are
offered under CC BY 4.0. `LICENSE-MACE` is the notice of the MACE models. Change made to each parent: the Yb-indexed entries listed in the file were replaced.

## Not included

| Runs | Reason |
|---|---|
| `R_emb`, `R_elem` (edits of MACE-OMAT-0) | MACE-OMAT-0 is under the Academic Software Licence (<https://github.com/gabor1/ASL/blob/main/ASL.md>). Clause 2 allows sharing a modified version, but only as a whole under the same licence, and clause 13 limits it to academic non-commercial use. They would need a separate archive under that licence. |
| `E_emb_distill` | Trained on labels computed with MACE-OMAT-0. Clause 0 covers output only if it is a work based on the program; whether that holds for trained weights is not settled. |
| `FT_*`, `E_ref` | The trained weights are not Yb-specific: all weights of the model, or the readout weights in `FT_readout`. |
| `ctrl_*` | Controls that do not train Yb-indexed weights. |
