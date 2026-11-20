# data/processed change log

Every derived file has an entry here and a SHA-256 in `SHA256SUMS` (repository files) or in the
manifest of the external data named in the entry (large files).

## 2026-11-07 — Selection stage: Yb label pairs and experimental structure sets

Selection rules were fixed before the selection (the Methods of the paper describe them).
Implementation choices that the frozen text leaves open are listed here; none changes a rule.

| File | Script | Content |
|---|---|---|
| `selections/S_exp.csv`, `S_pair.csv`, `S_II.csv`, `S_held.csv`, `S_coord_candidates.csv`, `summary.json` | `scripts/build_cod_sets.py` | COD IDs per set, chosen by the entry filter and the preference order |
| `selections/S_coord.csv`, `selections/cif_checks.json`, `selections/S_held_used.csv`, `selections/S_valence.csv` | `scripts/fetch_cod_cifs.py` | first 20 S_coord candidates whose CIF parses and is fully ordered; parse/order check of every selected CIF; S_held after the exclusion; S_valence |
| `anchors/S_anchor.json`, `anchors/*.cif` | `scripts/build_anchor_set.py` | DFT anchor structures per source (MP, OMat24, Alexandria) |
| `selections/S_probe_index.csv`, `selections/mptrj_element_counts.json` | `scripts/build_probe_set.py` | S_probe frame IDs and MPtrj frames per element |
| `selections/S_edit_split.csv`, `selections/S_edit_summary.json` | `scripts/build_edit_sets.py` | S_edit frame list (OMat24 `sid`, `parent_id`, subset, split) and counts; S_val counts |
| `mof/CLEANING_RULES.md`, `mof/S_MOF_<Ln>.cif` (8), `mof/S_MOF_summary.json` | `scripts/clean_mof.py` | S_MOF: the 8 Guo 2013 Ln-MOFs as ordered P1 cells (Ln2C48H39N5O22, 116 atoms); amendment 1 approved by the author 2026-11-07 |
| `omat24_SHA256SUMS` | `sha256sum` | SHA-256 of every OMat24-derived file of the external data (paths relative to its `omat24/` folder) |

Implementation choices:

1. COD queries use the COD REST endpoint `cod/result?...&format=csv`. Raw responses are saved
   unmodified in `data/raw/cod/queries/`. Reported temperature is `celltemp`, else `diffrtemp`;
   pressure likewise; R is `Robs`, else `Rall`.
2. S_held: a COD entry counts as Yb(III) when pymatgen's first oxidation-state guess gives Yb +3.
   Entries with a non-integer formula (disordered) or with C, H, N, S, Se, Te, Cl, Br or I are
   excluded; the remaining elements are Yb, O, F, P and metals. One entry per reduced formula.
3. S_coord: "fully ordered" means every site of the parsed CIF has occupancy 1 (pymatgen
   `Structure.is_ordered`); a CIF that pymatgen cannot parse is skipped.
4. S_anchor: StructureMatcher with ltol 0.2, stol 0.3, angle_tol 5°, primitive cell, volume
   scaling on. Among several matches: MP, the most recently completed task; OMat24, the lowest
   max |F| frame; Alexandria, the lowest energy per atom. The MP anchor of a Yb compound uses
   `Yb_2` tasks only. OMat24 frames come from `rattled-relax` (train and validation splits).
5. S_probe: "structure" is one MPtrj frame (MPtrj's own unit). Elements are taken in atomic-number
   order, candidates sorted by (mp_id, frame_id), one numpy Generator seeded 20261106.
6. CIFs are parsed with pymatgen `CifParser(occupancy_tolerance=1.01)`: site occupancies up to
   1.01 (rounding noise, such as 1.00004 in COD 4004084, Gd2O3) are scaled to 1.
7. YbI2: COD holds one entry (1010545, 1939) and it has no atomic coordinates. Under the S_II
   wording "where available", YbI2 is not available; it stays in `S_II.csv` and `S_valence.csv`
   with `parses = false` in `cif_checks.json` and is not used.
8. S_held: 16 of the 55 selected CIFs have partial site occupancies (`ordered = false` in
   `cif_checks.json`). The author decided to exclude them
   (2026-11-07). `selections/S_held_used.csv` holds the 39 ordered entries;
   `S_valence.csv` holds 52 compounds (7 Yb(II), 45 Yb(III)) without the excluded entries and YbI2.
9. OMat24 extraction keeps the row metadata `sid`, `parent_id`, `calc_id`, `task_type`,
   `composition_reduced`, `energy_corrected_mp2020`, and also writes the frames of the Tm and Lu
   members of the S_exp families for S_anchor.
10. S_anchor, OMat24 (`Yb_3`) column: the OMat24 `rattled-relax` subsets (train and validation)
    hold no frame of any of the 15 target structures. The only target composition present is
    Lu2O3, 26 frames of one A-type parent (`agm003194081_A2B3_1_spg164`, P-3m1), which do not match
    the C-type COD structure. The `Yb_3` anchor therefore does not exist for any target ("where it
    exists", section 2) and `S_anchor.json` records `n_candidates` and `n_matched = 0`. C-type Tm2O3
    and TmPO4 frames occur only in `rattled-300-subsampled` (max |F| 5 to 107 eV/Å, not relaxed)
    and are not used.
11. S_edit: 6,098 Yb frames in the five training subsets; 315 removed by the composition filter
    (19 reduced formulas, listed in `S_edit_summary.json`); 5,783 frames from 584 parents remain.
    Parents split 467 / 58 / 59, frames 4,597 / 537 / 649 (train / val / test).
12. S_val: 246 Yb frames from all 11 validation subsets (no filter). OMat24's validation split
    is not separated by parent from its training split: 122 of the 246 frames share a `parent_id`
    with S_edit (101 with S_edit train, 10 with S_edit val, 11 with S_edit test). Reported as found;
    no rule is changed.
13. S_MOF: rules in `mof/CLEANING_RULES.md`, written before any cleaned file existed.
    Rules 4 to 7 (nitro on one half of the centrosymmetric ligand, an added H on the nitro-free
    half, two added water H, no atom moved) settle what the fixed cleaning rule leaves open. Amendment 1 (the two
    halves of that ligand take different disorder parts) departs from the fixed cleaning rule; the author approved it on
    2026-11-07. Amendment 2 reports short contacts and Ln–O bonds
    inherited from the refinement (shortest Tb–O 1.93 Å). An independent check found
    no blocking issue.

Large derived files, kept outside the repository (here `external_data/`; `omat24_SHA256SUMS` re-checked on
2026-11-07):

| File | Script | Frames | SHA-256 |
|---|---|---|---|
| `mptrj/S_probe.extxyz` | `scripts/build_probe_set.py` | 2623 (88 elements with at least 10 MPtrj frames; MPtrj holds 1,580,395 frames) | `1b8526037d3027a5efbfdf2928ae62c19eadf8b66efb08a6c4ea4a3873699e80` |
| `omat24/sets/S_edit_train.extxyz` | `scripts/build_edit_sets.py` | 4597 | `82b5246ece6b9d5611eadc4a28012b87773b83d57b29eaa53403938f4b1419fa` |
| `omat24/sets/S_edit_val.extxyz` | `scripts/build_edit_sets.py` | 537 | `7eb762ed0293a22485399674c78675870a3b192964cd54ff3eac2a4acfc3095a` |
| `omat24/sets/S_edit_test.extxyz` | `scripts/build_edit_sets.py` | 649 | `d745cf537897a1418436639aa7cff9bebc8ece8937d8366a6bca58ab0890ddd2` |
| `omat24/sets/S_val.extxyz` | `scripts/build_edit_sets.py` | 246 | `839e257a54c1ddb1852e4ab100418ccae9688578f4a3b0aff4c413e6361f468f` |
| `omat24/yb/*.extxyz`, `omat24/yb_counts_{train,val}.json` | `scripts/omat24_extract_yb.py` | per subset in the count logs | `omat24_SHA256SUMS` |

## 2026-11-11 — S_MOF source files changed from the RSC supplementary file to COD entries 7211160–7211167

Approved by the author on 2026-11-11. The 2026-11-07 entry above is left as
written; where it and this entry differ on the source of S_MOF, this entry holds.

Reason: the RSC file `data/raw/guo2013_ccdc_cif.txt` carries a notice that forbids further
dissemination, and COD holds the same eight structures in the public domain (CC0). Record of the
deleted RSC files and of the COD files: `data/raw/PROVENANCE.md`.

| File | Script | Change |
|---|---|---|
| `mof/S_MOF_<Ln>.cif` (8) | `scripts/clean_mof.py` | none: byte-identical to the files made from the RSC file; SHA-256 in `SHA256SUMS` unchanged |
| `mof/S_MOF_summary.json` | `scripts/clean_mof.py` | only the 8 `block` fields: the name of the source data block is now the COD ID (`7211160` … `7211167`; before: `La`, `ce`, `pr`, `Nd`, `Sm`, `Eu`, `Gd`, `Tb`). SHA-256 before `0991ee2c6d1d2b223bf082671de978b5a9f0fa52ec798b284861ade380c59f1a`, after `b4227474c668ab8724ab300014b74e0ec6faf456be0abfa37de05935c67dbb0f` |
| `mof/CLEANING_RULES.md` | (text) | a revision note on the source files, dated 2026-11-11; no rule changed |
| `CHANGELOG.md` | (text) | this entry |

What was done:

1. `scripts/clean_mof.py` reads `data/raw/cod/7211160.cif` to `7211167.cif` (La, Ce, Pr, Nd, Sm,
   Eu, Gd, Tb; one data block per file) in place of the 8 blocks of the RSC file. Nothing else in
   the script changed. It was run once on 2026-11-11 with the Python of `envs/mace/.venv`.
2. The COD files went into `data/raw/cod/` with their SHA-256 in `data/raw/cod/SHA256SUMS`.
   `scripts/fetch_cod_cifs.py` now also downloads and hashes these eight entries. They are in no
   selection CSV and get no row in `selections/cif_checks.json`. A run of the changed script on a
   copy of `selections/` and `data/raw/cod/` left every file of `selections/` identical.
3. `data/raw/guo2013_ccdc_cif.txt` and `data/raw/guo2013_esi.pdf` were deleted from the repository
   tree; their SHA-256 values moved from `data/raw/SHA256SUMS` to `data/raw/PROVENANCE.md`. They are
   not part of this repository.
4. No model was run. No file under `results/` was regenerated or changed: every later step reads
   the cleaned `S_MOF_<Ln>.cif`, and these did not change.
