# S_MOF cleaning rules (written before cleaning)

Written 2026-11-07, before `scripts/clean_mof.py` was run on any block. Source: the 8 data blocks of
`data/raw/guo2013_ccdc_cif.txt` (La, Ce, Pr, Nd, Sm, Eu, Gd, Tb; CCDC 946325–946332), unmodified.
Frozen rule (fixed before cleaning): keep Ln-coordinated DMF and H2O, remove lattice DMF,
keep the highest-occupancy part of each disordered group. Rules 1 to 3 restate it for this file;
rules 4 to 7 settle what the frozen text leaves open. Rules 4 to 7 add or place atoms but remove no
chemistry; they are implementation choices, recorded in `data/processed/CHANGELOG.md`.

Revision note of 2026-11-11 (text near the end of this file): the source files are now the eight
COD CIFs `data/raw/cod/7211160.cif` to `7211167.cif`. No rule is changed.

Composition per Ln (from `_chemical_formula_sum` C25.5 H23 Ln N3 O11.5):
Ln(L)1.5(DMF)(H2O)·0.5DMF, L = nitrobiphenyl-dicarboxylate C14H7NO6.

## Disordered groups (same in all 8 blocks; assigned by atom label, not by the CIF assembly code)

The CIF assembly codes are not consistent across blocks (for example O8 and C19 carry assembly
`.`, other atoms of the same ligand carry `A`), so groups are assigned by label. A primed label
(`X'`) is the second part of `X`; H atoms follow the atom they ride on (label stem).

| Group | Atoms (non-H) | Parts |
|---|---|---|
| framework | Ln1, O1W, O1–O6, N1, C1–C14 | 1 (unprimed), 2 (primed) |
| half ligand on an inversion centre | O7–O10, N2, C15–C21 | 1, 2 |
| Ln-coordinated DMF | O11, N3, C22–C24 | 1, 2 |
| lattice DMF | O12, N4, C25–C27 | none (occupancy 0.5) |

## Rules

1. Remove the lattice DMF group.
2. Keep the Ln-coordinated DMF and the coordinated water O1W.
3. In each disordered group keep the part with the higher part occupancy and drop the other.
   Part occupancy = the most common occupancy among the part's non-H atoms (for the framework
   this is the Ln occupancy). A tie keeps part 1. Kept atoms get occupancy 1.
4. Nitro group of the half ligand: its atoms (N2, O9, O10 or their primed copies) have occupancy
   0.25 in each part, 0.5 in total, so each whole ligand carries one nitro group across its two
   inversion-related halves (formula C14H7NO6). After expanding P-1 to P1, the nitro group is kept
   on the half with the asymmetric-unit coordinates (symmetry operator x, y, z) and dropped from
   its inversion image. The cleaned cell is P1 with 2 formula units.
5. The ring carbon that carries the nitro group (the carbon nearest N2) gets a hydrogen on the
   inversion-image half, where the nitro group is absent: riding position, C–H 0.93 Å along the
   external bisector of its two ring neighbours (SHELX AFIX 43 convention, as for the other
   aromatic H in the file).
6. The coordinated water O1W has no H in the CIF. Two H are added: O–H 0.85 Å, H–O–H 104.5°.
   The two H point toward the two nearest O or N acceptors at O···acceptor 2.5 to 3.3 Å, excluding
   atoms within 3.0 Å of the Ln that carries O1W (its own coordination sphere); the molecular plane is the plane
   of O1W and those two acceptors, and the H–O–H bisector is the bisector of the two O→acceptor
   directions. With fewer than two such acceptors, the bisector points away from Ln and the plane
   contains the nearest acceptor (or, with none, the Ln–O1W–C1 plane).
7. No other atom is moved; H atoms from the CIF are kept at their riding positions (no
   normalisation of X–H lengths). Cell parameters are the reported 293 K values.

## Checks written into the script (the cleaning fails if any check fails)

- Composition per cell = 2 × Ln C24 H19.5 N2.5 O11 = Ln2 C48 H39 N5 O22 (116 atoms).
- No two atoms closer than 0.8 Å; no two non-H atoms closer than 1.1 Å; no H closer than 1.5 Å to
  any atom other than the one it is bonded to (cut-off 1.2 Å for the bond).
- Each Ln has 7 to 10 O neighbours within 3.0 Å.

## Amendment 1 (2026-11-07, after the first cleaning run; no cleaned file had been kept)

The first run under rules 1 to 7 failed its own checks in all 8 blocks, for two reasons.

1. Check error: the H check counted the second H of the same water (H···H 1.34 Å) and would count
   geminal methyl H. The check now excludes H atoms bonded to the same atom.
2. Rule 3 cannot hold for the half ligand. Its two halves are related by the inversion centre,
   so keeping the same part on both halves puts the nitro O within 0.64 to 1.65 Å of the ortho H
   (H18A or H18B) of the other ring (Ce 0.69, Pr 0.67, Eu 0.64 Å). The disorder is correlated across
   the inversion centre. Minimum nitro contacts to the other half, per combination (nitro half part /
   other half part): 1/1 0.86–1.30 Å, 2/2 0.64–1.65 Å, 2/1 1.50–2.69 Å, 1/2 2.13–2.35 Å.
   Replacement for rule 3 on this group only: the half without the nitro group keeps the part
   chosen by rule 3 (part 2, the higher occupancy, in all 8 blocks), and the nitro-bearing half (the
   asymmetric-unit copy, rule 4) takes the other part. The other groups keep rule 3 unchanged.

This departs from the frozen text "keep the highest-occupancy part of each disordered group" for one
group and is recorded as a deviation. The author approved it on
2026-11-07.

## Amendment 2 (2026-11-07, after an independent review; reporting only, no atom changed)

The review found no blocking issue. Short contacts and short Ln–O bonds come from the refinement
itself, in every combination of parts, so no part choice removes them and rule 7 moves no atom.
`S_MOF_summary.json` now lists, per structure, every non-bonded contact (beyond 1–3 pairs, Ln
excluded) below 2.6 Å between non-H atoms or below 2.0 Å with H (`reported_short_contacts`), and every
Ln–O distance within 3.0 Å (`reported_Ln_O_distances`). Shortest Ln–O: Tb 1.93 Å (as in the CIF,
1.93(3) Å), Sm 2.07 Å, others 2.16 to 2.37 Å. These atoms are marked for a sensitivity analysis of
force changes; they do not fail the cleaning.

Raised with the author and left as written (2026-11-07): Gd keeps framework part 2 by rule 3 (0.507(11)
against 0.493(11), within 1σ; the other 7 blocks keep part 1); X–H lengths stay at X-ray values by
rule 7 (C–H 0.93–0.96, O–H 0.85 Å).

## Revision note (2026-11-11): source files changed; no rule and no cleaned cell changed

Since 2026-11-11 `scripts/clean_mof.py` reads the eight COD CIFs `data/raw/cod/7211160.cif` to
`7211167.cif` (La, Ce, Pr, Nd, Sm, Eu, Gd, Tb in this order; one data block per file; public
domain, CC0). It no longer reads the combined RSC supplementary file
`data/raw/guo2013_ccdc_cif.txt`. That file was deleted from the repository tree on the same day,
because its own notice forbids further dissemination (record in `data/raw/PROVENANCE.md`). The
author approved the change of source on 2026-11-11.

The COD entries hold the same structures. For each of the eight, the cell lengths and angles, the
symmetry operations and the 126 atom-site rows (all columns, same order) are equal to those of the
RSC block (comparison of 2026-11-11, before the deletion). Rules 1 to 7, the checks and
amendments 1 and 2 are unchanged. Where this file says "block" or "the CIF", read: the COD file of
that lanthanide.

Result of the run on the COD files (2026-11-11): the eight `S_MOF_<Ln>.cif` are byte-identical to
the files made from the RSC file (the SHA-256 values in `data/processed/SHA256SUMS` did not
change). In `S_MOF_summary.json` only the `block` field of each structure changed: it now holds the
COD ID (before: the block name of the RSC file, such as `La` or `ce`).

## Output

`data/processed/mof/S_MOF_<Ln>.cif` (P1, ordered) for the 8 lanthanides, `S_MOF_summary.json`
(atoms kept and dropped, part chosen per group, part occupancies, check results), SHA-256 in
`data/processed/SHA256SUMS`.
