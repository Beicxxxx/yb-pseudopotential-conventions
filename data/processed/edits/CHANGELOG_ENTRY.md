# data/processed/edits change log entry

This file is the change log entry of the folder `data/processed/edits/`. It is kept here because
`data/processed/CHANGELOG.md` belongs to the frozen sets of the selection stage and is not edited by this stage. Every file of
this folder has a SHA-256 in `data/processed/edits/SHA256SUMS`.

## 2026-11-12 — Edit stage, block G (evaluation breadth): new evaluation sets from the COD

No model result was used to choose a structure. The sets of the selection stage (`data/processed/selections/`), the results of
`results/fingerprint/` and `results/edits_initial/` are unchanged. The new sets were not
fixed before the study; they are exploratory evaluation sets.

| File | Script | Content |
|---|---|---|
| `survey/yb_entries.csv` | `scripts/edits/eval_cod_survey.py` | 288 COD entries with Yb and one of F, Cl, Br, I, S, Se, Te, N, P, As, Sb, Bi, H, B; no C, at most 5 elements, integer formula; entry filter and formal Yb states per entry |
| `survey/family_candidates.csv` | `scripts/edits/eval_cod_families.py` | 183 formula types with a passing Yb entry and the number of passing Tm and Lu entries of the same type and space group |
| `selections/S28_series.csv`, `S28_series_survey.csv` | `scripts/edits/eval_build_sets.py` | 103 entries of 11 series; per series and lanthanide: entries found, entry chosen, entries skipped and why |
| `selections/S28_YbII.csv`, `S28_YbII_rejected.csv` | `scripts/edits/eval_build_sets.py` | 9 Yb(II) compounds outside S_valence with the evidence for the valence; 4 candidates rejected and why |
| `selections/cif_checks.json`, `selections/summary.json` | `scripts/edits/eval_build_sets.py` | parse, order, composition and shortest-contact check of the 134 CIFs read; counts; formula types not queried and why |
| `COD_PROVENANCE.csv`, `COD_QUERIES.csv`, `RAW_COD_SHA256SUMS.add` | `scripts/edits/eval_build_sets.py` | per CIF read: COD ID, URL, date, SHA-256, bytes, licence, use; per saved query response the same; lines for `data/raw/cod/SHA256SUMS` (not appended) |
| `inputs.extxyz`, `shells.json`, `inputs_summary.json`, `SHA256SUMS` | `scripts/edits/eval_inputs.py` | 112 frames (1,876 atoms, largest cell 144 atoms) and their first-shell pair lists in the format of `results/fingerprint/inputs/` |

Raw files. 128 new CIFs in `data/raw/cod/<id>.cif` and 301 new query responses in `data/raw/cod/queries/`, all
unmodified, downloaded 2026-11-11 16:46 to 20:47 UTC (2026-11-12 03:46 to 07:47 AEDT) from
`https://www.crystallography.net/cod/<id>.cif` and `https://www.crystallography.net/cod/result?...&format=csv`.
Licence: CC0 1.0 (the COD dedicates its data to the public domain; statement quoted in `data/raw/PROVENANCE.md`).
6 further CIFs that the new sets read were already in `data/raw/cod/` (selection stage) and are unchanged.
`data/raw/cod/SHA256SUMS` and `data/raw/PROVENANCE.md` were not edited; `RAW_COD_SHA256SUMS.add` holds the 429
lines to append.

### Rules of S28_series

Rules 1 to 4 are the rules of S_exp, applied with the functions of `scripts/build_cod_sets.py` (`passes`,
`rank_key`, `by_formula`, `hill`), imported and unchanged.

1. Entry filter: no reported temperature outside 283–303 K, no reported pressure above 110 kPa, no reported R
   above 0.07; a missing value does not exclude.
2. One entry per lanthanide: prefer an entry that reports R, then the most recent year, then the highest COD ID.
3. A series is one formula type in one space group (number).
4. A series qualifies with Yb, Tm and Lu and at least 5 lanthanides (tier "strict").

Added or changed, with the reason:

5. Added: the compound has no O, no C and no H, so that the first shell of the lanthanide holds no oxygen. Reason:
   the question is generality beyond oxides. Types with Yb, Tm and Lu whose first shell is oxygen (Bi2LnO4X,
   tellurites, borates, silicates with F) are left out.
6. Added: usable CIF = parses and every site fully occupied (as the selection stage); if the best-ranked passing entry is not
   usable, the next one is taken. Reason: S_exp met no such case; without the rule a disordered duplicate would
   remove a lanthanide. S_coord of the selection stage uses the same "first usable" rule.
7. Added: a member must match the Yb member under `StructureMatcher.fit_anonymous` (ltol 0.2, stol 0.3, angle
   5°). Reason: formula type and space-group number do not fix the structure type. No member failed.
8. Changed: three tiers, never pooled in a read-out. "strict": rule 4. "minimal": Yb, Tm and Lu but fewer than 5
   lanthanides. "relaxed": Yb, Lu and a clean lanthanide lighter than Yb, at least 5 lanthanides, no Tm. Reason:
   the Yb excess needs only the two neighbours of Yb; the 5-member rule serves the rank test, which a "minimal"
   series cannot give. Under rule 4 alone the COD has no halide series: the only halide series is "minimal".
9. Added: sound structure = the parsed composition equals the formula of the COD entry and no two non-H atoms
   are closer than 1.2 Å. Reason: COD 2002883 of the selection stage entered a frozen set with broken coordinates. No series
   member failed; two Yb(II) candidates failed.
10. Changed (access only): the query download uses a time-out of 60 s and a pause of 3 s × attempt before a
    retry (S_exp: 300 s and 10 s × attempt). Reason: about half of the connections were reset at once on the day
    of the run. End point, parameters, cache, the 0.5 s pause after each download and the parsing are those of
    `build_cod_sets.cod`.

Yb valence per series: from formal charge balance with the fixed charges of the partners and, where the COD title
states it, from the title (`valence_evidence` in `S28_series.csv`). A structural check from the experimental CIF
alone is recorded beside it (`yb_radius_test`): the mean first-shell Yb–X distance against the Shannon radius
sums for Yb(II) and Yb(III). It agrees with the stated valence in all 11 series, and it classifies the eight
binary Yb compounds of the selection stage that were tried (YbO, YbS, YbTe, YbCl2, YbBr2, YbF3, Yb2O3, Yb2S3) correctly.

Result (members; all CrystalNN coordination numbers are uniform within a series):

| Series | First shell | Tier | Yb valence | Members | n |
|---|---|---|---|---|---|
| NaLnS2, R-3m | S6 | strict | III | Gd Ho Er Tm Yb Lu | 6 |
| KLnS2, R-3m | S6 | strict | III | La Pr Nd Sm Eu Gd Tb Dy Er Tm Yb Lu | 12 |
| RbLnS2, R-3m | S6 | strict | III | La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu | 14 |
| CuLnS2, Pnma | S6 | strict | III | Dy Ho Er Tm Yb Lu | 6 |
| CsCu3Ln2Se5, Cmcm | Se6 | strict | III | Sm Gd Tb Dy Ho Er Tm Yb Lu | 9 |
| LnN, rock salt | N6 | strict | III | La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu | 14 |
| Ln2S3, corundum type (R-3c) | S6 | minimal | III | Tm Yb Lu | 3 |
| LnF(AuF4)2, Pbcn | F8 | minimal | III | Tm Yb Lu | 3 |
| LnSe, rock salt | Se6 | strict | II (Yb member) | La Ce Pr Nd Sm Eu Gd Tb Ho Tm Yb Lu | 12 |
| LnTe, rock salt | Te6 | strict | II (Yb member) | La Ce Pr Nd Sm Eu Tb Dy Ho Er Tm Yb Lu | 13 |
| LnS, rock salt | S6 | relaxed | II (Yb member) | La Ce Pr Nd Sm Eu Tb Ho Er Yb Lu | 11 |

In the three rock-salt chalcogenide series the Yb member is Yb(II) and most other members are Ln(III) metals
(Sm and Eu, and Tm in TmTe, are also divalent; TmSe is of intermediate valence). Their experimental Yb excess is
therefore large by itself; they are a class of their own and are not averaged with the Yb(III) series.

Not selected (queried): CuLnSe2 (P-3m1) and AgLnS2 (Fm-3m): the Yb entries are disordered. Ln2Se3 (Fddd): the Lu
entry is disordered. KLn3F10 (P63mc) and the spinels MgLn2S4, MnLn2S4, FeLn2S4: Yb and Lu only. CdLn2S4: Er, Yb,
Lu. Not selected (not queried per lanthanide; reason from `survey/family_candidates.csv`): LnP, LnAs, LnSb (no
Lu entry; LnP also no Tm entry), LnF3 (YF3 type), LiLnF4, KLnF4, LnOBr (no Tm or no Lu entry). The COD holds no
Yb entry of the types LnCl3, LnBr3, LnI3, LnOCl, Cs2NaLnCl6 or Ln2O2S.

Overlap with the selection stage: five entries are also in the sets of the fingerprint stage (COD 1510409 YbF(AuF4)2, 1538573 YbS, 1539487
YbSe, 1539725 YbTe, 2009444 Yb2S3). They get a frame here as well, so that the edit-stage runs are complete by
themselves.

### Rules of S28_YbII

Candidates: every C-free entry of `survey/yb_entries.csv` whose formula balances only with Yb(II), or whose COD
title names Yb(II), or whose structure type is that of an alkaline-earth compound. Kept: passes rule 1, is not a
compound of S_valence, usable and sound CIF (rules 6 and 9). Evidence per compound in `S28_YbII.csv`: the
statement of the source (COD title) where there is one, the formal charge balance, COD entries of the Ca, Sr, Eu
or Ba analogue with the same formula type and space group, and the radius-sum check where radii are tabulated.

| COD ID | Compound | Class | Evidence |
|---|---|---|---|
| 1530721 | Yb4OCl6 | oxychloride | title "An oxychloride of divalent ytterbium"; Sr, Eu, Ba analogues; radius check II |
| 4347867 | Yb(NH2)2 | amide | title "Ytterbium(II) and Ytterbium(III) Amides"; charge balance; Sr, Eu analogues; radius check II |
| 2311005 | YbB6 | boride | CaB6 type; Ca, Sr, Eu, Ba analogues; no statement in the COD metadata |
| 7222677 | YbMg2Sb2 | Zintl pnictide | CaAl2Si2 type; charge balance; Ca, Sr, Eu, Ba analogues |
| 8103564 | YbZn2P2 | Zintl pnictide | CaAl2Si2 type; charge balance; Ca analogue |
| 1525186 | YbMn2As2 | Zintl pnictide | CaAl2Si2 type; charge balance with Mn(II); Eu analogue |
| 1525187 | YbMn2Sb2 | Zintl pnictide | CaAl2Si2 type; charge balance with Mn(II); Eu analogue |
| 8103017 | Yb5Al2Sb6 | Zintl pnictide | title of the same compound (COD 4302187) "A Zintl phase"; charge balance; no analogue of this space group in the COD |
| 1530563 | YbMo6S8 | cluster chalcogenide | Chevrel phase; Sr, Eu, Ba analogues; radius check II; no statement in the COD metadata |

Rejected: YbBeF4 (COD 1519032; Yb–F 1.04 Å in the CIF, broken coordinates), YbAlF5 (1519033; disordered),
LiYbAlF6 (1519034; the CIF parses as Li2YbAl2F12), Yb2RuH6 (4343592; disordered). With the 7 Yb(II) compounds of
S_valence the total is 16, of which 9 are salt-like (YbO, YbS, YbSe, YbTe, YbCl2, YbBr2, YbH2, Yb4OCl6,
Yb(NH2)2); the other 7 are a boride, five Zintl pnictides and a cluster chalcogenide, and the read-out keeps the
field `class`. The COD holds no usable entry of YbF2, YbI2 (COD 1010545 has no coordinates; CHANGELOG choice 7 of
the selection stage), CsYbX3 or another salt-like Yb(II) halide. Mixed-valent compounds with separate Yb(II) and Yb(III)
sites (Yb3S4, Yb3Se4, Yb3F4S2, Yb5Se7, Yb5S(SiO4)3) are not used: the shell definition averages over all Yb
sites.

### Shell definition

As the fingerprint stage (`scripts/fingerprint_inputs.py`: `parse_cif`, `x_elements`, `shell_pairs`, `mean_d`). Centre: the
lanthanide of the series row; Yb in S28_YbII. One extension: where `x_elements` returns nothing (no N, O, F, S,
Cl, Se, Br, Te, I and no H), X is the pnictogens of the compound (P, As, Sb, Bi), else boron; the field `x_rule`
of `shells.json` names the rule. It applies to YbB6 and the five Zintl pnictides.
