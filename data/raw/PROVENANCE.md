# data/raw provenance

SHA-256 values: `data/raw/SHA256SUMS` for the files of this folder, `data/raw/cod/SHA256SUMS` for
the COD files.

## Guo 2013 RSC supplementary files (removed from the repository on 2026-11-11)

`guo2013_ccdc_cif.txt` and `guo2013_esi.pdf` were removed from the project on 2026-11-11
(decision of the author, 2026-11-11, after reading the terms at the sources). Reasons:

- `guo2013_ccdc_cif.txt` carries its own notice, 8 times (once before each data block): the file
  "may not be copied or further disseminated in any form". The same eight structures are available
  from COD under CC0 (section "COD entries of the Guo 2013 structures" below), and
  `scripts/clean_mof.py` now reads the COD files.
- `guo2013_esi.pdf` is supplementary information of an article that is not open access; no terms
  that allow a third party to redistribute it were found. No script reads it.

The two files are not part of this repository. Record of the deleted files (SHA-256 as listed in
`data/raw/SHA256SUMS` until the deletion):

| File | Bytes | SHA-256 | Source URL (RSC "Supplementary Material" panel) | Downloaded | Notes |
|---|---|---|---|---|---|
| guo2013_ccdc_cif.txt | 321782 | `39ac74b296642c4d6a761a6368376c0da06d838d3b4ae415e72bfd787cef2a57` | https://pubs.rsc.org/ce/article-supplement/394434/txt/c3ce41370e_suppl/ | 2026-11-06 | "Crystal structure data (TXT)": combined CCDC CIF, 8 data blocks |
| guo2013_esi.pdf | 746986 | `e73ba244f6b75d15e9b26d27315d75c89b0696ef37fa98ce61ead9e8847bffe4` | https://pubs.rsc.org/ce/article-supplement/394434/pdf/c3ce41370e_suppl/ | 2026-11-06 | "Supplementary information (PDF)", 8 pages, not yet read on 2026-11-06 |

How the files were obtained (record of 2026-11-06): downloaded via a real browser session
on the RSC article page https://pubs.rsc.org/ce/article-abstract/15/44/9020/394434/
(no login, no CAPTCHA). The files were kept unmodified.

The inferred legacy URLs https://www.rsc.org/suppdata/ce/c3/c3ce41370e/c3ce41370e.{txt,pdf}
returned HTTP 404 on 2026-11-06 (as did the convention example c3ce26661c.txt):
RSC has moved supplementary files to pubs.rsc.org/<journal>/article-supplement/<id>/.
pubs.rsc.org serves a Cloudflare JS challenge to plain curl.

### CIF data blocks of `guo2013_ccdc_cif.txt` (record of 2026-11-06; grep of the raw file)

| Block | CCDC | Cell a / b / c (Å) | alpha / beta / gamma (°) | Z | R1 (gt) |
|---|---|---|---|---|---|
| data_La | 946325 | 9.6931 / 11.3006 / 14.3505 | 73.455 / 81.523 / 81.699 | 2 | 0.0596 |
| data_ce | 946326 | 9.6675 / 11.2358 / 14.3181 | 73.513 / 81.448 / 82.179 | 2 | 0.0833 |
| data_pr | 946327 | 9.6508 / 11.3218 / 14.3139 | 73.017 / 81.282 / 81.990 | 2 | 0.0719 |
| data_Nd | 946328 | 9.6255 / 11.3582 / 14.3241 | 72.709 / 81.124 / 81.892 | 2 | 0.0575 |
| data_Sm | 946329 | 9.5818 / 11.4188 / 14.3130 | 72.293 / 80.953 / 81.968 | 2 | 0.0659 |
| data_Eu | 946330 | 9.5632 / 11.4212 / 14.3028 | 72.138 / 80.833 / 81.905 | 2 | 0.0539 |
| data_Gd | 946331 | 9.5532 / 11.4479 / 14.3067 | 71.998 / 80.740 / 81.872 | 2 | 0.0619 |
| data_Tb | 946332 | 9.471 / 11.430 / 14.264 | 71.787 / 80.912 / 82.319 | 2 | 0.0967 |

All blocks: P-1, T = 293(2) K, `_chemical_formula_sum` C25.50 H23 Ln N3 O11.50
(= Ln(C14H7NO6)1.5(DMF)(H2O)·0.5DMF), 36 H atom_site rows (riding, `calc`).
Partial occupancies present (seen in data_La and data_ce): a nitro group split
over sites at 0.25 occupancy (N2/O9/O10) and the lattice DMF at 0.50 occupancy
(N4/O12/C25–C27). Disorder handling belongs to the Stage 1 cleaning rules.

## Alexandria PBE POTCAR list (added 2026-11-06)

| File | Source URL | Notes |
|------|------|------|
| alexandria_potcar_pbe.dat | https://alexandria.icams.rub.de/data/pbe/potcar_pbe.dat | linked as "POTCARs used" for the PBE dataset on https://alexandria.icams.rub.de/datasets.html; 89 lines; Yb line: `PAW_PBE Yb 24Feb2003` |

Downloaded with curl (HTTP 200, 1,977 bytes). The list describes the current PBE release
(2025.07.02); that it also applies to the older snapshot subsampled into sAlex is an assumption.

## Large external data (added 2026-11-07)

Stored outside the repository (here `external_data/`). Files are unmodified.

| File | Source | Size (bytes) | MD5 | SHA-256 | Licence |
|---|---|---|---|---|---|
| `mptrj/MPtrj_2022.9_full.json` | figshare article 23713842, file 41619375 (downloaded in a real browser session; figshare refuses scripted downloads) | 12188168685 | `50ead5f27f9a4f6beb7564c4188f1e9f` (equals figshare `computed_md5`) | `05a675acd4f17a1dadd8a4ea6ea79fe58d3ffb28ca20277383b8f990d4787cf6` | MIT |

## COD (added 2026-11-07)

`data/raw/cod/<id>.cif`: CIFs of every selected COD entry, from
`https://www.crystallography.net/cod/<id>.cif`, unmodified. `data/raw/cod/queries/`: the raw CSV
responses of the COD search endpoint `https://www.crystallography.net/cod/result?...&format=csv` used
by `scripts/build_cod_sets.py`, unmodified. SHA-256 of both in `data/raw/cod/SHA256SUMS`.
COD data are in the public domain (CC0).

### COD entries of the Guo 2013 structures (added 2026-11-11)

`data/raw/cod/7211160.cif` to `7211167.cif`: the eight Ln-MOF structures of Guo 2013, the source
files of `scripts/clean_mof.py` (S_MOF) since 2026-11-11. They replace the RSC supplementary file
`guo2013_ccdc_cif.txt` (first section of this file). The author approved the COD route and the
download on 2026-11-11. These entries belong to no selection CSV;
`scripts/fetch_cod_cifs.py` downloads them from its list `MOF_COD_IDS`.

Found with `https://www.crystallography.net/cod/result.php?doi=10.1039/C3CE41370E`. Downloaded
2026-11-11 with curl (generic User-Agent, HTTP 200, `Content-Type: chemical/x-cif`) from
`https://www.crystallography.net/cod/<id>.cif`, one file per COD ID. The files are unmodified
(ASCII, LF line ends, one data block each). A second download of all eight files on the same day
gave the same SHA-256 values. SHA-256 in `data/raw/cod/SHA256SUMS`.

| File | COD ID | Ln | `_cod_data_source_file` / `_cod_data_source_block` | Block of the RSC file (CCDC number in that file) |
|---|---|---|---|---|
| 7211160.cif | 7211160 | La | c3ce41370e.txt / La | data_La (946325) |
| 7211161.cif | 7211161 | Ce | c3ce41370e.txt / ce | data_ce (946326) |
| 7211162.cif | 7211162 | Pr | c3ce41370e.txt / pr | data_pr (946327) |
| 7211163.cif | 7211163 | Nd | c3ce41370e.txt / Nd | data_Nd (946328) |
| 7211164.cif | 7211164 | Sm | c3ce41370e.txt / Sm | data_Sm (946329) |
| 7211165.cif | 7211165 | Eu | c3ce41370e.txt / Eu | data_Eu (946330) |
| 7211166.cif | 7211166 | Gd | c3ce41370e.txt / Gd | data_Gd (946331) |
| 7211167.cif | 7211167 | Tb | c3ce41370e.txt / Tb | data_Tb (946332) |

Comparison with the RSC file (2026-11-11, before its deletion), for each of the eight structures:
equal cell lengths and angles, equal symmetry operations, and the same 126 `_atom_site` rows in the
same order. `scripts/clean_mof.py` gives byte-identical `data/processed/mof/S_MOF_<Ln>.cif` from
either source. The COD files do not carry the CCDC notice and do not state the CCDC numbers; the
last column pairs the entries by the source block name that COD records.

Licence. Statement on each of the eight entry pages `https://www.crystallography.net/cod/<id>.html`
(read 2026-11-11): "All data in the COD and the database itself are dedicated to the public domain
and licensed under the CC0 License. Users of the data should acknowledge the original authors of
the structural data." The link target of "CC0 License" is
https://creativecommons.org/publicdomain/zero/1.0/. Header of each CIF: "This file is available in
the Crystallography Open Database (COD), http://www.crystallography.net/ All data on this site have
been placed in the public domain by the contributors."

Source article (as recorded in the CIFs): Guo, L.-R.; Tang, X.-L.; Ju, Z.-H.; Zhang, K.-M.;
Jiang, H.-E.; Liu, W.-S. Lanthanide metal-organic frameworks constructed by asymmetric
2-nitrobiphenyl-4,4'-dicarboxylate ligand: syntheses, structures, luminescence and magnetic
investigations. CrystEngComm 2013, 15 (44), 9020. doi:10.1039/c3ce41370e. COD entries added
2013-11-17 (revision 90219); current revision 176453 (2016-02-16).

## Reference structures typed from the literature (added 2026-12-26, rule Supplementary Information, "Replaced experimental structures")

No existing file
changes. The files were written by `scripts/refs_v2/write_cifs.py` from `data/processed/refs_v2/literature_structures.json`,
which was typed by hand from the publications. They are not files of a publisher or of COD. The publications themselves
are not in the repository. The addition was approved by the author on 2026-12-26.

| Files | Publication | Method |
|---|---|---|
| CeVO4, PrVO4, NdVO4, TbVO4, HoVO4, ErVO4, TmVO4, YbVO4 (`*_chakoumakos1994.cif`) | Chakoumakos et al., J. Solid State Chem. 109, 197 (1994), doi:10.1006/jssc.1994.1091 | neutron powder, 295 K |
| SmVO4, EuVO4, GdVO4, DyVO4 (`*_mullica1996.cif`) | Mullica et al., Inorg. Chim. Acta 248, 85 (1996), doi:10.1016/0020-1693(95)04971-1 | single-crystal X-ray, 292 K |
| YbMn2Sb2 (`YbMn2Sb2_schellenberg2010.cif`) | Schellenberg et al., Z. Anorg. Allg. Chem. 636, 85 (2010), doi:10.1002/zaac.200900413 | single-crystal X-ray, room temperature |

GdVO4 is a sensitivity check only; COD 4341676 stays the reference. The mean first-shell distance of every file agrees
with the printed value within 0.002 Å.
