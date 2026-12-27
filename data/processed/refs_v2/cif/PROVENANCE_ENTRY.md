## Reference structures typed from the literature (added 2026-12-26, rule Supplementary Information, "Replaced experimental structures")

Copy the 13 CIF files to `data/raw/literature/` and append this section to `data/raw/PROVENANCE.md`. No existing file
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
