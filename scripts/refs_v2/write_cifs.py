"""CIF files of the replacement reference structures, for the author-approved addition to data/raw/.

Run (needs ase, pymatgen, spglib): <python> -I scripts/refs_v2/write_cifs.py
Input: data/processed/refs_v2/literature_structures.json. Output: data/processed/refs_v2/cif/*.cif and SHA256SUMS.
Each file is read back with pymatgen and must give the same structure as the relaxation input (build_inputs.py).
"""
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "refs_v2"))
sys.path.insert(0, str(ROOT / "scripts"))
import build_inputs as bi  # noqa: E402

P = ROOT / "data" / "processed" / "refs_v2"
OUT = P / "cif"
BIB = {
    "chakoumakos1994": ("Crystal Structure Refinements of Zircon-Type MVO4 (M = Sc, Y, Ce, Pr, Nd, Tb, Ho, Er, Tm, Yb, Lu)",
                        ("Chakoumakos, Bryan C.", "Abraham, Marvin M.", "Boatner, Lynn A."),
                        "Journal of Solid State Chemistry", 109, 197, 202, 1994),
    "mullica1996": ("Structural investigations of several LnVO4 compounds",
                    ("Mullica, Donald F.", "Sappenfield, E. L.", "Abraham, M. M.", "Chakoumakos, B. C.", "Boatner, L. A."),
                    "Inorganica Chimica Acta", 248, 85, 88, 1996),
    "schellenberg2010": ("A 121Sb and 151Eu Moessbauer Spectroscopic Investigation of EuMn2Sb2, EuZn2Sb2, YbMn2Sb2, "
                         "and YbZn2Sb2",
                         ("Schellenberg, Inga", "Eul, Matthias", "Hermes, Wilfried", "Poettgen, Rainer"),
                         "Zeitschrift fuer anorganische und allgemeine Chemie", 636, 85, 93, 2010),
}
GROUP = {"zircon": (141, "I 41/a m d :2"), "caal2si2": (164, "P -3 m 1")}


def cif(kind, r, src):
    from ase.spacegroup import Spacegroup
    title, authors, journal, vol, first, last, year = BIB[r["source"]]
    if kind == "zircon":
        sites = [(r["ln"], "0", "0.75", "0.125"), ("V", "0", "0.25", "0.375"), ("O", "0", str(r["y"]), str(r["z"]))]
        gamma, formula, ops = 90, f"O4 V {r['ln']}", Spacegroup(141, 2)
    else:
        third, two = "0.333333333333", "0.666666666667"
        sites = [(r["ln"], "0", "0", "0"), ("Mn", third, two, str(r["z_mn"])), (r["x"], third, two, str(r["z_x"]))]
        gamma, formula, ops = 120, f"Mn2 {r['x']}2 {r['ln']}", Spacegroup(164)

    def xyz(rot, tr):
        out = []
        for row, t in zip(rot, tr):
            s = "".join(("+" if c > 0 else "-") + n for c, n in zip(row, "xyz") if c)
            q = round(float(t) * 12) % 12
            out.append(s.lstrip("+") + ({0: ""}.get(q) if q == 0 else {3: "+1/4", 6: "+1/2", 9: "+3/4"}[q]))
        return ",".join(out)

    num, hm = GROUP[kind]
    temp = str(src["T_K"]) if isinstance(src["T_K"], (int, float)) else "?"
    head = [f"# {r['key']}: typed by hand from the publication (doi:{src['doi']}); not a file of the publisher or of COD.",
            f"# Method: {src['method']}; temperature: {src['T_K']}{' K' if temp != '?' else ''}. Standard uncertainties are not transcribed.",
            f"data_{r['key']}", "loop_", "_publ_author_name", *(f"'{a}'" for a in authors),
            "_publ_section_title", ";", f" {title}", ";", f"_journal_name_full '{journal}'", f"_journal_volume {vol}",
            f"_journal_page_first {first}", f"_journal_page_last {last}", f"_journal_year {year}",
            f"_journal_paper_doi {src['doi']}", f"_chemical_formula_sum '{formula}'",
            f"_space_group_IT_number {num}", f"_symmetry_space_group_name_H-M '{hm}'",
            f"_cell_length_a {r['a']}", f"_cell_length_b {r['a']}", f"_cell_length_c {r['c']}", "_cell_angle_alpha 90",
            "_cell_angle_beta 90", f"_cell_angle_gamma {gamma}",
            f"_cell_formula_units_Z {4 if kind == 'zircon' else 1}", f"_diffrn_ambient_temperature {temp}",
            "loop_", "_symmetry_equiv_pos_as_xyz", *(f"'{xyz(a, b)}'" for a, b in ops.get_symop()),
            "loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y",
            "_atom_site_fract_z", "_atom_site_occupancy", *(f"{e}1 {e} {x} {y} {z} 1" for e, x, y, z in sites)]
    return "\n".join(head) + "\n"


def main():
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    lit = json.loads((P / "literature_structures.json").read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    match = StructureMatcher(ltol=1e-5, stol=1e-4, angle_tol=0.01, primitive_cell=False, scale=False)
    sums = []
    for kind, build in (("zircon", bi.zircon), ("caal2si2", bi.caal2si2)):
        for r in lit[kind]:
            path = OUT / f"{r['key']}.cif"
            path.write_bytes(cif(kind, r, lit["sources"][r["source"]]).encode("ascii"))
            got = Structure.from_file(path)
            ref = AseAtomsAdaptor.get_structure(build(r))
            assert len(got) == len(ref) and match.fit(got, ref), r["key"]
            assert max(abs(x - y) for x, y in zip(got.lattice.parameters, ref.lattice.parameters)) < 1e-6
            sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
            print("ok", path.name, len(got))
    (OUT / "SHA256SUMS").write_bytes("".join(sorted(sums, key=lambda s: s.split()[1])).encode())


if __name__ == "__main__":
    main()
