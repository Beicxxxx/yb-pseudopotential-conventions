"""Relaxation inputs of the replacement reference structures (Supplementary Information, 'Replaced experimental structures').

Run (needs pymatgen): <python> -I scripts/refs_v2/build_inputs.py
Input: data/processed/refs_v2/literature_structures.json (typed from the publications).
Output (data/processed/refs_v2/): inputs.extxyz, shells.json, anchors.json, SHA256SUMS, in the format of
results/fingerprint/inputs/. Shell pairs, d and anchor mapping use the unchanged functions of scripts/fingerprint_inputs.py.
The mean distance of every structure must reproduce the printed one within TOL.
"""
import hashlib
import io
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import fingerprint_inputs as t10  # noqa: E402

P = ROOT / "data" / "processed" / "refs_v2"
TOL = 0.002  # A


def zircon(r):
    from ase.spacegroup import crystal
    return crystal([r["ln"], "V", "O"], basis=[(0, .75, .125), (0, .25, .375), (0, r["y"], r["z"])],
                   spacegroup=141, setting=2, cellpar=[r["a"], r["a"], r["c"], 90, 90, 90])


def caal2si2(r):
    from ase.spacegroup import crystal
    return crystal([r["ln"], "Mn", r["x"]], basis=[(0, 0, 0), (1 / 3, 2 / 3, r["z_mn"]), (1 / 3, 2 / 3, r["z_x"])],
                   spacegroup=164, cellpar=[r["a"], r["a"], r["c"], 90, 90, 120])


def main():
    from ase import Atoms
    from ase.io import write
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.io.ase import AseAtomsAdaptor

    lit = json.loads((P / "literature_structures.json").read_text(encoding="utf-8"))
    shells, frames, structures = {}, [], {}
    for kind, build in (("zircon", zircon), ("caal2si2", caal2si2)):
        for r in lit[kind]:
            a = build(r)
            a = Atoms(a.get_chemical_symbols(), scaled_positions=a.get_scaled_positions(), cell=a.cell, pbc=True)
            assert len(a) == {"zircon": 24, "caal2si2": 5}[kind], (r["key"], len(a))
            s = AseAtomsAdaptor.get_structure(a)
            xs = t10.x_elements(s) or [r["x"]]
            pairs = t10.shell_pairs(s, r["ln"], xs)
            d, v = t10.mean_d(s, pairs)
            if abs(d - r["d_printed"]) > TOL:
                raise ValueError(f"{r['key']}: d {d:.4f} against printed {r['d_printed']}")
            n = sum(site.specie.symbol == r["ln"] for site in s)
            shells[r["key"]] = {"replaces": r["replaces"], "sensitivity_for": r.get("sensitivity_for"),
                                "source": r["source"], "formula": s.composition.reduced_formula, "centre": r["ln"],
                                "x": xs, "n_atoms": len(s), "n_centre": n, "cn_mean": len(pairs) / n, "d_exp": d,
                                "d_printed": r["d_printed"], "vol_per_atom_exp": s.volume / len(s), "pairs": pairs,
                                "ref_vectors": v.round(6).tolist()}
            a.info = {"key": r["key"]}
            frames.append(a)
            structures[r["key"]] = s
            print(f"{r['key']:28s} n={len(s)} CN={len(pairs) / n:.2f} d={d:.4f} printed={r['d_printed']}")

    sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=False, scale=True, attempt_supercell=True)
    by_old = {sh["replaces"]: k for k, sh in shells.items() if sh["replaces"]}
    anchors = []
    for a in json.loads((t10.ANC / "S_anchor.json").read_text(encoding="utf-8")):
        key = by_old.get(a["cod_id"])
        if key is None:
            continue
        for source in ("MP", "Alexandria"):
            if not a.get(source, {}).get("cif"):
                continue
            mapped = sm.get_s2_like_s1(structures[key], t10.parse_cif(t10.ANC / a[source]["cif"]))
            row = {"label": a["label"], "key": key, "source": source, "status": "ok" if mapped else "mapping failed"}
            if mapped:
                d, _ = t10.pair_distances(mapped.frac_coords, mapped.lattice.matrix, shells[key]["pairs"],
                                          np.asarray(shells[key]["ref_vectors"]))
                row["d_dft"] = float(d.mean())
            anchors.append(row)
            print("anchor", row)
    buf = io.StringIO()
    write(buf, frames, format="extxyz")
    out = {"inputs.extxyz": buf.getvalue(), "shells.json": json.dumps(shells, indent=1) + "\n",
           "anchors.json": json.dumps(anchors, indent=1) + "\n"}
    for name, text in out.items():
        (P / name).write_bytes(text.encode())
    names = sorted([*out, "literature_structures.json"])
    (P / "SHA256SUMS").write_bytes("".join(
        f"{hashlib.sha256((P / n).read_bytes()).hexdigest()}  {n}\n" for n in names).encode())


if __name__ == "__main__":
    main()
