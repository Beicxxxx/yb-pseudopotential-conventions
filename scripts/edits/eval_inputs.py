"""Edit-stage block G, step 4: relaxation inputs and first-shell pair lists of the new evaluation sets.

Run: envs/mace/.venv/Scripts/python.exe -I scripts/edits/eval_inputs.py [--sums-only]

Inputs (read-only): data/processed/edits/selections/{S28_series,S28_YbII}.csv, data/raw/cod/<id>.cif.
Outputs (data/processed/edits/), in the format of results/fingerprint/inputs/:
  inputs.extxyz        one frame per COD entry, info["key"] = COD ID
  shells.json          per key: sets, labels, centre, X elements, first-shell pairs [i, j, n1, n2, n3],
                       ref_vectors, d_exp, volume per atom, and the edit-stage fields family, ln, tier, anion,
                       anion_class, series_yb_valence (series) or class (Yb(II) list), valence (Yb compounds)
  inputs_summary.json  counts and per-series tables
  SHA256SUMS           SHA-256 of every file under data/processed/edits/ (--sums-only rewrites only this)

The shell definition is that of the fingerprint stage, made by the functions of scripts/fingerprint_inputs.py (parse_cif,
x_elements, shell_pairs, mean_d; CrystalNN on the experimental structure; d = mean over all centre-X
pairs of the cell). Centre: the lanthanide of the series row; Yb in S28_YbII. One extension, because
ANIONS of fingerprint_inputs.py has no P, As, Sb, Bi or B: where x_elements() returns nothing, X is the
pnictogens of the compound, else boron (field x_rule says which rule gave X).
"""
import argparse
import io
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_common import P28, PNICTOGENS, RAW, ROOT, read_csv, sha256, write_json, write_text  # noqa: E402
from fingerprint_inputs import mean_d, parse_cif, shell_pairs, x_elements  # noqa: E402

SEL = P28 / "selections"


def x_for(structure):
    xs = x_elements(structure)
    if xs:
        return xs, "fingerprint x_elements"
    els = {e.symbol for e in structure.composition.elements}
    if els & PNICTOGENS:
        return sorted(els & PNICTOGENS), "edit-stage extension: pnictogen"
    if "B" in els:
        return ["B"], "edit-stage extension: boron"
    return [], "none"


def write_sums():
    files = sorted(p for p in P28.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    write_text(P28 / "SHA256SUMS", "".join(f"{sha256(p)}  {p.relative_to(P28).as_posix()}\n" for p in files))
    print("SHA256SUMS", len(files), "files")


def main():
    from ase.io import write
    from pymatgen.io.ase import AseAtomsAdaptor

    ap = argparse.ArgumentParser()
    ap.add_argument("--sums-only", action="store_true")
    args = ap.parse_args()
    if args.sums_only:
        write_sums()
        return

    entries = {}

    def add(key, centre, set_name, label, **extra):
        e = entries.setdefault(key, {"structure": parse_cif(RAW / f"{key}.cif"), "centre": centre, "sets": [],
                                     "labels": [], "extra": {}})
        if e["centre"] != centre:
            raise ValueError(f"{key}: centre {centre} != {e['centre']}")
        if set_name not in e["sets"]:
            e["sets"].append(set_name)
        e["labels"].append(f"{set_name}|{label}")
        e["extra"].update(extra)

    for r in read_csv(SEL / "S28_series.csv"):
        extra = {"family": r["family"], "ln": r["ln"], "tier": r["tier"], "anion": r["anion"],
                 "anion_class": r["anion_class"], "series_yb_valence": r["series_yb_valence"]}
        if r["ln"] == "Yb":
            extra["valence"] = r["series_yb_valence"]
        add(r["cod_id"], r["ln"], "S28_series", r["label"], **extra)
    for r in read_csv(SEL / "S28_YbII.csv"):
        add(r["cod_id"], "Yb", "S28_YbII", r["formula"], valence="II", **{"class": r["class"]})

    fingerprint = set(json.loads((ROOT / "results/fingerprint/inputs/shells.json").read_text(encoding="utf-8")))
    shells, frames = {}, []
    for key, e in entries.items():
        s = e["structure"]
        if not s.is_ordered:
            raise ValueError(f"{key} is not ordered")
        xs, rule = x_for(s)
        pairs = shell_pairs(s, e["centre"], xs) if xs else []
        if not pairs:
            raise ValueError(f"{key}: no centre-X pairs (X = {xs})")
        d, v = mean_d(s, pairs)
        n_centre = sum(site.specie.symbol == e["centre"] for site in s)
        shells[key] = {"sets": e["sets"], "labels": e["labels"], "valence": e["extra"].get("valence"),
                       "formula": s.composition.reduced_formula, "centre": e["centre"], "x": xs, "x_rule": rule,
                       "n_atoms": len(s), "n_centre": n_centre, "cn_mean": len(pairs) / n_centre,
                       "d_exp": d, "vol_per_atom_exp": s.volume / len(s),
                       **{k: val for k, val in e["extra"].items() if k != "valence"},
                       "also_in_task10": key in fingerprint,
                       "pairs": pairs, "ref_vectors": v.round(6).tolist()}
        atoms = AseAtomsAdaptor.get_atoms(s)
        atoms.info = {"key": key}
        frames.append(atoms)
        print(f"{key:10s} {s.composition.reduced_formula:18s} n={len(s):4d} centre={e['centre']} X={','.join(xs)} "
              f"CN={shells[key]['cn_mean']:.2f} d_exp={d:.4f} sets={'+'.join(e['sets'])}", flush=True)
    buf = io.StringIO()
    write(buf, frames, format="extxyz")
    write_text(P28 / "inputs.extxyz", buf.getvalue())
    write_json(P28 / "shells.json", shells)

    fams = {}
    for key, sh in shells.items():
        if "S28_series" in sh["sets"]:
            f = fams.setdefault(sh["family"], {"tier": sh["tier"], "anion": sh["anion"], "anion_class": sh["anion_class"],
                                               "series_yb_valence": sh["series_yb_valence"], "members": {}})
            f["members"][sh["ln"]] = {"key": key, "formula": sh["formula"], "n_atoms": sh["n_atoms"],
                                      "cn_mean": sh["cn_mean"], "d_exp": sh["d_exp"], "x": sh["x"]}
    for f in fams.values():
        f["n_members"] = len(f["members"])
        f["cn_uniform"] = len({round(m["cn_mean"], 6) for m in f["members"].values()}) == 1
    yb2 = {k: {"formula": sh["formula"], "class": sh["class"], "n_atoms": sh["n_atoms"], "cn_mean": sh["cn_mean"],
               "d_exp": sh["d_exp"], "x": sh["x"], "x_rule": sh["x_rule"]}
           for k, sh in shells.items() if "S28_YbII" in sh["sets"]}
    write_json(P28 / "inputs_summary.json", {
        "n_structures": len(frames), "n_atoms_total": sum(len(a) for a in frames),
        "n_atoms_max": max(len(a) for a in frames),
        "sets": {s: sum(s in sh["sets"] for sh in shells.values()) for s in ("S28_series", "S28_YbII")},
        "also_in_task10": sorted(k for k, sh in shells.items() if sh["also_in_task10"]),
        "series": fams, "S28_YbII": yb2}, indent=2)
    write_sums()
    print("structures", len(frames), "| series", len(fams), "| Yb(II)", len(yb2))


if __name__ == "__main__":
    main()
