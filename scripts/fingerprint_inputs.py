"""Build the relaxation inputs and the first-shell pair lists.

Run in the MACE env: envs/mace/.venv/Scripts/python.exe -I scripts/fingerprint_inputs.py

Inputs (read-only): data/processed/selections/{S_exp,S_pair,S_II,S_held_used,S_coord}.csv,
data/raw/cod/<id>.cif, data/processed/mof/S_MOF_<Ln>.cif, data/processed/anchors/*.
Outputs (results/fingerprint/inputs/):
  inputs.extxyz  one frame per unique structure, info["key"] = COD ID or "MOF_<Ln>"
  shells.json    per key: sets, centre element, X elements, first-shell pairs [i, j, n1, n2, n3],
                 d_exp (mean centre-X distance) and volume per atom of the experimental structure
  anchors.json   d_DFT per S_anchor structure, by mapping the anchor onto the COD structure

Definitions (implementation choices):
  * CIFs parsed as in the selection stage: CifParser(occupancy_tolerance=1.01), primitive=False, first block.
  * Centre: the lanthanide of the S_exp family row; Yb for S_pair, S_held, S_coord and Yb rows of
    S_II; Eu for Eu rows of S_II; the MOF's lanthanide for S_MOF. Every site of that element.
  * X ("first-shell anion"): CrystalNN neighbours whose element is in ANIONS; H counts only in a
    compound that contains no element of ANIONS (YbH2).
  * d = mean over all (centre site, X neighbour) pairs of the cell.
"""
import csv
import json
import pathlib
import warnings

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEL = ROOT / "data" / "processed" / "selections"
RAW = ROOT / "data" / "raw" / "cod"
MOF = ROOT / "data" / "processed" / "mof"
ANC = ROOT / "data" / "processed" / "anchors"
OUT = ROOT / "results" / "fingerprint" / "inputs"

ANIONS = {"N", "O", "F", "S", "Cl", "Se", "Br", "Te", "I"}
LANTHANIDES = ["La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]


def read(name):
    with open(SEL / f"{name}.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def parse_cif(path):
    from pymatgen.io.cif import CifParser
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CifParser(str(path), occupancy_tolerance=1.01).parse_structures(primitive=False)[0]


def x_elements(structure):
    els = {e.symbol for e in structure.composition.elements}
    xs = els & ANIONS
    return sorted(xs if xs else ({"H"} & els))


def shell_pairs(structure, centre, xs):
    """First-shell centre-X pairs by CrystalNN on the given (experimental) structure."""
    from pymatgen.analysis.local_env import CrystalNN
    cnn = CrystalNN()
    pairs = []
    for i, site in enumerate(structure):
        if site.specie.symbol != centre:
            continue
        for nn in cnn.get_nn_info(structure, i):
            if nn["site"].specie.symbol in xs:
                img = [int(round(v)) for v in nn["image"]]
                pairs.append([i, int(nn["site_index"])] + img)
    return pairs


def pair_distances(frac, cell, pairs, ref_vectors=None):
    """Distances of pairs [i, j, n1, n2, n3] in a structure with fractional coords frac and cell.

    If ref_vectors (fractional pair vectors of the reference structure) is given, each pair vector
    is shifted by the integer lattice vector that brings it closest to the reference vector; this
    makes the result independent of how atoms were wrapped into the cell.
    """
    p = np.asarray(pairs, dtype=int)
    v = frac[p[:, 1]] + p[:, 2:5] - frac[p[:, 0]]
    if ref_vectors is not None:
        v = v + np.round(ref_vectors - v)
    return np.linalg.norm(v @ np.asarray(cell), axis=1), v


def mean_d(structure, pairs):
    d, v = pair_distances(structure.frac_coords, structure.lattice.matrix, pairs)
    return float(d.mean()), v


def main():
    from pymatgen.io.ase import AseAtomsAdaptor
    from ase.io import write

    OUT.mkdir(parents=True, exist_ok=True)
    entries = {}  # key -> dict(structure, centre, sets, labels)

    def add(key, structure, centre, set_name, label):
        e = entries.setdefault(key, {"structure": structure, "centre": centre, "sets": [], "labels": []})
        if e["centre"] != centre:
            raise ValueError(f"{key}: centre {centre} != {e['centre']}")
        if set_name not in e["sets"]:
            e["sets"].append(set_name)
        e["labels"].append(f"{set_name}|{label}")

    for r in read("S_exp"):
        add(r["cod_id"], parse_cif(RAW / f"{r['cod_id']}.cif"), r["ln"], "S_exp", r["label"])
    for r in read("S_pair"):
        add(r["cod_id"], parse_cif(RAW / f"{r['cod_id']}.cif"), "Yb", "S_pair", r["label"])
    cif_checks = json.loads((SEL / "cif_checks.json").read_text(encoding="utf-8"))
    for r in read("S_II"):
        info = cif_checks.get(r["cod_id"], {})
        if not info.get("parses", True):
            print("S_II skip (no usable CIF, CHANGELOG choice 7):", r["cod_id"], r["formula"])
            continue
        centre = "Yb" if "Yb" in r["formula"].split() else "Eu"
        add(r["cod_id"], parse_cif(RAW / f"{r['cod_id']}.cif"), centre, "S_II", r["label"])
    for r in read("S_held_used"):
        add(r["cod_id"], parse_cif(RAW / f"{r['cod_id']}.cif"), "Yb", "S_held", r["label"])
    for r in read("S_coord"):
        add(r["cod_id"], parse_cif(RAW / f"{r['cod_id']}.cif"), "Yb", "S_coord", r["label"])
    for r in read("S_valence"):
        if r["cod_id"] not in entries:
            raise ValueError(f"S_valence member {r['cod_id']} is in no built set")
        e = entries[r["cod_id"]]
        if "S_valence" not in e["sets"]:
            e["sets"].append("S_valence")
            e["valence"] = r["valence"]
    for p in sorted(MOF.glob("S_MOF_*.cif")):
        ln = p.stem.split("_")[-1]
        add(f"MOF_{ln}", parse_cif(p), ln, "S_MOF", ln)

    shells, frames = {}, []
    for key, e in entries.items():
        s = e["structure"]
        if not s.is_ordered:
            raise ValueError(f"{key} is not ordered")
        xs = x_elements(s)
        pairs = shell_pairs(s, e["centre"], xs)
        if not pairs:
            raise ValueError(f"{key}: no centre-X pairs")
        d, v = mean_d(s, pairs)
        shells[key] = {
            "sets": e["sets"], "labels": e["labels"], "valence": e.get("valence"),
            "formula": s.composition.reduced_formula, "centre": e["centre"], "x": xs,
            "n_atoms": len(s), "n_centre": sum(site.specie.symbol == e["centre"] for site in s),
            "cn_mean": len(pairs) / sum(site.specie.symbol == e["centre"] for site in s),
            "d_exp": d, "vol_per_atom_exp": s.volume / len(s),
            "pairs": pairs, "ref_vectors": v.round(6).tolist(),
        }
        atoms = AseAtomsAdaptor.get_atoms(s)
        atoms.info = {"key": key}
        frames.append(atoms)
        print(f"{key:10s} {s.composition.reduced_formula:22s} n={len(s):4d} centre={e['centre']} "
              f"X={','.join(xs)} CN={shells[key]['cn_mean']:.2f} d_exp={d:.4f} sets={'+'.join(e['sets'])}",
              flush=True)
    write(OUT / "inputs.extxyz", frames, format="extxyz")
    (OUT / "shells.json").write_text(json.dumps(shells, indent=1), encoding="utf-8")

    # S_anchor: map each DFT anchor onto its COD structure and apply the same pairs.
    from pymatgen.analysis.structure_matcher import StructureMatcher
    # Same tolerances as S_anchor (CHANGELOG choice 4); get_s2_like_s1 needs primitive_cell=False and a
    # supercell search, because the anchors are primitive cells and the COD structures conventional.
    sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=False, scale=True,
                          attempt_supercell=True)
    anchors = []
    for a in json.loads((ANC / "S_anchor.json").read_text(encoding="utf-8")):
        sh = shells[a["cod_id"]]
        exp = entries[a["cod_id"]]["structure"]
        for source in ("MP", "Alexandria", "OMat24"):
            info = a.get(source, {})
            row = {"label": a["label"], "set": a["set"], "cod_id": a["cod_id"], "source": source}
            if not info.get("cif"):
                row["status"] = "no anchor"
                anchors.append(row)
                continue
            anc = parse_cif(ANC / info["cif"])
            mapped = sm.get_s2_like_s1(exp, anc)
            if mapped is None:
                row["status"] = "mapping failed"
            else:
                d, _ = pair_distances(mapped.frac_coords, mapped.lattice.matrix, sh["pairs"],
                                      np.asarray(sh["ref_vectors"]))
                row["status"] = "ok"
                row["d_dft"] = float(d.mean())
                row["vol_per_atom_dft"] = anc.volume / len(anc)
            # Cross-check: CrystalNN on the anchor itself.
            cpairs = shell_pairs(anc, sh["centre"], sh["x"])
            row["d_dft_crystalnn"] = mean_d(anc, cpairs)[0] if cpairs else None
            row["id"] = info.get("id")
            anchors.append(row)
            print(f"anchor {a['label']:20s} {source:10s} {row['status']:14s} "
                  f"d={row.get('d_dft', float('nan')):.4f} cnn={row['d_dft_crystalnn']}", flush=True)
    (OUT / "anchors.json").write_text(json.dumps(anchors, indent=1), encoding="utf-8")
    print("structures", len(frames))


if __name__ == "__main__":
    main()
