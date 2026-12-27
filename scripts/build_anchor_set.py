"""Build S_anchor: DFT-relaxed structures per label convention.

Targets: the Yb, Tm and Lu members of S_exp and every S_pair compound (COD IDs from
data/processed/selections/, CIFs from data/raw/cod/). For each target and source, candidates of the
same reduced composition are matched to the COD structure with pymatgen StructureMatcher
(ltol 0.2, stol 0.3, angle_tol 5, primitive cell, volume scaling on), then one is kept:

- MP (Yb: `Yb_2`; Tm, Lu: their MP POTCAR): GGA or GGA+U "Structure Optimization" task documents;
  among matches, the most recently completed task.
- OMat24 (`Yb_3`; Tm, Lu: OMat24 POTCAR): frames of the `rattled-relax` subset (train, then val),
  extracted by scripts/omat24_extract_yb.py; among matches, the frame with the lowest max |F|.
- Alexandria PBE (Yb: plain `Yb`): OPTIMADE entries; among matches, the lowest energy per atom.

S_anchor is descriptive; the choice among several matches is an implementation detail recorded in
the change log. No model is run. Writes data/processed/anchors/S_anchor.json and one CIF per anchor.
Run with the MACE environment's Python (pymatgen, mp-api, ase).
"""
import argparse
import csv
import json
import pathlib
import sys
import urllib.parse
import urllib.request
import warnings

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEL = ROOT / "data" / "processed" / "selections"
COD = ROOT / "data" / "raw" / "cod"
OUT = ROOT / "data" / "processed" / "anchors"
OMAT = pathlib.Path("external_data/omat24")
ALEX = "https://alexandria.icams.rub.de/pbe/v1/structures"


def matcher():
    from pymatgen.analysis.structure_matcher import StructureMatcher
    return StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True,
                            attempt_supercell=False)


def targets():
    rows = []
    for r in csv.DictReader(open(SEL / "S_exp.csv", encoding="utf-8")):
        if r["ln"] in ("Yb", "Tm", "Lu"):
            rows.append(r)
    rows += list(csv.DictReader(open(SEL / "S_pair.csv", encoding="utf-8")))
    return rows


def cod_structure(cod_id):
    from pymatgen.io.cif import CifParser
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CifParser(str(COD / f"{cod_id}.cif"), occupancy_tolerance=1.01).parse_structures(primitive=False)[0]


def mp_candidates(mpr, formula):
    sys.path.insert(0, str(ROOT / "scripts"))
    from pymatgen.core import Structure
    docs = mpr.materials.tasks.search(formula=formula, fields=["task_id", "task_type", "run_type", "input",
                                                               "output", "completed_at"])
    out = []
    for t in docs:
        d = t.model_dump() if hasattr(t, "model_dump") else dict(t)
        tt = getattr(d.get("task_type"), "value", d.get("task_type"))
        rt = str(getattr(d.get("run_type"), "value", d.get("run_type")) or "")
        if tt != "Structure Optimization" or rt not in ("GGA", "GGA+U"):
            continue
        spec = (d.get("input") or {}).get("potcar_spec") or []
        titles = [s.get("titel") or s.get("symbol") for s in spec if isinstance(s, dict)]
        if "Yb" in formula and not any("Yb_2" in (x or "") for x in titles):
            continue  # the MP anchor of a Yb compound is the `Yb_2` convention only
        s = (d.get("output") or {}).get("structure")
        if s is None:
            continue
        s = s if isinstance(s, Structure) else Structure.from_dict(s)
        out.append({"id": str(d["task_id"]), "run_type": rt, "potcar": titles,
                    "completed_at": str(d.get("completed_at") or ""), "structure": s})
    return out


def omat_candidates(formula):
    from ase.io import iread
    from pymatgen.core import Composition
    from pymatgen.io.ase import AseAtomsAdaptor
    want = Composition(formula).reduced_formula
    out = []
    for split in ("train", "val"):
        for name in (f"{split}__rattled-relax.extxyz", f"{split}__rattled-relax__anchor_TmLu.extxyz"):
            path = OMAT / "yb" / name
            if not path.exists() or path.stat().st_size == 0:
                continue  # no frames of this kind in this split
            for i, at in enumerate(iread(str(path), index=":")):
                if Composition(at.get_chemical_formula()).reduced_formula != want:
                    continue
                fmax = float(np.linalg.norm(at.get_forces(), axis=1).max())
                out.append({"id": str(at.info.get("sid", f"{name}#{i}")), "split": split,
                            "parent_id": at.info.get("parent_id"), "max_force": fmax,
                            "structure": AseAtomsAdaptor.get_structure(at)})
    return out


def alex_candidates(formula):
    from pymatgen.core import Composition, Lattice, Structure
    comp = Composition(formula).reduced_composition
    red = "".join(f"{el}{'' if n == 1 else int(n)}" for el, n in sorted(
        ((e.symbol, a) for e, a in comp.items()), key=lambda x: x[0]))
    url = ALEX + "?" + urllib.parse.urlencode({"filter": f'chemical_formula_reduced="{red}"',
                                               "page_limit": 100})
    out = []
    while url:
        with urllib.request.urlopen(url, timeout=120) as r:
            page = json.load(r)
        for e in page["data"]:
            a = e["attributes"]
            s = Structure(Lattice(a["lattice_vectors"]), a["species_at_sites"], a["cartesian_site_positions"],
                          coords_are_cartesian=True)
            out.append({"id": e["id"], "energy_per_atom": a["_alexandria_energy"] / a["nsites"],
                        "xc": a.get("_alexandria_xc_functional"), "structure": s})
        url = (page.get("links") or {}).get("next")
        if isinstance(url, dict):
            url = url.get("href")
    return out


def pick(cands, ref, key, reverse=False):
    sm = matcher()
    hits = [c for c in cands if sm.fit(ref, c["structure"])]
    if not hits:
        return None, len(cands), 0
    return sorted(hits, key=key, reverse=reverse)[0], len(cands), len(hits)


def main():
    global OMAT
    ap = argparse.ArgumentParser()
    ap.add_argument("--omat", default=str(OMAT))
    ap.add_argument("--skip-omat", action="store_true")
    a = ap.parse_args()
    OMAT = pathlib.Path(a.omat)
    from mp_api.client import MPRester
    from pymatgen.io.cif import CifWriter
    sys.path.insert(0, str(ROOT / "scripts"))
    from mp_yb_check import api_key
    OUT.mkdir(parents=True, exist_ok=True)
    report = []
    with MPRester(api_key(), mute_progress_bars=True) as mpr:
        for t in targets():
            ref = cod_structure(t["cod_id"])
            formula = ref.composition.reduced_formula
            entry = {"label": t["label"], "set": t["set"], "cod_id": t["cod_id"], "formula": formula}
            sources = {
                "MP": (lambda: mp_candidates(mpr, formula), lambda c: c["completed_at"], True),
                "Alexandria": (lambda: alex_candidates(formula), lambda c: c["energy_per_atom"], False),
            }
            if not a.skip_omat:
                sources["OMat24"] = (lambda: omat_candidates(formula), lambda c: c["max_force"], False)
            for src, (get, key, rev) in sources.items():
                best, n_c, n_m = pick(get(), ref, key, rev)
                rec = {"n_candidates": n_c, "n_matched": n_m}
                if best:
                    fname = f"{t['label'].replace(':', '__').replace('(', '').replace(')', '')}__{src}.cif"
                    with open(OUT / fname, "w", encoding="utf-8", newline="\n") as fh:
                        fh.write(str(CifWriter(best["structure"])))
                    rec.update({k: v for k, v in best.items() if k != "structure"}, cif=fname)
                entry[src] = rec
                print(t["label"], src, n_c, n_m, rec.get("id"), flush=True)
            report.append(entry)
    with open(OUT / "S_anchor.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2, default=str)
        fh.write("\n")


if __name__ == "__main__":
    main()
