"""Build S_edit (train/val/test) and S_val from the OMat24 Yb frames.

S_edit: every Yb-containing frame of the five near-equilibrium training subsets, extracted by
scripts/omat24_extract_yb.py. Before splitting, frames whose reduced composition matches an S_exp,
S_pair, S_II or S_held compound are removed (composition match; all 55 selected S_held compounds,
decided on 2026-11-07). Split 80/10/10 by OMat24 parent structure (`parent_id`):
the sorted unique parent IDs are permuted by numpy default_rng(20261106); the first 80 % go to
train, the next 10 % to val, the rest to test.
S_val: every Yb-containing frame of the OMat24 validation split (all subsets), no filtering.
No model is run.
The filter covers only the four sets named above. A set selected later is not filtered: two compounds of S28_YbII
(COD 8103564 YbZn2P2, COD 1530563 YbMo6S8) have frames of the same composition in S_edit_train;
scripts/edits/confirm_readout.py lists them (IN_EDIT_DATA) and reports the counts without them.

Writes (external): <omat dir>/sets/S_edit_{train,val,test}.extxyz, <omat dir>/sets/S_val.extxyz
Writes (repository): data/processed/selections/S_edit_split.csv, S_edit_summary.json
"""
import argparse
import csv
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEL = ROOT / "data" / "processed" / "selections"
SEED = 20261106
TRAIN_SUBSETS = ["rattled-relax", "rattled-300", "rattled-300-subsampled", "rattled-500", "rattled-500-subsampled"]


def comp_key(comp):
    """Order- and format-free key of a reduced composition."""
    red = comp.reduced_composition
    return frozenset((el.symbol, round(float(n), 6)) for el, n in red.items())


def excluded_formulas():
    from pymatgen.core import Composition
    out = set()
    for name in ("S_exp", "S_pair", "S_II", "S_held"):
        for r in csv.DictReader(open(SEL / f"{name}.csv", encoding="utf-8")):
            out.add(comp_key(Composition(r["formula"].replace(" ", ""))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--omat", required=True, help="OMat24 data directory (holds yb/ and the count logs)")
    a = ap.parse_args()
    omat = pathlib.Path(a.omat)
    from ase.io import iread, write
    from pymatgen.core import Composition

    counts = json.loads((omat / "yb_counts_train.json").read_text())
    missing = [s for s in TRAIN_SUBSETS if not counts.get(s, {}).get("meta")]
    if missing:
        raise SystemExit(f"training subsets not extracted with metadata: {missing}")

    excl = excluded_formulas()
    frames, removed = [], {}
    for s in TRAIN_SUBSETS:
        for at in iread(str(omat / "yb" / f"train__{s}.extxyz"), index=":"):
            comp = Composition(at.get_chemical_formula())
            red = comp.reduced_formula
            if comp_key(comp) in excl:
                removed[red] = removed.get(red, 0) + 1
                continue
            at.info["omat_subset"] = s
            if not at.info.get("parent_id"):
                raise SystemExit(f"frame without parent_id in {s}: {at.info.get('sid')}")
            frames.append(at)

    parents = sorted({str(at.info["parent_id"]) for at in frames})
    perm = np.random.default_rng(SEED).permutation(len(parents))
    n_tr, n_va = int(round(0.8 * len(parents))), int(round(0.1 * len(parents)))
    split_of = {}
    for rank, idx in enumerate(perm):
        split_of[parents[idx]] = "train" if rank < n_tr else "val" if rank < n_tr + n_va else "test"

    out_dir = omat / "sets"
    out_dir.mkdir(parents=True, exist_ok=True)
    handles = {k: open(out_dir / f"S_edit_{k}.extxyz", "w", encoding="utf-8", newline="\n")
               for k in ("train", "val", "test")}
    rows, n_frames = [], {"train": 0, "val": 0, "test": 0}
    for at in frames:
        sp = split_of[str(at.info["parent_id"])]
        write(handles[sp], at, format="extxyz")
        n_frames[sp] += 1
        rows.append([at.info.get("sid"), at.info["parent_id"], at.info["omat_subset"], sp])
    for h in handles.values():
        h.close()

    val_parents, n_val = set(), 0
    with open(out_dir / "S_val.extxyz", "w", encoding="utf-8", newline="\n") as fh:
        for p in sorted((omat / "yb").glob("val__*.extxyz")):
            if "__anchor_" in p.name or p.stat().st_size == 0:
                continue  # Tm/Lu anchor frames; or a subset without Yb frames
            for at in iread(str(p), index=":"):
                at.info["omat_subset"] = p.stem.split("__", 1)[1]
                write(fh, at, format="extxyz")
                n_val += 1
                val_parents.add(str(at.info.get("parent_id")))

    with open(SEL / "S_edit_split.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["sid", "parent_id", "omat_subset", "split"])
        w.writerows(sorted(rows, key=lambda r: (r[3], str(r[1]), str(r[0]))))
    summary = {
        "seed": SEED,
        "train_subsets": TRAIN_SUBSETS,
        "frames_after_filter": len(frames),
        "frames_removed_by_composition": dict(sorted(removed.items())),
        "parents": {"total": len(parents), "train": n_tr, "val": n_va, "test": len(parents) - n_tr - n_va},
        "frames": n_frames,
        "S_val_frames": n_val,
        "S_val_parents_also_in_S_edit": len(val_parents & set(parents)),
    }
    with open(SEL / "S_edit_summary.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
