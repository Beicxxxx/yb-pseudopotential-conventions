"""Edit-stage blocks D and F: build the reverse set S_rev from MPtrj (Yb-containing frames, `Yb_2` labels).

Mirror of scripts/build_edit_sets.py (S_edit from OMat24), with MPtrj as the source:
- frames: every MPtrj frame that contains Yb (MPtrj unit: one frame of a relaxation trajectory);
- removed before the split: frames whose reduced composition matches an S_exp, S_pair, S_II or S_held compound
  (the same exclusion list and the same composition key as build_edit_sets.py);
- parent structure = the Materials Project id (`mp_id`); split 80/10/10 by parent with the same rule as S_edit:
  sorted unique parents permuted by numpy default_rng(20261106), first 80 % train, next 10 % val, rest test;
- [choice] optional thinning: at most K frames per parent, taken evenly along the trajectory (first and last frame
  always kept), `--max-frames-per-parent K`; K = 0 keeps every frame. MPtrj trajectories hold many nearly identical
  frames, and the full Yb subset is several times larger than S_edit-train.
Labels as stored in MPtrj: `uncorrected_total_energy` (the DFT energy, as in S_probe), forces, stress (kbar, kept
as text, not used in training). No model is run. The energy reference alignment against the base model is the
next step (scripts/edits/prepare_alignment.py).

Usage (MACE env; the scan of the 12 GB JSON file takes several minutes):
  python -I scripts/edits/build_rev_set.py [--mptrj PATH] [--out-dir DIR] [--max-frames-per-parent K]
         [--from-cache] [--limit-parents N]      (--limit-parents: smoke tests only)
Outputs in --out-dir (default results/edits/prep/rev):
  mptrj_yb_all.extxyz        every Yb frame of MPtrj, unfiltered (cache of the scan; --from-cache reuses it)
  S_rev_{train,val,test}.extxyz, S_rev_split.csv, S_rev_summary.json, SHA256SUMS
"""
import argparse
import collections
import csv
import io
import pathlib
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import train_common as tc  # noqa: E402

SEED = tc.FROZEN_SEED
ENERGY_KEYS = ("uncorrected_total_energy", "corrected_total_energy", "energy_per_atom")


def stream(path):
    import ijson
    with open(path, "rb") as fh:
        yield from ijson.kvitems(fh, "", use_float=True)


def frame_to_atoms(mp_id, frame_id, fr):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    s = fr["structure"]
    symbols = [max(site["species"], key=lambda x: x["occu"])["element"] for site in s["sites"]]
    at = Atoms(symbols=symbols, positions=np.array([site["xyz"] for site in s["sites"]]),
               cell=np.array(s["lattice"]["matrix"]), pbc=True)
    at.info.update({"sid": frame_id, "parent_id": mp_id, "subset": "mptrj"})
    for k in ENERGY_KEYS:
        if fr.get(k) is not None:
            at.info[f"mptrj_{k}"] = float(fr[k])
    if fr.get("stress") is not None:
        at.info["mptrj_stress_kbar"] = " ".join(str(x) for x in np.array(fr["stress"]).ravel())
    if fr.get("magmom") is not None and len(fr["magmom"]) == len(at):
        at.arrays["mptrj_magmom"] = np.array(fr["magmom"], float)
    at.calc = SinglePointCalculator(at, energy=float(fr["uncorrected_total_energy"]), forces=np.array(fr["force"]))
    return at


def scan(src, limit_parents=None):
    frames, n_seen, n_parents, t0 = [], 0, 0, time.time()
    for mp_id, trajectory in stream(src):
        hit = False
        for frame_id, fr in trajectory.items():
            n_seen += 1
            if any(sp["element"] == "Yb" for site in fr["structure"]["sites"] for sp in site["species"]):
                frames.append(frame_to_atoms(mp_id, frame_id, fr))
                hit = True
        n_parents += hit
        if n_seen % 200000 < len(trajectory):
            print(f"  scanned {n_seen} frames, {len(frames)} with Yb, {time.time() - t0:.0f} s", flush=True)
        if limit_parents and n_parents >= limit_parents:
            break
    return frames, n_seen


def step_key(frame_id):
    """(calculation index, ionic step) from an MPtrj frame id `<mp_id>-<calc>-<step>`."""
    m = re.search(r"-(\d+)-(\d+)$", frame_id)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def thin(frames_of_parent, k):
    """At most k frames, evenly spaced in trajectory order; the first and the last frame are always kept."""
    fr = sorted(frames_of_parent, key=lambda a: (step_key(a.info["sid"]), a.info["sid"]))
    if not k or len(fr) <= k:
        return fr
    idx = [0] if k == 1 else sorted(set(int(round(x)) for x in np.linspace(0, len(fr) - 1, k)))
    return [fr[i] for i in idx]


def write_extxyz(path, frames):
    from ase.io import write
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for at in frames:
            write(fh, at, format="extxyz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mptrj", default=str(tc.DATA / "mptrj" / "MPtrj_2022.9_full.json"))
    ap.add_argument("--out-dir", default=str(tc.PREP / "rev"))
    ap.add_argument("--max-frames-per-parent", type=int, default=0, help="0 = keep every frame")
    ap.add_argument("--from-cache", action="store_true", help="reuse <out-dir>/mptrj_yb_all.extxyz, no scan")
    ap.add_argument("--limit-parents", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "mptrj_yb_all.extxyz"

    from ase.io import read
    from pymatgen.core import Composition

    import build_edit_sets as bes  # composition key and exclusion list of S_edit

    src = pathlib.Path(args.mptrj)
    if args.from_cache:
        if not cache.exists():
            raise SystemExit(f"{cache} is missing; run without --from-cache")
        frames, n_seen = read(cache, ":"), None
    else:
        if not src.exists():
            raise SystemExit(f"MPtrj file not found: {src} (see data/raw/PROVENANCE.md; pass --mptrj)")
        frames, n_seen = scan(src, args.limit_parents)
        write_extxyz(cache, frames)
        frames = read(cache, ":")  # same objects as a later --from-cache run
    print(f"Yb frames in MPtrj: {len(frames)}", flush=True)

    excl = bes.excluded_formulas()
    kept, removed = collections.defaultdict(list), {}
    for at in frames:
        comp = Composition(at.get_chemical_formula())
        if bes.comp_key(comp) in excl:
            removed[comp.reduced_formula] = removed.get(comp.reduced_formula, 0) + 1
            continue
        kept[str(at.info["parent_id"])].append(at)
    n_after_filter = sum(len(v) for v in kept.values())
    kept = {p: thin(v, args.max_frames_per_parent) for p, v in kept.items()}

    parents = sorted(kept)
    perm = np.random.default_rng(SEED).permutation(len(parents))
    n_tr, n_va = int(round(0.8 * len(parents))), int(round(0.1 * len(parents)))
    split_of = {parents[idx]: "train" if rank < n_tr else "val" if rank < n_tr + n_va else "test"
                for rank, idx in enumerate(perm)}
    by_split = {"train": [], "val": [], "test": []}
    rows = []
    for p in parents:
        for at in kept[p]:
            by_split[split_of[p]].append(at)
            rows.append([at.info["sid"], p, split_of[p]])
    for k, v in by_split.items():
        write_extxyz(out / f"S_rev_{k}.extxyz", v)

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["sid", "parent_id", "split"])
    w.writerows(sorted(rows, key=lambda r: (r[2], r[1], step_key(r[0]), r[0])))
    tc.write_text(out / "S_rev_split.csv", buf.getvalue())

    per_parent = [len(v) for v in kept.values()]
    fmax = np.array([np.linalg.norm(a.get_forces(), axis=1).max() for v in by_split.values() for a in v])
    summary = {
        "source": tc.rel(src) if not args.from_cache else "cache",
        "mptrj_frames_scanned": n_seen, "limit_parents": args.limit_parents,
        "seed": SEED, "energy_label": "uncorrected_total_energy",
        "yb_frames_in_mptrj": len(frames),
        "frames_removed_by_composition": dict(sorted(removed.items())),
        "frames_after_filter": n_after_filter,
        "max_frames_per_parent": args.max_frames_per_parent,
        "frames_after_thinning": int(sum(per_parent)),
        "frames_per_parent_min_median_max": [int(min(per_parent)), float(np.median(per_parent)), int(max(per_parent))],
        "parents": {"total": len(parents), "train": n_tr, "val": n_va, "test": len(parents) - n_tr - n_va},
        "frames": {k: len(v) for k, v in by_split.items()},
        "max_force_norm_eV_A": {"max": float(fmax.max()), "median": float(np.median(fmax)),
                                "q99": float(np.quantile(fmax, 0.99))},
        "atoms_per_frame_min_median_max": [int(min(len(a) for v in by_split.values() for a in v)),
                                           float(np.median([len(a) for v in by_split.values() for a in v])),
                                           int(max(len(a) for v in by_split.values() for a in v))],
    }
    tc.write_json(out / "S_rev_summary.json", summary, indent=2)
    tc.write_text(out / "SHA256SUMS", "".join(
        f"{tc.sha256(out / f'S_rev_{k}.extxyz')}  S_rev_{k}.extxyz\n" for k in ("train", "val", "test")))
    import json
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
