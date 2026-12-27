"""Download OMat24 archives one at a time and keep only Yb-containing frames (selection stage).

For each requested sub-dataset: download the .tar.gz to DATA/<split>/, extract, scan every
ASE-LMDB file, write Yb frames (with DFT energy, forces, stress and metadata) to
DATA/yb/<split>__<subset>.extxyz, record counts, then delete the archive and the extracted
LMDB unless --keep. No model is run. OMat24 is CC BY 4.0.

Each frame keeps the OMat24 row metadata needed downstream: sid, parent_id (S_edit split by
parent structure; S_anchor trajectories), calc_id, task_type, composition_reduced and
energy_corrected_mp2020. Output files are written with LF line endings.
Frames of the Tm and Lu members of the S_exp families (ANCHOR, matched by composition_reduced) go
to DATA/yb/<split>__<subset>__anchor_TmLu.extxyz for S_anchor.

Usage:
    python scripts/omat24_extract_yb.py --split val --subsets all
    python scripts/omat24_extract_yb.py --split train --subsets rattled-relax,rattled-300
"""
import argparse
import json
import pathlib
import re
import shutil
import tarfile
import urllib.request

# Large data lives outside the repository (external_data/). Override with --data.
DATA = pathlib.Path("external_data/omat24")
META = ("sid", "parent_id", "calc_id", "task_type", "composition_reduced", "energy_corrected_mp2020")
BASE = {"train": "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/train/",
        "val": "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241220/omat/val/"}
ALL = ["rattled-1000", "rattled-1000-subsampled", "rattled-500", "rattled-500-subsampled",
       "rattled-300", "rattled-300-subsampled", "aimd-from-PBE-1000-npt", "aimd-from-PBE-1000-nvt",
       "aimd-from-PBE-3000-npt", "aimd-from-PBE-3000-nvt", "rattled-relax"]
YB = 70


ANCHOR = {"Tm2 O3", "Lu2 O3", "Tm1 P1 O4", "Lu1 P1 O4", "Tm1 V1 O4", "Lu1 V1 O4"}


def comp_key(text):
    """Order-free key of an OMat24 composition_reduced string such as 'Ca1 B3 C3'."""
    return frozenset(re.findall(r"([A-Z][a-z]?)(\d+)", (text or "").replace(" ", "")))


ANCHOR_KEYS = {comp_key(c) for c in ANCHOR}


def frame(row, lmdb_path):
    atoms = row.toatoms()
    atoms.info.update({k: v for k, v in (row.key_value_pairs or {}).items()})
    data = row.data or {}
    atoms.info.update({k: data[k] for k in META if k in data and data[k] is not None})
    atoms.info["omat_row_id"] = row.id
    atoms.info["omat_file"] = lmdb_path.name
    return atoms


def scan(lmdb_path, out_handle, anchor_handle):
    from ase.db import connect
    from ase.io import write
    n_all = n_yb = n_anchor = 0
    with connect(str(lmdb_path), type="aselmdb", readonly=True) as db:
        for row in db.select():
            n_all += 1
            nums = row.numbers
            if YB in nums:
                write(out_handle, frame(row, lmdb_path), format="extxyz")
                n_yb += 1
            elif (69 in nums or 71 in nums) and comp_key((row.data or {}).get("composition_reduced")) in ANCHOR_KEYS:
                write(anchor_handle, frame(row, lmdb_path), format="extxyz")
                n_anchor += 1
    return n_all, n_yb, n_anchor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--subsets", default="all")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--redo", action="store_true", help="re-extract subsets already in the count log")
    a = ap.parse_args()
    data_root = pathlib.Path(a.data)
    subsets = ALL if a.subsets == "all" else a.subsets.split(",")
    work = data_root / a.split
    outdir = data_root / "yb"
    work.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = data_root / f"yb_counts_{a.split}.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for s in subsets:
        if s in log and not a.redo and log[s].get("meta"):
            print("skip (done)", s, log[s], flush=True)
            continue
        tgz = work / f"{s}.tar.gz"
        if not tgz.exists():
            print("GET", s, flush=True)
            urllib.request.urlretrieve(BASE[a.split] + f"{s}.tar.gz", tgz.with_suffix(".part"))
            tgz.with_suffix(".part").replace(tgz)
        ex = work / s
        with tarfile.open(tgz) as t:
            t.extractall(ex, filter="data")
        n_all = n_yb = n_anchor = 0
        out = outdir / f"{a.split}__{s}.extxyz"
        anchor_out = outdir / f"{a.split}__{s}__anchor_TmLu.extxyz"
        with open(out, "w", encoding="utf-8", newline="\n") as fh, \
                open(anchor_out, "w", encoding="utf-8", newline="\n") as fa:
            for f in sorted(ex.rglob("*.aselmdb")):
                na, ny, nanc = scan(f, fh, fa)
                n_all += na
                n_yb += ny
                n_anchor += nanc
        log[s] = {"frames": n_all, "yb_frames": n_yb, "anchor_TmLu_frames": n_anchor, "meta": list(META)}
        log_path.write_text(json.dumps(log, indent=2))
        print("done", s, log[s], flush=True)
        if not a.keep:
            shutil.rmtree(ex)
            tgz.unlink()


if __name__ == "__main__":
    main()
