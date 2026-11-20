"""Build S_probe from MPtrj.

"Structure" follows MPtrj's own unit: one frame (MPtrj counts 1,580,395 structures). Pass 1 streams
MPtrj_2022.9_full.json and counts, per element, the frames that contain it. Pass 2 samples, for every
element with at least 10 such frames, up to 30 of them without replacement: elements in atomic-number
order, candidates sorted by (mp_id, frame_id), one numpy Generator seeded 20261106 shared across
elements. S_probe is the union of the sampled frames. No model is run.

Writes (repository):  data/processed/selections/S_probe_index.csv  (mp_id, frame_id, sampled_for)
                      data/processed/selections/mptrj_element_counts.json  (frames per element)
Writes (external):    <mptrj dir>/S_probe.extxyz  (structure, uncorrected DFT energy, forces, stress
                      as stored in MPtrj, mp_id, frame_id)
"""
import argparse
import collections
import csv
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEL = ROOT / "data" / "processed" / "selections"
SEED = 20261106
MAX_PER_EL = 30
MIN_FRAMES = 10


def stream(path):
    import ijson
    with open(path, "rb") as fh:
        yield from ijson.kvitems(fh, "", use_float=True)


def elements(struct_dict):
    els = set()
    for site in struct_dict["sites"]:
        for sp in site["species"]:
            els.add(sp["element"])
    return els


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mptrj", required=True, help="path to MPtrj_2022.9_full.json")
    a = ap.parse_args()
    src = pathlib.Path(a.mptrj)
    from pymatgen.core import Element

    # Pass 1: element -> frames
    frames_of = collections.defaultdict(list)
    n_frames = 0
    for mp_id, frames in stream(src):
        for frame_id, fr in frames.items():
            n_frames += 1
            for el in elements(fr["structure"]):
                frames_of[el].append((mp_id, frame_id))
        if n_frames % 200000 < len(frames):
            print("pass1 frames", n_frames, flush=True)
    counts = {el: len(v) for el, v in sorted(frames_of.items(), key=lambda kv: Element(kv[0]).Z)}

    # Sampling
    rng = np.random.default_rng(SEED)
    sampled_for = collections.defaultdict(list)
    for el in counts:
        if counts[el] < MIN_FRAMES:
            continue
        cand = sorted(frames_of[el])
        k = min(MAX_PER_EL, len(cand))
        for i in sorted(rng.choice(len(cand), size=k, replace=False)):
            sampled_for[cand[i]].append(el)
    del frames_of

    # Pass 2: write the sampled frames
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    out = src.parent / "S_probe.extxyz"
    written = 0
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for mp_id, frames in stream(src):
            for frame_id, fr in frames.items():
                if (mp_id, frame_id) not in sampled_for:
                    continue
                s = fr["structure"]
                lat = np.array(s["lattice"]["matrix"])
                symbols = [max(site["species"], key=lambda x: x["occu"])["element"] for site in s["sites"]]
                pos = np.array([site["xyz"] for site in s["sites"]])
                at = Atoms(symbols=symbols, positions=pos, cell=lat, pbc=True)
                at.info.update({"mp_id": mp_id, "frame_id": frame_id,
                                "sampled_for": " ".join(sampled_for[(mp_id, frame_id)])})
                at.calc = SinglePointCalculator(at, energy=fr.get("uncorrected_total_energy"),
                                                forces=np.array(fr["force"]))
                at.info["mptrj_stress_kbar"] = " ".join(str(x) for x in np.array(fr["stress"]).ravel())
                write(fh, at, format="extxyz")
                written += 1

    SEL.mkdir(parents=True, exist_ok=True)
    with open(SEL / "S_probe_index.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["mp_id", "frame_id", "sampled_for"])
        for (mp_id, frame_id), els in sorted(sampled_for.items()):
            w.writerow([mp_id, frame_id, " ".join(els)])
    with open(SEL / "mptrj_element_counts.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"n_frames": n_frames, "frames_per_element": counts}, fh, indent=2)
        fh.write("\n")
    print("frames", n_frames, "elements", len(counts),
          "eligible", sum(c >= MIN_FRAMES for c in counts.values()),
          "S_probe frames", len(sampled_for), "written", written, flush=True)


if __name__ == "__main__":
    main()
