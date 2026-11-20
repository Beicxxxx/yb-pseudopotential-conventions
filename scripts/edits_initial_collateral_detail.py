"""Descriptive read-outs of the initial edits (enter no rule).

Contents: per-frame detail of the HYPOTHESIS-4 collateral read-out; the E_ref Yb-free S_probe rise split into
replay pt-train / pt-valid frames; the YbCl2 (1534244) relaxed cell volume per model; the size of the E_emb and
E_emb_F Yb row updates against the M_MP row norm (for the HYPOTHESIS-5 planted-control strengths).

The frozen rule (scripts/edits_initial_analyse.py) uses the non-Yb force RMSE over all atoms of S_edit-test and S_val.
This script shows how that RMSE change is spread over frames: every frame of both sets contains Yb, so non-Yb
atoms there have Yb neighbours and their forces change under a Yb-only edit.

Usage: envs/mace/.venv/Scripts/python.exe -I scripts/edits_initial_collateral_detail.py
Inputs: results/edits_initial/sp, the replay file in external_data/, E_ref valid indices, relaxations, M_MP weights, train summaries. Output: results/edits_initial/collateral_detail.json.
"""
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SP = ROOT / "results" / "edits_initial" / "sp"
EDITS = ("E_emb", "E_elem", "E_emb_F", "E_ref")
BIG = 50.0  # eV/A; frames whose largest DFT force component exceeds this (rattled frames)

out = {"note": "descriptive only; the HYPOTHESIS-4 verdict uses results/edits_initial/analysis.json", "big_force_eV_A": BIG}
for s in ("S_edit_test", "S_val"):
    lab = dict(np.load(SP / "labels" / f"{s}.npz"))
    nf = len(lab["offsets"]) - 1
    paf = np.repeat(np.arange(nf), np.diff(lab["offsets"]))
    non_yb = lab["Z"] != 70
    has_yb = np.zeros(nf, bool)
    has_yb[paf[~non_yb]] = True
    big = np.array([np.abs(lab["forces"][paf == i]).max() > BIG for i in range(nf)])
    n = np.bincount(paf[non_yb], minlength=nf)
    base = dict(np.load(SP / "mace_mp" / f"{s}.npz"))
    d0 = ((base["forces"] - lab["forces"]) ** 2).sum(1)
    rec = {"n_frames": nf, "n_frames_with_Yb": int(has_yb.sum()), "n_frames_big_force": int(big.sum())}
    keep = non_yb & ~big[paf]
    rmse = lambda d, m: float(np.sqrt(d[m].sum() / m.sum() / 3) * 1000)  # noqa: E731
    for e in EDITS:
        p = dict(np.load(SP / e / f"{s}.npz"))
        assert np.array_equal(p["Z"], lab["Z"])
        d1 = ((p["forces"] - lab["forces"]) ** 2).sum(1)
        ch = np.bincount(paf[non_yb], weights=(d1 - d0)[non_yb], minlength=nf)
        r0 = np.sqrt(np.bincount(paf[non_yb], weights=d0[non_yb], minlength=nf) / np.maximum(n, 1) / 3) * 1000
        r1 = np.sqrt(np.bincount(paf[non_yb], weights=d1[non_yb], minlength=nf) / np.maximum(n, 1) / 3) * 1000
        ok = n > 0
        top = int(np.argmax(ch))
        rec[e] = {
            "rise_all_meV_A": rmse(d1, non_yb) - rmse(d0, non_yb),
            "median_frame_rmse_change_meV_A": float(np.median((r1 - r0)[ok])),
            "frac_frames_worse": float(np.mean((r1 - r0)[ok] > 0)),
            "largest_frame_sse_increase_over_net_sse_change": float(ch[top] / ch.sum()),
            "largest_frame_id": str(lab["ids"][top]),
            "rise_without_big_force_frames_meV_A": rmse(d1, keep) - rmse(d0, keep),
        }
    out[s] = rec
# E_ref collateral on Yb-free S_probe split into the frames E_ref trained on (pt-train) and its held-out
# replay validation frames (pt-valid; MACE's 90/10 split, indices into the replay file).
from ase.io import read  # noqa: E402

G = pathlib.Path("external_data")
replay = read(G / "edits_initial" / "replay.extxyz", ":")
valid = {int(x) for x in (ROOT / "results/edits_initial/E_ref/E_ref_valid_indices_20261106.txt").read_text().split()}
probe_of = [int(a.info["probe_index"]) for a in replay]
lab = dict(np.load(SP / "labels" / "S_probe.npz"))
nf = len(lab["offsets"]) - 1
paf = np.repeat(np.arange(nf), np.diff(lab["offsets"]))
mp, er = dict(np.load(SP / "mace_mp" / "S_probe.npz")), dict(np.load(SP / "E_ref" / "S_probe.npz"))
split = {}
for name, frames in (("pt_train", [p for i, p in enumerate(probe_of) if i not in valid]),
                     ("pt_valid", [p for i, p in enumerate(probe_of) if i in valid]), ("all", probe_of)):
    m = np.isin(paf, frames)
    r = [float(np.sqrt(np.mean((d["forces"][m] - lab["forces"][m]) ** 2)) * 1000) for d in (mp, er)]
    split[name] = {"n_frames": len(frames), "M_MP_meV_A": r[0], "E_ref_meV_A": r[1], "rise_meV_A": r[1] - r[0]}
out["E_ref_S_probe_Ybfree_split"] = split

# Cell volume of YbCl2 (1534244) after relaxation, per model (the E_ref Yb(II) sign rests on it).
vol = {}
for m, d in (("mace_mp", "results/fingerprint/relax/mace_mp"), ("mace_omat", "results/fingerprint/relax/mace_omat"),
             ("E_emb", "results/edits_initial/relax/mace_E_emb"), ("E_elem", "results/edits_initial/relax/mace_E_elem"),
             ("E_ref", "results/edits_initial/relax/mace_E_ref")):
    vol[m] = float(read(ROOT / d / "1534244.extxyz", -1).get_volume())
out["YbCl2_1534244_volume_A3"] = vol

# Size of the real Yb embedding-row edits against the planted-control strengths (fractions of a row norm).
import torch  # noqa: E402

w0 = torch.load(ROOT / "weights" / "mace-mp-0-medium.model", map_location="cpu", weights_only=False)
row0 = w0.node_embedding.linear.weight.detach().double().reshape(-1, 128)[69]  # Yb index 69 (localisation stage)
norms = {"M_MP_Yb_row_norm": float(row0.norm())}
for e in ("E_emb", "E_emb_F"):
    s = json.loads((ROOT / "results/edits_initial/train" / f"{e}_summary.json").read_text())
    u = s["update_norms"]["node_embedding.linear.weight"]
    norms[f"{e}_update_norm"] = u
    norms[f"{e}_update_over_row_norm"] = u / norms["M_MP_Yb_row_norm"]
out["Yb_row_edit_size"] = norms
(ROOT / "results" / "edits_initial" / "collateral_detail.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
