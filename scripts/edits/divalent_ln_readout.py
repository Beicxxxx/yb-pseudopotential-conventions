"""Bond-length error against experiment of every member of the three rock-salt chalcogenide series
(LnS, LnSe, LnTe; COD) in the nine published models of block G, with the divalent members (Sm, Eu, Tm, Yb) apart.

Question: is the Yb(II) shortening of the Yb_3-trained models one case of a general effect of trivalent frozen-4f
pseudopotentials on divalent lanthanides? The POTCARs (pymatgen MPRelaxSet; OMat24 paper, Appendix A): Sm and Tm use Sm_3 and Tm_3 (4f in the
core, trivalent) in MPtrj and in OMat24; Eu uses the plain Eu POTCAR (4f in valence) in both; Yb uses Yb_2 in MPtrj
and Yb_3 in OMat24. Valence of the members (literature, ambient conditions): SmS, SmSe, SmTe, EuS, EuSe, EuTe, TmTe,
YbS, YbSe, YbTe divalent; TmSe intermediate valence; the other members trivalent (metallic). No model is run.

Quantity: d = mean first-shell Ln-X distance of the relaxed structure (pairs of data/processed/edits/shells.json, as
in every read-out of this project); error = d - d_exp. Only converged relaxations enter.
Records: results/edits/eval/relax/<model>/S28_series/<model>.jsonl with <model>/<key>.extxyz beside it.

Usage: envs/mace/.venv/Scripts/python.exe -I scripts/edits/divalent_ln_readout.py
Output: results/edits/divalent_ln_readout.json
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from fingerprint_inputs import pair_distances  # noqa: E402

MODELS = ("mace_mp", "mace_mpa", "mace_omat", "eqv2_mp", "eqv2_omat", "nequix_mp", "nequix_omat",
          "sevennet_l3i5", "sevennet_omat")
MPTRJ_TRAINED = ("mace_mp", "mace_mpa", "eqv2_mp", "nequix_mp", "sevennet_l3i5")
FAMILIES = ("LnS_rocksalt", "LnSe_rocksalt", "LnTe_rocksalt")
DIVALENT = {("Sm", f) for f in FAMILIES} | {("Eu", f) for f in FAMILIES} | {("Yb", f) for f in FAMILIES} \
    | {("Tm", "LnTe_rocksalt")}
INTERMEDIATE = {("Tm", "LnSe_rocksalt")}
POTCAR = {"Sm": "Sm_3 in both (4f in core)", "Tm": "Tm_3 in both (4f in core)",
          "Eu": "Eu in both (4f in valence)", "Yb": "Yb_2 in MPtrj, Yb_3 in OMat24"}


def load(model, keys, shells):
    from ase.io import read
    log = ROOT / "results" / "edits" / "eval" / "relax" / model / "S28_series" / f"{model}.jsonl"
    out = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = str(r["key"])
        xyz = log.parent / model / f"{k}.extxyz"
        if k not in keys or not r.get("converged") or not xyz.exists():
            continue
        a, sh = read(xyz), shells[k]
        d, _ = pair_distances(a.get_scaled_positions(wrap=False), np.asarray(a.cell), sh["pairs"],
                              np.asarray(sh["ref_vectors"]))
        out[k] = float(d.mean())
    return out


def main():
    shells = json.loads((ROOT / "data/processed/edits/shells.json").read_text(encoding="utf-8"))
    keys = {k for k, s in shells.items() if "S28_series" in s["sets"] and s.get("family") in FAMILIES}
    d = {m: load(m, keys, shells) for m in MODELS}
    rows = []
    for k in sorted(keys, key=lambda k: (shells[k]["family"], shells[k]["ln"])):
        s = shells[k]
        cls = "II" if (s["ln"], s["family"]) in DIVALENT else ("intermediate" if (s["ln"], s["family"]) in INTERMEDIATE else "III")
        err = {m: (d[m][k] - s["d_exp"]) if k in d[m] else None for m in MODELS}
        rows.append({"key": k, "formula": s["formula"], "ln": s["ln"], "family": s["family"], "valence": cls,
                     "d_exp": s["d_exp"], "error": err})
    summary = {}
    for ln in ("Sm", "Eu", "Tm", "Yb"):
        sel = [r for r in rows if r["ln"] == ln and r["valence"] == "II"]
        errs = {m: [r["error"][m] for r in sel if r["error"][m] is not None] for m in MODELS}
        allv = [e for m in MODELS for e in errs[m]]
        summary[ln] = {"potcar": POTCAR[ln], "compounds": [r["formula"] for r in sel],
                       "n_values": len(allv), "n_negative": int(sum(e < 0 for e in allv)),
                       "min": min(allv) if allv else None, "max": max(allv) if allv else None,
                       "mean_by_model": {m: (float(np.mean(errs[m])) if errs[m] else None) for m in MODELS},
                       "mean_mptrj_trained": float(np.mean([e for m in MPTRJ_TRAINED for e in errs[m]])),
                       "mean_omat_trained": float(np.mean([e for m in MODELS if m not in MPTRJ_TRAINED for e in errs[m]]))}
    tri = [r["error"][m] for r in rows if r["valence"] == "III" for m in MODELS if r["error"][m] is not None]
    summary["trivalent_members"] = {"n_values": len(tri), "mean": float(np.mean(tri)), "mean_abs": float(np.mean(np.abs(tri))),
                                    "min": min(tri), "max": max(tri)}
    out = {"models": MODELS, "mptrj_trained": MPTRJ_TRAINED, "potcar": POTCAR, "rows": rows, "summary": summary}
    (ROOT / "results" / "edits" / "divalent_ln_readout.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for ln, s in summary.items():
        if ln == "trivalent_members":
            print(f"trivalent members: n {s['n_values']}, mean {s['mean']:+.3f}, mean abs {s['mean_abs']:.3f}, range [{s['min']:+.3f}, {s['max']:+.3f}]")
            continue
        print(f"{ln} ({s['potcar']}) {s['compounds']}: {s['n_negative']}/{s['n_values']} negative, range [{s['min']:+.3f}, {s['max']:+.3f}], "
              f"MPtrj-trained mean {s['mean_mptrj_trained']:+.3f}, OMat24-trained mean {s['mean_omat_trained']:+.3f}")


if __name__ == "__main__":
    main()
