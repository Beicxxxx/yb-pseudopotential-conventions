"""Read-outs quoted in Results 2.5 and 2.8, recomputed from stored files.

1. Unsigned removed fraction of the row edit E_emb: 1 - sum|Delta_edit| / sum(Delta_parent) over the three oxide series.
2. Per-run force RMSE of fine-tuning: Yb atoms (S_edit test, S_val), Yb-free S_probe frames, and the 257 replay
   validation frames of E_ref (the valid-index file counts Yb-free S_probe frames in order; the M_MP value on this subset
   reproduces results/edits_initial/collateral_detail.json).
3. Change of the non-Yb force RMSE of E_emb by anion class, all five runs (class rule of the SI).

Usage: python -I scripts/edits/force_and_rho_readouts.py OUT.json
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
T12, T28 = ROOT / "results/edits_initial", ROOT / "results/edits"
CLASSES = [("fluoride", {9}), ("oxide", {8}), ("chloride/bromide/iodide", {17, 35, 53}),
           ("sulfide/selenide/telluride", {16, 34, 52}), ("pnictide", {7, 15, 33, 51, 83}), ("hydride", {1})]
EMB = {"20261106": T12 / "sp/E_emb", "20261110": T12 / "seeds/s20261110/sp/E_emb",
       "20261111": T12 / "seeds/s20261111/sp/E_emb", "20261112": T28 / "E_emb/s20261112/sp/E_emb",
       "20261113": T28 / "E_emb/s20261113/sp/E_emb"}
FT = {"FT_naive/20261106": T28 / "FT_naive/s20261106/sp/FT_naive", "FT_naive/20261110": T28 / "FT_naive/s20261110/sp/FT_naive",
      "FT_naive/20261111": T28 / "FT_naive/s20261111/sp/FT_naive",
      "FT_naive_lr1e-04/20261106": T28 / "FT_naive_lr1e-04/s20261106/sp/FT_naive_lr1e-04", "E_ref/20261106": T12 / "sp/E_ref"}


def load(p):
    return dict(np.load(p))


def rmse(f, lab, m):
    return float(np.sqrt(np.mean((f["forces"][m] - lab["forces"][m]) ** 2)) * 1000)


def main(out):
    lab = {s: load(T12 / f"sp/labels/{s}.npz") for s in ("S_edit_test", "S_val", "S_probe")}
    par = {s: load(T12 / f"sp/mace_mp/{s}.npz") for s in lab}
    frame = {s: np.repeat(np.arange(len(v["offsets"]) - 1), np.diff(v["offsets"])) for s, v in lab.items()}
    res = {}

    base = json.loads((T12 / "seeds/s20261110/analysis.json").read_text())["rho"]["E_emb"]["per_family"]
    d0 = {k: v["Delta_Yb_MP"] for k, v in base.items()}
    runs = json.loads((T28 / "analysis.json").read_text())["runs"]
    rho = {}
    for r in runs:
        if r["parent"] == "mace_mp" and r["variant"] == "E_emb" and "hw2" not in r["seed"]:
            left = {k: d0[k] * (1 - x) for k, x in r["efficacy"]["per_family"].items()}
            rho[r["seed"].lstrip("s")] = {"residual_A": left, "signed": 1 - sum(left.values()) / sum(d0.values()),
                                          "unsigned": 1 - sum(map(abs, left.values())) / sum(d0.values())}
    assert set(rho) == set(EMB)
    res["rho_E_emb"] = {"runs": rho} | {k: {"mean": float(np.mean(v)), "min": min(v), "max": max(v)} for k in
                                         ("signed", "unsigned") for v in [[x[k] for x in rho.values()]]}

    s = "S_probe"
    n = len(lab[s]["offsets"]) - 1
    has_yb = np.zeros(n, bool)
    has_yb[frame[s][lab[s]["Z"] == 70]] = True
    free = np.where(~has_yb)[0]
    valid = free[[int(x) for x in (T12 / "E_ref/E_ref_valid_indices_20261106.txt").read_text().split()]]
    ref = json.loads((T12 / "collateral_detail.json").read_text())["E_ref_S_probe_Ybfree_split"]
    m_all, m_val = np.isin(frame[s], free), np.isin(frame[s], valid)
    assert (len(free), len(valid)) == (2573, 257)
    assert abs(rmse(par[s], lab[s], m_val) - ref["pt_valid"]["M_MP_meV_A"]) < 1e-3
    tab = {}
    for k, d in {"M_MP": T12 / "sp/mace_mp", **FT}.items():
        p = load(d / "S_probe.npz")
        tab[k] = {f"Yb_{q}": rmse(load(d / f"{q}.npz"), lab[q], lab[q]["Z"] == 70) for q in ("S_edit_test", "S_val")}
        tab[k] |= {"Ybfree_rise_2573": rmse(p, lab[s], m_all) - rmse(par[s], lab[s], m_all),
                   "Ybfree_rise_257": rmse(p, lab[s], m_val) - rmse(par[s], lab[s], m_val)}
    res["force_rmse_meV_A"] = tab

    res["anion_class_E_emb_meV_A"] = {}
    for q in ("S_edit_test", "S_val"):
        o, z = lab[q]["offsets"], lab[q]["Z"]
        cls = np.array([next((c for c, e in CLASSES if set(z[a:b].tolist()) & e), "intermetallic/other")
                        for a, b in zip(o[:-1], o[1:])])[frame[q]]
        f = {k: load(d / f"{q}.npz") for k, d in EMB.items()}
        res["anion_class_E_emb_meV_A"][q] = {
            c: {"parent": rmse(par[q], lab[q], m), "change": {k: rmse(v, lab[q], m) - rmse(par[q], lab[q], m) for k, v in f.items()}}
            for c in sorted(set(cls)) for m in [(cls == c) & (z != 70)]}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]).resolve())
