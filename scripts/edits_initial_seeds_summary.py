"""Initial-edit seed replicates: summary over the frozen run (seed 20261106) and the replicate seeds.

Exploratory and descriptive (decided 2026-11-10). No verdict of
the initial edits changes, whatever these numbers show. Fixed before any replicate result exists:
the read-outs below and the reading key of the valence contrast.

Read-outs per seed: rho[E_emb], rho[E_elem] (with per-family values); the HYPOTHESIS-9 ratio rho[E_emb] /
rho[E_elem]; the HYPOTHESIS-4 non-Yb force RMSE rise of E_emb on S_edit_test and S_val; step 4 per edit:
S, r_III, r_II, the seven Yb(II) relative shifts s and the count of Yb(II) compounds with |s| <= 0.2 |S|;
the mean |d - d_exp| per valence class from the central table (descriptive).

Reading key of the contrast "E_emb valence-selective, E_elem rigid" (descriptive, no hypothesis):
- reproduced: in every seed, r_II[E_emb] <= 0.5, r_II[E_elem] >= 0.7, and r_III of both edits in [0.7, 1.3];
- not reproduced: in any seed, r_II[E_emb] >= r_II[E_elem];
- partly reproduced: otherwise.

Usage: envs/mace/.venv/Scripts/python.exe -I scripts/edits_initial_seeds_summary.py [--seeds 20261110,20261111]
Output: results/edits_initial/seeds/summary.json and a printed table.
"""
import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results" / "edits_initial" / "analysis.json"
SEEDS_DIR = ROOT / "results" / "edits_initial" / "seeds"
YB_II = ("YbO", "YbS", "YbSe", "YbTe", "YbCl2", "YbBr2", "YbH2")


def per_seed(a):
    out = {}
    for e in ("E_emb", "E_elem"):
        r = a.get("rho", {}).get(e, {})
        s4 = a.get("step4", {}).get(e, {})
        S = s4.get("S")
        ii = (s4.get("held_II") or {}).get("per_compound") or {}
        out[e] = {
            "rho": r.get("rho"), "rho_per_family": {k: v.get("rho") for k, v in (r.get("per_family") or {}).items()},
            "S": S, "r_III": s4.get("r_III"), "r_II": s4.get("r_II"),
            "Yb_II_s": ii,
            "n_Yb_II_near_zero": (sum(abs(v) <= 0.2 * abs(S) for v in ii.values()) if S else None),
            "framing_flag_two_block": s4.get("framing_flag_two_block"),
        }
    h9, h4 = a.get("HYPOTHESIS_9", {}), a.get("HYPOTHESIS_4", {})
    out["HYPOTHESIS_9_ratio"] = h9.get("ratio")
    out["HYPOTHESIS_4_rise_S_edit_test"] = h4.get("rise_S_edit_test")
    out["HYPOTHESIS_4_rise_S_val"] = h4.get("rise_S_val")
    ct = a.get("central_table_signed_d_minus_exp") or {}
    mae = {}
    for m in ("mace_mp", "mace_omat", "mace_E_emb", "mace_E_elem"):
        for cls, is_ii in (("Yb(II)", True), ("Yb(III)", False)):
            v = [abs(r[m]) for k, r in ct.items() if (k.split()[0] in YB_II) == is_ii and r.get(m) is not None]
            mae.setdefault(m, {})[cls] = {"n": len(v), "mean_abs_A": sum(v) / len(v) if v else None}
    out["mean_abs_d_minus_exp_by_class"] = mae
    return out


def reading(rows):
    def ok(x, lo=None, hi=None):
        return x is not None and (lo is None or x >= lo) and (hi is None or x <= hi)
    if any(r["E_emb"]["r_II"] is None or r["E_elem"]["r_II"] is None for r in rows.values()):
        return "incomplete"
    if any(r["E_emb"]["r_II"] >= r["E_elem"]["r_II"] for r in rows.values()):
        return "not reproduced"
    if all(ok(r["E_emb"]["r_II"], hi=0.5) and ok(r["E_elem"]["r_II"], lo=0.7)
           and ok(r["E_emb"]["r_III"], 0.7, 1.3) and ok(r["E_elem"]["r_III"], 0.7, 1.3) for r in rows.values()):
        return "reproduced"
    return "partly reproduced"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="20261110,20261111")
    args = ap.parse_args()
    rows = {"20261106 (frozen)": per_seed(json.loads(FROZEN.read_text(encoding="utf-8")))}
    for s in args.seeds.split(","):
        p = SEEDS_DIR / f"s{s}" / "analysis.json"
        rows[s] = per_seed(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None
    done = {k: v for k, v in rows.items() if v is not None}
    span = {}
    for key, get in (("rho_E_emb", lambda r: r["E_emb"]["rho"]), ("rho_E_elem", lambda r: r["E_elem"]["rho"]),
                     ("HYPOTHESIS_9_ratio", lambda r: r["HYPOTHESIS_9_ratio"]),
                     ("HYPOTHESIS_4_rise_S_edit_test", lambda r: r["HYPOTHESIS_4_rise_S_edit_test"]),
                     ("HYPOTHESIS_4_rise_S_val", lambda r: r["HYPOTHESIS_4_rise_S_val"]),
                     ("r_III_E_emb", lambda r: r["E_emb"]["r_III"]), ("r_II_E_emb", lambda r: r["E_emb"]["r_II"]),
                     ("r_III_E_elem", lambda r: r["E_elem"]["r_III"]), ("r_II_E_elem", lambda r: r["E_elem"]["r_II"])):
        v = [get(r) for r in done.values() if get(r) is not None]
        span[key] = {"values": v, "min": min(v) if v else None, "max": max(v) if v else None}
    summary = {"note": "exploratory seed replicates; descriptive only; no verdict changes (decided 2026-11-10)",
               "seeds": list(rows), "missing": [k for k, v in rows.items() if v is None],
               "per_seed": rows, "span": span,
               "valence_contrast_reading": reading(done) if len(done) == len(rows) else "incomplete"}
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    (SEEDS_DIR / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for k, v in span.items():
        print(f"{k:32s} " + "  ".join(f"{x:9.4f}" for x in v["values"]))
    print("valence contrast:", summary["valence_contrast_reading"])


if __name__ == "__main__":
    main()
