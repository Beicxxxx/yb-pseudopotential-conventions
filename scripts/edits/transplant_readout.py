"""Read-out of the models written by scripts/edits/transplant_row.py (results/edits/transplant/).

Each model is a recipient parent with the edited Yb embedding row of the other MACE parent (`row`) or with the
donor's update added to its own row (`delta`). The parent of the read-out is the recipient. Quantities: efficacy
(rho of scripts/edits/analyse_variants.py) and the per-compound summaries of scripts/edits/compound_readout.py
for the classes S_exp, III and II. A Yb structure without a converged record of the model is excluded, never
filled from the parent; the count of such structures is reported.

Usage: envs/mace/.venv/Scripts/python.exe -I scripts/edits/transplant_readout.py [--out results/edits/transplant_readout.json]
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "edits"))
import analyse_variants as av  # noqa: E402
import compound_readout as cr  # noqa: E402
import fingerprint_analyse as t10  # noqa: E402
import edits_initial_analyse as t12  # noqa: E402

RECIPIENT = {"mp_to_mpa": av.MPA, "mpa_to_mp": av.MP}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(av.R28 / "transplant_readout.json"))
    args = ap.parse_args()
    shells, res = t10.load()
    counts = json.loads((ROOT / "data/processed/selections/mptrj_element_counts.json").read_text(encoding="utf-8"))["frames_per_element"]
    exp_yb, held_iii, yb_ii = t12.yb_classes(shells)
    classes = {"S_exp": exp_yb, "III": held_iii, "II": yb_ii}
    base = av.R28 / "transplant"
    out = {"criteria": {"TOL_A": cr.TOL_A, "T_TRANSFER": cr.T_TRANSFER, "T_OVERSHOOT": cr.T_OVERSHOOT}, "models": {}}
    for log in sorted((base / "relax").glob("mace_*.jsonl")):
        name = log.stem
        label = name[len("mace_"):]
        parent = RECIPIENT[label.rsplit("_", 1)[0]]
        ref = cr.REF_OF[parent]
        res[name], n_own, missing_yb = av.load_run(base, name, shells, res, parent)
        n_conv = sum(bool(r.get("converged")) for r in res[name].values() if not r.get("from_parent"))
        row = {"parent": parent, "ref": ref, "n_own_records": n_own, "n_own_converged": n_conv,
               "yb_structures_without_record": missing_yb, "efficacy": av.efficacy(shells, res, name, parent, counts),
               "compounds": {}, "summary": {}}
        for cls, keys in classes.items():
            rows = {k: cr.compound_row(shells, res, k, name, parent, ref) for k in keys if k not in cr.BAD_KEYS}
            used = [r for r in rows.values() if "excluded" not in r]
            row["compounds"][cls] = rows
            row["summary"][cls] = {"n_total": len(rows), **cr.summarise(used)}
            # structures of the class that the model did not relax to convergence: excluded above, so the MAE of a
            # model that breaks structures is a lower bound
            row["summary"][cls]["n_not_converged"] = sum(
                1 for k in rows if k in res[name] and not res[name][k].get("from_parent") and not res[name][k].get("converged"))
        out["models"][label] = row
        del res[name]
    # the same compounds for every model: per recipient and over the four models
    groups = {"all_models": list(out["models"])}
    for label, row in out["models"].items():
        groups.setdefault(f"recipient_{row['parent']}", []).append(label)
    out["common"] = {}
    for g, labels in groups.items():
        out["common"][g] = {}
        for cls in classes:
            ks = sorted(k for k in out["models"][labels[0]]["compounds"][cls]
                        if all("excluded" not in out["models"][m]["compounds"][cls][k] for m in labels))
            out["common"][g][cls] = {"keys": ks, **{m: cr.summarise([out["models"][m]["compounds"][cls][k] for k in ks])
                                                    for m in labels}}
    pathlib.Path(args.out).write_text(json.dumps(t12.no_nan(out), indent=1, default=float), encoding="utf-8")
    for label, row in out["models"].items():
        e = row["efficacy"]
        print(f"{label:16s} parent {row['parent']:9s} converged {row['n_own_converged']}/{row['n_own_records']} "
              f"rho {e.get('rho', e.get('status'))} per family {e.get('per_family_range')}")
        for cls in classes:
            s = row["summary"][cls]
            if not s.get("n"):
                print(f"    {cls:5s} n 0/{s['n_total']}")
                continue
            print(f"    {cls:5s} n {s['n']}/{s['n_total']} MAE {s['mae_parent']:.3f}->{s['mae_edit']:.3f} "
                  f"displacement mean {s['displacement_mean']:+.3f} [{s['displacement_min']:+.3f}, {s['displacement_max']:+.3f}] "
                  f"in place {s['n_in_place_by_tol'][f'{cr.TOL_A:g}']} reorganised {s['n_shell_reorganised']} "
                  f"not converged {s['n_not_converged']}")
    for g, d in out["common"].items():
        for cls in ("III", "II"):
            print(f"common {g:22s} {cls:3s} n {len(d[cls]['keys'])}: " + "  ".join(
                f"{m} {s['mae_parent']:.3f}->{s['mae_edit']:.3f}" for m, s in d[cls].items() if m != "keys" and s.get("n")))


if __name__ == "__main__":
    main()
