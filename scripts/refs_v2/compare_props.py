"""Compare the equations of state and force constants from the replaced start structures with the first version.

Run: python -I scripts/refs_v2/compare_props.py --run-dir results/refs_v2/<version>
Reads <run-dir>/{eos,fc}/<model>.jsonl (replaced structures) and <run-dir>/{eos,fc}_control/<model>.jsonl (first-version
structures run again); the first version is results/edits/eval/{eos,fc}/<model>/S_exp/<model>.jsonl.
Writes <run-dir>/compare_props.json. Quantities: V0 and B0 of the relaxed Birch-Murnaghan curve, mean on-site force
constant k_on, lowest frequency nu_min at Gamma and the number of imaginary modes. Standard library only.
"""
import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS = ("mace_mp", "mace_mpa", "mace_omat")


def load(path):
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    return {str(r["key"]): r for r in map(json.loads, filter(str.strip, text.splitlines()))}


def values(kind, r):
    if kind == "eos":
        c = r["relaxed"]
        return {"V0": c.get("V0"), "B0_GPa": c.get("B0_GPa"), "fit_ok": c.get("fit_ok"),
                "all_points_converged": c.get("all_points_converged")}
    return {"k_on": r["onsite"]["k_on_mean"], "nu_min": r["gamma"].get("nu_min"),
            "n_imaginary": r["gamma"].get("n_imaginary")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    run = pathlib.Path(ap.parse_args().run_dir)
    v2 = json.loads((ROOT / "data/processed/refs_v2/shells.json").read_text(encoding="utf-8"))
    out = []
    for kind in ("eos", "fc"):
        for m in MODELS:
            old = load(ROOT / f"results/edits/eval/{kind}/{m}/S_exp/{m}.jsonl")
            for part in ("control", "new"):
                for key, r in load(run / (kind + ("_control" if part == "control" else "")) / f"{m}.jsonl").items():
                    k0 = key if part == "control" else v2[key]["replaces"] or v2[key]["sensitivity_for"]
                    a, b = values(kind, old[k0]) if k0 in old else None, values(kind, r)
                    out.append({"kind": kind, "part": part, "model": m, "key": key, "old_key": k0, "old": a, "new": b})
                    num = [q for q in b if a and isinstance(b[q], float) and isinstance(a[q], float)]
                    print(f"{kind:3s} {part:7s} {m:9s} {key:26s} " + " ".join(
                        f"{q} {a[q]:.4f} -> {b[q]:.4f} ({b[q] - a[q]:+.4f})" for q in num)
                        + " " + str({q: b[q] for q in b if q not in num}))
    (run / "compare_props.json").write_bytes((json.dumps(out, indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
