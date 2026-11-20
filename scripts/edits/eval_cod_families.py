"""Edit-stage block G, step 2: which non-oxide Yb compounds of the COD have Tm and Lu analogues
(no structure is selected, no model is run).

Run after eval_cod_survey.py:
  envs/mace/.venv/Scripts/python.exe -I scripts/edits/eval_cod_families.py

A candidate series is a formula type (the Yb formula with Yb replaced by Ln) in one space group for
which the COD holds at least one entry that passes the S_exp entry filter (build_cod_sets.passes)
for each of Yb, Tm and Lu. The Tm and Lu entries come from element-pair queries (Ln + X) for the
halogens and chalcogens and from formula queries for the binary pnictides LnX (X = N, P, As, Sb, Bi),
through build_cod_sets.cod (same endpoint, sleep and cache). Entries with C or H are left out.
Output: data/processed/edits/survey/family_candidates.csv (one row per formula type and space group
with a passing Yb entry; columns n_Yb, n_Tm, n_Lu = passing entries).
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_common import P28, read_csv, write_csv  # noqa: E402
from build_cod_sets import cod, f, passes  # noqa: E402

X_PAIR = ["F", "Cl", "Br", "I", "S", "Se", "Te"]
X_BINARY = ["N", "P", "As", "Sb", "Bi"]


def type_key(formula, ln):
    """Formula type: the Hill tokens with the lanthanide symbol replaced by Ln, or None."""
    parts = formula.strip("- ").split()
    out, found = [], False
    for p in parts:
        sym = p.rstrip("0123456789.")
        if sym == ln:
            out.append("Ln" + p[len(sym):])
            found = True
        elif sym in ("C", "H"):
            return None
        else:
            out.append(p)
    return " ".join(sorted(out)) if found else None


def main():
    yb = read_csv(P28 / "survey" / "yb_entries.csv")
    table = {}  # (type, sg) -> {ln: [cod ids passing]}
    for r in yb:
        if r["passes_entry_filter"] != "True" or r["has_H"] == "True":
            continue
        k = type_key(r["formula"], "Yb")
        if k:
            table.setdefault((k, r["sgNumber"]), {}).setdefault("Yb", []).append(r["cod_id"])
    for ln in ("Tm", "Lu"):
        rows, seen = [], set()
        for x in X_PAIR:
            rows += cod({"el1": ln, "el2": x})
            time.sleep(0.5)
        for x in X_BINARY:
            rows += cod({"formula": " ".join(sorted([ln, x]))})
            time.sleep(0.5)
        for r in rows:
            if r["file"] in seen or not passes(r):
                continue
            seen.add(r["file"])
            k = type_key(r.get("formula", ""), ln)
            if k and (k, r.get("sgNumber")) in table:
                table[(k, r.get("sgNumber"))].setdefault(ln, []).append(r["file"])
        print(ln, "entries", len(seen), flush=True)
    yb_by_id = {r["cod_id"]: r for r in yb}
    out = []
    for (k, sg), m in sorted(table.items()):
        first = yb_by_id[m["Yb"][0]]
        out.append({"formula_type": k, "sgNumber": sg, "sg": first["sg"], "has_O": first["has_O"],
                    "yb_states_charge_balance": first["yb_states_charge_balance"],
                    "n_Yb": len(m["Yb"]), "n_Tm": len(m.get("Tm", [])), "n_Lu": len(m.get("Lu", [])),
                    "has_Tm_and_Lu": bool(m.get("Tm")) and bool(m.get("Lu")),
                    "yb_ids": " ".join(m["Yb"]), "tm_ids": " ".join(m.get("Tm", [])),
                    "lu_ids": " ".join(m.get("Lu", []))})
    write_csv(P28 / "survey" / "family_candidates.csv", out)
    good = [r for r in out if r["has_Tm_and_Lu"]]
    print("formula types with a passing Yb entry", len(out), "| with Tm and Lu", len(good))
    for r in good:
        print(f"  {r['formula_type']:28s} sg {r['sgNumber']:>4s} O={r['has_O']} Yb states {r['yb_states_charge_balance']:4s} "
              f"n Yb/Tm/Lu {r['n_Yb']}/{r['n_Tm']}/{r['n_Lu']}")


if __name__ == "__main__":
    main()
