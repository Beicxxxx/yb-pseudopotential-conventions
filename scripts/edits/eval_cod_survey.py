"""Edit-stage block G, step 1: survey of the COD for non-oxide Yb compounds (no structure is selected,
no model is run).

Run: envs/mace/.venv/Scripts/python.exe -I scripts/edits/eval_cod_survey.py

For every anion-forming element X of X_LIST the COD is asked for all entries that contain Yb and X
(endpoint, retry, sleep and cache as in scripts/build_cod_sets.py; raw responses are saved unmodified
in data/raw/cod/queries/). Entries with C (organic ligands) or with a non-integer formula (disorder)
or with more than MAX_ELEMENTS elements are left out. Output: data/processed/edits/survey/yb_entries.csv, one row per COD entry, with the
formal Yb oxidation states allowed by charge balance (pymatgen oxi_state_guesses over all listed
oxidation states of the partners, Yb restricted to +2 and +3).
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_common import P28, write_csv
from build_cod_sets import cod, f, passes

X_LIST = ["F", "Cl", "Br", "I", "S", "Se", "Te", "N", "P", "As", "Sb", "Bi", "H", "B"]
MAX_ELEMENTS = 5


def yb_states(formula):
    """Sorted list of the Yb oxidation states (2, 3) for which the formula is charge-balanced."""
    from pymatgen.core import Composition
    try:
        comp = Composition(formula.replace(" ", ""))
    except Exception:
        return None, None
    if any(abs(v - round(v)) > 1e-6 for v in comp.values()):
        return comp, None
    states = []
    for q in (2, 3):
        try:
            g = comp.oxi_state_guesses(oxi_states_override={"Yb": [q]}, max_sites=-1)
        except Exception:
            g = []
        if g:
            states.append(q)
    return comp, states


def main():
    out, seen = [], set()
    for x in X_LIST:
        rows = cod({"el1": "Yb", "el2": x})
        time.sleep(0.5)
        for r in rows:
            if r["file"] in seen:
                continue
            seen.add(r["file"])
            formula = r.get("formula", "").strip("- ")
            symbols = {p.rstrip("0123456789.") for p in formula.split()}
            if "C" in symbols or len(symbols) > MAX_ELEMENTS:
                continue  # before the charge-balance search, which is slow for large organic formulas
            comp, states = yb_states(formula)
            if comp is None or states is None:
                continue
            els = {e.symbol for e in comp.elements}
            R = f(r.get("Robs")) or f(r.get("Rall"))
            out.append({"cod_id": r["file"], "formula": formula, "reduced": comp.reduced_formula,
                        "nel": r.get("nel"), "sg": r.get("sg"), "sgNumber": r.get("sgNumber"),
                        "has_O": "O" in els, "has_H": "H" in els,
                        "yb_states_charge_balance": "/".join(str(s) for s in states),
                        "passes_entry_filter": passes(r), "R": "" if R is None else R,
                        "T": r.get("celltemp") or r.get("diffrtemp") or "",
                        "P_kPa": r.get("cellpressure") or r.get("diffrpressure") or "",
                        "year": r.get("year"), "doi": r.get("doi"), "flags": r.get("flags"),
                        "title": (r.get("title") or "").replace("\n", " ")[:200]})
        print(x, "entries", len(rows), "kept so far", len(out), flush=True)
    out.sort(key=lambda r: (r["reduced"], int(r["cod_id"])))
    write_csv(P28 / "survey" / "yb_entries.csv", out)
    print("rows", len(out))


if __name__ == "__main__":
    main()
