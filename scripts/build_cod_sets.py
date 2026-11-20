"""Select COD entries for S_exp, S_pair, S_II, S_held and S_coord.

Implements the frozen selection rules; no model is run. Writes one CSV per set to
data/processed/selections/ and downloads the selected CIFs (unmodified) to data/raw/cod/.
Run with the MACE environment's Python (needs pymatgen, mp-api).

Entry filter (all sets): no reported non-ambient temperature (283-303 K allowed) or pressure
(<= 110 kPa), and no reported R above 0.07 (a missing R does not exclude). Choice among passing
entries: prefer entries that report R, then the most recent year, then the highest COD ID.
"""
import csv
import io
import json
import pathlib
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEL = ROOT / "data" / "processed" / "selections"
RAW = ROOT / "data" / "raw" / "cod"
LN = ["La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]  # no Pm in COD
FAMILIES = {  # S_exp: family -> (Hill template, space-group number)
    "Ln2O3_C-type": ("{ln}2 O3", 206),
    "LnPO4_xenotime": ("{ln} O4 P", 141),
    "LnVO4_zircon": ("{ln} O4 V", 141),
}
PAIRS = {  # S_pair: anion -> ((formula, sg or None), (formula, sg or None))
    "O": (("O Yb", 225), ("O3 Yb2", 206)),
    "S": (("S Yb", 225), ("S3 Yb2", None)),
    "Se": (("Se Yb", 225), ("Se3 Yb2", None)),
}
S_II = ["Te Yb", "Cl2 Yb", "Br2 Yb", "I2 Yb", "H2 Yb", "Eu O", "Eu S", "Eu F2"]
S_II_YB3 = ["F3 Yb"]


QCACHE = RAW / "queries"  # raw COD query responses, saved unmodified (provenance and resumable reruns)


def cod(params):
    query = urllib.parse.urlencode({**params, "format": "csv"})
    cache = QCACHE / (query.replace("&", "__").replace("=", "-").replace("+", "_").replace("%", "") + ".csv")
    if cache.exists():
        text = cache.read_text(encoding="utf-8")
    else:
        url = "https://www.crystallography.net/cod/result?" + query
        for attempt in range(8):
            try:
                with urllib.request.urlopen(url, timeout=300) as r:
                    data = r.read()
                break
            except Exception as e:  # COD sometimes drops connections; retry, then fail loudly
                last = e
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"COD query failed: {params}: {last}")
        QCACHE.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
        text = data.decode("utf-8", "replace")
    lines = [l for l in text.splitlines() if not l.startswith("#")]
    return list(csv.DictReader(io.StringIO("\n".join(lines))))


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def passes(r):
    t = f(r.get("celltemp")) or f(r.get("diffrtemp"))
    p = f(r.get("cellpressure")) or f(r.get("diffrpressure"))
    R = f(r.get("Robs")) or f(r.get("Rall"))
    return (t is None or 283 <= t <= 303) and (p is None or p <= 110) and (R is None or R <= 0.07)


def rank_key(r):
    R = f(r.get("Robs")) or f(r.get("Rall"))
    return (R is not None, f(r.get("year")) or 0, int(r["file"]))


def choose(rows):
    ok = [r for r in rows if passes(r)]
    return max(ok, key=rank_key) if ok else None


def hill(template, ln=None):
    parts = (template.format(ln=ln) if ln else template).split()
    sym = {p: p.rstrip("0123456789") for p in parts}
    key = (lambda p: (0 if sym[p] == "C" else 1 if sym[p] == "H" else 2, sym[p])) if "C" in sym.values() else (lambda p: sym[p])
    return " ".join(sorted(parts, key=key))


def by_formula(formula, sg=None):
    rows = cod({"formula": formula})
    return [r for r in rows if sg is None or f(r.get("sgNumber")) == sg]


def row_out(set_name, label, r, **extra):
    R = f(r.get("Robs")) or f(r.get("Rall"))
    return {"set": set_name, "label": label, "cod_id": r["file"], "formula": r.get("formula", "").strip("- "),
            "sg": r.get("sg"), "sgNumber": r.get("sgNumber"), "R": "" if R is None else R,
            "T": r.get("celltemp") or r.get("diffrtemp") or "", "year": r.get("year"), "doi": r.get("doi"), **extra}


def write_set(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(SEL / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    SEL.mkdir(parents=True, exist_ok=True)
    out = {}

    # S_exp
    rows_exp = []
    for fam, (tmpl, sg) in FAMILIES.items():
        picked = {}
        for ln in LN:
            r = choose(by_formula(hill(tmpl, ln), sg))
            if r:
                picked[ln] = r
            time.sleep(0.5)
        qualifies = all(x in picked for x in ("Yb", "Tm", "Lu")) and len(picked) >= 5
        for ln, r in picked.items():
            rows_exp.append(row_out("S_exp", f"{fam}:{ln}", r, family=fam, ln=ln, family_qualifies=qualifies))
        print("S_exp", fam, "lanthanides", len(picked), "qualifies", qualifies, flush=True)
    out["S_exp"] = [r for r in rows_exp if r["family_qualifies"]]
    write_set("S_exp", out["S_exp"])

    # S_pair
    rows_pair = []
    for an, members in PAIRS.items():
        for valence, (formula, sg) in zip(("II", "III"), members):
            r = choose(by_formula(formula, sg))
            if r:
                rows_pair.append(row_out("S_pair", f"{an}:Yb({valence})", r, anion=an, valence=valence))
            print("S_pair", an, valence, r["file"] if r else "NONE", flush=True)
            time.sleep(0.5)
    out["S_pair"] = rows_pair
    write_set("S_pair", rows_pair)

    # S_II (descriptive)
    rows_ii = []
    for formula, valence in [(x, "II") for x in S_II] + [(x, "III") for x in S_II_YB3]:
        r = choose(by_formula(formula))
        if r:
            rows_ii.append(row_out("S_II", formula, r, valence=valence))
        print("S_II", formula, r["file"] if r else "NONE", flush=True)
        time.sleep(0.5)
    out["S_II"] = rows_ii
    write_set("S_II", rows_ii)

    used = {r["formula"] for s in out.values() for r in s}

    # S_held: Yb(III) oxides, fluorides, phosphates absent from MP by composition
    from pymatgen.core import Composition
    cand = {}
    for anion in ("O", "F"):
        for r in cod({"el1": "Yb", "el2": anion}):
            try:
                comp = Composition(r.get("formula", "").strip("- ").replace(" ", ""))
            except Exception:
                continue
            if any(abs(v - round(v)) > 1e-6 for v in comp.values()):
                continue  # non-integer (disordered) formula: no single valence assignment
            els = {e.symbol for e in comp.elements}
            if els & {"C", "H", "N", "S", "Se", "Te", "Cl", "Br", "I"}:
                continue
            if not els <= ({"Yb", "O", "F", "P"} | {e for e in els if Composition(e).elements[0].is_metal}):
                continue
            try:
                guesses = comp.oxi_state_guesses(max_sites=-1)
            except Exception:
                continue
            if not guesses or guesses[0].get("Yb", 0) != 3:
                continue
            red = comp.reduced_formula
            if not passes(r):
                continue
            if red not in cand or rank_key(r) > rank_key(cand[red]):
                cand[red] = r
        time.sleep(0.5)
    excluded = {Composition(x.replace(" ", "")).reduced_formula for x in used}
    cand = {k: v for k, v in cand.items() if k not in excluded}
    from mp_api.client import MPRester
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from mp_yb_check import api_key
    in_mp = set()
    with MPRester(api_key(), mute_progress_bars=True) as mpr:
        names = sorted(cand)
        for i in range(0, len(names), 50):
            docs = mpr.materials.summary.search(formula=names[i:i + 50], fields=["formula_pretty"])
            in_mp |= {Composition(d.formula_pretty).reduced_formula for d in docs}
    out["S_held"] = [row_out("S_held", k, v) for k, v in sorted(cand.items()) if k not in in_mp]
    print("S_held candidates", len(cand), "absent from MP", len(out["S_held"]), flush=True)

    # S_coord candidates (ordering is checked after the CIF download)
    rows = cod({"el1": "Yb", "el2": "C", "el3": "O"})
    coord = []
    for r in rows:
        nel = f(r.get("nel")) or 99
        R = f(r.get("Robs")) or f(r.get("Rall"))
        t = f(r.get("celltemp")) or f(r.get("diffrtemp"))
        cell = r.get("cellformula", "").strip("- ")
        try:
            natoms = sum(Composition(cell.replace(" ", "")).values()) if cell else 9999
        except Exception:
            natoms = 9999
        if nel <= 5 and natoms <= 300 and R is not None and R <= 0.07 and t is not None and 283 <= t <= 303 and passes(r):
            coord.append((rank_key(r), r, natoms))
    coord.sort(key=lambda x: (f(x[1].get("year")) or 0, int(x[1]["file"])), reverse=True)
    out["S_coord_candidates"] = [row_out("S_coord", r.get("formula", "").strip("- "), r, cell_atoms=int(n)) for _, r, n in coord[:60]]
    print("S_coord candidates", len(coord), flush=True)

    for name, rows in out.items():
        write_set(name, rows)
    (SEL / "summary.json").write_text(json.dumps({k: len(v) for k, v in out.items()}, indent=2) + "\n",
                                      encoding="utf-8", newline="\n")
    print(json.dumps({k: len(v) for k, v in out.items()}))


if __name__ == "__main__":
    main()
