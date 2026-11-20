"""Download the selected COD CIFs (unmodified) and check them.

Reads data/processed/selections/*.csv written by build_cod_sets.py. For every selected COD ID:
download https://www.crystallography.net/cod/<id>.cif to data/raw/cod/<id>.cif (never modified
afterwards), append its SHA-256 to data/raw/cod/SHA256SUMS, and parse it with pymatgen to record
whether it parses, whether every site is fully occupied, and the number of sites.
S_coord: the first 20 candidates (most recent first) whose CIF parses and is fully ordered become
data/processed/selections/S_coord.csv. No model is run.

Since 2026-11-11 the script also downloads the eight COD entries of the Guo 2013 Ln-MOFs
(MOF_COD_IDS; the source files of scripts/clean_mof.py) and records their SHA-256. These entries
are in no selection CSV; they are not parsed here and get no row in cif_checks.json.
"""
import csv
import hashlib
import json
import pathlib
import time
import urllib.request
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEL = ROOT / "data" / "processed" / "selections"
RAW = ROOT / "data" / "raw" / "cod"
# Guo 2013 Ln-MOFs (La, Ce, Pr, Nd, Sm, Eu, Gd, Tb), doi:10.1039/C3CE41370E; read by clean_mof.py
MOF_COD_IDS = (7211160, 7211161, 7211162, 7211163, 7211164, 7211165, 7211166, 7211167)


def fetch(cod_id):
    path = RAW / f"{cod_id}.cif"
    if not path.exists():
        url = f"https://www.crystallography.net/cod/{cod_id}.cif"
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    data = r.read()
                break
            except Exception as e:
                last = e
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"download failed {cod_id}: {last}")
        path.write_bytes(data)
        time.sleep(0.3)
    return path


def check(path):
    from pymatgen.io.cif import CifParser
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            structs = CifParser(str(path), occupancy_tolerance=1.01).parse_structures(primitive=False)
            s = structs[0]
            ordered = s.is_ordered
            return {"parses": True, "ordered": ordered, "n_sites": len(s),
                    "formula": s.composition.reduced_formula}
        except Exception as e:
            return {"parses": False, "ordered": False, "n_sites": 0, "error": f"{type(e).__name__}: {e}"[:200]}


def write_valence(report):
    """S_valence: Yb members of S_exp, S_pair, the Yb compounds of S_II, and S_held (one row per COD ID)."""
    rows, seen = [], set()

    def add(set_name, r, valence):
        if r["cod_id"] in seen:
            return
        seen.add(r["cod_id"])
        info = report.get(r["cod_id"], {})
        if not info.get("parses"):
            return  # no usable structure (YbI2, COD 1010545: no atomic coordinates)
        rows.append({"cod_id": r["cod_id"], "formula": r["formula"], "valence": valence, "from": set_name,
                     "ordered": info.get("ordered"), "n_sites": info.get("n_sites")})

    def read(name):
        return list(csv.DictReader(open(SEL / f"{name}.csv", encoding="utf-8")))

    for r in read("S_exp"):
        if r["ln"] == "Yb":
            add("S_exp", r, "III")
    for r in read("S_pair"):
        add("S_pair", r, r["valence"])
    for r in read("S_II"):
        if "Yb" in r["formula"].split():
            add("S_II", r, r["valence"])
    held_used = [r for r in read("S_held") if report.get(r["cod_id"], {}).get("ordered")]
    with open(SEL / "S_held_used.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(held_used[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(held_used)
    print("S_held used (ordered, decided 2026-11-07)", len(held_used), flush=True)
    for r in held_used:
        add("S_held", r, "III")
    with open(SEL / "S_valence.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    n2 = sum(r["valence"] == "II" for r in rows)
    print("S_valence", len(rows), "Yb(II)", n2, "Yb(III)", len(rows) - n2, flush=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    sums_path = RAW / "SHA256SUMS"
    sums = {}
    if sums_path.exists():
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d, n = line.split(maxsplit=1)
                sums[n.strip()] = d
    report = {}
    for csv_path in sorted(SEL.glob("*.csv")):
        rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
        if csv_path.stem == "S_coord_candidates":
            chosen = []
            for r in rows:
                p = fetch(r["cod_id"])
                info = check(p)
                sums[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
                report[r["cod_id"]] = {"set": "S_coord_candidates", **info}
                if info["parses"] and info["ordered"]:
                    chosen.append(r)
                if len(chosen) == 20:
                    break
            with open(SEL / "S_coord.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
                w.writeheader()
                w.writerows(chosen)
            print("S_coord chosen", len(chosen), flush=True)
            continue
        if csv_path.stem not in ("S_exp", "S_pair", "S_II", "S_held"):
            continue  # derived lists (S_coord, S_valence, S_probe_index)
        for r in rows:
            p = fetch(r["cod_id"])
            sums[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
            report[r["cod_id"]] = {"set": csv_path.stem, "label": r.get("label"), **check(p)}
        print(csv_path.stem, len(rows), flush=True)
    for cod_id in MOF_COD_IDS:  # download and hash only
        p = fetch(cod_id)
        sums[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    print("S_MOF source CIFs", len(MOF_COD_IDS), flush=True)
    write_valence(report)
    with open(sums_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(f"{d}  {n}\n" for n, d in sorted(sums.items()))
    (SEL / "cif_checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    bad = {k: v for k, v in report.items() if not v["parses"] or (v["set"] != "S_coord_candidates" and not v["ordered"])}
    print("CIFs:", len(report), "| not parsing or disordered (outside S_coord):", json.dumps(bad, indent=1)[:2000])


if __name__ == "__main__":
    main()
