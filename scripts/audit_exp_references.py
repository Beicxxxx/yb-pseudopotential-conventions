"""Audit the experimental reference entries against Supplementary Information, 'Replaced experimental structures'.

Reads the COD files in data/raw/cod/ (read-only) and the selection tables, runs no model and
changes no selection. For every entry in use it reports

  validity tests (rule section 3; the only grounds for exclusion or replacement)
    a_shared     all free fractional coordinates equal, digit for digit, those of an entry of
                 another compound from the same publication
    b_nocoords   no atomic coordinates
    c_identity   the mineral name names another element than the formula holds
  review flags (rule section 4; they trigger a look at the primary source, nothing more)
    two_decimals every free coordinate has two decimals or fewer
    compilation  compilation source and free positional parameters
    old_noR      no R factor, year before 1970, free positional parameters
    trend        S_exp series only: screening distance more than TREND_TOL from the Theil-Sen line
                 (median pairwise slope), against atomic number, of the other members that pass
                 the validity tests

The screening distance is the mean of the N shortest Ln-O distances (N = 6 in C-type Ln2O3, 8 in
xenotime and zircon). It serves the trend flag only; the distance d of the paper is defined with
CrystalNN (scripts/fingerprint_inputs.py) and is not recomputed here.

Usage:  python scripts/audit_exp_references.py OUTDIR
Writes OUTDIR/audit.csv, OUTDIR/audit.json and OUTDIR/summary.txt.
"""
import csv
import json
import pathlib
import re
import sys
import warnings
from collections import defaultdict

import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "cod"
SEL = ROOT / "data" / "processed" / "selections"
SEL28 = ROOT / "data" / "processed" / "edits" / "selections"
TREND_TOL = 0.05  # angstrom
SERIES_CN = {"Ln2O3_C-type": 6, "LnPO4_xenotime": 8, "LnVO4_zircon": 8}
Z = {s: 57 + i for i, s in enumerate(
    "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu".split())}
ELEMENT = re.compile(r"[A-Z][a-z]?")
SPECIAL = (0.0, 0.125, 1 / 6, 0.25, 1 / 3, 0.375, 0.5, 0.625, 2 / 3, 0.75, 5 / 6, 0.875, 1.0)


def strip_su(value):
    """Drop a standard uncertainty in brackets: 0.1234(5) -> 0.1234."""
    return re.sub(r"\(.*?\)", "", value or "")


def is_special(value):
    try:
        x = float(strip_su(value))
    except ValueError:
        return True  # '?' or '.': no coordinate
    return any(abs(x - s) < 2e-4 for s in SPECIAL)


def decimals(value):
    value = strip_su(value)
    return len(value.split(".")[1]) if "." in value else 0


def read_cif(path):
    """Minimal CIF reader: single-value tags and loops, as strings."""
    lines = path.read_text(errors="replace").split("\n")
    tags, loops, i = {}, [], 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("loop_"):
            i += 1
            heads = []
            while i < len(lines) and lines[i].strip().startswith("_"):
                heads.append(lines[i].strip().split()[0])
                i += 1
            rows = []
            while i < len(lines):
                s = lines[i].strip()
                if not s or s[0] in "_#" or s.startswith(("loop_", "data_")):
                    break
                if s.startswith(";"):
                    buf = [s[1:]]
                    i += 1
                    while i < len(lines) and not lines[i].startswith(";"):
                        buf.append(lines[i])
                        i += 1
                    rows.append(["\n".join(buf)])
                    i += 1
                    continue
                rows.append(re.findall(r"'[^']*'|\"[^\"]*\"|\S+", s))
                i += 1
            loops.append((heads, rows))
            continue
        if line.startswith("_"):
            parts = line.split(None, 1)
            if len(parts) == 2:
                tags[parts[0]] = parts[1].strip().strip("'\"")
            else:
                j = i + 1
                if j < len(lines) and lines[j].startswith(";"):
                    buf = [lines[j][1:]]
                    j += 1
                    while j < len(lines) and not lines[j].startswith(";"):
                        buf.append(lines[j])
                        j += 1
                    tags[parts[0]] = " ".join(x.strip() for x in buf).strip()
                    i = j
                elif j < len(lines):
                    tags[parts[0]] = lines[j].strip().strip("'\"")
                    i = j
        i += 1
    return tags, loops


def entry(cod):
    path = RAW / f"{cod}.cif"
    if not path.exists():
        return None
    tags, loops = read_cif(path)
    authors, sites = [], []
    for heads, rows in loops:
        if "_publ_author_name" in heads:
            k = heads.index("_publ_author_name")
            authors = [(" ".join(r) if len(heads) == 1 else r[k]).strip("'\"") for r in rows if r]
        if "_atom_site_fract_x" in heads:
            ix, iy, iz = (heads.index("_atom_site_fract_" + c) for c in "xyz")
            for r in rows:
                if len(r) >= len(heads):
                    sites.append((r[ix], r[iy], r[iz]))
    r_factor = sorted(k for k, v in tags.items()
                      if ("R_factor" in k or "wR_factor" in k) and v not in ("?", ".", ""))
    free = [s for s in sites if not all(is_special(v) for v in s)]
    free_values = [v for s in free for v in s if not is_special(v)]
    cells = [tags.get(f"_cell_length_{c}", "") for c in "abc"]
    return {
        "cod_id": str(cod),
        "formula": tags.get("_chemical_formula_sum", ""),
        "mineral": tags.get("_chemical_name_mineral", ""),
        "year": tags.get("_journal_year", ""),
        "journal": tags.get("_journal_name_full", ""),
        "volume": tags.get("_journal_volume", ""),
        "page": tags.get("_journal_page_first", ""),
        "authors": "; ".join(authors),
        "has_R": bool(r_factor),
        "temperature": tags.get("_diffrn_ambient_temperature") or tags.get("_cell_measurement_temperature") or "",
        "cell": " ".join(cells),
        "cell_decimals": max(decimals(c) for c in cells),
        "n_sites": len(sites),
        "n_free_sites": len(free),
        "max_coord_decimals": max((decimals(v) for v in free_values), default=0),
        "_free": tuple(sorted(free)),
        "_has_coords": bool(sites) and not all(v in ("?", ".") for s in sites for v in s),
    }


def load_used():
    used = defaultdict(set)
    for name in ("S_exp", "S_pair", "S_II", "S_held_used", "S_coord"):
        with open(SEL / f"{name}.csv", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("cod_id"):
                    used[str(row["cod_id"])].add(f"{name}:{row.get('label') or row.get('formula') or ''}")
    for name in ("S28_series", "S28_YbII"):
        with open(SEL28 / f"{name}.csv", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("cod_id"):
                    label = row.get("label") or ":".join(x for x in (row.get("family"), row.get("ln")) if x)
                    used[str(row["cod_id"])].add(f"{name}:{label or row.get('formula') or ''}")
    return used


def screening_distance(cod, ln, n):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms = read(RAW / f"{cod}.cif")
    i, j, d = neighbor_list("ijd", atoms, 4.0)
    sym = np.array(atoms.get_chemical_symbols())
    means = [np.sort(d[(i == a) & (sym[j] == "O")])[:n].mean() for a in np.where(sym == ln)[0]]
    return float(np.mean(means))


def theil_sen(xs, ys, x0):
    """Value at x0 of the Theil-Sen line: median pairwise slope, median intercept (robust to one outlier)."""
    slopes = [(ys[j] - ys[i]) / (xs[j] - xs[i]) for i in range(len(xs)) for j in range(i + 1, len(xs))]
    slope = float(np.median(slopes))
    return slope * x0 + float(np.median([y - slope * x for x, y in zip(xs, ys)]))


def main(outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    entries = {p.stem: entry(p.stem) for p in sorted(RAW.glob("*.cif"))}
    used = load_used()

    # (a) shared free coordinates within one publication, over all files held in data/raw/cod
    by_publication = defaultdict(list)
    for e in entries.values():
        by_publication[(e["journal"], e["volume"], e["page"], e["year"])].append(e)
    shared = {}
    for group in by_publication.values():
        by_coords = defaultdict(list)
        for e in group:
            if e["n_free_sites"]:
                by_coords[e["_free"]].append(e)
        for same in by_coords.values():
            if len({e["formula"] for e in same}) > 1:
                for e in same:
                    shared[e["cod_id"]] = sorted(x["cod_id"] for x in same if x["cod_id"] != e["cod_id"])

    rows = []
    for cod in sorted(used, key=int):
        e = entries.get(cod)
        if e is None:
            rows.append({"cod_id": cod, "sets": ";".join(sorted(used[cod])), "fails": "no_file", "flags": ""})
            continue
        fails, flags = [], []
        if cod in shared:
            fails.append("a_shared(" + ",".join(shared[cod]) + ")")
        if not e["_has_coords"]:
            fails.append("b_nocoords")
        named = re.search(r"-\(([A-Z][a-z]?)\)", e["mineral"])
        if named and named.group(1) not in ELEMENT.findall(e["formula"]):
            fails.append(f"c_identity({e['mineral']})")
        if e["n_free_sites"]:
            if e["max_coord_decimals"] <= 2:
                flags.append("two_decimals")
            if "Structure of Crystals" in e["journal"] or "Wyckoff" in e["authors"]:
                flags.append("compilation")
            if not e["has_R"] and e["year"].isdigit() and int(e["year"]) < 1970:
                flags.append("old_noR")
        row = {k: v for k, v in e.items() if not k.startswith("_")}
        row.update(sets=";".join(sorted(used[cod])), fails=" ".join(fails), flags=" ".join(flags),
                   screening_d="", trend_dev="")
        rows.append(row)

    # trend flag on the S_exp series
    by_cod = {r["cod_id"]: r for r in rows}
    with open(SEL / "S_exp.csv", newline="") as fh:
        s_exp = list(csv.DictReader(fh))
    for family, n in SERIES_CN.items():
        members = [(m["ln"], str(m["cod_id"])) for m in s_exp if m["family"] == family]
        dist = {ln: screening_distance(cod, ln, n) for ln, cod in members}
        valid = [ln for ln, cod in members if not by_cod[cod]["fails"]]
        for ln, cod in members:
            base = [x for x in valid if x != ln]
            row = by_cod[cod]
            row["screening_d"] = f"{dist[ln]:.4f}"
            if len(base) >= 3:
                dev = dist[ln] - theil_sen([Z[x] for x in base], [dist[x] for x in base], Z[ln])
                row["trend_dev"] = f"{dev:+.4f}"
                if abs(dev) > TREND_TOL:
                    row["flags"] = (row["flags"] + " trend").strip()

    fields = ["cod_id", "formula", "sets", "fails", "flags", "year", "authors", "journal", "volume", "page",
              "has_R", "temperature", "cell", "cell_decimals", "n_sites", "n_free_sites", "max_coord_decimals",
              "screening_d", "trend_dev", "mineral"]
    with open(outdir / "audit.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (outdir / "audit.json").write_text(json.dumps(rows, indent=1, sort_keys=True) + "\n")

    failed = [r for r in rows if r["fails"]]
    flagged = [r for r in rows if r["flags"] and not r["fails"]]
    lines = [f"entries in use: {len(rows)}; files in data/raw/cod: {len(entries)}",
             f"fail a validity test (rule section 3): {len(failed)}"]
    lines += [f"  {r['cod_id']:>8}  {r['formula']:<14} {r.get('year', ''):<5} {r['sets']:<44} {r['fails']}"
              for r in failed]
    lines.append(f"review flags only (rule section 4): {len(flagged)}")
    lines += [f"  {r['cod_id']:>8}  {r['formula']:<14} {r.get('year', ''):<5} {r['sets']:<44} {r['flags']}"
              f"{'  dev ' + r['trend_dev'] if 'trend' in r['flags'] else ''}" for r in flagged]
    (outdir / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
