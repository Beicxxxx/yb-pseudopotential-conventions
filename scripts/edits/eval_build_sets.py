"""Edit-stage block G, step 3: select the COD entries of the new evaluation sets and download their CIFs.

Run (after eval_cod_survey.py and eval_cod_families.py, which give the candidate lists):
  envs/mace/.venv/Scripts/python.exe -I scripts/edits/eval_build_sets.py

No model is run. Sets:
  S28_series  isostructural lanthanide series with a non-oxide first shell (SERIES below);
  S28_YbII    ordered Yb(II) compounds that are not in S_valence of the selection stage (YB_II below).

Rules for S28_series. Rules 1 to 4 are those of S_exp (scripts/build_cod_sets.py, imported, unchanged):
  1. entry filter `passes`: no reported temperature outside 283-303 K, no reported pressure above
     110 kPa, no reported R above 0.07 (a missing value does not exclude);
  2. one entry per lanthanide, `rank_key`: prefer an entry that reports R, then the most recent year,
     then the highest COD ID;
  3. a series is one formula type in one space group (number);
  4. a series qualifies if it has Yb, Tm and Lu and at least 5 lanthanides.
Added or changed for the edit stage (reason in data/processed/edits/CHANGELOG_ENTRY.md):
  5. the first shell of the lanthanide holds no oxygen: the compound has no O (and no C, no H);
  6. usable CIF: the entry parses (pymatgen CifParser, occupancy_tolerance 1.01, as the selection stage) and every
     site is fully occupied; if the best-ranked passing entry is not usable, the next one is taken
     (S_exp had no such case; S_coord of the selection stage uses the same "first usable" rule);
  7. isostructural check: the member matches the Yb member under StructureMatcher.fit_anonymous
     (ltol 0.2, stol 0.3, angle_tol 5 deg, as S_anchor of the selection stage); a member that does not match is
     left out and recorded;
  9. sound structure: the parsed composition equals the formula of the COD entry, and no two non-H atoms
     are closer than 1.2 A. Reason: COD 2002883 of the selection stage (O-O 0.675 A) entered a
     frozen set with broken coordinates; here COD 1519032 (YbBeF4, Yb-F 1.04 A) and 1519034 (parsed as
     Li2YbAl2F12) fail the check;
  8. tiers, kept apart in every read-out (never pooled):
     "strict"   rule 4 unchanged;
     "minimal"  Yb, Tm and Lu, but fewer than 5 lanthanides. The Yb excess needs only the two
                neighbours; the 5-member rule of S_exp serves the rank test, which such a series cannot
                give. Without this tier the COD yields no halide series at all;
     "relaxed"  Yb and Lu and at least one clean lanthanide lighter than Yb, at least 5 lanthanides, but
                no Tm; the interpolation then uses the nearest clean lighter lanthanide, as
                scripts/fingerprint_analyse.py already does when a neighbour is absent.
The Yb valence of a series is recorded from the source (formal charge balance with fixed charges of the
partners, and the COD title where it states the valence); a series whose Yb member is Yb(II) is
labelled "II" and is never averaged with the Yb(III) series.

Outputs: data/processed/edits/selections/{S28_series.csv, S28_series_survey.csv, S28_YbII.csv,
S28_YbII_rejected.csv, cif_checks.json, summary.json}, data/processed/edits/COD_PROVENANCE.csv, and
the unmodified CIFs in data/raw/cod/<id>.cif (existing files are not downloaded again and not changed).
"""
import datetime
import pathlib
import sys
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_common import CLEAN, LN, P28, RAW, Z, cod_query, read_csv, sha256, write_csv, write_json  # noqa: E402
from build_cod_sets import by_formula, hill, passes, rank_key, row_out  # noqa: E402
from fetch_cod_cifs import fetch  # noqa: E402
from fingerprint_inputs import parse_cif  # noqa: E402

SEL = P28 / "selections"

# name: (Hill template, space-group number, first-shell anion, anion class, Yb valence of the series,
#        evidence for that valence)
SERIES = {
    "NaLnS2_R-3m": ("{ln} Na S2", 166, "S", "chalcogenide", "III",
                    "charge balance Na(+1) Ln(+3) S(-2)2; alpha-NaFeO2 type, no S-S bond"),
    "KLnS2_R-3m": ("K {ln} S2", 166, "S", "chalcogenide", "III",
                   "charge balance K(+1) Ln(+3) S(-2)2; alpha-NaFeO2 type, no S-S bond"),
    "RbLnS2_R-3m": ("{ln} Rb S2", 166, "S", "chalcogenide", "III",
                    "charge balance Rb(+1) Ln(+3) S(-2)2; alpha-NaFeO2 type, no S-S bond"),
    "CuLnS2_Pnma": ("Cu {ln} S2", 62, "S", "chalcogenide", "III",
                    "COD title of the Yb entry 7221520: 'Kupfer(I)-Lanthanid(III)-Sulfide'"),
    "CuLnSe2_P-3m1": ("Cu {ln} Se2", 164, "Se", "chalcogenide", "III",
                      "charge balance Cu(+1) Ln(+3) Se(-2)2"),
    "CsCu3Ln2Se5_Cmcm": ("Cs Cu3 {ln}2 Se5", 63, "Se", "chalcogenide", "III",
                         "COD title of the Yb entry 1535239: 'Caesium - Kupfer(I) - Lanthanoid(III) - Selenide'"),
    "Ln2S3_corundum": ("{ln}2 S3", 167, "S", "chalcogenide", "III", "charge balance Ln(+3)2 S(-2)3"),
    "AgLnS2_Fm-3m": ("Ag {ln} S2", 225, "S", "chalcogenide", "III", "charge balance Ag(+1) Ln(+3) S(-2)2"),
    "LnN_rocksalt": ("{ln} N", 225, "N", "pnictide", "III", "charge balance Ln(+3) N(-3)"),
    "LnF(AuF4)2_Pbcn": ("Au2 F9 {ln}", 60, "F", "halide", "III",
                        "charge balance Ln(+3) F(-1) [Au(+3) F(-1)4]2; COD title of 1510409: "
                        "'Tetrafluoroaurate(III) der Lanthaniden MF(AuF4)2 (M = Tm, Yb, Lu)'"),
    "KLn3F10_P63mc": ("F10 K {ln}3", 186, "F", "halide", "III", "charge balance K(+1) Ln(+3)3 F(-1)10"),
    "CdLn2S4_spinel": ("Cd {ln}2 S4", 227, "S", "chalcogenide", "III", "charge balance Cd(+2) Ln(+3)2 S(-2)4"),
    "MgLn2S4_spinel": ("{ln}2 Mg S4", 227, "S", "chalcogenide", "III", "charge balance Mg(+2) Ln(+3)2 S(-2)4"),
    "MnLn2S4_spinel": ("{ln}2 Mn S4", 227, "S", "chalcogenide", "III", "charge balance Mn(+2) Ln(+3)2 S(-2)4"),
    "FeLn2S4_spinel": ("Fe {ln}2 S4", 227, "S", "chalcogenide", "III", "charge balance Fe(+2) Ln(+3)2 S(-2)4"),
    "Ln2Se3_Fddd": ("{ln}2 Se3", 70, "Se", "chalcogenide", "III", "charge balance Ln(+3)2 Se(-2)3"),
    "LnS_rocksalt": ("{ln} S", 225, "S", "chalcogenide", "II",
                     "YbS is Yb(II) (S_pair of the selection stage); the other LnS are Ln(III) metals except SmS and EuS"),
    "LnSe_rocksalt": ("{ln} Se", 225, "Se", "chalcogenide", "II",
                      "YbSe is Yb(II) (COD title of 1539487: 'seleniure d'ytterbium divalent'; S_pair of the selection stage); "
                      "the other LnSe are Ln(III) metals except SmSe, EuSe (TmSe intermediate)"),
    "LnTe_rocksalt": ("{ln} Te", 225, "Te", "chalcogenide", "II",
                      "YbTe is Yb(II) (S_II of the selection stage); the other LnTe are Ln(III) metals except SmTe, EuTe, TmTe"),
}

# Formula types with a passing Yb entry that cannot qualify, from the counts of passing Tm and Lu entries in
# data/processed/edits/survey/family_candidates.csv (eval_cod_families.py); not queried per lanthanide.
NOT_QUERIED = {
    "LnP_rocksalt (P Yb, sg 225)": "no passing Tm entry and no passing Lu entry in the COD",
    "LnAs_rocksalt (As Yb, sg 225)": "no passing Lu entry in the COD: no neighbour above Yb",
    "LnSb_rocksalt (Sb Yb, sg 225)": "no passing Lu entry in the COD: no neighbour above Yb",
    "LnF3_YF3 (F3 Yb, sg 62)": "no passing Tm entry and no passing Lu entry in the COD (also data/processed/cod_feasibility.csv)",
    "KLnF4 (F4 K Yb, sg 145)": "no passing Lu entry in the COD: no neighbour above Yb",
    "LiLnF4 (F4 Li Yb, sg 88)": "no passing Tm entry and no passing Lu entry in the COD",
    "LnCl3, LnBr3, LnI3, LnOCl, Cs2NaLnCl6, Ln2O2S": "no Yb entry of these types in the COD (survey/yb_entries.csv; "
                                                    "LnOCl and Ln2O2S also in data/processed/cod_feasibility.csv)",
    "LnOBr_PbFCl (Br O Yb, sg 129)": "no passing Tm entry and no passing Lu entry in the COD",
    "Bi2LnO4X (X = Cl, Br, I; sg 123), tellurites, borate and silicate types with Yb, Tm and Lu":
        "the first shell of the lanthanide is oxygen (rule 5)",
}

# Yb(II) compounds outside S_valence of the selection stage. cod_id: (class, evidence from the source).
# The automatic checks (charge balance; Ca/Sr/Eu/Ba analogue of the same space group in the COD) are
# added by this script. "class" separates salt-like compounds from Zintl and cluster compounds.
YB_II = {
    "1519032": ("fluoride", "COD title: 'Syntheses and structures of novel complex Yb(II) fluorides: YbBeF4, YbAlF5 and LiYbAlF6'"),
    "1519033": ("fluoride", "COD title: 'Syntheses and structures of novel complex Yb(II) fluorides: YbBeF4, YbAlF5 and LiYbAlF6'"),
    "1519034": ("fluoride", "COD title: 'Syntheses and structures of novel complex Yb(II) fluorides: YbBeF4, YbAlF5 and LiYbAlF6'"),
    "1530721": ("oxychloride", "COD title: 'An oxychloride of divalent ytterbium: Yb4OCl6'"),
    "4347867": ("amide", "COD title: '... Ytterbium(II) and Ytterbium(III) Amides ...'; Yb(NH2)2 by charge balance N(-3) H(+1)"),
    "4343592": ("hydride", "charge balance Yb(+2)2 [Ru(+2)H(-1)6]; no statement of the valence in the COD metadata"),
    "2311005": ("boride", "CaB6 type; no statement of the valence in the COD metadata"),
    "7222677": ("Zintl pnictide", "CaAl2Si2 type, charge balance Yb(+2) Mg(+2)2 Sb(-3)2; no statement in the COD metadata"),
    "8103564": ("Zintl pnictide", "CaAl2Si2 type, charge balance Yb(+2) Zn(+2)2 P(-3)2; no statement in the COD metadata"),
    "1525186": ("Zintl pnictide", "CaAl2Si2 type, charge balance Yb(+2) Mn(+2)2 As(-3)2; no statement in the COD metadata"),
    "1525187": ("Zintl pnictide", "CaAl2Si2 type, charge balance Yb(+2) Mn(+2)2 Sb(-3)2; no statement in the COD metadata"),
    "8103017": ("Zintl pnictide", "COD title of the same compound (entry 4302187): 'Yb5Al2Sb6: A Zintl phase'; Ca5Al2Sb6 type"),
    "1530563": ("cluster chalcogenide", "Chevrel phase YbMo6S8; no statement of the valence in the COD metadata"),
}
ANALOGUES = ["Ca", "Sr", "Eu", "Ba"]


MIN_CONTACT = 1.2  # A, between two atoms of which none is H (rule 9)


def usable(cod_id, cod_formula):
    """(structure or None, info dict). Usable = parses and fully ordered, as the selection stage (fetch_cod_cifs.check),
    and sound (rule 9): the parsed composition equals the formula of the COD entry and no two non-H atoms
    are closer than MIN_CONTACT. info["why"] names the first failed check."""
    import numpy as np
    from pymatgen.core import Composition
    path = fetch(cod_id)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = parse_cif(path)
    except Exception as e:
        return None, {"parses": False, "ordered": False, "n_sites": 0, "why": "no usable coordinates",
                      "error": f"{type(e).__name__}: {e}"[:200]}
    info = {"parses": True, "ordered": bool(s.is_ordered), "n_sites": len(s), "formula": s.composition.reduced_formula}
    if not s.is_ordered:
        return None, {**info, "why": "disordered"}
    info["formula_matches_cod"] = (s.composition.reduced_formula
                                   == Composition(cod_formula.replace(" ", "")).reduced_formula)
    heavy = [i for i, site in enumerate(s) if site.specie.symbol != "H"]
    dm = s.distance_matrix[np.ix_(heavy, heavy)]
    np.fill_diagonal(dm, np.inf)
    info["min_contact"] = round(float(dm.min()), 3) if len(heavy) > 1 else None
    if not info["formula_matches_cod"]:
        return None, {**info, "why": f"parsed composition {info['formula']} differs from the COD formula"}
    if info["min_contact"] is not None and info["min_contact"] < MIN_CONTACT:
        return None, {**info, "why": f"shortest contact {info['min_contact']} A (broken coordinates)"}
    return s, info


def first_usable(rows, checks, label):
    """Best-ranked passing entry whose CIF is usable (rules 1, 2, 6). Returns (row, structure, skipped)."""
    skipped = []
    for r in sorted((r for r in rows if passes(r)), key=rank_key, reverse=True):
        s, info = usable(r["file"], r.get("formula", "").strip("- "))
        checks[r["file"]] = {"set": "S28_series", "label": label, **info}
        if s is not None:
            return r, s, skipped
        skipped.append(f"{r['file']}:{info['why']}")
    return None, None, skipped


def tier(members):
    if "Yb" not in members or "Lu" not in members:
        return None
    if "Tm" in members:
        return "strict" if len(members) >= 5 else "minimal"
    if len(members) >= 5 and any(l in CLEAN and Z[l] < Z["Yb"] for l in members):
        return "relaxed"
    return None


def build_series(checks):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    rows_out, survey = [], []
    for name, (tmpl, sg, anion, aclass, val, evidence) in SERIES.items():
        picked, structs = {}, {}
        stopped = ""
        # Yb and Lu first: both tiers need them, so a series without a usable Yb or Lu entry is not
        # queried for the other lanthanides (fewer requests to the COD; the outcome is the same).
        for ln in ["Yb", "Lu"] + [l for l in LN if l not in ("Yb", "Lu")]:
            cod_query({"formula": hill(tmpl, ln)})  # fills the query cache (0.5 s pause after a download)
            rows = by_formula(hill(tmpl, ln), sg)   # S_exp function, reads the cached response
            r, s, skipped = first_usable(rows, checks, f"{name}:{ln}")
            survey.append({"family": name, "ln": ln, "n_sg": len(rows), "n_pass": sum(passes(x) for x in rows),
                           "chosen": r["file"] if r else "", "skipped": " ".join(skipped), "isostructural": ""})
            if r:
                picked[ln], structs[ln] = r, s
            elif ln in ("Yb", "Lu"):
                stopped = f" (no usable {ln} entry; the other lanthanides were not queried)"
                break
        picked = {ln: picked[ln] for ln in LN if ln in picked}
        if "Yb" in structs:  # rule 7
            for ln in list(picked):
                same = ln == "Yb" or bool(sm.fit_anonymous(structs["Yb"], structs[ln]))
                for row in survey:
                    if row["family"] == name and row["ln"] == ln:
                        row["isostructural"] = same
                if not same:
                    del picked[ln], structs[ln]
        t = tier(picked)
        for row in survey:
            if row["family"] == name:
                row["tier"] = t or "not selected" + stopped
        print(f"S28_series {name:22s} members {len(picked):2d} [{' '.join(picked)}] tier {t}{stopped}", flush=True)
        if not t:
            continue
        rt = radius_test(structs["Yb"])  # structural check of the Yb valence stated above (experimental CIF only)
        for ln, r in picked.items():
            rows_out.append(row_out("S28_series", f"{name}:{ln}", r, family=name, ln=ln, tier=t, anion=anion,
                                    anion_class=aclass, series_yb_valence=val, valence_evidence=evidence,
                                    yb_radius_test=rt["radius_test"], yb_d_exp=rt["d_exp"],
                                    yb_radius_sum_II=rt["radius_sum_II"], yb_radius_sum_III=rt["radius_sum_III"]))
    return rows_out, survey


def build_yb2(checks, known_formulas):
    from pymatgen.core import Composition
    survey = {r["cod_id"]: r for r in read_csv(P28 / "survey" / "yb_entries.csv")}
    rows, rejected = [], []
    for cod_id, (cls, evidence) in YB_II.items():
        e = survey[cod_id]
        base = {"set": "S28_YbII", "cod_id": cod_id, "formula": e["formula"], "sg": e["sg"],
                "sgNumber": e["sgNumber"], "R": e["R"], "T": e["T"], "year": e["year"], "doi": e["doi"],
                "valence": "II", "class": cls, "evidence_source": evidence,
                "charge_balance_yb_states": e["yb_states_charge_balance"]}
        red = Composition(e["formula"].replace(" ", "")).reduced_formula
        if e["passes_entry_filter"] != "True":
            rejected.append({**base, "reason": "fails the entry filter (rule 1)"})
            continue
        if red in known_formulas:
            rejected.append({**base, "reason": "compound already in S_valence of the selection stage"})
            continue
        s, info = usable(cod_id, e["formula"])
        checks[cod_id] = {"set": "S28_YbII", "label": e["formula"], **info}
        if s is None:
            rejected.append({**base, "reason": "CIF not usable: " + info["why"]})
            continue
        found = []
        for m in ANALOGUES:  # isostructural-analogue evidence: same formula type and space group in the COD
            parts = [p.replace("Yb", m, 1) if p.rstrip("0123456789") == "Yb" else p for p in e["formula"].split()]
            hits = [r["file"] for r in cod_query({"formula": hill(" ".join(parts))})
                    if r.get("sgNumber") == e["sgNumber"]]
            if hits:
                found.append(f"{m}:{hits[0]}")
        rows.append({**base, "n_sites": info["n_sites"], "analogues_same_sg_in_cod": " ".join(found),
                     **radius_test(s)})
        print(f"S28_YbII {cod_id} {e['formula']:16s} {cls:22s} analogues [{' '.join(found)}] "
              f"radius test {rows[-1]['radius_test']}", flush=True)
    return rows, rejected


ANION_CHARGE = {"F": -1, "Cl": -1, "Br": -1, "I": -1, "O": -2, "S": -2, "Se": -2, "Te": -2, "N": -3}
ROMAN = {4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX", 10: "X", 12: "XII"}


def radius_test(structure):
    """Structural evidence from the experimental CIF alone (no model): the mean first-shell Yb-X distance
    (fingerprint-stage shell definition, CrystalNN) against the sums of Shannon ionic radii r(Yb2+) + r(X) and
    r(Yb3+) + r(X), with r(Yb) at the tabulated coordination number nearest the mean CrystalNN number
    and r(X) at coordination number VI (IV for N). Result "II" or "III" (the nearer sum), or "n/a" where
    no radius is tabulated (H, B, P, As, Sb as X)."""
    from pymatgen.core import Species
    from fingerprint_inputs import mean_d, shell_pairs, x_elements
    xs = x_elements(structure)
    out = {"cn_mean": "", "d_exp": "", "radius_sum_II": "", "radius_sum_III": "", "radius_test": "n/a"}
    if not xs or any(x not in ANION_CHARGE for x in xs):
        return out
    pairs = shell_pairs(structure, "Yb", xs)
    if not pairs:
        return out
    n_yb = sum(site.specie.symbol == "Yb" for site in structure)
    cn = len(pairs) / n_yb
    d = mean_d(structure, pairs)[0]
    r_x = []
    for p in pairs:
        x = structure[p[1]].specie.symbol
        r_x.append(Species(x, ANION_CHARGE[x]).get_shannon_radius("IV" if x == "N" else "VI", radius_type="ionic"))
    sums = {}
    for q in (2, 3):
        avail = [c for c in sorted(ROMAN, key=lambda c: abs(c - cn))]
        r_yb = None
        for c in avail:
            try:
                r_yb = Species("Yb", q).get_shannon_radius(ROMAN[c], radius_type="ionic")
                break
            except Exception:
                continue
        if r_yb is None:
            return out
        sums[q] = r_yb + sum(r_x) / len(r_x)
    out.update({"cn_mean": round(cn, 3), "d_exp": round(d, 4), "radius_sum_II": round(sums[2], 4),
                "radius_sum_III": round(sums[3], 4),
                "radius_test": "II" if abs(d - sums[2]) < abs(d - sums[3]) else "III"})
    return out


def main():
    from pymatgen.core import Composition
    SEL.mkdir(parents=True, exist_ok=True)
    # Files of the selection stage: the names listed in data/raw/cod/SHA256SUMS (read only; this script does not change it).
    before = {l.split(maxsplit=1)[1].strip() for l in (RAW / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
              if l.strip()}
    checks = {}
    series, survey = build_series(checks)
    old = read_csv(P28.parent / "selections" / "S_valence.csv")
    known = {Composition(r["formula"].replace(" ", "")).reduced_formula for r in old}
    yb2, rejected = build_yb2(checks, known)

    write_csv(SEL / "S28_series.csv", series)
    write_csv(SEL / "S28_series_survey.csv", survey)
    write_csv(SEL / "S28_YbII.csv", yb2)
    write_csv(SEL / "S28_YbII_rejected.csv", rejected, keys=list(rejected[0]) if rejected else ["cod_id", "reason"])
    write_json(SEL / "cif_checks.json", checks, indent=2)

    # Provenance of every CIF this script read (COD ID, URL, date, SHA-256, licence).
    prev = {r["cod_id"]: r for r in read_csv(P28 / "COD_PROVENANCE.csv")} if (P28 / "COD_PROVENANCE.csv").exists() else {}
    used = {r["cod_id"]: "S28_series" for r in series}
    used.update({r["cod_id"]: "S28_YbII" for r in yb2})
    prov = []
    for cod_id in sorted(checks, key=int):
        name = f"{cod_id}.cif"
        if cod_id in prev:
            when = prev[cod_id]["downloaded_utc"]
        elif name in before:
            when = "before the edit stage (selection-stage file, unchanged; SHA-256 also in data/raw/cod/SHA256SUMS)"
        else:  # date of the file as written by fetch_cod_cifs.fetch
            when = datetime.datetime.fromtimestamp((RAW / name).stat().st_mtime, datetime.timezone.utc).strftime("%Y-%m-%d")
        prov.append({"cod_id": cod_id, "file": f"data/raw/cod/{name}",
                     "url": f"https://www.crystallography.net/cod/{cod_id}.cif", "downloaded_utc": when,
                     "sha256": sha256(RAW / name), "bytes": (RAW / name).stat().st_size,
                     "licence": "CC0 1.0 (COD: public domain)", "used_in": used.get(cod_id, "read, not selected")})
    write_csv(P28 / "COD_PROVENANCE.csv", prov)

    # Provenance of the raw COD query responses saved since the selection stage (all scripts of scripts/edits/eval_*).
    qprov = []
    for p in sorted((RAW / "queries").glob("*.csv")):
        if f"queries/{p.name}" in before:
            continue
        query = "&".join(part.replace("-", "=", 1).replace("_", "+") for part in p.stem.split("__"))
        qprov.append({"file": f"data/raw/cod/queries/{p.name}",
                      "url": f"https://www.crystallography.net/cod/result?{query}",
                      "downloaded_utc": datetime.datetime.fromtimestamp(p.stat().st_mtime, datetime.timezone.utc)
                      .strftime("%Y-%m-%d"), "sha256": sha256(p), "bytes": p.stat().st_size,
                      "licence": "CC0 1.0 (COD: public domain)"})
    write_csv(P28 / "COD_QUERIES.csv", qprov)
    # Lines in the format of data/raw/cod/SHA256SUMS for the new raw files. That file belongs to the selection stage and is
    # not changed here; the lines can be appended to it when the author accepts the new sets.
    add = {f"{r['cod_id']}.cif": r["sha256"] for r in prov if f"{r['cod_id']}.cif" not in before}
    add.update({f"queries/{pathlib.PurePosixPath(r['file']).name}": r["sha256"] for r in qprov})
    (P28 / "RAW_COD_SHA256SUMS.add").write_bytes("".join(f"{d}  {n}\n" for n, d in sorted(add.items())).encode("utf-8"))

    fams = {}
    for r in series:
        f = fams.setdefault(r["family"], {"tier": r["tier"], "anion": r["anion"], "anion_class": r["anion_class"],
                                          "series_yb_valence": r["series_yb_valence"], "members": {}})
        f["members"][r["ln"]] = r["cod_id"]
    write_json(SEL / "summary.json", {
        "S28_series": {"n_series": len(fams), "n_structures": len(series),
                       "n_strict_III": sum(f["tier"] == "strict" and f["series_yb_valence"] == "III" for f in fams.values()),
                       "n_minimal_III": sum(f["tier"] == "minimal" and f["series_yb_valence"] == "III" for f in fams.values()),
                       "n_relaxed_III": sum(f["tier"] == "relaxed" and f["series_yb_valence"] == "III" for f in fams.values()),
                       "n_II": sum(f["series_yb_valence"] == "II" for f in fams.values()), "series": fams},
        "S28_YbII": {"n": len(yb2), "n_rejected": len(rejected),
                     "by_class": {c: sum(r["class"] == c for r in yb2) for c in sorted({r["class"] for r in yb2})}},
        "not_queried": NOT_QUERIED,
        "cifs_read": len(checks),
        "cifs_new_in_data_raw_cod": sorted(f"{c}.cif" for c in checks if f"{c}.cif" not in before),
        "query_responses_new": len(qprov),
    }, indent=2)
    print("series", len(fams), "structures", len(series), "| Yb(II)", len(yb2), "rejected", len(rejected),
          "| CIFs read", len(checks))


if __name__ == "__main__":
    main()
