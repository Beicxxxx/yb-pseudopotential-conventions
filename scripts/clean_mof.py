"""Clean the 8 Guo 2013 Ln-MOFs into ordered P1 cells (S_MOF).

Implements data/processed/mof/CLEANING_RULES.md (written before this script was run). Reads the
eight unmodified COD CIFs data/raw/cod/<id>.cif (COD 7211160 to 7211167, one data block each; public
domain, CC0); writes data/processed/mof/S_MOF_<Ln>.cif and S_MOF_summary.json. No model is run.

Until 2026-11-11 the script read the combined CIF of the RSC supplementary file of the article
(8 data blocks). The COD files give byte-identical S_MOF_<Ln>.cif; in S_MOF_summary.json only the
"block" field changes (the name of the source data block, now the COD ID).
"""
import collections
import json
import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "cod"
OUT = ROOT / "data" / "processed" / "mof"
COD_IDS = (7211160, 7211161, 7211162, 7211163, 7211164, 7211165, 7211166, 7211167)  # La ... Tb
LN = {"La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb"}

GROUPS = {
    "framework": {"O1W"} | {f"O{i}" for i in range(1, 7)} | {"N1"} | {f"C{i}" for i in range(1, 15)},
    "half_ligand": {f"O{i}" for i in range(7, 11)} | {"N2"} | {f"C{i}" for i in range(15, 22)},
    "dmf_coordinated": {"O11", "N3"} | {f"C{i}" for i in range(22, 25)},
    "dmf_lattice": {"O12", "N4"} | {f"C{i}" for i in range(25, 28)},
}
NITRO = {"N2", "O9", "O10"}
CH, OH, HOH = 0.93, 0.85, np.radians(104.5)


def num(s):
    return float(re.sub(r"\(.*\)", "", s))


def parse_block(text):
    lines = text.split("\n")
    name = lines[0][len("data_"):].strip()
    cell = {}
    for key in ("a", "b", "c", "alpha", "beta", "gamma"):
        m = re.search(rf"^_cell_(?:length|angle)_{key}\s+(\S+)", text, re.M)
        cell[key] = num(m.group(1))
    i = lines.index("_symmetry_equiv_pos_as_xyz") if "_symmetry_equiv_pos_as_xyz" in lines else None
    ops = []
    k = i + 1
    while lines[k].strip().startswith("'"):
        ops.append(lines[k].strip().strip("'"))
        k += 1
    i = next(j for j, ln in enumerate(lines) if ln.strip() == "_atom_site_label")
    cols, k = [], i
    while lines[k].strip().startswith("_atom_site"):
        cols.append(lines[k].strip())
        k += 1
    rows = []
    while k < len(lines) and lines[k].strip() and not lines[k].startswith(("loop_", "_")):
        p = lines[k].split()
        if len(p) == len(cols):
            r = dict(zip(cols, p))
            rows.append({"label": r["_atom_site_label"], "el": r["_atom_site_type_symbol"],
                         "frac": np.array([num(r[f"_atom_site_fract_{c}"]) for c in "xyz"]),
                         "occ": num(r["_atom_site_occupancy"]), "group": r["_atom_site_disorder_group"]})
        k += 1
    return name, cell, ops, rows


def labels_of(tags, i):
    lab, kind = tags[i]
    return lab + {"id": "", "inv": "_i", "added": "_added"}[kind]


def apply_op(op, f):
    x, y, z = f
    return np.array([eval(t, {"x": x, "y": y, "z": z}) for t in op.split(",")])  # ops from the CIF only


def main():
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.cif import CifWriter

    OUT.mkdir(parents=True, exist_ok=True)
    # the COD files are ASCII with LF line ends; the latin-1 decoding and the line-end normalisation
    # are kept from the earlier source file (they change nothing for ASCII text with LF)
    blocks = []
    for cod_id in COD_IDS:
        text = (RAW / f"{cod_id}.cif").read_bytes().decode("latin-1").replace("\r\n", "\n")
        blocks += [b for b in re.split(r"\n(?=data_)", text) if b.startswith("data_")]
    assert len(blocks) == len(COD_IDS), len(blocks)
    summary = {}
    for block in blocks:
        name, cell, ops, rows = parse_block(block)
        lat = Lattice.from_parameters(**cell)
        assert sorted(o.replace(" ", "") for o in ops) == ["-x,-y,-z", "x,y,z"], ops

        def dist(fa, fb):
            d = fa - fb
            d -= np.round(d)
            return float(np.linalg.norm(lat.get_cartesian_coords(d)))

        ln_el = next(r["el"] for r in rows if r["el"] in LN)
        # group and part of every non-H atom, by label
        for r in rows:
            if r["el"] == "H":
                continue
            stem = r["label"].rstrip("'")
            r["part"] = 2 if r["label"].endswith("'") else 1
            if r["el"] == ln_el:
                r["grp"] = "framework"
            else:
                r["grp"] = next(g for g, s in GROUPS.items() if stem in s)
            r["stem"] = stem
            if r["grp"] == "dmf_lattice":
                r["part"] = 0
        # H rides on the nearest non-H atom of the same CIF disorder group
        heavy = [r for r in rows if r["el"] != "H"]
        for r in rows:
            if r["el"] != "H":
                continue
            cand = [(dist(r["frac"], h["frac"]), h) for h in heavy if h["group"] == r["group"]]
            d, parent = min(cand, key=lambda t: t[0])
            assert d < 1.2, (name, r["label"], d)
            r.update(grp=parent["grp"], part=parent["part"], stem="H@" + parent["stem"], parent=parent["label"])
        # part choice per group (rule 3)
        chosen, part_occ = {}, {}
        for g in ("framework", "half_ligand", "dmf_coordinated"):
            occ = {}
            for p in (1, 2):
                vals = [round(r["occ"], 3) for r in heavy if r["grp"] == g and r["part"] == p]
                occ[p] = collections.Counter(vals).most_common(1)[0][0]
            part_occ[g] = occ
            chosen[g] = 1 if occ[1] >= occ[2] else 2
        # amendment 1: the half ligand without nitro (inversion image) keeps the rule-3 part; the
        # nitro-bearing half (asymmetric-unit copy, rule 4) takes the other part
        half_img = chosen["half_ligand"]
        half_id = 3 - half_img

        def kept(r, ident):
            if r["grp"] == "dmf_lattice":
                return False  # rule 1
            if r["grp"] == "half_ligand":
                if r["stem"] in NITRO and not ident:
                    return False  # rule 4: nitro only on the asymmetric-unit half
                return r["part"] == (half_id if ident else half_img)
            return r["part"] == chosen[r["grp"]]

        dropped = collections.Counter(r["grp"] for r in rows if not kept(r, True) and not kept(r, False))

        # nitro-bearing ring carbon (rule 5): ring carbon nearest the nitro N in the nitro-bearing part
        n2 = next(r for r in rows if r["stem"] == "N2" and r["part"] == half_id)
        c_nitro = min((r for r in heavy if r["grp"] == "half_ligand" and r["el"] == "C" and r["part"] == half_id),
                      key=lambda r: dist(r["frac"], n2["frac"]))

        species, fracs, tags = [], [], []
        for op in ops:
            ident = op.replace(" ", "") == "x,y,z"
            for r in rows:
                if not kept(r, ident):
                    continue
                f = apply_op(op, r["frac"]) % 1.0
                species.append(r["el"])
                fracs.append(f)
                tags.append((r["label"], "id" if ident else "inv"))
        fracs = np.array(fracs)

        # rule 5: H on the same ring position of the inversion-image half (which has no nitro)
        c_img = next(r for r in heavy if r["stem"] == c_nitro["stem"] and r["part"] == half_img)
        cf = apply_op("-x,-y,-z", c_img["frac"]) % 1.0
        ring_img = {r["label"] for r in heavy if r["grp"] == "half_ligand" and r["el"] == "C" and r["part"] == half_img}
        img_ring = [fracs[i] for i, t in enumerate(tags) if t[1] == "inv" and t[0] in ring_img]
        nb = sorted(img_ring, key=lambda f: dist(f, cf))[1:3]
        cc = lat.get_cartesian_coords(cf)
        v = sum(cc - lat.get_cartesian_coords(cf + (f - cf - np.round(f - cf))) for f in nb)
        hpos = cc + CH * v / np.linalg.norm(v)
        species.append("H")
        fracs = np.vstack([fracs, lat.get_fractional_coords(hpos) % 1.0])
        tags.append(("H@" + c_nitro["label"], "added"))

        # rule 6: water hydrogens
        s = Structure(lat, species, fracs)
        water_log = []
        for wi in [i for i, t in enumerate(tags) if t[0].rstrip("'") == "O1W"]:
            o = s[wi].coords
            nbrs = s.get_neighbors(s[wi], 3.5)
            ln_site = min((n for n in nbrs if n.specie.symbol == ln_el), key=lambda n: n.nn_distance)
            ln_shell = s.get_neighbors(ln_site, 3.0)
            excl = {tuple(np.round(n.coords, 3)) for n in ln_shell}
            acc = sorted((n for n in nbrs if n.specie.symbol in ("O", "N") and 2.5 <= n.nn_distance <= 3.3
                          and tuple(np.round(n.coords, 3)) not in excl), key=lambda n: n.nn_distance)
            if len(acc) >= 2:
                u1 = (acc[0].coords - o) / acc[0].nn_distance
                u2 = (acc[1].coords - o) / acc[1].nn_distance
                b = (u1 + u2) / np.linalg.norm(u1 + u2)
                p = (u1 - u2) / np.linalg.norm(u1 - u2)
                mode = "two acceptors"
            else:
                b = (o - ln_site.coords) / np.linalg.norm(o - ln_site.coords)
                ref = acc[0].coords if acc else s[next(i for i, t in enumerate(tags) if t[0].rstrip("'") == "C1")].coords
                p = (ref - o) - np.dot(ref - o, b) * b
                p /= np.linalg.norm(p)
                mode = "one acceptor" if acc else "no acceptor"
            for sign in (1, -1):
                s.append("H", o + OH * (np.cos(HOH / 2) * b + sign * np.sin(HOH / 2) * p), coords_are_cartesian=True)
                tags.append(("H@O1W", "added"))
            water_log.append({"mode": mode, "acceptors": [(n.specie.symbol, round(n.nn_distance, 3)) for n in acc[:2]]})

        # checks
        comp = s.composition
        want = {ln_el: 2, "C": 48, "H": 39, "N": 5, "O": 22}
        ok_comp = {el.symbol: int(n) for el, n in comp.items()} == want
        dm = s.distance_matrix + np.eye(len(s)) * 99
        min_any = float(dm.min())
        heavy_idx = [i for i in range(len(s)) if s[i].specie.symbol != "H"]
        min_heavy = float(dm[np.ix_(heavy_idx, heavy_idx)].min())
        h_idx = [i for i in range(len(s)) if s[i].specie.symbol == "H"]
        parent = {i: int(np.argmin(dm[i])) for i in h_idx}
        h_bad = []
        for i in h_idx:
            d0 = float(dm[i, parent[i]])
            # other atoms, excluding the bonded atom and the H atoms on that same atom (amendment 1)
            others = [float(dm[i, j]) for j in range(len(s))
                      if j != parent[i] and not (j in parent and parent[j] == parent[i])]
            if d0 > 1.2 or min(others) < 1.5:
                h_bad.append((tags[i][0], round(d0, 3), round(min(others), 3)))
        cn = [sum(1 for n in s.get_neighbors(site, 3.0) if n.specie.symbol == "O")
              for site in s if site.specie.symbol == ln_el]
        # reported, not failed: non-bonded short contacts and short Ln-O bonds inherited from the
        # refinement (independent check, 2026-11-07); no part choice removes them, and rule 7 moves no atom
        from pymatgen.analysis.graphs import StructureGraph
        from pymatgen.analysis.local_env import CutOffDictNN
        cut = {}
        for a in ("C", "N", "O", "H"):
            for b in ("C", "N", "O", "H"):
                cut[(a, b)] = 1.25 if "H" in (a, b) else 1.75
        g = StructureGraph.from_local_env_strategy(s, CutOffDictNN(cut_off_dict=cut))
        adj = {i: {n.index for n in g.get_connected_sites(i)} for i in range(len(s))}
        near = {i: adj[i] | {k for j in adj[i] for k in adj[j]} for i in adj}  # 1-2 and 1-3 pairs
        contacts = []
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                if j in near[i] or ln_el in (s[i].specie.symbol, s[j].specie.symbol):
                    continue
                lim = 2.0 if "H" in (s[i].specie.symbol, s[j].specie.symbol) else 2.6
                if dm[i, j] < lim:
                    contacts.append((labels_of(tags, i), labels_of(tags, j), round(float(dm[i, j]), 3)))
        ln_o = sorted(round(n.nn_distance, 3) for site in s if site.specie.symbol == ln_el
                      for n in s.get_neighbors(site, 3.0) if n.specie.symbol == "O")
        checks = {"composition": ok_comp, "min_distance": round(min_any, 3), "min_heavy_distance": round(min_heavy, 3),
                  "H_problems": h_bad, "Ln_O_CN_3A": cn,
                  "reported_short_contacts": sorted(contacts, key=lambda t: t[2]),
                  "reported_Ln_O_distances": ln_o}
        passed = ok_comp and min_any >= 0.8 and min_heavy >= 1.1 and not h_bad and all(7 <= c <= 10 for c in cn)
        summary[ln_el] = {"block": name, "parts_chosen": chosen, "part_occupancy": part_occ,
                          "half_ligand_parts": {"nitro_half_xyz": half_id, "image_half_-x-y-z": half_img},
                          "nitro_carbon": c_nitro["label"], "dropped_rows": dict(dropped),
                          "atoms": len(s), "formula": comp.formula,
                          "water_H": water_log, "checks": checks, "passed": passed}
        print(ln_el, "passed" if passed else "FAILED", json.dumps(checks), flush=True)
        if not passed:
            continue
        # keep the CIF labels: "_i" marks the inversion image, "_add<n>" an added H (rules 5 and 6)
        labels, n_add = [], 0
        for lab, kind in tags:
            if kind == "added":
                n_add += 1
                labels.append(f"H{n_add}_add_{lab.split('@')[1].rstrip(chr(39))}")
            else:
                labels.append(lab + ("_i" if kind == "inv" else ""))
        assert len(labels) == len(s) == len(set(labels))
        s = Structure(lat, [site.specie for site in s], s.frac_coords, labels=labels)
        cif = str(CifWriter(s))
        (OUT / f"S_MOF_{ln_el}.cif").write_text(cif, encoding="utf-8", newline="\n")
    with open(OUT / "S_MOF_summary.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    if not all(v["passed"] for v in summary.values()):
        raise SystemExit("some blocks failed the checks; see S_MOF_summary.json")


if __name__ == "__main__":
    main()
