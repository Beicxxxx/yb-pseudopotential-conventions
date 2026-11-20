"""Read-out of the Quantum ESPRESSO relaxations of Yb compounds with a divalent and a trivalent 4f-in-core
Yb PAW (pslibrary 4f-in-core inputs Yb.pbe-spn and Yb.pbe-spdn, PBE, generated with ld1.x; other elements pslibrary
PAW). The two runs of a compound differ only in the Yb potential; the two potentials differ in the core treatment
and also in the 5p cut-off radius, the second 5d projector reference energy and the reference configuration.

Quantity: d = mean distance from each Yb to its first-shell anions (anions within 1.15 x the shortest Yb-anion
distance), averaged over the Yb sites; the same function is applied to the relaxed structures of MACE-MP-0 and
MACE-OMAT-0 (records of this project) and compared with the experimental value d_exp of the project's shells and with
the Materials Project Yb_2 PBE anchors (results/fingerprint/inputs/anchors.json) where they exist.

Inputs: results/edits/qe_core/outputs/<compound>_<yb2|yb3>.out (pw.x vc-relax output; k grid with the 2 pi
convention at 0.15 1/A, meta.json kpts), <compound>_<tag>_k<n>.out (k-convergence series, n x n x n), eos_<s>.in/.out (the
trivalent YbN, whose BFGS cycled between two cells: seven scf points of the relaxation's starting fcc cell scaled
isotropically by s with the atoms in crystal coordinates, 48 symmetry operations kept, fitted with a Birch-Murnaghan
equation of state). Inputs, generated potentials, ld1.x outputs and the pslibrary commit are in
results/edits/qe_core/qe_core_run2.tgz.

YbN (2026-11-20): with Marzari-Vanderbilt smearing every trivalent-YbN pw.x output warns that the integrated charge
exceeds the electron count (by 2e-4 to 9e-4); the energy then carries a term the stress lacks, and the cell relaxation
cycled. The YbN pair was therefore rerun with Gaussian smearing (0.01 Ry), all else equal, both cores
(results/edits/qe_core/ybn_gauss/gauss_YbN_<tag>.out; the trivalent cell relaxation converges, and its seven
equation-of-state points, gauss_eos_<s>.out, give the same distance). The YbN row uses this pair; the MV values are
kept as d_<tag>_mv (trivalent: equation-of-state fit) for the record and for the checks read-out.
Usage: envs/mace/.venv/Scripts/python.exe -I scripts/edits/qe_core_readout.py
Output: results/edits/qe_core_readout.json
"""
import json
import pathlib

import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list

ROOT = pathlib.Path(__file__).resolve().parents[2]
QE = ROOT / "results" / "edits" / "qe_core"
OUTS = QE / "outputs"
VALENCE = {"YbN": "III", "NaYbS2": "III", "YbPO4": "III", "YbO": "II", "YbS": "II", "YbSe": "II", "YbTe": "II"}
ANION = {"N", "O", "S", "Se", "Te"}
ANCHOR = {"YbO": "O:Yb(II)", "YbS": "S:Yb(II)", "YbSe": "Se:Yb(II)", "YbPO4": "LnPO4_xenotime:Yb"}


def d_first_shell(atoms):
    i, j, dist = neighbor_list("ijd", atoms, 4.5)
    sym = np.array(atoms.get_chemical_symbols())
    out = []
    for a in np.where(sym == "Yb")[0]:
        m = (i == a) & np.isin(sym[j], list(ANION))
        dd = np.sort(dist[m])
        out.append(dd[dd <= 1.15 * dd[0]].mean())
    return float(np.mean(out))


def tag_eos_available():
    return len(list(OUTS.glob("eos_*.out"))) >= 5


def ybn_eos_d():
    """Birch-Murnaghan fit of the scf energies of the scaled fcc primitive cell of YbN (trivalent core); d = a / 2."""
    from ase.eos import EquationOfState
    bohr, ry = 0.529177210903, 13.605693122994
    v, e = [], []
    for f in sorted(OUTS.glob("eos_*.out")):
        txt = f.read_text(errors="ignore")
        vol = [l for l in txt.splitlines() if "unit-cell volume" in l][0].split()[3]
        en = [l for l in txt.splitlines() if l.startswith("!")][-1].split()[4]
        v.append(float(vol) * bohr ** 3)
        e.append(float(en) * ry)
    v0, _, _ = EquationOfState(np.array(v), np.array(e), eos="birchmurnaghan").fit()
    return float((4 * v0) ** (1 / 3) / 2)


def model_structure(model, key):
    for p in (ROOT / "results/fingerprint/relax" / model / f"{key}.extxyz",
              ROOT / "results/edits/eval/relax" / model / "S28_series" / model / f"{key}.extxyz"):
        if p.exists():
            return read(p)
    return None


def main():
    meta = json.loads((QE / "meta.json").read_text(encoding="utf-8"))
    sh28 = json.loads((ROOT / "data/processed/edits/shells.json").read_text(encoding="utf-8"))
    sh10 = json.loads((ROOT / "results/fingerprint/inputs/shells.json").read_text(encoding="utf-8"))
    anchors = {a["label"]: a for a in json.loads((ROOT / "results/fingerprint/inputs/anchors.json").read_text(encoding="utf-8"))
               if a["source"] == "MP" and a.get("status") == "ok"}
    rows = {}
    for name, m in meta.items():
        key = m["key"]
        sh = sh28.get(key) or sh10.get(key)
        row = {"key": key, "valence": VALENCE[name], "d_exp": sh["d_exp"], "n_atoms": m["n_atoms"]}
        for tag in ("yb2", "yb3"):
            f = OUTS / f"{name}_{tag}.out"
            txt = f.read_text(errors="ignore") if f.exists() else ""
            ok = "End final coordinates" in txt
            p_last = [float(l.split("P=")[1]) for l in txt.splitlines() if "P=" in l]
            # BFGS that cycles with history resets near zero pressure (YbN with the trivalent core): the last cell is
            # used when its pressure is below 1 kbar in magnitude, and the row says so
            near = (not ok) and bool(p_last) and abs(p_last[-1]) < 1.0
            row[f"converged_{tag}"] = ok
            row[f"last_pressure_kbar_{tag}"] = p_last[-1] if p_last else None
            row[f"used_last_cell_{tag}"] = near
            row[f"d_{tag}"] = d_first_shell(read(f, index=-1, format="espresso-out")) if (ok or near) else None
        if name == "YbN" and tag_eos_available():
            row["d_yb3"], row["yb3_from_eos"] = ybn_eos_d(), True
        if name == "YbN" and (QE / "ybn_gauss" / "gauss_YbN_yb3.out").exists():
            # MV values kept for the record; the row uses the Gaussian-smearing pair (see the module docstring)
            row["smearing"] = "gaussian"
            g = QE / "ybn_gauss"
            for tag in ("yb2", "yb3"):
                row[f"d_{tag}_mv"] = row[f"d_{tag}"]
                row[f"last_pressure_kbar_{tag}_mv"] = row[f"last_pressure_kbar_{tag}"]
                txt = (g / f"gauss_YbN_{tag}.out").read_text(errors="ignore")
                row[f"converged_{tag}"] = "End final coordinates" in txt
                row[f"last_pressure_kbar_{tag}"] = [float(l.split("P=")[1]) for l in txt.splitlines() if "P=" in l][-1]
                row[f"used_last_cell_{tag}"] = False
                row[f"charge_warnings_{tag}"] = txt.count("integrated charge")
                row[f"d_{tag}"] = d_first_shell(read(g / f"gauss_YbN_{tag}.out", index=-1, format="espresso-out"))
            row["yb3_mv_from_eos"] = row.pop("yb3_from_eos", False)
            sp = g / "gauss_spin_YbN_yb2.out"
            if sp.exists():
                txt = sp.read_text(errors="ignore")
                row["d_yb2_spin_gauss"] = d_first_shell(read(sp, index=-1, format="espresso-out"))
                row["moment_yb2_spin_gauss"] = float(txt.split("total magnetization")[-1].split("=")[1].split()[0])
            from ase.eos import EquationOfState
            bohr, ry = 0.529177210903, 13.605693122994
            v, e, p = [], [], []
            for f in sorted(g.glob("gauss_eos_*.out")):
                t = f.read_text(errors="ignore")
                v.append(float([l for l in t.splitlines() if "unit-cell volume" in l][0].split()[3]) * bohr ** 3)
                e.append(float([l for l in t.splitlines() if l.startswith("!")][-1].split()[4]) * ry)
                p.append(float([l for l in t.splitlines() if "P=" in l][-1].split("P=")[1]))
            if len(v) >= 5:
                v0, _, _ = EquationOfState(np.array(v), np.array(e), eos="birchmurnaghan").fit()
                o = np.argsort(v)
                vz = float(np.interp(0.0, np.array(p)[o][::-1], np.array(v)[o][::-1]))
                row["yb3_gauss_eos_fit"] = float((4 * v0) ** (1 / 3) / 2)
                row["yb3_gauss_eos_zero_stress"] = float((4 * vz) ** (1 / 3) / 2)
        row["kconv"] = {}
        for tag in ("yb2", "yb3"):
            ks = {}
            for f in sorted(OUTS.glob(f"{name}_{tag}_k*.out")):
                if "End final coordinates" in f.read_text(errors="ignore"):
                    ks[int(f.stem.split("_k")[1])] = d_first_shell(read(f, index=-1, format="espresso-out"))
            if ks:
                row["kconv"][tag] = dict(sorted(ks.items()))
        for mod in ("mace_mp", "mace_omat"):
            a = model_structure(mod, key)
            row[f"d_{mod}"] = d_first_shell(a) if a is not None else None
        if name in ANCHOR and ANCHOR[name] in anchors:
            row["d_mp_yb2_anchor"] = anchors[ANCHOR[name]]["d_dft"]
        if row["d_yb2"] is not None and row["d_yb3"] is not None:
            row["yb2_minus_yb3"] = row["d_yb2"] - row["d_yb3"]
        if row["d_mace_mp"] is not None and row["d_mace_omat"] is not None:
            row["mp_minus_omat"] = row["d_mace_mp"] - row["d_mace_omat"]
        rows[name] = row
    (ROOT / "results/edits/qe_core_readout.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    f = lambda x: "   -  " if x is None else f"{x:6.3f}"
    print(f"{'compound':8s} val {'d_exp':>6s} {'QE yb2':>6s} {'QE yb3':>6s} {'MP yb2':>6s} {'M_MP':>6s} {'M_OMAT':>6s} {'yb2-yb3':>7s} {'MP-OMAT':>7s}")
    for n, r in rows.items():
        print(f"{n:8s} {r['valence']:3s} {f(r['d_exp'])} {f(r['d_yb2'])} {f(r['d_yb3'])} {f(r.get('d_mp_yb2_anchor'))} "
              f"{f(r['d_mace_mp'])} {f(r['d_mace_omat'])} {f(r.get('yb2_minus_yb3'))} {f(r.get('mp_minus_omat'))}")


if __name__ == "__main__":
    main()
