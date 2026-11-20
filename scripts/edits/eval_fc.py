"""Edit-stage block G, property (b): force constants by finite displacement with one model.

Usage:
  <env python> -I scripts/edits/eval_fc.py --model mace_mp --sets S28_series
  <env python> -I scripts/edits/eval_fc.py --model weights/edits_initial/E_emb.model --tag E_emb --keys k1,k2

Start: the model's own relaxed structure (results/edits/eval/relax/<tag>/<key>.extxyz).
Central differences with displacement H = 0.01 A. Two parts per structure:

1. On-site force constant of the centre atom (the lanthanide named in shells.json). The relaxed cell is
   repeated until every cell height is at least MIN_HEIGHT (12 A, the receptive field of a two-layer
   MACE with r_max 6 A), so that the displaced atom does not act on its own periodic images within
   that range. One atom per symmetry-distinct centre site (spglib, symprec 0.01) is displaced by +-H
   along x, y, z (6 force calls). Phi_ii[a][b] = -(F_ib(+a) - F_ib(-a)) / (2 H), symmetrised.
   Reported: the 3 x 3 matrix, its eigenvalues and k_on = trace / 3 (eV/A^2) per site, and the
   multiplicity-weighted mean k_on over the centre sites of the cell.
2. Gamma-point modes of the relaxed cell as stored (the conventional cell of the CIF, so zone-boundary
   modes of the primitive cell that fold onto Gamma are included): all 3N x 3N force constants (6N
   force calls), symmetrised; the three translations are projected out of the mass-weighted matrix;
   frequencies in cm^-1, a negative number for a negative eigenvalue. Reported: the lowest
   non-translational frequency nu_min, the number of modes below -IMAG_TOL (dynamic stability at
   Gamma of that cell: none), the largest frequency, the acoustic-sum-rule violation, and all
   frequencies. Skipped for cells with more than --max-gamma-atoms atoms.
Output: results/edits/eval/fc/<tag>.jsonl (one line per structure; resumable).
"""
import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_common import (R28, abs_path, add_model_args, append_jsonl, done_keys, host_info, make_calc,  # noqa: E402
                         model_tag, start_structures)
from fingerprint_relax import SYMPREC  # noqa: E402

H, MIN_HEIGHT, IMAG_TOL = 0.01, 12.0, 10.0
# sqrt(eV / (A^2 amu)) in cm^-1
TO_CM = 521.4708983


def cell_heights(cell):
    cell = np.asarray(cell)
    vol = abs(np.linalg.det(cell))
    return [vol / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3])) for i in range(3)]


def distinct_sites(atoms, element):
    """Representative atom index and multiplicity of every symmetry-distinct site of the element."""
    import spglib
    ds = spglib.get_symmetry_dataset((np.asarray(atoms.cell), atoms.get_scaled_positions(), atoms.numbers),
                                     symprec=SYMPREC)
    eq = np.asarray(ds.equivalent_atoms if hasattr(ds, "equivalent_atoms") else ds["equivalent_atoms"])
    sites = {}
    for i, s in enumerate(atoms.get_chemical_symbols()):
        if s == element:
            sites.setdefault(int(eq[i]), []).append(i)
    return [(members[0], len(members)) for members in sites.values()]


def forces(atoms, calc):
    atoms.calc = calc
    return atoms.get_forces()


def onsite(atoms, calc, element):
    reps = [int(np.ceil(MIN_HEIGHT / h - 1e-9)) for h in cell_heights(atoms.cell)]
    sc = atoms.repeat(reps)  # the atoms of the first cell keep their indices
    out = []
    for i, mult in distinct_sites(atoms, element):
        phi = np.zeros((3, 3))
        for a in range(3):
            fpm = []
            for sign in (+1, -1):
                d = sc.copy()
                pos = d.get_positions()
                pos[i, a] += sign * H
                d.set_positions(pos)
                fpm.append(forces(d, calc)[i])
            phi[a] = -(fpm[0] - fpm[1]) / (2 * H)
        asym = float(np.abs(phi - phi.T).max())
        phi = 0.5 * (phi + phi.T)
        out.append({"atom": int(i), "multiplicity": int(mult), "phi": phi.round(6).tolist(),
                    "eigenvalues": np.linalg.eigvalsh(phi).round(6).tolist(),
                    "k_on": float(np.trace(phi) / 3), "asymmetry": asym})
    n = sum(s["multiplicity"] for s in out)
    return {"supercell": reps, "n_atoms_supercell": len(sc), "sites": out,
            "k_on_mean": float(sum(s["k_on"] * s["multiplicity"] for s in out) / n)}


def gamma_modes(atoms, calc):
    n = len(atoms)
    phi = np.zeros((3 * n, 3 * n))
    for i in range(n):
        for a in range(3):
            fpm = []
            for sign in (+1, -1):
                d = atoms.copy()
                pos = d.get_positions()
                pos[i, a] += sign * H
                d.set_positions(pos)
                fpm.append(forces(d, calc).ravel())
            phi[3 * i + a] = -(fpm[0] - fpm[1]) / (2 * H)
    asym = float(np.abs(phi - phi.T).max())
    phi = 0.5 * (phi + phi.T)
    asr = float(np.abs(phi.reshape(n, 3, n, 3).sum(axis=2)).max())
    m = np.repeat(atoms.get_masses(), 3)
    dyn = phi / np.sqrt(np.outer(m, m))
    # Project out the three translations (mass-weighted coordinates).
    t = np.zeros((3, 3 * n))
    for a in range(3):
        t[a, a::3] = np.sqrt(atoms.get_masses())
        t[a] /= np.linalg.norm(t[a])
    proj = np.eye(3 * n) - t.T @ t
    w2 = np.linalg.eigvalsh(proj @ dyn @ proj)
    nu = np.sign(w2) * np.sqrt(np.abs(w2)) * TO_CM
    # The three projected translations are exact zeros; drop the three values nearest zero.
    order = np.argsort(np.abs(nu))
    rest = np.sort(nu[order[3:]])
    return {"n_modes": int(3 * n - 3), "nu_min": float(rest[0]), "nu_max": float(rest[-1]),
            "n_imaginary": int((rest < -IMAG_TOL).sum()), "stable_at_gamma": bool((rest >= -IMAG_TOL).all()),
            "asr_violation": asr, "asymmetry": asym, "frequencies_cm1": rest.round(3).tolist()}


def main():
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    ap.add_argument("--max-gamma-atoms", type=int, default=400)
    ap.add_argument("--out-dir", default=str(R28 / "fc"))
    args = ap.parse_args()
    tag = args.tag or model_tag(args.model)
    out = abs_path(args.out_dir) / f"{tag}.jsonl"
    todo, shells = start_structures(args, tag)
    done = done_keys(out)
    calc, dtype = make_calc(args.model, args.device, args.head)
    host = host_info()
    for key, atoms, rrec in todo:
        if key in done:
            continue
        t0 = time.time()
        centre = shells[key]["centre"]
        rec = {"key": key, "model": tag, "model_arg": args.model, "dtype": dtype, **host,
               "formula": shells[key]["formula"], "n_atoms": len(atoms), "centre": centre,
               "start_converged": bool(rrec["converged"]), "displacement": H,
               "fmax_start": float(np.abs(forces(atoms.copy(), calc)).max())}
        rec["onsite"] = onsite(atoms, calc, centre)
        rec["gamma"] = (gamma_modes(atoms, calc) if len(atoms) <= args.max_gamma_atoms
                        else {"skipped": f"more than {args.max_gamma_atoms} atoms"})
        rec["seconds"] = round(time.time() - t0, 1)
        append_jsonl(out, rec)
        print(f"{tag} {key:10s} {rec['formula']:22s} n={len(atoms):4d} supercell={rec['onsite']['supercell']} "
              f"sites={len(rec['onsite']['sites'])} gamma_modes={rec['gamma'].get('n_modes')} "
              f"t={rec['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
