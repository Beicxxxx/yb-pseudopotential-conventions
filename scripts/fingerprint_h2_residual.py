"""HYPOTHESIS-2: structure-dependent residual beyond a constant per Yb atom (rule fixed before the run).

Rule (frozen): on S_edit-test, after fitting per-element constants to dE = E_M_MP - E_M_OMAT jointly on
the Yb frames and their Yb->Lu copies (Yb and Lu constants both free), the RMS energy residual per atom
of Yb-containing frames is >= 10 meV/atom and >= 1.5 x that of the same frames with Yb->Lu (95 % CI of
the ratio excludes 1) -> supported; the ratio's CI includes 1 or the Yb residual is < 10 meV/atom ->
refuted; otherwise inconclusive. Bootstrap: 10,000 resamples over structures, seed 20261106.

Run in the MACE env (GPU):
  envs/mace/.venv/Scripts/python.exe -I scripts/fingerprint_h2_residual.py [--frames PATH]

Steps
1. Read S_edit-test (external file; SHA-256 checked against data/processed/CHANGELOG.md).
2. Make the Yb->Lu copy of every frame: same cell and positions, every Yb replaced by Lu, nothing relaxed.
3. Single-point energies with M_MP and M_OMAT (float64) on all 2 x 649 frames; cached in
   results/fingerprint/h2/energies.csv so a rerun does not recompute.
4. Joint least squares dE_f = sum_el n_{el,f} c_el over all frames (one free constant per element; Yb
   appears only in originals, Lu only in copies). Residual per atom r_f = (dE_f - fit_f) / N_f.
5. RMS_Yb = RMS of r_f over originals; RMS_Lu = RMS over copies; ratio = RMS_Yb / RMS_Lu.
6. Bootstrap: resample parent structures (OMat24 `parent_id`) with replacement, each resample carrying
   all frames of a parent and their copies; refit the constants and recompute both RMS and the ratio.
   Percentile 95 % interval.

Implementation choices (not fixed by the frozen rule):
  * "structures" in the bootstrap = OMat24 parent structures (S_edit was split by parent; frames of one
    parent are correlated, so the parent is the independent unit);
  * constants refitted in every bootstrap resample;
  * a frame whose model energy fails or is not finite stops the run (never cached, never dropped);
  * the constants are an unweighted least-squares fit to total dE (as in the section 3 label
    alignment), while the RMS weights every frame equally per atom;
  * a ratio < 1 with a CI wholly below 1 and RMS_Yb >= 10 meV/atom is "inconclusive" by the frozen text.
"""
import argparse
import csv
import hashlib
import json
import math
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "fingerprint" / "h2"
FRAMES = pathlib.Path("external_data/omat24/sets/S_edit_test.extxyz")
SHA = "d745cf537897a1418436639aa7cff9bebc8ece8937d8366a6bca58ab0890ddd2"
W = ROOT / "weights"
SEED, N_BOOT = 20261106, 10000
THRESH_MEV, RATIO_MIN = 10.0, 1.5


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def energies(frames):
    """Single-point energies (eV) with M_MP and M_OMAT, cached by (sid, variant)."""
    from mace.calculators import MACECalculator
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT / "energies.csv"
    cache = {}
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                cache[(r["sid"], r["variant"])] = r
    todo = [(sid, var, a) for sid, var, a in frames if (sid, var) not in cache]
    if todo:
        calcs = {m: MACECalculator(model_paths=str(W / p), device="cuda", default_dtype="float64")
                 for m, p in (("mp", "mace-mp-0-medium.model"), ("omat", "mace-omat-0-medium.model"))}
        new = not cache_path.exists()
        with open(cache_path, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            if new:
                w.writerow(["sid", "variant", "parent_id", "n_atoms", "formula", "E_mp", "E_omat"])
            failed = []
            for i, (sid, var, a) in enumerate(todo):
                e = {}
                for m, calc in calcs.items():
                    b = a.copy()
                    b.calc = calc
                    try:
                        e[m] = float(b.get_potential_energy())
                    except Exception as exc:
                        e[m] = float("nan")
                        failed.append(f"{sid}:{var}:{m}: {type(exc).__name__}")
                if not all(math.isfinite(v) for v in e.values()):
                    # Never cached: a rerun recomputes it.
                    failed.append(f"{sid}:{var}: non-finite energy")
                    continue
                row = [sid, var, a.info.get("parent_id", ""), len(a), a.get_chemical_formula(),
                       repr(e["mp"]), repr(e["omat"])]
                w.writerow(row)
                cache[(sid, var)] = dict(zip(["sid", "variant", "parent_id", "n_atoms", "formula", "E_mp", "E_omat"],
                                             [str(x) for x in row]))
                if (i + 1) % 100 == 0:
                    fh.flush()
                    print(f"  {i + 1}/{len(todo)} single points", flush=True)
        if failed:
            # The frozen rule is "on S_edit-test": dropping frames would change the set; the author decides.
            raise SystemExit("single points failed, nothing analysed:\n  " + "\n  ".join(failed))
    return cache


def fit_rms(dE, counts, n_atoms, is_yb):
    """Joint least squares of dE on element counts; returns RMS per-atom residuals (meV/atom)."""
    c, *_ = np.linalg.lstsq(counts, dE, rcond=None)
    r = (dE - counts @ c) / n_atoms * 1000.0
    rms_yb = math.sqrt(float(np.mean(r[is_yb] ** 2)))
    rms_lu = math.sqrt(float(np.mean(r[~is_yb] ** 2)))
    return rms_yb, rms_lu, c


def main():
    from ase.io import read

    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=str(FRAMES))
    args = ap.parse_args()
    path = pathlib.Path(args.frames)
    got = sha256(path)
    if got != SHA:
        raise SystemExit(f"S_edit-test SHA-256 mismatch: {got}")
    originals = read(path, ":")
    frames = []
    for a in originals:
        sid = str(a.info["sid"])
        frames.append((sid, "Yb", a))
        b = a.copy()
        b.info = dict(a.info)
        b.set_chemical_symbols(["Lu" if s == "Yb" else s for s in a.get_chemical_symbols()])
        frames.append((sid, "Lu", b))
    cache = energies(frames)

    elements = sorted({s for _, _, a in frames for s in a.get_chemical_symbols()})
    rows, excluded = [], []
    for sid, var, a in frames:
        r = cache[(sid, var)]
        dE = float(r["E_mp"]) - float(r["E_omat"])
        if not math.isfinite(dE):
            excluded.append(f"{sid}:{var}")
            continue
        sym = a.get_chemical_symbols()
        rows.append({"sid": sid, "var": var, "parent": str(a.info.get("parent_id", "")), "dE": dE, "n": len(a),
                     "counts": [sym.count(el) for el in elements]})
    # A frame enters only together with its partner (original and copy), so the two RMS use the same frames.
    pairs = {}
    for r in rows:
        pairs.setdefault(r["sid"], {})[r["var"]] = r
    unpaired = sorted({r["sid"] for r in rows if len(pairs[r["sid"]]) != 2})
    rows = [r for r in rows if len(pairs[r["sid"]]) == 2]
    # Never decide on an incomplete or empty set.
    n_frames, n_parents = len(originals), len({str(a.info.get("parent_id", "")) for a in originals})
    if excluded or unpaired or sum(r["var"] == "Yb" for r in rows) != n_frames:
        raise SystemExit(f"incomplete pairs: excluded={excluded} unpaired={unpaired}; nothing decided")
    dE = np.array([r["dE"] for r in rows])
    counts = np.array([r["counts"] for r in rows], dtype=float)
    n_atoms = np.array([r["n"] for r in rows], dtype=float)
    is_yb = np.array([r["var"] == "Yb" for r in rows])
    rms_yb, rms_lu, c = fit_rms(dE, counts, n_atoms, is_yb)
    ratio = rms_yb / rms_lu

    parents = sorted({r["parent"] for r in rows})
    idx_by_parent = {p: [i for i, r in enumerate(rows) if r["parent"] == p] for p in parents}
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        pick = rng.choice(len(parents), size=len(parents), replace=True)
        idx = np.concatenate([idx_by_parent[parents[j]] for j in pick])
        by, bl, _ = fit_rms(dE[idx], counts[idx], n_atoms[idx], is_yb[idx])
        boot.append((by, bl, by / bl))
    boot = np.array(boot)
    ci_ratio = [float(np.percentile(boot[:, 2], 2.5)), float(np.percentile(boot[:, 2], 97.5))]
    ci_yb = [float(np.percentile(boot[:, 0], 2.5)), float(np.percentile(boot[:, 0], 97.5))]

    if len(parents) != n_parents or not np.isfinite([rms_yb, rms_lu, ratio, *ci_ratio]).all():
        raise SystemExit("non-finite RMS or interval, or parent count mismatch; nothing decided")
    ci_excludes_1 = ci_ratio[0] > 1.0 or ci_ratio[1] < 1.0
    if rms_yb >= THRESH_MEV and ratio >= RATIO_MIN and ci_ratio[0] > 1.0:
        verdict = "supported"
    elif (not ci_excludes_1) or rms_yb < THRESH_MEV:
        verdict = "refuted"
    else:
        verdict = "inconclusive"
    out = {"frames_used": int(is_yb.sum()), "frames_excluded": excluded, "parents": len(parents),
           "elements": elements, "constants_eV": dict(zip(elements, map(float, c))),
           "rms_yb_meV_atom": rms_yb, "rms_lu_meV_atom": rms_lu, "ratio": ratio,
           "ci95_ratio": ci_ratio, "ci95_rms_yb": ci_yb, "n_boot": N_BOOT, "seed": SEED,
           "bootstrap_unit": "OMat24 parent_id", "verdict": verdict}
    (OUT / "h2.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"H2 verdict={verdict} RMS_Yb={rms_yb:.2f} meV/atom RMS_Lu={rms_lu:.2f} ratio={ratio:.3f} "
          f"CI95={ci_ratio[0]:.3f}..{ci_ratio[1]:.3f} frames={int(is_yb.sum())} parents={len(parents)} "
          f"excluded={len(excluded)}")


if __name__ == "__main__":
    main()
