"""Compare the same relaxations made on two machines (cross-machine calibration).

Usage: python -I scripts/fingerprint_calib_compare.py <dir A> <dir B> [models...]
Each dir holds <model>.jsonl and <model>/<key>.extxyz as written by fingerprint_relax.py. For every key
present in both, prints d (mean first-shell centre-X distance, same pairs as fingerprint_analyse.py), the
difference, steps and convergence, and exits 1 if any |d_A - d_B| >= 0.002 A (a tenth of the SESOI)
or the convergence flags differ.
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fingerprint_inputs import pair_distances  # noqa: E402

TOL = 0.002


def load(d, model, shells):
    from ase.io import read
    out = {}
    log = d / f"{model}.jsonl"
    if not log.exists():
        return out
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sh = shells[r["key"]]
        a = read(d / model / f"{r['key']}.extxyz")
        dist, _ = pair_distances(a.get_scaled_positions(wrap=False), np.asarray(a.cell), sh["pairs"],
                                 np.asarray(sh["ref_vectors"]))
        out[r["key"]] = (float(dist.mean()), r["converged"], r["steps"])
    return out


def main():
    a_dir, b_dir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    models = sys.argv[3:] or ["mace_mp", "mace_mpa", "mace_omat"]
    shells = json.loads((ROOT / "results/fingerprint/inputs/shells.json").read_text(encoding="utf-8"))
    worst, bad = 0.0, []
    for m in models:
        A, B = load(a_dir, m, shells), load(b_dir, m, shells)
        for k in sorted(set(A) & set(B)):
            diff = A[k][0] - B[k][0]
            worst = max(worst, abs(diff))
            flag = abs(diff) >= TOL or A[k][1] != B[k][1]
            if flag:
                bad.append(f"{m}:{k}")
            print(f"{m:10s} {k:8s} {shells[k]['formula']:10s} dA={A[k][0]:.5f} dB={B[k][0]:.5f} "
                  f"diff={diff:+.6f} conv={A[k][1]}/{B[k][1]} steps={A[k][2]}/{B[k][2]}{'  <-- FLAG' if flag else ''}")
    print(f"max |diff| = {worst:.6f} A; flagged: {bad or 'none'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
