"""Single-point predictions of any edited MACE model file on the fixed frame sets.

Thin wrapper around scripts/edits_initial_forces.py, which is used unchanged (float64; it already takes --model-file).
The wrapper only sets the two folders that edits_initial_forces.py reads from the environment (EDITS_INITIAL_RESULTS for the
output root, EDITS_INITIAL_DATA for the large-data root) and can register extra frame sets, so that one command line
works on every platform without shell-specific environment syntax.

Usage (MACE env):
  python -I scripts/edits/forces_model.py --name LABEL --model-file PATH --out-root DIR
         [--sets S_edit_test,S_val[,S_probe,S_MOF]] [--extra-set NAME=FILE ...] [--device cuda] [--limit N]
Outputs (as edits_initial_forces.py): <out-root>/sp/<LABEL>/<set>.npz and, once per set, <out-root>/sp/labels/<set>.npz.
Extra sets (e.g. S_rev_test=results/edits/prep/rev/S_rev_test.extxyz) need `sid` in the frame info and DFT
energies and forces readable by ASE; their names are appended to --sets.
"""
import argparse
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import train_common as tc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="mace", choices=["mace", "nequix"],
                    help="nequix: a Nequix .pt file of nequix_edit.py, float32 (run in the Nequix env)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--sets", default="S_edit_test,S_val")
    ap.add_argument("--extra-set", action="append", default=[], metavar="NAME=FILE")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()
    if not pathlib.Path(args.model_file).exists():
        raise SystemExit(f"model file not found: {args.model_file}")
    os.environ["EDITS_INITIAL_RESULTS"] = str(pathlib.Path(args.out_root))
    os.environ.setdefault("EDITS_INITIAL_DATA", str(tc.DATA))
    import edits_initial_forces as t12f  # reads the two variables at import

    if args.backend == "nequix":
        def make_calc(name, model_file, device):
            from nequix.calculator import NequixCalculator
            return NequixCalculator(model_path=str(model_file), backend="torch", use_kernel=False)
        t12f.make_calc = make_calc
    sets =[s for s in args.sets.split(",") if s]
    for item in args.extra_set:
        name, file = item.split("=", 1)
        p = pathlib.Path(file)
        t12f.SETS[name] = p if p.is_absolute() else tc.ROOT / p
        sets.append(name)
    argv = ["edits_initial_forces.py", "--model", args.name, "--model-file", args.model_file, "--sets", ",".join(sets),
            "--device", args.device]
    if args.limit is not None:
        argv += ["--limit", str(args.limit)]
    sys.argv = argv
    t12f.main()


if __name__ == "__main__":
    main()
