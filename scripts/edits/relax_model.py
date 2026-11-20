"""Relax the read-out structures with any edited MACE model file.

Thin wrapper around scripts/edits_initial_relax.py, which is used unchanged (same frozen protocol through
fingerprint_relax.relax: FIRE, FrechetCellFilter, FixSymmetry 0.01, fmax 0.01 eV/A, at most 2,000 steps, float64).
edits_initial_relax.py accepts only the four initial-edit edit names and reads weights/edits_initial/<edit>.model; this wrapper
replaces its name list, its calculator factory and its structure selection, then calls its main().

--scope selects the read-out structures (S_exp, S_pair, S_II, S_held, S_valence, S_MOF) to relax:
  yb             structures that contain Yb (Yb-masked edits: every other structure is bit-identical to the base)
  all            every read-out structure
  nomof          every read-out structure except the 8 MOFs (fine-tuning baselines, random-entry controls: the
                 MOF relaxations enter no read-out, the S_MOF collateral uses single points; the 8 MOFs took
                 2.25 h of the 4.19 h of the E_ref relaxations on a T4)
  elements:A,B   structures that contain any of the listed elements (e.g. elements:Tm for the Tm-row control)
The scope of a variant is in its training summary ("relax_scope") and in scripts/edits/variants.py.

Usage (MACE env):
  python -I scripts/edits/relax_model.py --name LABEL --model-file PATH --out-dir DIR [--scope yb]
         [--device cuda] [--keys k1,k2] [--limit N] [--head NAME]
Outputs (as edits_initial_relax.py): <out-dir>/mace_<LABEL>.jsonl (resumable) and <out-dir>/mace_<LABEL>/<key>.extxyz.

--backend nequix (Nequix env) relaxes with a Nequix .pt file of scripts/edits/nequix_edit.py through the same
fingerprint_relax.relax call and the same record format, in float32; outputs nequix_<LABEL>.jsonl and
nequix_<LABEL>/<key>.extxyz. A platform ran it only after the float32 calibration of scripts/edits/eval_calib.py.
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import train_common as tc  # noqa: E402,F401  (puts scripts/ on sys.path)
import edits_initial_relax as t12r  # noqa: E402


def run_nequix(args, path, todo_keys):
    """Same loop and record format as edits_initial_relax.main for a Nequix .pt file (Nequix env). edits_initial_relax.main
    cannot be reused here: it names the outputs mace_<edit> and writes dtype float64 into every record."""
    import json
    import platform

    import numpy as np
    import torch
    from ase.io import read, write
    from nequix.calculator import NequixCalculator

    out_dir = pathlib.Path(args.out_dir)
    model = f"nequix_{args.name}"
    shells = json.loads((t12r.INP / "shells.json").read_text(encoding="utf-8"))
    frames = {}
    for a in read(t12r.INP / "inputs.extxyz", ":"):
        a.info["key"] = str(a.info["key"])
        frames[a.info["key"]] = a
    wanted = set(args.keys.split(",")) if args.keys else todo_keys(args.name, shells, frames)
    todo = sorted((frames[k] for k in wanted), key=len)[: args.limit]
    (out_dir / model).mkdir(parents=True, exist_ok=True)
    log = out_dir / f"{model}.jsonl"
    done = set()
    if log.exists():
        done = {json.loads(line)["key"] for line in log.read_text(encoding="utf-8").splitlines() if line.strip()}
    calc = NequixCalculator(model_path=str(path), backend="torch", use_kernel=False)  # as fingerprint_relax.make_calc
    host = {"host": platform.node(), "os": platform.system(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    print(f"{model}: {len(todo)} structures, {len(done)} already done", flush=True)
    for a in todo:
        key = a.info["key"]
        if key in done:
            continue
        relaxed, info = t12r.relax(a, calc)
        relaxed.info = {"key": key, "model": model}
        relaxed.set_constraint()
        write(out_dir / model / f"{key}.extxyz", relaxed, format="extxyz")
        rec = {"key": key, "model": model, "dtype": "float32", "n_atoms": len(a), **host,
               "formula": shells[key]["formula"], **info, "volume": float(relaxed.get_volume()),
               "cell": np.asarray(relaxed.cell).round(8).tolist()}
        tc.append_jsonl(log, rec)
        print(f"{model} {key:10s} {rec['formula']:22s} n={len(a):4d} conv={info['converged']} "
              f"steps={info['steps']} fmax={info['fmax_final']:.4f} t={info['seconds']}s"
              + (f" ERROR {info['error']}" if info["error"] else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="mace", choices=["mace", "nequix"],
                    help="nequix: a Nequix .pt file, float32, outputs nequix_<name> (run in the Nequix env)")
    ap.add_argument("--name", required=True, help="label of the model; outputs are mace_<name>")
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scope", default="yb", help="yb | all | nomof | elements:<comma list>")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--keys", default="")
    ap.add_argument("--limit", type=int, default=None, help="smoke tests only")
    ap.add_argument("--head", default=None, help="head of a multihead model (not needed for edit-stage models)")
    args = ap.parse_args()
    path = pathlib.Path(args.model_file)
    if not path.exists():
        raise SystemExit(f"model file not found: {path}")
    if args.scope not in ("yb", "all", "nomof") and not args.scope.startswith("elements:"):
        raise SystemExit(f"unknown scope {args.scope}")

    def make_calc(edit, device):
        from mace.calculators import MACECalculator
        kw = {"head": args.head} if args.head else {}
        return MACECalculator(model_paths=str(path), device=device, default_dtype="float64", **kw)

    def todo_keys(edit, shells, frames):
        keys = {k for k, v in shells.items() if t12r.READOUT & set(v["sets"])}
        if args.scope == "all":
            return keys
        if args.scope == "nomof":
            return {k for k in keys if (t12r.READOUT - {"S_MOF"}) & set(shells[k]["sets"])}
        wanted = {"Yb"} if args.scope == "yb" else set(args.scope.split(":", 1)[1].split(","))
        return {k for k in keys if wanted & set(frames[k].get_chemical_symbols())}

    if args.backend == "nequix":
        return run_nequix(args, path, todo_keys)
    t12r.EDITS = (args.name,)
    t12r.make_calc = make_calc
    t12r.todo_keys = todo_keys
    argv =["edits_initial_relax.py", "--edit", args.name, "--device", args.device, "--out-dir", args.out_dir]
    if args.keys:
        argv += ["--keys", args.keys]
    if args.limit is not None:
        argv += ["--limit", str(args.limit)]
    sys.argv = argv
    t12r.main()


if __name__ == "__main__":
    main()
