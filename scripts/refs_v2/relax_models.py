"""Relax the replacement reference structures with the models of models.json (one group = one environment).

Run: <env python> -I scripts/refs_v2/relax_models.py --run-dir results/refs_v2/<version> --models-root <checkout>
         --group mace --part control|new [--device cpu] [--shard 0/2] [--tags t1,t2]
The protocol is fingerprint_relax.relax, unchanged, as in relax_mace.py; that script holds the list of the five control
entries of the first version. Differences from it: the models, and the device
(--device: GPU, as the first version; or, for MACE, CPU, as relax_mace.py; every record names its device).
MACE models run in float64, the others in their native float32. A model relaxes the structures of its scope
(models_v2.py). Outputs: <run-dir>/relax/<tag>.jsonl (resumable) and <run-dir>/relax/<tag>/<key>.extxyz.
"""
import argparse
import gc
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "refs_v2"))
import fingerprint_relax as t10r  # noqa: E402
from relax_mace import CONTROL, V2  # noqa: E402


def make_calc(m, root, device):
    if m["variant"] == "published":
        t10r.W = root / "weights"
        return t10r.make_calc(m["tag"])
    if m["group"] == "nequix":
        from nequix.calculator import NequixCalculator
        return NequixCalculator(model_path=str(root / m["path"]), backend="torch", use_kernel=False), "float32"
    from mace.calculators import MACECalculator
    kw = {"head": m["head"]} if m["head"] else {}
    return MACECalculator(model_paths=str(root / m["path"]), device=device, default_dtype="float64", **kw), "float64"


def load_structures():
    from ase.io import read
    shells = json.loads((V2 / "shells.json").read_text(encoding="utf-8"))
    frames = read(V2 / "inputs.extxyz", ":")
    for folder in sorted(set(CONTROL.values())):
        sh = json.loads((ROOT / folder / "shells.json").read_text(encoding="utf-8"))
        for a in read(ROOT / folder / "inputs.extxyz", ":"):
            key = str(a.info["key"])
            if CONTROL.get(key) == folder:
                shells[key] = sh[key]
                frames.append(a)
    return frames, shells


def main():
    import torch
    from ase.io import write

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--models-root", required=True)
    ap.add_argument("--group", required=True, choices=["mace", "nequix", "eqv2", "sevennet"])
    ap.add_argument("--part", required=True, choices=["control", "new"])
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th model of the group, from i")
    ap.add_argument("--tags", default="", help="comma list of tags; default: every model of the group")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no GPU")
    if args.device == "cpu" and args.group != "mace":
        raise SystemExit("--device cpu is for the MACE group (float64)")
    if args.device == "cpu":
        # A model file saved on a GPU holds TorchScript parts that load to that GPU; the CPU run maps them to the CPU.
        jit_load = torch.jit.load
        torch.jit.load = lambda f, map_location="cpu", **kw: jit_load(f, map_location=map_location, **kw)
    device = torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu"
    run, root = pathlib.Path(args.run_dir), pathlib.Path(args.models_root)
    models = [m for m in json.loads((run / "models.json").read_text(encoding="utf-8"))["models"]
              if m["group"] == args.group]
    if args.tags:
        models = [m for m in models if m["tag"] in args.tags.split(",")]
    i, n = map(int, args.shard.split("/"))
    frames, shells = load_structures()
    # The Yb compounds of every model first: they enter comparisons with experiment.
    for m, yb in [(m, yb) for yb in (True, False) for m in models[i::n]]:
        todo = [a for a in frames if (str(a.info["key"]) in CONTROL) == (args.part == "control")
                and ("Yb" in a.get_chemical_symbols()) == yb and (m["scope"] == "all" or m["scope"] in a.get_chemical_symbols())]
        log = run / "relax" / f"{m['tag']}.jsonl"
        (run / "relax" / m["tag"]).mkdir(parents=True, exist_ok=True)
        done = {json.loads(x)["key"] for x in log.read_text().splitlines()} if log.exists() else set()
        todo = [a for a in todo if str(a.info["key"]) not in done]
        if not todo:
            continue
        calc, dtype = make_calc(m, root, args.device)
        for a in todo:
            key = str(a.info["key"])
            rel, info = t10r.relax(a, calc)
            rel.info = {"key": key, "model": m["tag"]}
            rel.set_constraint()
            write(run / "relax" / m["tag"] / f"{key}.extxyz", rel, format="extxyz")
            p = np.asarray(shells[key]["pairs"], dtype=int)
            f = rel.get_scaled_positions(wrap=False)
            v = f[p[:, 1]] + p[:, 2:5] - f[p[:, 0]]
            v = v + np.round(np.asarray(shells[key]["ref_vectors"]) - v)
            d = float(np.linalg.norm(v @ np.asarray(rel.cell), axis=1).mean())
            rec = {"key": key, "model": m["tag"], "formula": shells[key]["formula"], "control": key in CONTROL,
                   "dtype": dtype, "device": device,
                   "torch": torch.__version__, "d": d, "d_exp": shells[key]["d_exp"],
                   "volume": float(rel.get_volume()), **info}
            with open(log, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"{m['tag']} {key:28s} d={d:.4f} err={d - shells[key]['d_exp']:+.4f} conv={info['converged']} "
                  f"steps={info['steps']} t={info['seconds']}s" + (f" ERROR {info['error']}" if info["error"] else ""),
                  flush=True)
            rel.calc = None  # the structure keeps the model in GPU memory otherwise
            gc.collect()
            torch.cuda.empty_cache()
        del calc, rel
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
