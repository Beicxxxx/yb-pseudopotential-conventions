"""Edit-stage block C: models along the straight path from the original to the edited parameters (dose-response).

No training. For a fraction t, every entry that differs between the base and the edited model is set to
  base + t * (edited - base)            (float64),
so t = 0 is the base model, t = 1 the edited model and t = 1.25 an extrapolation past the edit. t = 0 and t = 1
are written with the exact base and edited values (no rounding from the formula). The entries that differ must
all be Yb-indexed (the "elem" masks of scripts/edits_initial_masks.py plus Yb's E0); otherwise the tool stops, because
the path would then not be an edit of Yb. For the embedding-row edit E_emb the differing entries are the 128
entries of the Yb row. Every other tensor entry of each written model is bit-identical to the base (checked).

Usage (MACE env, CPU):
  python -I scripts/edits/interpolate_row.py --edited PATH --out-dir DIR
         [--base weights/mace-mp-0-medium-E_E0.model] [--fractions 0,0.25,0.5,0.75,1,1.25] [--name dose]
Outputs: <out-dir>/<name>_t<fraction>.model per fraction and <out-dir>/<name>_summary.json.
"""
import argparse
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import train_common as tc  # noqa: E402
import edit_masks as mk  # noqa: E402
import edits_initial_masks as tm  # noqa: E402


def differing_entries(base, edited):
    """{state-dict name: bool mask of entries that differ}; shapes and dtypes must match."""
    sb, se = base.state_dict(), edited.state_dict()
    if set(sb) != set(se):
        raise SystemExit("the two models have different tensors")
    out = {}
    for k in sb:
        if sb[k].shape != se[k].shape or sb[k].dtype != se[k].dtype:
            raise SystemExit(f"{k}: shape or dtype differs")
        d = sb[k] != se[k]
        if bool(d.any()):
            out[k] = d
    return out


def interpolate(base_path, edited_path, t):
    """Model at fraction t and the masks of the entries on the path."""
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    edited = torch.load(edited_path, map_location="cpu", weights_only=False)
    diff = differing_entries(base, edited)
    allowed = dict(tm.yb_masks(base, "elem"))
    allowed.update(mk.e0_mask(base))
    for k, d in diff.items():
        if k not in allowed or bool((d & ~allowed[k]).any()):
            raise SystemExit(f"{k}: the edited model differs from the base outside the Yb-indexed entries")
    out = torch.load(base_path, map_location="cpu", weights_only=False)
    so, sb, se = out.state_dict(), base.state_dict(), edited.state_dict()
    with torch.no_grad():
        for k, d in diff.items():
            if t == 0:
                continue
            new = se[k][d] if t == 1 else sb[k][d] + t * (se[k][d] - sb[k][d])
            so[k][d] = new.to(so[k].dtype)  # state_dict tensors share memory with the model
    return out, base, diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(tc.WEIGHTS / "mace-mp-0-medium-E_E0.model"))
    ap.add_argument("--edited", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fractions", default="0,0.25,0.5,0.75,1,1.25")
    ap.add_argument("--name", default="dose")
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"task": "edits", "block": "C", "tool": "interpolate_row", "base": tc.rel(args.base),
               "base_sha256": tc.sha256(args.base), "edited": tc.rel(args.edited),
               "edited_sha256": tc.sha256(args.edited), "formula": "base + t * (edited - base), float64",
               "models": {}, "versions": tc.package_versions()}
    ok = True
    for t in [float(x) for x in args.fractions.split(",")]:
        model, base, diff = interpolate(args.base, args.edited, t)
        path = out_dir / f"{args.name}_t{t:.2f}.model"
        torch.save(model, path)
        check = mk.check_outside_identical(torch.load(path, map_location="cpu", weights_only=False), base, diff)
        ok &= check["ok"]
        delta = sum(float(((model.state_dict()[k] - base.state_dict()[k])[d] ** 2).sum()) for k, d in diff.items()) ** 0.5
        summary["models"][f"{t:.2f}"] = {"file": tc.rel(path), "sha256": tc.sha256(path), "fraction": t,
                                         "update_norm": delta, "outside_path_identical": check["ok"],
                                         "n_entries_changed": check["n_entries_changed_inside"]}
        print(f"t = {t:.2f}: {path.name}, update norm {delta:.4f}, entries changed "
              f"{check['n_entries_changed_inside']}, outside identical {check['ok']}", flush=True)
    summary["path_entries"] = {k: int(d.sum()) for k, d in diff.items()}
    summary["n_path_entries"] = int(sum(int(d.sum()) for d in diff.values()))
    tc.write_json(out_dir / f"{args.name}_summary.json", summary)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
