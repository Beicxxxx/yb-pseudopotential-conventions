"""How every training run of results/edits/ stopped, from its <variant>_summary.json.

Per run: stop reason, epochs run, best epoch, best validation loss, learning rate of the last epoch, and for the
runs that stopped at the epoch limit the relative gain of the validation loss between the last two windows of
WINDOW epochs: (mean of the window before the last - mean of the last window) / mean of the last window, in %.
A gain near zero means that the run was on a plateau when it reached the limit.
Smoke and probe runs (results/edits/smoke/) and the second-host copy s<seed>_hw2 are not read. `run` is the folder
of the run (label and seed folder); `label` and `base_variant` come from the summary.
A summary without a stop reason belongs to a folder made without training (nequix_split: a trained row written into
the start checkpoint); it is listed under `not_training_runs` and not counted. Paths are sorted without regard to
case, so that the order is the same on Windows and Linux.

Usage: envs/mace/.venv/Scripts/python.exe -I scripts/edits/convergence_audit.py [--out results/edits/convergence_audit.json]
"""
import argparse
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
R28 = ROOT / "results" / "edits"
WINDOW = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(R28 / "convergence_audit.json"))
    args = ap.parse_args()
    rows, skipped = [], []
    for f in sorted(list(R28.glob("*/s*/train/*_summary.json")) + list(R28.glob("*/s*/*/train/*_summary.json")),
                    key=lambda q: q.as_posix().lower()):
        rel = f.relative_to(R28).parts
        if rel[0] == "smoke":
            continue
        s = json.loads(f.read_text(encoding="utf-8"))
        curve = s.get("validation_curve") or []
        v = np.array([c["val_loss"] for c in curve], float)
        if rel[1].endswith("_hw2"):       # the same seed trained on a second host
            continue
        if s.get("stop_reason") is None:  # no training in this folder
            skipped.append("/".join(rel[:rel.index("train")]))
            continue
        row = {"run": "/".join(rel[:rel.index("train")]), "label": s.get("label"), "base_variant": s.get("variant"),
               "order_seed": s.get("seed"),
               "stop_reason": s.get("stop_reason"), "epochs_run": s.get("epochs_run"), "best_epoch": s.get("best_epoch"),
               "best_val_loss": s.get("best_val_loss"), "start_val_loss": s.get("start_val_loss"),
               "max_epochs": (s.get("hyperparameters") or {}).get("max_epochs"),
               "patience": (s.get("hyperparameters") or {}).get("patience"),
               "last_lr": curve[-1].get("lr") if curve else None, "first_lr": curve[0].get("lr") if curve else None}
        if len(v) >= 2 * WINDOW:
            last, prev = v[-WINDOW:].mean(), v[-2 * WINDOW:-WINDOW].mean()
            row["gain_last_window_pct"] = float(100 * (prev - last) / last)
        rows.append(row)
    at_limit = [r for r in rows if r["stop_reason"] == "max_epochs"]
    out = {"window_epochs": WINDOW, "n_runs": len(rows),
           "by_stop_reason": {k: sum(r["stop_reason"] == k for r in rows) for k in sorted({str(r["stop_reason"]) for r in rows})},
           "max_gain_last_window_pct_at_limit": max((r["gain_last_window_pct"] for r in at_limit
                                                     if r.get("gain_last_window_pct") is not None), default=None),
           "runs": rows, "not_training_runs": skipped}
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(rows)} runs; stop reasons {out['by_stop_reason']}; not training runs: {skipped}")
    print(f"{'run stopped at the epoch limit':40s} {'ep':>4s} {'best':>4s} {'best_val':>9s} {'lr first->last':>20s} {'gain %':>7s}")
    for r in at_limit:
        print(f"{r['run']:40s} {r['epochs_run']:4d} {r['best_epoch']:4d} {r['best_val_loss']:9.5f} "
              f"{r['first_lr']:9.2e}->{r['last_lr']:9.2e} {r.get('gain_last_window_pct', float('nan')):7.3f}")


if __name__ == "__main__":
    main()
