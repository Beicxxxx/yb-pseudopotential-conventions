"""Write one of the two Yb rows of a trained N_emb model into the Nequix start checkpoint, without training.

Question: how much of the effect of the joint edit N_emb does each first-layer row reproduce on its own? The models
N_emb_skip and N_emb_nbr are trained apart and do not answer it (their rows differ from the rows of N_emb). Here the
rows of N_emb itself are taken apart (a counterfactual split of a joint fit, not two separate edits):
  skip   start checkpoint with the Yb row of layers.0.skip.weight of the donor (256 entries)
  nbr    start checkpoint with the Yb row of layers.0.linear_1.weight of the donor (89 entries)
The donor must differ from the start checkpoint in these two rows only; every entry of a written model outside its
row is bit-identical to the start checkpoint (checked). The model is not linear in the rows, so the two parts need
not add up to the joint edit.

Usage (Nequix env, CPU):
  python -I scripts/edits/nequix_split_row.py --donor results/edits/N_emb/<seed>/train/N_emb.pt --out-dir DIR
Outputs: <out-dir>/N_emb_part_skip.pt, <out-dir>/N_emb_part_nbr.pt, <out-dir>/N_emb_part_summary.json.
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import nequix_edit as ne  # noqa: E402
import train_common as tc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", required=True)
    ap.add_argument("--start", default=str(ne.PREP_DIR / ne.START_NAME))
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start, config = ne.load(args.start)
    donor, _ = ne.load(args.donor)
    sd_start, sd_donor = start.state_dict(), donor.state_dict()
    both = ne.yb_masks(start, config, part="emb")
    chk = ne.check_outside_identical(sd_donor, sd_start, both)
    if not chk["ok"] or chk["n_entries_changed_inside"] != ne.n_true(both):
        raise SystemExit(f"the donor is not an edit of the two Yb rows of the start checkpoint: {chk}")
    summary = {"task": "edits", "tool": "nequix_split_row", "donor": tc.rel(args.donor),
               "donor_sha256": tc.sha256(args.donor), "start_checkpoint": tc.rel(args.start),
               "start_checkpoint_sha256": tc.sha256(args.start), "models": {}, "versions": tc.package_versions()}
    ok = True
    for part, name in ne.ROWS.items():
        mask = {name: both[name]}
        path = out_dir / f"N_emb_part_{part}.pt"
        ne.save_edited(args.start, mask, {name: sd_donor[name]}, path)
        written, _ = ne.load(path)
        check = ne.check_outside_identical(written.state_dict(), sd_start, mask)
        m = both[name]
        same_as_donor = bool((written.state_dict()[name][m] == sd_donor[name][m]).all())
        ok &= check["ok"] and same_as_donor and check["n_entries_changed_inside"] == int(m.sum())
        summary["models"][part] = {"file": tc.rel(path), "sha256": tc.sha256(path), "parameter": name,
                                   "n_entries": int(m.sum()), "n_entries_changed": check["n_entries_changed_inside"],
                                   "outside_identical": check["ok"], "row_equals_donor": same_as_donor,
                                   "update_norm": float(((sd_donor[name] - sd_start[name])[m].double() ** 2).sum() ** 0.5)}
        print(f"{part}: {path.name}, entries changed {check['n_entries_changed_inside']}/{int(m.sum())}, "
              f"outside identical {check['ok']}, row equals donor {same_as_donor}", flush=True)
    tc.write_json(out_dir / "N_emb_part_summary.json", summary)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
