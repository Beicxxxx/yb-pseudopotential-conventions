"""Put the edited Yb embedding row of one MACE parent into another MACE parent, without training.

Question: does the response of the Yb(II) compounds follow the edited row or the frozen parent network?
Donor: a base model and its embedding-row edit (E_emb of that base). The entries that differ between the two must
all lie in node_embedding.linear.weight (the Yb row); otherwise the tool stops. Recipient: another base model with
the same element table and the same shape of that tensor. Two models are written:
  row     recipient with the donor's edited values in those entries
  delta   recipient with (donor edited - donor base) added to its own values in those entries (float64)
Every other tensor entry of each written model is bit-identical to the recipient base (checked).
The two parents were trained separately, so their embedding spaces need not be aligned: a transplant that does
not remove the Yb(III) excess says that the row has no meaning outside its own network, not that the edit fails.

Usage (MACE env, CPU):
  python -I scripts/edits/transplant_row.py --donor-base PATH --donor-edited PATH --recipient-base PATH
         --out-dir DIR --name LABEL
Outputs: <out-dir>/<name>_row.model, <out-dir>/<name>_delta.model, <out-dir>/<name>_summary.json.
"""
import argparse
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import train_common as tc  # noqa: E402
import edit_masks as mk  # noqa: E402
from interpolate_row import differing_entries  # noqa: E402

ROW = "node_embedding.linear.weight"


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor-base", required=True)
    ap.add_argument("--donor-edited", required=True)
    ap.add_argument("--recipient-base", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    donor_base, donor_edit, rec_base = load(args.donor_base), load(args.donor_edited), load(args.recipient_base)
    diff = differing_entries(donor_base, donor_edit)
    if set(diff) != {ROW}:
        raise SystemExit(f"the donor edit differs from its base in {sorted(diff)}: not an embedding-row edit")
    d = diff[ROW]
    zd, zr = [int(z) for z in donor_base.atomic_numbers], [int(z) for z in rec_base.atomic_numbers]
    if zd != zr:
        raise SystemExit("donor and recipient have different element tables")
    sd, se, sr = donor_base.state_dict(), donor_edit.state_dict(), rec_base.state_dict()
    if sr[ROW].shape != sd[ROW].shape:
        raise SystemExit(f"{ROW}: shape differs between donor and recipient")
    summary = {"task": "edits", "tool": "transplant_row", "donor_base": tc.rel(args.donor_base),
               "donor_base_sha256": tc.sha256(args.donor_base), "donor_edited": tc.rel(args.donor_edited),
               "donor_edited_sha256": tc.sha256(args.donor_edited), "recipient_base": tc.rel(args.recipient_base),
               "recipient_base_sha256": tc.sha256(args.recipient_base), "n_entries": int(d.sum()),
               "donor_update_norm": float(((se[ROW] - sd[ROW])[d].double() ** 2).sum() ** 0.5),
               "row_distance_donor_base_to_recipient_base": float(((sd[ROW] - sr[ROW])[d].double() ** 2).sum() ** 0.5),
               "cosine_donor_row_recipient_row": float(torch.nn.functional.cosine_similarity(
                   sd[ROW][d].double(), sr[ROW][d].double(), dim=0)),
               "models": {}, "versions": tc.package_versions()}
    ok = True
    for mode in ("row", "delta"):
        model = load(args.recipient_base)
        so = model.state_dict()
        with torch.no_grad():
            new = se[ROW][d] if mode == "row" else sr[ROW][d].double() + (se[ROW][d].double() - sd[ROW][d].double())
            so[ROW][d] = new.to(so[ROW].dtype)      # state_dict tensors share memory with the model
        path = out_dir / f"{args.name}_{mode}.model"
        torch.save(model, path)
        check = mk.check_outside_identical(load(path), rec_base, {ROW: d})
        ok &= check["ok"]
        summary["models"][mode] = {"file": tc.rel(path), "sha256": tc.sha256(path), "outside_identical": check["ok"],
                                   "n_entries_changed": check["n_entries_changed_inside"],
                                   "update_norm": float(((load(path).state_dict()[ROW] - sr[ROW])[d].double() ** 2).sum() ** 0.5)}
        print(f"{mode}: {path.name}, entries changed {check['n_entries_changed_inside']}, outside identical {check['ok']}, "
              f"update norm {summary['models'][mode]['update_norm']:.4f}", flush=True)
    tc.write_json(out_dir / f"{args.name}_summary.json", summary)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
