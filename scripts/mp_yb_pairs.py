"""Count Yb task run types per POTCAR and Yb_2/Yb_3 pairs per material (selection stage). No model run.

Pairs: a live MP material whose task_ids include at least one GGA/GGA+U task with Yb_2 and one
with Yb_3. Output: data/processed/mp_yb_pairs.json. The API key is read as in mp_yb_check.py.
"""
import collections
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mp_yb_check import api_key, potcar_titles  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "mp_yb_pairs.json"


def short(title):
    return title.split()[1] if title and len(title.split()) > 1 else str(title)


def main():
    from mp_api.client import MPRester
    with MPRester(api_key(), mute_progress_bars=True) as mpr:
        tasks = mpr.materials.tasks.search(elements=["Yb"], fields=["task_id", "input", "calc_type"])
        info = {}
        by = collections.Counter()
        for t in tasks:
            d = t.model_dump() if hasattr(t, "model_dump") else dict(t)
            pot = short((potcar_titles(d) or ["none"])[0])
            ct = str(d.get("calc_type") or "unknown")
            run = ct.split()[0] if ct != "unknown" else "unknown"
            info[str(d.get("task_id"))] = (pot, run)
            by[f"{pot} | {run}"] += 1
        mats = mpr.materials.search(elements=["Yb"], deprecated=False, fields=["material_id", "task_ids"])
        pairs = 0
        pair_examples = []
        for m in mats:
            d = m.model_dump() if hasattr(m, "model_dump") else dict(m)
            kinds = {info.get(str(t)) for t in d.get("task_ids") or []}
            gga = {"GGA", "GGA+U"}
            has2 = any(k and k[0] == "Yb_2" and k[1] in gga for k in kinds)
            has3 = any(k and k[0] == "Yb_3" and k[1] in gga for k in kinds)
            if has2 and has3:
                pairs += 1
                if len(pair_examples) < 5:
                    pair_examples.append(str(d.get("material_id")))
    result = {"task_counts_by_potcar_and_run_type": dict(sorted(by.items())),
              "live_materials": len(mats),
              "live_materials_with_gga_yb2_and_yb3_tasks": pairs,
              "pair_examples": pair_examples}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
