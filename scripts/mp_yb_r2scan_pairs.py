"""Materials Project materials with an r2SCAN relaxation under Yb_2 and another under Yb_3 (edit stage). No model run.

scripts/mp_yb_pairs.py looked for Yb_2/Yb_3 pairs among GGA/GGA+U tasks, where none can exist (every Yb_3 task of
the Materials Project is r2SCAN; checked with scripts/mp_yb_pairs.py). Here a pair is a material (live or deprecated) whose task_ids
include at least one r2SCAN structure optimisation with the Yb_2 POTCAR and one with Yb_3. For every pair the final
structure of each task is kept, so that the mean Yb-X first-shell distance of the two conventions can be compared on
the same material with the same functional. The API key is read as in mp_yb_check.py.

Usage: envs/mace/.venv/Scripts/python.exe -I scripts/mp_yb_r2scan_pairs.py
Output: data/processed/mp_yb_r2scan_pairs.json
"""
import collections
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mp_yb_check import api_key, potcar_titles  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "mp_yb_r2scan_pairs.json"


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
            info[str(d.get("task_id"))] = (pot, ct)
            by[f"{pot} | {ct}"] += 1
        pairs = []
        for deprecated in (False, True):
            mats = mpr.materials.search(elements=["Yb"], deprecated=deprecated,
                                        fields=["material_id", "task_ids", "formula_pretty"])
            for m in mats:
                d = m.model_dump() if hasattr(m, "model_dump") else dict(m)
                tids = [str(t) for t in d.get("task_ids") or []]
                opt = [(t, info.get(t)) for t in tids if info.get(t) and "r2SCAN" in info[t][1]
                       and "Optimization" in info[t][1]]
                t2 = [t for t, k in opt if k[0] == "Yb_2"]
                t3 = [t for t, k in opt if k[0] == "Yb_3"]
                if t2 and t3:
                    pairs.append({"material_id": str(d.get("material_id")), "formula": d.get("formula_pretty"),
                                  "deprecated": deprecated, "tasks_yb2": t2, "tasks_yb3": t3})
        for p in pairs:
            for key in ("tasks_yb2", "tasks_yb3"):
                docs = mpr.materials.tasks.search(task_ids=p[key], fields=["task_id", "output", "completed_at"])
                p[key.replace("tasks", "structures")] = []
                for doc in docs:
                    dd = doc.model_dump() if hasattr(doc, "model_dump") else dict(doc)
                    s = (dd.get("output") or {}).get("structure")
                    if s is not None:
                        p[key.replace("tasks", "structures")].append(
                            {"task_id": str(dd.get("task_id")), "completed_at": str(dd.get("completed_at")),
                             "structure": s.as_dict() if hasattr(s, "as_dict") else s})
    result = {"task_counts_by_potcar_and_calc_type": dict(sorted(by.items())),
              "n_pairs": len(pairs), "pairs": pairs}
    OUT.write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"n_pairs": len(pairs), "formulas": [p["formula"] for p in pairs][:60]}, indent=1))


if __name__ == "__main__":
    main()
