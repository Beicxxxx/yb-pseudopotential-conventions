"""Query the Materials Project for Yb metadata (environment set-up, the selection stage). No model is run.

1. Current MP: how many Yb-containing materials exist (non-deprecated and deprecated).
2. Yb task documents: which POTCAR each one used (input.potcar_spec), grouped by last-update
   date, to check directly that pre-2023-05 Yb calculations used Yb_2.

The API key is read from the environment (MP_API_KEY) or, on Windows, from the user-level
environment in the registry. It is never printed or written to disk.
Output: data/processed/mp_yb_check.json
"""
import collections
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "mp_yb_check.json"


def api_key():
    key = os.environ.get("MP_API_KEY")
    if not key and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = winreg.QueryValueEx(k, "MP_API_KEY")[0]
        except OSError:
            key = None
    if not key:
        sys.exit("MP_API_KEY not found")
    return key


def potcar_titles(doc):
    inp = doc.get("input") or {}
    spec = inp.get("potcar_spec") or []
    titles = [s.get("titel") or s.get("symbol") for s in spec if isinstance(s, dict)]
    if not titles:
        titles = inp.get("potcar") or []
    return [t for t in titles if t and "Yb" in t]


def main():
    from mp_api.client import MPRester
    result = {}
    with MPRester(api_key(), mute_progress_bars=True) as mpr:
        live = mpr.materials.summary.search(elements=["Yb"], deprecated=False,
                                            fields=["material_id"])
        dep = mpr.materials.summary.search(elements=["Yb"], deprecated=True,
                                           fields=["material_id"])
        result["summary_yb_non_deprecated"] = len(live)
        result["summary_yb_deprecated"] = len(dep)

        tasks = mpr.materials.tasks.search(elements=["Yb"], fields=["task_id", "input", "completed_at"])
        counts = collections.Counter()
        dates = collections.defaultdict(list)
        task_potcar = {}
        for t in tasks:
            d = t.model_dump() if hasattr(t, "model_dump") else dict(t)
            titles = potcar_titles(d) or ["<no POTCAR info>"]
            task_potcar[str(d.get("task_id"))] = titles[0]
            counts[titles[0]] += 1
            if d.get("completed_at"):
                dates[titles[0]].append(str(d["completed_at"])[:10])
        result["yb_tasks_total"] = len(tasks)
        result["yb_task_completed_range"] = {
            k: {"min": min(v), "max": max(v), "n_dated": len(v),
                "n_before_2022-10-01": sum(x < "2022-10-01" for x in v)}
            for k, v in dates.items()}
        result["yb_task_potcar_counts"] = dict(counts)

        # POTCAR behind the energy of each live Yb material (its "energy" origin task)
        mats = mpr.materials.summary.search(elements=["Yb"], deprecated=False,
                                            fields=["material_id", "origins"])
        origin_counts = collections.Counter()
        missing = 0
        for m in mats:
            d = m.model_dump() if hasattr(m, "model_dump") else dict(m)
            tid = None
            for o in d.get("origins") or []:
                if o.get("name") in ("energy", "structure"):
                    tid = str(o.get("task_id"))
                    if o.get("name") == "energy":
                        break
            title = task_potcar.get(tid)
            if title is None:
                missing += 1
            else:
                origin_counts[title] += 1
        result["live_material_energy_task_potcar"] = dict(origin_counts)
        result["live_material_origin_task_not_in_yb_tasks"] = missing
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
