"""Edit stage, training side (blocks A to F): shared paths and helpers.

Nothing here changes a file of the fingerprint stage or the initial edit stage. Data locations:
  DATA  large external data root (env EDITS_DATA, else EDITS_INITIAL_DATA, else external_data/):
        DATA/edits_initial/S_edit_{train,val,test}_aligned.extxyz, DATA/omat24/sets/*.extxyz, DATA/mptrj/*.
  PREP  prepared inputs of the edit stage (env EDITS_PREP, else results/edits/prep): reverse set, distillation set,
        alignments and E_E0 checkpoints of the other base models. *.model and *.extxyz there are never committed.
"""
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

DATA = pathlib.Path(os.environ.get("EDITS_DATA") or os.environ.get("EDITS_INITIAL_DATA")
                    or "external_data")
PREP = pathlib.Path(os.environ.get("EDITS_PREP") or ROOT / "results" / "edits" / "prep")
WEIGHTS = ROOT / "weights"
R28 = ROOT / "results" / "edits"

FROZEN_SEED = 20261106
EXISTING_SEEDS = (20261106, 20261110, 20261111)   # frozen run and the two initial-edit replicates
NEW_SEEDS = (20261112, 20261113)                  # added by edit-stage block A


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_text(path, text):
    """Text file with LF line ends on every platform (write_text on Windows would give CRLF)."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def write_json(path, obj, indent=1):
    write_text(path, json.dumps(obj, indent=indent, default=_json_default) + "\n")


def append_jsonl(path, rec):
    with open(path, "ab") as fh:
        fh.write((json.dumps(rec, default=_json_default) + "\n").encode("utf-8"))


def _json_default(x):
    import numpy as np
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, pathlib.PurePath):
        return x.as_posix()
    raise TypeError(type(x))


def rel(path):
    """Repository-relative POSIX path when the file is inside the repository, else the path as given."""
    p = pathlib.Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def gpu_info(device="cuda"):
    """GPU model as nvidia-smi reports it (recorded for every training run)."""
    out = {"device": device, "nvidia_smi": None, "torch_device_name": None}
    try:
        import torch
        if device.startswith("cuda") and torch.cuda.is_available():
            out["torch_device_name"] = torch.cuda.get_device_name(0)
    except Exception as e:  # noqa: BLE001
        out["torch_error"] = repr(e)
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            out["nvidia_smi"] = [x.strip() for x in r.stdout.strip().splitlines()]
    except Exception as e:  # noqa: BLE001
        out["nvidia_smi_error"] = repr(e)
    return out


def package_versions(names=("torch", "mace-torch", "e3nn", "numpy", "ase", "torch-geometric", "nequix", "ijson",
                            "pymatgen", "matscipy")):
    import importlib.metadata as md
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for n in names:
        try:
            out[n] = md.version(n)
        except md.PackageNotFoundError:
            pass
    try:
        import torch
        out["torch_cuda"] = torch.version.cuda
        out["cudnn"] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        pass
    return out


def git_commit():
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def host_info():
    return {"host": platform.node(), "os": platform.system()}
