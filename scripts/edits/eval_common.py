"""Edit-stage block G (evaluation breadth): shared paths and helpers of scripts/edits/eval_*.py.

Nothing here changes a file of the selection stage or the fingerprint stage. The COD access functions and the entry filter are
imported from scripts/build_cod_sets.py (same endpoint, same retry and sleep, same cache folder
data/raw/cod/queries/); the shell functions come from scripts/fingerprint_inputs.py.
"""
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

RAW = ROOT / "data" / "raw" / "cod"
P28 = ROOT / "data" / "processed" / "edits"
R28 = ROOT / "results" / "edits" / "eval"
WEIGHTS = ROOT / "weights"

LN = ["La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]  # no Pm in COD
Z = {"La": 57, "Ce": 58, "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65,
     "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71}
# Same "clean" lanthanides as scripts/fingerprint_analyse.py (no Ce, Eu, Gd, Yb).
CLEAN = {"La", "Pr", "Nd", "Pm", "Sm", "Tb", "Dy", "Ho", "Er", "Tm", "Lu"}
PNICTOGENS = {"P", "As", "Sb", "Bi"}

# Published MACE models by the names of scripts/fingerprint_relax.py (make_calc).
PUBLISHED = {"mace_mp": "mace-mp-0-medium.model", "mace_mpa": "mace-mpa-0-medium.model",
             "mace_omat": "mace-omat-0-medium.model"}


def cod_query(params, timeout=60):
    """Rows of one COD query: endpoint, parameters, cache file (data/raw/cod/queries/, raw response
    saved unmodified) and row parsing of build_cod_sets.cod, which is called for the parsing. Only the
    download differs: a time-out of 60 s instead of 300 s and a pause of 3 s x attempt instead of
    10 s x attempt before a retry (8 attempts). Reason: on 2026-11-12 about half of the connections
    from this network were reset at once (WinError 10054) and some stalled; the server answered the
    next attempt in 5 to 8 s. The pause of 0.5 s after every download is kept."""
    import time
    import urllib.parse
    import urllib.request

    import build_cod_sets as b
    query = urllib.parse.urlencode({**params, "format": "csv"})
    cache = b.QCACHE / (query.replace("&", "__").replace("=", "-").replace("+", "_").replace("%", "") + ".csv")
    if not cache.exists():
        url = "https://www.crystallography.net/cod/result?" + query
        for attempt in range(8):
            try:
                with urllib.request.urlopen(url, timeout=timeout) as r:
                    data = r.read()
                if not data.lstrip().startswith(b"#") and b"file," not in data[:200]:
                    raise RuntimeError("unexpected response")
                break
            except Exception as e:  # the COD sometimes drops connections; retry, then fail loudly
                last = e
                time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError(f"COD query failed: {params}: {last}")
        b.QCACHE.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
        time.sleep(0.5)
    return b.cod(params)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_text(path, text):
    """Text file with LF line ends on every platform."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def write_json(path, obj, indent=1):
    write_text(path, json.dumps(obj, indent=indent, default=float) + "\n")


def write_csv(path, rows, keys=None):
    import csv
    import io
    keys = keys or list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    write_text(path, buf.getvalue())


def read_csv(path):
    import csv
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def abs_path(path):
    """A path given relative to the repository root, as an absolute path."""
    path = pathlib.Path(path)
    return path if path.is_absolute() else ROOT / path


def model_tag(model):
    """Tag of a model argument: a fingerprint name (mace_mp, ...) or a path to a .model file (its stem)."""
    return model if not model.endswith(".model") else pathlib.Path(model).stem.replace(".", "_")


def make_calc(model, device="cuda", head=""):
    """Calculator for a fingerprint model name, for the path of an edited Nequix .pt file (float32), or for the path of a MACE .model file (float64, the
    hardware rule of the edit stage). head: head name of a multihead model file (E_ref of
    the initial edit stage uses "Default", scripts/edits_initial_relax.py)."""
    if model.endswith(".pt"):      # an edited Nequix model of scripts/edits/nequix_edit.py (Nequix env, float32)
        from nequix.calculator import NequixCalculator
        path = pathlib.Path(model)
        if not path.is_absolute():
            path = ROOT / path
        return NequixCalculator(model_path=str(path), backend="torch", use_kernel=False), "float32"   # as fingerprint_relax.make_calc
    if model.endswith(".model"):
        from mace.calculators import MACECalculator
        path = pathlib.Path(model)
        if not path.is_absolute():
            path = ROOT / path
        kw = {"head": head} if head else {}
        return MACECalculator(model_paths=str(path), device=device, default_dtype="float64", **kw), "float64"
    if model in PUBLISHED and device != "cuda":
        from mace.calculators import MACECalculator
        return MACECalculator(model_paths=str(WEIGHTS / PUBLISHED[model]), device=device,
                              default_dtype="float64"), "float64"
    from fingerprint_relax import make_calc as fingerprint_make_calc
    return fingerprint_make_calc(model)


def host_info():
    import platform
    import torch
    return {"host": platform.node(), "os": platform.system(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def load_inputs(keys=None, sets=None, inputs_dir=None):
    """Frames and shells of data/processed/edits/ (default) or of another folder with inputs.extxyz and
    shells.json in the same format (results/fingerprint/inputs, read-only)."""
    from ase.io import read
    inp = pathlib.Path(inputs_dir) if inputs_dir else P28
    if not inp.is_absolute():
        inp = ROOT / inp
    shells = json.loads((inp / "shells.json").read_text(encoding="utf-8"))
    frames = read(inp / "inputs.extxyz", ":")
    for a in frames:
        a.info["key"] = str(a.info["key"])  # extxyz reads a numeric key back as an integer
    if keys:
        wanted = set(keys)
    else:
        wanted = {k for k, v in shells.items() if not sets or set(sets) & set(v["sets"])}
    missing = wanted - set(shells)
    if missing:
        raise KeyError(f"keys not in {inp / 'shells.json'}: {sorted(missing)}")
    return [a for a in frames if a.info["key"] in wanted], shells


def add_model_args(ap):
    """Arguments shared by the property scripts (model, structure list, start structures)."""
    ap.add_argument("--model", required=True, help="fingerprint model name or path of a MACE .model file")
    ap.add_argument("--tag", default="", help="output name; default: the model name or the file stem")
    ap.add_argument("--head", default="", help="head of a multihead MACE file (E_ref: Default)")
    ap.add_argument("--sets", default="", help="comma list; empty = every set")
    ap.add_argument("--keys", default="", help="comma list of keys; overrides --sets")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--inputs-dir", default="",
                    help="folder with inputs.extxyz and shells.json; default data/processed/edits")
    ap.add_argument("--relax-dir", default=str(R28 / "relax"),
                    help="folder with <tag>.jsonl and <tag>/<key>.extxyz of eval_relax.py")
    ap.add_argument("--relax-tag", default="",
                    help="tag of the relaxations to start from; default: the tag of this run")
    ap.add_argument("--allow-nonconverged", action="store_true",
                    help="also run on a start structure whose relaxation did not converge (flagged)")


def start_structures(args, tag):
    """Relaxed start structures of this model: list of (key, atoms, relax record). A property of a model
    is taken at that model's own relaxed structure. Keys without a relaxation are reported and skipped."""
    from ase.io import read
    frames, shells = load_inputs(keys=args.keys.split(",") if args.keys else None,
                                 sets=args.sets.split(",") if args.sets else None,
                                 inputs_dir=args.inputs_dir or None)
    rdir = pathlib.Path(args.relax_dir)
    if not rdir.is_absolute():
        rdir = ROOT / rdir
    rtag = args.relax_tag or tag
    log = rdir / f"{rtag}.jsonl"
    recs = {}
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["key"]] = r
    out = []
    for a in sorted(frames, key=len):
        key = a.info["key"]
        r = recs.get(key)
        if r is None or not (rdir / rtag / f"{key}.extxyz").exists():
            print(f"{tag} {key}: no relaxation in {rdir / rtag}; skipped", flush=True)
            continue
        if (not r["converged"] or r.get("error")) and not args.allow_nonconverged:
            print(f"{tag} {key}: relaxation not converged; skipped (use --allow-nonconverged)", flush=True)
            continue
        atoms = read(rdir / rtag / f"{key}.extxyz")
        atoms.info = {"key": key}
        out.append((key, atoms, r))
    return out, shells


def done_keys(path):
    if not pathlib.Path(path).exists():
        return set()
    return {json.loads(line)["key"] for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()}


def append_jsonl(path, rec):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, default=float) + "\n")
