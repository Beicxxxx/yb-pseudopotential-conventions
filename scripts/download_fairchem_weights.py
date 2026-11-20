"""Download the eqV2 / eSEN OMat24-release checkpoints (gated, OMat24 License) and check SHA-256.

The author must first accept the OMat24 License on https://huggingface.co/facebook/OMAT24 and set a
read token in HF_TOKEN (process environment or, on Windows, the user-level environment). The token is
never printed or written. Weights go to weights/fairchem/ (git-ignored); checksums are recorded in
envs/fairchem/WEIGHTS.sha256. Run with the fairchem environment's Python.

Usage:
    python scripts/download_fairchem_weights.py [--record] [--include-oam]
"""
import argparse
import hashlib
import os
import pathlib
import shutil
import sys

from huggingface_hub import hf_hub_download

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEST = ROOT / "weights" / "fairchem"
SUMS = ROOT / "envs" / "fairchem" / "WEIGHTS.sha256"
REPO = "facebook/OMAT24"
CORE = ["eqV2_31M_mp.pt", "eqV2_31M_omat.pt", "esen_30m_mptrj.pt", "esen_30m_omat.pt"]
OAM = ["eqV2_31M_omat_mp_salex.pt", "esen_30m_oam.pt"]  # exploratory mixed-convention analogues


def token():
    t = os.environ.get("HF_TOKEN")
    if not t and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
                t = winreg.QueryValueEx(h, "HF_TOKEN")[0]
        except OSError:
            t = None
    if not t:
        sys.exit("HF_TOKEN not found")
    return t


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--include-oam", action="store_true")
    a = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    sums = {}
    if SUMS.exists():
        for line in SUMS.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                d, n = line.split(maxsplit=1)
                sums[n.strip()] = d
    names = CORE + (OAM if a.include_oam else [])
    tok = token()
    failed = False
    for name in names:
        dest = DEST / name
        if not dest.exists():
            print("GET", name, flush=True)
            src = hf_hub_download(REPO, name, token=tok)
            shutil.copyfile(src, dest)
        d = sha256(dest)
        if name in sums:
            ok = sums[name] == d
            failed |= not ok
            print(("OK  " if ok else "BAD ") + name, d)
        elif a.record:
            sums[name] = d
            print("REC ", name, d)
        else:
            failed = True
            print("NEW ", name, d, "(rerun with --record)")
    if a.record:
        SUMS.write_text("# SHA-256 of fairchem checkpoints in weights/fairchem/ (never committed)\n"
                        + "".join(f"{d}  {n}\n" for n, d in sorted(sums.items())), encoding="utf-8")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
