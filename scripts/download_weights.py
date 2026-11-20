"""Download MACE foundation-model weights into weights/ and check SHA-256.

Weights are never committed (see .gitignore). Checksums live in envs/mace/WEIGHTS.sha256.
URLs are the ones shipped in mace-torch 0.3.17 (mace.calculators.foundations_models).

MACE-OMAT-0 is released under the Academic Software License (ASL); it is downloaded only
with --accept-asl, which records that the author accepted that licence.

Usage:
    python scripts/download_weights.py                 # MIT models only
    python scripts/download_weights.py --accept-asl    # also MACE-OMAT-0 (ASL)
    python scripts/download_weights.py --record        # write missing checksums
"""
import argparse
import hashlib
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
SUMS = ROOT / "envs" / "mace" / "WEIGHTS.sha256"

MODELS = {
    # key: (url, licence)
    "mace-mp-0-medium": (
        "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-03-mace-128-L1_epoch-199.model",
        "MIT"),
    "mace-mpa-0-medium": (
        "https://github.com/ACEsuit/mace-mp/releases/download/mace_mpa_0/mace-mpa-0-medium.model",
        "MIT"),
    "mace-omat-0-medium": (
        "https://github.com/ACEsuit/mace-mp/releases/download/mace_omat_0/mace-omat-0-medium.model",
        "ASL"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sums():
    sums = {}
    if SUMS.exists():
        for line in SUMS.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                digest, name = line.split(maxsplit=1)
                sums[name.strip()] = digest
    return sums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-asl", action="store_true")
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args()
    WEIGHTS.mkdir(exist_ok=True)
    sums = read_sums()
    failed = False
    for key, (url, licence) in MODELS.items():
        if licence == "ASL" and not args.accept_asl:
            print(f"SKIP {key}: ASL licence not accepted (pass --accept-asl)")
            continue
        name = f"{key}.model"
        dest = WEIGHTS / name
        if not dest.exists():
            print(f"GET  {key} <- {url}")
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dest)
        digest = sha256(dest)
        if name in sums:
            ok = sums[name] == digest
            failed |= not ok
            print(f"{'OK  ' if ok else 'BAD '} {name} {digest}")
        elif args.record:
            sums[name] = digest
            print(f"REC  {name} {digest}")
        else:
            failed = True
            print(f"NEW  {name} {digest} (no recorded checksum; rerun with --record)")
    if args.record:
        lines = ["# SHA-256 of MACE weights in weights/ (never committed)"]
        lines += [f"{d}  {n}" for n, d in sorted(sums.items())]
        SUMS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
