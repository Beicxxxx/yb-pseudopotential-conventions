"""YbN pair with Gaussian smearing (charge-conserving check of the MV-smearing artefact). Writes into qe4/in/."""
import pathlib, re
S = pathlib.Path("work")  # local working folder of the run (the machine-specific path is removed)
OUT = S / "qe4" / "in"
OUT.mkdir(parents=True, exist_ok=True)


def gauss(t, prefix):
    t = re.sub(r"smearing\s*=\s*'mv'", "smearing = 'gaussian'", t)
    t = re.sub(r"prefix\s*=\s*'[^']*'", f"prefix = '{prefix}'", t)
    return t.replace("\r\n", "\n")


jobs = []
for tag in ("yb2", "yb3"):
    t = (S / "qe" / "inputs2" / f"YbN_{tag}.in").read_text()
    n = f"gauss_YbN_{tag}"
    (OUT / f"{n}.in").write_bytes(gauss(t, n).encode())
    jobs.append(n)
    if tag == "yb2":
        n = f"gauss_spin_YbN_{tag}"
        t2 = gauss(t, n).replace("&SYSTEM\n", "&SYSTEM\n   nspin = 2\n   starting_magnetization(1) = 0.5\n   starting_magnetization(2) = 0.1\n", 1)
        (OUT / f"{n}.in").write_bytes(t2.encode())
        jobs.append(n)
for f in sorted((S / "qe" / "eos2").glob("eos_*.in")):
    n = "gauss_eos_" + f.stem.split("_", 1)[1]
    (OUT / f"{n}.in").write_bytes(gauss(f.read_text(), n).encode())
    jobs.append(n)
(OUT / "jobs.txt").write_bytes(("\n".join(jobs) + "\n").encode())
print(jobs)
