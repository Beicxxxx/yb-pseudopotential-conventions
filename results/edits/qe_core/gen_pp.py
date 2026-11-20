"""Extract pslibrary ld1.x inputs (PBE, scalar relativistic) for the named PPs, uncommenting blocks, and run ld1.x."""
import pathlib, re, subprocess, sys

LIB = pathlib.Path.home() / "pslibrary"
OUT = pathlib.Path.home() / "pp"
OUT.mkdir(exist_ok=True)
WANT = ["Na.$fct-spn-kjpaw_psl.0.2", "N.$fct-n-kjpaw_psl.0.1", "O.$fct-n-kjpaw_psl.0.1", "P.$fct-n-kjpaw_psl.0.1",
        "S.$fct-n-kjpaw_psl.0.1", "Se.$fct-n-kjpaw_psl.0.2", "Te.$fct-dn-kjpaw_psl.0.3.1",
        "Yb.$fct-spdn-kjpaw_psl.0.3.1", "Yb.$fct-spn-kjpaw_psl.0.3.1"]
text = (LIB / "paw_ps_collection.job").read_text() + "\n" + (LIB / "paw_lan_collection.job").read_text()
lines = [l[1:] if l.startswith("#") and not l.startswith("##") else l for l in text.splitlines()]
for name in WANT:
    start = next(i for i, l in enumerate(lines) if l.startswith(f"cat > {name}.in << EOF"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == "EOF")
    body = "\n".join(lines[start + 1:end]).replace("$fct", "pbe").replace("$gfun", "PBE").replace("$nrel", "1") + "\n"
    fn = name.replace("$fct", "pbe")
    (OUT / f"{fn}.in").write_text(body)
    r = subprocess.run(["ld1.x"], input=body, capture_output=True, text=True, cwd=OUT)
    (OUT / f"{fn}.out").write_text(r.stdout + r.stderr)
    ok = (OUT / f"{fn}.UPF").exists()
    ghost = "ghost" in r.stdout.lower()
    errs = [l for l in r.stdout.splitlines() if "error" in l.lower() or "warning" in l.lower()][:3]
    print(f"{fn}: UPF {ok}, ghost-mention {ghost}, {errs}")
