"""Substitute every program this prototype produced into the reference submission and run the official verifier."""
import csv, json, glob, os, subprocess, re
from elflib import *
PZ = load_puzzles(); SUB = load_sub()
mine = {}
for p in sorted(glob.glob("work/scored_*.json")):
    m = re.match(r"work/(scored_\d+)(\.anneal)?\.json", p.replace("\\", "/"))
    if not m: continue
    pid = m.group(1); prog = json.load(open(p))
    try: n = replay(PZ[pid], prog)
    except ValueError as e: print("INVALID", p, e); continue
    kind = "anneal" if m.group(2) else "construct"
    # keep the construct program if both exist (it is the independent, from-scratch one)
    if pid not in mine or kind == "construct": mine[pid] = (kind, prog, n)
out = "submission_prototype_check.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["id", "program"])
    for pid in PZ:
        prog = mine[pid][1] if pid in mine else SUB[pid]
        w.writerow([pid, json.dumps(prog, separators=(",", ":"))])
exp = sum(len(SUB[p]) for p in PZ) + sum(n - len(SUB[pid]) for pid, (k, pr, n) in mine.items())
r = subprocess.run([os.path.join(ROOT, "target", "release", "elf-calc.exe"), "verify", "--input", PUZ, "--submission", out], capture_output=True, text=True)
print("substituted:", {pid: (k, n, len(SUB[pid])) for pid, (k, pr, n) in mine.items()})
print("expected total", exp); print(r.stdout.strip()[:300]); print(r.stderr.strip()[:300])
json.dump(dict(substituted={pid: dict(kind=k, length=n, reference=len(SUB[pid])) for pid, (k, pr, n) in mine.items()}, expected_total=exp, verifier_stdout=r.stdout.strip()[:400]), open("official_check.json", "w"), indent=1)
