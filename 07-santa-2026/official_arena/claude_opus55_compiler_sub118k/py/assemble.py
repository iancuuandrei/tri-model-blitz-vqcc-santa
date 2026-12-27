"""Assemble best-of submission from candidate CSVs, verify, write results JSON."""
import sys, os, json, glob, hashlib, subprocess, collections, time
sys.path.insert(0, os.path.dirname(__file__))
from common import *
P = load_puzzles()
C = json.load(open(WS + r"\out\cats.json"))
BASELINE = ROOT + r"\results\official\sub_official_superfusion_v3.csv"
cands = [WS + r"\out\donor_min.csv"] + sorted(glob.glob(WS + r"\out\pipe_*.csv")) + sorted(glob.glob(WS + r"\out\lns_*.csv")) + sorted(glob.glob(WS + r"\out\polish_*.csv"))
cands += sys.argv[1:]
best, src = {}, {}
for f in cands:
    if not os.path.exists(f): continue
    try: S = load_sub(f)
    except Exception as e: print("skip", f, e); continue
    nw = 0
    for i, prog in S.items():
        if i not in P: continue
        if i in best and len(prog) >= len(best[i]): continue
        if check(P[i], prog):
            best[i] = prog; src[i] = os.path.basename(f); nw += 1
    print(f"{os.path.basename(f):40s} new_best={nw}")
assert len(best) == len(P)
out = WS + r"\submission_opus55_compiler.csv"
write_sub(out, P, best)
exe = ROOT + r"\target\release\elf-calc.exe"
r = subprocess.run([exe, "verify", "--input", PUZ, "--submission", out], capture_output=True, text=True)
print(r.stdout.strip()); print(r.stderr.strip()[-500:])
ok = r.returncode == 0
base = load_sub(BASELINE)
score = sum(len(best[i]) for i in P)
bscore = sum(len(base[i]) for i in P)
cat = collections.defaultdict(lambda: [0, 0, 0, 0])
for i in P:
    c = cat[C[i]]; c[0] += 1; c[1] += len(base[i]); c[2] += len(best[i]); c[3] += (len(best[i]) < len(base[i]))
imp = sorted(((len(base[i]) - len(best[i]), i) for i in P), reverse=True)[:25]
sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
res = {
    "official_verifier_exit_code": r.returncode,
    "official_verifier_stdout": r.stdout.strip(),
    "score": score, "baseline_score_149582_file": os.path.basename(BASELINE), "baseline_score": bscore,
    "saved_vs_baseline": bscore - score,
    "per_category": {k: {"puzzles": v[0], "baseline_ops": v[1], "ops": v[2], "saved": v[1] - v[2], "puzzles_improved": v[3]} for k, v in sorted(cat.items())},
    "top25_improved": [{"id": i, "baseline": len(base[i]), "ours": len(best[i]), "saved": d, "category": C[i], "source": src[i]} for d, i in imp],
    "source_counts": collections.Counter(src.values()),
    "sha256": sha, "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
}
json.dump(res, open(WS + r"\results_opus55_compiler.json", "w"), indent=1)
print("SCORE", score, "baseline", bscore, "saved", bscore - score, "verified", ok, "sha256", sha)
for k, v in sorted(cat.items()): print(f"  {k:10s} base={v[1]:6d} ours={v[2]:6d} saved={v[1]-v[2]:5d} improved={v[3]}")
