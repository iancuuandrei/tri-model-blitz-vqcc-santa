import csv, json, os, subprocess, time

BASE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"
PUZ_WIN = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
SUB_WIN = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
STARTS_WIN = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\vendor\slow_cooling\starts.csv"

S = {r["id"]: json.loads(r["program"]) for r in csv.DictReader(open(SUB_WIN))}
ST = {}
for r in csv.DictReader(open(STARTS_WIN)):
    ST.setdefault(r["id"], []).append(json.loads(r["program"]))

# Test 3 puzzles for 25s each on 3 threads:
# 1) scored_0129 from starts.csv (frontier=252, start=273, overlap=13%)
# 2) scored_0183 from frontier with hot reheat shi=3.5 (frontier=264)
# 3) scored_0403 from frontier with hot reheat shi=3.5 (frontier=203)
jobs = [
    ("scored_0129", 25, 1001, ST["scored_0129"][0]),
    ("scored_0183", 25, 1002, S["scored_0183"]),
    ("scored_0403", 25, 1003, S["scored_0403"]),
]
jobfile = os.path.join(BASE, "bench_jobs.txt")
cfgfile = os.path.join(BASE, "bench.cfg")
outfile = os.path.join(BASE, "bench_out.txt")
if os.path.exists(outfile): os.remove(outfile)
with open(jobfile, "w", newline="\n") as f:
    for pid, secs, seed, prog in jobs:
        f.write(f"J {pid} {secs} {seed} {len(prog)}\n")
        for op, a, b, d in prog:
            f.write(f"{op} {a} {b} {d}\n")
with open(cfgfile, "w", newline="\n") as f:
    f.write("hot deep=1 h=1 M=200 shi=3.0 slo=0.01 shr=0.03\n")

wsl_base = "/mnt/d/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_new_lineage_hub"
wsl_puz = "/mnt/d/tri-model-blitz/03-santa-2026-elf-calc/data/official/puzzles.csv"
wsl_sub = "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/zikuanqi-santa/submission.csv"

cmd = [
    "wsl", "-d", "Ubuntu", "--",
    f"{wsl_base}/bin/anneal",
    "--puzzles", wsl_puz,
    "--best", wsl_sub,
    "--jobs", f"{wsl_base}/bench_jobs.txt",
    "--threads", "3",
    "--secs", "25",
    "--cyc", "25",
    "--rb", "0.5",
    "--cfg", f"{wsl_base}/bench.cfg",
    "--repair", "10",
    "--out", f"{wsl_base}/bench_out.txt",
]
t0 = time.time()
r = subprocess.run(cmd, capture_output=True, text=True)
print(f"Done in {time.time()-t0:.1f}s rc={r.returncode}")
print(r.stdout)
if r.stderr: print("STDERR:", r.stderr)
