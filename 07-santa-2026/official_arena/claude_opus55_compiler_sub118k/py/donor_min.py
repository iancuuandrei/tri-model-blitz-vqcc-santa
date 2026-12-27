import glob, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from common import *
P = load_puzzles()
files = []
for pat in [ROOT + r"\competitors\**\*.csv", ROOT + r"\official_arena\**\*.csv", ROOT + r"\results\official\*.csv"]:
    files += glob.glob(pat, recursive=True)
files = [f for f in files if os.path.getsize(f) > 1_000_000 and 'cargo-home' not in f and 'sample_submission' not in f and 'claude_opus55' not in f]
best = {}
src = {}
t0 = time.time()
for f in sorted(set(files)):
    try:
        S = load_sub(f)
    except Exception as e:
        print("skip", f, e); continue
    if not all(i in S for i in P): 
        continue
    tot = 0; nbad = 0; nwin = 0
    for i in P:
        prog = S[i]
        if i in best and len(prog) >= len(best[i]): 
            tot += len(prog); continue
        if check(P[i], prog):
            if i not in best or len(prog) < len(best[i]):
                best[i] = prog; src[i] = f; nwin += 1
            tot += len(prog)
        else:
            nbad += 1
    print(f"{os.path.relpath(f, ROOT):90s} tot={tot} bad={nbad} newwins={nwin}", flush=True)
score = sum(len(best[i]) for i in P)
print("DONOR MIN SCORE", score, "time", time.time()-t0)
write_sub(WS + r"\out\donor_min.csv", P, best)
import collections
print(collections.Counter(os.path.relpath(src[i], ROOT) for i in P).most_common(20))
