"""Extract structure hints (bilinear basis U, hubs) for all puzzles using Theorem-Lab-B recovery."""
import sys, os, json, math, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import importlib.util
src = open(ROOT + r"\official_arena\theorem_lab_b_breakthrough\poc_bilinear_v2.py").read()
# keep only function defs (strip the test driver at bottom and sub loading)
cut = src.index("test_ids = [")
src = src[:cut]
src = src.replace("with open(SUB_V2, newline='') as f:\n    sub_v2 = {r['id']: json.loads(r['program']) for r in csv.DictReader(f)}", "")
ns = {}
exec(compile(src, "poc", "exec"), ns)
recover = ns['recover_bilinear_canonical']
P = load_puzzles()

def work(pid):
    s, t, L = P[pid]
    if max(t) < 10**6 or len(t) < 6:
        return pid, None
    try:
        U, cov = recover(t)
    except Exception as e:
        return pid, None
    if len(cov) < 5:
        return pid, None
    hubs = {}
    for idx, (a, b, q, r) in cov.items():
        key = (min(a, b), max(a, b))
        hubs[key] = hubs.get(key, 0) + 1
    out = {"U": U, "cov": len(cov), "n": len(t),
           "hubs": [[U[a] * U[b], c] for (a, b), c in sorted(hubs.items()) if U[a] * U[b] <= L],
           "assign": {str(t[idx]): [U[a], U[b], q, r] for idx, (a, b, q, r) in cov.items()}}
    return pid, out

if __name__ == "__main__":
    t0 = time.time()
    ids = list(P.keys())
    res = {}
    with Pool(6) as pool:
        for k, (pid, out) in enumerate(pool.imap_unordered(work, ids, chunksize=4)):
            if out: res[pid] = out
            if k % 100 == 0: print(k, len(res), time.time() - t0, flush=True)
    json.dump(res, open(WS + r"\out\hints.json", "w"))
    print("done", len(res), "puzzles with hints; time", time.time() - t0)
