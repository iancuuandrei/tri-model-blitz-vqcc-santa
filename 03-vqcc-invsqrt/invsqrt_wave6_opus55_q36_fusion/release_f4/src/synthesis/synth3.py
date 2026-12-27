# SPDX-License-Identifier: Apache-2.0
"""Budgeted min-AND synthesis on a care-set pickle {input tuple: output tuple}.
usage: synth3.py <pkl> <tag> <k,k,...> <T>   (T = max internal gates; T=0 means flat products)"""
import sys, os, pickle, json, time
W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W)
from minand_struct import solve_cegar
pats = pickle.load(open(os.path.join(W, sys.argv[1]), "rb"))
tag = sys.argv[2]
ks = [int(x) for x in sys.argv[3].split(",")]
T = int(sys.argv[4])
n = len(next(iter(pats))); m = len(next(iter(pats.values())))
print(tag, "n", n, "m", m, "care", len(pats), flush=True)
for k in ks:
    allowed = {i: set(range(min(i, T))) for i in range(k)}
    t0 = time.time()
    prog, used = solve_cegar(pats, n, m, k, "cadical195", allowed=allowed)
    print(tag, "k", k, "T", T, "found" if prog else "infeasible", "%.1fs" % (time.time() - t0), "rows", used, flush=True)
    if prog:
        print("  ", json.dumps(prog), flush=True)
        json.dump(prog, open(os.path.join(W, "s3_%s_k%d_t%d.json" % (tag, k, T)), "w"))
