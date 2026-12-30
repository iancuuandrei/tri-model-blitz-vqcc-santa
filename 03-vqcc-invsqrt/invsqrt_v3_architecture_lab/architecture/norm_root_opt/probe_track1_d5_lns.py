# SPDX-License-Identifier: Apache-2.0
"""Track 1 Probe: D = 5 (butterfly_depth + 1) LNS for NET10 (15 -> 14) & NET11 (17 -> 16)!
Just like S(8, 7) = 11 < 12 required D = 4 = butterfly_depth + 1, test if D = 5 gives:
  - L=10, K=9, D=5, sw <= 14 (fixing 1 or 2 stages of NET10 + freeing 3-4 stages!)
  - L=11, K=9, D=5, sw <= 16 (fixing 1 or 2 stages of NET11 + freeing 3-4 stages!)
  - L=11, K=9, D=4, sw <= 16 with |act[k]| >= L - k & fixing stage 0 (d=1) or stage 3 (d=8)!
Strict per-instance conflict budget (150k conflicts) so it completes cleanly in ~60-90s!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def butterfly_stages(L, K):
    nst = max(1, K.bit_length())
    stages = [[] for _ in range(nst)]
    raw = []
    for j in range(nst):
        d = 1 << j
        for p in range(L):
            q = p + d
            if (p & d) == 0 and q < L:
                m = 1 << j
                truth = sum((((k >> j) & 1) ^ int((p % m) < (k % m))) << k for k in range(K + 1))
                raw.append([j, p, q, truth, False])
    for k in range(K + 1):
        st = list(range(L - k)) + [None] * k
        for op in raw:
            if (op[3] >> k) & 1:
                a, b = op[1], op[2]
                if st[a] is not None or st[b] is not None:
                    op[4] = True
                st[a], st[b] = st[b], st[a]
    for j, a, b, truth, live in raw:
        if live:
            stages[j].append((a, b, truth))
    return stages

def solve_lns(name, L, K, D, max_sw, fixed_stages, conf_limit=150000):
    """fixed_stages: dict {stage_idx: [(a, b, mask), ...]} (fixes exact active pairs & masks in those stages)."""
    t0 = time.time()
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs); pid = {p: i for i, p in enumerate(pairs)}
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    y = [[new_v() for _ in range(P)] for _ in range(D)]
    clauses = []
    for s in range(D):
        if s in fixed_stages:
            fmap = {(min(a, b), max(a, b)): m for a, b, m in fixed_stages[s]}
            for p, pr in enumerate(pairs):
                clauses.append([y[s][p]] if pr in fmap else [-y[s][p]])
        else:
            for w in range(L):
                inc = [y[s][pid[(min(w, u), max(w, u))]] for u in range(L) if u != w]
                if len(inc) > 1:
                    ce = CardEnc.atmost(lits=inc, bound=1, top_id=nv, encoding=EncType.seqcounter)
                    nv = max(nv, ce.nv); clauses.extend(ce.clauses)
    for s in range(D - 1):
        for p in range(P): clauses.append([-y[s][p], -y[s + 1][p]])
    all_y = [y[s][p] for s in range(D) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, ce.nv); clauses.extend(ce.clauses)

    act = {k: [[new_v() for _ in range(P)] for _ in range(D)] for k in range(1, K + 1)}
    for s in range(D):
        fmap = {(min(a, b), max(a, b)): m for a, b, m in fixed_stages[s]} if s in fixed_stages else None
        for k in range(1, K + 1):
            for p, pr in enumerate(pairs):
                if fmap is not None:
                    if pr in fmap and ((fmap[pr] >> k) & 1):
                        clauses.append([act[k][s][p]])
                    else:
                        clauses.append([-act[k][s][p]])
                else:
                    clauses.append([-act[k][s][p], y[s][p]])
    # Exact proven lower bound: for each k=1..K, total active swaps across all stages >= L - k!
    for k in range(1, K + 1):
        ak = [act[k][s][p] for s in range(D) for p in range(P)]
        ce = CardEnc.atleast(lits=ak, bound=L - k, top_id=nv, encoding=EncType.seqcounter)
        nv = max(nv, ce.nv); clauses.extend(ce.clauses)

    # Routing constraints for each k = 1..K and each live bit src = 0..L-k-1 -> dst = src + k
    for k in range(1, K + 1):
        for src in range(L - k):
            dst = src + k
            pos = [[None] * L for _ in range(D + 1)]
            for w in range(L):
                pos[0][w] = (w == src); pos[D][w] = (w == dst)
            for s in range(1, D):
                for w in range(L): pos[s][w] = new_v()
                clauses.append(list(pos[s]))
                for i in range(L):
                    for j in range(i + 1, L): clauses.append([-pos[s][i], -pos[s][j]])
            for s in range(D):
                for w in range(L):
                    pc = pos[s][w]
                    if pc is False: continue
                    touch = []
                    for u in range(L):
                        if u == w: continue
                        av = act[k][s][pid[(min(w, u), max(w, u))]]
                        touch.append(av)
                        pn = pos[s + 1][u]
                        if pn is True: continue
                        elif pn is False: clauses.append([-av] if pc is True else [-pc, -av])
                        else: clauses.append([-av, pn] if pc is True else [-pc, -av, pn])
                    ps = pos[s + 1][w]
                    if ps is True: continue
                    elif ps is False: clauses.append(list(touch) if pc is True else [-pc] + touch)
                    else: clauses.append([ps] + touch if pc is True else [-pc, ps] + touch)

    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(conf_limit)
        res = slv.solve_limited()
        dt = time.time() - t0
        if res is True:
            mod = set(slv.get_model())
            sws = [(s, a, b, sum((1 << k) for k in range(1, K + 1) if act[k][s][p] in mod))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in mod]
            print(f"  *** JACKPOT SAT!! [{name:24s}] {len(sws)} swaps in {dt:.2f}s! ***", flush=True)
            print("      ", sws, flush=True)
            return sws
        elif res is False:
            print(f"  [{name:24s}] UNSAT   ({dt:.2f}s, vars={nv})", flush=True)
            return False
        else:
            print(f"  [{name:24s}] TIMEOUT ({dt:.2f}s, vars={nv})", flush=True)
            return None

def main():
    st10 = butterfly_stages(10, 9)
    st11 = butterfly_stages(11, 9)
    print(f"NET10 stage sizes: {[len(s) for s in st10]} (sum={sum(len(s) for s in st10)})", flush=True)
    print(f"NET11 stage sizes: {[len(s) for s in st11]} (sum={sum(len(s) for s in st11)})", flush=True)

    # Test D=5 LNS on NET10 (15 -> 14) and NET11 (17 -> 16) fixing 2 stages (so 3 stages are completely free!)
    # 1. NET11 D=5 sw<=16:
    solve_lns("NET11_D5_fix04", 11, 9, 5, 16, {0: st11[0], 4: st11[3]}, conf_limit=120000)
    solve_lns("NET11_D5_fix01", 11, 9, 5, 16, {0: st11[0], 1: st11[1]}, conf_limit=120000)
    solve_lns("NET11_D5_fix34", 11, 9, 5, 16, {3: st11[2], 4: st11[3]}, conf_limit=120000)
    solve_lns("NET11_D5_fix03", 11, 9, 5, 16, {0: st11[0], 3: st11[2]}, conf_limit=120000)
    # 2. NET10 D=5 sw<=14:
    solve_lns("NET10_D5_fix04", 10, 9, 5, 14, {0: st10[0], 4: st10[3]}, conf_limit=120000)
    solve_lns("NET10_D5_fix01", 10, 9, 5, 14, {0: st10[0], 1: st10[1]}, conf_limit=120000)
    solve_lns("NET10_D5_fix34", 10, 9, 5, 14, {3: st10[2], 4: st10[3]}, conf_limit=120000)
    # 3. Also test L=11, K=9, D=4, sw<=16 fixing ONLY st0 or st3 with |act[k]| >= L-k!
    solve_lns("NET11_D4_fix3",  11, 9, 4, 16, {3: st11[3]}, conf_limit=150000)
    solve_lns("NET11_D4_fix0",  11, 9, 4, 16, {0: st11[0]}, conf_limit=150000)

if __name__ == "__main__":
    main()
