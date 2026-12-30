# SPDX-License-Identifier: Apache-2.0
"""Mirror-reversal Stage-0 SAT search (inspired by S(9,8)=13 solving in 0.53s with mirror Stage 0!).
Pins Stage 0 to mirror pairs (i, L-1-i) (or subset thereof, with free firing mask per k!) and solves
for:
  - S(10, 9) <= 14  (beats NET10=15 by -1.00 T!)
  - S(11, 9) <= 16  (beats NET11=17 by -1.00 T fwd AND potentially -2.00 T rev!)
  - S(11, 9) <= 15  (beats NET11=17 by -2.00 T fwd!)
Also tests shift-k-peel variants:
  - Mirror (i, L-1-i)
  - Reverse-shifted mirror (i, L-2-i)
  - Half-reversal + mod-3 / mixed-distance Stage 0!
"""
import os, sys, time, json
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def solve_with_stage0(L, K, stage0_pairs, D_rem, max_swaps, retire_wires=(), max_conf=300000, label=""):
    """Stage 0 uses a SUBSET of stage0_pairs (with free firing mask per k, and optionally (0, L-1) fixed on k>=1
    if 0 in retire_wires). Then D_rem parallel layers on wires NOT in retire_wires!
    """
    t0 = time.time()
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    clauses = []

    live_wires = [w for w in range(L) if w not in retire_wires]
    rem_pairs = [(a, b) for i, a in enumerate(live_wires) for b in live_wires[i + 1:]]
    layers_pairs = [list(stage0_pairs)] + [list(rem_pairs) for _ in range(D_rem)]
    nL = len(layers_pairs)

    active_ks = [k for k in range(1, K + 1)]
    used = [[new_v() for _ in layers_pairs[d]] for d in range(nL)]
    # In Stage 0, stage0_pairs are ALREADY disjoint (assume caller passes a matching!)
    for d in range(1, nL):
        for w in live_wires:
            inc = [used[d][e] for e, (a, b) in enumerate(layers_pairs[d]) if a == w or b == w]
            if len(inc) > 1:
                cnf = CardEnc.atmost(lits=inc, bound=1, top_id=nv, encoding=EncType.seqcounter)
                nv = cnf.nv; clauses.extend(cnf.clauses)

    # Total swap count <= max_swaps!
    all_used = [v for row in used for v in row]
    cnf = CardEnc.atmost(lits=all_used, bound=max_swaps, top_id=nv, encoding=EncType.totalizer)
    nv = cnf.nv; clauses.extend(cnf.clauses)

    act = {}
    for k in active_ks:
        items = [(j, j + k) for j in range(L - k)]
        act[k] = [[new_v() for _ in layers_pairs[d]] for d in range(nL)]
        for d in range(nL):
            for e in range(len(layers_pairs[d])):
                clauses.append([-act[k][d][e], used[d][e]])
        pos = [[[new_v() for _ in range(L)] for _ in items] for _ in range(nL + 1)]
        for it, (p0, pt) in enumerate(items):
            for p in range(L):
                clauses.append([pos[0][it][p]] if p == p0 else [-pos[0][it][p]])
                clauses.append([pos[nL][it][p]] if p == pt else [-pos[nL][it][p]])
        for d in range(nL):
            inc_p = [[] for _ in range(L)]
            for e, (a, b) in enumerate(layers_pairs[d]):
                inc_p[a].append((e, b)); inc_p[b].append((e, a))
            for it in range(len(items)):
                for p in range(L):
                    cur = pos[d][it][p]; nxt = pos[d + 1][it][p]
                    for e, q in inc_p[p]:
                        ae = act[k][d][e]
                        clauses.append([-ae, -cur, pos[d + 1][it][q]])
                        clauses.append([-ae, cur, -pos[d + 1][it][q]])
                    stay = [act[k][d][e] for e, _ in inc_p[p]]
                    clauses.append(stay + [-cur, nxt])
                    clauses.append(stay + [cur, -nxt])

    print(f"[{label}] L={L}, K={K}, D_tot={nL}, budget={max_swaps}, vars={nv}, clauses={len(clauses)}", flush=True)
    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        dt = time.time() - t0
        st = "SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT")
        print(f"  => {st} in {dt:.2f}s!", flush=True)
        if res is True:
            mod = set(slv.get_model())
            net = []
            for d in range(nL):
                for e, (a, b) in enumerate(layers_pairs[d]):
                    if used[d][e] in mod:
                        ks_on = [k for k in active_ks if act[k][d][e] in mod]
                        net.append((d, a, b, ks_on))
            for k in range(K + 1):
                st_w = list(range(L - k)) + [None] * k
                for _, a, b, ks_on in net:
                    if k in ks_on:
                        st_w[a], st_w[b] = st_w[b], st_w[a]
                assert st_w == [None] * k + list(range(L - k)), f"VERIFY FAILED at k={k}: {st_w}"
            print(f"  *** JACKPOT!! VERIFIED EXACT {len(net)}-SWAP NETWORK FOR S({L},{K})!! ***", flush=True)
            for op in net:
                print(f"      stage={op[0]} swap=({op[1]:2d},{op[2]:2d}) on k={op[3]}")
            return net
    return None

def main():
    # 1. Mirror Stage 0 for S(10, 9) <= 14!
    mir10 = [(i, 9 - i) for i in range(5)]  # (0,9),(1,8),(2,7),(3,6),(4,5)
    # Try D_rem=3 (depth 4!) with retire (0,) AND without retiring 0, then D_rem=4 (depth 5!)
    for drem, ret, tag in [(3, (0,), "D4_ret0"), (3, (), "D4_all"), (4, (0,), "D5_ret0")]:
        net = solve_with_stage0(10, 9, mir10, drem, 14, retire_wires=ret, max_conf=200000, label=f"S10_9<=14_mir_{tag}")
        if net:
            Path(__file__).with_name("net10_14_mir.json").write_text(json.dumps(net, indent=2))
            break

    # 2. Mirror Stage 0 for S(11, 9) <= 16 (and 15)!
    mir11 = [(i, 10 - i) for i in range(5)]  # (0,10),(1,9),(2,8),(3,7),(4,6)
    for drem, ret, tag in [(3, (0,), "D4_ret0"), (3, (), "D4_all"), (4, (0,), "D5_ret0")]:
        net = solve_with_stage0(11, 9, mir11, drem, 16, retire_wires=ret, max_conf=250000, label=f"S11_9<=16_mir_{tag}")
        if net:
            Path(__file__).with_name("net11_16_mir.json").write_text(json.dumps(net, indent=2))
            # Immediately try 15!!
            net15 = solve_with_stage0(11, 9, mir11, drem, 15, retire_wires=ret, max_conf=200000, label=f"S11_9<=15_mir_{tag}")
            if net15:
                Path(__file__).with_name("net11_15_mir.json").write_text(json.dumps(net15, indent=2))
            break

    # 3. Also test mod-2 reversal Stage 0 (0,9),(1,8),(2,7),(3,6),(4,5) on L=11 (leaving wire 10 free!)
    mir11_alt = [(i, 9 - i) for i in range(5)]
    for drem, ret, tag in [(3, (), "D4_all"), (4, (0,), "D5_ret0")]:
        net = solve_with_stage0(11, 9, mir11_alt, drem, 16, retire_wires=ret, max_conf=200000, label=f"S11_9<=16_alt_{tag}")
        if net:
            Path(__file__).with_name("net11_16_alt.json").write_text(json.dumps(net, indent=2))
            break

if __name__ == "__main__":
    main()
