# SPDX-License-Identifier: Apache-2.0
"""Depth-5 top-wire-peeling SAT search for:
  1. S(10, 9) <= 14  (beats butterfly NET10=15 by -1.00 T!)
  2. S(11, 9) <= 16  (beats butterfly NET11=17 by -1.00 T fwd, and potentially -2.00 T rev!)
WHY D=4 FAILED EARLIER:
  Peeling (0, L-1) in Stage 0 leaves L-1 wires (9 wires for L=10, 10 wires for L=11) needing a
  cyclic shift in the remaining D-1 layers. For D=4, D-1=3 layers can only route 2^3=8 < 9 wires!
  For D=5, D-1=4 layers routes up to 2^4=16 >= 10 wires!!
  AND because Stage 0 retires wire 0 on k=L-1 (and fixes (0, L-1) on k>=1), Layers 1..4 act ONLY
  on L-1 wires (9 wires for L=10, 10 wires for L=11), with total budget M-1 = 13 or 15 swaps!
  Let's ALSO inspect our exact S(8, 7)=11 and S(9, 8)=13 solutions first to verify the exact pattern!
"""
import os, sys, time, json
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def solve_peeled_shift(L, K, D_rem, max_swaps, peel_k_min=1, allow_stage0_extra=True,
                       forbid_dist_gt=None, max_conf=300000, label=""):
    """Stage 0 includes forced edge (0, L-1) on k >= peel_k_min (plus optional disjoint edges on 1..L-2
    if allow_stage0_extra=True), followed by D_rem parallel layers on wires {1..L-1} (wire 0 retired after Stage 0!).
    Wait: for k=0, wire 0 MUST stay at 0 (so (0, L-1) is OFF at k=0).
    For k=1..K, if (0, L-1) is ON at k, wire 0 moves to L-1 and L-1 (which is None for k>=1!) moves to 0!
    So after Stage 0, wire 0 holds 0 (for k=0) or None (for k>=1) — WIRE 0 IS 100% DONE FOR ALL k=0..K!!
    Remaining problem on wires {1..L-1} (size L-1) for Layers 1..D_rem (with optional extra swaps in Stage 0):
      At k=0:   pos 1..L-1 hold [1..L-1], target [1..L-1] (0 swaps needed!)
      At k>=1:  pos 1..L-1 hold [1..L-1-k, None*(k-1), 0] (item 0 is at pos L-1!),
                target [None*(k-1), 0, 1..L-1-k] (when k <= L-1)
                Notice at k = L-1 (if K == L-1): pos L-1 holds 0, all others None -> target pos L-1 holds 0 -> ALREADY DONE!!
      Wait: verify for K = L-1 (L=10, K=9):
        k=9: initial [0, None*9]. After swap (0, 9): [None*9, 0]. Target: [None*9, 0] -> ALREADY DONE!!
      Verify for K = L-2 (L=11, K=9):
        k=9: initial [0, 1, None*9]. After swap (0, 10): [None, 1, None*8, 0].
             Target on 1..10: [None*8, 0, 1] -> item 0 moves 10->9, item 1 moves 1->10!
    """
    t0 = time.time()
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    clauses = []

    # Remap wires {1..L-1} to {0..M-1} where M = L - 1!
    M = L - 1
    # Pairs on M wires (optionally pruned by distance)
    pairs = [(a, b) for a in range(M) for b in range(a + 1, M)
             if forbid_dist_gt is None or (b - a) <= forbid_dist_gt]
    # Note: if allow_stage0_extra=True, Stage 0 can also use pairs on {0..M-2} (disjoint from wire L-1 = M-1!)
    # Wait: if we have D_rem = 4 layers on ALL M wires {0..M-1}, we have 1 + D_rem layers total!
    # Put Stage 0's extra pairs (disjoint from M-1) as layer 0 if allow_stage0_extra!
    layers_pairs = []
    if allow_stage0_extra:
        layers_pairs.append([(a, b) for (a, b) in pairs if b < M - 1])
    for _ in range(D_rem):
        layers_pairs.append(list(pairs))
    nL = len(layers_pairs)
    # Budget for remaining swaps (excluding the 1 forced peel swap (0, L-1)!):
    rem_budget = max_swaps - 1

    # Variables:
    #   used[d][e] : pair e in layer d is present in the network (counts toward rem_budget!)
    #   act[k][d][e] : pair e in layer d fires for shift k (for k in 1..K; note k=0 is identity and k=L-1 is identity!)
    #   pos[k][d][i][p] : live item i is at position p in {0..M-1} after layer d (d=0..nL)
    active_ks = [k for k in range(1, K + 1) if k < L - 1]  # k=0 and k=L-1 need 0 swaps!

    used = [[new_v() for _ in layers_pairs[d]] for d in range(nL)]
    # Disjoint matching per layer (each wire in at most 1 used edge per layer!)
    for d in range(nL):
        for w in range(M):
            inc = [used[d][e] for e, (a, b) in enumerate(layers_pairs[d]) if a == w or b == w]
            if len(inc) > 1:
                cnf = CardEnc.atmost(lits=inc, bound=1, top_id=nv, encoding=EncType.seqcounter)
                nv = cnf.nv; clauses.extend(cnf.clauses)

    # Total swap count <= rem_budget!
    all_used = [v for row in used for v in row]
    cnf = CardEnc.atmost(lits=all_used, bound=rem_budget, top_id=nv, encoding=EncType.totalizer)
    nv = cnf.nv; clauses.extend(cnf.clauses)

    # Routing constraints for each k in active_ks:
    act = {}
    for k in active_ks:
        # Live items in {0..M-1} after peeling (0, L-1):
        #   item 0 starts at pos M-1 (= original wire L-1), wants pos k-1 (= original wire k)!
        #   item j (for j=1..L-1-k) starts at pos j-1 (= original wire j), wants pos j+k-1 (= original wire j+k)!
        items = [(M - 1, k - 1)] + [(j - 1, j + k - 1) for j in range(1, L - k)]
        act[k] = [[new_v() for _ in layers_pairs[d]] for d in range(nL)]
        for d in range(nL):
            for e in range(len(layers_pairs[d])):
                # act[k][d][e] => used[d][e]
                clauses.append([-act[k][d][e], used[d][e]])

        # Position variables for each item!
        # pos[d][it][p] for d in 0..nL
        # Optimization: use exact reachable set (or full M positions — M <= 10 is tiny!)
        pos = [[[new_v() for _ in range(M)] for _ in items] for _ in range(nL + 1)]
        for it, (p0, pt) in enumerate(items):
            for p in range(M):
                clauses.append([pos[0][it][p]] if p == p0 else [-pos[0][it][p]])
                clauses.append([pos[nL][it][p]] if p == pt else [-pos[nL][it][p]])

        # Transitions!
        for d in range(nL):
            # Map each wire p -> list of (e, partner)
            inc_p = [[] for _ in range(M)]
            for e, (a, b) in enumerate(layers_pairs[d]):
                inc_p[a].append((e, b))
                inc_p[b].append((e, a))
            for it in range(len(items)):
                for p in range(M):
                    cur = pos[d][it][p]
                    nxt = pos[d + 1][it][p]
                    # If any incident edge (e, q) is active: cur <=> pos[d+1][it][q]
                    for e, q in inc_p[p]:
                        ae = act[k][d][e]
                        clauses.append([-ae, -cur, pos[d + 1][it][q]])
                        clauses.append([-ae, cur, -pos[d + 1][it][q]])
                    # If NO incident edge is active: cur <=> nxt!
                    stay_lits = [act[k][d][e] for e, _ in inc_p[p]]
                    clauses.append(stay_lits + [-cur, nxt])
                    clauses.append(stay_lits + [cur, -nxt])

    print(f"[{label}] L={L}, K={K}, D_rem={D_rem}, budget={max_swaps} (rem={rem_budget}), "
          f"vars={nv}, clauses={len(clauses)}, active_ks={active_ks}", flush=True)
    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        dt = time.time() - t0
        st = "SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT")
        print(f"  => {st} in {dt:.2f}s!", flush=True)
        if res is True:
            mod = set(slv.get_model())
            net = [(0, 0, L - 1, list(range(1, K + 1)))]
            for d in range(nL):
                for e, (a, b) in enumerate(layers_pairs[d]):
                    if used[d][e] in mod:
                        ks_on = [k for k in active_ks if act[k][d][e] in mod]
                        net.append((d + (0 if allow_stage0_extra else 1), a + 1, b + 1, ks_on))
            # Verify on EVERY k in 0..K!!
            for k in range(K + 1):
                st_w = list(range(L - k)) + [None] * k
                for _, a, b, ks_on in net:
                    if k in ks_on:
                        st_w[a], st_w[b] = st_w[b], st_w[a]
                assert st_w == [None] * k + list(range(L - k)), f"VERIFY FAILED at k={k}: {st_w}"
            print(f"  *** VERIFIED 100% EXACT {len(net)}-SWAP NETWORK FOR S({L},{K})!! ***", flush=True)
            for op in net:
                print(f"      stage={op[0]} swap=({op[1]:2d},{op[2]:2d}) on k={op[3]}")
            return net
    return None

def main():
    # 1. Sanity check S(8, 7) <= 11 (D_rem=3, allow_stage0_extra=True) -> should solve in < 1s!
    solve_peeled_shift(8, 7, D_rem=3, max_swaps=11, allow_stage0_extra=True, max_conf=50000, label="S(8,7)<=11")
    # 2. Sanity check S(9, 8) <= 13 (D_rem=3, allow_stage0_extra=True) -> check if D_rem=3 works or needs D_rem=4!
    solve_peeled_shift(9, 8, D_rem=3, max_swaps=13, allow_stage0_extra=True, max_conf=80000, label="S(9,8)<=13_D4")
    # 3. THE BIG ONE: S(10, 9) <= 14 with D_rem=4 (Depth 5 total!) — beats NET10 (15) by -1.00 T!!
    # Try first with allow_stage0_extra=False (pure 4 layers after peel, smaller!), then True!
    net10 = solve_peeled_shift(10, 9, D_rem=4, max_swaps=14, allow_stage0_extra=False, max_conf=250000, label="S(10,9)<=14_D5_pure")
    if net10 is None:
        net10 = solve_peeled_shift(10, 9, D_rem=4, max_swaps=14, allow_stage0_extra=True, max_conf=350000, label="S(10,9)<=14_D5_ext")
    if net10 is not None:
        Path(__file__).with_name("net10_14swaps.json").write_text(json.dumps(net10, indent=2))

    # 4. THE SECOND BIG ONE: S(11, 9) <= 16 with D_rem=4 (Depth 5 total!) — beats NET11 (17) by -1.00 T!!
    net11 = solve_peeled_shift(11, 9, D_rem=4, max_swaps=16, allow_stage0_extra=False, max_conf=250000, label="S(11,9)<=16_D5_pure")
    if net11 is None:
        net11 = solve_peeled_shift(11, 9, D_rem=4, max_swaps=16, allow_stage0_extra=True, max_conf=350000, label="S(11,9)<=16_D5_ext")
    if net11 is not None:
        Path(__file__).with_name("net11_16swaps.json").write_text(json.dumps(net11, indent=2))

if __name__ == "__main__":
    main()
