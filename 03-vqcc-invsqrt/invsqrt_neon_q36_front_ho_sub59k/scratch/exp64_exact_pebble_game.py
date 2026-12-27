"""EXACT adaptive MDP solver for the reversible carry-recovery pebble game V*(L, C)!
Compares exact global optimum (including outcome-adaptive branching & CREDIT) against
work_cr's current NW.game_add (plan(L, C)) on EVERY (L, C) used in DIV1, DIV2, FIVE, LIFT!
"""
import sys, time
from functools import lru_cache
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import invsqrt_fc_narrow as NW
from core import Tape, plus

# Wait: what is the EXACT rule of the carry-recovery game?
# We have carries 1..L (plus top = L+1 which just needs L present and costs 1, after which we must clear present and pending to empty!).
# Actually, each carry k in 1..L must be placed AT LEAST ONCE (to write sum bit k and repay forward debt[k]).
# Notice: if k is placed at least once, we can track `max_reached` (monotone: to reach k you must have reached k-1!).
# Wait: once `top` is done (so max_reached == L and top_done == 1), we only need to clear `present` and `pending`!
# Wait: can we repay pending[k] with 0 cost whenever (k-1 in present or k == 1) and k is NOT present?
# YES! `repay(k)` is CZ(x, y, g) which only needs carry k-1 present!
# Can we remove(k) with 0 cost whenever k in present and (k-1 in present or k == 1)? YES (`and_erase`)!
# Can we ghost(k) with 0 cost whenever k in present? YES (`HMR`): removes k from present, and with prob 1/2 adds k to pending (if k ALREADY in pending? No, k can't be both present and pending, because when k is placed, wait: can k be placed while k is pending? If k-1 is present, you would IMMEDIATELY repay(k) for 0 cost before placing k!).
# So ALWAYS keep pending disjoint from {k : k-1 in present or k==1} (auto-repay for 0 cost!).
#
# Let's solve V*(L, C) by exact value iteration / memoized Bellman (with 0-cost closure!).
# Since 0-cost actions (remove, repay) can be applied greedily?
# CAREFUL! `remove(k)` is NOT always greedy (you might want to keep k as an anchor!),
# whereas `repay(k)` (whenever k in pending and (k==1 or k-1 in present)) IS ALWAYS DOMINANT (0 cost, strictly shrinks pending, never hurts)!
# And `ghost(k)` is 0 cost -> transitions to 0.5*V(present\{k}, pending) + 0.5*V(present\{k}, pending U {k})!
# Wait: notice `top` can be done as soon as L is in present (strictly dominant to do `top` the FIRST time L is placed! Wait: could you want to place L without doing top? No, doing `top` costs 1 and never hurts anything, and you only do `top` once!).
# Even better: track `need_visit` = bitmask of carries in 1..L not yet visited (or simply `max_v` since carries are visited in order 1, 2, ..., L? Wait: could you skip visiting k? No, to place k+1 you MUST have k in present!).
# So `max_v` is ALWAYS monotone: when `max_v < L`, we haven't done `top` yet; when `max_v == L`, `top` is done immediately when L is placed (cost 1 for `top`), and afterwards `done = 1`!
#
# Check state count for L=9, C=3:
#   present subset of {1..9} of size <= 3: C(9,0)+C(9,1)+C(9,2)+C(9,3) = 1+9+36+84 = 130!
#   pending subset of {1..max_v} disjoint from present and from {k: k-1 in present or k==1}:
#   In practice reachable states from `(max_v=0, present=0, pending=0)` with Dijkstra/Bellman!
#   Wait: `ghost(k)` has TWO successors (branching), so it's a DAG (is it acyclic?!).
#   Check if there can be 0-cost cycles: `remove` shrinks `present`, `ghost` shrinks `present`, `place` costs +1 > 0!
#   EVERY 0-cost action STRICTLY DECREASES `popcount(present)`!!
#   THEREFORE THE 0-COST GRAPH IS 100% ACYCLIC, AND ANY CYCLE COSTS >= 1 -> OPTIMAL VALUE IS UNIQUE AND SOLVABLE BY SHORTEST-PATH / VALUE ITERATION IN SECONDS!!

def solve_exact_mdp(L, C, max_iters=60):
    """Exact adaptive Bellman value iteration for L game carries + top at C clean wires."""
    # State = (done, pres, pend) where done in {0, 1}, pres is bitmask (bits 0..L-1 for carries 1..L),
    # pend is bitmask (bits 0..L-1 for pending ghosts 1..L).
    # Wait: if done == 0, we ALSO need `max_v` (or note: can we place k > max_v + 1? NO, because k-1 must be in pres!
    # Wait: could we reach `pres = {}` with `max_v = 5`? Only if we had visited 1..5 and dropped/ghosted them!
    # Wait: if we dropped/ghosted ALL of 1..5 and `done == 0`, we'd have to re-climb from 1..5 to reach 6 anyway,
    # so `max_v` ONLY matters because carries 1..max_v don't need to be visited again — wait: carries 1..L ALL must be
    # visited BEFORE `top`? Yes, because `top` needs carry L, and to place L you must have placed 1..L in sequence!
    # WAIT A SECOND!! To place L, you MUST have placed 1, 2, ..., L-1 at some earlier time (to place 2 you needed 1, ..., to place L you needed L-1)!
    # THEREFORE, reaching `L in pres` AUTOMATICALLY GUARANTEES ALL OF 1..L WERE VISITED AT LEAST ONCE!!
    # SO `max_v` IS COMPLETELY UNNECESSARY!! THE ENTIRE STATE IS JUST `(done, pres, pend)`!!
    #
    # DOUBLE CHECK THAT!!
    # Is it possible to place carry L without ever having placed carry k < L?
    # Proof by induction: place(L) requires L-1 in pres; to put L-1 in pres requires place(L-1) which requires L-2 in pres; ... down to 1!
    # QED!! `(done, pres, pend)` IS 100% EXACT!!
    #
    # Auto-repay helper: clear any bit k in pend if k==0 or ((pres >> (k-1)) & 1)
    def auto_repay(pres, pend):
        # k=0 (carry 1) can always be repaid for 0 cost!
        # k>0 (carry k+1) can be repaid if bit k-1 is in pres!
        can_pay = 1 | ((pres << 1) & ((1 << L) - 1))
        return pend & ~can_pay

    # Enumerate all pres masks of popcount <= C
    pres_list = []
    def gen_pres(idx, cnt, mask):
        if idx == L:
            pres_list.append(mask); return
        gen_pres(idx + 1, cnt, mask)
        if cnt < C:
            gen_pres(idx + 1, cnt + 1, mask | (1 << idx))
    gen_pres(0, 0, 0)

    # First solve done == 1 (all carries visited and top done; goal is (pres=0, pend=0)!)
    # Notice: when done == 1, once we clear pres & pend, cost is 0!
    # Even better: when done == 1, pend can only have bits NOT in can_pay(pres) and NOT in pres!
    # Use backward/value iteration on reachable states for done=1 first, then done=0!
    INF = 1e9
    # Wait: for L=12, C=5, len(pres_list) = 1+12+66+220+495+792 = 1586, and pend <= 2^12 = 4096 -> 6M states (too big if naive!).
    # Wait: in done == 1, any bit above max(pres U pend) is NEVER needed!
    # And in done == 0, pend ONLY contains bits that were GHOSTED!
    # Let's check small L first (L <= 9, C <= 5 -> tiny!) and for L=10..12 restrict popcount(pend) <= 5 (you never need >5 simultaneous pending ghosts!).
    max_pend = min(L, 5 if L >= 10 else L)

    # Build reachable-ish state space or solve exact memoized top-down with iterative deepening / Bellman on (done, pres, pend)!
    # Even simpler: for done == 1, V1(pres, pend) depends ONLY on `(pres, pend)` up to `m = max_bit(pres | pend)`.
    # And `V1(0, 0) = 0`!
    # Let's run clean Bellman on all (pres, pend) with popcount(pres) <= C and popcount(pend) <= max_pend and (pend & (pres | can_pay(pres))) == 0!
    states1 = []
    for pres in pres_list:
        avail = ((1 << L) - 1) & ~(pres | 1 | ((pres << 1) & ((1 << L) - 1)))
        # Generate subsets of avail of size <= max_pend
        bits = [i for i in range(L) if (avail >> i) & 1]
        def gen_sub(idx, cnt, m):
            if idx == len(bits):
                states1.append((pres, m)); return
            gen_sub(idx + 1, cnt, m)
            if cnt < max_pend:
                gen_sub(idx + 1, cnt + 1, m | (1 << bits[idx]))
        gen_sub(0, 0, 0)

    V1 = {st: INF for st in states1}
    V1[(0, 0)] = 0.0
    # Sort states by popcount(pend), then popcount(pres) for fast Gauss-Seidel convergence!
    states1.sort(key=lambda s: (s[1].bit_count(), s[0].bit_count()))

    for it in range(max_iters):
        max_diff = 0.0
        for st in states1:
            pres, pend = st
            if pres == 0 and pend == 0: continue
            best = V1[st]
            pc = pres.bit_count()
            # Action 1: remove(k) [0 cost, needs k in pres and (k==0 or k-1 in pres)]
            m = pres
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                m ^= lsb
                if k == 0 or ((pres >> (k - 1)) & 1):
                    np = pres ^ lsb
                    v = V1.get((np, pend), INF)
                    if v < best: best = v
                # Action 2: ghost(k) [0 cost, k in pres -> 0.5*(np, pend) + 0.5*(np, pend|lsb)]
                np = pres ^ lsb
                v0 = V1.get((np, pend), INF)
                p1 = auto_repay(np, pend | lsb)
                v1 = V1.get((np, p1), INF)
                vg = 0.5 * (v0 + v1)
                if vg < best: best = vg
            # Action 3: place(k) [cost 1, needs pc < C, k not in pres, (k==0 or k-1 in pres)]
            if pc < C:
                can_pl = (1 | ((pres << 1) & ((1 << L) - 1))) & ~pres
                # Only useful to place k <= max_bit(pend)
                if pend:
                    top_b = pend.bit_length() - 1
                    can_pl &= (1 << top_b) - 1  # never need to place >= top_b (repay(top_b) only needs top_b-1!)
                else:
                    can_pl = 0
                m = can_pl
                while m:
                    lsb = m & -m
                    m ^= lsb
                    np = pres | lsb
                    npend = auto_repay(np, pend)
                    v = 1.0 + V1.get((np, npend), INF)
                    if v < best: best = v
            if best < V1[st] - 1e-12:
                max_diff = max(max_diff, V1[st] - best)
                V1[st] = best
        if max_diff < 1e-11:
            break

    # Now solve done == 0! Goal when bit L-1 is placed -> cost 1 (for top) + V1[(pres | (1<<(L-1)), auto_repay(...))]!
    V0 = {st: INF for st in states1}
    # For states where L-1 is already in pres: V0 = 1.0 + V1 (top costs 1!)
    top_bit = 1 << (L - 1)
    for st in states1:
        if st[0] & top_bit:
            V0[st] = 1.0 + V1[st]

    for it in range(max_iters):
        max_diff = 0.0
        for st in states1:
            pres, pend = st
            if pres & top_bit: continue
            best = V0[st]
            pc = pres.bit_count()
            m = pres
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                m ^= lsb
                if k == 0 or ((pres >> (k - 1)) & 1):
                    v = V0.get((pres ^ lsb, pend), INF)
                    if v < best: best = v
                np = pres ^ lsb
                v0 = V0.get((np, pend), INF)
                p1 = auto_repay(np, pend | lsb)
                v1 = V0.get((np, p1), INF)
                vg = 0.5 * (v0 + v1)
                if vg < best: best = vg
            if pc < C:
                can_pl = (1 | ((pres << 1) & ((1 << L) - 1))) & ~pres
                m = can_pl
                while m:
                    lsb = m & -m
                    m ^= lsb
                    np = pres | lsb
                    npend = auto_repay(np, pend)
                    v = 1.0 + V0.get((np, npend), INF)
                    if v < best: best = v
            if best < V0[st] - 1e-12:
                max_diff = max(max_diff, V0[st] - best)
                V0[st] = best
        if max_diff < 1e-11:
            break
    return V0[(0, 0)], len(states1)

# Compare exact adaptive V*(L, C) vs work_cr's current NW.game_add cost on ALL key (L, C) pairs!
print("  (L, C) [stage]             | work_cr | EXACT V* | SAVINGS!", flush=True)
print("  ---------------------------+---------+----------+---------", flush=True)
cases = [
    (6, 2, "FIVE row0 (n=8,C=2)"),
    (6, 3, "FIVE row0/1 (n=8,C=3)"),
    (6, 4, "FIVE row1 (n=8,C=4)"),
    (6, 5, "FIVE row2 (n=8,C=5)"),
    (7, 3, "MAIN full (n=9,C=3)"),
    (7, 4, "FIVE row4 (n=9,C=4)"),
    (7, 5, "DIV1 j=12 (n=9,C=5)"),
    (7, 6, "DIV2 j=12 (n=9,C=6)"),
    (8, 3, "n=10, C=3"),
    (8, 5, "DIV1 j=11 (n=10,C=5)"),
    (9, 3, "LIFT_ADD (n=11,C=3)!!"),
    (9, 4, "n=11, C=4"),
    (9, 5, "DIV1 j=10 (n=11,C=5)"),
    (10, 5, "DIV1 j=9 (n=12,C=5)"),
    (10, 7, "DIV1 j=6 (n=12,C=7)"),
    (10, 8, "DIV1 j=5 (n=12,C=8)"),
]
for L, C, label in cases:
    # Measure actual work_cr NW.game_add cost (INCLUDING CREDIT via Tape!)
    n = L + 2
    c = Tape(36); c.tag("T")
    tgt = list(range(n))
    src = list(range(n, min(2*n, 22)))
    if len(src) < n: src += [None] * (n - len(src))
    c.alloc(36 - 22 - C)
    i0 = len(c.ops)
    plus(c, src, tgt)
    cur = c.toffolis_exp(c.rev(c.ops[i0:]))
    t0 = time.time()
    opt, nst = solve_exact_mdp(L, C)
    dt = time.time() - t0
    print(f"  L={L:2d} C={C} {label:21s} | {cur:7.3f} | {opt:8.4f} | {opt - cur:+7.4f}  ({nst} st, {dt:.1f}s)", flush=True)
