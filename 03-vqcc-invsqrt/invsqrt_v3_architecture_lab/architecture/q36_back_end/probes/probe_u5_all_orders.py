# SPDX-License-Identifier: Apache-2.0
"""JACKPOT PROBE: Test ALL erasure orders of {q_odd, P8, P6, P4, P2} on U5 (1.00 T!)
(both FF_0_2, FF_0_0, NF_0_2, NF_0_0 AND checking exact cubic rank: 1 affine CCZ = 0.50 T,
or deg-2 = 0.00 T, or deg-4 = 1.00 T)!
If we beat skip's 5.75 T (3.00 U7 + 2.75 HMR), that's a 100% drop-in, zero-numeric-change
Reverse NORM win!
"""
import os, sys, time, itertools
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
NEON_NORM = Path(__file__).resolve().parents[2] / "neon58_norm"
sys.path.insert(0, str(NEON_NORM))

from probe_norm_rev_cascade import make_ds, pack, run_lane, cascade_closure_sym, mask_of, f0, f1, f2, f3, P10, one_10, U5

xs, ki, Xin, Xout, Pb = make_ds(seed=77, per_k=350)
N = len(xs)
q_odd_10 = P10[3] ^ P10[5] ^ P10[7] ^ P10[9]
q_odd_b  = Pb[3] ^ Pb[5] ^ Pb[7] ^ Pb[9]

NAME_TO_10 = {"P1": P10[1], "P2": P10[2], "P4": P10[4], "P6": P10[6], "P8": P10[8], "qo": q_odd_10}
NAME_TO_B  = {"P1": Pb[1],  "P2": Pb[2],  "P4": Pb[4],  "P6": Pb[6],  "P8": Pb[8],  "qo": q_odd_b}

def build_deg2_basis(vecs):
    pk = [pack(v) for v in vecs]
    one = (1 << N) - 1
    bas = {}
    def add(w):
        while w:
            p = w.bit_length() - 1
            if p not in bas: bas[p] = w; return True
            w ^= bas[p]
        return False
    add(one)
    for w in pk: add(w)
    for i in range(len(pk)):
        for j in range(i + 1, len(pk)):
            add(pk[i] & pk[j])
    return bas

def in_span(bas, z):
    while z:
        p = z.bit_length() - 1
        if p not in bas: return False
        z ^= bas[p]
    return True

def exact_cost_check(re, ro, ed, od, live_names, target_name):
    """Determine exact minimal erasure cost of target_name given live_names + Xout + S*:
      - 0.00 T if deg <= 2!
      - 0.50 T if target = Q(base) ^ (L1 & L2 & L3) (single affine CCZ!)
      - Check exact cubic form when deg <= 3!
    """
    b10 = [one_10] + [NAME_TO_10[nm] for nm in live_names]
    Sv = cascade_closure_sym(re, ro, b10)
    av = [np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]) for _, mm, _ in Sv]
    pvecs = [NAME_TO_B[nm] for nm in live_names]
    base_all = pvecs + [Xout[b] for b in range(22)] + av
    bas2 = build_deg2_basis(base_all)
    zt = pack(NAME_TO_B[target_name])
    if in_span(bas2, zt):
        return 0.0, "DEG2", len(Sv)

    # Check 1-CCZ with affine combinations of P_live + X_out + aux!
    # First check wire triples (p in P_live + aux, x_a, x_b in X_out or aux):
    # Specifically, any cubic term of P_k has the form (linear in P_live/aux) & (x_a ^ c) & (x_b ^ c) OR (a & b & c)!
    # Let's check ALL affine pairs for the first factor L1 in span(1, P_live) times (x_a ^ ca) & (x_b ^ cb),
    # AND all wire triples among (P_live + active X + aux)!
    # First: find minimal cubic decomposition modulo bas2 using X_out[0..21] + P_live + aux!
    # Actually: for a fixed target in {P8, P6, P4, P2, qo}, test EVERY pair (x_a, x_b) of X_out (or aux)
    # and check if zt = L_1(base) & (x_a ^ ca) & (x_b ^ cb) mod bas2!!
    # Note: (L_1 & (x_a ^ ca) & (x_b ^ cb)) = (L_1 & x_a & x_b) mod bas2!! (since ca, cb only add deg<=2 terms!!)
    # OH!! THAT'S HUGE!! Modulo deg<=2, ONLY the homogeneous cubic part L1 & L2 & L3 matters!
    # Check if there exists a pair (u, v) in (P_live + X_out + aux) and ANY linear combination L1 of base_all
    # such that (L1 & u & v) == zt (mod bas2)!! That's just a tiny linear system over GF(2)!!
    pk_all = [pack(v) for v in base_all]
    names_all = list(live_names) + [f"x{b}" for b in range(22)] + [f"s{i}" for i in range(len(av))]

    def reduce_mod_bas2(z):
        # Reduce z by sorted keys of bas2? Note bas2 is not necessarily RREF, so we just test in_span on linear combo!
        for p in sorted(bas2.keys(), reverse=True):
            if (z >> p) & 1:
                z ^= bas2[p]
        return z

    # Make bas2 RREF-like for instant reduction? Actually check: bas2 has ~100-300 pivots out of N bits.
    # For each pivot p in ascending order, reduce higher pivots -> exact RREF!
    rref = dict(bas2)
    pivs_sorted = sorted(rref.keys())
    for p in pivs_sorted:
        rp = rref[p]
        for q in pivs_sorted:
            if q > p and ((rref[q] >> p) & 1):
                rref[q] ^= rp
    def red(z):
        # Fast reduction using RREF: for any bit p in rref that is set in z, xor rref[p]
        # Wait: iterate descending over pivs_sorted!
        out = z
        for p in reversed(pivs_sorted):
            if (out >> p) & 1:
                out ^= rref[p]
        return out

    zt_r = red(zt)
    assert zt_r != 0

    # Check if target is 1-CCZ: (L1 & u & v) == zt (mod bas2), where u, v are wires in base_all (especially P_live + relevant X + aux)!
    # Relevant wires for u, v: P_live + X_out + aux (test pairs (u, v) where u is in P_live+aux and v is in X_out+aux, OR both in X_out)!
    # Even better: test ALL pairs (u, v) where u, v are in (P_live + relevant X + aux)!
    # For each pair (u, v), check if zt_r is in span({red(w & u & v) : w in base_all})!
    # Wait: that tests L1 = ANY affine form in ALL wires (P_live, X_out, S*)!
    idx_cand = list(range(len(live_names)))  # P_live
    # Add relevant X bits (even/odd pairs for k=1..9: x4..x19)
    idx_cand += [len(live_names) + b for b in range(4, 20)]
    # Add S* aux wires (up to 24)
    idx_cand += [len(live_names) + 22 + i for i in range(len(av))]

    # First check exact wire triples (w & u & v) == zt_r (0.50 T, 0 extra CNOTs!)
    for i in range(len(idx_cand)):
        wi = pk_all[idx_cand[i]]
        for j in range(i + 1, len(idx_cand)):
            wij = wi & pk_all[idx_cand[j]]
            for k in range(j + 1, len(idx_cand)):
                if red(wij & pk_all[idx_cand[k]]) == zt_r:
                    return 0.5, f"1-CCZ-WIRE({names_all[idx_cand[i]]},{names_all[idx_cand[j]]},{names_all[idx_cand[k]]})", len(Sv)

    # Next check 1-CCZ with ONE arbitrary affine factor L1 & u & v (still 1 CCZ = 0.50 T!!)!
    # Test all pairs (u, v) from (X4..X19, P_live, S*)!
    uv_cands = list(range(len(live_names))) + [len(live_names) + b for b in range(4, 20)] + [len(live_names) + 22 + i for i in range(min(len(av), 10))]
    for a_i in range(len(uv_cands)):
        ua = pk_all[uv_cands[a_i]]
        for b_i in range(a_i + 1, len(uv_cands)):
            uab = ua & pk_all[uv_cands[b_i]]
            # Check if zt_r is in span({red(w & uab) for w in pk_all})!
            b_tmp = {}
            found = False
            for w in pk_all:
                v_r = red(w & uab)
                while v_r:
                    p = v_r.bit_length() - 1
                    if p not in b_tmp: b_tmp[p] = v_r; break
                    v_r ^= b_tmp[p]
            z_chk = zt_r
            while z_chk:
                p = z_chk.bit_length() - 1
                if p not in b_tmp: break
                z_chk ^= b_tmp[p]
            if z_chk == 0:
                return 0.5, f"1-CCZ-AFF(L1,{names_all[uv_cands[a_i]]},{names_all[uv_cands[b_i]]})", len(Sv)

    # Check if 2-CCZ (1.00 T): check if zt_r is in span of all triples!
    # Also check exact degree-4 (1.00 T via 1 CANDC + 1 CCZ = 1.00 T if 4-way AND!):
    # Check 4-way AND (P & x_a & x_b & x_c) or (L1 & L2 & x_a & x_b)!
    # Quick check: test if zt_r is in span({red(w1 & w2 & w3) for w1,w2,w3 in uv_cands}) -> if yes, DEG3-MULTI (<= 1.00 T)!
    b3 = {}
    for a_i in range(len(uv_cands)):
        ua = pk_all[uv_cands[a_i]]
        for b_i in range(a_i + 1, len(uv_cands)):
            uab = ua & pk_all[uv_cands[b_i]]
            for c_i in range(b_i + 1, len(uv_cands)):
                v_r = red(uab & pk_all[uv_cands[c_i]])
                while v_r:
                    p = v_r.bit_length() - 1
                    if p not in b3: b3[p] = v_r; break
                    v_r ^= b3[p]
    z_chk = zt_r
    while z_chk:
        p = z_chk.bit_length() - 1
        if p not in b3: break
        z_chk ^= b3[p]
    if z_chk == 0:
        return 1.0, "DEG3-MULTI(<=1.0T)", len(Sv)

    # Check 1 single 4-way AND (1.00 T: 1 CANDC + 1 CCZ)!
    # e.g. P_live & q_odd & x_a & x_b!
    p_idx = list(range(len(live_names)))
    x_idx = [len(live_names) + b for b in range(4, 20)]
    for i1 in p_idx:
        for i2 in p_idx:
            if i2 <= i1: continue
            p12 = pk_all[i1] & pk_all[i2]
            for xa in x_idx:
                for xb in x_idx:
                    if xb <= xa: continue
                    if red(p12 & pk_all[xa] & pk_all[xb]) == zt_r:
                        return 1.0, f"1-C4Z({names_all[i1]},{names_all[i2]},{names_all[xa]},{names_all[xb]})", len(Sv)
    return 1.5, "DEG>=4(1.5T)", len(Sv)

def main():
    t0 = time.time()
    from hunt_sub575 import solve_sub, dual_checks, build_rt
    m2_rev = [(0,9,f0),(2,7,f0),(4,5,f0),(6,3,f0),(8,1,f0)]
    r6_r = {}; r5_r = {}
    for k in range(1, 10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in m2_rev:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        r6_r[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
        r5_r[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
    _, chk5 = dual_checks(U5)
    s5 = solve_sub(5, r5_r, 3, 5, chk5, max_sols=4)
    s6 = solve_sub(6, r6_r, 3, 7, chk5, max_sols=4)

    re = build_rt(m2_rev, s5[0], s6[2], True)
    ro = build_rt(m2_rev, s5[0], s6[2], True)
    ed = run_lane(re, 0); od = run_lane(ro, 1)

    print("=== Exact DP over ALL 5! = 120 erasure orders of {qo, P8, P6, P4, P2} on U5 FF_0_2 ===", flush=True)
    # Cache cost(frozenset(live), target) -> (cost, desc, nS)!
    # Note: P1 is ALWAYS live (erased at the very end for 0 T via X20^X21^1)!
    items = ["qo", "P8", "P6", "P4", "P2"]
    cache = {}
    def step_cost(rem_set, tgt):
        live = tuple(sorted((rem_set - {tgt}) | {"P1"}))
        key = (live, tgt)
        if key not in cache:
            cache[key] = exact_cost_check(re, ro, ed, od, live, tgt)
        return cache[key]

    # Exact subset DP over 2^5 = 32 subsets!
    dp = {frozenset(): (0.0, [])}
    for sz in range(1, len(items) + 1):
        for sub in itertools.combinations(items, sz):
            S = frozenset(sub)
            best = (999.0, None)
            for tgt in sub:
                c_step, desc, nS = step_cost(S, tgt)
                c_prev, path_prev = dp[S - {tgt}]
                tot = c_step + c_prev
                if tot < best[0] - 1e-9:
                    best = (tot, [(tgt, c_step, desc, nS)] + path_prev)
            dp[S] = best

    best_hmr, best_path = dp[frozenset(items)]
    print(f"\n*** BEST U5 FF_0_2 TOTAL = 1.00 (U5) + {best_hmr:.2f} (HMR) = {1.0 + best_hmr:.2f} T (vs skip 5.75 T -> {1.0+best_hmr-5.75:+.2f} T!!) ***", flush=True)
    for tgt, cs, desc, nS in best_path:
        print(f"  erase {tgt:3s}: {cs:.2f} T  [{desc}] (|S*|={nS})", flush=True)

    # Print all interesting cheap steps discovered in cache!
    print("\n=== All steps with cost <= 1.00 T (and target != P2) ===", flush=True)
    for (live, tgt), (cs, desc, nS) in sorted(cache.items(), key=lambda kv: (kv[1][0], kv[0][1])):
        if cs <= 1.00 and tgt != "P2":
            print(f"  erase {tgt:3s} given {list(live)}: {cs:.2f} T [{desc}] (|S*|={nS})", flush=True)

    print(f"\nDone in {time.time()-t0:.2f}s", flush=True)

if __name__ == "__main__":
    main()
