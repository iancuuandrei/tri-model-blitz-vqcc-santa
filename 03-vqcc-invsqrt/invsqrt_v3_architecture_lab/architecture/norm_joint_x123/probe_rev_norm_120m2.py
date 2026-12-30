# SPDX-License-Identifier: Apache-2.0
"""Attack 3 Deep Search: Scan ALL 120 mod-2 matchings `m2` on {0,2,4,6,8} x {1,3,5,7,9}
for U7 (3.00 T), U6 (2.00 T), and U5 (1.00 T) reverse NORM routes!
norm_root_opt only ever tested 3 of the 120 matchings (rev, fus, std)!
Wait: check how fast we can screen ALL 120 matchings:
  1. For each m2 in all 120 permutations of {1,3,5,7,9}, check if L=6 (<=7 swaps) and L=5 (<=5 swaps)
     are SAT in U7 / U6 / U5!
  2. For every valid route (both flip=False and flip=True), compute the SINGLE-LANE symbolic switch-diff
     witness coverage for c = 1..8 (which P_{c+1} have deg2 witnesses!) in 0.002s each!
  3. Pair the best (even_route, odd_route) candidates and run the EXACT multi-step cascade S* + DAG DP!
"""
import os, sys, time, itertools
from functools import lru_cache
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from probe_rev_norm_zero_cleanup import (
    f0, f1, f2, f3, P10, one_10, dual_checks, solve_sub, build_rt, sym_diffs_lane, cascade_closure_sym
)

def make_ds(seed=77, per_k=300):
    rng = np.random.default_rng(seed)
    xs_list = [np.arange(1, 256, dtype=np.int64)]
    for k in range(0, 7):
        lo = 1 << (20 - 2 * k); hi = min(3133453, 1 << (22 - 2 * k))
        xs_list.append(rng.integers(lo, hi, size=per_k, dtype=np.int64))
    xs = np.unique(np.concatenate(xs_list))
    ki = np.array([9 if xv <= 15 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
    Xin = np.array([((xs << (2 * ki)) >> b) & 1 for b in range(22)], dtype=np.uint8)
    Xout = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
    Pb = {j: (ki >= j).astype(np.uint8) for j in range(1, 10)}
    return xs, ki, Xin, Xout, Pb

def pack(a):
    return int.from_bytes(np.packbits(a, bitorder="little"), "little")

def run_lane(rt, lane, Xin, ki):
    cur = Xin.copy(); diffs = [None] * len(rt)
    for i in range(len(rt) - 1, -1, -1):
        a, b, m = rt[i]
        c = ((m >> ki) & 1).astype(np.uint8)
        ya, yb = 2 * a + lane, 2 * b + lane
        d = c & (cur[ya] ^ cur[yb])
        diffs[i] = d; cur[ya] ^= d; cur[yb] ^= d
    return diffs

def rref_bas(vecs):
    b = {}
    for w in vecs:
        t = w
        while t:
            p = t.bit_length() - 1
            if p not in b: b[p] = t; break
            t ^= b[p]
    return b

def insp(b, w):
    t = w
    while t:
        p = t.bit_length() - 1
        if p not in b: return False
        t ^= b[p]
    return True

def score_single_lane_sstar(rt, b10_full):
    """Fast proxy: dimension of symbolic S* on a single lane, and count of deg-2 reachable leading bits!"""
    ex, es = sym_diffs_lane(rt)
    # Use a single lane (110 bits: 10 classes x 11 pos)
    active = 0
    for k in range(10):
        for p in range(11 - k):
            active |= (1 << (11 * k + p))
    def enc(sym_list):
        out = []
        for col in sym_list:
            v = 0
            for k in range(10):
                for p in range(11):
                    if (col[k] >> p) & 1: v |= (1 << (11 * k + p))
            out.append(v & active)
        return out
    X_enc = enc(ex); SW_enc = enc(es)
    def mul_p(p10, vec):
        res = 0
        for k in range(10):
            if (p10 >> k) & 1: res |= (vec & (0x7FF << (11 * k)))
        return res & active
    # Count how many switches fall into S* at each level of U7_std:
    # Specifically check S* at the HARD levels: P6 (b10={1,P1,P2,P4,Q5}), P5 (b10={1,P1,P2,P4}), P4 (b10={1,P1,P2}), P2 (b10={1,P1})!
    def s_dim(b10):
        S_piv = {}; tgt = {}
        def add_t(v):
            while v:
                p = v.bit_length() - 1
                if p not in tgt: tgt[p] = v; return
                v ^= tgt[p]
        for w in X_enc:
            for p10 in b10: add_t(mul_p(p10, w))
        for _ in range(8):
            rems = []
            for w in SW_enc:
                v = w
                for p in sorted(tgt.keys(), reverse=True):
                    if (v >> p) & 1: v ^= tgt[p]
                rems.append(v)
            piv = {}; new_m = []
            for i, r in enumerate(rems):
                x = r; mm = 1 << i
                while x:
                    p = x.bit_length() - 1
                    if p not in piv: piv[p] = (x, mm); break
                    a, b = piv[p]; x ^= a; mm ^= b
                else:
                    new_m.append(mm)
            added = 0
            for mm in new_m:
                v = 0
                for i in range(len(SW_enc)):
                    if (mm >> i) & 1: v ^= SW_enc[i]
                t = v
                while t:
                    p = t.bit_length() - 1
                    if p not in S_piv:
                        S_piv[p] = t
                        for p10 in b10: add_t(mul_p(p10, v))
                        added += 1; break
                    t ^= S_piv[p]
            if added == 0: break
        return len(S_piv), list(S_piv.values())

    d_full, _ = s_dim(b10_full)
    d_p6, _ = s_dim([one_10, P10[1], P10[2], P10[4], P10[5] ^ P10[3]])
    d_p5, _ = s_dim([one_10, P10[1], P10[2], P10[4]])
    d_p4, _ = s_dim([one_10, P10[1], P10[2]])
    d_p2, _ = s_dim([one_10, P10[1]])
    return (d_p2, d_p4, d_p5, d_p6, d_full)

def main():
    t0 = time.time()
    U7 = [one_10, f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
    U5 = [one_10, f0, f1, f2, f3, f1 & f2]
    _, chk7 = dual_checks(U7)
    _, chk5 = dual_checks(U5)

    evens = [0, 2, 4, 6, 8]
    all_perms = list(itertools.permutations([1, 3, 5, 7, 9]))
    print(f"Scanning ALL {len(all_perms)} mod-2 matchings for U7 and U5...", flush=True)

    b10_u7 = [one_10, P10[1], P10[2], P10[4], P10[5]^P10[3], P10[6], P10[7]^P10[3], P10[8]]
    u7_rts = []
    u5_sat_m2 = 0
    u7_sat_m2 = 0
    for idx, perm in enumerate(all_perms):
        m2 = [(evens[i], perm[i], f0) for i in range(5)]
        r6, r5 = {}, {}
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
        s5 = solve_sub(5, r5, 3, 5, chk7, max_sols=2)
        if not s5: continue
        s6 = solve_sub(6, r6, 3, 7, chk7, max_sols=2)
        if not s6: continue
        u7_sat_m2 += 1
        # Also check U5!
        s5_5 = solve_sub(5, r5, 3, 5, chk5, max_sols=1)
        s6_5 = solve_sub(6, r6, 3, 7, chk5, max_sols=1) if s5_5 else []
        is_u5 = bool(s5_5 and s6_5)
        if is_u5: u5_sat_m2 += 1
        for i5 in range(len(s5)):
            for i6 in range(len(s6)):
                for fl in (False, True):
                    rt = build_rt(m2, s5[i5], s6[i6], fl)
                    sc = score_single_lane_sstar(rt, b10_u7)
                    u7_rts.append((sc, f"p{idx}_{perm}_{i5}_{i6}_{'F' if fl else 'N'}", rt, is_u5))
                    if sc[0] > 0 or sc[1] > 2 or sc[2] > 2 or sc[3] > 3:
                        print(f"  *** EXCITING ROUTE {u7_rts[-1][1]}: (d_p2,d_p4,d_p5,d_p6,d_full)={sc}, u5={is_u5} ***", flush=True)

    print(f"\nALL 120 matchings scanned in {time.time()-t0:.2f}s! SAT: U7={u7_sat_m2}/120, U5={u5_sat_m2}/120, total routes={len(u7_rts)}", flush=True)
    # Show top routes by each metric!
    for ci, cname in [(0, "d_p2"), (1, "d_p4"), (2, "d_p5"), (3, "d_p6"), (4, "d_full")]:
        top = sorted(u7_rts, key=lambda r: (r[0][ci], sum(r[0])), reverse=True)[:5]
        print(f"  Top by {cname}: {[(r[0], r[1]) for r in top]}")

    # Now take the top 20 diverse routes (union of top 6 by each metric!) and test ALL pairs for
    # deg-2 hits on P2, P4, Q5, P6 (the 4 expensive wires in skip's U7 = 2.75 T!)!!
    pool_dict = {}
    for ci in range(5):
        for r in sorted(u7_rts, key=lambda r: (r[0][ci], sum(r[0])), reverse=True)[:6]:
            pool_dict[r[1]] = r[2]
    pool = list(pool_dict.items())
    print(f"\nTesting {len(pool)}x{len(pool)} = {len(pool)**2} pairs for deg2 hits on P2, P4, Q5, P6...", flush=True)

    xs, ki, Xin, Xout, Pb = make_ds()
    N = len(xs); ONE_B = (1 << N) - 1
    XPK = [pack(Xout[b]) for b in range(22)]
    Ppk = {j: pack(Pb[j]) for j in range(1, 10)}
    Q5_pk = pack(Pb[5] ^ Pb[3])
    Q7_pk = pack(Pb[7] ^ Pb[3])
    Q9_pk = pack(Pb[9] ^ Pb[3])

    de = {nm: run_lane(rt, 0, Xin, ki) for nm, rt in pool}
    do = {nm: run_lane(rt, 1, Xin, ki) for nm, rt in pool}

    targets = [
        ("P2_deg2", [one_10, P10[1]], [Ppk[1]], Ppk[2]),
        ("P4_deg2", [one_10, P10[1], P10[2]], [Ppk[1], Ppk[2]], Ppk[4]),
        ("Q5_deg2", [one_10, P10[1], P10[2], P10[4]], [Ppk[1], Ppk[2], Ppk[4]], Q5_pk),
        ("P6_deg2", [one_10, P10[1], P10[2], P10[4], P10[5]^P10[3]], [Ppk[1], Ppk[2], Ppk[4], Q5_pk], Ppk[6]),
        ("P5_deg2_wP3", [one_10, P10[1], P10[2], P10[3], P10[4]], [Ppk[1], Ppk[2], Ppk[3], Ppk[4]], Ppk[5]),
        ("P6_deg2_wP3", [one_10, P10[1], P10[2], P10[3], P10[4], P10[5]], [Ppk[1], Ppk[2], Ppk[3], Ppk[4], Ppk[5]], Ppk[6]),
    ]
    hits = {t[0]: [] for t in targets}
    for nme, rte in pool:
        for nmo, rto in pool:
            ed, od = de[nme], do[nmo]
            for tnm, b10, pks, tgt_pk in targets:
                Sv = cascade_closure_sym(rte, rto, b10)
                if not Sv: continue
                av = [pack(np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]))
                      for _, mm in Sv]
                pk = pks + XPK + av
                d2 = [ONE_B] + pk + [pk[a] & pk[b] for a in range(len(pk)) for b in range(a + 1, len(pk))]
                if insp(rref_bas(d2), tgt_pk):
                    hits[tnm].append((nme, nmo, len(Sv)))
                    if len(hits[tnm]) <= 5:
                        print(f"  *** HIT {tnm}: ({nme}, {nmo}) |S*|={len(Sv)} ***", flush=True)

    print("\nSummary of deg-2 hits across all pairs:")
    for tnm, hs in hits.items():
        print(f"  {tnm:12s}: {len(hs)} hits")
    print(f"Total elapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
