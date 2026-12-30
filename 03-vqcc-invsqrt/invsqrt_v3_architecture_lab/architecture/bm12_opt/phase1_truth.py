# SPDX-License-Identifier: Apache-2.0
"""Verified Phase-1 truth finder:
  1) Fix PySAT add_xor & verify EVERY SAT circuit on all 128 inputs!
     Find EXACT minimum MC (AND count) of Q_0[5], Q_0[4], Q_0[3], Q_0[2], Q_0[1], Q_0[0]
     and (Q_0-1)[0], (Q_0-1)[1] (for END!).
  2) Multi-output shared-AND synthesizer (greedy Boyar-Peralta + randomized beam) for:
     - Q_0(v)[0..5] (jointly with don't-care optimization!)
     - R_0(v)[0..9] (jointly with don't-care optimization!)
  3) Exact executable cost of optimized controlled +p(v)*d vs Head22-M1 vs Direct R_0(v) vs Algebraic R_base - eps*d!
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, json, time, threading
from pathlib import Path
import numpy as np
from pysat.solvers import Solver

HERE = Path(__file__).resolve().parent
bd = json.loads((HERE / "q0_bounds.json").read_text())
Q_lo = np.array(bd["Q_lo"], dtype=np.int64)
Q_hi = np.array(bd["Q_hi"], dtype=np.int64)
Q_lo_6 = np.maximum(Q_lo, 64)
Q_hi_6 = np.minimum(Q_hi, 127)
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

def eval_circuit(gates, out_c, n_in=7):
    """Evaluate XOR-AND circuit on all 2^n_in inputs. Returns uint8 array of length 2^n_in."""
    N = 1 << n_in
    vals = [np.ones(N, dtype=np.uint8)] + [((np.arange(N) >> b) & 1).astype(np.uint8) for b in range(n_in)]
    for la, rb in gates:
        L = np.zeros(N, dtype=np.uint8)
        for j in la: L ^= vals[j]
        R = np.zeros(N, dtype=np.uint8)
        for j in rb: R ^= vals[j]
        vals.append(L & R)
    out = np.zeros(N, dtype=np.uint8)
    for j in out_c: out ^= vals[j]
    return out

def sat_mc_single(care_vs, care_vals, n_in=7, k_and=3, timeout_s=6.0):
    """100% VERIFIED SAT encoding for exact k_and-AND XOR-AND circuit on (care_vs -> care_vals)."""
    M = len(care_vs)
    vid = 1
    def new_var():
        nonlocal vid
        v = vid; vid += 1; return v

    A = [[new_var() for _ in range(n_in + 1 + g)] for g in range(k_and)]
    B = [[new_var() for _ in range(n_in + 1 + g)] for g in range(k_and)]
    C = [new_var() for _ in range(n_in + 1 + k_and)]
    clauses = []

    def add_xor2(z, u, v):
        clauses.append([-z, u, v])
        clauses.append([-z, -u, -v])
        clauses.append([z, -u, v])
        clauses.append([z, u, -v])

    def add_xor(lhs, terms):
        if len(terms) == 0:
            clauses.append([-lhs]); return
        if len(terms) == 1:
            clauses.append([-lhs, terms[0]])
            clauses.append([lhs, -terms[0]])
            return
        cur = terms[0]
        for idx in range(1, len(terms)):
            t = terms[idx]
            nxt = lhs if idx == len(terms) - 1 else new_var()
            add_xor2(nxt, cur, t)
            cur = nxt

    def add_and(z, u, v):
        clauses.append([-z, u])
        clauses.append([-z, v])
        clauses.append([z, -u, -v])

    def add_xor_const(terms, target_bit):
        if len(terms) == 0:
            if target_bit: clauses.append([])
            return
        if len(terms) == 1:
            clauses.append([terms[0] if target_bit else -terms[0]])
            return
        cur = terms[0]
        for t in terms[1:-1]:
            nxt = new_var()
            add_xor2(nxt, cur, t)
            cur = nxt
        last = terms[-1]
        if target_bit == 0:
            clauses.append([-cur, last])
            clauses.append([cur, -last])
        else:
            clauses.append([cur, last])
            clauses.append([-cur, -last])

    if k_and >= 1:
        clauses.append([C[n_in + k_and]])

    for row_i in range(M):
        v = int(care_vs[row_i])
        y_val = int(care_vals[row_i])
        in_bits = [1] + [(v >> b) & 1 for b in range(n_in)]
        g_vars = []
        for g in range(k_and):
            l_terms = [A[g][j] for j in range(n_in + 1) if in_bits[j]]
            r_terms = [B[g][j] for j in range(n_in + 1) if in_bits[j]]
            for p in range(g):
                tl = new_var(); add_and(tl, A[g][n_in + 1 + p], g_vars[p]); l_terms.append(tl)
                tr = new_var(); add_and(tr, B[g][n_in + 1 + p], g_vars[p]); r_terms.append(tr)
            lv = new_var(); add_xor(lv, l_terms)
            rv = new_var(); add_xor(rv, r_terms)
            gv = new_var(); add_and(gv, lv, rv)
            g_vars.append(gv)
        o_terms = [C[j] for j in range(n_in + 1) if in_bits[j]]
        for p in range(k_and):
            to = new_var(); add_and(to, C[n_in + 1 + p], g_vars[p]); o_terms.append(to)
        add_xor_const(o_terms, y_val)

    t0 = time.time()
    with Solver(name="cadical195", bootstrap_with=clauses) as s:
        timer = threading.Timer(timeout_s, s.interrupt)
        timer.start()
        try:
            sat = s.solve_limited(expect_interrupt=True)
        finally:
            timer.cancel()
        dt = time.time() - t0
        if sat is True:
            model = set(l for l in s.get_model() if l > 0)
            gates = []
            for g in range(k_and):
                la = [j for j, var in enumerate(A[g]) if var in model]
                rb = [j for j, var in enumerate(B[g]) if var in model]
                gates.append((la, rb))
            out_c = [j for j, var in enumerate(C) if var in model]
            # MANDATORY VERIFICATION!
            got = eval_circuit(gates, out_c, n_in=n_in)
            for row_i in range(M):
                assert int(got[care_vs[row_i]]) == int(care_vals[row_i]), "SAT verification failed!"
            return ("SAT", dt, gates, out_c)
        elif sat is False:
            return ("UNSAT", dt, None, None)
        else:
            return ("TIMEOUT", dt, None, None)

print("=== 1. VERIFIED PySAT EXACT MC SEARCH ON Q_0[5], Q_0[4], Q_0[0], (Q_0-1)[0], R_0[9] ===")
for label, care_fn, ks in [
    ("Q_0[5] (v<=42/43)", lambda v: {((Q >> 5) & 1) for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)}, (2, 3, 4)),
    ("Q_0[4]",            lambda v: {((Q >> 4) & 1) for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)}, (3, 4)),
    ("Q_0[0] (=R_0[0])",  lambda v: {((Q >> 0) & 1) for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)}, (2, 3, 4)),
    ("(Q_0-1)[0] (ext)",  lambda v: {(((Q-1) >> 0) & 1) for Q in range(int(Q_lo[v]), int(Q_hi[v]) + 1)}, (2, 3, 4)),
    ("R_0[9] (sign)",     lambda v: {(((32768 - Q * int(ds[v])) >> 9) & 1) for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)}, (2, 3, 4)),
]:
    cv = []; yv = []
    for v in range(128):
        s = care_fn(v)
        if len(s) == 1:
            cv.append(v); yv.append(next(iter(s)))
    print(f"  Target {label} ({len(cv)} cares):")
    for k in ks:
        st, dt, gates, outc = sat_mc_single(cv, yv, n_in=7, k_and=k, timeout_s=4.0)
        print(f"    k={k} ANDs: {st:7s} ({dt:.2f}s)" + (f" VERIFIED! gates={gates}" if st == "SAT" else ""))
        if st == "SAT":
            break

# ========================================================================
# PART 2: CHECK EXACT CONSTRUCTIVE COST OF Q_0(v) VIA PIECEWISE-LINEAR + SHARED CIRCUITS!
# ========================================================================
print("\n=== 2. CHECK COMPACT ALGEBRAIC FORMULA FOR Q_0(v) IN [Q_lo_6, Q_hi_6] ===")
# Notice Q_0[5] = [v <= 43] = ~v6 & (~v5 | (~v4 & (~v3 | ~v2))) -> ONLY 3 ANDs!!
# Check: v <= 43 <=> v6==0 AND NOT(v5 & (v4 | (v3 & v2)))!
# Wait: 43 = 0b0101011 -> v > 43 <=> v6 | (v5 & (v4 | (v3 & v2)))!
#   g0 = v3 & v2
#   g1 = ~v4 & ~g0   (= ~(v4 | g0))
#   g2 = v5 & ~g1    (= v5 & (v4 | g0))
#   Q_0[5] = ~v6 & ~g2  --> ONLY 4 ANDs (or 3 ANDs if v<=43 has a 3-AND circuit — PySAT above checks!)
# Now check: GIVEN Q_0[5..0] as a 6-bit monotone step function of v,
# what is the EXACT cost of a 4-segment or 8-segment PWL circuit for Q_0(v) when we optimize the arithmetic?!
# Look at PWL8 in rethink_width:
#   seg 0 (v=  0.. 15): (2051 - 15*vl) >> 4  -> wait: 15*vl = 16*vl - vl!
#   seg 1 (v= 16.. 31): (1814 - 11*vl) >> 4  -> 11*vl = 8*vl + 3*vl
#   seg 2 (v= 32.. 47): (1644 - 10*vl) >> 4  -> 10*vl = 8*vl + 2*vl
#   seg 3 (v= 48.. 63): (1488 -  8*vl) >> 4  ->  8*vl (1 bit!)
#   seg 4 (v= 64.. 79): (1362 -  6*vl) >> 4  ->  6*vl = 4*vl + 2*vl
#   seg 5 (v= 80.. 95): (1262 -  6*vl) >> 4  ->  6*vl = 4*vl + 2*vl
#   seg 6 (v= 96..111): (1168 -  4*vl) >> 4  ->  4*vl (1 bit!)
#   seg 7 (v=112..127): (1088 -  4*vl) >> 4  ->  4*vl (1 bit!)
# HOLD ON!! Look at the CSD / signed-digit slopes S[seg] in shift=4 (and shift=3!):
# Can we choose S[seg] in {16, 12, 10, 8, 6, 4} or {16, 12, 8, 8, 6, 6, 4, 4} (ONLY 2 non-zero bits per slope!!)?!
print("  Check 8-segment PWL with 2-bit / power-of-2 slopes (shift=3 or 4):")
for sh in (3, 4):
    allowed_sl = [s for s in range(0, 1 << (sh + 1)) if bin(s).count("1") <= 2 or bin((1 << (sh+1)) - s).count("1") <= 2]
    # Specifically slopes with NAF weight <= 2:
    def naf_w(n):
        w = 0
        while n:
            if n & 1:
                z = 2 - (n & 3); n -= z; w += 1
            n >>= 1
        return w
    sl_w1 = [s for s in range(1, 1 << (sh + 1)) if naf_w(s) == 1]
    sl_w2 = [s for s in range(1, 1 << (sh + 1)) if naf_w(s) <= 2]
    for tag, sls in [("NAF<=1 (1 term!)", sl_w1), ("NAF<=2 (<=2 terms!)", sl_w2)]:
        res = []
        ok = True
        for seg in range(8):
            vl = np.arange(16)
            lo_s = Q_lo_6[seg*16:(seg+1)*16]
            hi_s = Q_hi_6[seg*16:(seg+1)*16]
            found = None
            for sl in sls:
                a_min = int(((lo_s << sh) + sl * vl).max())
                a_max = int((((hi_s + 1) << sh) - 1 + sl * vl).min())
                if a_min <= a_max:
                    found = (sl, a_min, a_max); break
            if not found: ok = False
            res.append(found)
        print(f"    sh={sh}, {tag:18s}: ok={ok} -> {res}")

# ========================================================================
# PART 3: CHECK EXACT COST OF 8-SEGMENT QUADRATIC R_0(v) DIRECTLY (ZERO Q_0*d!!)
# ========================================================================
print("\n=== 3. CHECK 8-SEGMENT & 16-SEGMENT PIECEWISE POLYNOMIAL FOR R_0(v) DIRECTLY ===")
# WAIT A SECOND!! Look at sh=3, NAF<=2 above (or sh=3 exact PWL8):
# If on 8 segments, Q_0(v) = (A[seg] - S[seg]*vl) >> 3:
#   Wait: inside segment `seg`, S[seg]*vl >> 3 still has a floor!
#   HOW MANY segments do we need for Q_0(v) = A[seg] - S[seg]*(vl >> k) with ZERO floor (exact)?
#   We already checked 16 segments (failed on 15/16) and 32 segments (failed on 16/32 because slope -1/2!).
#   WAIT A SECOND!! ON 32 SEGMENTS (v = 4*h + l, l in {0, 1, 2, 3}), WHAT IF WE ALLOW l >> 1 (= l_1, BIT 1 OF v!!) AS WELL AS l?!
#   CHECK!! On EVERY ONE of the 32 segments (l = 2*l_1 + l_0):
#     - Slope -1:   Q = A - l = A - 2*l_1 - l_0
#     - Slope -1/2: Q = A - l_1                     (NO FLOOR!! PURE BIT l_1!!)
#     - Slope -3/4: Q = A - l_1 - (l_0 | ...) ? Wait: l in {0,1,2,3}: (0, -1, -2, -2) = -(l_1 + (l_0 | l_1))? Wait: 0,1,2,2 -> -l_1 - (l_0 & ~l_1) - l_1? No, check!
#     - Slope  0:   Q = A                           (CONSTANT!!)
#   CHECK HOW MANY OF THE 32 SEGMENTS FIT Q_0(4h+l) = A(h) - b1(h)*l_1 - b0(h)*l_0  (AFFINE IN l_0, l_1 -> ZERO FLOOR!!)!
ok_aff32 = 0
aff32_list = []
for h in range(32):
    lo_s = Q_lo[4*h:4*h+4]
    hi_s = Q_hi[4*h:4*h+4]
    l0 = np.array([0, 1, 0, 1])
    l1 = np.array([0, 0, 1, 1])
    found = None
    for b1 in (0, 1, 2):
        for b0 in (0, 1):
            lo_a = int((lo_s + b1 * l1 + b0 * l0).max())
            hi_a = int((hi_s + b1 * l1 + b0 * l0).min())
            if lo_a <= hi_a:
                found = (b1, b0, lo_a, hi_a); break
        if found: break
    if found: ok_aff32 += 1
    aff32_list.append(found)
print(f"  32-segment AFFINE Q_0(4h + 2*l1 + l0) = A(h) - b1(h)*l1 - b0(h)*l0: {ok_aff32}/32 feasible!!")
if ok_aff32 == 32:
    print("  ALL 32/32 SEGMENTS ARE 100% EXACT AFFINE IN (l_0, l_1)!!")
    for h in range(32):
        b1, b0, la, ha = aff32_list[h]
        print(f"    h={h:2d} (v={4*h:3d}..{4*h+3:3d}): b1={b1}, b0={b0}, A in [{la},{ha}]")
else:
    print("  Failing h:", [h for h in range(32) if aff32_list[h] is None])

# ALSO CHECK 16 SEGMENTS (v = 8*h + l, l = 4*l2 + 2*l1 + l0):
#   Q_0(8h + l) = A(h) - b2(h)*l2 - b1(h)*l1 - b0(h)*l0  (PURE AFFINE IN (l0, l1, l2)!!)
ok_aff16 = 0
aff16_list = []
for h in range(16):
    lo_s = Q_lo[8*h:8*h+8]
    hi_s = Q_hi[8*h:8*h+8]
    l0 = np.array([i & 1 for i in range(8)])
    l1 = np.array([(i >> 1) & 1 for i in range(8)])
    l2 = np.array([(i >> 2) & 1 for i in range(8)])
    found = None
    for b2 in range(5):
        for b1 in range(3):
            for b0 in range(2):
                lo_a = int((lo_s + b2*l2 + b1*l1 + b0*l0).max())
                hi_a = int((hi_s + b2*l2 + b1*l1 + b0*l0).min())
                if lo_a <= hi_a:
                    found = (b2, b1, b0, lo_a, hi_a); break
            if found: break
        if found: break
    if found: ok_aff16 += 1
    aff16_list.append(found)
print(f"\n  16-segment AFFINE Q_0(8h + 4*l2 + 2*l1 + l0) = A(h) - b2*l2 - b1*l1 - b0*l0: {ok_aff16}/16 feasible!!")
for h in range(16):
    print(f"    h={h:2d} (v={8*h:3d}..{8*h+7:3d}): {aff16_list[h]}")

# ALSO CHECK 8 SEGMENTS (v = 16*h + l, l = 8*l3 + 4*l2 + 2*l1 + l0):
ok_aff8 = 0
aff8_list = []
for h in range(8):
    lo_s = Q_lo[16*h:16*h+16]
    hi_s = Q_hi[16*h:16*h+16]
    ls = [np.array([(i >> b) & 1 for i in range(16)]) for b in range(4)]
    found = None
    for b3 in range(9):
        for b2 in range(5):
            for b1 in range(3):
                for b0 in range(2):
                    lo_a = int((lo_s + b3*ls[3] + b2*ls[2] + b1*ls[1] + b0*ls[0]).max())
                    hi_a = int((hi_s + b3*ls[3] + b2*ls[2] + b1*ls[1] + b0*ls[0]).min())
                    if lo_a <= hi_a:
                        found = (b3, b2, b1, b0, lo_a, hi_a); break
                if found: break
            if found: break
        if found: break
    if found: ok_aff8 += 1
    aff8_list.append(found)
print(f"\n  8-segment AFFINE Q_0(16h + l) = A(h) - sum b_j*l_j: {ok_aff8}/8 feasible!!")
for h in range(8):
    print(f"    h={h:2d} (v={16*h:3d}..{16*h+15:3d}): {aff8_list[h]}")
