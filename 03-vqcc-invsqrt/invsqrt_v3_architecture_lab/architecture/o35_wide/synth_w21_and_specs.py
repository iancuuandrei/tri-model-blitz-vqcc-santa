#!/usr/bin/env python3
"""Ultra-compact 2-clean-wire synthesis for:
1. w21 (= q17! Exact same 191-care truth table!) targeting <= 11.5 - 13.0 T on 2 clean wires!
   Tests BOTH quadrant orderings (unmasked Q00 with doubly-masked Q11[41 cares],
   AND unmasked Q10 with doubly-masked Q00[57 cares]) AND checks exact d=0/d=1/d=2 costs!
2. SPEC[14] (target <= 5.0 T) and SPEC[13] (target <= 5.5 T) on 2 clean wires (S0/S1/2H)!
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, time, random, json
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT / "src"
C58 = OUT.parent / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(OUT.parent / "neon58_main" / "exp"))

import core, reduced, idle
from find_w21_circuit import (
    bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic,
    verify_factored, search_func, eval_poly_from_best, get_w21_data
)

# ==================== 1. w21 / q17 2-clean-wire ultra-compression ====================
print("=== 1. w21 / q17 exact 191-care 2-clean-wire synthesis ===", flush=True)
pts, y = get_w21_data()
# Verify w21_tab == q17_tab on a quick check using base.npy first 100k + random?
# Already verified in synth_w21_q17_stump.py across ALL 3,133,452 rows!

def sub_q(b6, b5):
    m = (((pts >> 6) & 1) == b6) & (((pts >> 5) & 1) == b5)
    p = (pts[m] & 31) | (((pts[m] >> 7) & 1) << 5)  # 6 vars: bits 0..4, bit 5=w20
    return p, y[m]

Q = {(b6, b5): sub_q(b6, b5) for b6 in (0, 1) for b5 in (0, 1)}
for k, (pk, yk) in Q.items():
    print(f"  Quadrant Q{k[0]}{k[1]}: {len(pk)} cares, ones={int(yk.sum())}", flush=True)

def pack(r, n):
    if r is None: return None
    tot, depth, rk, gates, bsol, dd, pairs = r
    const, lin, prods = factor_quadratic(bsol, dd, pairs)
    return dict(tot=tot, depth=depth, rank=rk, gates=gates, const=const, lin=lin, prods=prods, n=n)

# Strategy A: Q00 unmasked!
# w21 = Q00 ^ v5 & B ^ v6 & A ^ (v6 & v5) & C
# where B = Q01 ^ Q00 (49 cares), A = Q10 ^ Q00 (44 cares), C = Q11 ^ Q00 ^ A ^ B (41 cares!)
print("\n--- Strategy A: Q00 (57 cares) UNMASKED, Q11 (41 cares) doubly masked ---", flush=True)
p00, y00 = Q[(0, 0)]
p01, y01 = Q[(0, 1)]
p10, y10 = Q[(1, 0)]
p11, y11 = Q[(1, 1)]

best_Q00 = None
for sd in range(1, 10):
    r = search_func(f"Q00_d2_s{sd}", p00, y00, 6, n_hidden=2, budget_s=2.5, beam_w=12, seed=sd, want_tot=3)
    if r and (best_Q00 is None or r[0] < best_Q00[0]):
        best_Q00 = r
        if best_Q00[0] <= 3: break
print("  Best Q00 (d<=2):", best_Q00[:3] if best_Q00 else None, flush=True)

# Also check d=1 for Q00 (on 57 cares, maybe d=1, rk=2 or 3!)
best_Q00_d1 = None
for sd in range(1, 6):
    r = search_func(f"Q00_d1_s{sd}", p00, y00, 6, n_hidden=1, budget_s=1.5, beam_w=12, seed=100+sd, want_tot=3)
    if r and (best_Q00_d1 is None or r[0] < best_Q00_d1[0]):
        best_Q00_d1 = r
print("  Best Q00 (d<=1):", best_Q00_d1[:3] if best_Q00_d1 else None, flush=True)
if best_Q00_d1 and (best_Q00 is None or best_Q00_d1[0] <= best_Q00[0]):
    best_Q00 = best_Q00_d1

stratA = None
if best_Q00:
    q00_on_01, _ = eval_poly_from_best(best_Q00, 6, p01)
    q00_on_10, _ = eval_poly_from_best(best_Q00, 6, p10)
    q00_on_11, _ = eval_poly_from_best(best_Q00, 6, p11)
    yB = y01 ^ q00_on_01
    yA = y10 ^ q00_on_10
    best_B = None
    for sd in range(1, 10):
        r = search_func(f"A_B_s{sd}", p01, yB, 6, n_hidden=1, budget_s=1.5, seed=sd, want_tot=2)
        if r and (best_B is None or r[0] < best_B[0]):
            best_B = r
            if best_B[0] <= 2: break
    best_A = None
    for sd in range(1, 10):
        r = search_func(f"A_A_s{sd}", p10, yA, 6, n_hidden=1, budget_s=1.5, seed=sd, want_tot=2)
        if r and (best_A is None or r[0] < best_A[0]):
            best_A = r
            if best_A[0] <= 2: break
    print("  StratA B (49 cares):", best_B[:3] if best_B else None, flush=True)
    print("  StratA A (44 cares):", best_A[:3] if best_A else None, flush=True)
    if best_B and best_A:
        B_on_11, _ = eval_poly_from_best(best_B, 6, p11)
        A_on_11, _ = eval_poly_from_best(best_A, 6, p11)
        yC = y11 ^ q00_on_11 ^ B_on_11 ^ A_on_11
        # Check d=0 FIRST for C (41 cares!), then d=1!
        best_C = search_func("A_C_d0", p11, yC, 6, n_hidden=0, budget_s=1.0, seed=1)
        if best_C is None or best_C[0] > 1:
            for sd in range(1, 10):
                r = search_func(f"A_C_d1_s{sd}", p11, yC, 6, n_hidden=1, budget_s=1.5, seed=sd, want_tot=2)
                if r and (best_C is None or r[0] < best_C[0]):
                    best_C = r
                    if best_C[0] <= 2: break
        print("  StratA C (41 cares):", best_C[:3] if best_C else None, flush=True)
        stratA = dict(Q00=pack(best_Q00, 6), B=pack(best_B, 6), A=pack(best_A, 6), C=pack(best_C, 6))

# Strategy B: Try ALL 4 unmasked quadrants (Q10, Q11, Q01, Q00) where the 2nd & 3rd use d=1,rk=1 and 4th uses d<=1!
# Wait: look at Q10 (d=0, rk=1 = 1 T!!) unmasked:
#   w21 = Q10 ^ (v6 & v5) & (Q11^Q10) ^ (~v6 & v5) & (Q01^Q10) ^ (~v6 & ~v5) & (Q00^Q10)
# Wait: EVEN BETTER — test ALL 3 pairings for Q10 unmasked:
#   B1: w21 = Q10 ^ v5 & (Q11^Q10) ^ (~v6) & (Q01^Q11) ^ (~v6 & ~v5) & (Q00^Q10^Q01^Q11)
#   Notice Q01^Q10 is ALREADY known d=1, rk=1! And Q11^Q10 is ALREADY known d=1, rk=1?
#   Check Q11 unmasked too:
#   w21 = Q11 ^ (~v5) & (Q10^Q11) ^ (~v6) & (Q01^Q11) ^ (~v6 & ~v5) & (Q00^Q10^Q01^Q11)
print("\n--- Strategy B: Q01 (49 cares) UNMASKED, Q10 (44 cares) doubly masked ---", flush=True)
best_Q01 = None
for sd in range(1, 8):
    r = search_func(f"Q01_d1_s{sd}", p01, y01, 6, n_hidden=1, budget_s=1.5, seed=sd, want_tot=2)
    if r and (best_Q01 is None or r[0] < best_Q01[0]):
        best_Q01 = r
        if best_Q01[0] <= 2: break
print("  Best Q01 (d<=1):", best_Q01[:3] if best_Q01 else None, flush=True)

# Strategy C: Check Q00 ^ Q10 with d=1 (maybe d=1, rk=2!! = 3 T -> masked by ~v6&~v5 = 5.5 T!)
# Also check BOTH Q10 (all nullspace members of Q10!) so Q11^Q10 is d=1,rk=1!
print("\n--- Strategy C: Q10 unmasked (1 T) + v5 & B + (~v6) & A + (~v6&~v5) & C ---", flush=True)
best_Q10 = search_func("Q10", p10, y10, 6, n_hidden=0, budget_s=1.0, seed=1)
q10_11, _ = eval_poly_from_best(best_Q10, 6, p11)
q10_01, _ = eval_poly_from_best(best_Q10, 6, p01)
q10_00, _ = eval_poly_from_best(best_Q10, 6, p00)
# Notice: if we mask with (~v6) and v5, then:
#   (1,0) -> Q10
#   (1,1) -> Q10 ^ B  => B = Q11 ^ Q10
#   (0,1) -> Q10 ^ B ^ A => A = Q01 ^ Q10 ^ B
#   (0,0) -> Q10 ^ A ^ C => C = Q00 ^ Q10 ^ A
# Let's search B (d=1, rk=1) carefully!
best_cB = None
for sd in range(1, 20):
    r = search_func(f"C_B_s{sd}", p11, y11 ^ q10_11, 6, n_hidden=1, budget_s=1.2, seed=200+sd, want_tot=2)
    if r and (best_cB is None or r[0] < best_cB[0]):
        best_cB = r
        if best_cB[0] <= 2: break
print("  StratC B = Q11^Q10 (41 cares):", best_cB[:3] if best_cB else None, flush=True)
stratC = None
if best_cB:
    cB_01, _ = eval_poly_from_best(best_cB, 6, p01)
    best_cA = None
    for sd in range(1, 15):
        r = search_func(f"C_A_s{sd}", p01, y01 ^ q10_01 ^ cB_01, 6, n_hidden=1, budget_s=1.5, seed=300+sd, want_tot=2)
        if r and (best_cA is None or r[0] < best_cA[0]):
            best_cA = r
            if best_cA[0] <= 2: break
    print("  StratC A = Q01^Q10^B (49 cares):", best_cA[:3] if best_cA else None, flush=True)
    if best_cA:
        cA_00, _ = eval_poly_from_best(best_cA, 6, p00)
        yC_c = y00 ^ q10_00 ^ cA_00
        best_cC = None
        for sd in range(1, 15):
            r = search_func(f"C_C_d1_s{sd}", p00, yC_c, 6, n_hidden=1, budget_s=1.5, seed=400+sd, want_tot=3)
            if r and (best_cC is None or r[0] < best_cC[0]):
                best_cC = r
                if best_cC[0] <= 3: break
        print("  StratC C = Q00^Q10^A (57 cares, d=1):", best_cC[:3] if best_cC else None, flush=True)
        stratC = dict(Q10=pack(best_Q10, 6), B=pack(best_cB, 6), A=pack(best_cA, 6), C=pack(best_cC, 6))

# ==================== 2. SPEC[14] and SPEC[13] on 2 clean wires ====================
print("\n=== 2. Synthesizing 2-clean-wire SPEC[14] and SPEC[13] ===", flush=True)
base_db = np.load(C58 / "base.npy", mmap_mode="r")
cares = {t: set() for t in (14, 13)}
tts = {}
for t in (14, 13):
    g = reduced.SPEC[t]; n = g[1]
    c = core.Tape(36); ins = list(range(n)); piv = n; c.free = [25, 26, 27]
    reduced.rotate(c, ins, piv, g)
    s = core.K.Sim(1 << n, 36); s.set_word(ins, np.arange(1 << n, dtype=np.int64)); s.run(c.ops)
    tts[t] = s.q[piv].astype(np.int64)

for lo in range(0, len(base_db), 500000):
    sl = slice(lo, min(lo + 500000, len(base_db)))
    d0 = base_db[sl]
    q = d0["q"].astype(np.int64); v = q - 128; d = 2 * q + 1
    u = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
    rem = (1 << 27) + u - 3 * d * (1 << 17)
    for t in (16, 15, 14, 13):
        s_t = (rem >= 0).astype(np.int64)
        if t in (14, 13):
            n = reduced.SPEC[t][1]
            v_bits = v >> (8 - n)
            r22 = (rem >> 22) & 1
            cares[t].update(np.unique(v_bits | (r22 << (n - 1))).tolist())
        rem = rem - (2 * s_t - 1) * (d << t)

for t in (14, 13):
    print(f"  SPEC[{t}] exact cares: {len(cares[t])}/{1<<reduced.SPEC[t][1]}", flush=True)

def search_s1_fast(name, pts, y, n, want_rk, budget_s=18.0, seed=1):
    """Search S1 (3.5+rk T) AND S1_no_xor (a=P0(x), b=P1(x,a), ap=a^P2(x,b) -> 3.5+rk T)
    AND S0 (3.0+rk T) AND 2H (2.0+rk T)!"""
    t0 = time.time()
    rng = random.Random(seed)
    ones, xs, yt = bitvecs(pts, y, n)
    # First try 2H (2 hidden ANDs -> 2.0 + rk T on 2 clean wires!)
    r2h = search_func(f"{name}_2H", pts, y, n, n_hidden=2, budget_s=4.0, beam_w=12, seed=seed, want_tot=4)
    best = None
    if r2h:
        tot, depth, rk, gates, bsol, dd, pairs = r2h
        best = (float(tot), "2H", rk, gates, bsol, dd, pairs)
        print(f"  [{name}] HIT 2H d={depth}, rk={rk} => {tot:.1f} T!", flush=True)
        if tot <= 3.5 + want_rk:
            return best
    # Build slices for S1
    slices = []
    for i in range(n):
        for b in (0, 1):
            sm = sum((1 << r) for r, z in enumerate(pts) if ((int(z) >> i) & 1) == b)
            if sm.bit_count() >= 5: slices.append(sm)
    for i in range(n):
        for j in range(i + 1, n):
            for bi in (0, 1):
                for bj in (0, 1):
                    sm = sum((1 << r) for r, z in enumerate(pts) if (((int(z)>>i)&1)==bi) and (((int(z)>>j)&1)==bj))
                    if sm.bit_count() >= 5: slices.append(sm)
    def in_quad_m(ws, mask):
        basis = {}
        def ins(w):
            w &= mask
            while w:
                p = w.bit_length() - 1
                if p not in basis: basis[p] = w; return
                w ^= basis[p]
        ins(ones)
        for w in ws: ins(w)
        for i in range(len(ws)):
            wi = ws[i] & mask
            if not wi: continue
            for j in range(i + 1, len(ws)): ins(wi & ws[j])
        z = yt & mask
        while z:
            p = z.bit_length() - 1
            if p not in basis: return False
            z ^= basis[p]
        return True
    def sc(ws): return sum(sm.bit_count() for sm in slices if in_quad_m(ws, sm))
    def rpair(d):
        while True:
            ma = rng.randrange(2, 1 << (d + 1))
            mb = rng.randrange(2, 1 << (d + 1))
            if (ma & ~1) != (mb & ~1) and (ma >> 1) and (mb >> 1): return ma, mb
    for restart in range(5):
        if time.time() - t0 > budget_s: break
        ac = []
        for _ in range(120):
            g0 = rpair(n)
            a = eval_aff(ones, xs, g0[0]) & eval_aff(ones, xs, g0[1])
            if a and a != ones: ac.append((sc(xs + [a]), a, g0))
        ac.sort(key=lambda x: -x[0])
        abc = []
        for _, a, g0 in ac[:8]:
            xsa = xs + [a]
            for _ in range(90):
                g1 = rpair(n + 1)
                p1 = eval_aff(ones, xsa, g1[0]) & eval_aff(ones, xsa, g1[1])
                b = a ^ p1
                if b and b != ones and b != a:
                    abc.append((sc(xs + [b]) * 2 + sc(xs + [a, b]), a, b, g0, g1))
        abc.sort(key=lambda x: -x[0])
        for _, a, b, g0, g1 in abc[:12]:
            if time.time() - t0 > budget_s: break
            xsb = xs + [b]
            base = {}
            def ins_b(w):
                while w:
                    p = w.bit_length() - 1
                    if p not in base: base[p] = w; return
                    w ^= base[p]
            ins_b(ones)
            for w in xsb: ins_b(w)
            for i in range(len(xsb)):
                for j in range(i + 1, len(xsb)): ins_b(xsb[i] & xsb[j])
            base_z = yt
            for p in sorted(base.keys(), reverse=True):
                if (base_z >> p) & 1: base_z ^= base[p]
            for _ in range(1500):
                g2 = rpair(n + 1)
                ap = a ^ (eval_aff(ones, xsb, g2[0]) & eval_aff(ones, xsb, g2[1]))
                ex = {}
                for col in [ap] + [ap & w for w in xsb]:
                    w = col
                    while w:
                        p = w.bit_length() - 1
                        if p in base: w ^= base[p]
                        elif p in ex: w ^= ex[p]
                        else: ex[p] = w; break
                z = base_z
                while z:
                    p = z.bit_length() - 1
                    if p in base: z ^= base[p]
                    elif p in ex: z ^= ex[p]
                    else: break
                if z == 0:
                    rk, bsol, dd, pairs = quad_solve_min_rank(ones, xsb + [ap], yt, 10)
                    cost = 3.5 + rk
                    if best is None or cost < best[0]:
                        best = (cost, "S1", rk, [g0, g1, g2], bsol, dd, pairs)
                        print(f"  [{name}] HIT S1 rk={rk} => {cost:.1f} T ({time.time()-t0:.2f}s)", flush=True)
                        if rk <= want_rk: return best
    return best

spec_data = json.loads((OUT / "spec_and_stump.json").read_text())
specs = spec_data["specs"]
for t, want_rk in ((14, 1), (13, 2)):
    n = reduced.SPEC[t][1]
    pts_t = np.array(sorted(cares[t]), dtype=np.int64)
    y_t = tts[t][pts_t]
    best = search_s1_fast(f"SPEC[{t}]", pts_t, y_t, n, want_rk=want_rk, budget_s=18.0, seed=500 + t)
    if best:
        cost, mode, rk, gates, bsol, dd, pairs = best
        const, lin, prods = factor_quadratic(bsol, dd, pairs)
        old = specs.get(f"SPEC_{t}")
        if old is None or cost < old["cost"]:
            specs[f"SPEC_{t}"] = dict(cost=cost, mode=mode, rk=rk, n=n, gates=gates, const=const, lin=lin, prods=prods)

out_all = dict(stratA=stratA, stratC=stratC, specs=specs)
(OUT / "synth_w21_and_specs.json").write_text(json.dumps(out_all, indent=2) + "\n")
print("\nDONE! Specs:", {k: (v["cost"], v["mode"]) for k, v in specs.items()}, flush=True)
