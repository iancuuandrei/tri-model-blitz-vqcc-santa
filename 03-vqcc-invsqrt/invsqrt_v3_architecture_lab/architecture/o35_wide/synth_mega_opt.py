#!/usr/bin/env python3
"""15-second mega-optimizer probe for our top 4 T-count levers:
1. w21 (= q17) via UNMASKED Q00 (7.0 T) + v5&B (3.5 T) + v6&A (3.5 T) + (v6&v5)&C (2.5-4.5 T) => 16.5-18.5 T!
2. END/restore reordering: check q18 WITHOUT q17, and q17 FROM (q21..q18, q16, w19..w21) [also without w21!].
3. SPEC[15] exact 64/64 (or true reachable cares) 2-clean-wire S1 (4.5 T vs 6.0 T -> -3.0 T in BM_HEAD!).
4. Check w23_no17 with S1 shear (6.5 T vs 14.0 T -> -7.5 T in END/digits!).
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, time, random, json
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(OUT.parent / "neon58_main" / "exp"))

import core, formulae, reduced, exception as E, folded, idle
from find_w21_circuit import (
    bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic,
    search_func, eval_poly_from_best, get_w21_data
)

t0 = time.time()

# =====================================================================
# 1. w21 (= q17) via UNMASKED Q00 (7.0 T) + v5&B + v6&A + (v6&v5)&C!
# =====================================================================
print("=== 1. w21 (= q17) via UNMASKED Q00 = (~v4)&O000 ^ v4&O001 (7.0 T!) ===", flush=True)
pts, y = get_w21_data()

def eval_o000(z):
    x0=(z>>0)&1; x1=(z>>1)&1; x2=(z>>2)&1; x3=(z>>3)&1; x4=(z>>7)&1
    h = x2 & x3
    return x0 ^ x1 ^ x4 ^ h ^ ((h ^ x0) & (h ^ x4))

def eval_o001(z):
    x0=(z>>0)&1; x1=(z>>1)&1; x2=(z>>2)&1; x3=(z>>3)&1; x4=(z>>7)&1
    h = (x0 ^ x1) & (x0 ^ x3)
    return x0 ^ x2 ^ x4 ^ h ^ ((h ^ x4 ^ x3 ^ x1 ^ x0) & (x4 ^ x2))

def eval_q00_ext(z):
    v4 = (z >> 4) & 1
    return ((1 ^ v4) & eval_o000(z)) ^ (v4 & eval_o001(z))

def sub_q(b6, b5):
    m = (((pts >> 6) & 1) == b6) & (((pts >> 5) & 1) == b5)
    p6 = (pts[m] & 31) | (((pts[m] >> 7) & 1) << 5)
    return m, p6, y[m]

m00, p00, y00 = sub_q(0, 0)
m01, p01, y01 = sub_q(0, 1)
m10, p10, y10 = sub_q(1, 0)
m11, p11, y11 = sub_q(1, 1)
q00_ext = eval_q00_ext(pts)
assert np.array_equal(q00_ext[m00], y00)

def search_d01_fast(name, pts_sub, y_sub, n_var, trials=6000, seed=1):
    ones, xs, yt = bitvecs(pts_sub, y_sub, n_var)
    r0 = quad_solve_min_rank(ones, xs, yt, 6)
    if r0 is not None:
        rk, bs, dd, pp = r0
        c0, lin, prods = factor_quadratic(bs, dd, pp)
        print(f"  [{name}] d=0 rk={rk}!!", flush=True)
        return dict(d=0, rk=rk, gates=[], const=c0, lin=lin, prods=prods, n=n_var, r_tuple=(rk, 0, rk, [], bs, dd, pp))
    rr = random.Random(seed)
    best = None
    for _ in range(trials):
        ma = rr.randrange(2, 1 << (n_var + 1)); mb = rr.randrange(2, 1 << (n_var + 1))
        if (ma & ~1) == (mb & ~1) or not (ma >> 1) or not (mb >> 1): continue
        h = eval_aff(ones, xs, ma) & eval_aff(ones, xs, mb)
        if not h or h == ones: continue
        r1 = quad_solve_min_rank(ones, xs + [h], yt, 4)
        if r1 is not None:
            rk, bs, dd, pp = r1
            if best is None or rk < best["rk"]:
                c0, lin, prods = factor_quadratic(bs, dd, pp)
                best = dict(d=1, rk=rk, gates=[[ma, mb]], const=c0, lin=lin, prods=prods, n=n_var,
                            r_tuple=(1 + rk, 1, rk, [(ma, mb)], bs, dd, pp))
                if rk == 1: break
    print(f"  [{name}] best: {None if best is None else (best['d'], best['rk'])}", flush=True)
    return best

def eval_sol(sol, pts6):
    # Evaluate sol on 6-bit points pts6
    ones_e = (1 << len(pts6)) - 1
    n = sol["n"]
    xs_e = [sum((((int(p) >> j) & 1) << i) for i, p in enumerate(pts6)) for j in range(n)]
    for ma, mb in sol["gates"]:
        xs_e.append(eval_aff(ones_e, xs_e, ma) & eval_aff(ones_e, xs_e, mb))
    val = ones_e if sol["const"] else 0
    for j in range(len(xs_e)):
        if (sol["lin"] >> j) & 1: val ^= xs_e[j]
    for ma, mb in sol["prods"]:
        val ^= eval_aff(ones_e, xs_e, ma) & eval_aff(ones_e, xs_e, mb)
    return np.array([(val >> i) & 1 for i in range(len(pts6))], dtype=np.int64)

# Try B = Q01 ^ Q00_ext (49 cares) and A = Q10 ^ Q00_ext (44 cares), then C = Q11 ^ Q00_ext ^ B ^ A (41 cares)!
solB = search_d01_fast("B=Q01^Q00_ext(49)", p01, y01 ^ q00_ext[m01], 6, 8000, 11)
solA = search_d01_fast("A=Q10^Q00_ext(44)", p10, y10 ^ q00_ext[m10], 6, 8000, 22)
solC = None
if solB and solA:
    B_11 = eval_sol(solB, p11)
    A_11 = eval_sol(solA, p11)
    solC = search_d01_fast("C=Q11^Q00^A^B(41)", p11, y11 ^ q00_ext[m11] ^ B_11 ^ A_11, 6, 8000, 33)

# Also try direct B' = Q01 ^ Q00_ext, A' = Q11 ^ Q00_ext ^ B' (masked by v6!), C' = Q10 ^ Q00_ext ^ A' (masked by v6&~v5!)
# AND also check if Q01^Q00_ext vs Q10^Q00_ext vs Q11^Q00_ext have d=1, rk=1!
sol11 = search_d01_fast("D11=Q11^Q00_ext(41)", p11, y11 ^ q00_ext[m11], 6, 8000, 44)

def strip_rt(d):
    if d is None: return None
    return {k: v for k, v in d.items() if k != "r_tuple"}

w21_mega = dict(B=strip_rt(solB), A=strip_rt(solA), C=strip_rt(solC), D11=strip_rt(sol11))
if solB and solA and solC:
    def leaf_cost(s, n_sel):
        # 1-bit selector: d=0,rk=1 -> 2.0; d=1,rk=1 -> 3.5; d=1,rk=2 -> 4.5
        # 2-bit selector: d=0,rk=1 -> 3.0; d=1,rk=1 -> 4.5; d=1,rk=2 -> 5.5
        base = (1.0 if s["d"] == 0 else 1.5) + s["rk"]
        return base + (1.0 if n_sel == 1 else 2.0)
    tot_w21 = 7.0 + leaf_cost(solB, 1) + leaf_cost(solA, 1) + leaf_cost(solC, 2)
    print(f"  >>> NEW 2-CLEAN-WIRE w21 (= q17) TOTAL COST = {tot_w21:.2f} T (vs 24.00 T => saves {2*(24.0-tot_w21):.2f} T TOTAL!!) <<<", flush=True)

# =====================================================================
# 2. END/restore reordering: q18 WITHOUT q17, and q17 FROM (q21..q18, q16, w19..w21)!
# =====================================================================
print("\n=== 2. END/restore reordering checks (q18 without q17, q17 at end!) ===", flush=True)
h_cor = folded.correction()
xs_s = np.r_[np.arange(1, 20000, dtype=np.int64),
             np.linspace(20000, 3133452, 60000, dtype=np.int64),
             np.random.default_rng(7).integers(1, 3133453, 60000, dtype=np.int64)]
k_r, q_in, P, _, _ = E.adjust_pre_div2(xs_s)
u = 2 * P + h_cor[(P >> 7) + 2048]
y_r, _ = idle.adjusted(q_in, u, k_r)
v_r = q_in - 128
# Pack q15..q21 (7 bits) + w18..w25 (8 bits = y_r[17..24])
code_r = v_r | (((y_r >> 17) & 255) << 7)
arr_r = np.unique(code_r)
TR = {f"q{15+j}": (arr_r >> j) & 1 for j in range(7)}
for j in range(8): TR[f"w{18+j}"] = (arr_r >> (7 + j)) & 1

def check_det(in_names, out_name):
    mp = {}; conf = 0
    for i in range(len(arr_r)):
        k = tuple(int(TR[nm][i]) for nm in in_names)
        val = int(TR[out_name][i])
        if k in mp and mp[k] != val: conf += 1
        mp[k] = val
    print(f"  {out_name} from {in_names}: unique={len(mp)}, conflicts={conf}", flush=True)
    return mp, conf

mp_q18, c_q18 = check_det(["w19","w20","w21","w22","w23","w24","w25","q16"], "q18")
check_det(["w20","w21","w22","w23","w24","w25","q16"], "q18")
mp_q17_end, c_q17_end = check_det(["q21","q20","q19","q18","q16","w21","w20"], "q17")
check_det(["q21","q20","q19","q18","q16","w20","w19"], "q17")
check_det(["q21","q20","q19","q18","q16","w21","w20","w19"], "q17")
check_det(["q21","q20","q19","q18","q16","w20","w19","w18"], "q17")

# =====================================================================
# 3. Exact SPEC[15] 2-clean-wire S1 on TRUE reachable cares (verified on full 2^6!)
# =====================================================================
print("\n=== 3. Synthesize exact 4.5-T SPEC[15] (64/64 exact OR true reachable cares!) ===", flush=True)
g15 = reduced.SPEC[15]; n15 = g15[1]
c_r15 = core.Tape(15); c_r15.free = [10, 11, 12]
reduced.rotate(c_r15, list(range(n15)), n15, g15)
sr15 = core.K.Sim(64, 15); sr15.set_word(range(n15), np.arange(64, dtype=np.int64)); sr15.run(c_r15.ops)
ref15 = sr15.q[n15].astype(np.int64)

# Extract exact reachable cares of SPEC[15] directly from real BM_HEAD state (using Q36 skip!)
# Wait: easier! Just synthesize SPEC[15] on ALL 64/64 inputs (guaranteed 0 mismatches on EVERY input in the universe!)
ones15, xs15, yt15 = bitvecs(np.arange(64, dtype=np.int64), ref15, 6)
# Fast S1 search on 64/64!
def synth_s1_exact(name, ones, xs, yt, n, budget_s=6.0, seed=1):
    ts = time.time(); rr = random.Random(seed)
    pts_all = np.arange(1 << n, dtype=np.int64)
    slices = []
    for i in range(n):
        for bit in (0, 1):
            slices.append(sum((1 << r) for r in range(1 << n) if ((r >> i) & 1) == bit))
    for i in range(n):
        for j in range(i + 1, n):
            for bi in (0, 1):
                for bj in (0, 1):
                    slices.append(sum((1 << r) for r in range(1 << n) if (((r>>i)&1)==bi) and (((r>>j)&1)==bj)))
    def in_q(ws, mask):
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
    def sc(ws): return sum(sm.bit_count() for sm in slices if in_q(ws, sm))
    def rpair(d):
        while True:
            ma = rr.randrange(2, 1 << (d + 1)); mb = rr.randrange(2, 1 << (d + 1))
            if (ma & ~1) != (mb & ~1) and (ma >> 1) and (mb >> 1): return ma, mb
    a_c = []
    for _ in range(120):
        g0 = rpair(n); a = eval_aff(ones, xs, g0[0]) & eval_aff(ones, xs, g0[1])
        if a and a != ones: a_c.append((sc(xs + [a]), a, g0))
    a_c.sort(key=lambda z: -z[0])
    ab_c = []
    for _, a, g0 in a_c[:12]:
        xsa = xs + [a]
        for _ in range(80):
            g1 = rpair(n + 1); b = a ^ (eval_aff(ones, xsa, g1[0]) & eval_aff(ones, xsa, g1[1]))
            if b and b != ones and b != a:
                ab_c.append((sc(xs + [b])*2 + sc(xs + [a, b]), a, b, g0, g1))
    ab_c.sort(key=lambda z: -z[0])
    best = None
    for _, a, b, g0, g1 in ab_c[:16]:
        if time.time() - ts > budget_s: break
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
        for _ in range(1200):
            g2 = rpair(n + 1); ap = a ^ (eval_aff(ones, xsb, g2[0]) & eval_aff(ones, xsb, g2[1]))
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
                res = quad_solve_min_rank(ones, xsb + [ap], yt, 8)
                if res is not None:
                    rk, bs, dd, pp = res
                    cost = 3.5 + rk
                    if best is None or cost < best["cost"]:
                        c0, lin, prods = factor_quadratic(bs, dd, pp)
                        best = dict(cost=cost, mode="S1", rk=rk, n=n, gates=[list(g0), list(g1), list(g2)], const=c0, lin=lin, prods=prods)
                        print(f"  [{name}] EXACT 64/64 S1 HIT rk={rk} => {cost:.1f} T ({time.time()-ts:.2f}s)!", flush=True)
                        if rk == 1: return best
    return best

spec15_64 = synth_s1_exact("SPEC[15]_64", ones15, xs15, yt15, 6, budget_s=5.0, seed=15)
# Also check SPEC[14] exact 64/64 S1 (4.5 or 5.5 T vs 6.0 T dirty!)
g14 = reduced.SPEC[14]
c_r14 = core.Tape(15); c_r14.free = [10, 11, 12]
reduced.rotate(c_r14, list(range(6)), 6, g14)
sr14 = core.K.Sim(64, 15); sr14.set_word(range(6), np.arange(64, dtype=np.int64)); sr14.run(c_r14.ops)
ones14, xs14, yt14 = bitvecs(np.arange(64, dtype=np.int64), sr14.q[6].astype(np.int64), 6)
spec14_64 = synth_s1_exact("SPEC[14]_64", ones14, xs14, yt14, 6, budget_s=5.0, seed=14)

out = dict(w21_mega=w21_mega, spec15_64=spec15_64, spec14_64=spec14_64)
(OUT / "mega_opt.json").write_text(json.dumps(out, indent=2) + "\n")
print(f"\nDone in {time.time()-t0:.2f}s! Saved mega_opt.json!", flush=True)
