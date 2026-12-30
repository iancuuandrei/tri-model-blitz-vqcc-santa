#!/usr/bin/env python3
"""1. Crack 29-bit POST_Q2_STUMP (3.5 T) AND Rank-3 Q2 (4.0 T) in <15s!
2. Crack <=14.5-18.5 T 2-clean-wire w21 (= q17):
   - Check H0 (v6=0, 95 cares) 2-wire S1 shear (6.5 T) + v6&(Q10^H0) + (v6&v5)&(Q11^H0^...)
   - Check O001 ^ O000 (d=0/d=1) for guaranteed <= 20-22 T fallback!
   - Also check H1 (v6=1, 85 cares) S1 shear and S0/S1 for Q00 (57 cares)!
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
C58 = OUT.parent / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(OUT.parent / "o35_end"))
sys.path.insert(0, str(OUT.parent / "neon58_main" / "exp"))

import core, scale, idle, folded, exception as E
from prefix import solve
from rare import cols
from synth_classifiers_v2 import search_dual_q1, eval_mask, pack as pack_u8, solve_with_null
from find_w21_circuit import bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic, get_w21_data

t_global = time.time()

# =====================================================================
# 1. CRACK 29-bit POST_Q2_STUMP (3.5 T) + Rank-3 Q2 (4.0 T)
# =====================================================================
print("=== 1. Cracking 29-bit unscale Q2 (3.5-T Stump + 4.0-T Rank-3) ===", flush=True)
x255 = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
u255 = 2 * P + folded.correction()[(P >> 7) + 2048]
y255, r255 = idle.adjusted(q_in, u255, k_route)
v255 = q_in - 128
post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(c, dtype=np.uint8) for c in post29])
yk8 = (k_orig >= 8).astype(np.uint8)

# Use seed=314159 which gave M=125 in task-143!
rng = random.Random(314159)
best_q1 = search_dual_q1(X, yk8, rng, n_u=4500)
q1_cands = []
seen_q1 = set()
for item in best_q1:
    surv_neg, la, l0, lb = item[:4]
    q1v = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
    key = pack_u8(q1v)
    if key not in seen_q1:
        seen_q1.add(key)
        q1_cands.append((int(q1v.sum()), (l0, la, lb)))
q1_cands.sort(key=lambda z: z[0])
print(f"  Top 10 Q1_29 M values: {[z[0] for z in q1_cands[:10]]} ({time.time()-t_global:.2f}s)", flush=True)

# 1A. Fast Rank-3 Q2 on M=125 (reuse A0, A1 pivots across 200 A2s -> 3x faster!)
def solve_rank3_fast(Q1_masks, n_outer=80, n_inner=250, seed=42):
    q1v = eval_mask(X, Q1_masks[0]) ^ (eval_mask(X, Q1_masks[1]) & eval_mask(X, Q1_masks[2]))
    surv = np.flatnonzero(q1v == 1)
    M = len(surv)
    Xs = X[surv]; ys = yk8[surv]
    cols_M = [sum(int(Xs[i, j]) << i for i in range(M)) for j in range(30)]
    tgt_M = sum(int(ys[i]) << i for i in range(M))
    def evM(m):
        r = 0
        while m:
            lsb = m & -m; r ^= cols_M[lsb.bit_length() - 1]; m ^= lsb
        return r
    base_piv = {}
    for j, w in enumerate(cols_M):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in base_piv: base_piv[p] = (w, m); break
            a, b = base_piv[p]; w ^= a; m ^= b
    r_rng = random.Random(seed)
    t0 = time.time()
    trials = 0
    for _ in range(n_outer):
        a0 = r_rng.getrandbits(30); a1 = r_rng.getrandbits(30)
        if not (a0 >> 1) or not (a1 >> 1): continue
        v0, v1 = evM(a0), evM(a1)
        piv2 = dict(base_piv)
        for bi, vb in enumerate((v0, v1)):
            sh = 30 * (bi + 1)
            for j in range(30):
                w = cols_M[j] & vb; m = 1 << (sh + j)
                while w:
                    p = w.bit_length() - 1
                    if p not in piv2: piv2[p] = (w, m); break
                    a, b = piv2[p]; w ^= a; m ^= b
        # Pre-reduce tgt_M against piv2? No, just reduce in inner loop!
        for _ in range(n_inner):
            trials += 1
            a2 = r_rng.getrandbits(30)
            if not (a2 >> 1): continue
            v2 = evM(a2)
            # Only add cols_M[j]&v2 into a small extra dict `ex`!
            ex = {}
            for j in range(30):
                w = cols_M[j] & v2
                if not w: continue
                m = 1 << (90 + j)
                while w:
                    p = w.bit_length() - 1
                    if p in piv2: a, b = piv2[p]; w ^= a; m ^= b
                    elif p in ex: a, b = ex[p]; w ^= a; m ^= b
                    else: ex[p] = (w, m); break
            z = tgt_M; sol = 0
            while z:
                p = z.bit_length() - 1
                if p in piv2: a, b = piv2[p]; z ^= a; sol ^= b
                elif p in ex: a, b = ex[p]; z ^= a; sol ^= b
                else: break
            if z == 0:
                L0 = sol & ((1 << 30) - 1)
                b0 = (sol >> 30) & ((1 << 30) - 1)
                b1 = (sol >> 60) & ((1 << 30) - 1)
                b2 = (sol >> 90) & ((1 << 30) - 1)
                assert (evM(L0) ^ (evM(a0)&evM(b0)) ^ (evM(a1)&evM(b1)) ^ (evM(a2)&evM(b2))) == tgt_M
                print(f"  [Rank-3 4.0T] JACKPOT on M={M} in {trials} trials ({time.time()-t0:.2f}s)!", flush=True)
                return dict(Q1=list(Q1_masks), M=M, L0=L0, pairs=[[a0, b0], [a1, b1], [a2, b2]])
    print(f"  [Rank-3 4.0T] no hit in {trials} trials on M={M} ({time.time()-t0:.2f}s)", flush=True)
    return None

rank3_sol = solve_rank3_fast(q1_cands[0][1], n_outer=60, n_inner=200, seed=7)

# 1B. Search 3.5-T Stump-CCZ: collect MANY |E|<=29 via fast ISD+2opt, filter |w2==1| <= 71, solve (L0_m, Lb) linearly!
def solve_stump_smart(q1_list, budget_s=15.0, seed=99):
    t0 = time.time()
    r_rng = random.Random(seed)
    for idx_q, (M_c, q1m) in enumerate(q1_list[:10]):
        if time.time() - t0 > budget_s: break
        q1v = eval_mask(X, q1m[0]) ^ (eval_mask(X, q1m[1]) & eval_mask(X, q1m[2]))
        surv = np.flatnonzero(q1v == 1)
        M = len(surv); Xs = X[surv]; ys = yk8[surv]
        cols_M = [sum(int(Xs[i, j]) << i for i in range(M)) for j in range(30)]
        rows_M = [sum(int(Xs[i, j]) << j for j in range(30)) for i in range(M)]
        tgt_M = sum(int(ys[i]) << i for i in range(M))
        def evM(m):
            r = 0
            while m:
                lsb = m & -m; r ^= cols_M[lsb.bit_length() - 1]; m ^= lsb
            return r
        def ns_rows(mask_rows):
            basis = {}
            for i in range(M):
                if not ((mask_rows >> i) & 1): continue
                r = rows_M[i]
                while r:
                    p = r.bit_length() - 1
                    if p not in basis: basis[p] = r; break
                    r ^= basis[p]
            pivs = sorted(basis.keys())
            for p in pivs:
                for q in pivs:
                    if q > p and ((basis[q] >> p) & 1): basis[q] ^= basis[p]
            free = [j for j in range(30) if j not in basis]
            vecs = []
            for f in free:
                v = 1 << f
                for p, r in basis.items():
                    if (r >> f) & 1: v |= 1 << p
                vecs.append(v)
            return vecs
        # Fast multi-restart 1-bit + 2-bit descent from 400 random starts!
        hits = []
        seen_e = set()
        for _ in range(450):
            lm = r_rng.getrandbits(30)
            err = evM(lm) ^ tgt_M
            ec = err.bit_count()
            while True:
                bj = -1; bw = ec
                for j in range(30):
                    nw = (err ^ cols_M[j]).bit_count()
                    if nw < bw: bw = nw; bj = j
                if bj < 0: break
                lm ^= (1 << bj); err ^= cols_M[bj]; ec = bw
            # 2-bit pass if close
            if ec <= 34:
                imp = True
                while imp:
                    imp = False
                    for j1 in range(30):
                        e1 = err ^ cols_M[j1]
                        for j2 in range(j1 + 1, 30):
                            nw = (e1 ^ cols_M[j2]).bit_count()
                            if nw < ec:
                                lm ^= (1 << j1) | (1 << j2); err = e1 ^ cols_M[j2]; ec = nw; imp = True; break
                        if imp: break
            if ec <= 29 and err not in seen_e:
                seen_e.add(err)
                hits.append((ec, lm, err))
        if not hits: continue
        hits.sort()
        for ec, m0, e0 in hits:
            vs = ns_rows(e0)
            if not vs: continue
            combos = []
            for cm in range(1, min(32, 1 << len(vs))):
                v = 0
                for bi, bv in enumerate(vs):
                    if (cm >> bi) & 1: v ^= bv
                if v <= 1: continue
                w2c = v ^ 1
                w2v = evM(w2c)
                combos.append((w2v.bit_count(), w2c, w2v))
            combos.sort()
            if not combos: continue
            best_w = combos[0][0]
            print(f"  Q1 #{idx_q} (M={M}) |E|={ec} -> best |w2=1|={best_w}", flush=True)
            for cnt, w2c, w2v in combos[:3]:
                if cnt > 71: continue
                scols = [c & w2v for c in cols_M]
                es = e0 & w2v
                base_piv = {}
                for j, w in enumerate(scols):
                    m = 1 << j
                    while w:
                        p = w.bit_length() - 1
                        if p not in base_piv: base_piv[p] = (w, m); break
                        a, b = base_piv[p]; w ^= a; m ^= b
                ntrials = 6000 if cnt <= 70 else 8000
                for tr in range(ntrials):
                    la_m = r_rng.getrandbits(30)
                    if (la_m >> 1) == 0: continue
                    la_v = evM(la_m) & w2v
                    ex = {}
                    for j in range(30):
                        w = scols[j] & la_v
                        if not w: continue
                        m = 1 << (30 + j)
                        while w:
                            p = w.bit_length() - 1
                            if p in base_piv: a, b = base_piv[p]; w ^= a; m ^= b
                            elif p in ex: a, b = ex[p]; w ^= a; m ^= b
                            else: ex[p] = (w, m); break
                    z = es; sol = 0
                    while z:
                        p = z.bit_length() - 1
                        if p in base_piv: a, b = base_piv[p]; z ^= a; sol ^= b
                        elif p in ex: a, b = ex[p]; z ^= a; sol ^= b
                        else: break
                    if z == 0:
                        l0m = sol & ((1 << 30) - 1)
                        lbm = (sol >> 30) & ((1 << 30) - 1)
                        a0, a1, a2 = w2c >> 1, la_m >> 1, lbm >> 1
                        if a0 and a1 and a2 and (a0^a1) and (a0^a2) and (a1^a2) and (a0^a1^a2):
                            q2v = eval_mask(X, m0) ^ (eval_mask(X, w2c) & (eval_mask(X, l0m) ^ (eval_mask(X, la_m) & eval_mask(X, lbm))))
                            assert np.array_equal(q1v & q2v, yk8)
                            print(f"  *** [STUMP 3.5T] JACKPOT on M={M}, |E|={ec}, |w2|={cnt}, tr={tr+1} ({time.time()-t0:.2f}s) ***", flush=True)
                            return dict(Q1=list(q1m), M=M, E=ec, w1=cnt, stump=[m0, w2c, l0m, la_m, lbm])
    return None

stump_sol = solve_stump_smart(q1_cands, budget_s=14.0, seed=99)

u29 = json.loads((OUT / "unscale_29.json").read_text())
u29["rank3_29"] = rank3_sol
u29["stump_29"] = stump_sol
(OUT / "unscale_29.json").write_text(json.dumps(u29, indent=2) + "\n")
print(f"Saved unscale_29.json: rank3={rank3_sol is not None}, stump={stump_sol is not None}", flush=True)

# =====================================================================
# 2. w21 / q17 ULTRA-COMPACT 2-CLEAN-WIRE SEARCH
# =====================================================================
print("\n=== 2. w21 / q17 2-clean-wire search (O001^O000 + H0 S1 shear!) ===", flush=True)
pts, y = get_w21_data()

# First check O001 ^ O000 (using borrow_w21's exact O000!)
# O000: n=5 (v0..v3, w20), h=(8, 16) -> v2 & v3, const=0, lin=0x33, prod=(66, 96) -> (h^v0)&(h^w20)
def eval_o000(z):
    x0=(z>>0)&1; x1=(z>>1)&1; x2=(z>>2)&1; x3=(z>>3)&1; x4=(z>>7)&1
    h = x2 & x3
    return x0 ^ x1 ^ x3 ^ x4 ^ ((h ^ x0) & (h ^ x4))

m00 = (((pts >> 6) & 1) == 0) & (((pts >> 5) & 1) == 0)
m000 = m00 & (((pts >> 4) & 1) == 0)
m001 = m00 & (((pts >> 4) & 1) == 1)
assert np.array_equal(eval_o000(pts[m000]), y[m000])

def pack5(z): return (z & 15) | (((z >> 7) & 1) << 4)
def pack7(z): return (z & 63) | (((z >> 7) & 1) << 6)

def search_d01(name, pts_sub, y_sub, n_var, trials=3000, seed=1):
    ones, xs, yt = bitvecs(pts_sub, y_sub, n_var)
    r0 = quad_solve_min_rank(ones, xs, yt, 5)
    if r0 is not None:
        rk, bs, dd, pp = r0
        print(f"  [{name}] d=0 rk={rk}!!", flush=True)
        return dict(d=0, rk=rk, gates=[], quad=factor_quadratic(bs, dd, pp))
    r_rng = random.Random(seed)
    best = None
    for _ in range(trials):
        ma = r_rng.randrange(2, 1 << (n_var + 1)); mb = r_rng.randrange(2, 1 << (n_var + 1))
        if (ma & ~1) == (mb & ~1) or not (ma >> 1) or not (mb >> 1): continue
        h = eval_aff(ones, xs, ma) & eval_aff(ones, xs, mb)
        if not h or h == ones: continue
        r1 = quad_solve_min_rank(ones, xs + [h], yt, 4)
        if r1 is not None:
            rk, bs, dd, pp = r1
            if best is None or rk < best["rk"]:
                best = dict(d=1, rk=rk, gates=[(ma, mb)], quad=factor_quadratic(bs, dd, pp))
                if rk == 1: break
    print(f"  [{name}] best: {None if best is None else (best['d'], best['rk'])}", flush=True)
    return best

o001_diff = search_d01("O001^O000", pack5(pts[m001]), (y ^ eval_o000(pts))[m001], 5, 3000, 11)

# Also check O000 ^ O001 (the other order!)
def eval_o001(z):
    x0=(z>>0)&1; x1=(z>>1)&1; x2=(z>>2)&1; x3=(z>>3)&1; x4=(z>>7)&1
    # O001: h=(6,18) -> (v0^v1)&(v0^v3), const=0, lin=0x35 (x0^x2^x4^x3? 0x35=0b110101 -> bits 0,2,4,5 -> x0,x2,x4,h!), prod=(118,40)
    h = (x0 ^ x1) & (x0 ^ x3)
    # 118 = 64+32+16+4+2 -> h^x4^x3^x1^x0; 40 = 32+8 -> x4^x2
    return x0 ^ x2 ^ x4 ^ h ^ ((h ^ x4 ^ x3 ^ x1 ^ x0) & (x4 ^ x2))
assert np.array_equal(eval_o001(pts[m001]), y[m001])
o000_diff = search_d01("O000^O001", pack5(pts[m000]), (y ^ eval_o001(pts))[m000], 5, 3000, 12)

# Now check 2-wire S1 shear for H0 (v6=0, 106 cares? Wait: Q00=57 + Q01=49 = 106 cares on 7 vars!)
# AND H1 (v6=1, Q10=44 + Q11=41 = 85 cares on 7 vars!)
# AND Q00 (57 cares on 6 vars!)!
def search_s1(name, pts_sub, y_sub, n, budget_s=6.0, seed=1):
    t0 = time.time()
    r_rng = random.Random(seed)
    ones, xs, yt = bitvecs(pts_sub, y_sub, n)
    slices = []
    for i in range(n):
        for b in (0, 1):
            sm = sum((1 << r) for r, z in enumerate(pts_sub) if ((int(z) >> i) & 1) == b)
            if sm.bit_count() >= 5: slices.append(sm)
    for i in range(n):
        for j in range(i + 1, n):
            for bi in (0, 1):
                for bj in (0, 1):
                    sm = sum((1 << r) for r, z in enumerate(pts_sub) if (((int(z)>>i)&1)==bi) and (((int(z)>>j)&1)==bj))
                    if sm.bit_count() >= 5: slices.append(sm)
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
            ma = r_rng.randrange(2, 1 << (d + 1)); mb = r_rng.randrange(2, 1 << (d + 1))
            if (ma & ~1) != (mb & ~1) and (ma >> 1) and (mb >> 1): return ma, mb
    a_cands = []
    for _ in range(120):
        g0 = rpair(n); a = eval_aff(ones, xs, g0[0]) & eval_aff(ones, xs, g0[1])
        if not a or a == ones: continue
        a_cands.append((sc(xs + [a]), a, g0))
    a_cands.sort(key=lambda z: -z[0])
    ab_cands = []
    for _, a, g0 in a_cands[:10]:
        xsa = xs + [a]
        for _ in range(80):
            g1 = rpair(n + 1); b = a ^ (eval_aff(ones, xsa, g1[0]) & eval_aff(ones, xsa, g1[1]))
            if not b or b == ones or b == a: continue
            ab_cands.append((sc(xs + [b]) * 2 + sc(xs + [a, b]), a, b, g0, g1))
    ab_cands.sort(key=lambda z: -z[0])
    best = None
    for _, a, b, g0, g1 in ab_cands[:14]:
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
        for _ in range(1000):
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
                res = quad_solve_min_rank(ones, xsb + [ap], yt, 8)
                if res is not None:
                    rk, bs, dd, pp = res
                    cost = 3.5 + rk
                    if best is None or cost < best["cost"]:
                        c0, lin, prods = factor_quadratic(bs, dd, pp)
                        best = dict(cost=cost, rk=rk, n=n, gates=[g0, g1, g2], const=c0, lin=lin, prods=prods)
                        print(f"  [{name}] S1 HIT rk={rk} => {cost:.1f} T ({time.time()-t0:.2f}s)!", flush=True)
    if best is None:
        print(f"  [{name}] S1 no hit in {time.time()-t0:.2f}s", flush=True)
    return best

m_v6_0 = ((pts >> 6) & 1) == 0
m_v6_1 = ((pts >> 6) & 1) == 1
m_v5_0 = ((pts >> 5) & 1) == 0
m_v5_1 = ((pts >> 5) & 1) == 1
print(f"  Half counts: v6=0:{int(m_v6_0.sum())}, v6=1:{int(m_v6_1.sum())}, v5=0:{int(m_v5_0.sum())}, v5=1:{int(m_v5_1.sum())}", flush=True)

s1_h0 = search_s1("H0(v6=0,106)", pack7(pts[m_v6_0]), y[m_v6_0], 7, budget_s=5.0, seed=1)
s1_q00 = search_s1("Q00(57)", (pts[m00] & 31) | (((pts[m00] >> 7) & 1) << 5), y[m00], 6, budget_s=5.0, seed=2)

out_w21 = dict(o001_diff=o001_diff, o000_diff=o000_diff, s1_h0=s1_h0, s1_q00=s1_q00)
(OUT / "w21_2wire_best.json").write_text(json.dumps(out_w21, indent=2) + "\n")
print("Done! Saved w21_2wire_best.json!", flush=True)
