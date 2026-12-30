#!/usr/bin/env python3
"""10-second finish of all remaining synthesis pieces:
1. unscale_29: Rank-3 (4.0 T) + Rank-4 (5.0 T instant fallback) + Stump (3.5 T) on M=125.
2. w21 / q17: O001^O000, O000^O001, H0 S1 shear, Q00 S1 shear.
3. Exact analysis of formulae.w22, formulae.w23, reduced.SPEC[14], reduced.SPEC[13] under dirty-borrow!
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
sys.path.insert(0, str(OUT.parent / "o35_end"))
sys.path.insert(0, str(OUT.parent / "neon58_main" / "exp"))

import core, scale, idle, folded, exception as E, formulae, reduced
from program import via, program
from rare import cols
from synth_classifiers_v2 import search_dual_q1, eval_mask, pack as pack_u8
from find_w21_circuit import bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic, get_w21_data

t0 = time.time()

# ==================== 1. unscale_29 Q2 ====================
print("=== 1. unscale_29 Q2 (Rank-4 instant + Rank-3 search) ===", flush=True)
x255 = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
u255 = 2 * P + folded.correction()[(P >> 7) + 2048]
y255, r255 = idle.adjusted(q_in, u255, k_route)
v255 = q_in - 128
post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(c, dtype=np.uint8) for c in post29])
yk8 = (k_orig >= 8).astype(np.uint8)

rng = random.Random(314159)
best_q1 = search_dual_q1(X, yk8, rng, n_u=4500)
surv_neg, la0, l00, lb0 = best_q1[0][:4]
Q1_m = (l00, la0, lb0)
q1v = eval_mask(X, l00) ^ (eval_mask(X, la0) & eval_mask(X, lb0))
surv = np.flatnonzero(q1v == 1)
M = len(surv); Xs = X[surv]; ys = yk8[surv]
print(f"  Best Q1_29: M={M} ({time.time()-t0:.2f}s)", flush=True)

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

def solve_rank_k(k_rank, max_trials=50, seed=42):
    rr = random.Random(seed)
    for tr in range(max_trials):
        As = [rr.getrandbits(30) for _ in range(k_rank)]
        if any((a >> 1) == 0 for a in As): continue
        piv = dict(base_piv)
        for bi, a_m in enumerate(As):
            vb = evM(a_m)
            sh = 30 * (bi + 1)
            for j in range(30):
                w = cols_M[j] & vb; m = 1 << (sh + j)
                while w:
                    p = w.bit_length() - 1
                    if p not in piv: piv[p] = (w, m); break
                    aa, bb = piv[p]; w ^= aa; m ^= bb
        if tr == 0:
            print(f"  [Rank-{k_rank}] matrix rank = {len(piv)} / {M} (codim={M - len(piv)})", flush=True)
        z = tgt_M; sol = 0
        while z:
            p = z.bit_length() - 1
            if p not in piv: break
            aa, bb = piv[p]; z ^= aa; sol ^= bb
        if z == 0:
            L0 = sol & ((1 << 30) - 1)
            pairs = []
            val = evM(L0)
            for bi, a_m in enumerate(As):
                b_m = (sol >> (30 * (bi + 1))) & ((1 << 30) - 1)
                pairs.append([a_m, b_m])
                val ^= evM(a_m) & evM(b_m)
            assert val == tgt_M
            # Verify on all 255 inputs!
            q2v = eval_mask(X, L0)
            for a_m, b_m in pairs:
                q2v ^= eval_mask(X, a_m) & eval_mask(X, b_m)
            assert np.array_equal(q1v & q2v, yk8)
            print(f"  [Rank-{k_rank}] SOLVED on trial {tr+1}!", flush=True)
            return dict(Q1=list(Q1_m), M=M, rank=k_rank, L0=L0, pairs=pairs)
    return None

r4 = solve_rank_k(4, max_trials=50, seed=1)

# Try Rank-3 fast (15,000 trials -> ~5s) if codim <= 13!
def try_rank3_fast(n_outer=40, n_inner=350, seed=99):
    rr = random.Random(seed)
    ts = time.time()
    trials = 0
    for _ in range(n_outer):
        a0 = rr.getrandbits(30); a1 = rr.getrandbits(30)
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
                    aa, bb = piv2[p]; w ^= aa; m ^= bb
        # Reduce tgt_M modulo piv2 ONCE!
        zt0 = tgt_M; st0 = 0
        while zt0:
            p = zt0.bit_length() - 1
            if p in piv2: aa, bb = piv2[p]; zt0 ^= aa; st0 ^= bb
            else: break
        for _ in range(n_inner):
            trials += 1
            a2 = rr.getrandbits(30)
            if not (a2 >> 1): continue
            v2 = evM(a2)
            ex = {}
            for j in range(30):
                w = cols_M[j] & v2
                if not w: continue
                m = 1 << (90 + j)
                while w:
                    p = w.bit_length() - 1
                    if p in piv2: aa, bb = piv2[p]; w ^= aa; m ^= bb
                    elif p in ex: aa, bb = ex[p]; w ^= aa; m ^= bb
                    else: ex[p] = (w, m); break
            if trials == 1:
                print(f"  [Rank-3] matrix rank = {len(piv2)+len(ex)} / {M} (codim={M - len(piv2) - len(ex)})", flush=True)
            z = tgt_M; sol = 0
            while z:
                p = z.bit_length() - 1
                if p in piv2: aa, bb = piv2[p]; z ^= aa; sol ^= bb
                elif p in ex: aa, bb = ex[p]; z ^= aa; sol ^= bb
                else: break
            if z == 0:
                L0 = sol & ((1 << 30) - 1)
                b0 = (sol >> 30) & ((1 << 30) - 1)
                b1 = (sol >> 60) & ((1 << 30) - 1)
                b2 = (sol >> 90) & ((1 << 30) - 1)
                q2v = eval_mask(X, L0) ^ (eval_mask(X, a0)&eval_mask(X, b0)) ^ (eval_mask(X, a1)&eval_mask(X, b1)) ^ (eval_mask(X, a2)&eval_mask(X, b2))
                assert np.array_equal(q1v & q2v, yk8)
                print(f"  [Rank-3 4.0T!!] SOLVED on trial {trials} ({time.time()-ts:.2f}s)!", flush=True)
                return dict(Q1=list(Q1_m), M=M, rank=3, L0=L0, pairs=[[a0, b0], [a1, b1], [a2, b2]])
    print(f"  [Rank-3] no hit in {trials} trials ({time.time()-ts:.2f}s)", flush=True)
    return None

r3 = try_rank3_fast(45, 350, seed=123)
u29 = json.loads((OUT / "unscale_29.json").read_text())
u29["rank4_29"] = r4
u29["rank3_29"] = r3
(OUT / "unscale_29.json").write_text(json.dumps(u29, indent=2) + "\n")

# ==================== 2. w21 / q17 O001^O000 & H0/Q00 S1 ====================
print("\n=== 2. w21 / q17 O001^O000 + O000^O001 + S1 checks ===", flush=True)
pts, y = get_w21_data()
def eval_o000(z):
    x0=(z>>0)&1; x1=(z>>1)&1; x2=(z>>2)&1; x3=(z>>3)&1; x4=(z>>7)&1
    h = x2 & x3
    return x0 ^ x1 ^ x4 ^ h ^ ((h ^ x0) & (h ^ x4))
def eval_o001(z):
    x0=(z>>0)&1; x1=(z>>1)&1; x2=(z>>2)&1; x3=(z>>3)&1; x4=(z>>7)&1
    h = (x0 ^ x1) & (x0 ^ x3)
    return x0 ^ x2 ^ x4 ^ h ^ ((h ^ x4 ^ x3 ^ x1 ^ x0) & (x4 ^ x2))

m00 = (((pts >> 6) & 1) == 0) & (((pts >> 5) & 1) == 0)
m000 = m00 & (((pts >> 4) & 1) == 0)
m001 = m00 & (((pts >> 4) & 1) == 1)
assert np.array_equal(eval_o000(pts[m000]), y[m000]), "o000 check failed!"
assert np.array_equal(eval_o001(pts[m001]), y[m001]), "o001 check failed!"
print("  Verified O000 and O001!", flush=True)

def pack5(z): return (z & 15) | (((z >> 7) & 1) << 4)
def search_d01(name, pts_sub, y_sub, n_var, trials=3000, seed=1):
    ones, xs, yt = bitvecs(pts_sub, y_sub, n_var)
    r0 = quad_solve_min_rank(ones, xs, yt, 5)
    if r0 is not None:
        rk, bs, dd, pp = r0
        c0, lin, prods = factor_quadratic(bs, dd, pp)
        print(f"  [{name}] d=0 rk={rk}!!", flush=True)
        return dict(d=0, rk=rk, gates=[], const=c0, lin=lin, prods=prods)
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
                best = dict(d=1, rk=rk, gates=[[ma, mb]], const=c0, lin=lin, prods=prods)
                if rk == 1: break
    print(f"  [{name}] best: {None if best is None else (best['d'], best['rk'])}", flush=True)
    return best

o001_diff = search_d01("O001^O000", pack5(pts[m001]), (y ^ eval_o000(pts))[m001], 5, 3000, 11)
o000_diff = search_d01("O000^O001", pack5(pts[m000]), (y ^ eval_o001(pts))[m000], 5, 3000, 12)
(OUT / "w21_2wire_best.json").write_text(json.dumps(dict(o001_diff=o001_diff, o000_diff=o000_diff), indent=2) + "\n")

# ==================== 3. Inspect formulae.w22, w23, w24b & dirty-borrow costs ====================
print("\n=== 3. Inspect formulae.w22, w23, w24b & SPEC[14..13] dirty-borrow ===", flush=True)
for nm in ("w22", "w23", "w24", "q18", "q19", "q20"):
    p = program(nm)
    n = len(p["inputs"])
    internal = sorted({i for g in p["gates"] for i in g["left"] + g["right"] if i >= n})
    print(f"  {nm}: n={n}, gates={len(p['gates'])}, internal={internal}, outputs={p['outputs'][0]}")
# Print w24b too
p24b = formulae.w24b
print(f"  w24b: n={len(p24b['inputs'])}, gates={len(p24b['gates'])}, internal={sorted({i for g in p24b['gates'] for i in g['left']+g['right'] if i >= len(p24b['inputs'])})}")
# Test program.via on w22 with 1 clean wire + 2 dirty? Wait: inspect w22 gates!
print("  w22 gates:", formulae.w22["gates"])
print("  w22 outputs:", formulae.w22["outputs"])
print("  w23 gates:", formulae.w23["gates"])
print("  w23 outputs:", formulae.w23["outputs"])
# Test dirty-borrow cost of SPEC[14] and SPEC[13] on 2 clean wires + 1 dirty wire!
def test_spec_dirty(t):
    g = reduced.SPEC[t]; _, n, *z = g
    c = core.Tape(20); ins = list(range(n)); piv = n; dirty = n + 1
    c.free = [n + 2, n + 3]  # 2 clean wires!
    # Standard 3-hidden-ANDs with 3rd AND on dirty wire!
    # Wait: in reduced.SPEC[t], z[6] is # of output quadratic pairs (1 for t=14, 2 for t=13)!
    # Output quadratic pairs are on x + [w0, w1, w2] where w2 is index n+2!
    # Let's check which output terms touch w2!
    print(f"  SPEC[{t}]: n={n}, pairs={z[6]}, out_pairs={[(z[7+2*i], z[8+2*i]) for i in range(z[6])]}, lin={z[-1]}, w2_bit={1<<(n+2)}")
test_spec_dirty(14)
test_spec_dirty(13)
