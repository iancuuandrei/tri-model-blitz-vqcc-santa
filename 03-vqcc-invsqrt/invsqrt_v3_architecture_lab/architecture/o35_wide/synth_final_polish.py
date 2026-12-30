#!/usr/bin/env python3
"""15-second final polish search:
1. SPEC[15] (54 true cares) -> target 4.5 T (S1 rk=1 or S0 rk=1) -> saves -2.00 T!
2. SPEC[14] (54 true cares) -> target <=5.5 T -> saves -1.00 to -3.00 T!
3. POST_Q2_STUMP_29 (3.5 T vs 4.0 T Rank-3) -> saves -0.50 T!
4. Print exact per-row T-costs in DIV1 and DIV2 of build_wide35!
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
sys.path.insert(0, str(OUT.parent / "neon58_main" / "exp"))
sys.path.insert(0, str(OUT.parent / "o35_end"))

import core, reduced, exception as E, folded, idle, scale
from rare import cols
from find_w21_circuit import bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic
from synth_classifiers_v2 import eval_mask, pack as pack_u8, solve_with_null

t0 = time.time()

# ==================== 1. SPEC[15] -> 4.5 T & SPEC[14] -> <=5.5 T ====================
print("=== 1. Pushing SPEC[15] to 4.5 T and SPEC[14] to <=5.5 T ===", flush=True)
base_db = np.load(C58 / "base.npy", mmap_mode="r")
tts = {}
for t in (15, 14):
    g = reduced.SPEC[t]; n = g[1]
    ct = core.Tape(15); ct.free = [10, 11, 12]
    reduced.rotate(ct, list(range(n)), n, g)
    st = core.K.Sim(1 << n, 15); st.set_word(range(n), np.arange(1 << n, dtype=np.int64)); st.run(ct.ops)
    tts[t] = st.q[n].astype(np.int64)

cares = {15: set(), 14: set()}
for lo in range(0, len(base_db), 600000):
    sl = slice(lo, min(lo + 600000, len(base_db)))
    d0 = base_db[sl]
    q0 = d0["q"].astype(np.int64); v0 = q0 - 128; d_0 = 2 * q0 + 1
    u0 = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
    rem0 = (1 << 27) + u0 - 3 * d_0 * (1 << 17)
    for t in (16, 15, 14):
        s_t = (rem0 >= 0).astype(np.int64)
        if t in cares:
            n = reduced.SPEC[t][1]
            r22 = (rem0 >> 22) & 1
            cares[t].update(np.unique((v0 >> (8 - n)) | (r22 << (n - 1))).tolist())
        rem0 = rem0 - (2 * s_t - 1) * (d_0 << t)

from synth_opt_round2 import synth_s01_strong
s15 = synth_s01_strong("SPEC[15]", np.array(sorted(cares[15]), dtype=np.int64),
                       tts[15][sorted(cares[15])], 6, want_cost=4.5, budget_s=9.0, seed=1515)
s14 = synth_s01_strong("SPEC[14]", np.array(sorted(cares[14]), dtype=np.int64),
                       tts[14][sorted(cares[14])], 6, want_cost=5.0, budget_s=6.0, seed=1414)

# ==================== 2. 3.5-T POST_Q2_STUMP_29 on saved M=125 Q1_29 ====================
print("\n=== 2. Fast ISD + 2-opt search for 3.5-T POST_Q2_STUMP_29 on M=125 ===", flush=True)
u29 = json.loads((OUT / "unscale_29.json").read_text())
Q1_m = tuple(u29["rank3_29"]["Q1"])
x255 = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
u255 = 2 * P + folded.correction()[(P >> 7) + 2048]
y255, r255 = idle.adjusted(q_in, u255, k_route)
v255 = q_in - 128
post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(c, dtype=np.uint8) for c in post29])
yk8 = (k_orig >= 8).astype(np.uint8)
q1v = eval_mask(X, Q1_m[0]) ^ (eval_mask(X, Q1_m[1]) & eval_mask(X, Q1_m[2]))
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

rng = random.Random(202699)
ts = time.time()
low_e = []
seen_e = set()
# Fast 1-bit + 2-bit local search from 1200 random starts (~3s!)
for _ in range(1200):
    if time.time() - ts > 5.0: break
    lm = rng.getrandbits(30); err = evM(lm) ^ tgt_M; ec = err.bit_count()
    while True:
        bj = -1; bw = ec
        for j in range(30):
            nw = (err ^ cols_M[j]).bit_count()
            if nw < bw: bw = nw; bj = j
        if bj < 0: break
        lm ^= (1 << bj); err ^= cols_M[bj]; ec = bw
    if ec <= 33:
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
        seen_e.add(err); low_e.append((ec, lm, err))
low_e.sort()
print(f"  Found {len(low_e)} distinct L0_b with |E|<=29 on M={M} (min={low_e[0][0] if low_e else 99}) in {time.time()-ts:.2f}s", flush=True)
stump_sol = None
for ec, m0, e0 in low_e[:15]:
    vs = ns_rows(e0)
    combos = []
    for cm in range(1, min(32, 1 << len(vs))):
        v = 0
        for bi, bv in enumerate(vs):
            if (cm >> bi) & 1: v ^= bv
        if v <= 1: continue
        w2c = v ^ 1; w2v = evM(w2c)
        combos.append((w2v.bit_count(), w2c, w2v))
    combos.sort()
    for cnt, w2c, w2v in combos[:3]:
        if cnt > 71: continue
        print(f"    Trying |E|={ec}, |w2=1|={cnt}...", flush=True)
        scols = [c & w2v for c in cols_M]; es = e0 & w2v
        base_piv = {}
        for j, w in enumerate(scols):
            m = 1 << j
            while w:
                p = w.bit_length() - 1
                if p not in base_piv: base_piv[p] = (w, m); break
                a, b = base_piv[p]; w ^= a; m ^= b
        for tr in range(5000):
            la_m = rng.getrandbits(30)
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
                l0m = sol & ((1 << 30) - 1); lbm = (sol >> 30) & ((1 << 30) - 1)
                a0, a1, a2 = w2c >> 1, la_m >> 1, lbm >> 1
                if a0 and a1 and a2 and (a0^a1) and (a0^a2) and (a1^a2) and (a0^a1^a2):
                    q2v = eval_mask(X, m0) ^ (eval_mask(X, w2c) & (eval_mask(X, l0m) ^ (eval_mask(X, la_m) & eval_mask(X, lbm))))
                    assert np.array_equal(q1v & q2v, yk8)
                    stump_sol = dict(Q1=list(Q1_m), M=M, E=ec, w1=cnt, stump=[m0, w2c, l0m, la_m, lbm])
                    print(f"    *** JACKPOT!! 3.5-T POST_Q2_STUMP_29 FOUND! |E|={ec}, |w2=1|={cnt}, tr={tr+1} ***", flush=True)
                    break
        if stump_sol: break
    if stump_sol: break

# Update json files if improved!
r2 = json.loads((OUT / "opt_round2.json").read_text())
if s15 and (r2["specs"].get("SPEC_15") is None or s15["cost"] < r2["specs"]["SPEC_15"]["cost"]):
    r2["specs"]["SPEC_15"] = s15
if s14 and s14["cost"] < 6.0:
    r2["specs"]["SPEC_14"] = s14
(OUT / "opt_round2.json").write_text(json.dumps(r2, indent=2) + "\n")
if stump_sol:
    u29["stump_29"] = stump_sol
    (OUT / "unscale_29.json").write_text(json.dumps(u29, indent=2) + "\n")
print(f"\nDone in {time.time()-t0:.2f}s! s15={None if not s15 else s15['cost']}, s14={None if not s14 else s14['cost']}, stump29={stump_sol is not None}", flush=True)
