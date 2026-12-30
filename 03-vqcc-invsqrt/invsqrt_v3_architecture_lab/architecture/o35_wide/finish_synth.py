#!/usr/bin/env python3
"""1. Find verified 29-bit (Q1_29, POST_Q2_STUMP_29) without q17 (fixing the c0<=32 split bug!).
2. Also check 29-bit direct rank-3/stump on Q1_29_orig (using SA/tabu on M=110..120 fresh Q1_29!).
3. Synthesize 2-clean-wire Q00 (57 cares, raw) and SPEC[14]/SPEC[13] (also verify dirty-borrow 6.0T/7.0T).
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, time, random, json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "src"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neon58_main" / "exp"))

import core, scale, idle, folded, exception as E
from prefix import solve
from rare import cols
from class_opt import one_product

# ==================== PART 1: Find 29-bit (Q1_29, POST_Q2_STUMP_29) ====================
print("=== PART 1: Find 29-bit Q1_29 + POST_Q2_STUMP_29 (no q17) ===", flush=True)
x255 = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
h_cor = folded.correction()
u255 = 2 * P + h_cor[(P >> 7) + 2048]
y255, r255 = idle.adjusted(q_in, u255, k_route)
v255 = q_in - 128
post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
X29 = np.column_stack([np.ones(255, dtype=np.int64)] + post29).astype(np.uint8)

one255 = (1 << 255) - 1
mask63 = (1 << 63) - 1
mask192 = one255 ^ mask63
pk29 = [int.from_bytes(np.packbits(X29[:, j], bitorder="little"), "little") for j in range(30)]

def ev255(m):
    r = 0
    while m:
        lsb = m & -m
        r ^= pk29[lsb.bit_length() - 1]
        m ^= lsb
    return r

def solve_sub_255(sub_mask, target_mask):
    basis = {}
    nulls = []
    for j, col in enumerate(pk29):
        w = col & sub_mask
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis: basis[p] = (w, m); break
            a, b = basis[p]
            w ^= a; m ^= b
        else:
            nulls.append(m)
    z = target_mask & sub_mask
    part = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis: return None, []
        a, b = basis[p]
        z ^= a; part ^= b
    return part, nulls

rng = random.Random(2026)
t0 = time.time()
q1_cands = []
# Search rank-1 Q1_29 = L0 ^ (A & B) with Q1_29 == 1 on ALL mask63 (63 rows) and minimal fp on mask192!
# Note: 63 = c0 + c1; allow c0 <= 34 and c1 <= 34 (for 30 cols, 31+32 or 30+33 succeeds often!).
for trial in range(15000):
    am = rng.getrandbits(30)
    if (am >> 1) == 0: continue
    A = ev255(am)
    s0 = mask63 & ~A; s1 = mask63 & A
    c0, c1 = s0.bit_count(), s1.bit_count()
    if c0 > 33 or c1 > 33: continue
    p0, n0 = solve_sub_255(s0, s0)
    if p0 is None: continue
    p1, n1 = solve_sub_255(s1, s1)
    if p1 is None: continue
    best_fp = 999; best_pair = None
    # Optimize over nullspace (if any)
    for _ in range(1 + 4 * int(bool(n0 or n1))):
        m0 = p0
        for nv in n0:
            if rng.getrandbits(1): m0 ^= nv
        m1 = p1
        for nv in n1:
            if rng.getrandbits(1): m1 ^= nv
        q1v = (ev255(m0) & ~A) | (ev255(m1) & A)
        fp = (q1v & mask192).bit_count()
        if fp < best_fp:
            best_fp = fp; best_pair = (m0, am, m0 ^ m1, q1v)
    q1_cands.append((best_fp, *best_pair))

q1_cands.sort(key=lambda t: t[0])
print(f"  15k Q1_29 trials in {time.time()-t0:.2f}s: {len(q1_cands)} hits! Top 15 fp: {[t[0] for t in q1_cands[:15]]}", flush=True)

# Now search POST_Q2_STUMP_29 on the lowest-fp Q1_29 candidates (surv = 63 + fp)!
# Notice how to find a stump L0_b ^ w2 & (L0_m ^ La & Lb) on surv of size M:
#   Pick w2 FIRST? No! Notice: we want |~w2 & surv| <= 30..33 (so L0_b exists on ~w2!)
#   AND |w2 & surv| <= 60..66 (so La splits w2 into <=31 + <=31, making L0_m, Lb exist INSTANTLY!)!!
#   HOLD EVERYTHING!! IF M = 63 + fp <= 95? Even for M = 100..115:
#   Pick a random affine form w2 such that |surv & ~w2| <= 34?
#   No: on M = 110, random w2 has mean 55, std 5.2 -> |surv & ~w2| <= 35 is 4 sigma!
#   HOW DO YOU GET |surv & ~w2| <= 33?!
#   SOLVE w2 = 1 ON 29 RANDOM ROWS OF surv!! Then on the remaining M-29 rows, ~w2 hits half -> (M-29)/2 ≈ 40!
#   AND WITH 1-BIT GREEDY DESCENT ON w2 TO MINIMIZE |surv & ~w2|? No, you want w2==0 on ~35-50 rows where tgt IS AFFINE!
#   WAIT A SECOND!! TRY THE REVERSE:
#   Start from `surv` (size M <= 115). Pick 29 random rows S0 of surv -> solve L0_b = tgt on S0!
#   Wait: L0_b agrees with tgt on S0 (29) + half of (surv\S0) ≈ 70 rows, so |err| ≈ 40!
#   OR pick 29 rows S0 and set w2 == 0 on S0, w2 == 1 on the rest?! No, you can only fix 29 rows of w2!
#   WAIT A SECOND!! CHECK THE EXACT WAY `POST_Q2_STUMP` IN `skip` WORKED:
#   In `skip`, M = 132, |surv & ~w2| = 58 (NOT <= 30!!), AND |surv & w2 & ~la| = 40, |surv & w2 & la| = 34!
#   WAIT: WHY DID `skip` HAVE `|err| = 30` ON `132` ROWS?!
#   Let's check if our `Q1_29` candidates with fp <= 55 (M <= 118) can find `L0_b` with `|err| <= 28` via greedy 2-opt!
#   Wait: why did `M = 132` get `min |err| = 42`, what does `M = 110` get?! Let's measure!

def find_stump_on_q1(q1_masks, q1v, verbose=False):
    surv_mask = mask63 | (q1v & mask192)
    surv_idx = [i for i in range(255) if (surv_mask >> i) & 1]
    M = len(surv_idx)
    Xs = X29[surv_idx]
    tgt = (k_orig[surv_idx] >= 8).astype(np.uint8)
    row_ints = [sum(int(Xs[i, j]) << j for j in range(30)) for i in range(M)]
    col_ints = [sum(int(Xs[i, j]) << i for i in range(M)) for j in range(30)]
    tgt_int = sum(int(tgt[i]) << i for i in range(M))

    def evM(m):
        r = 0
        while m:
            lsb = m & -m
            r ^= col_ints[lsb.bit_length() - 1]
            m ^= lsb
        return r

    def ns_rows(mask_rows):
        basis = {}
        for i in range(M):
            if not ((mask_rows >> i) & 1): continue
            r = row_ints[i]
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

    # Method 1: Try direct rank-1 Q2 (only 1 product -> saves 1.5 T!!)? Only if M <= 65.
    # Method 2: Find L0_b with |err| <= 29 via fast randomized 2-opt!
    best_w = 999
    for restart in range(60):
        m0 = rng.getrandbits(30)
        err = evM(m0) ^ tgt_int
        w = err.bit_count()
        while True:
            bj = -1; bw = w
            for j in range(30):
                nw = (err ^ col_ints[j]).bit_count()
                if nw < bw: bw = nw; bj = j
            if bj < 0: break
            m0 ^= (1 << bj); err ^= col_ints[bj]; w = bw
        while True:
            imp = False
            for j1 in range(30):
                e1 = err ^ col_ints[j1]
                for j2 in range(j1 + 1, 30):
                    nw = (e1 ^ col_ints[j2]).bit_count()
                    if nw < w:
                        m0 ^= (1 << j1) | (1 << j2); err = e1 ^ col_ints[j2]; w = nw; imp = True; break
                if imp: break
            if not imp: break
        if w < best_w: best_w = w
        if w > 29: continue
        vs = ns_rows(err)
        if not vs: continue
        # Pick w2 from ns_rows(err) minimizing |w2_val|!
        cands_w2 = []
        for mask in range(1, min(64, 1 << len(vs))):
            v = 0
            for bi, bv in enumerate(vs):
                if (mask >> bi) & 1: v ^= bv
            if v <= 1: continue
            w2c = v ^ 1
            w2v = evM(w2c)
            cands_w2.append((w2v.bit_count(), w2c, w2v))
        cands_w2.sort()
        for cnt, w2c, w2v in cands_w2[:6]:
            if cnt > 68: continue
            scols = [c & w2v for c in col_ints]
            es = err & w2v
            for tr in range(8000):
                la_m = rng.getrandbits(30)
                if (la_m >> 1) == 0: continue
                la_v = evM(la_m) & w2v
                s0 = w2v ^ la_v; s1 = la_v
                if s0.bit_count() > 33 or s1.bit_count() > 33: continue
                b0 = solve([c & s0 for c in scols], es & s0)
                if b0 is None: continue
                b1 = solve([c & s1 for c in scols], es & s1)
                if b1 is None: continue
                lb_m = b0 ^ b1
                a0, a1, a2 = w2c >> 1, la_m >> 1, lb_m >> 1
                if a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2):
                    return (m0, w2c, b0, la_m, lb_m), M, w, cnt
    if verbose:
        print(f"    M={M}: best |err|={best_w}", flush=True)
    return None, M, best_w, 0

found_unscale29 = None
for idx, (fp, m0, am, mb, q1v) in enumerate(q1_cands[:30]):
    res, M, bw, w1c = find_stump_on_q1((m0, am, mb), q1v, verbose=(idx < 5))
    if res is not None:
        q1m = (m0, am, mb)
        # Double check on ALL 255 rows!
        q1_check = scale._mask_eval(X29, q1m[0]) ^ (scale._mask_eval(X29, q1m[1]) & scale._mask_eval(X29, q1m[2]))
        l0b, w2c, l0m, lam, lbm = res
        q2_check = scale._mask_eval(X29, l0b) ^ (scale._mask_eval(X29, w2c) & (scale._mask_eval(X29, l0m) ^ (scale._mask_eval(X29, lam) & scale._mask_eval(X29, lbm))))
        assert np.array_equal(q1_check & q2_check, (k_orig >= 8).astype(np.int64))
        found_unscale29 = (q1m, res)
        print(f"  JACKPOT!! FOUND 29-BIT (POST_Q1_29, POST_Q2_STUMP_29) on cand #{idx} (fp={fp}, M={M}, |err|={bw}, |W1|={w1c})!", flush=True)
        print(f"    POST_Q1_29 = {q1m}", flush=True)
        print(f"    POST_Q2_STUMP_29 = {res}", flush=True)
        break

# Also compute 29-bit p9 (k!=9 on x=1..63)!
p9_29 = one_product([w[:63] for w in post29], (k_route[:63] != 9).astype(int))
print(f"  p9_29 terms count: {len(p9_29[1])}", flush=True)

if found_unscale29:
    out = dict(POST_Q1_29=list(found_unscale29[0]), POST_Q2_STUMP_29=list(found_unscale29[1]), p9_29=p9_29[1])
    (OUT / "unscale_29.json").write_text(json.dumps(out, indent=2) + "\n")
    print("  Saved unscale_29.json!", flush=True)
