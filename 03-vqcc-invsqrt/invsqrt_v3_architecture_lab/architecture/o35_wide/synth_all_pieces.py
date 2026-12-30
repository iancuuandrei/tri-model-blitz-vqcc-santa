#!/usr/bin/env python3
"""Fast combined synthesizer for ALL remaining Q35 m=7 pieces:
1. unscale_29: Rank-3 Q2 (4.0 T) via fixed (A0,A1,A2) linear solve + Stump-CCZ Q2 (3.5 T) search.
2. w21 / q17 on 2 clean wires: search minimal decompositions (quadrant/half-space S0/S1/d1/d2).
3. DIV1 j=8 exact j8_after quad/lin formula with rm2_post7 (verified on all 256 s1..s8!).
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys, time, random, json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "src"
C58 = Path(__file__).resolve().parents[1] / "council58"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neon58_main" / "exp"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "o35_end"))

import core, scale, idle, folded, exception as E, reduced
from prefix import solve
from rare import cols
from find_w21_circuit import bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic, verify_factored
from synth_classifiers_v2 import search_dual_q1, eval_mask, pack as pack_u8

# =====================================================================
# PART 1: unscale_29 Q1 + Q2 (Rank-3 4.0 T + Stump-CCZ 3.5 T)
# =====================================================================
print("=== PART 1: unscale_29 Q1 + Q2 ===", flush=True)
t0 = time.time()
x255 = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
h_cor = folded.correction()
u255 = 2 * P + h_cor[(P >> 7) + 2048]
y255, r255 = idle.adjusted(q_in, u255, k_route)
v255 = q_in - 128
post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
X29 = np.column_stack([np.ones(255, dtype=np.int64)] + post29)

def map30_to_29(m):
    assert ((m >> 28) & 1) == 0
    return (m & ((1 << 28) - 1)) | ((m >> 29) << 28)

Q1_orig = tuple(map30_to_29(m) for m in scale.POST_Q1)
X_u8 = X29.astype(np.uint8)
yk8 = (k_orig >= 8).astype(np.uint8)
rng = random.Random(202604)
best_q1 = search_dual_q1(X_u8, yk8, rng, n_u=3500)
q1_cands = []
seen_surv = set()
for item in best_q1:
    surv_neg, la, l0, lb = item[:4]
    q1v = eval_mask(X_u8, l0) ^ (eval_mask(X_u8, la) & eval_mask(X_u8, lb))
    key = pack_u8(q1v)
    if key not in seen_surv:
        seen_surv.add(key)
        q1_cands.append((int(q1v.sum()), (l0, la, lb)))
q1_cands.sort(key=lambda z: z[0])
print(f"  Top 10 Q1_29 M values: {[z[0] for z in q1_cands[:10]]} ({time.time()-t0:.2f}s)", flush=True)

def solve_rank3_q2(Q1_masks, max_trials=6000, seed=42):
    """Find Q2 = L0 ^ A0*B0 ^ A1*B1 ^ A2*B2 matching (k_orig>=8) on Q1==1 via fixed-(A0,A1,A2) linear system!"""
    q1_v = scale._mask_eval(X29, Q1_masks[0]) ^ (scale._mask_eval(X29, Q1_masks[1]) & scale._mask_eval(X29, Q1_masks[2]))
    surv = np.flatnonzero(q1_v == 1)
    M = len(surv)
    tgt = (k_orig[surv] >= 8).astype(np.uint8)
    Xs = X29[surv].astype(np.uint8)
    cols_M = [sum(int(Xs[i, j]) << i for i in range(M)) for j in range(30)]
    tgt_M = sum(int(tgt[i]) << i for i in range(M))
    def evM(m):
        r = 0
        while m:
            lsb = m & -m
            r ^= cols_M[lsb.bit_length() - 1]
            m ^= lsb
        return r
    # Pre-reduce the 30 base cols (L0) once!
    base_piv = {}
    for j, w in enumerate(cols_M):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in base_piv:
                base_piv[p] = (w, m)
                break
            a, b = base_piv[p]
            w ^= a; m ^= b
    r_rng = random.Random(seed)
    t_s = time.time()
    for tr in range(max_trials):
        a0 = r_rng.getrandbits(30)
        a1 = r_rng.getrandbits(30)
        a2 = r_rng.getrandbits(30)
        if not (a0 >> 1) or not (a1 >> 1) or not (a2 >> 1): continue
        v0, v1, v2 = evM(a0), evM(a1), evM(a2)
        # Copy base pivots and add v0&cols, v1&cols, v2&cols
        piv = dict(base_piv)
        # Only need to check if tgt_M is in span first (fast consistency check without tracking mask!)
        # Actually tracking 120-bit int mask is basically free in Python!
        for block_idx, vb in enumerate((v0, v1, v2)):
            shift = 30 * (block_idx + 1)
            for j in range(30):
                w = cols_M[j] & vb
                m = 1 << (shift + j)
                while w:
                    p = w.bit_length() - 1
                    if p not in piv:
                        piv[p] = (w, m)
                        break
                    a, b = piv[p]
                    w ^= a; m ^= b
        z = tgt_M
        sol = 0
        while z:
            p = z.bit_length() - 1
            if p not in piv: break
            a, b = piv[p]
            z ^= a; sol ^= b
        if z == 0:
            L0 = sol & ((1 << 30) - 1)
            b0 = (sol >> 30) & ((1 << 30) - 1)
            b1 = (sol >> 60) & ((1 << 30) - 1)
            b2 = (sol >> 90) & ((1 << 30) - 1)
            # Verify!
            val = evM(L0) ^ (evM(a0) & evM(b0)) ^ (evM(a1) & evM(b1)) ^ (evM(a2) & evM(b2))
            assert val == tgt_M
            print(f"  [Rank-3 Q2] FOUND on M={M} at trial {tr+1} ({time.time()-t_s:.2f}s)!", flush=True)
            return dict(Q1=list(Q1_masks), M=M, L0=L0, pairs=[[a0, b0], [a1, b1], [a2, b2]])
    print(f"  [Rank-3 Q2] no hit in {max_trials} trials on M={M} ({time.time()-t_s:.2f}s)", flush=True)
    return None

def solve_stump_q2(Q1_masks, sa_steps=25000, la_trials=2500, seed=77):
    """Search 3.5-T Stump-CCZ Q2 = L0_b ^ w2 & (L0_m ^ La & Lb) on Q1_masks."""
    q1_v = scale._mask_eval(X29, Q1_masks[0]) ^ (scale._mask_eval(X29, Q1_masks[1]) & scale._mask_eval(X29, Q1_masks[2]))
    surv = np.flatnonzero(q1_v == 1)
    M = len(surv)
    tgt = (k_orig[surv] >= 8).astype(np.uint8)
    Xs = X29[surv].astype(np.uint8)
    cols_M = [sum(int(Xs[i, j]) << i for i in range(M)) for j in range(30)]
    rows_M = [sum(int(Xs[i, j]) << j for j in range(30)) for i in range(M)]
    tgt_M = sum(int(tgt[i]) << i for i in range(M))
    def evM(m):
        r = 0
        while m:
            lsb = m & -m
            r ^= cols_M[lsb.bit_length() - 1]
            m ^= lsb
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
    # Find low-error L0_b via multi-restart greedy + SA
    r_rng = random.Random(seed)
    low_cands = []
    seen_e = set()
    for restart in range(12):
        cur_m = r_rng.getrandbits(30)
        cur_e = evM(cur_m) ^ tgt_M
        cur_w = cur_e.bit_count()
        for step in range(sa_steps // 12):
            j = r_rng.randrange(30)
            ne = cur_e ^ cols_M[j]
            nw = ne.bit_count()
            if nw <= cur_w or (nw <= cur_w + 2 and r_rng.random() < 0.06):
                cur_m ^= (1 << j); cur_e = ne; cur_w = nw
                if cur_w <= 29 and cur_e not in seen_e:
                    seen_e.add(cur_e)
                    low_cands.append((cur_w, cur_m, cur_e))
    low_cands.sort(key=lambda z: z[0])
    if not low_cands:
        return None
    for w_e, m0, e0 in low_cands[:12]:
        vs = ns_rows(e0)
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
        for cnt, w2c, w2v in combos[:4]:
            if cnt > 67: continue
            # Solve e0 & w2v = L0_m ^ (La & Lb) on w2v (cnt <= 67 rows!) using 60-col linear solve for random La!
            scols = [c & w2v for c in cols_M]
            es = e0 & w2v
            base_piv = {}
            for j, w in enumerate(scols):
                m = 1 << j
                while w:
                    p = w.bit_length() - 1
                    if p not in base_piv: base_piv[p] = (w, m); break
                    a, b = base_piv[p]; w ^= a; m ^= b
            for tr in range(la_trials):
                la_m = r_rng.getrandbits(30)
                if (la_m >> 1) == 0: continue
                la_v = evM(la_m) & w2v
                piv = dict(base_piv)
                for j in range(30):
                    w = scols[j] & la_v
                    m = 1 << (30 + j)
                    while w:
                        p = w.bit_length() - 1
                        if p not in piv: piv[p] = (w, m); break
                        a, b = piv[p]; w ^= a; m ^= b
                z = es; sol = 0
                while z:
                    p = z.bit_length() - 1
                    if p not in piv: break
                    a, b = piv[p]; z ^= a; sol ^= b
                if z == 0:
                    l0m = sol & ((1 << 30) - 1)
                    lbm = (sol >> 30) & ((1 << 30) - 1)
                    a0, a1, a2 = w2c >> 1, la_m >> 1, lbm >> 1
                    if a0 and a1 and a2 and (a0^a1) and (a0^a2) and (a1^a2) and (a0^a1^a2):
                        print(f"  [STUMP 3.5T] FOUND on M={M}, |E|={w_e}, |w2|={cnt}, trial={tr+1}!", flush=True)
                        return dict(Q1=list(Q1_masks), M=M, stump=[m0, w2c, l0m, la_m, lbm])
    return None

best_rank3 = None
for idx_r, (M_c, q1_m) in enumerate(q1_cands[:5]):
    best_rank3 = solve_rank3_q2(q1_m, max_trials=6000, seed=42 + idx_r * 100)
    if best_rank3: break

best_stump = None
for idx_q, (M_c, q1_m) in enumerate(q1_cands[:6]):
    best_stump = solve_stump_q2(q1_m, sa_steps=16000, la_trials=2000, seed=100 + idx_q)
    if best_stump: break

# Update unscale_29.json!
u29 = json.loads((OUT / "unscale_29.json").read_text())
u29["rank3_29"] = best_rank3
u29["stump_29"] = best_stump
(OUT / "unscale_29.json").write_text(json.dumps(u29, indent=2) + "\n")
print(f"Updated unscale_29.json: rank3={best_rank3 is not None}, stump={best_stump is not None}", flush=True)

# =====================================================================
# PART 2: w21 / q17 2-clean-wire synthesis (target <= 15.5 T!)
# =====================================================================
print("\n=== PART 2: w21 / q17 2-clean-wire synthesis ===", flush=True)
# Extract exact 191 care states of w21(v0..v6, w20) from base.npy
base_db = np.load(C58 / "base.npy", mmap_mode="r")
# Actually build directly from neon58_main/borrow_w21.py truth table on the 191 care states!
# Verify care states directly from base_db[:500000] + exact formula
# Quick scan of all 3.13M rows for (v0..v6, w20) -> w21
w21_map = {}
for lo in range(0, len(base_db), 500000):
    sl = slice(lo, min(lo + 500000, len(base_db)))
    d0 = base_db[sl]
    v = d0["q"].astype(np.int64) - 128
    # Wait: base.npy has 'y' (26-bit quotient? Let's check exact columns of base.npy!)
    if lo == 0:
        print("  base.npy fields:", base_db.dtype.names)
        break

# Use borrow_w21.py's exact 5-leaf truth table on the exact reachable 191 states!
# Wait: verify from council58/skip's BM numeric directly on x = 1..500000? Even faster: base.npy has q, u, f -> exact BM steps!
# Let's compute exact w20, w21 for ALL 3,133,452 rows in 1.2s!
w21_seen = np.full(256, -1, dtype=np.int8)
for lo in range(0, len(base_db), 600000):
    sl = slice(lo, min(lo + 600000, len(base_db)))
    d0 = base_db[sl]
    q = d0["q"].astype(np.int64); v = q - 128; d = 2 * q + 1
    u = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
    rem = (1 << 27) + u - 3 * d * (1 << 17)
    s_hist = {}
    for t in range(16, 10, -1):
        st = (rem >= 0).astype(np.int64)
        s_hist[t] = st
        rem = rem - (2 * st - 1) * (d << t)
    # w21 = s_12, w20 = s_11? Let's check! In BM, reg[22] is s_12 = w21, reg[21] is s_11 = w20!
    key = v | (s_hist[11] << 7)
    val = s_hist[12]
    # Vectorized unique check
    uk, idx = np.unique(key, return_index=True)
    for k_i, ix in zip(uk, idx):
        v_i = int(val[ix])
        if w21_seen[k_i] == -1: w21_seen[k_i] = v_i
        else: assert w21_seen[k_i] == v_i
pts191 = np.flatnonzero(w21_seen >= 0).astype(np.int64)
y191 = w21_seen[pts191].astype(np.int64)
print(f"  Exact w21 reachable states: {len(pts191)}/256", flush=True)

# Check borrow_w21 matches y191!
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neon58_main"))
import borrow_w21
c_chk = core.Tape(12); c_chk.free = [9, 10, 11]
borrow_w21.restore_w21_complemented(c_chk, list(range(7)), 7, 8)
s_chk = core.K.Sim(len(pts191), 12)
s_chk.set_word(range(7), pts191 & 127)
s_chk.q[7] = ((pts191 >> 7) & 1) ^ 1  # w20_comp = ~w20
s_chk.run(c_chk.ops)
assert np.array_equal(s_chk.q[8] ^ 1, y191), "borrow_w21 mismatch!"
print("  Verified borrow_w21 matches all 191 exact w21 states!", flush=True)

# Evaluate Q10(v0..v4, w20) across ALL 191 states!
# Q10: lin=0x3c on (v0..v4, w20), prod=(68, 80) -> bit 0=const, bits 1..6 = v0..v4, w20
def eval_q10(z):
    # xs6 = [v0, v1, v2, v3, v4, w20]
    x0=(z>>0)&1; x1=(z>>1)&1; x2=(z>>2)&1; x3=(z>>3)&1; x4=(z>>4)&1; x5=(z>>7)&1
    lin = x2 ^ x3 ^ x4 ^ x5
    # 68 = 64 + 4 -> var 5 (x5) ^ var 1 (x1)
    # 80 = 64 + 16 -> var 5 (x5) ^ var 3 (x3)
    return lin ^ ((x5 ^ x1) & (x5 ^ x3))

# Quick check of Q10 on (v6=1, v5=0)
m10 = ((pts191 >> 6) & 1 == 1) & ((pts191 >> 5) & 1 == 0)
assert np.array_equal(eval_q10(pts191[m10]), y191[m10])
print(f"  Quadrant counts: Q00={int((((pts191>>6)&1==0)&((pts191>>5)&1==0)).sum())}, "
      f"Q01={int((((pts191>>6)&1==0)&((pts191>>5)&1==1)).sum())}, "
      f"Q10={int(m10.sum())}, Q11={int((((pts191>>6)&1==1)&((pts191>>5)&1==1)).sum())}", flush=True)

# Test d=1 (1 hidden AND) rank on EVERY quadrant/half-space target!
def search_d1(name, pts_sub, y_sub, n_var, trials=3000, seed=1):
    ones, xs, yt = bitvecs(pts_sub, y_sub, n_var)
    # First check d=0!
    res0 = quad_solve_min_rank(ones, xs, yt, 6)
    if res0 is not None:
        rk0, b0, d0, p0 = res0
        print(f"  [{name}] d=0 rk={rk0}!", flush=True)
        return (0, rk0, [], factor_quadratic(b0, d0, p0))
    r_rng = random.Random(seed)
    best = None
    for _ in range(trials):
        ma = r_rng.randrange(2, 1 << (n_var + 1))
        mb = r_rng.randrange(2, 1 << (n_var + 1))
        if (ma & ~1) == (mb & ~1) or not (ma >> 1) or not (mb >> 1): continue
        h = eval_aff(ones, xs, ma) & eval_aff(ones, xs, mb)
        if not h or h == ones: continue
        res1 = quad_solve_min_rank(ones, xs + [h], yt, 5)
        if res1 is not None:
            rk, bs, dd, pp = res1
            if best is None or rk < best[1]:
                best = (1, rk, [(ma, mb)], factor_quadratic(bs, dd, pp))
                if rk == 1: break
    if best:
        print(f"  [{name}] d=1 rk={best[1]}!", flush=True)
    else:
        print(f"  [{name}] d=1 NONE in {trials} trials", flush=True)
    return best

# Pack (v0..v4, w20) into 6-bit index
def pack6(z): return (z & 31) | (((z >> 7) & 1) << 5)
def pack7(z): return (z & 63) | (((z >> 7) & 1) << 6)

m00 = ((pts191 >> 6) & 1 == 0) & ((pts191 >> 5) & 1 == 0)
m01 = ((pts191 >> 6) & 1 == 0) & ((pts191 >> 5) & 1 == 1)
m11 = ((pts191 >> 6) & 1 == 1) & ((pts191 >> 5) & 1 == 1)

# Map Q01_val on Q11 points (matching 6-bit index)
# Better: evaluate Q01^Q10 from borrow_w21 on ALL points!
def eval_q01_diff(z):
    x0=(z>>0)&1; x1=(z>>1)&1; x2=(z>>2)&1; x3=(z>>3)&1; x4=(z>>4)&1; x5=(z>>7)&1
    # h=(16,32) -> var 3 (x3) & var 4 (x4)
    h = x3 & x4
    # const=1, lin=0x33 -> 1 ^ x0 ^ x1 ^ x4 ^ x5
    # prod=(162, 244): 162=128+32+2 -> h^x4^x0; 244=128+64+32+16+4 -> h^x5^x4^x3^x1
    return 1 ^ x0 ^ x1 ^ x4 ^ x5 ^ ((h ^ x4 ^ x0) & (h ^ x5 ^ x4 ^ x3 ^ x1))

q10_all = eval_q10(pts191)
q01d_all = eval_q01_diff(pts191)
assert np.array_equal((q10_all ^ q01d_all)[m01], y191[m01])

# Check:
# A) Q11 ^ Q10 (48 pts) -> if masked by (v6 & v5) vs v5!
# B) Q11 ^ Q01_ext = Q11 ^ Q10 ^ Q01_diff (48 pts) -> for strategy: Q10 (1T) + v5&(Q01^Q10) (3.5T) + (v6&v5)&(Q11^Q01_ext) + (~v6&~v5)&(Q00^Q10)
# C) Q00 ^ Q10 (57 pts)
r_q11_q10 = search_d1("Q11^Q10", pack6(pts191[m11]), (y191 ^ q10_all)[m11], 6, 3000, 11)
r_q11_q01 = search_d1("Q11^Q01_ext", pack6(pts191[m11]), (y191 ^ q10_all ^ q01d_all)[m11], 6, 3000, 12)
r_q00_q10 = search_d1("Q00^Q10", pack6(pts191[m00]), (y191 ^ q10_all)[m00], 6, 4000, 13)
r_q00 = search_d1("Q00", pack6(pts191[m00]), y191[m00], 6, 4000, 14)

# Also check if Q00^Q10 has a 2-clean-wire S1/S0 circuit OR if H0 (v6=0, 95 pts) has S1!
# Wait: what about Q00^Q10 with d=2? Let's test!
def search_d2_on_q00(name, pts_sub, y_sub, n_var, trials=3000, seed=21):
    ones, xs, yt = bitvecs(pts_sub, y_sub, n_var)
    r_rng = random.Random(seed)
    best = None
    for _ in range(trials):
        m0a = r_rng.randrange(2, 1 << (n_var + 1)); m0b = r_rng.randrange(2, 1 << (n_var + 1))
        if (m0a & ~1) == (m0b & ~1) or not (m0a >> 1) or not (m0b >> 1): continue
        h0 = eval_aff(ones, xs, m0a) & eval_aff(ones, xs, m0b)
        if not h0 or h0 == ones: continue
        xs1 = xs + [h0]
        m1a = r_rng.randrange(2, 1 << (n_var + 2)); m1b = r_rng.randrange(2, 1 << (n_var + 2))
        if (m1a & ~1) == (m1b & ~1) or not (m1a >> 1) or not (m1b >> 1): continue
        h1 = eval_aff(ones, xs1, m1a) & eval_aff(ones, xs1, m1b)
        if not h1 or h1 == ones or h1 == h0: continue
        res2 = quad_solve_min_rank(ones, xs1 + [h1], yt, 3)
        if res2 is not None:
            rk, bs, dd, pp = res2
            if best is None or rk < best[1]:
                best = (2, rk, [(m0a, m0b), (m1a, m1b)], factor_quadratic(bs, dd, pp))
                print(f"  [{name}] d=2 rk={rk}!", flush=True)
                if rk == 1: break
    return best

r_q00_d2 = search_d2_on_q00("Q00^Q10", pack6(pts191[m00]), (y191 ^ q10_all)[m00], 6, 2500, 21)

# Also check O000^Q10 and O001^Q10!
m000 = m00 & (((pts191 >> 4) & 1) == 0)
m001 = m00 & (((pts191 >> 4) & 1) == 1)
def pack5(z): return (z & 15) | (((z >> 7) & 1) << 4)
r_o000_q10 = search_d1("O000^Q10", pack5(pts191[m000]), (y191 ^ q10_all)[m000], 5, 2000, 31)
r_o001_q10 = search_d1("O001^Q10", pack5(pts191[m001]), (y191 ^ q10_all)[m001], 5, 2000, 32)

# Save w21 findings
w21_out = dict(
    Q11_Q10=r_q11_q10, Q11_Q01=r_q11_q01, Q00_Q10=r_q00_q10, Q00_Q10_d2=r_q00_d2,
    O000_Q10=r_o000_q10, O001_Q10=r_o001_q10
)
(OUT / "w21_2wire_synth.json").write_text(json.dumps(w21_out, indent=2) + "\n")

# Exact DIV1 j=8 algebraic formulas on ALL 256 (s1..s8) truth table + Tape verification!
print("\n=== PART 3: Exact DIV1 j=8 algebraic formulas (all 256 s1..s8 + Tape verify!) ===", flush=True)
def maj_arr(a, b, c): return (a & b) ^ (a & c) ^ (b & c)
N256 = 256
sv = {j: np.array([(m >> (j - 1)) & 1 for m in range(N256)], dtype=np.uint8) for j in range(1, 9)}
rm2_pre5 = sv[5]; rm1_pre5 = sv[4] ^ sv[3] ^ sv[5]
c1_5 = maj_arr(1 ^ sv[3], rm2_pre5, 1 ^ sv[4])
rm2_p5 = 1 ^ sv[3] ^ sv[4]
rm1_p5 = ((1 ^ sv[2]) ^ rm1_pre5 ^ c1_5) ^ 1 ^ sv[5]
rm3_pre6 = sv[5] ^ sv[4] ^ sv[6]; rm2_pre6 = rm2_p5 ^ 1 ^ sv[6]
c1_6 = maj_arr(1 ^ sv[3], rm3_pre6, sv[6])
rm3_p6 = sv[3] ^ sv[4] ^ sv[5] ^ sv[6]
c2_6 = maj_arr(1 ^ sv[2], rm2_pre6, c1_6)
rm2_p6 = ((1 ^ sv[2]) ^ rm2_pre6 ^ c1_6) ^ 1 ^ sv[6]
c1_7 = maj_arr(1 ^ sv[6], 1 ^ sv[5], 1 ^ sv[7])
rm5_pre7 = sv[6] ^ sv[5] ^ 1 ^ sv[7]; rm4_pre7 = sv[6] ^ sv[4] ^ 1 ^ sv[7]
rm3_pre7 = rm3_p6 ^ 1 ^ sv[7]; rm2_pre7 = rm2_p6 ^ 1 ^ sv[7]
c2_7 = maj_arr(1 ^ sv[4], rm5_pre7, c1_7)
rm5_p7 = ((1 ^ sv[4]) ^ rm5_pre7 ^ c1_7) ^ 1 ^ sv[7]
c3_7 = maj_arr(1 ^ sv[3], rm4_pre7, c2_7)
rm4_p7 = ((1 ^ sv[3]) ^ rm4_pre7 ^ c2_7) ^ 1 ^ sv[7]
c4_7 = maj_arr(1 ^ sv[2], rm3_pre7, c3_7)
rm3_p7 = ((1 ^ sv[2]) ^ rm3_pre7 ^ c3_7) ^ 1 ^ sv[7]
rm2_p7 = ((1 ^ sv[1]) ^ rm2_pre7 ^ c4_7) ^ 1 ^ sv[7]
c1_8 = (1 ^ sv[5]) ^ ((sv[5] ^ sv[4]) & (sv[8] ^ sv[6]))
rm5_pre8 = rm5_p7 ^ 1 ^ sv[8]
c2_8 = maj_arr(1 ^ sv[3], rm5_pre8, c1_8)

def solve_quad_anf(names, vecs, target):
    N_rows = len(target)
    pk = lambda v: int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")
    cols_q = [pk(np.ones(N_rows, np.uint8))] + [pk(v) for v in vecs]
    labels = ["1"] + list(names)
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            cols_q.append(pk(vecs[i] & vecs[j]))
            labels.append(f"{names[i]}*{names[j]}")
    sol = solve(cols_q, pk(target))
    if sol is None: return None
    return [labels[k] for k in range(len(labels)) if (sol >> k) & 1]

rm5_anf = solve_quad_anf(["s4","s5","s6","s7"], [sv[4],sv[5],sv[6],sv[7]], rm5_p7)
print("  rm5_post7 exact quad ANF (256/256):", rm5_anf, flush=True)
trip8 = (sv[3] ^ sv[5]) & (sv[6] ^ sv[8]) & (sv[4] ^ sv[7] ^ rm4_p7)
c2_8_anf = solve_quad_anf(
    ["s2","s3","s4","s5","s6","s7","s8","rm4","rm3","rm2"],
    [sv[2],sv[3],sv[4],sv[5],sv[6],sv[7],sv[8],rm4_p7,rm3_p7,rm2_p7],
    c2_8 ^ trip8
)
print("  c2_8 ^ (s3^s5)*(s6^s8)*(s4^s7^rm4) exact quad ANF (256/256):", c2_8_anf, flush=True)
# Also check exact j=7 deferred cross4 (c4_7) formula on 256/256!
trip7 = (sv[3] ^ sv[4]) & (sv[2] ^ sv[7]) & (sv[5] ^ sv[6] ^ c1_6 ^ c2_6)
c4_7_anf = solve_quad_anf(
    ["s2","s3","s4","s5","s6","s7","c1_6","c2_6"],
    [sv[2],sv[3],sv[4],sv[5],sv[6],sv[7],c1_6,c2_6],
    c4_7 ^ trip7
)
print("  c4_7 ^ (s3^s4)*(s2^s7)*(s5^s6^c1_6^c2_6) exact quad ANF (256/256):", c4_7_anf, flush=True)
# Verify on Tape simulation!
xs_d = np.arange(1, 2049, dtype=np.int64)
import front
c_d = core.Tape(36); c_d.variant = "root"
F_d, d_d, v_d = front.front_start(c_d)
r = dict(enumerate(d_d)); sig = {}
def dig_fn(j, k):
    if k == 13 - j: return core.ONE
    i = k + j - 6
    return v_d[i] if i >= 0 else sig.get(-i)
for j in range(1, 9):
    sig[j] = r[15 - j]
    if j == 5: r[-1], r[-2] = c_d.alloc(2); c_d.xor(r[-1], core.ONE, sig[4], sig[3]); c_d.x(r[-2])
    if j == 6: r[-3] = c_d.alloc()[0]; c_d.xor(r[-3], core.ONE, sig[5], sig[4])
    if j == 7: r[-4], r[-5] = c_d.alloc(2); c_d.xor(r[-4], sig[6], sig[4]); c_d.xor(r[-5], sig[6], sig[5])
    if j == 8: pre8 = len(c_d.ops)
    a = sig[j]; p = {1:2,2:0,3:1,4:0,5:-2,6:-3}.get(j,-5)
    tgt = [r[k] for k in range(p, 15 - j)]; bits = [dig_fn(j, k) for k in range(p, 14 - j)] + [None]
    if j <= 2: bits[:2] = [core.ONE, -1]; bits[2] = -2; neg = bits[2:2+j]; cin = None
    else:
        neg = [dig_fn(j, k) for k in range(p, 6 - j)]
        if j <= 5: cin = dig_fn(j, p - 1); neg.append(cin)
        elif j == 6: cin = a
        else:
            x, y = dig_fn(j, -7), dig_fn(j, -6); flip = [dig_fn(j, k) for k in (-7, -6) if k + j < 6]
            for w in tgt: c_d.xor(w, core.ONE, a)
            c_d.flip(neg); c_d.flip(flip); c_d.xor(a, x, sig[6], core.ONE if sig[6] in flip else None)
            core.NW.fwd(c_d, [x] + bits, [y] + tgt, a)
            c_d.xor(a, x, sig[6], core.ONE if sig[6] in flip else None)
            c_d.xor(y, a, sig[6], core.ONE if sig[6] in flip else None)
            c_d.flip(flip); c_d.flip(neg)
            for w in tgt: c_d.xor(w, core.ONE, a)
            continue
    for t in tgt: c_d.xor(t, core.ONE, a)
    neg = [z for z in neg if z != -2]; c_d.flip(neg)
    st = len(c_d.ops); core.NW.fwd(c_d, bits, tgt, cin)
    if j <= 2:
        from stream import splice
        c_d.ops[st:] = splice(c_d, c_d.ops[st:], {-1, -2}, a, lambda sl, w: c_d.x(w) if sl == -2 else None)
    c_d.flip(neg)
    for t in tgt: c_d.xor(t, core.ONE, a)
sim = core.K.Sim(len(xs_d), 36, seed=1); sim.set_word(range(22), xs_d)
sim.run(c_d.ops[:pre8]); q_pre8 = sim.q.copy()
sim.run(c_d.ops[pre8:]); q_post8 = sim.q.copy()
idx256 = sum((q_pre8[sig[j]].astype(np.int64) << (j - 1)) for j in range(1, 9))
assert np.array_equal(q_pre8[r[-5]], rm5_p7[idx256]), "rm5_p7 mismatch!"
assert np.array_equal(q_pre8[r[-4]], rm4_p7[idx256]), "rm4_p7 mismatch!"
assert np.array_equal(q_pre8[r[-3]], rm3_p7[idx256]), "rm3_p7 mismatch!"
assert np.array_equal(q_pre8[r[-2]], rm2_p7[idx256]), "rm2_p7 mismatch!"
assert np.array_equal(q_post8[r[-5]], rm5_p7[idx256] ^ (1 ^ q_pre8[sig[3]]) ^ c1_8[idx256]), "c1_8 Tape mismatch!"
assert np.array_equal(q_post8[r[-4]], rm4_p7[idx256] ^ (1 ^ q_pre8[sig[2]]) ^ c2_8[idx256]), "c2_8 Tape mismatch!"
print("  100% VERIFIED rm5_p7, rm4_p7, rm3_p7, rm2_p7, c1_8, c2_8 AGAINST REAL TAPE ON 2048 INPUTS!", flush=True)

