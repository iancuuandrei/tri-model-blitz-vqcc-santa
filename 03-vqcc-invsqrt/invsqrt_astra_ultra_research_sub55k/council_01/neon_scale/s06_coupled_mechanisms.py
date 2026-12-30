# SPDX-License-Identifier: Apache-2.0
"""F-INV-12: Test (1) don't-care affine coupled j=6 perturbations for 2^-3 ride,
(2) exact END classifier search for k -> k - 2g (204 rows & 819 rows),
(3) exact FOLD_K reverse classifier search for Architecture I (k=9 rides 2^-3, k=8 on D)."""
import os, sys, json, random, time
from pathlib import Path

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
OUT_DIR = BASE / "council_01" / "neon_scale"
sys.path.insert(0, str(BASE / "research"))
import guard  # MUST be before numpy!

sys.path.insert(0, str(BASE / "work" / "key12"))
sys.path.insert(0, str(BASE / "work" / "key12" / "vendor"))

import numpy as np
import imodel as M
import norm_root as NR
from folded import correction
from angles import fit
from idle import folded_bit
from numeric import main as main_div, reference
from router import observable
from exception import offset as exc_offset
from prefix import solve as gf2_solve


def div1_custom(Q, delta, inject_fn=None):
    F1 = 5
    U = M._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}

    def digit(pos, j):
        if pos == 13 - j: return 1
        i = pos - 6 + j
        if 0 <= i <= 6: return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return 0

    U6_pre = None
    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (digit(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5: cin = digit(p - 1, j)
        elif j == 6: cin = s[6]
        elif j <= 15: cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
        else: cin = digit(-6, j)
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7: ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext
        if j == 6:
            U6_pre = U.copy()
        if inject_fn is not None:
            U = inject_fn(j, U, s, Q)
        U = U - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = M._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    D = M.div2_dividend(s, np.zeros_like(Q))
    return D, s, U, U6_pre


def eval_ratio(x, k_route, q_in, D_in, coef, h_cor, oct_arr, k_obs=None):
    if k_obs is None: k_obs = k_route
    z, _ = M.div2(q_in, D_in); _, P = M.quotient(z)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    c_lift = (u >> 8) - (P >> 7)
    live = (u >= -(1 << 19)) & (u < (1 << 19)) & ((u ^ P) >= 0) & (c_lift >= -1) & (c_lift <= 13)
    live &= ~np.isin(P & 524287, [253056, 253057, 253184, 253312])
    target, tol = reference(x)
    delta_ang = np.array(coef["delta"], dtype=np.int64)
    fb = folded_bit(q_in, u, k_route)
    res = {}
    for tag, ue in [("tap", u ^ fb), ("u0", u), ("u1", u ^ 1)]:
        y, r = main_div(q_in, ue, mux_stop=3)
        ok = (y >= (1 << 25)) & (y < (1 << 26)) & live
        obs = observable(y, k_obs)
        ph = (obs.astype(np.uint64) << np.uint64(28)) + (oct_arr.astype(np.uint64) << np.uint64(61))
        for j in range(33):
            ph += (((obs >> j) & 1) * delta_ang[j]).astype(np.uint64)
        err = np.abs((ph - target).view(np.int64))
        res[tag] = np.where(ok, err / tol, 999.0)
    return res["tap"], np.minimum(res["u0"], res["u1"]), P


def pack_bits(arr):
    return int.from_bytes(np.packbits(arr.astype(np.uint8), bitorder="little"), "little")


def test_j6_dontcare(coef, h_cor):
    print("=== 1. COUPLED j=6 DON'T-CARE PREDICATE SEARCH FOR g=[k>=8] RIDING r[-3] ===")
    x = np.arange(1, 64, dtype=np.int64)
    k, _, q, dr = M.norm_root(x)
    _, _, q3, dr3 = M.norm_root(np.array(NR.SMALL_N, dtype=np.int64))
    q_in, dr_in, k_r = q.copy(), dr.copy(), k.copy()
    for j in range(1, 4):
        q_in[j - 1], dr_in[j - 1], k_r[j - 1] = q3[j - 1], dr3[j - 1], 8
    oct_nat = exc_offset(x).copy(); oct_nat[3] = 0

    D0, s0, _, U6_0 = div1_custom(q_in, dr_in, None)
    # Baseline A0: r[-3] ^= 1 (U ^ 4)
    D_a0, _, _, _ = div1_custom(q_in, dr_in, lambda j, U, s, Q: (U ^ 4) if j == 6 else U)
    t_a0, b_a0, _ = eval_ratio(x, k_r, q_in, D_a0, coef, h_cor, oct_nat)
    print(f"  A0 (U^4): tap_fails={x[t_a0 >= 1.0].tolist()}, best_fails={x[b_a0 >= 1.0].tolist()}")

    # Check candidate reversible secondary actions A1 at j=6 (that ALSO toggle r[-3], so g ALWAYS becomes r[-3]!):
    # What XOR masks m (with bit 2 set, i.e., m = 4 ^ extra_bits) on U at j=6 work on {8, 18, 30, 32, 49}?
    # Notice: XORing (4 ^ extra) on U at j=6 when t = g & L is 1 means:
    #   r[-3] = r_m3_init ^ g (0 T!)
    #   AND t = g & L (1 T fwd, 0 T erase if L doesn't depend on extra_bits -> 1 T fwd + 1 T rev = 2 T!)
    #   AND for each bit b in extra_bits: c.cx(t, r[b])!
    # Wait: if extra_bits touches r[-2..8], check what masks m in {4..255} (bit 2 = 1) pass on {8, 18, 30, 32, 49}!!
    print("\n  Checking XOR masks U ^ (4 ^ extra) at j=6 on the failing witnesses {8, 18, 30, 32, 49}:")
    w_idx = [w - 1 for w in [8, 9, 17, 18, 21, 30, 32, 36, 49]]
    # Test all masks touching bits 3..10 (r[-2]..r[5]) with popcount <= 4!
    good_actions = []
    for extra in range(1, 256):
        mask = 4 ^ (extra << 3)
        Dm, _, _, _ = div1_custom(q_in, dr_in, lambda j, U, s, Q, mm=mask: (U ^ mm) if j == 6 else U)
        tm, bm, _ = eval_ratio(x, k_r, q_in, Dm, coef, h_cor, oct_nat)
        # Check how many of {8, 18, 30, 32, 49} it fixes AND how many of 63 it passes!
        fix_hard = [w for w in [8, 18, 30, 32, 49] if bm[w - 1] < 1.0]
        # Must not collide with D0 (for k=6/k=7)!
        cols_d0 = int(np.sum(Dm == D0))
        if len(fix_hard) >= 3 and cols_d0 == 0:
            pass_cnt = int(np.sum(bm < 1.0))
            good_actions.append((len(fix_hard), pass_cnt, extra, fix_hard, x[bm >= 1.0].tolist()))
    good_actions.sort(reverse=True)
    print(f"  Found {len(good_actions)} XOR masks (extra in 1..255) fixing >=3 of {{8,18,30,32,49}} with 0 D0-cols:")
    for item in good_actions[:12]:
        nfix, pcnt, ext, fh, bads = item
        print(f"    extra=0x{ext:02x} (bits {[b-2 for b in range(8) if ext>>b&1]}): fixes {nfix}/5 {fh}, passes {pcnt}/63 (fails {len(bads)}: {bads[:8]})")

    # ALSO check if a single linear predicate L(v, s[1..6], U6_bits disjoint from extra) separates must_1 from must_0!
    # Build feature matrix at j=6 BEFORE step(6): v(7) + s[1..6](6) + U6_bits[3..14](12) = 25 bits!
    cols_j6 = (
        [np.ones(63, dtype=np.int64)]
        + [(q_in >> i) & 1 for i in range(7)]
        + [s0[j] for j in range(1, 7)]
        + [(U6_0 >> b) & 1 for b in range(3, 15)]
    )
    for nfix, pcnt, ext, fh, bads in good_actions[:10]:
        if nfix < 5: continue
        # must_1 = indices where A0 fails (bm_a0 >= 1.0)
        # must_0 = indices where A1 fails (bm_a1 >= 1.0)
        # check disjoint!
        mask = 4 ^ (ext << 3)
        Dm, _, _, _ = div1_custom(q_in, dr_in, lambda j, U, s, Q, mm=mask: (U ^ mm) if j == 6 else U)
        tm, bm, _ = eval_ratio(x, k_r, q_in, Dm, coef, h_cor, oct_nat)
        must1 = np.flatnonzero(b_a0 >= 1.0)
        must0 = np.flatnonzero(bm >= 1.0)
        if set(must1.tolist()) & set(must0.tolist()):
            continue
        care = np.concatenate([must1, must0])
        tgt = np.concatenate([np.ones(len(must1), dtype=np.int64), np.zeros(len(must0), dtype=np.int64)])
        # Exclude bits modified by `ext` (so L is unchanged by XORing ext -> strictly self-inverse!)
        avail = [idx for idx in range(len(cols_j6)) if not (idx >= 14 and ((ext >> (idx - 14)) & 1))]
        pk_cols = [pack_bits(cols_j6[idx][care]) for idx in avail]
        sol = gf2_solve(pk_cols, pack_bits(tgt))
        print(f"    -> ALL-5 FIX extra=0x{ext:02x}: care={len(care)} (1s:{len(must1)}, 0s:{len(must0)}), avail_cols={len(avail)}, AFFINE SOL={'FOUND!!' if sol is not None else 'NONE'}")

    # ALSO test exact +4 (and -4) vs U^4 as A1 — wait: can we do exact +4 on the 4 bits r[-3..0]?!
    print("\n  Checking exact +4 on low K bits (K=3..8) as A1:")
    for K in range(3, 10):
        def add4_k(j, U, s, Q, kk=K):
            if j != 6: return U
            lo = U & ((1 << (kk + 2)) - 1)
            lo_new = (lo + 4) & ((1 << (kk + 2)) - 1)
            return (U & ~((1 << (kk + 2)) - 1)) | lo_new
        Dm, _, _, _ = div1_custom(q_in, dr_in, add4_k)
        tm, bm, _ = eval_ratio(x, k_r, q_in, Dm, coef, h_cor, oct_nat)
        fix_h = [w for w in [8, 18, 30, 32, 49] if bm[w - 1] < 1.0]
        print(f"    +4 mod 2^{K+2}: fixes {len(fix_h)}/5 {fix_h}, passes {int(np.sum(bm<1.0))}/63, fails={x[bm>=1.0].tolist()[:10]}")


def test_end_classifiers(coef, h_cor):
    print("\n=== 2. END CLASSIFIER SEARCH FOR k -> k - 2g (a=1: 204 rows; a=0: 819 rows) ===")
    x1023 = np.arange(1, 1024, dtype=np.int64)
    k1, _, q1, dr1 = M.norm_root(x1023)
    _, _, q3, dr3 = M.norm_root(np.array(NR.SMALL_N, dtype=np.int64))
    q1_in, dr1_in, k1_r = q1.copy(), dr1.copy(), k1.copy()
    for j in range(1, 4):
        q1_in[j - 1], dr1_in[j - 1], k1_r[j - 1] = q3[j - 1], dr3[j - 1], 8
    D0, _, _, _ = div1_custom(q1_in, dr1_in, None)
    D3, _, _, _ = div1_custom(q1_in, dr1_in, lambda j, U, s, Q: (U ^ 4) if j == 6 else U)
    D_use = np.where(k1_r >= 8, D3, D0)
    z1, _ = M.div2(q1_in, D_use); _, P1 = M.quotient(z1)
    u1 = 2 * P1 + h_cor[(P1 >> 7) + 2048]
    fb1 = folded_bit(q1_in, u1, k1_r)
    y1, r1 = main_div(q1_in, u1 ^ fb1, mux_stop=3)
    v1_bits = q1_in - 128
    # 30 signals: y1[0..24], v1[0..2], r1[0..1]
    sig30 = [(y1 >> j) & 1 for j in range(25)] + [(v1_bits >> j) & 1 for j in range(3)] + [(r1 >> j) & 1 for j in range(2)]

    # --- 2A. a=1: {k=7, 9} (204 rows: 12 pos, 192 neg) ---
    idx1 = np.flatnonzero((k1_r == 7) | (k1_r == 9))
    y_a1 = (k1_r[idx1] == 9).astype(np.int64)
    X_a1 = [np.ones(len(idx1), dtype=np.int64)] + [s[idx1] for s in sig30]
    # Find nullspace of X_a1 restricted to positive rows (12 rows, 31 cols -> 19-dim nullspace!)
    M_pos = np.column_stack([c[y_a1 == 1] for c in X_a1])  # 12 x 31
    # Row-reduce M_pos to find basis of nullspace (vectors v s.t. M_pos @ v = 0 mod 2)
    A_m = M_pos.copy()
    pivs = []
    r = 0
    for c_i in range(31):
        hits = np.flatnonzero(A_m[r:, c_i])
        if len(hits) == 0: continue
        p = r + hits[0]; A_m[[r, p]] = A_m[[p, r]]
        for rr in range(A_m.shape[0]):
            if rr != r and A_m[rr, c_i]: A_m[rr] ^= A_m[r]
        pivs.append(c_i); r += 1
    free_cols = [c_i for c_i in range(31) if c_i not in pivs]
    null_vecs = []
    null_masks_neg = []
    X_neg = np.column_stack([c[y_a1 == 0] for c in X_a1])  # 192 x 31
    for fc in free_cols:
        v = np.zeros(31, dtype=np.int64); v[fc] = 1
        for row_i, pc in enumerate(pivs):
            if A_m[row_i, fc]: v[pc] = 1
        assert not np.any((M_pos @ v) & 1)
        null_vecs.append(v)
        # On neg rows, (1 ^ (X_neg @ v)) == 1 means false positive surviving!
        surv = 1 ^ ((X_neg @ v) & 1)
        null_masks_neg.append(pack_bits(surv))
    # Search for smallest number of affine annihilators whose product kills ALL 192 negatives!
    rng = random.Random(42)
    n_null = len(null_vecs)
    # Sample 4096 random annihilators and pick the sparsest (fewest surviving negatives)
    pool = []
    for _ in range(8192):
        cm = rng.randrange(1, 1 << n_null)
        # compute surv mask on 192 negs: XOR of basis annihilators on negs, then flip?
        # Wait: basis vector v has L_v = 0 on pos. Sum of basis vectors has L = 0 on pos, so surv = ~L_neg!
        # Let ann_neg[k] = (X_neg @ null_vecs[k]) & 1
        pass
    ann_neg = [pack_bits((X_neg @ v) & 1) for v in null_vecs]
    all192 = (1 << 192) - 1
    cands = []
    for _ in range(16384):
        cm = rng.randrange(1, 1 << n_null)
        m = 0
        t = cm
        while t:
            lb = t & -t; m ^= ann_neg[lb.bit_length() - 1]; t ^= lb
        surv = all192 ^ m
        cands.append((surv.bit_count(), surv, cm))
    cands.sort(key=lambda z: z[0])
    print(f"  a=1 (204 rows, 12 pos, 192 neg): nullspace dim={n_null}, best single affine surv={cands[0][0]}/192")
    # Try pairs and triples of top 300!
    top = cands[:300]
    best2 = (999, None); best3 = (999, None)
    for i in range(len(top)):
        s1 = top[i][1]
        for j in range(i + 1, len(top)):
            s2 = s1 & top[j][1]
            c2 = s2.bit_count()
            if c2 < best2[0]: best2 = (c2, (top[i][2], top[j][2]))
            if c2 <= 30:
                for k_i in range(j + 1, min(len(top), 120)):
                    c3 = (s2 & top[k_i][1]).bit_count()
                    if c3 < best3[0]: best3 = (c3, (top[i][2], top[j][2], top[k_i][2]))
                    if c3 == 0: break
            if best3[0] == 0: break
        if best3[0] == 0: break
    print(f"    best 2-affine product surv={best2[0]}/192, best 3-affine product surv={best3[0]}/192")
    # If 2-affine leaves c2 <= 25 negatives, can a 3rd affine annihilator ALWAYS kill the remaining c2 negatives?
    # Check exact GF(2) solve for 3rd annihilator on top 50 pairs!
    found_3aff = False
    for i in range(60):
        for j in range(i + 1, 60):
            s2 = top[i][1] & top[j][1]
            if s2.bit_count() <= 19:
                # We need a linear combination of ann_neg that is 1 on EVERY bit of s2!
                rem_cols = [a & s2 for a in ann_neg]
                sol3 = gf2_solve(rem_cols, s2)
                if sol3 is not None:
                    print(f"    EXACT 3-AFFINE ANNIHILATOR FOUND FOR k=9 ON a=1!! (pair left {s2.bit_count()} negs -> 0 negs, cost = ONLY 2-3 T!)")
                    found_3aff = True; break
        if found_3aff: break

    # --- 2B. a=0: {k=6, 8} (819 rows: 51 pos, 768 neg) ---
    idx0 = np.flatnonzero((k1_r == 6) | (k1_r == 8))
    y_a0 = (k1_r[idx0] == 8).astype(np.int64)
    X_a0 = [np.ones(len(idx0), dtype=np.int64)] + [s[idx0] for s in sig30]
    pk_a0 = [pack_bits(c) for c in X_a0]
    pos_mask = pack_bits(y_a0)
    neg_mask = ((1 << len(idx0)) - 1) ^ pos_mask
    # Test rank-1 quadratic filter q1 = 1 ^ (A & B) that equals 1 on ALL 51 pos (so A & B = 0 on pos)!
    # How? Pick random affine A; compute pos1 = pos_mask & A (rows of pos where A=1).
    # If |pos1| < 31, solve B = 0 on pos1 (nullspace of X_a0 on pos1)!
    # Then on ALL 51 pos, A & B = 0, so q1 = 1 ^ (A & B) = 1 on ALL 51 pos!
    # Minimize surviving negatives |neg_mask & ~(A & B)|!
    best_q1 = (999, None)
    q1_pool = []
    for trial in range(4000):
        ma = rng.randrange(1, 1 << 31)
        A_v = 0
        t = ma
        while t:
            lb = t & -t; A_v ^= pk_a0[lb.bit_length() - 1]; t ^= lb
        pos1 = pos_mask & A_v
        w_p1 = pos1.bit_count()
        if w_p1 == 0 or w_p1 >= 30: continue
        # Find nullspace of X_a0 restricted to pos1
        cols_p1 = [c & pos1 for c in pk_a0]
        # Gaussian elimination to find null vectors
        basis = {}; nulls = []
        for j, w in enumerate(cols_p1):
            m = 1 << j
            while w:
                p = w.bit_length() - 1
                if p not in basis:
                    basis[p] = (w, m); break
                a, b = basis[p]; w ^= a; m ^= b
            else:
                nulls.append(m)
        if not nulls: continue
        # Try 4 random combinations of nulls for B
        for _ in range(4):
            cm = rng.randrange(1, 1 << len(nulls))
            mb = 0; t = cm
            while t:
                lb = t & -t; mb ^= nulls[lb.bit_length() - 1]; t ^= lb
            B_v = 0; t = mb
            while t:
                lb = t & -t; B_v ^= pk_a0[lb.bit_length() - 1]; t ^= lb
            assert (pos_mask & A_v & B_v) == 0
            surv_neg = (neg_mask & ~(A_v & B_v)).bit_count()
            if surv_neg < best_q1[0]:
                best_q1 = (surv_neg, (w_p1, ma, mb))
            if surv_neg <= 520:
                q1_pool.append((surv_neg, neg_mask & ~(A_v & B_v), ma, mb))
    q1_pool.sort(key=lambda z: z[0])
    print(f"  a=0 (819 rows, 51 pos, 768 neg): best rank-1 q1=1^(A&B) leaves {best_q1[0]}/768 negs (|pos1|={best_q1[1][0] if best_q1[1] else None})")
    # Check intersection of TWO rank-1 filters q1 & q2!
    if len(q1_pool) >= 2:
        topq = q1_pool[:200]
        best_2q = 999
        for i in range(len(topq)):
            for j in range(i + 1, len(topq)):
                c = (topq[i][1] & topq[j][1]).bit_count()
                if c < best_2q: best_2q = c
        print(f"    intersection of 2 rank-1 filters q1 & q2: best leaves {best_2q}/768 negs (total surv ~ {best_2q+51})")
        # And 3 rank-1 filters!
        best_3q = 999
        for i in range(min(40, len(topq))):
            for j in range(i + 1, min(40, len(topq))):
                s2 = topq[i][1] & topq[j][1]
                if s2.bit_count() > 260: continue
                for k_i in range(j + 1, min(100, len(topq))):
                    c = (s2 & topq[k_i][1]).bit_count()
                    if c < best_3q: best_3q = c
        print(f"    intersection of 3 rank-1 filters q1 & q2 & q3: best leaves {best_3q}/768 negs (total surv ~ {best_3q+51})")

    # --- 2C. COMPARE: PRE-DIV2 classifier for k=8 ONLY (51 pos vs 204 neg on x=1..255) using D+v+c2..c4! ---
    print("\n=== 3. ARCHITECTURE I PRE-DIV2 CLASSIFIER PROBE (k=8 ONLY: 51 pos vs 204 neg on D+v+c2..c4) ===")
    # Use key12's pre-DIV2 signals (k7:D0, k8:D0^1, k9:D3) just to measure classifier complexity of 51 pos vs 204 neg!
    x255 = np.arange(1, 256, dtype=np.int64)
    D_arch1 = np.where(k1_r[:255] == 9, D3[:255], np.where(k1_r[:255] == 8, D0[:255] ^ 1, D0[:255]))
    v255 = q1_in[:255] - 128
    pre_bits = [(D_arch1 >> j) & 1 for j in range(18)] + [(v255 >> j) & 1 for j in range(7)]
    from scale import low_carries
    pre_bits = pre_bits + low_carries(pre_bits)  # 28 bits!
    X_pre = [np.ones(255, dtype=np.int64)] + pre_bits
    pk_pre = [pack_bits(c) for c in X_pre]
    p8 = pack_bits((k1_r[:255] == 8).astype(np.int64))
    n8 = ((1 << 255) - 1) ^ p8
    best_p1 = (999, None); p1_pool = []
    for trial in range(4000):
        ma = rng.randrange(1, 1 << 29)
        A_v = 0; t = ma
        while t: lb = t & -t; A_v ^= pk_pre[lb.bit_length() - 1]; t ^= lb
        pos1 = p8 & A_v; w_p1 = pos1.bit_count()
        if w_p1 == 0 or w_p1 >= 28: continue
        cols_p1 = [c & pos1 for c in pk_pre]
        basis = {}; nulls = []
        for j, w in enumerate(cols_p1):
            m = 1 << j
            while w:
                p = w.bit_length() - 1
                if p not in basis: basis[p] = (w, m); break
                a, b = basis[p]; w ^= a; m ^= b
            else: nulls.append(m)
        if not nulls: continue
        for _ in range(4):
            cm = rng.randrange(1, 1 << len(nulls))
            mb = 0; t = cm
            while t: lb = t & -t; mb ^= nulls[lb.bit_length() - 1]; t ^= lb
            B_v = 0; t = mb
            while t: lb = t & -t; B_v ^= pk_pre[lb.bit_length() - 1]; t ^= lb
            surv_neg = (n8 & ~(A_v & B_v)).bit_count()
            if surv_neg < best_p1[0]: best_p1 = (surv_neg, (w_p1, ma, mb))
            if surv_neg <= 90: p1_pool.append((surv_neg, n8 & ~(A_v & B_v), ma, mb))
    print(f"  Arch I PRE-DIV2 k=8 (51 pos, 204 neg, 28 bits): best rank-1 q1=1^(A&B) leaves {best_p1[0]}/204 negs (total surv ~ {best_p1[0]+51})")


def main():
    coef = fit()
    h_cor = correction()
    test_j6_dontcare(coef, h_cor)
    test_end_classifiers(coef, h_cor)


if __name__ == "__main__":
    main()
