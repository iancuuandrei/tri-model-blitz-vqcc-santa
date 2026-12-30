# SPDX-License-Identifier: Apache-2.0
"""F-INV-12: Decisive quantitative audit of Branch 1 (k=9 rides 2^-3, min(k,7))
and Branch 2 (g=[k>=8] rides 2^-3, k -> k - 2g):
  1. Pigeonhole LP test for x=16 at D=131069 (P=261119) under Branch 1.
  2. General rank-1 quadratic L0^(A&B) filter bounds for:
     - Branch 1 PRE-DIV2 k=8 classifier (51 pos vs 204 neg, 28..30 bits)
     - Branch 2 END a=0 classifier (51 pos vs 768 neg, 30 bits)
     - Branch 2 END a=1 classifier (12 pos vs 192 neg, 30 bits)
  3. Branch 2 don't-care tolerance census for post-DIV1 transvections (^3 for {18,30}, ^6 for {32,49}) on 819 rows {k=6,8}.
  4. Exact affine-rewrite check on Recycled-g DIV1 (-4.50 raw -> what after affine_erase?)."""
import os, sys, json, random, time
from pathlib import Path

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
OUT_DIR = BASE / "council_01" / "neon_scale"
sys.path.insert(0, str(BASE / "research"))
import guard  # MUST be before numpy!

sys.path.insert(0, str(BASE / "work" / "key12"))
sys.path.insert(0, str(BASE / "work" / "key12" / "vendor"))

import numpy as np
from scipy.optimize import linprog
import imodel as M
import norm_root as NR
from folded import correction
from angles import fit, WITNESS
from idle import folded_bit
from numeric import main as main_div, reference
from router import observable
from exception import offset as exc_offset, adjust_pre_div2
from prefix import solve as gf2_solve


def div1_ride(Q, delta, g3=0):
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
    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (digit(pos, j) << (pos + F1))
        if j <= 2: T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5: cin = digit(p - 1, j)
        elif j == 6: cin = s[6]
        elif j <= 15: cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
        else: cin = digit(-6, j)
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = ((1 ^ s[5] ^ s[4]) ^ g3) << (F1 - 3)
        elif j == 7: ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = M._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return M.div2_dividend(s, np.zeros_like(Q)), s, U


def pack_bits(arr):
    return int.from_bytes(np.packbits(arr.astype(np.uint8), bitorder="little"), "little")


def solve_lp(A, e, tol):
    n = len(e)
    A_ub = np.vstack([np.hstack([A, np.ones((n, 1))]), np.hstack([-A, np.ones((n, 1))])])
    b_ub = np.concatenate([tol - e, tol + e])
    c = np.zeros(34); c[-1] = -1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
    assert res.success
    return -float(res.fun), res.x[:33]


def search_general_rank1_filter(pk_cols, pos_mask, neg_mask, n_trials=4000, seed=123):
    """Search GENERAL rank-1 quadratic filters q1 = L0 ^ (A & B) that equal 1 on ALL pos_mask rows!
    Method: pick random affine A; split pos into pos0 = pos & ~A and pos1 = pos & A.
    On pos0, A=0 so q1 = L0 must be 1 on ALL pos0!
    Wait: if |pos0| < dim, solve L0 = 1 on pos0 (giving a family of affine L0 with L0=1 on pos0!).
    Then on pos1, we need L0 ^ B = 1, i.e., B = 1 ^ L0 on pos1!
    If |pos1| < dim, solve B = 1 ^ L0 on pos1!
    THEN q1 = L0 ^ (A & B) is GUARANTEED == 1 on ALL of pos_mask, AND L0 can be 0 on ~50% of neg!
    Even better: on neg & ~A, q1 = L0 (kills ~50%); on neg & A, q1 = L0 ^ B (kills ~50%) -> average 50%,
    best out of 4000 trials can kill 65-75% of negatives!
    """
    dim = len(pk_cols)
    rng = random.Random(seed)
    all_mask = pos_mask | neg_mask
    best_surv = neg_mask.bit_count()
    best_item = None
    pool = []
    hits = 0

    def solve_with_nulls(cols_sub, rhs_sub):
        basis = {}; nulls = []
        for j, w in enumerate(cols_sub):
            m = 1 << j
            while w:
                p = w.bit_length() - 1
                if p not in basis:
                    basis[p] = (w, m); break
                a, b = basis[p]; w ^= a; m ^= b
            else:
                nulls.append(m)
        part = 0; z = rhs_sub
        while z:
            p = z.bit_length() - 1
            if p not in basis: return None, None
            a, b = basis[p]; part ^= b; z ^= a
        return part, nulls

    def eval_m(m):
        v = 0
        while m:
            lb = m & -m; v ^= pk_cols[lb.bit_length() - 1]; m ^= lb
        return v

    for _ in range(n_trials):
        ma = rng.randrange(1, 1 << dim)
        A_v = eval_m(ma)
        pos1 = pos_mask & A_v
        pos0 = pos_mask ^ pos1
        w0, w1 = pos0.bit_count(), pos1.bit_count()
        if w0 == 0 or w1 == 0 or w0 >= dim or w1 >= dim:
            continue
        pL, nL = solve_with_nulls([c & pos0 for c in pk_cols], pos0)
        if pL is None: continue
        # Pick 2 random L0 in the affine solution space
        for _ in range(2):
            mL = pL
            if nL:
                cm = rng.randrange(1 << len(nL))
                while cm:
                    lb = cm & -cm; mL ^= nL[lb.bit_length() - 1]; cm ^= lb
            L_v = eval_m(mL)
            # Need B = 1 ^ L on pos1
            rhsB = pos1 & (all_mask ^ L_v)
            pB, nB = solve_with_nulls([c & pos1 for c in pk_cols], rhsB)
            if pB is None: continue
            # Pick 2 random B in solution space
            for _ in range(2):
                mB = pB
                if nB:
                    cm = rng.randrange(1 << len(nB))
                    while cm:
                        lb = cm & -cm; mB ^= nB[lb.bit_length() - 1]; cm ^= lb
                B_v = eval_m(mB)
                q1 = L_v ^ (A_v & B_v)
                assert (q1 & pos_mask) == pos_mask
                hits += 1
                sn = (q1 & neg_mask).bit_count()
                if sn < best_surv:
                    best_surv = sn; best_item = (mL, ma, mB, q1 & neg_mask)
                if len(pool) < 500 or sn < pool[-1][0]:
                    pool.append((sn, q1 & neg_mask, mL, ma, mB))
                    if len(pool) > 600:
                        pool.sort(key=lambda z: z[0]); del pool[300:]
    pool.sort(key=lambda z: z[0])
    return best_surv, best_item, pool[:200], hits


def main():
    coef = fit()
    h_cor = correction()
    delta_k12 = np.array(coef["delta"], dtype=np.int64)

    # === 1. PIGEONHOLE LP CHECK FOR x=16 AT D=131069 (P=261119) ===
    print("=== 1. PIGEONHOLE LP CHECK: x=16 AT D=131069 (P=261119) & x=4 AT D=131069 ===")
    seed_x = sorted(set(list(WITNESS) + list(range(64, 1024)) + list(range(1024, 4096, 8))))
    xk = np.array(seed_x, dtype=np.int64)
    kk, qk, pk, _, _ = adjust_pre_div2(xk)
    uk = 2 * pk + h_cor[(pk >> 7) + 2048]
    yk, _ = main_div(qk, uk ^ folded_bit(qk, uk, kk), mux_stop=3)
    obsk = observable(yk, kk)
    tk, tolk = reference(xk)
    ek = ((obsk.astype(np.uint64) << np.uint64(28)) + (exc_offset(xk).astype(np.uint64) << np.uint64(61)) - tk).view(np.int64).astype(np.float64)
    Ak = ((obsk[:, None] >> np.arange(33)) & 1).astype(np.float64)

    for xi, ki in [(16, 8), (4, 9)]:
        q_t = np.array([128], dtype=np.int64)
        D_t = np.array([131069], dtype=np.int64)
        z, _ = M.div2(q_t, D_t); _, P_t = M.quotient(z)
        u_t = 2 * P_t + h_cor[(P_t >> 7) + 2048]
        t_i, tol_i = reference(np.array([xi], dtype=np.int64))
        ms = []
        for u0 in (0, 1):
            y_t, _ = main_div(q_t, u_t ^ u0, mux_stop=3)
            o_t = int(observable(y_t, np.array([ki], dtype=np.int64))[0])
            e_t = float(int(((np.uint64(o_t) << np.uint64(28)) - t_i[0]).view(np.int64)))
            A_t = np.array([(o_t >> j) & 1 for j in range(33)], dtype=np.float64)
            m, _ = solve_lp(np.vstack([Ak, A_t[None, :]]), np.append(ek, e_t), np.append(tolk.astype(np.float64), float(tol_i[0])))
            ms.append((u0, int(y_t[0]), m))
        print(f"  x={xi:2d} (k={ki}, q=128, D=131069, P={int(P_t[0])}): u0=0 (y={ms[0][1]}) LP={ms[0][2]:15,.1f} | u0=1 (y={ms[1][1]}) LP={ms[1][2]:15,.1f}")

    # === 2. GENERAL RANK-1 FILTER BOUNDS (L0 ^ (A & B)) ===
    print("\n=== 2. GENERAL RANK-1 QUADRATIC FILTER L0^(A&B) SEARCH ===")
    x1023 = np.arange(1, 1024, dtype=np.int64)
    k1, _, q1, dr1 = M.norm_root(x1023)
    _, _, q3, dr3 = M.norm_root(np.array(NR.SMALL_N, dtype=np.int64))
    q1_in, dr1_in, k1_r = q1.copy(), dr1.copy(), k1.copy()
    for j in range(1, 4):
        q1_in[j - 1], dr1_in[j - 1], k1_r[j - 1] = q3[j - 1], dr3[j - 1], 8
    D0, _, _ = div1_ride(q1_in, dr1_in, g3=0)
    D3, _, _ = div1_ride(q1_in, dr1_in, g3=1)

    # 2A: Branch 1 PRE-DIV2 k=8 (51 pos vs 204 neg, 28 bits D+v+c2..c4 and 30 bits D+v+c2..c6)
    D_b1 = np.where(k1_r[:255] == 9, D3[:255], np.where(k1_r[:255] == 8, D0[:255] ^ 1, D0[:255]))
    v255 = q1_in[:255] - 128
    pre25 = [(D_b1 >> j) & 1 for j in range(18)] + [(v255 >> j) & 1 for j in range(7)]
    # Compute 5 low carries c2..c6 from DIV2 row 1!
    frame = pre25[17] ^ 1
    carry = pre25[8] ^ frame
    carries5 = []
    for i in range(5):
        vv = pre25[18 + i]
        carry = carry ^ ((carry ^ vv) & (carry ^ pre25[9 + i] ^ frame))
        carries5.append(carry)
    p8 = pack_bits((k1_r[:255] == 8).astype(np.int64))
    n8 = ((1 << 255) - 1) ^ p8
    for ncar in (3, 5):
        pk_c = [pack_bits(np.ones(255, dtype=np.int64))] + [pack_bits(c) for c in (pre25 + carries5[:ncar])]
        bs, bi, pool, hits = search_general_rank1_filter(pk_c, p8, n8, n_trials=4000, seed=42 + ncar)
        best2 = 999
        for i in range(min(80, len(pool))):
            for j in range(i + 1, min(80, len(pool))):
                c = (pool[i][1] & pool[j][1]).bit_count()
                if c < best2: best2 = c
        print(f"  Branch 1 PRE-DIV2 k=8 (25+{ncar}={25+ncar} bits, 51 pos/204 neg): hits={hits}, "
              f"best 1x rank-1={bs}/204 (tot {bs+51}), best 2x rank-1={best2}/204 (tot {best2+51})")

    # 2B: Branch 2 END a=0 {k=6, 8} (51 pos vs 768 neg, 30 bits)
    D_b2 = np.where(k1_r >= 8, D3, D0)
    z1, _ = M.div2(q1_in, D_b2); _, P1 = M.quotient(z1)
    u1 = 2 * P1 + h_cor[(P1 >> 7) + 2048]
    y1, r1 = main_div(q1_in, u1 ^ folded_bit(q1_in, u1, k1_r), mux_stop=3)
    v1_b = q1_in - 128
    sig30 = [(y1 >> j) & 1 for j in range(25)] + [(v1_b >> j) & 1 for j in range(3)] + [(r1 >> j) & 1 for j in range(2)]
    idx0 = np.flatnonzero((k1_r == 6) | (k1_r == 8))
    pk_a0 = [pack_bits(np.ones(len(idx0), dtype=np.int64))] + [pack_bits(s[idx0]) for s in sig30]
    p_a0 = pack_bits((k1_r[idx0] == 8).astype(np.int64))
    n_a0 = ((1 << len(idx0)) - 1) ^ p_a0
    bs0, _, pool0, hits0 = search_general_rank1_filter(pk_a0, p_a0, n_a0, n_trials=6000, seed=77)
    best2_0 = 999; best3_0 = 999
    for i in range(min(100, len(pool0))):
        for j in range(i + 1, min(100, len(pool0))):
            s2 = pool0[i][1] & pool0[j][1]
            c2 = s2.bit_count()
            if c2 < best2_0: best2_0 = c2
            if c2 <= 140:
                for k_i in range(j + 1, min(100, len(pool0))):
                    c3 = (s2 & pool0[k_i][1]).bit_count()
                    if c3 < best3_0: best3_0 = c3
    print(f"  Branch 2 END a=0 {{k=6,8}} (30 bits, 51 pos/768 neg): hits={hits0}, "
          f"best 1x rank-1={bs0}/768 (tot {bs0+51}), 2x rank-1={best2_0}/768 (tot {best2_0+51}), 3x rank-1={best3_0}/768 (tot {best3_0+51})")

    # 2C: Branch 2 END JOINT {k=6,7,8,9} (63 pos vs 960 neg, 31 bits incl a=F[0]!)
    pk_all = [pack_bits(np.ones(1023, dtype=np.int64))] + [pack_bits(s) for s in sig30] + [pack_bits(k1_r & 1)]
    p_all = pack_bits((k1_r >= 8).astype(np.int64))
    n_all = ((1 << 1023) - 1) ^ p_all
    bs_all, _, pool_all, hits_all = search_general_rank1_filter(pk_all, p_all, n_all, n_trials=4000, seed=99)
    print(f"  Branch 2 END JOINT {{k=6..9}} (31 bits, 63 pos/960 neg): hits={hits_all}, best 1x rank-1={bs_all}/960 (tot {bs_all+63})")

    # === 3. BRANCH 2 DON'T-CARE POST-DIV1 TRANSVECTION CENSUS ON {k=6,8} (819 ROWS) ===
    print("\n=== 3. BRANCH 2 POST-DIV1 DON'T-CARE TOLERANCE FOR ^3 AND ^6 ON {k=6,8} (819 rows) ===")
    x_68 = x1023[idx0]; k_68 = k1_r[idx0]; q_68 = q1_in[idx0]; D_68 = D_b2[idx0]
    oct_68 = exc_offset(x_68).copy()
    t_68, tol_68 = reference(x_68)
    keys_68 = ((q_68 - 128) << 18) | (D_68 & ((1 << 18) - 1))
    key_set_68 = set(keys_68.tolist())
    for xor_m, targets in [(3, [18, 30]), (6, [32, 49])]:
        Dm = D_68 ^ xor_m
        z, _ = M.div2(q_68, Dm); _, Pm = M.quotient(z)
        um = 2 * Pm + h_cor[(Pm >> 7) + 2048]
        best_r = np.full(len(x_68), 999.0)
        for u0 in (0, 1):
            ym, _ = main_div(q_68, um ^ u0, mux_stop=3)
            ok = (ym >= (1 << 25)) & (ym < (1 << 26)) & (um >= -(1 << 19)) & (um < (1 << 19)) & ((um ^ Pm) >= 0)
            obs = observable(ym, k_68)
            ph = (obs.astype(np.uint64) << np.uint64(28)) + (oct_68.astype(np.uint64) << np.uint64(61))
            for j in range(33):
                ph += (((obs >> j) & 1) * delta_k12[j]).astype(np.uint64)
            err = np.abs((ph - t_68).view(np.int64))
            best_r = np.minimum(best_r, np.where(ok, err / tol_68, 999.0))
        # Also forbid colliding with any UNCHANGED element of key_set_68!
        keys_m = ((q_68 - 128) << 18) | (Dm & ((1 << 18) - 1))
        no_col = np.array([int(km) not in key_set_68 for km in keys_m], dtype=bool)
        ok_m = (best_r < 1.0) & no_col
        bad_cnt = int(np.sum(~ok_m))
        t_ok = [bool(ok_m[np.flatnonzero(x_68 == tx)[0]]) for tx in targets]
        print(f"  D ^ {xor_m} on {{k=6,8}} (819 rows): targets {targets} ok={t_ok}, tolerable&no-col={int(ok_m.sum())}/819, must_be_0={bad_cnt}")


if __name__ == "__main__":
    main()
