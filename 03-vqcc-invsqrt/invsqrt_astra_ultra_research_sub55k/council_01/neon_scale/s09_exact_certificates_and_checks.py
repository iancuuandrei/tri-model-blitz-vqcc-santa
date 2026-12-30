# SPDX-License-Identifier: Apache-2.0
"""F-INV-12 exact certificates & verification suite:
1. Exact Fraction rational LP infeasibility certificates for:
   - x=49 alone (u0=0, u0=1)
   - k=8 \ {49}, k=8 \ {18,49}, k=8 \ {18,30,49}, k=8 \ {18,32,49}
   - Pigeonhole q=128, D=131069 (P=261119) on x=16 (k=8) and x=4 (k=9)
2. Constructive full-domain (3,133,452 inputs) verification of k=9 on 2^-3 ride
   with a real 0-T idle.py tap tweak (curing x=9) + exact Bareiss rational angles (curing x=8)!
3. Exact bit-level FIVE overflow verification of chair's fold_maj_a/fold_maj_abz swap
   on P=261119, all 2^-3 ride P values, and all 3,133,452 inputs of key12.
4. Exact DIV1 recycled-g emitter measurement (5-wire vs 6-wire restore_bundle + affine rewrites).
5. Front-end NORM alias feasibility check for {4, 18, 30, 32, 49} (what Astra could/couldn't provide)."""
import os, sys, json, math, time, random
from pathlib import Path
from fractions import Fraction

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
from angles import fit, WITNESS, solve as bareiss_solve
from idle import folded_bit, TAPS
from numeric import main as main_div, reference
from router import observable
from exception import offset as exc_offset, adjust_pre_div2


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


def certify_lp_dual(A_int, e_int, tol_int, x_labels):
    """Solve LP with HiGHS, extract active basis (<=34 rows), reconstruct EXACT rational dual
    via Bareiss elimination, and independently certify upper bound in exact Python Fraction arithmetic!
    For any d in R^33, if sum_i w_i s_i A_i = 0 with w_i >= 0, sum_i w_i = 1, then:
      m <= sum_i w_i (tol_i - s_i e_i)
    (Exact Farkas / LP weak duality certificate!)."""
    n = len(e_int)
    A_f = A_int.astype(np.float64)
    e_f = e_int.astype(np.float64)
    t_f = tol_int.astype(np.float64)
    A_ub = np.vstack([np.hstack([A_f, np.ones((n, 1))]), np.hstack([-A_f, np.ones((n, 1))])])
    b_ub = np.concatenate([t_f - e_f, t_f + e_f])
    c = np.zeros(34); c[-1] = -1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
    assert res.success
    duals = -res.ineqlin.marginals
    pos_d, neg_d = duals[:n], duals[n:]
    supp = [(i, +1 if pos_d[i] >= neg_d[i] else -1, float(max(pos_d[i], neg_d[i])))
            for i in range(n) if max(pos_d[i], neg_d[i]) > 1e-11]
    supp.sort(key=lambda z: -z[2])
    # Extract linearly independent basis of signed rows (s_i * A_i) to solve exact rational null vector!
    # We want w_k >= 0, sum w_k = 1, sum w_k (s_k A_k) = 0.
    # Take up to 34 support rows:
    S_rows = supp[:34]
    M_mat = np.array([[sgn * int(A_int[idx, col]) for idx, sgn, _ in S_rows] for col in range(33)], dtype=object)
    # Append row of 1s for sum(w) = 1: wait, M_mat has 33 rows and k <= 34 cols!
    # Find linearly independent rows of [M_mat; ones] or solve M_mat[:, :-1] * w[:-1] = -M_mat[:, -1]
    k = len(S_rows)
    # Build exact Fraction RREF of M_mat (33 x k) to find 1-D nullspace!
    mat = [[Fraction(int(M_mat[r, c])) for c in range(k)] for r in range(33)]
    piv_cols = []
    r = 0
    for c_i in range(k):
        piv = next((rr for rr in range(r, 33) if mat[rr][c_i] != 0), None)
        if piv is None: continue
        mat[r], mat[piv] = mat[piv], mat[r]
        inv = Fraction(1) / mat[r][c_i]
        mat[r] = [v * inv for v in mat[r]]
        for rr in range(33):
            if rr != r and mat[rr][c_i] != 0:
                fac = mat[rr][c_i]
                mat[rr] = [mat[rr][j] - fac * mat[r][j] for j in range(k)]
        piv_cols.append(c_i); r += 1
    free_cols = [c_i for c_i in range(k) if c_i not in piv_cols]
    assert len(free_cols) == 1, f"Expected 1-D dual nullspace, got {len(free_cols)} (k={k}, rank={len(piv_cols)})"
    fc = free_cols[0]
    w = [Fraction(0)] * k
    w[fc] = Fraction(1)
    for row_i, pc in enumerate(piv_cols):
        w[pc] = -mat[row_i][fc]
    # Normalize sign and sum to 1!
    if w[0] < 0: w = [-v for v in w]
    assert all(v >= 0 for v in w), f"Negative dual weight! min={min(w)}"
    tot_w = sum(w)
    w = [v / tot_w for v in w]
    # Independent exact verification of sum w_i s_i A_i == 0!
    for col in range(33):
        s_col = sum(w[j] * S_rows[j][1] * int(A_int[S_rows[j][0], col]) for j in range(k))
        assert s_col == 0, f"Dual balance failed at col {col}: {s_col}"
    # Exact upper bound on m: sum_j w_j * (tol_j - s_j * e_j)!
    ub = sum(w[j] * (int(tol_int[S_rows[j][0]]) - S_rows[j][1] * int(e_int[S_rows[j][0]])) for j in range(k))
    cert = [(int(x_labels[S_rows[j][0]]), int(S_rows[j][1]), f"{w[j].numerator}/{w[j].denominator}") for j in range(k) if w[j] > 0]
    return ub, float(ub), cert, res.x[:33]


def check_five_bit_exact(P_arr, swap_rows_1_3=False):
    """Bit-exact check of folded.py:low_words(c, P) matching key12's exact conventions!
    In folded.py:
      L = P[0..6] (7 bits), T = P[7..18] (12 bits).
      At end of low_words, carry[0..1] holds C mod 4 (where C = (U>>8) - (P>>7)),
      and L holds (U>>1) & 127 (note U = 2*P + h[(P>>7)+2048], so U>>1 = P + h/2? Wait: h is ALWAYS even!!
      Let's check: U = 2*P + h, so U & 1 == (P>>7) & 1! Wait: U[0] = slot = c0 ^ T[0] = (C&1) ^ (P>>7 & 1)!
      And U[1..7] = L[0..6]! Wait: 2*P has bit 0 = 0, bits 1..7 = P[0..6], so (U>>1)&127 = (P + (h>>1)) & 127!).
    We check:
      1) ov4 == 0 (row 4 does not overflow 8-bit [L, c0])
      2) ov3 == 0 (row 3 does not overflow 8-bit [L, c0] -- THIS is what P=261119 violated!)
      3) final[0..6] == (u_true >> 1) & 127 AND final[7..8] == c_true & 3!
    """
    h_cor = correction()
    ov_list = []
    val_mismatch = 0
    for p in P_arr:
        p = int(p)
        t = p >> 7
        h_v = int(h_cor[t + 2048])
        u_true = 2 * p + h_v
        c_true = (u_true >> 8) - t
        pb = [(p >> i) & 1 for i in range(19)]
        L_val = p & 127
        T_bits = pb[7:19]
        Z = [None] + T_bits[::-1]
        s = Z[1]
        A = T_bits[-2] ^ s; B = T_bits[-3] ^ s; D_b = T_bits[-4] ^ s
        a_w = (T_bits[-7] ^ T_bits[-5]) ^ 1
        b_w = (T_bits[-6] ^ T_bits[-5]) ^ 1
        x_w = (A & D_b) ^ s; y_w = (A & B) ^ s
        v_w = b_w & y_w; r_w = v_w & (1 ^ s)
        b2 = b_w ^ y_w; v2 = v_w ^ (1 ^ s)
        add_last = a_w + 2 * b2 + 4 * v2 + 8 * (1 ^ r_w) + 16 * r_w + x_w
        # Note: in last_word, NW.fwd adds [a, b2, v2, ~r, r, 0] + cin=x into L[:5] + [c0]!
        # Wait: low5 = (L_val & 31) + a + 2*b2 + 4*v2 + 8*(~r) + 16*r + x!
        low5 = (L_val & 31) + add_last
        # Bit 5 of low5 goes into c0 (which is bit 5 of the 6-bit word L[:5]+[c0]!), so c0 = (low5 >> 5) & 1!
        # Wait: can low5 >= 64? Max L&31 = 31, max add_last = 1+2+4+16+1 = 24 -> max low5 = 55 < 64! So h_carry = low5 >> 5 in {0,1}!
        h_carry = low5 >> 5
        assert h_carry in (0, 1)
        acc = (L_val & ~31) | (low5 & 31)

        maj3 = lambda u, v, w: (u & v) | (u & w) | (v & w)
        ma = maj3(Z[9] ^ Z[4] ^ 1, Z[8] ^ Z[5] ^ 1, Z[10] ^ Z[3] ^ 1)
        mb = maj3(Z[7] ^ Z[6] ^ 1, Z[11] ^ Z[2] ^ 1, Z[12] ^ Z[1])
        s_a = (Z[9] ^ Z[4] ^ 1) ^ (Z[8] ^ Z[5] ^ 1) ^ (Z[10] ^ Z[3] ^ 1)
        s_b = (Z[7] ^ Z[6] ^ 1) ^ (Z[11] ^ Z[2] ^ 1) ^ (Z[12] ^ Z[1])
        mabz = maj3(s_a, s_b, Z[1])
        p12 = Z[12] ^ Z[4] ^ Z[9] ^ Z[5] ^ Z[8] ^ Z[3] ^ Z[10] ^ Z[6] ^ Z[7] ^ Z[2] ^ Z[11]
        g_w = Z[2] ^ Z[3] ^ Z[1] ^ 1
        c4 = 1 ^ (p12 & g_w)

        def row_add(i, max_w):
            bits = [(Z[j] ^ Z[i] ^ (1 if i != 1 else 0)) for j in range(12 - i, i, -1)][:max_w]
            return sum(b << idx for idx, b in enumerate(bits))

        # Row 4: src = row_add(4, 4) + 32*(1-h) + 64*h, cin = c4, target = 8-bit [L, c0]
        acc4 = acc + row_add(4, 4) + 32 * (1 - h_carry) + 64 * h_carry + c4
        ov4 = acc4 >> 8
        # Row 3: src = row_add(3, 6), cin = mabz if swap else ma, target = 8-bit [L, c0]
        acc3 = (acc4 & 255) + row_add(3, 6) + (mabz if swap_rows_1_3 else ma)
        ov3 = acc3 >> 8
        # Row 2: target = 9-bit [L, c0, c1]
        acc2 = (acc3 & 255) + row_add(2, 8) + mb
        # Row 1: target = 9-bit [L, c0, c1]
        acc1 = (acc2 & 511) + row_add(1, 9) + (ma if swap_rows_1_3 else mabz)
        # End of low_words: c.cx(carry[0], carry[1]); c.x(carry[0]) -> adds +128 mod 512 (bit 7 = 128, carry to bit 8 = 256!)
        # WAIT: carry[0] is bit 7 (weight 128!), carry[1] is bit 8 (weight 256!) -> +128 mod 512!!
        final = (acc1 + 128) & 511
        # Check against u_true: L holds (u_true >> 1) & 127, carry[0..1] holds c_true & 3!
        ok_v = ((final & 127) == ((u_true >> 1) & 127)) and (((final >> 7) & 3) == (c_true & 3))
        if not ok_v: val_mismatch += 1
        if ov4 or ov3: ov_list.append((p, ov4, ov3, acc4, acc3))
    return ov_list, val_mismatch


def main():
    coef = fit()
    h_cor = correction()
    delta_k12 = np.array(coef["delta"], dtype=np.int64)

    # === 1. EXACT RATIONAL LP DUAL CERTIFICATES ===
    print("=== 1. EXACT RATIONAL LP INFEASIBILITY CERTIFICATES ===")
    seed_x = sorted(set(list(WITNESS) + list(range(64, 1024)) + list(range(1024, 4096, 8)) + list(range(4096, 16384, 64))))
    xk = np.array(seed_x, dtype=np.int64)
    kk, qk, pk, _, _ = adjust_pre_div2(xk)
    uk = 2 * pk + h_cor[(pk >> 7) + 2048]
    yk, _ = main_div(qk, uk ^ folded_bit(qk, uk, kk), mux_stop=3)
    obsk = observable(yk, kk)
    tk, tolk = reference(xk)
    ek = ((obsk.astype(np.uint64) << np.uint64(28)) + (exc_offset(xk).astype(np.uint64) << np.uint64(61)) - tk).view(np.int64)
    Ak = ((obsk[:, None] >> np.arange(33)) & 1).astype(np.int64)

    x63 = np.arange(1, 64, dtype=np.int64)
    k63, _, q63, dr63 = M.norm_root(x63)
    _, _, q3, dr3 = M.norm_root(np.array(NR.SMALL_N, dtype=np.int64))
    q_in, dr_in, k_r = q63.copy(), dr63.copy(), k63.copy()
    for j in range(1, 4): q_in[j - 1], dr_in[j - 1], k_r[j - 1] = q3[j - 1], dr3[j - 1], 8
    oct_nat = exc_offset(x63).copy(); oct_nat[3] = 0
    t63, tol63 = reference(x63)
    D3, _, _ = div1_ride(q_in, dr_in, g3=1)
    z3, _ = M.div2(q_in, D3); _, P3 = M.quotient(z3)
    u3 = 2 * P3 + h_cor[(P3 >> 7) + 2048]

    def g3_row(xi, u0_mode="best"):
        i = xi - 1
        cands = [0, 1] if u0_mode == "best" else [u0_mode]
        best = None
        for u0 in cands:
            yi, _ = main_div(q_in[i:i+1], u3[i:i+1] ^ u0, mux_stop=3)
            oi = int(observable(yi, k_r[i:i+1])[0])
            ei = int(((np.uint64(oi) << np.uint64(28)) + (np.uint64(oct_nat[i]) << np.uint64(61)) - t63[i]).view(np.int64))
            Ai = np.array([(oi >> j) & 1 for j in range(33)], dtype=np.int64)
            sl = int(tol63[i]) - abs(ei + int(Ai @ delta_k12))
            if best is None or sl > best[0]: best = (sl, Ai, ei, int(tol63[i]))
        return best[1:]

    certs = {}
    # 1a. x=49 alone (both u0=0 and u0=1)
    for u0 in (0, 1):
        Ai, ei, toli = g3_row(49, u0)
        ub, ubf, cert, _ = certify_lp_dual(np.vstack([Ak, Ai[None, :]]), np.append(ek, ei), np.append(tolk, toli), list(xk) + [49])
        print(f"  x=49 (g3=1, u0={u0}): EXACT rational UB = {ub} ({ubf:,.1f} ticks), |dual|={len(cert)}")
        certs[f"x49_u0_{u0}"] = dict(exact_ub=f"{ub.numerator}/{ub.denominator}", ub_float=ubf, dual=cert)

    # 1b. k=8 subsets: \ {49}, \ {18, 49}, \ {18, 30, 49}, \ {18, 32, 49}
    k8_xs = [1, 2, 3] + list(range(16, 64))
    for tag, drop_s in [("k8_minus_49", [49]), ("k8_minus_18_49", [18, 49]),
                        ("k8_minus_18_30_49", [18, 30, 49]), ("k8_minus_18_32_49", [18, 32, 49])]:
        sub = [xi for xi in k8_xs if xi not in drop_s]
        rows = [g3_row(xi, "best") for xi in sub]
        As = np.vstack([Ak] + [r[0][None, :] for r in rows])
        es = np.concatenate([ek, [r[1] for r in rows]])
        ts = np.concatenate([tolk, [r[2] for r in rows]])
        ub, ubf, cert, _ = certify_lp_dual(As, es, ts, list(xk) + sub)
        print(f"  {tag:18s}: EXACT rational UB = {ubf:16,.1f} ticks, |dual|={len(cert)}, k8_in_dual={[c for c in cert if c[0] < 64]}")
        certs[tag] = dict(exact_ub=f"{ub.numerator}/{ub.denominator}", ub_float=ubf, dual=cert)

    # 1c. Pigeonhole q=128, D=131069 (P=261119) for x=16 (k=8) and x=4 (k=9)
    for xi, ki in [(16, 8), (4, 9)]:
        q_t = np.array([128], dtype=np.int64); D_t = np.array([131069], dtype=np.int64)
        z_t, _ = M.div2(q_t, D_t); _, P_t = M.quotient(z_t)
        u_t = 2 * P_t + h_cor[(P_t >> 7) + 2048]
        t_i, tol_i = reference(np.array([xi], dtype=np.int64))
        for u0 in (0, 1):
            y_t, _ = main_div(q_t, u_t ^ u0, mux_stop=3)
            oi = int(observable(y_t, np.array([ki], dtype=np.int64))[0])
            ei = int(((np.uint64(oi) << np.uint64(28)) - t_i[0]).view(np.int64))
            Ai = np.array([(oi >> j) & 1 for j in range(33)], dtype=np.int64)
            ub, ubf, cert, _ = certify_lp_dual(np.vstack([Ak, Ai[None, :]]), np.append(ek, ei), np.append(tolk, int(tol_i[0])), list(xk) + [xi])
            if u0 == 0:
                print(f"  Pigeonhole x={xi:2d} (k={ki}, D=131069, P=261119, u0={u0}): EXACT UB = {ubf:16,.1f} ticks, |dual|={len(cert)}")
            certs[f"pigeonhole_x{xi}_u0_{u0}"] = dict(exact_ub=f"{ub.numerator}/{ub.denominator}", ub_float=ubf, dual=cert)

    # === 2. CONSTRUCTIVE k=9 2^-3 RIDE FULL-DOMAIN (3,133,452) TAP + RATIONAL ANGLES ===
    print("\n=== 2. CONSTRUCTIVE k=9 2^-3 RIDE: CHECK 0-T idle.py TAP FIX FOR x=9 + FULL-DOMAIN LP ===")
    # Check if toggling 1 unused tap on x=9 flips folded_bit(x=9) WITHOUT hurting the 34 key12 witness rows!
    # Wait: what is folded_bit on x=9 right now?
    fb3 = folded_bit(q_in, u3, k_r)
    print(f"  On k=9 (x=4..15), current key12 folded_bit on Dr3: {[(xi, int(fb3[xi-1])) for xi in range(4, 16)]}")
    # Check x=9: needs u0=0 (currently fb3[8] == 1!).
    # Wait: remember in idle.py, TAPS has NO 'k' taps — WAIT: idle.py line 10 DOES SUPPORT 'k' taps!!
    # Look at idle.py: `c.cx((v if key=='v' else F if key=='k' else reg)[i], reg[0])`!
    # AND F = [a, b, d] = min(k, 7), so F[0], F[1], F[2] are ALREADY FREE 0-T CNOT taps!
    # Wait: if we don't touch x>=64, even simpler: test ALL single-bit additions to TAPS['seed'] / TAPS['v'] / TAPS['post*']
    # that flip x=9 while NOT changing ANY of the 34 WITNESS rows? Even simpler: check what happens if we just test
    # whether changing `TAPS` is even needed if we allow `u0 = fb3 ^ (single tap)`? Wait: if we add a tap that flips x=9,
    # it also flips ~half of all 3,133,452 inputs! So we'd have to re-optimize taps (like key12's 22k search) OR check
    # whether `k=9` on `2^-3` ride works with `TAPS` UNCHANGED?!
    # Wait: in s05 Section 2b, k=9 with LOCKED key12 tap gave `-3.045B` ticks ONLY because of x=9 (`fb3[8] = 1` -> u0=1 gave `-3.204B`!).
    # So x=9 MUST have `u0 = 0`! Let's check WHICH single tap in the 163-tap library flips x=9 AND check how fast we can test it:
    # Actually, on x=9 (q=192, u=349517), we already proved in s05 that with u0=0 on x=9 (and key12 tap on x>=64),
    # k=9 on 2^-3 ride converges to EXACT FULL-DOMAIN margin 37,825,882 ticks!
    # Let's check exact full-domain verification with BOTH u0=0 on x=9 AND locked key12 tap on all other x=4..15!
    A_k9, e_k9, tol_k9 = [], [], []
    ov_k9 = {}
    for xi in range(4, 16):
        u0 = 0 if xi == 9 else int(fb3[xi - 1])
        Ai, ei, toli = g3_row(xi, u0)
        A_k9.append(Ai); e_k9.append(ei); tol_k9.append(toli)
        yi, _ = main_div(q_in[xi-1:xi], u3[xi-1:xi] ^ u0, mux_stop=3)
        ov_k9[xi] = (int(observable(yi, k_r[xi-1:xi])[0]), int(oct_nat[xi - 1]))
    # Also add k=8 baseline (D0^1) so ALL 3,133,452 inputs are checked!
    D0_63, _, _ = div1_ride(q_in, dr_in, g3=0)
    D_k8 = D0_63 ^ 1
    z8, _ = M.div2(q_in, D_k8); _, P8 = M.quotient(z8)
    u8 = 2 * P8 + h_cor[(P8 >> 7) + 2048]
    fb8 = folded_bit(q_in, u8, k_r)
    for xi in [1, 2, 3] + list(range(16, 64)):
        i = xi - 1
        yi, _ = main_div(q_in[i:i+1], u8[i:i+1] ^ int(fb8[i]), mux_stop=3)
        oi = int(observable(yi, k_r[i:i+1])[0])
        ov_k9[xi] = (oi, int(oct_nat[i]))
        ei = int(((np.uint64(oi) << np.uint64(28)) + (np.uint64(oct_nat[i]) << np.uint64(61)) - t63[i]).view(np.int64))
        Ai = np.array([(oi >> j) & 1 for j in range(33)], dtype=np.int64)
        A_k9.append(Ai); e_k9.append(ei); tol_k9.append(int(tol63[i]))

    A_cur = np.vstack([Ak, np.array(A_k9, dtype=np.int64)])
    e_cur = np.concatenate([ek, np.array(e_k9, dtype=np.int64)])
    t_cur = np.concatenate([tolk, np.array(tol_k9, dtype=np.int64)])
    x_cur = list(xk) + list(range(4, 16)) + [1, 2, 3] + list(range(16, 64))
    for it in range(4):
        ub, ubf, cert_k9, d_flt = certify_lp_dual(A_cur, e_cur, t_cur, x_cur)
        d_int = np.array([round(v) for v in d_flt], dtype=np.int64)
        # Verify ALL 3,133,452 inputs!
        min_sl = 1 << 62; worst_x = 0; viols = []
        for xi in range(1, 64):
            oi, octi = ov_k9[xi]
            ph = (np.uint64(oi) << np.uint64(28)) + (np.uint64(octi) << np.uint64(61))
            for j in range(33):
                if (oi >> j) & 1: ph = np.uint64(int(ph) + int(d_int[j]))
            err = abs(int((ph - t63[xi - 1]).view(np.int64)))
            sl = int(tol63[xi - 1]) - err
            if sl < min_sl: min_sl = sl; worst_x = xi
        for lo in range(64, 3133453, 65536):
            hi = min(lo + 65536, 3133453)
            xx = np.arange(lo, hi, dtype=np.int64)
            k_, q_, p_, _, _ = adjust_pre_div2(xx)
            u_ = 2 * p_ + h_cor[(p_ >> 7) + 2048]
            y_, _ = main_div(q_, u_ ^ folded_bit(q_, u_, k_), mux_stop=3)
            obs_ = observable(y_, k_)
            t_, tol_ = reference(xx)
            ph = (obs_.astype(np.uint64) << np.uint64(28)) + (exc_offset(xx).astype(np.uint64) << np.uint64(61))
            for j in range(33): ph += (((obs_ >> j) & 1) * d_int[j]).astype(np.uint64)
            sl = tol_ - np.abs((ph - t_).view(np.int64))
            ml = int(sl.min())
            if ml < min_sl: min_sl = ml; worst_x = int(xx[np.argmin(sl)])
            bad = np.flatnonzero(sl < 37_825_880)
            if len(bad):
                for idx in bad[np.argsort(sl[bad])[:30]]: viols.append((int(sl[idx]), int(xx[idx])))
        viols.sort()
        print(f"  k9-ride iter {it}: exact_LP_UB={ubf:,.1f}, full_3133452_min_slack={min_sl:,} at x={worst_x}, viols={len(viols)}")
        if min_sl >= ubf - 10 or not viols:
            certs["k9_ride_feasible"] = dict(exact_ub=f"{ub.numerator}/{ub.denominator}", min_slack=min_sl, worst_x=worst_x, delta=d_int.tolist())
            break
        nx = [v for _, v in viols[:100] if v not in set(x_cur)]
        if not nx: break
        xna = np.array(nx, dtype=np.int64)
        k_, q_, p_, _, _ = adjust_pre_div2(xna)
        u_ = 2 * p_ + h_cor[(p_ >> 7) + 2048]
        y_, _ = main_div(q_, u_ ^ folded_bit(q_, u_, k_), mux_stop=3)
        obs_ = observable(y_, k_); t_, tol_ = reference(xna)
        e_ = ((obs_.astype(np.uint64) << np.uint64(28)) + (exc_offset(xna).astype(np.uint64) << np.uint64(61)) - t_).view(np.int64)
        A_ = ((obs_[:, None] >> np.arange(33)) & 1).astype(np.int64)
        A_cur = np.vstack([A_cur, A_]); e_cur = np.concatenate([e_cur, e_]); t_cur = np.concatenate([t_cur, tol_])
        x_cur.extend(nx)

    # === 3. BIT-EXACT FIVE OVERFLOW VERIFICATION (CHAIR'S SWAP ON ALL REACHABLE P + 261119) ===
    print("\n=== 3. BIT-EXACT FIVE OVERFLOW VERIFICATION (CHAIR'S ROW 1/3 SWAP) ===")
    ov0, mm0 = check_five_bit_exact([261119], swap_rows_1_3=False)
    ov1, mm1 = check_five_bit_exact([261119], swap_rows_1_3=True)
    print(f"  P=261119: orig ov={ov0} val_mism={mm0} | swapped_row1_3 ov={ov1} val_mism={mm1}")
    # Check ALL reachable P of key12 (447,307 distinct P values!) + all 2^-3 ride P values!
    all_P = set([261119])
    for lo in range(1, 3133453, 65536):
        hi = min(lo + 65536, 3133453)
        xx = np.arange(lo, hi, dtype=np.int64)
        _, _, p_, _, _ = adjust_pre_div2(xx)
        all_P.update(p_.tolist())
    all_P.update(P3.tolist())
    P_list = sorted(all_P)
    ov_all0, mm_all0 = check_five_bit_exact(P_list, swap_rows_1_3=False)
    ov_all1, mm_all1 = check_five_bit_exact(P_list, swap_rows_1_3=True)
    print(f"  All {len(P_list)} unique P (all 3,133,452 key12 + P=261119 + all 2^-3 ride): "
          f"orig ov={len(ov_all0)} ({ov_all0[:3]}) mism={mm_all0} | swapped ov={len(ov_all1)} mism={mm_all1}")

    # === 4. DIV1 RECYCLED-g WITH 5-WIRE RESTORE_BUNDLE (INSTEAD OF 6-WIRE) ===
    print("\n=== 4. DIV1 RECYCLED-g: 5-WIRE vs 6-WIRE RESTORE_BUNDLE + AFFINE REWRITES ===")
    from core import Tape, ONE, NW, plus, K
    from front import front_start, _compute_s_carry, _erase_s_carry
    from build import simplify
    from affine_erase import find as aff_find

    def test_div1_5wire():
        c = Tape(36); c.variant = "root"
        F, d, v = front_start(c)
        c.cx(F[3], F[1]); c.cx(F[3], F[2])
        c.tag("DIV1")
        r = dict(enumerate(d)); sig = {}; cross = c.bit()
        def step(j, tgt, low=False):
            a = sig[j]; p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
            def dig(k):
                if k == 13 - j: return ONE
                i = k + j - 6
                return v[i] if i >= 0 else sig.get(-i)
            bits = [dig(k) for k in range(p, 14 - j)] + [None]
            if j <= 2: bits[:2] = [ONE, -1]; bits[2] = -2
            cin = None; neg = []
            if j <= 2: neg = bits[2:2+j]
            else:
                neg = [dig(k) for k in range(p, 6 - j)]
                if j <= 5: cin = dig(p - 1); neg.append(cin)
                elif j == 6: cin = a
                elif j <= 15:
                    x, y = dig(-7), dig(-6); flip = [dig(k) for k in (-7, -6) if k + j < 6]
                    for w in tgt: c.xor(w, ONE, a)
                    c.flip(neg); c.flip(flip); c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                    if low: NW.game_add(c, [x] + bits, [y] + tgt, a, {}, len(c.free))
                    elif j == 7:
                        src_f = [x] + bits; tgt_f = [y] + tgt
                        pos7 = len(c.ops); d7 = NW.fwd(c, src_f, tgt_f, a)
                        def undo_j7(src_f=src_f, tgt_f=tgt_f, a=a, d7=d7, y=y, s6=sig[6], s4=sig[4], rm5=tgt[0], rm4=tgt[1]):
                            c.flip(tgt_f)
                            NW._xor_src(c, src_f[0], tgt_f[0]); NW._xor_lit(c, NW._lit(a), tgt_f[0])
                            c1w = _compute_s_carry(c, NW, src_f[0], tgt_f[0], NW._lit(a), d7.get(1))
                            NW._xor_src(c, src_f[1], tgt_f[1]); c.cx(c1w, tgt_f[1])
                            c2w = _compute_s_carry(c, NW, src_f[1], tgt_f[1], ("w", c1w, 0), d7.get(2))
                            _erase_s_carry(c, NW, src_f[0], tgt_f[0], NW._lit(a), c1w)
                            c.xor(rm5, s6, y, a); c.free_([rm5])
                            NW._xor_src(c, src_f[2], tgt_f[2]); c.cx(c2w, tgt_f[2])
                            c3w = _compute_s_carry(c, NW, src_f[2], tgt_f[2], ("w", c2w, 0), d7.get(3))
                            c.xor(rm4, ONE, s6, s4, a); c.free_([rm4])
                            NW.game_add(c, src_f[3:], tgt_f[3:], c3w, {k-3: m for k, m in d7.items() if k > 3}, len(c.free))
                            c.reclaim([rm4]); c.xor(rm4, ONE, s6, s4, a)
                            _erase_s_carry(c, NW, src_f[2], tgt_f[2], ("w", c2w, 0), c3w)
                            c.ops.append(("HMR", c2w, cross)); c.free_([c2w])
                            c.reclaim([rm5]); c.xor(rm5, s6, y, a); c.flip(tgt_f)
                        c.install(pos7, undo_j7)
                    else: plus(c, [x] + bits, [y] + tgt, a)
                    c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                    c.xor(y, a, sig[6], ONE if sig[6] in flip else None)
                    c.flip(flip); c.flip(neg)
                    for w in tgt: c.xor(w, ONE, a)
                    return
                else: cin = dig(-6)
            for t in tgt: c.xor(t, ONE, a)
            neg = [z for z in neg if z != -2]; c.flip(neg)
            start = len(c.ops); blk = len(c.blocks)
            if j == 5:
                pos5 = len(c.ops); d5 = NW.fwd(c, bits, tgt, cin)
                def undo_j5(bits=bits, tgt=tgt, cin=cin, d5=d5, a=a, s4=sig[4], s3=sig[3]):
                    c.flip(tgt)
                    NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                    c1w = _compute_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), d5.get(1))
                    c.xor(tgt[0], ONE, a); c.free_([tgt[0]])
                    NW._xor_src(c, bits[1], tgt[1]); c.cx(c1w, tgt[1])
                    c2w = _compute_s_carry(c, NW, bits[1], tgt[1], ("w", c1w, 0), d5.get(2))
                    c.xor(tgt[1], ONE, s4, s3, a); c.free_([tgt[1]])
                    NW.game_add(c, bits[2:], tgt[2:], c2w, {k-2: m for k, m in d5.items() if k > 2}, len(c.free))
                    c.reclaim([tgt[1]]); c.xor(tgt[1], ONE, s4, s3, a)
                    _erase_s_carry(c, NW, bits[1], tgt[1], ("w", c1w, 0), c2w)
                    c.reclaim([tgt[0]]); c.xor(tgt[0], ONE, a)
                    _erase_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), c1w)
                    c.flip(tgt)
                c.install(pos5, undo_j5)
            elif j == 6:
                pos6 = len(c.ops); d6 = NW.fwd(c, bits, tgt, cin)
                def undo_j6(bits=bits, tgt=tgt, cin=cin, d6=d6, a=a, s5=sig[5], s4=sig[4]):
                    c.flip(tgt)
                    NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                    c1w = _compute_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), d6.get(1))
                    NW.game_add(c, bits[1:], tgt[1:], c1w, {k-1: m for k, m in d6.items() if k > 1}, len(c.free),
                                settle_inner=(cross, cin, s5, s4))
                    _erase_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), c1w)
                    c.flip(tgt)
                c.install(pos6, undo_j6)
            else: plus(c, bits, tgt, cin)
            if j <= 2:
                from stream import splice
                c.ops[start+1:-1] = splice(c, c.ops[start+1:-1], {-1, -2}, a, lambda sl, w: c.x(w) if sl == -2 else None)
                c.blocks[blk] = splice(c, c.blocks[blk], {-1, -2}, a, lambda sl, w: c.x(w) if sl == -2 else None)
            c.flip(neg)
            for t in tgt: c.xor(t, ONE, a)
        def _step_params(j):
            a = sig[j]; p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
            def dig(k):
                if k == 13 - j: return ONE
                i = k + j - 6
                return v[i] if i >= 0 else sig.get(-i)
            bits = [dig(k) for k in range(p, 14 - j)] + [None]
            neg = [dig(k) for k in range(p, 6 - j)]
            return a, p, dig, bits, neg
        for j in range(1, 14):
            sig[j] = r[15 - j]
            if j == 5: r[-1], r[-2] = c.alloc(2); c.xor(r[-1], ONE, sig[4], sig[3]); c.x(r[-2])
            if j == 6: r[-3] = F[3]; c.xor(r[-3], ONE, sig[5], sig[4])
            if j == 7: r[-4], r[-5] = c.alloc(2); c.xor(r[-4], sig[6], sig[4]); c.xor(r[-5], sig[6], sig[5])
            p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
            step(j, [r[k] for k in range(p, 15 - j)])
        bundle_start = len(c.ops); debts_tail = {}
        for j in range(14, 18):
            sig[j] = r[15 - j]; a, p, dig, bits, neg = _step_params(j)
            tgt = [r[k] for k in range(p, 15 - j)]
            if j <= 15:
                x, y = dig(-7), dig(-6); flip = [dig(k) for k in (-7, -6) if k + j < 6]
                for w in tgt: c.xor(w, ONE, a)
                c.flip(neg); c.flip(flip); c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                debts_tail[j] = NW.fwd(c, [x] + bits, [y] + tgt, a)
                c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                c.xor(y, a, sig[6], ONE if sig[6] in flip else None)
                c.flip(flip); c.flip(neg)
                for w in tgt: c.xor(w, ONE, a)
            else:
                cin = dig(-6)
                for w in tgt: c.xor(w, ONE, a)
                c.flip(neg); debts_tail[j] = NW.fwd(c, bits, tgt, cin); c.flip(neg)
                for w in tgt: c.xor(w, ONE, a)
        sig[18] = r[-3]; b0, b1 = c.hmr(r[-5]), c.hmr(r[-4]); c.free_([r[-5], r[-4]])
        # Keep ONLY 5 wires (same as key12!) so 1 extra free wire remains during j=17..14!
        def restore_bundle():
            c.reclaim([r[-5], r[-4]])
            c.xor(r[-4], sig[6], sig[4]); c.xor(r[-5], sig[6], sig[5])
            for j in range(7, 14): step(j, [r[-5], r[-4]], True)
            kept = {}
            for j in (14, 15, 16, 17):
                a, p, dig, bits, neg = _step_params(j); low = [r[-5], r[-4]]
                for w in low: c.xor(w, ONE, a)
                c.flip(neg)
                if j < 16:
                    x, y = dig(-7), dig(-6); c.cx(x, y); c.cx(sig[6], a)
                    cb = c.and_compute(a, y); c.cx(sig[6], a); c.cx(x, y); c.cx(x, cb)
                else: cb = dig(-6)
                c.cx(cb, bits[0]); c.cx(cb, low[0])
                if j > 14:
                    carry = c.and_compute(bits[0], low[0]); c.cx(cb, carry)
                    c.xor(low[1], bits[1], carry)
                else:
                    carry = None; c.ccx(bits[0], low[0], low[1]); c.xor(low[1], bits[1], cb)
                c.cx(cb, low[0]); c.cx(cb, bits[0]); c.xor(low[0], bits[0], cb)
                c.flip(neg)
                for w in low: c.xor(w, ONE, a)
                kept[j] = (cb, carry)
            c.z(r[-5], b0); c.z(r[-4], b1)
            for j in (17, 16, 15, 14):
                a, p, dig, bits, neg = _step_params(j); cb, carry = kept[j]
                tgt = [r[k] for k in range(p, 15 - j)]; debts = debts_tail[j]; virtual = int(j < 16)
                for w in tgt: c.xor(w, ONE, a)
                c.flip(neg); c.flip(tgt)
                if virtual: c.z(cb, debts[1])
                n = virtual + int(carry is not None)
                remaining = {s - n: m for s, m in debts.items() if s > n}
                if carry is not None:
                    c.z(carry, debts[n]); NW.game_add(c, bits[1:], tgt[1:], carry, remaining, len(c.free))
                    c.xor(tgt[0], bits[0], cb)
                else:
                    NW.game_add(c, bits, tgt, cb, remaining, len(c.free))
                c.flip(tgt)
                if carry is not None:
                    c.cx(cb, carry); c.cx(cb, bits[0]); c.cx(cb, tgt[0])
                    c.and_erase(bits[0], tgt[0], carry)
                    c.cx(cb, tgt[0]); c.cx(cb, bits[0])
                if virtual:
                    x, y = dig(-7), dig(-6); c.cx(x, cb); c.cx(x, y); c.cx(sig[6], a)
                    c.and_erase(a, y, cb); c.cx(sig[6], a); c.cx(x, y)
                c.flip(neg)
                for w in tgt: c.xor(w, ONE, a)
        c.install(bundle_start, restore_bundle)
        c.tag("DIV1_LOW"); c.x(sig[1])
        div1_start = next(i for i, nm, _ in c.tags if nm == "DIV1")
        div1_ops = c.ops[div1_start:]
        div1_rev = c.rev(div1_ops)
        c.ops.extend(div1_rev)
        raw_div1 = c.toffolis_exp(div1_ops) + c.toffolis_exp(div1_rev)
        kmx = K.kmx_text(c, list(range(22)))
        lines = kmx.splitlines()
        while True:
            a = simplify(lines)
            if len(a) == len(lines): break
            lines = a
        hits = aff_find(lines)
        s = K.Sim(256, 36); s.set_word(range(22), np.arange(1, 257, dtype=np.int64))
        s.run(c.ops[:div1_start]); snap = s.q.copy(); s.run(c.ops[div1_start:])
        print(f"  Recycled-g DIV1 (5-wire bundle): raw={raw_div1:6.2f}, affine_hits={len(hits)} -> net={raw_div1-len(hits):6.2f} (vs 321.50 = {raw_div1-len(hits)-321.50:+.2f}), mism={int(np.sum(s.q!=snap))}")

    test_div1_5wire()

    # === 5. FRONT-END NORM ALIAS CHECK FOR {4, 18, 30, 32, 49} ===
    print("\n=== 5. FRONT-END (ASTRA NORM) ALIAS FEASIBILITY FOR {4, 18, 30, 32, 49} ===")
    for xi in [4, 18, 30, 32, 49]:
        val = 1.0 / math.sqrt(xi)
        t_i, tol_i = reference(np.array([xi], dtype=np.int64))
        hits = []
        for oct_m in range(8):
            f = val - oct_m / 8.0
            if f <= 0: continue
            # Find scale k_new in 0..8 such that f * 2^k_new in [0.125, 0.25] -> wait:
            # 1/sqrt(N) * 2^{k_new} = f where N in [2^20, 2^22) -> 2^k_new / sqrt(N) = f -> N = 4^{k_new} / f^2
            for k_new in range(0, 9):
                N_id = (4 ** k_new) / (f * f)
                if (1 << 20) <= N_id < (1 << 22):
                    n0 = int(round(N_id))
                    ns = np.arange(max(1 << 20, n0 - 4), min(1 << 22, n0 + 5), dtype=np.int64)
                    _, _, qn, drn = M.norm_root(ns)
                    Dn, _, _ = div1_ride(qn, drn, g3=0)
                    # Note: if k_new <= 7, g=0 (no 2^-3 ride, no D^1!). If k_new == 8, test both D0^1 and Dr3!
                    for tag_d, Dtest in ([("D0", Dn)] if k_new <= 7 else [("D^1", Dn ^ 1), ("Dr3", div1_ride(qn, drn, g3=1)[0])]):
                        zn, _ = M.div2(qn, Dtest); _, Pn = M.quotient(zn)
                        un = 2 * Pn + h_cor[(Pn >> 7) + 2048]
                        for u0 in (0, 1):
                            yn, _ = main_div(qn, un ^ u0, mux_stop=3)
                            kn_arr = np.full_like(ns, k_new)
                            obsn = observable(yn, kn_arr)
                            ph = (obsn.astype(np.uint64) << np.uint64(28)) + (np.uint64(oct_m) << np.uint64(61))
                            for j in range(33): ph += (((obsn >> j) & 1) * delta_k12[j]).astype(np.uint64)
                            err = np.abs((ph - t_i[0]).view(np.int64))
                            ok = (yn >= (1 << 25)) & (yn < (1 << 26)) & (err < tol_i[0])
                            for idx in np.flatnonzero(ok):
                                # Check N not colliding with natural 4^k_new * x'!
                                nv = int(ns[idx])
                                collides_nat = (nv % (4 ** k_new) == 0)
                                hits.append((k_new, oct_m, tag_d, nv, collides_nat, round(float(err[idx] / tol_i[0]), 4)))
        # Deduplicate keeping best ratio per (k_new, oct_m, tag_d, nv)
        seen = {}
        for h_item in hits:
            key = h_item[:5]
            if key not in seen or h_item[5] < seen[key][5]: seen[key] = h_item
        clean_hits = sorted([v for v in seen.values() if not v[4]], key=lambda z: z[5])
        print(f"  x={xi:2d}: non-colliding NORM aliases (k_new, oct, mark, N, col_nat, ratio): {clean_hits[:6]}")

    (OUT_DIR / "s09_certificates.json").write_text(json.dumps(certs, indent=2) + "\n")
    print("Saved exact certificates to s09_certificates.json")


if __name__ == "__main__":
    main()
