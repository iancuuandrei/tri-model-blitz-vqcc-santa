# SPDX-License-Identifier: Apache-2.0
"""F-INV-12: Blame attribution (cube3 vs key11 vs key12), LP feasibility, FIVE overflow, and coupled 2^-3 ride search."""
import os, sys, json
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
from angles import fit, WITNESS
from idle import folded_bit
from numeric import main as main_div, reference
from router import observable
from exception import offset as exc_offset, adjust_pre_div2


def div1_param(Q, delta, j16_direct=True, g3=0, inject_fn=None):
    F1 = 5
    U = M._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}

    def digit(pos, j):
        if pos == 13 - j:
            return 1
        i = pos - 6 + j
        if 0 <= i <= 6:
            return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j:
            return b[i]
        return 0

    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (digit(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 5:
            cin = digit(p - 1, j)
        elif j == 6:
            cin = s[6]
        elif (j <= 15 if j16_direct else j <= 16):
            cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
        else:
            cin = digit(-6, j)
        ext = 0
        if j == 5:
            ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6:
            ext = ((1 ^ s[5] ^ s[4]) ^ g3) << (F1 - 3)
        elif j == 7:
            ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext
        if inject_fn is not None:
            U = inject_fn(j, U, s, Q)
        U = U - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = M._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    D = M.div2_dividend(s, np.zeros_like(Q))
    return D, s, U


def check_five_overflow(P_arr, swap_rows_1_3=False):
    """Exact bit-level simulation of folded.py:low_words(c, P) to detect overflow in carry[0..1] (c0, c1)!
    In folded.py:
      P has 19 bits: L = P[0..6] (7 bits), T = P[7..18] (12 bits), Z[1..12] = T[11..0] (MSB to LSB).
      low_words computes 5 rows on L (7 bits) + carry (initially [c0], then [c0, c1]):
        - last_word: adds 8-bit addend into L + [c0] (only bits 0..4 + carry out to c0, then merged in row 4)
        - row 4: adds src + cin=c4 into L + [c0] -> c0 holds bit 7 (overflow of 7-bit L? No, c0 is bit 7!)
        - row 3: adds src + cin=ma into L + [c0] -> top bit c0 is measured at row 3 in reverse!
        - allocates c1 (bit 8!)
        - row 2: adds src + cin=mb into L + [c0, c1]
        - row 1: adds src + cin=mabz into L + [c0, c1]
      The overflow invariant in folded.py is:
        1) In last_word + row 4 + row 3: sum must fit in 8 bits (no carry out of bit 7, i.e., top carry == 0? Wait: check!)
        2) In row 2 + row 1: sum + 256 must give exact (U & 127) in L and exact C = (U>>8) - (P>>7) mod 4 in carry[0..1]!
    Let's simulate the exact integer arithmetic of each row of low_words!
    """
    h_cor = correction()
    bad = []
    for p in P_arr:
        p = int(p)
        t = p >> 7
        u_true = 2 * p + int(h_cor[t + 2048])
        c_true = (u_true >> 8) - t
        # Reconstruct bits of P (19-bit two's complement)
        pb = [(p >> i) & 1 for i in range(19)]
        L_val = p & 127
        T_bits = pb[7:19]  # T[0..11], s = T[11]
        Z = [None] + T_bits[::-1]  # Z[1]=T[11]=s, Z[2]=T[10], ..., Z[12]=T[0]
        s = Z[1]
        # fold(T, 3): A=Z[2]^s, B=Z[3]^s, D=Z[4]^s (Wait: fold(T, 3) is T[-4]^s, T[-3]^s, T[-2]^s = D, B, A!)
        A = T_bits[-2] ^ s
        B = T_bits[-3] ^ s
        D_b = T_bits[-4] ^ s
        a_w = (T_bits[-7] ^ T_bits[-5]) ^ 1
        b_w = (T_bits[-6] ^ T_bits[-5]) ^ 1
        x_w = (A & D_b) ^ s
        y_w = (A & B) ^ s
        v_w = b_w & y_w
        r_w = v_w & (1 ^ s)
        b2 = b_w ^ y_w
        v2 = v_w ^ (1 ^ s)
        # last_word addend: a_w + 2*b2 + 4*v2 + 8*(1^r_w) + 16*r_w + x_w
        add_last = a_w + 2 * b2 + 4 * v2 + 8 * (1 ^ r_w) + 16 * r_w + x_w
        # Check last_word: sum of L_val + add_last (in low_words, bit 5 carry goes to c0, then merged in row 4!)
        # Actually exact sum of last_word + row 4 + row 3 BEFORE c1 is allocated!
        # Let's compute the 4 carry-ins:
        maj3 = lambda u, v, w: (u & v) | (u & w) | (v & w)
        ma = maj3(Z[9] ^ Z[4] ^ 1, Z[8] ^ Z[5] ^ 1, Z[10] ^ Z[3] ^ 1)
        mb = maj3(Z[7] ^ Z[6] ^ 1, Z[11] ^ Z[2] ^ 1, Z[12] ^ Z[1])
        s_a = (Z[9] ^ Z[4] ^ 1) ^ (Z[8] ^ Z[5] ^ 1) ^ (Z[10] ^ Z[3] ^ 1)
        s_b = (Z[7] ^ Z[6] ^ 1) ^ (Z[11] ^ Z[2] ^ 1) ^ (Z[12] ^ Z[1])
        mabz = maj3(s_a, s_b, Z[1])
        # compute_c4:
        p12 = Z[12] ^ Z[4] ^ Z[9] ^ Z[5] ^ Z[8] ^ Z[3] ^ Z[10] ^ Z[6] ^ Z[7] ^ Z[2] ^ Z[11]
        g_w = Z[2] ^ Z[3] ^ Z[1] ^ 1
        c4 = 1 ^ (p12 & g_w)

        def row_addend(i):
            # terms = [Z[j] for j in range(12-i, i, -1)][:len(L)+len(carry)]
            # Wait: for i=4: j=8,7,6,5 (4 bits). i=3: j=9..4 (6 bits). i=2: j=10..3 (8 bits). i=1: j=11..2 (10 -> 9 bits)
            bits = []
            for j in range(12 - i, i, -1):
                bit = Z[j] ^ Z[i] ^ (1 if i != 1 else 0)
                bits.append(bit)
            return bits

        # In low_words:
        # Step 1 (last_word): acc = L_val + add_last (width 8? Wait: last_word only adds into bits 0..4 + carry5 into c0!)
        # Wait: low5 = (L_val & 31) + add_last -> carry5 = low5 >> 5 (must be 0 or 1!).
        low5 = (L_val & 31) + add_last
        h_carry = low5 >> 5
        assert h_carry in (0, 1), f"P={p}: last_word h_carry={h_carry}"
        acc = (L_val & ~31) | (low5 & 31)
        # Step 2 (row 4): adds row_addend(4) + 32*(1-h) + 64*h + c4 into 8-bit [L(7), c0(1)]!
        r4 = sum(b << idx for idx, b in enumerate(row_addend(4)))
        acc4 = acc + r4 + 32 * (1 - h_carry) + 64 * h_carry + c4
        ov4 = acc4 >> 8
        acc4_mod = acc4 & 255
        # Step 3 (row 3): adds row_addend(3) + (mabz if swap else ma) into 8-bit [L(7), c0(1)]!
        r3 = sum(b << idx for idx, b in enumerate(row_addend(3)))
        cin3 = mabz if swap_rows_1_3 else ma
        acc3 = acc4_mod + r3 + cin3
        ov3 = acc3 >> 8
        acc3_mod = acc3 & 255
        # Step 4 (row 2): allocate c1=0 (9-bit!), adds row_addend(2)[:9] + mb
        r2 = sum(b << idx for idx, b in enumerate(row_addend(2)[:9]))
        acc2 = acc3_mod + r2 + mb
        ov2 = acc2 >> 9
        acc2_mod = acc2 & 511
        # Step 5 (row 1): adds row_addend(1)[:9] + (ma if swap else mabz)
        r1 = sum(b << idx for idx, b in enumerate(row_addend(1)[:9]))
        cin1 = ma if swap_rows_1_3 else mabz
        acc1 = acc2_mod + r1 + cin1
        ov1 = acc1 >> 9
        acc1_mod = acc1 & 511
        # Finally add 256 mod 512:
        final = (acc1_mod + 256) & 511
        # Wait: check bit 7..8 against c_true mod 4 and bit 0..6 against u_true>>1 & 127!
        # In folded.py: L holds (u>>1)&127, carry[0..1] holds c_true & 3!
        ok_val = ((final & 127) == ((u_true >> 1) & 127)) and (((final >> 7) & 3) == (c_true & 3))
        if ov4 or ov3 or not ok_val:
            bad.append((p, ov4, ov3, ov2, ov1, ok_val, acc4, acc3))
    return bad


def main():
    coef = fit()
    h_cor = correction()
    delta_k12 = np.array(coef["delta"], dtype=np.int64)
    # Load cube3 and key11 basis for exact comparison!
    cube3_b = json.loads((BASE / "receipts" / "cube3_basis.json").read_text())
    key11_b = json.loads((BASE / "receipts" / "key11_basis.json").read_text())
    delta_c3 = np.array(cube3_b["model"]["fit"]["mods"], dtype=np.int64)
    delta_k11 = np.array(key11_b["model"]["fit"]["mods"], dtype=np.int64)

    x = np.arange(1, 256, dtype=np.int64)
    k, n, q, dr = M.norm_root(x)
    _, _, q3, dr3 = M.norm_root(np.array(NR.SMALL_N, dtype=np.int64))
    q_in, dr_in, k_route = q.copy(), dr.copy(), k.copy()
    for j in range(1, 4):
        q_in[j - 1], dr_in[j - 1], k_route[j - 1] = q3[j - 1], dr3[j - 1], 8
    oct_nat = exc_offset(x).copy(); oct_nat[3] = 0
    target, tol = reference(x)

    # === 1. BLAME ATTRIBUTION: cube3 -> key11 -> key12 ===
    print("=== 1. BLAME ATTRIBUTION FOR 2^-3 RIDE (g3=1) ACROSS GENERATIONS ===")
    configs = [
        ("cube3 (j16=adapt, mux=4, c3_ang)",  False, 4, delta_c3),
        ("mid1  (j16=adapt, mux=3, c3_ang)",  False, 3, delta_c3),
        ("key11 (j16=adapt, mux=3, k11_ang)", False, 3, delta_k11),
        ("mid2  (j16=dir,   mux=3, k11_ang)", True,  3, delta_k11),
        ("key12 (j16=dir,   mux=3, k12_ang)", True,  3, delta_k12),
    ]
    wits = [4, 8, 9, 16, 17, 18, 19, 21, 30, 32, 36, 49]
    print(f"{'config':34s} | " + " ".join(f"x={w:2d}" for w in wits) + " | k8_f k9_f")
    for name, j16d, ms, dang in configs:
        D3, _, _ = div1_param(q_in, dr_in, j16_direct=j16d, g3=1)
        z, _ = M.div2(q_in, D3); _, P = M.quotient(z)
        u = 2 * P + h_cor[(P >> 7) + 2048]
        best_r = np.full(len(x), 999.0)
        for u0 in (0, 1):
            y, _ = main_div(q_in, u ^ u0, mux_stop=ms)
            obs = observable(y, k_route)
            ph = (obs.astype(np.uint64) << np.uint64(28)) + (oct_nat.astype(np.uint64) << np.uint64(61))
            for j in range(33):
                ph += (((obs >> j) & 1) * dang[j]).astype(np.uint64)
            err = np.abs((ph - target).view(np.int64))
            best_r = np.minimum(best_r, err / tol)
        f8 = int(np.sum(best_r[k_route == 8] > 1.0))
        f9 = int(np.sum(best_r[k_route == 9] > 1.0))
        vals = " ".join(f"{best_r[w-1]:4.2f}" for w in wits)
        print(f"{name:34s} | {vals} |  {f8:2d}   {f9:2d}")

    # Check specifically why x=8 changed between j16=adapt and j16=dir!
    D3_ad, _, _ = div1_param(q_in, dr_in, j16_direct=False, g3=1)
    D3_di, _, _ = div1_param(q_in, dr_in, j16_direct=True, g3=1)
    D0_ad, _, _ = div1_param(q_in, dr_in, j16_direct=False, g3=0)
    D0_di, _, _ = div1_param(q_in, dr_in, j16_direct=True, g3=0)
    print("\n--- D0 and Dr3 changes from j16=adapt -> j16=direct on witnesses ---")
    for w in wits:
        i = w - 1
        print(f"  x={w:2d}: D0 {int(D0_ad[i]):7d}->{int(D0_di[i]):7d} ({int(D0_di[i]-D0_ad[i]):+2d}) | "
              f"Dr3 {int(D3_ad[i]):7d}->{int(D3_di[i]):7d} ({int(D3_di[i]-D3_ad[i]):+2d})")

    # === 2. CHECK FIVE OVERFLOW ON P=261119 AND ALL 2^-3 RIDE P VALUES ===
    print("\n=== 2. FIVE OVERFLOW CHECK (chair's P=261119 & all 2^-3 ride P values) ===")
    bad_orig = check_five_overflow([261119], swap_rows_1_3=False)
    bad_swap = check_five_overflow([261119], swap_rows_1_3=True)
    print(f"  P=261119: orig_FIVE_bad={bad_orig}, swapped_rows_1_3_bad={bad_swap}")
    # Check ALL P values from D0, D0^1, D0^2, D3_di, D_U+4 across x=1..255!
    all_Ps = set()
    for D_cand in [D0_di, D0_di ^ 1, D0_di ^ 2, D3_di]:
        z, _ = M.div2(q_in, D_cand); _, P = M.quotient(z)
        all_Ps.update(P.tolist())
    bad_all_orig = check_five_overflow(sorted(all_Ps), swap_rows_1_3=False)
    bad_all_swap = check_five_overflow(sorted(all_Ps), swap_rows_1_3=True)
    print(f"  All {len(all_Ps)} P values (x=1..255 across D0,D^1,D^2,Dr3): orig_bad={bad_all_orig}, swap_bad={bad_all_swap}")

    # === 3. LP FEASIBILITY CHECK ON FAILING WITNESSES ===
    # Can ANY delta[0..32] fix x=8, 18, 30, 32, 49 while preserving key12's 34 witness rows at margin >= 0?!
    print("\n=== 3. LP / ANGULAR MARGIN FEASIBILITY CHECK FOR 2^-3 RIDE WITNESSES ===")
    from scipy.optimize import linprog
    # Build key12 34 witness rows
    xw = np.array(WITNESS, dtype=np.int64)
    kw, qw, pw, _, _ = adjust_pre_div2(xw)
    uw = 2 * pw + h_cor[(pw >> 7) + 2048]
    fbw = folded_bit(qw, uw, kw)
    yw, _ = main_div(qw, uw ^ fbw, mux_stop=3)
    obs_w = observable(yw, kw)
    tw, tolw = reference(xw)
    ew = ((obs_w.astype(np.uint64) << np.uint64(28)) + (exc_offset(xw).astype(np.uint64) << np.uint64(61)) - tw).view(np.int64)
    Aw = ((obs_w[:, None] >> np.arange(33)) & 1).astype(np.float64)

    # For each failing x in [8, 18, 30, 32, 49] (under Dr3_di), test max achievable margin together with the 34 key12 witnesses!
    z3, _ = M.div2(q_in, D3_di); _, P3 = M.quotient(z3)
    u3 = 2 * P3 + h_cor[(P3 >> 7) + 2048]
    for wx in [8, 9, 17, 18, 21, 30, 32, 36, 49]:
        i = wx - 1
        best_m = -1e18
        for u0 in (0, 1):
            yi, _ = main_div(q_in[i:i+1], u3[i:i+1] ^ u0, mux_stop=3)
            oi = observable(yi, k_route[i:i+1])[0]
            ei = int(((np.uint64(oi) << np.uint64(28)) + (np.uint64(oct_nat[i]) << np.uint64(61)) - target[i]).view(np.int64))
            Ai = np.array([(int(oi) >> j) & 1 for j in range(33)], dtype=np.float64)
            # LP: maximize m s.t. |e + A d| <= tol - m  (for 34 witness rows + 1 test row!)
            # Variables: d[0..32] (free), m (free); minimize -m
            A_comb = np.vstack([Aw, Ai[None, :]])
            e_comb = np.concatenate([ew, [ei]]).astype(np.float64)
            tol_comb = np.concatenate([tolw, [tol[i]]]).astype(np.float64)
            # A_comb d + m <= tol_comb - e_comb
            # -A_comb d + m <= tol_comb + e_comb
            A_ub = np.vstack([
                np.hstack([A_comb, np.ones((len(e_comb), 1))]),
                np.hstack([-A_comb, np.ones((len(e_comb), 1))]),
            ])
            b_ub = np.concatenate([tol_comb - e_comb, tol_comb + e_comb])
            c_obj = np.zeros(34); c_obj[-1] = -1.0
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
            if res.success:
                best_m = max(best_m, -res.fun)
        print(f"  LP(34 key12 wits + x={wx:2d} on g3=1): max_margin = {best_m:16.1f} ticks (key12={coef['margin']})")

    # === 4. CHECK *ALL* POSSIBLE D_in IN [D0-4..D0+4] FOR x=1..63 ===
    print("\n=== 4. TOLERABLE D INTERVALS [D0 + d_lo .. D0 + d_hi] ON key12 (x=1..63) ===")
    bad_d1 = []
    for xi in range(1, 64):
        i = xi - 1
        ds = np.arange(D0_di[i] - 5, D0_di[i] + 6, dtype=np.int64)
        qs = np.full_like(ds, q_in[i])
        ks = np.full_like(ds, k_route[i])
        xs = np.full_like(ds, xi)
        octs = np.full_like(ds, oct_nat[i])
        z, _ = M.div2(qs, ds); _, P = M.quotient(z)
        u = 2 * P + h_cor[(P >> 7) + 2048]
        best_r = np.full(len(ds), 999.0)
        for u0 in (0, 1):
            y, _ = main_div(qs, u ^ u0, mux_stop=3)
            ok = (y >= (1 << 25)) & (y < (1 << 26)) & (u >= -(1 << 19)) & (u < (1 << 19)) & ((u ^ P) >= 0)
            obs = observable(y, ks)
            ph = (obs.astype(np.uint64) << np.uint64(28)) + (octs.astype(np.uint64) << np.uint64(61))
            for j in range(33):
                ph += (((obs >> j) & 1) * delta_k12[j]).astype(np.uint64)
            err = np.abs((ph - target[i]).view(np.int64))
            best_r = np.minimum(best_r, np.where(ok, err / tol[i], 999.0))
        ok_ds = [int(ds[j] - D0_di[i]) for j in range(len(ds)) if best_r[j] < 1.0]
        dr3_off = int(D3_di[i] - D0_di[i])
        if xi in [4, 8, 9, 10, 14, 16, 17, 18, 19, 21, 30, 32, 36, 49] or dr3_off not in ok_ds:
            print(f"  x={xi:2d} k={int(k_route[i])} q={int(q_in[i]):3d} D0={int(D0_di[i]):7d} Dr3-D0={dr3_off:+2d} "
                  f"valid_dD={ok_ds} (D0^1-D0={int((D0_di[i]^1)-D0_di[i]):+2d}, D0^2-D0={int((D0_di[i]^2)-D0_di[i]):+2d})")
        if int((D0_di[i] ^ 1) - D0_di[i]) not in ok_ds:
            bad_d1.append(xi)
    print(f"  k=8,9 failing D0^1: {bad_d1}")


if __name__ == "__main__":
    main()
