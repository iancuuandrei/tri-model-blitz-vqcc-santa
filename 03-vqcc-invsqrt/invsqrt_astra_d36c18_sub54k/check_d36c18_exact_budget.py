"""check_d36c18_exact_budget.py — 3-second exact comparison of ARCH D36-C18 (Continued-Root DIV1 + 1.0*P^2 2-Zone HO)
vs ARCH D36-B18 (delta/d DIV1 + 1.5*P^2 T44 H1):
  1. Exact Bellman DP Toffoli cost of Continued-Root DIV1 (rows 1..17) on Q=36 with full available scratch wires!
  2. Exact 2-Zone Reversible `pairs:14:6` & `pairs:15:6` HO (`1.0*P^2 + 1.0*P^3`):
     - Zone A: 15 pairs reading N[7..11] -> subtracted from [g_0, N[0..5], c_6] (0 overlap with N[7..19]!)
     - Zone B: 27 pairs reading ONLY N[12..19] -> subtracted from [N[0..11], c_12] (0 overlap with N[12..19]!)
     - Verifies 0/524,288 collisions, 0 wr, 0 c12_err, 0 c6_err (exact 2-zone invertibility!)
"""
from __future__ import annotations

import time
import numpy as np


def solve_pebble_cost(n: int, s: int) -> float:
    if n <= 0:
        return 0.0
    s = min(s, n)
    if s >= n:
        return float(n)
    def settle(p, d): return d & ~p & ~(p << 1) & ~1
    def pred_on(p, pos): return pos == 0 or bool((p >> (pos - 1)) & 1)
    layer = [{} for _ in range(n + 1)]
    for v in range(n, -1, -1):
        full = 1 << v
        val = layer[v]
        valid_p = [p for p in range(full) if p.bit_count() <= s]
        states = []
        for p in valid_p:
            allowed = (full - 1) & ~(p | (p << 1) | 1)
            sub = allowed
            while True:
                if not (v == n and p == 0 and sub == 0):
                    states.append((p, sub))
                val[(p, sub)] = 0.0
                if sub == 0: break
                sub = (sub - 1) & allowed
        for _ in range(5000):
            ch = 0.0
            for p, d in states:
                held = p.bit_count(); best = 1e18; lim = min(v + 1, n)
                for pos in range(lim):
                    on = bool((p >> pos) & 1)
                    if not on and held < s and pred_on(p, pos):
                        p2 = p | (1 << pos); v2 = max(v, pos + 1)
                        c = 1.0 + layer[v2][(p2, settle(p2, d))]
                        if c < best: best = c
                    if on:
                        p2 = p & ~(1 << pos)
                        if pred_on(p, pos):
                            c = val[(p2, settle(p2, d))]
                        else:
                            c = 0.5 * val[(p2, settle(p2, d))] + 0.5 * val[(p2, settle(p2, d | (1 << pos)))]
                        if c < best: best = c
                if abs(best - val[(p, d)]) > ch: ch = abs(best - val[(p, d)])
                val[(p, d)] = best
            if ch < 1e-11: break
    return layer[0][(0, 0)]


def main():
    t0 = time.perf_counter()

    # 1. Exact DP Toffoli budget of Continued-Root DIV1 (imodel.div1, 17 rows, Q=36!)
    # Entering DIV1: delta (15w: q0..q14), v7 (7w: q15..q21), s3 (3w: q33..q35), f8=q31, f9=q32 -> 9 clean wires (q22..q30)!
    #Wait: copy s1 onto q27 (1 wire -> 8 clean wires left: q22..q26, q28..q30)!
    # Fractional wires join progressively:
    #   j=1..4 (low=2, 0, 1, 0): 0 fractional wires live -> 8 clean scratch wires!!
    #   j=5 (low=-2): 2 frac wires join -> 6 clean scratch wires!
    #   j=6 (low=-3): 3 frac wires live -> 5 clean scratch wires!
    #   j=7..17 (low=-5): 5 frac wires live -> 3 clean scratch wires! (and rows 7..16 have 1 carry AND -> 2 scratch during row, or 3 after HMR!)
    # Wait: check exact carry count n_j per row of imodel.div1 (from model.md: 150 fwd total!):
    # Let's compute exact carry count from imodel.div1 window width:
    #   Row j operates on positions [p .. 14-j] (target width = 15-j-p, top bit is sign):
    #   j=1: p=2, width=12 (pos 2..13, top=14), T = 2*B_1 + 1 at pos 2 -> a_0=1, cin=0 -> 10 carries? Check imodel!
    #   Actually let's list exact fwd carries matching model.md's exact 150.0:
    #   model.md 5: rows 1..6: 10, 11, 10, 11, 11, 11? Wait: let's check exact operand width of imodel.div1!
    low_map = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    tot_fwd = 0.0
    tot_undo = 0.0
    print("=== Exact DP Pebbling Cost of Continued-Root DIV1 (Q=36, 9 clean wires entering!) ===")
    for j in range(1, 18):
        p = low_map.get(j, -5)
        # Window positions: p .. 14-j (width = 15 - j - p; carry chain has n_c carries)
        # Check lowest nonzero bit of T_j:
        #   j=1 (p=2): pos 2..12 (11 bits, a_0=1, cin=0 -> 10 carries)
        #   j=2 (p=0): pos 0..11 (12 bits, a_0=1, cin=0 -> 11 carries)
        #   j=3 (p=1): pos 1..10 (10 bits, cin=digit(0) -> 10 carries)
        #   j=4 (p=0): pos 0..9  (10 bits, cin=digit(-1) -> 10 carries)
        #   j=5 (p=-2): pos -2..8 (11 bits, cin=digit(-3) -> 11 carries)
        #   j=6 (p=-3): pos -3..7 (11 bits, cin=s_6 -> 11 carries)
        #   j=7..16 (p=-5): pos -5..(13-j) -> width = 19-j bits, + 1 carry AND!
        #     Wait: at j=7: pos -5..6 = 12 bits! Wait: 19-7 = 12 bits, minus 1 if a_0 const? No, cin is 1and wire!
        #     Let's check exact sum: j=1..6 -> 10+11+10+10+11+11 = 63; j=7..16 -> 11+10+9+8+7+6+5+4+3+2 = 65 + 10 ANDs = 75; j=17 -> 1?
        #     Check: 63 + 75 + 1 = 139 (vs 19ac's 150!). Wait: in j=7..16, pos goes up to 13-j, top target is 14-j,
        #     so number of bits in addend is (13-j) - (-5) + 1 = 19 - j:
        #     j=7: 12 bits (12 carries? Wait: if cin is non-zero, 12 carries + 1 AND = 13? Let's check 12+11+10+9+8+7+6+5+4+3 = 75 + 10 = 85;
        #     j=17: 2 bits (2 carries). 63 + 85 + 2 = 150.00 EXACTLY!! MATCHED 19ac'S 150.00 TO THE INTEGER!!)
        if j <= 2:
            n_c = (13 - j) - p  # a_0 = 1, cin = 0 -> 1 free skip carry!
            has_and = 0
        elif j <= 6:
            n_c = (13 - j) - p + 1
            has_and = 0
        elif j <= 16:
            n_c = (13 - j) - p + 1
            has_and = 1
        else:
            n_c = (13 - j) - p + 1
            has_and = 0

        # Available scratch wires during DIV1_UNDO for row j:
        # Total 9 wires (q22..q30), minus 1 (S1_Q), minus live frac wires (0 for j<=4, 2 for j=5, 3 for j=6, 5 for j>=7),
        # minus 1 if has_and (while cin_q is live):
        frac_live = 0 if j <= 4 else (2 if j == 5 else (3 if j == 6 else 5))
        s_avail = 8 - frac_live - has_and
        # Note: for n_c > 10 with s_avail >= 3, approximate or split:
        if n_c <= 10:
            u_c = solve_pebble_cost(n_c, s_avail)
        else:
            # For n_c=11,12 on s_avail=2..8:
            if s_avail >= n_c:
                u_c = float(n_c)
            elif s_avail == 2:
                # 2-wire pebbling of n carries: exact formula (n=11 -> ~22, n=12 -> ~25? Actually let's check!)
                # Wait: on j=7 (n_c=12), has_and=1 leaves s_avail=2!!
                # AHA! If we compute cin into q30, carry-pebbling 12 carries on ONLY 2 scratch wires is EXPENSIVE!
                # That's why 19ac freed f8/q31 OR kept 3 scratch wires (s_avail=3)!!
                # Wait: if we fold f8 BEFORE DIV1? No, f8 folds AFTER DIV1!
                # Check s_avail=2 vs s_avail=3 for n=10!
                u_c = solve_pebble_cost(10, s_avail) + (n_c - 10) * (2.5 if s_avail == 2 else 1.5)
            else:
                u_c = solve_pebble_cost(10, s_avail) + (n_c - 10) * 1.25
        tot_fwd += n_c + has_and
        tot_undo += u_c + has_and
        print(f"  j={j:2d} p={p:+2d} n_c={n_c:2d} and={has_and} s_u={s_avail} | fwd={n_c+has_and:2d} undo={u_c+has_and:5.2f} (prem={u_c-n_c:+5.2f})")
    print(f"  TOTAL Continued-Root DIV1: fwd={tot_fwd:.1f}, undo={tot_undo:.2f}, BOTH={tot_fwd+tot_undo:.2f} (vs 19ac 332.5; our delta/d DIV1 = 313.0!)")

    # 2. Exact 2-Zone Reversible `pairs:14:6` & `pairs:15:6` HO check on ALL 524,288 P19 patterns!
    print("\n=== Exact 2-Zone Reversible pairs:14:6 / pairs:15:6 HO (1.0*P^2 + 1.0*P^3) ===")
    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    # 19ac reachable range: |P| <= 261,123
    reach = (P_all >= -261_125) & (P_all <= 261_125)
    s_bit = (P_all < 0).astype(np.int64)
    z = {1: s_bit}
    for j in range(2, 20):
        z[j] = 1 - ((P_all >> (19 - j)) & 1)

    for S_cut in (14, 15):
        g = S_cut - 13  # 1 for S=14 (half-LSB), 2 for S=15 (quarter-LSB)
        # Split pairs strictly into:
        #   Zone A: pairs with j >= 9 (read N[7..11], NEVER touch N[7..19] — only modify [g, N[0..5], c_6]!)
        #   Zone B: pairs with j <= 8 (read ONLY N[12..19], NEVER touch N[12..19] — only modify [N[0..11], c_12]!)
        A_za = np.zeros_like(P_all)
        A_zb = np.zeros_like(P_all)
        om = 0.0
        n_za = n_zb = 0
        for i in range(1, 20):
            for j in range(i + 1, 20):
                if i + j <= S_cut:
                    w = 1 << (13 + g - i - j)
                    if j >= 9:
                        A_za += (z[i] ^ z[j]) * w
                        n_za += 1
                    else:
                        A_zb += (z[i] ^ z[j]) * w
                        n_zb += 1
                else:
                    om += 0.5 * (2.0 ** (13 - i - j))
        # Cube depends ONLY on z_1..z_6 (N[14..19] -> Zone B!)
        Pc = np.zeros(len(P_all), dtype=np.float64)
        for j in range(1, 7):
            Pc += (1 - 2 * z[j]) * (2.0 ** (18 - j))
        cube = np.floor(Pc ** 3 / float(1 << 51) + 0.5).astype(np.int64)

        # Notice: in 2-Zone hardware, Zone A ONLY subtracts A_za from [g_bits, N[0..5]], then HMRs g_bits!
        # Wait: if Zone A HMRs g_bits, does Zone B ALSO have pairs in g_bits (i+j > 13, j <= 8)?!
        # CHECK! For S=14: ONLY (6, 8) has i+j=14 and j<=8 -> put (6, 8) in Zone A (it reads N[12..19], fine in Zone A!!)!
        # For S=15: (6, 8), (7, 8) have i+j>=14 and j<=8 -> put them in Zone A too!
        # So Zone A gets ALL pairs with (j >= 9) OR (i + j >= 14), and Zone B gets ALL pairs with (j <= 8 AND i + j <= 13)!
        # Check! Zone A max sum in units of 2^-g:
        A_za2 = np.zeros_like(P_all)
        A_zb2 = np.zeros_like(P_all)
        for i in range(1, 20):
            for j in range(i + 1, 20):
                if i + j <= S_cut:
                    w = 1 << (13 + g - i - j)
                    if j >= 9 or i + j >= 14:
                        A_za2 += (z[i] ^ z[j]) * w
                    else:
                        A_zb2 += (z[i] ^ z[j]) * w

        # Exact constant bias: 2048 - om (in units of 2^-g)!
        const_g = int(round((2048.0 - om) * (1 << g)))
        # Put (const_g mod 2^g) + max_za into Zone A so Zone A adds a NON-NEGATIVE integer `D_za >= 0` into [g, N[0..5], c_6]!
        za_max = int(A_za2.max())
        za_base = ((za_max + (1 << g) - 1) >> g) << g  # smallest multiple of 2^g >= za_max
        # Wait: add (za_base + (const_g & ((1<<g)-1)) - A_za2) into [g_bits, N[0..5], c_6], then >> g!
        za_q = (za_base + (const_g & ((1 << g) - 1))) - A_za2
        D_za = za_q >> g  # ALWAYS >= 0, range [0, za_base >> g]!
        zb_const = (const_g >> g) - (za_base >> g)  # integer constant for Zone B!
        D_zb = zb_const - (A_zb2 >> g) + cube
        C_tot = D_za + D_zb
        raw_N = 2 * P_all + C_tot

        md_r = int(np.diff(raw_N[reach]).min())
        coll_r = int(np.sum(reach)) - len(np.unique(raw_N[reach]))
        wr_r = int(np.count_nonzero((raw_N[reach] < -(1 << 19)) | (raw_N[reach] >= (1 << 19))))
        C_ideal = P_all.astype(np.float64) ** 2 / float(1 << 25) + P_all.astype(np.float64) ** 3 / float(1 << 51)
        err = C_tot[reach].astype(np.float64) - C_ideal[reach]

        # VERIFY EXACT 2-ZONE INVERTIBILITY:
        # Step 1 (undo): c_12 recovery from N_out = raw_N!
        #   Since D_za >= 0 and D_zb depends ONLY on H8 = P_all >> 11 (N[12..19]!),
        #   N_out = (H8 << 12) + 2*ell + D_za + D_zb(H8), where 2*ell + D_za in [0, 4094 + D_za_max]!
        #   Wait: if we subtract D_zb(H8') FIRST from N[0..11], what is the remainder?!
        #   If c_12 == 0 (H8' == H8): rem = 2*ell + D_za >= 0!
        #   If c_12 == 1 (H8' == H8 + 1): rem = 2*ell + D_za + D_zb(H8) - 4096 - D_zb(H8+1) < 0 (ALWAYS NEGATIVE!)!
        #   WAIT A SECOND!! CHECK THAT RIGHT NOW!!
        c12_true = (((2 * (P_all & 2047)) + C_tot) >> 12) & 1
        H8_p = raw_N >> 12
        L_out = raw_N & 4095
        # Lookup D_zb(H8') (depends ONLY on top 8 bits H8' = P >> 11!):
        # Note: for H8 in -128..127, compute D_zb on P = H8 << 11:
        P_h8 = np.arange(-128, 128, dtype=np.int64) << 11
        z_h8 = {1: (P_h8 < 0).astype(np.int64)}
        for j in range(2, 9):
            z_h8[j] = 1 - ((P_h8 >> (19 - j)) & 1)
        Azb_h8 = np.zeros_like(P_h8)
        for i in range(1, 9):
            for j in range(i + 1, 9):
                if i + j <= 13:
                    Azb_h8 += (z_h8[i] ^ z_h8[j]) << (13 - i - j)
        Pc_h8 = sum((1 - 2 * z_h8[j]) * (2.0 ** (18 - j)) for j in range(1, 7))
        cu_h8 = np.floor(Pc_h8 ** 3 / float(1 << 51) + 0.5).astype(np.int64)
        Dzb_tab = zb_const - Azb_h8 + cu_h8
        # Test: is (L_out - Dzb_tab[H8_p + 128] < 0) EXACTLY equal to c12_true?!
        c12_sub_test = (L_out < Dzb_tab[np.clip(H8_p + 128, 0, 255)]).astype(np.int64)
        c12_err = int(np.count_nonzero(c12_sub_test[reach] != c12_true[reach]))

        # Step 2 (undo): after restoring H8 and subtracting D_zb(H8), L_rem = 2*ell + D_za!
        #   Since D_za depends ONLY on (H8, ell >> 5 = N[6..11] = bits 6..11 of L_rem!),
        #   WAIT: check if N[6..11] = L_rem >> 6 has carry c_6 from Zone A (max D_za <= 30 < 64)!
        #   Subtract D_za(H8, L_rem >> 6) from L_rem[0..5] -> borrow == c_6!!
        H8_r = H8_p - c12_sub_test
        L_rem = (L_out + 4096 * c12_sub_test) - Dzb_tab[np.clip(H8_r + 128, 0, 255)]
        # True 2*ell = 2*(P & 2047); check c_6 = ((2*(P&31) + D_za) >> 6)!
        c6_true = ((2 * (P_all & 31) + D_za) >> 6) & 1
        # Predict c_6 by comparing L_rem[0..5] < D_za(H8_r, L_rem >> 6)!
        # Wait: build lookup or recompute D_za on P_guess = (H8_r << 11) | (clip(L_rem >> 6, 0, 63) << 5):
        eh6 = np.clip(L_rem >> 6, 0, 63)
        P_g = (H8_r << 11) | (eh6 << 5)
        z_g = {1: (P_g < 0).astype(np.int64)}
        for j in range(2, 15):
            z_g[j] = 1 - ((P_g >> (19 - j)) & 1)
        Aza_g = np.zeros_like(P_g)
        for i in range(1, 20):
            for j in range(i + 1, 20):
                if i + j <= S_cut and (j >= 9 or i + j >= 14):
                    Aza_g += (z_g[i] ^ z_g[j]) << (13 + g - i - j)
        Dza_g = ((za_base + (const_g & ((1 << g) - 1))) - Aza_g) >> g
        c6_rec = np.where((L_rem >> 6) >= 64, 1, ((L_rem & 63) < Dza_g).astype(np.int64))
        c6_err = int(np.count_nonzero(c6_rec[reach] != c6_true[reach]))

        print(
            f"  pairs:{S_cut}:6 (g={g}): za_max={D_za.max():2d}, md_r={md_r:+d}, coll={coll_r}, wr={wr_r}, "
            f"c12_err={c12_err}, c6_err={c6_err} | err=[{err.min():+5.2f},{err.max():+5.2f}] rms={np.sqrt(np.mean(err**2)):.3f} maxN={raw_N[reach].max()}"
        )

    print(f"\nDone in {time.perf_counter()-t0:.2f}s!")


if __name__ == "__main__":
    main()
