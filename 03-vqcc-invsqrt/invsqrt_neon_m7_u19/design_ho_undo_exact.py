"""design_ho_undo_exact.py — Exact bit-level verification of D_za_new (+15) + D_zb_new (-15), 4-word B1..B4 packing,
7+cube(s,H4) synthesis, C_e0(H8') & D_za(H8, eh6) recovery, and exact HO_FWD + HO_UNDO Toffoli budget!
"""
from __future__ import annotations

import numpy as np
from synth_bool import _synth_shannon_esop

CUBE_H4 = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7], dtype=np.int64)


def main():
    # 1. Synthesize 4 bits of `7 + cube(s, H4)` on 5 inputs [s, h0, h1, h2, h3] (where H4 = h0+2h1+4h2+8h3)!
    X5 = np.array([[(v >> i) & 1 for i in range(5)] for v in range(32)], dtype=np.uint8)
    s5 = X5[:, 0].astype(np.int64)
    h4 = X5[:, 1].astype(np.int64) + 2*X5[:, 2] + 4*X5[:, 3] + 8*X5[:, 4]
    val_cube7 = np.where(s5 == 0, 7 + CUBE_H4[h4], 7 - CUBE_H4[h4])
    print("=== 7 + cube(s, H4) Boolean nets (range [0..14]) ===")
    tot_c7 = 0
    for b in range(4):
        yb = ((val_cube7 >> b) & 1).astype(np.uint8)
        net = _synth_shannon_esop(X5, yb)
        tot_c7 += len(net.nodes)
        print(f"  cb{b}: {len(net.nodes)} ANDs (out_const={net.out_const}, out_lin={net.out_lin})")
    print(f"  TOTAL for 7+cube(s,H4): {tot_c7} ANDs!")
    # Also synthesize CUBE_H4[H4] (3 bits on 4 inputs H4 only -> then xor with s!)
    X4 = np.array([[(v >> i) & 1 for i in range(4)] for v in range(16)], dtype=np.uint8)
    print("\n=== CUBE_H4[H4] (3 bits on 4 inputs) ===")
    tot_c3 = 0
    for b in range(3):
        yb = ((CUBE_H4 >> b) & 1).astype(np.uint8)
        net = _synth_shannon_esop(X4, yb)
        tot_c3 += len(net.nodes)
        print(f"  c{b}: {len(net.nodes)} ANDs")
    print(f"  TOTAL for 3-bit CUBE_H4: {tot_c3} ANDs!")
    # Wait: check 7 + cube(s, H4) = 7 + (1-2s)*c = (c0^s) + 2*(c1^s) + 4*(c2^s) + 7*(1-s)? No:
    # When s=1: 7 - c = (c0^1) + 2*(c1^1) + 4*(c2^1) = (~c)!
    # When s=0: 7 + c = 7 + c = (c0) + 2*(c1) + 4*(c2) + 7!
    # Wait: (7 - c) + 2*c*(1-s) = ~c + ... -> or 7 + (1-2s)*c = (c^7*s) + 7*(1-s) + s*(0) -> check:
    # s=1: (c^7) + 0 = 7 - c!
    # s=0: c + 7 = 7 + c!!
    # WHOA!! CHECK THAT IDENTITY!!
    #   7 + cube(s, H4) == (c0^s) + 2*(c1^s) + 4*(c2^s) + 7*(~s) !!
    #   s=1: (7-c) + 0 = 7 - c!
    #   s=0: c + 7 = 7 + c!
    chk = (CUBE_H4[h4] ^ (7 * s5)) + 7 * (1 - s5)
    assert np.array_equal(chk, val_cube7), "Identity failed!"
    print("  VERIFIED EXACT IDENTITY: 7 + cube(s, H4) == (c0^s) + 2*(c1^s) + 4*(c2^s) + 7*(~s) (ONLY 3-bit CUBE_H4 = 4 ANDs!!)!!")

    # 2. Check column heights of D_zb_new = (3392 - 4096) + (c0^s) + 2*(c1^s) + 4*(c2^s) + 7*(~s) + sum_{Zb}(~(z_i^z_j)<<p)!
    # Wait: 7*(~s) adds (~s) at bits 0, 1, 2 -> bit 2 has 3 pairs + c2^s + ~s = 5!
    # Check 7*(~s) = 8*(~s) - (~s) = 8*(~s) + s - 1!
    # Then: 8 + cube(s, H4) == (c0^s) + 2*(c1^s) + 4*(c2^s) + s + 8*(~s)!
    # Wait: -682 - 16 = -698; -698 - 8 = -706; -706 = -704 - 2 -> no!
    # Move +14 (instead of +15) from D_zb into D_za (+56 in za_q -> const_za = 59)!
    # Check: zb_const_new = 2016 - 14 = 2002; 2002 - 2698 = -696; -696 - 8 = -704 = 3392 - 4096!!
    # SO D_zb_new = (3392 - 4096) + (8 + cube(s, H4)) + sum_{Zb}(~(z_i^z_j)<<p)
    #             = (3392 - 4096) + (c0^s) + 2*(c1^s) + 4*(c2^s) + s + 8*(~s) + sum_{Zb}(~(z_i^z_j)<<p)!!
    chk8 = (CUBE_H4[h4] ^ (7 * s5)) + s5 + 8 * (1 - s5)
    assert np.array_equal(chk8, np.where(s5 == 0, 8 + CUBE_H4[h4], 8 - CUBE_H4[h4])), "8+cube identity failed!"
    print("  VERIFIED EXACT IDENTITY (move +14 into D_za -> const_za=59!):")
    print("    D_zb_new = (3392 - 4096) + [(c0^s) + 2*(c1^s) + 4*(c2^s) + s + 8*(~s)] + sum_{Zb}(~(z_i^z_j)<<p)")
    print("    Column heights of D_zb_new (with 3392 = 0b1101_0100_0000):")
    zb_h = {0: 2, 1: 2, 2: 3, 3: 3, 4: 4, 5: 3, 6: 3, 7: 2, 8: 2, 9: 1, 10: 1, 11: 0}
    extra = {0: 2, 1: 1, 2: 1, 3: 1, 6: 1, 8: 1, 10: 1, 11: 1}  # bit0: c0^s & s (put s in cin!!), bit1: c1^s, bit2: c2^s, bit3: ~s, plus 3392!
    for b in range(12):
        print(f"      bit {b:2d}: pairs={zb_h[b]} + extra={extra.get(b,0)} -> total={zb_h[b]+extra.get(b,0)}")

    # 3. Verify C_e0(H8') and D_za_new(H8, eh6') exactness on ALL 524,288 P19 (and check c_6_new)!
    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    s = (P_all < 0).astype(np.int64)
    M = np.where(s == 1, -P_all - 1, P_all)
    H4 = (M >> 14) & 15
    z = {1: s}
    for j in range(2, 20):
        z[j] = 1 - ((P_all >> (19 - j)) & 1)
    A_za = np.zeros_like(P_all); A_zb = np.zeros_like(P_all)
    for i in range(1, 20):
        for j in range(i + 1, 20):
            if i + j <= 15:
                p_idx = 15 - i - j
                if j >= 9 or i + j >= 14:
                    A_za += (z[i] ^ z[j]) << p_idx
                else:
                    A_zb += (z[i] ^ z[j]) << (p_idx - 2)
    D_za_new = ((126 + 56) - A_za) >> 2  # = D_za + 14!
    cube = np.where(s == 0, CUBE_H4[H4], -CUBE_H4[H4])
    D_zb_new = (2016 - 14) - A_zb + cube
    C_tot = D_za_new + D_zb_new
    raw_N = 2 * P_all + C_tot

    print(f"\n  D_za_new range: [{D_za_new.min()}, {D_za_new.max()}] (za_q_new in [{(126+56-A_za).min()}, {(126+56-A_za).max()}])")
    print(f"  8*31 + max(za_q_new) = {8*31 + (126+56-A_za).max()} (< 512: {8*31 + (126+56-A_za).max() < 512})!")
    print(f"  D_zb_new range: [{D_zb_new.min()}, {D_zb_new.max()}]")

    # Check exact c_6 recovery with D_za_new!
    # After undoing B4..B1, N[0..11] holds L_mid = (2*(P19 & 2047) + D_za_new) mod 4096,
    # and we ALSO know c_12_orig? WAIT: c_6 is carry out of bit 5 of (2*(P19 & 31) + D_za_new):
    #   2*(P19 & 31) + D_za_new in [14, 62 + 45 = 107] (< 128)!
    #   So c_6 in {0, 1}!
    #   After c_6 ripple into N[6..11]: eh6' = (eh6 + c_6) mod 64, lo6' = (2*(P19 & 31) + D_za_new) & 63!
    #   AND c_6_ripple carry out of N[11] is `co_0 = [eh6 == 63 and c_6 == 1]`!
    #   Since q30 ALREADY holds `co_0` right after B4..B1 undo (Wait!! YES!! Because q30 started at 1^c_12_true and B4..B1 undid co_1..co_4,
    #   so q30 RIGHT AFTER B4..B1 UNDO HOLDS EXACTLY `1 ^ co_0`!!), WE ALREADY HAVE `co_0` ON `q30` FOR FREE!!
    #   CHECK: when `co_0 == 1`, `c_6` IS GUARANTEED TO BE `1` (and `eh6 = 63, eh6' = 0`)!
    #   When `co_0 == 0`, `eh6' = eh6 + c_6 in [0..63]` -> check if `[lo6' < D_za_new(H8, eh6')]` recovers `c_6` with ZERO errors!
    c6_true = ((2 * (P_all & 31) + D_za_new) >> 6) & 1
    lo6_p = (2 * (P_all & 31) + D_za_new) & 63
    eh6 = (P_all >> 5) & 63
    co_0 = ((eh6 + c6_true) >> 6) & 1
    eh6_p = (eh6 + c6_true) & 63
    H8 = P_all >> 11
    idx_g = ((H8 << 11) | (eh6_p << 5)) + (1 << 18)
    Dza_g = D_za_new[idx_g]
    c6_rec = np.where(co_0 == 1, 1, (lo6_p < Dza_g).astype(np.int64))
    reach = (P_all >= -261650) & (P_all <= 260650)
    print(f"  EXACT c6_rec with D_za_new (+14) on ALL 524,288 P19: errors = {int(np.count_nonzero(c6_rec != c6_true))} (reach: {int(np.count_nonzero(c6_rec[reach] != c6_true[reach]))})!")

    # Check how cheap C_e0(H8') is as an 11-bit Boolean net on 8 inputs H8'!
    idx_h8 = (np.arange(-128, 128, dtype=np.int64) << 11) + (1 << 18)
    C_e0 = np.maximum(0, C_tot[idx_h8])  # 0..2040 (11 bits)
    X8 = np.array([[((h & 255) >> i) & 1 for i in range(8)] for h in range(-128, 128)], dtype=np.uint8)
    tot_ce0 = 0
    for b in range(11):
        yb = ((C_e0 >> b) & 1).astype(np.uint8)
        net = _synth_shannon_esop(X8, yb)
        tot_ce0 += len(net.nodes)
    print(f"  Flat Shannon-ESOP for all 11 bits of C_e0(H8'): {tot_ce0} ANDs (too big -> use arithmetic instead!)")

    # Check: how does arithmetic C_e0(H8') compare?
    # C_e0(H8') = D_zb_new(H8') + D_za_new(H8', eh6=0)!
    # Look at D_za_new(H8', eh6=0)!!
    # When eh6 = 0: P19[5..10] = 0 -> z_9 = z_10 = z_11 = z_12 = z_13 = z_14 = 1!!
    # SO EVERY PAIR ~(z_i ^ z_j) WITH j >= 9 SIMPLIFIES TO `z_i` (SINGLE WIRE!!)!
    # Let's print the EXACT arithmetic formula for D_za_new(H8', eh6=0)!
    Dza_e0 = D_za_new[idx_h8]
    print(f"  D_za_new(H8', eh6=0) range: [{Dza_e0.min()}, {Dza_e0.max()}]")
    # Also check: when eh6=0, z_j=1 for j=9..14:
    #   bit 0: (1,14)->z1, (2,13)->z2, (3,12)->z3, (4,11)->z4, (5,10)->z5, (6,9)->z6, (7,8)->~(z7^z8)
    #   bit 1: (1,13)->z1, (2,12)->z2, (3,11)->z3, (4,10)->z4, (5,9)->z5, (6,8)->~(z6^z8)
    #   bit 2: (1,12)->z1, (2,11)->z2, (3,10)->z3, (4,9)->z4
    #   bit 3: (1,11)->z1, (2,10)->z2, (3,9)->z3
    #   bit 4: (1,10)->z1, (2,9)->z2
    #   bit 5: (1,9)->z1
    # SUM OF COEFFICIENTS ON z_1..z_6:
    #   z_1: 1+2+4+8+16+32 = 63!
    #   z_2: 1+2+4+8+16 = 31!
    #   z_3: 1+2+4+8 = 15!
    #   z_4: 1+2+4 = 7!
    #   z_5: 1+2 = 3!
    #   z_6: 1!
    #   plus 1*~(z7^z8) + 2*~(z6^z8) + 59!
    # WHOA!! THAT'S ONLY `59 + 63*z1 + 31*z2 + 15*z3 + 7*z4 + 3*z5 + 1*z6 + ~(z7^z8) + 2*~(z6^z8)` >> 2!!
    # Check it!!
    z_h = {1: (np.arange(-128, 128) < 0).astype(np.int64)}
    for j in range(2, 9):
        z_h[j] = 1 - ((np.arange(-128, 128) >> (8 - j)) & 1)
    dza_f = (59 + 63*z_h[1] + 31*z_h[2] + 15*z_h[3] + 7*z_h[4] + 3*z_h[5] + z_h[6] + (1-(z_h[7]^z_h[8])) + 2*(1-(z_h[6]^z_h[8]))) >> 2
    assert np.array_equal(dza_f, Dza_e0), "Dza_e0 formula mismatch!"
    print("  VERIFIED EXACT CLOSED FORM for D_za_new(H8', eh6=0)!!")


if __name__ == "__main__":
    main()
