"""design_ho_c18_exact.py — Exact word packing, Toffoli count, and carry-recovery design for 2-Zone pairs:15:H4 (off=0, sh=2)."""
from __future__ import annotations

import numpy as np

CUBE_H4 = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7], dtype=np.int64)


def main():
    # 1. Enumerate exact Zone A and Zone B pairs for S=15!
    za_by_p = {}
    zb_by_p = {}
    om = 0.0
    za_max = 0
    for i in range(1, 20):
        for j in range(i + 1, 20):
            if i + j <= 15:
                p_idx = 15 - i - j
                if j >= 9 or i + j >= 14:
                    za_by_p.setdefault(p_idx, []).append((i, j))
                    za_max += (1 << p_idx)
                else:
                    zb_by_p.setdefault(p_idx - 2, []).append((i, j))
            else:
                om += 0.5 * (2.0 ** (13 - i - j))

    print("=== ZONE A PAIRS (j >= 9 or i+j >= 14, shift=0 in 2^-2 units, max =", za_max, ") ===")
    for p in sorted(za_by_p):
        print(f"  bit {p} (wt 2^{p-2:+d}): {len(za_by_p[p]):2d} pairs -> {za_by_p[p]}")

    print("\n=== ZONE B PAIRS (j <= 8 and i+j <= 13, shift=2 -> integer units!) ===")
    for p in sorted(zb_by_p):
        print(f"  bit {p} (wt 2^{p:+d}): {len(zb_by_p[p]):2d} pairs -> {zb_by_p[p]}")

    const_g = int(round((2048.0 - om) * 4.0))
    za_base = ((za_max + 3) >> 2) << 2
    rem_g = (const_g + 2) & 3
    zb_const = (const_g >> 2) - (za_base >> 2)
    print(f"\nconst_g={const_g}, za_max={za_max}, za_base={za_base}, rem_g={rem_g}, zb_const={zb_const}")
    print(f"Zone A: D_za = (({za_base + rem_g}) - A_za) >> 2 = (({za_base + rem_g - za_max}) + sum(~(z_i^z_j)<<p)) >> 2")
    print(f"  const_za = {za_base + rem_g - za_max} (binary {bin(za_base + rem_g - za_max)})!")

    # Compute exact zb_max and D_zb = (zb_const - zb_max) + sum(~(z_i^z_j)<<p) + cube!
    zb_max = sum(len(ps) * (1 << p) for p, ps in zb_by_p.items())
    print(f"Zone B: zb_max={zb_max}, zb_const - zb_max = {zb_const - zb_max}")
    # Note: cube(s, H4) = CUBE_H4[H4] if s==0 else -CUBE_H4[H4] = (c0,c1,c2) if s==0 else (~c0,~c1,~c2) - 7 + 8?
    # Wait: if s==0: +c; if s==1: -c = (~c + 1) - 8 = (c ^ s) + s - 8*s!
    # Check: c in 0..7!
    #   s=0: +(c)         = (c ^ 0) + 0 - 0 = +c
    #   s=1: -(c) = 7-c-7 = (c ^ 7) + 1 - 8 = -c!!
    # So cube = (c ^ (7*s)) + s - 8*s = (c0^s) + 2*(c1^s) + 4*(c2^s) + s - 8*s!
    # And -8*s = 8*(~s) - 8! So cube = -8 + (c0^s) + 2*(c1^s) + 4*(c2^s) + s + 8*(~s)! (ALL NON-NEGATIVE!!)
    print(f"  With non-negative cube (-8 + (c^7s) + s + 8*~s): base_zb = zb_const - zb_max - 8 = {zb_const - zb_max - 8}")
    print(f"  base_zb mod 4096 = {(zb_const - zb_max - 8) % 4096} ({bin((zb_const - zb_max - 8) % 4096)})!")

    # Check exact value ranges over ALL 2^19 P19 patterns!
    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    s = (P_all < 0).astype(np.int64)
    M = np.where(s == 1, -P_all - 1, P_all)
    H4 = (M >> 14) & 15
    z = {1: s}
    for j in range(2, 20):
        z[j] = 1 - ((P_all >> (19 - j)) & 1)

    A_za = np.zeros_like(P_all)
    for p, ps in za_by_p.items():
        for i, j in ps:
            A_za += (z[i] ^ z[j]) << p
    A_zb = np.zeros_like(P_all)
    for p, ps in zb_by_p.items():
        for i, j in ps:
            A_zb += (z[i] ^ z[j]) << p
    D_za = ((za_base + rem_g) - A_za) >> 2
    cube = np.where(s == 0, CUBE_H4[H4], -CUBE_H4[H4])
    D_zb = zb_const - A_zb + cube
    C_tot = D_za + D_zb
    raw_N = 2 * P_all + C_tot

    print(f"\nExact ranges over ALL 524,288 P19 patterns:")
    print(f"  D_za : [{D_za.min()}, {D_za.max()}]")
    print(f"  D_zb : [{D_zb.min()}, {D_zb.max()}]")
    print(f"  C_tot: [{C_tot.min()}, {C_tot.max()}]")

    # Check H8 = P_all >> 11 (-128..127), D_zb(H8), and delta_Dzb = D_zb(H8+1) - D_zb(H8)!
    idx_h8 = (np.arange(-128, 128, dtype=np.int64) << 11) + (1 << 18)
    Dzb_h8 = D_zb[idx_h8]
    Dza_e0 = D_za[idx_h8]
    C_e0 = C_tot[idx_h8]
    diff_Dzb = np.diff(Dzb_h8)
    print(f"  Dzb(H8) range: [{Dzb_h8.min()}, {Dzb_h8.max()}]")
    print(f"  Dza(H8, eh6=0) range: [{Dza_e0.min()}, {Dza_e0.max()}]")
    print(f"  C_e0(H8) range: [{C_e0.min()}, {C_e0.max()}]")
    print(f"  diff_Dzb = Dzb(H8+1) - Dzb(H8) range: [{diff_Dzb.min()}, {diff_Dzb.max()}]")

    # Check: does c_12 EVER carry past N[17] (into N[18] or N[19]) on reachable P19 [-261650..260650]?
    reach = (P_all >= -261650) & (P_all <= 260650)
    H8_in = P_all[reach] >> 11
    H8_out = raw_N[reach] >> 12
    c12 = H8_out - H8_in
    print(f"  c12 values on reachable P19: {np.unique(c12)} (rate={np.mean(c12):.4f})")
    xor_h8 = (H8_in & 255) ^ (H8_out & 255)
    for b in range(8):
        cnt = int(np.count_nonzero((xor_h8 >> b) & 1))
        print(f"    H8 bit {b} (N[{12+b}]) flipped by c12: {cnt} times")

    # Check: after subtracting D_zb(H8') from N[0..11], when is c12 != b_zb?
    L_out = raw_N[reach] & 4095
    H8_p = H8_out
    Dzb_p = Dzb_h8[H8_p + 128]
    b_zb = (L_out < Dzb_p).astype(np.int64)
    L_1 = (L_out - Dzb_p) & 4095
    mism = (b_zb != c12)
    print(f"  After sub D_zb(H8'): b_zb != c12 on {int(np.sum(mism))} / {int(np.sum(reach))} patterns!")
    if np.any(mism):
        print(f"    On mism: c12={np.unique(c12[mism])}, b_zb={np.unique(b_zb[mism])}, L_1 range=[{L_1[mism].min()}, {L_1[mism].max()}]")
        # Check exact condition: ~b_zb & (L_1 < D_za(H8', 0))!
        c12_rec = b_zb ^ ((1 - b_zb) & (L_1 < Dza_e0[H8_p + 128]))
        print(f"    With ~b_zb & (L_1 < Dza_e0(H8')): mismatches = {int(np.count_nonzero(c12_rec != c12))}!")

    # Check if 2*(P19 & 2047) + D_za EVER exceeds 4095!
    l_za = 2 * (P_all[reach] & 2047) + D_za[reach]
    print(f"  2*(P19 & 2047) + D_za range: [{l_za.min()}, {l_za.max()}], >=4096 count: {int(np.count_nonzero(l_za >= 4096))}")

    # Check: can we test exact bit-level carry into N[12] from Zone A + Zone B?
    # Note: in Zone A: D_za = (3 + sum_{p=0..4} ~(z_i^z_j)<<p) >> 2!
    # Wait: 2*(P19 & 31) + D_za = (2*4*(P19 & 31) + 3 + sum_{Za}) >> 2!
    # Look at the 2 guard bits g0, g1!
    # If we put [g0, g1, N[0..5], c6] where N[0] starts 0, N[1..5] = P19[0..4]:
    # Initial value of [g0, g1, N[0..5]] = 4 * (2 * (P19 & 31)) = 8 * (P19 & 31)!
    # Adding (3 + sum_{Za}) gives: 8*(P19 & 31) + za_q!
    # Dividing by 4 (dropping g0, g1) gives: 2*(P19 & 31) + (za_q >> 2) = 2*(P19 & 31) + D_za!!
    # EXACT!! Wait: check if [g0, g1, N[0..5], c6] ever overflows 9 bits (512)!
    max_za_reg = 8 * 31 + (za_base + rem_g)
    print(f"  Max Zone-A 9-bit register value = 8*31 + {za_base+rem_g} = {max_za_reg} (< 512: {max_za_reg < 512})!")
    # Check bit counts of Zone A words (using bit-0 skip or cin!)
    # Zone A column heights:
    za_h = {p: len(ps) for p, ps in za_by_p.items()}
    print(f"  Zone A column heights (bits 0..4): {za_h}")
    zb_h = {p: len(ps) for p, ps in zb_by_p.items()}
    print(f"  Zone B column heights (bits 0..10): {zb_h}")


if __name__ == "__main__":
    main()
