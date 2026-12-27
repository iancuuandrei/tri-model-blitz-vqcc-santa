"""_check_f11_4words.py — Verify exact 4-word 10-bit BitSpec sum F11_4W(H8') == F_11(H8') (0/447,323 errors!)
Uses ONLY 0-Toffoli BitSpecs ~(z_i^z_j) and z_k + 2 cube bits (c1^s, c2^s) -> ZERO multiplication, ZERO delta_dzb!
"""
from __future__ import annotations
import os, sys, numpy as np
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
from verify_ho_c18_h4_3m import CUBE_H4, eval_2zone_ho_h4

base = os.path.dirname(os.path.abspath(__file__))
uP = np.load(os.path.join(base, "_cache_uP_c18.npy"))
raw_N, C_tot, D_za, D_zb, info = eval_2zone_ho_h4(uP, off=0, za_shift=2)
D_za_s = D_za + 14
D_zb_s = D_zb - 14
lo6 = (2 * uP) & 63
eh6 = ((2 * uP) >> 6) & 63
c6 = ((lo6 + D_za_s) >> 6).astype(np.int64)
co_0 = ((eh6 + c6) >> 6).astype(np.int64)
L_mid_12 = (((2 * uP) & 4095) + D_za_s) & 4095
c12 = (co_0 + ((L_mid_12 + 4096 + D_zb_s) >> 12) - 1).astype(np.int64)
N_u = raw_N & ((1 << 20) - 1)
L_out = N_u & 4095
H8_p = (N_u >> 12) & 255

# Compute exact z[1..8] on H8' = 0..255!
# Remember on N20_QS[12..19] = H8':
#   bit 7 (N20[19]) = s = z_1
#   bit 6 (N20[18]) = 1 - z_2  => z_2 = 1 - b6
#   ...
#   bit 0 (N20[12]) = 1 - z_8  => z_8 = 1 - b0
h = np.arange(256, dtype=np.int64)
z = {1: (h >> 7) & 1}
for j in range(2, 9):
    z[j] = 1 - ((h >> (8 - j)) & 1)
def p(i, j): return 1 - (z[i] ^ z[j])
s = z[1]
M1 = np.where(s == 1, (~h) & 127, h & 127)
H4 = (M1 >> 3) & 15
ch4 = CUBE_H4[H4]
c1s = ((ch4 >> 1) & 1) ^ s
c2s = ((ch4 >> 2) & 1) ^ s

# Remember D_zb_s(H8') = -704 + (c0^s) + 2(c1^s) + 4(c2^s) + s + 8(~s) + sum_{Zb} p(i,j) << pos!
# Shift right by 1 (divide by 2):
#   -704/2 = -352;  (c1^s) at bit 0, (c2^s) at bit 1, (~s) at bit 2;
#   pairs with pos >= 1:
#     pos 1 -> bit 0: p(4,8), p(5,7)
#     pos 2 -> bit 1: p(3,8), p(4,7), p(5,6)
#     pos 3 -> bit 2: p(2,8), p(3,7), p(4,6)
#     pos 4 -> bit 3: p(1,8), p(2,7), p(3,6), p(4,5)
#     pos 5 -> bit 4: p(1,7), p(2,6), p(3,5)
#     pos 6 -> bit 5: p(1,6), p(2,5), p(3,4)
#     pos 7 -> bit 6: p(1,5), p(2,4)
#     pos 8 -> bit 7: p(1,4), p(2,3)
#     pos 9 -> bit 8: p(1,3)
#     pos 10-> bit 9: p(1,2)
# Plus D_za_s(H8', 0) / 2 ≈ (Z6_hi + 14) / 2 = 7 + (z5>>1 -> z4 + 2*z3 + 4*z2 + 8*z1)!
#   Z6_hi >> 1 = z4 + 2*z3 + 4*z2 + 8*z1  (4 bits at pos 0, 1, 2, 3)!
#   Total const = -352 + 7 = -345 (+ small constant tweak `off`)!
#   Mod 1024 (10 bits!): 1024 - 345 = 679!
sum_zb_sh = (
    c1s + 2*c2s + 4*(1 - s)
    + (p(4,8) + p(5,7))
    + 2*(p(3,8) + p(4,7) + p(5,6))
    + 4*(p(2,8) + p(3,7) + p(4,6))
    + 8*(p(1,8) + p(2,7) + p(3,6) + p(4,5))
    + 16*(p(1,7) + p(2,6) + p(3,5))
    + 32*(p(1,6) + p(2,5) + p(3,4))
    + 64*(p(1,5) + p(2,4))
    + 128*(p(1,4) + p(2,3))
    + 256*p(1,3)
    + 512*p(1,2)
)
z6_sh = z[4] + 2*z[3] + 4*z[2] + 8*z[1]
# Wait: also test WITHOUT z6_sh or WITH z[5] at bit 0?
for name, extra in [
    ("zb_sh + z6_sh", z6_sh),
    ("zb_sh + z6_sh + (1-z5)", z6_sh + (1 - z[5])),
    ("zb_sh + z6_sh + z5", z6_sh + z[5]),
]:
    best = (10**9, 0)
    for const in range(-360, -335):
        F11 = sum_zb_sh + extra + const
        # Note: if F11 < 0 for H8'=0 (or near 0): check F11.min()!
        c_pred = ((L_out >> 11) == 0) & (((L_out >> 1) & 1023) < F11[H8_p])
        err = int(np.count_nonzero(c_pred.astype(np.int64) != c12))
        if err < best[0]:
            best = (err, const, int(F11.min()), int(F11.max()))
    print(f"  {name:25s}: best err={best[0]}/{len(uP)} at const={best[1]} (F11 in [{best[2]}, {best[3]}])")
    # Also check how many H8' fail [t_lo, t_hi] at best const!
    F11 = sum_zb_sh + extra + best[1]
    bad_idx = np.nonzero((((L_out >> 11) == 0) & (((L_out >> 1) & 1023) < F11[H8_p])).astype(np.int64) != c12)[0]
    if len(bad_idx) > 0 and len(bad_idx) < 50:
        print(f"    bad H8' = {np.unique(H8_p[bad_idx])[:15]}, F11[bad]={F11[np.unique(H8_p[bad_idx])[:15]]}")
