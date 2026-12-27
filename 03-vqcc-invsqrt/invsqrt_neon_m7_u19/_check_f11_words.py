"""_check_f11_words.py — 0.5-second verification of exact 3-word F_11(H8') subtraction for c_12 on all 447,323 reachable uP!"""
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

# Test exact pair-word sum for F_11(H8') directly on 10 bits N[1..10] (no low-bit carry needed?!):
# Remember D_zb_s(H8') = -704 + (c0^s) + 2*(c1^s) + 4*(c2^s) + s + 8*(~s) + sum_{Zb} ~(z_i^z_j)<<p!
# WAIT A SECOND!! D_zb_s(H8') IS ALREADY A 4-WORD SUM (B1..B4)!
# What is (D_zb_s(H8') + 28) >> 1 ??
# Let's check `(D_zb_s(H8') + off) >> 1` vs `[t_lo, t_hi]`!!
# Compute D_zb_s evaluated at H8' (by calling eval_2zone_ho_h4 on P_h = H8' << 11)!
h_arr = np.arange(256, dtype=np.int64)
P_h = np.where(h_arr >= 128, (h_arr - 256) << 11, h_arr << 11)
_, _, D_za_h, D_zb_h, _ = eval_2zone_ho_h4(P_h, off=0, za_shift=2)
D_zb_s_h = D_zb_h - 14
D_za_s_h = D_za_h + 14

# Compute exact [t_lo, t_hi] on reachable uP:
F_lo = np.zeros(256, dtype=np.int64)
F_hi = np.full(256, 4096, dtype=np.int64)
for h in range(256):
    m = (H8_p == h)
    if not np.any(m): continue
    m1 = m & (c12 == 1)
    m0 = m & (c12 == 0)
    F_lo[h] = int(L_out[m1].max()) + 1 if np.any(m1) else 0
    F_hi[h] = int(L_out[m0].min()) if np.any(m0) else 4096
t_lo = (F_lo + 1) // 2
t_hi = F_hi // 2

# 1. Check `F11_from_B = (D_zb_s(H8') + D_za_s(H8', 0)) >> 1`!
for off in range(-4, 5):
    cand = (D_zb_s_h + D_za_s_h + off) >> 1
    bad = int(np.count_nonzero((cand < t_lo) | (cand > t_hi)))
    if bad < 20:
        print(f"  (D_zb_s + D_za_s + {off:+d}) >> 1: bad={bad}/256")

# 2. Check DIRECT 10-bit sum of ONLY the upper bits of B1..B4 (shifted >> 1, dropping bit 0!) + const!
# In B1..B4, shifting >> 1 drops ONLY 2 pairs at bit 0 (p(5,8), p(6,7)) + s + c0^s!
# Even simpler: check 4-word M1^2 >> 4 WITHOUT low-4-bit carries!
s_arr = (h_arr >> 7) & 1
M1 = np.where(s_arr == 1, (~h_arr) & 127, h_arr & 127)
m = [(M1 >> i) & 1 for i in range(7)]
# Pure integer sum of M1 * (M1 + 2*s) >> 4 broken into 4 controlled adds:
#   W6 = m[6] * ((M1 << 3) + (s << 3))? Wait: M1^2 = sum_{j=0..6} m_j * (2^j * M1)!
#   Shifted >> 4 (truncated per word, i.e., `floor((m_j * M1) / 2^(4-j))`!):
#   WAIT A SECOND!! CHECK TRUNCATED-PER-WORD SUM:
#     j=6: m[6] * (M1 << 2)                       (7 bits at pos 2..8 -> 1 controlled add of M1!)
#     j=5: m[5] * (M1 << 1)                       (7 bits at pos 1..7)
#     j=4: m[4] * M1                              (7 bits at pos 0..6)
#     j=3: m[3] * (M1 >> 1)                       (6 bits at pos 0..5)
#     j=2: m[2] * (M1 >> 2)                       (5 bits at pos 0..4)
#     j=1: m[1] * (M1 >> 3)                       (4 bits at pos 0..3)
#     j=0: m[0] * (M1 >> 4)                       (3 bits at pos 0..2)
#   Wait: NO! M1^2 is SYMMETRIC: m_i * m_j appears TWICE for i < j!
#   So grouping by `j` with `i < j`:
#     M1^2 = sum_{i=0..6} m_i 2^(2i) + sum_{j=1..6} m_j * (sum_{i=0..j-1} m_i 2^(i+j+1))
#   Shifted >> 4 (keep ALL terms of weight >= 16 = 2^4, i.e., 2^(i+j-3) and 2^(2i-4)):
#     ONLY 4 WORDS (for j=6, 5, 4, 3) + m[2]*1 + m[2]*m[1]*1!
#     W_a (j=6, + m[6]*256): m[6] * (256 + 128*m[5] + 64*m[4] + 32*m[3] + 16*m[2] + 8*m[1] + 4*m[0]) = m[6] * ([m0..m5, 1] << 3)!! (Wait: 4*m0 = << 2? Check: i=0, j=6 -> i+j-3 = 3 -> 8*m0! i=5,j=6 -> 2^8 = 256*m5! m6^2 -> 2^8 = 256!)
#     Let's compute the EXACT bit weights!
W_exact_sq = (
    m[6] * (256 + 256*m[5] + 128*m[4] + 64*m[3] + 32*m[2] + 16*m[1] + 8*m[0])
    + m[5] * (64 + 64*m[4] + 32*m[3] + 16*m[2] + 8*m[1] + 4*m[0])
    + m[4] * (16 + 16*m[3] + 8*m[2] + 4*m[1] + 2*m[0])
    + m[3] * (4 + 4*m[2] + 2*m[1] + 1*m[0])
    + m[2] * (1 + 1*m[1])
)
# Compare W_exact_sq vs (M1*M1) >> 4:
diff_sq = ((M1 * M1) >> 4) - W_exact_sq
print(f"\n4-word W_exact_sq vs (M1^2)>>4: diff in [{diff_sq.min()}, {diff_sq.max()}]")
# Now add s * ((2*M1) >> 4) = s * (M1 >> 3) = s * (8*m6 + 4*m5 + 2*m4 + m3) + (cube >> 1)!
h_cube = np.where(s_arr == 0, CUBE_H4[(M1 >> 3) & 15], -CUBE_H4[(M1 >> 3) & 15])
# Note: W_s = s * (M1 >> 3) + (h_cube >> 1) (ONLY 4 bits + 2 bits!)
approx_trunc = W_exact_sq + s_arr * (M1 >> 3) + (h_cube >> 1)
for off in range(-2, 5):
    c_pred = ((L_out >> 11) == 0) & (((L_out >> 1) & 1023) < (approx_trunc[H8_p] + off))
    err = int(np.count_nonzero(c_pred.astype(np.int64) != c12))
    print(f"  TRUNC 4-word W_exact_sq + s*(M1>>3) + (cube>>1) + ({off:+d}): err = {err}/{len(uP)}")

# Also check if we include JUST ONE carry bit `m[3]&m[2]` or `m[2]&m[1]` or `1/2` terms!
# Wait: what is the dropped part of (M1^2 + s*(2*M1+1))?
# Dropped terms (weight 8 = 1/2): m[2]*m[0] (weight 8), s*m[2] (weight 8)!
# Check adding `m[2] & m[0]` or `s & m[2]`?
W_half = (
    W_exact_sq
    + s_arr * (M1 >> 3)
    + (h_cube >> 1)
    + ((m[2] * m[0] + s_arr * m[2]) >> 1)  # wait: just m[2]&m[0] or m[2]&s!
)
for off in range(-1, 4):
    c_pred = ((L_out >> 11) == 0) & (((L_out >> 1) & 1023) < (W_half[H8_p] + off))
    err = int(np.count_nonzero(c_pred.astype(np.int64) != c12))
    if err < 200:
        print(f"  W_half + ({off:+d}): err = {err}/{len(uP)}")

# Check EXACT residual `t_lo - approx_trunc` and `t_hi - approx_trunc`!
rl = t_lo - approx_trunc
rh = t_hi - approx_trunc
print(f"  approx_trunc residual: max(rl)={rl.max()}, min(rh)={rh.min()}, span={int((rl > rh).sum())}")
for sh in range(-1, 4):
    bad = int(np.count_nonzero((sh > rh) | (rl > sh + 1)))
    print(f"    approx_trunc + {sh} + r_bit in {{0,1}}: {bad}/256 bad")
    if bad == 0:
        from synth_bool import _synth_shannon_esop
        must1 = (rl == sh + 1)
        must0 = (rh == sh)
        care = must1 | must0
        Xm = np.column_stack([((M1[care] >> i) & 1) for i in range(7)] + [s_arr[care]]).astype(np.uint8)
        net = _synth_shannon_esop(Xm, must1[care].astype(np.uint8))
        print(f"      -> 1-BIT RESIDUAL r_bit: {int(care.sum())} care rows -> {len(net.nodes)} ANDs! (k={net.k})")
