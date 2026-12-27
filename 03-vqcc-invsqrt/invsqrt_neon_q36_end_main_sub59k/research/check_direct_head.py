# SPDX-License-Identifier: Apache-2.0
"""Analyze Direct Centered Head H_t(v) and C_t(v) for t = 14, 13, 12, 11 across ALL 3,133,452 legal inputs."""
import numpy as np
from prefixwidth import states
from prefix import compact, anf

v_arr, acc, signs = states() # all 45,566 distinct (u>>11, v) states across all 3,133,452 legal x!
# Reconstruct exact u>>11 from acc[18] = 2^27 + (u>>11)<<11
u11_arr = (acc[18] - (1 << 27)) >> 11
d_arr = 257 + 2 * v_arr

for t in (14, 13, 12, 11):
    # At step t: V_t = 2^27 + U - M * d * 2^t, where M is odd and -d <= (V_t >> t) < d.
    # Actually acc[t] is BEFORE step t! acc[t-1] is AFTER step t!
    # Wait: verify_logic.py: for t in 18..11: signs[t] = (V < 0); V -= (1-2*signs[t])*(d<<t).
    # So AFTER step t, V_after = acc[t] - (1-2*signs[t])*(d<<t).
    # Before step t, V_before = acc[t], which is in [-2*d*2^t, +2*d*2^t) ONLY IF M_before is fixed?
    # Let's check exact M_after = (2^27 + U - V_after) / (d << t) for each v!
    V_before = acc[t]
    V_after = V_before - (1 - 2 * signs[t]) * (d_arr << t)
    M_after = (acc[18] - V_after) // (d_arr << t)
    assert np.all(M_after * (d_arr << t) == acc[18] - V_after)
    assert np.all(M_after % 2 == 1)
    # Check min/max M_after per v in 0..127!
    mmin = np.full(128, 1<<30, dtype=np.int64)
    mmax = np.full(128, -1, dtype=np.int64)
    np.minimum.at(mmin, v_arr, M_after)
    np.maximum.at(mmax, v_arr, M_after)
    max_diff = int((mmax - mmin).max())
    # If max_diff <= 2, then M_after in {mmin[v], mmin[v]+2}!
    # Define H(v) = (mmin[v] + 1) // 2, so 2*H(v) = mmin[v] + 1 (even!).
    # Then S = (2^(27-t) + u_t) - 2*H(v)*d = (acc[18] >> t) - 2*H(v)*d!
    H = (mmin + 1) // 2
    C = (1 << (27 - t)) - 2 * H * (257 + 2 * np.arange(128))
    u_t = u11_arr >> (t - 11)
    S = u_t + C[v_arr]
    # Check if sign of S matches whether M_after == mmin[v] or mmin[v]+2!
    # Wait: S >= 0 iff (2^(27-t) + u_t) >= 2*H(v)*d -> M_after = 2*H(v) + 1 = mmin[v] + 2!
    # S < 0 -> M_after = 2*H(v) - 1 = mmin[v]!
    # Note: u_t = floor(u / 2^t), so V_exact = (2^(27-t) + u_t)*2^t + (u mod 2^t).
    # Since (u mod 2^t) >= 0 and 2*H(v)*d*2^t is a multiple of 2^t,
    # V_exact < 2*H(v)*d*2^t IFF 2^(27-t) + u_t < 2*H(v)*d IFF S < 0!!
    M_pred = 2 * H[v_arr] + np.where(S < 0, -1, 1)
    mismatches = int((M_pred != M_after).sum())
    # Check exact range of S!
    smin, smax = int(S.min()), int(S.max())
    nbits_S = max(smax.bit_length(), (-smin - 1).bit_length()) + 1
    # Also check how many bits of v H(v) depends on, and how many nonzero bits C(v) has!
    B = [(np.arange(128) >> i) & 1 for i in range(7)]
    # Check width of H(v) - H.min()
    hmin, hmax = int(H.min()), int(H.max())
    # Check ANF degrees of H bits and C bits (mod 2^nbits_S)
    C_mod = C & ((1 << nbits_S) - 1)
    assert np.all((C_mod & 1) == 0), 'C must be even!'
    print(f'=== t={t} (width={t+11}, C_free={36-3-7-(t+11)}) ===')
    print(f'  max(Mmax-Mmin)={max_diff} (<=2 ok!), mismatches={mismatches}')
    print(f'  H range=[{hmin}, {hmax}] ({(hmax-hmin).bit_length()} var bits), S range=[{smin}, {smax}] -> signed {nbits_S} bits!')
    print(f'  C range=[{int(C.min())}, {int(C.max())}]')
    # Check how many v bits each bit of H depends on
    h_degs = []
    for b in range(hmax.bit_length()):
        bit = (H >> b) & 1
        if bit.min() == bit.max():
            h_degs.append(f'b{b}:const({int(bit[0])})')
        else:
            p = anf(B, bit, 7)
            deg = max(map(len, p), default=0)
            # min high v bits needed
            for nv in range(1, 8):
                if compact(B[7-nv:], bit) is not None:
                    h_degs.append(f'b{b}:nv={nv},deg={deg}')
                    break
    print('  H bits:', ', '.join(h_degs))
    c_degs = []
    for b in range(1, nbits_S):
        bit = (C_mod >> b) & 1
        p = anf(B, bit, 7)
        deg = max(map(len, p), default=0)
        c_degs.append(f'c{b}:deg={deg}')
    print('  C bits:', ', '.join(c_degs))
