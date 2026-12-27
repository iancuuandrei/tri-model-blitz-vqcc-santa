# SPDX-License-Identifier: Apache-2.0
"""Check minimum-AND complexity of H_t(v) WITH DON'T-CARES for t = 14, 13, 12, 11!
Also check exact BM_HEAD + BM + BM_TAIL cost of each architecture."""
import numpy as np, time
from prefixwidth import states
from minand_struct import solve_cegar
from prefix import compact, anf

v_arr, acc, signs = states()
u11_arr = (acc[18] - (1 << 27)) >> 11
d_arr = 257 + 2 * v_arr

for t in (14, 13, 12, 11):
    V_before = acc[t]
    V_after = V_before - (1 - 2 * signs[t]) * (d_arr << t)
    M_after = (acc[18] - V_after) // (d_arr << t)
    mmin = np.full(128, 1 << 30, dtype=np.int64)
    mmax = np.full(128, -1, dtype=np.int64)
    np.minimum.at(mmin, v_arr, M_after)
    np.maximum.at(mmax, v_arr, M_after)
    # Allowed H values for each v:
    # If mmax[v] == mmin[v] + 2: ONLY H = (mmin[v] + 1) // 2 is valid!
    # If mmax[v] == mmin[v]: BOTH H = (mmin[v] - 1) // 2 AND H = (mmin[v] + 1) // 2 are valid!
    # Wait: check that S = u_t + (2^(27-t) - 2*H*d) fits in signed 11 bits [-1024, 1023] for BOTH choices!
    u_t = u11_arr >> (t - 11)
    umin = np.full(128, 1 << 30, dtype=np.int64)
    umax = np.full(128, -(1 << 30), dtype=np.int64)
    np.minimum.at(umin, v_arr, u_t)
    np.maximum.at(umax, v_arr, u_t)
    allowed = []
    n_free = 0
    for v in range(128):
        d = 257 + 2 * v
        cands = []
        lo_h = (mmin[v] - 1) // 2 if mmax[v] == mmin[v] else (mmin[v] + 1) // 2
        hi_h = (mmin[v] + 1) // 2
        for H in range(lo_h, hi_h + 1):
            C = (1 << (27 - t)) - 2 * H * d
            s0, s1 = umin[v] + C, umax[v] + C
            # Also check sign prediction matches M_after!
            ok_range = (s0 >= -1024 and s1 <= 1023)
            # Check M_pred on extreme umin, umax:
            m0 = 2 * H + (-1 if s0 < 0 else 1)
            m1 = 2 * H + (-1 if s1 < 0 else 1)
            ok_m = (m0 == mmin[v] and m1 == mmax[v])
            if ok_range and ok_m:
                cands.append(int(H))
        assert len(cands) >= 1, (t, v)
        if len(cands) > 1: n_free += 1
        allowed.append(cands)
    print(f'=== t={t}: {n_free}/128 v-values have 2 valid H choices! ===', flush=True)
    # Check if a simple function of top k bits of v works for each bit of H!
    # For each bit b, determine which v force bit b to 0 or 1, vs don't-care!
    hmax = max(max(c) for c in allowed)
    nbits = hmax.bit_length()
    B = [(np.arange(128) >> i) & 1 for i in range(7)]
    for b in range(nbits):
        care_v = []
        care_y = []
        for v in range(128):
            vals = {(h >> b) & 1 for h in allowed[v]}
            if len(vals) == 1:
                care_v.append(v)
                care_y.append(next(iter(vals)))
        if len(set(care_y)) <= 1:
            print(f'  H bit {b}: CONSTANT ({care_y[0] if care_y else 0})!', flush=True)
            continue
        # Find minimum number of top bits of v that determine care_y!
        cv = np.array(care_v, np.int64)
        cy = np.array(care_y, np.int64)
        for nv in range(1, 8):
            cols = [(cv >> (6 - i)) & 1 for i in range(nv)]
            ok = compact(cols, cy)
            if ok is not None:
                p = anf(cols, cy, 7)
                deg = max(map(len, p), default=0) if p is not None else '>7'
                print(f'  H bit {b}: care={len(care_v):3d}/128, min_top_v={nv}, keys={ok[2].bit_count():3d}, deg={deg}', flush=True)
                break
    # Also check: can we choose H(v) to be floor(2^(27-t) / (2*d)) + offset?
    # Better yet: test how many distinct H(v) values are needed!
    # Greedy interval covering on allowed[0..127] (monotone non-increasing in v!):
    H_greedy = [0] * 128
    cur = allowed[0][-1] # start high
    H_greedy[0] = cur
    for v in range(1, 128):
        if cur in allowed[v]:
            H_greedy[v] = cur
        else:
            cur = allowed[v][-1]
            H_greedy[v] = cur
    # Check if H_greedy has fewer transitions!
    trans = sum(1 for v in range(1, 128) if H_greedy[v] != H_greedy[v - 1])
    print(f'  Min transitions in H(v): {trans} (range [{min(H_greedy)}, {max(H_greedy)}])', flush=True)
