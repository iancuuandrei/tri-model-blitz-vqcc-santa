# SPDX-License-Identifier: Apache-2.0
# Modified #92, math and symbolic replay excerpts. See NOTICE and adapt92.py.
import numpy as np
from leaders import _gf2_nullspace as gf2_null
MSB_COLS=[6*i+j for i in range(5) for j in (3,4,5)]
def build_cross_lsb_rref(r: int, seed: int = 2026):
    """Build r x 30 RREF parity-check matrix H_LSB supported STRICTLY on the 15 LSB bits
    {b_0, b_1, b_2} across all 5 lanes (ZERO support on MSBs b_3..b_5).

    Returns (H_LSB [r,30], P_LSB [30-r,30], checks_all [(piv, mask30)], lane_syn [5,8]).
    """
    if r == 0:
        H = np.zeros((0, 30), dtype=np.uint8)
        P = np.eye(30, dtype=np.uint8)
        return H, P, [], np.zeros((5, 8), dtype=np.int64)
    assert 1 <= r <= 15
    lsb_cols = [6 * lane + b for b in range(3) for lane in range(5)]
    pivs = lsb_cols[:r]
    nonpivs = lsb_cols[r:]
    rng = np.random.default_rng(seed + r)
    H = np.zeros((r, 30), dtype=np.uint8)
    for i, j in enumerate(pivs):
        H[i, j] = 1
    pow2 = 1 << np.arange(r, dtype=np.int64)
    if nonpivs:
        for _ in range(10000):
            B = rng.integers(0, 2, (r, len(nonpivs)), dtype=np.uint8)
            for idx_c, j in enumerate(nonpivs):
                H[:, j] = B[:, idx_c]
            ok = True
            for lane in range(5):
                c0 = int(H[:, 6 * lane + 0].astype(np.int64) @ pow2)
                c1 = int(H[:, 6 * lane + 1].astype(np.int64) @ pow2)
                c2 = int(H[:, 6 * lane + 2].astype(np.int64) @ pow2)
                vals = [
                    (c0 if (m & 1) else 0) ^ (c1 if (m & 2) else 0) ^ (c2 if (m & 4) else 0)
                    for m in range(1, 8)
                ]
                if 0 in vals:
                    ok = False
                    break
            if ok:
                break
        else:
            raise RuntimeError(f"Could not find full-lane-rank H_LSB for r={r}")
    assert not H[:, MSB_COLS].any(), "H_LSB must have ZERO MSB support!"
    P = gf2_null(H)
    assert P.shape == (30 - r, 30) and not ((H @ P.T) & 1).any()
    checks_all = [(j, sum((1 << col) for col in range(30) if H[i, col])) for i, j in enumerate(pivs)]
    lane_syn = np.zeros((5, 8), dtype=np.int64)
    for lane in range(5):
        c0 = int(H[:, 6 * lane + 0].astype(np.int64) @ pow2)
        c1 = int(H[:, 6 * lane + 1].astype(np.int64) @ pow2)
        c2 = int(H[:, 6 * lane + 2].astype(np.int64) @ pow2)
        for c in range(8):
            lane_syn[lane, c] = (c0 if (c & 1) else 0) ^ (c1 if (c & 2) else 0) ^ (c2 if (c & 4) else 0)
    return H, P, checks_all, lane_syn

