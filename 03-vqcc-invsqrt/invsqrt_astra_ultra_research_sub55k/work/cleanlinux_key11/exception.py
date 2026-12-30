# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Fold the smallest inputs into the k=8 dispatch interval before DIV2.
Derive replacement (Q, D) pre-DIV2 targets from exact phase goals.
"""
from functools import lru_cache
import numpy as np
from numeric import M, main as quotient, reference

def main(q,u):
    # The original small input targets use the earlier fourth rounding digit.
    return quotient(q,u,mux_stop=4)
from folded import original_scale_profile as correction

# Shifts in eighth-turns outside observable(y, k_route):
# x=1,2,3 recoded in NORM to k=8 (7,4,3); x=4 stays at k=9 patched to (170,-43692) with y=3*2^24-2
# so w33 = 1/8 - 2 ULPs and NORM (+1/8) + FOLD_K (+1/4) supply the exact 3/8 octant with ZERO direct T!
def offset(x):
    return np.where(x == 1, 7, np.where(x == 2, 4, np.where(x == 3, 3, np.where(x == 4, 1, 0))))


@lru_cache(None)
def target_x4():
    """Return exact (q, D_in) target for x=4 at k=9 with 0 direct T (y=3*2^24-2, w33=1/8-2 ULPs)."""
    h = correction()
    qi = 170
    goal_y = (3 << 24) - 2
    Ds = np.arange(-131072, 131072, 64, dtype=np.int64)
    qs = np.full_like(Ds, qi)
    z, _ = M.div2(qs, Ds); _, ps = M.quotient(z)
    us = 2 * ps + h[(ps >> 7) + 2048]
    ok = (us >= -524288) & (us < 524288) & ((us ^ ps) >= 0)
    ys, _ = main(qs[ok], us[ok])
    d0 = int(Ds[ok][np.argmin(np.abs(ys - goal_y))])
    Ds2 = np.arange(max(-131072, d0 - 128), min(131072, d0 + 128), dtype=np.int64)
    qs2 = np.full_like(Ds2, qi)
    z2, _ = M.div2(qs2, Ds2); _, ps2 = M.quotient(z2)
    us2 = 2 * ps2 + h[(ps2 >> 7) + 2048]
    ok3 = (us2 >= -524288) & (us2 < 524288) & ((us2 ^ ps2) >= 0)
    ys2, _ = main(qs2[ok3], us2[ok3])
    hit = np.flatnonzero(ys2 == goal_y)
    assert len(hit) > 0
    return qi, int(Ds2[ok3][hit[0]])


@lru_cache(None)
def patch_x4():
    """Return single-input transvection (mask, change) for x=4 inside k=9 (x=4..15)."""
    from prefix import solve
    x9 = np.arange(4, 16, dtype=np.int64)
    k9, _, q9, dr9 = M.norm_root(x9)
    s9, _ = M.div1(q9, dr9)
    D9_old = M.div2_dividend(s9, np.zeros_like(k9)) ^ 2
    mask18 = (1 << 18) - 1
    old12 = [int((int(u) & mask18) | ((int(v) & 127) << 18)) for u, v in zip(D9_old, q9)]
    q4, D4 = target_x4()
    new0 = int((D4 & mask18) | ((q4 & 127) << 18))
    change = old12[0] ^ new0
    rows = old12 + [change]
    cols_pk = [sum(((r >> b) & 1) << i for i, r in enumerate(rows)) for b in range(25)]
    w_ans = solve(cols_pk, 1)
    assert w_ans is not None and (w_ans & change).bit_count() % 2 == 0
    return w_ans, change


@lru_cache(None)
def targets_D():
    """Return exact (q, D_in) targets for x=1,2,3 under CODE=(0,1,2,3) pre-DIV2."""
    x = np.arange(1, 4, dtype=np.int64)
    k, _, q, dr = M.norm_root(x)
    s, _ = M.div1(q, dr)
    D_raw = M.div2_dividend(s, np.zeros_like(k))
    t_ref, _ = reference(x)
    h = correction()
    # x=1: zero-patch! D_in = D_raw[0] ^ 3 (distinct from x=4,16,64 since CODE=(0,1,2,3))
    out = [(int(q[0]), int(D_raw[0] ^ 3))]
    for xi, oct_i in [(2, 4), (3, 3)]:
        goal = (int(t_ref[xi - 1]) - (oct_i << 61)) & ((1 << 64) - 1)
        qi = (1 << 70) // goal // 2
        Ds = np.arange(-131072, 131072, 64, dtype=np.int64)
        qs = np.full_like(Ds, qi)
        z, _ = M.div2(qs, Ds)
        _, ps = M.quotient(z)
        us = 2 * ps + h[(ps >> 7) + 2048]
        ok = (us >= -524288) & (us < 524288) & ((us ^ ps) >= 0)
        ys, _ = main(qs[ok], us[ok])
        errs = ((ys.astype(np.uint64) << 36) - np.uint64(goal)).view(np.int64)
        d0 = int(Ds[ok][np.argmin(np.abs(errs))])
        Ds2 = np.arange(max(-131072, d0 - 128), min(131072, d0 + 128), dtype=np.int64)
        qs2 = np.full_like(Ds2, qi)
        z2, _ = M.div2(qs2, Ds2)
        _, ps2 = M.quotient(z2)
        us2 = 2 * ps2 + h[(ps2 >> 7) + 2048]
        ok2 = (us2 >= -524288) & (us2 < 524288) & ((us2 ^ ps2) >= 0)
        ys2, _ = main(qs2[ok2], us2[ok2])
        errs2 = ((ys2.astype(np.uint64) << 36) - np.uint64(goal)).view(np.int64)
        D_in = int(Ds2[ok2][np.argmin(np.abs(errs2))])
        out.append((int(qi), D_in))
    return tuple(out)


def adjust_pre_div2(x):
    """Run norm_root (with x=1,2,3->k=8) + div1, apply pre-DIV2 CODE=(0,1,2) & x=4 patch, then div2."""
    from norm_root import SMALL_N
    k, _, q, dr = M.norm_root(x)
    q_in = q.copy()
    dr_in = dr.copy()
    k_route = k.copy()
    _, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
    for j in range(1, 4):
        m = x == j
        if np.any(m):
            k_route[m] = 8
            q_in[m] = q3[j - 1]
            dr_in[m] = dr3[j - 1]
    s, _ = M.div1(q_in, dr_in)
    D = M.div2_dividend(s, np.zeros_like(k_route))
    D_in = D ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_route - 7)]
    m4 = x == 4
    if np.any(m4):
        q4, D4 = target_x4()
        q_in[m4] = q4
        D_in[m4] = D4
    z, _ = M.div2(q_in, D_in)
    _, P = M.quotient(z)
    return k_route, q_in, P, D_in, k_route


def adjust(x, k, q, p):
    # Compatibility shim for callers passing (x, k, q, p) from frontend(x)
    k_route, q_in, P, _, _ = adjust_pre_div2(x)
    return k_route, q_in, P


@lru_cache(None)
def patches():
    x = np.arange(1, 4, dtype=np.int64)
    k, _, q, dr = M.norm_root(x)
    s, _ = M.div1(q, dr)
    D_raw = M.div2_dividend(s, np.zeros_like(k))
    mask = (1 << 18) - 1
    old = [int(((int(u) ^ 3) & mask) | ((int(v) & 127) << 18)) for u, v in zip(D_raw, q)]
    new = [int((int(u) & mask) | ((int(v) & 127) << 18)) for v, u in targets_D()]
    assert old[0] == new[0]
    masks = []
    for j in [1, 2]:
        for w in range(1, 1 << 14):
            if all(bool((w & z).bit_count() % 2) == (i == j) for line in (old, new) for i, z in enumerate(line)):
                masks.append(w)
                break
        else:
            raise ValueError('no preserved projections')
    return [(w, a ^ b) for w, a, b in zip(masks, old[1:], new[1:])]


if __name__ == '__main__':
    print(targets_D(), patches())
