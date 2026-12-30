# SPDX-License-Identifier: Apache-2.0
"""Deep structural probe of END.router:
1. Exact per-k tolerance & headroom analysis of observable_lin across all 3,133,452 inputs
   (which (j, k) controls are sub-tolerance or candidate drops under a FRESH 33-angle LP).
2. Exact algebraic/bilinear/LP lower bounds for r=0 (p in 0..3) and all 4 lanes of Radix-4.
3. Exact analysis of non-Radix-4 decompositions:
   - Radix-2 (k = 2p + a) with exact streamed / cascaded / hybrid outer shifts
   - Radix-3, Radix-5, Radix-6, Radix-8 with exact inner block & outer shift counts
   - Flipped Radix-4 (coarse in-place + fine streamed)
   - Multi-level binary tree (k0, k1, k2, k3)
4. Exact 2-free, 3-free, and 4-free Radix-4 router cost accounting.
"""

import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
import math
import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, "architecture/council58/skip")
sys.path.insert(0, "architecture/council58/skip/vendor")
sys.path.insert(0, "architecture/q36_lin_sub58")

from numeric import reference
from exception import adjust_pre_div2, offset
from folded import correction
from idle import adjusted
import router_lin


def gf2_rank(vecs):
    basis = {}
    for v in vecs:
        v = int(v)
        while v:
            b = v.bit_length() - 1
            if b not in basis:
                basis[b] = v
                break
            v ^= basis[b]
    return len(basis)


def probe_r0_bounds():
    """Compute exact bilinear lower bound for r=0 (j = 4, 8, 12, 16, 20, 24, 28, 32)
    on wires (d0, d1, d2, d3, d4, d5, J) with p in {0, 1, 2, 3}."""
    print("=== 1. EXACT BILINEAR LOWER BOUNDS FOR RADIX-4 LANES (INCLUDING J) ===")
    # Variables: d0..d5 (bits 0..5), J (bit 6).
    # For r in (3, 2, 1): p in {0, 1, 2}, g in 0..7 (j = 4g + r).
    # Note: for g < p, j < k is sub-tolerance DON'T CARE!
    # For r = 0: p in {0, 1, 2, 3}, g in 1..8 (j = 4g).
    #   Wait: at g=1 (j=4): p=0->d1, p=1->d0, p=2,3->DC (j=4 < k for k>=5!)
    #   At g=2 (j=8): p=0->d2, p=1->d1, p=2->d0, p=3->DC (j=8 < 9!)
    #   At g=3 (j=12): p=0->d3, p=1->d2, p=2->d1, p=3->d0
    #   At g=4 (j=16): p=0->d4, p=1->d3, p=2->d2, p=3->d1
    #   At g=5 (j=20): p=0->d5, p=1->d4, p=2->d3, p=3->d2
    #   At g=6 (j=24): p=0->J,  p=1->d5, p=2->d4, p=3->d3
    #   At g=7 (j=28): p=0->0,  p=1->J,  p=2->d5, p=3->d4
    #   At g=8 (j=32): p=0->0,  p=1->0,  p=2->J,  p=3->d5
    #   Note: at p=3 (k=9), J = 0 identically! So J is only used at p=0 (g=6), p=1 (g=7), p=2 (g=8).
    for r in (3, 2, 1, 0):
        p_vals = [0, 1, 2] if r > 0 else [0, 1, 2, 3]
        g_vals = list(range(8)) if r > 0 else list(range(1, 9))
        P = len(p_vals)

        def get_vec(g, p):
            if g < p:
                return None  # Don't care!
            idx = g - p
            if idx < 6:
                return 1 << idx
            elif idx == 6:
                return 1 << 6  # J
            else:
                return 0  # known 0

        def pair_rk(p1, p2):
            vecs = []
            for g in g_vals:
                v1 = get_vec(g, p1)
                v2 = get_vec(g, p2)
                if v1 is None or v2 is None:
                    continue
                d = v1 ^ v2
                if d:
                    vecs.append(d)
            return gf2_rank(vecs)

        # Solve cut LP: every product f(p) * L(d, J) corresponds to a cut S of p_vals!
        cuts = [m for m in range(1, 1 << (P - 1))]
        A_ub, b_ub = [], []
        pair_str = []
        for i in range(P):
            for j in range(i + 1, P):
                rk = pair_rk(p_vals[i], p_vals[j])
                pair_str.append(f"r({p_vals[i]},{p_vals[j]})={rk}")
                row = []
                for m in cuts:
                    si = 0 if i == 0 else ((m >> (i - 1)) & 1)
                    sj = 0 if j == 0 else ((m >> (j - 1)) & 1)
                    row.append(-1.0 if si != sj else 0.0)
                A_ub.append(row)
                b_ub.append(-float(rk))
        res = linprog(np.ones(len(cuts)), A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
        # Also check with linear-only controls {l, h, l^h} vs arbitrary functions of (l, h) (including l&h)
        print(f"  r={r} (p in {p_vals}): {', '.join(pair_str)} -> Bilinear Cut-LP LB = {res.fun:.2f} (ceil={math.ceil(res.fun - 1e-9)} T)")
        # Show optimal cut weights
        sol = [(bin(m)[2:].zfill(P - 1), round(v, 2)) for m, v in zip(cuts, res.x) if v > 1e-6]
        print(f"       opt cuts (bits for p=1..{P-1}): {sol}")


def probe_r0_real_bilinear_basis():
    """For r=0 (p in {0,1,2,3}), check whether a 1-layer bilinear schedule with {l, h, l^h, k9=l&h}
    can achieve 12-13 T, and what the 2-free-wire streaming constraint costs."""
    print("\n=== 2. EXACT r=0 (p in {0,1,2,3}) TRUTH TABLE IN BASIS {1, l, h, k9=l&h} ===")
    # Represent each output g=1..8 as f0 ^ l*f1 ^ h*f2 ^ k9*f3 where k9 = l & h.
    # For g < p, we can choose ANY value! Let's display both standard padding and optimal DC choices.
    names = ["d0", "d1", "d2", "d3", "d4", "d5", "J"]
    def fmt(v):
        if v == 0:
            return "0"
        return "^".join(names[i] for i in range(7) if (v >> i) & 1)

    # Standard values for g=1..8:
    # g=1 (j=4): p=0:d1, p=1:d0, p=2:DC, p=3:DC
    # g=2 (j=8): p=0:d2, p=1:d1, p=2:d0, p=3:DC
    # g=3 (j=12): d3, d2, d1, d0
    # g=4 (j=16): d4, d3, d2, d1
    # g=5 (j=20): d5, d4, d3, d2
    # g=6 (j=24): J,  d5, d4, d3
    # g=7 (j=28): 0,  J,  d5, d4
    # g=8 (j=32): 0,  0,  J,  d5
    table = {
        1: [1<<1, 1<<0, None, None],
        2: [1<<2, 1<<1, 1<<0, None],
        3: [1<<3, 1<<2, 1<<1, 1<<0],
        4: [1<<4, 1<<3, 1<<2, 1<<1],
        5: [1<<5, 1<<4, 1<<3, 1<<2],
        6: [1<<6, 1<<5, 1<<4, 1<<3],
        7: [0,    1<<6, 1<<5, 1<<4],
        8: [0,    0,    1<<6, 1<<5],
    }
    for g, vals in table.items():
        # Fill DC with simplest choice (f3 = 0, and for g=1 f2 = 0):
        v = list(vals)
        if v[2] is None:
            v[2] = v[0]
        if v[3] is None:
            v[3] = v[0] ^ v[1] ^ v[2]  # makes k9 coeff = 0!
        f0 = v[0]
        f1 = v[0] ^ v[1]
        f2 = v[0] ^ v[2]
        f3 = v[0] ^ v[1] ^ v[2] ^ v[3]
        print(f"  g={g} (j={4*g:2d}): base={fmt(f0):4s} | l: {fmt(f1):7s} | h: {fmt(f2):7s} | k9: {fmt(f3):13s}")


def probe_per_k_headroom():
    """Check actual phase error vs tol(x) across ALL k=0..9 on the 3.13M domain (with skip/router_lin angles)
    to see exactly where tolerance headroom exists!"""
    print("\n=== 3. PER-k HEADROOM & BIT-WEIGHT RATIO ON 3.13M DOMAIN ===")
    xs = np.arange(1, 3133453, dtype=np.int64)
    k, q, p, _, _ = adjust_pre_div2(xs)
    u = 2 * p + correction()[(p >> 7) + 2048]
    y, _ = adjusted(q, u, k)
    t_ref, tol = reference(xs)
    ofs = offset(xs).astype(np.uint64) << 61

    # Compare pure y << k (ZERO padding for j < k) vs observable_lin
    w_pure = (y.astype(np.uint64) << k.astype(np.uint64))
    w_lin = router_lin.observable_lin(y, k).astype(np.uint64)

    from angles import fit
    coeff = fit()
    delta = np.array(coeff["delta"], dtype=np.int64)
    # Compute exact phase error for w_lin using fit() angles (note fit() was for router.observable, differs only at k=9 j=11)
    # Even simpler: check raw error of w_pure << 28 + ofs - t_ref per k!
    err_pure = ((w_pure << np.uint64(28)) + ofs - t_ref).view(np.int64)
    err_lin = ((w_lin << np.uint64(28)) + ofs - t_ref).view(np.int64)
    for kv in range(10):
        m = (k == kv)
        # Subtract median error to see spread vs tol
        ep = err_pure[m]
        tl = tol[m].astype(np.int64)
        # Best constant shift for this k alone:
        # max_x |ep - c| / tl
        # Check min(tl - (ep - c)) -> roughly tol - (max(ep) - min(ep))/2
        spread = (int(ep.max()) - int(ep.min())) / 2.0
        min_tl = int(tl.min())
        # Weight of bit j = k:
        w_jk = 1 << (28 + kv)
        w_jkm1 = (1 << (27 + kv)) if kv > 0 else 0
        print(
            f"  k={kv}: n={int(m.sum()):7d} | min_tol={min_tl:13d} | pure_half_spread={spread:13.0f} "
            f"| headroom={min_tl - spread:13.0f} | 2^(28+k)={w_jk:13d} | ratio(2^(28+k)/headroom)={w_jk/max(1, min_tl-spread):.2f}"
        )


def probe_global_1layer_all32():
    """Extend new_phase's Griesmer / rank bound to ALL 32 outputs j=1..32 (k=0..9)
    and check the exact 1-layer bilinear lower bound (unlimited B vs B=2,3,4)."""
    print("\n=== 4. GLOBAL 1-LAYER BILINEAR RANK ACROSS ALL j=1..32 (k=0..8) ===")
    # For each k in 0..8, output j (1..32) is y_{j-k} if 0 <= j-k <= 24, const 1 if j-k == 25, 0 if j-k > 25, DC if j < k.
    # Look at the 32 x 9 matrix of required y-indices (ignoring k=9, conservative LB):
    # For any pair of scales (k1, k2) in 0..8, count how many j in 1..32 have j >= max(k1, k2) and (j-k1 <= 24 or j-k2 <= 24):
    # Actually compute exact GF(2) rank of M(k1) ^ M(k2) on y_0..y_24!
    def pair_rk(k1, k2):
        vecs = []
        for j in range(1, 33):
            if j < k1 or j < k2:
                continue
            v = 0
            if 0 <= j - k1 <= 24:
                v ^= 1 << (j - k1)
            if 0 <= j - k2 <= 24:
                v ^= 1 << (j - k2)
            if v:
                vecs.append(v)
        return gf2_rank(vecs)

    # Check pairwise ranks across k=0..8:
    rks = [[pair_rk(k1, k2) for k2 in range(9)] for k1 in range(9)]
    print("  Pairwise data-rank M(k1)^M(k2) across j=1..32 (with j<k as DC!):")
    for k1 in range(9):
        print(f"    k={k1}: " + " ".join(f"{rks[k1][k2]:2d}" for k2 in range(9)))
    # Solve cut LP over k in 0..8 (2^8 - 1 = 255 cuts!):
    cuts = list(range(1, 256))
    A_ub, b_ub = [], []
    for k1 in range(9):
        for k2 in range(k1 + 1, 9):
            row = []
            for m in cuts:
                s1 = 0 if k1 == 0 else ((m >> (k1 - 1)) & 1)
                s2 = 0 if k2 == 0 else ((m >> (k2 - 1)) & 1)
                row.append(-1.0 if s1 != s2 else 0.0)
            A_ub.append(row)
            b_ub.append(-float(rks[k1][k2]))
    res = linprog(np.ones(len(cuts)), A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
    print(f"  Global 1-layer Bilinear Cut-LP LB (ALL j=1..32, k=0..8, UNLIMITED B, free DC for j<k): {res.fun:.2f} T (ceil={math.ceil(res.fun - 1e-9)} T)")
    # Compare with k=0..9:
    # Also check how many products a 1-layer bilinear schedule would need if ONLY k=0..8 and j=1..32!


if __name__ == "__main__":
    probe_r0_bounds()
    probe_r0_real_bilinear_basis()
    probe_global_1layer_all32()
    probe_per_k_headroom()
