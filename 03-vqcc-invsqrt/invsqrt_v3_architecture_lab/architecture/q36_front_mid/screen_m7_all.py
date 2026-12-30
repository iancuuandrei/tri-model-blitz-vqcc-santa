# SPDX-License-Identifier: Apache-2.0
"""Fast, thorough numerical screening of ALL Q=36 m=7 middle-stage levers:
  1. DIV1: F1=5 vs F1=4 vs F1=3; j5/j6/j7 centered rounding; mux vs no-mux!
  2. DIV2: F2=1 vs F2=0 (with mux vs no-mux vs partial mux)!
  3. P->U: L=7 vs L=8 vs L=9; exact cubic vs 0-AND cubic vs ZERO cubic; depth/half-bit pruning!
Checks exact baseline reproduction first, then measures P-error, U-range, relaxed LP margin,
and estimated arithmetic + phase Toffoli savings across every lever!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time, math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
COUNCIL = ARCH / "council58"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

import imodel
from norm_root import SMALL_N
from numeric import main as m7_main
from router import observable
from exception import offset
from folded import correction as skip_correction
from idle import adjusted as skip_adjusted
import angles as skip_angles

N_FULL = 3133452


def norm_root_m7(x):
    """Exact council58/skip NORM + ROOT + CENTRE (read-only contract)."""
    k, _, q, dr = imodel.norm_root(x)
    q_in = q.copy()
    dr_in = dr.copy()
    k_route = k.copy()
    _, _, q3, dr3 = imodel.norm_root(np.array(SMALL_N, dtype=np.int64))
    for j in range(1, 4):
        m = x == j
        if np.any(m):
            k_route[m] = 8
            q_in[m] = q3[j - 1]
            dr_in[m] = dr3[j - 1]
    return k_route, q_in, dr_in


def div1_param(Q, delta, F1=5, j5_cin="dig", j6_cin="s6", j7_mode="mux_s6", mux_stop=15, ext_mode="exact"):
    """Parameterized m=7 DIV1 (17 rows -> s[1..18]).
    Low column p(j): {1:2, 2:0, 3:1, 4:0, 5:-2, 6:-3, >=7:-F1} (capped by -F1).
    """
    U = imodel._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    base_low = {1: 2, 2: 0, 3: 1, 4: 0, 5: max(-2, -F1), 6: max(-3, -F1)}

    def dig(pos, j):
        if pos == 13 - j:
            return np.ones_like(U)
        i = pos - 6 + j
        if 0 <= i <= 6:
            return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j:
            return b[i]
        return np.zeros_like(U)

    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = base_low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (dig(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 4:
            cin = dig(p - 1, j)
        elif j == 5:
            if j5_cin == "dig":
                cin = dig(p - 1, j)
            elif j5_cin == "s5":
                cin = s[5]
            elif j5_cin == "1":
                cin = np.ones_like(U)
            elif j5_cin == "0":
                cin = np.zeros_like(U)
        elif j == 6:
            if j6_cin == "s6":
                cin = s[6]
            elif j6_cin == "1":
                cin = np.ones_like(U)
            elif j6_cin == "0":
                cin = np.zeros_like(U)
            elif j6_cin == "dig":
                cin = dig(p - 1, j)
            elif j6_cin == "ns5":
                cin = 1 - s[5]
            elif j6_cin == "s5":
                cin = s[5]
        else:
            # j >= 7
            if j <= mux_stop:
                if j7_mode == "mux_s6":
                    cin = np.where(s[j] == s[6], dig(-F1 - 2, j), dig(-F1 - 1, j))
                elif j7_mode == "mux_s6_j7s7":
                    if j == 7:
                        cin = s[7]
                    else:
                        cin = np.where(s[j] == s[6], dig(-F1 - 2, j), dig(-F1 - 1, j))
                elif j7_mode == "mux_s5":
                    cin = np.where(s[j] == s[5], dig(-F1 - 2, j), dig(-F1 - 1, j))
                elif j7_mode == "mux_1":
                    cin = np.where(s[j] == 1, dig(-F1 - 2, j), dig(-F1 - 1, j))
                elif j7_mode == "dig_m1":
                    cin = dig(-F1 - 1, j)
                elif j7_mode == "dig_m2":
                    cin = dig(-F1 - 2, j)
                elif j7_mode == "sj":
                    cin = s[j]
                elif j7_mode == "1":
                    cin = np.ones_like(U)
                elif j7_mode == "0":
                    cin = np.zeros_like(U)
            else:
                cin = dig(-F1 - 1, j)

        ext = 0
        if j == 5:
            if F1 >= 1:
                ext += (1 ^ s[4] ^ s[3]) << (F1 - 1)
            if F1 >= 2:
                ext += 1 << (F1 - 2)
        elif j == 6:
            if F1 >= 3:
                ext += (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7:
            if F1 >= 4:
                ext += (s[6] ^ s[4]) << (F1 - 4)
            if F1 >= 5:
                ext += (s[6] ^ s[5]) << (F1 - 5)

        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = imodel._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U


def div2_param(Q, D, F2=1, j10_cin="z10", j11_cin="dig", mux_stop=18, j12_mode="mux_1"):
    """Parameterized m=7 DIV2 (rows=18 for F2=1; rows=17 or 18 for F2=0)."""
    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}

    def dig(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8:
            return np.ones_like(V)
        if 1 <= i <= 7:
            return (Q >> (i - 1)) & 1
        return np.zeros_like(V)

    for j in range(1, 19):
        if F2 == 1:
            p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
        else:
            p = (9 - j) if j <= 9 else 0
        T = np.zeros_like(V)
        for pos in range(p, 19):
            T = T + (dig(pos, j) << (pos + F2))
        if j <= 9:
            cin = 0
        elif j == 10:
            if j10_cin == "z10":
                cin = z[j]
            elif j10_cin == "1":
                cin = np.ones_like(V)
            elif j10_cin == "0":
                cin = np.zeros_like(V)
            elif j10_cin == "dig":
                cin = dig(p - 1, j)
        elif j == 11:
            if j11_cin == "dig":
                cin = dig(p - 1, j)
            elif j11_cin == "mux_1":
                cin = np.where(z[j] == 1, dig(p - 1, j), dig(p - 2, j))
            elif j11_cin == "z11":
                cin = z[j]
        else:
            if j <= mux_stop:
                if j12_mode == "mux_1":
                    cin = np.where(z[j] == 1, dig(p - 1, j), dig(p - 2, j))
                elif j12_mode == "dig_m1":
                    cin = dig(p - 1, j)
                elif j12_mode == "dig_m2":
                    cin = dig(p - 2, j)
                elif j12_mode == "zj":
                    cin = z[j]
            else:
                cin = dig(p - 1, j)

        ext = (z[11] ^ (Q & 1)) if (F2 == 1 and j == 12) else 0
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        V = imodel._wrap(V, (18 if j == 1 else 19 - j) + F2)
        z[j + 1] = (V < 0).astype(np.int64)
    _, P = imodel.quotient(z)
    return z, P


def build_h_curve(L=7, depth=13, cubic="exact", shift=-3, phase=0):
    """Build h(t) for t in [-2^(18-L), 2^(18-L)-1] where U = 2*P + h[(P>>L) + 2^(18-L)].
    Note: P is 19-bit signed ([-2^18, 2^18-1]), so T = P >> L has B = 19 - L bits!
    In skip/hsearch.py: L=7 -> B=12, bits=8 (since 19 - bits = 11 = B - 1).
    """
    B = 19 - L
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)

    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # Exact folded square: w = 2048 - sum_{1<=i<j<=B, i+j<=depth} (z(i)^z(j)) << (13 - i - j)
    w = np.full_like(t, 2048)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= depth:
                w -= (z(i) ^ z(j)) << (13 - i - j)

    # Exact cubic in units of U: u_mid = t_mid * 2^(L+1), c3 = (u_mid)^3 / 2^54
    # Note: u_mid = sum_{j=1..B} (1 - 2*z(j)) * 2^(19 - j)
    u4 = sum((1 - 2 * z(j)) * (2.0 ** (19 - j)) for j in range(1, min(5, B + 1)))
    cub_ex = np.rint(u4 ** 3 / (2.0 ** 54)).astype(np.int64)
    mag = (t ^ (t >> 31)) >> (B - 4)  # top 3 magnitude bits A, B, D in 0..7!
    sgn = 1 - 2 * (t < 0).astype(np.int64)

    if cubic == "exact":
        cub = cub_ex
    elif cubic == "skip_linlow":
        g = ((mag >> 2) ^ (mag >> 1)) & 1
        cub = ((np.abs(cub_ex) & -2) | g) * sgn
    elif cubic == "zero":
        cub = np.zeros_like(t)
    elif cubic == "lin_0and":
        # Purely linear/affine in Z[1..4]: 0 ANDs!!
        # Optimal 0-AND approx to [0,0,0,1,1,3,4,7] on mag = 4*A + 2*B + D:
        # Try 4*A + 2*B + D - 1 (gives [-1,0,1,2,3,4,5,6]) or 3*A + 2*B + D (gives [0,1,2,3,3,4,5,6])
        # Wait: A, B, D = ~z1^z2, ~z1^z3, ~z1^z4. With sign: sgn * (4*A + 2*B + D) is NOT linear in z,
        # UNLESS we write in z directly! Notice: sgn = 1 - 2*z1;
        # (1 - 2*z1)*(1 - 2*(z1^z2)) = 1 - 2*z2!!
        # OMG!! sgn * (2*A - 1) = 1 - 2*z2 IS PURELY LINEAR IN z2!!
        # Let's check! A = 1 - (z1 ^ z2), so 2*A - 1 = 1 - 2*(z1^z2) = (1-2*z1)*(1-2*z2) = sgn*(1-2*z2)!
        # So sgn * (4*A + 2*B + D - 3.5) = 2*(1-2*z2) + 1*(1-2*z3) + 0.5*(1-2*z4) -> PURELY LINEAR IN z1, z2, z3, z4!!
        # Wait: what is the best pure linear-in-Z function c0 + w1*z1 + w2*z2 + w3*z3 + w4*z4?
        # On mag in 0..7 (t >= 0 -> z1=0, z2=1-A, z3=1-B, z4=1-D):
        # f_lin(t) = a1*(1-2*z1) + a2*(1-2*z2) + a3*(1-2*z3) + a4*(1-2*z4) is ODD in t and PURE LINEAR in Z[1..4]!
        # For t >= 0: a1 + a2*(2A-1) + a3*(2B-1) + a4*(2D-1) = (a1-a2-a3-a4) + 2*a2*A + 2*a3*B + 2*a4*D.
        # Best fit to [0,0,0,1,1,3,4,7] -> [0,0,0,1,2,3,4,6] or [-1,0,1,2,3,4,5,6]?
        # Wait: with a1=2, a2=2, a3=1, a4=0.5 -> values at 0..7:
        # 2 + 2*(2A-1) + (2B-1) + 0.5*(2D-1) = -1.5 + 4A + 2B + D -> [-1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5] (err 1.5!)
        # With Walsh term z1^z2^z3 (0 ANDs!!): (1-2*z1)*(1-2*z2)*(1-2*z3) = sgn*(2A-1)*(2B-1)!!
        # Let's include BOTH pure-linear and Walsh 0-AND!
        cub = (2 * (1 - 2 * z(1)) + 2 * (1 - 2 * z(2)) + 1 * (1 - 2 * z(3)) - 1 * (1 - 2 * z(1)) * 0).astype(np.int64)
        # Wait: exact integer: 4 - 4*z1 - 4*z2 - 2*z3 -> for z1=0: 4 - 4(1-A) - 2(1-B) = -2 + 4A + 2B -> [-2,-2,0,0,2,2,4,4]
        # Let's make a separate walsh_0and below!
        cub = (5 - 4 * z(1) - 4 * z(2) - 2 * z(3) - 1 * z(4) - 1 * (z(1) ^ z(2) ^ z(3))).astype(np.int64)  # wait check symmetry!
    elif cubic == "walsh_0and":
        # Exact ODD 0-AND Walsh-Hadamard cubic!
        # Any odd function of (z1..z4) is a linear combo of:
        #   o1 = 1-2*z1, o2 = 1-2*z2, o3 = 1-2*z3, o4 = 1-2*z4,
        #   o123 = (1-2*(z1^z2^z3)), o124 = (1-2*(z1^z2^z4)), o134 = (1-2*(z1^z3^z4)), o234 = (1-2*(z2^z3^z4))
        # Exact Walsh transform of [0, 0, 0, 1, 1, 3, 4, 7]:
        # Let's compute exact integer combo of (1-2*z_S) divided by 2!
        # Values on mag=0..7:
        #   f0 = [0,0,0,1,1,3,4,7]
        #   (1-2*z1) = +1 on all 8
        #   (1-2*z2) = [-1,-1,-1,-1, +1,+1,+1,+1]
        #   (1-2*z3) = [-1,-1,+1,+1, -1,-1,+1,+1]
        #   (1-2*z4) = [-1,+1,-1,+1, -1,+1,-1,+1]
        #   (1-2*(z1^z2^z3)) = [+1,+1,-1,-1, -1,-1,+1,+1]  (= (2A-1)(2B-1))
        #   (1-2*(z1^z2^z4)) = [+1,-1,+1,-1, -1,+1,-1,+1]
        #   (1-2*(z1^z3^z4)) = [+1,-1,-1,+1, +1,-1,-1,+1]
        # Check: 2*o1 + 2*o2 + 1*o3 + 1*o123:
        #   o1:   +2,+2,+2,+2,+2,+2,+2,+2
        #   o2:   -2,-2,-2,-2,+2,+2,+2,+2
        #   o3:   -1,-1,+1,+1,-1,-1,+1,+1
        #   o123: +1,+1,-1,-1,-1,-1,+1,+1
        #   SUM =  0, 0, 0, 0, 2, 2, 6, 6  (error <= 1 on ALL 8 bins!! AND ONLY 4 LINEAR TERMS = 0 ANDs!!)
        # WAIT A SECOND!! CHECK + o4 (or +0.5*o4 + 0.5*o124):
        #   (2*o1 + 2*o2 + o3 + o123) // 1 = [0, 0, 0, 0, 2, 2, 6, 6] — ALWAYS EVEN!!
        #   Wait: in Z bits: 2*(1-2*z1) + 2*(1-2*z2) + (1-2*z3) + (1-2*(z1^z2^z3))
        #         = 6 - 4*z1 - 4*z2 - 2*z3 - 2*(z1^z2^z3)!!
        #   HOLD EVERYTHING!! Divide by 2 (units of H):
        #         H_cub = 3 - 2*z1 - 2*z2 - z3 - (z1^z2^z3)!!
        #   ZERO AND GATES!! JUST 4 BITS ADDED TO H (all of which can fold into row(1..4)!!)
        #   AND CHECK ADDING (o4 + o124)/2 = [0,0,0,0,0,1,0,1] -> NO, o4 + o124 = [0,0,0,0,-2,+2,-2,+2]!
        #   Check 4 - 2*z1 - 2*z2 - 2*z3 - 2*(z1^z2^z3) + ...
        #   Wait: let's test BOTH walsh4_even ([0,0,0,0,2,2,6,6]) and walsh6 ([0,0,0,1,1,3,5,7])!
        cub = 6 - 4 * z(1) - 4 * z(2) - 2 * z(3) - 2 * (z(1) ^ z(2) ^ z(3))
    elif cubic == "walsh6_0and":
        # Exact 0-AND Walsh with 6 terms -> values [0, 0, 0, 1, 1, 3, 5, 7] (max err 0.5 U!!):
        # Check: (4*o1 + 4*o2 + 2*o3 + 2*o123 + o4 + o124 + o134 - o234) / 2?
        # Compute exact:
        #   o1+o2 = [0,0,0,0,2,2,2,2]
        #   o3+o123 = [0,0,0,0,-2,-2,2,2]
        #   o4+o124 = [0,0,0,0,-2,2,-2,2]
        #   Wait: (2*o1 + 2*o2 + o3 + o123) = [0,0,0,0,2,2,6,6]
        #   Add 0.5*(o4 + o124) = [0,0,0,0,-1,+1,-1,+1] -> [0,0,0,0,1,3,5,7]!!
        #   OMG!! 0.5*(o4 + o124) = 1 - z4 - (z1^z2^z4)!!
        #   SO: 7 - 4*z1 - 4*z2 - 2*z3 - 2*(z1^z2^z3) - z4 - (z1^z2^z4)
        #   EVALUATES TO:
        #     mag=0..7: [0, 0, 0, 0, 1, 3, 5, 7]!!
        #   Compare to exact [0, 0, 0, 1, 1, 3, 4, 7] -> disagrees by 1 on ONLY 2 bins, MAX ERR <= 1 U!!
        #   ZERO AND GATES!! PURE LINEAR WEIGHTS ON {z1, z2, z3, z4, z1^z2^z3, z1^z2^z4}!!
        cub = 7 - 4 * z(1) - 4 * z(2) - 2 * z(3) - 2 * (z(1) ^ z(2) ^ z(3)) - z(4) - (z(1) ^ z(2) ^ z(4))
    else:
        raise ValueError(cubic)

    h = w + cub + shift
    h ^= (h ^ t ^ phase) & 1
    return h


def fast_relaxed_lp(q, k, u_even, ref_t, tol, x_arr):
    """Solve relaxed 33-angle LP (choosing better of u_even, u_even|1 per sample) on sample."""
    y0, _ = m7_main(q, u_even)
    y1, _ = m7_main(q, u_even | 1)
    w0 = observable(y0, k)
    w1 = observable(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) - ref_t).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref_t).view(np.int64)

    mask = 8589934562
    bits = np.arange(33, dtype=np.int64)
    sign = (mask >> bits) & 1
    const = float(((1 << 33) - mask) << 28)
    S = float(1 << 28)

    # Start from skip's delta
    d = np.array(skip_angles.fit()["delta"], dtype=np.int64)
    bias = int(((1 << 33) - mask) << 28) - int(d @ sign)

    def apply_d(w, dv):
        out = np.zeros(len(w), dtype=np.int64)
        for j in range(33):
            if dv[j]:
                out += ((w >> j) & 1) * dv[j]
        return out

    v0 = e0 + apply_d(w0, d) + bias
    v1 = e1 + apply_d(w1, d) + bias
    y_lo = v1 < v0
    y_hi = v1 > v0
    ui = np.minimum(tol - np.where(y_lo, v1, v0), tol + np.where(y_hi, v1, v0))
    use = min(len(tol) - 1, 600)
    ix = np.argpartition(ui, use)[:use]
    for _ in range(16):
        wa = np.r_[np.where(y_lo[ix], w1[ix], w0[ix]), np.where(y_hi[ix], w1[ix], w0[ix])]
        A = (((wa[:, None] >> bits) & 1) - sign).astype(np.float64)
        A[len(ix):] *= -1.0
        a_ub = np.column_stack([A, np.ones(len(A))])
        b_ub = np.r_[
            (tol[ix] - np.where(y_lo[ix], e1[ix], e0[ix]) - const) / S,
            (tol[ix] + np.where(y_hi[ix], e1[ix], e0[ix]) + const) / S,
        ]
        res = linprog([0.0] * 33 + [-1.0], A_ub=a_ub, b_ub=b_ub, bounds=(None, None), method="highs")
        if not res.success:
            return -10**18, None
        z = res.x * S
        d = np.rint(z[:-1]).astype(np.int64)
        bias = int(((1 << 33) - mask) << 28) - int(d @ sign)
        v0 = e0 + apply_d(w0, d) + bias
        v1 = e1 + apply_d(w1, d) + bias
        y_lo = v1 < v0
        y_hi = v1 > v0
        ui = np.minimum(tol - np.where(y_lo, v1, v0), tol + np.where(y_hi, v1, v0))
        if ui.min() >= z[-1] - 5000:
            break
        ix = np.union1d(ix, np.argpartition(ui, use)[:use])
    s0 = tol - np.abs(v0)
    s1 = tol - np.abs(v1)
    best = np.maximum(s0, s1)
    return int(best.min()), (d, bias)


def phase_cost(m):
    if m <= 0:
        return 999.0
    return 33.0 / 4.0 * (0.56 * math.log2((2 ** 64) * 33.0 / (math.pi * m)) + 5.3)


def main():
    t0 = time.perf_counter()
    base_ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    rng = np.random.default_rng(2026)
    # Stratified 40,000-point screening set: all x=1..2048 + all 34 skip witness points + dense random + edges
    x_s = np.unique(np.r_[
        np.arange(1, 2049, dtype=np.int64),
        np.array(skip_angles.WITNESS, dtype=np.int64),
        [4 ** j + d for j in range(1, 11) for d in range(-8, 9)],
        rng.integers(1, N_FULL + 1, 38000, dtype=np.int64),
    ])
    x_s = x_s[(x_s >= 1) & (x_s <= N_FULL)]
    ref_s = base_ref["ref"][x_s - 1].astype(np.uint64)
    tol_s = base_ref["tol"][x_s - 1].astype(np.int64)
    k_s, q_s, dr_s = norm_root_m7(x_s)
    # Exact target P_ex = floor? No: compare against exact floating-point P_exact = (dr / (8q+4) / ...)
    # Exact: n = (8q+4)^2 + dr, sqrt(n) = (8q+4) * sqrt(1 + eps), where eps = dr / (8q+4)^2.
    # For baseline check:
    s_b, _ = imodel.div1(q_s, dr_s)
    D_b = imodel.div2_dividend(s_b, np.zeros_like(k_s)) ^ np.array([0, 1, 2])[np.maximum(0, k_s - 7)]
    z_b, P_b = imodel.div2(q_s, D_b)
    _, P_b = imodel.quotient(z_b)
    # Exact high-precision P_ideal (for x >= 4):
    # U_ideal = 2^27 * (1 / sqrt(1 + dr/(8q+4)^2) - 1) ... wait:
    # Let's check exact U_ideal: d = 2q+1, 2^27 + U_ideal = (2d) * 2^19 / sqrt(n) * ...
    # Actually just measure P_diff = P - P_b AND relaxed LP margin!

    h_skip = skip_correction()
    u_skip = 2 * P_b + h_skip[(P_b >> 7) + 2048]
    m_base, _ = fast_relaxed_lp(q_s, k_s, u_skip & ~1, ref_s, tol_s, x_s)
    print(f"=== BASELINE CHECK ({len(x_s)} pts, {time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"  skip baseline relaxed_M = {m_base:12,d}  phase = {phase_cost(m_base):.3f} T (actual physical M = 38,669,880 -> 238.634 T)", flush=True)

    print("\n=== PART 1: DIV1 & DIV2 TRUNCATION / ROUNDING SCREEN (with baseline L=7 h_skip) ===", flush=True)
    front_cands = [
        # (name, d1_kw, d2_kw, est_saved_T)
        ("BASE (F1=5, F2=1)",               dict(F1=5, j6_cin="s6", j7_mode="mux_s6", mux_stop=15),       dict(F2=1, mux_stop=18, j12_mode="mux_1"),  0.0),
        ("F1=5 j6=1 (j6_1 style)",          dict(F1=5, j6_cin="1",  j7_mode="mux_s6_j7s7", mux_stop=15),  dict(F2=1, mux_stop=18, j12_mode="mux_1"),  8.0),
        ("F1=5 j6=1 mux_s6",                dict(F1=5, j6_cin="1",  j7_mode="mux_s6", mux_stop=15),       dict(F2=1, mux_stop=18, j12_mode="mux_1"),  5.0),
        ("F1=5 j6=ns5 mux_s6",              dict(F1=5, j6_cin="ns5",j7_mode="mux_s6", mux_stop=15),       dict(F2=1, mux_stop=18, j12_mode="mux_1"),  5.0),
        ("F1=5 NO_MUX (dig_m1)",            dict(F1=5, j6_cin="s6", j7_mode="dig_m1", mux_stop=15),       dict(F2=1, mux_stop=18, j12_mode="mux_1"), 25.0),
        ("F1=4 mux_s6 (j7..15)",            dict(F1=4, j6_cin="s6", j7_mode="mux_s6", mux_stop=15),       dict(F2=1, mux_stop=18, j12_mode="mux_1"), 40.0),
        ("F1=4 mux_s6 (j7..13)",            dict(F1=4, j6_cin="s6", j7_mode="mux_s6", mux_stop=13),       dict(F2=1, mux_stop=18, j12_mode="mux_1"), 44.0),
        ("F1=4 j6=1 mux_s6_j7s7",           dict(F1=4, j6_cin="1",  j7_mode="mux_s6_j7s7", mux_stop=15),  dict(F2=1, mux_stop=18, j12_mode="mux_1"), 45.0),
        ("F1=4 j6=1 mux_s6",                dict(F1=4, j6_cin="1",  j7_mode="mux_s6", mux_stop=15),       dict(F2=1, mux_stop=18, j12_mode="mux_1"), 42.0),
        ("F1=4 j6=ns5 mux_s6",              dict(F1=4, j6_cin="ns5",j7_mode="mux_s6", mux_stop=15),       dict(F2=1, mux_stop=18, j12_mode="mux_1"), 42.0),
        ("F1=4 NO_MUX (dig_m1)",            dict(F1=4, j6_cin="s6", j7_mode="dig_m1", mux_stop=15),       dict(F2=1, mux_stop=18, j12_mode="mux_1"), 62.0),
        ("F1=4 NO_MUX (dig_m1, j6=1)",      dict(F1=4, j6_cin="1",  j7_mode="dig_m1", mux_stop=15),       dict(F2=1, mux_stop=18, j12_mode="mux_1"), 64.0),
        ("F1=4 NO_MUX (sj)",                dict(F1=4, j6_cin="s6", j7_mode="sj",     mux_stop=15),       dict(F2=1, mux_stop=18, j12_mode="mux_1"), 62.0),
        ("F1=3 mux_s6",                     dict(F1=3, j6_cin="s6", j7_mode="mux_s6", mux_stop=15),       dict(F2=1, mux_stop=18, j12_mode="mux_1"), 75.0),
        ("F1=3 NO_MUX (dig_m1)",            dict(F1=3, j6_cin="s6", j7_mode="dig_m1", mux_stop=15),       dict(F2=1, mux_stop=18, j12_mode="mux_1"), 90.0),
        # DIV2 F2=0 tests!
        ("F1=5 + F2=0 mux_1",               dict(F1=5, j6_cin="s6", j7_mode="mux_s6", mux_stop=15),       dict(F2=0, mux_stop=17, j12_mode="mux_1"), 16.0),
        ("F1=5 + F2=0 NO_MUX (dig_m1)",     dict(F1=5, j6_cin="s6", j7_mode="mux_s6", mux_stop=15),       dict(F2=0, mux_stop=17, j12_mode="dig_m1"), 28.0),
        ("F1=5 + F2=0 NO_MUX (zj)",         dict(F1=5, j6_cin="s6", j7_mode="mux_s6", mux_stop=15),       dict(F2=0, mux_stop=17, j12_mode="zj"),    28.0),
        ("F1=4 mux_s6 + F2=0 mux_1",        dict(F1=4, j6_cin="s6", j7_mode="mux_s6", mux_stop=15),       dict(F2=0, mux_stop=17, j12_mode="mux_1"), 56.0),
        ("F1=4 mux_s6 + F2=0 NO_MUX",       dict(F1=4, j6_cin="s6", j7_mode="mux_s6", mux_stop=15),       dict(F2=0, mux_stop=17, j12_mode="dig_m1"), 68.0),
        ("F1=4 NO_MUX + F2=0 mux_1",        dict(F1=4, j6_cin="s6", j7_mode="dig_m1", mux_stop=15),       dict(F2=0, mux_stop=17, j12_mode="mux_1"), 78.0),
        ("F1=4 NO_MUX + F2=0 NO_MUX",       dict(F1=4, j6_cin="s6", j7_mode="dig_m1", mux_stop=15),       dict(F2=0, mux_stop=17, j12_mode="dig_m1"), 90.0),
        ("F1=4 j6=1 + F2=0 mux_1",          dict(F1=4, j6_cin="1",  j7_mode="mux_s6_j7s7", mux_stop=15),  dict(F2=0, mux_stop=17, j12_mode="mux_1"), 61.0),
        ("F1=4 j6=1 NO_MUX + F2=0 NO_MUX",  dict(F1=4, j6_cin="1",  j7_mode="dig_m1", mux_stop=15),       dict(F2=0, mux_stop=17, j12_mode="dig_m1"), 92.0),
        ("F1=5 j6=1 + F2=0 NO_MUX",         dict(F1=5, j6_cin="1",  j7_mode="mux_s6_j7s7", mux_stop=15),  dict(F2=0, mux_stop=17, j12_mode="dig_m1"), 36.0),
    ]

    front_results = []
    for name, d1_kw, d2_kw, est_t in front_cands:
        s1, _ = div1_param(q_s, dr_s, **d1_kw)
        D = imodel.div2_dividend(s1, np.zeros_like(k_s)) ^ np.array([0, 1, 2])[np.maximum(0, k_s - 7)]
        _, P = div2_param(q_s, D, **d2_kw)
        dp = P - P_b
        # Try shift in (-4, -3, -2, -1) for best L=7 fit
        best_m = -10**18; best_sh = -3
        for sh in (-5, -3, -1):
            h = build_h_curve(L=7, depth=13, cubic="skip_linlow", shift=sh)
            u = 2 * P + h[(P >> 7) + 2048]
            if u.min() < -524288 or u.max() >= 524288:
                continue
            m_rel, _ = fast_relaxed_lp(q_s, k_s, u & ~1, ref_s, tol_s, x_s)
            if m_rel > best_m:
                best_m = m_rel; best_sh = sh
        ph = phase_cost(best_m)
        dph = ph - phase_cost(m_base)
        print(f"  {name:34s} | dP=[{dp.min():+3d},{dp.max():+3d}] | sh={best_sh:+d} | rel_M={best_m:12,d} | dPh={dph:+6.2f} T | est_save~{est_t:4.1f} T", flush=True)
        front_results.append((name, d1_kw, d2_kw, best_m, best_sh, P))

    print("\n=== PART 2: P->U CURVE SCREEN (L=7, L=8, L=9; 0-AND WALSH / ZERO CUBIC / DEPTH) ===", flush=True)
    # Test curves on BASE, F1=4 mux_s6, F1=4 NO_MUX, F1=5+F2=0 NO_MUX, F1=4 mux_s6+F2=0 mux_1, F1=4 NO_MUX+F2=0 NO_MUX
    pick_fronts = [r for r in front_results if r[0] in (
        "BASE (F1=5, F2=1)",
        "F1=4 mux_s6 (j7..15)",
        "F1=4 NO_MUX (dig_m1)",
        "F1=5 + F2=0 NO_MUX (dig_m1)",
        "F1=4 mux_s6 + F2=0 mux_1",
        "F1=4 mux_s6 + F2=0 NO_MUX",
        "F1=4 NO_MUX + F2=0 mux_1",
        "F1=4 NO_MUX + F2=0 NO_MUX",
        "F1=5 j6=1 (j6_1 style)",
    )]
    curve_specs = [
        ("L7_d13_linlow (BASE)",  7, 13, "skip_linlow"),
        ("L7_d13_walsh6_0AND",    7, 13, "walsh6_0and"),
        ("L7_d13_walsh4_0AND",    7, 13, "walsh_0and"),
        ("L7_d13_ZERO_CUBIC",     7, 13, "zero"),
        ("L7_d12_walsh6_0AND",    7, 12, "walsh6_0and"),
        ("L7_d11_walsh4_0AND",    7, 11, "walsh_0and"),
        ("L8_d13_exact",          8, 13, "exact"),
        ("L8_d13_walsh6_0AND",    8, 13, "walsh6_0and"),
        ("L8_d13_walsh4_0AND",    8, 13, "walsh_0and"),
        ("L8_d13_ZERO_CUBIC",     8, 13, "zero"),
        ("L8_d12_walsh4_0AND",    8, 12, "walsh_0and"),
        ("L9_d13_exact",          9, 13, "exact"),
        ("L9_d13_walsh6_0AND",    9, 13, "walsh6_0and"),
        ("L9_d13_walsh4_0AND",    9, 13, "walsh_0and"),
        ("L9_d13_ZERO_CUBIC",     9, 13, "zero"),
    ]
    for fname, _, _, fm, _, P in pick_fronts:
        if fm < -5e7:
            continue
        print(f"\n  --- Frontend: {fname} ---", flush=True)
        for cname, L, depth, ctype in curve_specs:
            B = 19 - L; half = 1 << (B - 1)
            best_m = -10**18; best_sh = 0; best_C = None; best_H = None
            for sh in (-5, -3, -1, 1, 3):
                h = build_h_curve(L=L, depth=depth, cubic=ctype, shift=sh)
                u = 2 * P + h[(P >> L) + half]
                if u.min() < -524288 or u.max() >= 524288:
                    continue
                m_rel, _ = fast_relaxed_lp(q_s, k_s, u & ~1, ref_s, tol_s, x_s)
                if m_rel > best_m:
                    best_m = m_rel; best_sh = sh
                    H = (h & ~1) >> 1
                    Hr = H[(P >> L) + half]
                    Cr = ((P & ((1 << L) - 1)) + Hr) >> L
                    best_H = (int(Hr.min()), int(Hr.max()))
                    best_C = (int(Cr.min()), int(Cr.max()))
            if best_m > 0:
                print(f"    [OK  ] {cname:22s} | sh={best_sh:+2d} | H={str(best_H):12s} C={str(best_C):8s} | rel_M={best_m:11,d} | ph={phase_cost(best_m):7.3f} T", flush=True)
            else:
                print(f"    [FAIL] {cname:22s} | sh={best_sh:+2d} | rel_M={best_m:11,d}", flush=True)


if __name__ == "__main__":
    main()
