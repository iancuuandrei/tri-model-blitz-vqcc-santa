# SPDX-License-Identifier: Apache-2.0
"""Fast 3.13M goldmine sweep of the 4 highest-leverage discoveries:
  1. L=8 (B=11, C in [-1,4] or [0,4]) with cub(4)=0 (keeping x=5 & x=3 safe!) and optimal cub[0..7]!
  2. DIV1 early r[-5] retirement (F1=5 for j=7..k_drop-1, F1=4 for j=k_drop..17, k_drop in 8..13)!
  3. DIV1 pure F1=4 with centered rounding (j6, j7, ext7, mux_stop, mux_ref) on ALL 3.13M!
  4. DIV2 early u[-1] drop / j18 truncation (keeping F1=5 or hybrid DIV1) on ALL 3.13M!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
COUNCIL = ARCH / "council58"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

import imodel
from numeric import main as m7_main
from router import observable
from diagnose_m7 import norm_root_m7, phase_cost, N_FULL
from diag_3m_corners import build_h_table, eval_3m_fast


def div1_hybrid(Q, delta, k_drop=10, j6_cin="s6", j7_rule="mux_s6", ext7_bit=1, mux_stop=15):
    """m=7 DIV1 that keeps F1=5 (r[-5], r[-4]) for j=7..k_drop-1, then drops r[-5] (p=-4) for j>=k_drop!
    When k_drop == 7: pure F1=4 (never allocates r[-5]).
    When k_drop == 18: baseline F1=5.
    """
    F1 = 5
    U = imodel._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    base_low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    wraps = 0

    def dig(pos, j):
        if pos == 13 - j: return np.ones_like(U)
        i = pos - 6 + j
        if 0 <= i <= 6: return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return np.zeros_like(U)

    for j in range(1, 18):
        b[j] = 1 - s[j]
        if j <= 6:
            p = base_low[j]
        elif j < k_drop:
            p = -5
        else:
            p = -4
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (dig(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5:
            cin = dig(p - 1, j)
        elif j == 6:
            cin = s[6] if j6_cin == "s6" else (1 if j6_cin == "1" else dig(p - 1, j))
        elif j < k_drop:
            # F1=5 rows: exact skip rule
            if j <= mux_stop:
                cin = np.where(s[j] == s[6], dig(-7, j), dig(-6, j))
            else:
                cin = dig(-6, j)
        else:
            # F1=4 rows (p = -4): drop r[-5] (zero out bit 0 of U at j == k_drop!)
            if j == k_drop:
                U = U & ~1  # drop r[-5] bit cleanly (since r[-5] is retired!)
            if j <= mux_stop:
                if j7_rule == "mux_s6":
                    cin = np.where(s[j] == s[6], dig(-6, j), dig(-5, j))
                elif j7_rule == "mux_s6_round":
                    # Wait: at j == k_drop, we ALSO still had r[-5] BEFORE retiring it!
                    # Standard mux at p=-4:
                    cin = np.where(s[j] == s[6], dig(-6, j), dig(-5, j))
                elif j7_rule == "mux_1":
                    cin = np.where(s[j] == 1, dig(-6, j), dig(-5, j))
                elif j7_rule == "dig_m1":
                    cin = dig(-5, j)
            else:
                cin = dig(-5, j)

        ext = 0
        if j == 5:
            ext = ((1 ^ s[4] ^ s[3]) << 4) + (1 << 3)
        elif j == 6:
            ext = (1 ^ s[5] ^ s[4]) << 2
        elif j == 7:
            ext = ((s[6] ^ s[4]) << 1)
            if k_drop > 7:
                ext += (s[6] ^ s[5])
            elif ext7_bit == 1:
                pass
        # When j >= k_drop, U bit 0 is dead (0), addition starts at bit 1 (p=-4 -> p+F1=1)!
        U_new = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        bits = 15 - j + F1
        lo_lim = -(1 << (bits - 1)); hi_lim = (1 << (bits - 1)) - 1
        wraps += int(np.sum((U_new < lo_lim) | (U_new > hi_lim)))
        U = imodel._wrap(U_new, bits)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U, wraps


def div2_hybrid(Q, D, drop_j=18, j18_mode="free"):
    """m=7 DIV2 with u[-1] dropped at j=drop_j (drop_j=18 -> just simplify j=18; drop_j=16 -> drop at j=16, etc.)"""
    V = D.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    wraps = 0

    def dig(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8: return np.ones_like(V)
        if 1 <= i <= 7: return (Q >> (i - 1)) & 1
        return np.zeros_like(V)

    for j in range(1, 19):
        if j <= 9: p = 9 - j
        elif j <= 11: p = 0
        elif j < drop_j: p = -1
        else: p = 0
        T = np.zeros_like(V)
        for pos in range(p, 19):
            T = T + (dig(pos, j) << (pos + 1))
        if j <= 9: cin = 0
        elif j == 10: cin = z[10]
        elif j == 11: cin = dig(-1, 11)
        elif j < drop_j:
            cin = np.where(z[j] == 1, dig(-2, j), dig(-3, j))
        else:
            if j == drop_j:
                V = V & ~1  # u[-1] retired before j=drop_j!
            if j == 18:
                if j18_mode == "free":
                    # V has bit 0 = 0, bit 1 = u[0], bit 2 = u[1]=z[18]!
                    # Adding/subtracting 1 at bit 1 makes z[19] = ~u[0] (0 T!!)
                    z[19] = 1 - ((V >> 1) & 1)
                    continue
                elif j18_mode == "v6":
                    cin = (Q >> 6) & 1
                elif j18_mode == "mux_1":
                    cin = np.where(z[18] == 1, dig(-1, 18), dig(-2, 18))
            else:
                cin = np.where(z[j] == 1, dig(-1, j), dig(-2, j))
        ext = (z[11] ^ (Q & 1)) if (j == 12 and drop_j > 12) else 0
        V_new = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        bits = (18 if j == 1 else 19 - j) + 1
        lo_lim = -(1 << (bits - 1)); hi_lim = (1 << (bits - 1)) - 1
        wraps += int(np.sum((V_new < lo_lim) | (V_new > hi_lim)))
        V = imodel._wrap(V_new, bits)
        z[j + 1] = (V < 0).astype(np.int64)
    _, P = imodel.quotient(z)
    return z, P, wraps


def build_P_3m(fn):
    k_all = np.empty(N_FULL, dtype=np.uint8)
    q_all = np.empty(N_FULL, dtype=np.uint8)
    P_all = np.empty(N_FULL, dtype=np.int32)
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    wr_tot = 0
    for lo in range(0, N_FULL, 262144):
        hi = min(lo + 262144, N_FULL)
        xs = np.arange(lo + 1, hi + 1, dtype=np.int64)
        k, q, dr = norm_root_m7(xs)
        P, wr = fn(k, q, dr, code_arr)
        wr_tot += wr
        k_all[lo:hi] = k; q_all[lo:hi] = q; P_all[lo:hi] = P
    return k_all, q_all, P_all, wr_tot


def main():
    base_ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    d5 = np.load(HERE / "cache_F1_5_F2_1.npz")
    k5, q5, P5 = d5["k"], d5["q"], d5["P"]

    print("=== 1. L=8 CUBIC SWEEP WITH cub[5]=2 (KEEPING x=5 SAFE!) ON ALL 3,133,452 INPUTS ===", flush=True)
    # Key discovery: x=5 (k=9, mag=5, P7=0) requires cub[5]<=2 on L=8, while x=3 (mag=4, P7=1) ALLOWS cub[4]=1!
    l8_cands = [
        ("L8 [00011246] sh=-3",         [0,0,0,1,1,2,4,6], -3, None),
        ("L8 [00111246] sh=-3",         [0,0,1,1,1,2,4,6], -3, None),
        ("L8 [00001246] sh=-3",         [0,0,0,0,1,2,4,6], -3, None),
        ("L8 [00011256] sh=-3",         [0,0,0,1,1,2,5,6], -3, None),
        ("L8 [00011247] sh=-3 c2040",   [0,0,0,1,1,2,4,7], -3, 2040),
        ("L8 [00011257] sh=-3 c2040",   [0,0,0,1,1,2,5,7], -3, 2040),
        ("L8 [00111256] sh=-3",         [0,0,1,1,1,2,5,6], -3, None),
        ("L8 [00011245] sh=-3",         [0,0,0,1,1,2,4,5], -3, None),
    ]
    for lbl, mv, sh, mh in l8_cands:
        h = build_h_table(8, 13, mv, shift=sh, max_h=mh)
        eval_3m_fast(lbl, k5, q5, P5, 8, h, base_ref, do_taps=True, fixed_mask=8589934562)

    print("\n=== 2. DIV1 HYBRID EARLY r[-5] RETIREMENT (k_drop = 8, 9, 10, 11, 12, 13) ON ALL 3.13M ===", flush=True)
    h7_best = build_h_table(7, 13, [0,0,0,1,1,3,4,6], shift=-3)
    for k_drop in (13, 12, 11, 10, 9, 8):
        def fn_d1(k, q, dr, ca, kd=k_drop):
            s1, _, wr = div1_hybrid(q, dr, k_drop=kd)
            D = imodel.div2_dividend(s1, np.zeros_like(k)) ^ ca[np.maximum(0, k - 7)]
            z2, _ = imodel.div2(q, D)
            _, P = imodel.quotient(z2)
            return P, wr
        kk, qq, PP, wr = build_P_3m(fn_d1)
        if wr > 0:
            print(f"  DIV1 k_drop={k_drop:2d}: WRAPS={wr}!", flush=True)
            continue
        m = eval_3m_fast(f"DIV1 k_drop={k_drop:2d} + L7 [00011346]", kk, qq, PP, 7, h7_best, base_ref, do_taps=True, fixed_mask=8589934562)

    print("\n=== 3. DIV2 HYBRID EARLY u[-1] RETIREMENT (drop_j = 18, 17, 16, 15, 14) ON ALL 3.13M ===", flush=True)
    for drop_j, jm in [(18, "free"), (18, "v6"), (17, "free"), (16, "free"), (15, "free"), (14, "free")]:
        def fn_d2(k, q, dr, ca, dj=drop_j, mode=jm):
            s1, _ = imodel.div1(q, dr)
            D = imodel.div2_dividend(s1, np.zeros_like(k)) ^ ca[np.maximum(0, k - 7)]
            _, P, wr = div2_hybrid(q, D, drop_j=dj, j18_mode=mode)
            return P, wr
        kk, qq, PP, wr = build_P_3m(fn_d2)
        if wr > 0:
            print(f"  DIV2 drop_j={drop_j:2d} ({jm}): WRAPS={wr}!", flush=True)
            continue
        eval_3m_fast(f"DIV2 drop_j={drop_j:2d}({jm}) + L7 [00011346]", kk, qq, PP, 7, h7_best, base_ref, do_taps=True, fixed_mask=8589934562)


if __name__ == "__main__":
    main()
