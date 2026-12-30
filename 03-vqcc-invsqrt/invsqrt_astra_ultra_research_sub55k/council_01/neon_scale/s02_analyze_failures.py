# SPDX-License-Identifier: Apache-2.0
"""Deep anatomy of F-INV-12 2^-3 ride failures & coupled-code variants on key12."""
import os, sys, json
from pathlib import Path

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
OUT_DIR = BASE / "council_01" / "neon_scale"
sys.path.insert(0, str(BASE / "research"))
import guard  # MUST be before numpy!

sys.path.insert(0, str(BASE / "work" / "key12"))
sys.path.insert(0, str(BASE / "work" / "key12" / "vendor"))

import numpy as np
import imodel as M
import norm_root as NR
from folded import correction
from angles import fit
from idle import folded_bit
from numeric import main as main_div, reference
from router import observable
from exception import offset as exc_offset


def div1_custom(Q, delta, inject_fn=None):
    """Run exact key12 DIV1 (j<=15 adaptive, j=16,17 direct digit(-6)), calling inject_fn(j, U, s, Q)
    just BEFORE step j's addition (after ext is added) to modify U (in F1=5 units, width 15-j+5+1? wait:
    before step j, U has width 15-(j-1)+5 = 21-j bits)."""
    F1 = 5
    U = M._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}

    def digit(pos, j):
        if pos == 13 - j:
            return 1
        i = pos - 6 + j
        if 0 <= i <= 6:
            return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j:
            return b[i]
        return 0

    U_hist = {}
    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (digit(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 5:
            cin = digit(p - 1, j)
        elif j == 6:
            cin = s[6]
        elif j <= 15:
            cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
        else:
            cin = digit(-6, j)
        ext = 0
        if j == 5:
            ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6:
            ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7:
            ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext
        if inject_fn is not None:
            U = inject_fn(j, U, s, Q)
        U_hist[j] = U.copy()
        U = U - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = M._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    D = M.div2_dividend(s, np.zeros_like(Q))
    return D, s, U, U_hist


def eval_x(x, k_route, q_in, D_in, coef, h_cor, oct_arr, k_for_obs=None):
    if k_for_obs is None:
        k_for_obs = k_route
    z, _ = M.div2(q_in, D_in)
    _, P = M.quotient(z)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    c_lift = (u >> 8) - (P >> 7)
    live = (u >= -(1 << 19)) & (u < (1 << 19)) & ((u ^ P) >= 0) & (c_lift >= -1) & (c_lift <= 13)
    bad_p = np.isin(P & 524287, [253056, 253057, 253184, 253312])
    live = live & (~bad_p)
    fb = folded_bit(q_in, u, k_route)
    target, tol = reference(x)
    delta_ang = np.array(coef["delta"], dtype=np.int64)
    out = {}
    for tag, ue in [("tap", u ^ fb), ("u0", u), ("u1", u ^ 1)]:
        y, r = main_div(q_in, ue)
        ok = (y >= (1 << 25)) & (y < (1 << 26)) & live
        obs = observable(y, k_for_obs)
        phase = obs.astype(np.uint64) << np.uint64(28)
        phase += oct_arr.astype(np.uint64) << np.uint64(61)
        for j in range(33):
            phase += (((obs >> j) & 1) * delta_ang[j]).astype(np.uint64)
        err = np.abs((phase - target).view(np.int64))
        slack = np.where(ok, tol - err, -(1 << 61))
        ratio = np.where(ok, err / tol, 999.0)
        out[tag] = dict(y=y, r=r, ok=ok, err=err, slack=slack, ratio=ratio, obs=obs)
    out["P"] = P
    out["u"] = u
    out["c_lift"] = c_lift
    out["live"] = live
    out["best_slack"] = np.maximum(out["u0"]["slack"], out["u1"]["slack"])
    out["best_ratio"] = np.minimum(out["u0"]["ratio"], out["u1"]["ratio"])
    return out


def check_variant(name, x, k_route, q_in, dr_in, coef, h_cor, oct_nat, inject_fn, post_xor=0):
    D0, _, _, _ = div1_custom(q_in, dr_in, None)
    Dm, _, _, _ = div1_custom(q_in, dr_in, inject_fn)
    Dm = Dm ^ post_xor
    ev = eval_x(x, k_route, q_in, Dm, coef, h_cor, oct_nat)
    # Check collisions vs k=7 (D0) for k=8 and k=9 separately
    m7 = k_route == 7
    m8 = k_route == 8
    m9 = k_route == 9
    key0 = ((q_in - 128) << 18) | (D0 & ((1 << 18) - 1))
    keym = ((q_in - 128) << 18) | (Dm & ((1 << 18) - 1))
    # Collisions of modified k8/k9 against unmodified k7
    col8_7 = set(keym[m8].tolist()) & set(key0[m7].tolist())
    col9_7 = set(keym[m9].tolist()) & set(key0[m7].tolist())
    col8_9 = set(keym[m8].tolist()) & set(keym[m9].tolist())
    f8_t = x[m8][ev["tap"]["slack"][m8] <= 0].tolist()
    f8_b = x[m8][ev["best_slack"][m8] <= 0].tolist()
    f9_t = x[m9][ev["tap"]["slack"][m9] <= 0].tolist()
    f9_b = x[m9][ev["best_slack"][m9] <= 0].tolist()
    w8 = float(ev["best_ratio"][m8].max())
    w9 = float(ev["best_ratio"][m9].max())
    print(f"{name:34s} | k8: tap={len(f8_t):2d} best={len(f8_b):2d} ({w8:.4f}) {f8_b[:8]} | "
          f"k9: tap={len(f9_t):2d} best={len(f9_b):2d} ({w9:.4f}) {f9_b[:8]} | cols(8-7:{len(col8_7)},9-7:{len(col9_7)},8-9:{len(col8_9)})")
    return Dm, ev


def main():
    coef = fit()
    h_cor = correction()
    x = np.arange(1, 256, dtype=np.int64)
    k, n, q, dr = M.norm_root(x)
    _, _, q3, dr3 = M.norm_root(np.array(NR.SMALL_N, dtype=np.int64))
    q_in, dr_in, k_route = q.copy(), dr.copy(), k.copy()
    for j in range(1, 4):
        q_in[j - 1], dr_in[j - 1], k_route[j - 1] = q3[j - 1], dr3[j - 1], 8
    oct_nat = exc_offset(x).copy()
    oct_nat[3] = 0  # natural x=4

    # 1. Anatomy of ALL failures on pure XOR g3 (r[-3] ^= 1)
    D0, s0, _, Uh0 = div1_custom(q_in, dr_in, None)
    ev0 = eval_x(x, k_route, q_in, D0, coef, h_cor, oct_nat)
    D_xor, s_xor, _, Uh_xor = div1_custom(q_in, dr_in, lambda j, U, s, Q: U ^ 4 if j == 6 else U)
    ev_xor = eval_x(x, k_route, q_in, D_xor, coef, h_cor, oct_nat)

    print("=== ANATOMY OF g3=1 (r[-3] ^= 1) FAILURES & NEAR-MISSES ===")
    for xi in [4, 8, 9, 10, 14, 16, 17, 18, 19, 21, 30, 32, 36, 49]:
        i = xi - 1
        u6 = int(Uh0[6][i])
        r_m3 = (u6 >> 2) & 1
        r_m2 = (u6 >> 3) & 1
        r_m1 = (u6 >> 4) & 1
        p0, px = int(ev0["P"][i]), int(ev_xor["P"][i])
        u0_v, ux_v = int(ev0["u"][i]), int(ev_xor["u"][i])
        h0_v = int(h_cor[(p0 >> 7) + 2048])
        hx_v = int(h_cor[(px >> 7) + 2048])
        print(f"x={xi:2d} k={int(k_route[i])} q={int(q_in[i]):3d} U6_bits(-1,-2,-3)=({r_m1},{r_m2},{r_m3}) "
              f"D:{int(D0[i]):7d}->{int(D_xor[i]):7d}({int(D_xor[i]-D0[i]):+3d}) "
              f"P:{p0:7d}->{px:7d}({px-p0:+4d}) bin:{p0>>7:5d}->{px>>7:5d} h:{h0_v:4d}->{hx_v:4d} "
              f"tap_r:{ev0['tap']['ratio'][i]:.3f}->{ev_xor['tap']['ratio'][i]:.3f} best_r:{ev_xor['best_ratio'][i]:.3f}")

    # 2. Test mathematical perturbations at j=6 (and j=5..17)!
    print("\n=== VARIANT SWEEP ON key12 (all k=8 and k=9) ===")
    # Pure XOR at j=6 (r[-3]^=1)
    check_variant("j6: U ^ 4 (naive r[-3]^=1)", x, k_route, q_in, dr_in, coef, h_cor, oct_nat,
                  lambda j, U, s, Q: U ^ 4 if j == 6 else U)
    # Exact +4 at j=6 (+2^-3)
    check_variant("j6: U + 4 (exact +2^-3)", x, k_route, q_in, dr_in, coef, h_cor, oct_nat,
                  lambda j, U, s, Q: M._wrap(U + 4, 21 - j) if j == 6 else U)
    # Exact -4 at j=6 (-2^-3)
    check_variant("j6: U - 4 (exact -2^-3)", x, k_route, q_in, dr_in, coef, h_cor, oct_nat,
                  lambda j, U, s, Q: M._wrap(U - 4, 21 - j) if j == 6 else U)
    # Exact +4 if s6==0 else -4 (sign-aligned with s6!)
    check_variant("j6: U + (1-2*s6)*4", x, k_route, q_in, dr_in, coef, h_cor, oct_nat,
                  lambda j, U, s, Q: M._wrap(U + (1 - 2 * s[6]) * 4, 21 - j) if j == 6 else U)
    check_variant("j6: U - (1-2*s6)*4", x, k_route, q_in, dr_in, coef, h_cor, oct_nat,
                  lambda j, U, s, Q: M._wrap(U - (1 - 2 * s[6]) * 4, 21 - j) if j == 6 else U)
    # 1-bit carry into r[-2] ONLY: (r[-3]^=1, r[-2]^=r_m3_init) -> exact +4 when r[-2]==0!
    check_variant("j6: U^4, r[-2]^=r_m3 (1-bit +4)", x, k_route, q_in, dr_in, coef, h_cor, oct_nat,
                  lambda j, U, s, Q: (U ^ 4 ^ (((U >> 2) & 1) << 3)) if j == 6 else U)
    # 1-bit borrow into r[-2] ONLY: (r[-3]^=1, r[-2]^=(1-r_m3_init))
    check_variant("j6: U^4, r[-2]^=~r_m3 (1-bit -4)", x, k_route, q_in, dr_in, coef, h_cor, oct_nat,
                  lambda j, U, s, Q: (U ^ 4 ^ ((1 ^ ((U >> 2) & 1)) << 3)) if j == 6 else U)
    # 2-bit carry into r[-2], r[-1]: exact +4 on low 3 bits (-3,-2,-1)!
    def add4_low3(j, U, s, Q):
        if j != 6: return U
        b3 = (U >> 2) & 1
        b2 = (U >> 3) & 1
        c2 = b3
        c1 = b3 & b2
        return U ^ 4 ^ (c2 << 3) ^ (c1 << 4)
    check_variant("j6: +4 on low 3 bits (-3,-2,-1)", x, k_route, q_in, dr_in, coef, h_cor, oct_nat, add4_low3)
    # 2-bit borrow on low 3 bits
    def sub4_low3(j, U, s, Q):
        if j != 6: return U
        b3 = (U >> 2) & 1
        b2 = (U >> 3) & 1
        c2 = 1 ^ b3
        c1 = c2 & (1 ^ b2)
        return U ^ 4 ^ (c2 << 3) ^ (c1 << 4)
    check_variant("j6: -4 on low 3 bits (-3,-2,-1)", x, k_route, q_in, dr_in, coef, h_cor, oct_nat, sub4_low3)

    # What about injecting U ^ 4 at LATER rows j = 7..17?!
    print("\n=== INJECT U ^ 4 (r[-3] ^= 1) AT ROW j = 6..17 ===")
    for j_inj in range(6, 18):
        check_variant(f"j={j_inj:2d}: U ^ 4 (r[-3]^=1 at j={j_inj})", x, k_route, q_in, dr_in, coef, h_cor, oct_nat,
                      lambda j, U, s, Q, jj=j_inj: (U ^ 4) if j == jj else U)

    # What about U ^ 2 (r[-4], weight 2^-4) and U ^ 1 (r[-5], weight 2^-5) at j=7..17?
    print("\n=== REFERENCE: U ^ 2 (2^-4) and U ^ 1 (2^-5) at j=7 ===")
    check_variant("j= 7: U ^ 2 (r[-4]^=1)", x, k_route, q_in, dr_in, coef, h_cor, oct_nat,
                  lambda j, U, s, Q: (U ^ 2) if j == 7 else U)
    check_variant("j= 7: U ^ 1 (r[-5]^=1)", x, k_route, q_in, dr_in, coef, h_cor, oct_nat,
                  lambda j, U, s, Q: (U ^ 1) if j == 7 else U)
    check_variant("j= 7: U ^ 3 (r[-4,-5]^=1)", x, k_route, q_in, dr_in, coef, h_cor, oct_nat,
                  lambda j, U, s, Q: (U ^ 3) if j == 7 else U)
    # What about exact +4 at j=6 AND post_xor D^1?
    check_variant("j6: U+4 then D^1", x, k_route, q_in, dr_in, coef, h_cor, oct_nat,
                  lambda j, U, s, Q: M._wrap(U + 4, 21 - j) if j == 6 else U, post_xor=1)
    check_variant("j6: U-4 then D^1", x, k_route, q_in, dr_in, coef, h_cor, oct_nat,
                  lambda j, U, s, Q: M._wrap(U - 4, 21 - j) if j == 6 else U, post_xor=1)

    # Check exact +4 at j=6 details on x=1..63!
    print("\n=== DETAIL: j6 exact U + 4 (+2^-3) on x=4..15 and 16..63 ===")
    Dp, _, _, _ = div1_custom(q_in, dr_in, lambda j, U, s, Q: M._wrap(U + 4, 21 - j) if j == 6 else U)
    evp = eval_x(x, k_route, q_in, Dp, coef, h_cor, oct_nat)
    for xi in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 30, 32, 36, 49]:
        i = xi - 1
        print(f"  x={xi:2d} k={int(k_route[i])} D:{int(D0[i]):7d}->{int(Dp[i]):7d}({int(Dp[i]-D0[i]):+3d}) xor={int(D0[i]^Dp[i]):3d} "
              f"P={int(evp['P'][i]):7d} tap_r={evp['tap']['ratio'][i]:.4f} best_r={evp['best_ratio'][i]:.4f}")


if __name__ == "__main__":
    main()
