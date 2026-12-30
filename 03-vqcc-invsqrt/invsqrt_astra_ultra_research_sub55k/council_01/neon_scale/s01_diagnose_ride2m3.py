# SPDX-License-Identifier: Apache-2.0
"""F-INV-12 diagnostic: exact integer evaluation of the #65 2^-3 ride on key12."""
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
from exception import offset as exc_offset, target_x4


def div1_ride(Q, delta, g1=0, g2=0, g3=0, g4=0, g5=0):
    """Exact key12 DIV1 (j<=15 adaptive, j=16,17 direct digit(-6)) with fractional bit toggles.
    g1: r[-1] at j=5 (weight 2^-1, bit 4)
    g2: r[-2] at j=5 (weight 2^-2, bit 3)
    g3: r[-3] at j=6 (weight 2^-3, bit 2)  <-- the #65 2^-3 ride!
    g4: r[-4] at j=7 (weight 2^-4, bit 1)
    g5: r[-5] at j=7 (weight 2^-5, bit 0)
    """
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
            ext = (((1 ^ s[4] ^ s[3]) ^ g1) << (F1 - 1)) + ((1 ^ g2) << (F1 - 2))
        elif j == 6:
            ext = ((1 ^ s[5] ^ s[4]) ^ g3) << (F1 - 3)
        elif j == 7:
            ext = (((s[6] ^ s[4]) ^ g4) << (F1 - 4)) + ((s[6] ^ s[5]) ^ g5)
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = M._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    D = M.div2_dividend(s, np.zeros_like(Q))
    return D, s, U


def eval_pipeline(x, k_route, q_in, D_in, coef, h_cor, oct_arr, k_for_obs=None):
    """Evaluate DIV2 -> FIVE/LIFT -> MAIN -> router observable -> exact 64-bit phase."""
    if k_for_obs is None:
        k_for_obs = k_route
    z, _ = M.div2(q_in, D_in)
    _, P = M.quotient(z)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    c_lift = (u >> 8) - (P >> 7)
    live = (u >= -(1 << 19)) & (u < (1 << 19)) & ((u ^ P) >= 0) & (c_lift >= -1) & (c_lift <= 13)
    # Check unreachable carry exceptions
    bad_p = np.isin(P & 524287, [253056, 253057, 253184, 253312])
    live = live & (~bad_p)

    fb = folded_bit(q_in, u, k_route)
    target, tol = reference(x)
    delta_ang = np.array(coef["delta"], dtype=np.int64)

    res = {}
    for mode, u_eff in [("tap", u ^ fb), ("u0", u), ("u1", u ^ 1)]:
        y, r = main_div(q_in, u_eff)
        ok_y = (y >= (1 << 25)) & (y < (1 << 26)) & live
        # High-octant consistency on k=9 if using standard router:
        # In router.py, w33..w35 use y24 when p==3 (k=9). Check exact phase directly!
        obs = observable(y, k_for_obs)
        phase = obs.astype(np.uint64) << np.uint64(28)
        phase += oct_arr.astype(np.uint64) << np.uint64(61)
        for j in range(33):
            phase += (((obs >> j) & 1) * delta_ang[j]).astype(np.uint64)
        err = np.abs((phase - target).view(np.int64))
        slack = np.where(ok_y, tol - err, -(1 << 61))
        ratio = np.where(ok_y, err / tol, 999.0)
        res[mode] = dict(y=y, r=r, obs=obs, ok=ok_y, err=err, slack=slack, ratio=ratio)
    best_slack = np.maximum(res["u0"]["slack"], res["u1"]["slack"])
    best_ratio = np.minimum(res["u0"]["ratio"], res["u1"]["ratio"])
    return dict(P=P, u=u, c_lift=c_lift, live=live, tol=tol, tap=res["tap"], u0=res["u0"], u1=res["u1"],
                best_slack=best_slack, best_ratio=best_ratio)


def main():
    coef = fit()
    h_cor = correction()
    print(f"key12 fit margin={coef['margin']}, worst_x={coef['worst_x']}, charge={coef['charge']:.6f}")

    # 1. Prepare x = 1..1023 with key12 NORM (x=1,2,3 -> SMALL_N at k=8)
    x = np.arange(1, 1024, dtype=np.int64)
    k, n, q, dr = M.norm_root(x)
    _, _, q3, dr3 = M.norm_root(np.array(NR.SMALL_N, dtype=np.int64))
    q_in = q.copy()
    dr_in = dr.copy()
    k_route = k.copy()
    for j in range(1, 4):
        q_in[j - 1] = q3[j - 1]
        dr_in[j - 1] = dr3[j - 1]
        k_route[j - 1] = 8

    # Verify baseline key12 exact match on x=1..255
    D0, s0, _ = div1_ride(q_in, dr_in)
    s_ref, _ = M.div1(q_in, dr_in)
    D_ref = M.div2_dividend(s_ref, np.zeros_like(k_route))
    assert np.array_equal(D0, D_ref), "div1_ride(0) mismatch with imodel.div1!"

    D_base = D0.copy()
    D_base[:255] ^= np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_route[:255] - 7)]
    q_base = q_in.copy()
    q4, D4 = target_x4()
    q_base[3], D_base[3] = q4, D4
    oct_base = exc_offset(x)
    ev_base = eval_pipeline(x[:255], k_route[:255], q_base[:255], D_base[:255], coef, h_cor, oct_base[:255])
    print(f"Baseline key12 (x=1..255): min_slack={int(ev_base['tap']['slack'].min())} at x={int(np.argmin(ev_base['tap']['slack'])+1)}, max_ratio={float(ev_base['tap']['ratio'].max()):.9f}")
    assert int(ev_base["tap"]["slack"].min()) == coef["margin"] and int(np.argmin(ev_base["tap"]["slack"]) + 1) == coef["worst_x"]

    # 2. Check #65 2^-3 ride (g3=1) on key12 for x=1..255!
    D_r3, s_r3, _ = div1_ride(q_in[:255], dr_in[:255], g3=1)
    # Check x=4 octant: remember in key12, oct_base[3] = 1 (for patched x4), whereas natural x4 (no external 1/8) has oct=0!
    oct_nat = oct_base[:255].copy()
    oct_nat[3] = 0  # x=4 has 1/sqrt(4)=0.5; k=9 gives +1/4 in FOLD_K + 1/4 from y24? Let's check BOTH oct=0 and oct=1 for x=4!

    print("\n=== TEST 1: Pure 2^-3 ride (g3=1) on key12 (no x4 patch) ===")
    for oct4 in (0, 1):
        oct_t = oct_nat.copy(); oct_t[3] = oct4
        ev = eval_pipeline(x[:255], k_route[:255], q_in[:255], D_r3, coef, h_cor, oct_t)
        print(f"\n--- x4 external octant = {oct4} ---")
        for cls in (8, 9):
            m = k_route[:255] == cls
            tap_sl = ev["tap"]["slack"][m]
            tap_rt = ev["tap"]["ratio"][m]
            best_sl = ev["best_slack"][m]
            best_rt = ev["best_ratio"][m]
            xs = x[:255][m]
            fails_tap = [(int(xs[i]), float(tap_rt[i]), int(tap_sl[i]), int(D0[:255][m][i]), int(D_r3[m][i]), int(D0[:255][m][i] ^ D_r3[m][i]))
                         for i in range(len(xs)) if tap_sl[i] <= 0]
            fails_best = [(int(xs[i]), float(best_rt[i]), int(best_sl[i])) for i in range(len(xs)) if best_sl[i] <= 0]
            below_m_tap = [(int(xs[i]), float(tap_rt[i]), int(tap_sl[i])) for i in range(len(xs)) if tap_sl[i] < coef["margin"]]
            print(f"  k={cls} (n={int(m.sum())}): tap fails={len(fails_tap)}, best(u0/u1) fails={len(fails_best)}, tap<margin={len(below_m_tap)}, worst_tap_ratio={float(tap_rt.max()):.6f} at x={int(xs[np.argmax(tap_rt)])}, worst_best_ratio={float(best_rt.max()):.6f} at x={int(xs[np.argmax(best_rt)])}")
            if fails_tap:
                print(f"    tap fails (x, ratio, slack, D0, Dr3, D0^Dr3): {fails_tap}")
            if fails_best:
                print(f"    best(u0/u1) fails (x, ratio, slack): {fails_best}")
            if len(below_m_tap) > len(fails_tap):
                print(f"    tap < key12_margin (x, ratio, slack): {below_m_tap}")

    # Detailed inspection of the #65 witnesses: x=17,18,19,30,49 and x=4..15!
    print("\n=== Detailed witness check: x in {4..15, 17, 18, 19, 30, 49} ===")
    ev0 = eval_pipeline(x[:255], k_route[:255], q_in[:255], D0[:255], coef, h_cor, oct_nat)
    ev3 = eval_pipeline(x[:255], k_route[:255], q_in[:255], D_r3, coef, h_cor, oct_nat)
    ev_d1 = eval_pipeline(x[:255], k_route[:255], q_in[:255], D0[:255] ^ 1, coef, h_cor, oct_nat)
    ev_d2 = eval_pipeline(x[:255], k_route[:255], q_in[:255], D0[:255] ^ 2, coef, h_cor, oct_nat)
    for xi in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 30, 49]:
        i = xi - 1
        d0_i, dr3_i = int(D0[i]), int(D_r3[i])
        print(f"  x={xi:2d} k={int(k_route[i])} q={int(q_in[i]):3d} s4={int(s0[4][i])} s5={int(s0[5][i])} r_m3_init={int(1^s0[5][i]^s0[4][i])} "
              f"D0={d0_i:7d} Dr3={dr3_i:7d} dD={dr3_i-d0_i:+3d} xor={d0_i^dr3_i:3d} "
              f"| r(D0)={ev0['tap']['ratio'][i]:.4f} r(D^1)={ev_d1['tap']['ratio'][i]:.4f} r(D^2)={ev_d2['tap']['ratio'][i]:.4f} "
              f"r(g3,tap)={ev3['tap']['ratio'][i]:.4f} r(g3,best)={ev3['best_ratio'][i]:.4f} P_r3={int(ev3['P'][i])}")

    # 3. Check collisions!
    print("\n=== TEST 2: Collision audit on key12 ===")
    def find_collisions(q_arr, D_arr, labels_x):
        key = ((q_arr.astype(np.int64) - 128) << 18) | (D_arr.astype(np.int64) & ((1 << 18) - 1))
        u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        cols = []
        for idx in np.flatnonzero(cnt > 1):
            members = [int(labels_x[j]) for j in np.flatnonzero(inv == idx)]
            cols.append(members)
        return cols

    # Case A: #65 hybrid: k=7->D0, k=8->D0^1, k=9->Dr3
    D_hyb = np.where(k_route[:255] == 9, D_r3, np.where(k_route[:255] == 8, D0[:255] ^ 1, D0[:255]))
    c_hyb_D = find_collisions(q_in[:255], D_hyb, x[:255])
    _, P_hyb = M.quotient(M.div2(q_in[:255], D_hyb)[0])
    c_hyb_P = find_collisions(q_in[:255], P_hyb, x[:255])
    print(f"  Case A (k7:D0, k8:D0^1, k9:g3): D-collisions={c_hyb_D}, P-collisions={c_hyb_P}")

    # Case B: k=7->D0, k=8->Dr3, k=9->D0^1
    D_hybB = np.where(k_route[:255] == 8, D_r3, np.where(k_route[:255] == 9, D0[:255] ^ 1, D0[:255]))
    c_hybB_D = find_collisions(q_in[:255], D_hybB, x[:255])
    print(f"  Case B (k7:D0, k8:g3, k9:D0^1): D-collisions={c_hybB_D}")

    # Case C: k=7->D0, k=8->D0^m8, k=9->Dr3^m9 for ALL m8, m9 in 0..7!
    print("\n  Case C: Sweep (k8: D0^m8, k9: Dr3^m9) over m8, m9 in 0..7:")
    for m8 in range(8):
        for m9 in range(8):
            D_c = np.where(k_route[:255] == 9, D_r3 ^ m9, np.where(k_route[:255] == 8, D0[:255] ^ m8, D0[:255]))
            cols = find_collisions(q_in[:255], D_c, x[:255])
            if not cols:
                ev = eval_pipeline(x[:255], k_route[:255], q_in[:255], D_c, coef, h_cor, oct_nat)
                m8_bad = int(np.sum(ev["tap"]["slack"][k_route[:255] == 8] <= 0))
                m9_bad = int(np.sum(ev["tap"]["slack"][k_route[:255] == 9] <= 0))
                m8_b = int(np.sum(ev["best_slack"][k_route[:255] == 8] <= 0))
                m9_b = int(np.sum(ev["best_slack"][k_route[:255] == 9] <= 0))
                if m8_b + m9_b <= 5:
                    print(f"    m8={m8} m9={m9}: 0 D-cols | tap_fail=(k8:{m8_bad},k9:{m9_bad}) best_fail=(k8:{m8_b},k9:{m9_b}) "
                          f"min_tap={int(ev['tap']['slack'].min())} min_best={int(ev['best_slack'].min())}")

    # Case D: k=7->D0, k=8->Dr3^m8, k=9->Dr3^m9 for ALL m8, m9 in 0..7!
    print("\n  Case D: Sweep (k8: Dr3^m8, k9: Dr3^m9) over m8, m9 in 0..7:")
    for m8 in range(8):
        for m9 in range(8):
            D_c = np.where(k_route[:255] == 9, D_r3 ^ m9, np.where(k_route[:255] == 8, D_r3 ^ m8, D0[:255]))
            cols = find_collisions(q_in[:255], D_c, x[:255])
            if not cols:
                ev = eval_pipeline(x[:255], k_route[:255], q_in[:255], D_c, coef, h_cor, oct_nat)
                m8_bad = int(np.sum(ev["tap"]["slack"][k_route[:255] == 8] <= 0))
                m9_bad = int(np.sum(ev["tap"]["slack"][k_route[:255] == 9] <= 0))
                m8_b = int(np.sum(ev["best_slack"][k_route[:255] == 8] <= 0))
                m9_b = int(np.sum(ev["best_slack"][k_route[:255] == 9] <= 0))
                if m8_b + m9_b <= 6:
                    print(f"    m8={m8} m9={m9}: 0 D-cols | tap_fail=(k8:{m8_bad},k9:{m9_bad}) best_fail=(k8:{m8_b},k9:{m9_b}) "
                          f"min_tap={int(ev['tap']['slack'].min())} min_best={int(ev['best_slack'].min())}")

    # Case E: k -> k - 2g (8->6, 9->7): g rides 2^-3 (r[-3]) for BOTH k=8 and k=9!
    # Check collisions separately inside {k=6, k=8} and {k=7, k=9}!
    print("\n  Case E: Fold k -> k - 2g (8->6, 9->7), check D-collisions for g riding r[-3] (g3=1) OR D^1:")
    D_r3_1023, _, _ = div1_ride(q_in, dr_in, g3=1)
    for tag, D_hi in [("g3 (2^-3 ride)", D_r3_1023), ("D^1", D0 ^ 1)]:
        D_e = np.where(k_route >= 8, D_hi, D0)
        m68 = (k_route == 6) | (k_route == 8)
        m79 = (k_route == 7) | (k_route == 9)
        c68 = find_collisions(q_in[m68], D_e[m68], x[m68])
        c79 = find_collisions(q_in[m79], D_e[m79], x[m79])
        print(f"    {tag:16s}: {{6,8}} D-cols={c68}, {{7,9}} D-cols={c79}")

    # 4. Also check ALL 8 combinations (g1,g2,g3) in {0,1}^3 on k=8 and k=9 on key12!
    print("\n=== TEST 3: All 8 injective (g1,g2,g3) masks on key12 ===")
    for mask in range(8):
        g1, g2, g3 = (mask >> 0) & 1, (mask >> 1) & 1, (mask >> 2) & 1
        Dm, _, _ = div1_ride(q_in[:255], dr_in[:255], g1=g1, g2=g2, g3=g3)
        ev = eval_pipeline(x[:255], k_route[:255], q_in[:255], Dm, coef, h_cor, oct_nat)
        for cls in (8, 9):
            m = k_route[:255] == cls
            t_f = x[:255][m][ev["tap"]["slack"][m] <= 0].tolist()
            b_f = x[:255][m][ev["best_slack"][m] <= 0].tolist()
            print(f"  (g1,g2,g3)=({g1},{g2},{g3}) k={cls}: tap_fails({len(t_f)})={t_f[:10]} best_fails({len(b_f)})={b_f[:10]} min_best={int(ev['best_slack'][m].min())}")

    # 5. Check NW.plan savings in DIV1 if free increases +1 (5->6 at j=7..13, 7->8 at j=6)
    import invsqrt_fc_narrow as NW
    print("\n=== TEST 4: DIV1 NW.plan savings with +1 free wire ===")
    for L in range(5, 13):
        _, c5 = NW.plan(L, 5)
        _, c6 = NW.plan(L, 6)
        _, c7 = NW.plan(L, 7)
        _, c8 = NW.plan(L, 8)
        print(f"  L={L:2d}: C=5:{c5:5.2f} C=6:{c6:5.2f} (d={c6-c5:+5.2f}) | C=7:{c7:5.2f} C=8:{c8:5.2f} (d={c8-c7:+5.2f})")


if __name__ == "__main__":
    main()
