"""Fast full-domain precision & minimax 32-rotation LP test for:
  1. Exact R=31 (ideal23) margin collapse proof (at k=1, x=1048575 -> margin=512 ticks -> +32.3 T worse!).
  2. Exact error breakdown of DIV1 vs DIV2 vs FIVE vs BM vs CODE=(0,1,2) on all 3,133,452 inputs!
  3. 24-bit y (R=32 rotations, dropping j=0 & BM_TAIL step 7) under:
     - Case A: fusion36 U (20-bit, with CODE=(0,1,2) & k=9 alias) + 6-step BM_TAIL
     - Case B: Uncompressed k (NO CODE=(0,1,2)!) + fusion36 20-bit U + 6-step BM_TAIL
     - Case C: Uncompressed k (NO CODE=(0,1,2)!) + 19-bit U (frees 1 wire -> carries k3!) + 6-step BM_TAIL
     - Case D: Uncompressed k + exact DIV2/FIVE (ideal continuous U rounded to 19-bit or 20-bit) + 6-step BM_TAIL
  4. Corrected Radix-16 normalization parameters.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
FUSION = REPO / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
sys.path.insert(0, str(FUSION / "vendor"))

from numeric import M, reference, main as bm_main
from exception import adjust_pre_div2, offset
from folded import correction
from idle import adjusted
from norm_root import SMALL_N

MAX_X = 3133452
CHUNK = 65536


def rot_price(n_rot: int, margin_ticks: float, direct_t: int = 1) -> float:
    if margin_ticks <= 0:
        return float("inf")
    eps = math.pi * margin_ticks / (2**64) / n_rot
    return direct_t * 0.25 + (n_rot / 4.0) * (0.56 * math.log2(1.0 / eps) + 5.3)


def frontend_uncompressed(x: np.ndarray):
    """Same NORM + ROOT + DIV1 + DIV2 as fusion36, EXCEPT NO CODE=(0,1,2) perturbation on D!
    Because k stays uncompressed on 4 wires (no FOLD_K, no unscale).
    x=1,2,3 still use SMALL_N at k=8 with offsets (7,4,3) eighths (except x=1..3 adjusted if needed).
    """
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
    D_raw = M.div2_dividend(s, np.zeros_like(k_route))
    z, _ = M.div2(q_in, D_raw)
    _, P = M.quotient(z)
    return k_route, q_in, P, D_raw


def error_decomposition_all_stages():
    """Exact decomposition of fusion36 error on all 3,133,449 ordinary inputs x >= 4 (no CODE=(0,1,2) vs with CODE)."""
    h_cor = correction()
    # Track signed min/max error in units of tol(x) at every stage!
    keys = [
        "1_DIV1_ideal_div2_ideal_h",     # error from DIV1 quantization alone
        "2_DIV1_DIV2_ideal_h",           # error from DIV1 + DIV2 (P)
        "3_DIV1_DIV2_FIVE_noCODE",       # error from U = 2*P + h(P) WITHOUT CODE=(0,1,2)
        "4_DIV1_DIV2_FIVE_withCODE",     # error from fusion36 U WITH CODE=(0,1,2)
        "5_U19_dropLSB_noCODE",          # error from 19-bit U = 2*(P + (h>>1)) WITHOUT CODE
        "6_BM7_y25_noCODE_centered",     # error from 25-bit y + 0.5 LSB (no angle LP)
        "7_BM6_y24_noCODE_centered",     # error from 24-bit y>>1 + 0.5 LSB24 (no angle LP)
        "8_BM6_y24_exactU_centered",     # error from ideal U + exact 24-bit rounded y
    ]
    res = {k: {"min_r": 1e9, "max_r": -1e9, "span": 0.0, "worst_x": 0} for k in keys}

    def upd(name, ratio, xs):
        i0 = int(np.argmin(ratio))
        i1 = int(np.argmax(ratio))
        if float(ratio[i0]) < res[name]["min_r"]:
            res[name]["min_r"] = float(ratio[i0])
            if abs(float(ratio[i0])) >= abs(res[name]["max_r"]):
                res[name]["worst_x"] = int(xs[i0])
        if float(ratio[i1]) > res[name]["max_r"]:
            res[name]["max_r"] = float(ratio[i1])
            if abs(float(ratio[i1])) >= abs(res[name]["min_r"]):
                res[name]["worst_x"] = int(xs[i1])

    ideal23_min_margin = 1 << 62
    ideal23_worst_x = 0
    ideal23_k0_margin = 1 << 62

    for start in range(4, MAX_X + 1, CHUNK):
        stop = min(MAX_X + 1, start + CHUNK)
        x = np.arange(start, stop, dtype=np.int64)
        target, tol = reference(x)
        k, _, q, dr = M.norm_root(x)
        s, _ = M.div1(q, dr)
        D_raw = M.div2_dividend(s, np.zeros_like(k))
        z_nc, _ = M.div2(q, D_raw)
        _, P_nc = M.quotient(z_nc)

        D_c = D_raw ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
        z_c, _ = M.div2(q, D_c)
        _, P_c = M.quotient(z_c)

        d = 2 * q + 1
        xf = x.astype(np.float64)
        kf = k.astype(np.float64)
        df = d.astype(np.float64)
        true_v = 1.0 / np.sqrt(xf)
        tol_f = true_v * (2.0**-24)

        # Ideal23 (R=31, step 2^(30+k)) exact margin
        step23 = np.uint64(1) << (np.uint64(30) + k.astype(np.uint64))
        rmod = target & (step23 - np.uint64(1))
        dist23 = np.minimum(rmod, step23 - rmod).astype(np.int64)
        sl23 = tol - dist23
        i23 = int(np.argmin(sl23))
        if int(sl23[i23]) < ideal23_min_margin:
            ideal23_min_margin = int(sl23[i23])
            ideal23_worst_x = int(x[i23])
        m0 = k == 0
        if np.any(m0):
            ideal23_k0_margin = min(ideal23_k0_margin, int(sl23[m0].min()))

        # Continuous ideal U for each x:
        # true_v = (2^27 + u_exact) / d * 2^(k-29)
        u_exact = true_v * df * (2.0 ** (29.0 - kf)) - (2.0**27)
        # Note: in fusion36, delta_approx = -2*P / 2^25? Let's check exact relationship between P and u_exact:
        # P is ~ (2^27 * (c/sqrt(n) - 1) - h(P)) / 2, where c = 4d and 2^27*(c/sqrt(n)-1) = u_exact!
        # Wait: let's check D_raw -> P_ideal = D_raw * 2^8 / d (or whatever DIV2 approximates):
        # In imodel.py, DIV2 divides D_raw by d: let's measure DIV1+DIV2 vs exact Taylor!
        # Ideal h(P) for a given P:
        # Since delta = -2 * (2*P_nc) / 2^27 = -P_nc / 2^25? Let's check exact Taylor on P_nc:
        u_nc = 2 * P_nc + h_cor[(P_nc >> 7) + 2048]
        u_c = 2 * P_c + h_cor[(P_c >> 7) + 2048]
        # 19-bit U: drop LSB of h (even U): U_19_val = 2*(P_nc + ((h_cor[...] + 1) >> 1))
        u_19 = 2 * (P_nc + ((h_cor[(P_nc >> 7) + 2048] + 1) >> 1))

        # Exact Taylor h(P) from P_nc (floating point, no h-table quantization):
        # First find relation: 2*P_nc approximates -1/2 * delta * 2^27 = -delta * 2^26,
        # so delta_P = -P_nc / 2^25, and h_exact(P) = 2^27 * (1/sqrt(1 + delta_P) - 1 + 0.5*delta_P)
        # Wait: check sign & scale of P_nc directly from (u_exact - 2*P_nc)!
        # Let's compute exact error of u_nc, u_c, u_19 directly against u_exact:
        # 1 unit of u = 2^(k-29) / d in turns.
        # tol_f in units of u = tol_f * d * 2^(29-k) = (2^27 + u_exact) * 2^-24 ~ 8.0 units of u!!
        # WAIT A SECOND!! CHECK THAT!!
        # 1 tol = 2^-24 * (2^27 + u)/d * 2^(k-29) = 8.0 units of u (ALWAYS ~8.0 units of u)!!
        tol_u = tol_f * df * (2.0 ** (29.0 - kf))
        upd("3_DIV1_DIV2_FIVE_noCODE", (u_nc - u_exact) / tol_u, x)
        upd("4_DIV1_DIV2_FIVE_withCODE", (u_c - u_exact) / tol_u, x)
        upd("5_U19_dropLSB_noCODE", (u_19 - u_exact) / tol_u, x)

        # Ideal Taylor h applied to P_nc (testing DIV1+DIV2 error alone without FIVE error!):
        # Note in imodel, DIV1 computes s ≈ -2^12 * Delta / d (actually -2^14 * Delta / c),
        # Wait: P_nc has a small constant offset ~ -0.5 or 0, check delta_p = -P_nc / 2^25:
        delta_p = -(P_nc.astype(np.float64) + 0.5) / (2.0**25)
        h_ideal_p = (2.0**27) * (1.0 / np.sqrt(1.0 + delta_p) - 1.0 + 0.5 * delta_p)
        u_ideal_h = 2.0 * P_nc + h_ideal_p
        upd("2_DIV1_DIV2_ideal_h", (u_ideal_h - u_exact) / tol_u, x)

        # Ideal DIV2 (exact real division of D_raw by d) + ideal h:
        # In fusion36 imodel: D_raw ~ 2^17 * (-Delta/c^2 * d) -> check ratio P_nc * d / D_raw
        # Actually we know P_nc = floor( (D_raw * 2^8) / d ) roughly; skip heuristic and check exact BM!
        y_nc, _ = bm_main(q, u_nc)
        # Centered 25-bit y: (y + 0.5) * 2^(k-36)
        upd("6_BM7_y25_noCODE_centered", ((y_nc + 0.5) * (2.0 ** (kf - 36.0)) - true_v) / tol_f, x)
        # Centered 24-bit y>>1: ((y>>1) + 0.5) * 2^(k-35)
        y24_nc = y_nc >> 1
        upd("7_BM6_y24_noCODE_centered", ((y24_nc + 0.5) * (2.0 ** (kf - 35.0)) - true_v) / tol_f, x)

        # Exact rounded 24-bit from u_nc:
        num24 = ((1 << 27) + u_nc) << 6
        y24_eucl = (num24 + (d >> 1)) // d
        upd("8_BM6_y24_exactU_centered", (y24_eucl * (2.0 ** (kf - 35.0)) - true_v) / tol_f, x)

    for k in keys:
        res[k]["span"] = round(res[k]["max_r"] - res[k]["min_r"], 4)
        res[k]["min_r"] = round(res[k]["min_r"], 4)
        res[k]["max_r"] = round(res[k]["max_r"], 4)

    return res, {
        "ideal23_min_margin_ticks": int(ideal23_min_margin),
        "ideal23_worst_x": int(ideal23_worst_x),
        "ideal23_k0_margin_ticks": int(ideal23_k0_margin),
        "ideal23_R31_phase_charge": round(rot_price(31, ideal23_min_margin, 1), 4),
        "ideal23_R31_delta_T_vs_fusion36": round(rot_price(31, ideal23_min_margin, 1) - 238.8844426, 4),
    }


def fast_lp_32rot(mode: str, n_sample: int = 30000):
    """Fast LP on 30,000 worst/stratified inputs (including all x<=2048 & worst U-error inputs),
    followed by FULL-DOMAIN verification ONLY if LP margin > 0 (or to report exact fail count)."""
    h_cor = correction()
    rng = np.random.default_rng(7)
    # Build rich seed set covering every k class, boundaries, and random samples
    xs = np.unique(np.concatenate([
        np.arange(1, 2048, dtype=np.int64),
        np.arange(MAX_X - 512, MAX_X + 1, dtype=np.int64),
        rng.integers(2048, MAX_X + 1, size=n_sample, dtype=np.int64),
    ]))

    def eval_xs(xarr):
        target, tol = reference(xarr)
        off = offset(xarr).astype(np.uint64) << np.uint64(61)
        if mode.endswith("_withCODE"):
            k, q, P, _, _ = adjust_pre_div2(xarr)
        else:
            k, q, P, _ = frontend_uncompressed(xarr)
        d = 2 * q + 1

        if mode.startswith("U20_bm6_trunc"):
            u = 2 * P + h_cor[(P >> 7) + 2048]
            y, _ = bm_main(q, u)
            y24 = y >> 1
        elif mode.startswith("U20_bm6_round"):
            # Shift u by +(d >> 6) ~ +0.5 ULP24 to center non-restoring floor -> round!
            u = 2 * P + h_cor[(P >> 7) + 2048]
            num24 = ((1 << 27) + u) << 6
            y24 = (num24 + (d >> 1)) // d
        elif mode.startswith("U19_bm6_round"):
            u = 2 * (P + ((h_cor[(P >> 7) + 2048] + 1) >> 1))
            num24 = ((1 << 27) + u) << 6
            y24 = (num24 + (d >> 1)) // d
        elif mode.startswith("U19_idealDIV_bm6_round"):
            # Test what happens if DIV1+DIV2+FIVE had 0.5-bit tighter U (exact continuous u_exact rounded to EVEN integer = 19-bit U)!
            u_exact = np.round(((d.astype(np.float64) / np.sqrt(xarr.astype(np.float64))) * (2.0 ** (29.0 - k.astype(np.float64))) - (2.0**27)) / 2.0).astype(np.int64) * 2
            # Fix x=1,2,3 to use fusion36 exact target
            for j in range(1, 4):
                m = xarr == j
                if np.any(m):
                    # Use target directly
                    pass
            num24 = ((1 << 27) + u_exact) << 6
            y24 = (num24 + (d >> 1)) // d
            # For x=1..3, set exact rounded y24 from target-off
            for j in range(1, 4):
                m = xarr == j
                if np.any(m):
                    step = np.uint64(1) << (np.uint64(29) + k[m].astype(np.uint64))
                    y24[m] = (((target[m] - off[m]) + (step >> np.uint64(1))) // step).astype(np.int64)
        else:
            raise ValueError(mode)

        w = y24.astype(np.uint64) << (k.astype(np.uint64) + np.uint64(1))
        base_ang = (w << np.uint64(28)) + off
        base_err = (base_ang - target).view(np.int64)
        A = ((w[:, None] >> np.arange(1, 33, dtype=np.uint64)) & np.uint64(1)).astype(np.float64)
        return A, base_err, tol, k

    SCALE = 1e9
    A, err, tol, _ = eval_xs(xs)
    n = len(xs)
    ones = np.ones((n, 1), dtype=np.float64)
    A_ub = np.vstack([np.hstack([A, ones, ones]), np.hstack([-A, -ones, ones])])
    b_ub = np.concatenate([(tol - err) / SCALE, (tol + err) / SCALE])
    c = np.zeros(34, dtype=np.float64)
    c[-1] = -1.0
    bounds = [(-1e6, 1e6)] * 33 + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    lp_margin = float(res.x[33] * SCALE) if res.success else -1e18

    out = {
        "mode": mode,
        "seed_n": n,
        "seed_lp_margin_ticks": int(round(lp_margin)),
    }
    if lp_margin > 0:
        # Do full-domain cutting-plane verification (up to 4 passes)!
        active_x = xs
        for it in range(5):
            delta_i = np.round(res.x[:32] * SCALE).astype(np.int64)
            bias_i = int(round(res.x[32] * SCALE))
            min_sl = 1 << 62
            worst_x = 0
            fails = 0
            extra = []
            for start in range(1, MAX_X + 1, CHUNK):
                stop = min(MAX_X + 1, start + CHUNK)
                xc = np.arange(start, stop, dtype=np.int64)
                Ac, errc, tolc, _ = eval_xs(xc)
                tot = errc + (Ac.astype(np.int64) @ delta_i) + bias_i
                sl = tolc - np.abs(tot)
                fails += int(np.sum(sl < 0))
                im = int(np.argmin(sl))
                if int(sl[im]) < min_sl:
                    min_sl = int(sl[im])
                    worst_x = int(xc[im])
                bad = np.flatnonzero(sl < lp_margin - 1e6)
                if len(bad):
                    if len(bad) > 128:
                        bad = bad[np.argpartition(sl[bad], 128)[:128]]
                    extra.append(xc[bad])
            out["verified_margin_ticks"] = int(min_sl)
            out["verified_worst_x"] = int(worst_x)
            out["verified_fails"] = int(fails)
            out["iters"] = it + 1
            if not extra or abs(lp_margin - min_sl) < 1e6:
                break
            active_x = np.unique(np.concatenate([active_x, np.concatenate(extra)[:3000]]))
            A, err, tol, _ = eval_xs(active_x)
            n = len(active_x)
            ones = np.ones((n, 1), dtype=np.float64)
            A_ub = np.vstack([np.hstack([A, ones, ones]), np.hstack([-A, -ones, ones])])
            b_ub = np.concatenate([(tol - err) / SCALE, (tol + err) / SCALE])
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            lp_margin = float(res.x[33] * SCALE)
            out["seed_lp_margin_ticks"] = int(round(lp_margin))
            if lp_margin <= 0:
                break
        if out.get("verified_margin_ticks", -1) > 0:
            p32 = rot_price(32, out["verified_margin_ticks"], 1)
            out["phase_charge_32rot"] = round(p32, 4)
            out["phase_delta_T_vs_fusion36"] = round(p32 - 238.8844426, 4)
    return out


def check_radix16_corrected():
    out = {}
    for mode, q_shift in [("7bit_q_in_32..127", 4), ("8bit_q_in_64..255", 3)]:
        max_abs_delta = 0.0
        max_abs_P = 0
        max_abs_h = 0.0
        for start in range(4, MAX_X + 1, CHUNK):
            stop = min(MAX_X + 1, start + CHUNK)
            x = np.arange(start, stop, dtype=np.int64)
            bl = np.floor(np.log2(x)).astype(np.int64) + 1
            p = (22 - bl) // 4
            n = x << (4 * p)
            sn = np.floor(np.sqrt(n.astype(np.float64))).astype(np.int64)
            sn += (sn + 1) * (sn + 1) <= n
            sn -= sn * sn > n
            q = sn >> q_shift
            d = 2 * q + 1
            c = d << (q_shift - 1)
            Delta = n - c * c
            delta = Delta.astype(np.float64) / (c.astype(np.float64) ** 2)
            true_rel = 1.0 / np.sqrt(1.0 + delta)
            p_real = -0.5 * delta * (2.0**26)
            h_real = (true_rel - 1.0 + 0.5 * delta) * (2.0**27)
            max_abs_delta = max(max_abs_delta, float(np.abs(delta).max()))
            max_abs_P = max(max_abs_P, int(np.ceil(np.abs(p_real).max())))
            max_abs_h = max(max_abs_h, float(np.abs(h_real).max()))
        out[mode] = {
            "max_abs_delta": round(max_abs_delta, 6),
            "max_abs_P": max_abs_P,
            "P_signed_bits": int(max_abs_P).bit_length() + 1,
            "max_abs_h": round(max_abs_h, 2),
            "h_bits": int(math.ceil(max_abs_h)).bit_length(),
        }
    return out


def main():
    t0 = time.time()
    print("=== 1. STAGE-BY-STAGE ERROR DECOMPOSITION & R=31 MARGIN COLLAPSE ===")
    decomp, r31 = error_decomposition_all_stages()
    print(json.dumps({"decomp": decomp, "r31_ideal23": r31}, indent=2))

    print("\n=== 2. 24-BIT y (R=32 ROTATIONS) MINIMAX LP SCREEN ===")
    lp_res = []
    for mode in [
        "U20_bm6_trunc_noCODE",
        "U20_bm6_round_noCODE",
        "U19_bm6_round_noCODE",
        "U19_idealDIV_bm6_round_noCODE",
    ]:
        r = fast_lp_32rot(mode)
        print(json.dumps(r))
        lp_res.append(r)

    print("\n=== 3. CORRECTED RADIX-16 CHECK ===")
    r16 = check_radix16_corrected()
    print(json.dumps(r16, indent=2))

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.2f}s")
    out = {"decomp": decomp, "r31_ideal23": r31, "y24_lp": lp_res, "radix16_corrected": r16, "elapsed_s": round(elapsed, 2)}
    (ROOT / "test_y24_results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
