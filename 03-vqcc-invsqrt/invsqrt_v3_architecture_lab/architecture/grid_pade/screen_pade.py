"""Quantitative numerical screen of rational / Pade coordinates for InvSqrt DIV1 + DIV2.

Compares:
  1. Ideal rational / Pade families (analytic error on all 3,133,452 inputs):
     - P1 ([1/1] Pade): DIV1 linear (alpha=0), DIV2 shifted d - 3/2 w (beta=-3/2)
     - P2a (Exact Mobius): DIV1 continued root (alpha=-1), DIV2 shifted d + s (beta=-1)
     - P2b (Alt Mobius): DIV1 alpha=+1, DIV2 shifted d - 2w (beta=-2)
     - P3 (Pure DIV1 self-shifted Pade): DIV1 solves 2dw - 3w^2 = -Delta/16 (alpha=-3, beta=0), DIV2 plain d
     - P3c (DIV1 [1/2] Pade / quadratic+cubic): DIV1 solves 2dw - 3w^2 + 4w^3/d = -Delta/16, DIV2 plain d
     - P4 (Shifted by raw Delta): d + gamma * Delta (demonstrates d-dependence obstruction)
  2. Quantized / finite-precision denominator truncation sensitivity:
     - How many bits of s or w are required in DIV2's shifted denominator (P1, P2a)
     - How many bits of w_hi (and cubic term) are required in DIV1's self-shifted denominator (P3c)
  3. Integer non-restoring recurrence for P3c (DIV1 with shifted denominator 2d - 6w + cubic + plain DIV2).
"""
import os, sys, json, math, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
FUSION = ROOT.parent / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
from numeric import main as bm_main

N = 3133452
SPECIAL = (4194301, 1527887, 1600561)


def inputx(x):
    k = (21 - (np.frexp(x)[1].astype(np.int64) - 1)) >> 1
    n = x << (2 * k)
    for i, smalln in enumerate(SPECIAL):
        m = x == (i + 1)
        if m.any():
            k[m] = 8
            n[m] = smalln
    q = np.sqrt(n.astype(np.float64)).astype(np.int64) >> 3
    # exact integer sqrt check for edge cases
    while True:
        s8 = 8 * q
        hi = (s8 + 8) * (s8 + 8) <= n
        lo = s8 * s8 > n
        if not (hi.any() or lo.any()):
            break
        q = np.where(hi, q + 1, np.where(lo, q - 1, q))
    d = 2 * q + 1
    g = n - 16 * d * d
    return k, n, q, d, g


def screen_analytic():
    """Evaluate analytic rational/Pade coordinates and denominator quantization over all N inputs."""
    models = [
        "linear_only",
        "P1_pade11_exact",
        "P1_pade11_b7",
        "P1_pade11_b8",
        "P1_pade11_b9",
        "P2a_mobius_exact",
        "P2a_mobius_b6",
        "P2a_mobius_b7",
        "P2a_mobius_b8",
        "P2a_mobius_b9",
        "P2b_mobius_a1_b2",
        "P3_div1_quad_only",
        "P3c_div1_quad_cubic_exact",
        "P3c_div1_freezeL5_cub3",
        "P3c_div1_freezeL5_cub4",
        "P3c_div1_freezeL6_cub3",
        "P3c_div1_freezeL6_cub4",
        "P3c_div1_freezeL6_nocub",
        "P4_raw_delta_shift",
    ]
    st = {m: dict(max_abs_dU=0.0, max_ratio=0.0, bad=0, worst_x=0, u_min=10**9, u_max=-10**9) for m in models}
    w_range = [1e9, -1e9]
    w_lin_range = [1e9, -1e9]
    w_p3_range = [1e9, -1e9]

    for i in range(0, N, 65536):
        x = np.arange(i + 1, min(N, i + 65536) + 1, dtype=np.int64)
        k, n, q, d, g = inputx(x)
        df = d.astype(np.float64)
        gf = g.astype(np.float64)
        nf = n.astype(np.float64)
        eps = gf / (16.0 * df * df)
        u_exact = (2.0**27) * (4.0 * df / np.sqrt(nf) - 1.0)
        tol_y = (2.0**12) / np.sqrt(nf)
        y_exact = (2.0**36) / np.sqrt(nf)
        mask = x >= 4  # ordinary inputs (check x=1..3 separately too)

        # Coordinate quantities
        w_lin = -gf / (32.0 * df)  # alpha=0: -0.5 * d * eps
        s_root = 0.25 * (np.sqrt(nf) - 4.0 * df)  # alpha=-1: d*(sqrt(1+eps)-1)
        w_a1 = df * (np.sqrt(1.0 - eps) - 1.0)  # alpha=+1
        # P3: solve 2 d w - 3 w^2 = -g/16  => w = (d - sqrt(d^2 + 3g/16)) / 3
        w_p3 = (df - np.sqrt(df * df + (3.0 / 16.0) * gf)) / 3.0
        # P3c exact: solve 2 d w - 3 w^2 + 4 w^3 / d = -g/16 via 2 Newton steps from w_p3
        w_p3c = w_p3.copy()
        for _ in range(3):
            fval = 2.0 * df * w_p3c - 3.0 * w_p3c**2 + 4.0 * (w_p3c**3) / df + gf / 16.0
            fder = 2.0 * df - 6.0 * w_p3c + 12.0 * (w_p3c**2) / df
            w_p3c -= fval / fder

        w_range = [min(w_range[0], float(s_root.min())), max(w_range[1], float(s_root.max()))]
        w_lin_range = [min(w_lin_range[0], float(w_lin.min())), max(w_lin_range[1], float(w_lin.max()))]
        w_p3_range = [min(w_p3_range[0], float(w_p3c.min())), max(w_p3_range[1], float(w_p3c.max()))]

        vals = {}
        vals["linear_only"] = (2.0**27) * (w_lin / df)
        vals["P1_pade11_exact"] = (2.0**27) * (w_lin / (df - 1.5 * w_lin))
        for b in (7, 8, 9):
            wq = np.round((1.5 * w_lin) * (1 << b)) / (1 << b)
            vals[f"P1_pade11_b{b}"] = (2.0**27) * (w_lin / (df - wq))

        vals["P2a_mobius_exact"] = (2.0**27) * (-s_root / (df + s_root))
        for b in (6, 7, 8, 9):
            sq = np.round(s_root * (1 << b)) / (1 << b)
            vals[f"P2a_mobius_b{b}"] = (2.0**27) * (-s_root / (df + sq))

        vals["P2b_mobius_a1_b2"] = (2.0**27) * (w_a1 / (df - 2.0 * w_a1))
        vals["P3_div1_quad_only"] = (2.0**27) * (w_p3 / df)
        vals["P3c_div1_quad_cubic_exact"] = (2.0**27) * (w_p3c / df)

        # Frozen shifted denominator after L steps of DIV1 + tiny quantized cubic term
        # After L non-restoring steps on 2dw - 3w^2 = -g/16, w_hi is midpoint of cell width 2^(1-L):
        # i.e. odd multiple of 2^(-L), |w - w_hi| <= 2^(-L).
        for L in (5, 6):
            step = 2.0 ** (1 - L)
            w_hi = (np.floor(w_p3 / step) + 0.5) * step
            # Exact residual after L steps of 2dw - 3w^2 = -g/16:
            R_L = -gf / 16.0 - (2.0 * df * w_hi - 3.0 * w_hi * w_hi)
            # Constant-centered second-order remainder: E[3*w_lo^2] ~ 1.5 * 2^(-2L) (center = 1.5 * 2^(-2L))
            c_shift = 1.5 * (2.0 ** (-2 * L))
            # Frozen denominator 2d - 6 w_hi:
            denom = 2.0 * df - 6.0 * w_hi
            if L == 6:
                w_nocub = w_hi + (R_L + c_shift) / denom
                vals["P3c_div1_freezeL6_nocub"] = (2.0**27) * (w_nocub / df)
            for cb in (3, 4):
                # Quantize cubic term 4 * w_hi^3 / d using cb top bits of |w_hi| and 2 bits of d
                # d_hi: 2 bits of q -> 4 bins in [256, 512)
                d_hi = ((q >> 5) * 64 + 32 + 256).astype(np.float64)
                # w_cub: top cb bits of w_hi (signed: sign + (cb-1) mag bits)
                cstep = 2.0 ** (1 - cb)
                wc = (np.floor(w_hi / cstep) + 0.5) * cstep
                cub = 4.0 * (wc**3) / d_hi
                # Note: cub has magnitude <= 4/257 ~ 0.0156; in units of Delta/16, round to 2^-9 (step ~ 2 units of U)
                # Keep exact float of quantized cub first to measure lookup-resolution error
                w_est = w_hi + (R_L + c_shift - cub) / denom
                vals[f"P3c_div1_freezeL{L}_cub{cb}"] = (2.0**27) * (w_est / df)

        # P4: raw Delta shift in DIV1: g / (d + gamma * g), best gamma for mean d=384 is 3/(4*16*384)
        gamma = 3.0 / (64.0 * 384.0)
        vals["P4_raw_delta_shift"] = (2.0**27) * (-gf / (32.0 * df * (df + gamma * gf)))

        for m, uf in vals.items():
            ui = np.rint(uf).astype(np.int64)
            z = st[m]
            z["u_min"] = min(z["u_min"], int(ui.min()))
            z["u_max"] = max(z["u_max"], int(ui.max()))
            dU = np.abs(uf - u_exact)
            z["max_abs_dU"] = max(z["max_abs_dU"], float(dU[mask].max()))
            # Check MAIN error only for models within 19-bit range
            if ui.min() >= -(1 << 19) and ui.max() < (1 << 19):
                y, _ = bm_main(q, ui)
                err = np.abs(y - y_exact)
                ratio = np.where(mask, err / tol_y, -1.0)
                bidx = int(np.argmax(ratio))
                if ratio[bidx] > z["max_ratio"]:
                    z["max_ratio"] = float(ratio[bidx])
                    z["worst_x"] = int(x[bidx])
                z["bad"] += int(np.sum((err > tol_y) & mask))
            else:
                z["bad"] += int(np.sum(((ui < -(1 << 19)) | (ui >= (1 << 19))) & mask))

    return dict(
        w_root_range=w_range,
        w_lin_range=w_lin_range,
        w_p3c_range=w_p3_range,
        models=st,
    )


if __name__ == "__main__":
    t0 = time.time()
    res = screen_analytic()
    res["elapsed_s"] = round(time.time() - t0, 2)
    (ROOT / "screen_analytic.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"Done in {res['elapsed_s']}s")
    print("Ranges:", res["w_root_range"], res["w_lin_range"], res["w_p3c_range"])
    for m, v in res["models"].items():
        print(
            f"{m:28s} max|dU|={v['max_abs_dU']:7.3f}  max_ratio={v['max_ratio']:6.4f}  bad={v['bad']:7d}  u=[{v['u_min']},{v['u_max']}]"
        )
