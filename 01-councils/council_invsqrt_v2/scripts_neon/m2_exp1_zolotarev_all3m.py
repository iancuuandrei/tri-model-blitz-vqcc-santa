"""M2 Exp 1: Exact Zolotarev / Cayley-Mobius Elliptic Partial Fractions
+ Denominator Truncation (k=7..14) + Linear Correction over ALL 3,133,452 legal inputs
in exact uint64 verifier arithmetic (verify_submission_invsqrt.py).

Strictly CPU-only, single-threaded, peak RSS <= 200 MB.
"""
import os, sys, json, math, time, psutil
from pathlib import Path
import numpy as np
from scipy.special import ellipk, ellipj

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_neon")
MAX_X = 3_133_452
MASK64 = (1 << 64) - 1
TWO64 = float(1 << 64)


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def zolotarev_invsqrt(a: float, b: float, p: int):
    """Exact Zolotarev minimax relative rational approximation to x^(-1/2) on [a, b].
    Degree convention (Gawlik 2019 / Chiu et al. 2002):
      - p = 2r     (even): r poles, c0 = 0,  R_p(x) = sum_{j=1}^r w_j / (x + alpha_j)
      - p = 2r + 1 (odd):  r poles + c0,     R_p(x) = c0 + sum_{j=1}^r w_j / (x + alpha_j)
    Minimizes max_{x in [a, b]} |1 - sqrt(x) * R_p(x)|.
    Verified by equioscillation at p+1 Chebyshev-elliptic extrema.
    """
    kp = math.sqrt(a / b)
    m_e = 1.0 - a / b  # k^2
    K = float(ellipk(m_e))

    # Parameters c_j = kp^2 * sn^2(j*K/p, m_e) / cn^2(j*K/p, m_e) * b = a * sc^2(j*K/p, m_e)
    # Wait: check standard Zolotarev zeros/poles on [a, b]:
    # On [kp, 1] with y = x / b in [kp^2, 1]:
    #   R_tilde(y) = sum or prod with gamma_j = kp^2 * sn^2(j*K/p) / cn^2(j*K/p) ?
    # Let's use exact formula: c_j = a * (sn(j*K/p, m_e) / cn(j*K/p, m_e))^2  for j=1..p-1
    # Check: odd j -> poles alpha_j = c_{2j-1}, even j -> zeros beta_j = c_{2j}.
    c = {}
    for j in range(1, p):
        sn, cn, dn, _ = ellipj(j * K / p, m_e)
        c[j] = a * (sn / cn) ** 2

    if p % 2 == 1:
        # p = 2r + 1: r poles (c_1, c_3, ..., c_{2r-1}), r zeros (c_2, c_4, ..., c_{2r})
        # Wait: let's check both pole/zero assignments and pick the equioscillating one!
        # For type (r, r) in x -> t * prod_{j=1}^r (t^2 + beta_j) / prod_{j=1}^r (t^2 + alpha_j)
        # Poles are c_{2j-1} (j=1..r), zeros are c_{2j} (j=1..r):
        # At x = a, R(a) ~ 1/sqrt(a). Let's compute unnormalized f(x) = prod(x + z) / prod(x + p).
        r = p // 2
        poles = [c[2 * j - 1] for j in range(1, r + 1)]
        zeros = [c[2 * j] for j in range(1, r + 1)]
        # Wait: verify whether poles=odd, zeros=even OR poles=even, zeros=odd gives smaller error!
        best = None
        for swap in (False, True):
            ps = zeros if swap else poles
            zs = poles if swap else zeros
            # Evaluate sqrt(x) * prod(x + z) / prod(x + p) on dense log grid in [a, b]
            xs = np.geomspace(a, b, 4001)
            val = np.sqrt(xs)
            for z in zs:
                val = val * (xs + z)
            for pl in ps:
                val = val / (xs + pl)
            vmin, vmax = float(val.min()), float(val.max())
            rel_err = (vmax - vmin) / (vmax + vmin)
            scale = 2.0 / (vmax + vmin)
            if best is None or rel_err < best[0]:
                best = (rel_err, scale, ps, zs)
        rel_err, scale, ps, zs = best
        # Partial fractions: scale * prod(x + z_i) / prod(x + p_j) = c0 + sum w_j / (x + p_j)
        c0 = scale
        ws = []
        for j, pj in enumerate(ps):
            num = scale
            for z in zs:
                num *= (z - pj)
            den = 1.0
            for i, pi in enumerate(ps):
                if i != j:
                    den *= (pi - pj)
            ws.append(num / den)
        return {
            "p": p, "r": r, "a": a, "b": b, "c0": c0,
            "alphas": ps, "weights": ws, "rel_err": rel_err,
        }
    else:
        # p = 2r: r poles, r-1 zeros, c0 = 0
        r = p // 2
        # Odd indices: 1, 3, ..., 2r-1 (count = r) -> poles!
        # Even indices: 2, 4, ..., 2r-2 (count = r-1) -> zeros!
        ps = [c[2 * j - 1] for j in range(1, r + 1)]
        zs = [c[2 * j] for j in range(1, r)]
        xs = np.geomspace(a, b, 4001)
        val = np.sqrt(xs)
        for z in zs:
            val = val * (xs + z)
        for pl in ps:
            val = val / (xs + pl)
        vmin, vmax = float(val.min()), float(val.max())
        rel_err = (vmax - vmin) / (vmax + vmin)
        scale = 2.0 / (vmax + vmin)
        c0 = 0.0
        ws = []
        for j, pj in enumerate(ps):
            num = scale
            for z in zs:
                num *= (z - pj)
            den = 1.0
            for i, pi in enumerate(ps):
                if i != j:
                    den *= (pi - pj)
            ws.append(num / den)
        return {
            "p": p, "r": r, "a": a, "b": b, "c0": c0,
            "alphas": ps, "weights": ws, "rel_err": rel_err,
        }


def eval_pf(x, c0, alphas, weights):
    out = np.full_like(x, c0, dtype=np.float64)
    for a, w in zip(alphas, weights):
        out += w / (x + a)
    return out


def zolotarev_p5_dyadic_weights(a: float, b: float):
    """For m=3 ([a, b]), optimize p=5 (2 poles + c0) with dyadic weight ratio w2/w1 = num / 2^s
    so both poles can share ONE Z_POW rail (or simple integer ratio)!
    Tests exact Zolotarev p=5 first, then snaps w2/w1 to nearest small dyadic a/2^r and re-optimizes (c0, w1, alpha1, alpha2).
    """
    z5 = zolotarev_invsqrt(a, b, 5)
    w1, w2 = z5["weights"]
    ratio = w2 / w1
    # Check candidate dyadic ratios a/2^r with a in {1, 3, 5, 7} and r in {-4..8}
    from scipy.optimize import minimize
    xs = np.geomspace(a, b, 257)
    sxs = np.sqrt(xs)

    best_single_pow2 = None
    for s in range(-6, 7):
        rat = 2.0 ** s  # pure power of 2 -> literally ZERO extra logic, shifted by s bits on SAME rail!
        def obj(params):
            c0, w1p, la1, la2 = params
            a1, a2 = math.exp(la1), math.exp(la2)
            r = c0 + w1p / (xs + a1) + (w1p * rat) / (xs + a2)
            return float(np.max(np.abs(1.0 - sxs * r)))
        p0 = [z5["c0"], w1, math.log(z5["alphas"][0]), math.log(z5["alphas"][1])]
        res = minimize(obj, p0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-12, "fatol": 1e-13})
        if best_single_pow2 is None or res.fun < best_single_pow2["rel_err"]:
            c0, w1p, la1, la2 = res.x
            best_single_pow2 = {
                "ratio_pow2_shift": s, "ratio": rat,
                "c0": float(c0), "w1": float(w1p), "w2": float(w1p * rat),
                "alphas": [math.exp(la1), math.exp(la2)],
                "rel_err": float(res.fun),
            }
    return z5, best_single_pow2


def exact_ref_batch(xs_int: np.ndarray):
    """Exact uint64 reference matching verify_submission_invsqrt.py."""
    num = 1 << 130
    rs = [math.isqrt(num // int(x)) for x in xs_int.tolist()]
    target = np.array([((r + 1) >> 1) & MASK64 for r in rs], dtype=np.uint64)
    tol = np.array([r >> 25 for r in rs], dtype=np.uint64)
    return target, tol


def check_all_3m_invsqrt(approx_fn, label: str, batch_size: int = 65536):
    """Evaluate approx_fn(xs_u64) -> float64 approximation of 1/sqrt(x) on ALL 3,133,452 legal inputs
    using exact uint64 phase error comparison matching verify_submission_invsqrt.py!
    """
    max_ratio = 0.0
    worst_x = 0
    min_margin = 1 << 63
    n_fail = 0
    for start in range(1, MAX_X + 1, batch_size):
        stop = min(start + batch_size, MAX_X + 1)
        xs = np.arange(start, stop, dtype=np.uint64)
        target, tol = exact_ref_batch(xs)
        y = approx_fn(xs)
        # Convert float64 y (turns) to uint64 units of 2^-64 turns (mod 1)
        y_frac = np.mod(y, 1.0)
        # Split high/low 32 bits to avoid float64->uint64 precision loss near 1.0:
        # Actually float64 has 53 bits of significand; for y < 1/8, 53 bits reaches 2^-56 turns
        # which is 2^21 times finer than tol(x_max) = 2^-34.79! Still do exact integer-safe round:
        hi = np.floor(y_frac * (1 << 32)).astype(np.uint64)
        rem = y_frac * (1 << 32) - hi.astype(np.float64)
        lo = np.rint(rem * (1 << 32)).astype(np.uint64)
        theta = (hi << np.uint64(32)) + lo
        err = (theta - target).view(np.int64)
        used = np.abs(err).view(np.uint64)
        bad = used > tol
        if bad.any():
            n_fail += int(bad.sum())
        ratios = used.astype(np.float64) / tol.astype(np.float64)
        i_max = int(np.argmax(ratios))
        if ratios[i_max] > max_ratio:
            max_ratio = float(ratios[i_max])
            worst_x = int(xs[i_max])
        margins = tol.astype(np.int64) - used.astype(np.int64)
        m_min = int(margins.min())
        if m_min < min_margin:
            min_margin = m_min
    return {
        "label": label,
        "pass": (n_fail == 0 and min_margin > 0),
        "n_fail": n_fail,
        "max_err_over_tol": max_ratio,
        "worst_x": worst_x,
        "min_margin_u64": min_margin,
        "tol_xmax_u64": 621_138_291,
    }


def norm_1_4(xs_u64: np.ndarray):
    """Normalize x -> (k, n) with n = x * 4^k in [2^20, 2^22), m = n / 2^20 in [1, 4).
    1/sqrt(x) = 2^(k - 10) / sqrt(m).
    """
    # bit_length via float64 frexp (exact for 22-bit integers)
    _, exp = np.frexp(xs_u64.astype(np.float64))  # 2^(exp-1) <= x < 2^exp, bit_len = exp
    k = (22 - exp) // 2
    n = xs_u64 << (2 * k).astype(np.uint64)
    m = n.astype(np.float64) / float(1 << 20)
    return k, n, m


def norm_1_2(xs_u64: np.ndarray):
    """Normalize x -> (e, n) with n = x * 2^e in [2^21, 2^22), m = n / 2^21 in [1, 2).
    Let k = e // 2, odd = e & 1. Then 1/sqrt(x) = 2^(k - 10.5) * (sqrt(2) if odd else 1) / sqrt(m)
    = 2^((e - 21) / 2) / sqrt(m).
    """
    _, exp = np.frexp(xs_u64.astype(np.float64))
    e = 22 - exp  # e in 0..21; x * 2^e in [2^21, 2^22)
    n = xs_u64 << e.astype(np.uint64)
    m = n.astype(np.float64) / float(1 << 21)
    return e, n, m


def main():
    t0 = time.time()
    out = {"zolotarev_exact": {}, "all_3m_exact": [], "truncation_sweep": [], "numerator_quant_test": []}

    print("=== PART 1: Exact Zolotarev Minimax Relative Errors ===")
    # 1a. m = 0 on [1, 4) and [1, 2)
    for name, a, b, ps in [
        ("m0_[1,4)", 1.0, 4.0, [6, 7, 8, 9]),
        ("m0_[1,2)", 1.0, 2.0, [4, 5, 6, 7]),
    ]:
        out["zolotarev_exact"][name] = {}
        for p in ps:
            z = zolotarev_invsqrt(a, b, p)
            out["zolotarev_exact"][name][f"p={p}"] = z
            c0_str = "0" if z["c0"] == 0 else f"{z['c0']:.5f}"
            print(f"  {name} p={p} ({z['r']} poles, c0={c0_str}): "
                  f"rel_err = {z['rel_err']:.3e} (ratio to 2^-24 = {z['rel_err'] * 2**24:.4f})")

    # 1b. Gawlik composed p=9 = 3 o 3 on [1, 4)
    # Gawlik (2019): let f_1(x) = Z_3(x) on [1, 4). Then u = x * f_1(x)^2 in [1 - delta_3, 1 + delta_3]^2.
    # Apply Z_3 on [u_min, u_max] to get f_2(u), then R_{3o3}(x) = f_1(x) * f_2(x * f_1(x)^2)!
    z3_14 = zolotarev_invsqrt(1.0, 4.0, 3)
    d3 = z3_14["rel_err"]
    u_min, u_max = (1.0 - d3) ** 2, (1.0 + d3) ** 2
    z3_u = zolotarev_invsqrt(u_min, u_max, 3)
    # Check max relative error of composed 3 o 3 on [1, 4)
    xs_g = np.geomspace(1.0, 4.0, 8001)
    f1 = eval_pf(xs_g, z3_14["c0"], z3_14["alphas"], z3_14["weights"])
    u = xs_g * (f1 ** 2)
    f2 = eval_pf(u, z3_u["c0"], z3_u["alphas"], z3_u["weights"])
    gaw_err = float(np.max(np.abs(1.0 - np.sqrt(xs_g) * f1 * f2)))
    out["zolotarev_exact"]["gawlik_3o3_[1,4)"] = {
        "stage1": z3_14, "stage2": z3_u, "rel_err": gaw_err,
        "ratio_to_2m24": gaw_err * (2**24),
    }
    print(f"  Gawlik 3o3 [1,4): rel_err = {gaw_err:.3e} (ratio to 2^-24 = {gaw_err * 2**24:.4f})")

    # 1c. m = 3 (8 bins on [1, 4) and [1, 2)): p = 4, p = 5, and dyadic-weight-coupled p = 5!
    for dom_name, a0, b0 in [("m3_8bins_[1,4)", 1.0, 4.0), ("m3_8bins_[1,2)", 1.0, 2.0)]:
        step = (b0 - a0) / 8.0
        worst_p4 = 0.0
        worst_p5 = 0.0
        worst_p5_dyadic = 0.0
        bins_p4, bins_p5, bins_p5d = [], [], []
        for i in range(8):
            ai, bi = a0 + i * step, a0 + (i + 1) * step
            z4 = zolotarev_invsqrt(ai, bi, 4)
            z5, z5d = zolotarev_p5_dyadic_weights(ai, bi)
            worst_p4 = max(worst_p4, z4["rel_err"])
            worst_p5 = max(worst_p5, z5["rel_err"])
            worst_p5_dyadic = max(worst_p5_dyadic, z5d["rel_err"])
            bins_p4.append(z4); bins_p5.append(z5); bins_p5d.append(z5d)
        out["zolotarev_exact"][dom_name] = {
            "p4_worst_rel_err": worst_p4, "p4_ratio": worst_p4 * 2**24,
            "p5_worst_rel_err": worst_p5, "p5_ratio": worst_p5 * 2**24,
            "p5_pow2_coupled_worst_rel_err": worst_p5_dyadic,
            "p5_pow2_coupled_ratio": worst_p5_dyadic * 2**24,
            "p5_pow2_shifts": [b["ratio_pow2_shift"] for b in bins_p5d],
        }
        print(f"  {dom_name}: p=4 err={worst_p4:.3e} ({worst_p4*2**24:.3f}x), "
              f"p=5 err={worst_p5:.3e} ({worst_p5*2**24:.4f}x), "
              f"p=5(w2=2^s*w1) err={worst_p5_dyadic:.3e} ({worst_p5_dyadic*2**24:.4f}x) "
              f"shifts={[b['ratio_pow2_shift'] for b in bins_p5d]}")

    # 1d. m = 4, 5, 6 1-pole (p=3): Cayley-Pade 1/(3*sqrt(q)) + 8*sqrt(q)/(3*(3x+q)) vs Minimax p=3!
    for m_bits in (4, 5, 6):
        nbins = 1 << m_bits
        for dom_name, a0, b0 in [(f"m{m_bits}_[1,2)", 1.0, 2.0), (f"m{m_bits}_[1,4)", 1.0, 4.0)]:
            step = (b0 - a0) / nbins
            worst_cp = 0.0
            worst_z3 = 0.0
            for i in range(nbins):
                ai, bi = a0 + i * step, a0 + (i + 1) * step
                q_mid = 0.5 * (ai + bi)
                xs_b = np.linspace(ai, bi, 257)
                # Cayley-Pade around q_mid: 1/(3 sqrt(q)) + 8 sqrt(q) / (3 (3x + q))
                cp = 1.0 / (3.0 * math.sqrt(q_mid)) + 8.0 * math.sqrt(q_mid) / (3.0 * (3.0 * xs_b + q_mid))
                worst_cp = max(worst_cp, float(np.max(np.abs(1.0 - np.sqrt(xs_b) * cp))))
                z3 = zolotarev_invsqrt(ai, bi, 3)
                worst_z3 = max(worst_z3, z3["rel_err"])
            out["zolotarev_exact"][dom_name + "_p3"] = {
                "cayley_pade_rel_err": worst_cp, "cayley_pade_ratio": worst_cp * 2**24,
                "minimax_p3_rel_err": worst_z3, "minimax_p3_ratio": worst_z3 * 2**24,
            }
            print(f"  {dom_name} p=3 (1 pole): Cayley-Pade={worst_cp:.3e} ({worst_cp*2**24:.4f}x), "
                  f"Minimax={worst_z3:.3e} ({worst_z3*2**24:.4f}x)")

    print("\n=== PART 2: Exact ALL-3,133,452 uint64 Verification of Full-Precision Models ===")
    # 2a. m=0 [1,4) p=8 (4 poles, ZERO LUT!)
    z8 = out["zolotarev_exact"]["m0_[1,4)"]["p=8"]
    def fn_m0_p8(xs):
        k, n, m = norm_1_4(xs)
        return np.ldexp(eval_pf(m, z8["c0"], z8["alphas"], z8["weights"]), k - 10)
    r = check_all_3m_invsqrt(fn_m0_p8, "m=0 [1,4) p=8 (4 poles, 0 LUT)")
    out["all_3m_exact"].append(r)
    print(f"  {r['label']}: pass={r['pass']} err/tol={r['max_err_over_tol']:.4f} margin={r['min_margin_u64']:,}")

    # 2b. m=3 [1,4) p=4 (2 poles) and p=5 pow2-coupled
    step14 = 3.0 / 8.0
    z4_14 = [zolotarev_invsqrt(1.0 + i * step14, 1.0 + (i + 1) * step14, 4) for i in range(8)]
    z5d_14 = [zolotarev_p5_dyadic_weights(1.0 + i * step14, 1.0 + (i + 1) * step14)[1] for i in range(8)]
    def fn_m3_p4_14(xs):
        k, n, m = norm_1_4(xs)
        # Note: uniform 8 bins on [1, 4): bin = min(7, floor((m-1)/(3/8)))
        # Wait: binary top bits of n in [2^20, 2^22): 12 non-uniform bins or 8 bins on [1, 2) + e[0]!
        # Let's test exact binary-indexed bins on [1, 2) with m=3 (8 bins = top 3 var bits of n)!
        b = np.minimum(7, np.floor((m - 1.0) / step14).astype(np.int64))
        a1 = np.array([z["alphas"][0] for z in z4_14])[b]
        a2 = np.array([z["alphas"][1] for z in z4_14])[b]
        w1 = np.array([z["weights"][0] for z in z4_14])[b]
        w2 = np.array([z["weights"][1] for z in z4_14])[b]
        return np.ldexp(w1 / (m + a1) + w2 / (m + a2), k - 10)
    r = check_all_3m_invsqrt(fn_m3_p4_14, "m=3 [1,4) p=4 (2 poles, exact)")
    out["all_3m_exact"].append(r)
    print(f"  {r['label']}: pass={r['pass']} err/tol={r['max_err_over_tol']:.4f} margin={r['min_margin_u64']:,}")

    # Binary-indexed m=3 [1, 2) (8 bins = top 3 var bits of n!) with p=4 and p=5 pow2-coupled
    step12_3 = 1.0 / 8.0
    z4_12 = [zolotarev_invsqrt(1.0 + i * step12_3, 1.0 + (i + 1) * step12_3, 4) for i in range(8)]
    z5d_12 = [zolotarev_p5_dyadic_weights(1.0 + i * step12_3, 1.0 + (i + 1) * step12_3)[1] for i in range(8)]
    def fn_m3_p4_12(xs):
        e, n, m = norm_1_2(xs)
        b = ((n >> np.uint64(18)) & np.uint64(7)).astype(np.int64)
        a1 = np.array([z["alphas"][0] for z in z4_12])[b]
        a2 = np.array([z["alphas"][1] for z in z4_12])[b]
        w1 = np.array([z["weights"][0] for z in z4_12])[b]
        w2 = np.array([z["weights"][1] for z in z4_12])[b]
        val = w1 / (m + a1) + w2 / (m + a2)
        scale = np.where((e & 1) == 1, math.sqrt(0.5), 1.0)
        return np.ldexp(val * scale, (e - 20) // 2)  # Check: 2^((e-21)/2) = 2^((e-20)//2) * (1/sqrt(2) if odd else 1)?
    # Check exponent carefully:
    # x = n * 2^-e = m * 2^(21 - e) => 1/sqrt(x) = 2^((e - 21)/2) / sqrt(m)
    # If e is even (e = 2j): (e-21)/2 = j - 10 - 1/2 -> ldexp(1/sqrt(2), j - 10)
    # If e is odd  (e = 2j+1): (e-21)/2 = j - 10 -> ldexp(1.0, j - 10)
    def apply_e_scale(val, e):
        k_half = (e - 20) // 2  # if e=0 -> -10 (need 2^-10.5 -> *sqrt(0.5)); if e=1 -> -10 (need 2^-10 -> *1.0)
        # Wait: e=0: (0-20)//2 = -10, want -10.5 -> * sqrt(0.5)!
        # e=1: (1-20)//2 = -10, want -10.0 -> * 1.0!
        # e=2: (2-20)//2 = -9, want -9.5 -> * sqrt(0.5)!
        # e=21 (x=1): (21-20)//2 = 0, want 0.0 -> * 1.0!
        return np.ldexp(val * np.where((e & 1) == 0, math.sqrt(0.5), 1.0), k_half)

    def fn_m3_p4_12_ok(xs):
        e, n, m = norm_1_2(xs)
        b = ((n >> np.uint64(18)) & np.uint64(7)).astype(np.int64)
        a1 = np.array([z["alphas"][0] for z in z4_12])[b]
        a2 = np.array([z["alphas"][1] for z in z4_12])[b]
        w1 = np.array([z["weights"][0] for z in z4_12])[b]
        w2 = np.array([z["weights"][1] for z in z4_12])[b]
        return apply_e_scale(w1 / (m + a1) + w2 / (m + a2), e)
    r = check_all_3m_invsqrt(fn_m3_p4_12_ok, "m=3 [1,2) binary-bins p=4 (2 poles, exact)")
    out["all_3m_exact"].append(r)
    print(f"  {r['label']}: pass={r['pass']} err/tol={r['max_err_over_tol']:.4f} margin={r['min_margin_u64']:,}")

    def fn_m3_p5d_12(xs):
        e, n, m = norm_1_2(xs)
        b = ((n >> np.uint64(18)) & np.uint64(7)).astype(np.int64)
        c0 = np.array([z["c0"] for z in z5d_12])[b]
        a1 = np.array([z["alphas"][0] for z in z5d_12])[b]
        a2 = np.array([z["alphas"][1] for z in z5d_12])[b]
        w1 = np.array([z["weights"][0] for z in z5d_12])[b] if "weights" in z5d_12[0] else np.array([z["w1"] for z in z5d_12])[b]
        w2 = np.array([z["w2"] for z in z5d_12])[b]
        return apply_e_scale(c0 + w1 / (m + a1) + w2 / (m + a2), e)
    r = check_all_3m_invsqrt(fn_m3_p5d_12, "m=3 [1,2) p=5 dyadic-weight w2=2^s*w1 (2 poles, 1 rail)")
    out["all_3m_exact"].append(r)
    print(f"  {r['label']}: pass={r['pass']} err/tol={r['max_err_over_tol']:.4f} margin={r['min_margin_u64']:,}")

    # 2c. m=5 [1, 2) Cayley-Pade p=3 (1 pole, ZERO HO, ZERO pole LUT!)
    def fn_m5_cp(xs):
        e, n, m = norm_1_2(xs)
        b = ((n >> np.uint64(16)) & np.uint64(31)).astype(np.int64)
        q_mid = 1.0 + (b + 0.5) / 32.0
        sq = np.sqrt(q_mid)
        val = 1.0 / (3.0 * sq) + (8.0 * sq) / (3.0 * (3.0 * m + q_mid))
        return apply_e_scale(val, e)
    r = check_all_3m_invsqrt(fn_m5_cp, "m=5 [1,2) Cayley-Pade p=3 (1 pole, ZERO HO, exact)")
    out["all_3m_exact"].append(r)
    print(f"  {r['label']}: pass={r['pass']} err/tol={r['max_err_over_tol']:.4f} margin={r['min_margin_u64']:,}")

    # 2d. m=4 [1, 2) Minimax p=3 (1 pole, 16 bins!)
    z3_m4 = [zolotarev_invsqrt(1.0 + i / 16.0, 1.0 + (i + 1) / 16.0, 3) for i in range(16)]
    def fn_m4_z3(xs):
        e, n, m = norm_1_2(xs)
        b = ((n >> np.uint64(17)) & np.uint64(15)).astype(np.int64)
        c0 = np.array([z["c0"] for z in z3_m4])[b]
        a1 = np.array([z["alphas"][0] for z in z3_m4])[b]
        w1 = np.array([z["weights"][0] for z in z3_m4])[b]
        return apply_e_scale(c0 + w1 / (m + a1), e)
    r = check_all_3m_invsqrt(fn_m4_z3, "m=4 [1,2) Minimax p=3 (1 pole, 16 bins, exact)")
    out["all_3m_exact"].append(r)
    print(f"  {r['label']}: pass={r['pass']} err/tol={r['max_err_over_tol']:.4f} margin={r['min_margin_u64']:,}")

    print("\n=== PART 3: Denominator Truncation M_hi + alpha_j (k=7..14 bits) + Linear Correction (ALL 3.13M) ===")
    # Test on BOTH m=5 [1,2) Cayley-Pade (1 pole: D = 3m + q = 4q + 3*delta, truncated to k-bit odd D_hi!)
    # AND m=0 [1,4) p=8 (4 poles: D_j = m + alpha_j, truncated to k-bit odd D_hi + linear corr!)
    for kbits in range(7, 15):
        # Model A: m=5 [1,2) Cayley-Pade, D = 3m + q in [4, 8).
        # Quantize D to kbits odd integer: D_scale = 2^(kbits - 3) so D_int in [2^(kbits-1), 2^kbits) -> odd D_hi!
        # Specifically: D_q = (2 * round((D * 2^(kbits-3) - 1)/2) + 1) / 2^(kbits-3)
        # Wait: even cleaner, split m = m_hi + m_lo where m_hi uses top kbits bits of m (rounding to nearest midpoint)!
        # Let's test DIRECT k-bit odd denominator D_hi = 2*floor(D * 2^(kbits-3) / 2) + 1:
        # |D - D_hi_real| <= 2^-(kbits - 3) (step = 2/2^(kbits-3), half-step = 2^-(kbits-3)).
        # Better: D in [4, 8), so D/4 in [1, 2). Odd k-bit integer D_int in [2^(kbits-1)+1, 2^kbits-1]
        # represents D_hi = D_int / 2^(kbits-3), max |D - D_hi| = 1 / 2^(kbits-3) = 2^(3-kbits).
        # Since D >= 4, |dD / D| <= 2^(1-kbits) => (dD/D)^2 <= 2^(2 - 2*kbits)!
        # Wait: for (dD/D)^2 < 2^-25, we need 2*kbits - 2 >= 25 => kbits >= 14 (or 13 with 8*sqrt(q)/3 factor ~ 0.67)!
        def make_cp_trunc(kb, with_lin):
            scale_d = float(1 << (kb - 3))
            def fn(xs):
                e, n, m = norm_1_2(xs)
                b = ((n >> np.uint64(16)) & np.uint64(31)).astype(np.int64)
                q_mid = 1.0 + (b + 0.5) / 32.0
                sq = np.sqrt(q_mid)
                D = 3.0 * m + q_mid  # in [4, 8)
                # Nearest odd integer in [2^(kb-1)+1, 2^kb - 1]
                D_odd = 2.0 * np.rint((D * scale_d - 1.0) * 0.5) + 1.0
                D_hi = D_odd / scale_d
                dD = D - D_hi
                inv_D = 1.0 / D_hi
                if with_lin:
                    inv_D = inv_D - dD / (D_hi * D_hi)
                val = 1.0 / (3.0 * sq) + (8.0 * sq / 3.0) * inv_D
                return apply_e_scale(val, e)
            return fn

        r_lin = check_all_3m_invsqrt(make_cp_trunc(kbits, True), f"m=5 CP odd-D k={kbits}b + 1 lin corr")
        out["truncation_sweep"].append(r_lin)
        print(f"  {r_lin['label']}: pass={r_lin['pass']} fails={r_lin['n_fail']:,} "
              f"err/tol={r_lin['max_err_over_tol']:.4f} margin={r_lin['min_margin_u64']:,}")

    # Also test m=0 [1,4) p=8 with odd k-bit D_j = round_odd(m + alpha_j) + 1 linear correction!
    for kbits in (10, 11, 12, 13, 14):
        def make_m0_trunc(kb):
            # Each pole j has D_j = m + alpha_j in [1 + alpha_j, 4 + alpha_j].
            # Scale each D_j individually into [2^(kb-1), 2^kb) so it uses all k bits!
            scales = [float(1 << (kb - 1)) / (1.0 + a) for a in z8["alphas"]]
            # Make scales exact powers of 2 so D_odd uses top k bits of (m + alpha_j)
            p2_scales = [2.0 ** math.floor(math.log2(float(1 << kb) / (4.0 + a))) for a in z8["alphas"]]
            def fn(xs):
                k, n, m = norm_1_4(xs)
                acc = np.zeros_like(m)
                for a, w, sc in zip(z8["alphas"], z8["weights"], p2_scales):
                    D = m + a
                    D_odd = 2.0 * np.rint((D * sc - 1.0) * 0.5) + 1.0
                    D_hi = D_odd / sc
                    dD = D - D_hi
                    acc += w * (1.0 / D_hi - dD / (D_hi * D_hi))
                return np.ldexp(acc, k - 10)
            return fn
        r_m0 = check_all_3m_invsqrt(make_m0_trunc(kbits), f"m=0 p=8 odd-D k={kbits}b + 1 lin corr")
        out["truncation_sweep"].append(r_m0)
        print(f"  {r_m0['label']}: pass={r_m0['pass']} fails={r_m0['n_fail']:,} "
              f"err/tol={r_m0['max_err_over_tol']:.4f} margin={r_m0['min_margin_u64']:,}")

    print("\n=== PART 4: CRITICAL M2 CATCH — Numerator a < D Resolution Check (m=5 CP vs m=0) ===")
    # If numerator a is injected into a k-bit register R < D_odd, then a/D_odd only has resolution 1/D_odd ~ 2^(-k)!
    # Check error when w_1(q) is quantized to integer a < D_odd (for k=13, 14, 24, 25):
    for kb in (13, 14, 24, 25):
        def make_num_quant(k_num):
            # Exact D = 3m + q, only quantize numerator w_1(q) = 8*sqrt(q)/3 to k_num bits!
            # (Testing the irreducible numerator quantization floor!)
            sc = float(1 << k_num)
            def fn(xs):
                e, n, m = norm_1_2(xs)
                b = ((n >> np.uint64(16)) & np.uint64(31)).astype(np.int64)
                q_mid = 1.0 + (b + 0.5) / 32.0
                sq = np.sqrt(q_mid)
                w1 = 8.0 * sq / 3.0
                w1_q = np.rint(w1 * sc) / sc
                val = 1.0 / (3.0 * sq) + w1_q / (3.0 * m + q_mid)
                return apply_e_scale(val, e)
            return fn
        rq = check_all_3m_invsqrt(make_num_quant(kb), f"m=5 CP numerator w1 quantized to {kb} bits")
        out["numerator_quant_test"].append(rq)
        print(f"  {rq['label']}: pass={rq['pass']} err/tol={rq['max_err_over_tol']:.4f}")

    out["peak_rss_mb"] = round(rss_mb(), 2)
    out["elapsed_s"] = round(time.time() - t0, 2)
    with open(OUT_DIR / "m2_exp1_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'm2_exp1_results.json'} | RSS={out['peak_rss_mb']} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
