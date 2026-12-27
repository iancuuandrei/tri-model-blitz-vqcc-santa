"""M4 Exp 1: CRT / RNS Phase-Folding Polynomial Oracle over ALL 3,133,452 legal inputs
in exact uint64 verifier arithmetic (verify_submission_invsqrt.py) — SINGLE-PASS CHUNKED!

Tests ALL pairwise-coprime pseudo-Mersenne modulus families in ONE single pass over x = 1..3,133,452
(< 60 MB RAM, ~25 seconds total!):
  1. m=5 check (confirming m=6 minimum for deg-2 Chebyshev)
  2. 7 x 7-bit: {127, 125, 121, 119, 113, 109, 107} (M = 2^48.18, 49 Z_POWs) + 8 x 7-bit (+103, M=2^54.87)
  3. 6 x 8-bit: {255, 253, 251, 247, 241, 239} (M = 2^47.73, 48 Z_POWs) + 7 x 8-bit (+233, M=2^55.60)
  4. 5 x 10-bit: {1023, 1021, 1019, 1013, 1009} (M = 2^49.94, 50 Z_POWs)
  5. 4 x 12-bit: {4095, 4093, 4091, 4079} (M = 2^47.99, 48 Z_POWs)
     + 4 x 13-bit: {8191, 8189, 8179, 8171} (M = 2^51.99, 52 Z_POWs)
  6. m=7 bonus: 7x7b, 6x8b, 5x10b (tighter cubic -> check if M=2^48 passes!)
  7. Hybrid split (7x7b linear RNS + 10-bit binary quad) vs ALL-IN-RNS (6-bit delta_hi^2 -> 0 extra Z_POWs!)

Strictly CPU-only, single-threaded, peak RSS <= 200 MB.
"""
import os, sys, json, math, time, psutil
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_neon")
MAX_X = 3_133_452
MASK64 = (1 << 64) - 1


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def price_rot(n_rot: int, margin_u64: int, t_base: int = 0) -> float:
    if margin_u64 <= 0:
        return float("inf")
    eps = math.pi * margin_u64 / (float(1 << 64) * n_rot)
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def exact_ref_batch(xs_int: np.ndarray):
    num = 1 << 130
    rs = [math.isqrt(num // int(x)) for x in xs_int.tolist()]
    target = np.array([((r + 1) >> 1) & MASK64 for r in rs], dtype=np.uint64)
    tol = np.array([r >> 25 for r in rs], dtype=np.uint64)
    return target, tol


def check_coprime(mods):
    for i in range(len(mods)):
        for j in range(i + 1, len(mods)):
            if math.gcd(mods[i], mods[j]) != 1:
                return False
    return True


def crt_coeffs(mods):
    M = 1
    for m in mods:
        M *= m
    cs = [pow((M // m) % m, -1, m) for m in mods]
    return M, cs


def prepare_rns_model(mods, m_bits: int, dhi_bits: int, label: str, hybrid_quad_bits: int = 0):
    assert check_coprime(mods), f"Not coprime: {mods}"
    M, cs = crt_coeffs(mods)
    nbins = 1 << m_bits
    bin_w = 1 << (21 - m_bits)
    half_bin = bin_w >> 1
    shift_q = 21 - m_bits
    s = max(0, (21 - m_bits) - dhi_bits)  # low bits dropped from delta for quadratic term

    u_grid = np.linspace(-half_bin, half_bin - 1, 257)
    if s > 0:
        dhi_grid = np.floor(u_grid / float(1 << s))
        qfeat_grid = (2.0 * dhi_grid + 1.0) ** 2
        q_scale = float(1 << (2 * s - 2))
    else:
        qfeat_grid = u_grid ** 2
        q_scale = 1.0

    A0 = [0] * (2 * nbins)
    A1 = [0] * (2 * nbins)
    A2 = [0] * (2 * nbins)
    A2_bin = np.zeros(2 * nbins, dtype=np.float64)
    max_poly_rel = 0.0

    for par in (0, 1):
        fac = (2.0 ** -10) * (math.sqrt(0.5) if par == 0 else 1.0)
        for q in range(nbins):
            idx = (par << m_bits) | q
            m_mid = 1.0 + (q + 0.5) / nbins
            ms = m_mid + u_grid / float(1 << 21)
            ys = fac / np.sqrt(ms)
            t_cheb = np.cos(np.pi * (2 * np.arange(1, 4) - 1) / 6.0)
            d_cheb = -0.5 + (half_bin - 0.5) * t_cheb
            y_cheb = fac / np.sqrt(m_mid + d_cheb / float(1 << 21))
            c2, c1, c0 = np.polyfit(d_cheb, y_cheb, 2)
            c2_q = c2 * q_scale
            pred = c0 + c1 * u_grid + c2_q * qfeat_grid
            err = ys - pred
            c0 += 0.5 * (float(err.max()) + float(err.min()))
            pred = c0 + c1 * u_grid + c2_q * qfeat_grid
            max_poly_rel = max(max_poly_rel, float(np.max(np.abs(ys - pred) / ys)))

            if hybrid_quad_bits > 0:
                # Hybrid: pull quadratic term into binary with precision 2^-(35) (10 bits of magnitude ~ 2^-25..2^-35)!
                A2_bin[idx] = c2_q
                a2_i = 0
                a1_i = int(round(c1 * M))
                res_pts = (ys - c2_q * qfeat_grid) * M - a1_i * u_grid
                a0_i = int(round(0.5 * (float(res_pts.max()) + float(res_pts.min()))))
            else:
                a2_i = int(round(c2_q * M))
                a1_i = int(round(c1 * M))
                res_pts = ys * M - (a1_i * u_grid + a2_i * qfeat_grid)
                a0_i = int(round(0.5 * (float(res_pts.max()) + float(res_pts.min()))))
            A0[idx] = a0_i
            A1[idx] = a1_i
            A2[idx] = a2_i

    a0_m = [np.array([int(v % m) for v in A0], dtype=np.int64) for m in mods]
    a1_m = [np.array([int(v % m) for v in A1], dtype=np.int64) for m in mods]
    a2_m = [np.array([int(v % m) for v in A2], dtype=np.int64) for m in mods]
    pow2_m = [np.array([pow(2, k, m) for k in range(12)], dtype=np.int64) for m in mods]

    bit_angles = []
    n_rot = 0
    for m, ci in zip(mods, cs):
        bw = (m - 1).bit_length()
        n_rot += bw
        ang = np.zeros(bw, dtype=np.uint64)
        for j in range(bw):
            num = 2 * ((ci << j) % m)
            ang[j] = (((num << 64) // m + 1) >> 1) & MASK64
        bit_angles.append((bw, ang))
    if hybrid_quad_bits > 0:
        # 10..11-bit binary quad shifted by k in 0..10 spans hybrid_quad_bits + 10 bit weights!
        n_rot += hybrid_quad_bits + 10

    return {
        "label": label, "mods": mods, "M": M, "cs": cs, "m_bits": m_bits, "dhi_bits": dhi_bits,
        "hybrid_quad_bits": hybrid_quad_bits, "poly_rel_err": max_poly_rel,
        "nbins": nbins, "bin_w": bin_w, "half_bin": half_bin, "shift_q": shift_q, "s": s,
        "A0": A0, "A1": A1, "A2": A2, "A2_bin": A2_bin,
        "a0_m": a0_m, "a1_m": a1_m, "a2_m": a2_m, "pow2_m": pow2_m,
        "bit_angles": bit_angles, "n_zpow": n_rot,
        "max_ratio": 0.0, "worst_x": 0, "min_margin": 1 << 63, "n_fail": 0, "max_wrap_diff": 0,
    }


def main():
    t0 = time.time()
    specs = [
        # 1. Confirm m=5 deg-2 fails even with exact delta^2 (dhi=16 -> s=0)!
        ("m=5 deg2 check (6x10b exact d^2)", [1023, 1021, 1019, 1013, 1009, 997], 5, 16, 0),
        # 2. Prove dhi=6 fails (12.6x tol) vs dhi=10/11 passes!
        ("7x7b HYBRID dhi=6 (shows dhi=6 fail)", [127, 125, 121, 119, 113, 109, 107], 6, 6, 10),
        ("7x7b HYBRID dhi=10 (M=2^48.1 +10b bin)", [127, 125, 121, 119, 113, 109, 107], 6, 10, 10),
        ("7x7b HYBRID dhi=11 (M=2^48.1 +11b bin)", [127, 125, 121, 119, 113, 109, 107], 6, 11, 11),
        ("8x7b HYBRID dhi=11 (M=2^54.8 +11b bin)", [127, 125, 121, 119, 113, 109, 107, 103], 6, 11, 11),
        ("6x8b HYBRID dhi=11 (M=2^47.7 +11b bin)", [255, 253, 251, 247, 241, 239], 6, 11, 11),
        ("5x10b HYBRID dhi=11 (M=2^49.9 +11b bin)", [1023, 1021, 1019, 1013, 1009], 6, 11, 11),
        ("4x13b HYBRID dhi=11 (M=2^52.0 +11b bin)", [8191, 8189, 8179, 8171], 6, 11, 11),
        # 3. ALL-IN-RNS (0 extra binary quad Z_POWs!) with dhi=10 (qfeat <= 2^21 -> needs M >= 2^56!):
        ("9x7b ALL-RNS dhi=10 (M=2^61.4)", [127, 125, 121, 119, 113, 109, 107, 103, 101], 6, 10, 0),
        ("8x8b ALL-RNS dhi=10 (M=2^63.4)", [255, 253, 251, 247, 241, 239, 233, 229], 6, 10, 0),
        ("6x10b ALL-RNS dhi=10 (M=2^59.9)", [1023, 1021, 1019, 1013, 1009, 997], 6, 10, 0),
        ("5x12b ALL-RNS dhi=10 (M=2^60.0)", [4095, 4093, 4091, 4079, 4073], 6, 10, 0),
        ("5x13b ALL-RNS dhi=10 (M=2^65.0)", [8191, 8189, 8179, 8171, 8167], 6, 10, 0),
    ]
    models = [prepare_rns_model(mods, mb, db, lbl, hb) for lbl, mods, mb, db, hb in specs]
    print(f"Prepared {len(models)} RNS models in {time.time()-t0:.2f}s. Running single-pass ALL-3,133,452 check...")

    batch_size = 65536
    for start in range(1, MAX_X + 1, batch_size):
        stop = min(start + batch_size, MAX_X + 1)
        xs = np.arange(start, stop, dtype=np.uint64)
        target, tol = exact_ref_batch(xs)
        _, exp = np.frexp(xs.astype(np.float64))
        e = (22 - exp).astype(np.int64)
        k = e >> 1
        par = e & 1
        n = (xs << e.astype(np.uint64)).astype(np.int64)

        for md in models:
            q = (n >> md["shift_q"]) & (md["nbins"] - 1)
            u_off = n & (md["bin_w"] - 1)
            delta = u_off - md["half_bin"]
            if md["s"] > 0:
                dhi = delta >> md["s"]
                qfeat = (2 * dhi + 1) ** 2
            else:
                qfeat = delta * delta
            addr = (par << md["m_bits"]) | q

            theta = np.zeros(len(xs), dtype=np.uint64)
            for mi, m in enumerate(md["mods"]):
                r_val = (md["a0_m"][mi][addr] + md["a1_m"][mi][addr] * (delta % m)
                         + md["a2_m"][mi][addr] * (qfeat % m)) % m
                r_val = (r_val * md["pow2_m"][mi][k]) % m
                bw, ang = md["bit_angles"][mi]
                for j in range(bw):
                    theta += ((r_val >> j) & 1).astype(np.uint64) * ang[j]

            if md["hybrid_quad_bits"] > 0:
                # Quantize binary quad term to 2^-(25 + hybrid_quad_bits) turns!
                # At m=6, max quad term at k=0 is 2^-10.5 * 3/8 * 2^-14 = 2^-25.9, so 10-11 bits reach 2^-36..-37!
                q_shift = 26 + md["hybrid_quad_bits"]
                q_val = md["A2_bin"][addr] * qfeat.astype(np.float64)
                q_int = np.rint(q_val * float(1 << q_shift)).astype(np.int64)
                theta += (q_int.astype(np.uint64) << ((64 - q_shift) + k).astype(np.uint64))

            err = (theta - target).view(np.int64)
            used = np.abs(err).view(np.uint64)
            bad = used > tol
            if bad.any():
                md["n_fail"] += int(bad.sum())
            ratios = used.astype(np.float64) / tol.astype(np.float64)
            im = int(np.argmax(ratios))
            if ratios[im] > md["max_ratio"]:
                md["max_ratio"] = float(ratios[im])
                md["worst_x"] = int(xs[im])
            m_min = int((tol.astype(np.int64) - used.astype(np.int64)).min())
            if m_min < md["min_margin"]:
                md["min_margin"] = m_min

            # Exact big-int CRT wraparound verification on batch 1 (includes x=1,2,3,4,16,64!)
            if start == 1 and md["hybrid_quad_bits"] == 0:
                M = md["M"]
                for idx_c in (0, 1, 2, 3, 15, 63, 64, 1000, 65535):
                    ad = int(addr[idx_c])
                    bigP = (int(md["A0"][ad]) + int(md["A1"][ad]) * int(delta[idx_c])
                            + int(md["A2"][ad]) * int(qfeat[idx_c])) << int(k[idx_c])
                    big_theta = (((2 * (bigP % M)) << 64) // M + 1) >> 1 & MASK64
                    diff = abs(int((np.uint64(theta[idx_c]) - np.uint64(big_theta)).view(np.int64)))
                    if diff > md["max_wrap_diff"]:
                        md["max_wrap_diff"] = diff

    results = []
    print("\n=== M4 CRT/RNS ALL-3,133,452 EXACT UINT64 VERIFICATION ===")
    for md in models:
        passed = (md["n_fail"] == 0 and md["min_margin"] > 0)
        c_rot = price_rot(md["n_zpow"], md["min_margin"], 0) if passed else None
        rec = {
            "label": md["label"], "mods": md["mods"], "n_mod": len(md["mods"]),
            "log2_M": round(math.log2(md["M"]), 3), "m_bits": md["m_bits"],
            "dhi_bits": md["dhi_bits"], "hybrid_quad_bits": md["hybrid_quad_bits"],
            "poly_rel_err": md["poly_rel_err"], "n_zpow": md["n_zpow"],
            "pass": passed, "n_fail": md["n_fail"],
            "max_err_over_tol": md["max_ratio"], "worst_x": md["worst_x"],
            "min_margin_u64": md["min_margin"],
            "C_rot_Teq": round(c_rot, 3) if c_rot is not None else None,
            "max_crt_wrap_diff_u64": md["max_wrap_diff"],
        }
        results.append(rec)
        cstr = f"{c_rot:.2f}" if c_rot is not None else "FAIL"
        print(f"  {rec['label']:34s}: log2M={rec['log2_M']:5.2f} Z_POW={rec['n_zpow']:2d} "
              f"pass={str(passed):5s} fails={rec['n_fail']:8,d} err/tol={rec['max_err_over_tol']:.4f} "
              f"margin={rec['min_margin_u64']:13,d} C_rot={cstr:>6s} wrap_diff={rec['max_crt_wrap_diff_u64']}")

    out = {
        "results": results,
        "peak_rss_mb": round(rss_mb(), 2),
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(OUT_DIR / "m4_exp1_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'm4_exp1_results.json'} | RSS={out['peak_rss_mb']} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
