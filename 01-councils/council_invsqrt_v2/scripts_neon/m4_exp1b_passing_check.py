"""M4 Exp 1b: Exact Passing Threshold Confirmation for CRT/RNS (exact delta^2 vs dhi=12,13 & m=6 vs m=7)
Single-pass chunked over ALL 3,133,452 legal inputs (< 25s, < 50 MB RAM).
"""
import os, sys, json, math, time, psutil
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_neon")
sys.path.insert(0, str(OUT_DIR))
import m4_exp1_crt_rns_all3m as m4

MAX_X = 3_133_452


def main():
    t0 = time.time()
    specs = [
        # Test m=6 with EXACT delta^2 (dhi=15 -> s=0!) and dhi=12, 13!
        ("m=6 7x7b HYBRID exact d^2 (+13b bin)", [127, 125, 121, 119, 113, 109, 107], 6, 15, 13),
        ("m=6 8x7b HYBRID exact d^2 (+13b bin)", [127, 125, 121, 119, 113, 109, 107, 103], 6, 15, 13),
        ("m=6 5x10b HYBRID exact d^2 (+13b bin)", [1023, 1021, 1019, 1013, 1009], 6, 15, 13),
        ("m=6 4x13b HYBRID exact d^2 (+13b bin)", [8191, 8189, 8179, 8171], 6, 15, 13),
        ("m=6 5x10b HYBRID dhi=12 (+12b bin)", [1023, 1021, 1019, 1013, 1009], 6, 12, 12),
        # ALL-RNS with dhi=12 (qfeat up to 2^25 -> needs M >= 2^62!) and exact d^2 (up to 2^28 -> M >= 2^65!)
        ("m=6 9x7b ALL-RNS dhi=12 (M=2^61.4)", [127, 125, 121, 119, 113, 109, 107, 103, 101], 6, 12, 0),
        ("m=6 10x7b ALL-RNS exact d^2 (M=2^68.0)", [127, 125, 121, 119, 113, 109, 107, 103, 101, 97], 6, 15, 0),
        ("m=6 7x10b ALL-RNS exact d^2 (M=2^69.9)", [1023, 1021, 1019, 1013, 1009, 997, 991], 6, 15, 0),
        ("m=6 6x12b ALL-RNS exact d^2 (M=2^72.0)", [4095, 4093, 4091, 4079, 4073, 4057], 6, 15, 0),
        # Bonus m=7 (256 entries, 8-bit addr -> cubic error 8x smaller!)
        ("m=7 7x7b HYBRID exact d^2 (+12b bin)", [127, 125, 121, 119, 113, 109, 107], 7, 14, 12),
        ("m=7 5x10b HYBRID exact d^2 (+12b bin)", [1023, 1021, 1019, 1013, 1009], 7, 14, 12),
    ]
    models = [m4.prepare_rns_model(mods, mb, db, lbl, hb) for lbl, mods, mb, db, hb in specs]
    batch_size = 65536
    for start in range(1, MAX_X + 1, batch_size):
        stop = min(start + batch_size, MAX_X + 1)
        xs = np.arange(start, stop, dtype=np.uint64)
        target, tol = m4.exact_ref_batch(xs)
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

    res = []
    print("=== M4 Exp 1b: EXACT PASSING THRESHOLD RESULTS (ALL 3,133,452) ===")
    for md in models:
        passed = (md["n_fail"] == 0 and md["min_margin"] > 0)
        c_rot = m4.price_rot(md["n_zpow"], md["min_margin"], 0) if passed else None
        rec = {
            "label": md["label"], "log2_M": round(math.log2(md["M"]), 2), "n_zpow": md["n_zpow"],
            "pass": passed, "n_fail": md["n_fail"], "max_err_over_tol": md["max_ratio"],
            "min_margin_u64": md["min_margin"], "C_rot_Teq": round(c_rot, 2) if c_rot else None,
        }
        res.append(rec)
        cstr = f"{c_rot:.2f}" if c_rot else "FAIL"
        print(f"  {rec['label']:40s}: log2M={rec['log2_M']:5.2f} Z_POW={rec['n_zpow']:2d} "
              f"pass={str(passed):5s} fails={rec['n_fail']:6,d} err/tol={rec['max_err_over_tol']:.4f} "
              f"margin={rec['min_margin_u64']:12,d} C_rot={cstr:>6s}")
    with open(OUT_DIR / "m4_exp1b_results.json", "w") as f:
        json.dump({"results": res, "rss_mb": round(m4.rss_mb(), 2), "elapsed_s": round(time.time() - t0, 2)}, f, indent=2)


if __name__ == "__main__":
    main()
