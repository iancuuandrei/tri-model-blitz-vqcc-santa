# SPDX-License-Identifier: Apache-2.0
"""Screen exact hardware-realizable FIVE curves (3*S(T) + 0-AND Walsh cubic) on ALL 3,133,452 inputs.

Checks:
  1. Exact 3.13M M33 (0 taps), R33 (relaxed parity upper bound for r160 taps), and TRUE 32-rot (w & ~1).
  2. Exact sf == 0 (sign preservation), u in [-524288, 524287], y in [2^25, 2^26).
  3. Exact injectivity of P -> (P + h(T), T & 1) across all 524,288 codes.
  4. Exact LIFT high-bit (C >> 2) reconstructibility from (C & 3, fold(T, 4)) on BOTH T_old AND T_new!
  5. Exact RECOVER (C >> 1 & 1) reconstructibility from (L_out[6], T_old[0], fold(T_new, 5))!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
PAIRCOST = ARCH / "paircost"
for _p in (HERE, SKIP, SKIP / "vendor", PAIRCOST):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import pairroute


def build_h_curve(q_mode="s11_only", c_mode="w7", shift_p=0, L=7):
    """Build exact integer P-unit curve h_P(T) (H = P + h_P(T), U = 2*H + (T & 1)).
    All terms are PURE INTEGER P-units (NO half-bits unless s12_ex!).
    """
    B = 19 - L  # 12
    half = 1 << (B - 1)  # 2048
    t = np.arange(-half, half, dtype=np.int64)

    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # Exact (3/4)*P^2/2^25 in P-units: 1536 - 3 * sum_{i<j} (z_i^z_j) * 2^(11 - i - j)
    w_p = np.full_like(t, 1536)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            s = i + j
            xij = z(i) ^ z(j)
            if s <= 11:
                w_p -= xij * (3 << (11 - s))
            elif s == 12:
                if q_mode == "s12_2p":
                    w_p -= xij * 2
                elif q_mode == "s12_1p":
                    w_p -= xij * 1
                elif q_mode == "s12_ex":
                    pass  # handled below with half-bit floor
    if q_mode == "s12_ex":
        # 5 terms of s==12: (1,11),(2,10),(3,9),(4,8),(5,7), each weight 3/2 P-unit = 1 + 1/2!
        s12_sum = sum(z(i) ^ z(12 - i) for i in range(1, 6))
        w_p -= (3 * s12_sum) >> 1
    elif q_mode == "s12_ex_s13":
        s12_sum = sum(z(i) ^ z(12 - i) for i in range(1, 6))
        s13_sum = sum(z(i) ^ z(13 - i) for i in range(2, 7))
        w_p -= (3 * s12_sum + 2 * s13_sum) >> 1
    elif q_mode == "exact_q":
        p_mid = (t.astype(float) + 0.5) * (1 << L) + 0.5
        a = p_mid / float(1 << 25)
        w_p = np.rint((2.0**26) * 0.375 * a * a).astype(np.int64)

    # Zero-AND Bipolar Walsh cubic in P-units (target: 5/16 * a^3 * 2^26 in [-10, +10]):
    # Note: 1 - 2*z = s in {-1, +1}; max 5*s1+4*s2+2*s3+... in U-units -> divide by 2 for P-units!
    s1, s2, s3, s4, s5 = [1 - 2 * z(i) for i in range(1, 6)]
    if c_mode == "w4":
        # ONLY 4 terms! 3*s1 + 2*s2 + 1*s3 + 1*(s1*s2*s3) -> range [-7, +7] P-units!
        # = 7 - 6*z1 - 4*z2 - 2*z3 - 2*(z1^z2^z3)!
        c_p = 3 * s1 + 2 * s2 + 1 * s3 + (s1 * s2 * s3)
    elif c_mode == "w6":
        # 6 terms: (5*s1 + 4*s2 + 2*s3 + s4 + 2*s1s2s3 + s1s2s4 - 1) // 2 -> [-8, +7]
        # = 7 - 5*z1 - 4*z2 - 2*z3 - z4 - 2*(z1^z2^z3) - (z1^z2^z4)!
        c_p = (5 * s1 + 4 * s2 + 2 * s3 + 1 * s4 + 2 * (s1 * s2 * s3) + 1 * (s1 * s2 * s4) - 1) >> 1
    elif c_mode == "w7":
        # 7 terms: (5*s1 + 4*s2 + 2*s3 + s4 + 2*s1s2s3 + s1s2s4 + s1s3s4) // 2 -> [-8, +8]
        # = 8 - 5*z1 - 4*z2 - 2*z3 - z4 - 2*(z1^z2^z3) - (z1^z2^z4) - (z1^z3^z4)!
        c_p = (5 * s1 + 4 * s2 + 2 * s3 + 1 * s4 + 2 * (s1 * s2 * s3) + 1 * (s1 * s2 * s4) + 1 * (s1 * s3 * s4)) >> 1
    elif c_mode == "w8":
        # 8 terms: 8 - 5*z1 - 4*z2 - 2*z3 - z4 - z5 - 2*(z1^z2^z3) - (z1^z2^z4) - (z1^z3^z4)
        c_p = (5 * s1 + 4 * s2 + 2 * s3 + 1 * s4 + 1 * s5 + 2 * (s1 * s2 * s3) + 1 * (s1 * s2 * s4) + 1 * (s1 * s3 * s4) - 1) >> 1
    elif c_mode == "w4_fit":
        # Best 4-term integer P-unit Walsh: 3*s1 + 2*s2 + 1*s3 + 1*s4 + 1*(s1*s2*s3) -> 5 terms, range [-8, +8]
        c_p = 3 * s1 + 2 * s2 + 1 * s3 + 1 * s4 + (s1 * s2 * s3)
    elif c_mode == "exact_c":
        p_mid = (t.astype(float) + 0.5) * (1 << L) + 0.5
        a = p_mid / float(1 << 25)
        c_p = np.rint((2.0**26) * 0.3125 * a * a * a).astype(np.int64)
    else:
        raise ValueError(c_mode)

    h_p = w_p + c_p + shift_p
    return t, h_p


def check_lift_recover_props(h_p, L=7):
    """Verify across ALL 2^19 codes P in [-262144, 262143]:
    1. Injectivity of P -> (P + h_p[T], T & 1)
    2. Whether C >> 2 is a function of (C & 3, fold(T_old, k_fold)) AND IDENTICAL on fold(T_new, k_fold)!
    3. Whether C[1] (bit 1 of C) is a function of (L_out[6], T_old[0], fold(T_new, k_rec))!
    """
    B = 19 - L
    half = 1 << (B - 1)
    P = np.arange(-262144, 262144, dtype=np.int64)
    T_old = P >> L
    L_in = P & ((1 << L) - 1)
    h = h_p[T_old + half]
    H = P + h
    # Keep only valid non-overflowing P (actually check full [-262144, 262143] or reachable [-261300, 260600])
    reach = (H >= -262144) & (H < 262144)
    # Check injectivity on reachable
    key = ((H[reach] + 262144) << 1) | (T_old[reach] & 1)
    bij = (len(np.unique(key)) == int(np.sum(reach)))

    C = (L_in + h) >> L
    L_out = (L_in + h) & ((1 << L) - 1)
    T_new = T_old + C
    c_min, c_max = int(C[reach].min()), int(C[reach].max())

    # Check fold(T, k_fold) for LIFT (determining C >> 2 from (C & 3, fold(T, k)) on BOTH T_old and T_new!)
    def fold_top(T_arr, k_bits):
        s = (T_arr < 0).astype(np.int64)
        mag = np.where(T_arr < 0, ~T_arr, T_arr)
        return mag >> (B - 1 - k_bits)

    lift_k = None
    for kf in (3, 4, 5):
        f_old = fold_top(T_old[reach], kf)
        f_new = fold_top(T_new[reach], kf)
        c_lo = C[reach] & 3
        c_hi = C[reach] >> 2
        # Check map (c_lo, f_old) -> c_hi AND (c_lo, f_new) -> c_hi are single-valued AND agree!
        ok = True
        tbl = {}
        for k_pair, v_hi in [( (c_lo << kf) | f_old, c_hi ), ( (c_lo << kf) | f_new, c_hi )]:
            # Vectorized check
            n_states = 4 << kf
            mn = np.full(n_states, 99, dtype=np.int64)
            mx = np.full(n_states, -99, dtype=np.int64)
            np.minimum.at(mn, k_pair, v_hi)
            np.maximum.at(mx, k_pair, v_hi)
            if np.any(mx > mn):
                ok = False
                break
            tbl[len(tbl)] = (mn, mx)
        if ok:
            # Check agreement between old and new tables on common states
            mn0, mx0 = tbl[0]; mn1, mx1 = tbl[1]
            both = (mn0 < 99) & (mn1 < 99)
            if not np.any(mn0[both] != mn1[both]):
                lift_k = kf
                break

    # Check RECOVER: determine c1 = (C >> 1) & 1 from (fold(T_new, k_rec), L_out[6], T_old[0]) (and optionally T_new[0] = T_old[0]^c0!)
    rec_k = None
    for kr in (4, 5, 6):
        f_new = fold_top(T_new[reach], kr)
        # Note: in skip, rebuild takes (fold(T_new, 5), L_out[6], T_old[0], T_new[0]) — actually T_new[0]^T_old[0] = c0!
        c0 = C[reach] & 1
        c1 = (C[reach] >> 1) & 1
        l6 = (L_out[reach] >> 6) & 1
        # Try with (f_new, l6, c0) -> size (4 << kr)
        key_r = (f_new << 2) | (l6 << 1) | c0
        n_s = 4 << kr
        mn = np.full(n_s, 99, dtype=np.int64)
        mx = np.full(n_s, -99, dtype=np.int64)
        np.minimum.at(mn, key_r, c1)
        np.maximum.at(mx, key_r, c1)
        if not np.any(mx > mn):
            rec_k = kr
            break

    return dict(bij=bij, reach=int(np.sum(reach)), C=[c_min, c_max], lift_k=lift_k, rec_k=rec_k)


def main():
    t0 = time.time()
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    u_id = (2.0**27) * (4.0 * d / np.sqrt(n.astype(float)) - 1.0)

    # Precompute our top 4 frontends!
    fronts = [
        ("F5_dm1_1ms+D2_m17", 5, "dm1", 17, 480.5),
        ("F5_dm1_1ms+D2_m18", 5, "dm1", 18, 482.5),
        ("F5_mux_1ms+D2_m15", 5, "mux", 15, 497.5),
        ("F5_mux_1ms+D2_m17", 5, "mux", 17, 502.0),
    ]
    p_map = {}
    for fn, F1, m1, mu2, fcost in fronts:
        D, w1 = pd.div1_lin_tuned(q, delta, 18, F1, m1, "1ms")
        assert not w1
        P, w2 = pd.div2_lin_tuned(q, D, 19, 18, 1, "mux", "1ms", mu2)
        assert not w2
        p_map[fn] = (P, fcost)

    curves = [
        ("s11_only", "w4"),
        ("s11_only", "w6"),
        ("s11_only", "w7"),
        ("s11_only", "w8"),
        ("s12_2p",   "w4"),
        ("s12_2p",   "w6"),
        ("s12_2p",   "w7"),
        ("s12_1p",   "w7"),
        ("s12_ex",   "w4"),
        ("s12_ex",   "w6"),
        ("s12_ex",   "w7"),
        ("s12_ex",   "w8"),
        ("exact_q",  "exact_c"),
    ]

    results = []
    for fn, (P, fcost) in p_map.items():
        T = P >> 7
        T0 = T & 1
        print(f"\n=== {fn} (D1+D2 = {fcost:.1f} T) ===", flush=True)
        for qm, cm in curves:
            # Find best integer shift_p so u < 524288 AND h_p >= 0 (or minimal negative)!
            _, h0 = build_h_curve(qm, cm, shift_p=0, L=7)
            # Check max(P + h0[T])
            ov0 = int((P + h0[T + 2048]).max()) - 262143
            sh = -ov0 if ov0 > 0 else 0
            # Also try shifting slightly to center eU while keeping H <= 262143
            _, h_raw = build_h_curve(qm, cm, shift_p=sh, L=7)
            e_raw = (2 * (P + h_raw[T + 2048]) + T0) - u_id
            # Try sh and sh - 1, sh - 2 if centering improves
            best_sh = sh
            best_sp = float(max(abs(e_raw.min()), abs(e_raw.max())))
            for dsh in (-1, -2, -3, -4, 1, 2):
                sh2 = sh + dsh
                _, h2 = build_h_curve(qm, cm, shift_p=sh2, L=7)
                if int((P + h2[T + 2048]).max()) > 262143:
                    continue
                if int(h2.min()) < -1:
                    continue
                e2 = (2 * (P + h2[T + 2048]) + T0) - u_id
                sp2 = float(max(abs(e2.min()), abs(e2.max())))
                if sp2 < best_sp:
                    best_sp = sp2
                    best_sh = sh2
            _, h_p = build_h_curve(qm, cm, shift_p=best_sh, L=7)
            hv = h_p[T + 2048]
            H = P + hv
            sf = int(np.sum((H ^ P) < 0))
            U = (2 * H + T0) ^ code_k
            if int(U.max()) >= 524288 or int(U.min()) < -524288:
                continue
            y0, _ = ps.skip_main(q, U)
            if int(np.sum((y0 < (1 << 25)) | (y0 >= (1 << 26)))):
                continue
            w0 = pairroute.observable(y0, k)
            m33, ch33, wx33 = ps.solve_lp_exact(w0, off, target, tol, 33)
            # Relaxed parity
            y1, _ = ps.skip_main(q, U ^ 1)
            w1 = pairroute.observable(y1, k)
            e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            med = int(np.median(e0))
            wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
            mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
            m32, ch32 = (-1, 999.0)
            if m33 > 70_000_000:
                m32, ch32, _ = ps.solve_lp_exact(w0, off, target, tol, 32)
            props = check_lift_recover_props(h_p, L=7) if (m33 > 0 or mr33 > 0) else {}
            tag = "WIN!" if (m33 > 0 or mr33 > 0) else "FAIL"
            print(
                f"  {tag} {qm:8s}+{cm:7s} sh={best_sh:+3d} h=[{int(h_p.min()):2d},{int(h_p.max()):4d}] sf={sf:3d} | "
                f"33={m33/1e6:+6.1f}M({ch33:6.2f}T) R33={mr33/1e6:+6.1f}M({chr33:6.2f}T) 32={m32/1e6:+5.1f}M | "
                f"props={props}",
                flush=True,
            )
            results.append(dict(
                front=fn, fcost=fcost, q_mode=qm, c_mode=cm, sh=best_sh,
                h=[int(h_p.min()), int(h_p.max())], sf=sf,
                m33=int(m33), ch33=round(ch33, 4), mr33=int(mr33), chr33=round(chr33, 4),
                m32=int(m32), ch32=round(ch32, 4), props=props,
            ))

    (HERE / "phase1_curve_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
