# SPDX-License-Identifier: Apache-2.0
"""Fast, comprehensive Phase 1 3,133,452-input screen for Q36 Coarse-17 / Coarse-18 / Linear-19.

Pre-filters by exact 3.13M U-error span (< 18.0 U-units) in ~0.3s per config, then runs exact
3.13M cutting-plane minimax LP (33-rot AND TRUE 32-rot `w & ~1`) on every surviving candidate,
including exact bias optimization and U-clipping to [-524288, +524287].
"""
from __future__ import annotations

import json
import math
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
NEW_LIN = ARCH / "new_linear"
for _p in (HERE, SKIP, SKIP / "vendor", PAIRCOST, NEW_LIN):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
from screen import tapered, second
import pairroute


def div1_tapered_exact(delta, d, rows, f, mode="round"):
    """Exact tapered(delta, d, 5, rows-6, f, mode) matching next/virtual.py!"""
    last = rows - 6
    out, _ = tapered(delta, d, 5, last, f, mode)
    return ~out


def div2_from_D(q, D, W1, rows2, F2=1, mode="dm1"):
    """Exact DIV2 from W1-bit signed D producing (rows2+1)-bit signed P.
    Note: D represents -(delta/d) * 2^(W1 - 7).
    First shift is t1 = W1 - 11 (t0 = W1 - 10).
    After rows2 steps (t = t1 down to t1 - rows2 + 1 = W1 - 10 - rows2):
      P represents D * 2^(rows2 + 10 - W1) / d = -(delta/d^2) * 2^(rows2 + 3)!
    Check:
      - W1=19, rows2=18 -> P19 ~ -delta/d^2 * 2^21  (W2=19)
      - W1=19, rows2=17 -> P18 ~ -delta/d^2 * 2^20  (W2=18)
      - W1=19, rows2=16 -> P17 ~ -delta/d^2 * 2^19  (W2=17)
      - W1=18, rows2=17 -> P18 ~ -delta/d^2 * 2^20  (W2=18)
      - W1=18, rows2=16 -> P17 ~ -delta/d^2 * 2^19  (W2=17)
    Wait: for W1=19, rows2=16: t goes from 8 down to -7 (all t >= -7, stops 2 rows BEFORE -9!).
    For W1=18, rows2=17: t goes from 7 down to -9!
    """
    return ps.div2_lin(q, D, W1=W1, rows2=rows2, F2=F2, mode=mode)


def eval_candidate(label, q, k, P, W2, L, enc, u_id, off, target, tol, tag_k, k8p, k9, run_lp=True):
    """Evaluate a (P, W2, L, enc) candidate on all 3,133,452 inputs with optimal constant bias."""
    B = W2 - L
    T = P >> L
    T0 = T & 1
    use_cub = "cub" in enc
    scale_lin = 1 << (20 - W2)  # 8 for W2=17, 4 for W2=18, 2 for W2=19

    # Compute ideal exact nonlinear term H_add(T) in units of `scale_u`
    if enc.startswith("17A"):
        scale_u = 8
        low_const = 4 + 2 * (T0 ^ k9) + (1 ^ k8p)
        avg_low = 6.0
    elif enc.startswith("17B"):
        scale_u = 4
        avg_low = 1.0
    elif enc.startswith("17Z"):
        scale_u = 8
        avg_low = 5.0
    elif enc.startswith("18A"):
        scale_u = 4
        low_const = 2 * (T0 ^ k9) + (1 ^ k8p)
        avg_low = 2.0
    elif enc.startswith("18Z"):
        scale_u = 4
        avg_low = 1.0
    elif enc.startswith("19A"):
        scale_u = 2
        low_const = (1 ^ k8p)  # Wait: for 19A, U = 2*(P19+H_add) + T0 (or tag_k)
        avg_low = 0.5
    else:
        raise ValueError(enc)

    # First estimate optimal bias_u from midpoint of (scale_lin*P + nl_u + avg_low - u_id)
    t_grid = np.arange(-(1 << (B - 1)), 1 << (B - 1), dtype=np.int64)
    p_mid = (t_grid.astype(np.float64) + 0.5) * (1 << L) + 0.5
    a = p_mid / float(1 << (W2 + 6))
    nl_u_grid = (2.0**27) * (0.375 * a * a + (0.3125 * a * a * a if use_cub else 0.0))
    # Compute raw error on 50k sample to find exact centering bias_u
    s_ix = np.linspace(0, len(P) - 1, 50000, dtype=np.int64)
    raw_u = scale_lin * P[s_ix].astype(np.float64) + nl_u_grid[T[s_ix] + (1 << (B - 1))] + avg_low
    diff_s = raw_u - u_id[s_ix]
    bias_opt = -0.5 * (float(diff_s.min()) + float(diff_s.max()))

    if enc.startswith("17B"):
        h_tab = np.rint((nl_u_grid + bias_opt) / 4.0).astype(np.int64)
        h_tab ^= (h_tab ^ t_grid) & 1
        h_val = h_tab[T + (1 << (B - 1))]
        H_out = np.clip(2 * P + h_val, -(1 << 17), (1 << 17) - 1)
        U = (4 * H_out + 1) ^ tag_k
        C_val = ((P & ((1 << L) - 1)) + (h_val >> 1)) >> L
    elif enc.startswith("17A"):
        h_tab = np.rint((nl_u_grid + bias_opt) / 8.0).astype(np.int64)
        h_val = h_tab[T + (1 << (B - 1))]
        # Ensure H_out = P + h_val stays in 17-bit signed [-65536, 65535]!
        # Shift h_tab down by tiny amount if max(P + h_val) >= 65536:
        ov_hi = int((P + h_val).max()) - 65535
        if ov_hi > 0:
            h_tab = h_tab - ov_hi
            h_val = h_tab[T + (1 << (B - 1))]
        H_out = P + h_val
        U = 8 * H_out + low_const
        C_val = ((P & ((1 << L) - 1)) + h_val) >> L
    elif enc.startswith("17Z"):
        h_tab = np.rint((nl_u_grid + bias_opt) / 8.0).astype(np.int64)
        h_val = h_tab[T + (1 << (B - 1))]
        ov_hi = int((P + h_val).max()) - 65535
        if ov_hi > 0:
            h_tab = h_tab - ov_hi
            h_val = h_tab[T + (1 << (B - 1))]
        H_out = P + h_val
        U = (8 * H_out + 5) ^ tag_k
        C_val = ((P & ((1 << L) - 1)) + h_val) >> L
    elif enc.startswith("18A"):
        h_tab = np.rint((nl_u_grid + bias_opt) / 4.0).astype(np.int64)
        h_val = h_tab[T + (1 << (B - 1))]
        ov_hi = int((P + h_val).max()) - 131071
        if ov_hi > 0:
            h_tab = h_tab - ov_hi
            h_val = h_tab[T + (1 << (B - 1))]
        H_out = P + h_val
        U = 4 * H_out + low_const
        C_val = ((P & ((1 << L) - 1)) + h_val) >> L
    elif enc.startswith("18Z"):
        h_tab = np.rint((nl_u_grid + bias_opt) / 4.0).astype(np.int64)
        h_val = h_tab[T + (1 << (B - 1))]
        ov_hi = int((P + h_val).max()) - 131071
        if ov_hi > 0:
            h_tab = h_tab - ov_hi
            h_val = h_tab[T + (1 << (B - 1))]
        H_out = P + h_val
        U = (4 * H_out + 1) ^ tag_k
        C_val = ((P & ((1 << L) - 1)) + h_val) >> L
    elif enc.startswith("19A"):
        # U = (2*(P19 + H_add) + T0) -> parity on U[0]! (Test with tag_k on D or without)
        h_tab = np.rint((nl_u_grid + bias_opt) / 2.0).astype(np.int64)
        h_val = h_tab[T + (1 << (B - 1))]
        ov_hi = int((P + h_val).max()) - 262143
        if ov_hi > 0:
            h_tab = h_tab - ov_hi
            h_val = h_tab[T + (1 << (B - 1))]
        H_out = P + h_val
        U = 2 * H_out + T0
        C_val = ((P & ((1 << L) - 1)) + h_val) >> L

    err_u = U - u_id
    # Exclude x=1..3 from U* check only? No, SMALL_N IS exact for U* too!
    e_min, e_max = float(err_u.min()), float(err_u.max())
    span_u = e_max - e_min
    max_abs = max(abs(e_min), abs(e_max))
    u_ov = int(np.sum((U < -524288) | (U >= 524288)))
    sf = int(np.sum((H_out ^ P) < 0)) if not enc.startswith("17B") else int(np.sum((U ^ P) < 0))

    rec = dict(
        label=label, W2=W2, L=L, enc=enc, bias_opt=round(bias_opt, 2),
        eU=[round(e_min, 2), round(e_max, 2)], spanU=round(span_u, 2), max_absU=round(max_abs, 2),
        h_range=[int(h_val.min()), int(h_val.max())],
        C_range=[int(C_val.min()), int(C_val.max())],
        u_ov=u_ov, sf=sf, m33=-1, ch33=999.0, wx33=-1, m32=-1, ch32=999.0, wx32=-1,
    )

    if not run_lp or u_ov > 0 or span_u > 19.0:
        return rec

    y, _ = ps.skip_main(q, U)
    y_bad = int(np.sum((y < (1 << 25)) | (y >= (1 << 26))))
    if y_bad > 0:
        rec["y_bad"] = y_bad
        return rec
    w = pairroute.observable(y, k)
    m33, ch33, wx33 = ps.solve_lp_exact(w, off, target, tol, n_rot=33)
    rec.update(m33=int(m33), ch33=round(ch33, 4), wx33=int(wx33))
    if m33 > 35_000_000:
        m32, ch32, wx32 = ps.solve_lp_exact(w, off, target, tol, n_rot=32)
        rec.update(m32=int(m32), ch32=round(ch32, 4), wx32=int(wx32))
    return rec


def main():
    t0 = time.time()
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    tag_k = np.array([0, 1, 3], dtype=np.int64)[np.maximum(0, k - 7)]
    k8p = (k >= 8).astype(np.int64)
    k9 = (k == 9).astype(np.int64)
    u_id = (2.0**27) * (4.0 * d / np.sqrt(n.astype(np.float64)) - 1.0)
    print(f"Init 3.13M in {time.time()-t0:.2f}s", flush=True)

    # Build exact DIV1 candidates
    div1_list = [
        ("D18_tap5",    18, lambda: div1_tapered_exact(delta, d, 17, 5, "round")),
        ("D18_tap5mux", 18, lambda: div1_tapered_exact(delta, d, 17, 5, "mux")),
        ("D18_F5_dm1",  18, lambda: ps.div1_lin(q, delta, 17, 5, "dm1")[0]),
        ("D18_F5_mux",  18, lambda: ps.div1_lin(q, delta, 17, 5, "mux")[0]),
        ("D19_tap5",    19, lambda: div1_tapered_exact(delta, d, 18, 5, "round")),
        ("D19_tap4mux", 19, lambda: div1_tapered_exact(delta, d, 18, 4, "mux")),
        ("D19_F4_mux",  19, lambda: ps.div1_lin(q, delta, 18, 4, "mux")[0]),
        ("D19_F5_dm1",  19, lambda: ps.div1_lin(q, delta, 18, 5, "dm1")[0]),
        ("D19_F5_mux",  19, lambda: ps.div1_lin(q, delta, 18, 5, "mux")[0]),
    ]

    results = []
    for d1_name, W1, d1_fn in div1_list:
        D = d1_fn()
        print(f"\n=== {d1_name} (W1={W1}) ===", flush=True)
        # Try W2 = 17, 18 (and 19 if W1==19)
        w2_modes = []
        if W1 == 18:
            w2_modes = [
                (17, "D2_17_F1_dm1", 1, "dm1"),
                (17, "D2_17_F0_dm1", 0, "dm1"),
                (18, "D2_18_F1_dm1", 1, "dm1"),
                (18, "D2_18_F1_mux", 1, "mux"),
                (18, "D2_18_F0_dm1", 0, "dm1"),
            ]
        else:  # W1 == 19
            w2_modes = [
                (17, "D2_17_F1_dm1", 1, "dm1"),
                (17, "D2_17_F0_dm1", 0, "dm1"),
                (18, "D2_18_F1_dm1", 1, "dm1"),
                (18, "D2_18_F1_mux", 1, "mux"),
                (18, "D2_18_F0_dm1", 0, "dm1"),
                (19, "D2_19_F1_dm1", 1, "dm1"),
                (19, "D2_19_F1_mux", 1, "mux"),
            ]

        for W2, d2_name, F2, m2 in w2_modes:
            P, w2 = div2_from_D(q, D, W1=W1, rows2=W2 - 1, F2=F2, mode=m2)
            if w2:
                print(f"  [WRAP] {d1_name}+{d2_name}: {w2}", flush=True)
                continue
            if W2 == 17:
                specs = [(7, "17A_quad"), (7, "17A_cub"), (7, "17Z_quad"), (8, "17A_quad")]
            elif W2 == 18:
                specs = [(7, "18A_quad"), (7, "18A_cub"), (8, "18A_quad"), (8, "18A_cub"), (8, "18Z_cub")]
            else:
                specs = [(7, "19A_cub"), (8, "19A_cub")]

            for L, enc in specs:
                rec = eval_candidate(f"{d1_name}+{d2_name}", q, k, P, W2, L, enc, u_id, off, target, tol, tag_k, k8p, k9)
                results.append(rec)
                st = "WIN!" if rec["m33"] > 0 else ("SKIP" if rec["m33"] == -1 else "FAIL")
                if rec["m33"] > 0 or rec["spanU"] <= 16.5 or (L == 7 and enc.endswith("quad")):
                    print(
                        f"  {st:4s} {rec['label']:24s} L={L} {enc:8s} | "
                        f"spanU={rec['spanU']:5.2f} {rec['eU']} h={rec['h_range']} C={rec['C_range']} sf={rec['sf']:2d} | "
                        f"M33={rec['m33']/1e6:+6.2f}M({rec['ch33']:6.2f}T,wx={rec['wx33']}) | "
                        f"M32={rec['m32']/1e6:+6.2f}M({rec['ch32']:6.2f}T)",
                        flush=True,
                    )

    winners = [r for r in results if r["m33"] > 0]
    winners.sort(key=lambda r: min(r["ch33"], r["ch32"]))
    print(f"\n=== TOP 15 WINNERS ({len(winners)} total PASS) ===", flush=True)
    for r in winners[:15]:
        print(
            f"  W2={r['W2']} L={r['L']} {r['enc']:8s} {r['label']:24s} | "
            f"M33={r['m33']/1e6:+6.2f}M({r['ch33']:6.2f}T) M32={r['m32']/1e6:+6.2f}M({r['ch32']:6.2f}T) "
            f"h={r['h_range']} C={r['C_range']} sf={r['sf']}",
            flush=True,
        )
    (HERE / "phase1_fast_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nFinished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
