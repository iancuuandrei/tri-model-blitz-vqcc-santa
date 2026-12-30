# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Deep Audit of MAIN + END (Q=36, m=7, 20-bit U).

1. Exact gate-by-gate cost breakdown of BM_HEAD, BM, BM_TAIL, END (digits, class, router, undigits).
2. Care-set & determinacy audit of ALL top-down & bottom-up restoration orders for
   (q21, q20, q19, q18) <-> (w25, w24, w23, w22) and BM_HEAD reverse (w22, SPEC[13..16]).
3. Full wire-liveness & redundancy audit across all 36 qubits at every MAIN + END boundary.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from collections import defaultdict

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
Q36FM = ARCH / "q36_front_mid"
ROPT = ARCH / "router_opt"
for _p in (HERE, ROPT, Q36FM, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K  # noqa: E402
from exception import adjust_pre_div2  # noqa: E402
from folded import correction  # noqa: E402
import bm_opt  # noqa: E402
import endpoint_opt  # noqa: E402
import router_opt  # noqa: E402
import build_q36_back_end as bq  # noqa: E402
import build_q36_front_mid as fm  # noqa: E402


def dump_exact_breakdown():
    print("=== 1. EXACT STAGE & SUB-STAGE BREAKDOWN OF 59,693.53 CHAMPION (Q=36, m=7) ===", flush=True)
    cfg = bq.load_config(Q36BE / "champion_config.json")
    orig_skip_route = endpoint_opt.skip_route
    endpoint_opt.skip_route = lambda c, F, word, coeff, profile=None: router_opt.route_opt(
        c, F, word, coeff, profile=profile, keep_alias=True
    )
    try:
        c, coeff, meta = bq.build_circuit(cfg, mid_builder=fm.mid_builder_opt)
    finally:
        endpoint_opt.skip_route = orig_skip_route

    print(f"Total raw estimate: {meta['estimate']:.2f} T, peak Q: {meta['peak']}")
    print(f"Endpoint ledger: {meta['endpoint']}")
    for name, q_in, q_pk, tf, tr in meta["stages"]:
        if name in ("BM_HEAD", "BM", "BM_TAIL", "END"):
            print(f"  {name:10s} (in={q_in:2d}, pk={q_pk:2d}): fwd={tf:6.2f} + rev={tr:6.2f} = {tf+tr:6.2f} T")

    print("\n--- Row-by-row MAIN c.rows ---")
    for idx, r in enumerate(c.rows):
        tag, tgt, src, cin, cf, cr, tf, tr = r
        if tag in ("BM_HEAD", "BM", "BM_TAIL"):
            print(f"  [{idx:2d}] {tag:8s} n={len(tgt):2d} cin={str(cin):4s} Cf={cf} Cr={cr} fwd={tf:5.2f} rev={tr:6.2f} sum={tf+tr:6.2f}")


def audit_end_care_sets():
    print("\n=== 2. EXACT FULL-DOMAIN CARE SETS FOR END (q15..q21, w1..w25) ===", flush=True)
    # Build exact (v, u) across ALL 3,133,452 inputs (or dense envelope + all small x)
    # Using exact domain x = 1..3,133,452!
    x = np.arange(1, 3133453, dtype=np.int64)
    # Compute k, q, P, u fast using skip oracle
    from oracle import words
    k, q, p, u, y, r = words(x, "root")
    # Also check champion r160 taps!
    y_r160, r_r160 = bm_opt.adjusted(q, u, k, taps=bm_opt.DEFAULT_TAPS)

    for label, yy in [("skip", y), ("r160_champ", y_r160)]:
        v = q - 128  # 7 bits: v0=q15, v1=q16, v2=q17, v3=q18, v4=q19, v5=q20, v6=q21
        # y has 25 bits: w1=y[0], ..., w20=y[19], w21=y[20], w22=y[21], w23=y[22], w24=y[23], w25=y[24]
        # Let's pack (v[0..6], y[17..24]) = 7 + 8 = 15 bits!
        packed = (v & 0x7F) | (((yy >> 17) & 0xFF) << 7)
        uniq = np.unique(packed)
        print(f"\n[{label}] Unique (q15..q21, w18..w25) tuples across ALL 3,133,452 inputs: {len(uniq)}")

        # Extract bit dict on uniq
        bits = {}
        for i in range(7):
            bits[f"q{15+i}"] = (uniq >> i) & 1
        for i in range(8):
            bits[f"w{18+i}"] = (uniq >> (7 + i)) & 1

        def check_func(name, target_name, input_names):
            t = bits[target_name]
            key = np.zeros(len(uniq), dtype=np.int64)
            for j, nm in enumerate(input_names):
                key |= (bits[nm] << j)
            mp = {}
            conflicts = 0
            for kv, tv in zip(key, t):
                kv = int(kv); tv = int(tv)
                if kv in mp and mp[kv] != tv:
                    conflicts += 1
                else:
                    mp[kv] = tv
            # Check min ANF degree if 0 conflicts and n <= 8
            deg_str = ""
            if conflicts == 0 and len(input_names) <= 8:
                n = len(input_names)
                M = len(mp)
                ks = sorted(mp.keys())
                # Check affine & quadratic & cubic feasibility
                xs_mat = np.array([[(kv >> j) & 1 for j in range(n)] for kv in ks], dtype=np.uint8)
                ys_vec = np.array([mp[kv] for kv in ks], dtype=np.uint8)
                from itertools import combinations
                min_deg = None
                for d in range(n + 1):
                    # Build monomial columns up to degree d
                    cols_list = [np.ones(M, dtype=np.uint8)]
                    for dd in range(1, d + 1):
                        for comb in combinations(range(n), dd):
                            col = xs_mat[:, comb[0]].copy()
                            for c_i in comb[1:]:
                                col &= xs_mat[:, c_i]
                            cols_list.append(col)
                    # GF(2) solve via Gaussian elimination
                    A = np.column_stack(cols_list)
                    # Check if ys_vec is in column space of A over GF(2)
                    # Solve A^T? No, row-reduce [A | ys] or column-reduce A
                    # Better: pack columns as Python ints (length M)
                    piv = {}
                    for col_idx in range(A.shape[1]):
                        w = 0
                        for row_i in range(M):
                            if A[row_i, col_idx]:
                                w |= (1 << row_i)
                        while w:
                            p_bit = w.bit_length() - 1
                            if p_bit not in piv:
                                piv[p_bit] = w
                                break
                            w ^= piv[p_bit]
                    rhs = 0
                    for row_i in range(M):
                        if ys_vec[row_i]:
                            rhs |= (1 << row_i)
                    while rhs:
                        p_bit = rhs.bit_length() - 1
                        if p_bit not in piv:
                            break
                        rhs ^= piv[p_bit]
                    if rhs == 0:
                        min_deg = d
                        break
                deg_str = f"min_ANF_deg={min_deg}"
            print(f"  {name:34s}: {target_name}({','.join(input_names)}) -> M={len(mp):4d}/{1<<len(input_names):4d}, conflicts={conflicts:3d} {deg_str}")

        if label == "r160_champ":
            print("  --- Current restore order (bottom-up: q18 -> q19 -> q20 -> q21) ---")
            check_func("cur_q18", "q18", ["q17", "w20", "w21", "w22", "w23", "w24", "w25"])
            check_func("cur_q19", "q19", ["q18", "w21", "w22", "w23", "w24", "w25"])
            check_func("cur_q20", "q20", ["q18", "q19", "w23", "w24", "w25"])
            check_func("cur_q21", "q21", ["q20", "w24", "w25"])

            print("  --- TOP-DOWN restore orders! (q21 -> q20 -> q19 -> q18 and variants) ---")
            check_func("td_q21(w25,w24,w23)", "q21", ["w25", "w24", "w23"])
            check_func("td_q21(w25,w24,w23,w22)", "q21", ["w25", "w24", "w23", "w22"])
            check_func("td_q21(w25,w24,w23,w22,w21)", "q21", ["w25", "w24", "w23", "w22", "w21"])
            check_func("td_q20(w25,w24,w23)", "q20", ["w25", "w24", "w23"])
            check_func("td_q20(w25,w24,w23,w22)", "q20", ["w25", "w24", "w23", "w22"])
            check_func("td_q20(w25,w24,w23,w22,w21)", "q20", ["w25", "w24", "w23", "w22", "w21"])
            check_func("td_q20(w25,w24,w23,w22,w21,w20)", "q20", ["w25", "w24", "w23", "w22", "w21", "w20"])
            check_func("td_q20(q21,w24,w23,w22)", "q20", ["q21", "w24", "w23", "w22"])
            check_func("td_q20(q21,w24,w23,w22,w21)", "q20", ["q21", "w24", "w23", "w22", "w21"])
            check_func("td_q19(w25,w24,w23,w22,w21)", "q19", ["w25", "w24", "w23", "w22", "w21"])
            check_func("td_q19(w25,w24,w23,w22,w21,w20)", "q19", ["w25", "w24", "w23", "w22", "w21", "w20"])
            check_func("td_q19(q21,q20,w23,w22,w21)", "q19", ["q21", "q20", "w23", "w22", "w21"])
            check_func("td_q19(q21,q20,w23,w22,w21,w20)", "q19", ["q21", "q20", "w23", "w22", "w21", "w20"])
            check_func("td_q19(q21,q20,q17,w23,w22,w21)", "q19", ["q21", "q20", "q17", "w23", "w22", "w21"])
            check_func("td_q18(q21,q20,q19,q17,w22,w23)", "q18", ["q21", "q20", "q19", "q17", "w22", "w23"])
            check_func("td_q18(q21,q20,q19,q17,w22,w23,w21)", "q18", ["q21", "q20", "q19", "q17", "w22", "w23", "w21"])
            check_func("td_q18(q21,q20,q19,q17,w22,w21,w20)", "q18", ["q21", "q20", "q19", "q17", "w22", "w21", "w20"])
            check_func("td_q18(q21,q20,q19,w23,w22,w21,w20)", "q18", ["q21", "q20", "q19", "w23", "w22", "w21", "w20"])
            check_func("td_q18(q21,q20,q19,q17,w23,w21,w20)", "q18", ["q21", "q20", "q19", "q17", "w23", "w21", "w20"])
            check_func("td_q18(q20,q19,w23,w22,w21,w20)", "q18", ["q20", "q19", "w23", "w22", "w21", "w20"])
            check_func("td_q18(q21,q20,q19,q17,w21,w20)", "q18", ["q21", "q20", "q19", "q17", "w21", "w20"])

            print("  --- Forward digits check (w23, w24, w25) ---")
            check_func("fwd_w23(q21..q17,w22)", "w23", ["q21", "q20", "q19", "q18", "q17", "w22"])
            check_func("fwd_w24(q21..q18,w23)", "w24", ["q21", "q20", "q19", "q18", "w23"])
            check_func("fwd_w24b(q21..q19,w22,w23)", "w24", ["q21", "q20", "q19", "w22", "w23"])
            check_func("fwd_w25(q21,q20,w24)", "w25", ["q21", "q20", "w24"])
            check_func("fwd_w23_w21(q21..q18,w22,w21)", "w23", ["q21", "q20", "q19", "q18", "w22", "w21"])
            check_func("fwd_w23_no17(q21..q18,w22)", "w23", ["q21", "q20", "q19", "q18", "w22"])
            check_func("fwd_w22(q21..q16,w21)", "w22", ["q21", "q20", "q19", "q18", "q17", "q16", "w21"])

            print("  --- Check w22, w21, q17 determinacy with ALL combinations ---")
            check_func("w21(q21..q15,w20)", "w21", ["q21", "q20", "q19", "q18", "q17", "q16", "q15", "w20"])
            check_func("q17(q16,w19..w25)", "q17", ["q16", "w19", "w20", "w21", "w22", "w23", "w24", "w25"])


if __name__ == "__main__":
    dump_exact_breakdown()
    audit_end_care_sets()
