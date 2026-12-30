# SPDX-License-Identifier: Apache-2.0
"""Verify exact 70k-vs-3.13M tail cliff AND test BM_TAIL mux_stop=4,5,6 + bm_exact + pure cyclic obs
on ALL 3,133,452 inputs for U19_B (`P18 = P19 >> 1` and `D17`). Saves complete evidence JSON.
"""
from __future__ import annotations

import os, sys, time, json
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
ROUTER_OPT = ARCH / "router_opt"
for _p in (HERE, SKIP, SKIP / "vendor", ROUTER_OPT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from numeric import main as skip_main
from router_opt import observable_lin
from fast_models import load_or_build_cache, div2_18_fast
from screen_real_frontends_3m import make_h19
from exact_lp_3m import solve_lp_3m_exact


def pure_cyclic(y, k):
    w = y << k
    for j in range(10):
        w |= (((y >> ((j & ~3) + ((j - k) & 3))) & 1) & (k > j)).astype(np.int64) << j
    return w


def main():
    C = load_or_build_cache()
    x, k_route, q_in, target, tol = C["x"], C["k_route"], C["q_in"], C["target"], C["tol"]
    m4 = x >= 4
    x4, k4, q4, t4, tol4 = x[m4], k_route[m4], q_in[m4], target[m4], tol[m4]
    d4 = 2 * q4 + 1
    n4 = x4 << (2 * k4)
    D_true18 = (4.0 * d4 - np.sqrt(n4.astype(np.float64))) * (2**15)

    D18_a15 = C["D18_a15"][m4]
    _, P19 = div2_18_fast(q4, D18_a15, "s", "mux")
    P18 = P19 >> 1
    h6 = make_h19(6, shift=0, kind="exact", parity=False)
    U19_L6 = 2 * P18 + h6[(P18 >> 6) + 2048]

    # 1. Exact 70k-vs-3.13M cliff demonstration on U19_B (c0=0 and c0=1, both lin and pure_cyclic)!
    rng = np.random.default_rng(42)
    sub70 = np.unique(np.concatenate([
        np.arange(0, 20000, dtype=np.int64),
        np.arange(len(x4) - 10000, len(x4), dtype=np.int64),
        rng.integers(0, len(x4), 40000, dtype=np.int64),
    ]))
    print("=== 1. 70k-vs-3.13M TAIL CLIFF (EXACT LP ON 70k EVALUATED ON 3.13M vs EXACT LP ON 3.13M) ===", flush=True)
    cliff = {}
    for c_add in (0, 1, 2):
        U = np.minimum(2 * U19_L6 + c_add, 524286)
        y, _ = skip_main(q4, U, mux_stop=3)
        for obs_name, w in [("observable_lin", observable_lin(y, k4)), ("pure_cyclic", pure_cyclic(y, k4))]:
            m70, wx70, d70, b70, lp70, _ = solve_lp_3m_exact(w[sub70], k4[sub70], t4[sub70], tol4[sub70])
            # Evaluate 70k angles on all 3.13M!
            err0 = ((w.astype(np.uint64) << 28) - t4).view(np.int64)
            acc = err0 + b70
            for j in range(33):
                if d70[j] != 0:
                    acc = acc + ((w >> j) & 1) * d70[j]
            sl_eval = tol4 - np.abs(acc)
            n_fail_70on3m = int(np.count_nonzero(sl_eval < 0))
            min_70on3m = int(sl_eval.min())
            # Exact LP on all 3.13M
            m3m, wx3m, d3m, b3m, lp3m, _ = solve_lp_3m_exact(w, k4, t4, tol4)
            acc3 = err0 + b3m
            for j in range(33):
                if d3m[j] != 0:
                    acc3 = acc3 + ((w >> j) & 1) * d3m[j]
            n_fail_3m = int(np.count_nonzero(tol4 - np.abs(acc3) < 0))
            key = f"c{c_add}_{obs_name}"
            cliff[key] = dict(
                m70=int(m70), m70_on_3m=min_70on3m, n_fail_70_on_3m=n_fail_70on3m,
                m3m=int(m3m), lp3m_gap=round(lp3m - m3m, 1), wx3m=int(x4[wx3m]), n_fail_3m=n_fail_3m,
            )
            print(
                f"  {key:20s} | 70k M33={m70:+12,d} -> on 3.13M: {min_70on3m:+12,d} ({n_fail_70on3m:,d} fails) | "
                f"EXACT 3.13M M33={m3m:+12,d} (gap={lp3m-m3m:.0f}, wx={int(x4[wx3m])}, {n_fail_3m:,d} fails)",
                flush=True,
            )

    # 2. Check BM_TAIL mux_stop = 4, 5, 6 and EXACT EUCLIDEAN BM ((2^27+U)<<7)//d on ALL 3.13M!
    print("\n=== 2. CHECK BM_TAIL (mux_stop=4,5,6) AND EXACT EUCLIDEAN BM ON ALL 3.13M ===", flush=True)
    bm_res = {}
    for c_add in (0, 1, 2):
        U = np.minimum(2 * U19_L6 + c_add, 524286)
        for ms in (3, 4, 5, 6, "exact"):
            if ms == "exact":
                y = ((1 << 27) + U) * 128 // d4
                y = np.minimum(y, (1 << 26) - 1)
            else:
                y, _ = skip_main(q4, U, mux_stop=ms)
            w = observable_lin(y, k4)
            m3m, wx3m, _, _, lp3m, _ = solve_lp_3m_exact(w, k4, t4, tol4)
            bm_res[f"U19_c{c_add}_ms{ms}"] = dict(m3m=int(m3m), wx=int(x4[wx3m]), gap=round(lp3m - m3m, 1))
            print(f"  D18(a15)+D2>>1 c={c_add} BM={str(ms):5s}: M33={m3m:+12,d} (gap={lp3m-m3m:.0f}, wx={int(x4[wx3m])})", flush=True)

    # Also check D17_round_true + EXACT_D2 + EXACT_H19 + EXACT EUCLIDEAN BM!
    D17_rn = np.rint(D_true18 / 2.0).astype(np.int64)
    P18_17ex = np.rint(D17_rn * 512.0 / d4).astype(np.int64)
    p17 = P18_17ex * (2.0 ** -25)
    U19_17ex = 2 * P18_17ex + np.rint((2**26) * (p17 * p17 + p17 * p17 * p17)).astype(np.int64)
    for sh in (-1, 0):
        for c0 in (0, 1):
            U = np.minimum(2 * (U19_17ex + sh) + c0, 524286)
            y_euc = np.minimum(((1 << 27) + U) * 128 // d4, (1 << 26) - 1)
            m3m, wx3m, _, _, lp3m, _ = solve_lp_3m_exact(observable_lin(y_euc, k4), k4, t4, tol4)
            bm_res[f"D17_all_oracle_sh{sh}_c{c0}"] = dict(m3m=int(m3m), wx=int(x4[wx3m]))
            print(f"  ALL-ORACLE D17 + EXACT_D2 + EXACT_H19 + EXACT_BM sh={sh:+d} c0={c0}: M33={m3m:+12,d} (wx={int(x4[wx3m])})", flush=True)

    out = dict(cliff_70k_vs_3m=cliff, bm_sensitivity=bm_res)
    (HERE / "u19_obstruction_proof.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\nSaved u19_obstruction_proof.json", flush=True)


if __name__ == "__main__":
    main()
