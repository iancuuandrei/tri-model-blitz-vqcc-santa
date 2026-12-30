# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast 3,133,452-input exact LP screen for REAL U19_B frontends (using fast_models.py cache)."""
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
HYB = ARCH / "q36_hybrid_div1"
for _p in (HERE, SKIP, SKIP / "vendor", ROUTER_OPT, HYB):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from numeric import main as skip_main
from router_opt import observable_lin
from phase1_u19_screen import phase_charge
from check_u19_3m_ceilings import solve_lp_3m_fast
from fast_models import load_or_build_cache, div2_18_fast, div2_17_fast


def make_h19(L, shift=0, kind="exact", parity=False):
    W_T = 18 - L
    half = 1 << (W_T - 1)
    t = np.arange(-half, half, dtype=np.int64)
    p = (t + 0.5) * (2.0 ** (L - 25))
    h = np.rint((2**26) * (p * p + p * p * p)).astype(np.int64) + shift
    if parity:
        h ^= (h ^ t) & 1
    return h


def main():
    t0 = time.time()
    C = load_or_build_cache()
    x, k_route, q_in, dr_in, target, tol = C["x"], C["k_route"], C["q_in"], C["dr_in"], C["target"], C["tol"]
    m4 = x >= 4
    x4, k4, q4, t4, tol4 = x[m4], k_route[m4], q_in[m4], target[m4], tol[m4]
    d4 = 2 * q4 + 1
    n4 = x4 << (2 * k4)
    y_ideal4 = t4.astype(np.float64) / (2.0 ** (28 + k4))
    U_ideal4 = y_ideal4 * d4.astype(np.float64) / 128.0 - (1 << 27)
    p_true4 = 1.0 - np.sqrt(n4.astype(np.float64)) / (4.0 * d4.astype(np.float64))
    P18_true4 = p_true4 * (2**25)

    D18_a15 = C["D18_a15"][m4]
    D18_a16 = C["D18_a16"][m4]
    D17_a15 = D18_a15 >> 1
    D17_a16 = D18_a16 >> 1
    D17_f4 = C["D17_a15_f4"][m4]

    t1 = time.time()
    frontends = []
    # 1. D18 -> DIV2(18) -> P19 >> 1
    _, P19_s = div2_18_fast(q4, D18_a15, "s", "mux")
    _, P19_1ms = div2_18_fast(q4, D18_a15, "1ms", "mux")
    _, P19_a16 = div2_18_fast(q4, D18_a16, "s", "mux")
    _, P19_a16_1ms = div2_18_fast(q4, D18_a16, "1ms", "mux")
    frontends.append(("D18(a15)+D2_18(mux,s)>>1",   P19_s >> 1))
    frontends.append(("D18(a15)+D2_18(mux,1ms)>>1", P19_1ms >> 1))
    frontends.append(("D18(a16)+D2_18(mux,s)>>1",   P19_a16 >> 1))
    frontends.append(("D18(a16)+D2_18(mux,1ms)>>1", P19_a16_1ms >> 1))

    # 2. D17 -> DIV2_17 -> P18 (TRUE 18-wire P18!)
    for lbl, D17 in [("D17(F5,a15)", D17_a15), ("D17(F5,a16)", D17_a16), ("D17(F4,a15)", D17_f4)]:
        for mode, j9 in [("mux", "s"), ("mux", "1ms"), ("dm1", "s"), ("dm1", "1ms")]:
            if lbl == "D17(F4,a15)" and mode == "dm1":
                continue
            _, P18 = div2_17_fast(q4, D17, j9_mode=j9, mode=mode)
            frontends.append((f"{lbl}+D2_17({mode},{j9})", P18))

    # 3. Also check P19 -> U19 = P19 + H19 (even if slightly non-bijective, just to measure LP!)
    # AND check DIV1_hyb(K=4,5,6) from q36_hybrid_div1 if fast!
    print(f"Computed {len(frontends)} 3.13M frontends in {time.time() - t1:.2f}s!", flush=True)

    h6_ex = make_h19(6, shift=0, kind="exact", parity=False)
    h7_ex = make_h19(7, shift=0, kind="exact", parity=False)

    results = []
    for fname, P18 in frontends:
        eP = P18 - P18_true4
        best_sh = int(round(-float(np.mean(4.0 * eP)) / 2.0))
        print(f"\n[{fname}] eP18=[{eP.min():+.3f},{eP.max():+.3f}] mean={eP.mean():+.3f} sp={eP.max()-eP.min():.3f} (best_sh={best_sh:+d})", flush=True)
        for L, h_base, h_tag in [(6, h6_ex, "L6_ex"), (7, h7_ex, "L7_ex")]:
            half = 1 << (17 - L)
            T = P18 >> L
            for sh in (best_sh - 1, best_sh, best_sh + 1):
                if h_tag == "L7_ex" and sh != best_sh:
                    continue
                U19 = 2 * P18 + h_base[T + half] + sh
                u_ovf = int(np.count_nonzero((U19 < -(1 << 18)) | (U19 >= (1 << 18))))
                C_car = (U19 >> (L + 1)) - T
                for c0 in (0, 1):
                    U = 2 * U19 + c0
                    eU = U - U_ideal4
                    ovf_top = int(np.count_nonzero(U > 524286))
                    Uc = np.minimum(U, 524286)
                    y, _ = skip_main(q4, Uc, mux_stop=3)
                    w = observable_lin(y, k4)
                    ts = time.time()
                    m33, wx, its = solve_lp_3m_fast(w, k4, t4, tol4, drop_bit0=False)
                    dt = time.time() - ts
                    p33 = phase_charge(m33, 33)
                    print(
                        f"  {h_tag:5s} sh={sh:+d} c0={c0} | eU=[{eU.min():+6.2f},{eU.max():+6.2f}] sp={eU.max()-eU.min():5.2f} "
                        f"uovf={u_ovf} top={ovf_top:2d} C=[{C_car.min()},{C_car.max()}] | "
                        f"M33={m33:+12,d} ({p33:6.2f}T, wx={int(x4[wx])}, {dt:.1f}s)",
                        flush=True,
                    )
                    results.append(dict(
                        front=fname, h_tag=h_tag, L=L, sh=sh, c0=c0,
                        eU_min=round(float(eU.min()), 3), eU_max=round(float(eU.max()), 3),
                        u_ovf=u_ovf, ovf_top=ovf_top, c_min=int(C_car.min()), c_max=int(C_car.max()),
                        m33=int(m33), p33=round(p33, 4), wx=int(x4[wx]),
                    ))

    (HERE / "screen_real_frontends_3m.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nALL DONE in {time.time() - t0:.1f}s. Top 12 by M33:", flush=True)
    for r in sorted(results, key=lambda d: d["m33"], reverse=True)[:12]:
        print(" ", r, flush=True)


if __name__ == "__main__":
    main()
