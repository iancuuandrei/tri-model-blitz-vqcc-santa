# SPDX-License-Identifier: Apache-2.0
"""Run upgraded r160 physical tap optimization on L=5 and L=6 winning Mod-3x Sandwich curves!"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
for _p in (HERE, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_front import load_reference, norm_root_m7_full, div2_m7_from_D19, MAX_X
from screen_sandwich_3m import div1_f5_dm1
import taps_lin


def fa(a, b, c):
    return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))


def build_curve(L, q_mode, b16):
    B = 19 - L; half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    def zb(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    S_eq = {}; pairs = {}
    for sv in range(3, 16):
        plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
        pairs[sv] = plist; S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
    S_int = np.zeros_like(t)
    for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)
    q16 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14]
    if q_mode == "s15_full":
        q16 = q16 + 3 * S_eq[15]
    elif q_mode == "s15_car2":
        p15 = pairs[15]
        _, c15a = fa(p15[0], p15[1], p15[2]); _, c15b = fa(p15[3], p15[4], p15[5])
        q16 = q16 + 6 * (c15a + c15b) + 3
    q16 = q16 - int(q16[half])
    sgn = 1 - 2 * (t < 0).astype(np.int64)
    mag = np.where(t < 0, ~t, t)
    bin5 = ((mag >> (B - 2)) & 1) << 4 | ((mag >> (B - 3)) & 1) << 3 | ((mag >> (B - 4)) & 1) << 2 | ((mag >> (B - 5)) & 1) << 1 | ((mag >> (B - 6)) & 1)
    m5_ex = np.minimum(17, np.rint(20.0 * (((bin5 + 0.5) / 32.0)**3)).astype(np.int64))
    hP = (q16 + sgn * m5_ex * 8 + b16) >> 4
    return hP


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, q, dl = norm_root_m7_full(x)
    D = div1_f5_dm1(q, dl, "1ms")
    _, P0, _ = div2_m7_from_D19(q, D, F2=1, mux_upto=17)
    P = P0 ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]

    configs = [
        ("L5_s15full_b2",  5, "s15_full", 2),
        ("L5_s15full_b4",  5, "s15_full", 4),
        ("L5_s15car2_b4",  5, "s15_car2", 4),
        ("L6_s15full_b2",  6, "s15_full", 2),
        ("L6_s15full_b4",  6, "s15_full", 4),
        ("L6_s15car2_b4",  6, "s15_car2", 4),
    ]
    out = {}
    for name, L, qm, b16 in configs:
        B = 19 - L; half = 1 << (B - 1)
        hP = build_curve(L, qm, b16)
        u_even = 2 * (P + hP[(P >> L) + half])
        if int(u_even.max()) >= 524288 or int(hP.min()) < 0:
            print(f"SKIP {name}: umax={u_even.max()} hmin={hP.min()}", flush=True)
            continue
        # Hardware initial parity bit entering BM: slot = (P >> L) & 1 (XORed with c0 = carry[0] in LIFT!)
        # Wait: in skip/folded.py: `slot = carry[0]; c.cx(T[0], slot)` -> initial parity = (C & 1) ^ ((P >> L) & 1) = T_new & 1!!
        C_val = ((P & ((1 << L) - 1)) + hP[(P >> L) + half]) >> L
        init_par = ((P >> L) ^ C_val) & 1
        print(f"\n=== {name} (L={L}, {qm}, b16={b16:+d}, C=[{C_val.min()},{C_val.max()}]) ===", flush=True)
        best_c = None
        for fm in (3, 0, 5):
            res = taps_lin.optimize_r160_taps(k, q, u_even, init_par, target, tol, fmask=fm, drop_bit0=False, rounds=5, seed=2026 + fm, cap_r=160)
            if res is not None and (best_c is None or res["margin"] > best_c["margin"]):
                best_c = res
        # Also test true 32-rot (drop_bit0=True) once on L5_s15full_b2!
        if name == "L5_s15full_b2":
            res32 = taps_lin.optimize_r160_taps(k, q, u_even, init_par, target, tol, fmask=0, drop_bit0=True, rounds=3, seed=999, cap_r=160)
            print(f"  [32-rot check]: {None if res32 is None else (res32['margin'], round(res32['charge'], 4))}", flush=True)
        out[name] = best_c
        if best_c:
            print(f"  >>> BEST {name}: fmask={best_c['fmask']} PHYS_M={best_c['margin']:,} ({best_c['charge']:.4f} T, wx={best_c['worst_x']}) <<<", flush=True)

    (HERE / "probe_r160_l5_l6_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
