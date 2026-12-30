# SPDX-License-Identifier: Apache-2.0
"""Machine-check RECOVER collision walls for 19-bit P19 -> 19-bit U19 (L=7, L=8)
and exact D18 -> P18 unitarity / u[0] non-recoverability across all 3,133,452 inputs.
"""
from __future__ import annotations

import os, sys, json
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
for _p in (HERE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fast_models import load_or_build_cache, div2_18_fast
from check_p19_to_u19_3m import make_h19_from_p19


def count_key_collisions(keys, vals):
    """Count distinct keys that map to > 1 distinct value in vals."""
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    vs = vals[order]
    same = ks[1:] == ks[:-1]
    diff_v = same & (vs[1:] != vs[:-1])
    if not np.any(diff_v):
        return 0
    return int(len(np.unique(ks[1:][diff_v])))


def main():
    C = load_or_build_cache()
    x, q_in, D18 = C["x"], C["q_in"], C["D18_a15"]
    m4 = x >= 4
    q4, D18_4 = q_in[m4], D18[m4]
    _, P19 = div2_18_fast(q4, D18_4, "s", "mux")

    report = {}
    for L, sh in [(7, -1), (7, 0), (8, -1)]:
        h = make_h19_from_p19(L=L, shift=sh, half_skip=False)
        half = 1 << (18 - L)
        T = P19 >> L
        U19 = P19 + h[T + half]
        T_new = U19 >> L
        L_new = U19 & ((1 << L) - 1)
        car = T_new - T
        c0 = car & 1
        u_idx = U19 + (1 << 19)

        # Count collisions of c0 under progressively richer projections of (U19, q):
        c_U19_all = count_key_collisions(u_idx, c0)
        # Drop just bit 0 of L_new (U19 >> 1):
        c_drop_L0 = count_key_collisions(u_idx >> 1, c0)
        # Drop bottom 2 bits of L_new (U19 >> 2):
        c_drop_L01 = count_key_collisions(u_idx >> 2, c0)
        # Keep ALL L_new + top 8 bits of T_new (drop bottom 4 bits of T_new):
        c_drop_Tlo4 = count_key_collisions(((T_new >> 4) << L) | L_new, c0)
        # Keep ALL U19 + q (all 7 bits of v):
        c_U19_q7 = count_key_collisions((u_idx << 7) | (q4 - 128), c0)
        # Keep ALL U19 + top 3 bits of v:
        c_U19_q3 = count_key_collisions((u_idx << 3) | ((q4 - 128) >> 4), c0)
        # Keep ALL U19 + low 3 bits of v:
        c_U19_ql3 = count_key_collisions((u_idx << 3) | ((q4 - 128) & 7), c0)
        # Check total 2^19 collisions of P19 -> U19 on ALL integers [-261093, 261123]:
        P_all = np.arange(-261093, 261124, dtype=np.int64)
        U_all = P_all + h[(P_all >> L) + half]
        pigeon_col = int(len(P_all) - len(np.unique(U_all)))

        key = f"P19_to_U19_L{L}_sh{sh}"
        report[key] = dict(
            pigeonhole_all_int_collisions=pigeon_col,
            col_c0_from_all_19b_U19=c_U19_all,
            col_c0_drop_L0=c_drop_L0,
            col_c0_drop_L01=c_drop_L01,
            col_c0_drop_T_lo4=c_drop_Tlo4,
            col_c0_U19_plus_v_hi3=c_U19_q3,
            col_c0_U19_plus_v_lo3=c_U19_ql3,
            col_c0_U19_plus_all_v7=c_U19_q7,
        )
        print(f"{key}:", json.dumps(report[key], indent=2), flush=True)

    # Also check D18 -> P18 (u[0] = P19 & 1 recoverability from P18 and q)!
    P18 = P19 >> 1
    p18_idx = P18 + (1 << 17)
    p0 = P19 & 1
    col_p0_from_P18 = count_key_collisions(p18_idx, p0)
    col_p0_from_P18_q3 = count_key_collisions((p18_idx << 3) | ((q4 - 128) & 7), p0)
    col_p0_from_P18_q5 = count_key_collisions((p18_idx << 5) | ((q4 - 128) & 31), p0)
    col_p0_from_P18_q7 = count_key_collisions((p18_idx << 7) | (q4 - 128), p0)
    report["D18_to_P18_u0_recover"] = dict(
        col_p0_from_P18_alone=col_p0_from_P18,
        col_p0_from_P18_v_lo3=col_p0_from_P18_q3,
        col_p0_from_P18_v_lo5=col_p0_from_P18_q5,
        col_p0_from_P18_all_v7=col_p0_from_P18_q7,
    )
    print("D18_to_P18_u0_recover:", json.dumps(report["D18_to_P18_u0_recover"], indent=2), flush=True)

    (HERE / "recover_collision_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Saved recover_collision_audit.json", flush=True)


if __name__ == "__main__":
    main()
