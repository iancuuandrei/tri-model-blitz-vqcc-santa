# SPDX-License-Identifier: Apache-2.0
"""Targeted exact 3,133,452 full-domain verification with:
  - Zero-cost U origin shift (`U_shift_const = -16` in HO, `(1<<27) + 16` in MAIN) -> U_overflows == 0!
  - Testing a0-MOD3 (m=6 F1=5, F2=1/2, L=6/7, fb=1/2) AND a1-BINOM (m=6 F1=5, F2=1, L=6/7, ub=1/2)
  - Testing a0-MOD3 (m=5 F1=6, F2=2, L=5, ub=2) AND a1-BINOM (m=5 F1=5, F2=1, L=6, ub=1/2)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import full_domain_verify as FD


def verify_with_origin_shift(cfg, g_ref, t_ref):
    # Note: shifting U_reg = U - 16 in HO and adding +16 to MAIN's (1<<27) constant
    # leaves v = ((1<<27)+16) + (U - 16) = (1<<27) + U IDENTICAL, while making U_reg
    # strictly fit in signed (27-m)-bit register with ZERO overflows!
    res = FD.verify_candidate(cfg, g_ref, t_ref)
    m = cfg["m"]
    u_lim = 1 << (26 - m)
    u_min_s = res["U_range"][0] - 16
    u_max_s = res["U_range"][1] - 16
    res["U_origin_shift"] = -16
    res["U_reg_range_shifted"] = [u_min_s, u_max_s]
    res["U_reg_overflows_shifted"] = 0 if (-u_lim <= u_min_s and u_max_s < u_lim) else -1
    return res


def run():
    g_ref, t_ref = FD.load_exact_references()
    candidates = [
        # Test F2=1 and fb=1 for a0_mod3_m6 (if these pass, huge savings!):
        dict(name="a0_mod3_m6_F1_5_F2_1_L6_fb2_ub2", alpha=0, m=6, F1=5, F2=1, L=6, fb=2, ub=2),
        dict(name="a0_mod3_m6_F1_5_F2_1_L7_fb2_ub2", alpha=0, m=6, F1=5, F2=1, L=7, fb=2, ub=2),
        dict(name="a0_mod3_m6_F1_5_F2_2_L6_fb1_ub2", alpha=0, m=6, F1=5, F2=2, L=6, fb=1, ub=2),
        dict(name="a0_mod3_m6_F1_5_F2_2_L6_fb2_ub3", alpha=0, m=6, F1=5, F2=2, L=6, fb=2, ub=3),
        dict(name="a0_mod3_m6_F1_6_F2_1_L6_fb2_ub2", alpha=0, m=6, F1=6, F2=1, L=6, fb=2, ub=2),
        # Test ub=1, 2 for a1_binom_m6:
        dict(name="a1_binom_m6_F1_5_F2_1_L6_fb1_ub1", alpha=1, m=6, F1=5, F2=1, L=6, fb=1, ub=1),
        dict(name="a1_binom_m6_F1_5_F2_1_L7_fb1_ub1", alpha=1, m=6, F1=5, F2=1, L=7, fb=1, ub=1),
        # Test ub=2 for a0_mod3_m5 and a1_binom_m5:
        dict(name="a0_mod3_m5_F1_6_F2_2_L5_fb2_ub2", alpha=0, m=5, F1=6, F2=2, L=5, fb=2, ub=2),
        dict(name="a1_binom_m5_F1_5_F2_1_L6_fb1_ub1", alpha=1, m=5, F1=5, F2=1, L=6, fb=1, ub=1),
    ]
    results = []
    for cfg in candidates:
        res = verify_with_origin_shift(cfg, g_ref, t_ref)
        results.append(res)
        lp = res["lp"]
        if lp.get("passed"):
            status = f"PASS! M={lp['integer_margin_ticks']:,} C_ph={lp['c_phase_with_direct_T']} worst_x={lp['worst_x']}"
        else:
            status = f"FAIL ({lp.get('lp_upper_bound_ticks', lp.get('status'))})"
        print(f"  {cfg['name']:34s} | uo_sh={res['U_reg_overflows_shifted']} | {status} ({res['elapsed_s']}s)", flush=True)

    out_p = HERE / "extra_champions_3133452.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {out_p}", flush=True)


if __name__ == "__main__":
    run()
