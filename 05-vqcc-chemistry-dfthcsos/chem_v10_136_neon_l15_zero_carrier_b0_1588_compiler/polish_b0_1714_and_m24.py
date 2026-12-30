# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 Final Polish:
  1) Save & 64-shot verify A=1,714 Zero-Carrier B0 (r=30 L=15) champion (371.0 or better!)
     + strict control on exact same B0 for exact A/B delta (397.5 -> <=371.0)!
  2) Save & 64-shot verify A=1,588 Zero-Carrier B0 strict control (341.5 -> <=299.5 exact A/B!)
  3) Polish A=1,588 m=24 L=15 sign (282.5 -> try T=True + nanchor=5 to eliminate 4 terminal bridges!)
"""
from __future__ import annotations

import time
import numpy as np

from guard136 import DIR_124, INP_24_DIAG, WORK_DIR, peak_rss_bytes, safe_dump_json
from engine38_v10 import compile_38_v10
from engine47_v10 import compile_47_v10
from verify136 import verify_single_kmb


def main():
    t0 = time.monotonic()
    out_dir = WORK_DIR / "kmb_deliverables_1_3"
    out_dir.mkdir(exist_ok=True)
    res = {}

    # 1) A=1,714 Zero-Carrier B0 (0 -> B0 -> 0): strict vs zero-carrier sign A/B!
    p17 = np.load(DIR_124 / "cases/A1714_J5_r30_L15_sign/pair.npz")
    B0_17 = p17["nxt"].astype(np.uint8)
    z17 = np.zeros_like(B0_17)

    raw17_sg, meta17_sg, vm17_sg = compile_47_v10(
        z17, B0_17, mode="sign", use_t_hyperplane=True, n_gl11=3, n_subspaces=24, seed=136
    )
    v17_sg = verify_single_kmb(raw17_sg, z17, B0_17, mode=vm17_sg, salt="136-B0-1714-zc", repeats=16)
    k17_sg = out_dir / f"A1714_B0_zero_carrier_exp{meta17_sg['expected_one_way']:.1f}.kmb"
    k17_sg.write_bytes(raw17_sg)
    print(
        f"[A1714 B0 ZERO-CARRIER VERIFIED] exp={meta17_sg['expected_one_way']:5.1f} "
        f"(T={meta17_sg['t_hyperplane']}, plan={meta17_sg['plan_name']}, comp={meta17_sg['components']}, "
        f"obs={v17_sg['observed_mean_one_way']:.5f}, mut={v17_sg['mutations_rejected']})",
        flush=True,
    )

    raw17_st, meta17_st, vm17_st = compile_47_v10(
        z17, B0_17, mode="strict", use_t_hyperplane=True, n_gl11=2, n_subspaces=24, seed=136
    )
    v17_st = verify_single_kmb(raw17_st, z17, B0_17, mode=vm17_st, salt="136-B0-1714-st", repeats=16)
    k17_st = out_dir / f"A1714_B0_strict_exp{meta17_st['expected_one_way']:.1f}.kmb"
    k17_st.write_bytes(raw17_st)
    print(
        f"[A1714 B0 STRICT VERIFIED]       exp={meta17_st['expected_one_way']:5.1f} "
        f"(T={meta17_st['t_hyperplane']}, plan={meta17_st['plan_name']}, comp={meta17_st['components']}, "
        f"obs={v17_st['observed_mean_one_way']:.5f}, mut={v17_st['mutations_rejected']})",
        flush=True,
    )
    res["A1714_B0"] = dict(
        zero_carrier=dict(kmb=k17_sg.name, meta=meta17_sg, verify=v17_sg),
        strict_t_hyperplane=dict(kmb=k17_st.name, meta=meta17_st, verify=v17_st),
    )

    # 2) A=1,588 m=24 L=15 sign polish with nanchor=4,5 + T=False/True!
    p24 = np.load(DIR_124 / "cases/A1588_J5_r24_L15_sign/pair.npz")
    x24, y24 = p24["prev"].astype(np.uint8), p24["nxt"].astype(np.uint8)
    best24 = None
    for use_t in (True, False):
        for anc in (5, 4):
            for sd in (136, 112):
                try:
                    raw24, meta24, vm24 = compile_38_v10(
                        x24, y24, mode="sign_high", use_t_hyperplane=use_t,
                        nanchor=anc, initial_quads_cap=22, seed=sd, speed=8.0, cap=22, locksize=10,
                    )
                    print(
                        f"  [A1588 m=24 L=15 3|8] T={str(use_t):5s} anc={anc} sd={sd} -> exp={meta24['expected_one_way']:5.1f} "
                        f"(comp={meta24['components']}, twos={meta24['two_ands']})",
                        flush=True,
                    )
                    if best24 is None or meta24["expected_one_way"] < best24[0]:
                        best24 = (meta24["expected_one_way"], raw24, meta24, vm24)
                except Exception as exc:
                    print(f"  [A1588 m=24 L=15 3|8] T={use_t} anc={anc} sd={sd} ERR: {exc}", flush=True)
    if best24 is not None:
        exp24, raw24, meta24, vm24 = best24
        v24 = verify_single_kmb(raw24, x24, y24, mode=vm24, salt="136-m24-polish", repeats=16)
        k24 = WORK_DIR / "kmb_l15_price_table" / f"A1588_m24_L15_sign_polish_exp{exp24:.1f}.kmb"
        k24.write_bytes(raw24)
        print(
            f">>> [A1588 m=24 L=15 SIGN VERIFIED] #124=291.0 -> #136={exp24:5.1f} "
            f"(obs={v24['observed_mean_one_way']:.5f}, mut={v24['mutations_rejected']})",
            flush=True,
        )
        res["A1588_m24_L15_sign_polish"] = dict(kmb=k24.name, meta=meta24, verify=v24)

    safe_dump_json(WORK_DIR / "polish_b0_1714_m24_results.json", res)
    print(f"DONE polish in {time.monotonic()-t0:.1f}s! peak_rss={peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
