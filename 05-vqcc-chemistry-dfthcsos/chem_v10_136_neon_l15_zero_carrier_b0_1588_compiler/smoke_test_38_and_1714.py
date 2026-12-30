# SPDX-License-Identifier: Apache-2.0
"""Quick test of 3|8 T-Hyperplane Lift on A=1,588 Zero-Carrier B0 & B1 + A=1,714 Zero-Carrier B0."""
from __future__ import annotations

import numpy as np

from guard136 import DIR_124, INP_24_DIAG, peak_rss_bytes
from engine38_v10 import compile_38_v10
from engine47_v10 import compile_47_v10
from verify136 import verify_single_kmb


def main():
    # 1) A=1,588 Zero-Carrier B0 (0 -> B0 -> 0) and B1 (B0 -> B1 -> B0) in 3|8 with Exact Quadratic T-Hyperplane!
    w = np.load(INP_24_DIAG)["angle_words"].astype(np.uint8)
    B0 = w[:, :5]
    B1 = w[:, 5:10]
    z0 = np.zeros_like(B0)

    for label, x_in, y_out in [("A1588_B0_zero_carrier", z0, B0), ("A1588_B1_dense", B0, B1)]:
        for nanc in (4, 3, 2):
            try:
                raw, meta, vmode = compile_38_v10(
                    x_in, y_out, mode="sign_high", use_t_hyperplane=True,
                    nanchor=nanc, seed=136, speed=4.0, cap=20, locksize=12, trace=True,
                )
                v = verify_single_kmb(raw, x_in, y_out, mode=vmode, salt=f"t38-{label}-a{nanc}", repeats=16)
                print(
                    f"[3|8 T-LIFT VERIFIED] {label:22s} nanc={nanc}: exp={meta['expected_one_way']:5.1f} "
                    f"(T={meta['t_hyperplane']}, H_eff={meta['H_eff']}, comp={meta['components']}, "
                    f"ccx={v['ccx']}, ccz={v['ccz_if']}, twos={meta['two_ands']}, "
                    f"obs={v['observed_mean_one_way']:.4f}, mut={v['mutations_rejected']}) {meta['seconds']}s rss={peak_rss_bytes()/1e6:.1f}MB",
                    flush=True,
                )
            except Exception as exc:
                print(f"[3|8 T-LIFT] {label} nanc={nanc} err: {type(exc).__name__}: {exc}", flush=True)

    # 2) A=1,714 Zero-Carrier B0 (r30 L15) in 4|7 with Exact Quadratic T-Hyperplane!
    p17 = np.load(DIR_124 / "cases/A1714_J5_r30_L15_sign/pair.npz")
    # Note: make a true zero-carrier B0 (x_in = 0, y_out = p17['nxt'] which satisfies b6==b5!)
    y17 = p17["nxt"].astype(np.uint8)
    z17 = np.zeros_like(y17)
    raw17, meta17, vm17 = compile_47_v10(z17, y17, mode="sign", use_t_hyperplane=True, n_gl11=1, seed=136)
    v17 = verify_single_kmb(raw17, z17, y17, mode=vm17, salt="t47-A1714-B0", repeats=16)
    print(
        f"[4|7 T-LIFT VERIFIED] A1714_B0_zero_carrier: #131_strict=397.5/#131_sign=376.0 -> #136={meta17['expected_one_way']:5.1f} "
        f"(T={meta17['t_hyperplane']}, plan={meta17['plan_name']}, comp={meta17['components']}, "
        f"obs={v17['observed_mean_one_way']:.4f}, mut={v17['mutations_rejected']}) rss={peak_rss_bytes()/1e6:.1f}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
