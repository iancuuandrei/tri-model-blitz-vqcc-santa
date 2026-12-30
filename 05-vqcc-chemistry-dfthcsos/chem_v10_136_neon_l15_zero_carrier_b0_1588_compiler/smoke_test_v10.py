# SPDX-License-Identifier: Apache-2.0
"""Quick smoke test for V10-TITAN #136 Exact Quadratic T-Hyperplane Lift in 4|7 and 3|8."""
from __future__ import annotations

import numpy as np

from guard136 import DIR_112, DIR_124, INP_24_DIAG, peak_rss_bytes
from engine38_v10 import compile_38_v10
from engine47_v10 import compile_47_v10
from verify136 import verify_single_kmb


def main():
    # 1) A=1588 followers with Exact Quadratic T-Hyperplane Lift!
    for name, path, prev_best in [
        ("A1588_r12_L12", DIR_124 / "cases/A1588_J5_r12_L12_strict/pair.npz", 166.0),
        ("A1588_r16_L10", DIR_124 / "cases/A1588_J5_r16_L10_strict/pair.npz", 172.0),
        ("A1588_r16_L12", DIR_112 / "fixtures/A1588_m16_omit.npz", 200.0),
        ("A1588_r20_L12", DIR_112 / "fixtures/A1588_m20_omit.npz", 218.0),
    ]:
        p = np.load(path)
        x, y = p["prev"].astype("u1"), p["nxt"].astype("u1")
        raw, meta, vmode = compile_47_v10(x, y, mode="sign", n_gl11=1, seed=136)
        v = verify_single_kmb(raw, x, y, mode=vmode, salt=f"smoke-{name}", repeats=16)
        print(
            f"[4|7 v10 VERIFIED] {name:14s}: #131={prev_best:5.1f} -> #136={meta['expected_one_way']:5.1f} "
            f"(delta={meta['expected_one_way']-prev_best:+5.1f}, T={meta['t_hyperplane']}, "
            f"plan={meta['plan_name']}, comp={meta['components']}, obs={v['observed_mean_one_way']:.4f}, "
            f"mut={v['mutations_rejected']})",
            flush=True,
        )

    # 2) A=1588 Zero-Carrier B0 in 3|8 with Exact Quadratic T-Hyperplane Lift!
    w = np.load(INP_24_DIAG)["angle_words"].astype(np.uint8)
    B0 = w[:, :5]
    z0 = np.zeros_like(B0)
    raw, meta, vmode = compile_38_v10(
        z0, B0, mode="sign_high", use_t_hyperplane=True,
        nanchor=4, seed=136, speed=4.0, cap=20, locksize=12, trace=True,
    )
    v = verify_single_kmb(raw, z0, B0, mode=vmode, salt="smoke-B0-1588", repeats=16)
    print(
        f"[3|8 v10 B0 VERIFIED] A1588_B0: #131_strict=341.5/#131_sign=301.0 -> #136={meta['expected_one_way']:5.1f} "
        f"(T={meta['t_hyperplane']}, comp={meta['components']}, ccx={v['ccx']}, ccz={v['ccz_if']}, "
        f"obs={v['observed_mean_one_way']:.4f}, mut={v['mutations_rejected']}) rss={peak_rss_bytes()/1e6:.1f}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
