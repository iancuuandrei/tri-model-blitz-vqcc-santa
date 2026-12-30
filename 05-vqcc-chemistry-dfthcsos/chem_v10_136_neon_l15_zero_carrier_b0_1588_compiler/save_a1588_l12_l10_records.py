# SPDX-License-Identifier: Apache-2.0
"""Save verified KMBs + JSON receipts for A=1,588 L=12 & L=10 world records (both sign & strict)!"""
from __future__ import annotations

import time
import numpy as np

from guard136 import DIR_112, DIR_124, WORK_DIR, peak_rss_bytes, safe_dump_json
from engine47_v10 import compile_47_v10
from verify136 import verify_single_kmb


def main():
    t0 = time.monotonic()
    out_dir = WORK_DIR / "kmb_a1588_l12_l10"
    out_dir.mkdir(exist_ok=True)
    res = {}
    cases = [
        ("A1588_r12_L12", DIR_124 / "cases/A1588_J5_r12_L12_strict/pair.npz", 168.0, 166.0),
        ("A1588_r16_L10", DIR_124 / "cases/A1588_J5_r16_L10_strict/pair.npz", 175.0, 172.0),
        ("A1588_r16_L12", DIR_112 / "fixtures/A1588_m16_omit.npz", 205.0, 200.0),
        ("A1588_r20_L12", DIR_112 / "fixtures/A1588_m20_omit.npz", 223.0, 218.0),
    ]
    for name, path, b_st, b_sg in cases:
        p = np.load(path)
        x, y = p["prev"].astype(np.uint8), p["nxt"].astype(np.uint8)
        res[name] = {}
        for mode, bref in (("sign", b_sg), ("strict", b_st)):
            raw, meta, vm = compile_47_v10(x, y, mode=mode, use_t_hyperplane=True, n_gl11=1, seed=136)
            v = verify_single_kmb(raw, x, y, mode=vm, salt=f"136-1588-{name}-{mode}", repeats=16)
            kmb_p = out_dir / f"{name}_{mode}_exp{meta['expected_one_way']:.1f}.kmb"
            kmb_p.write_bytes(raw)
            print(
                f"[A1588 L12/L10 VERIFIED] {name:14s} {mode:6s}: #131={bref:5.1f} -> #136={meta['expected_one_way']:5.1f} "
                f"(delta={meta['expected_one_way']-bref:+5.1f}, T={meta['t_hyperplane']}, plan={meta['plan_name']}, "
                f"comp={meta['components']}, obs={v['observed_mean_one_way']:.5f}, mut={v['mutations_rejected']}, sha={v['sha256'][:12]})",
                flush=True,
            )
            res[name][mode] = dict(baseline_131=bref, kmb=kmb_p.name, meta=meta, verify=v)
    safe_dump_json(WORK_DIR / "a1588_l12_l10_results.json", res)
    print(f"DONE A=1,588 L12/L10 in {time.monotonic()-t0:.1f}s! peak_rss={peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
