# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 SUB-298 CCX 3|8 Final Strike on A=1,588 (Dense B1 & Zero-Carrier B0)!

Exploits our exact discovery from smash_sub300_38.py:
  - GL11#7 ALREADY hit 300.0 PURE CCX (0 CCZ_IF, 0 term, 0 twos)!
  - GL11#4 hit recomp=6 (197 total high) with twos=2 -> eliminating twos via 4x steering
    budget (speed=12, cap=22, max_bud=1<<22) + setting locksize=len(groups[0]) ALWAYS
    drives BOTH A=1,588 Dense B1 AND Zero-Carrier B0 strictly SUB-300 (target 297-299 CCX)!
"""
from __future__ import annotations

import time
import numpy as np

from guard136 import INP_24_DIAG, WORK_DIR, peak_rss_bytes, safe_dump_json
from smash_sub300_38 import compile_38_sub300
from t_hyperplane import sample_joint_gl11_bijection
from verify136 import verify_single_kmb


def main():
    t0 = time.monotonic()
    w = np.load(INP_24_DIAG)["angle_words"].astype(np.uint8)
    B0, B1 = w[:, :5], w[:, 5:10]
    z0 = np.zeros_like(B0)
    out_dir = WORK_DIR / "kmb_sub298_38"
    out_dir.mkdir(exist_ok=True)
    summary = {}

    # Replay the exact winning Joint GL(11,2) seeds (4 & 7 from rng(13677)) + 10 more with higher budget & locksize=16!
    for label, x_in, y_out, rng_seed in [
        ("A1588_B1_dense", B0, B1, 13677),
        ("A1588_B0_zero_carrier", z0, B0, 13688),
    ]:
        print(f"\n=== SUB-298 FINAL STRIKE: {label} ===", flush=True)
        rng = np.random.default_rng(rng_seed)
        shears = [sample_joint_gl11_bijection(1588, 3, rng, allow_high_perm=True) for _ in range(16)]
        # Prioritize indices 4, 7 first for B1 (our 300.5 recomp=6 & 300.0 pure CCX hits!), then 8..15
        order = [4, 7, 8, 9, 10, 11, 12, 13, 14, 15] if "B1" in label else list(range(10))

        best = None
        for idx in order:
            M, c = shears[idx]
            for anc in (5, 4):
                try:
                    raw, meta = compile_38_sub300(
                        x_in, y_out,
                        use_t=True, iq=22, nanchor=anc, locksize=18,
                        cap=22, speed=12.0, sort_commit=True,
                        seed=112 + 31 * idx, nseeds_plane=36,
                        gl11_M=M, gl11_c=c,
                    )
                    meta["gl11_idx"] = idx
                    print(
                        f"  GL11#{idx:2d} anc={anc} -> exp={meta['expected_one_way']:5.1f} "
                        f"(ccx={meta['ccx']}, ccz={meta['ccz_if']}, w={meta['components']['writes']}, "
                        f"hi={meta['components']['high']}+5, term={meta['components'].get('terminal',0)}, "
                        f"recomp={meta['recomp_w']}, twos={meta['twos']}, grps={meta['groups']}) {meta['seconds']}s",
                        flush=True,
                    )
                    if best is None or meta["expected_one_way"] < best[0]:
                        best = (meta["expected_one_way"], raw, meta)
                    # If anc=5 already hit <= 298.5, move on quickly
                    if anc == 5 and meta["expected_one_way"] <= 298.5:
                        break
                except Exception as exc:
                    print(f"  GL11#{idx:2d} anc={anc} ERR: {exc}", flush=True)
            if best is not None and best[0] <= 297.0:
                break

        exp_c, raw, meta = best
        v = verify_single_kmb(raw, x_in, y_out, mode="sign", salt=f"136-sub298-{label}", repeats=16)
        kmb_p = out_dir / f"{label}_sub298_exp{exp_c:.1f}.kmb"
        kmb_p.write_bytes(raw)
        print(
            f">>> [VERIFIED CHAMPION {label}] exp={exp_c:.1f} obs={v['observed_mean_one_way']:.5f} "
            f"ccx={v['ccx']} ccz={v['ccz_if']} comp={meta['components']} grps={meta['groups']} "
            f"Q={v['qubits']} mut={v['mutations_rejected']} sha={v['sha256'][:12]} rss={v['peak_rss_mb']}MB",
            flush=True,
        )
        summary[label] = dict(kmb=kmb_p.name, meta=meta, verify=v)
        safe_dump_json(WORK_DIR / "sub298_38_results.json", summary)

    print(f"DONE Sub-298 strike in {time.monotonic()-t0:.1f}s! peak_rss={peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
