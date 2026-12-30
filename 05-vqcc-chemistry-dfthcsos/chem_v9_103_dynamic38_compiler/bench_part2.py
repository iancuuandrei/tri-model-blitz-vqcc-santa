# SPDX-License-Identifier: Apache-2.0
"""Fast completion of Part 2 benchmarks (#100 B10, #60 B0/B1/B14, A=1219 & A=1340 cal)
with 64 shots/address native kickmix verification and RSS <= 100 MB.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")

from bench_targets import log_row, make_transition_table, record_rss
from compile_table import compile_47_combo, compile_dynamic_38

SHOTS = 64


def main():
    t0 = time.time()
    results: list[dict] = []
    out_kmb_dir = HERE / "verified_samples"
    out_kmb_dir.mkdir(parents=True, exist_ok=True)

    print("=== TARGET C (cont.): #100 B10 (r_m8=16) ===", flush=True)
    d100 = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra100_certify_gpu98_260m_allgreen\src\inputs\N1final.npz")
    aw100 = d100["angle_words"]
    nxt10 = aw100[:, 50:55].astype(np.int64)
    prv10 = aw100[:, 45:50].astype(np.int64)
    res10 = compile_dynamic_38(
        prv10, nxt10, carrier_mode=True, seed=1010, n_threads=2,
        beam_w=64, restarts=2, shots_per_address=SHOTS,
    )
    log_row("C #100 B10 38-carrier", res10, results)

    print("\n=== TARGET D: #60 ACTUAL TABLE (28/63/24, A = 1,840, H8 = 230) ===", flush=True)
    d60 = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v4apex_rtx5050_allgreen\submission_28_63_24_tight.npz")
    aw60 = d60["angle_words"]
    for k in (0, 1, 14):
        nxt = aw60[:, k * 5 : (k + 1) * 5].astype(np.int64)
        prv = np.zeros_like(nxt) if k == 0 else aw60[:, (k - 1) * 5 : k * 5].astype(np.int64)
        res = compile_dynamic_38(
            prv, nxt, carrier_mode=False, seed=6000 + k, n_threads=2,
            shots_per_address=SHOTS,
        )
        log_row(f"D #60 B{k:2d} 38-strict", res, results)
        if k == 0:
            (out_kmb_dir / "astra60_b0.kmb").write_bytes(res["kmb"])

    print("\n=== CALIBRATION: A = 1,219 (r=30, 25, 24) & A = 1,340 (4|7 exp-f207/f229) ===", flush=True)
    for r in (30, 25, 24):
        p, n = make_transition_table(1219, r, seed=12190 + r, carrier=True)
        res38 = compile_dynamic_38(
            p, n, carrier_mode=True, seed=12190 + r, n_threads=2,
            beam_w=64, restarts=2, d_target_hint=(18 if r == 30 else None),
            shots_per_address=SHOTS,
        )
        log_row(f"Cal A=1219 r={r:2d} 38-carrier", res38, results)
        if r == 24:
            res47 = compile_47_combo(p, n, carrier_mode=True, seed=12190 + r, beam_w=48, restarts=2, shots_per_address=SHOTS)
            log_row(f"Cal A=1219 r={r:2d} 47-carrier", res47, results)

    # Full 64-shot strict-XOR exp-f207/f229 samples at A=1,311 (n_enc=3) & A=1,340 (n_enc=5)
    for A, r in ((1311, 20), (1340, 20)):
        p, n = make_transition_table(A, r, seed=A * 10 + r, carrier=False)
        res47s = compile_47_combo(p, n, carrier_mode=False, seed=A * 10 + r, beam_w=48, restarts=2, shots_per_address=SHOTS)
        log_row(f"Cal A={A} r={r:2d} 47-strict", res47s, results)
        (out_kmb_dir / f"a{A}_r{r}_47_strict_combo.kmb").write_bytes(res47s["kmb"])

    out_p2 = HERE / "results_part2.json"
    out_p2.write_text(
        json.dumps(
            {
                "part2_peak_rss_mb": round(record_rss(), 1),
                "elapsed_s": round(time.time() - t0, 2),
                "benchmarks": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nPART 2 FAST DONE! {len(results)} circuits verified | Peak RSS = {record_rss():.1f} MB | Elapsed = {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
