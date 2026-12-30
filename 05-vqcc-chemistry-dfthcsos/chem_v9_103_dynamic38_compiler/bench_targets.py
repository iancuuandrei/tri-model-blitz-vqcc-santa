# SPDX-License-Identifier: Apache-2.0
"""V9-TITAN Comprehensive Benchmark & Dual Verification Suite (`#103`).

Emits real Kickmix v2 (.kmb) Q <= 128 circuits and verifies EVERY circuit with:
  1. Exhaustive bit-sliced symbolic prover (forward + reverse + arbitrary-z
     in strict-XOR mode + 23/23 negative mutations).
  2. Official native Windows kickmix.Simulator bidirectional check across
     ALL A addresses x 64 shots (in 12-shot chunks to keep RSS <= 250 MB).

Targets:
  - Target A1: A = 1,501 (H8 = 188, 15/95/29) for r = 30, 25, 24, 20, 16
  - Target A2: A = 1,588 (H8 = 199, 24/63/24) for r = 30, 25, 24, 20, 16
  - Target B/Cal: A = 1,219 (r = 30, 25, 24) & A = 1,311 / 1,340 (4|7 exp-f207/f229)
  - Target C: #100 actual transitions (11/127/37, A = 1,473, B0, B1, B2, B4, B10)
  - Target D: #60 actual transitions (28/63/24, A = 1,840, B0, B1, B14)
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")

from compile_table import compile_47_combo, compile_dynamic_38
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

PROC = psutil.Process(os.getpid())
PEAK_RSS_MB = 0.0


def record_rss() -> float:
    global PEAK_RSS_MB
    rss = PROC.memory_info().rss / (1024 * 1024)
    if rss > PEAK_RSS_MB:
        PEAK_RSS_MB = rss
    return rss


def make_transition_table(
    A: int,
    r: int,
    *,
    seed: int = 103,
    carrier: bool = False,
    low_rank_pure_high: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic A x 5 (7-bit) transition (prev, next) of active rank r.

    If `low_rank_pure_high` is True, sets l=0 pure-high slices to lie in the
    span of the mixed bank space (modeling structured low-bank-rank tables
    where dim(R_all) <= 7*r). Otherwise all A x r bits are i.i.d. uniform random.
    """
    rng = np.random.default_rng(seed)
    prev = np.zeros((A, 5), dtype=np.int64)
    nxt = np.zeros((A, 5), dtype=np.int64)
    bits_all = rng.integers(0, 2, size=(A, r), dtype=np.int64)
    if low_rank_pure_high:
        # Set l=0 slice to XOR of l=1 and l=2 slices -> pure-high lies strictly in Mix8 span!
        H8 = (A + 7) // 8
        for h in range(H8):
            a0 = 8 * h
            if a0 + 2 < A:
                bits_all[a0] = bits_all[a0 + 1] ^ bits_all[a0 + 2]
    D30 = np.zeros((A, 30), dtype=np.int64)
    D30[:, :r] = bits_all
    for j in range(5):
        val = np.zeros(A, dtype=np.int64)
        for b in range(6):
            val |= D30[:, j * 6 + b] << b
        val |= ((val >> 5) & 1) << 6  # bit6 == bit5 -> d65 == 0
        nxt[:, j] = val
    if carrier:
        H16 = (A + 15) // 16
        for j in range(5):
            g = rng.integers(0, 2, size=H16, dtype=np.int64)
            g_a = np.repeat(g, 16)[:A]
            prev[:, j] |= g_a << 6
            nxt[:, j] ^= g_a << 6
    return prev, nxt


def strip_kmb(res: dict) -> dict:
    return {k: v for k, v in res.items() if k != "kmb"}


def log_row(label: str, res: dict, results: list[dict]):
    rss = record_rss()
    v = res["verify"]
    row = strip_kmb(res)
    row["label"] = label
    row["rss_mb"] = round(rss, 1)
    results.append(row)
    print(
        f"{label:34s} | {res['engine']:12s} {res['mode']:10s} | "
        f"CCX={res['ccx']:3d} (hi={res['hi_ccx']:3d}, flr={str(res.get('hi_floor','-')):>3s}, "
        f"W={res['W_pairs']:3d}, 2a={res.get('n_2and',0):3d}, sc={res.get('n_scaff',0):2d}, "
        f"enc={res.get('n_enc_lo',0)}/{res.get('terminal_kept_enc',0)}, trm={res.get('n_term_extra',0)}) | "
        f"nq={res['nq']:3d} km={v['kickmix_pass']}({v['kickmix_shots_per_dir']}) "
        f"mut={v['mutations_rejected']}/{v['mutations_total']} | "
        f"t={res['elapsed_s']:5.1f}s RSS={rss:5.1f}MB",
        flush=True,
    )
    gc.collect()


def shape_metrics(R: int, B: int, C: int, N: int = 76, chi: int = 10, beta: int = 7) -> dict:
    m = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=chi, beta=beta)
    T_nl = m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations()
    oq = m.outer_state_prep_qubit_cost()
    iq = m.inner_state_prep_qubit_cost()
    Q_tot = oq["persistent"] + iq["persistent"] + 35 + max(oq["temporary"], iq["temporary"], 82)
    return {
        "shape": f"{R}/{B}/{C}",
        "A": N + R * B,
        "H8": (N + R * B + 7) // 8,
        "H16": (N + R * B + 15) // 16,
        "T_nonloader": T_nl,
        "Q_total": Q_tot,
    }


def main():
    t_start = time.time()
    results: list[dict] = []
    out_kmb_dir = HERE / "verified_samples"
    out_kmb_dir.mkdir(parents=True, exist_ok=True)
    SHOTS = 64  # Full official SHOTS_PER_ADDRESS = 64 (in 12-shot chunks!)

    print("=== TARGET A1: A = 1,501 (H8 = 188, 15/95/29) ===", flush=True)
    for r in (30, 25, 24, 20, 16):
        for cm, tag in ((True, "carrier"), (False, "strict")):
            p, n = make_transition_table(1501, r, seed=15010 + r, carrier=cm, low_rank_pure_high=False)
            res = compile_dynamic_38(p, n, carrier_mode=cm, seed=15010 + r, n_threads=2, shots_per_address=SHOTS)
            log_row(f"A1 A=1501 r={r:2d} rand {tag}", res, results)
            if r == 30:
                (out_kmb_dir / f"a1501_r30_{tag}.kmb").write_bytes(res["kmb"])
        if r in (24, 20, 16):
            p, n = make_transition_table(1501, r, seed=15010 + r, carrier=True, low_rank_pure_high=True)
            res = compile_dynamic_38(p, n, carrier_mode=True, seed=15010 + r, n_threads=2, shots_per_address=SHOTS)
            log_row(f"A1 A=1501 r={r:2d} lowrk carrier", res, results)

    print("\n=== TARGET A2: A = 1,588 (H8 = 199, 24/63/24) ===", flush=True)
    for r in (30, 25, 24, 20, 16):
        for cm, tag in ((True, "carrier"), (False, "strict")):
            p, n = make_transition_table(1588, r, seed=15880 + r, carrier=cm, low_rank_pure_high=False)
            res = compile_dynamic_38(p, n, carrier_mode=cm, seed=15880 + r, n_threads=2, shots_per_address=SHOTS)
            log_row(f"A2 A=1588 r={r:2d} rand {tag}", res, results)
            if r == 30:
                (out_kmb_dir / f"a1588_r30_{tag}.kmb").write_bytes(res["kmb"])
        if r in (24, 20, 16):
            p, n = make_transition_table(1588, r, seed=15880 + r, carrier=True, low_rank_pure_high=True)
            res = compile_dynamic_38(p, n, carrier_mode=True, seed=15880 + r, n_threads=2, shots_per_address=SHOTS)
            log_row(f"A2 A=1588 r={r:2d} lowrk carrier", res, results)

    print("\n=== TARGET C: #100 ACTUAL TABLE (11/127/37, A = 1,473, H8 = 185) ===", flush=True)
    d100 = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra100_certify_gpu98_260m_allgreen\src\inputs\N1final.npz")
    aw100 = d100["angle_words"]
    for k in (0, 1, 2, 4, 10):
        nxt = aw100[:, k * 5 : (k + 1) * 5].astype(np.int64)
        prv = np.zeros_like(nxt) if k == 0 else aw100[:, (k - 1) * 5 : k * 5].astype(np.int64)
        # Test Dynamic-Cut 3|8 on B0, B1, B2 (and also check d_target_hint=20 on B1!)
        if k in (0, 1, 2):
            res = compile_dynamic_38(
                prv, nxt, carrier_mode=True, seed=1000 + k, n_threads=2,
                d_target_hint=(20 if k == 1 else 18), beam_w=160, restarts=6,
                shots_per_address=SHOTS,
            )
            log_row(f"C #100 B{k:2d} 38-carrier", res, results)
            (out_kmb_dir / f"astra100_b{k}.kmb").write_bytes(res["kmb"])
        else:
            # Test Dynamic-Cut 3|8 on follower batches B4 (r_m8=27) and B10 (r_m8=16)
            res = compile_dynamic_38(
                prv, nxt, carrier_mode=True, seed=1000 + k, n_threads=2,
                shots_per_address=SHOTS,
            )
            log_row(f"C #100 B{k:2d} 38-carrier", res, results)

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

    print("\n=== CALIBRATION: A = 1,219 & 4|7 exp-f207/f229 (A = 1,311 / 1,340) ===", flush=True)
    for r in (30, 25, 24):
        p, n = make_transition_table(1219, r, seed=12190 + r, carrier=True)
        res38 = compile_dynamic_38(p, n, carrier_mode=True, seed=12190 + r, n_threads=2, shots_per_address=SHOTS)
        log_row(f"Cal A=1219 r={r:2d} 38-carrier", res38, results)
        if r == 24:
            res47 = compile_47_combo(p, n, carrier_mode=True, seed=12190 + r, beam_w=48, restarts=2, shots_per_address=SHOTS)
            log_row(f"Cal A=1219 r={r:2d} 47-carrier", res47, results)
    for A in (1311, 1340):
        for r in (24, 20, 15):
            for cm, tag in ((False, "strict"), (True, "carrier")):
                p, n = make_transition_table(A, r, seed=A * 10 + r, carrier=cm)
                res47 = compile_47_combo(p, n, carrier_mode=cm, seed=A * 10 + r, beam_w=48, restarts=2, shots_per_address=SHOTS)
                log_row(f"Cal A={A} r={r:2d} 47-{tag}", res47, results)
                if A == 1340 and r == 20 and not cm:
                    (out_kmb_dir / "a1340_r20_47_strict_combo.kmb").write_bytes(res47["kmb"])

    # Compute exact SpinFreeData_V1 shape table
    shapes = {
        "9_127_45": shape_metrics(9, 127, 45),
        "11_127_37": shape_metrics(11, 127, 37),
        "15_95_29": shape_metrics(15, 95, 29),
        "24_63_24": shape_metrics(24, 63, 24),
        "28_63_24": shape_metrics(28, 63, 24),
    }

    payload = {
        "compiler": "V9-TITAN Clean-Room Dynamic-Cut 3|8 + 4|7 exp-f207/f229 Combo-HMR (#103)",
        "shots_per_address": SHOTS,
        "peak_rss_mb": round(PEAK_RSS_MB, 1),
        "total_elapsed_s": round(time.time() - t_start, 2),
        "shapes": shapes,
        "benchmarks": results,
    }
    out_json = HERE / "results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDONE! {len(results)} circuits emitted & verified | Peak RSS = {PEAK_RSS_MB:.1f} MB | Elapsed = {payload['total_elapsed_s']}s | Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
