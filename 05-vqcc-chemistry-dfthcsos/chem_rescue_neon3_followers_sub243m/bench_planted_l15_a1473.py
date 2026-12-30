# SPDX-License-Identifier: Apache-2.0
"""Verify exact #143/#136 compiler CCX pricing on A=1,473 (and A=1,408) for:
  - Non-planted L15_m16 (car5_quad) vs Planted Pure-High L15_m16 (car5_quad, #136)
  - L14_m16, L13_m16, L12_m16, L15_m18, L15_m20, L15_m22
with 64-shot bidirectional native Kickmix verification! CPU-only, <= 240 MB RSS.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "-1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np

from compiler_shim import HERE, install_readonly_guard143

install_readonly_guard143(max_rss_bytes=240_000_000)
from guard143 import peak_rss_bytes
from v10_mega_compile_v143 import compile_best_v143_loader, inspect_batch_structure
from verify143 import verify_single_kmb

G16 = [
    0x091408FEE18E91B818E3F3E8,
    0x15D5246F1AA370047292DDF8,
    0x00C3D5E1DD5F1DA363F79E7E,
    0x1D657DDFF1A1977E5D02EB16,
    0x129EE798A204DB88FC6DBB84,
]


def make_car5_planted_l15_pair(A: int, m: int, planted_prev: bool, seed: int = 143):
    """Build a synthetic car5_quad pair (prev, nxt) with exact rank m, L=15, and optional pure-high planted P*prev=H(h)."""
    rng = np.random.default_rng(seed)
    n_banks = (A + 15) // 16
    high = np.array([sum(((g >> h) & 1) << i for i, g in enumerate(G16)) for h in range(n_banks)])
    c_bank = high[np.arange(A) >> 4]
    g_bits = ((c_bank[:, None] >> np.arange(5)[None, :]) & 1).astype(np.uint8)

    # 30-bit payload: first `m` bits are arbitrary (a, bit); remaining `30-m` bits are bank-only H(h)!
    r_hi = 30 - m
    prev_30 = rng.integers(0, 2, (A, 30), dtype=np.uint8)
    delta_30 = rng.integers(0, 2, (A, 30), dtype=np.uint8)
    H_delta = rng.integers(0, 2, (n_banks, r_hi), dtype=np.uint8)
    delta_30[:, m:] = H_delta[np.arange(A) >> 4]
    if planted_prev:
        H_prev = rng.integers(0, 2, (n_banks, r_hi), dtype=np.uint8)
        prev_30[:, m:] = H_prev[np.arange(A) >> 4]
    nxt_30 = prev_30 ^ delta_30

    def _to_phys7(bits30):
        x6 = (bits30.reshape(A, 5, 6) * (1 << np.arange(6, dtype=np.uint8))).sum(axis=2).astype(np.uint8)
        b6 = ((x6 >> 5) & 1) ^ g_bits
        return (x6 | (b6 << 6)).astype(np.uint8)

    return _to_phys7(prev_30), _to_phys7(nxt_30)


def main():
    results = []
    cases = [
        ("A1473_L15_m16_unplanted", 1473, 16, False),
        ("A1473_L15_m16_planted",   1473, 16, True),
        ("A1473_L15_m17_unplanted", 1473, 17, False),
        ("A1473_L15_m18_unplanted", 1473, 18, False),
        ("A1473_L15_m18_planted",   1473, 18, True),
        ("A1473_L15_m20_planted",   1473, 20, True),
        ("A1473_L15_m22_unplanted", 1473, 22, False),
        ("A1473_L15_m23_unplanted", 1473, 23, False),
        ("A1408_L15_m16_planted",   1408, 16, True),
    ]
    for name, A, m, planted in cases:
        t0 = time.monotonic()
        prev, nxt = make_car5_planted_l15_pair(A, m, planted, seed=143 + m)
        info = inspect_batch_structure(prev, nxt)
        raw_kmb, meta, vmode, _ = compile_best_v143_loader(prev, nxt, mode="auto", seed=143, fast=False)
        zrels = meta.get("zero_rels") if vmode == "zero_mask" else None
        vr = verify_single_kmb(raw_kmb, prev, nxt, mode=vmode, zero_rels=zrels, salt=f"pl-{name}", repeats=16)
        assert vr["verified"] and vr["qubits"] <= 128 and vr["z_pow"] == 0
        rss_mb = peak_rss_bytes() / 1e6
        row = dict(
            name=name, A=A, m=info["m"], L=info["L"],
            n_planted_high=info["n_planted_high"],
            carrier_family=info["carrier_family"],
            exp=float(meta["expected_one_way"]),
            ccx=int(meta["ccx"]),
            ccz_if=int(meta.get("ccz_if", 0)),
            obs=float(vr["observed_mean_one_way"]),
            qubits=int(vr["qubits"]),
            z_pow=int(vr["z_pow"]),
            mutations_rejected=int(vr["mutations_rejected"]),
            engine=str(meta.get("engine", "")),
            plan=str(meta.get("plan_name", "")),
            elapsed_s=round(time.monotonic() - t0, 2),
            rss_mb=round(rss_mb, 2),
        )
        results.append(row)
        print(
            f"[{name}] m={row['m']} L={row['L']} n_ph={row['n_planted_high']} | "
            f"exp={row['exp']:.1f} (ccx={row['ccx']}+ccz={row['ccz_if']}) obs={row['obs']:.4f} "
            f"Q={row['qubits']} mut={row['mutations_rejected']} eng={row['engine']}:{row['plan']} "
            f"t={row['elapsed_s']}s rss={row['rss_mb']}MB",
            flush=True,
        )
    out_p = HERE / "planted_l15_prices.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
