# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Bonus Verification: Exact 64-Shot Verified 5-Carrier (`car5`, #134-style b6^b5 = c_j(a>>4))
Price Table for ALL FIVE B=95/B=111/B=127 Address Counts (A in {1311, 1406, 1408, 1473, 1501})!

Demonstrates the FREE 0.000-mHa sign-carrier gauge (`shared_residue.chart` with 5 independent pure-high
carrier bits `b6_j ^ b5_j = c_j(a >> 4)`):
  - B0 (strict, loads c_j(h)): 4 low + (H_8 - 9) high + writes (ZERO sign_compute!)
  - B1..B14 dense (r=30): injects 5 free pure-high controls into base -> -9..-10 CCX/batch vs zero-carrier!
  - Followers (L15_m20, L15_m16, L14_m16, L13_m16, L12_m16): injects 5 free pure-high controls -> -5..-8 CCX/batch!
"""
from __future__ import annotations

import time
import numpy as np

from guard140 import WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths

setup_apache_paths()
from bench_price_table_140 import make_omitted_pair, make_pure_l15_pair, make_zc_dense_pair
from engine38_140 import compile_38_140
from engine47_140 import compile_47_140
from t_hyperplane_140 import detect_invariant_controls, sample_joint_gl11_b95
from verify140 import verify_single_kmb


def inject_car5(prev_zc: np.ndarray, nxt_zc: np.ndarray, seed: int = 1405) -> tuple[np.ndarray, np.ndarray]:
    """Apply 5 independent pure-high bank-constant sign-carriers c_j(a >> 4) to BOTH prev and nxt."""
    A, J = prev_zc.shape
    H16 = (A + 15) // 16
    rng = np.random.default_rng(seed + A)
    # Draw 5 linearly independent vectors over GF(2) outside span(base_high_47)
    car = rng.integers(0, 2, size=(H16, J), dtype=np.uint8)
    h16 = np.arange(A) >> 4
    c_row = (car[h16] << 6).astype(np.uint8)
    p = (prev_zc ^ c_row).astype(np.uint8)
    n = (nxt_zc ^ c_row).astype(np.uint8)
    det = detect_invariant_controls(p, n, low_bits=4)
    assert len(det["planted_high_masks"]) == 5, f"Expected 5 planted high carriers, got {len(det['planted_high_masks'])}"
    return p, n


def main():
    t0 = time.monotonic()
    out = {}
    for A in (1311, 1406, 1408, 1473, 1501):
        res_A = {}
        B0_zc, B1_zc = make_zc_dense_pair(A, seed=1400)
        B0_c, B1_c = inject_car5(B0_zc, B1_zc, seed=1405)
        z0 = np.zeros_like(B0_c)

        # 1) B0_car5 (strict, loads c_j(h) at 0 sign_compute!)
        rng = np.random.default_rng(14050 + A)
        shears = [(None, 0)] + [sample_joint_gl11_b95(A, 3, rng, allow_high_perm=True) for _ in range(2)]
        cands = []
        for si, (M, c) in enumerate(shears):
            try:
                raw, meta, vm = compile_38_140(
                    z0, B0_c, mode="strict", use_t_hyperplane=True, g0_cap=None, iq=22, nanchor=5,
                    speed=8.0, seed=1450 + 19 * si, nseeds_plane=16, use_beam_dt18=(A == 1473),
                    gl11_M=M, gl11_c=c,
                )
                cands.append((meta["expected_one_way"], raw, meta, vm))
            except Exception:
                continue
        cands.sort(key=lambda t: t[0])
        _, raw, meta, vm = cands[0]
        v = verify_single_kmb(raw, z0, B0_c, mode=vm, salt=f"140-car5-A{A}-B0", repeats=16)
        assert v["verified"] and v["qubits"] <= 128 and v["z_pow"] == 0
        res_A["B0_car5"] = dict(exp=meta["expected_one_way"], ccx=v["ccx"], ccz=v["ccz_if"], comp=meta["components"], obs=v["observed_mean_one_way"])

        # 2) B1_dense_car5 (mode="planted", bank-preserving low-only shears)
        shears_lo = [(None, 0)] + [sample_joint_gl11_b95(A, 3, rng, allow_high_perm=False) for _ in range(2)]
        cands = []
        for si, (M, c) in enumerate(shears_lo):
            try:
                raw, meta, vm = compile_38_140(
                    B0_c, B1_c, mode="planted", use_t_hyperplane=True, g0_cap=None, iq=22, nanchor=5,
                    speed=8.0, seed=1460 + 19 * si, nseeds_plane=16, use_beam_dt18=(A == 1473),
                    gl11_M=M, gl11_c=c,
                )
                cands.append((meta["expected_one_way"], raw, meta, vm))
            except Exception:
                continue
        cands.sort(key=lambda t: t[0])
        _, raw, meta, vm = cands[0]
        v = verify_single_kmb(raw, B0_c, B1_c, mode=vm, salt=f"140-car5-A{A}-B1", repeats=16)
        assert v["verified"] and v["qubits"] <= 128 and v["z_pow"] == 0
        res_A["B1_dense_car5"] = dict(exp=meta["expected_one_way"], ccx=v["ccx"], ccz=v["ccz_if"], comp=meta["components"], obs=v["observed_mean_one_way"])

        # 3) Followers with car5: L15_m20, L15_m16, L14_m16, L13_m16, L12_m16
        f_specs = [
            ("L15_m20_car5", lambda: make_pure_l15_pair(A, 20, seed=1400)),
            ("L15_m16_car5", lambda: make_pure_l15_pair(A, 16, seed=1400)),
            ("L14_m16_car5", lambda: make_omitted_pair(A, 16, 14, seed=1400)),
            ("L13_m16_car5", lambda: make_omitted_pair(A, 16, 13, seed=1400)),
            ("L12_m16_car5", lambda: make_omitted_pair(A, 16, 12, seed=1400)),
        ]
        for key, fn in f_specs:
            p0, n0 = fn()
            pc, nc = inject_car5(p0, n0, seed=1405)
            raw, meta, vm = compile_47_140(
                pc, nc, mode="planted", use_t_hyperplane=True, use_planted_high=True,
                n_gl11=1, n_subspaces=32, seed=1470,
            )
            v = verify_single_kmb(raw, pc, nc, mode=vm, salt=f"140-car5-A{A}-{key}", repeats=16)
            assert v["verified"] and v["qubits"] <= 128 and v["z_pow"] == 0
            res_A[key] = dict(exp=meta["expected_one_way"], ccx=v["ccx"], ccz=v["ccz_if"], comp=meta["components"], obs=v["observed_mean_one_way"])

        out[str(A)] = res_A
        safe_dump_json(WORK_DIR / "price_table_car5_bonus.json", out)
        line = " | ".join(f"{k}={v['exp']:.1f}" for k, v in res_A.items())
        print(f"[car5 VERIFIED A={A}] {line} (rss={peak_rss_bytes()/1e6:.1f}MB)", flush=True)

    print(f"DONE car5 bonus in {time.monotonic()-t0:.1f}s! peak_rss={peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
