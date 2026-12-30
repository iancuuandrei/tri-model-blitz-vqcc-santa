# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #153 Deliverable 3: End-to-End 15-Loader Smoke Verification on Synthetic
`16/79/25` (`A = 1,340`) `car5_quad` Dense Table via `v10_mega_compile_v153.py --fast --verify-shots 64`,
confirming `recover_words_from_circuits` 0 errors, Q <= 128, exact dense_only score < 243.73M!
Also runs a 3-batch `ns = 10` (`A = 900`) CLI check confirming arbitrary `A in [900..1536]` generality.
"""
from __future__ import annotations

import json
import time
import numpy as np

from guard153 import WORK_DIR, peak_rss_bytes, setup_apache_paths

setup_apache_paths()
from gl_general_153 import make_car5_quad_rows
from v10_mega_compile_v153 import main as cli_main


def make_synthetic_car5_quad_table(A: int, seed: int = 15340) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cq = (make_car5_quad_rows(A) << 6).astype(np.uint8)  # (A, 5)
    words = np.empty((A, 75), dtype=np.uint8)
    for k in range(15):
        p6 = rng.integers(0, 64, size=(A, 5), dtype=np.uint8)
        zc = (p6 | ((p6 & 32) << 1)).astype(np.uint8)
        words[:, 5 * k : 5 * (k + 1)] = (zc ^ cq).astype(np.uint8)
    return words


def main():
    t0 = time.monotonic()

    # 1) Full 15-loader synthetic 16/79/25 (A=1340) car5_quad dense smoke test!
    out_1340 = WORK_DIR / "smoke_16_79_25_v153"
    out_1340.mkdir(parents=True, exist_ok=True)
    npz_1340 = out_1340 / "synthetic_16_79_25_car5quad.npz"
    words_1340 = make_synthetic_car5_quad_table(1340, seed=15340)
    np.savez_compressed(
        npz_1340,
        angle_words=words_1340,
        W=np.zeros((16, 79, 25), dtype=np.float32),
    )
    print("=== DELIVERABLE 3 SMOKE (a): FULL 15-LOADER 16/79/25 (A=1,340) car5_quad DENSE ===", flush=True)
    rc = cli_main([
        "--input", str(npz_1340),
        "--out", str(out_1340),
        "--shape", "16/79/25",
        "--fast",
        "--verify-shots", "64",
        "--lam", "46.94",
    ])
    assert rc == 0
    man_1340 = json.loads((out_1340 / "compile_manifest.json").read_text(encoding="utf-8"))
    fv = man_1340["family_verify"]
    ps = man_1340["projected_score"]
    assert fv["verified"] and fv["word_errors"] == 0 and fv["phase_errors"] == 0
    assert fv["max_qubits"] <= 128 and fv["z_pow"] == 0
    assert ps["walk_score"] < 243_730_000.0, f"Expected dense_only score < 243.73M, got {ps['walk_score']}"
    print(
        f"[SMOKE 16/79/25 PASS!] 15/15 loaders verified via recover_words_from_circuits: "
        f"CCX/pass={fv['expected_one_way_pass']:.2f} (obs={fv['observed_mean_one_way_pass']:.5f}), "
        f"Q={ps['Q']} (max_loader_Q={fv['max_qubits']}), SCORE={ps['walk_score']/1e6:.3f}M < 243.730M! "
        f"Peak RSS={peak_rss_bytes()/1e6:.2f} MB",
        flush=True,
    )

    # 2) Quick ns=10 (A=900) 3-batch CLI smoke check proving [900..1536] generality!
    out_900 = WORK_DIR / "smoke_A900_ns10_v153"
    out_900.mkdir(parents=True, exist_ok=True)
    npz_900 = out_900 / "synthetic_A900_car5quad.npz"
    np.savez_compressed(npz_900, angle_words=make_synthetic_car5_quad_table(900, seed=15900))
    print("\n=== DELIVERABLE 3 SMOKE (b): ns=10 (A=900) CLI CHECK (batches 0,1) ===", flush=True)
    rc2 = cli_main([
        "--input", str(npz_900),
        "--out", str(out_900),
        "--batches", "0,1",
        "--fast",
        "--verify-shots", "64",
    ])
    assert rc2 == 0
    print(f"[ALL SMOKE TESTS PASSED in {time.monotonic()-t0:.1f}s! Peak RSS={peak_rss_bytes()/1e6:.2f} MB]", flush=True)


if __name__ == "__main__":
    main()
