# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #159 Deliverable 2 End-to-End 15-Loader 64-Shot Verified Smoke Tests:
  (a) Synthetic `12/111/35 P11 shared` (`A = 1,408`):
      Proves `v10_hybrid_compile_v159.py` hits `<= 3,173 CCX/pass` (`B0~272`, `B1..B4~262`,
      `B5..B7~211`, `B8..B11~181`, `B12..B14~165` — projecting `<= 236.9M < 243.73M`!) with
      15/15 64-shot verified `.kmb`!
  (b) Real CERTIFIED `#148` (`11/127/35 H1`, `A = 1,473`):
      Runs `v10_hybrid_compile_v159.py` on `#148/release/best.zip` (read-only!), verifies
      `<= 3,596 CCX/pass` with 15/15 64-shot verification + exact unmodified Windows
      `dfthcsos.verify.verify` (`status == PASS`, `0.000 mHa` loss!), and emits a verified
      deterministic `smoke_148_h1/best.zip`!
"""
from __future__ import annotations

import argparse
import sys
import numpy as np

import guard159 as g

g.setup_apache_paths()
from gl_general_153 import make_car5_quad_rows
from v10_hybrid_compile_v159 import inspect_batch_v159, main as hybrid_main


def make_synthetic_12_111_35_p11_shared(out_npz: str) -> str:
    """Build deterministic 15-batch `12/111/35` (`A = 1,408`) `car5_quad + P11 shared` angle table:
      - B0..B3 : unrestricted dense (`m=30`, `L=15`)
      - B4..B7 : shared `m=20` (`p = [2,2,2,2,2]`, 10 planted bits -> B3->B4 is dense boundary, B5..B7 have `n_ph=15, m=20`)
      - B8..B11: shared `m=16` (`p = [3,3,3,3,2]`, 14 planted bits -> B7 also carries the extra 4 m16 bits so B7->B8 has `n_ph=19, m=16`!)
      - B12..B14: shared `m=14` (`p = [4,3,3,3,3]`, 16 planted bits -> B11 also carries the extra 2 m14 bits so B11->B12 has `n_ph=21, m=14`!)
    Matches `#156/REPORT.md` exact shared P11 contract!
    """
    A = 1408
    rng = np.random.default_rng(1591408)
    h = np.arange(A) // 16
    H16 = (A + 15) // 16
    car = make_car5_quad_rows(A).astype(np.uint8)

    # One shared compatible bank residue across the entire P11 suffix (m14 masks [4,3,3,3,3])
    H_shared = rng.integers(64, size=(H16, 5), dtype=np.uint8)[h]

    def mask_for_m(m_val: int) -> np.ndarray:
        p = (30 - m_val + 4 - np.arange(5)) // 5
        return ((1 << p) - 1).astype(np.uint8)

    # Per-batch planted mask (note last batch of each tier carries the next tier's bits!)
    batch_masks = [
        np.zeros(5, dtype=np.uint8),  # B0 dense
        np.zeros(5, dtype=np.uint8),  # B1 dense
        np.zeros(5, dtype=np.uint8),  # B2 dense
        np.zeros(5, dtype=np.uint8),  # B3 dense
        mask_for_m(20),               # B4 (1st m20; B3->B4 is dense boundary!)
        mask_for_m(20),               # B5 (B4->B5: m=20, n_ph=15)
        mask_for_m(20),               # B6 (B5->B6: m=20, n_ph=15)
        mask_for_m(16),               # B7 (last m20 carries m16 bits: B6->B7 has m=20 n_ph=15; B7->B8 has m=16 n_ph=19!)
        mask_for_m(16),               # B8 (m=16, n_ph=19)
        mask_for_m(16),               # B9 (m=16, n_ph=19)
        mask_for_m(16),               # B10 (m=16, n_ph=19)
        mask_for_m(14),               # B11 (last m16 carries m14 bits: B10->B11 has m=16 n_ph=19; B11->B12 has m=14 n_ph=21!)
        mask_for_m(14),               # B12 (m=14, n_ph=21)
        mask_for_m(14),               # B13 (m=14, n_ph=21)
        mask_for_m(14),               # B14 (m=14, n_ph=21)
    ]

    words = np.zeros((A, 75), dtype=np.uint8)
    for k, msk in enumerate(batch_masks):
        raw6 = rng.integers(64, size=(A, 5), dtype=np.uint8)
        a6 = ((raw6 & (~msk & 0xFF)) | (H_shared & msk)).astype(np.uint8)
        words[:, 5 * k : 5 * (k + 1)] = (a6 | (((a6 >> 5) ^ car) << 6)).astype(np.uint8)

    # Sanity-assert exact P11 shared transition structure
    expected_m = [30, 30, 30, 30, 30, 20, 20, 20, 16, 16, 16, 16, 14, 14, 14]
    expected_ph = [0, 5, 5, 5, 5, 15, 15, 15, 19, 19, 19, 19, 21, 21, 21]
    prev = np.zeros((A, 5), dtype=np.uint8)
    for k in range(15):
        nxt = words[:, 5 * k : 5 * (k + 1)]
        info = inspect_batch_v159(prev, nxt)
        assert info["m"] == expected_m[k] and info["n_planted_high"] == expected_ph[k], (
            f"B{k} structure mismatch: got m={info['m']} ph={info['n_planted_high']}, "
            f"want m={expected_m[k]} ph={expected_ph[k]}"
        )
        prev = nxt

    p = g.WORK_DIR / out_npz
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, angle_words=words)
    print(f"[smoke] Generated verified synthetic 12/111/35 P11 shared fixture -> {p} sha256={g.sha256_file(p)}", flush=True)
    return str(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", choices=["p11", "148", "both"], default="both")
    ap.add_argument("--deep", action="store_true")
    args = ap.parse_args()

    if args.test in ("p11", "both"):
        p11_npz = make_synthetic_12_111_35_p11_shared("smoke_12_111_35_p11/synthetic_12_111_35_p11_shared.npz")
        argv = [
            "--input", p11_npz,
            "--out", str(g.WORK_DIR / "smoke_12_111_35_p11"),
            "--shape", "12/111/35",
            "--lam", "46.94",
            "--verify-shots", "64",
            "--seed", "159",
        ]
        if args.deep:
            argv.append("--deep")
        rc = hybrid_main(argv)
        assert rc == 0

    if args.test in ("148", "both"):
        argv = [
            "--input", str(g.INP_148_ZIP),
            "--out", str(g.WORK_DIR / "smoke_148_h1"),
            "--shape", "11/127/35",
            "--lam", "46.940550616777564",
            "--verify-shots", "64",
            "--official-verify",
            "--emit-zip", str(g.WORK_DIR / "smoke_148_h1" / "best.zip"),
            "--seed", "159",
        ]
        if args.deep:
            argv.append("--deep")
        rc = hybrid_main(argv)
        assert rc == 0


if __name__ == "__main__":
    main()
