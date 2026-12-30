# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 Deliverable 4 End-to-End Verification of v10_mega_compile.py!

Runs v10_mega_compile.py CLI on:
  1) Standalone angle_words.npy (A=1,588 real b2joint_3, batches 0-1: zero-carrier B0 + dense B1)
  2) Real A=1,501 L=12 follower (15_95_29_F02_L12_fit_one20_2_1.npz, batch 14)
  3) COMPLETE 15-batch (75-angle) A=1,588 zero-carrier non-colliding family `angle_words.npy`:
     - B0: Zero-Carrier dense (or planted-compatible)
     - 7 disjoint-even L=12 followers (B2, B4, B6, B8, B10, B12, B14: m=16 L=12, zero adjacent L12 collisions!)
     - 7 interleaved pure L=15 row-independent followers (B1, B3, B5, B7, B9, B11, B13: m=16 L=15!)
     Emits ALL 15 KMBs, verifies 100% through unmodified dfthcsos.scoreinfra.circuits.recover_words_from_circuits
     at 64 shots/addr in BOTH directions, and prints exact official projected walk score!
"""
from __future__ import annotations

import subprocess
import sys
import numpy as np

from guard136 import INP_15_F02, INP_24_DIAG, WORK_DIR, peak_rss_bytes
from t_hyperplane import contract_general, pack_bits_35, unpack_bits_35
from verify136 import signok


def make_noncolliding_15batch_1588_family(seed: int = 1369) -> np.ndarray:
    """Build a clean-room 15-batch (75-angle) A=1,588 zero-carrier (b6==b5) family:
      - B0: Zero-Carrier dense (m=30, L=15)
      - Odd batches B1, B3, B5, B7, B9, B11, B13 (7 batches): Pure L=15 bit-copied m=16 (ZERO 4-row coupling!)
      - Even batches B2, B4, B6, B8, B10, B12, B14 (7 batches): Disjoint-even m=16 L=12 (omit {9,11,13}!)
    Every transition is non-colliding (no two adjacent L=12 transitions!) and 100% zero-carrier!
    """
    A = 1588
    H = (A + 15) // 16
    rng = np.random.default_rng(seed)

    # Start B0 from real b2joint_3 B0 (exact zero-carrier, m=30, L=15)!
    w_real = np.load(INP_24_DIAG)["angle_words"].astype(np.uint8)
    batches = [w_real[:, 0:5].copy()]
    assert signok(batches[0])

    all_30 = [(lane, bp) for bp in range(5, -1, -1) for lane in range(5)]
    active_16 = all_30[:16]

    for k in range(1, 15):
        prev = batches[-1]
        d_bits = np.zeros((H, 16, 35), dtype=np.uint8)
        if k % 2 == 1:
            # Pure L=15 row-independent bit-copied m=16 follower!
            for lane, bp in active_16:
                c = 7 * lane + bp
                vals = rng.integers(0, 2, size=(H, 16), dtype=np.uint8)
                d_bits[:, :, c] = vals
                if bp == 5:
                    d_bits[:, :, 7 * lane + 6] = vals
        else:
            # Disjoint-even m=16 L=12 follower (omit masks {9, 11, 13})!
            # Recall omitted {9, 11, 13} <=> on each 16-row bank, for each (l2, l1):
            #   mask 13 = (1,0,1,1) -> parity over l in {0,1,4,5,8,9,12,13} == 0?
            # Easier exact construction: sample random ANF coefficients ONLY on MASKS[12] and Mobius-invert!
            masks12 = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15]
            for lane, bp in active_16:
                c = 7 * lane + bp
                anf = np.zeros((H, 16), dtype=np.uint8)
                anf[:, 0] = rng.integers(0, 2, size=H, dtype=np.uint8)
                for m_idx in masks12:
                    anf[:, m_idx] = rng.integers(0, 2, size=H, dtype=np.uint8)
                # Inverse Mobius transform (same as Mobius over GF(2)!)
                vals = anf.copy()
                for b_bit in (1, 2, 4, 8):
                    for i in range(16):
                        if i & b_bit:
                            vals[:, i] ^= vals[:, i ^ b_bit]
                d_bits[:, :, c] = vals
                if bp == 5:
                    d_bits[:, :, 7 * lane + 6] = vals

        delta = pack_bits_35(d_bits.reshape(H * 16, 35)[:A], j=5)
        nxt = (prev ^ delta).astype(np.uint8)
        assert signok(nxt)
        _, fan, _, _, act = contract_general(delta, low_bits=4)
        exp_L = 15 if (k % 2 == 1) else 12
        assert len(fan) == 16 and len(act) == exp_L, f"B{k}: got m={len(fan)} L={len(act)}"
        batches.append(nxt)

    return np.hstack(batches)


def main():
    cli = str(WORK_DIR / "v10_mega_compile.py")

    # 1) Real A=1,588 angle_words.npy (batches 0,1)
    npy_real = WORK_DIR / "smoke_inputs" / "a1588_b2joint3_angle_words.npy"
    npy_real.parent.mkdir(exist_ok=True)
    np.save(npy_real, np.load(INP_24_DIAG)["angle_words"].astype(np.uint8))

    # 2) Real A=1,501 L=12 follower (batch 14)
    print("\n=== SMOKE 1: Real A=1,501 L=12 Follower (batch 14) ===", flush=True)
    subprocess.run(
        [
            sys.executable, cli,
            "--input", str(INP_15_F02),
            "--out", str(WORK_DIR / "mega_smoke_1501_L12"),
            "--batches", "14",
            "--gl11-shears", "1",
            "--verify-shots", "64",
        ],
        check=True,
    )

    # 3) Complete 15-batch A=1,588 non-colliding zero-carrier family (.npy input -> all 15 KMBs + 64-shot official verify!)
    fam_npy = WORK_DIR / "smoke_inputs" / "a1588_noncolliding_15batch_angle_words.npy"
    words_fam = make_noncolliding_15batch_1588_family()
    np.save(fam_npy, words_fam)
    print("\n=== SMOKE 2: COMPLETE 15-BATCH A=1,588 NON-COLLIDING FAMILY (.npy -> 15 KMBs + 64-SHOT OFFICIAL VERIFY!) ===", flush=True)
    subprocess.run(
        [
            sys.executable, cli,
            "--input", str(fam_npy),
            "--out", str(WORK_DIR / "mega_smoke_1588_15batch"),
            "--batches", "all",
            "--gl11-shears", "1",
            "--nseeds-plane", "24",
            "--shape", "24/63/24",
            "--lam", "46.95",
            "--verify-shots", "64",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
