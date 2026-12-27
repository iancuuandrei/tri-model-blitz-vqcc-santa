# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""ANGLE_k compiler checks with the OFFICIAL simulator path (run in WSL: run_wsl.sh tests/test_circuits.py).

* random word tables with constant runs, zero rows and non-power-of-two A are
  recovered exactly by dfthcsos.scoreinfra.circuits.recover_words_from_circuits;
* the Toffoli count equals the static count (no conditioned Toffolis);
* negative control: dropping one CX from a circuit is rejected / detected.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "data" / "official" / "verifiers"))

import kickmix as km  # noqa: E402
from dfthcsos.scoreinfra.circuits import InvalidCircuits, recover_words_from_circuits  # noqa: E402

import angle_circuits as ac  # noqa: E402


def make_table(rng, A, brot):
    words = rng.integers(0, 1 << brot, size=(A, 75))
    words[rng.random(A) < 0.1] = 0                      # zero rows
    for s in rng.integers(0, A - 8, size=4):            # constant runs
        words[s:s + 8] = words[s]
    words[:, 70:] = 0                                   # zero tail words
    return words


def test_roundtrip():
    rng = np.random.default_rng(7)
    for A, brot, J in ((77, 7, 15), (300, 10, 10), (1000, 8, 13), (513, 12, 8)):
        words = make_table(rng, A, brot)
        fam = ac.build_family(words, brot, J)
        rec, layout, toff = recover_words_from_circuits(fam, num_vectors=A, num_angles=75, seed=123)
        assert np.array_equal(rec, words), (A, brot, J)
        static = 2 * sum(c.operation_statistics().num_toffoli_like for c in fam)
        assert abs(toff - static) < 1e-9, (toff, static)
        assert max(c.num_qubits for c in fam) <= 128
        print(f"A={A} brot={brot} J={J}: OK, toffoli={toff}, unary bound={2 * len(fam) * (A - 2)}")


def test_negative_control():
    rng = np.random.default_rng(8)
    A, brot, J = 200, 7, 15
    words = make_table(rng, A, brot)
    fam = ac.build_family(words, brot, J)
    lines = str(fam[2]).splitlines()
    idx = next(i for i, l in enumerate(lines) if l.startswith("CX"))
    bad = km.Circuit("\n".join(lines[:idx] + lines[idx + 1:]))
    fam2 = list(fam)
    fam2[2] = bad
    try:
        rec, _, _ = recover_words_from_circuits(fam2, num_vectors=A, num_angles=75, seed=5)
        assert not np.array_equal(rec, words), "corrupted circuit went unnoticed"
        print("negative control: corrupted words detected by comparison")
    except InvalidCircuits as ex:
        print("negative control: rejected by verifier:", str(ex)[:80])


if __name__ == "__main__":
    test_roundtrip()
    test_negative_control()
    print("OK")
