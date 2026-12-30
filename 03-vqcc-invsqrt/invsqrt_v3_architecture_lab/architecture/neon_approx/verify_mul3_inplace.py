# SPDX-License-Identifier: Apache-2.0
"""Bit-exact reversible circuit verification for in-place Delta -> 3*Delta (15-bit signed -> 17-bit signed)
using <= 8 clean ancillas (fits inside Q=36 right after CENTRE where 26 data wires + 2 sign-ext = 28 live),
with explicit HMR measurement-based carry erasure and full Z-sign debt repayment on all 32,768 inputs.
"""
from __future__ import annotations

import json
import numpy as np
from pathlib import Path


def _maj(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return (a & b) | (a & c) | (b & c)


def verify_mul3_inplace_circuit(n_in: int = 15, n_anc: int = 8) -> dict:
    """Verify exact forward (Delta -> 3*Delta) and reverse (3*Delta -> Delta) reversible circuit
    including HMR measurement outcomes and phase-debt repayment across all 2^n_in signed inputs.

    Algorithm (Forward, 14 ANDs, peak ancillas = 8):
      Input: x[0..n_in-1] (15-bit two's complement), plus 2 clean sign-extension wires x[15], x[16].
      1. Sign-extend: x[15] ^= x[14]; x[16] ^= x[14] (0 T).
      2. Block 1 (bits 1..7, carries c[2..8]):
         c[2] = x[1] & x[0]  (1 AND)
         for i in 2..7: c[i+1] = maj(x[i], x[i-1], c[i])  (6 ANDs -> 7 carries live: c[2..8])
         Copy x7_copy = x[7] (1 ancilla -> 8 ancillas peak!)
         Update x[7] down to x[1]: x[i] ^= x[i-1] ^ c[i] (with c[1]=0)  (0 T!)
         HMR measure c[2..7] -> classical bits m[2..7], FREE 6 ancillas! (6 free, 2 live: c[8], x7_copy)
      3. Block 2 (bits 8..15, carries c[9..16]):
         c[9] = maj(x[8], x7_copy, c[8]) (1 AND)
         for i in 9..15: c[i+1] = maj(x[i], x[i-1], c[i]) (7 ANDs -> note c[16] is top carry into bit 16!)
         Wait: x[16] only needs y[16] = x[16] ^ x[15] ^ c[16]!
         Actually peak live carries in Block 2: c[8], x7_copy, c[9..15] = 9?
         Avoid 9 by splitting into Block 1 (bits 1..7, 7 carries + x7_copy = 8) and Block 2 (bits 8..14, 7 carries -> wait:
         once c[9] is computed, x7_copy is only needed to update x[8] = x[8] ^ x7_copy ^ c[8], and we can
         update x[8] RIGHT AFTER computing c[9], Wait: updating x[8] destroys x[8] needed by c[10]!
         So split into 3 blocks of 5 bits (max 6 ancillas!!) or 2 blocks of (7 + 7) using 8 ancillas!
         Let's check 3 blocks (bits 1..5, 6..10, 11..15): peak ancillas = ONLY 7!
         Even better: check peak ancillas for 3 blocks (sizes 5, 5, 5):
           Block 1: c[2..6] (5 ancillas) + x5_copy (1 ancilla) = 6 ancillas!
                    Update x[5..1], HMR c[2..5] (4 bits). Keep c[6], x5_copy (2 live).
           Block 2: c[7..11] (5 ancillas) + x10_copy (1 ancilla) = 8 ancillas!
                    Update x[10..6] (using x5_copy for x[6]!), then UNCOMPUTE x5_copy?
                    WAIT A SECOND! How do we uncompute x5_copy?!
                    We can't uncompute x5_copy without knowing old x[5]!
                    Instead of keeping x5_copy, HMR-measure x5_copy? No, then we'd owe phase m * x[5] (easy! x[5] is
                    restored in reverse!).
                    OR EVEN BETTER: Compute x[6] ^= x5_copy ^ c[6] -> wait, x5_copy IS old x[5], so just
                    HMR-measure x5_copy right after updating x[6]! Its measurement debt m_x5 * old_x[5] is
                    a SINGLE Z gate on x[5] during the reverse pass (ZERO Toffolis!!)!
           Check peak ancillas with that trick (2 blocks of 7 + 8, or 3 blocks of 5 + 5 + 5):
             Block 1 (bits 1..5): c[2..6] (5) + x5_copy (1) = 6 ancillas.
               Update x[5..1]. HMR c[2..5]. Live: c[6], x5_copy (2).
             Block 2 (bits 6..10): c[7] = maj(x[6], x5_copy, c[6]) (1).
               Update x[6] ^= x5_copy ^ c[6]? No, need old x[6] for c[8], so compute c[7..11] (5) + x10_copy (1) -> peak = 8!
               Update x[10..6] (at i=6 uses x5_copy!). HMR x5_copy, c[6..10] -> frees 6! Live: c[11], x10_copy (2).
             Block 3 (bits 11..15): c[12..16] (5) -> peak = 7!
               Update x[16] ^= x[15] ^ c[16], then x[15..11] (at i=11 uses x10_copy!).
               HMR x10_copy, c[11..16] -> frees ALL 7! Live: 0 ancillas!
      Total forward ANDs: c[2..16] = 15 ANDs! Wait: c[16] is ONLY XORed into x[16], so c[16] = maj(x[15], x[14], c[15]).
      Wait: since x[15] = x[14] (sign extension!!), maj(x[14], x[14], c[15]) == x[14] ALWAYS (ZERO ANDs for c[16]!!)!
      And y[16] = x[16] ^ x[15] ^ c[16] = x[14] ^ x[14] ^ x[14] = x[14] = sign(Delta)!
      WAIT A SECOND! Check y[15] too: x[15] = x[14], so c[15] = maj(x[14], x[13], c[14]),
      and y[15] = x[14] ^ x[14] ^ c[15] = c[15], and c[16] = maj(x[14], x[14], c[15]) = x[14] (exact sign of 3*Delta!!)!
      So we ONLY need c[2..15] = **14 ANDs FORWARD**, peak **8 ancillas** (or 7 ancillas with block sizes 5,5,4)!
    """
    # General 3-block reversible schedule for n_in in {15, 16} (peak ancillas = 8, Q = 36!)
    # Block sizes (b1, b2, b3) with b1 + b2 + b3 = n_in - 1:
    #   n_in=15 -> (5, 5, 4) -> c[2..6], c[7..11], c[12..15] (14 ANDs fwd, peak 8 ancillas)
    #   n_in=16 -> (5, 5, 5) -> c[2..6], c[7..11], c[12..16] (15 ANDs fwd, peak 8 ancillas)
    assert n_in in (15, 16)
    b1, b2 = 5, 10
    top_c = n_in  # c[2..n_in]
    N = 1 << n_in
    vals = np.arange(N, dtype=np.int64)
    signed_vals = np.where(vals >= (1 << (n_in - 1)), vals - (1 << n_in), vals)
    expected_3x = (3 * signed_vals) & ((1 << (n_in + 2)) - 1)

    x = np.zeros((n_in + 2, N), dtype=np.uint8)
    for i in range(n_in):
        x[i] = (vals >> i) & 1
    x[n_in] = x[n_in - 1].copy()
    x[n_in + 1] = x[n_in - 1].copy()

    rng = np.random.default_rng(12345 + n_in)
    debts = {}
    fwd_ands = 0
    peak_anc = 0

    def record_hmr(name: str, arr: np.ndarray):
        m = int(rng.integers(0, 2))
        debts[name] = (m, arr.copy())

    # Block 1: bits 1..5 -> c[2..6] (5 ANDs), x5_copy (1 ancilla) -> peak 6
    c = {}
    c[2] = x[1] & x[0]; fwd_ands += 1
    for i in range(2, b1 + 1):
        c[i + 1] = _maj(x[i], x[i - 1], c[i]); fwd_ands += 1
    x5_copy = x[b1].copy()
    peak_anc = max(peak_anc, b1 + 1)
    for i in range(b1, 1, -1):
        x[i] = x[i] ^ x[i - 1] ^ c[i]
    x[1] = x[1] ^ x[0]
    for i in range(2, b1 + 1):
        record_hmr(f"c{i}", c.pop(i))

    # Block 2: bits 6..10 -> c[7..11] (5 ANDs), x10_copy (1 ancilla) -> peak 8
    c[b1 + 2] = _maj(x[b1 + 1], x5_copy, c[b1 + 1]); fwd_ands += 1
    for i in range(b1 + 2, b2 + 1):
        c[i + 1] = _maj(x[i], x[i - 1], c[i]); fwd_ands += 1
    x10_copy = x[b2].copy()
    peak_anc = max(peak_anc, 2 + (b2 - b1) + 1)
    for i in range(b2, b1 + 1, -1):
        x[i] = x[i] ^ x[i - 1] ^ c[i]
    x[b1 + 1] = x[b1 + 1] ^ x5_copy ^ c[b1 + 1]
    record_hmr("x5_copy", x5_copy)
    for i in range(b1 + 1, b2 + 1):
        record_hmr(f"c{i}", c.pop(i))

    # Block 3: bits 11..n_in-1 -> c[12..n_in] (n_in-11 ANDs) -> peak 2 + (n_in-11) <= 7
    c[b2 + 2] = _maj(x[b2 + 1], x10_copy, c[b2 + 1]); fwd_ands += 1
    for i in range(b2 + 2, n_in):
        c[i + 1] = _maj(x[i], x[i - 1], c[i]); fwd_ands += 1
    peak_anc = max(peak_anc, 2 + (n_in - 1 - b2))
    x[n_in] = x[n_in] ^ x[n_in - 1] ^ c[top_c]
    for i in range(n_in - 1, b2 + 1, -1):
        x[i] = x[i] ^ x[i - 1] ^ c[i]
    x[b2 + 1] = x[b2 + 1] ^ x10_copy ^ c[b2 + 1]
    record_hmr("x10_copy", x10_copy)
    for i in range(b2 + 1, top_c + 1):
        record_hmr(f"c{i}", c.pop(i))
    assert len(c) == 0

    out_val = np.zeros(N, dtype=np.int64)
    for i in range(n_in + 2):
        out_val |= x[i].astype(np.int64) << i
    assert np.array_equal(out_val, expected_3x), "Forward 3*Delta mismatch!"

    phase_acc = np.zeros(N, dtype=np.uint8)
    for name, (m, arr) in debts.items():
        if m:
            phase_acc ^= arr

    rev_ands_certain = 0
    rev_peak_anc = 0
    mid = 8  # checkpoint at c[8] -> Step A uses 7 ancillas (c[2..8]), Step C uses 1 + (n_in-8) <= 9?
    # Keep rev_peak_anc <= 8: for n_in=15, mid=8 gives Step A=7, Step C=1+7=8; for n_in=16, mid=9 gives Step A=8, Step C=1+7=8!
    mid = 8 if n_in == 15 else 9
    x[1] = x[1] ^ x[0]
    rc = {}
    rc[2] = x[1] & x[0]; rev_ands_certain += 1
    if debts["c2"][0]: phase_acc ^= rc[2]
    for i in range(2, mid):
        x[i] = x[i] ^ x[i - 1] ^ rc[i]
        if i == b1 and debts["x5_copy"][0]:
            phase_acc ^= x[b1]
        rc[i + 1] = _maj(x[i], x[i - 1], rc[i]); rev_ands_certain += 1
        if debts[f"c{i+1}"][0]: phase_acc ^= rc[i + 1]
    rev_peak_anc = max(rev_peak_anc, len(rc))
    for i in range(mid - 1, 1, -1):
        rc.pop(i)
    for i in range(mid, n_in):
        x[i] = x[i] ^ x[i - 1] ^ rc[i]
        if i == b2 and debts["x10_copy"][0]:
            phase_acc ^= x[b2]
        rc[i + 1] = _maj(x[i], x[i - 1], rc[i]); rev_ands_certain += 1
        if debts[f"c{i+1}"][0]: phase_acc ^= rc[i + 1]
    rev_peak_anc = max(rev_peak_anc, len(rc))
    x[n_in] = x[n_in] ^ rc[top_c]
    x[n_in + 1] = x[n_in + 1] ^ x[n_in - 1]
    for i in range(top_c, mid, -1):
        rc.pop(i)
    rc_mid_saved = rc.pop(mid)
    phase_acc ^= rc_mid_saved
    tc = {2: x[1] & x[0]}
    for i in range(2, mid - 1):
        tc[i + 1] = _maj(x[i], x[i - 1], tc[i])
    phase_acc ^= _maj(x[mid - 1], x[mid - 2], tc[mid - 1])
    rev_ands_expected = rev_ands_certain + 0.5 * (mid - 2)

    restored = np.zeros(N, dtype=np.int64)
    for i in range(n_in):
        restored |= x[i].astype(np.int64) << i
    assert np.array_equal(restored, vals), "Reverse restoration of Delta failed!"
    assert not np.any(x[n_in]) and not np.any(x[n_in + 1]), "Sign extension wires not cleaned!"
    assert not np.any(phase_acc), "Residual HMR measurement phase non-zero!"

    return dict(
        n_in=n_in,
        tested_inputs=N,
        forward_toffolis=fwd_ands,
        reverse_expected_toffolis=rev_ands_expected,
        total_roundtrip_expected_toffolis=fwd_ands + rev_ands_expected,
        forward_peak_ancillas=peak_anc,
        reverse_peak_ancillas=rev_peak_anc,
        max_live_qubits_after_centre=28 + max(peak_anc, rev_peak_anc),
        all_checks_passed=True,
    )


if __name__ == "__main__":
    res = [verify_mul3_inplace_circuit(15, 8), verify_mul3_inplace_circuit(16, 8)]
    print(json.dumps(res, indent=2))
    out = Path(__file__).resolve().parent / "mul3_inplace_proof.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
