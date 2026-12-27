# SPDX-License-Identifier: Apache-2.0
"""Exact SpinFreeData_V1 shape & paired-bilinear loader cost explorer for Real FeMoCo (N=76)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

VERIFIER_ROOT = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers")
sys.path.insert(0, str(VERIFIER_ROOT))
from dfthcsos.verify import heuristic_costs  # noqa: E402

N = 76
REF_SCORE = 3355599588.3155375


def est_paired_bilinear_ccx_per_pass(A: int, brot: int, J: int, active_frac: float = 1.0) -> tuple[int, int, str]:
    """Conservative & optimistic Full-XOR paired-bilinear loader CCX/pass estimate respecting Q <= 128.

    With 1-bit sign gauge, each word has (brot - 1) active bits, so W = J * (brot - 1) output bits
    (zero-padded on the last batch if 75 % J != 0).
    """
    sel = (A - 1).bit_length()
    K = math.ceil(75 / J)
    work_budget = 128 - sel - J * brot
    if work_budget < 12:
        return 10**9, 129, "infeasible"

    # Try low/high splits (l, h) where l + h = sel
    best_ccx = 10**9
    best_desc = ""
    for l in range(2, sel - 1):
        h = sel - l
        n_low = (1 << l) - 1
        n_high = (1 << h) - 1
        # Only need high blocks up to ceil(A / 2^l)
        n_high_active = min(n_high, math.ceil(A / (1 << l)) - 1)
        # To build all low monomials: (2^l - 1 - l) ancillas/CCX
        # To build high monomials (up to active): roughly n_high_active - h_used
        low_ccx = n_low - l
        # High monomials in prefix/ANF order: if all n_high fit
        high_ccx_full = n_high - h
        if low_ccx + high_ccx_full <= work_budget:
            basis_ccx = low_ccx + high_ccx_full
            omit_penalty = 0
        else:
            # Need omitted products like exp-f229 if shortfall <= 10
            shortfall = (low_ccx + high_ccx_full) - work_budget
            if shortfall > 15:
                continue
            basis_ccx = work_budget + shortfall
            omit_penalty = 3 * shortfall  # transitions roughly 3 CCX per omitted product

        # Cross terms: per output bit, rank <= min(n_low, n_high_active), paired -> ceil(rank/2)
        # Wait: with active_frac (due to sparsity / gauge alignment / don't-cares), rank drops!
        total_ccx = 0
        for k in range(K):
            rem_words = min(J, 75 - k * J)
            n_out = rem_words * (brot - 1)
            # In a dense random table, each output bit has rank <= min(n_low, n_high_active)
            # With don't-care tail (2^sel - A unused rows), effective high dimension is <= ceil(A/2^l)
            # Actually for paired bilinear on indicator/ANF basis:
            # Either output-wise pairing: n_out * ceil(min(n_low, n_high_active)/2)
            # OR low-slice-wise pairing: n_low * ceil(min(n_out, n_high_active)/2)
            # OR high-slice-wise pairing (paired.py): ceil(n_high_active/2) * n_out
            r_out = int(round(min(n_low, n_high_active) * active_frac))
            cross_a = n_out * math.ceil(r_out / 2)
            cross_b = n_low * math.ceil(min(n_out, n_high_active) * active_frac / 2)
            # Note: exp-f195 on A=1219, sel=11, J=5, brot=7 had ~227 CCX/loader = 3415/pass (avg 145 cross + 82 basis)
            cross = min(cross_a, cross_b)
            total_ccx += basis_ccx + omit_penalty + cross
        if total_ccx < best_ccx:
            best_ccx = total_ccx
            best_desc = f"split={l}+{h}(w={low_ccx+high_ccx_full}/{work_budget})"
    return best_ccx, sel + J * brot + min(work_budget, 128), best_desc


def main() -> None:
    print(f"{'R':>2} {'B':>3} {'C':>3} {'RC':>3} {'A':>4} {'sel':>3} {'br':>2} {'J':>2} "
          f"{'hT':>5} {'outT':>4} {'inT':>5} {'givT':>4} {'Q':>3} {'hP':>3} {'hTmp':>4} "
          f"{'T_p100':>6} {'Sc100(M)':>8} {'Sc80(M)':>8} {'Sc60(M)':>8}  desc")
    rows = []
    # Scan targeted promising regimes: RC in [296, 460], B near power-of-2 edges (63, 95, 118, 127, 159, 191, 255)
    candidates = [
        # Published SOTA & prompt targets
        (9, 127, 45, 7, 5),
        (8, 127, 50, 7, 5),
        (8, 127, 48, 7, 5),
        (8, 127, 45, 7, 5),
        (8, 127, 42, 7, 5),
        (8, 127, 40, 7, 5),
        (8, 118, 50, 7, 5),
        (8, 118, 45, 7, 5),
        (8, 118, 42, 7, 5),
        (8, 118, 40, 7, 5),
        (7, 127, 55, 7, 5),
        (7, 127, 50, 7, 5),
        (7, 127, 48, 7, 5),
        (7, 127, 46, 7, 5),
        (7, 127, 44, 7, 5),
        (6, 127, 60, 7, 5),
        (6, 127, 55, 7, 5),
        (6, 158, 60, 7, 5),
        (5, 189, 65, 7, 5),
        (4, 237, 85, 7, 5),
        (4, 255, 90, 7, 5),
        (4, 255, 80, 7, 5),
        (3, 255, 110, 7, 5),
        (10, 94, 40, 7, 5),
        (12, 79, 34, 7, 5),
        (14, 63, 28, 7, 5),
        (15, 63, 26, 7, 5),
        (16, 63, 25, 7, 5),
        (16, 59, 25, 7, 5),
        (12, 63, 30, 7, 5),
        (10, 95, 38, 7, 5),
        # Also test J=3, J=4, J=6, J=7, J=8 on top shapes!
        (8, 127, 50, 7, 4),
        (8, 127, 50, 7, 6),
        (8, 127, 50, 7, 7),
        (8, 118, 50, 7, 6),
        (8, 118, 50, 7, 7),
        (8, 118, 50, 7, 8),
        (7, 127, 50, 7, 6),
        (7, 127, 50, 7, 7),
        (7, 127, 50, 7, 8),
        (8, 118, 45, 7, 8),
        (7, 127, 48, 7, 8),
        # Also test brot=6!
        (8, 127, 50, 6, 5),
        (8, 118, 50, 6, 5),
        (8, 118, 50, 6, 8),
        (7, 127, 55, 6, 5),
        (9, 127, 45, 6, 5),
        (10, 127, 45, 6, 5),
        # Also test brot=8!
        (8, 118, 45, 8, 5),
        (7, 127, 48, 8, 5),
        (8, 127, 45, 8, 5),
    ]
    lam_ref = 46.862
    for R, B, C, brot, J in candidates:
        A = N + R * B
        sel = (A - 1).bit_length()
        try:
            h = heuristic_costs(N, R, B, C, brot)
        except Exception:
            continue
        ang_temp = 128 - sel - J * brot
        Q = h["persistent_qubits"] + J * brot + max(h["temporary_qubits"], ang_temp)
        t100, _, desc = est_paired_bilinear_ccx_per_pass(A, brot, J, 1.0)
        t80, _, _ = est_paired_bilinear_ccx_per_pass(A, brot, J, 0.8)
        t60, _, _ = est_paired_bilinear_ccx_per_pass(A, brot, J, 0.6)
        sc100 = lam_ref * (h["toffoli"] + 2 * t100) * Q / 1e6
        sc80 = lam_ref * (h["toffoli"] + 2 * t80) * Q / 1e6
        sc60 = lam_ref * (h["toffoli"] + 2 * t60) * Q / 1e6
        rows.append((sc100, R, B, C, R * C, A, sel, brot, J,
                     h["toffoli"], h["outer_state_prep_toffoli"], h["inner_state_prep_toffoli"],
                     h["givens_rotations_toffoli"], Q, h["persistent_qubits"], h["temporary_qubits"],
                     t100, sc100, sc80, sc60, desc))
    rows.sort()
    for r in rows:
        _, R, B, C, RC, A, sel, brot, J, hT, oT, iT, gT, Q, hP, hTmp, t100, sc100, sc80, sc60, desc = r
        print(f"{R:2d} {B:3d} {C:3d} {RC:3d} {A:4d} {sel:3d} {brot:2d} {J:2d} "
              f"{hT:5d} {oT:4d} {iT:5d} {gT:4d} {Q:3d} {hP:3d} {hTmp:4d} "
              f"{t100:6d} {sc100:8.2f} {sc80:8.2f} {sc60:8.2f}  {desc}")


if __name__ == "__main__":
    main()
