# SPDX-License-Identifier: Apache-2.0
"""Comprehensive analysis of m=6, F1=5 DIV1 at Q35:
  1. Exact carry-pebbling DP table for all relevant (L, C) with pay2 + CREDIT + recursive ghosts.
  2. Exact algebraic/degree/affine/collision audit of every row j=1..18 on legal inputs.
  3. Exact audit of r[-5], r[-4] evolution, pre-add target affine forms, and carry degrees.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COUNCIL = ROOT / "council58"
SKIP = ROOT / "neon58_skip"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine" / "vendor"))
sys.path.insert(0, str(SHORT))

import core
import short_div1
from short_audit import FD, VFC, E, SPECS
from prefix import solve as gf2_solve

# Import exact DP solver from neon58_skip (read-only)
import importlib.util
spec = importlib.util.spec_from_file_location("exact_pebble_dp", str(SKIP / "exact_pebble_dp.py"))
epd = importlib.util.module_from_spec(spec)
# Prevent exact_pebble_dp from clobbering sys.path or running main
spec.loader.exec_module(epd)

def section_pebble_table():
    print("=== 1. EXACT CARRY PEBBLING TABLE (L, C) ===")
    print("Compare NW.plan(L, C) vs exact_pebble_dp (with pay2 + CREDIT + recursive ghosts):")
    # Note: for L <= C*(C+1)//2, NW.plan(L,C) hits the exact lower bound L + 1 + 0.5*max(0, L-C).
    # Focus exact DP on the superlinear regime L > C*(C+1)//2 and boundary cases!
    targets = [
        (3, 2), (4, 2), (5, 2), (6, 2),
        (6, 3), (7, 3), (8, 3), (9, 3), (10, 3),
        (10, 4), (11, 4), (12, 4),
        (11, 5), (12, 5),
    ]
    for L, C in targets:
        _, nw_c = core.NW.plan(L, C)
        nw_str = "inf" if nw_c == float("inf") else f"{nw_c:g}"
        if L <= C * (C + 1) // 2 and nw_c <= L + 1 + 0.5 * max(0, L - C) + 1e-9:
            opt_c, path = nw_c, ("NW.plan optimal",)
        else:
            opt_c, path = epd.solve_game_exact(L, C)
        print(f"  L={L:2d}, C={C}: nw={nw_str:>5s} | opt={opt_c:7.4f} (ovh={opt_c-(L+1):+6.4f}) | path={[x for x in path if x[0] not in ('place','top') and not (x[0]=='remove' and len(x)>=3 and not x[2])][:6]}")

def packed(x):
    return int.from_bytes(np.packbits(x.astype(np.uint8)), "little")

def section_invariants():
    print("\n=== 2. ALGEBRAIC INVARIANTS AT EVERY STEP j=1..18 (m=6, F1=5) ===")
    # Use a rich legal sample of 8192 inputs (small + spaced + random)
    N = 3133452
    rng = np.random.default_rng(2026)
    xs = np.unique(np.r_[
        np.arange(1, 1025, dtype=np.int64),
        np.linspace(1025, N, 3500, dtype=np.int64),
        rng.integers(1, N + 1, 4000, dtype=np.int64),
        [4**j + d for j in range(1, 11) for d in (-2, -1, 0, 1, 2)]
    ])
    xs = xs[(xs >= 1) & (xs <= N)]
    n_samp = len(xs)
    one = packed(np.ones(n_samp, dtype=np.uint8))

    k_arr, _, q_arr, dr_arr = FD.norm_root_full_m(xs, 6, small_n=SPECS[0]['small_n'])
    s1, u_end, w1 = VFC.div1_a1_m6_exact_ext(q_arr, dr_arr, m=6, F1=5)
    assert not w1

    # Simulate exact U evolution bit-by-bit (r[k] for k in -5..15)
    v_bits = {i: packed((q_arr - 64) >> i & 1) for i in range(6)}
    s_bits = {j: packed(s1[j] & 1) for j in range(1, 20)}

    # Track r[k] before each j=1..18
    U = dr_arr.astype(np.int64) << 5
    B_acc = q_arr.astype(np.int64).copy()
    j_ref = None
    for j in range(1, 19):
        sj = s1[j]
        bj = 1 - sj
        # Check which r[k] (for k in -5..15-j) are affine in (v[0..5], s[1..j], 1) BEFORE step j
        basis_names = ["1"] + [f"v{i}" for i in range(6)] + [f"s{i}" for i in range(1, j + 1)]
        basis_vecs = [one] + [v_bits[i] for i in range(6)] + [s_bits[i] for i in range(1, j + 1)]

        # Also degree-2 basis for low bits k in -5..0
        aff_found = []
        quad_found = []
        for k in range(-5, 16 - j):
            bit_k = packed(((U >> (k + 5)) & 1).astype(np.uint8))
            sol = gf2_solve(basis_vecs, bit_k)
            if sol is not None:
                terms = [basis_names[i] for i in range(len(basis_names)) if (sol >> i) & 1]
                aff_found.append((k, "^".join(terms) if terms else "0"))
            elif k <= 0:
                # Check degree-2 in (v, s[1..j])
                q_names = list(basis_names)
                q_vecs = list(basis_vecs)
                for a in range(1, len(basis_names)):
                    for b in range(a + 1, len(basis_names)):
                        q_names.append(f"{basis_names[a]}*{basis_names[b]}")
                        q_vecs.append(basis_vecs[a] & basis_vecs[b])
                qsol = gf2_solve(q_vecs, bit_k)
                if qsol is not None:
                    qterms = [q_names[i] for i in range(len(q_names)) if (qsol >> i) & 1]
                    quad_found.append((k, len(qterms), "^".join(qterms[:6]) + ("..." if len(qterms) > 6 else "")))
        print(f"  before j={j:2d}: affine r[k]: {aff_found}")
        if quad_found:
            print(f"               quad   r[k]: {quad_found}")

        # Advance U exactly as div1_a1_m6_exact_ext
        sq_pos = 6 - 2 * j
        sh_lin = 14 - 2 * j
        if sq_pos >= -5:
            T_val = (B_acc << sh_lin) + (bj << (sq_pos + 7)) + ((1 + 2 * sj) << (sq_pos + 5))
            cin = 0
        else:
            B_full = (B_acc << 1) | bj
            rsh = -(sq_pos + 7)
            if rsh < 0:
                T_val = B_full << (-rsh)
                cin = sj
            elif rsh == 1:
                T_val = B_full >> 1
                cin = sj
                j_ref = j
            else:
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1
                d_m2 = (B_full >> (rsh - 2)) & 1
                cin = np.where(sj == s1[j_ref], d_m2, d_m1) if j <= 16 else d_m1
        U_next = U - (1 - 2 * sj) * (T_val + cin)
        w_bits = (16 - j) + 5
        U = E._wrap(U_next, w_bits)
        B_acc = (B_acc << 1) | bj

    # Check AFTER j=18 for r[-5], r[-4]
    basis_names = ["1"] + [f"v{i}" for i in range(6)] + [f"s{i}" for i in range(1, 20)]
    basis_vecs = [one] + [v_bits[i] for i in range(6)] + [s_bits[i] for i in range(1, 20)]
    q_names = list(basis_names)
    q_vecs = list(basis_vecs)
    for a in range(1, len(basis_names)):
        for b in range(a + 1, len(basis_names)):
            q_names.append(f"{basis_names[a]}*{basis_names[b]}")
            q_vecs.append(basis_vecs[a] & basis_vecs[b])
    for k in (-5, -4):
        bit_k = packed(((U >> (k + 5)) & 1).astype(np.uint8))
        qsol = gf2_solve(q_vecs, bit_k)
        if qsol is not None:
            qterms = [q_names[i] for i in range(len(q_names)) if (qsol >> i) & 1]
            print(f"  after  j=18: r[{k}] IS QUADRATIC! ({len(qterms)} terms): {' ^ '.join(qterms)}")
        else:
            print(f"  after  j=18: r[{k}] has degree >= 3 in (v, s[1..19])")

def section_collisions():
    print("\n=== 3. FULL-DOMAIN COLLISION CHECK FOR s[1..6] GIVEN (v, other s[1..19]) ===")
    N = 3133452
    # Pack (v, s[1..19]) into uint32 for all N inputs
    key = np.empty(N, dtype=np.uint32)
    for lo in range(0, N, 65536):
        hi = min(N, lo + 65536)
        xs = np.arange(lo + 1, hi + 1, dtype=np.int64)
        _, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SPECS[0]['small_n'])
        s1, _, _ = VFC.div1_a1_m6_exact_ext(q, dr, m=6, F1=5)
        D = E.div2_dividend_m(s1, 18) & ((1 << 19) - 1)
        key[lo:hi] = ((q - 64).astype(np.uint32) << 19) | D.astype(np.uint32)
    # Wait: check D bit mapping to s[1..19]:
    # In short_div1, return [r[i] for i in range(-3, 16)] -> bit 18 is r[15]=s1^1, bit 17 is r[14]=s2, ..., bit 0 is r[-3]=s19
    for j in range(1, 8):
        bitpos = 19 - j
        masked = key & ~(np.uint32(1) << bitpos)
        order = np.argsort(masked, kind="mergesort")
        s_ord = masked[order]
        k_ord = key[order]
        eq = s_ord[1:] == s_ord[:-1]
        diff = eq & (k_ord[1:] != k_ord[:-1])
        cnt = int(np.sum(diff))
        ex = None
        if cnt:
            i = int(np.flatnonzero(diff)[0])
            ex = (int(order[i]) + 1, int(order[i + 1]) + 1)
        print(f"  s[{j}] (bit {bitpos} of D): {cnt:,} colliding pairs (example={ex})")

if __name__ == "__main__":
    t0 = time.perf_counter()
    section_pebble_table()
    section_invariants()
    section_collisions()
    print(f"\nDone in {time.perf_counter() - t0:.2f}s")
