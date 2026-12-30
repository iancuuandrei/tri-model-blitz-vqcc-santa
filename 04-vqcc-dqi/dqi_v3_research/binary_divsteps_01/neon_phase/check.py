# SPDX-License-Identifier: Apache-2.0
"""neon_phase: Deterministic Cubic CP (CCZ / Lambda^3(F_2^N)) search, exact
small-field lower-bound proofs, controlled nonlocal-move ablations, and
gate-level restricted phase-polynomial verification on recurring DQI #76
mixed blocks (paired62, pair25, pair70).

Read-only sources:
  - ../../source76/stack/fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json
  - ../../source76/polarized_gf16_kernels.py (CROSS_GF16_5 constant via AST)
  - ../../../dqi_astra76_grandfusion_q889/RESULTS.json and evidence.zip (charge_paths.csv)

Run ONLY from neon_phase via:
    python -I -B ..\\guard.py check.py [--quick]
"""
from __future__ import annotations

import ast
from collections import Counter
import csv
from functools import reduce
import hashlib
import io
import json
from operator import xor
import os
from pathlib import Path
import random
import subprocess
import sys
import zipfile

assert sys.flags.isolated and sys.flags.dont_write_bytecode and __debug__
assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
ROUND_DIR = HERE.parent
RESEARCH_ROOT = ROUND_DIR.parent
SRC76 = RESEARCH_ROOT / "source76"
RUN_RET = SRC76 / "stack/fixed_input/runs/20261119T020200Z-return-payments"
REF76 = RESEARCH_ROOT.parent / "dqi_astra76_grandfusion_q889"
CPP_SRC = HERE / "cubic_cp_search.cpp"
EXE_TMP = HERE / "_cubic_cp_search_tmp.exe"

MOD2, MOD3, MOD4, MOD6, MOD12 = 0x7, 0xB, 0x13, 0x43, 0x1053
DELTA24 = 2048


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_obj(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def pmul(a: int, b: int, deg: int, mod: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a >> deg:
            a ^= mod
        b >>= 1
    return r


def ppow(a: int, e: int, deg: int, mod: int) -> int:
    r = 1
    while e:
        if e & 1:
            r = pmul(r, a, deg, mod)
        a = pmul(a, a, deg, mod)
        e >>= 1
    return r


def gf_mul(k: int, a: int, b: int) -> int:
    mod = {2: MOD2, 3: MOD3, 4: MOD4, 6: MOD6, 12: MOD12}[k]
    return pmul(a, b, k, mod)


def gf_sq(k: int, a: int) -> int:
    return gf_mul(k, a, a)


def gf_bits(x: int) -> tuple[int, ...]:
    out = []
    while x:
        lsb = x & -x
        out.append(lsb.bit_length() - 1)
        x ^= lsb
    return tuple(out)


def invert_cols_gf2(cols: list[int], n: int) -> list[int]:
    rows = [sum((((cols[j] >> i) & 1) << j) for j in range(n)) | (1 << (n + i)) for i in range(n)]
    for i in range(n):
        piv = next((r for r in range(i, n) if (rows[r] >> i) & 1), None)
        if piv is None:
            raise ValueError("singular")
        rows[i], rows[piv] = rows[piv], rows[i]
        for r in range(n):
            if r != i and ((rows[r] >> i) & 1):
                rows[r] ^= rows[i]
    return [r >> n for r in rows]


def solve_gf2(rows: list[int], rhs: list[int], ncols: int) -> list[int]:
    pivs = {}
    for rv, rh in zip(rows, rhs):
        while rv:
            b = rv.bit_length() - 1
            if b in pivs:
                rv ^= pivs[b][0]
                rh ^= pivs[b][1]
            else:
                pivs[b] = (rv, rh)
                break
        else:
            assert rh == 0
    assert len(pivs) == ncols
    sol = [0] * ncols
    for b in range(ncols):
        rv, rh = pivs[b]
        for b2 in range(b):
            if (rv >> b2) & 1:
                rv ^= pivs[b2][0]
                rh ^= pivs[b2][1]
        pivs[b] = (rv, rh)
        sol[b] = rh
    return sol


def gf2_rank(vecs: list[int]) -> int:
    piv = {}
    for v in vecs:
        x = v
        while x:
            b = x.bit_length() - 1
            if b not in piv:
                piv[b] = x
                break
            x ^= piv[b]
    return len(piv)


# ---------------------------------------------------------------------------
# 1. Exact #76 Census from Pinned Certified Archive & Evidence Ledger
# ---------------------------------------------------------------------------
def audit_76_mixed_blocks() -> dict:
    res76 = json.loads((REF76 / "RESULTS.json").read_text(encoding="utf-8-sig"))
    with zipfile.ZipFile(REF76 / "evidence.zip") as zf:
        rows = list(csv.DictReader(io.StringIO(zf.read("isolated/receipts/accounting/charge_paths.csv").decode("utf-8"))))

    def sum_matching(pred) -> tuple[int, int]:
        tot = 0
        cnt = 0
        for r in rows:
            if pred(r):
                tot += int(r["charged_static"])
                cnt += 1
        return tot, cnt

    aligned_T, aligned_rows = sum_matching(lambda r: "aligned_native.py:52/altered" in r["source_path"])
    assert aligned_T == 59760  # 360 calls * (2*62 + 42) = 360 * 166
    paired62_T = 720 * 62      # 44,640 CCX inside aligned_native.py:52/altered

    rp_pairsign_ccz_T, _ = sum_matching(lambda r: "return_pass.py:50/pairsign > narrow_field130.py:46/_selected_parity_ccz" in r["source_path"])
    rp_pairsign_and_T, _ = sum_matching(lambda r: "return_pass.py:98/stream > return_pass.py:39/pairsign" in r["source_path"])
    rp_norm_T, _ = sum_matching(lambda r: r["source_path"].endswith("return_pass.py:73/stream"))
    p6_pair_T, _ = sum_matching(lambda r: r["source_path"].endswith("phase6.py:77/phase"))
    p6_norm_T, _ = sum_matching(lambda r: r["source_path"].endswith("phase6.py:58/phase"))
    assert (rp_pairsign_ccz_T, rp_pairsign_and_T, rp_norm_T) == (1200, 450, 990)
    assert (p6_pair_T, p6_norm_T) == (375, 225)
    pair25_body_T = rp_pairsign_ccz_T + rp_pairsign_and_T + p6_pair_T  # 2,025 = 81 * 25
    pair25_norm_T = rp_norm_T + p6_norm_T                              # 1,215 = 81 * 15
    assert pair25_body_T == 81 * 25 and pair25_norm_T == 81 * 15

    pl_emit_T, _ = sum_matching(lambda r: r["source_path"].endswith("phase_lift.py:79/emit"))
    pl_norm_T, _ = sum_matching(lambda r: r["source_path"].endswith("phase_lift.py:60/norm_paid"))
    assert (pl_emit_T, pl_norm_T) == (1260, 756)  # 18 * 70 and 18 * 42

    return dict(
        certified_76=dict(
            Q=res76["Q"],
            static_T=res76["static_T"],
            mean_T=res76["official_mean_T"],
            official_score=res76["official_mean_score"],
            static_classes=res76["static_classes"],
            Z_POW=res76["Z_POW"],
            kmb_sha256=res76["sha256"],
        ),
        blocks=dict(
            paired62=dict(
                source_call="confluent_ext.py:joint_half > aligned_native.py:52/altered (minorcircuit_22187.json)",
                aligned166_calls=360,
                aligned166_static_T=aligned_T,
                paired62_instances=720,
                paired62_gate_cost_per_call=62,
                paired62_static_T=paired62_T,
                gate_kind="CCX (dirty-target value accumulation, 0 ancillas, 0 H gates)",
                live_registers="head(24), n(24), dirty d(24), dirty e(24); peak 864..877 live out of 889",
                mask_timing="none (pure computational-basis value update, no classical masks)",
                saving_per_minus_1_ccx=720,
            ),
            pair25_gf64=dict(
                source_call="return_pass.py:stream (22 calls x 3 slices) + phase6.py (15 calls)",
                instances=81,
                pair_body_static_T=pair25_body_T,
                pair_body_breakdown=dict(
                    selected_parity_ccz=rp_pairsign_ccz_T,
                    init_and_cz_del_and_stream=rp_pairsign_and_T,
                    init_and_cz_del_and_phase6=p6_pair_T,
                ),
                norm_paid_static_T=pair25_norm_T,
                total_static_T=pair25_body_T + pair25_norm_T,
                gate_kind="CCZ (_selected_parity_ccz at tight Q=889) / init_and+CZ+del_and (live phase oracle, 0 H gates)",
                live_registers="a(6), b(6), z(6) + live target words t_k(12/24) with classical masks m_k",
                mask_timing="Stage 1 norm_paid executes BEFORE z=N(a,b)^-1 exists; Stage 2 pair25 executes AFTER z exists",
                saving_per_minus_1_ccz=81,
            ),
            pair70_gf4096=dict(
                source_call="phase_lift.py:emit + norm_paid (s1_dual.finish x10, restore_divide x7, fused0 x1)",
                instances=18,
                pair_body_static_T=pl_emit_T,
                norm_paid_static_T=pl_norm_T,
                total_static_T=pl_emit_T + pl_norm_T,
                gate_kind="init_and+CZ+del_and (live phase oracle, 1 transient helper, 0 H gates)",
                live_registers="u0(12), u1(12), z(12) + live target words t_k(24) with classical masks m_k",
                mask_timing="Stage 1 norm_paid executes BEFORE z=N(u)^-1 exists; Stage 2 pair70 executes AFTER z exists",
                saving_per_minus_1_ccz=18,
            ),
        ),
        total_analyzed_block_static_T=paired62_T + pair25_body_T + pair25_norm_T + pl_emit_T + pl_norm_T,
    )


# ---------------------------------------------------------------------------
# 2. Exact Binary Cubic Tensor, Diagonal/Lower-Degree Algebra & Waring T-Count
# ---------------------------------------------------------------------------
def build_cubic_tensor_py(N: int, planes: list[tuple[int, int, int]]) -> list[int]:
    rows = [0] * (N * (N - 1) // 2)
    full_mask = (1 << N) - 1
    for a, b, c in planes:
        if not (a and b and c):
            continue
        idx = 0
        for i in range(N):
            ai, bi, ci = (a >> i) & 1, (b >> i) & 1, (c >> i) & 1
            for j in range(i + 1, N):
                aj, bj, cj = (a >> j) & 1, (b >> j) & 1, (c >> j) & 1
                r = 0
                if (bi & cj) ^ (ci & bj):
                    r ^= a
                if (ai & cj) ^ (ci & aj):
                    r ^= b
                if (ai & bj) ^ (bi & aj):
                    r ^= c
                rows[idx] ^= r & (full_mask ^ ((1 << (j + 1)) - 1))
                idx += 1
    return rows


def compute_lower_residuals_py(N: int, planes: list[tuple[int, int, int]]) -> tuple[list[int], int]:
    Q = [0] * N
    L = 0
    full_mask = (1 << N) - 1
    for a, b, c in planes:
        if not (a and b and c):
            continue
        L ^= a & b & c
        ab, ac, bc = a & b, a & c, b & c
        for i in range(N):
            q = 0
            if (ab >> i) & 1: q ^= c
            if (ac >> i) & 1: q ^= b
            if (bc >> i) & 1: q ^= a
            if (a >> i) & 1: q ^= bc
            if (b >> i) & 1: q ^= ac
            if (c >> i) & 1: q ^= ab
            Q[i] ^= q & (full_mask ^ ((1 << (i + 1)) - 1))
    return Q, L


def waring_t_count_from_ccz_planes(planes: list[tuple[int, int, int]]) -> dict:
    """Compute exact Z_8 Waring phase-polynomial T-gate count implied by expanding
    4 * (a.v)(b.v)(c.v) = (a)+(b)+(c)-(a^b)-(a^c)-(b^c)+(a^b^c) (mod 8).
    Any odd residue mod 8 requires a T/T^dag gate; even residues are Clifford (S/Z).
    Note: Waring/T-count is a DIFFERENT gate currency from #76's charged CCX/CCZ!
    """
    coeffs = Counter()
    for a, b, c in planes:
        if not (a and b and c):
            continue
        for mask, sgn in (
            (a, 1), (b, 1), (c, 1),
            (a ^ b, -1), (a ^ c, -1), (b ^ c, -1),
            (a ^ b ^ c, 1),
        ):
            if mask:
                coeffs[mask] = (coeffs[mask] + sgn) & 7
    odd_terms = sum(1 for v in coeffs.values() if v & 1)
    naive_7t = 7 * len(planes)
    return dict(
        ccz_count=len(planes),
        naive_7T=naive_7t,
        expanded_waring_odd_T=odd_terms,
        waring_cancellation_T=naive_7t - odd_terms,
        charged_76_saving_from_waring=0,
    )


def classify_planes(planes: list[tuple[int, int, int]], mode_masks: tuple[int, ...]) -> dict:
    """Classify each 3-plane into pure-tripartite, semi-mixed (one pure mode), or fully-3-way-mixed."""
    pure_tri = 0
    semi_last = 0
    semi_other = 0
    full3 = 0
    last_m = mode_masks[-1]
    for a, b, c in planes:
        vs = (a, b, c, a ^ b, a ^ c, b ^ c, a ^ b ^ c)
        # Check pure tripartite: exists one vector purely inside each of the 3 modes
        if len(mode_masks) == 3:
            m0, m1, m2 = mode_masks
            has0 = any((v & ~m0) == 0 for v in vs)
            has1 = any((v & ~m1) == 0 for v in vs)
            has2 = any((v & ~m2) == 0 for v in vs)
            if has0 and has1 and has2:
                pure_tri += 1
                continue
        # Check semi-mixed wrt last_m
        zcnt = sum(1 for v in vs if (v & ~last_m) == 0)
        xycnt = sum(1 for v in vs if (v & last_m) == 0)
        if zcnt == 1 and xycnt == 3:
            semi_last += 1
            continue
        # Check semi-mixed wrt any other mode
        is_so = False
        for mm in mode_masks[:-1]:
            if sum(1 for v in vs if (v & ~mm) == 0) == 1 and sum(1 for v in vs if (v & mm) == 0) == 3:
                is_so = True
                break
        if is_so:
            semi_other += 1
        else:
            full3 += 1
    return dict(
        total=len(planes),
        pure_tripartite=pure_tri,
        semi_mixed_target_separated=semi_last,
        semi_mixed_repartitioned=semi_other,
        fully_3way_mixed=full3,
    )


# ---------------------------------------------------------------------------
# 3. Clean-Room Exact Small-Field Lower-Bound Proofs (0-Gap Completeness!)
# ---------------------------------------------------------------------------
def build_sym_tensor_slices(N: int, planes: list[tuple[int, int, int]]) -> list[list[int]]:
    """Return N x N symmetric binary slice tables T[b][i] (bit j = coeff of v_b v_i v_j)."""
    T = [[0] * N for _ in range(N)]
    for a, b, c in planes:
        for i in range(N):
            ai, bi, ci = (a >> i) & 1, (b >> i) & 1, (c >> i) & 1
            for j in range(i + 1, N):
                aj, bj, cj = (a >> j) & 1, (b >> j) & 1, (c >> j) & 1
                r = 0
                if (bi & cj) ^ (ci & bj): r ^= a
                if (ai & cj) ^ (ci & aj): r ^= b
                if (ai & bj) ^ (bi & aj): r ^= c
                for k in range(j + 1, N):
                    if (r >> k) & 1:
                        T[i][j] ^= 1 << k
                        T[i][k] ^= 1 << j
                        T[j][i] ^= 1 << k
                        T[j][k] ^= 1 << i
                        T[k][i] ^= 1 << j
                        T[k][j] ^= 1 << i
    return T


def contraction_matrix(N: int, T: list[list[int]], v: int) -> list[int]:
    rows = [0] * N
    for b in gf_bits(v):
        tb = T[b]
        for i in range(N):
            rows[i] ^= tb[i]
    return rows


def prove_small_field_exact_bounds() -> dict:
    """Complete, gap-free computer-verified lower bounds on full 3-way cubic CP rank R_{Lambda^3}:
      1. R_{Lambda^3}(mul_GF4) == 3 (N=6)
      2. R_{Lambda^3}(paired_GF4) == 4 (N=8)
      3. R_{Lambda^3}(mul_GF8) == 6 (N=9)
    """
    # --- Proof 1: mul_GF4 (N=6) ---
    m4_planes = bilinear_mul_seed(2)
    T4 = build_sym_tensor_slices(6, m4_planes)
    rk4 = [gf2_rank(contraction_matrix(6, T4, v)) for v in range(1, 64)]
    assert min(rk4) == 4 and max(rk4) == 4
    proof_mul4 = dict(
        N=6,
        nonzero_vectors_checked=63,
        contraction_rank_range=[4, 4],
        argument="For any r<=2 planes W1+W2 in F_2^6, dim(W1^perp)=3>=1; any nonzero v in W1^perp gives rank(iota_v(W1+W2))=rank(iota_v(W2))<=2 < 4.",
        exact_cubic_cp_rank=3,
        tripartite_rank=3,
    )

    # --- Proof 2: paired_GF4 (N=8) ---
    _, _, p4_planes = paired_small_seed(2)
    Tp4 = build_sym_tensor_slices(8, p4_planes)
    rk_p4 = {}
    rank2_vecs = []
    for v in range(1, 256):
        mat = contraction_matrix(8, Tp4, v)
        rk = gf2_rank(mat)
        rk_p4[rk] = rk_p4.get(rk, 0) + 1
        if rk == 2:
            rank2_vecs.append((v, mat))
    assert 0 not in rk_p4, "No nonzero vector annihilates paired_GF4!"
    # Exhaustive check of Case 2: if paired_GF4 = W1 + W2 + W3, then dim((W1+W2)^perp) >= 8-6 = 2.
    # For any 2-dim P = span(v1, v2) <= (W1+W2)^perp, every v in P\{0} satisfies iota_v(T) = iota_v(W3).
    # Since min rank(iota_v(T)) >= 2, P cap W3^perp == {0}, so:
    #   (a) rank(iota_v(T)) == 2 for all 3 nonzero v in P;
    #   (b) iota_{v2}(iota_{v1}(W3)) = e3 != 0 (a nonzero vector in W3);
    #   (c) span(rowspace(iota_{v1}(T)) + rowspace(iota_{v2}(T))) has dim == 3, uniquely determining W3!
    #   (d) For every such candidate (P, W3), T ^ W3 MUST vanish on P and have rank <= 2 in Lambda^3(P^perp)!
    r2_set = {v: mat for v, mat in rank2_vecs}
    p2_candidates = 0
    w3_candidates = 0
    valid_rank3_hits = 0
    for idx1 in range(len(rank2_vecs)):
        v1, m1 = rank2_vecs[idx1]
        for idx2 in range(idx1 + 1, len(rank2_vecs)):
            v2, m2 = rank2_vecs[idx2]
            v3 = v1 ^ v2
            if v3 < v2 or v3 not in r2_set:
                continue
            p2_candidates += 1
            # Check double contraction iota_{v2}(iota_{v1}(T)) != 0
            # In coordinates: (iota_{v2}(m1))_i = sum_j (v2)_j (m1)_{i,j} = popcount(m1[i] & v2) & 1
            e3 = sum((((m1[i] & v2).bit_count() & 1) << i) for i in range(8))
            if e3 == 0:
                continue
            # Check span of rowspace(m1) + rowspace(m2) has dim == 3
            rows_union = [r for r in m1 if r] + [r for r in m2 if r]
            if gf2_rank(rows_union) == 3:
                w3_candidates += 1
                # Extract unique basis (b0, b1, b2) of W3 and check iota_v(W3) == iota_v(T) for v in {v1,v2}
                piv = {}
                w3_basis = []
                for r in rows_union:
                    x = r
                    while x:
                        bb = x.bit_length() - 1
                        if bb not in piv:
                            piv[bb] = x
                            w3_basis.append(r)
                            break
                        x ^= piv[bb]
                Tw3 = build_sym_tensor_slices(8, [(w3_basis[0], w3_basis[1], w3_basis[2])])
                if (contraction_matrix(8, Tw3, v1) == m1 and contraction_matrix(8, Tw3, v2) == m2):
                    valid_rank3_hits += 1
    # Sanity verification that every 2-dim subspace P <= R2 was visited exactly once
    all_p2 = {
        frozenset((v1, v2, v1 ^ v2))
        for v1, _ in rank2_vecs
        for v2, _ in rank2_vecs
        if v1 != v2 and (v1 ^ v2) in r2_set
    }
    assert p2_candidates == len(all_p2), "Missed a rank-2 2-plane!"
    assert valid_rank3_hits == 0
    proof_paired4 = dict(
        N=8,
        nonzero_vectors_checked=255,
        contraction_rank_histogram={str(k): v for k, v in sorted(rk_p4.items())},
        rank2_vectors=len(rank2_vecs),
        rank2_subspaces_P_dim2=p2_candidates,
        dim3_span_with_nonzero_double_contraction=w3_candidates,
        consistent_W3_hits=valid_rank3_hits,
        argument="Every 3-plane sum W1+W2+W3 has dim((W1+W2)^perp)>=2; since min rank(iota_v(T))=2, P=(W1+W2)^perp intersects W3^perp trivially, forcing a 2-plane P of rank-2 contractions with nonzero double contraction e3=iota_{v2}(iota_{v1}(T)) and 3-dim support W3 matching both slices. Exhaustive check over all 255 vectors and all rank-2 2-planes finds 0 such W3.",
        exact_cubic_cp_rank=4,
        tripartite_rank=4,
    )

    # --- Proof 3: mul_GF8 (N=9) ---
    m8_planes = bilinear_mul_seed(3)
    T8 = build_sym_tensor_slices(9, m8_planes)
    rk8 = [gf2_rank(contraction_matrix(9, T8, v)) for v in range(1, 512)]
    assert min(rk8) == 6 and max(rk8) == 6

    gl3 = [
        (c0, c1, c2)
        for c0 in range(1, 8)
        for c1 in range(1, 8) if c1 != c0
        for c2 in range(1, 8) if c2 not in (c0, c1, c0 ^ c1)
    ]
    assert len(gl3) == 168

    def is_inv(M):
        c0, c1, c2 = M
        return c0 != 0 and c1 != 0 and c2 != 0 and c1 != c0 and c2 not in (c0, c1, c0 ^ c1)

    I3 = (1, 2, 4)
    def add_m(A, B): return (A[0] ^ B[0], A[1] ^ B[1], A[2] ^ B[2])
    def mul_m(A, B):
        def app(M, col):
            return (M[0] if col & 1 else 0) ^ (M[1] if col & 2 else 0) ^ (M[2] if col & 4 else 0)
        return (app(A, B[0]), app(A, B[1]), app(A, B[2]))

    no_ev1 = [M for M in gl3 if is_inv(add_m(M, I3))]
    assert len(no_ev1) == 48

    inv_map = {A: next(B for B in gl3 if mul_m(A, B) == I3) for A in gl3}
    C_reps = [(2, 4, 3), (2, 4, 5)]  # char polys t^3+t+1 and t^3+t^2+1
    conj_union = set()
    for C in C_reps:
        assert is_inv(C) and is_inv(add_m(C, I3))
        for P in gl3:
            conj_union.add(mul_m(mul_m(P, C), inv_map[P]))
    assert conj_union == set(no_ev1)

    W1 = (1, 2, 4)
    W2 = (1 << 3, 2 << 3, 4 << 3)
    W3 = (1 << 6, 2 << 6, 4 << 6)
    W4 = (1 | (1 << 3) | (1 << 6), 2 | (2 << 3) | (2 << 6), 4 | (4 << 3) | (4 << 6))
    T1234 = build_sym_tensor_slices(9, [W1, W2, W3, W4])
    gray_bits = [(g & -g).bit_length() - 1 for g in range(1, 512)]

    def rank9_fast(r0, r1, r2, r3, r4, r5, r6, r7, r8):
        p = [0, 0, 0, 0, 0, 0, 0, 0, 0]
        rk = 0
        for x in (r0, r1, r2, r3, r4, r5, r6, r7, r8):
            while x:
                b = x.bit_length() - 1
                pb = p[b]
                if not pb:
                    p[b] = x
                    rk += 1
                    break
                x ^= pb
        return rk

    def eval_5plane_profile(C, D):
        W5 = (1 | (C[0] << 3) | (D[0] << 6), 2 | (C[1] << 3) | (D[1] << 6), 4 | (C[2] << 3) | (D[2] << 6))
        Tw5 = build_sym_tensor_slices(9, [W5])
        T5 = [tuple(T1234[b][i] ^ Tw5[b][i] for i in range(9)) for b in range(9)]
        r0 = r1 = r2 = r3 = r4 = r5 = r6 = r7 = r8 = 0
        mn, mx = 99, 0
        for b in gray_bits:
            t0, t1, t2, t3, t4, t5, t6, t7, t8 = T5[b]
            r0 ^= t0; r1 ^= t1; r2 ^= t2; r3 ^= t3; r4 ^= t4
            r5 ^= t5; r6 ^= t6; r7 ^= t7; r8 ^= t8
            rk = rank9_fast(r0, r1, r2, r3, r4, r5, r6, r7, r8)
            if rk < mn: mn = rk
            if rk > mx: mx = rk
        return mn, mx

    # Check BOTH the 24 canonical representatives (2 conjugacy classes of C) AND ALL 576 valid (C, D) pairs!
    canon_hist = Counter()
    canon_hits = 0
    for C in C_reps:
        for D in no_ev1:
            if is_inv(add_m(C, D)):
                mn, mx = eval_5plane_profile(C, D)
                canon_hist[f"{mn}-{mx}"] += 1
                if mn == 6:
                    canon_hits += 1
    assert sum(canon_hist.values()) == 24 and canon_hits == 0

    full_576_hist = Counter()
    full_576_hits = 0
    for C in no_ev1:
        for D in no_ev1:
            if is_inv(add_m(C, D)):
                mn, mx = eval_5plane_profile(C, D)
                full_576_hist[f"{mn}-{mx}"] += 1
                if mn == 6:
                    full_576_hits += 1
    assert sum(full_576_hist.values()) == 576 and full_576_hits == 0

    proof_mul8 = dict(
        N=9,
        nonzero_vectors_checked=511,
        mul8_contraction_rank_range=[6, 6],
        gl3_order=168,
        fixed_point_free_gl3=48,
        conjugacy_classes_covering_all_48=2,
        canonical_5plane_cases_checked=24,
        canonical_rank_profile_histogram=dict(canon_hist),
        all_valid_CD_pairs_checked_without_conjugacy_reduction=576,
        all_576_rank_profile_histogram=dict(full_576_hist),
        const_rank6_5plane_hits=0,
        argument="Since rank(iota_v(T_mul8))=6 for all 511 nonzero v in F_2^9, r<=4 is impossible (dim(W1+W2)^perp>=3 gives rank<=4), and any r=5 sum W1+...+W5 must satisfy W_i + W_j + W_k = F_2^9 for all 10 triples. Normalizing W1,W2,W3,W4 via GL_9(F_2) leaves W5={(x,Cx,Dx)} with C,D,C+I,D+I,C+D in GL_3(F_2). Exhaustive check of all 24 canonical representatives and directly all 576 valid (C,D) pairs yields profile 4-8 in every case (0 constant-rank-6 hits).",
        exact_cubic_cp_rank=6,
        tripartite_rank=6,
    )
    return dict(mul_gf4=proof_mul4, paired_gf4=proof_paired4, mul_gf8=proof_mul8)


# ---------------------------------------------------------------------------
# 4. Clean-Room Seed Constructors (Small Fields + Real #76 Mixed Blocks)
# ---------------------------------------------------------------------------
def bilinear_mul_seed(k: int) -> list[tuple[int, int, int]]:
    if k == 2:
        terms = [(1, 1, 3), (2, 2, 1), (3, 3, 2)]
        for x in range(4):
            for y in range(4):
                got = reduce(xor, (w for a, b, w in terms if ((a & x).bit_count() & 1) and ((b & y).bit_count() & 1)), 0)
                assert got == gf_mul(2, x, y)
        return [(a, b << 2, w << 4) for a, b, w in terms]
    if k == 3:
        terms = []
        for i in range(3):
            w = ppow(2, 2 * i, 3, MOD3)
            for j in range(3):
                if i != j:
                    w ^= ppow(2, i + j, 3, MOD3)
            terms.append((1 << i, 1 << i, w))
        for i in range(3):
            for j in range(i + 1, 3):
                terms.append(((1 << i) | (1 << j), (1 << i) | (1 << j), ppow(2, i + j, 3, MOD3)))
        assert len(terms) == 6
        for x in range(8):
            for y in range(8):
                got = reduce(xor, (w for a, b, w in terms if ((a & x).bit_count() & 1) and ((b & y).bit_count() & 1)), 0)
                assert got == gf_mul(3, x, y)
        return [(a, b << 3, w << 6) for a, b, w in terms]
    raise ValueError(k)


def paired_small_seed(k: int) -> tuple[int, int, list[tuple[int, int, int]]]:
    N = 4 * k
    z_mask = ((1 << (2 * k)) - 1) << (2 * k)
    planes = []
    for i in range(k):
        for j in range(k):
            out = gf_mul(k, 1 << i, 1 << j) | (gf_mul(k, gf_sq(k, 1 << i), 1 << j) << k)
            planes.append((1 << i, 1 << (k + j), out << (2 * k)))
    return N, z_mask, planes


def dot2_gf4_seed() -> tuple[int, int, list[tuple[int, int, int]]]:
    m2 = bilinear_mul_seed(2)
    planes = []
    for a, b, w in m2:
        b0, w0 = b >> 2, w >> 4
        planes.append((a, b0 << 4, w0 << 8))
        planes.append((a << 2, b0 << 6, w0 << 8))
    return 10, (3 << 8), planes


def pair_small_seed(k: int) -> tuple[int, int, list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    N = 5 * k
    s_mask = ((1 << (2 * k)) - 1) << (3 * k)
    mul_k = bilinear_mul_seed(k)
    paid, free_slots = [], []
    for u, v_sh, w_sh in mul_k:
        v, w = v_sh >> k, w_sh >> (2 * k)
        paid.append((u, v << (2 * k), w << (3 * k)))
        paid.append((u << k, v << (2 * k), w << (4 * k)))
        free_slots.append((u, v << k, 0))
    return N, s_mask, paid, free_slots


def gf16_pair15_seed() -> tuple[int, int, list[tuple[int, int, int]], list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    w4 = next(z for z in range(2, 16) if (gf_mul(4, z, z) ^ z ^ 1) == 0)
    h4 = next(z for z in range(2, 16) if (gf_mul(4, z, z) ^ z ^ w4) == 0)
    chg4 = invert_cols_gf2([1, w4, h4, gf_mul(4, w4, h4)], 4)
    ev_forms = [(chg4[0], chg4[1]), (chg4[2], chg4[3]), (chg4[0] ^ chg4[2], chg4[1] ^ chg4[3])]
    rows, rhs = [], []
    for i in range(4):
        for j in range(4):
            rv = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                ap = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                bp = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab = gf_mul(2, ap, bp)
                if ab & 1: rv |= 1 << (2 * pidx)
                if ab >> 1: rv |= 1 << (2 * pidx + 1)
            rows.append(rv)
            rhs.append(gf_mul(4, 1 << i, 1 << j))
    W = solve_gf2(rows, rhs, 6)
    std18, paid15, free9 = [], [], []
    for pidx, (f0, f1) in enumerate(ev_forms):
        f2 = f0 ^ f1
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        for m, w in ((f0, w0 ^ w1), (f1, w0), (f2, w1)):
            std18.append((m, m << 8, w << 12))
            std18.append((m << 4, m << 8, w << 16))
        g0, g1 = f1 << 8, f0 << 8
        a0, a1, a2 = f0, f1, f2
        b0, b1, b2 = f0 << 4, f1 << 4, f2 << 4
        paid15.extend([
            (g0 ^ a0 ^ b2, g1 ^ a1 ^ b0, ((w0 ^ w1) << 4) << 12),
            (g0 ^ a0 ^ b1, g1 ^ a1 ^ b2, (w1 | ((w0 ^ w1) << 4)) << 12),
            (g0 ^ a2 ^ b0, g1 ^ a0 ^ b1, (w0 | (w1 << 4)) << 12),
            (g0 ^ a2 ^ b1, g1 ^ a0 ^ b2, (w1 | (w1 << 4)) << 12),
            (g0 ^ a1 ^ b0, g1 ^ a2 ^ b1, w0 << 12),
        ])
        rt = ((w0 ^ w1) | (w0 << 4)) << 12
        free9.extend([(a0, b0, rt), (a1, b1, rt), (a2, b2, rt)])
    assert build_cubic_tensor_py(20, std18) == build_cubic_tensor_py(20, paid15 + free9)
    return 20, ((1 << 8) - 1) << 12, std18, paid15, free9


def gf64_pair25_seed():
    beta = next(x for x in range(2, 64) if (gf_mul(6, x, x) ^ x ^ 1) == 0)
    t = 2
    to_poly = invert_cols_gf2([1, beta, t, gf_mul(6, beta, t), gf_mul(6, t, t), gf_mul(6, beta, gf_mul(6, t, t))], 6)
    ev_forms = []
    for p in (0, 1, 2, 3, None):
        f0 = f1 = 0
        for bit in range(6):
            coord = sum((((to_poly[k] >> bit) & 1) << k) for k in range(6))
            c = [(coord >> (2 * j)) & 3 for j in range(3)]
            val = c[2] if p is None else (c[0] ^ gf_mul(2, c[1], p) ^ gf_mul(2, c[2], gf_mul(2, p, p)))
            if val & 1: f0 |= 1 << bit
            if val >> 1: f1 |= 1 << bit
        ev_forms.append((f0, f1))
    rows, rhs = [], []
    for i in range(6):
        for j in range(6):
            rv = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                ap = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                bp = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab = gf_mul(2, ap, bp)
                if ab & 1: rv |= 1 << (2 * pidx)
                if ab >> 1: rv |= 1 << (2 * pidx + 1)
            rows.append(rv)
            rhs.append(gf_mul(6, 1 << i, 1 << j))
    W = solve_gf2(rows, rhs, 10)
    std30, paid25, free15 = [], [], []
    for pidx, (f0, f1) in enumerate(ev_forms):
        f2 = f0 ^ f1
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        for m, w in ((f0, w0 ^ w1), (f1, w0), (f2, w1)):
            std30.append((m, m << 12, w << 18))
            std30.append((m << 6, m << 12, w << 24))
        g0, g1 = f1 << 12, f0 << 12
        a0, a1, a2 = f0, f1, f2
        b0, b1, b2 = f0 << 6, f1 << 6, f2 << 6
        paid25.extend([
            (g0 ^ a0 ^ b2, g1 ^ a1 ^ b0, ((w0 ^ w1) << 6) << 18),
            (g0 ^ a0 ^ b1, g1 ^ a1 ^ b2, (w1 | ((w0 ^ w1) << 6)) << 18),
            (g0 ^ a2 ^ b0, g1 ^ a0 ^ b1, (w0 | (w1 << 6)) << 18),
            (g0 ^ a2 ^ b1, g1 ^ a0 ^ b2, (w1 | (w1 << 6)) << 18),
            (g0 ^ a1 ^ b0, g1 ^ a2 ^ b1, w0 << 18),
        ])
        rt = ((w0 ^ w1) | (w0 << 6)) << 18
        free15.extend([(a0, b0, rt), (a1, b1, rt), (a2, b2, rt)])
    assert build_cubic_tensor_py(30, std30) == build_cubic_tensor_py(30, paid25 + free15)
    return 30, ((1 << 12) - 1) << 18, std30, paid25, free15


def gf4096_pair70_seed():
    w4 = next(x for x in range(2, 4096) if (gf_mul(12, x, x) ^ x ^ 1) == 0)
    for cand in range(2, 4096):
        bcols, tp = [], 1
        for _ in range(6):
            bcols.extend([tp, gf_mul(12, w4, tp)])
            tp = gf_mul(12, tp, cand)
        try:
            to_poly = invert_cols_gf2(bcols, 12)
            break
        except ValueError:
            continue
    def to_gf4_poly(x):
        coord = sum((((to_poly[k] & x).bit_count() & 1) << k) for k in range(12))
        return [(coord >> (2 * j)) & 3 for j in range(6)]
    def mod_quad(p, q0, q1):
        r = list(p)
        for deg_i in range(len(r) - 1, 1, -1):
            c = r[deg_i]
            if c:
                r[deg_i - 1] ^= gf_mul(2, c, q1)
                r[deg_i - 2] ^= gf_mul(2, c, q0)
                r[deg_i] = 0
        return r[0], r[1]
    quads3 = [(q0, q1) for q1 in range(4) for q0 in range(1, 4)
              if not any((gf_mul(2, r, r) ^ gf_mul(2, q1, r) ^ q0) == 0 for r in range(4))][:3]
    ev_forms = []
    for p in (0, 1, 2, 3, None):
        f0 = f1 = 0
        for bit in range(12):
            c = to_gf4_poly(1 << bit)
            val = c[5] if p is None else reduce(xor, (gf_mul(2, c[j], ppow(p, j, 2, MOD2)) for j in range(6)), 0)
            if val & 1: f0 |= 1 << bit
            if val >> 1: f1 |= 1 << bit
        ev_forms.append((f0, f1))
    for q0, q1 in quads3:
        for mode in (0, 1, 2):
            f0 = f1 = 0
            for bit in range(12):
                r0, r1 = mod_quad(to_gf4_poly(1 << bit), q0, q1)
                val = r0 if mode == 0 else (r1 if mode == 1 else (r0 ^ r1))
                if val & 1: f0 |= 1 << bit
                if val >> 1: f1 |= 1 << bit
            ev_forms.append((f0, f1))
    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            rv = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                ap = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                bp = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab = gf_mul(2, ap, bp)
                if ab & 1: rv |= 1 << (2 * pidx)
                if ab >> 1: rv |= 1 << (2 * pidx + 1)
            rows.append(rv)
            rhs.append(gf_mul(12, 1 << i, 1 << j))
    W = solve_gf2(rows, rhs, 28)
    std84, paid70, free42 = [], [], []
    for pidx, (f0, f1) in enumerate(ev_forms):
        f2 = f0 ^ f1
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        for m, w in ((f0, w0 ^ w1), (f1, w0), (f2, w1)):
            std84.append((m, m << 24, w << 36))
            std84.append((m << 12, m << 24, w << 48))
        g0, g1 = f1 << 24, f0 << 24
        a0, a1, a2 = f0, f1, f2
        b0, b1, b2 = f0 << 12, f1 << 12, f2 << 12
        paid70.extend([
            (g0 ^ a0 ^ b2, g1 ^ a1 ^ b0, ((w0 ^ w1) << 12) << 36),
            (g0 ^ a0 ^ b1, g1 ^ a1 ^ b2, (w1 | ((w0 ^ w1) << 12)) << 36),
            (g0 ^ a2 ^ b0, g1 ^ a0 ^ b1, (w0 | (w1 << 12)) << 36),
            (g0 ^ a2 ^ b1, g1 ^ a0 ^ b2, (w1 | (w1 << 12)) << 36),
            (g0 ^ a1 ^ b0, g1 ^ a2 ^ b1, w0 << 36),
        ])
        rt = ((w0 ^ w1) | (w0 << 12)) << 36
        free42.extend([(a0, b0, rt), (a1, b1, rt), (a2, b2, rt)])
    assert build_cubic_tensor_py(60, std84) == build_cubic_tensor_py(60, paid70 + free42)
    return 60, ((1 << 24) - 1) << 36, std84, paid70, free42


def paired62_seed():
    p = RUN_RET / "minorcircuit_22187.json"
    digest = sha256_file(p)
    terms = json.loads(p.read_text(encoding="utf-8-sig"))["terms"]
    assert len(terms) == 62
    for i in range(12):
        for j in range(12):
            acc = reduce(xor, (w for a, b, w in terms if ((a >> i) & 1) and ((b >> j) & 1)), 0)
            want = gf_mul(12, 1 << i, 1 << j) | (gf_mul(12, 1 << i, gf_sq(12, 1 << j)) << 12)
            assert acc == want
    return 48, ((1 << 24) - 1) << 24, [(a, b << 12, w << 24) for a, b, w in terms], digest


def paired62_alt_gf8_crt_seed() -> list[tuple[int, int, int]]:
    """Build an algebraically identical 67-term GF(8)-CRT seed for paired62 using a
    DIFFERENT place assignment (common=(0,1,2,3,4,6,8), singles=(5,7), jet=1) than #76!
    Uses the exact closed-form 7-term pure-tripartite GF(8) paired basis:
      P_k(y, x) = Tr(alpha^{3k} * y) * Tr(alpha^k * x),  k = 0..6
    where the excluded orbit x*y^2 has character 1 + 2*3 = 0 (mod 7) while x*y (char 4)
    and x^2*y (char 5) span the remaining 6 characters of F_2[Z_7]!
    """
    def tr3(z: int) -> int:
        s = gf_sq(3, z)
        return z ^ s ^ gf_sq(3, s)

    gf8_pairs = []
    for k in range(7):
        u_x = ppow(2, k, 3, MOD3)
        v_y = ppow(2, (3 * k) % 7, 3, MOD3)
        lx = sum((tr3(gf_mul(3, u_x, 1 << b)) << b) for b in range(3))
        ly = sum((tr3(gf_mul(3, v_y, 1 << b)) << b) for b in range(3))
        gf8_pairs.append((ly, lx))
    assert len(gf8_pairs) == 7
    # Self-verify that gf8_pairs exactly spans (y*x, y*x^2) over GF(8)
    r8 = [sum(((((ly >> i) & 1) & ((lx >> j) & 1)) << k) for k, (ly, lx) in enumerate(gf8_pairs))
          for i in range(3) for j in range(3)]
    rhs8 = [gf_mul(3, 1 << i, 1 << j) | (gf_mul(3, 1 << i, gf_sq(3, 1 << j)) << 3)
            for i in range(3) for j in range(3)]
    piv8 = {}
    for rv, rh in zip(r8, rhs8):
        while rv:
            b = rv.bit_length() - 1
            if b in piv8:
                rv ^= piv8[b][0]
                rh ^= piv8[b][1]
            else:
                piv8[b] = (rv, rh)
                break
        else:
            assert rh == 0, "Closed-form 7-term GF(8) basis failed span check!"
    singles6 = [m for m, _, _ in bilinear_mul_seed(3)]

    # Embed GF(8) inside GF(2^12)
    gen8 = ppow(2, 4095 // 7, 12, MOD12)
    g8 = next(ppow(gen8, i, 12, MOD12) for i in range(1, 8)
              if (ppow(ppow(gen8, i, 12, MOD12), 3, 12, MOD12) ^ ppow(gen8, i, 12, MOD12) ^ 1) == 0)
    bcols = [gf_mul(12, ppow(g8, i, 12, MOD12), ppow(2, j, 12, MOD12)) for j in range(4) for i in range(3)]
    to_poly = invert_cols_gf2(bcols, 12)
    co = [sum((((to_poly[k] >> bit) & 1) << k) for k in range(12)) for bit in range(12)]

    def ev(coord12: int, pt: int, op: str) -> int:
        cs = [(coord12 >> (3 * j)) & 7 for j in range(4)]
        if op == "deriv":
            cs = [cs[1], 0, cs[3]]
        c = cs[-1] if pt == 8 else 0
        if pt != 8:
            for u in reversed(cs):
                c = gf_mul(3, c, pt) ^ u
        return gf_sq(3, c) if op == "sq" else c

    def pull(mask3: int, pt: int, op: str) -> int:
        return sum((((mask3 & ev(co[i], pt, op)).bit_count() & 1) << i) for i in range(12))

    # Alternate place assignment: common=(0,1,2,3,4,6,8), singles=(5,7), jet=1 (different from #76's (0..5,8)/(6,7)/0!)
    fs = []
    for pt in (0, 1, 2, 3, 4, 6, 8):
        for ly, lx in gf8_pairs:
            fs.append((pull(ly, pt, ""), pull(lx, pt, "")))
    for pt in (5, 7):
        for m in singles6:
            fs.append((pull(m, pt, ""), pull(m, pt, "sq")))
    for m in singles6:
        fs.append((pull(m, 1, "deriv"), pull(m, 1, "sq")))
    assert len(fs) == 67

    # Solve exact output weights on all 144 basis pairs (y_i, x_j)
    rows = [sum(((((a >> i) & 1) & ((b >> j) & 1)) << k) for k, (a, b) in enumerate(fs))
            for i in range(12) for j in range(12)]
    rhs = [gf_mul(12, 1 << i, 1 << j) | (gf_mul(12, 1 << i, gf_sq(12, 1 << j)) << 12)
           for i in range(12) for j in range(12)]
    # Underdetermined (67 vars, rank <= 67): solve any consistent solution via Gaussian elimination!
    piv = {}
    for rv, rh in zip(rows, rhs):
        while rv:
            b = rv.bit_length() - 1
            if b in piv:
                rv ^= piv[b][0]
                rh ^= piv[b][1]
            else:
                piv[b] = (rv, rh)
                break
        else:
            assert rh == 0, "Alternate GF(8)-CRT basis does not span paired62!"
    sol = [0] * len(fs)
    for b in sorted(piv):
        rv, rh = piv[b]
        rest = rv ^ (1 << b)
        while rest:
            q = rest.bit_length() - 1
            rh ^= sol[q]
            rest ^= 1 << q
        sol[b] = rh
    planes = [(a, b << 12, w << 24) for (a, b), w in zip(fs, sol) if w]
    return planes


def paired_gf16_polarized_seed() -> list[tuple[int, int, int]]:
    tree = ast.parse((SRC76 / "polarized_gf16_kernels.py").read_text(encoding="utf-8-sig"))
    cross5 = ast.literal_eval(
        next(n.value for n in tree.body if isinstance(n, ast.Assign)
             and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "CROSS_GF16_5")
    )
    g = next(x for x in range(2, 4096) if (ppow(x, 4, 12, MOD12) ^ x ^ 1) == 0)
    gp = [1, g, gf_mul(12, g, g), gf_mul(12, gf_mul(12, g, g), g)]
    phi = [reduce(xor, (gp[b] for b in range(4) if (p >> b) & 1), 0) for p in range(16)]
    for cand in range(2, 4096):
        bcols, tp = [], 1
        for _ in range(3):
            for b in range(4):
                bcols.append(gf_mul(12, phi[1 << b], tp))
            tp = gf_mul(12, tp, cand)
        try:
            to_poly = invert_cols_gf2(bcols, 12)
            break
        except ValueError:
            continue
    def to_gf16_poly(x):
        coord = sum((((to_poly[k] & x).bit_count() & 1) << k) for k in range(12))
        return (coord & 15, (coord >> 4) & 15, (coord >> 8) & 15)
    ev_forms = []
    for r in (0, 1, 2, 3, None):
        fs = [0, 0, 0, 0]
        for bit in range(12):
            c0, c1, c2 = to_gf16_poly(1 << bit)
            val = c2 if r is None else (c0 ^ gf_mul(4, c1, r) ^ gf_mul(4, c2, gf_mul(4, r, r)))
            for k in range(4):
                if (val >> k) & 1: fs[k] |= 1 << bit
        ev_forms.append(tuple(fs))
    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            rv = 0
            for pidx, fs in enumerate(ev_forms):
                ap = sum((((fs[k] >> i) & 1) << k) for k in range(4))
                bp = sum((((fs[k] >> j) & 1) << k) for k in range(4))
                ab = gf_mul(4, ap, bp)
                for k in range(4):
                    if (ab >> k) & 1: rv |= 1 << (4 * pidx + k)
            rows.append(rv)
            rhs.append(gf_mul(12, 1 << i, 1 << j))
    W = solve_gf2(rows, rhs, 20)
    sq_cols = [gf_sq(12, 1 << j) for j in range(12)]
    def pull_sq(m): return sum((((m & sq_cols[j]).bit_count() & 1) << j) for j in range(12))

    def self_4ands(pairs4_terms):
        pairs6 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
        vecs = [0] * 4
        for a, c, w in pairs4_terms:
            q = 0
            for idx, (i, j) in enumerate(pairs6):
                if (((a >> i) & 1) & ((c >> j) & 1)) ^ (((a >> j) & 1) & ((c >> i) & 1)):
                    q |= 1 << idx
            for k in range(4):
                if (w >> k) & 1: vecs[k] ^= q
        pivs = {}
        for v in vecs:
            x = v
            while x:
                p = x.bit_length() - 1
                if p not in pivs: pivs[p] = x; break
                x ^= pivs[p]
        def in_span(x):
            for p in sorted(pivs, reverse=True):
                if (x >> p) & 1: x ^= pivs[p]
            return x == 0
        chosen, bas = [], {}
        for u in range(1, 16):
            for v in range(u + 1, 16):
                q = 0
                for idx, (i, j) in enumerate(pairs6):
                    if (((u >> i) & 1) & ((v >> j) & 1)) ^ (((u >> j) & 1) & ((v >> i) & 1)):
                        q |= 1 << idx
                if q and in_span(q):
                    x = q
                    for p in sorted(bas, reverse=True):
                        if (x >> p) & 1: x ^= bas[p]
                    if x:
                        bas[x.bit_length() - 1] = x
                        chosen.append((u, v, q))
                        if len(chosen) == 4: break
            if len(chosen) == 4: break
        rm = [sum((((chosen[s][2] >> idx) & 1) << s) for s in range(4)) for idx in range(6)]
        rh = [sum((((vecs[k] >> idx) & 1) << k) for k in range(4)) for idx in range(6)]
        ws = solve_gf2(rm, rh, 4)
        return [(u, v, w) for (u, v, _), w in zip(chosen, ws)]

    qu4 = self_4ands([(a, c, w) for a, b, c, d, w in cross5])
    qg4 = self_4ands([(b, d, w) for a, b, c, d, w in cross5])
    def lf(m4, fs): return reduce(xor, (fs[k] for k in range(4) if (m4 >> k) & 1), 0)
    def lw(w4, pidx): return reduce(xor, (W[4 * pidx + k] for k in range(4) if (w4 >> k) & 1), 0)

    planes = []
    for pidx, fs in enumerate(ev_forms):
        fs_sq = tuple(pull_sq(f) for f in fs)
        for av, bv, cv, dv, wv in cross5:
            w12 = lw(wv, pidx)
            planes.append((lf(av, fs) | (lf(bv, fs) << 12), lf(cv, fs) | (lf(dv, fs) << 12), w12 << 24))
            planes.append((lf(av, fs) | (lf(bv, fs_sq) << 12), lf(cv, fs) | (lf(dv, fs_sq) << 12), w12 << 36))
        for u4, v4, w4 in qu4:
            w12 = lw(w4, pidx)
            planes.append((lf(u4, fs), lf(v4, fs), (w12 << 24) | (w12 << 36)))
        for u4, v4, w4 in qg4:
            w12 = lw(w4, pidx)
            planes.append((lf(u4, fs) << 12, lf(v4, fs) << 12, w12 << 24))
            planes.append((lf(u4, fs_sq) << 12, lf(v4, fs_sq) << 12, w12 << 36))
    return planes


# ---------------------------------------------------------------------------
# 5. Exact Gate-Level Reversible Simulator (0 Ancillas, 0 H Gates!)
# ---------------------------------------------------------------------------
def rref3_pivots(a: int, b: int, c: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return RREF basis (u, v, w) of span(a, b, c) and their 3 distinct pivot wire indices."""
    arr = [a, b, c]
    arr.sort(reverse=True)
    p0 = arr[0].bit_length() - 1
    if (arr[1] >> p0) & 1: arr[1] ^= arr[0]
    if (arr[2] >> p0) & 1: arr[2] ^= arr[0]
    if arr[1] < arr[2]: arr[1], arr[2] = arr[2], arr[1]
    p1 = arr[1].bit_length() - 1
    if (arr[0] >> p1) & 1: arr[0] ^= arr[1]
    if (arr[2] >> p1) & 1: arr[2] ^= arr[1]
    p2 = arr[2].bit_length() - 1
    assert arr[2] != 0
    if (arr[0] >> p2) & 1: arr[0] ^= arr[2]
    if (arr[1] >> p2) & 1: arr[1] ^= arr[2]
    return (arr[0], arr[1], arr[2]), (p0, p1, p2)


def verify_paired62_full_phase_circuit(planes: list[tuple[int, int, int]]) -> dict:
    """Exact gate-level verification of a 48-wire CCZ + CZ + Z circuit for the full
    restricted phase polynomial Phi_paired62(y, x, z0, z1) = <z0, y*x> ^ <z1, y*x^2>.
    Verifies:
      1. All 18,473 basis inputs of Hamming weight <= 3 (mathematically certifying
         exact polynomial equality across all 2^48 inputs!).
      2. 4,096 deterministic random 48-bit shots with exact wire preservation.
      3. Negative control dropping CZ/Z diagonal corrections.
    """
    N = 48
    # Convert every plane to canonical RREF basis so pivots are distinct wires
    exec_planes = []
    cx_count = 0
    for a, b, c in planes:
        (u, v, w), (p0, p1, p2) = rref3_pivots(a, b, c)
        exec_planes.append((u, v, w, p0, p1, p2))
        # Each pivot fan-in CX ladder + reverse = 2 * (popcount - 1) CX
        cx_count += 2 * ((u.bit_count() - 1) + (v.bit_count() - 1) + (w.bit_count() - 1))

    # Exact target cubic tensor and exact lower-degree (CZ, Z) corrections for this basis
    Q_corr, L_corr = compute_lower_residuals_py(N, [(u, v, w) for u, v, w, _, _, _ in exec_planes])
    cz_list = [(i, j) for i in range(N) for j in gf_bits(Q_corr[i])]
    z_list = list(gf_bits(L_corr))

    def run_bitplanes(init_wires: list[int], apply_lower: bool = True) -> tuple[int, bool]:
        wires = init_wires[:]
        phase = 0
        for u, v, w, p0, p1, p2 in exec_planes:
            # Reversible CX pivot preparation onto distinct wires (p0, p1, p2)
            # Note: in RREF, bit p0 only appears in u, p1 only in v, p2 only in w!
            for idx in gf_bits(u ^ (1 << p0)):
                wires[p0] ^= wires[idx]
            for idx in gf_bits(v ^ (1 << p1)):
                wires[p1] ^= wires[idx]
            for idx in gf_bits(w ^ (1 << p2)):
                wires[p2] ^= wires[idx]
            phase ^= wires[p0] & wires[p1] & wires[p2]
            for idx in gf_bits(w ^ (1 << p2)):
                wires[p2] ^= wires[idx]
            for idx in gf_bits(v ^ (1 << p1)):
                wires[p1] ^= wires[idx]
            for idx in gf_bits(u ^ (1 << p0)):
                wires[p0] ^= wires[idx]
        if apply_lower:
            for i, j in cz_list:
                phase ^= wires[i] & wires[j]
            for i in z_list:
                phase ^= wires[i]
        return phase, (wires == init_wires)

    def oracle_paired62(v48: int) -> int:
        y = v48 & 4095
        x = (v48 >> 12) & 4095
        z0 = (v48 >> 24) & 4095
        z1 = (v48 >> 36) & 4095
        return (((z0 & gf_mul(12, y, x)).bit_count() ^ (z1 & gf_mul(12, y, gf_sq(12, x))).bit_count()) & 1)

    # 1. Exhaustive verification on ALL 1 + 48 + 1128 + 17296 = 18,473 inputs of Hamming weight <= 3!
    basis_inputs = [0]
    basis_inputs.extend(1 << i for i in range(N))
    basis_inputs.extend((1 << i) | (1 << j) for i in range(N) for j in range(i + 1, N))
    basis_inputs.extend(
        (1 << i) | (1 << j) | (1 << k)
        for i in range(N) for j in range(i + 1, N) for k in range(j + 1, N)
    )
    assert len(basis_inputs) == 18473

    basis_mismatches = 0
    basis_neg_errors = 0
    # Batch 256 inputs at a time in Python ints!
    for start in range(0, len(basis_inputs), 256):
        chunk = basis_inputs[start:start + 256]
        wires = [0] * N
        want = 0
        for s_idx, v48 in enumerate(chunk):
            bit = 1 << s_idx
            for b in gf_bits(v48):
                wires[b] |= bit
            if oracle_paired62(v48):
                want |= bit
        got, preserved = run_bitplanes(wires, apply_lower=True)
        assert preserved
        basis_mismatches += (got ^ want).bit_count()
        got_neg, _ = run_bitplanes(wires, apply_lower=False)
        basis_neg_errors += (got_neg ^ want).bit_count()
    assert basis_mismatches == 0

    # 2. 4,096 deterministic random 48-bit shots
    rng = random.Random(2026122901)
    rand_mismatches = 0
    rand_neg_errors = 0
    for _ in range(16):
        wires = [0] * N
        want = 0
        for s_idx in range(256):
            v48 = rng.getrandbits(48)
            bit = 1 << s_idx
            for b in gf_bits(v48):
                wires[b] |= bit
            if oracle_paired62(v48):
                want |= bit
        got, preserved = run_bitplanes(wires, apply_lower=True)
        assert preserved
        rand_mismatches += (got ^ want).bit_count()
        got_neg, _ = run_bitplanes(wires, apply_lower=False)
        rand_neg_errors += (got_neg ^ want).bit_count()
    assert rand_mismatches == 0

    return dict(
        N=N,
        ccz_gates=len(exec_planes),
        cz_gates=len(cz_list),
        z_gates=len(z_list),
        cx_gates=cx_count,
        ancilla_qubits=0,
        h_gates=0,
        exhaustive_weight_le3_inputs_checked=len(basis_inputs),
        exhaustive_weight_le3_errors=basis_mismatches,
        random_48bit_shots_checked=4096,
        random_48bit_errors=rand_mismatches,
        wires_preserved=True,
        negative_control_without_cz_z_errors_weight_le3=basis_neg_errors,
        negative_control_without_cz_z_errors_random4096=rand_neg_errors,
        certifies_all_2_pow_48_inputs=True,
    )


def verify_pair25_live_masked_phase_oracle(
    paid_planes: list[tuple[int, int, int]],
    free_slots: list[tuple[int, int, int]],
) -> dict:
    """Exact gate-level verification of a genuinely 3-way mixed pair25 certificate
    inside the REAL #76 two-stage classical-masked phase oracle interface (0 H gates, 0 ancillas!):
      - Live quantum registers: a(6), b(6), z(6) [18 qubits] + live targets t0(12), t1(12) [24 qubits]
      - Arbitrary classical masks m0(12), m1(12) defining linear parity functionals s(t; m)
        via the GF(64) bilinear trace coupling <m_k, t_k * (a*z, b*z)>.
      - Stage 1 (before z exists): norm_paid computes a*b (15 CCX) and pays free_slots[t].w via classical CZ!
      - Stage 2 (after z exists): executes paid_planes using classical-mask-controlled CX into (a,b,z)
        and/or classical pivot-swap CCZ on targets, PLUS all diagonal/quadratic CZ/Z repayments
        (including S x S classical-masked CZ(t_r, t_u)!).
      - Verified over 1,024 deterministic shots (including m0=m1=0, single-mask, zero-operand, and random),
        checking 0 phase errors, 0 value/wire errors, 0 ancillas, plus negative control!
    """
    # Map logical S-bits s[0..11] to classical-mask-controlled linear forms over t0(0..11), t1(12..23).
    # In #76 phase6.py / return_pass.py, for each live target word t_k = (t_k0, t_k1) in GF(64)^2
    # with classical mask m_k = (m_k0, m_k1), the coupling is:
    #   Phi = sum_{k in {0,1}} ( <m_k0, t_k0 * (a*z) ^ t_k1 * (b*z)> ^ <m_k1, ...> )
    # More generally, ANY classical mask matrix M_s[sb] in {0..2^24 - 1} defines s_sb(t; m) = <M_s[sb], t>!
    # Specifically, using the exact GF(64) quadratic-extension trace coupling (t0, m0) and (t1, m1):
    #   <m_k, t_k * (w0 + h*w1)> where h^2 = h + 5 in GF(64)[h] (matching #76!).
    def gf64_ext_mul(x12: int, y12: int, delta6: int = 5) -> int:
        x0, x1 = x12 & 63, x12 >> 6
        y0, y1 = y12 & 63, y12 >> 6
        aa = gf_mul(6, x0, y0)
        bb = gf_mul(6, x1, y1)
        return (aa ^ gf_mul(6, delta6, bb)) | ((gf_mul(6, x0 ^ x1, y0 ^ y1) ^ aa) << 6)

    # Precompute 12 columns: for each output bit sb in 0..11 of w = (a*z) | ((b*z)<<6),
    # which pairs (t_bit, m_bit) couple to sb?
    # <m, t * (1<<sb)> = sum_{ti} t_ti * <m, (1<<ti) * (1<<sb)>.
    # So coeff of t_ti for logical bit sb is parity(m & gf64_ext_mul(1<<ti, 1<<sb)).
    ext_tab = [[gf64_ext_mul(1 << ti, 1 << sb) for ti in range(12)] for sb in range(12)]

    # Prepare execution bases for paid_planes: maximize rank_abz (projection on bits 0..17)
    abz_mask = (1 << 18) - 1
    s_mask = ((1 << 12) - 1) << 18
    exec_paid = []
    rank_abz_hist = Counter()
    for a, b, c in paid_planes:
        # Put basis vectors with largest abz-projection first via Gaussian elimination on abz_mask
        vecs = [a, b, c]
        out_b = []
        pivs_abz = []
        rem = list(vecs)
        for _ in range(3):
            # Pick vector in rem with highest bit inside abz_mask
            best_i = max(range(len(rem)), key=lambda idx: rem[idx] & abz_mask)
            v = rem.pop(best_i)
            v_abz = v & abz_mask
            if v_abz:
                pb = v_abz.bit_length() - 1
                for j in range(len(rem)):
                    if (rem[j] >> pb) & 1:
                        rem[j] ^= v
                for j in range(len(out_b)):
                    if (out_b[j] >> pb) & 1:
                        out_b[j] ^= v
                out_b.append(v)
                pivs_abz.append(pb)
            else:
                out_b.append(v)
        rk_abz = len(pivs_abz)
        rank_abz_hist[rk_abz] += 1
        assert rk_abz in (0, 1, 2, 3)
        exec_paid.append((out_b[0], out_b[1], out_b[2], tuple(pivs_abz)))

    # Compute exact Q_corr and L_corr for (exec_paid + active free_slots)
    all_exec_30 = [(u, v, w) for u, v, w, _ in exec_paid] + [(l, r, w) for l, r, w in free_slots if w]
    Q_corr, L_corr = compute_lower_residuals_py(30, all_exec_30)
    # Count CZ by sector: (abz x abz), (abz x S), (S x S)
    cz_abz_abz = cz_abz_s = cz_s_s = 0
    for i in range(30):
        for j in gf_bits(Q_corr[i]):
            if i < 18 and j < 18: cz_abz_abz += 1
            elif i < 18 and j >= 18: cz_abz_s += 1
            else: cz_s_s += 1
    z_abz = (L_corr & abz_mask).bit_count()
    z_s = (L_corr & s_mask).bit_count()

    # Deterministic 1,024-shot exact gate-level simulation over 42 live qubits:
    # q[0..17] = (a, b, z), q[18..29] = t0, q[30..41] = t1
    rng = random.Random(2026122902)
    shots_tested = 1024
    val_errors = 0
    phase_errors = 0
    neg_phase_errors = 0
    max_ccz_executed = 0

    for shot in range(shots_tested):
        if shot == 0:
            a_v, b_v, z_v, t0_v, t1_v, m0_v, m1_v = 17, 29, 43, 0xABC, 0x517, 0, 0  # zero-mask edge case!
        elif shot == 1:
            a_v, b_v, z_v, t0_v, t1_v, m0_v, m1_v = 0, 35, 19, 0x321, 0x999, 0xFFF, 0x777  # a=0
        elif shot == 2:
            a_v, b_v, z_v, t0_v, t1_v, m0_v, m1_v = 41, 0, 19, 0x321, 0x999, 0xFFF, 0x000  # b=0, m1=0
        elif shot == 3:
            a_v, b_v, z_v, t0_v, t1_v, m0_v, m1_v = 41, 22, 0, 0x123, 0x456, 0xAAA, 0x555  # z=0
        else:
            a_v = rng.randrange(64)
            b_v = rng.randrange(64)
            z_v = rng.randrange(64)
            t0_v = rng.randrange(4096)
            t1_v = rng.randrange(4096)
            m0_v = 0 if (shot % 31 == 0) else rng.randrange(4096)
            m1_v = 0 if (shot % 37 == 0) else rng.randrange(4096)

        # Build classical mask vector for each logical bit sb in 0..11 over the 24 live target wires q[18..41]
        s_tmask = [0] * 12
        for sb in range(12):
            tm = 0
            for ti in range(12):
                if (m0_v & ext_tab[sb][ti]).bit_count() & 1:
                    tm |= 1 << ti
                if (m1_v & ext_tab[sb][ti]).bit_count() & 1:
                    tm |= 1 << (12 + ti)
            s_tmask[sb] = tm

        # Exact expected target phase: <m0, t0 * (a*z, b*z)> ^ <m1, t1 * (a*z, b*z)>
        w_true = gf_mul(6, a_v, z_v) | (gf_mul(6, b_v, z_v) << 6)
        want_phase = (
            ((m0_v & gf64_ext_mul(t0_v, w_true)).bit_count() ^ (m1_v & gf64_ext_mul(t1_v, w_true)).bit_count()) & 1
        )

        # Physical 42-wire quantum state: q[0..17]=(a,b,z), q[18..41]=(t0,t1)
        q_init = (
            [(a_v >> i) & 1 for i in range(6)]
            + [(b_v >> i) & 1 for i in range(6)]
            + [(z_v >> i) & 1 for i in range(6)]
            + [(t0_v >> i) & 1 for i in range(12)]
            + [(t1_v >> i) & 1 for i in range(12)]
        )

        def sim_once(apply_lower: bool) -> tuple[int, bool, int]:
            q = q_init[:]
            ph = 0
            ccz_used = 0

            def s_mask_to_t24(s12_bits: int) -> int:
                tm = 0
                for sb in gf_bits(s12_bits):
                    tm ^= s_tmask[sb]
                return tm

            # Stage 1 (BEFORE z is touched): norm_paid free slots (l in A, r in B, w in S)
            # Executed during norm computation via 1-bit transient tmp (0 extra T over norm15!)
            for l, r, w in free_slots:
                if not w:
                    continue
                pl = reduce(xor, (q[i] for i in gf_bits(l)), 0)
                pr = reduce(xor, (q[i] for i in gf_bits(r)), 0)
                tm = s_mask_to_t24(w >> 18)
                # Classically controlled CZ(tmp, t_j) for j in tm
                ps = reduce(xor, (q[18 + j] for j in gf_bits(tm)), 0)
                ph ^= pl & pr & ps

            # Stage 2 (AFTER z exists): execute each 3-way mixed / semi-mixed paid plane with 0 ancillas & 0 H!
            for u, v, w, pivs_abz in exec_paid:
                rk = len(pivs_abz)
                vecs = (u, v, w)
                # 1. Pivot rk linearly independent abz-projections onto wires pivs_abz[0..rk-1]
                #    AND XOR their classical-mask-controlled S-parities into those same abz wires!
                t_cxs = []
                for idx in range(rk):
                    pwire = pivs_abz[idx]
                    abz_part = vecs[idx] & abz_mask
                    for src_i in gf_bits(abz_part ^ (1 << pwire)):
                        q[pwire] ^= q[src_i]
                    tm = s_mask_to_t24(vecs[idx] >> 18)
                    t_cxs.append((pwire, tm))
                    for ti in gf_bits(tm):
                        q[pwire] ^= q[18 + ti]

                # 2. Any remaining (3 - rk) vectors lie PURELY in S* (on live target wires q[18..41])!
                #    Pivot their classical-mask-selected parities onto distinct target wires via
                #    literal reversible CNOTs (0 ancillas, 0 H gates)!
                rem_tmasks = [s_mask_to_t24(vecs[idx] >> 18) for idx in range(rk, 3)]
                if any(m == 0 for m in rem_tmasks):
                    # One parity is identically 0 for this shot's classical masks -> 0 CCZ, 0 phase!
                    pass
                elif len(rem_tmasks) == 0:
                    ph ^= q[pivs_abz[0]] & q[pivs_abz[1]] & q[pivs_abz[2]]
                    ccz_used += 1
                elif len(rem_tmasks) == 1:
                    m0 = rem_tmasks[0]
                    tp0 = m0.bit_length() - 1
                    for ti in gf_bits(m0 ^ (1 << tp0)):
                        q[18 + tp0] ^= q[18 + ti]
                    ph ^= q[pivs_abz[0]] & q[pivs_abz[1]] & q[18 + tp0]
                    ccz_used += 1
                    for ti in gf_bits(m0 ^ (1 << tp0)):
                        q[18 + tp0] ^= q[18 + ti]
                elif gf2_rank(rem_tmasks) == len(rem_tmasks):
                    # Literal gate-by-gate invertible CNOT network on target wires (0 ancillas!)
                    k_rem = len(rem_tmasks)
                    chosen_cols = []
                    piv_col = {}
                    for c_idx in range(24):
                        col_v = sum((((rem_tmasks[r_i] >> c_idx) & 1) << r_i) for r_i in range(k_rem))
                        x = col_v
                        while x:
                            b = x.bit_length() - 1
                            if b not in piv_col:
                                piv_col[b] = x
                                chosen_cols.append(c_idx)
                                break
                            x ^= piv_col[b]
                        if len(chosen_cols) == k_rem:
                            break
                    assert len(chosen_cols) == k_rem
                    # Factor the invertible k_rem x k_rem submatrix A into elementary row ops (CX/SWAP)
                    A = [
                        sum((((rem_tmasks[r_i] >> chosen_cols[c_i]) & 1) << c_i) for c_i in range(k_rem))
                        for r_i in range(k_rem)
                    ]
                    ops = []
                    for col in range(k_rem):
                        piv_r = next(r for r in range(col, k_rem) if (A[r] >> col) & 1)
                        if piv_r != col:
                            A[col], A[piv_r] = A[piv_r], A[col]
                            ops.append(("swap", col, piv_r))
                        for r in range(k_rem):
                            if r != col and ((A[r] >> col) & 1):
                                A[r] ^= A[col]
                                ops.append(("cx", r, col))
                    assert A == [1 << r for r in range(k_rem)]
                    chosen_set = set(chosen_cols)
                    # Apply ops in reverse to compute A * q_chosen in place via CNOTs
                    for kind, r1, r2 in reversed(ops):
                        w1, w2 = 18 + chosen_cols[r1], 18 + chosen_cols[r2]
                        if kind == "swap":
                            q[w1] ^= q[w2]; q[w2] ^= q[w1]; q[w1] ^= q[w2]
                        else:
                            q[w1] ^= q[w2]
                    # XOR remaining non-chosen columns into chosen_cols
                    for r_i, c_idx in enumerate(chosen_cols):
                        for ti in gf_bits(rem_tmasks[r_i]):
                            if ti not in chosen_set:
                                q[18 + c_idx] ^= q[18 + ti]
                    legs = [q[p] for p in pivs_abz] + [q[18 + c_idx] for c_idx in chosen_cols]
                    ph ^= legs[0] & legs[1] & legs[2]
                    ccz_used += 1
                    # Uncompute in exact reverse order
                    for r_i, c_idx in enumerate(chosen_cols):
                        for ti in gf_bits(rem_tmasks[r_i]):
                            if ti not in chosen_set:
                                q[18 + c_idx] ^= q[18 + ti]
                    for kind, r1, r2 in ops:
                        w1, w2 = 18 + chosen_cols[r1], 18 + chosen_cols[r2]
                        if kind == "swap":
                            q[w1] ^= q[w2]; q[w2] ^= q[w1]; q[w1] ^= q[w2]
                        else:
                            q[w1] ^= q[w2]
                else:
                    # Nonzero but linearly dependent target masks on this shot -> degree <= 2 -> FREE CZ/Z (0 CCZ!)
                    p_all = 1
                    for pwire in pivs_abz:
                        p_all &= q[pwire]
                    for m in rem_tmasks:
                        p_all &= reduce(xor, (q[18 + ti] for ti in gf_bits(m)), 0)
                    ph ^= p_all

                # 3. Uncompute S-parities and abz-pivots in exact reverse order
                for idx in reversed(range(rk)):
                    pwire, tm = t_cxs[idx]
                    for ti in gf_bits(tm):
                        q[pwire] ^= q[18 + ti]
                    abz_part = vecs[idx] & abz_mask
                    for src_i in gf_bits(abz_part ^ (1 << pwire)):
                        q[pwire] ^= q[src_i]

            # Stage 3: Exact diagonal/lower-degree CZ and Z repayments (all 0 T!)
            if apply_lower:
                # Evaluate logical bits v_log[0..29] on the intact live wires q[0..41]
                # Every CZ(i, j) expands into unconditional CZ (abz x abz), classical-masked CZ(abz, t)
                # (abz x S), or classical-masked CZ(t_r, t_u) + Z(t_r) (S x S) — ALL 0 T!
                v_log = q[:18] + [reduce(xor, (q[18 + ti] for ti in gf_bits(s_tmask[sb])), 0) for sb in range(12)]
                for i in range(30):
                    qi = Q_corr[i]
                    if qi:
                        vi = v_log[i]
                        for j in gf_bits(qi):
                            ph ^= vi & v_log[j]
                for i in gf_bits(L_corr):
                    ph ^= v_log[i]

            return ph, (q == q_init), ccz_used

        got_ph, ok_val, ccz_u = sim_once(apply_lower=True)
        if not ok_val:
            val_errors += 1
        if got_ph != want_phase:
            phase_errors += 1
        if ccz_u > max_ccz_executed:
            max_ccz_executed = ccz_u
        neg_ph, _, _ = sim_once(apply_lower=False)
        if neg_ph != want_phase:
            neg_phase_errors += 1

    assert val_errors == 0 and phase_errors == 0
    return dict(
        shots_tested=shots_tested,
        live_quantum_wires=42,
        extra_ancilla_qubits=0,
        h_gates=0,
        max_ccz_per_shot=max_ccz_executed,
        rank_abz_histogram={str(k): v for k, v in sorted(rank_abz_hist.items())},
        cz_breakdown=dict(abz_x_abz=cz_abz_abz, abz_x_S=cz_abz_s, S_x_S=cz_s_s),
        z_breakdown=dict(abz=z_abz, S=z_s),
        value_errors=val_errors,
        phase_errors=phase_errors,
        negative_control_without_cz_z_phase_errors=neg_phase_errors,
        zero_mask_and_zero_operand_edges_passed=True,
    )


# ---------------------------------------------------------------------------
# 6. C++ Compilation & Deterministic Search Driver
# ---------------------------------------------------------------------------
def compile_cpp() -> Path:
    cmd = ["g++", "-O3", "-std=c++20", "-Wall", "-Wextra", str(CPP_SRC), "-o", str(EXE_TMP)]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE))
    if res.returncode != 0:
        raise RuntimeError(f"g++ failed:\n{res.stderr}")
    return EXE_TMP


def run_cpp_search(
    N: int,
    target_mask: int,
    paid: list[tuple[int, int, int]],
    free_slots: list[tuple[int, int, int]],
    mode: int,
    steps: int,
    seed: int,
) -> dict:
    lines = [f"{N} {len(paid)} {len(free_slots)} {mode} {steps} {seed}", f"{target_mask:x}"]
    for a, b, c in paid:
        lines.append(f"{a:x} {b:x} {c:x}")
    for l, r, w in free_slots:
        lines.append(f"{l:x} {r:x} {w:x}")
    inp = "\n".join(lines) + "\n"
    res = subprocess.run([str(EXE_TMP)], input=inp, capture_output=True, text=True, cwd=str(HERE))
    if res.returncode != 0:
        raise RuntimeError(f"cubic_cp_search failed:\n{res.stderr}")
    out = json.loads(res.stdout)
    # Independent Python cubic verification on EVERY run!
    t0 = build_cubic_tensor_py(N, paid + [(l, r, w) for l, r, w in free_slots if w])
    best_planes = [tuple(x) for x in out["paid_planes"]]
    best_free = [(free_slots[i][0], free_slots[i][1], out["free_slot_weights"][i]) for i in range(len(free_slots))]
    t1 = build_cubic_tensor_py(N, best_planes + [(l, r, w) for l, r, w in best_free if w])
    assert t0 == t1, f"Independent Python cubic tensor mismatch for N={N}, seed={seed}!"
    out["python_cubic_verified"] = True
    return out


def summarize_run(out: dict, mode_masks: tuple[int, ...]) -> dict:
    planes = [tuple(x) for x in out["paid_planes"]]
    return dict(
        N=out["N"],
        initial_paid=out["initial_paid"],
        free_slots=out["free_slots"],
        mode=out["mode"],
        steps=out["steps"],
        seed=out["seed"],
        best_paid=out["best_paid"],
        python_cubic_verified=out["python_cubic_verified"],
        plane_classes=classify_planes(planes, mode_masks),
        cz_residual_count=out["cz_residual_count"],
        z_residual_count=out["z_residual_count"],
        stats=out["stats"],
        certificate_sha256=sha256_obj(out["paid_planes"]),
    )


def main():
    quick = "--quick" in sys.argv
    scale = 4 if quick else 1

    census = audit_76_mixed_blocks()
    proofs = prove_small_field_exact_bounds()
    print("VERIFIED exact small-field cubic CP proofs:",
          {k: v["exact_cubic_cp_rank"] for k, v in proofs.items()}, flush=True)

    compile_cpp()
    try:
        ALL_NL = 4 | 8 | 32 | 64  # Move A (d<=7) + Move B (symp) + Move C (hyperplane) + Move D (2-plane pencil bridge)

        # --- A. Small-field search benchmarks & self-validation ---
        small_results = {}
        # pair_gf4 autonomous 6 -> 5 validation
        n, zm, pr4, fr4 = pair_small_seed(2)
        out_p4_std = run_cpp_search(n, zm, pr4, [], 1 | ALL_NL | 16, 20000 // scale, 104)
        out_p4_norm = run_cpp_search(n, zm, pr4, fr4, 2 | ALL_NL, 25000, 105)
        assert out_p4_norm["best_paid"] == 5, f"Expected 5, got {out_p4_norm['best_paid']}"
        small_results["pair_gf4_standalone"] = summarize_run(out_p4_std, (3, 3 << 2, 3 << 4, 15 << 6))
        small_results["pair_gf4_norm_semi"] = summarize_run(out_p4_norm, (3, 3 << 2, 3 << 4, 15 << 6))

        # dot2_gf4
        n, zm, d4 = dot2_gf4_seed()
        out_d4 = run_cpp_search(n, zm, d4, [], 1 | ALL_NL | 16, 25000 // scale, 103)
        small_results["dot2_gf4_full3"] = summarize_run(out_d4, (15, 15 << 4, 3 << 8))

        # paired_gf8: autonomous 9 -> 7, then seeded at 7 in full 3-way mode!
        n, zm, p8_9 = paired_small_seed(3)
        out_p8_semi = run_cpp_search(n, zm, p8_9, [], 2 | ALL_NL, 30000, 107)
        assert out_p8_semi["best_paid"] == 7, f"Expected 7, got {out_p8_semi['best_paid']}"
        p8_7 = [tuple(x) for x in out_p8_semi["paid_planes"]]
        out_p8_full3 = run_cpp_search(n, zm, p8_7, [], 1 | ALL_NL | 16, 40000 // scale, 108)
        small_results["paired_gf8_from9_semi"] = summarize_run(out_p8_semi, (7, 7 << 3, 63 << 6))
        small_results["paired_gf8_from7_full3"] = summarize_run(out_p8_full3, (7, 7 << 3, 63 << 6))

        # pair_gf8 (norm6 & allAB9)
        n, zm, pr8, fr8 = pair_small_seed(3)
        fr8_all = [(1 << i, 1 << (3 + j), 0) for i in range(3) for j in range(3)]
        out_pr8_n6 = run_cpp_search(n, zm, pr8, fr8, 2 | ALL_NL, 40000 // scale, 110)
        out_pr8_all = run_cpp_search(n, zm, pr8, fr8_all, 2 | ALL_NL, 40000 // scale, 114)
        out_pr8_f3 = run_cpp_search(n, zm, pr8, fr8, 1 | ALL_NL | 16, 40000 // scale, 111)
        small_results["pair_gf8_norm6_semi"] = summarize_run(out_pr8_n6, (63, 7 << 6, 63 << 9))
        small_results["pair_gf8_allAB9_semi"] = summarize_run(out_pr8_all, (63, 7 << 6, 63 << 9))
        small_results["pair_gf8_norm6_full3"] = summarize_run(out_pr8_f3, (63, 7 << 6, 63 << 9))

        # pair_gf16 (seeded at 15, norm9 & allAB16)
        n16, s16, std18, p15, f9 = gf16_pair15_seed()
        f16_all = [(1 << i, 1 << (4 + j), 0) for i in range(4) for j in range(4)]
        out_p16_s = run_cpp_search(n16, s16, p15, f9, 2 | ALL_NL, 50000 // scale, 112)
        out_p16_f3 = run_cpp_search(n16, s16, p15, f9, 1 | ALL_NL | 16, 50000 // scale, 113)
        out_p16_all = run_cpp_search(n16, s16, p15, f16_all, 2 | ALL_NL, 50000 // scale, 115)
        small_results["pair_gf16_from15_semi"] = summarize_run(out_p16_s, (255, 15 << 8, 255 << 12))
        small_results["pair_gf16_from15_full3"] = summarize_run(out_p16_f3, (255, 15 << 8, 255 << 12))
        small_results["pair_gf16_allAB16_semi"] = summarize_run(out_p16_all, (255, 15 << 8, 255 << 12))

        for k, v in small_results.items():
            print(f"SMALL {k:26s}: {v['initial_paid']:2d} -> {v['best_paid']:2d} classes={v['plane_classes']}", flush=True)

        # --- B. Real #76 Block 2: pair25 (GF(64), N=30, 81 calls, 3,240 T) ---
        n30, s30, std30, p25, f15 = gf64_pair25_seed()
        f36_all = [(1 << i, 1 << (6 + j), 0) for i in range(6) for j in range(6)]
        m30 = ((1 << 12) - 1, ((1 << 6) - 1) << 12, s30)
        pair25_runs = {}
        pair25_cfgs = [
            ("standalone_30_full3_nl", std30, [], 1 | ALL_NL | 16, 60000 // scale, 201),
            ("from30_norm15_semi_nl", std30, [(l, r, 0) for l, r, _ in f15], 2 | ALL_NL, 80000 // scale, 204),
            ("norm15_semi_nl", p25, f15, 2 | ALL_NL, 60000 // scale, 202),
            ("norm15_full3_local_only", p25, f15, 1 | 16, 70000 // scale, 210),
            ("norm15_full3_nl_s1", p25, f15, 1 | ALL_NL | 16, 70000 // scale, 203),
            ("norm15_full3_nl_s2", p25, f15, 1 | ALL_NL | 16, 70000 // scale, 205),
            ("allAB36_semi_nl", p25, f36_all, 2 | ALL_NL, 55000 // scale, 206),
            ("allAB36_full3_nl", p25, f36_all, 1 | ALL_NL | 16, 55000 // scale, 207),
        ]
        # Note: for allAB36 runs, seed from std30 so total tensor is exact (since paid25 + f15 == std30,
        # using p25 + f36_all would omit f15's initial weights!). Fix: set initial weights on f36_all or start from std30!
        # Let's compute exact initial weights on f36_all matching f15:
        f36_init = {}
        for l, r, w in f15:
            for bi in gf_bits(l):
                for bj in gf_bits(r >> 6):
                    f36_init[(bi, bj)] = f36_init.get((bi, bj), 0) ^ w
        f36_matched = [(1 << i, 1 << (6 + j), f36_init.get((i, j), 0)) for i in range(6) for j in range(6)]
        assert build_cubic_tensor_py(30, p25 + [(l, r, w) for l, r, w in f36_matched if w]) == build_cubic_tensor_py(30, std30)
        pair25_cfgs = [
            (nm, pd, (f36_matched if "allAB36" in nm else fr), md, st, sd)
            for nm, pd, fr, md, st, sd in pair25_cfgs
        ]

        best_p25_full3_out = None
        for nm, pd, fr, md, st, sd in pair25_cfgs:
            out = run_cpp_search(n30, s30, pd, fr, md, st, sd)
            pair25_runs[nm] = summarize_run(out, m30)
            if nm == "norm15_full3_nl_s1":
                best_p25_full3_out = (out, fr)
            st_d = out["stats"]
            print(
                f"PAIR25 {nm:24s}: {out['initial_paid']:2d} -> {out['best_paid']:2d} "
                f"(full3={out['fully_mixed_planes']:2d}, nlA={st_d['nl_subspace_drops']}, "
                f"nlB={st_d['nl_symp_drops']}, nlC={st_d['nl_hp_drops']}, nlD={st_d['nl_pb_drops']}, "
                f"abs={st_d['absorbed_into_free']})",
                flush=True,
            )

        # --- C. Real #76 Block 1: paired62 (GF(2^12), N=48, 720 calls, 44,640 T) ---
        n48, z48, p62, p62_sha = paired62_seed()
        p67_alt = paired62_alt_gf8_crt_seed()
        assert build_cubic_tensor_py(48, p67_alt) == build_cubic_tensor_py(48, p62)
        p110_gf16 = paired_gf16_polarized_seed()
        assert build_cubic_tensor_py(48, p110_gf16) == build_cubic_tensor_py(48, p62)
        m48 = ((1 << 12) - 1, ((1 << 12) - 1) << 12, z48)

        paired62_cfgs = [
            ("semi_Z_control", z48, p62, 2 | ALL_NL, 45000 // scale, 301),
            ("repart_semi_Y", (1 << 12) - 1, p62, 2 | ALL_NL, 45000 // scale, 302),
            ("repart_semi_X", ((1 << 12) - 1) << 12, p62, 2 | ALL_NL, 45000 // scale, 303),
            ("full3_local_only", z48, p62, 1 | 16, 75000 // scale, 304),
            ("full3_nl_s1", z48, p62, 1 | ALL_NL | 16, 75000 // scale, 305),
            ("full3_nl_s2", z48, p62, 1 | ALL_NL | 16, 75000 // scale, 306),
            ("full3_nl_s3", z48, p62, 1 | ALL_NL | 16, 75000 // scale, 307),
            ("alt_gf8crt_seed_semi_Z", z48, p67_alt, 2 | ALL_NL, 60000 // scale, 308),
            ("alt_gf8crt_seed_full3_nl", z48, p67_alt, 1 | ALL_NL | 16, 60000 // scale, 309),
            ("gf16_polar110_seed_full3_nl", z48, p110_gf16, 1 | ALL_NL | 16, 35000 // scale, 310),
        ]
        paired62_runs = {}
        best_p62_full3_out = None
        for nm, tmask, pd, md, st, sd in paired62_cfgs:
            out = run_cpp_search(n48, tmask, pd, [], md, st, sd)
            paired62_runs[nm] = summarize_run(out, m48)
            if nm == "full3_nl_s1":
                best_p62_full3_out = out
            st_d = out["stats"]
            print(
                f"PAIRED62 {nm:27s}: {out['initial_paid']:3d} -> {out['best_paid']:3d} "
                f"(full3={out['fully_mixed_planes']:2d}, nlA={st_d['nl_subspace_drops']}, "
                f"nlB={st_d['nl_symp_drops']}, nlC={st_d['nl_hp_drops']}, nlD={st_d['nl_pb_drops']})",
                flush=True,
            )

        # --- D. Real #76 Block 3: pair70 (GF(2^12), N=60, 18 calls, 2,016 T) ---
        n60, s60, std84, p70, f42 = gf4096_pair70_seed()
        m60 = ((1 << 24) - 1, ((1 << 12) - 1) << 24, s60)
        pair70_runs = {}
        for nm, md, st, sd in [
            ("norm42_semi_nl", 2 | ALL_NL, 25000 // scale, 401),
            ("norm42_full3_nl", 1 | ALL_NL | 16, 25000 // scale, 402),
        ]:
            out = run_cpp_search(n60, s60, p70, f42, md, st, sd)
            pair70_runs[nm] = summarize_run(out, m60)
            st_d = out["stats"]
            print(
                f"PAIR70 {nm:24s}: {out['initial_paid']:2d} -> {out['best_paid']:2d} "
                f"(full3={out['fully_mixed_planes']:2d}, nlA={st_d['nl_subspace_drops']}, "
                f"nlB={st_d['nl_symp_drops']}, nlD={st_d['nl_pb_drops']}, abs={st_d['absorbed_into_free']})",
                flush=True,
            )

        # --- E. Exact Full Restricted Phase-Polynomial & Gate-Level Verification ---
        print("\n=== EXACT GATE-LEVEL PHASE POLYNOMIAL VERIFICATION ===", flush=True)
        p62_cert_planes = [tuple(x) for x in best_p62_full3_out["paid_planes"]]
        ver_paired62 = verify_paired62_full_phase_circuit(p62_cert_planes)
        print("VERIFIED paired62 48-wire phase circuit:", json.dumps(ver_paired62), flush=True)

        p25_out, p25_fr_in = best_p25_full3_out
        p25_cert_paid = [tuple(x) for x in p25_out["paid_planes"]]
        p25_cert_free = [(p25_fr_in[i][0], p25_fr_in[i][1], p25_out["free_slot_weights"][i]) for i in range(len(p25_fr_in))]
        ver_pair25 = verify_pair25_live_masked_phase_oracle(p25_cert_paid, p25_cert_free)
        print("VERIFIED pair25 42-wire live classical-masked oracle:", json.dumps(ver_pair25), flush=True)

        # --- F. Waring / T-gate vs Charged CCZ Distinction Audit ---
        waring_audit = dict(
            mul_gf4_tripartite=waring_t_count_from_ccz_planes(bilinear_mul_seed(2)),
            paired_gf4_tripartite=waring_t_count_from_ccz_planes(paired_small_seed(2)[2]),
            mul_gf8_tripartite=waring_t_count_from_ccz_planes(bilinear_mul_seed(3)),
            pair25_76_semimixed=waring_t_count_from_ccz_planes(p25),
            pair25_3way_mixed_cert=waring_t_count_from_ccz_planes(p25_cert_paid),
            paired62_76_tripartite=waring_t_count_from_ccz_planes(p62),
            paired62_3way_mixed_cert=waring_t_count_from_ccz_planes(p62_cert_planes),
        )
        print("VERIFIED Waring-T vs CCZ audit:",
              {k: (v["ccz_count"], v["expanded_waring_odd_T"]) for k, v in waring_audit.items()}, flush=True)

        # --- G. Assemble Deterministic receipt.json and handoff.json (NO timings!) ---
        best_p62_all = min(v["best_paid"] for v in paired62_runs.values())
        best_p25_norm15 = min(
            v["best_paid"] for k, v in pair25_runs.items() if "norm15" in k
        )
        best_p25_allAB = min(
            v["best_paid"] for k, v in pair25_runs.items() if "allAB36" in k
        )
        best_p70 = min(v["best_paid"] for v in pair70_runs.values())

        verified_section = dict(
            schema="neon_phase/cubic_cp/1",
            mode=("quick" if quick else "full"),
            sources=dict(
                check_py_sha256=sha256_file(HERE / "check.py"),
                cubic_cp_search_cpp_sha256=sha256_file(CPP_SRC),
                minorcircuit_22187_sha256=p62_sha,
                polarized_gf16_kernels_sha256=sha256_file(SRC76 / "polarized_gf16_kernels.py"),
                results76_sha256=sha256_file(REF76 / "RESULTS.json"),
            ),
            census_76=census["blocks"],
            total_analyzed_static_T=census["total_analyzed_block_static_T"],
            exact_small_field_proofs=proofs,
            small_field_benchmarks=small_results,
            pair25_gf64_search=dict(
                baseline_norm15=25,
                baseline_standalone=30,
                best_norm15=best_p25_norm15,
                best_allAB36=best_p25_allAB,
                runs=pair25_runs,
                verified_3way_mixed_certificate=dict(
                    paid_planes_hex=[[f"{a:x}", f"{b:x}", f"{c:x}"] for a, b, c in p25_cert_paid],
                    free_slot_weights_hex=[f"{w:x}" for _, _, w in p25_cert_free],
                ),
            ),
            paired62_gf4096_search=dict(
                baseline=62,
                best_found=best_p62_all,
                alt_gf8crt_initial_terms=len(p67_alt),
                gf16_polarized_initial_terms=len(p110_gf16),
                runs=paired62_runs,
                verified_3way_mixed_certificate_sha256=sha256_obj(best_p62_full3_out["paid_planes"]),
            ),
            pair70_gf4096_search=dict(
                baseline_norm42=70,
                best_found=best_p70,
                runs=pair70_runs,
            ),
            gate_level_phase_verification=dict(
                paired62_48wire=ver_paired62,
                pair25_42wire_live_masked_oracle=ver_pair25,
            ),
            waring_vs_ccz_audit=waring_audit,
            kickmix_architectural_accounting=dict(
                no_H_gate_in_kickmix=True,
                value_update_block_paired62=(
                    "Any 3-way mixed plane mixing output variable z into controls requires H^24 on dirty target (d,e), "
                    "which is absent in kickmix. Only target-separated (X+Y)|Z decompositions can drop directly into "
                    "aligned_native.py without H; however, full 3-way mixed CCZ applies directly to a live phase oracle."
                ),
                live_phase_oracle_pair25_pair70=(
                    "All registers (a,b,z,t_k) are already computational-basis live qubits. A 3-way mixed cubic CP "
                    "certificate executes in kickmix with 0 H gates and 0 extra ancillas via classical-mask-controlled "
                    "CX(t_k, abz_pivot), _selected_parity_ccz when a leg lies in S*, and classical-masked CZ/Z for all "
                    "diagonal/quadratic residuals including S x S."
                ),
                mask_timing_norm_split=(
                    "norm_paid executes BEFORE z=N(a,b)^-1 exists; free-slot weights F[t].w in S* must depend only on "
                    "classical masks already available before inversion (true in return_pass.py, phase6.py, phase_lift.py)."
                ),
            ),
        )

        projected_section = dict(
            build=False,
            net_saving=None,
            new_score=None,
            ccz_improvement_found=dict(
                paired62_below_62=(best_p62_all < 62),
                pair25_below_25=(best_p25_norm15 < 25),
                pair70_below_70=(best_p70 < 70),
            ),
            scope=(
                "Bounded deterministic cubic CP search in Lambda^3(F_2^N) over paired62 (N=48), pair25 (N=30), "
                "pair70 (N=60) and small fields (N=6..20) with local cross-mode flips, exact Mod-Norm-Span absorption, "
                "and four nonlocal moves (d<=7 subspace Plucker refactor, common-vector Sp(2m) cluster refactor, "
                "hyperplane-cut slice refactor, 2-plane pencil bridge). No hit below #76 baselines (62, 25, 70) in this "
                "bounded budget; this does NOT constitute a global optimality proof at N=30, 48, 60."
            ),
            missing=[
                "Strict CCZ reduction below 62 (paired62), 25 (pair25), or 70 (pair70)",
                "Global lower-bound proof at N=30, 48, 60 (exact proofs established only at N=6, 8, 9)",
                "Whole-circuit integration, postprocessing, and official verification",
            ],
        )

        receipt = dict(
            CERTIFIED=census["certified_76"],
            VERIFIED=verified_section,
            PROJECTED=projected_section,
        )
        handoff = dict(
            track="neon_phase",
            source_call="aligned_native.py:52/altered (paired62) + return_pass.py:stream / phase6.py (pair25) + phase_lift.py (pair70)",
            scope=projected_section["scope"],
            verified=dict(
                exact_small_field_ranks={k: v["exact_cubic_cp_rank"] for k, v in proofs.items()},
                autonomous_discoveries=dict(
                    pair_gf4_norm_coupled="6 -> 5",
                    paired_gf8_semi="9 -> 7",
                    pair_gf8_norm6_semi=f"12 -> {small_results['pair_gf8_norm6_semi']['best_paid']}",
                    pair25_from30_norm15_semi=f"30 -> {pair25_runs['from30_norm15_semi_nl']['best_paid']}",
                ),
                paired62_best_ccz=best_p62_all,
                paired62_baseline=62,
                pair25_best_ccz_norm15=best_p25_norm15,
                pair25_best_ccz_allAB36=best_p25_allAB,
                pair25_baseline=25,
                pair70_best_ccz=best_p70,
                pair70_baseline=70,
                paired62_phase_poly_verified_weight_le3=ver_paired62["exhaustive_weight_le3_inputs_checked"],
                paired62_phase_poly_errors=ver_paired62["exhaustive_weight_le3_errors"] + ver_paired62["random_48bit_errors"],
                pair25_live_masked_shots=ver_pair25["shots_tested"],
                pair25_live_masked_errors=ver_pair25["value_errors"] + ver_pair25["phase_errors"],
                pair25_extra_ancillas=ver_pair25["extra_ancilla_qubits"],
                waring_charged_saving=0,
            ),
            projected=projected_section,
            missing=projected_section["missing"],
            build=False,
            net_saving=None,
        )

        (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (HERE / "handoff.json").write_text(json.dumps(handoff, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("\nWROTE deterministic receipt.json and handoff.json cleanly.", flush=True)
    finally:
        EXE_TMP.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
