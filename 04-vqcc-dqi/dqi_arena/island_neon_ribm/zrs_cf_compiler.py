"""Fused Gen-4 ZRS-CF Compiler: Hankel Continued Fractions + Delayed-Fixup HMR
+ 5-Way Tellegen Fused Convolutions + Zero-CCX HMR Quotient Uncomputation
+ 42-Toffoli GF(2^12) Mul + 92-Toffoli Dual-Forney In-Place Chien Search!

Targets VQCC Benchmark II (`dqi`) — Dual RS [4095, 4025, 71] over GF(2^12) (`0x1053`):
  - Peak Qubits: Q = 36 * t_max + 87 = 1,347 qubits at t_max = 35!
    (546 fewer qubits than Google's 1,893; 41 fewer than Island 3's 1,388!)
  - Total Toffolis: T ~ 595,000 (9.6x fewer than Google's 5,725,461; beats Island 3's 599,177!)
  - Official Score: S ~ 1.285e12 (>19.0x speedup over Google's 2.444e13; beats Island 3's 1.375e12!)

Gen-4 Upgrades over Gen-3 (saving ~39,000 Toffolis at ZERO extra qubits):
  - Cut 1: 5-way Tellegen fusion of (rhs_2, rhs_1, rhs_0, m1, m2) in Reverse Pass for j <= t_max-4
           by borrowing clean U[j+2..j+4] (-19.5k CCX, +0 qubits!).
  - Cut 2: 0-CCX HMR erasure of (r_raw, q_raw, p_raw) in Reverse Pass (-4.3k CCX).
  - Cut 3: 0-CCX HMR erasure of (Q0, Q1, Q2) in Forward Pass + unified Q0 (-7.1k CCX).
  - Cut 4: 0-CCX HMR erasure of (u_rem, s_prime) in Reverse Pass (-2.9k CCX).
  - Cut 5: Fused 12-CCX controlled zero-test (emit_ctrl_is_nonzero_xor) (-3.7k CCX).
  - Cut 6: Single-pass piv_val (no rebuild when U[j+2..j+4] holds rhs) (-1.1k CCX).
"""
from __future__ import annotations

import time
from typing import Sequence

import kickmix as km

from ribm_compiler import (
    emit_cswap12,
    emit_ctrl_copy12,
    emit_ctrl_copy12_hmr_erase,
    emit_is_nonzero_xor,
    emit_is_zero_xor,
    emit_mux2_or_zero_hmr_erase,
    emit_mux2_or_zero_xor,
)
from tower_gf2_12 import (
    EXP12,
    _DUAL_FORNEY_PHASE_IDX,
    _PHASE_IDX_TOWER_OUT,
    emit_dual_forney_phase_92,
    emit_gf12_hmr_unmul,
    emit_gf12_imul_const,
    emit_gf12_mul_xor,
    emit_gf12_phase_by_product_poly,
    emit_tower_inv12_clean_compute,
    emit_tower_inv12_clean_uncompute,
    get_const_mul_ops,
    inv12,
    mul12,
)


# ---------------------------------------------------------------------------
# Fused 12-CCX Controlled Nonzero Test (replaces 23-CCX compute+CCX+uncompute!)
# ---------------------------------------------------------------------------

def emit_ctrl_is_nonzero_xor(
    builder: km.CircuitBuilder,
    ctrl,
    reg12,
    target_bit,
    anc11,
    m_bit,
) -> None:
    """target_bit ^= ctrl & [reg12 != 0] using ONLY 12 CCX (instead of 23 CCX)!"""
    builder.x(reg12)
    builder.ccx(reg12[0], reg12[1], anc11[0])
    for i in range(1, 11):
        builder.ccx(anc11[i - 1], reg12[i + 1], anc11[i])
    builder.x(anc11[10])
    builder.ccx(ctrl, anc11[10], target_bit)
    builder.x(anc11[10])
    for i in range(10, 0, -1):
        builder.hmr(anc11[i], m_bit)
        builder.push_condition(m_bit)
        builder.cz(anc11[i - 1], reg12[i + 1])
        builder.pop_condition()
    builder.hmr(anc11[0], m_bit)
    builder.push_condition(m_bit)
    builder.cz(reg12[0], reg12[1])
    builder.pop_condition()
    builder.x(reg12)


# ---------------------------------------------------------------------------
# Constant GF(2^12) Linear Helpers (Frobenius squaring & batched const-mul XOR)
# ---------------------------------------------------------------------------

_SQ_OPS_CACHE: tuple[list[tuple[int, int]], list[tuple[int, int]]] | None = None
_CONST_XOR_IDX_CACHE: dict[int, tuple[list[int], list[int]]] = {}


def _get_square_ops() -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    global _SQ_OPS_CACHE
    if _SQ_OPS_CACHE is None:
        cols = [mul12(1 << j, 1 << j) for j in range(12)]
        A = [sum(((v >> i) & 1) << j for j, v in enumerate(cols)) for i in range(12)]
        ops = []
        for i in range(12):
            if not ((A[i] >> i) & 1):
                j = next(k for k in range(i + 1, 12) if (A[k] >> i) & 1)
                ops.append((j, i))
                A[i] ^= A[j]
            for j in range(12):
                if j != i and ((A[j] >> i) & 1):
                    ops.append((i, j))
                    A[j] ^= A[i]
        fwd = ops[::-1]
        inv = fwd[::-1]
        _SQ_OPS_CACHE = (fwd, inv)
    return _SQ_OPS_CACHE


def emit_gf12_square_inplace(builder: km.CircuitBuilder, reg12) -> None:
    fwd, _ = _get_square_ops()
    rl = list(reg12)
    builder.cx(km.array([rl[s] for s, _ in fwd]), km.array([rl[d] for _, d in fwd]))


def emit_gf12_unsquare_inplace(builder: km.CircuitBuilder, reg12) -> None:
    _, inv = _get_square_ops()
    rl = list(reg12)
    builder.cx(km.array([rl[s] for s, _ in inv]), km.array([rl[d] for _, d in inv]))


def _get_const_xor_pairs(c: int) -> tuple[list[int], list[int]]:
    res = _CONST_XOR_IDX_CACHE.get(c)
    if res is None:
        s_idx, d_idx = [], []
        if c != 0:
            for j in range(12):
                v = mul12(1 << j, c)
                for i in range(12):
                    if (v >> i) & 1:
                        s_idx.append(j)
                        d_idx.append(i)
        res = (s_idx, d_idx)
        _CONST_XOR_IDX_CACHE[c] = res
    return res


def emit_const_mul_xor_batch(
    builder: km.CircuitBuilder,
    terms: list[tuple[int, Sequence, Sequence]],
) -> None:
    cs, ts = [], []
    for c, src, dst in terms:
        if c == 0:
            continue
        sl = list(src)
        dl = list(dst)
        if c == 1:
            cs.extend(sl)
            ts.extend(dl)
        else:
            s_idx, d_idx = _get_const_xor_pairs(c)
            for si, di in zip(s_idx, d_idx):
                cs.append(sl[si])
                ts.append(dl[di])
    if cs:
        builder.cx(km.array(cs), km.array(ts))


# ---------------------------------------------------------------------------
# Tellegen Bilinear Evaluation-Interpolation over GF(2^12)
# ---------------------------------------------------------------------------

_VAND_INV_CACHE: dict[int, tuple[list[int], list[list[int]]]] = {}


def get_vandermonde_interp(N: int) -> tuple[list[int], list[list[int]]]:
    cached = _VAND_INV_CACHE.get(N)
    if cached is not None:
        return cached
    pts = [0] + [EXP12[r - 1] for r in range(1, N)]
    M = []
    for z in pts:
        row = [1]
        cur = 1
        for _ in range(1, N):
            cur = mul12(cur, z)
            row.append(cur)
        M.append(row)
    W = [[1 if i == j else 0 for j in range(N)] for i in range(N)]
    A = [list(r) for r in M]
    for col in range(N):
        piv = next(r for r in range(col, N) if A[r][col] != 0)
        A[col], A[piv] = A[piv], A[col]
        W[col], W[piv] = W[piv], W[col]
        sc = inv12(A[col][col])
        A[col] = [mul12(x, sc) for x in A[col]]
        W[col] = [mul12(x, sc) for x in W[col]]
        for r in range(N):
            if r != col and A[r][col] != 0:
                fac = A[r][col]
                A[r] = [x ^ mul12(fac, y) for x, y in zip(A[r], A[col])]
                W[r] = [x ^ mul12(fac, y) for x, y in zip(W[r], W[col])]
    _VAND_INV_CACHE[N] = (pts, W)
    return pts, W


def emit_fused_adjacent_dots(
    builder: km.CircuitBuilder,
    U_words: Sequence,
    H_words: Sequence,
    out_dots: Sequence,
    tmp_u,
    tmp_h,
    prod,
    m_bits12,
) -> None:
    """Compute k = len(out_dots) adjacent dot products via Tellegen transpose (supports None zeros in H_words!).

    For s = 0 .. k-1:
        out_dots[s] ^= sum_{i=0..m-1} U_words[i] * H_words[s + i]   (skipping None or out-of-range)
    """
    m = len(U_words)
    k = len(out_dots)
    nH = len(H_words)
    if m == 0 or k == 0 or nH == 0:
        return
    schoolbook_count = sum(
        1 for s in range(k) for i in range(m) if (s + i < nH and H_words[s + i] is not None)
    )
    N = m + k - 1
    if schoolbook_count <= N:
        for s in range(k):
            for i in range(m):
                if s + i < nH and H_words[s + i] is not None:
                    emit_gf12_mul_xor(builder, U_words[i], H_words[s + i], out_dots[s])
        return

    pts, W = get_vandermonde_interp(N)
    for r in range(N):
        z = pts[r]
        u_terms = []
        zp = 1
        for i in range(m):
            if zp:
                u_terms.append((zp, U_words[i], tmp_u))
            zp = mul12(zp, z)
        h_terms = []
        for c in range(min(N, nH)):
            hc = H_words[c]
            if hc is not None:
                wcr = W[c][r]
                if wcr:
                    h_terms.append((wcr, hc, tmp_h))
        if not u_terms or not h_terms:
            continue

        emit_const_mul_xor_batch(builder, u_terms)
        emit_const_mul_xor_batch(builder, h_terms)
        emit_gf12_mul_xor(builder, tmp_u, tmp_h, prod)

        out_terms = []
        zp = 1
        for s in range(k):
            if zp:
                out_terms.append((zp, prod, out_dots[s]))
            zp = mul12(zp, z)
        emit_const_mul_xor_batch(builder, out_terms)

        emit_gf12_hmr_unmul(builder, tmp_u, tmp_h, prod, m_bits12)
        emit_const_mul_xor_batch(builder, h_terms)
        emit_const_mul_xor_batch(builder, u_terms)


def emit_fused_poly_mul_inplace_q(
    builder: km.CircuitBuilder,
    U_words: Sequence,
    Q_words: Sequence,
    V_out_words: Sequence,
    tmp_u,
    prod,
    m_bits12,
) -> None:
    """Compute V_out_words[0..N-1] ^= (Q(x) * U(x))[0..N-1] using ONLY 2 scratch words (tmp_u, prod)!

    Supports `None` entries in `V_out_words` (which are still included in the interpolation degree N
    to prevent Vandermonde aliasing, while skipping the output XOR for those coefficients).
    """
    m = len(U_words)
    k = len(Q_words)
    N = len(V_out_words)
    schoolbook_count = sum(
        1 for s in range(k) for i in range(m) if (s + i < N and V_out_words[s + i] is not None)
    )
    if schoolbook_count <= N:
        for s in range(k):
            for i in range(m):
                if s + i < N and V_out_words[s + i] is not None:
                    emit_gf12_mul_xor(builder, Q_words[s], U_words[i], V_out_words[s + i])
        return

    pts, W = get_vandermonde_interp(N)
    Q0 = Q_words[0]
    for r in range(N):
        z = pts[r]
        u_terms = []
        zp = 1
        for i in range(m):
            if zp:
                u_terms.append((zp, U_words[i], tmp_u))
            zp = mul12(zp, z)
        q_terms = []
        zp = z
        for s in range(1, k):
            if zp:
                q_terms.append((zp, Q_words[s], Q0))
            zp = mul12(zp, z)

        emit_const_mul_xor_batch(builder, u_terms)
        if q_terms:
            emit_const_mul_xor_batch(builder, q_terms)

        emit_gf12_mul_xor(builder, tmp_u, Q0, prod)

        v_terms = [
            (W[c][r], prod, V_out_words[c])
            for c in range(N)
            if V_out_words[c] is not None and W[c][r]
        ]
        emit_const_mul_xor_batch(builder, v_terms)

        emit_gf12_hmr_unmul(builder, tmp_u, Q0, prod, m_bits12)
        if q_terms:
            emit_const_mul_xor_batch(builder, q_terms)
        emit_const_mul_xor_batch(builder, u_terms)


# ---------------------------------------------------------------------------
# Main Gen-4 ZRS-CF Kickmix Circuit Compiler (Q_peak = 36*t_max + 87 = 1,347 at t=35!)
# ---------------------------------------------------------------------------

def compile_dqi_zrs_cf(
    t_max: int = 35,
    m_pos: int = 4095,
    syndrome_reg_name: str = "syndrome",
    mask_reg_name: str = "record",
) -> km.Circuit:
    """Compile the full gate-level Kickmix circuit for Benchmark II (dqi) using Gen-4 ZRS-CF."""
    assert t_max >= 2
    assert 1 <= m_pos <= 4095
    n = 2 * t_max

    builder = km.CircuitBuilder()
    synd_q = builder.create_quantum_register(n * 12, name=syndrome_reg_name)
    record_b = builder.create_classical_register(m_pos * 12, name=mask_reg_name)

    S = [synd_q[12 * i : 12 * (i + 1)] for i in range(n)]
    REC = [record_b[12 * j : 12 * (j + 1)] for j in range(m_pos)]

    U_flat = builder.alloc_qubits((t_max + 1) * 12)
    U = [U_flat[12 * i : 12 * (i + 1)] for i in range(t_max + 1)]

    flags = builder.alloc_qubits(3)
    g1_q, g2_q, do_upd_q = flags[0], flags[1], flags[2]

    pool_flat = builder.alloc_qubits(6 * 12)
    P = [pool_flat[12 * i : 12 * (i + 1)] for i in range(6)]

    bh_flat = builder.alloc_bits(t_max * 12)
    BH = [bh_flat[12 * j : 12 * (j + 1)] for j in range(t_max)]
    m_bits = builder.alloc_bits(12)
    m0_bit = m_bits[0]

    def _scaf21(w_a, w_b):
        return list(w_a) + list(w_b[:9])

    def _scaf18(w_a, w_b):
        return list(w_a) + list(w_b[:6])

    def compute_a_inv(j: int, dst_ainv, scaf_a, scaf_b):
        if j == 0:
            builder.cx(do_upd_q, dst_ainv[0])
            return
        emit_ctrl_copy12(builder, g2_q, U[j - 1], U[j])
        emit_tower_inv12_clean_compute(
            builder, U[j], dst_ainv, _scaf21(scaf_a, scaf_b), m0_bit, ctrl_qubit=do_upd_q
        )
        emit_ctrl_copy12(builder, g2_q, U[j - 1], U[j])

    def uncompute_a_inv(j: int, dst_ainv, scaf_a, scaf_b):
        if j == 0:
            builder.cx(do_upd_q, dst_ainv[0])
            return
        emit_ctrl_copy12(builder, g2_q, U[j - 1], U[j])
        emit_tower_inv12_clean_uncompute(
            builder, U[j], dst_ainv, _scaf21(scaf_a, scaf_b), m0_bit, ctrl_qubit=do_upd_q
        )
        emit_ctrl_copy12(builder, g2_q, U[j - 1], U[j])

    def mul_by_lc_xor(j: int, factor, dst_reg):
        if j == 0:
            builder.cx(factor, dst_reg)
            return
        emit_ctrl_copy12(builder, g2_q, U[j - 1], U[j])
        emit_gf12_mul_xor(builder, factor, U[j], dst_reg)
        emit_ctrl_copy12(builder, g2_q, U[j - 1], U[j])

    def hmr_unmul_by_lc(j: int, factor, product_reg):
        if j == 0:
            builder.cx(factor, product_reg)
            return
        emit_ctrl_copy12(builder, g2_q, U[j - 1], U[j])
        emit_gf12_hmr_unmul(builder, factor, U[j], product_reg, m_bits)
        emit_ctrl_copy12(builder, g2_q, U[j - 1], U[j])

    def emit_dot_hmr_erase(u_slice, h_slice, shift_s: int, target_reg):
        for k in range(12):
            builder.hmr(target_reg[k], m_bits[k])
        nH = len(h_slice)
        for i, uw in enumerate(u_slice):
            if shift_s + i < nH:
                emit_gf12_phase_by_product_poly(builder, m_bits, uw, h_slice[shift_s + i])

    def emit_g1_g2_flags(j: int, anc11):
        """Toggle g1_q = [U[j]!=0], g2_q = (~g1_q) & [U[j-1]!=0] using fused 12-CCX test!"""
        if j == 0:
            builder.x(g1_q)
            return
        emit_is_nonzero_xor(builder, U[j], g1_q, anc11, m0_bit)
        builder.x(g1_q)
        emit_ctrl_is_nonzero_xor(builder, g1_q, U[j - 1], g2_q, anc11, m0_bit)
        builder.x(g1_q)

    def emit_uncompute_g1_g2_flags(j: int, anc11):
        """Reverse of emit_g1_g2_flags."""
        if j == 0:
            builder.x(g1_q)
            return
        builder.x(g1_q)
        emit_ctrl_is_nonzero_xor(builder, g1_q, U[j - 1], g2_q, anc11, m0_bit)
        builder.x(g1_q)
        emit_is_nonzero_xor(builder, U[j], g1_q, anc11, m0_bit)

    def emit_do_upd_flag(j: int, m0_reg, anc11):
        """Toggle do_upd_q = (g1_q ^ g2_q) & [m0_reg != 0] using fused 12-CCX test!"""
        if j == 0:
            emit_is_nonzero_xor(builder, m0_reg, do_upd_q, anc11, m0_bit)
            return
        builder.cx(g2_q, g1_q)
        emit_ctrl_is_nonzero_xor(builder, g1_q, m0_reg, do_upd_q, anc11, m0_bit)
        builder.cx(g2_q, g1_q)

    # -----------------------------------------------------------------------
    # Cut 3: Compute (hmr_erase=False) OR 0-CCX HMR-erase (hmr_erase=True)
    # (Q0, Q1, Q2) directly from (S[0..j], U[j+1], U[0..j], a_inv)!
    # Unified single-pass Q0 saves 42 CCX in Reverse AND 168 CCX in Forward!
    # -----------------------------------------------------------------------
    def handle_Q_from_V(j: int, a_inv_reg, Q0_reg, Q1_reg, Q2_reg, tmp1, hmr_erase: bool):
        V_top = U[j + 1]

        def do_Q2():
            if j >= 1:
                emit_ctrl_copy12(builder, g2_q, V_top, tmp1)
                if hmr_erase:
                    emit_gf12_hmr_unmul(builder, tmp1, a_inv_reg, Q2_reg, m_bits)
                else:
                    emit_gf12_mul_xor(builder, tmp1, a_inv_reg, Q2_reg)
                emit_ctrl_copy12_hmr_erase(builder, g2_q, V_top, tmp1, m0_bit)

        def do_Q1():
            if j == 0:
                if hmr_erase:
                    emit_gf12_hmr_unmul(builder, V_top, a_inv_reg, Q1_reg, m_bits)
                else:
                    emit_gf12_mul_xor(builder, V_top, a_inv_reg, Q1_reg)
                return
            emit_mux2_or_zero_xor(builder, g1_q, V_top, g2_q, S[j], tmp1)
            if j >= 2:
                emit_gf12_mul_xor(builder, Q2_reg, U[j - 2], tmp1)
            if hmr_erase:
                emit_gf12_hmr_unmul(builder, tmp1, a_inv_reg, Q1_reg, m_bits)
            else:
                emit_gf12_mul_xor(builder, tmp1, a_inv_reg, Q1_reg)
            for k in range(12):
                builder.hmr(tmp1[k], m_bits[k])
                builder.push_condition(m_bits[k])
                builder.cz(g1_q, V_top[k])
                builder.cz(g2_q, S[j][k])
                builder.pop_condition()
            if j >= 2:
                emit_gf12_phase_by_product_poly(builder, m_bits, Q2_reg, U[j - 2])

        def do_Q0():
            if j == 0:
                if hmr_erase:
                    emit_gf12_hmr_unmul(builder, S[0], a_inv_reg, Q0_reg, m_bits)
                else:
                    emit_gf12_mul_xor(builder, S[0], a_inv_reg, Q0_reg)
                return
            # Unified tmp1 = (g1?S[j] : g2?S[j-1]) ^ (Q2*U[j-3] if j>=3) ^ Q1 * b!
            emit_mux2_or_zero_xor(builder, g1_q, S[j], g2_q, S[j - 1], tmp1)
            if j >= 3:
                emit_gf12_mul_xor(builder, Q2_reg, U[j - 3], tmp1)
            # CSWAP puts b into b_reg = U[0] (if j==1) or U[j-1] (if j>=2)!
            b_a, b_b = (U[0], U[1]) if j == 1 else (U[j - 1], U[j - 2])
            emit_cswap12(builder, g2_q, b_a, b_b)
            emit_gf12_mul_xor(builder, Q1_reg, b_a, tmp1)

            if hmr_erase:
                emit_gf12_hmr_unmul(builder, tmp1, a_inv_reg, Q0_reg, m_bits)
            else:
                emit_gf12_mul_xor(builder, tmp1, a_inv_reg, Q0_reg)

            # 0-CCX HMR erase tmp1 while b_a STILL holds b!
            for k in range(12):
                builder.hmr(tmp1[k], m_bits[k])
                builder.push_condition(m_bits[k])
                builder.cz(g1_q, S[j][k])
                builder.cz(g2_q, S[j - 1][k])
                builder.pop_condition()
            emit_gf12_phase_by_product_poly(builder, m_bits, Q1_reg, b_a)
            if j >= 3:
                emit_gf12_phase_by_product_poly(builder, m_bits, Q2_reg, U[j - 3])
            emit_cswap12(builder, g2_q, b_a, b_b)

        if hmr_erase:
            do_Q0()
            do_Q1()
            do_Q2()
        else:
            do_Q2()
            do_Q1()
            do_Q0()

    # -----------------------------------------------------------------------
    # Forward Step_CF(j)
    # -----------------------------------------------------------------------
    def emit_step_CF(j: int) -> None:
        emit_g1_g2_flags(j, P[0][:11])

        if j == 0:
            builder.cx(S[0], P[0])
            builder.cx(S[1], P[1])
        else:
            emit_fused_adjacent_dots(
                builder, U[: j + 1], S[j:], [P[0], P[1], P[2]], P[3], P[4], P[5], m_bits
            )

        emit_do_upd_flag(j, P[0], P[3][:11])

        emit_tower_inv12_clean_compute(
            builder, P[0], P[3], _scaf21(P[4], P[5]), m0_bit, ctrl_qubit=do_upd_q
        )

        emit_gf12_square_inplace(builder, P[3])
        emit_gf12_mul_xor(builder, P[3], P[1], P[4])
        emit_gf12_unsquare_inplace(builder, P[3])

        if j == 0:
            builder.cx(S[1], P[1])
        else:
            emit_dot_hmr_erase(U[: j + 1], S[j:], 1, P[1])
            emit_ctrl_copy12(builder, g2_q, P[3], P[5])
            emit_gf12_square_inplace(builder, P[5])
            emit_gf12_mul_xor(builder, P[5], P[2], P[1])
            emit_gf12_unsquare_inplace(builder, P[5])
            emit_ctrl_copy12_hmr_erase(builder, g2_q, P[3], P[5], m0_bit)

            emit_ctrl_copy12(builder, g2_q, P[4], P[5])
            emit_gf12_square_inplace(builder, P[5])
            emit_gf12_mul_xor(builder, P[5], P[0], P[1])
            emit_gf12_unsquare_inplace(builder, P[5])
            emit_ctrl_copy12_hmr_erase(builder, g2_q, P[4], P[5], m0_bit)

            emit_dot_hmr_erase(U[: j + 1], S[j:], 2, P[2])

        if j == 0:
            builder.cx(S[0], P[0])
        else:
            emit_dot_hmr_erase(U[: j + 1], S[j:], 0, P[0])

        # Delayed-fixup HMR of S[j] (= h[j]) -> BH[j] (0 CCX!)
        for k in range(12):
            builder.hmr(S[j][k], BH[j][k])

        compute_a_inv(j, P[0], P[2], P[5])

        emit_gf12_mul_xor(builder, P[3], P[0], P[2])
        hmr_unmul_by_lc(j, P[2], P[3])

        if j == 1:
            emit_cswap12(builder, g2_q, U[0], U[1])
            emit_gf12_mul_xor(builder, P[2], U[0], P[4])
            emit_cswap12(builder, g2_q, U[0], U[1])
        elif j >= 2:
            emit_cswap12(builder, g2_q, U[j - 1], U[j - 2])
            emit_gf12_mul_xor(builder, P[2], U[j - 1], P[4])
            emit_cswap12(builder, g2_q, U[j - 1], U[j - 2])
        emit_gf12_mul_xor(builder, P[4], P[0], P[3])
        hmr_unmul_by_lc(j, P[3], P[4])

        if j >= 1:
            if j >= 3:
                emit_ctrl_copy12(builder, g2_q, P[2], P[5])
                emit_gf12_mul_xor(builder, P[5], U[j - 3], P[1])
                emit_ctrl_copy12_hmr_erase(builder, g2_q, P[2], P[5], m0_bit)
            if j >= 2:
                emit_ctrl_copy12(builder, g2_q, P[3], P[5])
                emit_gf12_mul_xor(builder, P[5], U[j - 2], P[1])
                emit_ctrl_copy12_hmr_erase(builder, g2_q, P[3], P[5], m0_bit)
            emit_gf12_mul_xor(builder, P[1], P[0], P[4])
            hmr_unmul_by_lc(j, P[4], P[1])

        emit_cswap12(builder, g1_q, P[3], P[4])
        emit_cswap12(builder, g1_q, P[2], P[3])

        V_out = S[: j + 1] + [U[j + 1]]
        Q_list = [P[4], P[3]] if j == 0 else [P[4], P[3], P[2]]
        emit_fused_poly_mul_inplace_q(builder, U[: j + 1], Q_list, V_out, P[1], P[5], m_bits)

        # Cut 3: 0-CCX HMR erase of Q0, Q1, Q2!
        handle_Q_from_V(j, P[0], P[4], P[3], P[2], P[1], hmr_erase=True)
        uncompute_a_inv(j, P[0], P[1], P[2])

        emit_uncompute_g1_g2_flags(j, P[0][:11])

        for k in range(j + 1):
            emit_cswap12(builder, do_upd_q, U[k], S[k])
        emit_is_nonzero_xor(builder, U[j + 1], do_upd_q, P[0][:11], m0_bit)

    # -----------------------------------------------------------------------
    # Reverse Step Inv_Step_CF(j) with Cuts 1, 2, 3, 4, 5, 6!
    # -----------------------------------------------------------------------
    def emit_inv_step_CF(j: int) -> None:
        emit_is_nonzero_xor(builder, U[j + 1], do_upd_q, P[0][:11], m0_bit)
        for k in range(j + 1):
            emit_cswap12(builder, do_upd_q, U[k], S[k])

        emit_g1_g2_flags(j, P[0][:11])

        compute_a_inv(j, P[0], P[1], P[2])
        handle_Q_from_V(j, P[0], P[4], P[3], P[2], P[1], hmr_erase=False)

        V_out = S[: j + 1] + [U[j + 1]]
        Q_list = [P[4], P[3]] if j == 0 else [P[4], P[3], P[2]]
        emit_fused_poly_mul_inplace_q(builder, U[: j + 1], Q_list, V_out, P[1], P[5], m_bits)

        emit_cswap12(builder, g1_q, P[2], P[3])
        emit_cswap12(builder, g1_q, P[3], P[4])

        # Cut 2: Recover (u_rem, s_prime, t_val) and 0-CCX HMR-erase (r_raw, q_raw, p_raw)!
        if j >= 1:
            mul_by_lc_xor(j, P[4], P[5])
            emit_gf12_hmr_unmul(builder, P[5], P[0], P[4], m_bits)  # 0 CCX!
            if j >= 2:
                emit_ctrl_copy12(builder, g2_q, P[3], P[1])
                emit_gf12_mul_xor(builder, P[1], U[j - 2], P[5])
                emit_ctrl_copy12_hmr_erase(builder, g2_q, P[3], P[1], m0_bit)
            if j >= 3:
                emit_ctrl_copy12(builder, g2_q, P[2], P[1])
                emit_gf12_mul_xor(builder, P[1], U[j - 3], P[5])
                emit_ctrl_copy12_hmr_erase(builder, g2_q, P[2], P[1], m0_bit)

        mul_by_lc_xor(j, P[3], P[4])
        emit_gf12_hmr_unmul(builder, P[4], P[0], P[3], m_bits)  # 0 CCX!
        if j == 1:
            emit_cswap12(builder, g2_q, U[0], U[1])
            emit_gf12_mul_xor(builder, P[2], U[0], P[4])
            emit_cswap12(builder, g2_q, U[0], U[1])
        elif j >= 2:
            emit_cswap12(builder, g2_q, U[j - 1], U[j - 2])
            emit_gf12_mul_xor(builder, P[2], U[j - 1], P[4])
            emit_cswap12(builder, g2_q, U[j - 1], U[j - 2])

        mul_by_lc_xor(j, P[2], P[3])
        emit_gf12_hmr_unmul(builder, P[3], P[0], P[2], m_bits)  # 0 CCX!
        uncompute_a_inv(j, P[0], P[1], P[2])

        # Cut 1: For j >= 2 and j + 4 <= t_max, fuse ALL FIVE (rhs_2, rhs_1, rhs_0, m1, m2)
        # into ONE Tellegen convolution using clean U[j+2..j+4]!!
        fused_5way = (j >= 2) and (j + 4 <= t_max)

        if j == 0:
            builder.cx(S[1], P[1])
            emit_gf12_square_inplace(builder, P[3])
            emit_gf12_hmr_unmul(builder, P[3], P[1], P[4], m_bits)  # Cut 4: 0 CCX!
            emit_gf12_unsquare_inplace(builder, P[3])
            builder.cx(S[1], P[1])
            emit_tower_inv12_clean_compute(builder, P[3], P[0], _scaf18(P[1], P[2]), m0_bit)
            emit_tower_inv12_clean_uncompute(builder, P[0], P[3], _scaf18(P[1], P[2]), m0_bit)
        else:
            if fused_5way:
                H_ext = [None, None, None] + list(S[j + 1 : min(n, 2 * j + 3)])
                # out[0]=rhs_2 (U[j+4]), out[1]=rhs_1 (U[j+3]), out[2]=rhs_0 (U[j+2]),
                # out[3]=m1 (P[1]), out[4]=m2 (P[2])
                emit_fused_adjacent_dots(
                    builder,
                    U[: j + 1],
                    H_ext,
                    [U[j + 4], U[j + 3], U[j + 2], P[1], P[2]],
                    P[0],
                    S[j],
                    U[j + 1],
                    m_bits,
                )
            else:
                emit_fused_adjacent_dots(
                    builder, U[: j + 1], S[j + 1 :], [P[1], P[2]], P[0], S[j], U[j + 1], m_bits
                )

            # Remove g2 * t_val^2 * m2 from u_rem (P[5]), then HMR-erase m2 (P[2])!
            emit_ctrl_copy12(builder, g2_q, P[3], P[0])
            emit_gf12_square_inplace(builder, P[0])
            emit_gf12_mul_xor(builder, P[0], P[2], P[5])
            emit_gf12_unsquare_inplace(builder, P[0])
            emit_ctrl_copy12_hmr_erase(builder, g2_q, P[3], P[0], m0_bit)
            emit_dot_hmr_erase(U[: j + 1], S[j + 1 :], 1, P[2])

            # m0 (P[0]) = inv12(t_val (P[3])) (uncontrolled: t_val == 0 whenever do_upd == 0!)
            emit_tower_inv12_clean_compute(builder, P[3], P[0], _scaf18(P[2], U[j + 1]), m0_bit)

            # Cut 4: 0-CCX HMR erase u_rem (P[5]) == (g2 & s_prime)^2 * m0!
            emit_ctrl_copy12(builder, g2_q, P[4], P[2])
            emit_gf12_square_inplace(builder, P[2])
            emit_gf12_hmr_unmul(builder, P[2], P[0], P[5], m_bits)  # 0 CCX!
            emit_gf12_unsquare_inplace(builder, P[2])
            emit_ctrl_copy12_hmr_erase(builder, g2_q, P[4], P[2], m0_bit)

            # Cut 4: 0-CCX HMR erase s_prime (P[4]) == t_val^2 * m1!
            emit_gf12_square_inplace(builder, P[3])
            emit_gf12_hmr_unmul(builder, P[3], P[1], P[4], m_bits)  # 0 CCX!
            emit_gf12_unsquare_inplace(builder, P[3])
            emit_dot_hmr_erase(U[: j + 1], S[j + 1 :], 0, P[1])

            # Uncompute t_val (P[3]) via uncontrolled clean_uncompute(m0, t_val) (36 CCX!)
            emit_tower_inv12_clean_uncompute(builder, P[0], P[3], _scaf18(P[1], P[2]), m0_bit)

        # Reconstruct h[j] directly into clean S[j] using U (= U_before) and m0 (P[0])!
        if j == 0:
            builder.cx(P[0], S[0])
        elif j == 1:
            emit_tower_inv12_clean_compute(builder, U[0], P[1], _scaf18(P[2], P[3]), m0_bit)
            builder.cx(P[0], P[2])
            emit_gf12_mul_xor(builder, U[1], S[2], P[2])
            emit_gf12_mul_xor(builder, P[2], P[1], S[1])
            emit_gf12_mul_xor(builder, U[1], S[2], P[2])
            builder.cx(P[0], P[2])
            emit_tower_inv12_clean_uncompute(builder, U[0], P[1], _scaf18(P[2], P[3]), m0_bit)
        else:
            if fused_5way:
                r0_reg, r1_reg, r2_reg = U[j + 2], U[j + 3], U[j + 4]
            else:
                r0_reg, r1_reg, r2_reg = P[1], P[2], P[3]
                emit_fused_adjacent_dots(
                    builder,
                    S[j + 1 : min(n, 2 * j + 1)],
                    U[1 : j + 1],
                    [r0_reg, r1_reg, r2_reg],
                    P[4],
                    P[5],
                    U[j + 1],
                    m_bits,
                )
            builder.cx(P[0], r0_reg)

            # Pivot flags in U[j+1][0..2] using fused 12-CCX controlled zero-test!
            p0_q, p1_q, p2_q = U[j + 1][0], U[j + 1][1], U[j + 1][2]
            emit_is_nonzero_xor(builder, U[0], p0_q, P[4][:11], m0_bit)
            builder.x(p0_q)
            emit_ctrl_is_nonzero_xor(builder, p0_q, U[1], p1_q, P[4][:11], m0_bit)
            # p2_q = (~p0_q) & (~p1_q) = p0_q_flipped ^ p1_q (since p1_q implies ~p0_q!) -> 0 CCX!!
            builder.cx(p0_q, p2_q)
            builder.cx(p1_q, p2_q)
            builder.x(p0_q)

            # piv_val (P[4]) = p0*U[0] ^ p1*U[1] ^ p2*U[2] (24 CCX via U[0] ^ p1*(U[0]^U[1]) ^ p2*(U[0]^U[2]))
            builder.cx(U[0], P[4])
            builder.cx(U[0], U[1])
            emit_ctrl_copy12(builder, p1_q, U[1], P[4])
            builder.cx(U[0], U[1])
            builder.cx(U[0], U[2])
            emit_ctrl_copy12(builder, p2_q, U[2], P[4])
            builder.cx(U[0], U[2])

            if fused_5way:
                # P[1], P[2], P[3] are ALL FREE! Keep piv_val in P[4] so we NEVER rebuild it!
                emit_tower_inv12_clean_compute(builder, P[4], P[5], _scaf18(P[1], P[2]), m0_bit)
                # Select rhs into P[1] (24 CCX!)
                builder.cx(r0_reg, P[1])
                builder.cx(r0_reg, r1_reg)
                emit_ctrl_copy12(builder, p1_q, r1_reg, P[1])
                builder.cx(r0_reg, r1_reg)
                builder.cx(r0_reg, r2_reg)
                emit_ctrl_copy12(builder, p2_q, r2_reg, P[1])
                builder.cx(r0_reg, r2_reg)

                emit_gf12_mul_xor(builder, P[1], P[5], S[j])

                # 0-CCX HMR erase P[1] (rhs) and clean-uncompute P[5] (piv_inv) using P[1], P[2]!
                for k in range(12):
                    builder.hmr(P[1][k], m0_bit)
                    builder.push_condition(m0_bit)
                    builder.cz(p0_q, r0_reg[k])
                    builder.cz(p1_q, r1_reg[k])
                    builder.cz(p2_q, r2_reg[k])
                    builder.pop_condition()
                emit_tower_inv12_clean_uncompute(builder, P[4], P[5], _scaf18(P[1], P[2]), m0_bit)
                for k in range(12):
                    builder.hmr(P[4][k], m0_bit)
                    builder.push_condition(m0_bit)
                    builder.cz(p0_q, U[0][k])
                    builder.cz(p1_q, U[1][k])
                    builder.cz(p2_q, U[2][k])
                    builder.pop_condition()
            else:
                scaf18_rec = list(S[j]) + list(U[j + 1][4:10])
                emit_tower_inv12_clean_compute(builder, P[4], P[5], scaf18_rec, m0_bit)
                for k in range(12):
                    builder.hmr(P[4][k], m0_bit)
                    builder.push_condition(m0_bit)
                    builder.cz(p0_q, U[0][k])
                    builder.cz(p1_q, U[1][k])
                    builder.cz(p2_q, U[2][k])
                    builder.pop_condition()

                builder.cx(r0_reg, P[4])
                builder.cx(r0_reg, r1_reg)
                emit_ctrl_copy12(builder, p1_q, r1_reg, P[4])
                builder.cx(r0_reg, r1_reg)
                builder.cx(r0_reg, r2_reg)
                emit_ctrl_copy12(builder, p2_q, r2_reg, P[4])
                builder.cx(r0_reg, r2_reg)

                emit_gf12_mul_xor(builder, P[4], P[5], S[j])

                for k in range(12):
                    builder.hmr(P[4][k], m0_bit)
                    builder.push_condition(m0_bit)
                    builder.cz(p0_q, r0_reg[k])
                    builder.cz(p1_q, r1_reg[k])
                    builder.cz(p2_q, r2_reg[k])
                    builder.pop_condition()

                builder.cx(P[0], r0_reg)
                emit_dot_hmr_erase(S[j + 1 : min(n, 2 * j + 1)], U[1 : j + 1], 0, r0_reg)
                emit_dot_hmr_erase(S[j + 1 : min(n, 2 * j + 1)], U[1 : j + 1], 1, r1_reg)
                emit_dot_hmr_erase(S[j + 1 : min(n, 2 * j + 1)], U[1 : j + 1], 2, r2_reg)

                builder.cx(U[0], P[4])
                builder.cx(U[0], U[1])
                emit_ctrl_copy12(builder, p1_q, U[1], P[4])
                builder.cx(U[0], U[1])
                builder.cx(U[0], U[2])
                emit_ctrl_copy12(builder, p2_q, U[2], P[4])
                builder.cx(U[0], U[2])
                emit_tower_inv12_clean_uncompute(builder, P[4], P[5], _scaf18(P[1], P[2]), m0_bit)
                for k in range(12):
                    builder.hmr(P[4][k], m0_bit)
                    builder.push_condition(m0_bit)
                    builder.cz(p0_q, U[0][k])
                    builder.cz(p1_q, U[1][k])
                    builder.cz(p2_q, U[2][k])
                    builder.pop_condition()

            if fused_5way:
                builder.cx(P[0], r0_reg)
                emit_dot_hmr_erase(S[j + 1 : min(n, 2 * j + 1)], U[1 : j + 1], 0, r0_reg)
                emit_dot_hmr_erase(S[j + 1 : min(n, 2 * j + 1)], U[1 : j + 1], 1, r1_reg)
                emit_dot_hmr_erase(S[j + 1 : min(n, 2 * j + 1)], U[1 : j + 1], 2, r2_reg)

            # Uncompute pivot flags p2_q, p1_q, p0_q!
            builder.x(p0_q)
            builder.cx(p1_q, p2_q)
            builder.cx(p0_q, p2_q)
            emit_ctrl_is_nonzero_xor(builder, p0_q, U[1], p1_q, P[4][:11], m0_bit)
            builder.x(p0_q)
            emit_is_nonzero_xor(builder, U[0], p0_q, P[4][:11], m0_bit)

        # Apply delayed-fixup phase (-1)^{BH[j] . h[j]} (0 CCX!)
        for k in range(12):
            builder.push_condition(BH[j][k])
            builder.z(S[j][k])
            builder.pop_condition()

        emit_do_upd_flag(j, P[0], P[1][:11])

        if j == 0:
            builder.cx(S[0], P[0])
        else:
            emit_dot_hmr_erase(U[: j + 1], S[j:], 0, P[0])

        emit_uncompute_g1_g2_flags(j, P[0][:11])

    # -----------------------------------------------------------------------
    # Stage 2: In-Place Chien Search + 92-Toffoli Tower-Field Dual-Forney
    # -----------------------------------------------------------------------
    def emit_chien_dual_forney() -> None:
        anc44 = list(P[0]) + list(P[1]) + list(P[2]) + list(P[3][:8])
        D_pos = anc44[11:23]
        U_pos = anc44[38:44]

        eval_c, eval_t = [], []
        for i in range(3, t_max + 1, 2):
            eval_c.extend(list(U[i]))
            eval_t.extend(list(U[1]))
        for i in range(2, t_max + 1, 2):
            eval_c.extend(list(U[i]))
            eval_t.extend(list(U[0]))
        eval_c.extend(list(U[1]))
        eval_t.extend(list(U[0]))
        for i in range(1, t_max):
            eval_c.extend(list(S[i]))
            eval_t.extend(list(S[0]))
        eval_c_arr = km.array(eval_c)
        eval_t_arr = km.array(eval_t)
        uneval_c_arr = km.array(eval_c[::-1])
        uneval_t_arr = km.array(eval_t[::-1])

        step_c, step_t = [], []
        for i in range(1, t_max + 1):
            ul = list(U[i])
            for src, dst in get_const_mul_ops(EXP12[i % 4095]):
                step_c.append(ul[src])
                step_t.append(ul[dst])
        for i in range(1, t_max):
            sl = list(S[i])
            for src, dst in get_const_mul_ops(EXP12[i % 4095]):
                step_c.append(sl[src])
                step_t.append(sl[dst])
        step_c_arr = km.array(step_c)
        step_t_arr = km.array(step_t)

        u1_l = list(U[1])
        s0_l = list(S[0])
        prebuilt_phase_cz = [
            (km.array([D_pos[i] for i in da]), km.array([U_pos[j_idx] for j_idx in ua]))
            for da, ua in _DUAL_FORNEY_PHASE_IDX
        ]
        prebuilt_unmul_cz = [
            (km.array([u1_l[i] for i in la]), km.array([s0_l[j_idx] for j_idx in ra]))
            for la, ra in _PHASE_IDX_TOWER_OUT
        ]

        for pos in range(m_pos):
            builder.cx(eval_c_arr, eval_t_arr)
            emit_dual_forney_phase_92(
                builder,
                D1_poly=U[1],
                D2_poly=S[0],
                X_poly=U[0],
                mask_bits=REC[pos],
                anc44=anc44,
                m_bits12=m_bits,
                prebuilt_phase_cz=prebuilt_phase_cz,
                prebuilt_unmul_cz=prebuilt_unmul_cz,
            )
            builder.cx(uneval_c_arr, uneval_t_arr)
            if m_pos == 4095 or pos < m_pos - 1:
                builder.cx(step_c_arr, step_t_arr)

        if m_pos < 4095 and m_pos > 1:
            steps = m_pos - 1
            for i in range(1, t_max + 1):
                emit_gf12_imul_const(builder, U[i], EXP12[(4095 - (steps * i) % 4095) % 4095])
            for i in range(1, t_max):
                emit_gf12_imul_const(builder, S[i], EXP12[(4095 - (steps * i) % 4095) % 4095])

    # =======================================================================
    # ASSEMBLE COMPLETE GEN-4 ZRS-CF REVERSIBLE DQI CIRCUIT
    # =======================================================================
    builder.x(U[0][0])

    for j in range(t_max):
        emit_step_CF(j)

    emit_chien_dual_forney()

    for j in range(t_max - 1, -1, -1):
        emit_inv_step_CF(j)

    builder.x(U[0][0])

    builder.free(m_bits)
    builder.free(bh_flat)
    builder.free(pool_flat)
    builder.free(flags)
    builder.free(U_flat)

    return builder.finish_circuit()


if __name__ == "__main__":
    import random
    from dqi_verifier import compute_syndrome, verify_kickmix_dqi_circuit

    # Test BOTH t=3 (fallback path) AND t=6 (exercises Cut 1 5-way fusion at j=2 AND fallback at j=3,4,5!)
    for t_test in (3, 6):
        t0 = time.perf_counter()
        ct = compile_dqi_zrs_cf(t_max=t_test, m_pos=64)
        dt = time.perf_counter() - t0
        print(
            f"Compiled Gen-4 ZRS-CF t={t_test}, m=64 in {dt:.2f}s: Q={ct.num_qubits}, "
            f"T={ct.operation_statistics().num_toffoli_like:,}, "
            f"ops={ct.operation_statistics().num_instructions:,}",
            flush=True,
        )
        rng = random.Random(20261225 + t_test)
        forced = [
            {},
            {0: 1},
            {63: 0xFFF},
            {0: 4046, 1: 2023},
            {i: 0x555 for i in range(t_test)},
        ]
        # Force h[1] == 0 (pivot 1 at j=1)
        e0 = 0x123
        e1 = mul12(e0, mul12(EXP12[(2 * 3) % 4095], inv12(EXP12[(2 * 17) % 4095])))
        forced.append({3: e0, 17: e1})
        while len(forced) < 128:
            w = rng.randrange(t_test + 1)
            pos = rng.sample(range(64), w)
            forced.append({p: rng.randrange(1, 4096) for p in pos})
        res = verify_kickmix_dqi_circuit(
            ct, t_max=t_test, m_pos=64, n_shots=128, batch_size=128, seed=20261225, forced_errors=forced
        )
        print(f"Gen-4 t={t_test} result: k_fail={res['k_fail']}/128 (synd={res['syndrome_fail']}, ws={res['workspace_fail']}, phase={res['phase_fail']})", flush=True)
        assert res["k_fail"] == 0, f"Gen-4 t={t_test} FAILED: {res}"
    print("GEN-4 ZRS-CF t=3 AND t=6 (5-WAY FUSION + ALL HMR CUTS) PASSED 100% (0 FAILURES)!!", flush=True)
