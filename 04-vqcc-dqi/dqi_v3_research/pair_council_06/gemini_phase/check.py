# SPDX-License-Identifier: Apache-2.0
"""R6 Gemini Phase: Interpolation polynomials, linear forms on child numerators,
data-access rank/width obstructions at depths h = 12 - s (s = 1..4), and a
bit-exact, HMR-verified depth-11 (s = 1) fused numerator-to-phase bridge at Q = 876.
"""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import gc
import hashlib
import json
import math
import runpy
import sys
import time
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
PC06 = HERE.parent
ROOT = PC06.parent
PC02 = ROOT / "pair_council_02"
PC03 = ROOT / "pair_council_03"
PC05 = ROOT / "pair_council_05"
CS290 = ROOT / "clean_sheet_290"

# Import read-only shared references (exact cohort, masks, GF(2^12) tables, bilinear mul terms)
sys.path.insert(0, str(PC02 / "chair"))
sys.path.insert(0, str(PC03 / "chair"))
from phase16 import exp as EXP_POW, weights as dqi_weights, prior as PRIOR, neon as NEON, scale as SCALE
import dual as DUAL_MOD

MOD = 0x1053
SHEAR_TERMS = json.loads((CS290 / "receipts" / "shear.json").read_text(encoding="utf-8"))["VERIFIED"]["terms"]

# ---------------------------------------------------------------------------
# 0. GF(2^12) arithmetic (modulus 0x1053, primitive element 2)
# ---------------------------------------------------------------------------
def gmul_slow(a: int, b: int) -> int:
    v = 0
    for _ in range(12):
        if b & 1:
            v ^= a
        a = (a << 1) ^ (MOD if (a >> 11) else 0)
        b >>= 1
    return v

EXP = [0] * 8192
LOG = [0] * 4096
_cur = 1
for _i in range(4095):
    EXP[_i] = _cur
    EXP[_i + 4095] = _cur
    LOG[_cur] = _i
    _cur = gmul_slow(_cur, 2)
assert _cur == 1 and len(set(EXP[:4095])) == 4095
assert all(int(EXP_POW[j]) == (0 if j == 0 else EXP[j - 1]) for j in range(4096))

EXP_ARR = np.array(EXP, dtype=np.uint16)
LOG_ARR = np.array(LOG, dtype=np.int32)

def gmul(a: int, b: int) -> int:
    return 0 if (a == 0 or b == 0) else EXP[LOG[a] + LOG[b]]

def ginv(a: int) -> int:
    assert a != 0
    return EXP[4095 - LOG[a]]

def gtrace(a: int) -> int:
    t = 0
    v = a
    for _ in range(12):
        t ^= v
        v = gmul(v, v)
    assert t in (0, 1)
    return t

def vmul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    nz = (a != 0) & (b != 0)
    out = np.zeros(np.broadcast_shapes(a.shape, b.shape), dtype=np.uint16)
    aa = np.broadcast_to(a, out.shape)
    bb = np.broadcast_to(b, out.shape)
    out[nz] = EXP_ARR[LOG_ARR[aa[nz]] + LOG_ARR[bb[nz]]]
    return out

def sha_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()

# Gram matrix G_{u,v} = Tr(alpha^{u+v}) and its inverse over F_2 (mapping dot(M, g) <-> Tr(c * g))
def build_trace_gram():
    G = np.zeros((12, 12), dtype=np.uint8)
    for u in range(12):
        for v in range(12):
            G[u, v] = gtrace(gmul(1 << u, 1 << v))
    # Invert G over F_2
    aug = np.hstack([G.copy(), np.eye(12, dtype=np.uint8)])
    for i in range(12):
        piv = next(r for r in range(i, 12) if aug[r, i])
        if piv != i:
            aug[[i, piv]] = aug[[piv, i]]
        for r in range(12):
            if r != i and aug[r, i]:
                aug[r] ^= aug[i]
    Ginv = aug[:, 12:].copy()
    assert np.array_equal((G @ Ginv) % 2, np.eye(12, dtype=np.uint8))
    # Map integer m -> c such that <m, g> = Tr(c * g) for all g
    m_to_c = np.zeros(4096, dtype=np.uint16)
    for m in range(4096):
        c = 0
        for u in range(12):
            parity = 0
            for v in range(12):
                if Ginv[u, v] and ((m >> v) & 1):
                    parity ^= 1
            c |= parity << u
        m_to_c[m] = c
    # Spot check exact pairing on basis
    for u in range(12):
        c = int(m_to_c[1 << u])
        for v in range(12):
            assert gtrace(gmul(c, 1 << v)) == (1 if u == v else 0)
    return G, Ginv, m_to_c

TRACE_G, TRACE_GINV, M_TO_C = build_trace_gram()

def insert_gf2_basis(basis: dict, x: int) -> bool:
    while x:
        b = x.bit_length() - 1
        piv = basis.get(b)
        if piv is None:
            basis[b] = x
            return True
        x ^= piv
    return False

def insert_field_basis(basis: dict, row: np.ndarray) -> bool:
    # Online vectorized Gaussian elimination over GF(2^12)
    r = row.copy()
    nz = np.flatnonzero(r)
    while len(nz):
        col = int(nz[0])
        piv = basis.get(col)
        if piv is None:
            inv_p = ginv(int(r[col]))
            basis[col] = vmul_np(r, np.uint16(inv_p))
            return True
        f = int(r[col])
        r ^= vmul_np(piv, np.uint16(f))
        nz = np.flatnonzero(r)
    return False

def gf_mat_inv(A):
    n = len(A)
    aug = [A[i][:] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for i in range(n):
        piv = next(r for r in range(i, n) if aug[r][i])
        aug[i], aug[piv] = aug[piv], aug[i]
        inv_p = ginv(aug[i][i])
        aug[i] = [gmul(v, inv_p) for v in aug[i]]
        for r in range(n):
            if r != i and aug[r][i]:
                f = aug[r][i]
                aug[r] = [aug[r][c] ^ gmul(f, aug[i][c]) for c in range(2 * n)]
    return [row[n:] for row in aug]

# ---------------------------------------------------------------------------
# 1. Subspace vanishing polynomials L_s(Y) and interpolation matrices (s = 1..4)
# ---------------------------------------------------------------------------
def poly_mul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    out[i + j] ^= gmul(ai, bj)
    return out

def poly_eval(p, x: int) -> int:
    v = 0
    for c in reversed(p):
        v = gmul(v, x) ^ c
    return v

def poly_deriv(p):
    return [p[i] if (i & 1) else 0 for i in range(1, len(p))]

def poly_divmod(num, den):
    # Monic den of degree d
    d = len(den) - 1
    assert den[d] == 1
    rem = num[:]
    if len(rem) < len(den):
        return [0], rem
    q = [0] * (len(rem) - d)
    for i in range(len(rem) - 1, d - 1, -1):
        c = rem[i]
        if c:
            q[i - d] = c
            for j in range(d + 1):
                if den[j]:
                    rem[i - d + j] ^= gmul(c, den[j])
    return q, rem[:d]

def build_subspace_info(s: int):
    M = 1 << s
    # Vanishing polynomial L_s(Y) = prod_{delta in 0..M-1} (Y + delta)
    L = [1]
    for d in range(M):
        L = poly_mul(L, [d, 1])
    assert len(L) == M + 1 and L[M] == 1
    # Verify F_2-linearized (only power-of-2 degrees nonzero)
    for deg_i in range(M + 1):
        if deg_i == 0 or (deg_i & (deg_i - 1)) != 0:
            assert L[deg_i] == 0
    l0 = L[1]
    assert l0 != 0
    # Verify constant derivative L_s'(Y) == l0 and vanishing on V_s
    dL = poly_deriv(L)
    assert dL[0] == l0 and all(v == 0 for v in dL[1:])
    for d in range(M):
        assert poly_eval(L, d) == 0
    # Verify W_p(X) = L_s(X) + L_s(c_p) vanishes on W_p = c_p + V_s for all p
    h = 12 - s
    for p in range(1 << h):
        cp = p << s
        Lc = poly_eval(L, cp)
        for d in range(M):
            assert (poly_eval(L, cp ^ d) ^ Lc) == 0
    # Shifted Vandermonde V_shift[j, d] = d^j and its inverse (interpolation poly coeffs in Y)
    V_shift = [[1 if j == 0 else (0 if d == 0 else EXP[(LOG[d] * j) % 4095]) for d in range(M)] for j in range(M)]
    V_shift_T = [[V_shift[j][d] for j in range(M)] for d in range(M)]
    interp_shift = gf_mat_inv(V_shift_T)  # maps (c_{cp+d}) -> (alpha_{p,j}) of P_p(cp+Y)
    # Local elementary symmetric bit-widths for all subsets Delta of V_s
    sym_or = [0] * (M + 1)
    for mask in range(1, 1 << M):
        poly = [1]
        for d in range(M):
            if (mask >> d) & 1:
                poly = poly_mul(poly, [d, 1])
        r = len(poly) - 1
        for i in range(1, r + 1):
            sym_or[i] |= poly[r - i]
    sym_bitwidths = {i: sym_or[i].bit_count() for i in range(1, M + 1)}
    return {
        "s": s,
        "h": h,
        "M": M,
        "L_poly": L,
        "L_nonzero_terms": {1 << k: L[1 << k] for k in range(s + 1)},
        "l0": l0,
        "l0_inv": ginv(l0),
        "V_shift": V_shift,
        "interp_shift": interp_shift,
        "local_sigma_bitwidths": sym_bitwidths,
    }

# ---------------------------------------------------------------------------
# 2. Part B: Unshifted table-bloat rank theorem & data-access / tree bounds
# ---------------------------------------------------------------------------
def verify_table_bloat_and_bounds(subspace_infos):
    rng = np.random.default_rng(20261227)
    # 4095 independent random masks in GF(2^12), c_0 = 0
    c_tilde = np.zeros(4096, dtype=np.uint16)
    c_tilde[1:] = rng.integers(0, 4096, size=4095, dtype=np.uint16)
    bloat = {}
    for s in range(5):
        M = 1 << s
        h = 12 - s
        n_win = 1 << h
        # Online Gaussian elimination bases (tiny memory: <= 136 field rows, <= 432 F_2 rows!)
        basis_raw_field = {}
        basis_shift_field = {}
        basis_raw_f2 = {}
        basis_shift_f2 = {}
        if s <= 3:
            subset_masks = list(range(1, 1 << M))
        else:
            subset_masks = [1 << i for i in range(M)]
            for i in range(M):
                for j in range(i + 1, M):
                    subset_masks.append((1 << i) | (1 << j))
            for sz in range(3, M + 1):
                for start in range(M):
                    m = 0
                    for t in range(sz):
                        m |= 1 << ((start + t) % M)
                    subset_masks.append(m)
                for step in (3, 5, 7):
                    for start in range(M):
                        m = 0
                        for t in range(sz):
                            m |= 1 << ((start + t * step) % M)
                        subset_masks.append(m)
            subset_masks = sorted(set(subset_masks))

        p_arr = np.arange(n_win, dtype=np.uint16)
        cp_arr = (p_arr << s).astype(np.uint16)
        cp_pows = [np.ones(n_win, dtype=np.uint16)]
        for _ in range(1, M):
            cp_pows.append(vmul_np(cp_pows[-1], cp_arr))
        c_win = [c_tilde[cp_arr ^ d] for d in range(M)]

        expected_raw_field = (M * (M + 1)) // 2
        expected_raw_f2 = min(n_win, 12 * expected_raw_field)
        expected_shift_f2 = min(n_win, 12 * M)

        for mask in subset_masks:
            elts = [d for d in range(M) if (mask >> d) & 1]
            r = len(elts)
            inv_deriv = {}
            for d in elts:
                prod = 1
                for e in elts:
                    if e != d:
                        prod = gmul(prod, d ^ e)
                inv_deriv[d] = ginv(prod)
            # Verify Lagrange orthogonality: sum_{d in Delta} d^m / d_Delta'(d) == 0 for 0 <= m <= r - 2
            for m_deg in range(r - 1):
                orth = 0
                for d in elts:
                    dm = 1 if m_deg == 0 else (0 if d == 0 else EXP[(LOG[d] * m_deg) % 4095])
                    orth ^= gmul(dm, inv_deriv[d])
                assert orth == 0
            for k in range(r):
                row_shift = np.zeros(n_win, dtype=np.uint16)
                row_raw = np.zeros(n_win, dtype=np.uint16)
                for d in elts:
                    w_d = inv_deriv[d]
                    dk = 1 if k == 0 else (0 if d == 0 else EXP[(LOG[d] * k) % 4095])
                    coef_s = gmul(dk, w_d)
                    if coef_s:
                        row_shift ^= vmul_np(np.uint16(coef_s), c_win[d])
                    acc = np.zeros(n_win, dtype=np.uint16)
                    for j in range(k + 1):
                        if (k & j) == j:
                            dj = 1 if (k - j) == 0 else (0 if d == 0 else EXP[(LOG[d] * (k - j)) % 4095])
                            cj = gmul(dj, w_d)
                            if cj:
                                acc ^= vmul_np(np.uint16(cj), cp_pows[j])
                    row_raw ^= vmul_np(acc, c_win[d])
                insert_field_basis(basis_raw_field, row_raw)
                insert_field_basis(basis_shift_field, row_shift)
                if len(basis_raw_f2) < expected_raw_f2 or len(basis_shift_f2) < expected_shift_f2:
                    for b in range(12):
                        if len(basis_raw_f2) < expected_raw_f2:
                            bits_r = ((row_raw >> b) & 1).astype(np.uint8)
                            insert_gf2_basis(basis_raw_f2, int.from_bytes(np.packbits(bits_r, bitorder="little"), "little"))
                        if len(basis_shift_f2) < expected_shift_f2:
                            bits_s = ((row_shift >> b) & 1).astype(np.uint8)
                            insert_gf2_basis(basis_shift_f2, int.from_bytes(np.packbits(bits_s, bitorder="little"), "little"))
            # For s == 4 (algebraic upper bound C(17,2)=136 proved by orthogonality), stop once lower bound saturates
            if (
                s == 4
                and len(basis_raw_field) == expected_raw_field
                and len(basis_shift_field) == M
                and len(basis_raw_f2) == expected_raw_f2
                and len(basis_shift_f2) == expected_shift_f2
            ):
                break

        rank_raw_field = len(basis_raw_field)
        rank_shift_field = len(basis_shift_field)
        rank_raw_f2 = len(basis_raw_f2)
        rank_shift_f2 = len(basis_shift_f2)
        assert rank_raw_field == expected_raw_field, (s, rank_raw_field, expected_raw_field)
        assert rank_shift_field == M, (s, rank_shift_field, M)
        assert rank_raw_f2 == expected_raw_f2, (s, rank_raw_f2, expected_raw_f2)
        assert rank_shift_f2 == expected_shift_f2, (s, rank_shift_f2, expected_shift_f2)

        bloat[s] = {
            "depth_h": h,
            "window_size_M": M,
            "num_windows": n_win,
            "subsets_checked": len(subset_masks),
            "exhaustive_subsets": (s <= 3),
            "rank_raw_GF4096": rank_raw_field,
            "rank_shift_GF4096": rank_shift_field,
            "table_bloat_factor": rank_raw_field / M,
            "rank_raw_F2": rank_raw_f2,
            "rank_shift_F2": rank_shift_f2,
            "saturates_all_prefix_functions_F2": (rank_raw_f2 == n_win),
        }

    # Exact CZ-bilinear data-access cost table per node (and x35 worst-case nodes)
    # T_access(s, h_L) = (2^h_L - 1 - h_L) + (2^h_H - 1 - h_H) + 12 * 2^s * (2^h_H - 1)
    # where h_H = 12 - s - h_L >= 0
    access_table = {}
    for h_L in (4, 5, 6, 7, 8):
        anc_low = (1 << h_L) - 1 - h_L
        row = {"clean_ancillas_for_low_monomials": anc_low, "by_s": {}}
        for s in range(5):
            h = 12 - s
            if h_L > h:
                continue
            h_H = h - h_L
            M = 1 << s
            low_ccx = anc_low
            high_ccx = (1 << h_H) - 1 - h_H
            high_x_payload = 12 * M * ((1 << h_H) - 1)
            total_node = low_ccx + high_ccx + high_x_payload
            # Check exact closed form: 12 * 2^(12-h_L) + 2^h_L + 2^(12-s-h_L) - 12 * 2^s + s - 14
            closed = 12 * (1 << (12 - h_L)) + (1 << h_L) + (1 << h_H) - 12 * M + s - 14
            assert total_node == closed
            # Also unshifted raw-table cost if keeping 35 slots with bloat factor B = (M+1)/2
            # (i.e. B * 2^h_H slices instead of 2^h_H * M? Wait: per single 12-bit word slot,
            # raw table has C(M+1, 2) tables of h bits vs M tables of h bits = bloat (M+1)/2!)
            bloat_tables = (M * (M + 1)) // 2
            raw_slot_slices = bloat_tables * (1 << h_H)
            raw_slot_high_x_g = 12 * (raw_slot_slices - 1)
            row["by_s"][s] = {
                "h": h,
                "h_H": h_H,
                "lifted_payload_bits": 12 * M,
                "T_node_lifted_access_only": total_node,
                "T_35_nodes_lifted_access_only": 35 * total_node,
                "raw_35_slot_bloat_high_x_g_only": 35 * raw_slot_high_x_g,
            }
        access_table[f"h_L={h_L}"] = row

    # Exact single-slot bilinear phase rank bounds (49,140 independent mask bits)
    # 1) General quadratic span in (24 + T) wires: C(25 + T, 2) + 1 >= 49140
    t_gen = next(t for t in range(1000) if math.comb(25 + t, 2) + 1 >= 49140)
    # 2) Separated x-wires V_0 and linear-in-g wires V_1: (1 + d0) * d1 >= 49140, d0 + d1 <= 24 + T
    t_sep = next(t for t in range(1000) if ((25 + t) // 2) * ((26 + t) // 2) >= 49140)
    assert t_gen == 289 and t_sep == 419

    # Exact TREE.md §5 recombination sum saved by stopping at depth h = 12 - s
    @lru_cache(None)
    def max_tree_work(n: int, levels_left: int, padding: bool) -> int:
        if levels_left == 0:
            return 0
        half = 1 << (levels_left - 1)
        lo = 0 if padding else max(0, n - half)
        return max(
            (n - 1 if (0 < j < n) else 0)
            + max_tree_work(n - j, levels_left - 1, padding)
            + max_tree_work(j, levels_left - 1, False)
            for j in range(lo, min(n, half) + 1)
        )

    @lru_cache(None)
    def max_top_work(n: int, total_levels: int, stop_after: int, padding: bool) -> int:
        if stop_after == 0 or total_levels == 0:
            return 0
        half = 1 << (total_levels - 1)
        lo = 0 if padding else max(0, n - half)
        return max(
            (n - 1 if (0 < j < n) else 0)
            + max_top_work(n - j, total_levels - 1, stop_after - 1, padding)
            + max_top_work(j, total_levels - 1, stop_after - 1, False)
            for j in range(lo, min(n, half) + 1)
        )

    tree_savings = {}
    full_pad = max_tree_work(35, 12, True)
    full_nopad = max_tree_work(35, 12, False)
    assert (full_pad, full_nopad) == (342, 327)
    for s in range(5):
        h = 12 - s
        top_pad = max_top_work(35, 12, h, True)
        top_nopad = max_top_work(35, 12, h, False)
        tree_savings[s] = {
            "stop_depth_h": h,
            "top_work_with_padding": top_pad,
            "saved_work_with_padding": full_pad - top_pad,
            "saved_recomb_T_with_padding": 3 * 42 * (full_pad - top_pad),
            "top_work_no_padding": top_nopad,
            "saved_work_no_padding": full_nopad - top_nopad,
            "saved_recomb_T_no_padding": 3 * 42 * (full_nopad - top_nopad),
        }

    # Verify s = 2 (4-point window) shifted-moment local leaf recovery on ALL 15 nonempty subsets
    # and price the shifted-moment lifting recurrence M'_j = n'_j + sum_{i=1}^j sigma_i M'_{j-i}
    info2 = subspace_infos[2]
    V2_inv = gf_mat_inv(info2["V_shift"])
    for mask in range(1, 16):
        elts = [d for d in range(4) if (mask >> d) & 1]
        gs_ref = [1 + ((97 * (d + 1) + 13 * mask) % 4095) if ((mask >> d) & 1) else 0 for d in range(4)]
        gs_sel = [gs_ref[d] for d in elts]
        N_loc, D_loc = build_node_poly(elts, gs_sel, 0)
        r = len(elts)
        m_loc = [0] * 4
        for j in range(4):
            val = N_loc[r - 1 - j] if j < r else 0
            for i in range(1, min(j, r) + 1):
                val ^= gmul(D_loc[r - i], m_loc[j - i])
            m_loc[j] = val
        # Fixed p-independent Clifford Vandermonde inverse recovers all 4 amplitudes (g_0, g_1, g_2, g_3)!
        rec_g = [0] * 4
        for d in range(4):
            acc = 0
            for j in range(4):
                acc ^= gmul(V2_inv[d][j], m_loc[j])
            rec_g[d] = acc
        assert rec_g == gs_ref

    local_lift_costs = {}
    for s in range(1, 5):
        M = 1 << s
        bw = subspace_infos[s]["local_sigma_bitwidths"]
        # M'_j = n'_j + sum_{i=1}^j sigma_i M'_{j-i} for j = 1..M-1:
        # Each term sigma_i * M'_{j-i} costs <= min(42, 12 * bw[i]) CCX!
        # (Note: excludes Taylor shift X -> c_p + Y of (N_p, D_p) which needs extra 12-bit c_p muls!)
        lift_ccx_per_node = sum(
            min(42, 12 * bw[i])
            for j in range(1, M)
            for i in range(1, j + 1)
        )
        local_lift_costs[s] = {
            "window_size_M": M,
            "local_sigma_bitwidths": bw,
            "shifted_moment_recurrence_CCX_per_node_fwd": lift_ccx_per_node,
            "shifted_moment_recurrence_CCX_35_nodes_roundtrip": 2 * 35 * lift_ccx_per_node,
            "excludes_taylor_shift_by_cp_and_routing": True,
        }

    return {
        "unshifted_table_bloat": bloat,
        "cz_bilinear_access_table": access_table,
        "local_shifted_lifting_cost_model": local_lift_costs,
        "s2_all_15_subsets_clifford_vandermonde_recovery_verified": True,
        "single_slot_lower_bounds": {
            "general_quadratic_span_T_per_slot": t_gen,
            "general_quadratic_span_35_slots": 35 * t_gen,
            "separated_V0_V1_T_per_slot": t_sep,
            "separated_V0_V1_35_slots": 35 * t_sep,
            "r2_phase16_T_per_slot_core": 518,
            "r2_phase16_T_total": 19215,
            "h_L8_unconstrained_T_per_slot": 438,
            "h_L8_unconstrained_35_slots": 35 * 438,
        },
        "tree_recombination_savings_model": tree_savings,
    }

# ---------------------------------------------------------------------------
# 3. Part C: Exact algebraic verification of all 3 window-phase identities
#    at depths h = 11, 10, 9, 8 (s = 1, 2, 3, 4) across 102,400 + 154 cases
# ---------------------------------------------------------------------------
def build_node_poly(xs, gs, pad_zeros: int):
    # D(X) = X^pad_zeros * prod_{x in xs} (X + x)
    # N(X) = X^pad_zeros * sum_{x in xs} g_x * prod_{y != x} (X + y)
    k = len(xs)
    r = pad_zeros + k
    D = [1]
    for x in xs:
        D = poly_mul(D, [x, 1])
    N = [0] * max(1, k)
    for i, x in enumerate(xs):
        # Quotient D / (X + x) by synthetic division
        q = [0] * k
        acc = 0
        for j in range(k, 0, -1):
            acc = D[j] ^ gmul(acc, x)
            q[j - 1] = acc
        assert (D[0] ^ gmul(acc, x)) == 0
        g = gs[i]
        for j in range(k):
            if q[j]:
                N[j] ^= gmul(g, q[j])
    # Multiply both by X^pad_zeros
    D_full = [0] * pad_zeros + D
    N_full = [0] * pad_zeros + (N if k > 0 else [])
    if len(N_full) < r:
        N_full.extend([0] * (r - len(N_full)))
    assert len(D_full) == r + 1 and D_full[r] == 1 and len(N_full) == r
    return N_full, D_full

def verify_algebraic_depths_s1_to_s4(data_all: np.ndarray, subspace_infos, quick: bool):
    # data_all has shape (N, 70): columns 0..34 are sorted x (padded on left by 0),
    # columns 35..69 are g = x * e (0 where x == 0).
    rng = np.random.default_rng(20260606)
    # 4095 independent classical masks in trace form (c_tilde[0] = 0)
    c_tilde = np.zeros(4096, dtype=np.uint16)
    c_tilde[1:] = rng.integers(0, 4096, size=4095, dtype=np.uint16)
    # Verify exact invertibility of classical transforms c_tilde <-> mu <-> a for s=1..4
    banks = {}
    for s in range(1, 5):
        info = subspace_infos[s]
        M = info["M"]
        h = info["h"]
        n_win = 1 << h
        l0_inv = info["l0_inv"]
        mu = np.zeros((n_win, M), dtype=np.uint16)
        a_interp = np.zeros((n_win, M), dtype=np.uint16)
        # Precompute classical banks for all 2^h windows and verify exact inversion back to c_tilde!
        for p in range(n_win):
            cp = p << s
            c_loc = [int(c_tilde[cp ^ d]) for d in range(M)]
            # mu_{p, t} = l0^{-1} sum_{x in W_p} x^t c_x
            for t in range(M):
                acc = 0
                for d in range(M):
                    x = cp ^ d
                    xt = 1 if t == 0 else (0 if x == 0 else EXP[(LOG[x] * t) % 4095])
                    if xt and c_loc[d]:
                        acc ^= gmul(xt, c_loc[d])
                mu[p, t] = gmul(l0_inv, acc)
            # Interpolation polynomial P_p(X) = sum_j a_{p,j} X^j via shifted P_p(cp + Y) then expand Y = X + cp
            # alpha_{p, u} = sum_d interp_shift[u][d] * c_{cp+d}
            alpha = [0] * M
            ish = info["interp_shift"]
            for u in range(M):
                acc = 0
                for d in range(M):
                    if ish[u][d] and c_loc[d]:
                        acc ^= gmul(ish[u][d], c_loc[d])
                alpha[u] = acc
            # Expand sum_u alpha[u] (X + cp)^u = sum_j a_{p,j} X^j
            for u in range(M):
                au = alpha[u]
                if not au:
                    continue
                for j in range(u + 1):
                    if (u & j) == j:  # binom(u, j) mod 2 == 1
                        cp_pow = 1 if (u - j) == 0 else (0 if cp == 0 else EXP[(LOG[cp] * (u - j)) % 4095])
                        a_interp[p, j] ^= gmul(au, cp_pow)
            # Check P_p(x) == c_x for all x in W_p, and exact recovery of c_loc from mu via Vandermonde
            for d in range(M):
                x = cp ^ d
                assert poly_eval(a_interp[p].tolist(), x) == c_loc[d]
            # Check mu -> c_tilde inversion on first 16 windows (and p=n_win-1)
            if p < 16 or p == n_win - 1:
                V_un = [[1 if t == 0 else (0 if (cp ^ d) == 0 else EXP[(LOG[cp ^ d] * t) % 4095]) for d in range(M)] for t in range(M)]
                V_un_inv = gf_mat_inv(V_un)
                for d in range(M):
                    rec = 0
                    for t in range(M):
                        if V_un_inv[d][t] and mu[p, t]:
                            rec ^= gmul(V_un_inv[d][t], int(mu[p, t]))
                    assert gmul(info["l0"], rec) == c_loc[d]
        banks[s] = (mu, a_interp)

    # Check ALL cases (quick: 1000 weighted + 154 directed; full: ALL 102400 weighted + 154 directed!)
    X_all = data_all[:, :35]
    G_all = data_all[:, 35:]
    n_total = len(data_all)
    assert n_total == 102554
    # Reference phase for all 102,554 cases (vectorized!)
    prod_ref = vmul_np(c_tilde[X_all], G_all)
    sum_ref = np.bitwise_xor.reduce(prod_ref, axis=1)
    phi_ref = np.array([gtrace(int(v)) for v in sum_ref], dtype=np.uint8)

    # Select indices to run the full polynomial tree identity test
    if quick:
        idx_list = list(range(500)) + list(range(102400, 102554))
    else:
        idx_list = list(range(n_total))

    stats = {}
    worked_examples = {}
    for s in range(1, 5):
        info = subspace_infos[s]
        M = info["M"]
        h = info["h"]
        L_terms = info["L_nonzero_terms"]
        mu, a_interp = banks[s]

        # Vectorized statistics across ALL 102,400 weighted and 154 directed
        bins_all = X_all >> s
        def cohort_stats(sl):
            B = bins_all[sl]
            X = X_all[sl]
            n_c = len(B)
            # Number of nonempty windows per case
            b_counts = 1 + np.count_nonzero(B[:, 1:] != B[:, :-1], axis=1)
            # Count of multi-point nonzero windows (r_p >= 2, p >= 1) and full windows (r_p == M, p >= 1)
            multi_nz = 0
            full_nz = 0
            max_real_r = 0
            p0_has_real = 0
            for row_i in range(n_c):
                row_b = B[row_i]
                row_x = X[row_i]
                # group runs
                i = 0
                while i < 35:
                    p = int(row_b[i])
                    j = i + 1
                    while j < 35 and int(row_b[j]) == p:
                        j += 1
                    r = j - i
                    if p == 0:
                        real_cnt = int(np.count_nonzero(row_x[i:j]))
                        if real_cnt > 0:
                            p0_has_real += 1
                        if real_cnt > max_real_r:
                            max_real_r = real_cnt
                    else:
                        if r >= 2:
                            multi_nz += 1
                        if r == M:
                            full_nz += 1
                        if r > max_real_r:
                            max_real_r = r
                    i = j
            return {
                "cases": n_c,
                "max_nonempty_nodes_b": int(b_counts.max()),
                "cases_with_b_eq_35": int(np.sum(b_counts == 35)),
                "mean_nonempty_nodes_b": round(float(b_counts.mean()), 3),
                "total_nonzero_nodes_deg_ge_2": multi_nz,
                "mean_nonzero_nodes_deg_ge_2_per_case": round(multi_nz / n_c, 4),
                "total_full_nonzero_windows": full_nz,
                "cases_with_p0_real_root": p0_has_real,
                "max_real_degree_in_window": max_real_r,
            }

        w_stat = cohort_stats(slice(0, 102400))
        d_stat = cohort_stats(slice(102400, 102554))

        # Exhaustively verify singleton (r=1, p>0) identities for ALL x in 1..4095!
        for x0 in range(1 << s, 4096):
            p0 = x0 >> s
            # M_j / g = x0^j
            x_pows = [1] * M
            for t in range(1, M):
                x_pows[t] = gmul(x_pows[t - 1], x0)
            v_lau = 0
            for t in range(M):
                v_lau ^= gmul(int(a_interp[p0, t]), x_pows[t])
            assert v_lau == int(c_tilde[x0])
            v_lift = 0
            for t in range(M):
                ht = 0
                for pow2, lc in L_terms.items():
                    if pow2 > t:
                        ht ^= gmul(lc, x_pows[pow2 - 1 - t])
                v_lift ^= gmul(int(mu[p0, t]), ht)
            assert v_lift == int(c_tilde[x0])

        # Exact polynomial-tree verification across ALL cases (using exhaustive singleton theorem
        # for r=1, p>0 and explicit build_node_poly + recurrence for every r>=2 or p==0 window!)
        checked = 0
        poly_nodes_checked = 0
        mismatches_laurent = 0
        mismatches_lifted = 0
        mismatches_raw_linear = 0
        for idx in idx_list:
            row_x = X_all[idx]
            row_g = G_all[idx]
            row_b = bins_all[idx]
            acc_laurent = 0
            acc_lifted = 0
            acc_raw = 0
            i = 0
            while i < 35:
                p = int(row_b[i])
                j = i + 1
                while j < 35 and int(row_b[j]) == p:
                    j += 1
                r = j - i
                if r == 1 and p > 0:
                    x0 = int(row_x[i])
                    g0 = int(row_g[i])
                    prod_s = gmul(int(c_tilde[x0]), g0)
                    acc_laurent ^= prod_s
                    acc_lifted ^= prod_s
                    acc_raw ^= prod_s
                else:
                    poly_nodes_checked += 1
                    xs = [int(row_x[t]) for t in range(i, j) if row_x[t] != 0]
                    gs = [int(row_g[t]) for t in range(i, j) if row_x[t] != 0]
                    pad_z = r - len(xs)
                    N_poly, D_poly = build_node_poly(xs, gs, pad_z)
                    m_vec = [0] * M
                    for t in range(M):
                        val = N_poly[r - 1 - t] if t < r else 0
                        for u in range(1, min(t, r) + 1):
                            du = D_poly[r - u]
                            if du and m_vec[t - u]:
                                val ^= gmul(du, m_vec[t - u])
                        m_vec[t] = val
                    for t in range(M):
                        if m_vec[t] and a_interp[p, t]:
                            acc_laurent ^= gmul(int(a_interp[p, t]), m_vec[t])
                    hat_n = [0] * M
                    for t in range(M):
                        ht = 0
                        for pow2, lc in L_terms.items():
                            if pow2 > t:
                                mv = m_vec[pow2 - 1 - t]
                                if mv:
                                    ht ^= gmul(lc, mv)
                        hat_n[t] = ht
                        if ht and mu[p, t]:
                            acc_lifted ^= gmul(int(mu[p, t]), ht)
                    if p > 0 and r == M:
                        assert hat_n == N_poly
                    if xs:
                        d_real = [1]
                        for x in xs:
                            d_real = poly_mul(d_real, [x, 1])
                        d_real_der = poly_deriv(d_real)
                        for k in range(len(xs)):
                            nk = N_poly[pad_z + k]
                            if not nk:
                                continue
                            lam = 0
                            for x in xs:
                                xk = 1 if k == 0 else EXP[(LOG[x] * k) % 4095]
                                inv_dp = ginv(poly_eval(d_real_der, x))
                                lam ^= gmul(gmul(xk, inv_dp), int(c_tilde[x]))
                            acc_raw ^= gmul(lam, nk)
                i = j
            if gtrace(acc_laurent) != phi_ref[idx]:
                mismatches_laurent += 1
            if gtrace(acc_lifted) != phi_ref[idx]:
                mismatches_lifted += 1
            if gtrace(acc_raw) != phi_ref[idx]:
                mismatches_raw_linear += 1
            checked += 1

        assert mismatches_laurent == 0 and mismatches_lifted == 0 and mismatches_raw_linear == 0

        # Concrete worked example for each s in {1, 2, 3, 4}:
        # Pick (a) full window p = 1 (xs = M..2M-1), (b) partial window p = 3, (c) p = 0 with pad_z = 35 - (M-1)
        ex_s = {}
        # Full window p = 1
        cp1 = 1 << s
        xs_full = [cp1 ^ d for d in range(M)]
        gs_full = [1 + ((37 * (d + 1)) % 4095) for d in range(M)]
        Nf, Df = build_node_poly(xs_full, gs_full, 0)
        # Verify N_full == hat_N directly!
        sum_dir = 0
        for x, g in zip(xs_full, gs_full):
            sum_dir ^= gmul(int(c_tilde[x]), g)
        sum_lin = 0
        for t in range(M):
            sum_lin ^= gmul(int(mu[1, t]), Nf[t])
        assert sum_dir == sum_lin
        # Zero-padded window p = 0 with m = 35 - min(2, M-1) zeros and real points {1} (or {1, 3})
        xs_z = [1] if s == 1 else [1, 3]
        gs_z = [0x123] if s == 1 else [0x123, 0x456]
        pad_z = 35 - len(xs_z)
        Nz, Dz = build_node_poly(xs_z, gs_z, pad_z)
        # Laurent moments of (Nz, Dz) using ONLY top M coefficients (degree-blind!)
        mz = [0] * M
        for t in range(M):
            v = Nz[34 - t]
            for u in range(1, t + 1):
                v ^= gmul(Dz[35 - u], mz[t - u])
            mz[t] = v
        sum_z_dir = 0
        for x, g in zip(xs_z, gs_z):
            sum_z_dir ^= gmul(int(c_tilde[x]), g)
        sum_z_lau = 0
        for t in range(M):
            sum_z_lau ^= gmul(int(a_interp[0, t]), mz[t])
        assert sum_z_dir == sum_z_lau
        ex_s = {
            "full_window_p1": {
                "prefix_p": 1,
                "degree_r": M,
                "hat_N_equals_raw_N": True,
                "field_inner_product_hex": hex(sum_dir),
                "phase_bit": gtrace(sum_dir),
            },
            "zero_padded_p0": {
                "prefix_p": 0,
                "padding_zeros_m": pad_z,
                "real_roots": xs_z,
                "total_degree_r0": 35,
                "nonzero_top_coeffs_N0": len(xs_z),
                "field_inner_product_hex": hex(sum_z_dir),
                "phase_bit": gtrace(sum_z_dir),
            },
        }
        worked_examples[s] = ex_s
        stats[s] = {
            "depth_h": h,
            "window_size_M": M,
            "cases_verified": checked,
            "poly_nodes_checked_explicitly": poly_nodes_checked,
            "singletons_verified_exhaustively": 4096 - (1 << s),
            "errors_laurent_identity": mismatches_laurent,
            "errors_lifted_numerator_identity": mismatches_lifted,
            "errors_raw_linear_form_identity": mismatches_raw_linear,
            "weighted_cohort_stats": w_stat,
            "directed_cohort_stats": d_stat,
        }
        print(f"VERIFIED algebraic s={s} (h={h}) checked={checked} errors=0", flush=True)

    return stats, worked_examples

# ---------------------------------------------------------------------------
# 4. Part D: Bit-exact, HMR-verified Depth-11 (s = 1) Fused Numerator-to-Phase
#    Circuit at EXACT Q = 876 (all 4,095 independent classical masks restored!)
# ---------------------------------------------------------------------------
def build_mul_11x12_terms():
    """Find gamma in GF(2^12)* so L_gamma^T f_0 == 1 (only bit 0 set).
    Since 2*p has bit 0 == 0, term 0 vanishes identically -> 41 CCX in-place!
    """
    def linear_transpose(gamma: int, form: int) -> int:
        # <f, gamma * a> = <L_gamma^T f, a>
        out = 0
        for i in range(12):
            prod = gmul(gamma, 1 << i)
            if (prod & form).bit_count() & 1:
                out |= 1 << i
        return out

    f0 = SHEAR_TERMS[0][0]
    gamma_kill = None
    for g in range(1, 4096):
        if linear_transpose(g, f0) == 1:
            gamma_kill = g
            break
    assert gamma_kill is not None
    gamma_inv = ginv(gamma_kill)
    reduced = []
    for f, m in SHEAR_TERMS:
        lf = linear_transpose(gamma_kill, f)
        rf = linear_transpose(gamma_inv, f)
        # Mask out bit 0 of lf because operand a = 2*p has bit 0 == 0 identically
        lf_nz = lf & ~1
        if lf_nz == 0:
            continue
        reduced.append((lf_nz, rf, m))
    assert len(reduced) == 41
    # Exhaustive bilinear verification on ALL 11 x 12 = 132 basis pairs (2*2^i, 2^j)
    for i in range(1, 12):
        a = 1 << i
        for j in range(12):
            b = 1 << j
            z = 0
            for lf, rf, m in reduced:
                if ((lf & a).bit_count() & 1) and ((rf & b).bit_count() & 1):
                    z ^= m
            assert z == gmul(a, b)
    return gamma_kill, reduced

GAMMA_KILL, MUL_41_TERMS = build_mul_11x12_terms()

def encode_depth11_from_tree(x: np.ndarray, g: np.ndarray):
    """Build the exact depth-11 (s=1) numerator state directly from tree node polynomials.
    Returns (x_pos, w_depth11, num_deg2_pairs):
      - For p >= 1, r_p == 1: slot holds (x = 2p+beta, w = N_{p,0} = g_x).
      - For p >= 1, r_p == 2: consecutive slots (i, i+1) hold
            (2p, N_{p,0}) and (2p+1, N_{p,1}),
        where N_p(X) = N_{p,0} + N_{p,1} X = (g_{2p}+g_{2p+1}) X + ((2p+1)g_{2p} + (2p)g_{2p+1}).
      - For p == 0: r_0 slots hold (0..0, beta_0) and (0..0, N_{0, r_0-1}).
    """
    n = len(x)
    w = g.copy()
    p = x >> 1
    # Vectorized over all 34 adjacent pairs (i, i+1)
    # Note: for p >= 1, at most 2 consecutive slots share p, so adjacent pairs are disjoint!
    # For p == 0, p_i == 0 so mask (p_i == p_{i+1}) & (p_i != 0) selects exact r_p == 2 nonzero nodes!
    total_pairs = 0
    for i in range(34):
        is_pair = (p[:, i] == p[:, i + 1]) & (p[:, i] != 0)
        if np.any(is_pair):
            total_pairs += int(np.count_nonzero(is_pair))
            g0 = g[is_pair, i]
            g1 = g[is_pair, i + 1]
            # Check x_i == 2p, x_{i+1} == 2p + 1
            x0 = x[is_pair, i]
            x1 = x[is_pair, i + 1]
            assert np.all((x0 & 1) == 0) and np.all(x1 == (x0 ^ 1))
            n1 = g0 ^ g1
            n0 = vmul_np(x1, g0) ^ vmul_np(x0, g1)
            # Verify N(X) / ((X+x0)(X+x1)) == g0/(X+x0) + g1/(X+x1) => n0 ^ x0*n1 == g0
            assert np.array_equal(n0 ^ vmul_np(x0, n1), g0)
            w[is_pair, i] = n0
            w[is_pair, i + 1] = n1
    return x, w, total_pairs

class Depth11Circuit(NEON["StrictCircuit"]):
    """Exact bit-parallel gate simulator with full HMR verification (including multi-CZ payers)."""
    def __init__(self, n, inputs):
        super().__init__(n, inputs)
        self.held = {}
        self.delayed = 0
        self.classical_extra = 0

    def hold(self, w, key):
        assert key not in self.held and w in self.live
        self.held[key] = self.read(w)
        self.count["HMR"] += 1
        self.wire[w] = 0
        self.release(w)
        self.delayed += 1
        self.classical_extra = max(self.classical_extra, len(self.held))

    def settle(self, key, w1, w2):
        assert w1 != w2 and self.held.pop(key) == (self.read(w1) & self.read(w2))
        self.count["CZ_IF_HMR"] += 1

    def hmr(self, w, payer):
        self.classical_extra = max(self.classical_extra, len(self.held) + 1)
        super().hmr(w, payer)

    def mul_11x12_xor(self, a_wires_1_to_11, b_wires_0_to_11, dest_wires_0_to_11, tag):
        """In-place dest ^= (2*p) * u using 41 CCX, 0 ancillas, 0 HMR.
        a_wires_1_to_11 has length 11 representing bits 1..11 of (2*p); bit 0 is identically 0.
        """
        assert len(a_wires_1_to_11) == 11 and len(b_wires_0_to_11) == 12 and len(dest_wires_0_to_11) == 12
        # Map bit index 1..11 to wire
        a_map = {k + 1: a_wires_1_to_11[k] for k in range(11)}
        for lf, rf, m in MUL_41_TERMS:
            lbits = [b for b in range(1, 12) if (lf >> b) & 1]
            rbits = [b for b in range(12) if (rf >> b) & 1]
            dbits = [b for b in range(12) if (m >> b) & 1]
            assert lbits and rbits and dbits
            lp = a_map[lbits[0]]
            rp = b_wires_0_to_11[rbits[0]]
            dp = dest_wires_0_to_11[dbits[0]]
            prep = []
            for b in lbits[1:]:
                prep.append((a_map[b], lp))
            for b in rbits[1:]:
                prep.append((b_wires_0_to_11[b], rp))
            for b in dbits[1:]:
                prep.append((dp, dest_wires_0_to_11[b]))
            for s_w, t_w in prep:
                self.cx(s_w, t_w)
            self.ccx(lp, rp, dp, tag)
            for s_w, t_w in reversed(prep):
                self.cx(s_w, t_w)

    def restore_marker(self, dst, src, val):
        if src != dst:
            assert dst in self.pool and self.wire[dst] == 0
            self.pool.remove(dst)
            self.live.add(dst)
            self.wire[dst], self.wire[src] = self.wire[src], self.wire[dst]
            self.count["SWAP"] += 1
            self.release(src)
        assert self.read(dst) == val and not self.held
        self.init = (*self.init, dst)
        self.fixed = (*self.fixed, val)
        self.finish()

def run_depth11_phase_circuit(x, w_depth11, bank_anf, expect, check_g_mid=None):
    """Complete bit-exact Depth-11 (s = 1) fused numerator-to-phase circuit at Q = 876.
    Input/Output boundary: 750 qubits = 50 Elias-Fano markers H[0..49] + 35*(8 low pos + 12 depth-11 word).
    Never branches classically on degree r_p or prefix p.
    Restores exact depth-11 numerators (N_{p,0}, N_{p,1}) on all 750 qubits!
    """
    n = len(x)
    packer = NEON["pack_bits_np"]
    plane = NEON["int_to_bitplanes"]

    h = x >> 8
    assert (h[:, 1:] >= h[:, :-1]).all()
    M_ef = np.zeros((n, 50), dtype=np.uint8)
    M_ef[np.arange(n)[:, None], h + np.arange(35)] = 1
    assert (M_ef.sum(axis=1) == 35).all()

    inputs = [packer(col) for col in M_ef.T[:49]]
    for i in range(35):
        inputs.extend(plane(x[:, i] & 255, 8) + plane(w_depth11[:, i], 12))
    assert len(inputs) == 749

    c = Depth11Circuit(n, inputs)
    H = c.init[:49]
    last_value = packer(M_ef[:, 49])
    wire49 = c.allocate(last_value)
    for w_m in H:
        c.cx(w_m, wire49)
    c.flip(wire49)
    c.release(wire49)

    R = [c.allocate() for _ in range(16)]
    c.flip(R[0])
    low_masks = [j for j in range(1, 128) if j & (j - 1)]
    high_masks = [j for j in range(1, 16) if j & (j - 1)]

    def slot_wires(idx):
        st = 49 + 20 * idx
        # pos bits 0..7, value bits 0..11
        return c.init[st : st + 8], c.init[st + 8 : st + 20]

    def bridge_pair(idx_left: int, idx_right: int, R_at_left: bool, reverse: bool):
        """Convert (w[idx_left], w[idx_right]) between (N_{p,0}, N_{p,1}) and (g_{2p}, g_{2p+1})
        controlled on c_eq = [p_{idx_left} == p_{idx_right}].
        Uses current one-hot R[0..15] (at idx_left if R_at_left else at idx_right).
        Cost: 15 (q_h) + 7 (low eq) + 12 (u) + 41 (2p*u) + 12 (w_R ^= c*w_L) = 87 CCX!
        Peak extra ancillas: 1 + 7 + 4 + 12 = 24 (total Q <= 789 << 876).
        """
        posL, valL = slot_wires(idx_left)
        posR, valR = slot_wires(idx_right)
        tag_pref = "bwd_" if reverse else "fwd_"

        # 1. Compute q_h = [h_{idx_left} == h_{idx_right}] directly from R and H (15 CCX, 0-T HMR!)
        q_h = c.allocate()
        if R_at_left:
            # R is at idx_left (<= 33): q_h = R[15] ^ XOR_{j=0}^{14} (R[j] & H[idx_left + 1 + j])
            c.cx(R[15], q_h)
            for j in range(15):
                c.ccx(R[j], H[idx_left + 1 + j], q_h, tag_pref + "eq_h")
        else:
            # R is at idx_right (>= 1): q_h = R[0] ^ XOR_{j=1}^{15} (R[j] & H[idx_right - 1 + j])
            c.cx(R[0], q_h)
            for j in range(1, 16):
                c.ccx(R[j], H[idx_right - 1 + j], q_h, tag_pref + "eq_h")

        # 2. Check 7 low prefix bits posL[1..7] == posR[1..7] AND q_h -> c_eq (7 CCX, 0-T HMR!)
        for t in range(1, 8):
            c.cx(posL[t], posR[t])
            c.flip(posR[t])
        chain = [q_h]
        for t in range(1, 8):
            nxt = c.product(chain[-1], posR[t], tag_pref + "eq_lo")
            chain.append(nxt)
        c_eq = chain[-1]
        # Verify c_eq == [p_{idx_left} == p_{idx_right}] across all lanes!
        assert c.read(c_eq) == packer((x[:, idx_left] >> 1) == (x[:, idx_right] >> 1))

        # Restore posR[1..7] BEFORE using posR in 2p (keep chain intact until HMR after step 4!)
        # Wait: HMR of chain[t] needs posR[t] toggled, so let's NOT use posR[1..7] for 2p; use posL[1..7]!!
        # Check: when c_eq == 1, p_{idx_left} == p_{idx_right}, so posL[1..7] IS bits 1..7 of 2*p!
        # And R holds h_{idx_left} == h_{idx_right} whenever c_eq == 1!
        # 3. Extract 4-bit binary h_bin[0..3] from one-hot R[0..15] (0 T, pure CX!)
        h_bin = [c.allocate() for _ in range(4)]
        for j in range(1, 16):
            for b in range(4):
                if (j >> b) & 1:
                    c.cx(R[j], h_bin[b])
        p2_wires = list(posL[1:8]) + h_bin  # bits 1..11 of 2*p

        if not reverse:
            # Forward: (N_0, N_1) -> (g_0, g_1)
            # a) u = c_eq & valR (= c_eq & N_1) (12 CCX)
            u = [c.product(c_eq, valR[b], "fwd_gate_N1") for b in range(12)]
            # b) valL ^= (2*p) * u (41 CCX, in-place, 0 ancillas!)
            c.mul_11x12_xor(p2_wires, u, valL, "fwd_mul11x12")
            # c) HMR-erase u using c_eq and valR (0 T!)
            for b in reversed(range(12)):
                c.undo(u[b], c_eq, valR[b])
            # d) valR ^= c_eq & valL (12 CCX, in-place!)
            for b in range(12):
                c.ccx(c_eq, valL[b], valR[b], "fwd_xor_g0")
        else:
            # Reverse: (g_0, g_1) -> (N_0, N_1)
            # a) valR ^= c_eq & valL (12 CCX, restores N_1!)
            for b in range(12):
                c.ccx(c_eq, valL[b], valR[b], "bwd_xor_g0")
            # b) u = c_eq & valR (= c_eq & N_1) (12 CCX)
            u = [c.product(c_eq, valR[b], "bwd_gate_N1") for b in range(12)]
            # c) valL ^= (2*p) * u (41 CCX, restores N_0!)
            c.mul_11x12_xor(p2_wires, u, valL, "bwd_mul11x12")
            # d) HMR-erase u using c_eq and valR (0 T!)
            for b in reversed(range(12)):
                c.undo(u[b], c_eq, valR[b])

        # 4. Uncompute h_bin[0..3] (0 T, pure CX!)
        for j in range(1, 16):
            for b in range(4):
                if (j >> b) & 1:
                    c.cx(R[j], h_bin[b])
        for w_hb in reversed(h_bin):
            c.release(w_hb)

        # 5. HMR-uncompute AND-chain for low 7 bits (0 T!) and restore posR[1..7]
        for t in range(7, 0, -1):
            c.undo(chain[t], chain[t - 1], posR[t])
        for t in range(1, 8):
            c.flip(posR[t])
            c.cx(posL[t], posR[t])

        # 6. HMR-uncompute q_h with exact quadratic payer (1 Z_IF_HMR + 15 CZ_IF_HMR = 0 T!)
        if R_at_left:
            payer = c.read(R[15])
            c.count["Z_IF_HMR"] += 1
            for j in range(15):
                payer ^= c.read(R[j]) & c.read(H[idx_left + 1 + j])
                c.count["CZ_IF_HMR"] += 1
            c.hmr(q_h, payer)
        else:
            payer = c.read(R[0])
            c.count["Z_IF_HMR"] += 1
            for j in range(1, 16):
                payer ^= c.read(R[j]) & c.read(H[idx_right - 1 + j])
                c.count["CZ_IF_HMR"] += 1
            c.hmr(q_h, payer)

    peak_bridge = 0
    for i in range(35):
        # Advance 16-bin one-hot pointer R[0..15] to slot i
        for j in range(15):
            c.neg_swap(H[i + j], R[j], R[j + 1])
        for j in range(16):
            assert c.read(R[j]) == packer(h[:, i] == j)

        # FUSED FORWARD BRIDGE: convert (i, i+1) before phasing slot i!
        if i < 34:
            bridge_pair(i, i + 1, R_at_left=True, reverse=False)
            peak_bridge = max(peak_bridge, c.size)

        # Verify slot i now holds exact leaf amplitude g_i (if reference supplied)
        start = 49 + 20 * i
        E = c.init[start + 8 : start + 20]
        if check_g_mid is not None:
            for b in range(12):
                assert c.read(E[b]) == packer((check_g_mid[:, i] >> b) & 1)

        # Exact 16-bin phase evaluation on slot i (peak Q = 876)
        lo = {1 << j: c.init[start + j] for j in range(7)}
        c.zeta_wires(R)
        for mask in reversed(high_masks):
            a = mask & -mask
            c.undo(R[mask], R[mask ^ a], R[a])
            R[mask] = None
        c.flip(R[0])
        c.release(R[0])
        R[0] = None
        hb = [c.init[start + 7], R[1], R[2], R[4], R[8]]
        for k in low_masks:
            a = k & -k
            lo[k] = c.product(lo[k ^ a], lo[a], "low")
        L_vals = [c.read(lo[j]) for j in range(1, 128)]
        visited = []

        def apply(mask, parent=None):
            visited.append(mask)
            offset = 128 * mask
            for b, w_e in enumerate(E):
                p_w = c.product(parent, w_e, "high_times_g") if mask else w_e
                coeff = bank_anf[b]
                acc = coeff[offset]
                for j_idx, v in enumerate(L_vals, 1):
                    acc ^= coeff[offset + j_idx] & v
                c.phi ^= c.read(p_w) & acc
                c.count["Z_IF_M"] += 1
                c.count["CZ_IF_M"] += 127
                if mask:
                    c.undo(p_w, parent, w_e)

        apply(0)
        for b in range(5):
            apply(1 << b, hb[b])
        for a in range(4):
            for b in range(a + 1, 5):
                m2 = (1 << a) | (1 << b)
                w2 = c.product(hb[a], hb[b], "pair")
                apply(m2, w2)
                for d in range(b + 1, 5):
                    m3 = m2 | (1 << d)
                    w3 = c.product(w2, hb[d], "triple")
                    apply(m3, w3)
                    if d < 4:
                        c.undo(w2, hb[a], hb[b])
                        for e in reversed(range(d + 1, 5)):
                            m4 = m3 | (1 << e)
                            w4 = c.product(w3, hb[e], "quartic")
                            apply(m4, w4)
                            if m4 == 15:
                                assert (a, b, d, e) == (0, 1, 2, 3)
                                c.hold(w3, "p3")
                                w5 = c.product(w4, hb[4], "quintic")
                                apply(31, w5)
                                c.undo(w5, w4, hb[4])
                                c.hold(w4, "p4")
                            else:
                                c.undo(w4, w3, hb[e])
                        w2 = c.product(hb[a], hb[b], "pair_again")
                        if m3 == 7:
                            c.settle("p3", w2, hb[d])
                            w3 = c.product(w2, hb[d], "triple_again")
                            c.settle("p4", w3, hb[3])
                    c.undo(w3, w2, hb[d])
                c.undo(w2, hb[a], hb[b])
        assert sorted(visited) == list(range(32)) and not c.held
        for k in reversed(low_masks):
            a = k & -k
            c.undo(lo[k], lo[k ^ a], lo[a])
        R[0] = c.allocate()
        c.flip(R[0])
        for mask in high_masks:
            a = mask & -mask
            R[mask] = c.product(R[mask ^ a], R[a], "pointer")
        c.zeta_wires(R)
        for j in range(16):
            assert c.read(R[j]) == packer(h[:, i] == j)

        # FUSED BACKWARD RESTORE: restore (i-1, i) back to depth-11 numerators (N_{p,0}, N_{p,1})!
        if i > 0:
            bridge_pair(i - 1, i, R_at_left=False, reverse=True)
            peak_bridge = max(peak_bridge, c.size)

    # Final HMR cleanup of R[0..14] and restore H[49]
    for j in range(15):
        a = c.read(H[34 + j])
        payer = a
        c.count["Z_IF_HMR"] += 1
        for k in range(j + 1, 16):
            payer ^= a & c.read(R[k])
            c.count["CZ_IF_HMR"] += 1
        c.hmr(R[j], payer)
    c.restore_marker(wire49, R[15], last_value)

    assert c.phi == expect, "PHASE MISMATCH!"
    assert c.size == 876, f"Expected peak Q=876, got {c.size}"
    assert c.classical_extra == 2 and c.delayed == 70
    total_T = c.count["CSWAP"] + c.count["CCX"]
    bridge_fwd_T = sum(v for k, v in c.products.items() if k.startswith("fwd_"))
    bridge_bwd_T = sum(v for k, v in c.products.items() if k.startswith("bwd_"))
    phase_core_T = total_T - bridge_fwd_T - bridge_bwd_T
    assert bridge_fwd_T == 34 * 87 == 2958
    assert bridge_bwd_T == 34 * 87 == 2958
    assert phase_core_T == 19215
    assert total_T == 19215 + 2 * 2958 == 25131
    return {
        "boundary_Q": 750,
        "peak_Q": c.size,
        "bridge_only_peak_Q_if_standalone": 789,
        "T_total": total_T,
        "T_bridge_forward": bridge_fwd_T,
        "T_bridge_inverse": bridge_bwd_T,
        "T_phase_core": phase_core_T,
        "ops": dict(c.count),
        "products": dict(c.products),
        "classical_bits": 49152 + c.classical_extra,
        "delayed_HMR": c.delayed,
    }

def verify_depth11_circuit_cohort(extra_directed_pairs: np.ndarray, quick: bool):
    """Run bit-exact Depth-11 fused bridge + phase on:
      - 102,400 weighted + 40 common directed (exact PRIOR cohorts & mask banks), AND
      - 114 extra directed cases from dual.py (heavy consecutive degree-2 pairs!).
    """
    t0 = time.monotonic()
    rng = np.random.default_rng(PRIOR["seed"])
    p_w = dqi_weights()
    virtual = np.argsort(EXP_POW)
    logs = []
    neg = 0
    total_deg2_weighted = 0
    total_deg2_common_dir = 0
    ledger = None

    rows = [{"n": 48, "directed": False}] if quick else PRIOR["cohorts"]
    for batch, record in enumerate(rows):
        n = record["n"]
        k = np.array(list(range(36)) + [35] * 4) if record["directed"] else rng.choice(36, size=n, p=p_w)
        a = np.stack([rng.choice(4095, size=35, replace=False) + 1 for _ in range(n)]).astype(np.uint16)
        a[np.arange(35) >= np.asarray(k)[:, None]] = 0
        a.sort(axis=1)
        e = rng.integers(1, 4096, a.shape, dtype=np.uint16)
        e[a == 0] = 0
        if record["directed"]:
            a[-4:] = np.array([
                np.arange(1, 36),
                np.arange(4061, 4096),
                np.arange(35) * 117 + 1,
                np.arange(110, 145),
            ])
            e[-4:] = np.array([
                np.full(35, 1),
                np.full(35, 4095),
                1 << (np.arange(35) % 12),
                np.arange(1, 36),
            ])
        data_hash = hashlib.sha256(a.tobytes() + e.tobytes()).hexdigest()
        M_bank, target = NEON["make_mask_bank_and_ref_phase"](rng, a, e)
        if not record["directed"]:
            neg += target.bit_count()
        digest = NEON["table_digest"](M_bank, n)
        if not quick:
            assert digest == record["mask_bank_sha256"]
            assert data_hash == record["support_and_values_sha256"]

        # Convert to power basis x = exp[a], g = x * e, sorted by numeric x
        x = EXP_POW[a]
        g = SCALE["boundary"](a, e, keep_s0=False)
        ix = np.argsort(x, axis=1)
        x = np.take_along_axis(x, ix, axis=1)
        g = np.take_along_axis(g, ix, axis=1)

        # Construct Depth-11 numerator state (N_{p,0}, N_{p,1}) on all r_p = 2 nonzero nodes!
        x11, w11, n_pairs = encode_depth11_from_tree(x, g)
        if record["directed"]:
            total_deg2_common_dir += n_pairs
        else:
            total_deg2_weighted += n_pairs

        # Transform classical mask bank (0 T, reversible)
        aux = Counter()
        SCALE["masks"](M_bank, aux)
        for col in M_bank:
            col[:] = [col[j] for j in virtual]
        NEON["anf_transform_bank"](M_bank)

        r = run_depth11_phase_circuit(x11, w11, M_bank, target, check_g_mid=(g if (quick or record["directed"]) else None))

        # Restore classical mask bank and verify exact SHA-256 digest!
        NEON["anf_transform_bank"](M_bank, True)
        for col in M_bank:
            col[:] = [col[j] for j in EXP_POW]
        SCALE["masks"](M_bank, aux, True)
        assert NEON["table_digest"](M_bank, n) == digest
        aux["BIT_INVERT_IF"] += 2 * 12 * 12 * 2048
        aux["BIT_STORE0"] = 14
        r["ops"].update(aux)
        if ledger is None:
            ledger = r
        else:
            assert ledger == r
        logs.append({
            "n": n,
            "directed": record["directed"],
            "deg2_pairs": n_pairs,
            "mask_bank_sha256": digest,
            "support_and_values_sha256": data_hash,
        })
        M_bank.clear()
        del M_bank
        gc.collect()
        print(
            f"VERIFIED depth11_circuit batch={batch} n={n} pairs={n_pairs} "
            f"peak_RSS={psutil.Process().memory_info().peak_wset} elapsed={round(time.monotonic()-t0, 1)}s",
            flush=True,
        )

    # Also test ALL 114 extra directed cases from dual.py (heavy consecutive degree-2 pairs!)
    n_ext = len(extra_directed_pairs)
    assert n_ext == 114
    x_ext = extra_directed_pairs[:, :35].copy()
    g_ext = extra_directed_pairs[:, 35:].copy()
    # Recover (a_ext, e_ext) so we can use the exact same mask-bank generator
    # x = exp[a] => a = 0 if x == 0 else LOG[x] + 1; e = g / x
    a_ext = np.where(x_ext == 0, 0, LOG_ARR[x_ext] + 1).astype(np.uint16)
    e_ext = np.zeros_like(g_ext)
    nz = x_ext != 0
    e_ext[nz] = EXP_ARR[(LOG_ARR[g_ext[nz]] - LOG_ARR[x_ext[nz]]) % 4095]
    assert np.array_equal(EXP_POW[a_ext], x_ext) and np.array_equal(vmul_np(x_ext, e_ext), g_ext)
    x11_ext, w11_ext, pairs_ext = encode_depth11_from_tree(x_ext, g_ext)
    # Cross-check encode_depth11_from_tree against explicit build_node_poly on all 114 extra directed cases!
    for row_i in range(n_ext):
        row_x = x_ext[row_i]
        row_g = g_ext[row_i]
        row_w = w11_ext[row_i]
        i = 0
        while i < 35:
            p_cur = int(row_x[i]) >> 1
            j = i + 1
            while j < 35 and (int(row_x[j]) >> 1) == p_cur:
                j += 1
            xs = [int(row_x[t]) for t in range(i, j) if row_x[t] != 0]
            gs = [int(row_g[t]) for t in range(i, j) if row_x[t] != 0]
            N_tree, _ = build_node_poly(xs, gs, (j - i) - len(xs))
            assert [int(row_w[t]) for t in range(i, j)] == N_tree
            i = j

    rng_ext = np.random.default_rng(20261227114)
    M_ext, target_ext = NEON["make_mask_bank_and_ref_phase"](rng_ext, a_ext, e_ext)
    digest_ext = NEON["table_digest"](M_ext, n_ext)
    aux_ext = Counter()
    SCALE["masks"](M_ext, aux_ext)
    for col in M_ext:
        col[:] = [col[j] for j in virtual]
    NEON["anf_transform_bank"](M_ext)
    r_ext = run_depth11_phase_circuit(x11_ext, w11_ext, M_ext, target_ext, check_g_mid=g_ext)
    NEON["anf_transform_bank"](M_ext, True)
    for col in M_ext:
        col[:] = [col[j] for j in EXP_POW]
    SCALE["masks"](M_ext, aux_ext, True)
    assert NEON["table_digest"](M_ext, n_ext) == digest_ext
    aux_ext["BIT_INVERT_IF"] += 2 * 12 * 12 * 2048
    aux_ext["BIT_STORE0"] = 14
    r_ext["ops"].update(aux_ext)
    assert r_ext == ledger
    print(
        f"VERIFIED depth11_circuit extra_directed n={n_ext} pairs={pairs_ext} "
        f"T={ledger['T_total']} Q={ledger['peak_Q']} errors=0",
        flush=True,
    )

    if not quick:
        assert neg == PRIOR["negative_target_signs_random"]
    return {
        "weighted_cases": 48 if quick else 102400,
        "common_directed_cases": 0 if quick else 40,
        "extra_directed_cases": n_ext,
        "deg2_nonzero_pairs_weighted": total_deg2_weighted,
        "deg2_nonzero_pairs_common_directed": total_deg2_common_dir,
        "deg2_nonzero_pairs_extra_directed": pairs_ext,
        "negative_signs_weighted": neg,
        "phase_errors": 0,
        "restoration_errors": 0,
        "unpaid_HMR": 0,
        "HMR_coefficients_weighted": (48 if quick else 102400) * ledger["ops"]["HMR"],
        "mul_11x12_gamma_kill": GAMMA_KILL,
        "mul_11x12_CCX": len(MUL_41_TERMS),
        "ledger": ledger,
        "cohorts": logs,
        "extra_directed_mask_bank_sha256": digest_ext,
        "seconds": round(time.monotonic() - t0, 3),
    }

def main():
    quick = "--quick" in sys.argv
    t_start = time.monotonic()

    # Load exact shared 102,400 + 40 + 114 cohort from dual.py
    data_all = DUAL_MOD.inputs()
    assert data_all.shape == (102554, 70)
    pair_sha_102440 = sha_bytes(data_all[:102440])
    pair_sha_extra114 = sha_bytes(data_all[102440:])
    assert pair_sha_102440 == "2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c"
    print(f"Loaded cohort {data_all.shape} sha102440={pair_sha_102440[:16]}...", flush=True)

    # Part A: Subspace vanishing polynomials & local bit-widths
    subspace_infos = {s: build_subspace_info(s) for s in range(1, 5)}
    print("VERIFIED Part A: subspace vanishing polynomials L_1..L_4", flush=True)

    # Part B: Unshifted table-bloat rank theorem & CZ-bilinear data-access bounds
    bounds = verify_table_bloat_and_bounds(subspace_infos)
    print("VERIFIED Part B: table-bloat ranks and data-access bounds", flush=True)

    # Part C: Exact algebraic verification of depths h=11..8 (s=1..4)
    alg_stats, worked = verify_algebraic_depths_s1_to_s4(data_all, subspace_infos, quick=quick)
    print("VERIFIED Part C: algebraic window-phase identities s=1..4", flush=True)
    extra_114 = data_all[102440:].copy()
    del data_all
    gc.collect()

    # Part D: Bit-exact Depth-11 (s=1) fused numerator-to-phase circuit at Q = 876
    circ = verify_depth11_circuit_cohort(extra_114, quick=quick)
    print("VERIFIED Part D: depth-11 fused circuit", flush=True)

    peak_rss = psutil.Process().memory_info().peak_wset
    receipt = {
        "VERIFIED": {
            "mode": "quick" if quick else "full",
            "scope": (
                "Clean-room R6 gemini_phase: (A) subspace vanishing polynomials L_s (s=1..4) and "
                "classical bank bijections, (B) exact unshifted table-bloat rank theorem C(2^s+1,2) "
                "and CZ-bilinear access bounds, (C) algebraic window-phase identities across depths "
                "h=11,10,9,8 (s=1..4), and (D) bit-exact, HMR-verified depth-11 (s=1) fused "
                "numerator-to-phase circuit at exact Q=876 with all 4095 independent masks restored. "
                "Tree levels h=1..11, H, and 851->750 reformatting are excluded from the circuit cost."
            ),
            "pair_sha256_102440": pair_sha_102440,
            "pair_sha256_extra114": pair_sha_extra114,
            "subspace_polynomials": {
                str(s): {
                    "depth_h": subspace_infos[s]["h"],
                    "window_size_M": subspace_infos[s]["M"],
                    "L_nonzero_terms": {str(k): v for k, v in subspace_infos[s]["L_nonzero_terms"].items()},
                    "l0_const_deriv": subspace_infos[s]["l0"],
                    "local_sigma_bitwidths": {str(k): v for k, v in subspace_infos[s]["local_sigma_bitwidths"].items()},
                }
                for s in range(1, 5)
            },
            "obstructions_and_bounds": bounds,
            "algebraic_depths_s1_to_s4": {str(k): v for k, v in alg_stats.items()},
            "worked_examples_s1_to_s4": {str(k): v for k, v in worked.items()},
            "depth11_fused_circuit": circ,
            "peak_RSS_bytes": peak_rss,
            "total_seconds": round(time.monotonic() - t_start, 3),
        },
        "PROJECTED": {
            "depth11_replaces_tree_level_12_and_leaf_phase": True,
            "missing_for_full_dqi_score": [
                "Reversible tree splits h=1..11 (and inverse) from (N1, D) to 750-bit depth-11 Elias-Fano frontier",
                "Competitive H and H^-1 implementation",
            ],
            "whole_score": None,
        },
    }
    if not quick:
        (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote receipt.json (peak_RSS={peak_rss}, total_s={receipt['VERIFIED']['total_seconds']})", flush=True)
    else:
        print(json.dumps({
            "bloat": {s: bounds["unshifted_table_bloat"][s]["rank_raw_GF4096"] for s in range(5)},
            "bloat_f2": {s: bounds["unshifted_table_bloat"][s]["rank_raw_F2"] for s in range(5)},
            "tree_savings": bounds["tree_recombination_savings_model"],
            "circuit_T": circ["ledger"]["T_total"],
            "circuit_fwd": circ["ledger"]["T_bridge_forward"],
            "circuit_bwd": circ["ledger"]["T_bridge_inverse"],
            "circuit_core": circ["ledger"]["T_phase_core"],
            "circuit_Q": circ["ledger"]["peak_Q"],
            "peak_RSS": peak_rss,
        }, indent=2), flush=True)

if __name__ == "__main__":
    main()
