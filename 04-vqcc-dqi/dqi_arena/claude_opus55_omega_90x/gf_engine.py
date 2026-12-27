# SPDX-License-Identifier: Apache-2.0
# Provenance: copied unmodified (apart from this note) from moonshot_dqi/moonshot_gf2.py in this
# workspace (Apache-2.0). Provides the 42-Toffoli GF(2^12) multiplier and 66-Toffoli tower inverter.
"""Clean-from-source GF(2^b) Quantum Arithmetic, Toom-Cook Poly Ops & Zero-Forney Primitives.

Contains:
  1. Optimal 42-Toffoli zero-ancilla GF(2^12) multiplier (`GF((2^3)^4)` 7-pt Lagrange).
  2. Optimal 66-Toffoli, 18-scaffold-qubit GF(2^12) tower inverter (`GF(((2^3)^2)^2)`)
     with 0-Toffoli HMR measurement-based scaffold uncomputation!
  3. 0-Toffoli HMR measurement-based uncomputation (`del_mul`, `del_dot`, `del_poly_mul`).
  4. Zero-ancilla Toom-Cook polynomial multiplication (`42*(La+Lb-1)` Tof, 36 scratch qubits)
     and recursive in-place `toom_triangular` (`140` mults for n=35 vs `595` schoolbook!).
  5. THEOREM 1 BREAKTHROUGHS:
     - `emit_zero_forney_chien`      : `(b - 1)` Tof/pos (`11` Tof/pos = `45,045` Tof for m=4095!)
     - `emit_zero_forney_23tof_chien`: `(2b - 1)` Tof/pos (`23` Tof/pos = `94,185` Tof, ZERO `Om*I mod Lam`!)
"""
from __future__ import annotations

import numpy as np
import kickmix as km

MOD12 = 0x1053


def gf2_mul_poly(a: int, b: int, mod: int, deg: int) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        b >>= 1
        a <<= 1
        if a & (1 << deg):
            a ^= mod
    return res


def gf2_pow(a: int, e: int, mod: int, deg: int) -> int:
    res = 1
    base = a
    while e:
        if e & 1:
            res = gf2_mul_poly(res, base, mod, deg)
        base = gf2_mul_poly(base, base, mod, deg)
        e >>= 1
    return res


def gf2_inv_matrix(M: np.ndarray) -> np.ndarray:
    n = M.shape[0]
    A = np.hstack([M.copy().astype(np.uint8), np.eye(n, dtype=np.uint8)])
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r, col]:
                piv = r
                break
        if piv is None:
            raise ValueError("Singular matrix over GF(2)")
        if piv != col:
            A[[col, piv]] = A[[piv, col]]
        for r in range(n):
            if r != col and A[r, col]:
                A[r] ^= A[col]
    return A[:, n:]


def compile_linear_inplace_ops(M_bin: np.ndarray) -> list[tuple[str, int, int]]:
    """Decompose invertible GF(2) matrix into (SWAP/CX, i, j) in-place ops."""
    n = M_bin.shape[0]
    A = M_bin.copy().astype(np.uint8)
    ops: list[tuple[str, int, int]] = []
    for col in range(n):
        piv = next(r for r in range(col, n) if A[r, col])
        if piv != col:
            A[[col, piv]] = A[[piv, col]]
            ops.append(("SWAP", col, piv))
        for r in range(n):
            if r != col and A[r, col]:
                A[r] ^= A[col]
                ops.append(("CX", col, r))
    ops.reverse()
    return ops


def emit_linear_ops(builder: km.CircuitBuilder, reg, ops: list[tuple[str, int, int]]) -> None:
    for op, i, j in ops:
        if op == "SWAP":
            builder.swap(reg[i], reg[j])
        else:
            builder.cx(reg[i], reg[j])


def emit_linear_xor(builder: km.CircuitBuilder, src, dst, M_bin: np.ndarray) -> None:
    rows, cols = M_bin.shape
    cs, ts = [], []
    for r in range(rows):
        for c in range(cols):
            if M_bin[r, c]:
                cs.append(src[c])
                ts.append(dst[r])
    if cs:
        builder.cx(km.array(cs), km.array(ts))


def build_mul_tensor_field(field: km.GF2Field) -> np.ndarray:
    deg = field.degree
    T = np.zeros((deg, deg, deg), dtype=np.uint8)
    for i in range(deg):
        for j in range(deg):
            prod = int(field.mul(1 << i, 1 << j))
            for k in range(deg):
                T[k, i, j] = (prod >> k) & 1
    return T


def compile_bilinear_terms(U: np.ndarray, V: np.ndarray, W: np.ndarray):
    rank, na = U.shape
    nb = V.shape[1]
    nt = W.shape[0]
    terms = []
    for r in range(rank):
        u_idx = tuple(i for i in range(na) if U[r, i])
        v_idx = tuple(j for j in range(nb) if V[r, j])
        w_idx = tuple(k for k in range(nt) if W[k, r])
        if u_idx and v_idx and w_idx:
            terms.append((u_idx, v_idx, w_idx))
    return terms


def emit_bilinear_xor(builder: km.CircuitBuilder, a_reg, b_reg, t_reg, terms) -> None:
    """Zero-ancilla `t ^= bilinear(a, b)` using exactly `len(terms)` Toffolis."""
    for u_idx, v_idx, w_idx in terms:
        ap = a_reg[u_idx[0]]
        bq = b_reg[v_idx[0]]
        td = t_reg[w_idx[0]]
        cs, ts = [], []
        for i in u_idx[1:]:
            cs.append(a_reg[i])
            ts.append(ap)
        for j in v_idx[1:]:
            cs.append(b_reg[j])
            ts.append(bq)
        for k in w_idx[1:]:
            cs.append(td)
            ts.append(t_reg[k])
        if cs:
            ca, ta = km.array(cs), km.array(ts)
            builder.cx(ca, ta)
            builder.ccx(ap, bq, td)
            builder.cx(ca, ta)
        else:
            builder.ccx(ap, bq, td)


def emit_del_bilinear(builder: km.CircuitBuilder, a_reg, b_reg, t_reg, T_tensor: np.ndarray) -> None:
    """0-Toffoli HMR measurement-based uncompute of `t_reg == bilinear(a_reg, b_reg)`."""
    nt, na, nb = T_tensor.shape
    bits = builder.alloc_bits(nt)
    for k in range(nt):
        builder.hmr(t_reg[k], bits[k])
    tmp_b = builder.alloc_bits(1)[0]
    for i in range(na):
        for j in range(nb):
            ks = [k for k in range(nt) if T_tensor[k, i, j]]
            if not ks:
                continue
            if len(ks) == 1:
                builder.push_condition(bits[ks[0]])
                builder.cz(a_reg[i], b_reg[j])
                builder.pop_condition()
            else:
                builder.bit_store(tmp_b, False)
                for k in ks:
                    builder.cx(bits[k], tmp_b)
                builder.push_condition(tmp_b)
                builder.cz(a_reg[i], b_reg[j])
                builder.pop_condition()


def emit_del_quadratic(
    builder: km.CircuitBuilder, x_reg, y_reg, L_mat: np.ndarray, Q_tensor: np.ndarray
) -> None:
    """0-Toffoli HMR measurement-based uncompute of degree-<=2 map y(x)."""
    ny, nx = L_mat.shape
    bits = builder.alloc_bits(ny)
    for k in range(ny):
        builder.hmr(y_reg[k], bits[k])
    tmp_b = builder.alloc_bits(1)[0]
    for i in range(nx):
        ks = [k for k in range(ny) if L_mat[k, i]]
        if not ks:
            continue
        if len(ks) == 1:
            builder.push_condition(bits[ks[0]])
            builder.z(x_reg[i])
            builder.pop_condition()
        else:
            builder.bit_store(tmp_b, False)
            for k in ks:
                builder.cx(bits[k], tmp_b)
            builder.push_condition(tmp_b)
            builder.z(x_reg[i])
            builder.pop_condition()
    for i in range(nx):
        for j in range(i + 1, nx):
            ks = [k for k in range(ny) if Q_tensor[k, i, j]]
            if not ks:
                continue
            if len(ks) == 1:
                builder.push_condition(bits[ks[0]])
                builder.cz(x_reg[i], x_reg[j])
                builder.pop_condition()
            else:
                builder.bit_store(tmp_b, False)
                for k in ks:
                    builder.cx(bits[k], tmp_b)
                builder.push_condition(tmp_b)
                builder.cz(x_reg[i], x_reg[j])
                builder.pop_condition()


def emit_del_dot_product(
    builder: km.CircuitBuilder, a_list: list, b_list: list, t_reg, T_tensor: np.ndarray
) -> None:
    """0-Toffoli HMR measurement-based uncompute of `t_reg == sum_r a_list[r] * b_list[r]`."""
    nt, na, nb = T_tensor.shape
    bits = builder.alloc_bits(nt)
    for k in range(nt):
        builder.hmr(t_reg[k], bits[k])
    tmp_b = builder.alloc_bits(1)[0]
    for i in range(na):
        for j in range(nb):
            ks = [k for k in range(nt) if T_tensor[k, i, j]]
            if not ks:
                continue
            if len(ks) == 1:
                builder.push_condition(bits[ks[0]])
                for a_reg, b_reg in zip(a_list, b_list):
                    builder.cz(a_reg[i], b_reg[j])
                builder.pop_condition()
            else:
                builder.bit_store(tmp_b, False)
                for k in ks:
                    builder.cx(bits[k], tmp_b)
                builder.push_condition(tmp_b)
                for a_reg, b_reg in zip(a_list, b_list):
                    builder.cz(a_reg[i], b_reg[j])
                builder.pop_condition()


# =============================================================================
# THEOREM 1: ZERO-FORNEY CHIEN SEARCH ENGINES (11-TOF & 23-TOF!)
# =============================================================================

def zero_forney_phase_at_pos(
    builder: km.CircuitBuilder,
    lam_eval,
    e_eval,
    c_mask,
) -> None:
    """11-Toffoli (b-1 Toffolis) single-position phase oracle for Lagrange E(x)!"""
    b = len(lam_eval)
    assert b >= 2
    for q in lam_eval:
        builder.x(q)
    lad = builder.alloc_qubits(b - 1)
    builder.init_and(lam_eval[0], lam_eval[1], lad[0])
    for i in range(2, b):
        builder.init_and(lad[i - 2], lam_eval[i], lad[i - 1])
    root = lad[b - 2]

    for bit in range(b):
        builder.push_condition(c_mask[bit])
        builder.cz(root, e_eval[bit])
        builder.pop_condition()

    for i in range(b - 1, 1, -1):
        builder.del_and(lad[i - 2], lam_eval[i], lad[i - 1])
    builder.del_and(lam_eval[0], lam_eval[1], lad[0])
    builder.free(lad)
    for q in lam_eval:
        builder.x(q)


def zero_forney_23tof_phase_at_pos(
    builder: km.CircuitBuilder,
    field: km.GF2Field,
    lam_eval,
    om_eval,
    inv_deriv_eval,
    c_mask,
) -> None:
    """23-Toffoli (2b-1 Toffolis) single-position phase oracle for (Om(x), I(x))!

    Applies `(-1)^(<om_eval * inv_deriv_eval, c_mask>)` iff `lam_eval == 0`:
      - `b - 1` Toffolis (`11` for GF(2^12)): `root = (lam_eval == 0)`
      - `b` Toffolis (`12` for GF(2^12)): `masked_inv = root & inv_deriv_eval`
      - `0` Toffolis: native `builder.gf2_phase_by_product(om_eval, masked_inv, mask=c_mask, field=field)`!
      - `0` Toffolis: `del_and` uncompute!
    TOTAL: `23` Toffolis/pos (`94,185` for m=4095!), `23` ancillas, ZERO `Om * I mod Lam`!
    """
    b = len(lam_eval)
    for q in lam_eval:
        builder.x(q)
    lad = builder.alloc_qubits(b - 1)
    builder.init_and(lam_eval[0], lam_eval[1], lad[0])
    for i in range(2, b):
        builder.init_and(lad[i - 2], lam_eval[i], lad[i - 1])
    root = lad[b - 2]

    masked_inv = builder.alloc_qubits(b)
    for bit in range(b):
        builder.init_and(root, inv_deriv_eval[bit], masked_inv[bit])

    builder.gf2_phase_by_product(om_eval, masked_inv, mask=c_mask, field=field)

    for bit in range(b):
        builder.del_and(root, inv_deriv_eval[bit], masked_inv[bit])
    builder.free(masked_inv)

    for i in range(b - 1, 1, -1):
        builder.del_and(lad[i - 2], lam_eval[i], lad[i - 1])
    builder.del_and(lam_eval[0], lam_eval[1], lad[0])
    builder.free(lad)
    for q in lam_eval:
        builder.x(q)


def emit_zero_forney_chien(
    builder: km.CircuitBuilder,
    field: km.GF2Field,
    lam_regs: list,   # Lam[1..ell] (monic Lam[0]=1 implicit!)
    e_regs: list,     # E[0..len_e-1]
    mbuc_regs: list,  # classical E0..E{M-1}
    e_shift: int = 0,
) -> None:
    """In-place Zero-Buffer 11-Toffoli/pos Zero-Forney Streaming Chien Search!"""
    deg = field.degree
    ell = len(lam_regs)
    len_e = len(e_regs)
    M = len(mbuc_regs)
    order = (1 << deg) - 1
    assert ell >= 1 and len_e >= 1

    alpha = field.primitive_element
    alpha_inv = field.invert(alpha)

    lam_steps = [(lam_regs[k - 1], field.pow(alpha_inv, k % order)) for k in range(1, ell + 1)]
    e_steps = [(e_regs[k], field.pow(alpha_inv, (e_shift + k) % order)) for k in range(len_e)]
    all_steps = [(reg, st) for reg, st in lam_steps + e_steps if st != 1]

    sum_pairs = (
        [(lam_regs[k], lam_regs[0]) for k in range(1, ell)]
        + [(e_regs[k], e_regs[0]) for k in range(1, len_e)]
    )
    if sum_pairs:
        fwd_src = km.array([q for s, _ in sum_pairs for q in s])
        fwd_dst = km.array([q for _, d in sum_pairs for q in d])
        rev_src = km.array([q for s, _ in reversed(sum_pairs) for q in s])
        rev_dst = km.array([q for _, d in reversed(sum_pairs) for q in d])
    else:
        fwd_src = fwd_dst = rev_src = rev_dst = None

    for j in range(M):
        if fwd_src is not None:
            builder.cx(fwd_src, fwd_dst)
        builder.x(lam_regs[0][0])
        zero_forney_phase_at_pos(builder, lam_regs[0], e_regs[0], mbuc_regs[j])
        builder.x(lam_regs[0][0])
        if rev_src is not None:
            builder.cx(rev_src, rev_dst)

        if j + 1 < M:
            for reg, st in all_steps:
                builder.gf2_imul(st, target=reg, field=field)

    if M == order:
        for reg, st in all_steps:
            builder.gf2_imul(st, target=reg, field=field)
    elif M > 1:
        for reg, st in all_steps:
            builder.gf2_idiv(field.pow(st, M - 1), target=reg, field=field)


def emit_zero_forney_23tof_chien(
    builder: km.CircuitBuilder,
    field: km.GF2Field,
    lam_regs: list,     # Lam[1..ell] (monic Lam[0]=1 implicit!)
    om_regs: list,      # Om[0..len_om-1]
    inv_regs: list,     # I[0..len_i-1] where I(x) = U(x^2) + x * V(x^2)
    mbuc_regs: list,    # classical E0..E{M-1}
    om_shift: int = 0,  # e.g. 0 for unshifted Om, ell for shifted Om_hat!
) -> None:
    """In-place Zero-Buffer 23-Toffoli/pos Zero-Forney Streaming Chien Search!

    Evaluates Lam(alpha^{-j}), Om(alpha^{-j}), I(alpha^{-j}) IN-PLACE (0 eval buffer qubits!)
    and applies `zero_forney_23tof_phase_at_pos` costing ONLY `23` Toffolis/pos (`94,185` for m=4095)!
    """
    deg = field.degree
    ell = len(lam_regs)
    len_om = len(om_regs)
    len_i = len(inv_regs)
    M = len(mbuc_regs)
    order = (1 << deg) - 1
    assert ell >= 1 and len_om >= 1 and len_i >= 1

    alpha = field.primitive_element
    alpha_inv = field.invert(alpha)

    lam_steps = [(lam_regs[k - 1], field.pow(alpha_inv, k % order)) for k in range(1, ell + 1)]
    om_steps = [(om_regs[k], field.pow(alpha_inv, (om_shift + k) % order)) for k in range(len_om)]
    i_steps = [(inv_regs[k], field.pow(alpha_inv, k % order)) for k in range(len_i)]
    all_steps = [(reg, st) for reg, st in lam_steps + om_steps + i_steps if st != 1]

    sum_pairs = (
        [(lam_regs[k], lam_regs[0]) for k in range(1, ell)]
        + [(om_regs[k], om_regs[0]) for k in range(1, len_om)]
        + [(inv_regs[k], inv_regs[0]) for k in range(1, len_i)]
    )
    if sum_pairs:
        fwd_src = km.array([q for s, _ in sum_pairs for q in s])
        fwd_dst = km.array([q for _, d in sum_pairs for q in d])
        rev_src = km.array([q for s, _ in reversed(sum_pairs) for q in s])
        rev_dst = km.array([q for _, d in reversed(sum_pairs) for q in d])
    else:
        fwd_src = fwd_dst = rev_src = rev_dst = None

    for j in range(M):
        if fwd_src is not None:
            builder.cx(fwd_src, fwd_dst)
        builder.x(lam_regs[0][0])
        zero_forney_23tof_phase_at_pos(builder, field, lam_regs[0], om_regs[0], inv_regs[0], mbuc_regs[j])
        builder.x(lam_regs[0][0])
        if rev_src is not None:
            builder.cx(rev_src, rev_dst)

        if j + 1 < M:
            for reg, st in all_steps:
                builder.gf2_imul(st, target=reg, field=field)

    if M == order:
        for reg, st in all_steps:
            builder.gf2_imul(st, target=reg, field=field)
    elif M > 1:
        for reg, st in all_steps:
            builder.gf2_idiv(field.pow(st, M - 1), target=reg, field=field)


# =============================================================================
# GF(2^b) ARITHMETIC ENGINE + 66-TOFFOLI GF(2^12) TOWER INVERTER + TOOM POLY OPS
# =============================================================================

class MoonshotGF2:
    """Clean-from-source GF(2^b) arithmetic engine for official km.GF2Field(b)."""

    def __init__(self, deg: int):
        self.deg = deg
        self.field = km.GF2Field(deg)
        self.T = build_mul_tensor_field(self.field)
        self.use_opt12 = (deg == 12 and int(self.field.mul(1 << 11, 2)) == (MOD12 & 0xFFF))
        self._const_xor_cache: dict[int, np.ndarray] = {}
        self._toom_cache: dict[tuple[int, int, int], tuple[list[int], np.ndarray]] = {}
        if self.use_opt12:
            self._init_opt12()
            self._init_tower_inv12()
        else:
            terms = []
            for i in range(deg):
                for j in range(deg):
                    w_idx = tuple(k for k in range(deg) if self.T[k, i, j])
                    if w_idx:
                        terms.append(((i,), (j,), w_idx))
            self.terms_gen = terms

    def _init_opt12(self) -> None:
        # Rank-42 GF((2^3)^4) 7-point Lagrange multiplier (0 ancillas, 42 Toffolis!)
        U3 = np.array(
            [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]],
            dtype=np.uint8,
        )
        V3 = U3.copy()
        W3 = np.array(
            [[1, 1, 1, 0, 0, 1], [1, 0, 0, 1, 0, 1], [1, 1, 0, 0, 1, 0]],
            dtype=np.uint8,
        )
        self.terms3 = compile_bilinear_terms(U3, V3, W3)
        self.T3 = np.zeros((3, 3, 3), dtype=np.uint8)
        for i in range(3):
            for j in range(3):
                p = gf2_mul_poly(1 << i, 1 << j, 0xB, 3)
                for k in range(3):
                    self.T3[k, i, j] = (p >> k) & 1

        alpha = 2
        g3 = gf2_pow(alpha, 585, MOD12, 12)
        gamma = next(
            gf2_pow(g3, k, MOD12, 12)
            for k in range(1, 7)
            if (gf2_pow(gf2_pow(g3, k, MOD12, 12), 3, MOD12, 12) ^ gf2_pow(g3, k, MOD12, 12) ^ 1) == 0
        )
        self.gamma = gamma
        g_pow = [1, gamma, gf2_mul_poly(gamma, gamma, MOD12, 12)]

        def embed8(v: int) -> int:
            res = 0
            for bit in range(3):
                if (v >> bit) & 1:
                    res ^= g_pow[bit]
            return res

        u = alpha
        u_pows = [1]
        for _ in range(6):
            u_pows.append(gf2_mul_poly(u_pows[-1], u, MOD12, 12))
        B = np.zeros((12, 12), dtype=np.uint8)
        for d in range(4):
            for b in range(3):
                elem = gf2_mul_poly(embed8(1 << b), u_pows[d], MOD12, 12)
                for row in range(12):
                    B[row, 3 * d + b] = (elem >> row) & 1
        B_inv = gf2_inv_matrix(B)

        def mul8(x: int, y: int) -> int:
            return gf2_mul_poly(x, y, 0xB, 3)

        def inv8(x: int) -> int:
            return gf2_pow(x, 6, 0xB, 3)

        pts = [0, 1, 2, 3, 4, 5]
        V7 = np.zeros((7, 7), dtype=np.int32)
        for r, t in enumerate(pts):
            p = 1
            for c in range(7):
                V7[r, c] = p
                p = mul8(p, t)
        V7[6, 6] = 1
        aug = np.zeros((7, 14), dtype=np.int32)
        aug[:, :7] = V7
        for i in range(7):
            aug[i, 7 + i] = 1
        for col in range(7):
            piv = next(r for r in range(col, 7) if aug[r, col] != 0)
            if piv != col:
                aug[[col, piv]] = aug[[piv, col]]
            inv_p = inv8(int(aug[col, col]))
            for j in range(14):
                aug[col, j] = mul8(int(aug[col, j]), inv_p)
            for r in range(7):
                if r != col and aug[r, col] != 0:
                    f = int(aug[r, col])
                    for j in range(14):
                        aug[r, j] ^= mul8(f, int(aug[col, j]))
        V7_inv = aug[:, 7:]

        def mat8_bin(val: int) -> np.ndarray:
            M = np.zeros((3, 3), dtype=np.uint8)
            for col in range(3):
                p = mul8(val, 1 << col)
                for row in range(3):
                    M[row, col] = (p >> row) & 1
            return M

        R_mat = np.zeros((12, 21), dtype=np.uint8)
        for d in range(7):
            for b in range(3):
                elem = gf2_mul_poly(embed8(1 << b), u_pows[d], MOD12, 12)
                for row in range(12):
                    R_mat[row, 3 * d + b] = (elem >> row) & 1

        E_bin = np.zeros((21, 12), dtype=np.uint8)
        for r in range(7):
            for c in range(4):
                E_bin[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] = mat8_bin(int(V7[r, c]))
        E_bin[18:21, 9:12] = np.eye(3, dtype=np.uint8)
        E_std = (E_bin @ B_inv) & 1

        I_bin = np.zeros((21, 21), dtype=np.uint8)
        for r in range(7):
            for c in range(7):
                I_bin[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] = mat8_bin(int(V7_inv[r, c]))
        Out_bin = (R_mat @ I_bin) & 1

        U42 = np.zeros((42, 12), dtype=np.uint8)
        V42 = np.zeros((42, 12), dtype=np.uint8)
        W42 = np.zeros((12, 42), dtype=np.uint8)
        for r in range(7):
            U42[6 * r : 6 * r + 6, :] = (U3 @ E_std[3 * r : 3 * r + 3, :]) & 1
            V42[6 * r : 6 * r + 6, :] = (V3 @ E_std[3 * r : 3 * r + 3, :]) & 1
            W42[:, 6 * r : 6 * r + 6] = (Out_bin[:, 3 * r : 3 * r + 3] @ W3) & 1

        self.terms42 = compile_bilinear_terms(U42, V42, W42)

    def _init_tower_inv12(self) -> None:
        """Build exact 66-Toffoli, 18-scaffold-qubit GF(((2^3)^2)^2) tower inverter!

        Tower basis:
          - GF(8) = F_2[gamma] / (gamma^3 + gamma + 1)
          - GF(64) = GF(8)[w] / (w^2 + w + 1)   (basis: [1, g, g^2, w, g*w, g^2*w])
          - GF(4096) = GF(64)[z] / (z^2 + z + w) (basis: [b0..b5, b0*z..b5*z])
        """
        alpha = 2
        gamma = self.gamma
        w = gf2_pow(alpha, 1365, MOD12, 12)  # w^2 + w + 1 == 0
        assert (gf2_mul_poly(w, w, MOD12, 12) ^ w ^ 1) == 0

        # Find z in GF(2^12) with z^2 + z == w (since Tr_{64/2}(w) == 1!)
        z = next(
            e for e in range(1, 4096) if (gf2_mul_poly(e, e, MOD12, 12) ^ e) == w
        )
        g2 = gf2_mul_poly(gamma, gamma, MOD12, 12)
        b6 = [1, gamma, g2, w, gf2_mul_poly(gamma, w, MOD12, 12), gf2_mul_poly(g2, w, MOD12, 12)]
        b12 = b6 + [gf2_mul_poly(elem, z, MOD12, 12) for elem in b6]

        M_to_std = np.zeros((12, 12), dtype=np.uint8)
        for col, elem in enumerate(b12):
            for row in range(12):
                M_to_std[row, col] = (elem >> row) & 1
        M_to_comp = gf2_inv_matrix(M_to_std)
        self.ops_to_comp = compile_linear_inplace_ops(M_to_comp)
        self.ops_to_std = compile_linear_inplace_ops(M_to_std)

        # Build exact GF(64) multiplication tensor T6 in b6 basis + 15-Toffoli P^1(F_4) bilinear terms!
        def to_b6(val12: int) -> int:
            vec = np.array([(val12 >> r) & 1 for r in range(12)], dtype=np.uint8)
            c = (M_to_comp @ vec) & 1
            assert not c[6:].any(), "Element not in GF(64)!"
            return sum(int(c[i]) << i for i in range(6))

        def from_b6(val6: int) -> int:
            res = 0
            for i in range(6):
                if (val6 >> i) & 1:
                    res ^= b6[i]
            return res

        T6 = np.zeros((6, 6, 6), dtype=np.uint8)
        for i in range(6):
            for j in range(6):
                p6 = to_b6(gf2_mul_poly(b6[i], b6[j], MOD12, 12))
                for k in range(6):
                    T6[k, i, j] = (p6 >> k) & 1
        self.T6 = T6

        # Build 15-Toffoli GF(64) multiplier via GF(4)[gamma]/(gamma^3+gamma+1) on P^1(F_4)!
        # Basis in GF(4)^3: [1, w, gamma, gamma*w, gamma^2, gamma^2*w]
        # Map b6 index [0,1,2,3,4,5] -> GF(4)^3 coords: c0=(b[0],b[3]), c1=(b[1],b[4]), c2=(b[2],b[5])
        P_to_f4 = np.zeros((6, 6), dtype=np.uint8)
        for deg_g in range(3):
            P_to_f4[2 * deg_g, deg_g] = 1
            P_to_f4[2 * deg_g + 1, 3 + deg_g] = 1
        P_from_f4 = P_to_f4.T

        def mul4(a: int, b: int) -> int:
            # GF(4) = {0, 1, w=2, w+1=3}, w^2 = w+1
            a0, a1 = a & 1, (a >> 1) & 1
            b0, b1 = b & 1, (b >> 1) & 1
            r0 = (a0 & b0) ^ (a1 & b1)
            r1 = (a0 & b1) ^ (a1 & b0) ^ (a1 & b1)
            return r0 | (r1 << 1)

        def inv4(a: int) -> int:
            return {1: 1, 2: 3, 3: 2}[a]

        def mat4_bin(val: int) -> np.ndarray:
            M = np.zeros((2, 2), dtype=np.uint8)
            for col in range(2):
                p = mul4(val, 1 << col)
                M[0, col] = p & 1
                M[1, col] = (p >> 1) & 1
            return M

        # 5 projective points over GF(4): y = 0, 1, 2, 3, inf
        V5 = np.zeros((5, 5), dtype=np.int32)
        for r, y in enumerate([0, 1, 2, 3]):
            p = 1
            for c in range(5):
                V5[r, c] = p
                p = mul4(p, y)
        V5[4, 4] = 1
        aug5 = np.zeros((5, 10), dtype=np.int32)
        aug5[:, :5] = V5
        for i in range(5):
            aug5[i, 5 + i] = 1
        for col in range(5):
            piv = next(r for r in range(col, 5) if aug5[r, col] != 0)
            if piv != col:
                aug5[[col, piv]] = aug5[[piv, col]]
            ip = inv4(int(aug5[col, col]))
            for j in range(10):
                aug5[col, j] = mul4(int(aug5[col, j]), ip)
            for r in range(5):
                if r != col and aug5[r, col] != 0:
                    f = int(aug5[r, col])
                    for j in range(10):
                        aug5[r, j] ^= mul4(f, int(aug5[col, j]))
        V5_inv = aug5[:, 5:]

        # Eval (10 x 6) from GF(4)^3 -> 5 GF(4) points
        E5_bin = np.zeros((10, 6), dtype=np.uint8)
        for r in range(5):
            for c in range(3):
                E5_bin[2 * r : 2 * r + 2, 2 * c : 2 * c + 2] = mat4_bin(int(V5[r, c]))
        E5_bin[8:10, 4:6] = np.eye(2, dtype=np.uint8)
        E5_b6 = (E5_bin @ P_to_f4) & 1

        # Interp (10 x 10) -> poly deg<=4 in GF(4)[gamma], then reduce mod (gamma^3 + gamma + 1) -> (6 x 10)
        I5_bin = np.zeros((10, 10), dtype=np.uint8)
        for r in range(5):
            for c in range(5):
                I5_bin[2 * r : 2 * r + 2, 2 * c : 2 * c + 2] = mat4_bin(int(V5_inv[r, c]))
        # Reduction matrix R5 (6 x 10): gamma^3 = gamma + 1, gamma^4 = gamma^2 + gamma
        R5 = np.zeros((6, 10), dtype=np.uint8)
        for i in range(6):
            R5[i, i] = 1
        for bit in range(2):
            R5[0 + bit, 6 + bit] ^= 1
            R5[2 + bit, 6 + bit] ^= 1
            R5[2 + bit, 8 + bit] ^= 1
            R5[4 + bit, 8 + bit] ^= 1
        Out5_b6 = (P_from_f4 @ R5 @ I5_bin) & 1

        # Karatsuba 3-Toffoli GF(4) multiplier:
        #   r0 = a0*b0 ^ a1*b1, r1 = (a0^a1)*(b0^b1) ^ a0*b0
        U2 = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.uint8)
        V2 = U2.copy()
        W2 = np.array([[1, 1, 0], [1, 0, 1]], dtype=np.uint8)

        U15 = np.zeros((15, 6), dtype=np.uint8)
        V15 = np.zeros((15, 6), dtype=np.uint8)
        W15 = np.zeros((6, 15), dtype=np.uint8)
        for r in range(5):
            U15[3 * r : 3 * r + 3, :] = (U2 @ E5_b6[2 * r : 2 * r + 2, :]) & 1
            V15[3 * r : 3 * r + 3, :] = (V2 @ E5_b6[2 * r : 2 * r + 2, :]) & 1
            W15[:, 3 * r : 3 * r + 3] = (Out5_b6[:, 2 * r : 2 * r + 2] @ W2) & 1
        self.terms15 = compile_bilinear_terms(U15, V15, W15)

        # Linear norm matrices:
        #   N6(a, b) = a^2 + a*b + w*b^2  (in b6 basis!)
        L_N6_a = np.zeros((6, 6), dtype=np.uint8)
        L_N6_b = np.zeros((6, 6), dtype=np.uint8)
        for col in range(6):
            a_sq = to_b6(gf2_mul_poly(b6[col], b6[col], MOD12, 12))
            wb_sq = to_b6(gf2_mul_poly(w, gf2_mul_poly(b6[col], b6[col], MOD12, 12), MOD12, 12))
            for row in range(6):
                L_N6_a[row, col] = (a_sq >> row) & 1
                L_N6_b[row, col] = (wb_sq >> row) & 1
        self.L_N6_a = L_N6_a
        self.L_N6_b = L_N6_b

        #   N3(u, v) = u^2 + u*v + v^2 (in GF(8) = 0xB basis!)
        L_N3 = np.zeros((3, 3), dtype=np.uint8)
        for col in range(3):
            u_sq = gf2_mul_poly(1 << col, 1 << col, 0xB, 3)
            for row in range(3):
                L_N3[row, col] = (u_sq >> row) & 1
        self.L_N3_c = L_N3
        self.L_N3_d = L_N3

        #   Exact 3-bit ANF of inv8(x) = x^6 in GF(8) (0xB): ONLY 3 Toffolis!
        tt = [gf2_pow(x, 6, 0xB, 3) if x else 0 for x in range(8)]
        anf = np.zeros((3, 8), dtype=np.uint8)
        for out_b in range(3):
            f = np.array([(tt[x] >> out_b) & 1 for x in range(8)], dtype=np.uint8)
            # 3-bit Möbius transform
            for bit in range(3):
                for mask in range(8):
                    if mask & (1 << bit):
                        f[mask] ^= f[mask ^ (1 << bit)]
            assert f[0] == 0 and f[7] == 0, "inv8 must have degree <= 2 and inv(0)=0!"
            anf[out_b] = f
        L_inv3 = np.zeros((3, 3), dtype=np.uint8)
        Q_inv3 = np.zeros((3, 3, 3), dtype=np.uint8)
        for out_b in range(3):
            for i in range(3):
                L_inv3[out_b, i] = anf[out_b, 1 << i]
            for i in range(3):
                for j in range(i + 1, 3):
                    Q_inv3[out_b, i, j] = anf[out_b, (1 << i) | (1 << j)]
        self.L_inv3 = L_inv3
        self.Q_inv3 = Q_inv3

    def ixor_mul(self, builder: km.CircuitBuilder, a_reg, b_reg, t_reg) -> None:
        if self.use_opt12:
            emit_bilinear_xor(builder, a_reg, b_reg, t_reg, self.terms42)
        else:
            emit_bilinear_xor(builder, a_reg, b_reg, t_reg, self.terms_gen)

    def del_mul(self, builder: km.CircuitBuilder, a_reg, b_reg, t_reg) -> None:
        emit_del_bilinear(builder, a_reg, b_reg, t_reg, self.T)

    def del_dot(self, builder: km.CircuitBuilder, a_list: list, b_list: list, t_reg) -> None:
        emit_del_dot_product(builder, a_list, b_list, t_reg, self.T)

    def init_is_zero(self, builder: km.CircuitBuilder, reg):
        n = len(reg)
        for q in reg:
            builder.x(q)
        lad = builder.alloc_qubits(n - 1)
        builder.init_and(reg[0], reg[1], lad[0])
        for i in range(2, n):
            builder.init_and(lad[i - 2], reg[i], lad[i - 1])
        for q in reg:
            builder.x(q)
        return lad[n - 2], lad

    def del_is_zero(self, builder: km.CircuitBuilder, reg, lad) -> None:
        n = len(reg)
        for q in reg:
            builder.x(q)
        for i in range(n - 1, 1, -1):
            builder.del_and(lad[i - 2], reg[i], lad[i - 1])
        builder.del_and(reg[0], reg[1], lad[0])
        for q in reg:
            builder.x(q)
        builder.free(lad)

    def _xor_pow2(self, builder: km.CircuitBuilder, src, dst, k: int) -> None:
        b = self.deg
        e = 1 << k
        cs, ts = [], []
        for col in range(b):
            val = int(self.field.pow(1 << col, e))
            for row in range(b):
                if (val >> row) & 1:
                    cs.append(src[col])
                    ts.append(dst[row])
        if cs:
            builder.cx(km.array(cs), km.array(ts))

    def xor_const_mul(self, builder: km.CircuitBuilder, const_val: int, src, dst) -> None:
        """0-Toffoli `dst ^= const_val * src` over GF(2^b)."""
        if const_val == 0:
            return
        if const_val == 1:
            builder.cx(src, dst)
            return
        M = self._const_xor_cache.get(const_val)
        if M is None:
            b = self.deg
            M = np.zeros((b, b), dtype=np.uint8)
            for col in range(b):
                val = int(self.field.mul(const_val, 1 << col))
                for row in range(b):
                    M[row, col] = (val >> row) & 1
            self._const_xor_cache[const_val] = M
        emit_linear_xor(builder, src, dst, M)

    def init_inv_clean(self, builder: km.CircuitBuilder, x_reg, out_reg) -> None:
        """XOR `inv(x_reg)` into `out_reg` with ZERO surviving scaffold qubits!

        For GF(2^12): EXACTLY 66 Toffolis, 18 peak ancillas, 0 surviving ancillas!
        (Notice `out_reg` can be non-zero; calling again uncomputes cleanly!)
        """
        if not self.use_opt12:
            scaff = self._init_inv_itoh(builder, x_reg, out_reg)
            self._del_inv_itoh_scaff_only(builder, x_reg, scaff)
            return

        emit_linear_ops(builder, x_reg, self.ops_to_comp)
        emit_linear_ops(builder, out_reg, self.ops_to_comp)
        a_reg = x_reg[:6]
        b_reg = x_reg[6:]

        # 1. N6 = a^2 + a*b + w*b^2 (15 Tof, 6 q)
        N6 = builder.alloc_qubits(6)
        emit_bilinear_xor(builder, a_reg, b_reg, N6, self.terms15)
        emit_linear_xor(builder, a_reg, N6, self.L_N6_a)
        emit_linear_xor(builder, b_reg, N6, self.L_N6_b)

        # 2. N3 = c^2 + c*d + d^2 (6 Tof, 3 q)
        c_reg, d_reg = N6[:3], N6[3:]
        N3 = builder.alloc_qubits(3)
        emit_bilinear_xor(builder, c_reg, d_reg, N3, self.terms3)
        emit_linear_xor(builder, c_reg, N3, self.L_N3_c)
        emit_linear_xor(builder, d_reg, N3, self.L_N3_d)

        # 3. N3_inv = inv8(N3) (3 Tof, 3 q)
        N3_inv = builder.alloc_qubits(3)
        emit_linear_xor(builder, N3, N3_inv, self.L_inv3)
        for i in range(3):
            for j in range(i + 1, 3):
                ks = [k for k in range(3) if self.Q_inv3[k, i, j]]
                if ks:
                    d0 = ks[0]
                    for k in ks[1:]:
                        builder.cx(N3_inv[d0], N3_inv[k])
                    builder.ccx(N3[i], N3[j], N3_inv[d0])
                    for k in ks[1:]:
                        builder.cx(N3_inv[d0], N3_inv[k])

        # 4. N6_inv = (c + d, d) * N3_inv (12 Tof, 6 q)
        N6_inv = builder.alloc_qubits(6)
        builder.cx(d_reg, c_reg)
        emit_bilinear_xor(builder, N3_inv, c_reg, N6_inv[:3], self.terms3)
        builder.cx(d_reg, c_reg)
        emit_bilinear_xor(builder, N3_inv, d_reg, N6_inv[3:], self.terms3)

        # 5. out ^= (a + b, b) * N6_inv (30 Tof)
        builder.cx(b_reg, a_reg)
        emit_bilinear_xor(builder, N6_inv, a_reg, out_reg[:6], self.terms15)
        builder.cx(b_reg, a_reg)
        emit_bilinear_xor(builder, N6_inv, b_reg, out_reg[6:], self.terms15)

        # 6. 0-Toffoli HMR uncompute of ALL 18 scaffold qubits!
        emit_del_bilinear(builder, N3_inv, d_reg, N6_inv[3:], self.T3)
        builder.cx(d_reg, c_reg)
        emit_del_bilinear(builder, N3_inv, c_reg, N6_inv[:3], self.T3)
        builder.cx(d_reg, c_reg)
        builder.free(N6_inv)

        emit_del_quadratic(builder, N3, N3_inv, self.L_inv3, self.Q_inv3)
        builder.free(N3_inv)

        emit_linear_xor(builder, d_reg, N3, self.L_N3_d)
        emit_linear_xor(builder, c_reg, N3, self.L_N3_c)
        emit_del_bilinear(builder, c_reg, d_reg, N3, self.T3)
        builder.free(N3)

        emit_linear_xor(builder, b_reg, N6, self.L_N6_b)
        emit_linear_xor(builder, a_reg, N6, self.L_N6_a)
        emit_del_bilinear(builder, a_reg, b_reg, N6, self.T6)
        builder.free(N6)

        emit_linear_ops(builder, out_reg, self.ops_to_std)
        emit_linear_ops(builder, x_reg, self.ops_to_std)

    def _init_inv_itoh(self, builder: km.CircuitBuilder, x_reg, out_reg):
        b = self.deg
        e = b - 1
        scaff = []
        cur = x_reg
        cur_k = 1
        for bit in bin(e)[3:]:
            sq_r = builder.alloc_qubits(b)
            self._xor_pow2(builder, cur, sq_r, cur_k)
            prod = builder.alloc_qubits(b)
            self.ixor_mul(builder, cur, sq_r, prod)
            scaff.append(("mul", cur, sq_r, prod, cur_k))
            cur = prod
            cur_k *= 2
            if bit == "1":
                sq2 = builder.alloc_qubits(b)
                self._xor_pow2(builder, cur, sq2, 1)
                prod2 = builder.alloc_qubits(b)
                self.ixor_mul(builder, x_reg, sq2, prod2)
                scaff.append(("mul1", x_reg, sq2, prod2, cur))
                cur = prod2
                cur_k += 1
        self._xor_pow2(builder, cur, out_reg, 1)
        return scaff

    def _del_inv_itoh_scaff_only(self, builder: km.CircuitBuilder, x_reg, scaff) -> None:
        for rec in reversed(scaff):
            if rec[0] == "mul1":
                _, xr, sq2, prod2, prev_cur = rec
                self.del_mul(builder, xr, sq2, prod2)
                builder.free(prod2)
                self._xor_pow2(builder, prev_cur, sq2, 1)
                builder.free(sq2)
            else:
                _, prev_cur, sq_r, prod, k = rec
                self.del_mul(builder, prev_cur, sq_r, prod)
                builder.free(prod)
                self._xor_pow2(builder, prev_cur, sq_r, k)
                builder.free(sq_r)

    # -------------------------------------------------------------------------
    # ZERO-ANCILLA TOOM-COOK POLYNOMIAL CONVOLUTION & IN-PLACE TRIANGULAR!
    # -------------------------------------------------------------------------
    def _get_toom_table(self, la: int, lb: int, out_len: int):
        key = (la, lb, out_len)
        if key in self._toom_cache:
            return self._toom_cache[key]
        R = la + lb - 1
        order = (1 << self.deg) - 1
        assert R <= (1 << self.deg), f"Field GF(2^{self.deg}) too small for {R}-point Lagrange!"
        # Pick R distinct points: 0, 1, alpha, alpha^2, ...
        pts = [0] + [int(self.field.pow(self.field.primitive_element, r)) for r in range(R - 1)]
        V = np.zeros((R, R), dtype=np.int64)
        for r, pt in enumerate(pts):
            p = 1
            for c in range(R):
                V[r, c] = p
                p = int(self.field.mul(p, pt))
        # Invert V over GF(2^deg)
        aug = np.zeros((R, 2 * R), dtype=np.int64)
        aug[:, :R] = V
        for i in range(R):
            aug[i, R + i] = 1
        for col in range(R):
            piv = next(r for r in range(col, R) if aug[r, col] != 0)
            if piv != col:
                aug[[col, piv]] = aug[[piv, col]]
            ip = int(self.field.invert(int(aug[col, col])))
            for j in range(2 * R):
                if aug[col, j]:
                    aug[col, j] = int(self.field.mul(int(aug[col, j]), ip))
            for r in range(R):
                if r != col and aug[r, col] != 0:
                    f = int(aug[r, col])
                    for j in range(2 * R):
                        if aug[col, j]:
                            aug[r, j] ^= int(self.field.mul(f, int(aug[col, j])))
        W_inv = aug[:out_len, R:]
        self._toom_cache[key] = (pts, W_inv)
        return pts, W_inv

    def poly_mul_xor(
        self,
        builder: km.CircuitBuilder,
        a_regs: list,
        b_regs: list,
        c_regs: list,
    ) -> None:
        """`c_regs[k] ^= sum_{i+j=k} a_regs[i] * b_regs[j]` using Lagrange/Toom!

        Uses ONLY `min(la*lb, la+lb-1)` field multiplications and `3 * deg` scratch qubits (`36` q for b=12)!
        """
        la, lb, lc = len(a_regs), len(b_regs), len(c_regs)
        if la == 0 or lb == 0 or lc == 0:
            return
        R = la + lb - 1
        if la * lb <= R or R > (1 << self.deg):
            for i in range(la):
                for j in range(lb):
                    if i + j < lc:
                        self.ixor_mul(builder, a_regs[i], b_regs[j], c_regs[i + j])
            return

        pts, W_inv = self._get_toom_table(la, lb, min(lc, R))
        ea = builder.alloc_qubits(self.deg)
        eb = builder.alloc_qubits(self.deg)
        prod = builder.alloc_qubits(self.deg)
        for r, pt in enumerate(pts):
            # Eval ea = A(pt), eb = B(pt)
            p = 1
            for i in range(la):
                if p:
                    self.xor_const_mul(builder, p, a_regs[i], ea)
                p = int(self.field.mul(p, pt)) if pt else 0
            p = 1
            for j in range(lb):
                if p:
                    self.xor_const_mul(builder, p, b_regs[j], eb)
                p = int(self.field.mul(p, pt)) if pt else 0
            self.ixor_mul(builder, ea, eb, prod)
            for k in range(min(lc, R)):
                w_kr = int(W_inv[k, r])
                if w_kr:
                    self.xor_const_mul(builder, w_kr, prod, c_regs[k])
            self.del_mul(builder, ea, eb, prod)
            # Uncompute eb, ea
            p = 1
            for j in range(lb):
                if p:
                    self.xor_const_mul(builder, p, b_regs[j], eb)
                p = int(self.field.mul(p, pt)) if pt else 0
            p = 1
            for i in range(la):
                if p:
                    self.xor_const_mul(builder, p, a_regs[i], ea)
                p = int(self.field.mul(p, pt)) if pt else 0
        builder.free(prod)
        builder.free(eb)
        builder.free(ea)

    def toom_triangular_monic(
        self,
        builder: km.CircuitBuilder,
        c_regs: list,   # monic C[1..L] (C[0] = 1 implicit!)
        w_regs: list,   # length N: overwritten IN-PLACE by (C * w) mod x^N!
        undo: bool = False,
    ) -> None:
        """In-place `w_regs <- (1 + C[1]x + ... + C[L]x^L) * w_regs mod x^N` (or inverse if undo=True)!

        ZERO extra word storage (`36` scratch qubits only!), `~140` field mults for N=35 (vs `595` schoolbook)!
        """
        N = len(w_regs)
        L = len(c_regs)

        def rec(start: int, stop: int):
            n = stop - start
            if n <= 1:
                return
            mid = (start + stop) // 2
            first, second = (mid, stop), (start, mid)
            if undo:
                first, second = second, first
            rec(*first)
            # Add sum_{k=start}^{mid-1} w[k] * C[i - k] into w[i] for i in [mid, stop)
            # Notice i - k ranges from 1 (when i=mid, k=mid-1) to n-1 (when i=stop-1, k=start)!
            # Reverse w_lo = w[start:mid][::-1] (len l = mid-start):
            #   For s = i - mid in [0, r-1]:
            #     sum_{u=0}^{l-1} w_lo[u] * C[s + u + 1]  -> cross-correlation!
            # Rewrite with c_rev = [C[n-1], ..., C[1]]? Easier:
            #   w_hi[s] ^= sum_{k=0}^{l-1} w[start+k] * C[mid - start + s - k]
            # Let a[k] = w[start + k] (k=0..l-1), b[j] = C[j+1] (j=0..min(L, n-1)-1):
            #   Then (a * b)[t] = sum_{k+j=t} w[start+k] * C[j+1] -> at t = mid - start + s - 1!
            #   Wait: k + (j+1) = mid - start + s => k + j = l - 1 + s!
            #   So we want indices t in [l - 1, l - 1 + r - 1] of (a * b)!!
            l_len = mid - start
            r_len = stop - mid
            b_len = min(L, n - 1)
            if b_len <= 0:
                rec(*second)
                return
            R = l_len + r_len - 1
            if l_len * r_len <= R or R > (1 << self.deg):
                for idx_i in range(mid, stop):
                    for idx_k in range(start, mid):
                        d = idx_i - idx_k
                        if 1 <= d <= L:
                            self.ixor_mul(builder, c_regs[d - 1], w_regs[idx_k], w_regs[idx_i])
            else:
                pts, W_inv = self._get_toom_table(l_len, r_len, R)
                ea = builder.alloc_qubits(self.deg)
                ec = builder.alloc_qubits(self.deg)
                prod = builder.alloc_qubits(self.deg)
                for r_pt, pt in enumerate(pts):
                    p = 1
                    for i in range(l_len - 1, -1, -1):
                        if p:
                            self.xor_const_mul(builder, p, w_regs[start + i], ea)
                        p = int(self.field.mul(p, pt)) if pt else 0
                    for d_idx in range(1, b_len + 1):
                        w_dr = int(W_inv[d_idx - 1, r_pt])
                        if w_dr:
                            self.xor_const_mul(builder, w_dr, c_regs[d_idx - 1], ec)
                    self.ixor_mul(builder, ea, ec, prod)
                    p = 1
                    for s in range(r_len):
                        if p:
                            self.xor_const_mul(builder, p, prod, w_regs[mid + s])
                        p = int(self.field.mul(p, pt)) if pt else 0
                    self.del_mul(builder, ea, ec, prod)
                    for d_idx in range(1, b_len + 1):
                        w_dr = int(W_inv[d_idx - 1, r_pt])
                        if w_dr:
                            self.xor_const_mul(builder, w_dr, c_regs[d_idx - 1], ec)
                    p = 1
                    for i in range(l_len - 1, -1, -1):
                        if p:
                            self.xor_const_mul(builder, p, w_regs[start + i], ea)
                        p = int(self.field.mul(p, pt)) if pt else 0
                builder.free(prod)
                builder.free(ec)
                builder.free(ea)
            rec(*second)

        rec(0, N)
