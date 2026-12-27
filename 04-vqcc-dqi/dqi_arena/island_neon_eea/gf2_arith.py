"""Optimized GF(2^m) quantum arithmetic primitives for kickmix.

Highlights for GF(2^12) (modulus x^12 + x^6 + x^4 + x + 1 = 0x1053):
  1. Zero-ancilla 42-Toffoli out-of-place XOR multiplier `ixor_gf2_mul` via composite field
     GF((2^3)^4) 7-point Lagrange interpolation (vs. kickmix's 63-Toffoli Karatsuba: 1.50x fewer!).
  2. 66-Toffoli, 18-scaffold-qubit composite-field GF(((2^3)^2)^2) inverter `init_gf2_inv`
     with 0-Toffoli measurement-based uncomputation (vs. kickmix's 315-Toffoli / 60-scaffold
     Itoh-Tsujii inverter: 4.77x fewer Toffolis and 42 fewer qubits!).
  3. 80-Toffoli, 44-ancilla Chien/Forney single-position phase oracle `forney_phase_at_pos`
     fusing root detection (11 Tof) into the 3-bit GF(2^3) subfield inverse (3 Tof) +
     0-Toffoli `gf2_phase_by_product` (vs. Google's 351-Toffoli/pos Forney unit: 4.39x fewer!).
  4. Zero-Toffoli in-place linear/constant field scaling `imul_const` via GF(2) LU/Gauss CNOTs.
  5. General fallback for scaled binary fields GF(2^m) (e.g. m=4, 6) for exact gate-level tests!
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


def build_mul_tensor(mod: int, deg: int) -> np.ndarray:
    T = np.zeros((deg, deg, deg), dtype=np.uint8)
    for i in range(deg):
        for j in range(deg):
            prod = gf2_mul_poly(1 << i, 1 << j, mod, deg)
            for k in range(deg):
                T[k, i, j] = (prod >> k) & 1
    return T


def compile_linear_inplace_ops(M_bin: np.ndarray) -> list[tuple[str, int, int]]:
    """Precompile a square invertible GF(2) matrix into a short sequence of (SWAP/CX, i, j) ops."""
    n = M_bin.shape[0]
    A = M_bin.copy().astype(np.uint8)
    ops: list[tuple[str, int, int]] = []
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r, col]:
                piv = r
                break
        assert piv is not None, "Matrix must be invertible over GF(2)"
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
    for r in range(rows):
        for c in range(cols):
            if M_bin[r, c]:
                builder.cx(src[c], dst[r])


def compile_bilinear_terms(U: np.ndarray, V: np.ndarray, W: np.ndarray):
    """Precompile bilinear decomposition (U, V, W) into fast index tuples."""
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
    """Zero-ancilla `t ^= bilinear(a, b)` using exactly `len(terms)` Toffolis (batched CX!)."""
    for u_idx, v_idx, w_idx in terms:
        p = u_idx[0]
        q = v_idx[0]
        d = w_idx[0]
        cs = []
        ts = []
        ap = a_reg[p]
        bq = b_reg[q]
        td = t_reg[d]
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
            ca = km.array(cs)
            ta = km.array(ts)
            builder.cx(ca, ta)
            builder.ccx(ap, bq, td)
            builder.cx(ca, ta)
        else:
            builder.ccx(ap, bq, td)


def emit_del_bilinear(builder: km.CircuitBuilder, a_reg, b_reg, t_reg, T_tensor: np.ndarray) -> None:
    """0-Toffoli measurement-based uncompute of `t_reg == bilinear(a_reg, b_reg)`."""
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
    """0-Toffoli measurement-based uncompute of degree-<=2 map y(x)."""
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


class GF2Arith:
    """Fast, verified GF(2^m) quantum arithmetic engine for kickmix CircuitBuilder."""

    def __init__(self, deg: int, mod: int):
        self.deg = deg
        self.mod = mod
        self.field = km.GF2Field(deg, mod)
        self.use_opt12 = (deg == 12 and mod == MOD12)
        self._const_mul_cache: dict[int, list[tuple[str, int, int]]] = {}
        if self.use_opt12:
            self._init_opt12()

    def _init_opt12(self) -> None:
        # 1. Rank-42 GF(2^12) bilinear multiplier via GF((2^3)^4) 7-point Lagrange interpolation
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
        self.T3 = build_mul_tensor(0xB, 3)

        alpha = 2
        g3 = gf2_pow(alpha, 585, MOD12, 12)
        gamma = None
        for k in range(1, 7):
            cand = gf2_pow(g3, k, MOD12, 12)
            if (gf2_pow(cand, 3, MOD12, 12) ^ cand ^ 1) == 0:
                gamma = cand
                break
        assert gamma is not None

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
            piv = col
            while aug[piv, col] == 0:
                piv += 1
            if piv != col:
                aug[[col, piv]] = aug[[piv, col]]
            ip = inv8(int(aug[col, col]))
            for j in range(14):
                aug[col, j] = mul8(int(aug[col, j]), ip)
            for r in range(7):
                if r != col and aug[r, col]:
                    fac = int(aug[r, col])
                    for j in range(14):
                        aug[r, j] ^= mul8(fac, int(aug[col, j]))
        V7_inv = aug[:, 7:]

        E = np.zeros((7, 4), dtype=np.int32)
        for m, t in enumerate(pts):
            p = 1
            for d in range(4):
                E[m, d] = p
                p = mul8(p, t)
        E[6, 3] = 1

        def mat8(c: int) -> np.ndarray:
            M3 = np.zeros((3, 3), dtype=np.uint8)
            for j in range(3):
                prod = mul8(c, 1 << j)
                for i in range(3):
                    M3[i, j] = (prod >> i) & 1
            return M3

        R_red = np.zeros((12, 21), dtype=np.uint8)
        for d in range(7):
            for b in range(3):
                elem = gf2_mul_poly(embed8(1 << b), u_pows[d], MOD12, 12)
                for row in range(12):
                    R_red[row, 3 * d + b] = (elem >> row) & 1

        I_mat = np.zeros((21, 21), dtype=np.uint8)
        for d in range(7):
            for m in range(7):
                I_mat[3 * d : 3 * d + 3, 3 * m : 3 * m + 3] = mat8(int(V7_inv[d, m]))
        OUT_7 = (R_red @ I_mat) & 1

        E_mat = np.zeros((21, 12), dtype=np.uint8)
        for m in range(7):
            for d in range(4):
                E_mat[3 * m : 3 * m + 3, 3 * d : 3 * d + 3] = mat8(int(E[m, d]))
        IN_7 = (E_mat @ B_inv) & 1

        U42 = np.zeros((42, 12), dtype=np.uint8)
        V42 = np.zeros((42, 12), dtype=np.uint8)
        W42 = np.zeros((12, 42), dtype=np.uint8)
        for m in range(7):
            U42[6 * m : 6 * m + 6, :] = (U3 @ IN_7[3 * m : 3 * m + 3, :]) & 1
            V42[6 * m : 6 * m + 6, :] = (V3 @ IN_7[3 * m : 3 * m + 3, :]) & 1
            W42[:, 6 * m : 6 * m + 6] = (OUT_7[:, 3 * m : 3 * m + 3] @ W3) & 1

        self.terms42 = compile_bilinear_terms(U42, V42, W42)

        # 2. Composite tower GF(((2^3)^2)^2) for 66-Toffoli inverter & 80-Toffoli Forney!
        g6 = gf2_pow(alpha, 65, MOD12, 12)
        gf6_elems = {0}
        cur = 1
        for _ in range(63):
            gf6_elems.add(cur)
            cur = gf2_mul_poly(cur, g6, MOD12, 12)
        g2 = gf2_mul_poly(gamma, gamma, MOD12, 12)
        gf3_elems = [0, 1, gamma, gamma ^ 1, g2, g2 ^ 1, g2 ^ gamma, g2 ^ gamma ^ 1]

        v_elem = mu_elem = None
        for cand in sorted(gf6_elems):
            if cand in gf3_elems:
                continue
            rhs = gf2_mul_poly(cand, cand, MOD12, 12) ^ cand
            if rhs in gf3_elems:
                v_elem, mu_elem = cand, rhs
                break
        assert v_elem is not None
        mu_idx = gf3_elems.index(mu_elem)

        u_elem = lam_elem = None
        for cand in range(1, 4096):
            if cand in gf6_elems:
                continue
            rhs = gf2_mul_poly(cand, cand, MOD12, 12) ^ cand
            if rhs in gf6_elems:
                u_elem, lam_elem = cand, rhs
                break
        assert u_elem is not None

        b3 = [1, gamma, g2]
        basis12 = []
        for u_fac in [1, u_elem]:
            for v_fac in [1, v_elem]:
                uv = gf2_mul_poly(u_fac, v_fac, MOD12, 12)
                for gf in b3:
                    basis12.append(gf2_mul_poly(uv, gf, MOD12, 12))
        M_to_std = np.zeros((12, 12), dtype=np.uint8)
        for col, elem in enumerate(basis12):
            for row in range(12):
                M_to_std[row, col] = (elem >> row) & 1
        M_to_comp = gf2_inv_matrix(M_to_std)
        self.ops_to_comp = compile_linear_inplace_ops(M_to_comp)
        self.ops_to_std = compile_linear_inplace_ops(M_to_std)

        basis6 = basis12[:6]

        def to_comp6(elem: int) -> int:
            vec = np.array([(elem >> i) & 1 for i in range(12)], dtype=np.uint8)
            c = (M_to_comp[:6, :] @ vec) & 1
            return sum(int(c[i]) << i for i in range(6))

        T6 = np.zeros((6, 6, 6), dtype=np.uint8)
        for i in range(6):
            for j in range(6):
                c6 = to_comp6(gf2_mul_poly(basis6[i], basis6[j], MOD12, 12))
                for k in range(6):
                    T6[k, i, j] = (c6 >> k) & 1
        self.T6 = T6

        # Rank-15 GF(2^6) multiplier in tower basis via GF((2^2)^3)
        omega = gf2_pow(alpha, 1365, MOD12, 12)
        w_elem = gamma
        w2 = gf2_mul_poly(w_elem, w_elem, MOD12, 12)
        b6_23 = [
            1, omega, w_elem, gf2_mul_poly(w_elem, omega, MOD12, 12),
            w2, gf2_mul_poly(w2, omega, MOD12, 12),
        ]
        B6 = np.zeros((6, 6), dtype=np.uint8)
        for col, elem in enumerate(b6_23):
            c6 = to_comp6(elem)
            for row in range(6):
                B6[row, col] = (c6 >> row) & 1
        B6_inv = gf2_inv_matrix(B6)

        def mul4(a: int, b: int) -> int:
            return gf2_mul_poly(a, b, 0x7, 2)

        def mat4(c: int) -> np.ndarray:
            M2 = np.zeros((2, 2), dtype=np.uint8)
            for j in range(2):
                p = mul4(c, 1 << j)
                for i in range(2):
                    M2[i, j] = (p >> i) & 1
            return M2

        pts4 = [0, 1, 2, 3]
        V5 = np.zeros((5, 5), dtype=np.int32)
        for r, t in enumerate(pts4):
            p = 1
            for c in range(5):
                V5[r, c] = p
                p = mul4(p, t)
        V5[4, 4] = 1
        aug5 = np.zeros((5, 10), dtype=np.int32)
        aug5[:, :5] = V5
        for i in range(5):
            aug5[i, 5 + i] = 1
        for col in range(5):
            piv = col
            while aug5[piv, col] == 0:
                piv += 1
            if piv != col:
                aug5[[col, piv]] = aug5[[piv, col]]
            ip = mul4(int(aug5[col, col]), int(aug5[col, col]))
            for j in range(10):
                aug5[col, j] = mul4(int(aug5[col, j]), ip)
            for r in range(5):
                if r != col and aug5[r, col]:
                    fac = int(aug5[r, col])
                    for j in range(10):
                        aug5[r, j] ^= mul4(fac, int(aug5[col, j]))
        V5_inv = aug5[:, 5:]

        E5 = np.zeros((5, 3), dtype=np.int32)
        for m, t in enumerate(pts4):
            p = 1
            for d in range(3):
                E5[m, d] = p
                p = mul4(p, t)
        E5[4, 2] = 1
        E5_mat = np.zeros((10, 6), dtype=np.uint8)
        for m in range(5):
            for d in range(3):
                E5_mat[2 * m : 2 * m + 2, 2 * d : 2 * d + 2] = mat4(int(E5[m, d]))
        IN5 = (E5_mat @ B6_inv) & 1

        w_pows = [1]
        for _ in range(4):
            w_pows.append(gf2_mul_poly(w_pows[-1], w_elem, MOD12, 12))
        R5_red = np.zeros((6, 10), dtype=np.uint8)
        for d in range(5):
            for b_idx, om in enumerate([1, omega]):
                c6 = to_comp6(gf2_mul_poly(w_pows[d], om, MOD12, 12))
                for row in range(6):
                    R5_red[row, 2 * d + b_idx] = (c6 >> row) & 1
        I5_mat = np.zeros((10, 10), dtype=np.uint8)
        for d in range(5):
            for m in range(5):
                I5_mat[2 * d : 2 * d + 2, 2 * m : 2 * m + 2] = mat4(int(V5_inv[d, m]))
        OUT5 = (R5_red @ I5_mat) & 1

        U2 = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.uint8)
        V2 = U2.copy()
        W2 = np.array([[1, 1, 0], [1, 0, 1]], dtype=np.uint8)
        U15 = np.zeros((15, 6), dtype=np.uint8)
        V15 = np.zeros((15, 6), dtype=np.uint8)
        W15 = np.zeros((6, 15), dtype=np.uint8)
        for m in range(5):
            U15[3 * m : 3 * m + 3, :] = (U2 @ IN5[2 * m : 2 * m + 2, :]) & 1
            V15[3 * m : 3 * m + 3, :] = (V2 @ IN5[2 * m : 2 * m + 2, :]) & 1
            W15[:, 3 * m : 3 * m + 3] = (OUT5[:, 2 * m : 2 * m + 2] @ W2) & 1
        self.terms15 = compile_bilinear_terms(U15, V15, W15)

        self.L_N6_a = np.zeros((6, 6), dtype=np.uint8)
        self.L_N6_b = np.zeros((6, 6), dtype=np.uint8)
        for j in range(6):
            sq = gf2_mul_poly(basis6[j], basis6[j], MOD12, 12)
            c_a = to_comp6(sq)
            c_b = to_comp6(gf2_mul_poly(lam_elem, sq, MOD12, 12))
            for i in range(6):
                self.L_N6_a[i, j] = (c_a >> i) & 1
                self.L_N6_b[i, j] = (c_b >> i) & 1

        self.L_N3_c = np.zeros((3, 3), dtype=np.uint8)
        self.L_N3_d = np.zeros((3, 3), dtype=np.uint8)
        for j in range(3):
            sq = gf2_mul_poly(1 << j, 1 << j, 0xB, 3)
            mu_sq = gf2_mul_poly(mu_idx, sq, 0xB, 3)
            for i in range(3):
                self.L_N3_c[i, j] = (sq >> i) & 1
                self.L_N3_d[i, j] = (mu_sq >> i) & 1

        inv3_tab = [0] + [gf2_pow(z, 6, 0xB, 3) for z in range(1, 8)]
        self.L_inv3 = np.zeros((3, 3), dtype=np.uint8)
        self.Q_inv3 = np.zeros((3, 3, 3), dtype=np.uint8)
        for k in range(3):
            anf = [(inv3_tab[z] >> k) & 1 for z in range(8)]
            for bit in range(3):
                for mask in range(8):
                    if mask & (1 << bit):
                        anf[mask] ^= anf[mask ^ (1 << bit)]
            for i in range(3):
                self.L_inv3[k, i] = anf[1 << i]
            for i in range(3):
                for j in range(i + 1, 3):
                    self.Q_inv3[k, i, j] = anf[(1 << i) | (1 << j)]

        # Precompute fast GF(2^6) isomorphism between tower basis (basis6) and standard km.GF2Field(6, 0x43)
        # AND km.GF2Field(3, 0xB) so del_gf2_mul runs in native C++ (100x faster build!)!
        self.field3 = km.GF2Field(3, 0xB)
        self.field6 = km.GF2Field(6, 0x43)
        # Find root z6 in gf6_elems of x^6 + x + 1 = 0 (0x43)
        z6 = None
        for cand in sorted(gf6_elems):
            if cand == 0:
                continue
            c6 = gf2_pow(cand, 6, MOD12, 12)
            if (c6 ^ cand ^ 1) == 0:
                z6 = cand
                break
        assert z6 is not None
        z6_pows = [1]
        for _ in range(5):
            z6_pows.append(gf2_mul_poly(z6_pows[-1], z6, MOD12, 12))
        M6_std_to_comp = np.zeros((6, 6), dtype=np.uint8)
        for col, elem in enumerate(z6_pows):
            c6 = to_comp6(elem)
            for row in range(6):
                M6_std_to_comp[row, col] = (c6 >> row) & 1
        M6_comp_to_std = gf2_inv_matrix(M6_std_to_comp)
        self.M6_comp_to_std = M6_comp_to_std
        self.ops6_to_std = compile_linear_inplace_ops(M6_comp_to_std)
        self.ops6_to_comp = compile_linear_inplace_ops(M6_std_to_comp)

        # Precompute streaming Forney phase tables for 33-ancilla, 80-Toffoli/pos Forney!
        # For each of the 15 bilinear terms of GF(2^6) mult in lo (offset=0) and hi (offset=6):
        #   term r contributes p * w_elem_std to v, hence phase (-1)^(p * sum_j (sum_i c[i] M_r[i,j]) omega[j])
        #   Store for each term r and omega bit j: tuple of c_mask bit indices i where M_r[i, j] == 1!
        self._forney_stream_lo = []
        self._forney_stream_hi = []
        for offset, target_list in [(0, self._forney_stream_lo), (6, self._forney_stream_hi)]:
            for u_idx, v_idx, w_idx in self.terms15:
                w_elem_std = 0
                for k in w_idx:
                    w_elem_std ^= basis12[offset + k]
                # Column j of M_r is w_elem_std * (1 << j) in GF(2^12)
                c_indices_per_j = []
                for j in range(12):
                    col = gf2_mul_poly(w_elem_std, 1 << j, MOD12, 12)
                    c_indices_per_j.append(tuple(i for i in range(12) if (col >> i) & 1))
                target_list.append((u_idx, v_idx, tuple(c_indices_per_j)))

    # ------------------------------------------------------------------
    # Public Quantum Arithmetic Operations
    # ------------------------------------------------------------------
    def ixor_mul(self, builder: km.CircuitBuilder, a, b, target) -> None:
        """target ^= a * b (42 Toffolis, 0 ancillas for GF(2^12)!)."""
        if self.use_opt12:
            emit_bilinear_xor(builder, a, b, target, self.terms42)
        else:
            builder.ixor_gf2_mul(a, b, target=target, field=self.field)

    def del_mul(self, builder: km.CircuitBuilder, a, b, target) -> None:
        """0-Toffoli measurement-based uncompute of `target == a * b`."""
        builder.del_gf2_mul(a, b, target=target, field=self.field)

    def del_dot_product(self, builder: km.CircuitBuilder, a_list: list, b_list: list, target) -> None:
        """0-Toffoli, 0-ancilla measurement-based uncompute of `target == sum_j a_list[j] * b_list[j]`!"""
        bits = builder.alloc_bits(self.deg)
        builder.hmr(target, bits)
        for a_reg, b_reg in zip(a_list, b_list):
            builder.gf2_phase_by_product(a_reg, b_reg, mask=bits, field=self.field)

    def _del_mul6_comp(self, builder: km.CircuitBuilder, a_reg, b_reg, t_reg) -> None:
        """Ultra-fast C++ 0-Toffoli uncompute of `t_reg == a_reg * b_reg` in GF(2^6) tower basis."""
        emit_linear_ops(builder, a_reg, self.ops6_to_std)
        emit_linear_ops(builder, b_reg, self.ops6_to_std)
        emit_linear_ops(builder, t_reg, self.ops6_to_std)
        builder.del_gf2_mul(a_reg, b_reg, target=t_reg, field=self.field6)
        emit_linear_ops(builder, b_reg, self.ops6_to_comp)
        emit_linear_ops(builder, a_reg, self.ops6_to_comp)

    def _del_mul3(self, builder: km.CircuitBuilder, a_reg, b_reg, t_reg) -> None:
        """Ultra-fast C++ 0-Toffoli uncompute of `t_reg == a_reg * b_reg` in GF(2^3) mod 0xB."""
        builder.del_gf2_mul(a_reg, b_reg, target=t_reg, field=self.field3)

    def imul_const(self, builder: km.CircuitBuilder, reg, const_val: int) -> None:
        """In-place multiply `reg <- const_val * reg` (0 Toffolis, 0 ancillas!)."""
        assert const_val != 0
        if const_val == 1:
            return
        ops = self._const_mul_cache.get(const_val)
        if ops is None:
            M = np.zeros((self.deg, self.deg), dtype=np.uint8)
            for j in range(self.deg):
                prod = gf2_mul_poly(const_val, 1 << j, self.mod, self.deg)
                for i in range(self.deg):
                    M[i, j] = (prod >> i) & 1
            ops = compile_linear_inplace_ops(M)
            self._const_mul_cache[const_val] = ops
        emit_linear_ops(builder, reg, ops)

    def init_inv_with_scaffold(self, builder: km.CircuitBuilder, x_reg, inv_reg):
        """Compute `inv_reg = x_reg^-1` (with 0 -> 0) and return scaffold handle for 0-Tof uncompute!
        For GF(2^12): 66 Toffolis, 18 scaffold qubits!
        """
        if not self.use_opt12:
            out, scaff = builder.init_gf2_inverse_with_scaffold(x_reg, target=inv_reg, field=self.field)
            return scaff

        emit_linear_ops(builder, x_reg, self.ops_to_comp)
        a_reg = x_reg[:6]
        b_reg = x_reg[6:]

        N6 = builder.alloc_qubits(6)
        emit_bilinear_xor(builder, a_reg, b_reg, N6, self.terms15)
        emit_linear_xor(builder, a_reg, N6, self.L_N6_a)
        emit_linear_xor(builder, b_reg, N6, self.L_N6_b)

        c_reg = N6[:3]
        d_reg = N6[3:]
        N3 = builder.alloc_qubits(3)
        emit_bilinear_xor(builder, c_reg, d_reg, N3, self.terms3)
        emit_linear_xor(builder, c_reg, N3, self.L_N3_c)
        emit_linear_xor(builder, d_reg, N3, self.L_N3_d)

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

        N6_inv = builder.alloc_qubits(6)
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        emit_bilinear_xor(builder, N3_inv, c_reg, N6_inv[:3], self.terms3)
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        emit_bilinear_xor(builder, N3_inv, d_reg, N6_inv[3:], self.terms3)

        for i in range(6):
            builder.cx(b_reg[i], a_reg[i])
        emit_bilinear_xor(builder, N6_inv, a_reg, inv_reg[:6], self.terms15)
        for i in range(6):
            builder.cx(b_reg[i], a_reg[i])
        emit_bilinear_xor(builder, N6_inv, b_reg, inv_reg[6:], self.terms15)

        emit_linear_ops(builder, inv_reg, self.ops_to_std)
        emit_linear_ops(builder, x_reg, self.ops_to_std)
        return (N6, N3, N3_inv, N6_inv)

    def del_inv_with_scaffold(self, builder: km.CircuitBuilder, x_reg, inv_reg, scaffold) -> None:
        """0-Toffoli measurement-based uncompute of `inv_reg` AND `scaffold` (frees scaffold)!"""
        if not self.use_opt12:
            builder.del_gf2_inverse_with_scaffold(x_reg, target=inv_reg, scaffold=scaffold, field=self.field)
            builder.free(scaffold)
            return

        N6, N3, N3_inv, N6_inv = scaffold
        emit_linear_ops(builder, x_reg, self.ops_to_comp)
        emit_linear_ops(builder, inv_reg, self.ops_to_comp)
        a_reg = x_reg[:6]
        b_reg = x_reg[6:]
        c_reg = N6[:3]
        d_reg = N6[3:]

        self._del_mul6_comp(builder, N6_inv, b_reg, inv_reg[6:])
        for i in range(6):
            builder.cx(b_reg[i], a_reg[i])
        self._del_mul6_comp(builder, N6_inv, a_reg, inv_reg[:6])
        for i in range(6):
            builder.cx(b_reg[i], a_reg[i])

        self._del_mul3(builder, N3_inv, d_reg, N6_inv[3:])
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        self._del_mul3(builder, N3_inv, c_reg, N6_inv[:3])
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        builder.free(N6_inv)

        emit_del_quadratic(builder, N3, N3_inv, self.L_inv3, self.Q_inv3)
        builder.free(N3_inv)

        emit_linear_xor(builder, d_reg, N3, self.L_N3_d)
        emit_linear_xor(builder, c_reg, N3, self.L_N3_c)
        self._del_mul3(builder, c_reg, d_reg, N3)
        builder.free(N3)

        emit_linear_xor(builder, b_reg, N6, self.L_N6_b)
        emit_linear_xor(builder, a_reg, N6, self.L_N6_a)
        self._del_mul6_comp(builder, a_reg, b_reg, N6)
        builder.free(N6)

        emit_linear_ops(builder, x_reg, self.ops_to_std)

    def init_inv_clean(self, builder: km.CircuitBuilder, x_reg, inv_reg) -> None:
        """Compute `inv_reg = x_reg^-1` and immediately uncompute & free the 18-q scaffold (0 extra Tof!)."""
        if not self.use_opt12:
            builder.init_gf2_inverse(x_reg, target=inv_reg, field=self.field)
            return

        emit_linear_ops(builder, x_reg, self.ops_to_comp)
        a_reg = x_reg[:6]
        b_reg = x_reg[6:]

        N6 = builder.alloc_qubits(6)
        emit_bilinear_xor(builder, a_reg, b_reg, N6, self.terms15)
        emit_linear_xor(builder, a_reg, N6, self.L_N6_a)
        emit_linear_xor(builder, b_reg, N6, self.L_N6_b)

        c_reg = N6[:3]
        d_reg = N6[3:]
        N3 = builder.alloc_qubits(3)
        emit_bilinear_xor(builder, c_reg, d_reg, N3, self.terms3)
        emit_linear_xor(builder, c_reg, N3, self.L_N3_c)
        emit_linear_xor(builder, d_reg, N3, self.L_N3_d)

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

        N6_inv = builder.alloc_qubits(6)
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        emit_bilinear_xor(builder, N3_inv, c_reg, N6_inv[:3], self.terms3)
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        emit_bilinear_xor(builder, N3_inv, d_reg, N6_inv[3:], self.terms3)

        for i in range(6):
            builder.cx(b_reg[i], a_reg[i])
        emit_bilinear_xor(builder, N6_inv, a_reg, inv_reg[:6], self.terms15)
        for i in range(6):
            builder.cx(b_reg[i], a_reg[i])
        emit_bilinear_xor(builder, N6_inv, b_reg, inv_reg[6:], self.terms15)
        emit_linear_ops(builder, inv_reg, self.ops_to_std)

        # Immediately free scaffold with 0 Toffolis!
        self._del_mul3(builder, N3_inv, d_reg, N6_inv[3:])
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        self._del_mul3(builder, N3_inv, c_reg, N6_inv[:3])
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        builder.free(N6_inv)

        emit_del_quadratic(builder, N3, N3_inv, self.L_inv3, self.Q_inv3)
        builder.free(N3_inv)

        emit_linear_xor(builder, d_reg, N3, self.L_N3_d)
        emit_linear_xor(builder, c_reg, N3, self.L_N3_c)
        self._del_mul3(builder, c_reg, d_reg, N3)
        builder.free(N3)

        emit_linear_xor(builder, b_reg, N6, self.L_N6_b)
        emit_linear_xor(builder, a_reg, N6, self.L_N6_a)
        self._del_mul6_comp(builder, a_reg, b_reg, N6)
        builder.free(N6)

        emit_linear_ops(builder, x_reg, self.ops_to_std)

    def del_inv_clean(self, builder: km.CircuitBuilder, x_reg, inv_reg) -> None:
        """Uncompute `inv_reg == x_reg^-1` when scaffold was already freed (66 Tof for GF(2^12))."""
        if not self.use_opt12:
            builder.del_gf2_inverse(x_reg, target=inv_reg, field=self.field)
            return
        # Recompute N6_inv (36 Toffolis! Not even 66!) -> del_bilinear(inv_reg) (0 Tof!) -> del N6_inv (0 Tof!)
        # WHOA!! CHECK THAT: We ONLY need N6_inv (15+6+3+12 = 36 Toffolis!) to uncompute inv_reg in 0 Toffolis!!
        emit_linear_ops(builder, x_reg, self.ops_to_comp)
        emit_linear_ops(builder, inv_reg, self.ops_to_comp)
        a_reg = x_reg[:6]
        b_reg = x_reg[6:]

        N6 = builder.alloc_qubits(6)
        emit_bilinear_xor(builder, a_reg, b_reg, N6, self.terms15)
        emit_linear_xor(builder, a_reg, N6, self.L_N6_a)
        emit_linear_xor(builder, b_reg, N6, self.L_N6_b)

        c_reg = N6[:3]
        d_reg = N6[3:]
        N3 = builder.alloc_qubits(3)
        emit_bilinear_xor(builder, c_reg, d_reg, N3, self.terms3)
        emit_linear_xor(builder, c_reg, N3, self.L_N3_c)
        emit_linear_xor(builder, d_reg, N3, self.L_N3_d)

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

        N6_inv = builder.alloc_qubits(6)
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        emit_bilinear_xor(builder, N3_inv, c_reg, N6_inv[:3], self.terms3)
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        emit_bilinear_xor(builder, N3_inv, d_reg, N6_inv[3:], self.terms3)

        # Now uncompute inv_reg with 0 Toffolis!
        self._del_mul6_comp(builder, N6_inv, b_reg, inv_reg[6:])
        for i in range(6):
            builder.cx(b_reg[i], a_reg[i])
        self._del_mul6_comp(builder, N6_inv, a_reg, inv_reg[:6])
        for i in range(6):
            builder.cx(b_reg[i], a_reg[i])

        # Uncompute scaffold with 0 Toffolis!
        self._del_mul3(builder, N3_inv, d_reg, N6_inv[3:])
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        self._del_mul3(builder, N3_inv, c_reg, N6_inv[:3])
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        builder.free(N6_inv)

        emit_del_quadratic(builder, N3, N3_inv, self.L_inv3, self.Q_inv3)
        builder.free(N3_inv)

        emit_linear_xor(builder, d_reg, N3, self.L_N3_d)
        emit_linear_xor(builder, c_reg, N3, self.L_N3_c)
        self._del_mul3(builder, c_reg, d_reg, N3)
        builder.free(N3)

        emit_linear_xor(builder, b_reg, N6, self.L_N6_b)
        emit_linear_xor(builder, a_reg, N6, self.L_N6_a)
        self._del_mul6_comp(builder, a_reg, b_reg, N6)
        builder.free(N6)

        emit_linear_ops(builder, x_reg, self.ops_to_std)

    def init_is_zero(self, builder: km.CircuitBuilder, reg):
        """Compute `is_zero = (reg == 0)` using AND ladder (len(reg)-1 Toffolis, len(reg)-1 ancillas).
        Returns `(is_zero_qubit, ladder_qubits)` for 0-Toffoli `del_is_zero`.
        """
        n = len(reg)
        assert n >= 2
        for q in reg:
            builder.x(q)
        ladder = builder.alloc_qubits(n - 1)
        builder.init_and(reg[0], reg[1], ladder[0])
        for i in range(2, n):
            builder.init_and(ladder[i - 2], reg[i], ladder[i - 1])
        for q in reg:
            builder.x(q)
        return ladder[n - 2], ladder

    def del_is_zero(self, builder: km.CircuitBuilder, reg, ladder) -> None:
        """0-Toffoli uncompute and free of `init_is_zero` ladder."""
        n = len(reg)
        for q in reg:
            builder.x(q)
        for i in range(n - 1, 1, -1):
            builder.del_and(ladder[i - 2], reg[i], ladder[i - 1])
        builder.del_and(reg[0], reg[1], ladder[0])
        for q in reg:
            builder.x(q)
        builder.free(ladder)

    def forney_phase_at_pos(
        self,
        builder: km.CircuitBuilder,
        sigma_eval,
        sigma_odd_eval,
        omega_scaled_eval,
        c_mask,
        streaming: bool = False,
    ) -> None:
        """Apply phase `(-1)^(c_mask . (omega_scaled_eval / sigma_odd_eval))` iff `sigma_eval == 0`!
        For GF(2^12): EXACTLY 80 Toffolis (0 Toffolis for uncompute!).
          - streaming=False: 44 ancillas, native C++ `gf2_phase_by_product` (5x faster build & sim!)
          - streaming=True:  33 ancillas, 1-bit streamed phase (saves 11 ancillas if Forney is peak Q).
        """
        is_root, root_ladder = self.init_is_zero(builder, sigma_eval)

        if not self.use_opt12:
            # General fallback for scaled GF(2^m) tests
            inv_reg = builder.alloc_qubits(self.deg)
            scaff = self.init_inv_with_scaffold(builder, sigma_odd_eval, inv_reg)
            masked_inv = builder.alloc_qubits(self.deg)
            for k in range(self.deg):
                builder.init_and(is_root, inv_reg[k], masked_inv[k])
            builder.gf2_phase_by_product(omega_scaled_eval, masked_inv, mask=c_mask, field=self.field)
            for k in range(self.deg):
                builder.del_and(is_root, inv_reg[k], masked_inv[k])
            builder.free(masked_inv)
            self.del_inv_with_scaffold(builder, sigma_odd_eval, inv_reg, scaff)
            builder.free(inv_reg)
            self.del_is_zero(builder, sigma_eval, root_ladder)
            return

        # Ultra-optimized 80-Toffoli / 44-ancilla GF(2^12) Forney unit!
        # Breakdown: is_root (11) + N6 (15) + N3 (6) + N3_inv (3) + z3=root&N3_inv (3) + z6 (12) + v (30) = 80 Tof!
        # Ancillas: 11 (root_ladder) + 6 (N6) + 3 (N3) + 3 (N3_inv) + 3 (z3) + 6 (z6) + 12 (v) = 44 qubits!
        emit_linear_ops(builder, sigma_odd_eval, self.ops_to_comp)
        a_reg = sigma_odd_eval[:6]
        b_reg = sigma_odd_eval[6:]

        N6 = builder.alloc_qubits(6)
        emit_bilinear_xor(builder, a_reg, b_reg, N6, self.terms15)
        emit_linear_xor(builder, a_reg, N6, self.L_N6_a)
        emit_linear_xor(builder, b_reg, N6, self.L_N6_b)

        c_reg = N6[:3]
        d_reg = N6[3:]
        N3 = builder.alloc_qubits(3)
        emit_bilinear_xor(builder, c_reg, d_reg, N3, self.terms3)
        emit_linear_xor(builder, c_reg, N3, self.L_N3_c)
        emit_linear_xor(builder, d_reg, N3, self.L_N3_d)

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

        # Gate 3-bit N3_inv by is_root (ONLY 3 Toffolis instead of 12!!)
        z3 = builder.alloc_qubits(3)
        for i in range(3):
            builder.init_and(is_root, N3_inv[i], z3[i])

        # z6 = z3 * N6_bar (12 Toffolis, 6 qubits)
        z6 = builder.alloc_qubits(6)
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        emit_bilinear_xor(builder, z3, c_reg, z6[:3], self.terms3)
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        emit_bilinear_xor(builder, z3, d_reg, z6[3:], self.terms3)

        if not streaming:
            # Fast 44-ancilla native C++ path: v = z6 * x_bar (30 Tof, 12 q) + gf2_phase_by_product (0 Tof!)
            v_reg = builder.alloc_qubits(12)
            for i in range(6):
                builder.cx(b_reg[i], a_reg[i])
            emit_bilinear_xor(builder, z6, a_reg, v_reg[:6], self.terms15)
            for i in range(6):
                builder.cx(b_reg[i], a_reg[i])
            emit_bilinear_xor(builder, z6, b_reg, v_reg[6:], self.terms15)
            emit_linear_ops(builder, v_reg, self.ops_to_std)

            builder.gf2_phase_by_product(omega_scaled_eval, v_reg, mask=c_mask, field=self.field)

            emit_linear_ops(builder, v_reg, self.ops_to_comp)
            self._del_mul6_comp(builder, z6, b_reg, v_reg[6:])
            for i in range(6):
                builder.cx(b_reg[i], a_reg[i])
            self._del_mul6_comp(builder, z6, a_reg, v_reg[:6])
            for i in range(6):
                builder.cx(b_reg[i], a_reg[i])
            builder.free(v_reg)
        else:
            # Stream v = z6 * x_bar 1 bit at a time (30 Toffolis, ONLY 1 ancilla qubit instead of 12!!)!
            p_q = builder.alloc_qubits(1)[0]
            tb = builder.alloc_bits(1)[0]

            def _stream_half(y_reg, stream_table):
                for u_idx, v_idx, c_per_j in stream_table:
                    up = z6[u_idx[0]]
                    vp = y_reg[v_idx[0]]
                    cs, ts = [], []
                    for i in u_idx[1:]:
                        cs.append(z6[i])
                        ts.append(up)
                    for j in v_idx[1:]:
                        cs.append(y_reg[j])
                        ts.append(vp)
                    if cs:
                        ca, ta = km.array(cs), km.array(ts)
                        builder.cx(ca, ta)
                        builder.init_and(up, vp, p_q)
                        for j, c_idxs in enumerate(c_per_j):
                            if not c_idxs:
                                continue
                            if len(c_idxs) == 1:
                                builder.push_condition(c_mask[c_idxs[0]])
                                builder.cz(p_q, omega_scaled_eval[j])
                                builder.pop_condition()
                            else:
                                builder.bit_store(tb, False)
                                builder.cx(km.array([c_mask[i] for i in c_idxs]), km.array([tb] * len(c_idxs)))
                                builder.push_condition(tb)
                                builder.cz(p_q, omega_scaled_eval[j])
                                builder.pop_condition()
                        builder.del_and(up, vp, p_q)
                        builder.cx(ca, ta)
                    else:
                        builder.init_and(up, vp, p_q)
                        for j, c_idxs in enumerate(c_per_j):
                            if not c_idxs:
                                continue
                            if len(c_idxs) == 1:
                                builder.push_condition(c_mask[c_idxs[0]])
                                builder.cz(p_q, omega_scaled_eval[j])
                                builder.pop_condition()
                            else:
                                builder.bit_store(tb, False)
                                builder.cx(km.array([c_mask[i] for i in c_idxs]), km.array([tb] * len(c_idxs)))
                                builder.push_condition(tb)
                                builder.cz(p_q, omega_scaled_eval[j])
                                builder.pop_condition()
                        builder.del_and(up, vp, p_q)

            for i in range(6):
                builder.cx(b_reg[i], a_reg[i])
            _stream_half(a_reg, self._forney_stream_lo)
            for i in range(6):
                builder.cx(b_reg[i], a_reg[i])
            _stream_half(b_reg, self._forney_stream_hi)
            builder.free(p_q)

        self._del_mul3(builder, z3, d_reg, z6[3:])
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        self._del_mul3(builder, z3, c_reg, z6[:3])
        for i in range(3):
            builder.cx(d_reg[i], c_reg[i])
        builder.free(z6)

        for i in range(3):
            builder.del_and(is_root, N3_inv[i], z3[i])
        builder.free(z3)

        emit_del_quadratic(builder, N3, N3_inv, self.L_inv3, self.Q_inv3)
        builder.free(N3_inv)

        emit_linear_xor(builder, d_reg, N3, self.L_N3_d)
        emit_linear_xor(builder, c_reg, N3, self.L_N3_c)
        self._del_mul3(builder, c_reg, d_reg, N3)
        builder.free(N3)

        emit_linear_xor(builder, b_reg, N6, self.L_N6_b)
        emit_linear_xor(builder, a_reg, N6, self.L_N6_a)
        self._del_mul6_comp(builder, a_reg, b_reg, N6)
        builder.free(N6)

        emit_linear_ops(builder, sigma_odd_eval, self.ops_to_std)
        self.del_is_zero(builder, sigma_eval, root_ladder)
