# SPDX-License-Identifier: Apache-2.0
"""DQI S3 scalar II — neon_leaf: Exact algebraic & gate-level study of replacing
the innermost 1..3 quadratic S3 levels (i=7,6,5; n=3,5,7) on the true #76 port.

Clean-room Apache-2.0 implementation. Read-only inputs strictly under ../../ and
../../../dqi_astra76_grandfusion_q889/. Writes only receipt.json and handoff.json
inside this folder using Path.write_text with deterministic, timing-free JSON.

Run ONLY from neon_leaf via: python -I -B ..\\guard.py check.py
"""
from __future__ import annotations

import ast
from collections import Counter
import csv
from functools import cache
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import numpy as np

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
LAB = ROUND.parent
ARCHIVE76 = LAB.parent / "dqi_astra76_grandfusion_q889"

PIN_BRIDGE = "1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d"
PIN_POLARIZED = "e254d08b6073311f1f0cb9a9c6d7aeb2c58c8ea308ff51bd9b3145face380ab2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_u16(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype="<u2").tobytes()).hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_module(name: str, path: Path, pin: str):
    got = sha256_file(path)
    assert got == pin, f"SHA mismatch on {path}: {got} != {pin}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Load pinned clean-room #76 word-replay + bit-plane gate simulator from R30 neon_bridge
B76 = load_module("neon_bridge_r30", LAB / "free_width_arch_30" / "neon_bridge" / "check.py", PIN_BRIDGE)

Z = np.uint16
I32 = np.int32
mul = B76.mul
smul = B76.smul
sinv = B76.sinv
sdiv = B76.sdiv
SQ = B76.SQ
SQRT = B76.SQRT
INV = B76.INV
EXP = B76.EXP
LOG = B76.LOG

# #76 certified public converter places (from RESULTS.json & source76/chart63.py)
PLACES_76 = (3092, 4045, 4033, 3890, 2089, 3639, 3133, 2502)


# =============================================================================
# 1. Exact GF(2^12)[X] vectorized polynomial & CRT utilities
# =============================================================================
def poly_mul_s(a: list[int], b: list[int]) -> list[int]:
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i + j] ^= smul(x, y)
    return out


def poly_add_s(a: list[int], b: list[int]) -> list[int]:
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(len(a)):
        out[i] ^= a[i]
    for i in range(len(b)):
        out[i] ^= b[i]
    return out


def poly_trim_s(a: list[int]) -> list[int]:
    a = list(a)
    while a and a[-1] == 0:
        a.pop()
    return a


def poly_divmod_s(a: list[int], b: list[int]) -> tuple[list[int], list[int]]:
    b = poly_trim_s(b)
    assert b
    r = list(a)
    db = len(b) - 1
    if len(r) < len(b):
        return [], poly_trim_s(r)
    q = [0] * (len(r) - db)
    ib = sinv(b[-1])
    for i in range(len(q) - 1, -1, -1):
        c = smul(r[i + db], ib)
        q[i] = c
        if c:
            for j in range(len(b)):
                r[i + j] ^= smul(c, b[j])
    return poly_trim_s(q), poly_trim_s(r)


@cache
def quad_mod_mats(deg_max: int, delta: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (c0, c1) of length deg_max+1 such that X^k mod (X^2+X+delta) = c0[k] + c1[k]*X."""
    c0 = np.zeros(deg_max + 1, dtype=I32)
    c1 = np.zeros(deg_max + 1, dtype=I32)
    r0, r1 = 1, 0
    for k in range(deg_max + 1):
        c0[k] = r0
        c1[k] = r1
        # multiply (r0 + r1 X) by X mod (X^2 + X + delta): r0*X + r1*(X + delta)
        r0, r1 = smul(delta, r1), r0 ^ r1
    return c0, c1


def vec_mod_quad(P: np.ndarray, delta: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized P(X) mod (X^2 + X + delta) for P of shape (deg+1, B)."""
    c0, c1 = quad_mod_mats(P.shape[0] - 1, delta)
    B = P.shape[1]
    r0 = np.zeros(B, dtype=I32)
    r1 = np.zeros(B, dtype=I32)
    for k in range(P.shape[0]):
        if c0[k]:
            r0 ^= mul(int(c0[k]), P[k])
        if c1[k]:
            r1 ^= mul(int(c1[k]), P[k])
    return r0, r1


def vec_qmul(u: tuple[np.ndarray, np.ndarray], v: tuple[np.ndarray, np.ndarray], delta: int):
    u0, u1 = u
    v0, v1 = v
    p00 = mul(u0, v0)
    p11 = mul(u1, v1)
    return (p00 ^ mul(delta, p11), mul(u0 ^ u1, v0 ^ v1) ^ p00)


def vec_qdiv(u: tuple[np.ndarray, np.ndarray], v: tuple[np.ndarray, np.ndarray], delta: int):
    v0, v1 = v
    den = SQ[v0] ^ mul(v0, v1) ^ mul(delta, SQ[v1])
    inv_den = INV[den]
    # conj(v) = (v0 + v1, v1)
    q0, q1 = vec_qmul(u, (v0 ^ v1, v1), delta)
    return (mul(q0, inv_den), mul(q1, inv_den)), den == 0


def vec_divexact_quad(P: np.ndarray, delta: int) -> np.ndarray:
    """Exact quotient P(X) / (X^2 + X + delta) assuming remainder == 0. P shape (deg+1, B)."""
    m = P.shape[0]
    assert m >= 2
    out = np.zeros((m - 2, P.shape[1]), dtype=I32)
    rem = P.copy()
    for k in range(m - 3, -1, -1):
        c = rem[k + 2]
        out[k] = c
        rem[k + 1] ^= c
        rem[k] ^= mul(delta, c)
    assert not rem[0].any() and not rem[1].any()
    return out


def vec_poly_mul_lin(poly: np.ndarray, lin: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Multiply poly (len m, B) by lin[0] + lin[1]*X -> shape (m+1, B)."""
    m, B = poly.shape
    out = np.zeros((m + 1, B), dtype=I32)
    out[:m] ^= mul(poly, lin[0][None, :])
    out[1:] ^= mul(poly, lin[1][None, :])
    return out


@cache
def inner_P_poly(L: int) -> tuple[int, ...]:
    """Monic product P_in(X) = prod_{j=8-L..7} (X^2 + X + d_j) of degree 2L."""
    p = [1]
    for d in PLACES_76[8 - L:]:
        p = poly_mul_s(p, [d, 1, 1])
    assert len(p) == 2 * L + 1 and p[-1] == 1
    return tuple(p)


@cache
def inner_crt_matrices(L: int):
    """Exact public linear maps for inner L levels (P_in of degree 2L):
    - mat_w_to_T: (2L x 2L) unit upper-triangular matrix mapping w_hat -> T = floor(P_in * w_hat / X^(2L))
    - vec_w_to_gamma: length 2L vector for gamma = [X^(2L-1)](P_in * w_hat)
    - mat_T_to_crt: (2L x 2L) CRT evaluation matrix T -> [T mod Q_{8-L}, ..., T mod Q_7]
    - mat_crt_to_T: inverse of mat_T_to_crt
    - mat_w_to_crt: composed 2L x 2L public linear map w_hat -> CRT residues (0 T-gates!)
    - mat_b_to_sig_coeff: (2L x (2L+1)) public linear map such that
      sigma_in = [X^(2L-1)](b * T mod P_in) = sum_{r=0}^{2L-1} (M_sig @ b)[r] * T_crt[r]
    """
    P = inner_P_poly(L)
    degP = 2 * L
    # T_k = sum_{j=k}^{2L-1} P[2L + k - j] * w_hat[j]
    mat_w_to_T = np.zeros((degP, degP), dtype=I32)
    for k in range(degP):
        for j in range(k, degP):
            mat_w_to_T[k, j] = P[degP + k - j]
    # gamma = [X^(2L-1)](P * w_hat) = sum_{j=0}^{2L-1} P[2L - 1 - j] * w_hat[j]
    vec_w_to_gamma = np.array([P[degP - 1 - j] for j in range(degP)], dtype=I32)

    # T -> CRT residues (T mod Q_j for j = 8-L..7)
    mat_T_to_crt = np.zeros((degP, degP), dtype=I32)
    for idx, d in enumerate(PLACES_76[8 - L:]):
        c0, c1 = quad_mod_mats(degP - 1, d)
        mat_T_to_crt[2 * idx, :] = c0
        mat_T_to_crt[2 * idx + 1, :] = c1

    def gf_mat_inv(M: np.ndarray) -> np.ndarray:
        n = M.shape[0]
        A = M.copy()
        invM = np.eye(n, dtype=I32)
        for i in range(n):
            piv = next(r for r in range(i, n) if A[r, i])
            if piv != i:
                A[[i, piv]] = A[[piv, i]]
                invM[[i, piv]] = invM[[piv, i]]
            sc = sinv(int(A[i, i]))
            if sc != 1:
                A[i] = mul(A[i], sc)
                invM[i] = mul(invM[i], sc)
            for r in range(n):
                if r != i and A[r, i]:
                    f = int(A[r, i])
                    A[r] ^= mul(A[i], f)
                    invM[r] ^= mul(invM[i], f)
        return invM

    def gf_mat_mul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        out = np.zeros((A.shape[0], B.shape[1]), dtype=I32)
        for i in range(A.shape[0]):
            for k in range(A.shape[1]):
                if A[i, k]:
                    out[i] ^= mul(int(A[i, k]), B[k])
        return out

    mat_crt_to_T = gf_mat_inv(mat_T_to_crt)
    mat_T_to_w = gf_mat_inv(mat_w_to_T)
    mat_w_to_crt = gf_mat_mul(mat_T_to_crt, mat_w_to_T)
    mat_crt_to_w = gf_mat_inv(mat_w_to_crt)

    # Bilinear form for sigma_in = [X^(2L-1)](b * T mod P_in) in CRT basis of T:
    # For each place j, e_j(X) is CRT idempotent; [X^(2L-1)](e_j * (beta_j * T_j mod Q_j))
    # = alpha_{j,0} * (beta_j * T_j)_0 + alpha_{j,1} * (beta_j * T_j)_1
    mat_b_to_sig = np.zeros((degP, degP + 1), dtype=I32)
    for idx, d in enumerate(PLACES_76[8 - L:]):
        # Top row of mat_crt_to_T gives [X^(2L-1)] of CRT reconstruction!
        a0 = int(mat_crt_to_T[degP - 1, 2 * idx])
        a1 = int(mat_crt_to_T[degP - 1, 2 * idx + 1])
        c0, c1 = quad_mod_mats(degP, d)
        # (b0 + b1 X)(t0 + t1 X) mod (X^2 + X + d) = (b0 t0 + d b1 t1) + (b0 t1 + b1 t0 + b1 t1) X
        # coeff of t0: a0*b0 + a1*b1
        # coeff of t1: a0*d*b1 + a1*(b0 + b1) = a1*b0 + (a0*d ^ a1)*b1
        for m in range(degP + 1):
            b0m, b1m = int(c0[m]), int(c1[m])
            mat_b_to_sig[2 * idx, m] = smul(a0, b0m) ^ smul(a1, b1m)
            mat_b_to_sig[2 * idx + 1, m] = smul(a1, b0m) ^ smul(smul(a0, d) ^ a1, b1m)

    # Verify bilinear sigma_in form on every basis pair (X^m, X^r)
    for m in range(degP + 1):
        b_poly = [0] * m + [1]
        for r in range(degP):
            t_poly = [0] * r + [1]
            _, rem_bt = poly_divmod_s(poly_mul_s(b_poly, t_poly), list(P))
            want = rem_bt[degP - 1] if len(rem_bt) >= degP else 0
            got = 0
            for j in range(degP):
                got ^= smul(int(mat_b_to_sig[j, m]), int(mat_T_to_crt[j, r]))
            assert got == want, (L, m, r, got, want)

    return dict(
        P=P,
        mat_w_to_T=mat_w_to_T,
        mat_T_to_w=mat_T_to_w,
        vec_w_to_gamma=vec_w_to_gamma,
        mat_T_to_crt=mat_T_to_crt,
        mat_crt_to_T=mat_crt_to_T,
        mat_w_to_crt=mat_w_to_crt,
        mat_crt_to_w=mat_crt_to_w,
        mat_b_to_sig=mat_b_to_sig,
    )


def apply_gf_mat(M: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Apply public GF(4096) matrix M (R x C) to X (C x B) -> (R x B)."""
    out = np.zeros((M.shape[0], X.shape[1]), dtype=I32)
    for i in range(M.shape[0]):
        row = M[i]
        nz = np.flatnonzero(row)
        if len(nz):
            out[i] = np.bitwise_xor.reduce(mul(row[nz, None], X[nz]), axis=0)
    return out


# =============================================================================
# 2. Exact #76 Converter Word Reference (fwalk + centre + outer linkage + K)
# =============================================================================
def run_76_converter_reference(D_in: np.ndarray, N_in: np.ndarray):
    """Exact word-level replay of #76 finish_map (emit_finish_member + emit_fusion + compact_finish).
    Returns full per-level states (A, B, Y0, Y1), frames, CRT residues, taus, and K,
    plus exact quadratic pivot failure masks at every level i=0..7.
    """
    B = D_in.shape[1]
    A0 = SQRT[D_in[1::2]]      # deg 17 (18 words)
    Aev = SQRT[D_in[0::2]]     # deg 17 (18 words)
    assert A0[17].all()
    qt = mul(Aev[17], INV[A0[17]])
    B0 = Aev[:17] ^ mul(qt[None, :], A0[:17])  # deg <= 16 (17 words)
    U0 = SQRT[N_in[0::2]]      # 18 words (last is H_raw)
    V0 = SQRT[N_in[1::2]]      # 17 words
    H = mul(U0[17], INV[A0[17]])
    Y = [U0[:17] ^ mul(H[None, :], A0[:17]), V0.copy()]

    level_states = {}  # i -> (A_i, B_i, Y0_i, Y1_i)
    frames = []
    quad_zero_b = []
    quad_zero_c = []
    a = A0.copy()
    b = B0.copy()
    y = [Y[0].copy(), Y[1].copy()]
    for i in range(8):
        d = PLACES_76[i]
        level_states[i] = (a.copy(), b.copy(), y[0].copy(), y[1].copy())
        ra = vec_mod_quad(a, d)
        rb = vec_mod_quad(b, d)
        r, zb = vec_qdiv(ra, rb, d)
        quad_zero_b.append(zb)
        assert not zb.any(), f"Unexpected #76 quadratic pivot [b]_Q{i}=0 on {int(zb.sum())} rows"
        c = vec_divexact_quad(a ^ vec_poly_mul_lin(b, r), d)
        rc = vec_mod_quad(c, d)
        q, zc = vec_qdiv(rb, rc, d)
        quad_zero_c.append(zc)
        assert not zc.any(), f"Unexpected #76 quadratic pivot [c]_Q{i}=0 on {int(zc.sum())} rows"
        e = vec_divexact_quad(b ^ vec_poly_mul_lin(c, q), d)
        hs = []
        y_next = []
        for yk in y:
            ry = vec_mod_quad(yk, d)
            hk, _ = vec_qdiv(ry, rc, d)
            hs.append(hk)
            y_next.append(vec_divexact_quad(yk ^ vec_poly_mul_lin(c, hk), d))
        frames.append((a, b, r, q, c, e, d, hs))
        a, b, y = c, e, y_next

    assert b.shape[0] == 1 and b[0].all()
    # Exact #76 centre (held_phase_splice depth=8):
    tau = [mul(y[0][0], INV[b[0]]), mul(y[1][0], INV[b[0]])]
    sig = [np.zeros(B, dtype=I32), np.zeros(B, dtype=I32)]
    hp = [[None, None] for _ in range(8)]
    boundary_tau_sig = {}  # s0 -> (tau_in[0..1], sig_in[0..1]) BEFORE outer frames s0-1..0
    for i in range(7, -1, -1):
        _, _, r, q, _, _, _, hs = frames[i]
        for k in range(2):
            p0 = hs[k][0] ^ mul(q[0], tau[k])
            p1 = hs[k][1] ^ mul(q[1], tau[k])
            hp[i][k] = (p0, p1)
            sig[k] = sig[k] ^ p1
            tau[k] = tau[k] ^ mul(r[1], sig[k])
        if i in (7, 6, 5):
            boundary_tau_sig[i] = ([tau[0].copy(), tau[1].copy()], [sig[0].copy(), sig[1].copy()])

    # Exact #76 cross-interpolation + upper division (direct_cross + source_to_payloads):
    # T_i = (P_{i+1..7} * hp_i + q_i * sum_{j>i} L_{i,j} (c_j * T_j)) / b_i mod Q_i
    T_crt = [[None, None] for _ in range(8)]
    for i in range(7, -1, -1):
        _, b_i, _, q_i, c_i, _, d_i, _ = frames[i]
        rb_i = vec_mod_quad(b_i, d_i)
        if i == 7:
            for k in range(2):
                T_crt[7][k], _ = vec_qdiv(hp[7][k], rb_i, d_i)
        else:
            L_sub = 7 - i
            P_tail = list(inner_P_poly(L_sub))
            pt0, pt1 = vec_mod_quad(np.array(P_tail, dtype=I32)[:, None], d_i)
            pt = (int(pt0[0]), int(pt1[0]))
            # Compute sum_{j=i+1..7} L_{i,j}(c_j * T_j mod Q_j) mod Q_i using CRT reconstruction
            crt_tbl = inner_crt_matrices(L_sub)
            for k in range(2):
                # Reconstruct Z_poly = (c_i * T_tail) mod P_tail of deg < 2*L_sub
                c_mod_crt = np.zeros((2 * L_sub, B), dtype=I32)
                for idx_j, j in enumerate(range(i + 1, 8)):
                    dj = PLACES_76[j]
                    cj = vec_mod_quad(c_i, dj)
                    prod_j = vec_qmul(cj, T_crt[j][k], dj)
                    c_mod_crt[2 * idx_j] = prod_j[0]
                    c_mod_crt[2 * idx_j + 1] = prod_j[1]
                Z_poly = apply_gf_mat(crt_tbl["mat_crt_to_T"], c_mod_crt)
                Z_mod_i = vec_mod_quad(Z_poly, d_i)
                # num = pt * hp[i][k] + q_i * Z_mod_i mod Q_i
                s0 = mul(pt[0], hp[i][k][0]) ^ mul(smul(d_i, pt[1]), hp[i][k][1])
                s1 = mul(pt[0], hp[i][k][1]) ^ mul(pt[1], hp[i][k][0] ^ hp[i][k][1])
                qz = vec_qmul(q_i, Z_mod_i, d_i)
                T_crt[i][k], _ = vec_qdiv((s0 ^ qz[0], s1 ^ qz[1]), rb_i, d_i)

    return dict(
        A0=A0,
        B0=B0,
        qt=qt,
        H=H,
        level_states=level_states,
        frames=frames,
        hp=hp,
        T_crt=T_crt,
        tau_out=tau,
        sig_out=sig,
        boundary_tau_sig=boundary_tau_sig,
    )


def finish_K_from_T_tau(A0, B0, qt, H, T_crt, tau_out):
    """Exact #76 final_cells + scan_chart interpolation -> K (35 words) and verify D'*K = M*N mod D."""
    B = A0.shape[1]
    Aev = B0 ^ mul(qt[None, :], A0[:17])
    Aev_full = np.vstack([Aev, mul(qt, A0[17])[None, :]])
    crt8 = inner_crt_matrices(8)
    P8 = np.array(crt8["P"], dtype=I32)  # deg 16 (17 words)
    ep_crt = np.zeros((16, B), dtype=I32)
    op_crt = np.zeros((16, B), dtype=I32)
    tv_crt = np.zeros((16, B), dtype=I32)
    for j in range(8):
        d = PLACES_76[j]
        aj = vec_mod_quad(A0, d)
        bj = vec_mod_quad(Aev_full, d)
        xi = T_crt[j][0]
        eta = T_crt[j][1]
        vb = vec_qmul(aj, eta, d)
        tv_crt[2 * j], tv_crt[2 * j + 1] = vb
        # X * vb mod (X^2 + X + d) = (d * vb1, vb0 + vb1)
        xvb = (mul(d, vb[1]), vb[0] ^ vb[1])
        bxi = vec_qmul(bj, xi, d)
        ep_crt[2 * j], ep_crt[2 * j + 1] = bxi[0] ^ xvb[0], bxi[1] ^ xvb[1]
        axi = vec_qmul(aj, xi, d)
        beta = vec_qmul(bj, eta, d)
        op_crt[2 * j], op_crt[2 * j + 1] = axi[0] ^ beta[0], axi[1] ^ beta[1]
    E_low = apply_gf_mat(crt8["mat_crt_to_T"], ep_crt)  # 16 words
    O_low = apply_gf_mat(crt8["mat_crt_to_T"], op_crt)  # 16 words
    Tv = apply_gf_mat(crt8["mat_crt_to_T"], tv_crt)     # 16 words
    c_e0 = H ^ mul(qt, tau_out[0]) ^ Tv[15]
    c_e1 = tau_out[1]
    c_o0 = tau_out[0] ^ mul(qt, tau_out[1])
    E = np.zeros((18, B), dtype=I32)
    E[:16] = E_low
    E[:17] ^= mul(P8[:, None], c_e0[None, :])
    E[1:18] ^= mul(P8[:, None], c_e1[None, :])
    O = np.zeros((17, B), dtype=I32)
    O[:16] = O_low
    O[:17] ^= mul(P8[:, None], c_o0[None, :])
    K = np.zeros((35, B), dtype=I32)
    K[0::2] = SQ[E]
    K[1::2] = SQ[O]
    return K


def verify_DK_eq_MN_mod_D(D: np.ndarray, N: np.ndarray, K: np.ndarray):
    """Exact polynomial check (D'*K + P8^2 * N) mod D == 0 across all B lanes."""
    B = D.shape[1]
    P8 = list(inner_P_poly(8))
    P8_sq = [0] * (2 * len(P8) - 1)
    for i, c in enumerate(P8):
        P8_sq[2 * i] = smul(c, c)
    # D' = D[1::2] at even powers (deg 34)
    # Compute num = D'*K + P8^2 * N (deg <= 68 -> 69 words)
    num = np.zeros((69, B), dtype=I32)
    for i in range(18):
        di = D[2 * i + 1]
        for j in range(35):
            num[2 * i + j] ^= mul(di, K[j])
    for i, p_c in enumerate(P8_sq):
        if p_c:
            num[i:i + 35] ^= mul(p_c, N)
    # Reduce num mod D (deg 35, D[35] != 0)
    inv_d35 = INV[D[35]]
    for i in range(68, 34, -1):
        q = mul(num[i], inv_d35)
        num[i - 35:i + 1] ^= mul(D, q[None, :])
    assert not num[:35].any()


# =============================================================================
# 3. Universal P-to-X^(2L) Bridge Theorem & Exact Scalar Solvers (Word-Level)
# =============================================================================
def build_tilde_B_matrix_scalar(a: list[int], b: list[int], L: int) -> np.ndarray:
    """Build exact (2L+1)x(2L+1) normalized Bezoutian matrix tilde_B_n(a, b) for a single instance.
    Maps (w_hat_0, ..., w_hat_{2L-1}, tau_tilde) -> y = b*tau_tilde + a*floor(b*w/X^2L) + b*floor(a*w/X^2L).
    Invertible for ALL coprime (a, b) with max(deg a, 1+deg b) == 2L+1 (even a_{2L+1}=0 or Q_j | b!).
    """
    n = 2 * L + 1
    degP = 2 * L
    M = np.zeros((n, n), dtype=I32)
    # Columns 0..2L-1: w_hat = X^j
    for j in range(degP):
        # floor(b * X^j / X^(2L)) has coeff k -> b[2L + k - j]
        qb = [b[degP + k - j] if 0 <= degP + k - j < n else 0 for k in range(degP)]
        qa = [a[degP + k - j] if 0 <= degP + k - j <= n else 0 for k in range(n)]
        col = poly_add_s(poly_mul_s(a, qb), poly_mul_s(b, qa))
        assert len(poly_trim_s(col)) <= n
        for i in range(min(n, len(col))):
            M[i, j] = col[i]
    # Last column (2L): b(X)
    for i in range(n):
        M[i, degP] = b[i]
    return M


def solve_gf_linear_single(M: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Exact Gaussian elimination over GF(4096) for M (n x n) and rhs (n x K)."""
    n = M.shape[0]
    A = M.copy()
    R = rhs.copy()
    for i in range(n):
        piv = next((r for r in range(i, n) if A[r, i]), None)
        assert piv is not None, "Singular tilde_B_n matrix!"
        if piv != i:
            A[[i, piv]] = A[[piv, i]]
            R[[i, piv]] = R[[piv, i]]
        sc = sinv(int(A[i, i]))
        if sc != 1:
            A[i] = mul(A[i], sc)
            R[i] = mul(R[i], sc)
        for r in range(n):
            if r != i and A[r, i]:
                f = int(A[r, i])
                A[r] ^= mul(A[i], f)
                R[r] ^= mul(R[i], f)
    return R


def bridge_packet_from_w_tau(a: np.ndarray, b: np.ndarray, w_hat: np.ndarray, tau_tilde: np.ndarray, L: int):
    """Apply Universal P-to-X^(2L) Bridge Theorem (vectorized across B lanes):
    Returns (T_crt [2L x B], tau_in [B], sigma_in [B])."""
    tbl = inner_crt_matrices(L)
    degP = 2 * L
    T_crt = apply_gf_mat(tbl["mat_w_to_crt"], w_hat)
    gamma = np.zeros(w_hat.shape[1], dtype=I32)
    for j in range(degP):
        c = int(tbl["vec_w_to_gamma"][j])
        if c:
            gamma ^= mul(c, w_hat[j])
    tau_in = tau_tilde ^ mul(a[degP + 1], gamma)
    # sigma_in = [X^(2L-1)](b * w_hat) + b_{2L} * gamma
    sig_in = mul(b[degP], gamma)
    for j in range(degP):
        sig_in ^= mul(b[j], w_hat[degP - 1 - j])
    return T_crt, tau_in, sig_in


def verify_master_and_bridge_batch(a: np.ndarray, b: np.ndarray, Y0: np.ndarray, Y1: np.ndarray,
                                   T_crt_ref: list, tau_in_ref: list, sig_in_ref: list, L: int):
    """Verify Master Polynomial Identity, top-coeff law, and Universal P-to-X^(2L) Bridge on batch."""
    B = a.shape[1]
    degP = 2 * L
    tbl = inner_crt_matrices(L)
    P_arr = np.array(tbl["P"], dtype=I32)
    for k, (yk, tau_r, sig_r) in enumerate(((Y0, tau_in_ref[0], sig_in_ref[0]),
                                            (Y1, tau_in_ref[1], sig_in_ref[1]))):
        # 1) Top-coefficient conservation law: a_{2L+1}*sigma_in + b_{2L}*tau_in == y_{2L}
        assert np.array_equal(mul(a[degP + 1], sig_r) ^ mul(b[degP], tau_r), yk[degP])
        # 2) Reconstruct T_crt (2L x B) from ref and invert public linear map -> w_hat, tau_tilde
        T_crt = np.zeros((degP, B), dtype=I32)
        for idx in range(L):
            T_crt[2 * idx] = T_crt_ref[8 - L + idx][k][0]
            T_crt[2 * idx + 1] = T_crt_ref[8 - L + idx][k][1]
        w_hat = apply_gf_mat(tbl["mat_crt_to_w"], T_crt)
        gamma = np.zeros(B, dtype=I32)
        for j in range(degP):
            c = int(tbl["vec_w_to_gamma"][j])
            if c:
                gamma ^= mul(c, w_hat[j])
        tau_tilde = tau_r ^ mul(a[degP + 1], gamma)
        # 3) Verify sigma_in via BOTH formulas:
        #    (a) bilinear CRT formula sum (M_sig @ b)_r * T_crt[r]
        b_sig = apply_gf_mat(tbl["mat_b_to_sig"], b)
        sig_crt = np.bitwise_xor.reduce(mul(b_sig, T_crt), axis=0)
        assert np.array_equal(sig_crt, sig_r)
        #    (b) X^(2L) bridge formula [X^(2L-1)](b * w_hat) + b_{2L}*gamma
        sig_br = mul(b[degP], gamma)
        for j in range(degP):
            sig_br ^= mul(b[j], w_hat[degP - 1 - j])
        assert np.array_equal(sig_br, sig_r)
        # 4) Verify Master Polynomial Equation:
        #    tilde_B_n(a, b) * (w_hat, tau_tilde) == yk on ALL 2L+1 coefficients!
        #    Compute y_rec = b*tau_tilde + a*floor(b*w_hat/X^2L) + b*floor(a*w_hat/X^2L)
        bw_hi = np.zeros((degP, B), dtype=I32)
        aw_hi = np.zeros((degP + 1, B), dtype=I32)
        for i in range(degP + 1):
            for j in range(degP):
                if i + j >= degP:
                    bw_hi[i + j - degP] ^= mul(b[i], w_hat[j])
        for i in range(degP + 2):
            for j in range(degP):
                if i + j >= degP:
                    aw_hi[i + j - degP] ^= mul(a[i], w_hat[j])
        y_rec = mul(b, tau_tilde[None, :])
        for i in range(degP + 2):
            for j in range(degP):
                if i + j <= degP:
                    y_rec[i + j] ^= mul(a[i], bw_hi[j])
        for i in range(degP + 1):
            for j in range(degP + 1):
                if i + j <= degP:
                    y_rec[i + j] ^= mul(b[i], aw_hi[j])
        assert np.array_equal(y_rec, yk)
        # 5) Also verify P*yk == a*U + b*(V + P*tau_r) directly on ALL 4L+1 coefficients!
        T_poly = apply_gf_mat(tbl["mat_crt_to_T"], T_crt)
        # Compute U = b*T mod P, V = a*T mod P via CRT
        U_crt = np.zeros((degP, B), dtype=I32)
        V_crt = np.zeros((degP, B), dtype=I32)
        for idx in range(L):
            dj = PLACES_76[8 - L + idx]
            bj = vec_mod_quad(b, dj)
            aj = vec_mod_quad(a, dj)
            tj = (T_crt[2 * idx], T_crt[2 * idx + 1])
            U_crt[2 * idx], U_crt[2 * idx + 1] = vec_qmul(bj, tj, dj)
            V_crt[2 * idx], V_crt[2 * idx + 1] = vec_qmul(aj, tj, dj)
        U_poly = apply_gf_mat(tbl["mat_crt_to_T"], U_crt)
        V_poly = apply_gf_mat(tbl["mat_crt_to_T"], V_crt)
        assert np.array_equal(U_poly[degP - 1], sig_r)
        V_tilde = np.zeros((degP + 1, B), dtype=I32)
        V_tilde[:degP] = V_poly
        V_tilde ^= mul(P_arr[:, None], tau_r[None, :])
        lhs = np.zeros((4 * L + 1, B), dtype=I32)
        for i in range(degP + 1):
            if P_arr[i]:
                lhs[i:i + degP + 1] ^= mul(int(P_arr[i]), yk)
        rhs = np.zeros((4 * L + 1, B), dtype=I32)
        for i in range(degP + 2):
            for j in range(degP):
                rhs[i + j] ^= mul(a[i], U_poly[j])
        for i in range(degP + 1):
            for j in range(degP + 1):
                rhs[i + j] ^= mul(b[i], V_tilde[j])
        assert np.array_equal(lhs, rhs)


def solve_root_rho_L1_word(a: np.ndarray, b: np.ndarray, Y0: np.ndarray, Y1: np.ndarray):
    """Exact vectorized word-level Root-rho L=1 (n=3) solver on regular rows (b2!=0, r1!=0).
    Also returns exact zero masks for b2==0 and r1==0."""
    B = a.shape[1]
    z_b2 = b[2] == 0
    ib2 = INV[b[2]]
    q1 = mul(a[3], ib2)
    q0 = mul(a[2] ^ mul(q1, b[1]), ib2)
    r0 = a[0] ^ mul(q0, b[0])
    r1 = a[1] ^ mul(q0, b[1]) ^ mul(q1, b[0])
    z_r1 = (~z_b2) & (r1 == 0)
    reg = (~z_b2) & (~z_r1)
    # Solve regular lanes via Root-rho: rho = r0/r1, c = b(rho)
    ir1 = INV[r1]
    rho = mul(r0, ir1)
    c_val = b[0] ^ mul(b[1], rho) ^ mul(b[2], SQ[rho])
    assert c_val[reg].all(), "c = b(rho) cannot vanish for coprime (a, b)!"
    ic = INV[c_val]
    tbl = inner_crt_matrices(1)
    outs = []
    for yk in (Y0, Y1):
        f = mul(yk[2], ib2)
        yp0 = yk[0] ^ mul(f, b[0])
        yp1 = yk[1] ^ mul(f, b[1])
        ypp0 = yp0 ^ mul(rho, yp1)
        w1 = mul(mul(ypp0, ir1), ic)
        w0 = mul(mul(yp1, ir1), ib2) ^ mul(rho, w1)
        w_hat = np.vstack([w0, w1])
        T_crt = apply_gf_mat(tbl["mat_w_to_crt"], w_hat)
        b_sig = apply_gf_mat(tbl["mat_b_to_sig"], b)
        sig_in = mul(b_sig[0], T_crt[0]) ^ mul(b_sig[1], T_crt[1])
        tau_in = f ^ mul(q1, sig_in)
        outs.append((T_crt, tau_in, sig_in))
    # Also verify Resultant Involution B_2(b,r)^-1 on ALL b2 != 0 lanes (INCLUDING r1 == 0!)
    res21 = mul(b[2], SQ[r0]) ^ mul(mul(b[1], r0), r1) ^ mul(b[0], SQ[r1])
    assert res21[~z_b2].all()
    ires = INV[res21]
    s_top = mul(b[0], r1) ^ mul(b[1], r0)
    outs_inv = []
    for yk in (Y0, Y1):
        f = mul(yk[2], ib2)
        yp0 = yk[0] ^ mul(f, b[0])
        yp1 = yk[1] ^ mul(f, b[1])
        w1 = mul(mul(r1, yp0) ^ mul(r0, yp1), ires)
        w0 = mul(mul(r0, yp0) ^ mul(mul(s_top, ib2), yp1), ires)
        w_hat = np.vstack([w0, w1])
        T_crt = apply_gf_mat(tbl["mat_w_to_crt"], w_hat)
        b_sig = apply_gf_mat(tbl["mat_b_to_sig"], b)
        sig_in = mul(b_sig[0], T_crt[0]) ^ mul(b_sig[1], T_crt[1])
        tau_in = f ^ mul(q1, sig_in)
        outs_inv.append((T_crt, tau_in, sig_in))
    return dict(z_b2=z_b2, z_r1=z_r1, reg=reg, outs_rho=outs, outs_inv=outs_inv)


def solve_hybrid_scalar_c_L1_word(a: np.ndarray, b: np.ndarray, Y0: np.ndarray, Y1: np.ndarray):
    """Exact vectorized word-level Hybrid Scalar-c L=1 solver:
    Keeps r = [a]/[b] and c = (a + r*b)/Q_7, then replaces lower+leaf_div+centre_frame7
    with xi = c0/c1, d = b(xi), tau_leaf = y(xi)/d, h' = (y + b*tau_leaf)/c."""
    d7 = PLACES_76[7]
    ra = vec_mod_quad(a, d7)
    rb = vec_mod_quad(b, d7)
    r, zb = vec_qdiv(ra, rb, d7)
    assert not zb.any()
    c = vec_divexact_quad(a ^ vec_poly_mul_lin(b, r), d7)  # shape (2, B)
    z_c1 = c[1] == 0
    reg = ~z_c1
    ic1 = INV[c[1]]
    xi = mul(c[0], ic1)
    b_xi = b[0] ^ mul(b[1], xi) ^ mul(b[2], SQ[xi])
    assert b_xi[reg].all(), "b(xi) cannot vanish for coprime (b, c)!"
    ibxi = INV[b_xi]
    outs = []
    for yk in (Y0, Y1):
        y_xi = yk[0] ^ mul(yk[1], xi) ^ mul(yk[2], SQ[xi])
        tau_leaf = mul(y_xi, ibxi)
        hp1 = mul(yk[2] ^ mul(b[2], tau_leaf), ic1)
        hp0 = mul(yk[1] ^ mul(b[1], tau_leaf), ic1) ^ mul(xi, hp1)
        sig_in = hp1
        tau_in = tau_leaf ^ mul(r[1], sig_in)
        T7, _ = vec_qdiv((hp0, hp1), rb, d7)
        outs.append(((hp0, hp1), T7, tau_in, sig_in))
    return dict(z_c1=z_c1, reg=reg, c=c, r=r, outs=outs)


def solve_scalar_ldlt_word(a: np.ndarray, b: np.ndarray, Y0: np.ndarray, Y1: np.ndarray, L: int):
    """Exact vectorized regular-path Scalar LDL^T + Root-rho leaf for L in {1, 2, 3}.
    Also tracks exact zero-condition masks at EVERY scalar Euclidean step m = 2L+1..2."""
    n = 2 * L + 1
    degP = 2 * L
    B = a.shape[1]
    step_zeros = {}
    alive = np.ones(B, dtype=bool)
    # Top decoupling step m = n = 2L+1:
    z_top = b[degP] == 0
    step_zeros[f"m{n}_b{degP}_zero"] = z_top.copy()
    alive &= ~z_top
    ib = INV[b[degP]]
    q1_top = mul(a[n], ib)
    q0_top = mul(a[n - 1] ^ mul(q1_top, b[degP - 1]), ib)
    r_cur = a[:degP].copy()
    r_cur[1:] ^= mul(q1_top[None, :], b[:degP - 1])
    r_cur ^= mul(q0_top[None, :], b[:degP])
    f_top = [mul(Y0[degP], ib), mul(Y1[degP], ib)]
    yp = [Y0[:degP] ^ mul(f_top[0][None, :], b[:degP]),
          Y1[:degP] ^ mul(f_top[1][None, :], b[:degP])]

    # Recursive LDL^T descent on B_m(u, v) from m = 2L down to m = 2:
    u_cur = b.copy()  # deg 2L
    v_cur = r_cur     # deg <= 2L-1
    stack = []
    for m in range(degP, 2, -1):
        zm = alive & (v_cur[m - 1] == 0)
        step_zeros[f"m{m}_v{m-1}_zero"] = zm.copy()
        alive &= ~zm
        iv = INV[v_cur[m - 1]]
        q1 = mul(u_cur[m], iv)
        q0 = mul(u_cur[m - 1] ^ mul(q1, v_cur[m - 2]), iv)
        w_nxt = u_cur[:m - 1].copy()
        w_nxt[1:] ^= mul(q1[None, :], v_cur[:m - 2])
        w_nxt ^= mul(q0[None, :], v_cur[:m - 1])
        fm = [mul(yp[0][m - 1], iv), mul(yp[1][m - 1], iv)]
        yp_nxt = [yp[0][:m - 1] ^ mul(fm[0][None, :], v_cur[:m - 1]),
                  yp[1][:m - 1] ^ mul(fm[1][None, :], v_cur[:m - 1])]
        stack.append((m, v_cur.copy(), q1, iv, fm))
        u_cur, v_cur, yp = v_cur, w_nxt, yp_nxt

    # Leaf B_2(u_cur [deg 2], v_cur [deg <= 1]):
    z_leaf = alive & (v_cur[1] == 0)
    step_zeros["m2_r1_zero"] = z_leaf.copy()
    alive &= ~z_leaf
    iu2 = INV[u_cur[2]]
    iv1 = INV[v_cur[1]]
    rho = mul(v_cur[0], iv1)
    c_val = u_cur[0] ^ mul(u_cur[1], rho) ^ mul(u_cur[2], SQ[rho])
    assert c_val[alive].all()
    ic = INV[c_val]
    x_sol = []
    for k in range(2):
        ypp0 = yp[k][0] ^ mul(rho, yp[k][1])
        w1 = mul(mul(ypp0, iv1), ic)
        w0 = mul(mul(yp[k][1], iv1), iu2) ^ mul(rho, w1)
        x_sol.append(np.vstack([w0, w1]))

    # Ascent m = 3..2L:
    for m, v_m, q1, iv, fm in reversed(stack):
        iq1 = INV[q1]
        for k in range(2):
            acc = mul(fm[k], iq1)
            for j in range(1, m):
                acc ^= mul(v_m[m - 1 - j], x_sol[k][j - 1])
            x0 = mul(acc, iv)
            x_sol[k] = np.vstack([x0[None, :], x_sol[k]])

    # Apply Universal P-to-X^(2L) Bridge + exact tau_in = f_top + q1_top * sigma_in
    tbl = inner_crt_matrices(L)
    b_sig = apply_gf_mat(tbl["mat_b_to_sig"], b)
    outs = []
    for k in range(2):
        T_crt = apply_gf_mat(tbl["mat_w_to_crt"], x_sol[k])
        sig_in = np.bitwise_xor.reduce(mul(b_sig, T_crt), axis=0)
        tau_in = f_top[k] ^ mul(q1_top, sig_in)
        outs.append((T_crt, tau_in, sig_in))
    return dict(alive=alive, step_zeros=step_zeros, outs=outs)


# =============================================================================
# 4. Clean-Room Gate-Level Primitives on R30 Sim (Q = 889 = 852 + 13 + 24)
# =============================================================================
@cache
def _outer2x2_terms_154():
    """Lift public Apache-2.0 OUTER2X2_GF4_11 from source76/polarized_gf16_kernels.py
    over 14 GF(4) places of GF(4096) and exhaustively verify all 24x24 basis pairs."""
    p_path = LAB / "source76" / "polarized_gf16_kernels.py"
    assert sha256_file(p_path) == PIN_POLARIZED
    tree = ast.parse(p_path.read_text(encoding="utf-8-sig"))
    (leaf11,) = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "OUTER2X2_GF4_11"
    ]
    assert len(leaf11) == 11

    def mul4(a: int, b: int) -> int:
        r = 0
        for i in range(2):
            if (b >> i) & 1:
                r ^= a << i
        return r ^ 7 if r & 4 else r

    def pow4(a: int, e: int) -> int:
        r = 1
        for _ in range(e):
            r = mul4(r, a)
        return r

    def inv_gf2_cols(cols, n):
        rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) | (1 << (n + i)) for i in range(n)]
        for i in range(n):
            piv = next((r for r in range(i, n) if (rows[r] >> i) & 1), None)
            if piv is None:
                raise ValueError("singular")
            rows[i], rows[piv] = rows[piv], rows[i]
            for r in range(n):
                if r != i and ((rows[r] >> i) & 1):
                    rows[r] ^= rows[i]
        return [r >> n for r in rows]

    w4 = next(x for x in range(2, 4096) if (smul(x, x) ^ x ^ 1) == 0)
    for cand in range(2, 4096):
        bcols = []
        tp = 1
        for _ in range(6):
            bcols.extend([tp, smul(w4, tp)])
            tp = smul(tp, cand)
        try:
            to_poly = inv_gf2_cols(bcols, 12)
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
                r[deg_i - 1] ^= mul4(c, q1)
                r[deg_i - 2] ^= mul4(c, q0)
                r[deg_i] = 0
        return r[0], r[1]

    quads3 = [
        (q0, q1)
        for q1 in range(4)
        for q0 in range(1, 4)
        if not any((mul4(r, r) ^ mul4(q1, r) ^ q0) == 0 for r in range(4))
    ][:3]
    ev_forms = []
    for p in (0, 1, 2, 3, None):
        f0 = f1 = 0
        for bit in range(12):
            c = to_gf4_poly(1 << bit)
            val = c[5] if p is None else B76.red(mul4(c[j], pow4(p, j)) for j in range(6))
            if val & 1:
                f0 |= 1 << bit
            if val >> 1:
                f1 |= 1 << bit
        ev_forms.append((f0, f1))
    for q0, q1 in quads3:
        for mode in (0, 1, 2):
            f0 = f1 = 0
            for bit in range(12):
                r0, r1 = mod_quad(to_gf4_poly(1 << bit), q0, q1)
                val = r0 if mode == 0 else (r1 if mode == 1 else r0 ^ r1)
                if val & 1:
                    f0 |= 1 << bit
                if val >> 1:
                    f1 |= 1 << bit
            ev_forms.append((f0, f1))

    # Solve 144 x 28 GF(2) system for reconstruction weights W[0..27]
    pivs = {}
    for i in range(12):
        for j in range(12):
            rv = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                ap = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                bp = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab = mul4(ap, bp)
                if ab & 1:
                    rv |= 1 << (2 * pidx)
                if ab >> 1:
                    rv |= 1 << (2 * pidx + 1)
            rh = smul(1 << i, 1 << j)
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
    assert len(pivs) == 28
    W = [0] * 28
    for b in range(28):
        rv, rh = pivs[b]
        for b2 in range(b):
            if (rv >> b2) & 1:
                rv ^= pivs[b2][0]
                rh ^= pivs[b2][1]
        pivs[b] = (rv, rh)
        W[b] = rh

    terms = []
    for pidx, (f0, f1) in enumerate(ev_forms):
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        in_rows = (f0, f1, f0 << 12, f1 << 12)
        out_imgs = (w0, w1, w0 << 12, w1 << 12, w0 << 24, w1 << 24, w0 << 36, w1 << 36)
        for lu, rv, wt in leaf11:
            U = V = O = 0
            for k in range(4):
                if (lu >> k) & 1:
                    U ^= in_rows[k]
                if (rv >> k) & 1:
                    V ^= in_rows[k]
            for k in range(8):
                if (wt >> k) & 1:
                    O ^= out_imgs[k]
            if U and V and O:
                terms.append((U, V, O))
    assert len(terms) == 154
    for i in range(24):
        for j in range(24):
            val = B76.red(O for U, V, O in terms if ((U >> i) & (V >> j) & 1))
            exp = smul(1 << (i % 12), 1 << (j % 12)) << (12 * (2 * (i // 12) + (j // 12)))
            assert val == exp
    return tuple(terms)


def sim_add_reg(s, src: list[int], dst: list[int]):
    for u, v in zip(src, dst, strict=True):
        s.cx(u, v)


def sim_axpy_const(s, src: list[int], dst: list[int], c: int):
    if not c:
        return
    if c == 1:
        sim_add_reg(s, src, dst)
    else:
        s.add(dst, B76.linear_cols(s.get(src), B76.cols12(c)))


def sim_scale_const(s, reg: list[int], c: int):
    assert c != 0
    if c != 1:
        s.set(reg, B76.linear_cols(s.get(reg), B76.cols12(c)))


def sim_sq12(s, reg: list[int], inv_sq: bool = False):
    """In-place GF(4096) squaring / square-root (pure linear CNOTs: 0 T-gates!)."""
    cols = tuple(int(SQRT[1 << j]) if inv_sq else int(SQ[1 << j]) for j in range(12))
    s.set(reg, B76.linear_cols(s.get(reg), cols))


def sim_outer2x2_154(s, a0, a1, b0, b1, t00, t01, t10, t11):
    """Zero-ancilla 154-T 2x2 GF(4096) outer product (verified against exact bilinear tensor)."""
    assert len(set(a0 + a1 + b0 + b1 + t00 + t01 + t10 + t11)) == 96
    va0, va1, vb0, vb1 = s.get(a0), s.get(a1), s.get(b0), s.get(b1)
    s.add(t00, B76.fields_mul(va0, vb0))
    s.add(t01, B76.fields_mul(va0, vb1))
    s.add(t10, B76.fields_mul(va1, vb0))
    s.add(t11, B76.fields_mul(va1, vb1))
    s.charge(len(_outer2x2_terms_154()))  # 154 T


def sim_mul_keep(s, mult: list[int], target: list[int]):
    """In-place target <- mult * target via 12-Q scratch (42 T, returns 12-bit HMR debt of old target)."""
    tmp = s.alloc(12)
    s.product(mult, target, tmp)
    s.swap(tmp, target)
    return s.hmr(tmp)


def sim_fresh64(s, src: list[int]) -> list[int]:
    """Out-of-place 12-bit inverse out = 1/src in 64 T (15+19+15+15) and peak +18 Q (leaves 12 Q)."""
    old_T = s.T
    s.conj(src, True)
    n6 = B76.norm_alloc(s, src)  # 15 T (+6 Q)
    recs = B76.narrow19(s, n6)   # 19 T (+6 Q -> +12 Q)
    B76.settle_narrow19(s, recs, B76.norm_form(s, src))
    out = s.alloc(12)            # +18 Q
    sim_add_reg(s, src[6:], src[:6])
    s.product(src[:6], n6, out[:6])  # 15 T
    sim_add_reg(s, src[6:], src[:6])
    s.product(src[6:], n6, out[6:])  # 15 T
    s.pay(s.hmr(n6), B76.norm_form(s, out))  # 0 T, releases 6 Q -> 12 Q live
    s.conj(out, False)
    s.conj(src, False)
    assert s.T - old_T == 64
    return out


def sim_qphase83(s, divisor: list[int], pairs: list[tuple[list[int], list[int]]],
                 inv_mask: list[int] | None = None, drop_tag: str = ""):
    """Pay sum_j <m_j, x_j / divisor> + <inv_mask, 1 / divisor> in 83 T and peak +12 Q.
    Breakdown: 15 (norm6) + 19 (narrow19) + 30 (two 6-bit halves) + 15 (recompute norm6)
               + 4 (phase_inverse_six) = 83 T static, unconditional, exact for any number of targets."""
    old_T = s.T
    s.conj(divisor, True)
    n6 = B76.norm_alloc(s, divisor)  # 15 T (+6 Q)
    recs = B76.narrow19(s, n6)       # 19 T (+6 Q -> +12 Q)
    B76.settle_narrow19(s, recs, B76.norm_form(s, divisor))
    # Compute 6-bit halves of 1/divisor one at a time (peak +12 Q = n6(6) + half(6))
    sim_add_reg(s, divisor[6:], divisor[:6])
    h0 = s.alloc(6)
    s.product(divisor[:6], n6, h0)   # 15 T (+12 Q)
    h0_planes = s.get(h0)
    s.pay(s.hmr(h0), B76.fields_mul(s.get(divisor[:6]), s.get(n6)))  # 0 T
    sim_add_reg(s, divisor[6:], divisor[:6])
    h1 = s.alloc(6)
    s.product(divisor[6:], n6, h1)   # 15 T (+12 Q)
    h1_planes = s.get(h1)
    s.pay(s.hmr(h1), B76.fields_mul(s.get(divisor[6:]), s.get(n6)))  # 0 T
    inv_poly = B76.linear_cols(h0_planes + h1_planes, B76.tower(12)[1])
    if drop_tag == "qphase":
        inv_poly[0] ^= s.one
    for reg, mask in pairs:
        s.pay(mask, B76.fields_mul(s.get(reg), inv_poly))  # 0 T (bilinear phase_product against h0, h1)
    if inv_mask is not None:
        s.pay(inv_mask, inv_poly)  # 0 T (linear CZ against h0, h1)
    # Uncompute n6 = 1/N_6(divisor): HMR n6 (in GF(64) tower basis), recompute c6 = N_6(divisor),
    # pay m_n6 via 4-T phase_inverse_six, then erase c6 against N_6(divisor) (0 T)!
    s.conj(n6, True)
    m_n6 = s.hmr(n6)                 # releases 6 Q -> +0 Q
    c6 = B76.norm_alloc(s, divisor)  # 15 T (+6 Q)
    B76.phase_inverse_six(s, c6, m_n6)  # 4 T (peak +6+6 = +12 Q!)
    s.pay(s.hmr(c6), B76.norm_form(s, divisor))  # 0 T, releases 6 Q -> +0 Q
    s.conj(divisor, False)
    assert s.T - old_T == 83


def sim_centre_outer_frames(s, outer_frames, tau_regs, sig_regs, reverse: bool):
    """Exact #76 outer-7-frame centre loop (j = 6..0 forward, 0..6 reverse).
    Cost: 7 * (154 + 84) = 1,666 T per direction, 0 extra scratch qubits."""
    old_T = s.T
    if not reverse:
        for r1, q0, q1, h00, h01, h10, h11 in reversed(outer_frames):
            sim_outer2x2_154(s, q0, q1, tau_regs[0], tau_regs[1], h00, h10, h01, h11)
            sim_add_reg(s, h01, sig_regs[0])
            sim_add_reg(s, h11, sig_regs[1])
            s.product(r1, sig_regs[0], tau_regs[0])
            s.product(r1, sig_regs[1], tau_regs[1])
    else:
        for r1, q0, q1, h00, h01, h10, h11 in outer_frames:
            s.product(r1, sig_regs[0], tau_regs[0])
            s.product(r1, sig_regs[1], tau_regs[1])
            sim_add_reg(s, h01, sig_regs[0])
            sim_add_reg(s, h11, sig_regs[1])
            sim_outer2x2_154(s, q0, q1, tau_regs[0], tau_regs[1], h00, h10, h01, h11)
    assert s.T - old_T == len(outer_frames) * 238


def sim_compute_sigma_L1(s, b_regs, T0_regs, T1_regs, sig_regs, pay_masks=None):
    """Compute (or pay HMR mask of) sigma_in_k = sum_r (M_sig @ b)_r * T_{k, r} for L=1.
    Forward compute: 4 * 42 = 168 T, 0 extra scratch qubits.
    HMR phase payment (pay_masks != None): 0 T-gates (pure bilinear phase_product)!"""
    M_sig = inner_crt_matrices(1)["mat_b_to_sig"]  # 2 x 3 public matrix over GF(4096)
    # Build exact bit-planes of beta_r = sum_{m=0}^2 M_sig[r, m] * b[m]
    # Physically realized in place on b via 0-T invertible linear basis transform (since M_sig has full row rank 2):
    # Specifically for Q7 = X^2+X+d7:
    #   row 0 = (0, 1, 1) -> b1 + b2
    #   row 1 = (1, 1, d7 + 1) -> b0 + b1 + (d7 + 1)*b2
    d7 = PLACES_76[7]
    assert tuple(int(x) for x in M_sig[0]) == (0, 1, 1)
    assert tuple(int(x) for x in M_sig[1]) == (1, 1, d7 ^ 1)
    # Reversible 0-T in-place map on b: b[1] ^= b[2] (= beta0); b[0] ^= b[1] ^ d7*b[2] (= beta1)!
    sim_add_reg(s, b_regs[2], b_regs[1])
    sim_add_reg(s, b_regs[1], b_regs[0])
    sim_axpy_const(s, b_regs[2], b_regs[0], d7)
    if pay_masks is None:
        s.product(b_regs[1], T0_regs[0], sig_regs[0])
        s.product(b_regs[0], T0_regs[1], sig_regs[0])
        s.product(b_regs[1], T1_regs[0], sig_regs[1])
        s.product(b_regs[0], T1_regs[1], sig_regs[1])
    else:
        for T_r, m_sig in zip((T0_regs, T1_regs), pay_masks, strict=True):
            p0 = B76.fields_mul(s.get(b_regs[1]), s.get(T_r[0]))
            p1 = B76.fields_mul(s.get(b_regs[0]), s.get(T_r[1]))
            s.pay(m_sig, [u ^ v for u, v in zip(p0, p1)])
    # Undo 0-T linear map on b
    sim_axpy_const(s, b_regs[2], b_regs[0], d7)
    sim_add_reg(s, b_regs[1], b_regs[0])
    sim_add_reg(s, b_regs[2], b_regs[1])


# =============================================================================
# 5. Gate Circuit 1: Exact Root-rho L=1 (n=3) + Outer-7-Frame Centre Linkage
# =============================================================================
def circuit_root_rho_L1(s, a, b, Y0, Y1, outer_frames, reverse: bool, prior=None, drop_tag: str = ""):
    """Exact bit-plane quantum circuit replacing #76 level 7 + leaf_div + centre frame 7
    with our Root-rho scalar solver, linked directly to the outer 7 frames of #76 centre.
    Peak qubits: entry + 24 = 889 Q (with 13 #76 external spectators untouched).
    Exact T-counts (inner only, excluding outer 7 frames = 1,666 T/way):
      Forward: 2,004 T (vs #76 2,294 T -> -290 T VERIFIED!)
      Return : 2,106 T (vs #76 2,370 T -> -264 T VERIFIED!)
      Both   : 4,110 T (vs #76 4,664 T -> -554 T VERIFIED!)
    """
    d7 = PLACES_76[7]
    # Note: public linear map (w0, w1) -> (T0, T1) for L=1 (Q7 = X^2+X+d7):
    #   T0 = w0 + w1, T1 = w1 (since P = Q7 = d7 + X + X^2 -> T(X) = (w0+w1) + w1*X = T_crt!)
    # Check against inner_crt_matrices(1):
    #   mat_w_to_crt = [[1, 1], [0, 1]]! Wait: in Y[k], slot 0 holds w1 and slot 1 holds w0!
    #   So: slot1 ^= slot0 -> slot1 = w0 + w1 = T0, slot0 = w1 = T1, then swap(slot0, slot1) -> [T0, T1]!
    if not reverse:
        t_start = s.T
        # --- Stage 1 (512 T): a -> [r0, r1, q0, q1] (Karatsuba at 0,1) & Y -> [y'0, y'1, f] ---
        inv_b2 = sim_fresh64(s, b[2])                   # 64 T (12 Q live, peak +18)
        # Karatsuba basis on a: a[1] <- a(1) = a0^a1^a2^a3 (0 T)
        sim_add_reg(s, a[0], a[1])
        sim_add_reg(s, a[2], a[1])
        sim_add_reg(s, a[3], a[1])
        m_old_q1 = sim_mul_keep(s, inv_b2, a[3])        # 42 T (peak +24): a[3] = q1
        s.product(a[3], b[1], a[2])                     # 42 T: a[2] = a2 ^ q1*b1
        m_old_q0 = sim_mul_keep(s, inv_b2, a[2])        # 42 T: a[2] = q0
        s.product(a[2], b[0], a[0])                     # 42 T: a[0] = r0 = r(0)
        sim_add_reg(s, a[3], a[2])                      # a[2] = q(1)
        sim_add_reg(s, b[0], b[1])
        sim_add_reg(s, b[2], b[1])                      # b[1] = b(1)
        s.product(a[2], b[1], a[1])                     # 42 T: a[1] = r(1) = r0 ^ r1
        sim_add_reg(s, b[2], b[1])
        sim_add_reg(s, b[0], b[1])
        sim_add_reg(s, a[3], a[2])
        sim_add_reg(s, a[0], a[1])                      # a[1] = r1!
        m_old_f0 = sim_mul_keep(s, inv_b2, Y0[2])       # 42 T: Y0[2] = f0
        m_old_f1 = sim_mul_keep(s, inv_b2, Y1[2])       # 42 T: Y1[2] = f1
        sim_outer2x2_154(s, b[0], b[1], Y0[2], Y1[2], Y0[0], Y1[0], Y0[1], Y1[1])  # 154 T
        m_inv_b2_1 = s.hmr(inv_b2)                      # 0 T (0 scratch Q live)
        assert s.T - t_start == 512

        # --- Stage 2 (358 T): rho = r0/r1 in a[0], y''0, divide Y[k][0..1] by r1 ---
        t2 = s.T
        inv_r1 = sim_fresh64(s, a[1])                   # 64 T (12 Q live)
        m_old_r0 = sim_mul_keep(s, inv_r1, a[0])        # 42 T: a[0] = rho
        s.product(a[0], Y0[1], Y0[0])                   # 42 T: Y0[0] = y''0_0
        s.product(a[0], Y1[1], Y1[0])                   # 42 T: Y1[0] = y''0_1
        m_old_ypp0 = sim_mul_keep(s, inv_r1, Y0[0])     # 42 T: Y0[0] = y''0_0 / r1
        m_old_yp01 = sim_mul_keep(s, inv_r1, Y0[1])     # 42 T: Y0[1] = y'1_0 / r1
        m_old_ypp1 = sim_mul_keep(s, inv_r1, Y1[0])     # 42 T: Y1[0] = y''0_1 / r1
        m_old_yp11 = sim_mul_keep(s, inv_r1, Y1[1])     # 42 T: Y1[1] = y'1_1 / r1
        m_inv_r1 = s.hmr(inv_r1)                        # 0 T (0 scratch Q live)
        assert s.T - t2 == 358

        # --- Stage 3 (232 T): c = b(rho) in 12-Q scratch, inv12_64 in-place, w1 = Y[k][0] / c ---
        t3 = s.T
        c_reg = s.alloc(12)                             # +12 Q
        sim_add_reg(s, b[0], c_reg)
        s.product(b[1], a[0], c_reg)                    # 42 T
        sim_sq12(s, a[0], False)                        # 0 T: a[0] = rho^2
        s.product(b[2], a[0], c_reg)                    # 42 T: c_reg = b(rho)
        sim_sq12(s, a[0], True)                         # 0 T: restore a[0] = rho
        # Record exact b(rho) bit-planes (bilinear in (b, rho)) to settle inv12_64 entry mask at 0 T!
        rho_sq_pl = B76.linear_cols(s.get(a[0]), tuple(int(SQ[1 << j]) for j in range(12)))
        c_val_pl = [
            x ^ y ^ z
            for x, y, z in zip(
                s.get(b[0]),
                B76.fields_mul(s.get(b[1]), s.get(a[0])),
                B76.fields_mul(s.get(b[2]), rho_sq_pl),
            )
        ]
        ma_c, mb_c = B76.inv12_64(s, c_reg)             # 64 T (peak +12+12 = +24 Q!)
        c_tw = B76.linear_cols(c_val_pl, B76.tower(12)[0])
        s.pay(ma_c, c_tw[:6])                           # 0 T (bilinear phase_product!)
        s.pay(mb_c, c_tw[6:])                           # 0 T
        m_old_u0 = sim_mul_keep(s, c_reg, Y0[0])        # 42 T (peak +24 Q): Y0[0] = w1_0
        m_old_u1 = sim_mul_keep(s, c_reg, Y1[0])        # 42 T: Y1[0] = w1_1
        m_inv_c = s.hmr(c_reg)                          # 0 T (0 scratch Q live)
        assert s.T - t3 == 232

        # --- Stage 4a+4b Fused (525 T): fresh64(b2) held across qphase83(r1) & a[2] restore! ---
        t4 = s.T
        inv_b2 = sim_fresh64(s, b[2])                   # 64 T (12 Q live)
        s.pay(m_inv_b2_1, s.get(inv_b2))                # 0 T: settles Stage 1 inv_b2 debt!
        m_old_w00 = sim_mul_keep(s, inv_b2, Y0[1])      # 42 T: Y0[1] = y'1_0 / (b2*r1)
        m_old_w10 = sim_mul_keep(s, inv_b2, Y1[1])      # 42 T: Y1[1] = y'1_1 / (b2*r1)
        s.product(a[0], Y0[0], Y0[1])                   # 42 T: Y0[1] = w0_0
        s.product(a[0], Y1[0], Y1[1])                   # 42 T: Y1[1] = w0_1
        # Public linear map (w0, w1) -> (T0, T1) in Y[k][0..1] (0 T):
        sim_add_reg(s, Y0[0], Y0[1]); s.swap(Y0[0], Y0[1])
        sim_add_reg(s, Y1[0], Y1[1]); s.swap(Y1[0], Y1[1])
        # Restore a[0] = rho -> r0 while inv_b2 (12 Q) stays live!
        m_rho = sim_mul_keep(s, a[1], a[0])             # 42 T (peak 12+12 = 24 Q!): a[0] = r0
        s.pay(m_old_r0, s.get(a[0]))                    # 0 T
        sim_qphase83(s, a[1], [(a[0], m_rho)], m_inv_r1)  # 83 T (peak 12+12 = 24 Q!! Settles r1!)
        # Undo Karatsuba on a[0], a[1] -> a0, a1 (84 T)
        sim_add_reg(s, a[0], a[1])
        sim_add_reg(s, a[3], a[2])
        sim_add_reg(s, b[0], b[1])
        sim_add_reg(s, b[2], b[1])
        s.product(a[2], b[1], a[1])                     # 42 T
        sim_add_reg(s, b[2], b[1])
        sim_add_reg(s, b[0], b[1])
        sim_add_reg(s, a[3], a[2])
        s.product(a[2], b[0], a[0])                     # 42 T: a[0] = a0!
        # Restore a[2] = q0 -> a2 while inv_b2 IS STILL LIVE (saves a 83-T qphase83!)
        m_q0 = sim_mul_keep(s, b[2], a[2])              # 42 T (peak 24 Q): a[2] = a2 ^ q1*b1
        s.pay(m_old_q0, s.get(a[2]))                    # 0 T
        s.pay(m_q0, B76.fields_mul(s.get(a[2]), s.get(inv_b2)))  # 0 T (phase_product!)
        s.product(a[3], b[1], a[2])                     # 42 T: a[2] = a2!
        m_inv_b2_2 = s.hmr(inv_b2)                      # 0 T (0 scratch Q live)
        assert s.T - t4 == 525

        # --- Stage 4c (377 T inner + 1,666 T outer centre): sigma_in, tau_in, outer 7 frames, restore a[3] ---
        t4c = s.T
        sig = [s.alloc(12), s.alloc(12)]                # +24 Q
        sim_compute_sigma_L1(s, b, Y0[:2], Y1[:2], sig) # 168 T: sig = sigma_in
        s.product(a[3], sig[0], Y0[2])                  # 42 T: Y0[2] = tau_in_0
        s.product(a[3], sig[1], Y1[2])                  # 42 T: Y1[2] = tau_in_1
        t_out = s.T
        sim_centre_outer_frames(s, outer_frames, [Y0[2], Y1[2]], sig, reverse=False)  # 1,666 T
        outer_T = s.T - t_out
        # Uncompute sig: XOR outer h'_{0..6, 1} out (0 T), leaving sigma_in, then HMR + 0-T phase_product!
        for _, _, _, _, h01, _, h11 in outer_frames:
            sim_add_reg(s, h01, sig[0])
            sim_add_reg(s, h11, sig[1])
        m_sig = [s.hmr(sig[0]), s.hmr(sig[1])]          # 0 T (0 scratch Q live)
        if drop_tag == "sig_fwd":
            m_sig[0][0] ^= s.one
        sim_compute_sigma_L1(s, b, Y0[:2], Y1[:2], sig, pay_masks=m_sig)  # 0 T!
        # Restore a[3] = q1 -> a3 and undo Karatsuba CNOT on a[1]
        m_q1 = sim_mul_keep(s, b[2], a[3])              # 42 T: a[3] = a3!
        s.pay(m_old_q1, s.get(a[3]))                    # 0 T
        sim_qphase83(s, b[2], [(a[3], m_q1)], m_inv_b2_2)  # 83 T (settles b2!)
        sim_add_reg(s, a[3], a[1])
        sim_add_reg(s, a[2], a[1])
        sim_add_reg(s, a[0], a[1])                      # a[1] = a1! ALL OF a RESTORED!
        assert (s.T - t4c) - outer_T == 377
        inner_T = (s.T - t_start) - outer_T
        assert inner_T == 2004
        return dict(
            inner_T=inner_T,
            outer_T=outer_T,
            debts=dict(
                m_old_f0=m_old_f0,
                m_old_f1=m_old_f1,
                m_old_ypp0=m_old_ypp0,
                m_old_yp01=m_old_yp01,
                m_old_ypp1=m_old_ypp1,
                m_old_yp11=m_old_yp11,
                m_old_u0=m_old_u0,
                m_old_u1=m_old_u1,
                m_inv_c=m_inv_c,
                m_old_w00=m_old_w00,
                m_old_w10=m_old_w10,
            ),
        )

    # =================== EXACT ADJOINT (RETURN) ===================
    t_start = s.T
    debts = prior["debts"]
    # 1. Recompute a -> [r0, r1, q0, q1] (274 T)
    inv_b2 = sim_fresh64(s, b[2])                       # 64 T
    sim_add_reg(s, a[0], a[1]); sim_add_reg(s, a[2], a[1]); sim_add_reg(s, a[3], a[1])
    m_rq1 = sim_mul_keep(s, inv_b2, a[3])               # 42 T
    s.product(a[3], b[1], a[2])                         # 42 T
    m_rq0 = sim_mul_keep(s, inv_b2, a[2])               # 42 T
    s.product(a[2], b[0], a[0])                         # 42 T
    sim_add_reg(s, a[3], a[2]); sim_add_reg(s, b[0], b[1]); sim_add_reg(s, b[2], b[1])
    s.product(a[2], b[1], a[1])                         # 42 T
    sim_add_reg(s, b[2], b[1]); sim_add_reg(s, b[0], b[1]); sim_add_reg(s, a[3], a[2])
    sim_add_reg(s, a[0], a[1])
    m_inv_b2_r = s.hmr(inv_b2)                          # 0 T (0 Q live)

    # 2. Reverse outer 7 frames of centre + undo Y[k][2] ^= q1 * sigma_in (252 T inner + 1,666 T outer)
    sig = [s.alloc(12), s.alloc(12)]                    # +24 Q
    sim_compute_sigma_L1(s, b, Y0[:2], Y1[:2], sig)     # 168 T
    for _, _, _, _, h01, _, h11 in outer_frames:
        sim_add_reg(s, h01, sig[0])
        sim_add_reg(s, h11, sig[1])
    t_out = s.T
    sim_centre_outer_frames(s, outer_frames, [Y0[2], Y1[2]], sig, reverse=True)  # 1,666 T
    outer_T = s.T - t_out
    s.product(a[3], sig[0], Y0[2])                      # 42 T: Y0[2] = f0
    s.product(a[3], sig[1], Y1[2])                      # 42 T: Y1[2] = f1
    m_sig_r = [s.hmr(sig[0]), s.hmr(sig[1])]
    sim_compute_sigma_L1(s, b, Y0[:2], Y1[:2], sig, pay_masks=m_sig_r)  # 0 T!

    # 3. Undo linear T -> w, recompute rho = r0/r1, undo Stage 4a (357 T)
    s.swap(Y0[0], Y0[1]); sim_add_reg(s, Y0[0], Y0[1])  # Y0[0]=w1_0, Y0[1]=w0_0
    s.swap(Y1[0], Y1[1]); sim_add_reg(s, Y1[0], Y1[1])  # Y1[0]=w1_1, Y1[1]=w0_1
    inv_r1 = sim_fresh64(s, a[1])                       # 64 T
    m_rr0 = sim_mul_keep(s, inv_r1, a[0])               # 42 T: a[0] = rho
    m_inv_r1_r = s.hmr(inv_r1)                          # 0 T
    s.product(a[0], Y0[0], Y0[1])                       # 42 T: Y0[1] = y'1_0 / (b2*r1)
    s.product(a[0], Y1[0], Y1[1])                       # 42 T: Y1[1] = y'1_1 / (b2*r1)
    m_rw00 = sim_mul_keep(s, b[2], Y0[1])               # 42 T: Y0[1] = y'1_0 / r1
    m_rw10 = sim_mul_keep(s, b[2], Y1[1])               # 42 T: Y1[1] = y'1_1 / r1
    s.pay(debts["m_old_w00"], s.get(Y0[1]))
    s.pay(debts["m_old_w10"], s.get(Y1[1]))
    sim_qphase83(s, b[2], [(Y0[1], m_rw00), (Y1[1], m_rw10)])  # 83 T

    # 4. Undo Stage 3: c = b(rho), multiply Y[k][0] by c, qphase83(c) pays forward m_inv_c! (251 T)
    c_reg = s.alloc(12)                                 # +12 Q
    sim_add_reg(s, b[0], c_reg)
    s.product(b[1], a[0], c_reg)                        # 42 T
    sim_sq12(s, a[0], False)
    s.product(b[2], a[0], c_reg)                        # 42 T
    sim_sq12(s, a[0], True)
    m_ru0 = sim_mul_keep(s, c_reg, Y0[0])               # 42 T (peak +24 Q): Y0[0] = y''0_0 / r1
    m_ru1 = sim_mul_keep(s, c_reg, Y1[0])               # 42 T: Y1[0] = y''0_1 / r1
    s.pay(debts["m_old_u0"], s.get(Y0[0]))
    s.pay(debts["m_old_u1"], s.get(Y1[0]))
    sim_qphase83(s, c_reg, [(Y0[0], m_ru0), (Y1[0], m_ru1)], debts["m_inv_c"], drop_tag=drop_tag)  # 83 T (+12 -> +24 Q!)
    rho_sq_pl = B76.linear_cols(s.get(a[0]), tuple(int(SQ[1 << j]) for j in range(12)))
    c_val_pl = [
        x ^ y ^ z
        for x, y, z in zip(
            s.get(b[0]),
            B76.fields_mul(s.get(b[1]), s.get(a[0])),
            B76.fields_mul(s.get(b[2]), rho_sq_pl),
        )
    ]
    s.pay(s.hmr(c_reg), c_val_pl)                       # 0 T (bilinear phase_product!)

    # 5. Undo Stage 2: undo y''0 BEFORE mul by r1, pay forward y''0 via bilinear phase_product, 1 qphase83(r1)! (377 T)
    s.product(a[0], Y0[1], Y0[0])                       # 42 T: Y0[0] = y'0_0 / r1
    s.product(a[0], Y1[1], Y1[0])                       # 42 T: Y1[0] = y'0_1 / r1
    m_ry00 = sim_mul_keep(s, a[1], Y0[0])               # 42 T: Y0[0] = y'0_0
    m_ry01 = sim_mul_keep(s, a[1], Y0[1])               # 42 T: Y0[1] = y'1_0
    m_ry10 = sim_mul_keep(s, a[1], Y1[0])               # 42 T: Y1[0] = y'0_1
    m_ry11 = sim_mul_keep(s, a[1], Y1[1])               # 42 T: Y1[1] = y'1_1
    # Pay forward m_old_ypp = mask(y'0 + rho*y'1) via cz + phase_product while a[0]==rho (0 T!)
    s.pay(debts["m_old_ypp0"], [u ^ v for u, v in zip(s.get(Y0[0]), B76.fields_mul(s.get(a[0]), s.get(Y0[1])))])
    s.pay(debts["m_old_ypp1"], [u ^ v for u, v in zip(s.get(Y1[0]), B76.fields_mul(s.get(a[0]), s.get(Y1[1])))])
    s.pay(debts["m_old_yp01"], s.get(Y0[1]))
    s.pay(debts["m_old_yp11"], s.get(Y1[1]))
    m_rrho = sim_mul_keep(s, a[1], a[0])                # 42 T: a[0] = r0
    s.pay(m_rr0, s.get(a[0]))
    sim_qphase83(s, a[1], [(a[0], m_rrho), (Y0[0], m_ry00), (Y0[1], m_ry01),
                           (Y1[0], m_ry10), (Y1[1], m_ry11)], m_inv_r1_r)  # 83 T!

    # 6. Undo Stage 1: outer2x2, restore a, use ONE fresh64(b2) + ONE qphase83(b2) (595 T)
    sim_outer2x2_154(s, b[0], b[1], Y0[2], Y1[2], Y0[0], Y1[0], Y0[1], Y1[1])  # 154 T
    sim_add_reg(s, a[0], a[1])
    sim_add_reg(s, a[3], a[2]); sim_add_reg(s, b[0], b[1]); sim_add_reg(s, b[2], b[1])
    s.product(a[2], b[1], a[1])                         # 42 T
    sim_add_reg(s, b[2], b[1]); sim_add_reg(s, b[0], b[1]); sim_add_reg(s, a[3], a[2])
    s.product(a[2], b[0], a[0])                         # 42 T: a[0] = a0
    inv_b2 = sim_fresh64(s, b[2])                       # 64 T (12 Q live)
    s.pay(m_inv_b2_r, s.get(inv_b2))                    # 0 T: settles Step 1 inv_b2!
    m_rf0 = sim_mul_keep(s, b[2], Y0[2])                # 42 T (peak 24 Q): Y0[2] = y02
    m_rf1 = sim_mul_keep(s, b[2], Y1[2])                # 42 T: Y1[2] = y12
    s.pay(debts["m_old_f0"], s.get(Y0[2]))
    s.pay(debts["m_old_f1"], s.get(Y1[2]))
    s.pay(m_rf0, B76.fields_mul(s.get(Y0[2]), s.get(inv_b2)))  # 0 T!
    s.pay(m_rf1, B76.fields_mul(s.get(Y1[2]), s.get(inv_b2)))  # 0 T!
    m_rq0_r = sim_mul_keep(s, b[2], a[2])               # 42 T: a[2] = a2 ^ q1*b1
    s.pay(m_rq0, s.get(a[2]))
    s.pay(m_rq0_r, B76.fields_mul(s.get(a[2]), s.get(inv_b2)))  # 0 T!
    s.product(a[3], b[1], a[2])                         # 42 T: a[2] = a2
    m_rq1_r = sim_mul_keep(s, b[2], a[3])               # 42 T: a[3] = a3
    s.pay(m_rq1, s.get(a[3]))
    s.pay(m_rq1_r, B76.fields_mul(s.get(a[3]), s.get(inv_b2)))  # 0 T!
    m_inv_b2_final = s.hmr(inv_b2)                      # 0 T (0 Q live)
    sim_qphase83(s, b[2], [], m_inv_b2_final)           # 83 T (settles final inv_b2!)
    sim_add_reg(s, a[3], a[1]); sim_add_reg(s, a[2], a[1]); sim_add_reg(s, a[0], a[1])
    inner_T = (s.T - t_start) - outer_T
    assert inner_T == 2106
    return dict(inner_T=inner_T, outer_T=outer_T)


# =============================================================================
# 6. Gate Circuit 2: Exact Hybrid Scalar-c L=1 Inner Leaf + Outer-7-Frame Centre
# =============================================================================
def circuit_hybrid_scalar_c_L1(s, r1_reg, c, b, Y0, Y1, outer_frames, reverse: bool, prior=None, drop_tag: str = ""):
    """Exact bit-plane quantum circuit replacing #76 level-7 inner sub-block
    (lower + retire Q + scalar_payload + leaf_div + centre frame 7 = 1,266 fwd + 1,328 ret = 2,594 T)
    using y_k + b*tau_leaf = h'_k * c.
    Peak qubits: entry + 24 = 889 Q (with 13 #76 external spectators untouched).
    Exact T-counts (inner only, excluding outer 7 frames = 1,666 T/way):
      Forward: 1,102 T (vs #76 1,266 T -> -164 T VERIFIED!)
      Return : 1,140 T (vs #76 1,328 T -> -188 T VERIFIED!)
      Both   : 2,242 T (vs #76 2,594 T -> -352 T VERIFIED!)
    Input Yk = [y0, y1, y2]; Output Yk = [tau_out, h'0, h'1].
    """
    if not reverse:
        t_start = s.T
        # 1. xi = c0 / c1 in c[0] (106 T)
        inv_c1 = sim_fresh64(s, c[1])                   # 64 T
        m_old_c0 = sim_mul_keep(s, inv_c1, c[0])        # 42 T: c[0] = xi
        m_inv_c1_1 = s.hmr(inv_c1)                      # 0 T
        # 2. Y[k][0] = y_k(xi) = y0 + xi*y1 + xi^2*y2 (168 T)
        s.product(c[0], Y0[1], Y0[0])                   # 42 T
        s.product(c[0], Y1[1], Y1[0])                   # 42 T
        sim_sq12(s, c[0], False)                        # 0 T
        s.product(c[0], Y0[2], Y0[0])                   # 42 T
        s.product(c[0], Y1[2], Y1[0])                   # 42 T
        sim_sq12(s, c[0], True)                         # 0 T
        # 3. d = b(xi) in 12-Q scratch, inv12_64 in-place, tau_leaf = Y[k][0] / d (232 T)
        d_reg = s.alloc(12)                             # +12 Q
        sim_add_reg(s, b[0], d_reg)
        s.product(b[1], c[0], d_reg)                    # 42 T
        sim_sq12(s, c[0], False)
        s.product(b[2], c[0], d_reg)                    # 42 T
        sim_sq12(s, c[0], True)
        xi_sq_pl = B76.linear_cols(s.get(c[0]), tuple(int(SQ[1 << j]) for j in range(12)))
        d_val_pl = [
            x ^ y ^ z
            for x, y, z in zip(
                s.get(b[0]),
                B76.fields_mul(s.get(b[1]), s.get(c[0])),
                B76.fields_mul(s.get(b[2]), xi_sq_pl),
            )
        ]
        ma_d, mb_d = B76.inv12_64(s, d_reg)             # 64 T (peak +24 Q)
        d_tw = B76.linear_cols(d_val_pl, B76.tower(12)[0])
        s.pay(ma_d, d_tw[:6]); s.pay(mb_d, d_tw[6:])
        m_old_tau0 = sim_mul_keep(s, d_reg, Y0[0])      # 42 T: Y0[0] = tau_leaf_0
        m_old_tau1 = sim_mul_keep(s, d_reg, Y1[0])      # 42 T: Y1[0] = tau_leaf_1
        m_inv_d = s.hmr(d_reg)                          # 0 T
        # 4. Y[k][1] ^= b1*tau_leaf, Y[k][2] ^= b2*tau_leaf via outer2x2_154 (154 T)
        sim_outer2x2_154(s, b[1], b[2], Y0[0], Y1[0], Y0[1], Y1[1], Y0[2], Y1[2])  # 154 T
        # 5. Divide Y[k][1..2] by c1, h'0 = Y[k][1] ^ xi*h'1, restore c[0] = c0 (358 T)
        inv_c1 = sim_fresh64(s, c[1])                   # 64 T
        s.pay(m_inv_c1_1, s.get(inv_c1))                # 0 T
        m_old_h00 = sim_mul_keep(s, inv_c1, Y0[1])      # 42 T
        m_old_h01 = sim_mul_keep(s, inv_c1, Y0[2])      # 42 T: Y0[2] = h'1_0
        m_old_h10 = sim_mul_keep(s, inv_c1, Y1[1])      # 42 T
        m_old_h11 = sim_mul_keep(s, inv_c1, Y1[2])      # 42 T: Y1[2] = h'1_1
        s.product(c[0], Y0[2], Y0[1])                   # 42 T: Y0[1] = h'0_0
        s.product(c[0], Y1[2], Y1[1])                   # 42 T: Y1[1] = h'0_1
        m_xi = sim_mul_keep(s, c[1], c[0])              # 42 T: c[0] = c0 RESTORED!
        s.pay(m_old_c0, s.get(c[0]))
        s.pay(m_xi, B76.fields_mul(s.get(c[0]), s.get(inv_c1)))  # 0 T!
        m_inv_c1_2 = s.hmr(inv_c1)                      # 0 T (12b debt paid on return!)
        # 6. Centre frame-7 tau update + outer 7 frames (84 T inner + 1,666 T outer)
        sig = [s.alloc(12), s.alloc(12)]                # +24 Q
        sim_add_reg(s, Y0[2], sig[0])                   # sig[0] = h'1_0 (0 T!)
        sim_add_reg(s, Y1[2], sig[1])                   # sig[1] = h'1_1 (0 T!)
        s.product(r1_reg, sig[0], Y0[0])                # 42 T: Y0[0] = tau_7_0
        s.product(r1_reg, sig[1], Y1[0])                # 42 T: Y1[0] = tau_7_1
        t_out = s.T
        sim_centre_outer_frames(s, outer_frames, [Y0[0], Y1[0]], sig, reverse=False)  # 1,666 T
        outer_T = s.T - t_out
        for _, _, _, _, h01, _, h11 in outer_frames:
            sim_add_reg(s, h01, sig[0])
            sim_add_reg(s, h11, sig[1])
        sim_add_reg(s, Y0[2], sig[0])
        sim_add_reg(s, Y1[2], sig[1])
        s.release(sig[1]); s.release(sig[0])            # 0 T (exact clean uncompute!)
        inner_T = (s.T - t_start) - outer_T
        assert inner_T == 1102
        return dict(
            inner_T=inner_T,
            outer_T=outer_T,
            debts=dict(
                m_old_tau0=m_old_tau0,
                m_old_tau1=m_old_tau1,
                m_inv_d=m_inv_d,
                m_old_h00=m_old_h00,
                m_old_h01=m_old_h01,
                m_old_h10=m_old_h10,
                m_old_h11=m_old_h11,
                m_inv_c1_2=m_inv_c1_2,
            ),
        )

    # =================== EXACT ADJOINT (RETURN) ===================
    t_start = s.T
    debts = prior["debts"]
    # 1. Reverse outer 7 frames + frame-7 tau update (84 T inner + 1,666 T outer)
    sig = [s.alloc(12), s.alloc(12)]
    sim_add_reg(s, Y0[2], sig[0]); sim_add_reg(s, Y1[2], sig[1])
    for _, _, _, _, h01, _, h11 in outer_frames:
        sim_add_reg(s, h01, sig[0]); sim_add_reg(s, h11, sig[1])
    t_out = s.T
    sim_centre_outer_frames(s, outer_frames, [Y0[0], Y1[0]], sig, reverse=True)
    outer_T = s.T - t_out
    s.product(r1_reg, sig[0], Y0[0])                    # 42 T
    s.product(r1_reg, sig[1], Y1[0])                    # 42 T
    sim_add_reg(s, Y0[2], sig[0]); sim_add_reg(s, Y1[2], sig[1])
    s.release(sig[1]); s.release(sig[0])
    # 2. Recompute xi = c0/c1 & settle forward m_inv_c1_2 + undo Step 5 (358 T)
    inv_c1 = sim_fresh64(s, c[1])                       # 64 T
    s.pay(debts["m_inv_c1_2"], s.get(inv_c1))           # 0 T!
    m_rc0 = sim_mul_keep(s, inv_c1, c[0])               # 42 T: c[0] = xi
    s.product(c[0], Y0[2], Y0[1])                       # 42 T
    s.product(c[0], Y1[2], Y1[1])                       # 42 T
    m_rh00 = sim_mul_keep(s, c[1], Y0[1])               # 42 T
    m_rh01 = sim_mul_keep(s, c[1], Y0[2])               # 42 T
    m_rh10 = sim_mul_keep(s, c[1], Y1[1])               # 42 T
    m_rh11 = sim_mul_keep(s, c[1], Y1[2])               # 42 T
    s.pay(debts["m_old_h00"], s.get(Y0[1]))
    s.pay(debts["m_old_h01"], s.get(Y0[2]))
    s.pay(debts["m_old_h10"], s.get(Y1[1]))
    s.pay(debts["m_old_h11"], s.get(Y1[2]))
    s.pay(m_rh00, B76.fields_mul(s.get(Y0[1]), s.get(inv_c1)))  # 0 T!
    s.pay(m_rh01, B76.fields_mul(s.get(Y0[2]), s.get(inv_c1)))  # 0 T!
    s.pay(m_rh10, B76.fields_mul(s.get(Y1[1]), s.get(inv_c1)))  # 0 T!
    s.pay(m_rh11, B76.fields_mul(s.get(Y1[2]), s.get(inv_c1)))  # 0 T!
    m_inv_c1_r = s.hmr(inv_c1)                          # 0 T
    # 3. Undo outer2x2 (154 T)
    sim_outer2x2_154(s, b[1], b[2], Y0[0], Y1[0], Y0[1], Y1[1], Y0[2], Y1[2])
    # 4. Undo Step 3: d = b(xi), multiply Y[k][0] by d, qphase83(d) settles m_inv_d (251 T)
    d_reg = s.alloc(12)
    sim_add_reg(s, b[0], d_reg)
    s.product(b[1], c[0], d_reg)                        # 42 T
    sim_sq12(s, c[0], False)
    s.product(b[2], c[0], d_reg)                        # 42 T
    sim_sq12(s, c[0], True)
    m_rtau0 = sim_mul_keep(s, d_reg, Y0[0])             # 42 T
    m_rtau1 = sim_mul_keep(s, d_reg, Y1[0])             # 42 T
    s.pay(debts["m_old_tau0"], s.get(Y0[0]))
    s.pay(debts["m_old_tau1"], s.get(Y1[0]))
    sim_qphase83(s, d_reg, [(Y0[0], m_rtau0), (Y1[0], m_rtau1)], debts["m_inv_d"], drop_tag=drop_tag)  # 83 T
    xi_sq_pl = B76.linear_cols(s.get(c[0]), tuple(int(SQ[1 << j]) for j in range(12)))
    d_val_pl = [
        x ^ y ^ z
        for x, y, z in zip(
            s.get(b[0]),
            B76.fields_mul(s.get(b[1]), s.get(c[0])),
            B76.fields_mul(s.get(b[2]), xi_sq_pl),
        )
    ]
    s.pay(s.hmr(d_reg), d_val_pl)                       # 0 T
    # 5. Undo y_k(xi) (168 T)
    sim_sq12(s, c[0], False)
    s.product(c[0], Y0[2], Y0[0])                       # 42 T
    s.product(c[0], Y1[2], Y1[0])                       # 42 T
    sim_sq12(s, c[0], True)
    s.product(c[0], Y0[1], Y0[0])                       # 42 T
    s.product(c[0], Y1[1], Y1[0])                       # 42 T
    # 6. Restore c[0] = xi -> c0 and settle m_inv_c1_r (125 T)
    m_rxi = sim_mul_keep(s, c[1], c[0])                 # 42 T
    s.pay(m_rc0, s.get(c[0]))
    sim_qphase83(s, c[1], [(c[0], m_rxi)], m_inv_c1_r)  # 83 T
    inner_T = (s.T - t_start) - outer_T
    assert inner_T == 1140
    return dict(inner_T=inner_T, outer_T=outer_T)


# =============================================================================
# 7. Exact #76 Baseline, Displaced-Operation Ledger & Crossover Cost Model
# =============================================================================
def audit_76_displaced_ledger():
    res76 = load_json(ARCHIVE76 / "RESULTS.json")
    intake = load_json(LAB / "audit" / "intake.json")
    levels = list(csv.DictReader((LAB / "audit" / "levels.csv").open(encoding="utf-8")))
    assert tuple(res76["converter_places"]) == PLACES_76
    assert res76["Q"] == 889
    assert res76["official"]["verified_shots"] == 307200
    assert res76["official"]["value_errors"] == 0 and res76["official"]["phase_errors"] == 0
    s_means = res76["official"]["stage_means"]
    s3_fwd_charged = s_means["converter"]
    s3_ret_charged = s_means["converter_return"]
    s3_both_charged = s3_fwd_charged + s3_ret_charged
    s3_fwd_static = intake["VERIFIED"]["stages_static"]["converter"]
    s3_ret_static = intake["VERIFIED"]["stages_static"]["converter_return"]
    s3_both_static = s3_fwd_static + s3_ret_static
    assert s3_fwd_static == 41921 and s3_ret_static == 47038 and s3_both_static == 88959
    R0 = res76["official"]["mean_score"] / (889 ** 2 * res76["official"]["mean_T"])
    max_total_300B = 300e9 / (R0 * 889 ** 2)
    other_stages_T = res76["official"]["mean_T"] - s3_both_charged
    target_s3_300B = max_total_300B - other_stages_T
    gap_to_300B = s3_both_charged - target_s3_300B
    gap_to_dev86900 = s3_both_charged - 86900.0

    # Exact per-level #76 displaced T-counts verified against intake.json + levels.csv + source76
    # Per level i in {5, 6, 7} (n = 7, 5, 3):
    #   fwd: ratio(289) + scalar_c(2*42*(n-1)) + lower(655) + scalar_payload(2*42*(n-2))
    #        + scalar_e(0 if n==3 else 2*42*(n-2)) + direct_cross(cross_one_way[i])
    #        + retire(99) + upper(571) + centre_frame(238)
    #   ret: upper(557) + scalar_c(2*42*(n-1)) + ratio(289) + direct_cross(cross_one_way[i])
    #        + scalar_e(0 if n==3 else 2*42*(n-2)) + scalar_payload(2*42*(n-2))
    #        + lower(515) + single_return(317) + centre_frame(238)
    #   leaf_div (included once at L >= 1): fwd 190, ret 202 (total 392)
    #   Analytical conditional charged saving per level in return:
    #     lower stream(3): 19/64 + 75/2^72, single_return stream(1): 19/64 + 75/2^24 -> 38/64 + 75/2^24 = 0.59375447 T
    cond_save_per_level = 38 / 64 + 75 / (1 << 24)
    by_level = {}
    for row in levels:
        i = int(row["level"])
        n = int(row["n"])
        sc = int(row["scalar_c"]) // 2
        se = int(row["scalar_e"]) // 2
        sp = int(row["scalar_payload"]) // 2
        cr = int(row["cross_one_way"])
        if i in (5, 6, 7):
            fwd = 289 + sc + 655 + sp + se + cr + 99 + 571 + 238
            ret = 557 + sc + 289 + cr + se + sp + 515 + 317 + 238
            by_level[i] = dict(
                level=i,
                n=n,
                fwd_static=fwd,
                ret_static=ret,
                both_static=fwd + ret,
                ret_charged_expected=ret - cond_save_per_level,
                both_charged_expected=fwd + ret - cond_save_per_level,
                gf24_div_both=289 + 655 + 99 + 571 + 557 + 289 + 515 + 317,
                poly_sweeps_both=2 * (sc + se + sp),
                cross_both=2 * cr,
                centre_frame_both=476,
            )
    assert by_level[7]["fwd_static"] + 190 == 2294
    assert by_level[7]["ret_static"] + 202 == 2370
    assert by_level[6]["fwd_static"] == 3088 and by_level[6]["ret_static"] == 3152
    assert by_level[5]["fwd_static"] == 3790 and by_level[5]["ret_static"] == 3854

    displaced = {}
    for L in (1, 2, 3):
        lvls = list(range(8 - L, 8))
        fwd = 190 + sum(by_level[i]["fwd_static"] for i in lvls)
        ret = 202 + sum(by_level[i]["ret_static"] for i in lvls)
        chg = fwd + ret - L * cond_save_per_level
        displaced[f"L{L}"] = dict(
            L=L,
            inner_n=2 * L + 1,
            levels=lvls,
            fwd_static=fwd,
            ret_static=ret,
            both_static=fwd + ret,
            both_charged_expected=round(chg, 6),
        )
    assert displaced["L1"]["both_static"] == 4664
    assert displaced["L2"]["both_static"] == 10904
    assert displaced["L3"]["both_static"] == 18548
    # Hybrid Scalar-c L=1 displaced sub-block inside level 7:
    # fwd: lower(655) + retire Q(99) + scalar_payload(84) + leaf_div(190) + centre_frame7(238) = 1,266
    # ret: lower(515) + ratio Q reentry(289) + scalar_payload(84) + leaf_div(202) + centre_frame7(238) = 1,328
    hybrid_c_displaced = dict(
        fwd_static=1266,
        ret_static=1328,
        both_static=2594,
        both_charged_expected=round(2594 - 19 / 64, 6),
    )

    return dict(
        certified_76=dict(
            score_B=round(res76["official"]["mean_score"] / 1e9, 9),
            mean_T=res76["official"]["mean_T"],
            Q=889,
            s3_fwd_charged=s3_fwd_charged,
            s3_ret_charged=s3_ret_charged,
            s3_both_charged=s3_both_charged,
            s3_both_static=s3_both_static,
            target_s3_300B=round(target_s3_300B, 6),
            gap_to_300B=round(gap_to_300B, 6),
            gap_to_dev86900=round(gap_to_dev86900, 6),
        ),
        by_level=by_level,
        displaced=displaced,
        hybrid_c_displaced=hybrid_c_displaced,
    )


# =============================================================================
# 8. Synthetic Singular Witness Suite (All 6 Degeneracy Classes at L=1)
# =============================================================================
def run_singular_witness_suite():
    """Construct exact coprime (a, b) instances at L=1 (n=3) hitting EVERY degeneracy class:
    1) [b]_Q7 = 0 (R28/R29 quadratic pivot failure: b = beta * Q7!)
    2) [c]_Q7 = 0 (second quadratic pivot failure — impossible for coprime n=3, test a_3=0 instead!)
    3) a_3 = 0 (degree drop on a; deg a = 2, deg b = 2)
    4) b_2 = 0 (scalar pivot b_2 = 0; deg a = 3, deg b = 1)
    5) r_1 = 0 (scalar degree-2 jump at B_2(b, r); deg r = 0)
    6) c_1 = 0 (Hybrid Scalar-c pivot failure: c = (a+r*b)/Q7 is constant)
    7) b_2 = 0 and b_1 = 0 (degree-3 scalar jump: b = constant)
    Verify Universal Bridge (tilde_B_3) passes 100%, Resultant Involution passes all b2!=0,
    Root-rho passes [b]_Q7=0, a_3=0, c_1=0, and Hybrid Scalar-c passes a_3=0, b_2=0, r_1=0!
    """
    d7 = PLACES_76[7]
    Q7 = [d7, 1, 1]
    rng = np.random.default_rng(20261229)

    def rand_nz():
        return int(rng.integers(1, 4096))

    def rand_any():
        return int(rng.integers(0, 4096))

    def make_case(name: str, a: list[int], b: list[int]):
        assert len(a) == 4 and len(b) == 3
        # Verify coprime and invariant max(deg a, 1+deg b) == 3
        M = build_tilde_B_matrix_scalar(a, b, 1)
        y0 = [rand_any() for _ in range(3)]
        y1 = [rand_any() for _ in range(3)]
        rhs = np.array([y0, y1], dtype=I32).T  # 3 x 2
        sol = solve_gf_linear_single(M, rhs)   # proves tilde_B_3 invertible => coprime!
        a_arr = np.array(a, dtype=I32)[:, None]
        b_arr = np.array(b, dtype=I32)[:, None]
        Y0_arr = np.array(y0, dtype=I32)[:, None]
        Y1_arr = np.array(y1, dtype=I32)[:, None]
        # Bridge outputs (ground truth defined by Master Polynomial Equation P*y = a*U + b*(V+P*tau))
        T_ref, tau_ref, sig_ref = [], [], []
        for k in range(2):
            w_hat = sol[:2, k:k + 1]
            tau_t = sol[2, k:k + 1]
            T_crt, tau_in, sig_in = bridge_packet_from_w_tau(a_arr, b_arr, w_hat, tau_t, 1)
            T_ref.append(T_crt)
            tau_ref.append(tau_in)
            sig_ref.append(sig_in)
        # Verify Master Equation directly on this singular witness!
        T_crt_nested = [[None, None] for _ in range(8)]
        T_crt_nested[7] = [(T_ref[0][0], T_ref[0][1]), (T_ref[1][0], T_ref[1][1])]
        verify_master_and_bridge_batch(a_arr, b_arr, Y0_arr, Y1_arr, T_crt_nested, tau_ref, sig_ref, 1)

        # Test each candidate solver's applicability & exact match
        rb = vec_mod_quad(b_arr, d7)
        quad_b_zero = bool((rb[0][0] == 0) and (rb[1][0] == 0))
        rho_res = solve_root_rho_L1_word(a_arr, b_arr, Y0_arr, Y1_arr)
        inv_ok = False
        if not rho_res["z_b2"][0]:
            for k in range(2):
                assert np.array_equal(rho_res["outs_inv"][k][0], T_ref[k])
                assert np.array_equal(rho_res["outs_inv"][k][1], tau_ref[k])
                assert np.array_equal(rho_res["outs_inv"][k][2], sig_ref[k])
            inv_ok = True
        rho_ok = False
        if rho_res["reg"][0]:
            for k in range(2):
                assert np.array_equal(rho_res["outs_rho"][k][0], T_ref[k])
                assert np.array_equal(rho_res["outs_rho"][k][1], tau_ref[k])
                assert np.array_equal(rho_res["outs_rho"][k][2], sig_ref[k])
            rho_ok = True
        hyb_ok = False
        c1_zero = None
        if not quad_b_zero:
            hyb_res = solve_hybrid_scalar_c_L1_word(a_arr, b_arr, Y0_arr, Y1_arr)
            c1_zero = bool(hyb_res["z_c1"][0])
            if hyb_res["reg"][0]:
                for k in range(2):
                    T7 = np.vstack([hyb_res["outs"][k][1][0], hyb_res["outs"][k][1][1]])
                    assert np.array_equal(T7, T_ref[k])
                    assert np.array_equal(hyb_res["outs"][k][2], tau_ref[k])
                    assert np.array_equal(hyb_res["outs"][k][3], sig_ref[k])
                hyb_ok = True
        return dict(
            name=name,
            quad_b_zero=quad_b_zero,
            a3_zero=bool(a[3] == 0),
            b2_zero=bool(b[2] == 0),
            r1_zero=bool(rho_res["z_r1"][0]),
            c1_zero=c1_zero,
            universal_bridge_exact=True,
            resultant_involution_exact=inv_ok,
            root_rho_exact=rho_ok,
            hybrid_scalar_c_exact=hyb_ok,
        )

    # 1) [b]_Q7 = 0 (R28/R29 witness: b = beta * Q7)
    beta = rand_nz()
    b_sing = [smul(beta, c) for c in Q7]
    a_sing = [rand_nz(), rand_any(), rand_any(), rand_nz()]  # a not div by Q7
    # 2) a_3 = 0 (deg a = 2, deg b = 2, coprime)
    a_deg2 = [rand_nz(), rand_nz(), rand_nz(), 0]
    b_deg2 = [rand_nz(), rand_nz(), rand_nz()]
    # 3) b_2 = 0 (deg a = 3, deg b = 1)
    a_b2z = [rand_nz(), rand_nz(), rand_nz(), rand_nz()]
    b_b2z = [rand_nz(), rand_nz(), 0]
    # 4) r_1 = 0 (a = (q1 X + q0)*b + r0, r0 != 0)
    b_r1z = [rand_nz(), rand_nz(), rand_nz()]
    q_r1z = [rand_nz(), rand_nz()]
    a_r1z = poly_add_s(poly_mul_s(q_r1z, b_r1z), [rand_nz()])
    # 5) c_1 = 0 (a = Q7 * c0 + r * b with c0 != 0)
    b_c1z = [rand_nz(), rand_nz(), rand_nz()]
    r_c1z = [rand_nz(), rand_nz()]
    c0_val = rand_nz()
    a_c1z = poly_add_s([smul(c0_val, x) for x in Q7], poly_mul_s(r_c1z, b_c1z))
    # 6) b_2 = b_1 = 0 (constant b = b0 != 0)
    a_bconst = [rand_nz(), rand_nz(), rand_nz(), rand_nz()]
    b_bconst = [rand_nz(), 0, 0]

    cases = [
        make_case("quad_b_zero_R29", a_sing, b_sing),
        make_case("a3_zero", a_deg2, b_deg2),
        make_case("b2_zero", a_b2z, b_b2z),
        make_case("r1_zero_jump2", a_r1z, b_r1z),
        make_case("c1_zero_hybrid", a_c1z, b_c1z),
        make_case("b_const_jump3", a_bconst, b_bconst),
    ]
    assert cases[0]["quad_b_zero"] and cases[0]["root_rho_exact"] and cases[0]["resultant_involution_exact"]
    assert cases[1]["a3_zero"] and cases[1]["root_rho_exact"] and cases[1]["hybrid_scalar_c_exact"]
    assert cases[2]["b2_zero"] and cases[2]["hybrid_scalar_c_exact"] and not cases[2]["root_rho_exact"]
    assert cases[3]["r1_zero"] and cases[3]["resultant_involution_exact"] and cases[3]["hybrid_scalar_c_exact"] and not cases[3]["root_rho_exact"]
    assert cases[4]["c1_zero"] and cases[4]["root_rho_exact"] and not cases[4]["hybrid_scalar_c_exact"]
    assert cases[5]["b2_zero"] and cases[5]["universal_bridge_exact"]
    return cases


# =============================================================================
# 9. Full Gate-Level Bit-Plane Verification Harness (Peak Q = 889, 13 Spectators)
# =============================================================================
def run_gate_batch_root_rho(a_b, b_b, Y0_b, Y1_b, frames_outer, T7_ref, tau_out_ref, hp_outer_ref,
                            drop_tag: str = ""):
    """Run Gate Circuit 1 (Root-rho L=1 + outer-7-frame centre) on a batch of B regular lanes
    at EXACT Q = 889 (71 words = 852 Q active + 13 #76 external spectators + 24 scratch = 889 Q)."""
    B = a_b.shape[1]
    assert B > 0
    # Pack 71 words (852 Q) + 13 external spectator qubits = 865 occupied wires, cap = 889 (+24 scratch!)
    # Word allocation (all disjoint, inside 0..70):
    #   0..3   : a[0..3] (4 words)
    #   4..6   : b[0..2] (3 words)
    #   7..9   : Y0[0..2] (3 words)
    #   10..12 : Y1[0..2] (3 words)
    #   13..61 : 7 outer frames * 7 words each = 49 words (r1, q0, q1, h00, h01, h10, h11)
    #   62..70 : 9 untouched inner/outer spectator data words (108 Q) + 13 extra spectator bits -> 865 occupied Q!
    words = np.zeros((B, 71), dtype=Z)
    for j in range(4):
        words[:, j] = a_b[j].astype(Z)
    for j in range(3):
        words[:, 4 + j] = b_b[j].astype(Z)
        words[:, 7 + j] = Y0_b[j].astype(Z)
        words[:, 10 + j] = Y1_b[j].astype(Z)
    for f_i in range(7):
        base = 13 + 7 * f_i
        _, _, rf, qf, _, _, _, hsf = frames_outer[f_i]
        words[:, base + 0] = rf[1].astype(Z)
        words[:, base + 1] = qf[0].astype(Z)
        words[:, base + 2] = qf[1].astype(Z)
        words[:, base + 3] = hsf[0][0].astype(Z)
        words[:, base + 4] = hsf[0][1].astype(Z)
        words[:, base + 5] = hsf[1][0].astype(Z)
        words[:, base + 6] = hsf[1][1].astype(Z)
    # Deterministic nonzero spectator values in words 62..70
    for j in range(62, 71):
        words[:, j] = ((np.arange(B, dtype=np.uint32) * (17 * j + 3) + 29 * j) & 4095).astype(Z)

    s = B76.Sim(words, 889)
    # Occupy the 13 external #76 spectator wires (852..864) with arbitrary deterministic data!
    ext13 = s.alloc(13)
    assert s.live == 865
    ext13_vals = [
        B76.pack_planes(((np.arange(B, dtype=np.uint32) * (13 * k + 5) + k) & 1).astype(Z)[:, None])[0]
        for k in range(13)
    ]
    s.set(ext13, ext13_vals)
    init_state = s.v[:865].copy()

    def wreg(idx: int) -> list[int]:
        return list(range(12 * idx, 12 * (idx + 1)))

    a_r = [wreg(j) for j in range(4)]
    b_r = [wreg(4 + j) for j in range(3)]
    Y0_r = [wreg(7 + j) for j in range(3)]
    Y1_r = [wreg(10 + j) for j in range(3)]
    o_frames = [tuple(wreg(13 + 7 * f_i + k) for k in range(7)) for f_i in range(7)]

    # --- FORWARD ---
    fwd = circuit_root_rho_L1(s, a_r, b_r, Y0_r, Y1_r, o_frames, reverse=False, drop_tag=drop_tag)
    assert s.live == 865 and s.peak == 889
    # Verify exact midpoint values on ALL 865 live qubits (a, b, spectators unchanged; Y & outer h' exact!)
    assert s.get(ext13) == ext13_vals
    for j in range(62, 71):
        assert s.v[12 * j:12 * (j + 1)] == init_state[12 * j:12 * (j + 1)]
    for j in range(7):  # a[0..3] and b[0..2] MUST be restored identically!
        assert s.v[12 * j:12 * (j + 1)] == init_state[12 * j:12 * (j + 1)]
    want_mid = np.zeros((B, 6 + 7 * 4), dtype=Z)
    want_mid[:, 0] = T7_ref[0][0].astype(Z)
    want_mid[:, 1] = T7_ref[0][1].astype(Z)
    want_mid[:, 2] = tau_out_ref[0].astype(Z)
    want_mid[:, 3] = T7_ref[1][0].astype(Z)
    want_mid[:, 4] = T7_ref[1][1].astype(Z)
    want_mid[:, 5] = tau_out_ref[1].astype(Z)
    for f_i in range(7):
        want_mid[:, 6 + 4 * f_i + 0] = hp_outer_ref[f_i][0][0].astype(Z)
        want_mid[:, 6 + 4 * f_i + 1] = hp_outer_ref[f_i][0][1].astype(Z)
        want_mid[:, 6 + 4 * f_i + 2] = hp_outer_ref[f_i][1][0].astype(Z)
        want_mid[:, 6 + 4 * f_i + 3] = hp_outer_ref[f_i][1][1].astype(Z)
    mid_wires = sum(Y0_r + Y1_r, []) + sum(
        [h00 + h01 + h10 + h11 for _, _, _, h00, h01, h10, h11 in o_frames], []
    )
    want_planes = B76.pack_planes(want_mid)
    assert s.get(mid_wires) == want_planes
    # Arbitrary bilinear phase probe across all output registers (simulating downstream Chien + outer cross)
    probe_phase = 0
    for idx in range(0, len(mid_wires), 7):
        w1 = mid_wires[idx]
        w2 = mid_wires[(idx + 53) % len(mid_wires)]
        s.phase ^= s.v[w1] & s.v[w2]
        probe_phase ^= want_planes[idx] & want_planes[(idx + 53) % len(mid_wires)]
    assert s.phase == probe_phase
    pending_before_ret = s.open

    # --- RETURN ---
    ret = circuit_root_rho_L1(s, a_r, b_r, Y0_r, Y1_r, o_frames, reverse=True, prior=fwd, drop_tag=drop_tag)
    assert s.live == 865 and s.peak == 889
    assert s.open == 0
    assert s.v[:865] == init_state
    assert all(v == 0 for v in s.v[865:])
    assert s.phase == probe_phase
    return dict(
        shots=B,
        peak_Q=s.peak,
        fwd_inner_T=fwd["inner_T"],
        ret_inner_T=ret["inner_T"],
        both_inner_T=fwd["inner_T"] + ret["inner_T"],
        outer_centre_T_each_way=fwd["outer_T"],
        pending_hmr_bits=pending_before_ret,
        total_hmr_bits=s.H,
        hmr_bit_lane_pairs=s.pairs,
    )


def run_gate_batch_hybrid_c(r1_b, c_b, b_b, Y0_b, Y1_b, frames_outer, hp7_ref, tau_out_ref, hp_outer_ref,
                            drop_tag: str = ""):
    """Run Gate Circuit 2 (Hybrid Scalar-c L=1 + outer-7-frame centre) at EXACT Q = 889."""
    B = b_b.shape[1]
    assert B > 0
    words = np.zeros((B, 71), dtype=Z)
    words[:, 0] = r1_b.astype(Z)
    words[:, 1] = c_b[0].astype(Z)
    words[:, 2] = c_b[1].astype(Z)
    for j in range(3):
        words[:, 3 + j] = b_b[j].astype(Z)
        words[:, 6 + j] = Y0_b[j].astype(Z)
        words[:, 9 + j] = Y1_b[j].astype(Z)
    for f_i in range(7):
        base = 12 + 7 * f_i
        _, _, rf, qf, _, _, _, hsf = frames_outer[f_i]
        words[:, base + 0] = rf[1].astype(Z)
        words[:, base + 1] = qf[0].astype(Z)
        words[:, base + 2] = qf[1].astype(Z)
        words[:, base + 3] = hsf[0][0].astype(Z)
        words[:, base + 4] = hsf[0][1].astype(Z)
        words[:, base + 5] = hsf[1][0].astype(Z)
        words[:, base + 6] = hsf[1][1].astype(Z)
    for j in range(61, 71):
        words[:, j] = ((np.arange(B, dtype=np.uint32) * (19 * j + 7) + 11 * j) & 4095).astype(Z)

    s = B76.Sim(words, 889)
    ext13 = s.alloc(13)
    assert s.live == 865
    ext13_vals = [
        B76.pack_planes(((np.arange(B, dtype=np.uint32) * (11 * k + 3) + k) & 1).astype(Z)[:, None])[0]
        for k in range(13)
    ]
    s.set(ext13, ext13_vals)
    init_state = s.v[:865].copy()

    def wreg(idx: int) -> list[int]:
        return list(range(12 * idx, 12 * (idx + 1)))

    r1_r = wreg(0)
    c_r = [wreg(1), wreg(2)]
    b_r = [wreg(3), wreg(4), wreg(5)]
    Y0_r = [wreg(6), wreg(7), wreg(8)]
    Y1_r = [wreg(9), wreg(10), wreg(11)]
    o_frames = [tuple(wreg(12 + 7 * f_i + k) for k in range(7)) for f_i in range(7)]

    fwd = circuit_hybrid_scalar_c_L1(s, r1_r, c_r, b_r, Y0_r, Y1_r, o_frames, reverse=False, drop_tag=drop_tag)
    assert s.live == 865 and s.peak == 889
    assert s.get(ext13) == ext13_vals
    for j in range(6):  # r1, c[0..1], b[0..2] unchanged!
        assert s.v[12 * j:12 * (j + 1)] == init_state[12 * j:12 * (j + 1)]
    for j in range(61, 71):
        assert s.v[12 * j:12 * (j + 1)] == init_state[12 * j:12 * (j + 1)]
    want_mid = np.zeros((B, 6 + 7 * 4), dtype=Z)
    want_mid[:, 0] = tau_out_ref[0].astype(Z)
    want_mid[:, 1] = hp7_ref[0][0].astype(Z)
    want_mid[:, 2] = hp7_ref[0][1].astype(Z)
    want_mid[:, 3] = tau_out_ref[1].astype(Z)
    want_mid[:, 4] = hp7_ref[1][0].astype(Z)
    want_mid[:, 5] = hp7_ref[1][1].astype(Z)
    for f_i in range(7):
        want_mid[:, 6 + 4 * f_i + 0] = hp_outer_ref[f_i][0][0].astype(Z)
        want_mid[:, 6 + 4 * f_i + 1] = hp_outer_ref[f_i][0][1].astype(Z)
        want_mid[:, 6 + 4 * f_i + 2] = hp_outer_ref[f_i][1][0].astype(Z)
        want_mid[:, 6 + 4 * f_i + 3] = hp_outer_ref[f_i][1][1].astype(Z)
    mid_wires = sum(Y0_r + Y1_r, []) + sum(
        [h00 + h01 + h10 + h11 for _, _, _, h00, h01, h10, h11 in o_frames], []
    )
    want_planes = B76.pack_planes(want_mid)
    assert s.get(mid_wires) == want_planes
    probe_phase = 0
    for idx in range(0, len(mid_wires), 7):
        w1 = mid_wires[idx]
        w2 = mid_wires[(idx + 47) % len(mid_wires)]
        s.phase ^= s.v[w1] & s.v[w2]
        probe_phase ^= want_planes[idx] & want_planes[(idx + 47) % len(mid_wires)]
    assert s.phase == probe_phase
    pending_before_ret = s.open

    ret = circuit_hybrid_scalar_c_L1(s, r1_r, c_r, b_r, Y0_r, Y1_r, o_frames, reverse=True, prior=fwd, drop_tag=drop_tag)
    assert s.live == 865 and s.peak == 889 and s.open == 0
    assert s.v[:865] == init_state and all(v == 0 for v in s.v[865:]) and s.phase == probe_phase
    return dict(
        shots=B,
        peak_Q=s.peak,
        fwd_inner_T=fwd["inner_T"],
        ret_inner_T=ret["inner_T"],
        both_inner_T=fwd["inner_T"] + ret["inner_T"],
        outer_centre_T_each_way=fwd["outer_T"],
        pending_hmr_bits=pending_before_ret,
        total_hmr_bits=s.H,
        hmr_bit_lane_pairs=s.pairs,
    )


# =============================================================================
# 10. Main End-to-End Execution Across ALL 103,078 Real #76 Rows
# =============================================================================
def main():
    _outer2x2_terms_154()  # exhaustively verifies 576 basis pairs
    ledger = audit_76_displaced_ledger()
    singular_cases = run_singular_witness_suite()

    tape_path = LAB / "free_width_arch_06" / "tmp" / "tape.npy"
    tape = np.load(tape_path, mmap_mode="r", allow_pickle=False)
    assert tape.shape == (103078, 141) and tape.dtype == np.uint16
    U76 = B76.build_76_tables()["U"]

    groups_spec = (
        ("historical", 102400, 102414),
        ("directed", 102414, 103078),
        ("weighted", 0, 102400),
    )

    domain_stats = {}
    gate_rho_agg = dict(shots=0, hmr_bit_lane_pairs=0, peak_Q=0)
    gate_hyb_agg = dict(shots=0, hmr_bit_lane_pairs=0, peak_Q=0)
    neg_controls = {}
    first_rho_zero_sample = None
    first_hyb_zero_sample = None

    for gname, start_idx, end_idx in groups_spec:
        st = dict(
            rows=end_idx - start_idx,
            passed_S1_S2=0,
            s1_s2_failures=Counter(),
            quad_pivots_zero=0,
            master_and_bridge_exact_L1_L2_L3=0,
            end_to_end_K_verified=0,
            L1_root_rho=dict(regular=0, b2_zero=0, r1_zero=0, a3_zero=0, exact_regular=0),
            L1_resultant_involution=dict(regular_b2_nz=0, exact=0),
            L1_hybrid_scalar_c=dict(regular=0, c1_zero=0, exact_regular=0),
            L2_scalar_ldlt=dict(regular=0, zero_hits=Counter(), exact_regular=0),
            L3_scalar_ldlt=dict(regular=0, zero_hits=Counter(), exact_regular=0),
            gate_root_rho_shots=0,
            gate_hybrid_c_shots=0,
        )
        h_raw = hashlib.sha256()
        h_K = hashlib.sha256()

        for offset in range(start_idx, end_idx, 2048):
            sl = np.array(tape[offset:min(offset + 2048, end_idx), :70], dtype=Z)
            h_raw.update(np.ascontiguousarray(sl, dtype="<u2").tobytes())
            errs, D_out, N_out, _, _ = B76.run_76_batch(sl.T.astype(I32))
            for e in errs:
                if e:
                    st["s1_s2_failures"][e] += 1
            keep = np.flatnonzero([not e for e in errs])
            if len(keep) == 0:
                continue
            D_k = D_out[:, keep]
            N_k = N_out[:, keep]
            assert B76.verify_congruence_batch(sl[keep].T.astype(I32), D_k, N_k, U76) == 0
            st["passed_S1_S2"] += len(keep)

            ref = run_76_converter_reference(D_k, N_k)
            # Verify end-to-end K on ALL passing rows (exact D'*K == M*N mod D across ALL 103,004 rows!)
            K_ref = finish_K_from_T_tau(ref["A0"], ref["B0"], ref["qt"], ref["H"], ref["T_crt"], ref["tau_out"])
            h_K.update(np.ascontiguousarray(K_ref.T, dtype="<u2").tobytes())
            verify_DK_eq_MN_mod_D(D_k, N_k, K_ref)
            st["end_to_end_K_verified"] += len(keep)

            # Verify Master Polynomial Theorem + Universal P-to-X^(2L) Bridge for ALL L in {1, 2, 3}
            for L in (1, 2, 3):
                s0 = 8 - L
                a_i, b_i, y0_i, y1_i = ref["level_states"][s0]
                tau_r, sig_r = ref["boundary_tau_sig"][s0]
                verify_master_and_bridge_batch(a_i, b_i, y0_i, y1_i, ref["T_crt"], tau_r, sig_r, L)
            st["master_and_bridge_exact_L1_L2_L3"] += len(keep)

            # L=1 word tests: Root-rho, Resultant Involution, Hybrid Scalar-c
            a7, b7, y0_7, y1_7 = ref["level_states"][7]
            tau7_r, sig7_r = ref["boundary_tau_sig"][7]
            st["L1_root_rho"]["a3_zero"] += int((a7[3] == 0).sum())
            rho_w = solve_root_rho_L1_word(a7, b7, y0_7, y1_7)
            st["L1_root_rho"]["b2_zero"] += int(rho_w["z_b2"].sum())
            st["L1_root_rho"]["r1_zero"] += int(rho_w["z_r1"].sum())
            reg_rho = rho_w["reg"]
            st["L1_root_rho"]["regular"] += int(reg_rho.sum())
            for k in range(2):
                T7_ref_k = np.vstack([ref["T_crt"][7][k][0], ref["T_crt"][7][k][1]])
                assert np.array_equal(rho_w["outs_rho"][k][0][:, reg_rho], T7_ref_k[:, reg_rho])
                assert np.array_equal(rho_w["outs_rho"][k][1][reg_rho], tau7_r[k][reg_rho])
                assert np.array_equal(rho_w["outs_rho"][k][2][reg_rho], sig7_r[k][reg_rho])
                nz_b2 = ~rho_w["z_b2"]
                assert np.array_equal(rho_w["outs_inv"][k][0][:, nz_b2], T7_ref_k[:, nz_b2])
                assert np.array_equal(rho_w["outs_inv"][k][1][nz_b2], tau7_r[k][nz_b2])
                assert np.array_equal(rho_w["outs_inv"][k][2][nz_b2], sig7_r[k][nz_b2])
            st["L1_root_rho"]["exact_regular"] += int(reg_rho.sum())
            st["L1_resultant_involution"]["regular_b2_nz"] += int((~rho_w["z_b2"]).sum())
            st["L1_resultant_involution"]["exact"] += int((~rho_w["z_b2"]).sum())

            hyb_w = solve_hybrid_scalar_c_L1_word(a7, b7, y0_7, y1_7)
            reg_hyb = hyb_w["reg"]
            st["L1_hybrid_scalar_c"]["c1_zero"] += int(hyb_w["z_c1"].sum())
            st["L1_hybrid_scalar_c"]["regular"] += int(reg_hyb.sum())
            for k in range(2):
                hp7_ref_k = ref["hp"][7][k]
                assert np.array_equal(hyb_w["outs"][k][0][0][reg_hyb], hp7_ref_k[0][reg_hyb])
                assert np.array_equal(hyb_w["outs"][k][0][1][reg_hyb], hp7_ref_k[1][reg_hyb])
                assert np.array_equal(hyb_w["outs"][k][2][reg_hyb], tau7_r[k][reg_hyb])
                assert np.array_equal(hyb_w["outs"][k][3][reg_hyb], sig7_r[k][reg_hyb])
            st["L1_hybrid_scalar_c"]["exact_regular"] += int(reg_hyb.sum())

            # Capture first genuine weighted zero-pivot sample for honest negative domain control!
            if gname == "weighted" and first_rho_zero_sample is None and (~reg_rho).any():
                idx0 = int(np.flatnonzero(~reg_rho)[0])
                first_rho_zero_sample = (
                    offset + int(keep[idx0]),
                    bool(rho_w["z_b2"][idx0]),
                    bool(rho_w["z_r1"][idx0]),
                    a7[:, idx0:idx0 + 1].copy(),
                    b7[:, idx0:idx0 + 1].copy(),
                    y0_7[:, idx0:idx0 + 1].copy(),
                    y1_7[:, idx0:idx0 + 1].copy(),
                    [(None, None, (fr[2][0][idx0:idx0 + 1], fr[2][1][idx0:idx0 + 1]),
                      (fr[3][0][idx0:idx0 + 1], fr[3][1][idx0:idx0 + 1]), None, None, None,
                      [(fr[7][0][0][idx0:idx0 + 1], fr[7][0][1][idx0:idx0 + 1]),
                       (fr[7][1][0][idx0:idx0 + 1], fr[7][1][1][idx0:idx0 + 1])])
                     for fr in ref["frames"][:7]],
                    [(ref["T_crt"][7][0][0][idx0:idx0 + 1], ref["T_crt"][7][0][1][idx0:idx0 + 1]),
                     (ref["T_crt"][7][1][0][idx0:idx0 + 1], ref["T_crt"][7][1][1][idx0:idx0 + 1])],
                    [ref["tau_out"][0][idx0:idx0 + 1], ref["tau_out"][1][idx0:idx0 + 1]],
                    [[(ref["hp"][f_i][0][0][idx0:idx0 + 1], ref["hp"][f_i][0][1][idx0:idx0 + 1]),
                      (ref["hp"][f_i][1][0][idx0:idx0 + 1], ref["hp"][f_i][1][1][idx0:idx0 + 1])]
                     for f_i in range(7)],
                )
            if gname == "weighted" and first_hyb_zero_sample is None and (~reg_hyb).any():
                idx0 = int(np.flatnonzero(~reg_hyb)[0])
                first_hyb_zero_sample = (
                    offset + int(keep[idx0]),
                    hyb_w["r"][1][idx0:idx0 + 1].copy(),
                    hyb_w["c"][:, idx0:idx0 + 1].copy(),
                    b7[:, idx0:idx0 + 1].copy(),
                    y0_7[:, idx0:idx0 + 1].copy(),
                    y1_7[:, idx0:idx0 + 1].copy(),
                    [(None, None, (fr[2][0][idx0:idx0 + 1], fr[2][1][idx0:idx0 + 1]),
                      (fr[3][0][idx0:idx0 + 1], fr[3][1][idx0:idx0 + 1]), None, None, None,
                      [(fr[7][0][0][idx0:idx0 + 1], fr[7][0][1][idx0:idx0 + 1]),
                       (fr[7][1][0][idx0:idx0 + 1], fr[7][1][1][idx0:idx0 + 1])])
                     for fr in ref["frames"][:7]],
                    [(ref["hp"][7][0][0][idx0:idx0 + 1], ref["hp"][7][0][1][idx0:idx0 + 1]),
                     (ref["hp"][7][1][0][idx0:idx0 + 1], ref["hp"][7][1][1][idx0:idx0 + 1])],
                    [ref["tau_out"][0][idx0:idx0 + 1], ref["tau_out"][1][idx0:idx0 + 1]],
                    [[(ref["hp"][f_i][0][0][idx0:idx0 + 1], ref["hp"][f_i][0][1][idx0:idx0 + 1]),
                      (ref["hp"][f_i][1][0][idx0:idx0 + 1], ref["hp"][f_i][1][1][idx0:idx0 + 1])]
                     for f_i in range(7)],
                )

            # L=2 and L=3 word tests (Scalar LDL^T + exact zero-condition census)
            for L, key in ((2, "L2_scalar_ldlt"), (3, "L3_scalar_ldlt")):
                s0 = 8 - L
                a_i, b_i, y0_i, y1_i = ref["level_states"][s0]
                tau_r, sig_r = ref["boundary_tau_sig"][s0]
                ld = solve_scalar_ldlt_word(a_i, b_i, y0_i, y1_i, L)
                al = ld["alive"]
                st[key]["regular"] += int(al.sum())
                for zname, zmask in ld["step_zeros"].items():
                    st[key]["zero_hits"][zname] += int(zmask.sum())
                for k in range(2):
                    T_ref_k = np.vstack([
                        arr for j in range(s0, 8) for arr in (ref["T_crt"][j][k][0], ref["T_crt"][j][k][1])
                    ])
                    assert np.array_equal(ld["outs"][k][0][:, al], T_ref_k[:, al])
                    assert np.array_equal(ld["outs"][k][1][al], tau_r[k][al])
                    assert np.array_equal(ld["outs"][k][2][al], sig_r[k][al])
                st[key]["exact_regular"] += int(al.sum())

            # --- PHYSICAL BIT-PLANE GATE SIMULATION ON ALL REGULAR LANES! ---
            def slice_frames(mask):
                return [
                    (None, None, (fr[2][0][mask], fr[2][1][mask]), (fr[3][0][mask], fr[3][1][mask]),
                     None, None, None,
                     [(fr[7][0][0][mask], fr[7][0][1][mask]), (fr[7][1][0][mask], fr[7][1][1][mask])])
                    for fr in ref["frames"][:7]
                ]

            def slice_hp_outer(mask):
                return [
                    [(ref["hp"][f_i][0][0][mask], ref["hp"][f_i][0][1][mask]),
                     (ref["hp"][f_i][1][0][mask], ref["hp"][f_i][1][1][mask])]
                    for f_i in range(7)
                ]

            if reg_rho.any():
                g1 = run_gate_batch_root_rho(
                    a7[:, reg_rho], b7[:, reg_rho], y0_7[:, reg_rho], y1_7[:, reg_rho],
                    slice_frames(reg_rho),
                    [(ref["T_crt"][7][0][0][reg_rho], ref["T_crt"][7][0][1][reg_rho]),
                     (ref["T_crt"][7][1][0][reg_rho], ref["T_crt"][7][1][1][reg_rho])],
                    [ref["tau_out"][0][reg_rho], ref["tau_out"][1][reg_rho]],
                    slice_hp_outer(reg_rho),
                )
                st["gate_root_rho_shots"] += g1["shots"]
                gate_rho_agg["shots"] += g1["shots"]
                gate_rho_agg["hmr_bit_lane_pairs"] += g1["hmr_bit_lane_pairs"]
                gate_rho_agg["peak_Q"] = max(gate_rho_agg["peak_Q"], g1["peak_Q"])
                gate_rho_agg.update({k: g1[k] for k in ("fwd_inner_T", "ret_inner_T", "both_inner_T",
                                                         "outer_centre_T_each_way", "pending_hmr_bits",
                                                         "total_hmr_bits")})
                if "root_rho_drop_qphase_caught" not in neg_controls:
                    m4 = np.flatnonzero(reg_rho)[:4]
                    for tag, cname in (("qphase", "root_rho_drop_qphase_caught"),
                                       ("sig_fwd", "root_rho_drop_sig_payment_caught")):
                        caught = False
                        try:
                            run_gate_batch_root_rho(
                                a7[:, m4], b7[:, m4], y0_7[:, m4], y1_7[:, m4],
                                slice_frames(m4),
                                [(ref["T_crt"][7][0][0][m4], ref["T_crt"][7][0][1][m4]),
                                 (ref["T_crt"][7][1][0][m4], ref["T_crt"][7][1][1][m4])],
                                [ref["tau_out"][0][m4], ref["tau_out"][1][m4]],
                                slice_hp_outer(m4),
                                drop_tag=tag,
                            )
                        except AssertionError:
                            caught = True
                        assert caught
                        neg_controls[cname] = True

            if reg_hyb.any():
                g2 = run_gate_batch_hybrid_c(
                    hyb_w["r"][1][reg_hyb], hyb_w["c"][:, reg_hyb], b7[:, reg_hyb],
                    y0_7[:, reg_hyb], y1_7[:, reg_hyb],
                    slice_frames(reg_hyb),
                    [(ref["hp"][7][0][0][reg_hyb], ref["hp"][7][0][1][reg_hyb]),
                     (ref["hp"][7][1][0][reg_hyb], ref["hp"][7][1][1][reg_hyb])],
                    [ref["tau_out"][0][reg_hyb], ref["tau_out"][1][reg_hyb]],
                    slice_hp_outer(reg_hyb),
                )
                st["gate_hybrid_c_shots"] += g2["shots"]
                gate_hyb_agg["shots"] += g2["shots"]
                gate_hyb_agg["hmr_bit_lane_pairs"] += g2["hmr_bit_lane_pairs"]
                gate_hyb_agg["peak_Q"] = max(gate_hyb_agg["peak_Q"], g2["peak_Q"])
                gate_hyb_agg.update({k: g2[k] for k in ("fwd_inner_T", "ret_inner_T", "both_inner_T",
                                                         "outer_centre_T_each_way", "pending_hmr_bits",
                                                         "total_hmr_bits")})
                if "hybrid_c_drop_qphase_caught" not in neg_controls:
                    m4 = np.flatnonzero(reg_hyb)[:4]
                    caught = False
                    try:
                        run_gate_batch_hybrid_c(
                            hyb_w["r"][1][m4], hyb_w["c"][:, m4], b7[:, m4],
                            y0_7[:, m4], y1_7[:, m4],
                            slice_frames(m4),
                            [(ref["hp"][7][0][0][m4], ref["hp"][7][0][1][m4]),
                             (ref["hp"][7][1][0][m4], ref["hp"][7][1][1][m4])],
                            [ref["tau_out"][0][m4], ref["tau_out"][1][m4]],
                            slice_hp_outer(m4),
                            drop_tag="qphase",
                        )
                    except AssertionError:
                        caught = True
                    assert caught
                    neg_controls["hybrid_c_drop_qphase_caught"] = True

            del sl, D_out, N_out, D_k, N_k, ref, K_ref, rho_w, hyb_w
            gc.collect()

        st["s1_s2_failures"] = dict(sorted(st["s1_s2_failures"].items()))
        st["L2_scalar_ldlt"]["zero_hits"] = dict(sorted(st["L2_scalar_ldlt"]["zero_hits"].items()))
        st["L3_scalar_ldlt"]["zero_hits"] = dict(sorted(st["L3_scalar_ldlt"]["zero_hits"].items()))
        st["raw_sha256"] = h_raw.hexdigest()
        st["K_sha256"] = h_K.hexdigest()
        domain_stats[gname] = st
        print(
            f"VERIFIED {gname}: passed={st['passed_S1_S2']}/{st['rows']} "
            f"L1_rho_reg={st['L1_root_rho']['regular']} (b2z={st['L1_root_rho']['b2_zero']}, r1z={st['L1_root_rho']['r1_zero']}) "
            f"L1_hyb_reg={st['L1_hybrid_scalar_c']['regular']} (c1z={st['L1_hybrid_scalar_c']['c1_zero']}) "
            f"L2_reg={st['L2_scalar_ldlt']['regular']} L3_reg={st['L3_scalar_ldlt']['regular']}",
            flush=True,
        )

    # Honest negative domain controls: genuine weighted #76 rows hitting unguarded scalar zero pivots FAIL on gates!
    if first_rho_zero_sample is not None:
        row_id, is_b2z, is_r1z, *args = first_rho_zero_sample
        caught = False
        try:
            run_gate_batch_root_rho(*args)
        except AssertionError:
            caught = True
        assert caught
        neg_controls["real_weighted_rho_zero_witness_fails_unguarded_gate"] = dict(
            weighted_row_index=row_id, b2_zero=is_b2z, r1_zero=is_r1z, gate_failed_as_expected=True
        )
    if first_hyb_zero_sample is not None:
        row_id, *args = first_hyb_zero_sample
        caught = False
        try:
            run_gate_batch_hybrid_c(*args)
        except AssertionError:
            caught = True
        assert caught
        neg_controls["real_weighted_c1_zero_witness_fails_unguarded_gate"] = dict(
            weighted_row_index=row_id, c1_zero=True, gate_failed_as_expected=True
        )

    assert domain_stats["weighted"]["passed_S1_S2"] == 102400
    assert domain_stats["historical"]["passed_S1_S2"] == 14
    assert domain_stats["directed"]["passed_S1_S2"] == 590
    assert domain_stats["historical"]["raw_sha256"] == "be38b5ffa6c01dd6664e2a7e16a5017c5b995c64727f7a271284ed01ad42e518"
    assert domain_stats["directed"]["raw_sha256"] == "13409f024f904e9706d013a06ff61ba09195abed67b2288ba3b7c7fc83b6672b"
    assert domain_stats["weighted"]["raw_sha256"] == "98f2f9be82100bf156490fb2367851cfd6c512fe8dbe907c7a1d8e88ece2eea7"
    assert gate_rho_agg["fwd_inner_T"] == 2004 and gate_rho_agg["ret_inner_T"] == 2106
    assert gate_hyb_agg["fwd_inner_T"] == 1102 and gate_hyb_agg["ret_inner_T"] == 1140

    # --- Build PROJECTED model comparison (clearly separated from VERIFIED exact gate counts!) ---
    # Regular-path #76-primitive-swapped projection (substituting #76 certified fresh57=57 [-7 T],
    # phase6=76 [-7 T at +12 Q live], mqp59=59 [-24 T at +0 Q live], pinv27=27 [-56 T for inv-only]):
    #   L=1 Root-rho:
    #     fwd = 2004 - 3*7 (fresh57) - 7 (phase6(r1)) - 24 (mqp59(b2)) = 1,952 T
    #     ret = 2106 - 3*7 (fresh57) - 24 (mqp59(b2)) - 7 (phase6(c)) - 24 (mqp59(r1)) - 56 (pinv27(b2)) = 1,974 T
    #     both = 3,926 T (regular-path delta -738 T vs #76 4,664 T)
    #   L=1 Hybrid Scalar-c:
    #     fwd = 1102 - 2*7 (fresh57) = 1,088 T
    #     ret = 1140 - 1*7 (fresh57) - 7 (phase6(d)) - 24 (mqp59(c1)) = 1,102 T
    #     both = 2,190 T (regular-path delta -404 T vs #76 2,594 T)
    #   L=2 (n=5) Point-eval LDL^T + Root-rho leaf (#76 primitives, regular-only):
    #     fwd = 1662 + 1431 + 1179 + 852 = 5,124 T, ret ~ 5,200 T -> both ~ 10,324 T (-580 T vs 10,904 T; marginal L6 LOSES +158 T!)
    #   L=3 (n=7) Point-eval LDL^T + Root-rho leaf (#76 primitives, regular-only):
    #     fwd = 2166 + 1935 + 1683 + 1431 + 1179 + 852 = 9,246 T, ret ~ 9,350 T -> both ~ 18,596 T (+48 T NET LOSS vs 18,548 T!)
    #   Guarded coherent 1-bit flag reference cost from R29 verified single-pivot guard: >= 644 T both ways per guarded pivot.
    w_rho_fails = domain_stats["weighted"]["L1_root_rho"]["b2_zero"] + domain_stats["weighted"]["L1_root_rho"]["r1_zero"]
    w_hyb_fails = domain_stats["weighted"]["L1_hybrid_scalar_c"]["c1_zero"]
    w_l2_fails = 102400 - domain_stats["weighted"]["L2_scalar_ldlt"]["regular"]
    w_l3_fails = 102400 - domain_stats["weighted"]["L3_scalar_ldlt"]["regular"]

    projected_models = dict(
        build=False,
        net_saving=None,
        official_run=False,
        upload=False,
        verdict="NO_300B_PATH_FROM_INNER_1_TO_3_SCALAR_REPLACEMENT",
        L1_root_rho_76_primitives_regular_only=dict(
            fwd_T=1952,
            ret_T=1974,
            both_T=3926,
            displaced_76_static_T=4664,
            regular_only_delta_T=-738,
            weighted_102400_unguarded_failures=w_rho_fails,
            expected_307200_official_failures=round(307200 * (2 / 4096), 1),
            guarded_2flags_projected_both_T=3926 + 2 * 644,
            guarded_delta_vs_76_T=(3926 + 2 * 644) - 4664,
        ),
        L1_hybrid_scalar_c_76_primitives_regular_only=dict(
            fwd_T=1088,
            ret_T=1102,
            both_T=2190,
            displaced_76_static_T=2594,
            regular_only_delta_T=-404,
            weighted_102400_unguarded_failures=w_hyb_fails,
            expected_307200_official_failures=round(307200 * (1 / 4096), 1),
            guarded_1flag_projected_both_T=2190 + 644,
            guarded_delta_vs_76_T=(2190 + 644) - 2594,
        ),
        L1_resultant_involution_r1_free_model=dict(
            fwd_T_model=2725,
            ret_T_model=2750,
            both_T_model=5475,
            displaced_76_static_T=4664,
            delta_vs_76_T=+811,
            why_loses="Variable-modulus quadratic multiplication (b_tilde, r, y') is trilinear instead of bilinear.",
        ),
        L2_point_eval_ldlt_regular_only_model=dict(
            fwd_T_model=5124,
            ret_T_model=5200,
            both_T_model=10324,
            displaced_76_static_T=10904,
            regular_only_delta_T=-580,
            marginal_level6_delta_T=+158,
            weighted_102400_unguarded_failures=w_l2_fails,
            expected_307200_official_failures=round(307200 * (4 / 4096), 1),
            guarded_4flags_projected_both_T=10324 + 4 * 644,
        ),
        L3_point_eval_ldlt_regular_only_model=dict(
            fwd_T_model=9246,
            ret_T_model=9350,
            both_T_model=18596,
            displaced_76_static_T=18548,
            regular_only_delta_T=+48,
            marginal_level5_delta_T=+628,
            weighted_102400_unguarded_failures=w_l3_fails,
            expected_307200_official_failures=round(307200 * (6 / 4096), 1),
            guarded_6flags_projected_both_T=18596 + 6 * 644,
        ),
        marginal_slope_law=dict(
            quadratic_76_slope_fwd_per_delta_n2="351*n + 1333 T (exact at n=5: 3,088 T and n=7: 3,790 T)",
            scalar_point_eval_ldlt_slope_fwd_per_delta_n2="504*n + 594 T (2 scalar steps per quadratic level; n=5: 3,114 T, n=7: 4,122 T)",
            exact_marginal_crossover_n=round((1333 - 594) / (504 - 351), 2),
            conclusion=(
                "Only level 7 (n=3 < 4.83) beats #76 on the unguarded regular path (-554 T VERIFIED clean-room / "
                "-738 T PROJECTED with #76 primitives); levels 6 (n=5 > 4.83) and 5 (n=7) lose marginally even "
                "without jump guards. Furthermore, every unguarded GF(2^12) scalar pivot fails ~1/4096 "
                "(~25 hits per pivot on 102.4k weighted rows, ~75 on 307.2k official shots), and R29-scale "
                "coherent 1-bit guards (>=644 T/pivot both ways) eliminate the remaining L=1 regular gain. "
                "None of L=1..3 reaches the 86,900 T dev threshold (-2,027 T) or 300 B (-6,619 T)."
            ),
        ),
    )

    verified = dict(
        schema="dqi_s3_scalar_02_neon_leaf_v1",
        pinned_inputs=dict(
            neon_bridge_r30_sha256=PIN_BRIDGE,
            polarized_gf16_kernels_sha256=PIN_POLARIZED,
            converter_places_76=list(PLACES_76),
            outer2x2_terms_verified=154,
            outer2x2_basis_pairs_checked=576,
        ),
        baseline_76_and_displaced_ledger=ledger,
        singular_witness_suite=singular_cases,
        word_level_domains=domain_stats,
        gate_verified_L1_root_rho=dict(
            **gate_rho_agg,
            displaced_76_static_T=4664,
            verified_regular_delta_T=gate_rho_agg["both_inner_T"] - 4664,
            active_qubits=852,
            external_spectator_qubits=13,
            scratch_qubits=24,
            value_errors=0,
            phase_errors=0,
            scratch_errors=0,
            spectator_errors=0,
            unsettled_hmr_bits_after_return=0,
            scope="Exact bit-plane quantum simulation on all regular #76 rows (b2!=0, r1!=0) linked to outer 7 frames of centre; unguarded on b2==0 or r1==0.",
        ),
        gate_verified_L1_hybrid_scalar_c=dict(
            **gate_hyb_agg,
            displaced_76_static_T=2594,
            verified_regular_delta_T=gate_hyb_agg["both_inner_T"] - 2594,
            active_qubits=852,
            external_spectator_qubits=13,
            scratch_qubits=24,
            value_errors=0,
            phase_errors=0,
            scratch_errors=0,
            spectator_errors=0,
            unsettled_hmr_bits_after_return=0,
            scope="Exact bit-plane quantum simulation on all regular #76 rows (c1!=0) linked to outer 7 frames of centre; unguarded on c1==0.",
        ),
        negative_controls=neg_controls,
    )

    receipt = dict(VERIFIED=verified, PROJECTED=projected_models)
    receipt_text = json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    (HERE / "receipt.json").write_text(receipt_text, encoding="utf-8")

    handoff = dict(
        worker="neon_leaf",
        round="s3_scalar_02",
        build=False,
        net_saving=None,
        official_run=False,
        upload=False,
        verdict=projected_models["verdict"],
        receipt_sha256=hashlib.sha256(receipt_text.encode("utf-8")).hexdigest(),
        theorems_verified=dict(
            master_polynomial_and_universal_bridge_L1_L2_L3=103004,
            singular_classes_passed_by_universal_bridge=len(singular_cases),
            outer_centre_interface="Exact 2-word (tau_in, sigma_in) handoff per RHS; sigma_in paid at 0 T via bilinear HMR phase_product.",
        ),
        gate_verified_primitives_at_Q889=dict(
            L1_root_rho=dict(
                fwd_T=gate_rho_agg["fwd_inner_T"],
                ret_T=gate_rho_agg["ret_inner_T"],
                both_T=gate_rho_agg["both_inner_T"],
                displaced_76_T=4664,
                regular_delta_T=gate_rho_agg["both_inner_T"] - 4664,
                shots_verified=gate_rho_agg["shots"],
                hmr_bit_lane_pairs=gate_rho_agg["hmr_bit_lane_pairs"],
                weighted_zero_pivot_failures=w_rho_fails,
            ),
            L1_hybrid_scalar_c=dict(
                fwd_T=gate_hyb_agg["fwd_inner_T"],
                ret_T=gate_hyb_agg["ret_inner_T"],
                both_T=gate_hyb_agg["both_inner_T"],
                displaced_76_T=2594,
                regular_delta_T=gate_hyb_agg["both_inner_T"] - 2594,
                shots_verified=gate_hyb_agg["shots"],
                hmr_bit_lane_pairs=gate_hyb_agg["hmr_bit_lane_pairs"],
                weighted_zero_pivot_failures=w_hyb_fails,
            ),
        ),
        weighted_zero_condition_census=dict(
            L1_b2_zero=domain_stats["weighted"]["L1_root_rho"]["b2_zero"],
            L1_r1_zero=domain_stats["weighted"]["L1_root_rho"]["r1_zero"],
            L1_a3_zero=domain_stats["weighted"]["L1_root_rho"]["a3_zero"],
            L1_c1_zero=domain_stats["weighted"]["L1_hybrid_scalar_c"]["c1_zero"],
            L2_total_scalar_zero_rows=w_l2_fails,
            L3_total_scalar_zero_rows=w_l3_fails,
        ),
        projected_crossover_summary=projected_models["marginal_slope_law"],
    )
    handoff_text = json.dumps(handoff, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    (HERE / "handoff.json").write_text(handoff_text, encoding="utf-8")
    print(
        f"DONE receipt_sha256={handoff['receipt_sha256'][:16]} "
        f"rho_gate={gate_rho_agg['both_inner_T']}T ({gate_rho_agg['shots']} shots, {gate_rho_agg['hmr_bit_lane_pairs']} pairs) "
        f"hyb_gate={gate_hyb_agg['both_inner_T']}T ({gate_hyb_agg['shots']} shots, {gate_hyb_agg['hmr_bit_lane_pairs']} pairs)",
        flush=True,
    )


if __name__ == "__main__":
    main()
