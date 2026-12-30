# SPDX-License-Identifier: Apache-2.0
"""V8-OMEGA Drop-In Module: Cross-Lane P_LSB + Decoupled 1-Body Banks 0..4 + Split-L
(Chemistry Projectors, Differentiable Parity Loss, Exact h1' Eigenvector Re-Encoder,
and Verified Q <= 128 Phase-Free Kickmix v2 Symbolic Circuit Compilers).

Clean-room Apache-2.0. Zero GPU / PyTorch load on import; PyTorch autograd is
activated only when a torch.Tensor is passed to `parity_loss_splitL_plsb`.

Drop-in integration points for V8-OMEGA / omega_cotrain85.py:
  1. `build_cross_lsb_rref(r, seed)` -> `(H_LSB, P_LSB, checks_all, lane_syn)`:
     Replaces `bank_solver82.output_basis(m, seed)` at `omega_cotrain85.py:407`
     with ZERO MSB (`b_3..b_5`) support.
  2. `make_bank_mask(A=1473, free_banks=5)`:
     Separates 1-body banks `h = 0..free_banks-1` (`h = 0..4`: all 76 1-body rows +
     4 two-body rows) from 2-body banks `h = free_banks..91` (+ singleton `h = 92`).
  3. `parity_loss_splitL_plsb(theta, H_LSB, L_msb, L_lsb, free_banks=5, ...)`:
     Replaces `omega_cotrain85._parity` (`omega_cotrain85.py:274`) with asymmetric
     Split-L low checks + decoupled 1-body bank mask + Cross-Lane P_LSB checks.
  4. `reencode_onebody_from_h1p(...)` & `compensate_offsets(...)`:
     Eliminates the `h1_prime(X_new)` eigenvector rotation wall (`>90%` of Council 1's
     `e1` blowup!) via exact Givens tree inversion + offset compensation.
  5. `compile_decoupled_plsb_follower(...)` & `compile_splitL_follower(...)`:
     Real Kickmix v2 (`Q <= 128`, `Z_POW = 0`, phase-free `HMR`) circuit emitters
     verified bidirectionally across all `2,946` directed transitions + `>= 21` mutations.
"""
from __future__ import annotations

import ctypes as ct
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

VERIFIER_ROOT = r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers"
COMP84_ROOT = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra84_compiler_gap_cracker"

if VERIFIER_ROOT not in sys.path:
    sys.path.insert(0, VERIFIER_ROOT)
if COMP84_ROOT not in sys.path:
    sys.path.insert(0, COMP84_ROOT)

from dfthcsos.scoreinfra import dfthc_math as dm
import compiler38_77 as lead
import kmb77 as km

RANK84_DLL = Path(COMP84_ROOT) / "rank84.dll"
G555 = [[1, 2, 3, 7, 11], [4, 8, 12, 13, 14], [5, 6, 9, 10, 15]]
G87 = [list(range(1, 9)), list(range(9, 16))]
LSB_COLS = [6 * lane + b for lane in range(5) for b in range(3)]
MSB_COLS = [6 * lane + b for lane in range(5) for b in range(3, 6)]

# Canonical low-mode ANF monomial sets (all exclude constant 0)
LOW_MODES_MAP = {
    4: [1, 2, 4, 8],
    6: [1, 2, 4, 8, 3, 12],
    7: [1, 2, 4, 8, 3, 12, 5],
    "7c": [1, 2, 3, 4, 5, 6, 7],  # Multiplicatively closed M=8 subalgebra!
    8: [1, 2, 4, 8, 3, 12, 5, 10],
    12: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13],  # Drops {11, 14, 15} (4 equal fibers!)
    15: list(range(1, 16)),
}

PLANES_F2_5 = [
    (a, b) for a in range(1, 32) for b in range(a + 1, 32) if (a ^ b) > b
]

_RANKLIB = None


def get_ranklib():
    global _RANKLIB
    if _RANKLIB is None:
        lib = ct.CDLL(str(RANK84_DLL))
        lib.plane84.argtypes = [ct.c_int] * 7 + [ct.c_void_p] * 3
        lib.plane84.restype = ct.c_int
        _RANKLIB = lib
    return _RANKLIB


# ---------------------------------------------------------------------------
# 1. Core Bit / GF(2) / Sign-Gauge Primitives
# ---------------------------------------------------------------------------


def pack_bits(x: np.ndarray) -> int:
    return int.from_bytes(np.packbits(np.asarray(x, dtype=np.uint8), bitorder="little").tobytes(), "little")


def unpack_bits(x: int, n: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(int(x).to_bytes((n + 7) // 8, "little"), np.uint8), bitorder="little")[:n]


def tt_monomial(k: int, M: int = 16) -> int:
    return pack_bits((np.arange(M) & k) == k)


def dbits30(q: np.ndarray) -> np.ndarray:
    return ((np.asarray(q, dtype=np.uint8)[:, :, None] >> np.arange(6, dtype=np.uint8)) & 1).reshape(len(q), 30)


def gauge_bits(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    return ((y >> 6) ^ ((y >> 5) & 1)).astype(np.uint8)


def signed6(q: np.ndarray) -> np.ndarray:
    return ((np.asarray(q, dtype=np.int64) + 32) % 64) - 32


def physical6(x: np.ndarray, gauge: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64) & 63
    g = np.asarray(gauge, dtype=np.int64)
    return (x | (((x >> 5) ^ g) << 6)).astype(np.uint8)


def replant(q: np.ndarray, tree: np.ndarray, gauge: np.ndarray) -> np.ndarray:
    w = np.asarray(q, dtype=np.int64).copy()
    g = np.asarray(gauge, dtype=np.int64)
    state = np.zeros((len(w), w.shape[1] + 1), dtype=np.int64)
    for k in range(w.shape[1] - 1, -1, -1):
        i, j = int(tree[k, 0]), int(tree[k, 1])
        v = (w[:, k] * (1 - 2 * (state[:, i] ^ state[:, j]))) % 128
        flip = (v >> 6) ^ ((v >> 5) & 1) ^ g[:, k % 5]
        state[:, i] ^= flip
        w[:, k] = v ^ (flip << 6)
    return w.astype(np.uint8)


def wire_of_payload_bit(j: int) -> int:
    return 11 + (j // 6) * 7 + (j % 6)


def gf2_null(A: np.ndarray) -> np.ndarray:
    a = np.asarray(A, dtype=np.uint8).copy() & 1
    piv = []
    for j in range(a.shape[1]):
        k = len(piv)
        cands = np.flatnonzero(a[k:, j])
        if not len(cands):
            continue
        i = k + int(cands[0])
        a[[i, k]] = a[[k, i]]
        rows = a[:, j].astype(bool)
        rows[k] = False
        a[rows] ^= a[k]
        piv.append(j)
    free = np.setdiff1d(np.arange(a.shape[1]), piv)
    v = np.eye(a.shape[1], dtype=np.uint8)[free]
    if piv:
        v[:, piv] = a[: len(piv), free].T
    return v


def anf16(arr: np.ndarray) -> np.ndarray:
    """In-place-safe Mobius transform along axis 1 (length 16)."""
    a = np.asarray(arr).copy()
    for b in range(4):
        idx = np.arange(16)
        q = idx[((idx >> b) & 1) == 1]
        a[:, q] ^= a[:, q ^ (1 << b)]
    return a


def _rot_arr(arr: np.ndarray, checks) -> np.ndarray:
    a = arr.copy()
    for j, S in checks:
        for i in lead._bits(S ^ (1 << j)):
            a[:, j] ^= a[:, i]
    return a


# ---------------------------------------------------------------------------
# 2. V8-OMEGA Drop-In: Cross-Lane P_LSB, Bank Mask & Differentiable Split-L Loss
# ---------------------------------------------------------------------------


def make_bank_mask(A: int = 1473, free_banks: int = 5) -> dict:
    """Exact bank mask decoupling 1-body banks 0..free_banks-1 from 2-body banks."""
    nb_full = A // 16
    bank_ids = np.arange(A) // 16
    free_row_mask = bank_ids < free_banks
    constrained_row_mask = ~free_row_mask
    constrained_bank_mask = np.arange(nb_full) >= free_banks
    return dict(
        A=A,
        nb_full=nb_full,
        free_banks=free_banks,
        free_rows=int(free_row_mask.sum()),
        one_body_rows_free=int(free_row_mask[:76].sum()),
        two_body_rows_free=int(free_row_mask[76:].sum()),
        free_row_mask=free_row_mask,
        constrained_row_mask=constrained_row_mask,
        constrained_bank_mask=constrained_bank_mask,
    )


def build_cross_lsb_rref(r: int, seed: int = 2026):
    """Build r x 30 RREF parity-check matrix H_LSB supported STRICTLY on the 15 LSB bits
    {b_0, b_1, b_2} across all 5 lanes (ZERO support on MSBs b_3..b_5).

    Returns (H_LSB [r,30], P_LSB [30-r,30], checks_all [(piv, mask30)], lane_syn [5,8]).
    """
    if r == 0:
        H = np.zeros((0, 30), dtype=np.uint8)
        P = np.eye(30, dtype=np.uint8)
        return H, P, [], np.zeros((5, 8), dtype=np.int64)
    assert 1 <= r <= 15
    lsb_cols = [6 * lane + b for b in range(3) for lane in range(5)]
    pivs = lsb_cols[:r]
    nonpivs = lsb_cols[r:]
    rng = np.random.default_rng(seed + r)
    H = np.zeros((r, 30), dtype=np.uint8)
    for i, j in enumerate(pivs):
        H[i, j] = 1
    pow2 = 1 << np.arange(r, dtype=np.int64)
    if nonpivs:
        for _ in range(10000):
            B = rng.integers(0, 2, (r, len(nonpivs)), dtype=np.uint8)
            for idx_c, j in enumerate(nonpivs):
                H[:, j] = B[:, idx_c]
            ok = True
            for lane in range(5):
                c0 = int(H[:, 6 * lane + 0].astype(np.int64) @ pow2)
                c1 = int(H[:, 6 * lane + 1].astype(np.int64) @ pow2)
                c2 = int(H[:, 6 * lane + 2].astype(np.int64) @ pow2)
                vals = [
                    (c0 if (m & 1) else 0) ^ (c1 if (m & 2) else 0) ^ (c2 if (m & 4) else 0)
                    for m in range(1, 8)
                ]
                if 0 in vals:
                    ok = False
                    break
            if ok:
                break
        else:
            raise RuntimeError(f"Could not find full-lane-rank H_LSB for r={r}")
    assert not H[:, MSB_COLS].any(), "H_LSB must have ZERO MSB support!"
    P = gf2_null(H)
    assert P.shape == (30 - r, 30) and not ((H @ P.T) & 1).any()
    checks_all = [(j, sum((1 << col) for col in range(30) if H[i, col])) for i, j in enumerate(pivs)]
    lane_syn = np.zeros((5, 8), dtype=np.int64)
    for lane in range(5):
        c0 = int(H[:, 6 * lane + 0].astype(np.int64) @ pow2)
        c1 = int(H[:, 6 * lane + 1].astype(np.int64) @ pow2)
        c2 = int(H[:, 6 * lane + 2].astype(np.int64) @ pow2)
        for c in range(8):
            lane_syn[lane, c] = (c0 if (c & 1) else 0) ^ (c1 if (c & 2) else 0) ^ (c2 if (c & 4) else 0)
    return H, P, checks_all, lane_syn


def low_checks_matrix(L) -> np.ndarray:
    """Parity check rows on the 16 low addresses whose kernel is span({0} U LOW_MODES_MAP[L])."""
    if L == 15:
        return np.zeros((0, 16), dtype=np.uint8)
    modes = [0] + list(LOW_MODES_MAP[L])
    basis_rows = np.array([((np.arange(16) & m) == m).astype(np.uint8) for m in modes], dtype=np.uint8)
    checks = gf2_null(basis_rows)
    assert len(checks) == 16 - len(modes)
    return checks


@lru_cache(None)
def _fejer_series(b: int):
    n = 2 << b
    j = np.arange(n)
    k = np.arange(1, n, 2)
    a = np.fft.fft(1.0 - 2.0 * (j >> b))[k] * (2.0 / n) * (1.0 - k / n)
    return 2.0 * np.pi * k / n, a.real, -a.imag


def soft_bits(theta, *, derivative: bool = False):
    """Exact cardinal Fejer interpolant of 6-bit signs (NumPy + PyTorch compatible)."""
    torch_mode = type(theta).__module__.startswith("torch")
    if torch_mode:
        import torch
        if derivative or not theta.is_floating_point():
            raise TypeError("pass floating tensors and use autograd")
    else:
        theta = np.asarray(theta, dtype=np.float64)
    signs, grad = [], []
    for b in range(6):
        k, a, c = _fejer_series(b)
        if torch_mode:
            k, a, c = (theta.new_tensor(z) for z in (k, a, c))
            u = theta[..., None] * k
            signs.append((torch.cos(u) * a + torch.sin(u) * c).sum(-1))
        else:
            u = theta[..., None] * k
            co, si = np.cos(u), np.sin(u)
            signs.append((co * a + si * c).sum(-1))
            if derivative:
                grad.append(((co * c - si * a) * k).sum(-1))
    if torch_mode:
        return torch.stack(signs, dim=-1)
    vals = np.stack(signs, axis=-1)
    return (vals, np.stack(grad, axis=-1)) if derivative else vals


def parity_loss_splitL_plsb(
    theta,
    H_LSB: np.ndarray | None = None,
    *,
    L_msb=12,
    L_lsb=6,
    free_banks: int = 5,
    rank_weight: float = 1.0,
    planted: bool = False,
    zero: bool = False,
    return_grad: bool = False,
):
    """Drop-in V8-OMEGA differentiable parity loss combining:
      - Decoupled 1-body banks `h = 0..free_banks-1` (zero loss on banks 0..free_banks-1),
      - Asymmetric Split-L low checks (`L_msb` on MSBs b_3..b_5, `L_lsb` on LSBs b_0..b_2),
      - Cross-Lane LSB-Only Parity `H_LSB` (anchor or planted pure-high mode).

    Supports both NumPy (with exact analytical `return_grad=True`) and PyTorch autograd.
    """
    torch_mode = type(theta).__module__.startswith("torch")
    if torch_mode and return_grad:
        raise ValueError("use Tensor.backward() for torch tensors")
    if not torch_mode:
        theta = np.asarray(theta, dtype=np.float64)
    orig_shape = theta.shape
    if len(orig_shape) == 2 and orig_shape[1] % 5 == 0:
        theta = theta.reshape(orig_shape[0], -1, 5)
    nb, d = len(theta) // 16, theta.shape[1]
    assert free_banks < nb
    sl_rows = slice(16 * free_banks, 16 * nb)
    vals = soft_bits(theta[sl_rows], derivative=return_grad)
    if return_grad:
        vals, ds = vals
    nb_c = nb - free_banks
    x = vals.reshape(nb_c, 16, d, 30)
    delta = x[:, :, 1:] * x[:, :, :-1]
    low = x if (zero or d == 1) else delta
    loss = 0.0
    if return_grad:
        gx = np.zeros_like(x)
        gd = np.zeros_like(delta)
        gl = gx if (zero or d == 1) else gd

    # Asymmetric Split-L low checks on MSB_COLS and LSB_COLS separately
    for L_val, cols in [(L_msb, MSB_COLS), (L_lsb, LSB_COLS)]:
        checks = low_checks_matrix(L_val)
        if len(checks) == 0:
            continue
        w_chk = 0.5 / len(checks)
        for chk in checks:
            ix = np.flatnonzero(chk).tolist()
            v = low[:, ix][..., cols]
            prod = v.prod(1)
            loss = loss + w_chk * (1.0 - prod).mean()
            if return_grad:
                scale = w_chk / prod.size
                for j_pos, i_row in enumerate(ix):
                    other = np.delete(v, j_pos, axis=1).prod(1)
                    gl_row = gl[:, i_row]
                    gl_row[..., cols] -= scale * other

    # Cross-Lane P_LSB parity checks (H_LSB supported ONLY on LSB_COLS)
    if H_LSB is not None and len(H_LSB) > 0 and d > 1 and rank_weight > 0.0:
        H_arr = np.asarray(H_LSB, dtype=np.uint8)
        w_r = 0.5 * rank_weight / len(H_arr)
        if planted:
            # Bank-constant syndrome on each node AND zero delta syndrome
            link_x = x[:, 1:] * x[:, :-1]
            if return_grad:
                ax = np.zeros_like(link_x)
                ad = np.zeros_like(delta)
            for row in H_arr:
                ix = np.flatnonzero(row).tolist()
                vx = link_x[..., ix]
                px = vx.prod(-1)
                loss = loss + 0.5 * w_r * (1.0 - px).mean()
                vd = delta[..., ix]
                pd = vd.prod(-1)
                loss = loss + 0.5 * w_r * (1.0 - pd).mean()
                if return_grad:
                    lx = np.ones_like(vx)
                    lx[..., 1:] = np.cumprod(vx[..., :-1], -1)
                    lx[..., :-1] *= np.cumprod(vx[..., :0:-1], -1)[..., ::-1]
                    ax[..., ix] -= (0.5 * w_r / px.size) * lx
                    ld = np.ones_like(vd)
                    ld[..., 1:] = np.cumprod(vd[..., :-1], -1)
                    ld[..., :-1] *= np.cumprod(vd[..., :0:-1], -1)[..., ::-1]
                    ad[..., ix] -= (0.5 * w_r / pd.size) * ld
            if return_grad:
                gx[:, 1:] += ax * x[:, :-1]
                gx[:, :-1] += ax * x[:, 1:]
                gd += ad
        else:
            # Anchor mode: H_LSB * delta = 0 on every row of banks h >= free_banks
            if return_grad:
                ad = np.zeros_like(delta)
            for row in H_arr:
                ix = np.flatnonzero(row).tolist()
                vd = delta[..., ix]
                pd = vd.prod(-1)
                loss = loss + w_r * (1.0 - pd).mean()
                if return_grad:
                    ld = np.ones_like(vd)
                    ld[..., 1:] = np.cumprod(vd[..., :-1], -1)
                    ld[..., :-1] *= np.cumprod(vd[..., :0:-1], -1)[..., ::-1]
                    ad[..., ix] -= (w_r / pd.size) * ld
            if return_grad:
                gd += ad

    if not return_grad:
        return loss
    gx[:, :, 1:] += gd * x[:, :, :-1]
    gx[:, :, :-1] += gd * x[:, :, 1:]
    grad = np.zeros_like(theta)
    grad[sl_rows] = (gx.reshape(ds.shape) * ds).sum(-1)
    return float(loss), grad.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 3. Exact Givens Tree Re-Encoder, Offset Compensation & 1-Body Polish
# ---------------------------------------------------------------------------


def givens_encode(u_vecs: np.ndarray, tree_edges: np.ndarray) -> np.ndarray:
    """Exact inverse of dm.reconstruct_u_vectors (to < 1e-14 up to global row sign)."""
    u = np.asarray(u_vecs, dtype=np.float64).copy()
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    edges = np.asarray(tree_edges, dtype=np.int64)
    theta = np.empty((len(u), len(edges)), dtype=np.float64)
    for k in range(len(edges) - 1, -1, -1):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        up, uc = u[:, p].copy(), u[:, c].copy()
        theta[:, k] = np.arctan2(uc, up) / np.pi
        u[:, p] = np.hypot(up, uc)
        u[:, c] = 0.0
    return theta


def reencode_onebody_from_h1p(h1_prime: np.ndarray, tree_edges: np.ndarray, GA_76: np.ndarray, sort_desc: bool = True):
    """Diagonalize h1_prime and directly Givens-quantize all 76 eigenvectors to the pi/64 grid
    under exact M=16 sign gauge GA_76, sorting by descending |eigenvalue| so banks 0..1 hold
    the 32 stiffest orbitals (~92.4% of sum(ev^2))."""
    ev, V = np.linalg.eigh(h1_prime)
    if sort_desc:
        order = np.argsort(-np.abs(ev))
        ev = ev[order]
        V = V[:, order]
    theta = givens_encode(V.T, tree_edges)
    q_raw = (np.rint(theta * 64.0).astype(np.int64)) % 128
    q_76 = replant(q_raw, tree_edges, GA_76)
    return q_76, ev, V


def compensate_offsets(X_old: np.ndarray, X_new: np.ndarray, o_init: np.ndarray, cache: dict):
    """Adjust offsets `o` (ZERO effect on `e2`!) so sum(o * X_new) matches sum(o_init * X_old),
    minimizing the 1-body target shift ||Delta h1_prime||_F while strictly preserving E_gap > 3.914900."""
    tril_i, tril_j, w_pair = cache["tril_i"], cache["tril_j"], cache["w_pair"]
    Y_old = (X_old[:, :, tril_i, tril_j] * w_pair[None, None, :]).reshape(-1, len(tril_i))
    Y_new = (X_new[:, :, tril_i, tril_j] * w_pair[None, None, :]).reshape(-1, len(tril_i))
    target = o_init.ravel() @ Y_old
    # Ridge-stabilized least squares: min ||o^T Y_new - target||^2 + lam ||o - o_init||^2
    G = Y_new @ Y_new.T
    rhs = Y_new @ target
    o_flat0 = o_init.ravel()
    best_o = o_init.copy()
    h1_thc, S = cache["h1_thc"], cache["S"]
    beta_1, electrons = float(cache["beta_1"]), int(cache["electrons"])
    ecore, eup = float(cache["ecore"]), float(cache["energy_upper"])

    def eval_gap_and_shift(o_cand):
        h1p = dm.build_h1_prime(h1_thc, S, beta_1, electrons, o_cand, X_new)
        ev = np.linalg.eigvalsh(h1p)
        lam_h1 = float(np.sum(np.abs(ev)))
        esos = ecore - electrons * beta_1 - (lam_h1 - float(np.sum(ev))) - 0.5 * float(np.sum(o_cand ** 2))
        gap = eup - esos
        shift = float(np.linalg.norm(o_cand.ravel() @ Y_new - target))
        return gap, shift

    best_gap, best_shift = eval_gap_and_shift(best_o)
    for reg in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        sol = np.linalg.solve(G + reg * np.eye(len(G)), rhs + reg * o_flat0)
        o_try = sol.reshape(o_init.shape)
        # Retract onto E_gap > 3.914902 if needed
        gap, shift = eval_gap_and_shift(o_try)
        if gap > 3.914902 and shift < best_shift:
            best_o, best_gap, best_shift = o_try, gap, shift
        elif gap <= 3.914902:
            for alpha in (0.7, 0.5, 0.3, 0.15):
                o_b = (1.0 - alpha) * o_init + alpha * o_try
                gb, sb = eval_gap_and_shift(o_b)
                if gb > 3.914902 and sb < best_shift:
                    best_o, best_gap, best_shift = o_b, gb, sb
                    break
    return best_o


def _tree_support(edges: np.ndarray) -> np.ndarray:
    """Boolean (75, 76) descendant mask for each Givens rotation edge (clean-room)."""
    n_e = len(edges)
    n = n_e + 1
    sup = np.zeros((n_e, n), dtype=np.float64)
    for k in range(n_e - 1, -1, -1):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        sup[k, p] = 1.0
        sup[k, c] = 1.0
        for m in range(k + 1, n_e):
            if sup[k, int(edges[m, 0])] > 0.0:
                sup[k] = np.maximum(sup[k], sup[m])
    return sup


def _tree_levels(edges: np.ndarray):
    n = len(edges) + 1
    occ = np.zeros(n, dtype=np.int64)
    lev = []
    for a, b in edges:
        a, b = int(a), int(b)
        lev.append(int(occ[a]))
        occ[b] = occ[a] = occ[a] + 1
    return [
        (ks, edges[ks, 0], edges[ks, 1])
        for ks in (np.flatnonzero(np.asarray(lev) == d) for d in range(max(lev) + 1))
    ]


def polish_one_fast(
    h1_prime: np.ndarray,
    q_one: np.ndarray,
    edges: np.ndarray,
    GA_76: np.ndarray,
    *,
    free_rows: int = 76,
    n_pref: int = 75,
    rounds: int = 4,
    seed: int = 411,
) -> np.ndarray:
    """Exact rank-1 matrix-update 1-body coordinate & within-row pair polish (clean-room from one80.py).
    Strictly preserves locked columns (`k >= n_pref` on rows `>= free_rows`) and exact M=16 sign gauge!"""
    step = np.pi / 64.0
    N = 76
    gen = np.random.default_rng(seed)
    q = np.asarray(q_one, dtype=np.uint8).copy()
    ev, V = np.linalg.eigh(h1_prime)

    def eval_matched(u_mat):
        ov = np.abs(u_mat @ V)
        perm = np.argmax(ov, axis=1)
        if np.unique(perm).size == N:
            vals = ev[perm]
        else:
            _, ci = linear_sum_assignment(-ov)
            vals = ev[ci]
        err = (u_mat.T * vals) @ u_mat - h1_prime
        return err, vals, float(np.vdot(err, err))

    rows = dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    err, vals, cost = eval_matched(rows)
    below = _tree_support(edges)
    turn_base = np.repeat(np.array([-1, 1, -2, 2], dtype=np.int64), 75)
    col_base = np.arange(300, dtype=np.int64) % 75
    cs_all = np.cos(turn_base[:, None] * step) - 1.0
    sn_all = np.sin(turn_base[:, None] * step)

    for _ in range(rounds):
        old_cost = cost
        for j in gen.permutation(N):
            max_col = 75 if j < free_rows else n_pref
            if max_col <= 0:
                continue
            valid_idx = np.flatnonzero(col_base < max_col)
            col = col_base[valid_idx]
            turn = turn_base[valid_idx]
            r = np.zeros(N, dtype=np.float64)
            r[0] = 1.0
            jac = np.zeros((75, N), dtype=np.float64)
            cc = np.cos(q[j].astype(np.float64) * step)
            ss = np.sin(q[j].astype(np.float64) * step)
            for k, (a, b) in enumerate(edges):
                a, b = int(a), int(b)
                jac[:k, b] = ss[k] * jac[:k, a]
                jac[:k, a] *= cc[k]
                jac[k, a], jac[k, b] = -ss[k] * r[a], cc[k] * r[a]
                r[a], r[b] = cc[k] * r[a], ss[k] * r[a]
            d = cs_all[valid_idx] * below[col] * r + sn_all[valid_idx] * jac[col]
            one = vals[j] * (err - vals[j] * np.outer(r, r))
            prod = d @ one
            delta = 2.0 * (2.0 * (prod @ r) + (prod * d).sum(axis=1))
            best1 = int(np.argmin(delta))
            two = delta[:, None] + delta + 4.0 * (prod @ d.T)
            two[col[:, None] == col] = np.inf
            pair = np.unravel_index(int(np.argmin(two)), two.shape)
            moves = [pair, (best1,)] if two[pair] < delta[best1] else [(best1,)]
            for mv in moves:
                if j < free_rows:
                    trial = q[j].astype(np.int64).copy()
                    for idx_m in mv:
                        trial[col[idx_m]] = (trial[col[idx_m]] + int(turn[idx_m])) % 128
                    trial = trial.astype(np.uint8)
                else:
                    s_tr = signed6(q[j]).copy()
                    ok_range = True
                    for idx_m in mv:
                        nv = int(s_tr[col[idx_m]]) + int(turn[idx_m])
                        if nv < -32 or nv > 31:
                            ok_range = False
                            break
                        s_tr[col[idx_m]] = nv
                    if not ok_range:
                        continue
                    trial = physical6(s_tr & 63, GA_76[j, np.arange(75) % 5])
                u_new = dm.reconstruct_u_vectors(trial[None].astype(np.float64) / 64.0, edges)[0]
                u_new /= np.linalg.norm(u_new)
                updated = rows.copy()
                updated[j] = u_new
                er, val_n, f_n = eval_matched(updated)
                if f_n < cost - 1e-12:
                    rows, err, vals, cost = updated, er, val_n, f_n
                    q[j] = trial
                    break
        if old_cost - cost < 1e-11:
            break
    if free_rows > 0:
        q[:free_rows] = replant(q[:free_rows], edges, GA_76[:free_rows])
    return q


def one_grid_solve(
    h1_prime: np.ndarray,
    edges: np.ndarray,
    GA_76: np.ndarray,
    *,
    init_q: np.ndarray | None = None,
    fixed_mask: np.ndarray | None = None,
    share: float = 0.14,
    inner: int = 26,
    polish_rounds: int = 4,
    free_rows: int = 76,
    n_pref: int = 75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Progressive stiffness-ordered 1-body Givens quantization + L-BFGS-B error diffusion
    + rank-1 polish_one_fast (clean-room from one80.py, achieves ~11.5-13.5 mHa vs 95 mHa naive!).

    If `fixed_mask` (76, 75) bool is given alongside `init_q` (76, 75), the masked entries
    stay locked at `init_q` while L-BFGS-B absorbs their rounding error into all free entries!
    """
    step = np.pi / 64.0
    N = 76
    ev, V = np.linalg.eigh(h1_prime)
    order = np.argsort(-np.abs(ev))
    ev_s = ev[order]
    V_s = V[:, order]

    g_grid = GA_76[:, np.arange(75) % 5]
    if init_q is not None and fixed_mask is not None:
        th = np.asarray(init_q, dtype=np.float64) * step
        mask = np.asarray(fixed_mask, dtype=bool).copy()
    else:
        th = givens_encode(V_s.T, edges) * np.pi
        mask = np.zeros((N, 75), dtype=bool)

    levels = _tree_levels(edges)

    def forward(x):
        c, s = np.cos(x), np.sin(x)
        u = np.zeros((N, N), dtype=np.float64)
        u[:, 0] = 1.0
        amp = np.empty_like(th)
        for ks, a, b in levels:
            z = u[:, a]
            amp[:, ks] = z
            u[:, a], u[:, b] = z * c[:, ks], z * s[:, ks]
        return u, amp, c, s

    def objective_free(z_free, free_idx, scale_free):
        x = th.copy()
        x.ravel()[free_idx] += scale_free * z_free
        u, amp, c, s = forward(x)
        ov = np.abs(u @ V_s)
        perm = np.argmax(ov, axis=1)
        if np.unique(perm).size == N:
            vals = ev_s[perm]
        else:
            _, ci = linear_sum_assignment(-ov)
            vals = ev_s[ci]
        err = (u.T * vals) @ u - h1_prime
        grad = 2.0 * vals[:, None] * (u @ err)
        g = np.empty_like(th)
        for ks, a, b in reversed(levels):
            l_g, r_g = grad[:, a], grad[:, b]
            g[:, ks] = amp[:, ks] * (c[:, ks] * r_g - s[:, ks] * l_g)
            grad[:, a] = c[:, ks] * l_g + s[:, ks] * r_g
        return 0.5 * float(np.vdot(err, err)), g.ravel()[free_idx] * scale_free

    # Initial relaxation if partially fixed (e.g., locked P_LSB suffix + free prefix!)
    if mask.any() and not mask.all():
        u, amp, _, _ = forward(th)
        _, ci = linear_sum_assignment(-np.abs(u @ V))
        stiff = np.abs(ev[ci][:, None] * amp)
        free_idx = np.flatnonzero(~mask)
        scale_free = 1.0 / np.maximum(1e-4, stiff.ravel()[free_idx])
        res_opt = minimize(
            objective_free, np.zeros(free_idx.size), args=(free_idx, scale_free), jac=True, method="L-BFGS-B",
            options=dict(maxiter=inner + 8, ftol=1e-11, gtol=1e-6, maxcor=11),
        )
        th.ravel()[free_idx] += scale_free * res_opt.x

    while not mask.all():
        u, amp, _, _ = forward(th)
        _, ci = linear_sum_assignment(-np.abs(u @ V))
        stiff = np.abs(ev[ci][:, None] * amp)
        rem = int((~mask).sum())
        # Keep fine progressive waves on stiffest ~80% of angles; accelerate soft leaf tail (rem <= 1150) 3.5x!
        if rem > 1150:
            count = min(rem, max(32, int(rem * share)))
            maxit = inner
        else:
            count = min(rem, max(96, int(rem * max(0.24, share))))
            maxit = max(10, inner // 3)
        stiff[mask] = -1.0
        ids = np.argpartition(-stiff.ravel(), count - 1)[:count]
        mask.ravel()[ids] = True
        if fixed_mask is not None:
            free_new = mask & ~fixed_mask
            r_all = np.rint(th / step).astype(np.int64)
            s_diff = ((r_all - 64 * g_grid + 64) % 128) - 64
            s_clamped = np.clip(s_diff, -32, 31)
            th[free_new] = ((s_clamped + 64 * g_grid) % 128)[free_new].astype(np.float64) * step
        else:
            th[mask] = np.rint(th[mask] / step) * step
        if not mask.all():
            free_idx = np.flatnonzero(~mask)
            scale_free = 1.0 / np.maximum(1e-4, stiff.ravel()[free_idx])
            res_opt = minimize(
                objective_free, np.zeros(free_idx.size), args=(free_idx, scale_free), jac=True, method="L-BFGS-B",
                options=dict(maxiter=maxit, ftol=1e-11, gtol=1e-6, maxcor=11),
            )
            th.ravel()[free_idx] += scale_free * res_opt.x

    if fixed_mask is not None:
        r_all = np.rint(th / step).astype(np.int64)
        s_diff = ((r_all - 64 * g_grid + 64) % 128) - 64
        s_clamped = np.clip(s_diff, -32, 31)
        q_76 = ((s_clamped + 64 * g_grid) % 128).astype(np.uint8)
        q_76[fixed_mask] = np.asarray(init_q, dtype=np.uint8)[fixed_mask]
    else:
        q_raw = (np.rint(th / step).astype(np.int64)) % 128
        q_76 = replant(q_raw, edges, GA_76)

    if polish_rounds > 0:
        q_76 = polish_one_fast(
            h1_prime, q_76, edges, GA_76, free_rows=free_rows, n_pref=n_pref, rounds=polish_rounds
        )
    return q_76, ev_s, V_s


def project_l4_banks04(q_locked: np.ndarray, q_orig: np.ndarray, H_use: np.ndarray, GA: np.ndarray,
                       checks_all: list, locks: int, free_banks: int = 5):
    """Weakly constrain banks h = 0..free_banks-1 so the r check bits of H_LSB lie strictly in the
    4 linear low modes {1, 2, 4, 8} (L_04 = 4 -> exact +2*r CCX patch, 0 extra lo/hi CCX!).
    Works by projecting each rotated check bit on banks 0..free_banks-1 onto affine functions of (l_0..l_3)."""
    qt = q_locked.copy()
    head_b = 14 - locks
    d = 15 - head_b
    piv_bits = [j for j, _ in checks_all]
    r0, r1 = 0, 16 * free_banks
    # For each transition t = 1..d-1, project rotated delta on piv_bits in h = 0..free_banks-1
    # onto the 5-dim affine space span{1, l_0, l_1, l_2, l_3} by toggling the pivot bit (single-bit LSB edit!)
    basis5 = np.vstack([np.ones(16, dtype=np.uint8), ((np.arange(16)[None, :] >> np.arange(4)[:, None]) & 1).astype(np.uint8)])
    # Precompute all 32 affine patterns of length 16
    pats = ((np.arange(32)[:, None] >> np.arange(5)[None, :]) & 1) @ basis5 & 1  # (32, 16)
    for t in range(1, d):
        b = head_b + t
        x_p = qt[r0:r1, 5 * (b - 1) : 5 * b]
        y_p = qt[r0:r1, 5 * b : 5 * (b + 1)]
        d_rot = _rot_arr(dbits30(x_p ^ y_p), checks_all).reshape(free_banks, 16, 30)
        y_bits = dbits30(y_p).reshape(free_banks, 16, 30)
        for j in piv_bits:
            lane, bit_i = j // 6, j % 6
            w_col = H_use[r0:r1, 5 * b + lane].reshape(free_banks, 16)
            cur = d_rot[:, :, j]  # (free_banks, 16)
            # Cost of flipping bit j (1 << bit_i in lane) ~ w_col * (2^bit_i)^2
            step_w = w_col * float((1 << bit_i) ** 2)
            diff = cur[:, None, :] ^ pats[None, :, :]  # (free_banks, 32, 16)
            sc = (diff * step_w[:, None, :]).sum(axis=2)
            best_p = np.argmin(sc, axis=1)
            flip_mask = cur ^ pats[best_p]  # (free_banks, 16)
            y_bits[:, :, j] ^= flip_mask.astype(np.uint8)
        # Reconstruct 6-bit payloads and physical 7-bit words on rows r0:r1, batch b
        y_flat = y_bits.reshape(r1 - r0, 5, 6)
        x6 = sum(y_flat[:, :, bi].astype(np.int64) << bi for bi in range(6))
        qt[r0:r1, 5 * b : 5 * (b + 1)] = physical6(x6, GA[r0:r1])
    # Verify exact L4 invariant on banks 0..free_banks-1
    for t in range(1, d):
        b = head_b + t
        dr = _rot_arr(dbits30(qt[r0:r1, 5 * (b - 1) : 5 * b] ^ qt[r0:r1, 5 * b : 5 * (b + 1)]), checks_all).reshape(free_banks, 16, 30)
        anf_d = anf16(dr)
        forb = [3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15]
        assert not anf_d[:, forb][:, :, piv_bits].any(), "L4 invariant failed!"
    return qt


def coupled_prefix_polish_2body(
    q_cur: np.ndarray,
    edges: np.ndarray,
    W: np.ndarray,
    cache: dict,
    GA: np.ndarray,
    locks: int,
    n_iters: int = 3,
    top_k: int = 180,
):
    """Exact packed-Gram 2-body tangent coordinate polish on UNLOCKED prefix columns 0..5*(14-locks)-1.
    Preserves ALL locked suffix transitions bit-for-bit and never allocates N^4!"""
    R, B, C = W.shape
    head = 5 * (14 - locks)
    if head <= 0:
        return q_cur
    tril_i, tril_j, w_pair, M_sh = cache["tril_i"], cache["tril_j"], cache["w_pair"], cache["M_shifted"]
    step = np.pi / 64.0
    qt = q_cur.copy()

    def unpack_sym(v):
        u = np.zeros((len(v), 76, 76), dtype=np.float64)
        u[:, tril_i, tril_j] = v / w_pair[None, :]
        u[:, tril_j, tril_i] = u[:, tril_i, tril_j]
        return u

    M_norm2 = float(np.sum(M_sh * M_sh))

    def fast_Y_and_e2sq(v_two):
        v3_l = v_two.reshape(R, B, 76)
        P_l = (v3_l[:, :, tril_i] * v3_l[:, :, tril_j]) * w_pair[None, None, :]
        Y_l = (W.transpose(0, 2, 1) @ P_l).reshape(R * C, -1)
        G_l = Y_l @ Y_l.T
        YM_l = Y_l @ M_sh
        e2sq_l = max(0.0, M_norm2 - 2.0 * float(np.sum(Y_l * YM_l)) + float(np.sum(G_l * G_l)))
        return Y_l, G_l, YM_l, e2sq_l

    for _ in range(n_iters):
        u_all = dm.reconstruct_u_vectors(qt.astype(np.float64) / 64.0, edges)
        u_all /= np.linalg.norm(u_all, axis=1, keepdims=True)
        v = u_all[76:]  # (R*B, 76)
        v3 = v.reshape(R, B, 76)
        Y, G_rc, YM, cur_e2_sq = fast_Y_and_e2sq(v)
        # Exact residual gradient wrt Y: (Y Y^T) Y - Y M_sh (no N^4, no 2926x2926!)
        tmp = G_rc @ Y - YM
        grad_P = (4.0 * (W @ tmp.reshape(R, C, -1))).reshape(R * B, -1)
        del G_rc, YM, tmp
        gu = np.empty_like(v)
        for s0 in range(0, R * B, 96):
            sl = slice(s0, min(s0 + 96, R * B))
            gu[sl] = 2.0 * np.einsum("ijk,ik->ij", unpack_sym(grad_P[sl]), v[sl])
        del grad_P
        # Backprop through Givens tree to angle gradients
        a_u = np.zeros_like(v)
        a_u[:, 0] = 1.0
        amp = np.empty((R * B, 75), dtype=np.float64)
        g_ang = np.empty_like(amp)
        co = np.cos(step * qt[76:])
        si = np.sin(step * qt[76:])
        for k, (pi, ci) in enumerate(edges):
            amp[:, k] = a_u[:, pi]
            a_u[:, ci] = si[:, k] * amp[:, k]
            a_u[:, pi] *= co[:, k]
        for k in range(74, -1, -1):
            pi, ci = edges[k]
            g_ang[:, k] = step * amp[:, k] * (co[:, k] * gu[:, ci] - si[:, k] * gu[:, pi])
            gu[:, pi] = co[:, k] * gu[:, pi] + si[:, k] * gu[:, ci]

        # Gauss-Newton diagonal curvature on 2-body rows
        K = v3 @ v3.transpose(0, 2, 1)
        a_w = W @ W.transpose(0, 2, 1)
        mass = np.einsum("rij,rij->ri", a_w @ (K ** 2), a_w).ravel()
        H2 = np.maximum(4.0 * mass[:, None] * (amp ** 2) * (step ** 2), 1e-18)
        s_init = signed6(qt[76:, :head])
        d_prop = np.clip(np.rint(-g_ang[:, :head] / (2.2 * H2[:, :head])).astype(np.int64), -2, 2)
        s_new = np.clip(s_init + d_prop, -32, 31)
        d_eff = s_new - s_init
        gain = -d_eff * (g_ang[:, :head] + H2[:, :head] * d_eff)
        best_col = np.argmax(gain, axis=1)
        best_gain = gain[np.arange(R * B), best_col]
        cands = np.argsort(-best_gain)[:top_k]
        cands = cands[best_gain[cands] > 1e-15]
        if len(cands) == 0:
            break
        accepted = False
        for frac in (1.0, 0.5, 0.25, 0.125):
            k_take = max(1, int(len(cands) * frac))
            sub = cands[:k_take]
            q_try = qt.copy()
            cols_s = best_col[sub]
            q_try[76 + sub, cols_s] = physical6(s_new[sub, cols_s] & 63, GA[76 + sub, cols_s % 5])
            u_t = dm.reconstruct_u_vectors(q_try[76:].astype(np.float64) / 64.0, edges)
            u_t /= np.linalg.norm(u_t, axis=1, keepdims=True)
            _, _, _, new_e2_sq = fast_Y_and_e2sq(u_t)
            if new_e2_sq < cur_e2_sq - 1e-12:
                qt = q_try
                accepted = True
                break
        if not accepted:
            break
    return qt


# ---------------------------------------------------------------------------
# 4. Fast Chunked Cross-Lane P_LSB & Split-L Discrete Projectors
# ---------------------------------------------------------------------------


@lru_cache(None)
def _lsb3_lattice():
    all_s = np.arange(-32, 32, dtype=np.int64)
    all_x = all_s & 63
    res_of = all_x & 7
    nearest = np.empty((8, 64), dtype=np.int64)
    sqerr = np.empty((8, 64), dtype=np.float64)
    for c in range(8):
        legal = all_s[res_of == c]
        sq = (legal[None, :] - all_s[:, None]) ** 2
        best_j = np.argmin(sq, axis=1)
        nearest[c] = legal[best_j]
        sqerr[c] = sq[np.arange(64), best_j]
    return nearest, sqerr


def project_cross_lsb_fast(
    q_use: np.ndarray,
    H_use: np.ndarray,
    GA: np.ndarray,
    locks: int,
    r: int,
    sharing: str = "anchor",
    free_banks: int = 5,
    r_free_04: int | None = None,
    seed: int = 2026,
    chunk_banks: int = 16,
):
    """Memory-safe (<25 MB) chunked exact 5-lane DP projector onto Cross-Lane P_LSB (r=0..10).

    - `free_banks = 5`: banks 0..4 (rows 0..79) are unconstrained (or partially constrained
      if `r_free_04` is set, keeping the first `r - r_free_04` checks invariant on ALL 92 banks!).
    - `free_banks = 0`: all 92 full banks + tail constrained.
    """
    H_mat, P_mat, checks_all, lane_syn = build_cross_lsb_rref(r, seed=seed)
    qt = q_use.copy()
    if r == 0:
        return qt, H_mat, P_mat, checks_all, 0.0

    n = len(q_use)
    nb = (n + 15) // 16
    head_b = 14 - locks
    d = 15 - head_b
    S = 1 << r
    s_arr = np.arange(S, dtype=np.int64)
    nearest, sqerr = _lsb3_lattice()

    def _solve_bank_range(bnk_lo: int, bnk_hi: int, syn_use: np.ndarray, r_use: int, sh_mode: str):
        S_u = 1 << r_use
        s_u = np.arange(S_u, dtype=np.int64)
        loss_acc = 0.0
        for b0 in range(bnk_lo, bnk_hi, chunk_banks):
            b1 = min(b0 + chunk_banks, bnk_hi)
            r0 = 16 * b0
            r1 = min(16 * b1, n)
            nc = r1 - r0
            rows_c = np.arange(r0, r1)
            ar = np.arange(nc)
            dp_sum = np.zeros((nc, S_u), dtype=np.float64)
            back_all = []
            idx_list = []
            for t in range(d):
                b = head_b + t
                idx_t = signed6(q_use[rows_c, 5 * b : 5 * b + 5]) + 32
                idx_list.append(idx_t)
                w_t = H_use[rows_c, 5 * b : 5 * b + 5]
                dp = np.full((nc, S_u), 1e30, dtype=np.float64)
                dp[:, 0] = 0.0
                back_c = np.zeros((5, nc, S_u), dtype=np.uint8)
                for lane in range(5):
                    cost_l = w_t[:, lane : lane + 1] * sqerr[:, idx_t[:, lane]].T
                    prev_s = s_u[:, None] ^ syn_use[lane][None, :]
                    cand = dp[:, prev_s] + cost_l[:, None, :]
                    best_c = np.argmin(cand, axis=2)
                    dp = cand[ar[:, None], s_u[None, :], best_c]
                    back_c[lane] = best_c.astype(np.uint8)
                dp_sum += dp
                back_all.append(back_c)
            if sh_mode == "anchor":
                syn_star = np.argmin(dp_sum, axis=1)
                loss_acc += float(dp_sum[ar, syn_star].sum())
            else:
                syn_star = np.empty(nc, dtype=np.int64)
                for bnk in range(b0, b1):
                    lo = 16 * bnk - r0
                    hi = min(16 * (bnk + 1), n) - r0
                    bc = dp_sum[lo:hi].sum(axis=0)
                    cs = int(np.argmin(bc))
                    syn_star[lo:hi] = cs
                    loss_acc += float(bc[cs])
            for t in range(d):
                b = head_b + t
                idx_t = idx_list[t]
                cur_s = syn_star.copy()
                for lane in range(4, -1, -1):
                    c_l = back_all[t][lane, ar, cur_s]
                    cur_s ^= syn_use[lane, c_l]
                    sp = nearest[c_l, idx_t[:, lane]]
                    qt[rows_c, 5 * b + lane] = physical6(sp & 63, GA[rows_c, lane])
                assert not np.any(cur_s)
        return loss_acc

    tot_loss = _solve_bank_range(free_banks, nb, lane_syn, r, sharing)
    # Optional partial decoupling on banks 0..free_banks-1: keep `r_keep = r - r_free_04` checks!
    if free_banks > 0 and r_free_04 is not None and r_free_04 < r:
        r_keep = r - r_free_04
        mask_keep = (1 << r_keep) - 1
        syn_keep = lane_syn & mask_keep
        tot_loss += _solve_bank_range(0, free_banks, syn_keep, r_keep, sharing)
    return qt, H_mat, P_mat, checks_all, tot_loss


def _solve_l6_grid_vals(cost_bnk: np.ndarray, n_vals: int, passes: int = 3) -> np.ndarray:
    """Exact 4x4 additive XOR grid projection (`L=6`: {1,2,4,8,3,12}) on shape (nb, 16, n_vals)."""
    nb = len(cost_bnk)
    vals = np.arange(n_vals, dtype=np.int64)
    u_idx = np.arange(16) % 4
    v_idx = 4 + np.arange(16) // 4
    cuts = sorted([np.flatnonzero(((mask >> u_idx) ^ (mask >> v_idx)) & 1) for mask in range(1, 128)], key=len)
    # Initialize with best 4x4 additive fit from anchor row 0 / col 0
    best0 = np.argmin(cost_bnk, axis=-1)  # (nb, 16)
    g = best0.reshape(nb, 4, 4)
    d = (g[:, :, :1] ^ g[:, :1, :] ^ g[:, :1, :1]).reshape(nb, 16)
    for _ in range(passes):
        changed = 0
        for take in cuts:
            cand = d[:, take, None] ^ vals[None, None, :]
            sc = np.take_along_axis(cost_bnk[:, take, :], cand, axis=-1).sum(axis=1)
            sh = np.argmin(sc, axis=-1)
            d[:, take] ^= sh[:, None]
            changed += int(np.count_nonzero(sh))
        if not changed:
            break
    return d


def _solve_l12_fibers_3bit(cost_bnk: np.ndarray) -> np.ndarray:
    """Globally optimal exact DP for `L=12` (drops {11, 14, 15} <=> 4 equal fibers of
    (0,2,8,10)+{0,1,4,5}) on 3-bit values {0..7}, shape (nb, 16, 8)."""
    nb = len(cost_bnk)
    cells = np.array([[a + b for b in (0, 2, 8, 10)] for a in (0, 1, 4, 5)], dtype=np.int64)
    flat = cells.ravel()
    undo = np.argsort(flat)
    xor8 = np.bitwise_xor.outer(np.arange(8), np.arange(8))
    pc = cost_bnk[:, flat, :].reshape(nb, 4, 4, 8)
    dp = pc[:, :, 0, :]
    trace = []
    rows = np.arange(nb)[:, None, None]
    r_ax = np.arange(4)[None, :, None]
    c_ax = np.arange(8)[None, None, :]
    for j in range(1, 4):
        alts = dp[:, :, xor8] + pc[:, :, j, None, :]
        choose = np.argmin(alts, axis=-1)
        dp = alts[rows, r_ax, c_ax, choose]
        trace.append(choose)
    opt = np.argmin(dp.sum(axis=1), axis=1)  # (nb,)
    state = np.broadcast_to(opt[:, None], (nb, 4)).copy()
    hp = np.empty((nb, 4, 4), dtype=np.int64)
    idx_nb = np.arange(nb)[:, None]
    idx_f = np.arange(4)[None, :]
    for j in (3, 2, 1):
        hp[:, :, j] = trace[j - 1][idx_nb, idx_f, state]
        state ^= hp[:, :, j]
    hp[:, :, 0] = state
    return hp.reshape(nb, 16)[:, undo]


def _solve_l7c_m8_vals(cost_bnk: np.ndarray) -> np.ndarray:
    """Globally optimal exact projection onto closed `L=7c` ({1..7}, i.e. d[l] == d[l^8])!"""
    # Merging l and l+8 gives exact minimum for every pair!
    c_pair = cost_bnk[:, :8, :] + cost_bnk[:, 8:, :]
    d8 = np.argmin(c_pair, axis=-1)
    return np.concatenate([d8, d8], axis=1)


def project_splitL_plsb(
    q_use: np.ndarray,
    H_use: np.ndarray,
    GA: np.ndarray,
    locks: int,
    r: int = 8,
    L_msb=12,
    L_lsb=6,
    sharing: str = "anchor",
    free_banks: int = 5,
    free_mode: str = "full",
    seed: int = 2026,
):
    """Joint Split-L + Cross-Lane P_LSB + Decoupled Banks 0..free_banks-1 discrete projector!

    Enforces on all banks h in free_banks..91 and every locked transition t:
      - LSBs (b_0..b_2, 15 bits): H_LSB * delta_LSB = 0 (and H_LSB * x_LSB = s(h) if sharing='bank'),
        AND delta_LSB lies strictly in LOW_MODES_MAP[L_lsb] (L_lsb in {6, '7c', 12, 15}).
      - MSBs (b_3..b_5, 15 bits): delta_MSB lies strictly in LOW_MODES_MAP[L_msb]
        (L_msb in {6, 7, '7c', 8, 12, 15}).
    On banks h in 0..free_banks-1:
      - free_mode == 'full': completely untouched (exact original angles!).
      - free_mode == 'none': same constraints as h >= free_banks (free_banks effectively 0).
    """
    if free_mode == "none":
        free_banks = 0
    H_mat, P_mat, checks_all, lane_syn = build_cross_lsb_rref(r, seed=seed)
    n = len(q_use)
    nb_full = n // 16
    head_b = 14 - locks
    d = 15 - head_b
    qt = q_use.copy()

    # Step 1: Project LSBs (b_0..b_2) onto P_LSB (with carry-aware MSB re-rounding!)
    if r > 0:
        qt, _, _, _, _ = project_cross_lsb_fast(
            qt, H_use, GA, locks, r, sharing=sharing, free_banks=free_banks, seed=seed
        )

    # Step 2: Project LSBs onto L_lsb (< 15) while STRICTLY preserving H_LSB (and bank-constant H_LSB)!
    # Notice: working in the `(15 - r)`-dim kernel of H_LSB on LSBs (parameterizing deltas in row(P_LSB_15)!)
    # guarantees H_LSB * delta_LSB == 0 ALWAYS!
    if L_lsb != 15:
        nb_c = nb_full - free_banks
        r0 = 16 * free_banks
        r1 = 16 * nb_full
        nearest3, sqerr3 = _lsb3_lattice()
        if r == 0:
            # Independent 3-bit LSB per lane
            for lane in range(5):
                cols = [5 * (head_b + t) + lane for t in range(d)]
                idx = signed6(q_use[r0:r1, cols]) + 32  # (16*nb_c, d)
                w_sub = H_use[r0:r1, cols]
                cost = (w_sub[:, :, None] * sqerr3[:, idx].transpose(1, 2, 0)).reshape(nb_c, 16, d, 8)
                A0 = (qt[r0:r1, cols[0]] & 7).reshape(nb_c, 16)
                res_all = np.empty((nb_c, 16, d), dtype=np.int64)
                res_all[:, :, 0] = A0
                for t in range(1, d):
                    c_t = cost[:, :, t, :][
                        np.arange(nb_c)[:, None, None],
                        np.arange(16)[None, :, None],
                        res_all[:, :, t - 1, None] ^ np.arange(8)[None, None, :],
                    ]
                    if L_lsb == 6:
                        dt = _solve_l6_grid_vals(c_t, 8, passes=3)
                    elif L_lsb == "7c":
                        dt = _solve_l7c_m8_vals(c_t)
                    elif L_lsb == 12:
                        dt = _solve_l12_fibers_3bit(c_t)
                    else:
                        raise ValueError(L_lsb)
                    res_all[:, :, t] = res_all[:, :, t - 1] ^ dt
                res_flat = res_all.reshape(16 * nb_c, d)
                sp = nearest3[res_flat, idx]
                qt[r0:r1, cols] = physical6(sp & 63, GA[r0:r1, lane : lane + 1])
        else:
            # Coupled 5-lane LSBs inside ker(H_LSB) (dimension m_lsb = 15 - r)!
            # Keep head batch `t=0` from Step 1 (which already satisfies H_LSB = s(h) if sharing='bank'!),
            # and project each transition delta_t = lsb(t) ^ lsb(t-1) inside ker(H_LSB) onto L_lsb!
            # For exactness + speed, enforce L_lsb on the `(15 - r)` non-pivot LSB coordinates and
            # recover the `r` pivot LSB coordinates deterministically via H_LSB (preserving BOTH L_lsb AND H_LSB!)
            piv_set = {j for j, _ in checks_all}
            free_lsb_bits = [j for j in LSB_COLS if j not in piv_set]
            # Map each pivot bit j to its linear dependence on free_lsb_bits
            piv_deps = []
            for j, mask30 in checks_all:
                dep = mask30 ^ (1 << j)
                piv_deps.append((j, dep))

            def pack_lsb15(arr_5):
                x = np.asarray(arr_5, dtype=np.int64) & 7
                return sum(((x[:, ln] >> b) & 1) << (6 * ln + b) for ln in range(5) for b in range(3))

            def unpack_lsb15_to_5(bits30):
                out = np.zeros((len(bits30), 5), dtype=np.int64)
                for ln in range(5):
                    for b in range(3):
                        out[:, ln] |= ((bits30 >> (6 * ln + b)) & 1) << b
                return out

            def eval_cost_bits30(bits30, idx5, w5):
                c5 = unpack_lsb15_to_5(bits30)
                tot = np.zeros(len(bits30), dtype=np.float64)
                for ln in range(5):
                    tot += w5[:, ln] * sqerr3[c5[:, ln], idx5[:, ln]]
                return tot

            # Re-project transitions t = 1..d-1 sequentially on free_lsb_bits using exact L_lsb cuts
            u_idx = np.arange(16) % 4
            v_idx = 4 + np.arange(16) // 4
            cuts_l6 = sorted([np.flatnonzero(((m >> u_idx) ^ (m >> v_idx)) & 1) for m in range(1, 128)], key=len)
            cells12 = np.array([[a + b for b in (0, 2, 8, 10)] for a in (0, 1, 4, 5)], dtype=np.int64)

            # Start from Step 1's lsb15 at t=0
            prev_bits = pack_lsb15(qt[r0:r1, 5 * head_b : 5 * head_b + 5])
            for t in range(1, d):
                b = head_b + t
                idx5 = signed6(q_use[r0:r1, 5 * b : 5 * b + 5]) + 32
                w5 = H_use[r0:r1, 5 * b : 5 * b + 5]
                cur_bits = pack_lsb15(qt[r0:r1, 5 * b : 5 * b + 5])
                delta_b = (prev_bits ^ cur_bits).reshape(nb_c, 16)
                # Project delta_b onto L_lsb on each free bit, then recompute pivot bits from H_LSB!
                if L_lsb == "7c":
                    # Exact bit-coordinate projection for L_lsb = 7c (d[l] == d[l^8])
                    # Initialize by taking l=0..7 from delta_b
                    d_proj = np.concatenate([delta_b[:, :8], delta_b[:, :8]], axis=1)
                    # Optimize each free_lsb_bit jointly across (l, l+8)
                    for _sw in range(2):
                        for fb in free_lsb_bits:
                            toggle = 1 << fb
                            for pj, pdep in piv_deps:
                                if (pdep >> fb) & 1:
                                    toggle |= 1 << pj
                            for l8 in range(8):
                                i1 = np.arange(nb_c) * 16 + l8
                                i2 = i1 + 8
                                b_cur = np.concatenate([prev_bits[i1] ^ d_proj[:, l8], prev_bits[i2] ^ d_proj[:, l8 + 8]])
                                c_cur = eval_cost_bits30(b_cur, np.vstack([idx5[i1], idx5[i2]]), np.vstack([w5[i1], w5[i2]]))
                                c_cur = c_cur[:nb_c] + c_cur[nb_c:]
                                b_alt = b_cur ^ toggle
                                c_alt = eval_cost_bits30(b_alt, np.vstack([idx5[i1], idx5[i2]]), np.vstack([w5[i1], w5[i2]]))
                                c_alt = c_alt[:nb_c] + c_alt[nb_c:]
                                imp = c_alt < c_cur
                                d_proj[imp, l8] ^= toggle
                                d_proj[imp, l8 + 8] ^= toggle
                elif L_lsb == 6:
                    # Initialize 4x4 additive grid per bank from delta_b
                    g = delta_b.reshape(nb_c, 4, 4)
                    d_proj = (g[:, :, :1] ^ g[:, :1, :] ^ g[:, :1, :1]).reshape(nb_c, 16)
                    # Coordinate descent over free_lsb_bits using exact 4x4 cuts (15 single/row/col cuts + random)
                    core_cuts = [c for c in cuts_l6 if len(c) <= 8]
                    for _sw in range(2):
                        for fb in free_lsb_bits:
                            toggle = 1 << fb
                            for pj, pdep in piv_deps:
                                if (pdep >> fb) & 1:
                                    toggle |= 1 << pj
                            # Evaluate cost of flipping bit fb (plus its H_LSB pivots) on each of the 16 slots
                            p_cur = prev_bits ^ d_proj.ravel()
                            c0 = eval_cost_bits30(p_cur, idx5, w5).reshape(nb_c, 16)
                            c1 = eval_cost_bits30(p_cur ^ toggle, idx5, w5).reshape(nb_c, 16)
                            diff = c1 - c0  # negative = beneficial flip
                            # Optimize 8 row/col XOR variables greedily via cuts
                            flips = np.zeros((nb_c, 16), dtype=np.int64)
                            for take in core_cuts:
                                gain = np.where(flips[:, take], -diff[:, take], diff[:, take]).sum(axis=1)
                                do = gain < -1e-18
                                if np.any(do):
                                    flips[np.ix_(do, take)] ^= 1
                            d_proj ^= flips * toggle
                elif L_lsb == 12:
                    # Project each of the 4 fibers to have equal XOR (fix slot 0 of fiber 1,2,3 or best slot)
                    d_proj = delta_b.copy()
                    for fb in free_lsb_bits:
                        toggle = 1 << fb
                        for pj, pdep in piv_deps:
                            if (pdep >> fb) & 1:
                                toggle |= 1 << pj
                        # Compute fiber parity of bit fb
                        fp = np.zeros((nb_c, 4), dtype=np.int64)
                        for fi in range(4):
                            fp[:, fi] = np.bitwise_xor.reduce((d_proj[:, cells12[fi]] >> fb) & 1, axis=1)
                        # Pick target common parity p_star in {0,1} minimizing cost of fixing 1 slot per mismatched fiber
                        p_cur = prev_bits ^ d_proj.ravel()
                        c0 = eval_cost_bits30(p_cur, idx5, w5).reshape(nb_c, 16)
                        c1 = eval_cost_bits30(p_cur ^ toggle, idx5, w5).reshape(nb_c, 16)
                        diff = c1 - c0
                        best_slot = np.empty((nb_c, 4), dtype=np.int64)
                        best_cost = np.empty((nb_c, 4), dtype=np.float64)
                        for fi in range(4):
                            dc = diff[:, cells12[fi]]
                            j_min = np.argmin(dc, axis=1)
                            best_slot[:, fi] = cells12[fi][j_min]
                            best_cost[:, fi] = dc[np.arange(nb_c), j_min]
                        cost_p0 = np.where(fp == 1, best_cost, 0.0).sum(axis=1)
                        cost_p1 = np.where(fp == 0, best_cost, 0.0).sum(axis=1)
                        p_star = (cost_p1 < cost_p0).astype(np.int64)
                        for fi in range(4):
                            bad = fp[:, fi] != p_star
                            if np.any(bad):
                                d_proj[bad, best_slot[bad, fi]] ^= toggle
                else:
                    raise ValueError(L_lsb)
                new_bits = prev_bits ^ d_proj.ravel()
                c5_new = unpack_lsb15_to_5(new_bits)
                for ln in range(5):
                    sp = nearest3[c5_new[:, ln], idx5[:, ln]]
                    qt[r0:r1, 5 * b + ln] = physical6(sp & 63, GA[r0:r1, ln])
                prev_bits = new_bits

    # Step 3: Project MSBs (b_3..b_5) onto L_msb (< 15) holding the chosen LSBs fixed!
    if L_msb != 15:
        nb_c = nb_full - free_banks
        r0 = 16 * free_banks
        r1 = 16 * nb_full
        m_vals = np.arange(8, dtype=np.int64)
        for lane in range(5):
            cols = [5 * (head_b + t) + lane for t in range(d)]
            orig_s = signed6(q_use[r0:r1, cols])  # (16*nb_c, d)
            w_sub = H_use[r0:r1, cols]
            fixed_lsb = (qt[r0:r1, cols] & 7).astype(np.int64)
            # Cost of choosing 3-bit MSB m in 0..7 given fixed_lsb
            cand_x = (m_vals[None, None, :] << 3) | fixed_lsb[:, :, None]
            cand_s = ((cand_x + 32) % 64) - 32
            cost_msb = (w_sub[:, :, None] * (cand_s - orig_s[:, :, None]) ** 2).reshape(nb_c, 16, d, 8)
            msb_all = np.empty((nb_c, 16, d), dtype=np.int64)
            msb_all[:, :, 0] = ((qt[r0:r1, cols[0]] >> 3) & 7).reshape(nb_c, 16)
            for t in range(1, d):
                c_t = cost_msb[:, :, t, :][
                    np.arange(nb_c)[:, None, None],
                    np.arange(16)[None, :, None],
                    msb_all[:, :, t - 1, None] ^ m_vals[None, None, :],
                ]
                if L_msb == 12:
                    dt = _solve_l12_fibers_3bit(c_t)
                elif L_msb == 6:
                    dt = _solve_l6_grid_vals(c_t, 8, passes=3)
                elif L_msb == "7c":
                    dt = _solve_l7c_m8_vals(c_t)
                elif L_msb == 7:
                    # L=6 + monomial 5 (l_0 & l_2): try all 8 values u in 0..7 for mode 5!
                    m5 = ((np.arange(16) & 5) == 5).astype(np.int64)
                    best_d = None
                    best_sc = np.full(nb_c, np.inf)
                    for u5 in range(8):
                        shift5 = (u5 * m5)[None, :, None]
                        c_sh = np.take_along_axis(c_t, m_vals[None, None, :] ^ shift5, axis=-1)
                        d6 = _solve_l6_grid_vals(c_sh, 8, passes=2)
                        cand_d = d6 ^ (u5 * m5)[None, :]
                        sc = np.take_along_axis(c_t, cand_d[:, :, None], axis=-1)[:, :, 0].sum(axis=1)
                        if best_d is None:
                            best_d = cand_d
                            best_sc = sc
                        else:
                            imp = sc < best_sc
                            best_d[imp] = cand_d[imp]
                            best_sc[imp] = sc[imp]
                    dt = best_d
                elif L_msb == 8:
                    # L=6 + monomial 5 (l_0 & l_2) + monomial 10 (l_1 & l_3): coordinate over (u5, u10)!
                    m5 = ((np.arange(16) & 5) == 5).astype(np.int64)
                    m10 = ((np.arange(16) & 10) == 10).astype(np.int64)
                    # Optimize u5 first then u10 (fast: 16 calls instead of 64!)
                    u5_cur = np.zeros(nb_c, dtype=np.int64)
                    u10_cur = np.zeros(nb_c, dtype=np.int64)
                    best_d = np.zeros((nb_c, 16), dtype=np.int64)
                    for _p in range(2):
                        best_sc = np.full(nb_c, np.inf)
                        for u5 in range(8):
                            sh = (u5 * m5[None, :]) ^ (u10_cur[:, None] * m10[None, :])
                            c_sh = np.take_along_axis(c_t, m_vals[None, None, :] ^ sh[:, :, None], axis=-1)
                            d6 = _solve_l6_grid_vals(c_sh, 8, passes=2)
                            cand_d = d6 ^ sh
                            sc = np.take_along_axis(c_t, cand_d[:, :, None], axis=-1)[:, :, 0].sum(axis=1)
                            imp = sc < best_sc
                            best_d[imp] = cand_d[imp]
                            best_sc[imp] = sc[imp]
                            u5_cur[imp] = u5
                        best_sc = np.full(nb_c, np.inf)
                        for u10 in range(8):
                            sh = (u5_cur[:, None] * m5[None, :]) ^ (u10 * m10[None, :])
                            c_sh = np.take_along_axis(c_t, m_vals[None, None, :] ^ sh[:, :, None], axis=-1)
                            d6 = _solve_l6_grid_vals(c_sh, 8, passes=2)
                            cand_d = d6 ^ sh
                            sc = np.take_along_axis(c_t, cand_d[:, :, None], axis=-1)[:, :, 0].sum(axis=1)
                            imp = sc < best_sc
                            best_d[imp] = cand_d[imp]
                            best_sc[imp] = sc[imp]
                            u10_cur[imp] = u10
                    dt = best_d
                else:
                    raise ValueError(L_msb)
                msb_all[:, :, t] = msb_all[:, :, t - 1] ^ dt
            msb_flat = msb_all.reshape(16 * nb_c, d)
            x_new = (msb_flat << 3) | fixed_lsb
            qt[r0:r1, cols] = physical6(x_new, GA[r0:r1, lane : lane + 1])

    # Strict algebraic invariant verification on banks h >= free_banks!
    for t in range(1, d):
        b = head_b + t
        x_p = qt[:, 5 * (b - 1) : 5 * b]
        y_p = qt[:, 5 * b : 5 * (b + 1)]
        assert np.array_equal(gauge_bits(x_p), gauge_bits(y_p))
        d_sub = dbits30(x_p ^ y_p)[16 * free_banks : 16 * nb_full]
        if r > 0:
            syn_d = (d_sub @ H_mat.T) & 1
            assert not syn_d.any(), f"P_LSB delta violation at t={t}"
            if sharing == "bank":
                p_sub = dbits30(x_p)[16 * free_banks : 16 * nb_full]
                syn_x = ((p_sub @ H_mat.T) & 1).reshape(nb_full - free_banks, 16, r)
                assert np.all(syn_x == syn_x[:, :1, :]), f"P_LSB bank-constant violation at t={t}"
        anf_sub = anf16(d_sub.reshape(nb_full - free_banks, 16, 30))
        if L_msb != 15:
            forb = [m for m in range(1, 16) if m not in LOW_MODES_MAP[L_msb]]
            assert not anf_sub[:, forb][:, :, MSB_COLS].any(), f"L_msb={L_msb} violation at t={t}"
        if L_lsb != 15:
            forb = [m for m in range(1, 16) if m not in LOW_MODES_MAP[L_lsb]]
            assert not anf_sub[:, forb][:, :, LSB_COLS].any(), f"L_lsb={L_lsb} violation at t={t}"

    return qt, H_mat, P_mat, checks_all


# ---------------------------------------------------------------------------
# 5. Real Kickmix v2 Circuit Compilers (Q <= 128, Z_POW = 0, Phase-Free HMR)
# ---------------------------------------------------------------------------


def _matcheck(X: np.ndarray, ps: list):
    H, L, m = X.shape
    Z = np.zeros_like(X)
    for s, a, b, f, g in ps:
        assert 0 < s < (1 << m) and 0 <= f < (1 << H) and 0 <= g < (1 << H)
        Z ^= (
            unpack_bits(f, H)[:, None, None] * unpack_bits(a, L)[None, :, None]
            ^ unpack_bits(g, H)[:, None, None] * unpack_bits(b, L)[None, :, None]
        ) * unpack_bits(s, m)[None, None, :]
    assert np.array_equal(Z, X)


def _simple_pairs(X: np.ndarray, rows_mask_pos: list[int] | None = None):
    H, L, m = X.shape
    out = []
    for j in range(0, m - 1, 2):
        u, v = ([pack_bits(w) for w in X[:, :, b].T] for b in (j, j + 1))
        if L % 2:
            out.append((3 << j, 1, 2, u[0], v[1]))
            u[1] ^= v[1]
            v[0] ^= u[0]
            I = [[1] + list(range(2, L)), [0] + list(range(2, L))]
        else:
            I = [list(range(L))] * 2
        for arr, ls, s in [(u, I[0], 1 << j), (v, I[1], 2 << j)]:
            for a, b in zip(ls[::2], ls[1::2]):
                if arr[a] or arr[b]:
                    out.append((s, 1 << a, 1 << b, arr[a], arr[b]))
    if m % 2:
        for i in range(0, L, 2):
            f = pack_bits(X[:, i, -1])
            g = pack_bits(X[:, i + 1, -1]) if i + 1 < L else 0
            if f or g:
                out.append((1 << (m - 1), 1 << i, (1 << (i + 1)) if i + 1 < L else 0, f, g))
    _matcheck(X, out)
    return out, dict(m=m, L=L, codim=m * L - 2 * len(out))


def _remap_row_bits(val_91: int, active_rows: list[int]) -> int:
    out = 0
    for idx in lead._bits(val_91):
        out |= 1 << active_rows[idx]
    return out


def _solve84_on_rows(X: np.ndarray, active_rows: list[int], dts: list[int], seed: int, bw: int = 16, tries: int = 3):
    """Run rank84.dll plane84 on arbitrary 91-row subset `active_rows` of H=92."""
    H, L, m = X.shape
    assert H == 92 and len(active_rows) == 91
    M = X[active_rows].reshape(91, L * m)
    phi = lead._gf2_nullspace(M)
    d = len(phi)
    if d == 0 or L < 3 or L > 8 or m < 2:
        return _simple_pairs(X)
    log = np.zeros(64, "i4")
    if d > 63:
        phi = phi[np.random.default_rng(seed).permutation(d)[:63]]
    p = np.ascontiguousarray(
        phi.reshape(-1, L, m).astype("u4") @ (np.uint32(1) << np.arange(m, dtype="u4")),
        dtype="u4",
    )
    buf = np.zeros((256, 3), "u4")
    ranklib = get_ranklib()
    chosen_dt = None
    n_found = 0
    for dt in dts:
        if dt > len(p) or dt < 1 or (m * L - dt) % 2:
            continue
        n_found = ranklib.plane84(
            m, L, len(p), dt, bw, seed + 100 * dt, tries, p.ctypes.data, buf.ctypes.data, log.ctypes.data
        )
        if n_found < 0:
            n_found = 0
            continue
        if n_found:
            chosen_dt = dt
            break
    if not n_found:
        return _simple_pairs(X)
    ps = buf[:n_found].astype(int).tolist()
    B = np.array([np.outer(unpack_bits(z, L), unpack_bits(s, m)).ravel() for s, a, b in ps for z in (a, b)], "u1").T
    G = lead._gf2_solve_mat(B, M.T)
    assert np.array_equal((B @ G) & 1, M.T)
    out = [
        (s, a, b, _remap_row_bits(pack_bits(G[2 * i]), active_rows), _remap_row_bits(pack_bits(G[2 * i + 1]), active_rows))
        for i, (s, a, b) in enumerate(ps)
    ]
    _matcheck(X, out)
    return out, dict(m=m, L=L, codim=chosen_dt, matrix_rank=m * L - d)


def _nullspace_bit_rows(rows: list[int], width: int) -> list[int]:
    rref = {}
    for r in rows:
        x = r
        while x:
            p = x.bit_length() - 1
            if p in rref:
                x ^= rref[p]
            else:
                for k_p in sorted(rref.keys(), reverse=True):
                    if k_p < p and ((x >> k_p) & 1):
                        x ^= rref[k_p]
                for k_p in list(rref.keys()):
                    if (rref[k_p] >> p) & 1:
                        rref[k_p] ^= x
                rref[p] = x
                break
    pivs = set(rref.keys())
    basis = []
    for fc in range(width):
        if fc in pivs:
            continue
        v = 1 << fc
        for pc, row in rref.items():
            if (row >> fc) & 1:
                v |= 1 << pc
        basis.append(v)
    return basis


def _odd_m20_block(X: np.ndarray, active_rows: list[int], seed: int):
    H, L, m = X.shape
    assert (H, L, m) == (92, 5, 20) and len(active_rows) == 91
    M = X[active_rows].reshape(91, 100)
    phi = lead._gf2_nullspace(M)
    d = len(phi)
    assert d == 9, f"Expected d=9 at m=20, got {d}"
    phi_u = phi.reshape(9, 5, 20)
    wts = np.uint32(1) << np.arange(20, dtype=np.uint32)
    phi_mask = (phi_u.astype(np.uint32) @ wts).tolist()
    cands = []
    for a, b in PLANES_F2_5:
        eqs = []
        ab = list(lead._bits(a))
        bb = list(lead._bits(b))
        for r in range(9):
            ea = 0
            for l in ab:
                ea ^= phi_mask[r][l]
            eb = 0
            for l in bb:
                eb ^= phi_mask[r][l]
            eqs.append(ea)
            eqs.append(eb)
        ns = _nullspace_bit_rows(eqs, 20)
        k_use = min(len(ns), 3)
        for comb in range(1, 1 << k_use):
            s = 0
            for idx_b in range(k_use):
                if (comb >> idx_b) & 1:
                    s ^= ns[idx_b]
            v1 = 0
            for l in ab:
                v1 |= s << (20 * l)
            v2 = 0
            for l in bb:
                v2 |= s << (20 * l)
            cands.append((s, a, b, v1, v2))
    rng = np.random.default_rng(seed)
    for _ in range(40):
        order = rng.permutation(len(cands))
        piv = {}
        ps = []
        for idx in order:
            s, a, b, v1, v2 = cands[int(idx)]
            x1 = v1
            while x1:
                p1 = x1.bit_length() - 1
                if p1 in piv:
                    x1 ^= piv[p1]
                else:
                    break
            if x1 == 0:
                continue
            p1 = x1.bit_length() - 1
            x2 = v2
            while x2:
                p2 = x2.bit_length() - 1
                if p2 == p1:
                    x2 ^= x1
                elif p2 in piv:
                    x2 ^= piv[p2]
                else:
                    break
            if x2 == 0:
                continue
            p2 = x2.bit_length() - 1
            piv[p1] = x1
            piv[p2] = x2
            ps.append((s, a, b))
            if len(ps) == 45:
                break
        if len(ps) == 45:
            break
    else:
        raise ValueError("odd_m20 failed")
    B = np.array([np.outer(unpack_bits(z, 5), unpack_bits(s, 20)).ravel() for s, a, b in ps for z in (a, b)], "u1").T
    R = lead._gf2_nullspace(np.vstack([B.T, M]))
    allq = lead._gf2_nullspace(B.T)
    extra = next(c for c in allq if np.any((M @ c) & 1))
    yy = np.vstack([R, extra]).reshape(10, 5, 20).astype(np.uint32) @ wts
    return ps, B, M, yy


def _compatible_m20(yy_a: np.ndarray, yy_b: np.ndarray):
    def lincond(Y, mask):
        z = np.bitwise_xor.reduce(Y[:, list(lead._bits(mask))], axis=1).astype(int).tolist()
        z[-1] |= 1 << 20
        return z
    for y1 in range(1, 32):
        la = lincond(yy_a, y1)
        for y2 in range(1, 4):
            eqs = la + lincond(yy_b, y2)
            mat = {}
            ok = True
            for t in eqs:
                if lead._add(mat, t & 0xFFFFF, t >> 20) == 1:
                    ok = False
                    break
            if not ok:
                continue
            s = 0
            for j in sorted(mat):
                row, rhs = mat[j]
                if (row & s).bit_count() % 2 != rhs:
                    s |= 1 << j
            if s > 0 and all(((t & 0xFFFFF) & s).bit_count() % 2 == (t >> 20) for t in eqs):
                return y1, y2, s
    raise ValueError("compatible_m20 failed")


def _build_bank_indicator_prefix(free_banks: int, base: dict, create_fn, q: dict):
    """Build exact high-bank indicators I_0..I_{B-1} (B in {2, 4, 5}) as the first 6/7/9
    products of the high basis (0 extra high-basis CCX!).
    Returns list `I_masks[h]` of wire bitmasks whose XOR of q[w] equals (1 << h) on all 93 banks."""
    assert free_banks in (2, 4, 5)
    ones = base[128]
    def make_prod(a_mask: int, b_mask: int) -> int:
        va = 0
        for w in lead._bits(a_mask):
            va ^= q[w]
        vb = 0
        for w in lead._bits(b_mask):
            vb ^= q[w]
        val = va & vb
        return create_fn(a_mask, b_mask, val)

    # On h in 0..92, h_6 & h_5 == 0 identically (64+32=96 > 92), so (~h_6)&(~h_5) = 1 ^ h_6 ^ h_5 is LINEAR (0 CCX)!
    ma = (1 << 128) | (1 << 10) | (1 << 9)
    # & (~h_4) -> 0..15 (1 CCX)
    wb = make_prod(ma, (1 << 128) | (1 << 8))
    # & (~h_3) -> 0..7
    wc = make_prod(1 << wb, (1 << 128) | (1 << 7))
    # & (~h_2) -> 0..3
    wd = make_prod(1 << wc, (1 << 128) | (1 << 6))
    # & (~h_1) -> 0..1
    we = make_prod(1 << wd, (1 << 128) | (1 << 5))
    # & (~h_0) -> {0}
    w0 = make_prod(1 << we, (1 << 128) | (1 << 4))
    I_masks = [1 << w0, (1 << we) ^ (1 << w0)]
    if free_banks >= 4:
        w2 = make_prod((1 << wd) ^ (1 << we), (1 << 128) | (1 << 4))
        I_masks.append(1 << w2)
        I_masks.append((1 << wd) ^ (1 << we) ^ (1 << w2))
    if free_banks >= 5:
        w45 = make_prod((1 << wc) ^ (1 << wd), (1 << 128) | (1 << 5))
        w4 = make_prod(1 << w45, (1 << 128) | (1 << 4))
        I_masks.append(1 << w4)
    for h_i, msk in enumerate(I_masks):
        v = 0
        for w in lead._bits(msk):
            v ^= q[w]
        assert v == (1 << h_i), f"Bank indicator I_{h_i} mismatch!"
    return I_masks


def _plan_bank_residual_writes(E_anf: np.ndarray, patch_bits: list[int], free_banks: int, mode_list: list[int]):
    """Exact ceil(B * r_patch / 2) paired writes for a (B, len(mode_list), r_patch) residual tensor
    on disjoint bank indicators I_0..I_{B-1} using our 3-bank x 2-bit algebraic identity!

    Returns list of `(s_30bit, h_p, h_q, l_mask_p, l_mask_q)` meaning:
      `(I_{h_p} ^ L_q) * (I_{h_q} ^ L_p) -> s_30bit` (if h_q >= 0),
      or `I_{h_p} * L_p -> s_30bit` (if h_q == -1, single leftover bank on odd B & odd r_patch).
    Here `l_mask_p` is a bitmask over indices `0..len(mode_list)-1` specifying the low linear form.
    """
    B, n_m, r_p = E_anf.shape
    assert B == free_banks and r_p == len(patch_bits) and n_m == len(mode_list)
    # Pack low masks L_fn[k, h] over indices 0..n_m-1
    L_fn = np.zeros((r_p, B), dtype=np.int64)
    for k in range(r_p):
        for h in range(B):
            msk = 0
            for mi in range(n_m):
                if E_anf[h, mi, k]:
                    msk |= 1 << mi
            L_fn[k, h] = msk

    writes = []
    if B in (2, 4):
        for k in range(r_p):
            s = 1 << patch_bits[k]
            for t in range(0, B, 2):
                lp, lq = int(L_fn[k, t]), int(L_fn[k, t + 1])
                if lp or lq:
                    writes.append((s, t, t + 1, lq, lp))
    elif B == 5:
        for k in range(r_p):
            s = 1 << patch_bits[k]
            lp, lq = int(L_fn[k, 0]), int(L_fn[k, 1])
            if lp or lq:
                writes.append((s, 0, 1, lq, lp))
        # Banks 2, 3, 4: exact 3-write identity for each pair of bits (k1, k2)!
        for k in range(0, r_p - 1, 2):
            b1, b2 = patch_bits[k], patch_bits[k + 1]
            u2, u3, u4 = int(L_fn[k, 2]), int(L_fn[k, 3]), int(L_fn[k, 4])
            v2, v3, v4 = int(L_fn[k + 1, 2]), int(L_fn[k + 1, 3]), int(L_fn[k + 1, 4])
            # (I_2 ^ (u3^v3)) * (I_3 ^ u2) -> b1
            if (u3 ^ v3) or u2:
                writes.append((1 << b1, 2, 3, u3 ^ v3, u2))
            # (I_2 ^ (v4^u4)) * (I_4 ^ v2) -> b2
            if (v4 ^ u4) or v2:
                writes.append((1 << b2, 2, 4, v4 ^ u4, v2))
            # (I_3 ^ u4) * (I_4 ^ v3) -> b1 | b2
            if u4 or v3:
                writes.append(((1 << b1) | (1 << b2), 3, 4, u4, v3))
        if r_p % 2 == 1:
            kl = r_p - 1
            bl = patch_bits[kl]
            u2, u3, u4 = int(L_fn[kl, 2]), int(L_fn[kl, 3]), int(L_fn[kl, 4])
            if u2 or u3:
                writes.append((1 << bl, 2, 3, u3, u2))
            if u4:
                writes.append((1 << bl, 4, -1, 0, u4))
    else:
        raise ValueError(f"Unsupported free_banks={free_banks}")

    # Exact algebraic check on (B, n_m, r_p)
    recon = np.zeros_like(E_anf)
    for s, hp, hq, la, lb in writes:
        for k, bbit in enumerate(patch_bits):
            if (s >> bbit) & 1:
                for mi in lead._bits(lb):
                    recon[hp, mi, k] ^= 1
                if hq >= 0:
                    for mi in lead._bits(la):
                        recon[hq, mi, k] ^= 1
    assert np.array_equal(recon, E_anf), "Bank residual write plan failed exact check!"
    return writes


def _assemble_and_verify_stages(
    x: np.ndarray,
    y: np.ndarray,
    checks_all: list,
    stages: list[dict],
    *,
    free_banks: int = 0,
    patch_bits: list[int] = (),
    zero_lo_bits: list[int] | None = None,
    patch_mode: str = "none",
    patch_anf: np.ndarray | None = None,
    h_ref: int = 0,
    seed: int = 84,
) -> dict:
    """Unified, side-effect-free Kickmix v2 assembler & bidirectional verifier (Q <= 128, Z_POW = 0).

    Each stage dict in `stages` has:
      - `cols`: list of low ANF monomials active in this stage (e.g. [1,2,3,7,11] or [1,2,4,8,3,12])
      - `pairs`: list of `(s_30bit, y_mask_local, z_mask_local, f_92bit, g_92bit)`
      - `extra_lo_mons` (optional): additional monomials needed for axis corrections
      - `late` (optional): delayed monomial index inside `cols` for tight `cap == 90` 5+5+5 stages.
    """
    assert x.shape == y.shape == (1473, 5)
    assert np.array_equal(gauge_bits(x), gauge_bits(y))
    h_idx = np.arange(1473) // 16
    assert np.array_equal(gauge_bits(x), gauge_bits(x[::16])[h_idx])

    d_raw = dbits30(x ^ y)
    p_raw = dbits30(x)
    t_rot = _rot_arr(d_raw, checks_all)
    z_rot = _rot_arr(p_raw, checks_all)
    MA = (1 << 92) - 1

    # Base high functions: const(128) + 7 addr bits(4..10) + 5 gauge bits + globally invariant planted checks!
    base = {128: (1 << 93) - 1}
    for b in range(7):
        base[4 + b] = pack_bits((np.arange(93) >> b) & 1)
    for lane in range(5):
        base[17 + 7 * lane] = pack_bits(gauge_bits(x[::16, lane]))

    S_span = lead._span([v & MA for v in base.values()])
    checks_planted = []
    patch_set = set(patch_bits)
    for j, S in checks_all:
        if j in patch_set:
            continue
        if (not t_rot[:, j].any()) and np.array_equal(z_rot[:, j], z_rot[::16, j][h_idx]):
            vec = pack_bits(z_rot[::16, j])
            if lead._add(S_span, vec & MA, 0) is None:
                base[wire_of_payload_bit(j)] = vec
                checks_planted.append((j, S))
    assert len(lead._lookup(base, MA)) == len(base)

    rng = np.random.default_rng(seed)
    free = [v & MA for v in base.values()]
    q = base.copy()
    events = []
    reserved = set()
    ns = len(base)
    hist = list(q.values())

    def alloc():
        return next(v for v in range(46, 128) if v not in q and v not in reserved)

    def create(a, b, val):
        w = alloc()
        q[w] = val
        events.append(("new", w, a, b, len(hist)))
        hist.append(val)
        return w

    def release(keep):
        phi = lead._choose_phi_184([v & MA for v in q.values()], keep, free, 92)
        hits = [w for w, v in q.items() if (v & phi).bit_count() % 2]
        assert hits and min(hits) >= 46
        w = hits[0]
        for j in hits[1:]:
            q[j] ^= q[w]
            events.append(("C", w, j))
        events.append(lead._measure_185(q, w, 93))

    # Deterministic triangular high-basis completion (0.001s, exact hi = 79 - r_plt, 0 steering failures!)
    def fill_high_basis(target_dim: int):
        if len(q) >= target_dim:
            return
        mon_mask = {0: 1 << 128}
        for b_i in range(7):
            mon_mask[1 << b_i] = 1 << (4 + b_i)
        S_cur = lead._span([v & MA for v in q.values()])
        for mask in sorted(range(1, 128), key=lambda m_v: (m_v.bit_count(), m_v)):
            if len(q) >= target_dim:
                break
            if mask.bit_count() < 2:
                continue
            lsb = mask & -mask
            ma, mb = mon_mask[mask ^ lsb], mon_mask[lsb]
            va = 0
            for w in lead._bits(ma):
                va ^= q[w]
            vb = 0
            for w in lead._bits(mb):
                vb ^= q[w]
            val = va & vb
            if lead._add(S_cur, val & MA, 0) is None:
                w_new = create(ma, mb, val)
                mon_mask[mask] = 1 << w_new
            else:
                B_now = lead._lookup(q, MA)
                mon_mask[mask] = lead._solve(B_now, val & MA)

    def steer(want, cap):
        assert len(lead._span(want + free)) <= cap
        z0_m = 1 << h_ref
        while True:
            live = [v & MA for v in q.values()]
            B = lead._span(live)
            need = [v for v in want if lead._add(B, v) is None]
            if not need:
                break
            if len(q) >= cap:
                release(lead._intersect_spans(live, free + want, 92))
            got = lead._steer_call(92, q, need, rng, 250000, 1, z0_m)
            if got is None:
                got = lead._steer_call(92, q, need, rng, 3000000, 1, 0)
            assert got is not None
            create(*got[:3])

    def chunks(pairs, cap):
        if cap >= 92 or not pairs:
            return [pairs]
        def make(seq):
            Z = lead._span(free)
            qq, left = [], []
            for i in seq:
                pp = pairs[i]
                T = Z.copy()
                lead._add(T, pp[3])
                lead._add(T, pp[4])
                if len(T) <= cap:
                    Z = T
                    qq.append(pp)
                else:
                    left.append(pp)
            return qq, left
        seq = list(range(len(pairs)))
        for j in range(90):
            if j:
                rng.shuffle(seq)
            a, b = make(seq)
            if not b:
                return [a]
            if len(lead._span(free + [v for pp in b for v in pp[3:]])) <= cap:
                return [a, b]
        out = []
        while seq:
            a, b = make(seq)
            assert len(a)
            out.append(a)
            seq = [pairs.index(pp) for pp in b]
        return out

    def factors(m_val: int, live: dict, prefer=None):
        cands = [(xv, xv ^ m_val) for xv in live if (xv & m_val) == xv and (xv ^ m_val) in live]
        if not cands:
            raise ValueError((m_val, list(live)))
        if prefer:
            for a, b in cands:
                if a in prefer and b in prefer:
                    return a, b
        return cands[0]

    # Initialize exact lo and hi residual targets (anchored at h_ref on main bits, 0 on zero_lo_bits!)
    z_lo_set = set(patch_bits if zero_lo_bits is None else zero_lo_bits)
    lo = []
    hi = []
    for j in range(30):
        hi.append(pack_bits(t_rot[::16, j]))
        if j in z_lo_set:
            lo.append(0)
        else:
            lo.append(pack_bits(t_rot[16 * h_ref : 16 * (h_ref + 1), j] ^ t_rot[16 * h_ref, j]))

    # Track total CCX breakdown cleanly
    patch_writes_ccx = 0
    patch_extra_lo_ccx = 0
    low_ccx_total = 0

    # --- Optional Early B-Bank Residual Patch (for `patch_mode == "full"`: all 15 low modes!) ---
    pre_built_stage0 = None
    if patch_mode == "full" and len(patch_bits) > 0:
        assert free_banks in (2, 4, 5) and patch_anf is not None
        I_masks = _build_bank_indicator_prefix(free_banks, base, create, q)
        # Build all 11 nonlinear low monomials {3,5,6,7,9,10,11,12,13,14,15} right now (peak <= 9+11=20 << 82!)
        all_mons = list(range(1, 16))
        s0_pref = (set(stages[0]["cols"]) | {1, 2, 4, 8}) if stages else set()
        L_live = {1 << i: i for i in range(4)}
        build_all = []
        for u in sorted([m for m in all_mons if m not in L_live], key=lambda v: (v.bit_count(), v)):
            a, b = factors(u, L_live, prefer=s0_pref)
            w = alloc()
            reserved.add(w)
            build_all.append((L_live[a], L_live[b], w, u))
            L_live[u] = w
        low_ccx_total += len(build_all)
        events.append(("patch_lo_open", [(a, b, w) for a, b, w, _ in build_all], dict(L_live)))

        p_writes = _plan_bank_residual_writes(patch_anf, list(patch_bits), free_banks, all_mons)
        patch_lo = {j: 0 for j in patch_bits}
        for s_mask, hp, hq, la_m, lb_m in p_writes:
            l1_tt = lead._mul_basis(la_m, [tt_monomial(m) for m in all_mons])
            l2_tt = lead._mul_basis(lb_m, [tt_monomial(m) for m in all_mons])
            U_hi = I_masks[hp]
            V_hi = I_masks[hq] if hq >= 0 else 0
            U_lo = [L_live[all_mons[i]] for i in lead._bits(la_m)]
            V_lo = [L_live[all_mons[i]] for i in lead._bits(lb_m)]
            # Update local patch_lo: (I_p ^ L_a)(I_q ^ L_b) -> I_p L_b ^ I_q L_a ^ (I_p I_q = 0) ^ (L_a L_b)
            for j in lead._bits(s_mask):
                patch_lo[j] ^= l1_tt & l2_tt
            events.append(("patch_pair", s_mask, U_hi, V_hi, U_lo, V_lo))
            patch_writes_ccx += 1

        # Emit pure-low linear corrections for the patch's own cross-terms while all 15 low monomials are live!
        anf_basis = {}
        for mon in range(16):
            lead._add(anf_basis, tt_monomial(mon), 1 << mon)
        patch_lfan = {m: 0 for m in all_mons}
        for j in patch_bits:
            for m in lead._bits(lead._solve(anf_basis, patch_lo[j])):
                assert m in patch_lfan
                patch_lfan[m] |= 1 << j
        events.append(("patch_lo_fanout", [(L_live[m], s) for m, s in patch_lfan.items() if s]))

        # Keep any nonlinear monomials needed by Stage 0 (saving 2..4 CCX!), HMR the rest!
        keep_mons = set()
        if stages:
            s0_cols = set(stages[0]["cols"])
            # Keep Stage 0's nonlinear monomials AND their ancestors in L_live
            s0_need = [m for m in s0_cols if m.bit_count() > 1]
            # Verify they form a closed build prefix from {1,2,4,8}
            for m in s0_need:
                keep_mons.add(m)
            # Ensure dependencies of kept monomials are also kept
            for a_w, b_w, w_q, u_m in reversed(build_all):
                if u_m in keep_mons:
                    for m_k, w_k in L_live.items():
                        if w_k in (a_w, b_w) and m_k.bit_count() > 1:
                            keep_mons.add(m_k)
        # Only keep if Stage 0 has room in Q <= 128!
        if len(keep_mons) + (92 - ns) <= 82 and stages and set(keep_mons) <= set(stages[0]["cols"]):
            to_close = [(a, b, w) for a, b, w, u in reversed(build_all) if u not in keep_mons]
            kept_build = [(a, b, w) for a, b, w, u in build_all if u in keep_mons]
            kept_L = {m: L_live[m] for m in ({1, 2, 4, 8} | keep_mons)}
            patch_extra_lo_ccx = len(to_close)
            events.append(("patch_lo_close", to_close))
            for _, _, w in to_close:
                reserved.remove(w)
            pre_built_stage0 = (kept_build, kept_L)
        else:
            to_close = [(a, b, w) for a, b, w, _ in reversed(build_all)]
            patch_extra_lo_ccx = len(to_close)
            events.append(("patch_lo_close", to_close))
            reserved.clear()

    # Build helper for standard stages
    def begin_stage(cols, prebuilt=None):
        nonlocal low_ccx_total
        if prebuilt is not None:
            kept_build, kept_L = prebuilt
            L = dict(kept_L)
            build = list(kept_build)
            new_build = []
            for u in cols:
                if u not in L:
                    a, b = factors(u, L)
                    w = alloc()
                    reserved.add(w)
                    new_build.append((L[a], L[b], w))
                    build.append((L[a], L[b], w))
                    L[u] = w
            low_ccx_total += len(new_build)
            events.append(("start", cols, new_build, [L[c] for c in cols]))
            return build, L
        L = {1 << i: i for i in range(4)}
        build = []
        # Ensure monomials are built in ascending popcount so ancestors exist
        order_build = sorted([u for u in cols if u not in L], key=lambda v: (v.bit_count(), v))
        # Also auto-include missing intermediate factors if any (e.g. 7 = 1 & 6 needs 6, or 13 = 1 & 12 needs 12)
        needed = []
        def ensure(u):
            if u in L or u in needed:
                return
            for x_try in list(L.keys()) + needed:
                if (x_try & u) == x_try and (x_try ^ u) in (list(L.keys()) + needed):
                    needed.append(u)
                    return
            # Build lowest-weight proper factor first
            lsb = u & -u
            ensure(u ^ lsb)
            needed.append(u)
        for u in order_build:
            ensure(u)
        for u in needed:
            a, b = factors(u, L)
            w = alloc()
            reserved.add(w)
            build.append((L[a], L[b], w))
            L[u] = w
        low_ccx_total += len(build)
        events.append(("start", cols, build, [L[c] for c in cols]))
        return build, L

    def event_product(pp, B, cols):
        s, yv, zv, f, g = pp
        wf, wg = lead._solve(B, f), lead._solve(B, g)
        assert wf is not None and wg is not None
        F = G = 0
        for w in lead._bits(wf):
            F ^= q[w]
        for w in lead._bits(wg):
            G ^= q[w]
        assert (F & MA) == f and (G & MA) == g
        l1 = lead._mul_basis(yv, [tt_monomial(i) for i in cols])
        l2 = lead._mul_basis(zv, [tt_monomial(i) for i in cols])
        for j in lead._bits(s):
            lo[j] ^= l1 & l2
            hi[j] ^= F & G
        events.append(("pair", s, wg, wf, yv, zv))

    # --- Execute all main stages ---
    for si, z in enumerate(stages):
        cols = z["cols"]
        ps = z["pairs"]
        # Count low scratch qubits required by this stage
        n_nl = sum(c.bit_count() > 1 for c in cols)
        # Check if extra intermediate factors are needed
        L_chk = {1, 2, 4, 8}
        def count_need(cs):
            s_set = set(L_chk)
            cnt = 0
            for u in sorted([c for c in cs if c not in s_set], key=lambda v: (v.bit_count(), v)):
                def add_u(v):
                    nonlocal cnt
                    if v in s_set:
                        return
                    if not any(((x & v) == x and (x ^ v) in s_set) for x in s_set):
                        add_u(v ^ (v & -v))
                    s_set.add(v)
                    cnt += 1
                add_u(u)
            return cnt
        n_lo_scr = count_need(cols)
        cap = 82 - n_lo_scr + ns

        # Optional delayed-monomial optimization for tight 5+5+5 Stage 2 (cap == 90, len(q) == 92)
        if z.get("late") is not None and cap == 90 and len(q) == 92 and si > 0:
            late = z["late"]
            early = [pp for pp in ps if not (((pp[1] | pp[2]) >> late) & 1)]
            rest = [pp for pp in ps if (((pp[1] | pp[2]) >> late) & 1)]
            if (
                len(lead._span([v for pp in early for v in pp[3:]])) <= 91
                and len(lead._span(free + [v for pp in rest for v in pp[3:]])) <= cap
            ):
                order = [i for i in range(len(cols)) if i != late] + [late]
                order = sorted(order[:-1], key=lambda i: cols[i].bit_count()) + [late]
                c1 = [cols[i] for i in order[:-1]]
                release([v for pp in early for v in pp[3:]])
                build, L_map = begin_stage(c1)
                B = lead._lookup(q, MA)
                for s0, yy, zz, ff, gg in early:
                    remap = lambda mv: sum(((mv >> i) & 1) << j for j, i in enumerate(order[:-1]))
                    event_product((s0, remap(yy), remap(zz), ff, gg), B, c1)
                want = [v for pp in rest for v in pp[3:]]
                release(lead._intersect_spans([v & MA for v in q.values()], free + want, 92))
                mon = cols[late]
                a, b = factors(mon, L_map)
                w = alloc()
                reserved.add(w)
                L_map[mon] = w
                last = (L_map[a], L_map[b], w)
                build = build + [last]
                low_ccx_total += 1
                events.append(("start", cols, [last], [L_map[c] for c in cols]))
                steer(want, cap)
                B = lead._lookup(q, MA)
                for pp in rest:
                    event_product(pp, B, cols)
                events.append(("end", build))
                reserved.clear()
                continue

        pre = pre_built_stage0 if si == 0 else None
        # Deterministically fill the full 92-dim high basis on first stage with room (cap >= 92)!
        if len(q) < 92 and cap >= 92:
            fill_high_basis(92)
        blocks = chunks(ps, cap)
        want0 = [v for pp in blocks[0] for v in pp[3:]] if blocks[0] else []
        while len(q) > cap:
            release(lead._intersect_spans([v & MA for v in q.values()], free + want0, 92))
        build, L_map = begin_stage(cols, prebuilt=pre)
        for block in blocks:
            want = [v for pp in block for v in pp[3:]]
            if want:
                steer(want, cap)
            B = lead._lookup(q, MA)
            for pp in block:
                event_product(pp, B, cols)
        events.append(("end", build))
        reserved.clear()

    # Check if any residual pure-low `lo[j]` monomial wasn't built in any stage (e.g. plane84 cross-terms)
    anf_basis = {}
    for mon in range(16):
        lead._add(anf_basis, tt_monomial(mon), 1 << mon)
    lfan = [0] * 16
    for j in range(30):
        for m in lead._bits(lead._solve(anf_basis, lo[j])):
            lfan[m] |= 1 << j
    seen_mons = {1, 2, 4, 8}
    for z in stages:
        seen_mons.update(z["cols"])
    missing_lo_mons = [m for m in range(1, 16) if lfan[m] and m not in seen_mons]
    if missing_lo_mons:
        # Build any extra monomials needed for pure-low axis corrections in one cleanup stage (after releasing space)
        n_m_scr = len(missing_lo_mons)
        # Also include any ancestors
        s_tmp = {1, 2, 4, 8}
        extra_build_mons = []
        for u in sorted(missing_lo_mons, key=lambda v: (v.bit_count(), v)):
            def _ins(v):
                if v in s_tmp:
                    return
                if not any(((x & v) == x and (x ^ v) in s_tmp) for x in s_tmp):
                    _ins(v ^ (v & -v))
                s_tmp.add(v)
                extra_build_mons.append(v)
            _ins(u)
        cap_ex = 82 - len(extra_build_mons) + ns
        while len(q) > cap_ex:
            release(free)
        build_ex, _ = begin_stage(extra_build_mons)
        events.append(("end", build_ex))
        reserved.clear()

    # Complete 93rd high basis dimension for singleton bank h = 92
    b_hist = {}
    for i, v in enumerate(hist):
        lead._add(b_hist, v, 1 << i)
    extra93 = 0
    while any(lead._solve(b_hist, v) is None for v in hi):
        if len(q) == ns + 82:
            release(free)
        pool = list(q)[1:]
        for _ in range(3000):
            a = g = 0
            for w in pool:
                cv = int(rng.integers(4))
                a ^= (cv & 1) << w
                g ^= (cv >> 1) << w
            F = G = 0
            for w in lead._bits(a):
                F ^= q[w]
            for w in lead._bits(g):
                G ^= q[w]
            if lead._add(b_hist, F & G, 1 << len(hist)) is None:
                create(a, g, F & G)
                break
        else:
            raise AssertionError("high completion failed")
        extra93 += 1

    terminal = lead._terminal_185(base, q, 93)
    assert terminal is not None
    hfan = [0] * len(hist)
    for j in range(30):
        for i in lead._bits(lead._solve(b_hist, hi[j])):
            hfan[i] |= 1 << j

    # --- Emit actual Kickmix v2 gate list ---
    bld = km.InvolutionBuilder()
    bld.emit_gauge_conjugation()

    def emit_rotate(rows):
        for j, S in rows:
            for i in lead._bits(S ^ (1 << j)):
                bld.add("CX", wire_of_payload_bit(i), wire_of_payload_bit(j))

    emit_rotate(checks_all)

    def fanout(w, s):
        for j in lead._bits(s):
            if w == 128:
                bld.add("X", wire_of_payload_bit(j))
            else:
                bld.add("CX", w, wire_of_payload_bit(j))

    for i, w in enumerate(base):
        fanout(w, hfan[i])
    low_sent = set()
    # Emit linear low wire fanouts {1,2,4,8} right away (always live!)
    for bit_i in range(4):
        m_lin = 1 << bit_i
        if lfan[m_lin]:
            fanout(bit_i, lfan[m_lin])
            low_sent.add(m_lin)

    lw = []
    for ev in events + terminal:
        typ, *op = ev
        if typ == "new":
            w, a, g, i = op
            assert bld.emit_product_to_target(
                list(lead._bits(a & ((1 << 128) - 1))), a >> 128,
                list(lead._bits(g & ((1 << 128) - 1))), g >> 128, w
            ) == 1
            fanout(w, hfan[i])
        elif typ == "patch_lo_open":
            b_list, _ = op
            for a, g, w in b_list:
                bld.add("CCX", a, g, w)
        elif typ == "patch_pair":
            s_mask, U_hi, V_hi, U_lo, V_lo = op
            U = list(lead._bits(U_hi & ((1 << 128) - 1))) + list(U_lo)
            V = list(lead._bits(V_hi & ((1 << 128) - 1))) + list(V_lo)
            bld.emit_product_fanout_inplace(U, U_hi >> 128, V, V_hi >> 128, [wire_of_payload_bit(j) for j in lead._bits(s_mask)])
        elif typ == "patch_lo_fanout":
            for w_q, s_m in op[0]:
                fanout(w_q, s_m)
        elif typ == "patch_lo_close":
            for a, g, w in op[0]:
                bld.emit_hmr_and_repair(w, [(a, g)])
        elif typ == "start":
            cols, build, lw = op
            for a, g, w in build:
                bld.add("CCX", a, g, w)
            for mv, w in zip(cols, lw):
                if mv not in low_sent and lfan[mv]:
                    fanout(w, lfan[mv])
                    low_sent.add(mv)
        elif typ == "end":
            for a, g, w in reversed(op[0]):
                bld.emit_hmr_and_repair(w, [(a, g)])
        elif typ == "pair":
            s, A_w, B_w, Y_m, Z_m = op
            U = list(lead._bits(A_w & ((1 << 128) - 1))) + [lw[j] for j in lead._bits(Y_m)]
            V = list(lead._bits(B_w & ((1 << 128) - 1))) + [lw[j] for j in lead._bits(Z_m)]
            bld.emit_product_fanout_inplace(U, A_w >> 128, V, B_w >> 128, [wire_of_payload_bit(j) for j in lead._bits(s)])
        elif typ == "C":
            bld.add("CX", *op)
        elif typ == "M":
            bld.emit_hmr_and_repair(*op)
        else:
            raise ValueError(typ)

    emit_rotate(list(reversed(checks_all)))
    bld.emit_gauge_conjugation()

    raw = km.encode_kmb(bld.ops)
    ver = km.verify_kmb_bidirectional(raw, 1473, 11, 7, 5, x, y, True, seed=8400 + seed)
    main_writes = sum(len(z["pairs"]) for z in stages)
    hi_ccx = len(hist) - ns
    assert bld.ccx_count == ver["ccx"] == low_ccx_total + hi_ccx + main_writes + patch_writes_ccx
    assert ver["nq"] <= 128 and ver["z_pow"] == 0 and ver["mutations_rejected"] == ver["mutations_total"] >= 21
    return dict(
        lo=int(low_ccx_total),
        hi=int(hi_ccx),
        main_writes=int(main_writes),
        patch_writes=int(patch_writes_ccx),
        patch_extra_lo=int(patch_extra_lo_ccx),
        writes=int(main_writes + patch_writes_ccx),
        r_checks=len(checks_all),
        r_planted=len(checks_planted),
        r_patch=len(patch_bits),
        ccx=int(ver["ccx"]),
        nq=int(ver["nq"]),
        hmr=int(ver["hmr"]),
        ops=int(ver["ops"]),
        z_pow=int(ver["z_pow"]),
        extra93=int(extra93),
        checked_dirs=2946,
        mutations_rejected=int(ver["mutations_rejected"]),
        mutations_total=int(ver["mutations_total"]),
        circuit_sha256=str(ver["sha256"]),
        verified=True,
    )


def _colbasis_cols(V: np.ndarray):
    b = {}
    ix = []
    out = []
    for j, c in enumerate(V.T):
        v = pack_bits(c)
        a = lead._solve(b, v)
        if a is None:
            a = 1 << len(ix)
            lead._add(b, v, a)
            ix.append(j)
            out.append(0)
        for k in lead._bits(a):
            out[k] |= 1 << j
    return ix, out


def compile_decoupled_plsb_follower(
    x: np.ndarray,
    y: np.ndarray,
    checks_all: list,
    *,
    free_banks: int = 5,
    patch_mode: str = "full",
    group_spec: str = "555",
    use_odd_m20: bool = False,
    seed: int = 84,
    bw: int = 16,
    tries: int = 3,
) -> dict:
    """Compile & bidirectionally verify a `P_LSB` (`L=15`) follower with decoupled banks `0..free_banks-1`!

    `patch_mode`:
      - `"full"`: Exact B-bank residual patch (`L_patch = 15`, ALL 15 low modes unconstrained on `h=0..B-1`)!
      - `"L4"`: Weakly-constrained B-bank patch (`L_patch = 4` linear low modes = `+2*r_patch` CCX, `0` extra `lo/hi`)!
      - `"none"`: Standard coupled (`free_banks = 0`, all 92 banks obey `checks_all`)!
      - `"naive"`: Naive compile WITHOUT residual patch (demonstrates exact write rank `m` blowup to `m=30`!)!
    """
    if patch_mode == "naive":
        # Naive: no checks used for compression (demonstrates m blowup to 30!)
        h_ref = 0
        patch_bits = []
        active_checks = []
        t_rot = dbits30(x ^ y)
    elif patch_mode == "none" or free_banks == 0:
        h_ref = 0
        patch_bits = []
        active_checks = checks_all
        t_rot = _rot_arr(dbits30(x ^ y), active_checks)
    else:
        h_ref = free_banks
        active_checks = checks_all
        t_rot = _rot_arr(dbits30(x ^ y), active_checks)
        patch_bits = [j for j, _ in checks_all if t_rot[:, j].any()]

    # Compute mixed tensor M_rot anchored at h_ref on main bits, 0 on patch bits
    t92 = t_rot[:1472].reshape(92, 16, 30)
    M_rot = np.zeros_like(t92)
    patch_set = set(patch_bits)
    for j in range(30):
        if j in patch_set:
            M_rot[:, :, j] = t92[:, :, j] ^ t92[:, :1, j]
        else:
            M_rot[:, :, j] = t92[:, :, j] ^ t92[:, :1, j] ^ t92[h_ref : h_ref + 1, :, j] ^ t92[h_ref : h_ref + 1, :1, j]

    anf_all = anf16(M_rot)  # (92, 16, 30)
    patch_anf = None
    if patch_mode == "full" and patch_bits:
        assert not anf_all[free_banks:, 1:, :][:, :, patch_bits].any(), "Patch bits not zero on h >= free_banks!"
        patch_anf = anf_all[:free_banks, 1:, :][:, :, patch_bits].copy()
        anf_all[:, :, patch_bits] = 0

    # Extract main mixed tensor (zero on patch_bits if patch_mode=='full', or includes L4 patch bits if 'L4')
    main_bits = [j for j in range(30) if j not in patch_set]
    M_main_flat = M_rot[:, :, main_bits].reshape(1472, len(main_bits))
    idx_local, fan_local = _colbasis_cols(M_main_flat)
    m_eff = len(idx_local)
    # Map fan_local back to 30-bit masks in rotated coordinates!
    fan30 = []
    for f_m in fan_local:
        m30 = 0
        for b_i in lead._bits(f_m):
            m30 |= 1 << main_bits[b_i]
        fan30.append(m30)
    A_main = anf_all[:, :, [main_bits[i] for i in idx_local]]  # (92, 16, m_eff)
    active_rows = [h for h in range(92) if h != h_ref]

    groups_cols = G555 if group_spec == "555" else G87
    stages = []
    if use_odd_m20 and group_spec == "555" and m_eff == 20:
        P_c, Q_c, R_c = G555
        d_P = len(lead._gf2_nullspace(A_main[:, P_c][active_rows].reshape(91, 100)))
        d_Q = len(lead._gf2_nullspace(A_main[:, Q_c][active_rows].reshape(91, 100)))
        if d_P == 9 and d_Q == 9:
            for attempt in range(25):
                try:
                    u = _odd_m20_block(A_main[:, P_c], active_rows, seed=8400 + 37 * attempt + seed)
                    v = _odd_m20_block(A_main[:, Q_c], active_rows, seed=8401 + 37 * attempt + seed)
                    y1, y2, s_join = _compatible_m20(u[3], v[3])
                    break
                except ValueError:
                    pass
            else:
                raise ValueError("odd_m20 join-singles failed")

            def _fin(X_blk, res, s_j, ym, cols_out):
                ps, B_m, M_m, _ = res
                B_full = np.column_stack([B_m, np.outer(unpack_bits(ym, 5), unpack_bits(s_j, 20)).ravel()])
                H_sol = lead._gf2_solve_mat(B_full, M_m.T)
                pairs_raw = [
                    (sv, av, bv, _remap_row_bits(pack_bits(H_sol[2 * i]), active_rows), _remap_row_bits(pack_bits(H_sol[2 * i + 1]), active_rows))
                    for i, (sv, av, bv) in enumerate(ps)
                ]
                tail = _remap_row_bits(pack_bits(H_sol[-1]), active_rows)
                return dict(cols=cols_out, pairs=[(lead._mul_basis(sv, fan30), av, bv, f, g) for sv, av, bv, f, g in pairs_raw]), tail

            left, f_tail = _fin(A_main[:, P_c], u, s_join, y1, P_c + Q_c[:2])
            right, g_tail = _fin(A_main[:, Q_c], v, s_join, y2, Q_c)
            left["pairs"].append((lead._mul_basis(s_join, fan30), y1, y2 << 5, f_tail, g_tail))
            stages = [left, right]
        else:
            # Rank < 91 (d >= 10) on P_c or Q_c: plane84 already achieves <= 45 pairs directly!
            for gi, cols in enumerate((P_c, Q_c)):
                ps, _ = _solve84_on_rows(A_main[:, cols], active_rows, [12, 10, 8, 6], seed + gi, bw=bw, tries=tries)
                stages.append(dict(cols=cols, pairs=[(lead._mul_basis(s, fan30), a, b, f, g) for s, a, b, f, g in ps]))

        stage2 = None
        fallback_s2 = None
        for trial in range(30):
            ps_r, info_r = _solve84_on_rows(A_main[:, R_c], active_rows, [12, 10, 8, 6], seed=9000 + seed + trial, bw=12, tries=2)
            if info_r.get("codim", 0) < 8:
                continue
            pr = [(lead._mul_basis(s, fan30), a, b, f, g) for s, a, b, f, g in ps_r]
            cands = [(sum(bool(((pp[1] | pp[2]) >> j) & 1) for pp in pr), j) for j in range(5)]
            n_rest, j_best = min(cands)
            cand_s2 = dict(cols=R_c, pairs=pr, late=j_best)
            if fallback_s2 is None or len(pr) < len(fallback_s2["pairs"]):
                fallback_s2 = cand_s2
            if 2 * n_rest + 13 <= 90:
                stage2 = cand_s2
                break
        if stage2 is None:
            stage2 = fallback_s2
        assert stage2 is not None, "odd_m20 stage 2 failed"
        stages.append(stage2)
    else:
        for gi, cols in enumerate(groups_cols):
            X = A_main[:, cols, :]
            L = len(cols)
            if L * m_eff <= 91:
                ps, info = _simple_pairs(X)
            else:
                dt_max = min(L * m_eff - 91, m_eff // 2 + L + 2)
                dt_max -= (dt_max - L * m_eff) & 1
                ps, info = _solve84_on_rows(X, active_rows, list(range(dt_max, 0, -2)), seed + gi, bw=bw, tries=tries)
            pr = [(lead._mul_basis(s, fan30), a, b, f, g) for s, a, b, f, g in ps]
            st_dict = dict(cols=cols, pairs=pr)
            if group_spec == "555" and cols == [5, 6, 9, 10, 15]:
                cands = [(sum(bool(((pp[1] | pp[2]) >> j) & 1) for pp in pr), j) for j in range(5)]
                _, j_best = min(cands)
                st_dict["late"] = j_best
            stages.append(st_dict)

    # If patch_mode == "L4": append +2 * r_patch linear-low paired writes (1,2) & (4,8) into Stage 0/1!
    if patch_mode == "L4" and patch_bits:
        assert not anf_all[:, [3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15]][:, :, patch_bits].any()
        l4_pairs = []
        for j_p in patch_bits:
            f1 = pack_bits(anf_all[:, 1, j_p])
            f2 = pack_bits(anf_all[:, 2, j_p])
            f4 = pack_bits(anf_all[:, 4, j_p])
            f8 = pack_bits(anf_all[:, 8, j_p])
            if f1 or f2:
                l4_pairs.append((1 << j_p, 1, 2, f1, f2))  # cols=[1,2,4,8]: bit 0=1, bit 1=2
            if f4 or f8:
                l4_pairs.append((1 << j_p, 4, 8, f4, f8))  # bit 2=4, bit 3=8
        stages.insert(0, dict(cols=[1, 2, 4, 8], pairs=l4_pairs))

    res = _assemble_and_verify_stages(
        x, y, active_checks, stages,
        free_banks=free_banks if patch_mode == "full" else 0,
        patch_bits=patch_bits if patch_mode in ("full", "L4") else (),
        patch_mode=patch_mode if patch_mode == "full" else "none",
        patch_anf=patch_anf,
        h_ref=h_ref,
        seed=seed,
    )
    res["m_eff"] = int(m_eff)
    res["patch_mode"] = patch_mode
    res["group_spec"] = group_spec
    res["use_odd_m20"] = bool(use_odd_m20)
    return res


def _closed_tri_pairs(anf_arr: np.ndarray, bit_list: list[int], triplet: list[int], cols_stage: list[int]):
    """Emit D-CHEM-0015's exact 3-write-per-2-bit closed-triplet writes on a multiplicatively
    closed 3-mode triplet like [1,2,3] or [4,8,12] (0 cross-terms outside the triplet!)."""
    idx_in_stage = [cols_stage.index(m) for m in triplet]
    b0, b1, b2 = [1 << i for i in idx_in_stage]
    out = []
    # Pair consecutive bits (j1, j2): 3 writes for 2 bits!
    # Tuple (s, a, b, f, g) produces (g ^ a)*(f ^ b) = f*a + g*b + f*g + a*b!
    for k in range(0, len(bit_list) - 1, 2):
        j1, j2 = bit_list[k], bit_list[k + 1]
        u0, u1, u2 = [pack_bits(anf_arr[:, m, j1]) for m in triplet]
        v0, v1, v2 = [pack_bits(anf_arr[:, m, j2]) for m in triplet]
        # Write 1 -> j1: f1*b0 + g1*b1 with f1=u0, g1=u1^v1
        # Write 2 -> j2: f2*b0 + g2*b2 with f2=v0, g2=v2^u2
        # Write 3 -> j1|j2: f3*b1 + g3*b2 with f3=v1, g3=u2
        if u0 or (u1 ^ v1):
            out.append((1 << j1, b0, b1, u0, u1 ^ v1))
        if v0 or (v2 ^ u2):
            out.append((1 << j2, b0, b2, v0, v2 ^ u2))
        if v1 or u2:
            out.append(((1 << j1) | (1 << j2), b1, b2, v1, u2))
    if len(bit_list) % 2 == 1:
        jl = bit_list[-1]
        u0, u1, u2 = [pack_bits(anf_arr[:, m, jl]) for m in triplet]
        if u0 or u1:
            out.append((1 << jl, b0, b1, u0, u1))
        if u2:
            out.append((1 << jl, b2, 0, u2, 0))
    return out


def compile_splitL_follower(
    x: np.ndarray,
    y: np.ndarray,
    checks_all: list,
    *,
    L_msb=12,
    L_lsb=6,
    arch: str = "shared",
    free_banks: int = 0,
    patch_mode: str = "none",
    seed: int = 84,
    bw: int = 16,
    tries: int = 3,
) -> dict:
    """Real Kickmix v2 (`Q <= 128`, `Z_POW = 0`, phase-free `HMR`) compiler for ALL Split-L + P_LSB
    architectures, optionally combined with our Exact B-Bank Residual Patch (`free_banks in {2, 4, 5}`)!

    Supported `(L_msb, L_lsb, arch)`:
      - `(6, 6, "closed")`: Uniform L=6 closed-triplet `tri` (`lo = 2` CCX, `132–172` CCX)!
      - `("7c", "7c", "closed")`: Multiplicatively closed M=8 `L=7c` `{1..7}` + `plane84` (`lo = 4` CCX)!
      - `(7, 6, "closed")`: Split-L `L_msb=7` (`{1,2,4,8,3,12,5}`) + `L_lsb=6` (`lo = 3` CCX, `141–166` CCX)!
      - `(8, 6, "closed")`: Split-L `L_msb=8` (`{1,2,4,8,3,12,5,10}`) + `L_lsb=6` (`lo = 4` CCX, `149–174` CCX)!
      - `(12, 6, "disjoint")`: Split-L `L_msb=12` + `L_lsb=6` closed pairs (`lo = 8`, ZERO `plane84` mixing)!
      - `(12, 6, "shared")`: Split-L `L_msb=12` + `L_lsb=6` joint `plane84(30-r, L=6)` (`lo = 11`, `-4..-7` CCX net)!
      - `(12, 12, "shared")`: Uniform `L=12` + `P_LSB` (6+6 `plane84`)!
      - `(15, 6, "shared")`: Exact `L_msb=15` MSBs + `L_lsb=6` LSBs (`lo = 11`, `196–221` CCX)!
      - `(15, "7c", "shared")`: Exact `L_msb=15` MSBs + `L_lsb=7c` LSBs (`plane84` on `{1..7}` + `plane84` on `{8..15}`)!
    """
    t_rot = _rot_arr(dbits30(x ^ y), checks_all)
    if patch_mode == "none" or free_banks == 0:
        h_ref = 0
        patch_bits = []
    else:
        h_ref = free_banks
        # Any bit violating L_msb / L_lsb / P_LSB on h < free_banks goes into patch_bits!
        # For P_LSB decoupling (keeping L_msb/L_lsb on main bits): only check bits go into patch_bits.
        # For FULL 1-body decoupling (all 30 bits unconstrained on h < free_banks):
        # detect which bits violate the code on h < free_banks!
        t92_chk = t_rot[:1472].reshape(92, 16, 30)
        anf_chk = anf16(t92_chk ^ t92_chk[:, :1, :])
        piv_set = {j for j, _ in checks_all}
        patch_bits = []
        for j in range(30):
            if j in piv_set and t_rot[:, j].any():
                patch_bits.append(j)
            elif free_banks > 0:
                L_j = L_msb if j in MSB_COLS else L_lsb
                if L_j != 15:
                    forb = [m for m in range(1, 16) if m not in LOW_MODES_MAP[L_j]]
                    if anf_chk[:free_banks, forb, j].any():
                        patch_bits.append(j)

    t92 = t_rot[:1472].reshape(92, 16, 30)
    M_rot = np.zeros_like(t92)
    patch_set = set(patch_bits)
    # For bits that ONLY violate on forbidden low modes (when L_msb/L_lsb < 15 on main bits),
    # we split ONLY the forbidden modes into patch_anf (NOT all 15 modes!), keeping main_bits intact!
    piv_set = {j for j, _ in checks_all}
    check_patch_bits = [j for j in patch_bits if j in piv_set]
    mode_patch_bits = [j for j in patch_bits if j not in piv_set]

    for j in range(30):
        if j in set(check_patch_bits):
            M_rot[:, :, j] = t92[:, :, j] ^ t92[:, :1, j]
        else:
            M_rot[:, :, j] = t92[:, :, j] ^ t92[:, :1, j] ^ t92[h_ref : h_ref + 1, :, j] ^ t92[h_ref : h_ref + 1, :1, j]

    anf_all = anf16(M_rot)
    patch_anf = None
    if patch_mode == "full" and patch_bits:
        patch_anf = np.zeros((free_banks, 15, len(patch_bits)), dtype=np.uint8)
        for pi_idx, j in enumerate(patch_bits):
            if j in set(check_patch_bits):
                assert not anf_all[free_banks:, 1:, j].any()
                patch_anf[:, :, pi_idx] = anf_all[:free_banks, 1:, j]
                anf_all[:, :, j] = 0
            else:
                L_j = L_msb if j in MSB_COLS else L_lsb
                forb = [m for m in range(1, 16) if m not in LOW_MODES_MAP[L_j]]
                assert not anf_all[free_banks:, forb, j].any()
                for m in forb:
                    patch_anf[:, m - 1, pi_idx] = anf_all[:free_banks, m, j]
                    anf_all[:free_banks, m, j] = 0

    active_rows = [h for h in range(92) if h != h_ref]
    lsb_active = [j for j in LSB_COLS if j not in piv_set]
    msb_active = list(MSB_COLS)
    all_active = msb_active + lsb_active  # m = 30 - r bits!

    stages = []

    def _plane84_stage(cols: list[int], bit_subset: list[int], sd: int):
        sub_A = anf_all[:, cols, :][:, :, bit_subset]  # (92, L, m_sub)
        m_sub = len(bit_subset)
        L_sub = len(cols)
        if L_sub * m_sub <= 91:
            ps, _ = _simple_pairs(sub_A)
        else:
            dt_max = min(L_sub * m_sub - 91, m_sub // 2 + L_sub + 2)
            dt_max -= (dt_max - L_sub * m_sub) & 1
            ps, _ = _solve84_on_rows(sub_A, active_rows, list(range(dt_max, 0, -2)), sd, bw=bw, tries=tries)
        fan_sub = [1 << j for j in bit_subset]
        return dict(cols=cols, pairs=[(lead._mul_basis(s, fan_sub), a, b, f, g) for s, a, b, f, g in ps])

    def _closed_pair_stage(pair_list: list[tuple[int, int]], bit_subset: list[int]):
        cols = []
        for a, b in pair_list:
            if a not in cols:
                cols.append(a)
            if b not in cols:
                cols.append(b)
        pairs_out = []
        for a, b in pair_list:
            ia = 1 << cols.index(a)
            ib = 1 << cols.index(b)
            for j in bit_subset:
                fa = pack_bits(anf_all[:, a, j])
                fb = pack_bits(anf_all[:, b, j])
                if fa or fb:
                    pairs_out.append((1 << j, ia, ib, fa, fb))
        return dict(cols=cols, pairs=pairs_out)

    if (L_msb, L_lsb, arch) == (6, 6, "closed"):
        cols6 = [1, 2, 3, 4, 8, 12]
        p_all = _closed_tri_pairs(anf_all, all_active, [1, 2, 3], cols6) + _closed_tri_pairs(anf_all, all_active, [4, 8, 12], cols6)
        stages = [dict(cols=cols6, pairs=p_all)]

    elif (L_msb, L_lsb, arch) == ("7c", "7c", "closed"):
        cols7c = [1, 2, 3, 4, 5, 6, 7]
        stages = [_plane84_stage(cols7c, all_active, seed)]

    elif (L_msb, L_lsb, arch) == (7, 6, "closed"):
        # LSBs: closed triplets {1,2,3} & {4,8,12} -> 3*(15-r) writes
        # MSBs: closed triplet {1,2,3} -> 23 writes, plus closed pairs (4,5) & (8,12) -> 30 writes! Total lo = 3 ({3,12,5})!
        cols7 = [1, 2, 3, 4, 5, 8, 12]
        p_all = (
            _closed_tri_pairs(anf_all, all_active, [1, 2, 3], cols7)
            + _closed_tri_pairs(anf_all, lsb_active, [4, 8, 12], cols7)
        )
        i4, i5, i8, i12 = [1 << cols7.index(m) for m in (4, 5, 8, 12)]
        for j in msb_active:
            f4, f5 = pack_bits(anf_all[:, 4, j]), pack_bits(anf_all[:, 5, j])
            if f4 or f5:
                p_all.append((1 << j, i4, i5, f4, f5))
            f8, f12 = pack_bits(anf_all[:, 8, j]), pack_bits(anf_all[:, 12, j])
            if f8 or f12:
                p_all.append((1 << j, i8, i12, f8, f12))
        stages = [dict(cols=cols7, pairs=p_all)]

    elif (L_msb, L_lsb, arch) == (8, 6, "closed"):
        # Stage 0 ({1,2,3,4,8,12}, lo=2): LSBs on {1,2,3}+{4,8,12} AND MSBs on (2,3) & (4,12)!
        # Stage 1 ({1,5,8,10}, lo=2): MSBs on (1,5) & (8,10)! Peak lo scratch = 2 -> Q <= 127, 0 evictions!
        cols_s0 = [1, 2, 3, 4, 8, 12]
        p0 = (
            _closed_tri_pairs(anf_all, lsb_active, [1, 2, 3], cols_s0)
            + _closed_tri_pairs(anf_all, lsb_active, [4, 8, 12], cols_s0)
        )
        for a, b in [(2, 3), (4, 12)]:
            ia, ib = 1 << cols_s0.index(a), 1 << cols_s0.index(b)
            for j in msb_active:
                fa, fb = pack_bits(anf_all[:, a, j]), pack_bits(anf_all[:, b, j])
                if fa or fb:
                    p0.append((1 << j, ia, ib, fa, fb))
        stages = [dict(cols=cols_s0, pairs=p0), _closed_pair_stage([(1, 5), (8, 10)], msb_active)]

    elif (L_msb, L_lsb, arch) == (12, 6, "disjoint"):
        # Completely disjoint MSB (6 closed pairs of L12, 90 writes) + LSB (closed tri L6, 3*(15-r) writes)!
        # Peak lo scratch <= 3 per stage -> lo = 8 CCX, Q <= 128, ZERO evictions!
        cols_s0 = [1, 2, 3, 7, 4, 8, 12]
        p0 = (
            _closed_tri_pairs(anf_all, lsb_active, [1, 2, 3], cols_s0)
            + _closed_tri_pairs(anf_all, lsb_active, [4, 8, 12], cols_s0)
        )
        for a, b in [(8, 12), (3, 7)]:
            ia, ib = 1 << cols_s0.index(a), 1 << cols_s0.index(b)
            for j in msb_active:
                fa, fb = pack_bits(anf_all[:, a, j]), pack_bits(anf_all[:, b, j])
                if fa or fb:
                    p0.append((1 << j, ia, ib, fa, fb))
        stages = [
            dict(cols=cols_s0, pairs=p0),
            _closed_pair_stage([(1, 9), (2, 10), (4, 6)], msb_active),  # 3 scratch: {9, 10, 6}!
            _closed_pair_stage([(5, 13)], msb_active),  # 2 scratch: {5, 13}!
        ]

    elif (L_msb, L_lsb, arch) == (12, 6, "shared"):
        # Shared Stage 0: joint plane84(30-r, L=6) on {1,2,4,8,3,12} (2 scratch -> Q<=127)!
        # Stage 1: {5, 13} (2 scr, 15 writes); Stage 2: {6, 7} (2 scr, 15 writes);
        # Stage 3: {9, 10, 11, 14, 15} (5 scr, 15 writes on (9,10) + pays all lo[9,10,11,14,15] -> lo = 11 EXACT!)
        s3 = _closed_pair_stage([(9, 10)], msb_active)
        s3["cols"] = [9, 10, 11, 14, 15]
        stages = [
            _plane84_stage([1, 2, 4, 8, 3, 12], all_active, seed),
            _closed_pair_stage([(5, 13)], msb_active),   # 5=1&4, 13=5&8 -> 2 scratch!
            _closed_pair_stage([(6, 7)], msb_active),    # 6=2&4, 7=1&6 -> 2 scratch!
            s3,
        ]

    elif (L_msb, L_lsb, arch) == (12, 12, "shared"):
        # Uniform L=12: 6+6 plane84 on {1,2,4,8,3,12} and {5,6,7,9,10,13} (Wait: {5,6,7,9,10,13} is 6 scratch;
        # fits if r_plt >= 3; otherwise split into 6 + (3+3) or use 4+4+4!)
        if len(checks_all) >= 4 and patch_mode == "none":
            stages = [
                _plane84_stage([1, 2, 4, 8, 3, 12], all_active, seed),
                _plane84_stage([5, 6, 7, 9, 10, 13], all_active, seed + 1),
            ]
        else:
            stages = [
                _plane84_stage([1, 2, 4, 8, 3, 12], all_active, seed),
                _plane84_stage([5, 9, 13], all_active, seed + 1),
                _plane84_stage([6, 7, 10], all_active, seed + 2),
            ]

    elif (L_msb, L_lsb, arch) == (15, 6, "shared"):
        # Exact L_msb = 15 MSBs + L_lsb = 6 LSBs!
        # Stage 0: plane84(30-r, L=6) on {1,2,4,8,3,12} (2 scr!)
        # Remaining 9 MSB-only modes: {5,6,7,9,10,11,13,14,15}
        # Split as {5,6,7,13,14} (5 scr) + {9,10,11,15} (4 scr) OR if r_plt >= 5: {5,6,7,9,10,11,13,14} (8 modes, plane84(15, L=8)!) + {15}!
        # Even better: 5+4 with plane84: wait 5*15=75<=91 (38 writes) + 4*15=60<=91 (30 writes) = 68 writes!
        # Whereas {5,6,7,13,14,15} (6*15=90 -> 45) + {9,10,11} (3*15=45 -> 23) = 68 writes!
        # Whereas {6,7,9,10,11,13,14,15} (8*15=120 -> plane84(15, L=8) gives 53..54 writes!) + {5} (15 writes) -> 68 writes!
        # Wait: what if we put {5,9,13} (3 scr, 23 writes), {6,10,14} (3 scr, 23 writes), {7,11,15} (3 scr, wait 7=1&6 needs 6)!
        # Better: {5,13} (2 scr), {6,7} (2 scr), {9,11} (2 scr: 9=1&8, 11=2&9), {10,14} (2 scr: 10=2&8, 14=4&10), {15} (2 scr: 3=1&2, 12=4&8 -> wait 15=1&14 if done with 14!)
        # {10, 14, 15}: 10=2&8, 14=4&10, 15=1&14 -> ONLY 3 SCRATCH! (23 writes via closed_tri on 15 MSBs!)
        stages = [
            _plane84_stage([1, 2, 4, 8, 3, 12], all_active, seed),
            _closed_pair_stage([(5, 13)], msb_active),   # 2 scr, 15 writes
            _closed_pair_stage([(6, 7)], msb_active),    # 2 scr, 15 writes
            _closed_pair_stage([(9, 11)], msb_active),   # 2 scr (9=1&8, 11=2&9), 15 writes
            dict(cols=[10, 14, 15], pairs=_closed_tri_pairs(anf_all, msb_active, [10, 14, 15], [10, 14, 15])),  # 3 scr, 23 writes!
        ]

    elif (L_msb, L_lsb, arch) == (15, "7c", "shared"):
        # Exact L_msb = 15 MSBs + L_lsb = 7c ({1..7}) LSBs!
        # Stage 0: plane84(30-r, L=7) on {1..7} (4 scr!)
        # Stage 1: plane84(15, L=8) on {8..15} (7 scr!) -> compresses 8*15=120 down to ~54 writes!
        stages = [
            _plane84_stage([1, 2, 3, 4, 5, 6, 7], all_active, seed),
            _plane84_stage([8, 9, 10, 11, 12, 13, 14, 15], msb_active, seed + 1),
        ]

    else:
        raise ValueError(f"Unsupported Split-L spec: {(L_msb, L_lsb, arch)}")

    res = _assemble_and_verify_stages(
        x, y, checks_all, stages,
        free_banks=free_banks if patch_mode == "full" else 0,
        patch_bits=patch_bits if patch_mode == "full" else (),
        zero_lo_bits=check_patch_bits if patch_mode == "full" else (),
        patch_mode=patch_mode,
        patch_anf=patch_anf,
        h_ref=h_ref,
        seed=seed,
    )
    res.update(L_msb=L_msb, L_lsb=L_lsb, arch=arch, m_eff=len(all_active), patch_mode=patch_mode, free_banks=free_banks)
    return res
