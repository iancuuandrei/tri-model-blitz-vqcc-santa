# SPDX-License-Identifier: Apache-2.0
"""V9-TITAN Clean-Room Dynamic-Cut 3|8 + exp-f207/f229 Combo-HMR 4|7 Compiler.

Reusable Python + C++20 (`dynamic38.dll`) compiler library & CLI for Google
Quantum AI VQCC Benchmark III (`dfthcsos`, FeMoCo76o113e).

Engines:
  1. `compile_dynamic_38`: Dynamic-Cut 3|8 streaming engine for ANY A <= 2048
     (H8 <= 256), ANY active rank r <= 35, supporting both:
       - 100% arbitrary-z strict-XOR mode (Eq. 72)
       - Reachable-state carrier-wire mode (bank-invariant bit6^bit5)
     Features staged Stage-L0 bootstrap (w = 91 strict / 96 carrier),
     bit-packed Gray-code 1-AND dynamic cuts across Z_rem, clean 2-AND
     in-place coset fallback for low k, D-CHEM-0032 terminal hyperplane
     extension when A % 8 == 1, automatic low-rank bank compression, and
     verified clean terminal combo-HMR release (0 temp AND leakage, 0 phase
     error, Q <= 128).
  2. `compile_47_combo`: 4|7 engine with optimal output-grouped FWHT covers,
     cross-group low-coordinate kills, clean-room exp-f207 encoded low
     monomials on live high wires (with address-wire borrowing), and
     clean-room exp-f229 GF(2) combo-HMR reverse measurement.
  3. `compile_batch_best`: Automatically runs applicable engines and returns
     the lowest-CCX bidirectionally verified Q <= 128 KMB circuit.
"""
from __future__ import annotations

import argparse
import ctypes
from itertools import combinations
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from kmb_codec import CircuitEmitter, encode_kmb, verify_kmb_full

HERE = Path(__file__).resolve().parent
DLL_PATH = HERE / "dynamic38.dll"

_lib = ctypes.CDLL(str(DLL_PATH))

_lib.steer_cut_256.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int,
    ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
]
_lib.steer_cut_256.restype = ctypes.c_int

_lib.coset_2and_256.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
]
_lib.coset_2and_256.restype = ctypes.c_int

_lib.order_pairs_256.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int),
]
_lib.order_pairs_256.restype = ctypes.c_int

_lib.solve_pairs_l7_fwht.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
]
_lib.solve_pairs_l7_fwht.restype = ctypes.c_int

_lib.solve_pairs_l15_group.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
]
_lib.solve_pairs_l15_group.restype = ctypes.c_int


# ---------------------------------------------------------------------------
# Bitset & GF(2) Linear Algebra Utilities
# ---------------------------------------------------------------------------

def _bits(x: int):
    while x:
        lsb = x & -x
        yield lsb.bit_length() - 1
        x ^= lsb


def _pack256(ints: list[int]):
    arr = (ctypes.c_uint64 * (len(ints) * 4))()
    m64 = (1 << 64) - 1
    for i, x in enumerate(ints):
        arr[4 * i] = x & m64
        arr[4 * i + 1] = (x >> 64) & m64
        arr[4 * i + 2] = (x >> 128) & m64
        arr[4 * i + 3] = (x >> 192) & m64
    return arr


def _xor_vecs(vecs: list[int], mask: int) -> int:
    r = 0
    for i in _bits(mask):
        r ^= vecs[i]
    return r


def _add(S: dict[int, tuple[int, int]], x: int, tag: int = 0) -> int | None:
    t = tag
    while x:
        p = x.bit_length() - 1
        if p in S:
            vx, vt = S[p]
            x ^= vx
            t ^= vt
        else:
            S[p] = (x, t)
            return None
    return t


def _span(vecs) -> dict[int, tuple[int, int]]:
    S: dict[int, tuple[int, int]] = {}
    for x in vecs:
        _add(S, x, 0)
    return S


def _solve(S: dict[int, tuple[int, int]], x: int) -> int | None:
    t = 0
    while x:
        p = x.bit_length() - 1
        if p in S:
            vx, vt = S[p]
            x ^= vx
            t ^= vt
        else:
            return None
    return t


def _lookup(q_dict: dict[int, int], mask: int | None = None) -> dict[int, tuple[int, int]]:
    S: dict[int, tuple[int, int]] = {}
    for w, val in q_dict.items():
        v = (val & mask) if mask is not None else val
        res = _add(S, v, 1 << w)
        assert res is None, f"Linearly dependent live wire q{w}"
    return S


def _intersect_spans(A_vecs: list[int], B_vecs: list[int], H: int) -> list[int]:
    Sa = _span(A_vecs)
    Sb = _span(B_vecs)
    piv: dict[int, int] = {}
    for v, _ in Sa.values():
        x = (v << H) | v
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                piv[p] = x
                break
    for v, _ in Sb.values():
        x = v << H
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                piv[p] = x
                break
    return [val for p, val in piv.items() if p < H]


def _gf2_nullspace(M: np.ndarray) -> np.ndarray:
    R, C = M.shape
    piv: dict[int, int] = {}
    for r in range(R):
        v = 0
        for c in np.flatnonzero(M[r]):
            v |= 1 << int(c)
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                v ^= piv[b]
            else:
                piv[b] = v
                break
    pbits = sorted(piv.keys())
    for b in reversed(pbits):
        vb = piv[b]
        for b2 in pbits:
            if b2 < b and ((piv[b2] >> b) & 1):
                piv[b2] ^= vb
    free = [c for c in range(C) if c not in piv]
    ns = np.zeros((len(free), C), dtype=np.uint8)
    for idx, fb in enumerate(free):
        ns[idx, fb] = 1
        for pb, pv in piv.items():
            if (pv >> fb) & 1:
                ns[idx, pb] = 1
    return ns


def _gf2_solve_mat(A_mat: np.ndarray, B_mat: np.ndarray) -> np.ndarray | None:
    """Solve A_mat @ X = B_mat over GF(2). Returns None if inconsistent."""
    _, N = A_mat.shape
    _, K = B_mat.shape
    piv: dict[int, tuple[int, int]] = {}
    for ci in range(N):
        v = 0
        for r in np.flatnonzero(A_mat[:, ci]):
            v |= 1 << int(r)
        c = 1 << ci
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                pv, pc = piv[b]
                v ^= pv
                c ^= pc
            else:
                piv[b] = (v, c)
                break
    X = np.zeros((N, K), dtype=np.uint8)
    for k in range(K):
        v = 0
        for r in np.flatnonzero(B_mat[:, k]):
            v |= 1 << int(r)
        c = 0
        while v:
            b = (v & -v).bit_length() - 1
            if b not in piv:
                return None
            pv, pc = piv[b]
            v ^= pv
            c ^= pc
        for ci in _bits(c):
            X[ci, k] = 1
    return X


def _gf2_col_basis(M: np.ndarray) -> tuple[list[int], list[int]]:
    """Find column basis of binary matrix M (rows x cols).
    Returns (basis_cols, expand_masks) where expand_masks[i] is bitmask of all
    columns whose expansion uses basis_cols[i].
    """
    nrows, ncols = M.shape
    col_ints = []
    for c in range(ncols):
        v = 0
        for r in np.flatnonzero(M[:, c]):
            v |= 1 << int(r)
        col_ints.append(v)

    piv: dict[int, tuple[int, int]] = {}
    basis_cols: list[int] = []
    col_reps: list[int] = []
    for c in range(ncols):
        v = col_ints[c]
        tag = 0
        while v:
            p = v.bit_length() - 1
            if p in piv:
                pv, pt = piv[p]
                v ^= pv
                tag ^= pt
            else:
                bi = len(basis_cols)
                basis_cols.append(c)
                piv[p] = (v, tag ^ (1 << bi))
                col_reps.append(1 << bi)
                break
        else:
            col_reps.append(tag)

    expand = [0] * len(basis_cols)
    for c, rep in enumerate(col_reps):
        for bi in _bits(rep):
            expand[bi] |= 1 << c
    return basis_cols, expand


def _pack_bits_col(arr_u8: np.ndarray) -> int:
    v = 0
    for i in np.flatnonzero(arr_u8):
        v |= 1 << int(i)
    return v


# ---------------------------------------------------------------------------
# D-CHEM-0032 Terminal Hyperplane Extension (when A % M == 1)
# ---------------------------------------------------------------------------

def _rref_affine(cols: list[int], n: int, targets: list[int]) -> tuple[int, list[int]] | None:
    B: dict[int, tuple[int, int]] = {}
    for v, z in zip(cols, targets):
        r = _add(B, v, int(z))
        if r is not None and r != 0:
            return None

    def complete(m: int, t: int) -> int:
        for j in sorted(B):
            v, b = B[j]
            if ((m & v).bit_count() ^ (t * b)) & 1:
                m |= 1 << j
        return m

    pt = complete(0, 1)
    basis = [complete(1 << j, 0) for j in range(n) if j not in B]
    return pt, basis


def solve_terminal_hyperplane(
    D_cols: list[int],
    base_vecs: list[int],
    pairs: list[tuple],
    H_steer: int,
    low_bits: int,
) -> int | None:
    """Solve for a linear functional T on {0..H_steer-1} whose lift reproduces
    all pure-high outputs at address H_steer * (1 << low_bits) with 0 extra CCX.
    """
    mask = (1 << H_steer) - 1
    stride = 1 << low_bits
    pure = []
    for col_v in D_cols:
        h_val = 0
        for h in range(H_steer + 1):
            if (col_v >> (h * stride)) & 1:
                h_val |= 1 << h
        pure.append(h_val)

    for s, _, _, F, G in pairs:
        fg = (F & mask) & (G & mask)
        for i in _bits(s):
            pure[i] ^= fg

    fans = _span(p[0] for p in pairs)
    res_ker = _rref_affine([x[0] for x in fans.values()], len(pure), [0] * len(fans))
    if res_ker is None:
        return None
    _, kernel = res_ker

    lin = list(base_vecs) + [_xor_vecs(pure, km) for km in kernel]
    res_aff = _rref_affine([v & mask for v in lin], H_steer, [(v >> H_steer) & 1 for v in lin])
    if res_aff is None:
        return None
    pt, basis = res_aff
    n = len(fans)
    if len(basis) < n + 4:
        return None
    basis = basis[: min(len(basis), n + 6)]

    def form(t: int) -> int:
        r = 0
        for i, z in enumerate(pure):
            if ((z & mask) & t).bit_count() & 1:
                r |= 1 << i
        for s, _, _, F, G in pairs:
            if ((t & F & mask).bit_count() & 1) and ((t & G & mask).bit_count() & 1):
                r ^= s
        return r

    offset = 0
    for i, v in enumerate(pure):
        if (v >> H_steer) & 1:
            offset |= 1 << i

    c = form(pt) ^ offset
    L_lin = [form(pt ^ e) ^ offset ^ c for e in basis]
    nb = len(basis)
    P_pol = [[0] * nb for _ in range(nb)]
    for i in range(nb):
        for j in range(i):
            P_pol[i][j] = P_pol[j][i] = form(pt ^ basis[i] ^ basis[j]) ^ offset ^ c ^ L_lin[i] ^ L_lin[j]

    u = min(n, 15)
    allx = (1 << (1 << u)) - 1
    xx = [(allx // ((1 << (1 << j)) + 1)) << (1 << j) for j in range(u)]
    low_tabs = []
    for a0 in range(0, u, 8):
        tab = [0]
        for x in xx[a0 : a0 + 8]:
            tab.extend([y ^ x for y in tab])
        low_tabs.append(tab)

    pos = list(fans.keys())

    def row_bits(j: int, zs: list[int]) -> int:
        val = 0
        for i, x in enumerate(zs):
            if (x >> j) & 1:
                val |= 1 << i
        return val

    base_z = []
    for j in pos:
        z = allx if ((c >> j) & 1) else 0
        for i in range(u):
            if (L_lin[i] >> j) & 1:
                z ^= xx[i]
            for k in range(i):
                if (P_pol[i][k] >> j) & 1:
                    z ^= xx[i] & xx[k]
        base_z.append(z)

    wts = []
    for v in P_pol[u:]:
        rr = []
        for j in pos:
            f0 = row_bits(j, v[:u])
            val = low_tabs[0][f0 & 255]
            if u > 8:
                val ^= low_tabs[1][f0 >> 8]
            rr.append(val)
        wts.append(rr)

    lh = L_lin[u:]
    qq = [v[u:] for v in P_pol[u:]]
    cur = 0
    z_hi = 0
    max_steps = min(1 << (nb - u), 1 << 20)
    for step in range(max_steps):
        if step:
            k = (step & -step).bit_length() - 1
            cur ^= lh[k] ^ _xor_vecs(qq[k], z_hi)
            z_hi ^= 1 << k
            base_z = [x ^ y for x, y in zip(base_z, wts[k])]
        acc = allx
        for j, v in zip(pos, base_z):
            if (cur >> j) & 1:
                acc &= v
            else:
                acc ^= acc & v
            if not acc:
                break
        if acc:
            z0 = ((acc & -acc).bit_length() - 1) | (z_hi << u)
            T = pt ^ _xor_vecs(basis, z0)
            assert form(T) == offset
            return T
    return None


# ---------------------------------------------------------------------------
# Clean-Room exp-f229 GF(2) Combo-HMR Reverse Measurement Solver
# ---------------------------------------------------------------------------

def _extend_quad_basis(
    S: dict[int, tuple[int, int]],
    terms: list[tuple],
    live: dict[int, int],
    new_w: int,
    max_rank: int,
):
    if _add(S, live[new_w], 1 << len(terms)) is None:
        terms.append((new_w,))
    if len(S) >= max_rank or new_w == 128:
        return
    vn = live[new_w]
    for w, vw in live.items():
        if w == 128 or w == new_w:
            continue
        if len(S) >= max_rank:
            break
        if _add(S, vn & vw, 1 << len(terms)) is None:
            terms.append((w, new_w))


def combo_hmr_schedule(
    base_state: dict[int, int],
    full_state: dict[int, int],
    max_rank: int,
) -> list[tuple] | None:
    """Clean-room exp-f229 GF(2) combo-HMR uncomputation schedule.

    Finds a basis change of scratch wires (`CX(j, pivot)`) so every scratch
    wire becomes a quadratic form of surviving wires when measured in reverse
    order (`HMR` + `Z`/`CZ`/`NEG`). Works for both pure-high (H <= 256) and
    encoded full-address (A <= 2048) states.
    """
    live = base_state.copy()
    q = full_state.copy()
    pending = [w for w in q if w not in base_state]
    if not pending:
        return []

    S: dict[int, tuple[int, int]] = {}
    terms: list[tuple] = []
    for w in live:
        _extend_quad_basis(S, terms, live, w, max_rank)

    # Shift must exceed max possible number of terms (<= max_rank + 1)
    shift = max(8192, max_rank + 64)
    cx_events: list[tuple] = []
    hmr_events: list[tuple] = []

    while pending:
        R = S.copy()
        hit_w = None
        hit_tag = None
        for w in pending:
            res = _add(R, q[w], 1 << (shift + w))
            if res is not None:
                hit_w = w
                hit_tag = res
                break
        if hit_w is None:
            return None
        cx_mask = (hit_tag >> shift) ^ (1 << hit_w)
        for j in _bits(cx_mask):
            q[hit_w] ^= q[j]
            cx_events.append(("C", j, hit_w))
        live[hit_w] = q[hit_w]
        pending.remove(hit_w)
        repair_mask = hit_tag & ((1 << shift) - 1)
        hmr_events.append(("M", hit_w, [terms[idx] for idx in _bits(repair_mask)]))
        _extend_quad_basis(S, terms, live, hit_w, max_rank)

    return cx_events + hmr_events[::-1]


def _measure_single_quad(q_live: dict[int, int], t_wire: int, max_rank: int) -> tuple | None:
    v = q_live.pop(t_wire)
    S: dict[int, tuple[int, int]] = {}
    terms: list[tuple] = []
    for w, x in q_live.items():
        if _add(S, x, 1 << len(terms)) is None:
            terms.append((w,))
    fix = _solve(S, v)
    if fix is None:
        keys = [w for w in reversed(list(q_live.keys())) if w != 128]
        for j, k in combinations(keys, 2):
            if _add(S, q_live[j] & q_live[k], 1 << len(terms)) is None:
                terms.append((j, k))
                fix = _solve(S, v)
                if fix is not None or len(S) >= max_rank:
                    if fix is None:
                        fix = _solve(S, v)
                    break
    if fix is None:
        q_live[t_wire] = v
        return None
    return ("M", t_wire, [terms[i] for i in _bits(fix)])


def _choose_release_phi(
    live_vals: list[int],
    protect_vals: list[int],
    free_vals: list[int],
    H: int,
) -> int:
    S = _span(free_vals)
    T = _span(live_vals)
    for x in protect_vals:
        if len(T) == len(S) + 1 and _solve(T, x) is not None:
            if _solve(S, x) is None:
                continue
        else:
            _add(S, x, 0)
            _add(T, x, 0)
        if len(S) == H - 1:
            break
    for x in live_vals:
        v = x
        while v and (v.bit_length() - 1) in S:
            v ^= S[v.bit_length() - 1][0]
        if v:
            m_bit = v.bit_length() - 1
            phi = 1 << m_bit
            for j in sorted(S):
                if j > m_bit and (S[j][0] & phi).bit_count() & 1:
                    phi ^= 1 << j
            return phi
    raise RuntimeError("No releasable non-free live direction found")


# ---------------------------------------------------------------------------
# Sign-Gauge & Input Preparation
# ---------------------------------------------------------------------------

def analyze_transition(
    prev_J: np.ndarray,
    next_J: np.ndarray,
    *,
    brot: int = 7,
    J: int = 5,
    low_bits: int = 3,
    carrier_mode: bool = False,
) -> dict[str, Any]:
    """Analyze transition D = prev_J ^ next_J, sign-gauge invariance, and carrier wires."""
    A = next_J.shape[0]
    D_J = prev_J ^ next_J
    M = 1 << low_bits
    H_tot = (A + M - 1) // M

    b65_next = ((next_J >> (brot - 1)) ^ (next_J >> (brot - 2))) & 1
    b65_prev = ((prev_J >> (brot - 1)) ^ (prev_J >> (brot - 2))) & 1
    b65_D = b65_next ^ b65_prev

    sign_cx_mask = 0
    carrier_high: dict[int, int] = {}
    pure_high_b65: list[tuple[int, int]] = []  # (word_j, h_int)
    active_map: list[tuple[int, int]] = []     # (word_j, bit_b)

    for j in range(J):
        d65_zero = not np.any(b65_D[:, j])
        # Check if b65_next is constant within every M-bank
        inv_next = True
        g_next_int = 0
        for h in range(H_tot):
            sl = b65_next[h * M : min(A, (h + 1) * M), j]
            if np.any(sl != sl[0]):
                inv_next = False
                break
            if sl[0]:
                g_next_int |= 1 << h

        inv_D = True
        g_D_int = 0
        for h in range(H_tot):
            sl = b65_D[h * M : min(A, (h + 1) * M), j]
            if np.any(sl != sl[0]):
                inv_D = False
                break
            if sl[0]:
                g_D_int |= 1 << h

        if d65_zero:
            # Exact CX(w5, w6) bracket works in BOTH strict-XOR and carrier modes!
            sign_cx_mask |= 1 << j
            for b in range(brot - 1):
                active_map.append((j, b))
            if carrier_mode and inv_next:
                # Since d65 == 0, b65_prev == b65_next == g_next_int on BOTH fwd and rev!
                carrier_high[j] = g_next_int
        elif inv_D:
            # b65_D is a pure-high function (e.g. k == 0 in #100):
            # CX(w5, w6) bracket + write g_D_int directly into w6 (strict-XOR exact!)
            sign_cx_mask |= 1 << j
            for b in range(brot - 1):
                active_map.append((j, b))
            pure_high_b65.append((j, g_D_int))
        else:
            # Arbitrary bit 6: include all brot bits in D_active (no CX bracket)
            for b in range(brot):
                active_map.append((j, b))

    D_active = np.stack([(D_J[:, j] >> b) & 1 for (j, b) in active_map], axis=1).astype(np.uint8)
    return {
        "A": A,
        "H_tot": H_tot,
        "D_J": D_J,
        "D_active": D_active,
        "active_map": active_map,
        "sign_cx_mask": sign_cx_mask,
        "carrier_high": carrier_high,
        "pure_high_b65": pure_high_b65,
    }


# ---------------------------------------------------------------------------
# ENGINE 1: Dynamic-Cut 3|8 Compiler (H8 <= 256, A <= 2048)
# ---------------------------------------------------------------------------

def _is_linear_low7(y: int) -> bool:
    return y in (0x55, 0x66, 0x78, 0x33, 0x2D, 0x1E, 0x4B)


def _solve_paired_planes_38(
    D_active: np.ndarray,
    seed: int = 103,
    n_threads: int = 2,
    beam_w: int = 128,
    restarts: int = 6,
    d_target_hint: int | None = None,
) -> tuple[list[tuple], int, int, int]:
    """Build minimum-CCX 3|8 paired-plane cover for arbitrary A <= 2048 and r <= 35.
    Returns (pairs, H_steer, H_tot, r_mix).
    Each pair is (s_full_mask, y7, z7, F_int, G_int) where z7 == 0 indicates a single.
    """
    A, n_cols = D_active.shape
    H_full = A // 8
    rem = A % 8
    H_tot = (A + 7) // 8

    # Check if we need to include partial bank directly (default: try full banks first)
    def build_for_banks(n_banks: int, padded_D: np.ndarray):
        G = padded_D[: n_banks * 8].reshape(n_banks, 8, n_cols)
        Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (n_banks-1, 7, n_cols)
        basis_cols, col_expand = _gf2_col_basis(Mix.reshape(-1, n_cols))
        r_mix = len(basis_cols)
        if r_mix == 0:
            return [], r_mix, [], basis_cols, col_expand, np.zeros((0, 0), dtype=np.uint8)

        Mix_b = Mix[:, :, basis_cols]  # (n_banks-1, 7, r_mix)
        active_rows = [h - 1 for h in range(1, n_banks) if np.any(Mix_b[h - 1])]
        if not active_rows:
            return [], 0, [], basis_cols, col_expand, np.zeros((0, 0), dtype=np.uint8)
        M_flat = Mix_b[active_rows].reshape(len(active_rows), 7 * r_mix)
        phi0 = _gf2_nullspace(M_flat)
        d_phi = phi0.shape[0]
        rk = 7 * r_mix - d_phi

        # Case 1: Full rank (d_phi == 0) or tiny d_phi == 1 with odd 7*r_mix
        if d_phi == 0 or (d_phi == 1 and ((7 * r_mix) & 1) == 0):
            # Exact closed-form optimal cover maximizing linear-low pairs!
            # Low coords: l0=0x55, l1=0x66, l2=0x78; nonlinear ANF monomials:
            # l0l1 = tt(0&1) on l=1..7: l=3,7 -> bit 2,6 -> 0x44
            # l0l2 = tt(0&2) on l=1..7: l=5,7 -> bit 4,6 -> 0x50
            # l1l2 = tt(1&2) on l=1..7: l=6,7 -> bit 5,6 -> 0x60
            # l0l1l2 = tt(0&1&2): l=7 -> bit 6 -> 0x40
            raw_pairs = []  # (s_b, y7, z7)
            for i in range(0, r_mix - 1, 2):
                s0 = 1 << i
                s1 = 1 << (i + 1)
                s01 = s0 | s1
                # 3 linear-low pairs covering all 6 linear-low cells of (i, i+1)
                raw_pairs.append((s0, 0x55, 0x66))
                raw_pairs.append((s1, 0x55, 0x78))
                raw_pairs.append((s01, 0x78, 0x66))
                # 4 nonlinear-low pairs
                raw_pairs.append((s0, 0x44, 0x50))
                raw_pairs.append((s0, 0x60, 0x40))
                raw_pairs.append((s1, 0x44, 0x50))
                raw_pairs.append((s1, 0x60, 0x40))
            if r_mix & 1:
                s_last = 1 << (r_mix - 1)
                raw_pairs.append((s_last, 0x55, 0x66))
                raw_pairs.append((s_last, 0x44, 0x50))
                raw_pairs.append((s_last, 0x60, 0x40))
                raw_pairs.append((s_last, 0x78, 0))  # single!
        else:
            # Use C++20 FWHT beam search on L=7
            phi_7 = np.zeros((d_phi, 7), dtype=np.uint64)
            wts = np.uint64(1) << np.arange(r_mix, dtype=np.uint64)
            for l in range(7):
                phi_7[:, l] = (phi0[:, l * r_mix : (l + 1) * r_mix].astype(np.uint64) @ wts).astype(np.uint64)
            phi_c = np.ascontiguousarray(phi_7, dtype=np.uint64)
            phi_ptr = phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))

            # Determine candidate d_target list (descending!)
            # Note: (7*r_mix - dt) must be even
            # Theoretical upper bound: 2*dt <= r_mix + 11.4 + 4 => dt <= (r_mix + 15) // 2
            max_dt = min(d_phi, (r_mix + 16) // 2, 36)
            if d_target_hint is not None:
                max_dt = min(d_phi, max(max_dt, d_target_hint))
            if ((7 * r_mix - max_dt) & 1) != 0:
                max_dt -= 1
            dt_list = [dt for dt in range(max_dt, -1, -2)]

            out_s = np.zeros(256, dtype=np.uint64)
            out_y = np.zeros(256, dtype=np.uint32)
            out_z = np.zeros(256, dtype=np.uint32)
            npairs = ctypes.c_int(0)
            chosen = None

            for dt in dt_list:
                if dt == 0:
                    break
                # Adaptive beam & restarts: faster for aggressive top dt, reliable for normal dt
                is_stretch = (2 * dt >= r_mix + 10)
                bw = max(beam_w, 192) if is_stretch else beam_w
                rst = max(restarts, 6) if is_stretch else max(4, restarts // 2)
                ok = _lib.solve_pairs_l7_fwht(
                    r_mix, d_phi, dt, bw, phi_ptr,
                    ctypes.c_uint64(seed + 1000 * dt), rst, 1,
                    out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ctypes.byref(npairs),
                )
                if ok:
                    npv = int(npairs.value)
                    chosen = [(int(out_s[i]), int(out_y[i]), int(out_z[i])) for i in range(npv)]
                    break

            if chosen is not None:
                raw_pairs = chosen
            else:
                # Fallback to exact full basis (d_target = 0)
                raw_pairs = []
                for i in range(0, r_mix - 1, 2):
                    s0, s1 = 1 << i, 1 << (i + 1)
                    raw_pairs.extend([
                        (s0, 0x55, 0x66), (s1, 0x55, 0x78), (s0 | s1, 0x78, 0x66),
                        (s0, 0x44, 0x50), (s0, 0x60, 0x40), (s1, 0x44, 0x50), (s1, 0x60, 0x40),
                    ])
                if r_mix & 1:
                    sl = 1 << (r_mix - 1)
                    raw_pairs.extend([(sl, 0x55, 0x66), (sl, 0x44, 0x50), (sl, 0x60, 0x40), (sl, 0x78, 0)])

        # Build feature matrix B_mat: (7*r_mix) x n_feats
        feat_cols = []
        pair_feat_idx = []
        for sv, yv, zv in raw_pairs:
            s_bits = np.array([(sv >> o) & 1 for o in range(r_mix)], dtype=np.uint8)
            col1 = np.zeros(7 * r_mix, dtype=np.uint8)
            for l in range(7):
                if (yv >> l) & 1:
                    col1[l * r_mix : (l + 1) * r_mix] = s_bits
            idx1 = len(feat_cols)
            feat_cols.append(col1)
            if zv != 0:
                col2 = np.zeros(7 * r_mix, dtype=np.uint8)
                for l in range(7):
                    if (zv >> l) & 1:
                        col2[l * r_mix : (l + 1) * r_mix] = s_bits
                idx2 = len(feat_cols)
                feat_cols.append(col2)
            else:
                idx2 = -1
            pair_feat_idx.append((idx1, idx2))

        B_mat = np.stack(feat_cols, axis=1)  # (7*r_mix, n_feats)
        H_act = _gf2_solve_mat(B_mat, M_flat.T)
        assert H_act is not None, "GF(2) solve for 3|8 cover failed!"
        assert np.array_equal((B_mat @ H_act) & 1, M_flat.T)

        pairs_out = []
        for (sv, yv, zv), (i1, i2) in zip(raw_pairs, pair_feat_idx):
            f_int = 0
            for idx_r in np.flatnonzero(H_act[i1]):
                f_int |= 1 << (active_rows[int(idx_r)] + 1)
            g_int = 0
            if i2 >= 0:
                for idx_r in np.flatnonzero(H_act[i2]):
                    g_int |= 1 << (active_rows[int(idx_r)] + 1)
            pairs_out.append([sv, yv, zv, f_int, g_int])
        return pairs_out, r_mix, pair_feat_idx, basis_cols, col_expand, B_mat

    # First build on the H_full complete banks
    pairs_b, r_mix, pf_idx, basis_cols, col_expand, B_mat = build_for_banks(H_full, D_active)
    H_steer = H_full

    if rem >= 2 and r_mix > 0:
        # Try solving the partial last bank h = H_full on its (rem - 1) valid low points!
        last_mix = np.zeros(((rem - 1) * r_mix, 1), dtype=np.uint8)
        for l in range(1, rem):
            row_diff = (
                D_active[H_full * 8 + l, basis_cols]
                ^ D_active[H_full * 8, basis_cols]
                ^ D_active[l, basis_cols]
                ^ D_active[0, basis_cols]
            )
            last_mix[(l - 1) * r_mix : l * r_mix, 0] = row_diff
        B_sub = B_mat[: (rem - 1) * r_mix, :]
        # Also verify non-basis cols satisfy same linear relations on partial bank!
        basis_ok = True
        for c in range(n_cols):
            # Reconstruct expected partial-bank mix from basis_cols
            exp_m = np.zeros((rem - 1,), dtype=np.uint8)
            for bi, emask in enumerate(col_expand):
                if (emask >> c) & 1:
                    for l in range(1, rem):
                        exp_m[l - 1] ^= (
                            D_active[H_full * 8 + l, basis_cols[bi]]
                            ^ D_active[H_full * 8, basis_cols[bi]]
                            ^ D_active[l, basis_cols[bi]]
                            ^ D_active[0, basis_cols[bi]]
                        )
            for l in range(1, rem):
                got_m = D_active[H_full * 8 + l, c] ^ D_active[H_full * 8, c] ^ D_active[l, c] ^ D_active[0, c]
                if got_m != exp_m[l - 1]:
                    basis_ok = False
                    break
            if not basis_ok:
                break

        H_last = _gf2_solve_mat(B_sub, last_mix) if basis_ok else None
        if H_last is not None:
            for pi, (i1, i2) in enumerate(pf_idx):
                if H_last[i1, 0]:
                    pairs_b[pi][3] |= 1 << H_full
                if i2 >= 0 and H_last[i2, 0]:
                    pairs_b[pi][4] |= 1 << H_full
            H_steer = H_tot
        else:
            # Pad addresses A .. 8*H_tot - 1 with zero mixed part and include bank H_full
            pad = np.zeros((H_tot * 8, n_cols), dtype=np.uint8)
            pad[:A] = D_active
            for l in range(rem, 8):
                pad[H_full * 8 + l] = D_active[H_full * 8] ^ D_active[l] ^ D_active[0]
            pairs_b, r_mix, pf_idx, basis_cols, col_expand, B_mat = build_for_banks(H_tot, pad)
            H_steer = H_tot
    elif rem >= 2 and r_mix == 0:
        # Check if partial bank itself has nonzero mix!
        pad = np.zeros((H_tot * 8, n_cols), dtype=np.uint8)
        pad[:A] = D_active
        for l in range(rem, 8):
            pad[H_full * 8 + l] = D_active[H_full * 8] ^ D_active[l] ^ D_active[0]
        pairs_b, r_mix, pf_idx, basis_cols, col_expand, B_mat = build_for_banks(H_tot, pad)
        H_steer = H_tot

    # Expand basis fanouts -> full n_cols fanouts
    pairs_full = []
    for sv, yv, zv, f_int, g_int in pairs_b:
        s_full = 0
        for bi in _bits(sv):
            s_full ^= col_expand[bi]
        pairs_full.append((s_full, yv, zv, f_int, g_int))

    return pairs_full, H_steer, H_tot, r_mix


def _steer_cut_call(
    H: int,
    q_live: dict[int, int],
    goals: list[int],
    rng_py: np.random.Generator,
    budget: int,
    n_threads: int,
    z0_mask: int = 1,
    lift_fn=None,
) -> tuple[int, int, int, int] | None:
    mask = (1 << H) - 1
    W_h = [q_live[w] & mask for w in q_live]
    S_cur = _span(W_h)
    Z_h = [g & mask for g in goals if _solve(S_cur, g & mask) is None]
    if not Z_h:
        return None

    use_sub = (z0_mask != 0) and all((g & z0_mask) == 0 for g in Z_h)
    order_w = [128] + [w for w in q_live if w != 128]
    if use_sub:
        piv_z: dict[int, tuple[int, int, int]] = {}
        u_top = []
        u_bot = []
        for w in order_w:
            vh = q_live[w] & mask
            wm = 1 << w
            vz = vh & z0_mask
            while vz:
                p = vz.bit_length() - 1
                if p in piv_z:
                    pvz, pvh, pwm = piv_z[p]
                    vz ^= pvz
                    vh ^= pvh
                    wm ^= pwm
                else:
                    piv_z[p] = (vz, vh, wm)
                    u_top.append((vh, wm))
                    break
            else:
                u_bot.append((vh, wm))
        x_start = len(u_top)
        u_all = u_top + u_bot
        cov_bot = 0
        for vb, _ in u_bot:
            cov_bot |= vb
        if (cov_bot | z0_mask) != mask:
            use_sub = False
    if not use_sub:
        x_start = 1
        u_all = [(q_live[w] & mask, 1 << w) for w in order_w]
        z0_mask = 0
    if x_start >= len(u_all):
        return None

    U_h = [u[0] for u in u_all]
    out = (ctypes.c_uint64 * 4)()
    max_attempts = 16 if lift_fn is not None else 1
    for _ in range(max_attempts):
        sd = int(rng_py.integers(1, (1 << 62) - 1))
        steps = _lib.steer_cut_256(
            H, len(U_h), x_start, len(Z_h),
            _pack256(U_h), _pack256(Z_h), _pack256([z0_mask]),
            ctypes.c_uint64(sd), budget, n_threads, out,
        )
        if steps < 0:
            return None
        idx_a = int(out[0]) | (int(out[1]) << 63)
        idx_b = int(out[2]) | (int(out[3]) << 64)
        wa = 0
        for i in _bits(idx_a):
            wa ^= u_all[i][1]
        wb = 0
        for i in _bits(idx_b):
            wb ^= u_all[i][1]
        xa = 0
        for w in _bits(wa):
            xa ^= q_live[w]
        xb = 0
        for w in _bits(wb):
            xb ^= q_live[w]
        prod = xa & xb
        if lift_fn is not None and lift_fn(prod & mask) != prod:
            continue
        assert _solve(S_cur, prod & mask) is None
        assert _solve(_span(W_h + Z_h), prod & mask) is not None
        return wa, wb, prod, steps
    return None


def _coset_2and_call(
    H: int,
    q_live: dict[int, int],
    goals: list[int],
    rng_py: np.random.Generator,
    max_tries: int = 32,
    lift_fn=None,
) -> tuple[int, int, int, int, int] | None:
    """Clean 2-AND in-place coset creation: (u1 & v1) ^ (u2 & v2) in (W + Z) \\ W."""
    mask = (1 << H) - 1
    W_h = [q_live[w] & mask for w in q_live]
    S_cur = _span(W_h)
    Z_h = [g & mask for g in goals if _solve(S_cur, g & mask) is None]
    if not Z_h:
        return None

    order_w = [128] + [w for w in q_live if w != 128]
    u_all = [(q_live[w] & mask, 1 << w) for w in order_w]
    U_h = [u[0] for u in u_all]
    out8 = (ctypes.c_uint64 * 8)()

    def decode_mask(lo: int, hi: int) -> int:
        idx_m = int(lo) | (int(hi) << 64)
        wm = 0
        for i in _bits(idx_m):
            wm ^= u_all[i][1]
        return wm

    def eval_w(wm: int) -> int:
        v = 0
        for w in _bits(wm):
            v ^= q_live[w]
        return v

    outer = 16 if lift_fn is not None else 1
    for _ in range(outer):
        sd = int(rng_py.integers(1, (1 << 62) - 1))
        res = _lib.coset_2and_256(
            H, len(U_h), len(Z_h),
            _pack256(U_h), _pack256(Z_h),
            ctypes.c_uint64(sd), max_tries, out8,
        )
        if res < 0:
            return None
        wa1 = decode_mask(out8[0], out8[1])
        wb1 = decode_mask(out8[2], out8[3])
        wa2 = decode_mask(out8[4], out8[5])
        wb2 = decode_mask(out8[6], out8[7])
        prod = (eval_w(wa1) & eval_w(wb1)) ^ (eval_w(wa2) & eval_w(wb2))
        if lift_fn is not None and lift_fn(prod & mask) != prod:
            continue
        assert _solve(S_cur, prod & mask) is None
        assert _solve(_span(W_h + Z_h), prod & mask) is not None
        return wa1, wb1, wa2, wb2, prod
    return None


def compile_dynamic_38(
    prev_J: np.ndarray,
    next_J: np.ndarray,
    *,
    ns: int = 11,
    brot: int = 7,
    J: int = 5,
    carrier_mode: bool = False,
    seed: int = 103,
    n_threads: int = 2,
    beam_w: int = 128,
    restarts: int = 6,
    d_target_hint: int | None = None,
    n_keep_anc_override: int | None = None,
    n_pref_lock_override: int | None = None,
    use_stage_l0: bool = True,
    verify: bool = True,
    run_kickmix: bool = True,
    shots_per_address: int = 64,
) -> dict[str, Any]:
    """Compile one batch transition using Dynamic-Cut 3|8 (H8 <= 256, Q <= 128)."""
    t0 = time.time()
    info = analyze_transition(prev_J, next_J, brot=brot, J=J, low_bits=3, carrier_mode=carrier_mode)
    A = info["A"]
    D_active = info["D_active"]
    active_map = info["active_map"]
    n_active = D_active.shape[1]
    sign_cx_mask = info["sign_cx_mask"]
    carrier_high = info["carrier_high"]
    pure_high_b65 = info["pure_high_b65"]

    pairs_raw, H_steer, H_tot, r_mix = _solve_paired_planes_38(
        D_active, seed=seed, n_threads=n_threads, beam_w=beam_w,
        restarts=restarts, d_target_hint=d_target_hint,
    )
    W_cnt = len(pairs_raw)
    mask_steer = (1 << H_steer) - 1
    rem = A % 8

    # Base high wires: const(128) + h0..h7 (q3..q10) + independent carrier wires (carrier_mode)
    base_hi: dict[int, int] = {128: (1 << H_tot) - 1}
    n_hi_addr = ns - 3
    for j in range(n_hi_addr):
        base_hi[3 + j] = sum((((h >> j) & 1) << h) for h in range(H_tot))
    S_base_check = _span([v & mask_steer for v in base_hi.values()])
    carrier_wires_used = []
    if carrier_mode:
        for j, g_int in carrier_high.items():
            if _add(S_base_check, g_int & mask_steer, 0) is None:
                wq = ns + brot * j + (brot - 1)
                base_hi[wq] = g_int
                carrier_wires_used.append(wq)
    n_base = len(base_hi)
    free_steer = [v & mask_steer for v in base_hi.values()]

    # D-CHEM-0032 terminal hyperplane extension when A % 8 == 1 (e.g. #100 A=1473)
    T_ext = None
    if rem == 1 and H_steer == H_tot - 1 and W_cnt > 0:
        D_cols_all = [_pack_bits_col(D_active[:, c]) for c in range(n_active)]
        # Also include pure_high_b65 columns (at stride 8)
        for _, g_int in pure_high_b65:
            col_b65 = 0
            for h in range(H_tot):
                if (g_int >> h) & 1:
                    col_b65 |= 1 << (8 * h)
            D_cols_all.append(col_b65)
        T_ext = solve_terminal_hyperplane(D_cols_all, list(base_hi.values()), pairs_raw, H_steer, 3)

    lift_fn = (lambda v: v | (((T_ext & v).bit_count() & 1) << H_steer)) if T_ext is not None else None
    H_work = H_steer if T_ext is not None else H_tot
    mask_work = (1 << H_work) - 1

    # Compute exact pure-high residual targets BEFORE scheduling high creations!
    # (For rem == 1 without T_ext, F/G at bit H_steer will be determined at replay.)
    pre_high_targets: list[int] = []
    if H_steer == H_tot or T_ext is not None:
        res_tmp = [_pack_bits_col(D_active[:, c]) for c in range(n_active)]
        for s_int, y7, z7, F_s, G_s in pairs_raw:
            Fv = lift_fn(F_s & mask_steer) if lift_fn is not None else F_s
            Gv = lift_fn(G_s & mask_steer) if lift_fn is not None else G_s
            # Pure high at l=0 is Gv & Fv (since y7(0)=0, z7(0)=0)
            fg = Gv & Fv
            for b in _bits(s_int):
                res_tmp[b] ^= sum(((fg >> h) & 1) << (8 * h) for h in range(H_tot) if 8 * h < A)
        for b in range(n_active):
            ht = 0
            for h in range(H_tot):
                if (res_tmp[b] >> (8 * h)) & 1:
                    ht |= 1 << h
            pre_high_targets.append(ht & mask_work)
        for _, g_int in pure_high_b65:
            pre_high_targets.append(g_int & mask_work)

    # Scratch qubit pool: q46..q127 (82 qubits)
    first_scr = ns + brot * J
    all_scr = list(range(first_scr, 128))
    lo_wires = all_scr[:4]  # q46..q49 (allocated either at start or after Stage L0)
    hi_scr_base = list(all_scr[4:])  # 78 wires (q50..q127)

    # Decide whether Stage-L0 (using all 82 scratch wires while emitting linear-low pairs) helps
    lin_indices = [i for i, (_, y7, z7, _, _) in enumerate(pairs_raw)
                   if _is_linear_low7(y7) and (z7 == 0 or _is_linear_low7(z7))]
    all_pair_vecs = [x & mask_steer for (_, _, _, F, G) in pairs_raw for x in (F, G) if x != 0]
    H_sub_mix = len(_span(free_steer + all_pair_vecs))
    H_sub_all = len(_span(free_steer + all_pair_vecs + pre_high_targets)) if pre_high_targets else H_sub_mix

    stage_l0 = bool(use_stage_l0 and H_sub_mix >= 175 and len(lin_indices) >= 6)
    cap_L4 = n_base + len(hi_scr_base)  # 87 strict, 92 carrier
    cap_L0 = n_base + len(all_scr)      # 91 strict, 96 carrier

    # Exact minimal anchor count for guaranteed 0-temp-AND terminal combo-HMR
    if n_keep_anc_override is not None:
        n_keep_anc = n_keep_anc_override
    else:
        n_nc = n_base - 1
        a = 2
        while a < 14:
            quad_est = (n_nc + a) * (n_nc + a - 1) // 2 + n_nc + a + 1
            if quad_est + (len(hi_scr_base) - a) >= H_work + 18:
                break
            a += 1
        n_keep_anc = a

    # Adaptive n_pref_lock accounting for pair redundancy (2*W_cnt + n_base - H_steer)
    redundancy = max(0, 2 * W_cnt + n_base - H_steer)
    if n_pref_lock_override is not None:
        n_pref_lock = min(W_cnt, n_pref_lock_override)
    else:
        max_lock = max(4, (cap_L4 - n_base - n_keep_anc - 4) // 2)
        if H_steer <= 170:
            n_pref_lock = min(W_cnt, max_lock, max(14, (redundancy + 12) // 2))
        elif H_steer <= 188:
            # 14 pairs (carrier, cap=92) / 10 pairs (strict, cap=87) hits 0 re-creations with order_pairs_256
            n_pref_lock = min(W_cnt, max_lock, 14 if n_base >= 12 else 10)
        elif H_steer <= 205:
            n_pref_lock = min(W_cnt, max_lock, 10)
        else:
            n_pref_lock = min(W_cnt, max_lock, 10)

    # Only enable Stage-L0 when enough linear-low pairs exist to cover n_pref_lock cleanly
    stage_l0 = bool(use_stage_l0 and H_sub_mix >= 175 and len(lin_indices) >= max(6, n_pref_lock))
    cap_init = cap_L0 if stage_l0 else cap_L4

    if W_cnt > 0:
        if stage_l0:
            nonlin_indices = [i for i in range(W_cnt) if i not in set(lin_indices)]
            ordered_idx = lin_indices + nonlin_indices
            pairs = [pairs_raw[i] for i in ordered_idx]
        else:
            pairs_pack = [x & mask_steer for (_, _, _, F, G) in pairs_raw for x in (F, G)]
            ord_arr = (ctypes.c_int * W_cnt)()
            _lib.order_pairs_256(
                W_cnt, len(free_steer), _pack256(free_steer), _pack256(pairs_pack),
                min(W_cnt, n_pref_lock), 12000, ctypes.c_uint64(seed + 503), ord_arr,
            )
            pairs = [pairs_raw[int(ord_arr[i])] for i in range(W_cnt)]
    else:
        pairs = []

    lock_targets = [x & mask_steer for (_, _, _, F, G) in pairs[:n_pref_lock] for x in (F, G) if x != 0]
    suf_targets = [x & mask_steer for (_, _, _, F, G) in pairs[n_pref_lock:] for x in (F, G) if x != 0]
    all_targets = lock_targets + suf_targets + [ht & mask_steer for ht in pre_high_targets]

    # Check if h=0 is always 0 in all pair targets (saves 1 bit in steer_cut_256)
    z0_mask = 1 if all((v & 1) == 0 for v in all_pair_vecs) else 0

    rng = np.random.default_rng(seed + 1009)
    q_live = base_hi.copy()
    events: list[tuple] = []
    n_high_ccx = 0
    n_2and_used = 0
    n_scaff_used = 0
    low_built = False

    def active_hi_pool() -> list[int]:
        return all_scr if (stage_l0 and not low_built) else hi_scr_base

    def current_cap() -> int:
        return cap_L0 if (stage_l0 and not low_built) else cap_L4

    def free_hi_wires() -> list[int]:
        used = set(q_live.keys())
        return [w for w in active_hi_pool() if w not in used]

    def create_1and(wa: int, wb: int, prod: int) -> int:
        nonlocal n_high_ccx
        fw = free_hi_wires()
        assert fw, "No free high scratch wire!"
        t = fw[0]
        events.append(("A1", t, wa, wb, prod))
        q_live[t] = prod
        n_high_ccx += 1
        return t

    def create_2and(wa1: int, wb1: int, wa2: int, wb2: int, prod: int) -> int:
        nonlocal n_high_ccx, n_2and_used
        fw = free_hi_wires()
        assert fw, "No free high scratch wire!"
        t = fw[0]
        # Detect if either term is degenerate (0 -> 1-AND)
        if wa1 == 0 or wb1 == 0 or wa1 == wb1:
            events.append(("A1", t, wa2, wb2, prod))
            n_high_ccx += 1
        elif wa2 == 0 or wb2 == 0 or wa2 == wb2:
            events.append(("A1", t, wa1, wb1, prod))
            n_high_ccx += 1
        else:
            events.append(("A2", t, wa1, wb1, wa2, wb2, prod))
            n_high_ccx += 2
            n_2and_used += 1
        q_live[t] = prod
        return t

    def release_one(protect_s: list[int], prefer_wires: set[int] | None = None):
        live_s = [v & mask_steer for v in q_live.values()]
        phi = _choose_release_phi(live_s, protect_s, free_steer, H_steer)
        hits = [w for w, v in q_live.items() if ((v & mask_steer) & phi).bit_count() & 1]
        assert hits and min(hits) >= first_scr
        # If prefer_wires (e.g. lo_wires q46..q49) is in hits, pick it as target to free it!
        t = hits[0]
        if prefer_wires:
            pref_hits = [w for w in hits if w in prefer_wires]
            if pref_hits:
                t = pref_hits[0]
        for w in hits:
            if w != t:
                q_live[w] ^= q_live[t]
                events.append(("C", t, w))
        m_ev = _measure_single_quad(q_live, t, H_tot)
        assert m_ev is not None, f"Single quadratic phase repair failed at |q|={len(q_live)}"
        events.append(m_ev)
        return t

    def ensure_low_built(protect_s: list[int]):
        nonlocal low_built
        if low_built:
            return
        # Free q46..q49 if any are currently occupied by live high wires
        for lw in lo_wires:
            if lw in q_live:
                # If a free hi_scr wire exists, just swap/move q[lw] into it? No, CX moves cleanly!
                free_h = [w for w in hi_scr_base if w not in q_live]
                if free_h:
                    dst = free_h[0]
                    events.append(("C", lw, dst))
                    events.append(("C", dst, lw))  # wait: lw->dst makes dst=v, lw=v; then dst->lw makes lw=0!
                    q_live[dst] = q_live.pop(lw)
                else:
                    # Release a dead wire, preferring lw; if another wire freed, move lw into it
                    freed = release_one(protect_s, prefer_wires={lw})
                    if freed != lw:
                        events.append(("C", lw, freed))
                        events.append(("C", freed, lw))
                        q_live[freed] = q_live.pop(lw)
        events.append(("L_BUILD",))
        low_built = True

    if not stage_l0:
        events.append(("L_BUILD",))
        low_built = True

    # Track quadratic span of base + anchors for guaranteed 0-temp-AND terminal release
    S_quad: dict[int, tuple[int, int]] = {}
    live_quad_vecs = list(base_hi.values())
    for v in live_quad_vecs:
        _add(S_quad, v & mask_work, 0)
    b_nc = [v & mask_work for w, v in base_hi.items() if w != 128]
    for x, y in combinations(b_nc, 2):
        _add(S_quad, x & y, 0)
    anchors_steer: list[int] = []

    # Low truth-table -> ANF wire list (l=1..7)
    lo_tt = [sum((((l & idx) == idx) << (l - 1)) for l in range(1, 8)) for idx in range(1, 8)]
    S_lo: dict[int, tuple[int, int]] = {}
    for idx_m, tt in enumerate(lo_tt):
        _add(S_lo, tt, 1 << idx_m)
    lo_wire_for_bit = [0, 1, lo_wires[0], 2, lo_wires[1], lo_wires[2], lo_wires[3]]

    def low_wires_from_tt7(tt7: int) -> list[int]:
        if tt7 == 0:
            return []
        anf = _solve(S_lo, tt7)
        assert anf is not None
        return [lo_wire_for_bit[b] for b in _bits(anf)]

    # Pre-seed quadratic/cubic monomial generator (used ONLY when low-rank codim > w-2+18)
    addr_wires = [3 + j for j in range(n_hi_addr)]
    mon_candidates: list[tuple[int, int]] = []
    for i in range(len(addr_wires)):
        for j in range(i + 1, len(addr_wires)):
            mon_candidates.append((1 << addr_wires[i], 1 << addr_wires[j]))

    def create_scaffolding_monomial() -> bool:
        """Add one quadratic or cubic scaffolding monomial maximizing quadratic span."""
        nonlocal n_scaff_used
        S_cur = _lookup(q_live, mask_steer)
        best = None
        best_g = -1
        # Try quadratic monomials over address bits first
        for wa, wb in mon_candidates:
            xa = 0
            for w in _bits(wa):
                xa ^= q_live[w]
            xb = 0
            for w in _bits(wb):
                xb ^= q_live[w]
            prod = xa & xb
            if _solve(S_cur, prod & mask_steer) is not None:
                continue
            if lift_fn is not None and lift_fn(prod & mask_steer) != prod:
                continue
            Sq = S_quad.copy()
            g = int(_add(Sq, prod & mask_work, 0) is None)
            for u in live_quad_vecs:
                if u != base_hi[128] and _add(Sq, (prod & u) & mask_work, 0) is None:
                    g += 1
            if g > best_g:
                best_g = g
                best = (wa, wb, prod)
        # If quadratic monomials exhausted, try cubic products (existing scratch * addr_wire)
        if best is None:
            scr_live = [w for w in q_live if w >= first_scr]
            for _ in range(128):
                if not scr_live:
                    break
                w1 = int(rng.choice(scr_live))
                w2 = int(rng.choice(addr_wires))
                prod = q_live[w1] & q_live[w2]
                if _solve(S_cur, prod & mask_steer) is not None:
                    continue
                if lift_fn is not None and lift_fn(prod & mask_steer) != prod:
                    continue
                best = (1 << w1, 1 << w2, prod)
                break
        if best is None:
            return False
        wa, wb, prod = best
        create_1and(wa, wb, prod)
        n_scaff_used += 1
        if len(anchors_steer) < n_keep_anc:
            anchors_steer.append(prod & mask_steer)
            _add(S_quad, prod & mask_work, 0)
            for u in live_quad_vecs:
                if u != base_hi[128]:
                    _add(S_quad, (prod & u) & mask_work, 0)
            live_quad_vecs.append(prod)
        return True

    unemitted = list(range(W_cnt))

    def pair_ready_low(pi: int) -> bool:
        if low_built:
            return True
        _, y7, z7, _, _ = pairs[pi]
        return _is_linear_low7(y7) and (z7 == 0 or _is_linear_low7(z7))

    def try_emit_ready() -> int:
        nonlocal unemitted
        S_s = _lookup(q_live, mask_steer)
        still = []
        emitted = 0
        for pi in unemitted:
            s_int, y7, z7, F_s, G_s = pairs[pi]
            if not pair_ready_low(pi):
                still.append(pi)
                continue
            wF = _solve(S_s, F_s & mask_steer) if F_s else 0
            wG = _solve(S_s, G_s & mask_steer) if (z7 and G_s) else 0
            if wF is not None and wG is not None:
                events.append(("P", wG, wF, s_int, y7, z7, F_s, G_s))
                emitted += 1
            else:
                still.append(pi)
        unemitted = still
        return emitted

    # ---- PHASE 1: Prefix window build (d = n_base -> cap) ----
    def _budget_for_deficit(deficit: int, is_critical: bool = False) -> int:
        if deficit <= 10:
            return 1 << 13
        if deficit <= 13:
            return 1 << 15
        if deficit <= 15:
            return 1 << 17
        if deficit <= 17:
            return 1 << 18
        return (1 << 19) if is_critical else (1 << 18)

    try_emit_ready()
    while unemitted and len(q_live) < current_cap():
        d_cur = len(q_live)
        cap_now = current_cap()
        S_s = _lookup(q_live, mask_steer)
        rem_lock = []
        St_lk = S_s.copy()
        for v in lock_targets:
            if _add(St_lk, v, 0) is None:
                rem_lock.append(v)

        got_1and = None
        got_2and = None

        if len(anchors_steer) < n_keep_anc:
            # Steer anchors into suf_targets FIRST (late pairs!) so they never pin early dead wires!
            need = []
            St = S_s.copy()
            for v in suf_targets + [ht & mask_steer for ht in pre_high_targets] + lock_targets:
                if _add(St, v, 0) is None:
                    need.append(v)
            if need:
                codim_all = H_steer - (d_cur + len(need))
                if codim_all <= (d_cur - 2) + 17:
                    nw = min(len(need), max(1, H_steer - 2 * d_cur + 6))
                    n_try = 8 if n_base <= 10 else 4
                    best_g = -1
                    for _ in range(n_try):
                        cand = _steer_cut_call(H_steer, q_live, need[:nw], rng, 8192, n_threads, z0_mask, lift_fn)
                        if cand is None:
                            continue
                        p = cand[2]
                        Sq = S_quad.copy()
                        g = int(_add(Sq, p & mask_work, 0) is None)
                        for u in live_quad_vecs:
                            if u != base_hi[128] and _add(Sq, (p & u) & mask_work, 0) is None:
                                g += 1
                        if g > best_g:
                            best_g = g
                            got_1and = cand
                    if got_1and is None:
                        got_1and = _steer_cut_call(H_steer, q_live, need, rng, 1 << 18, n_threads, z0_mask, lift_fn)
                if got_1and is None:
                    if create_scaffolding_monomial():
                        try_emit_ready()
                        continue
        else:
            if rem_lock:
                q_lk = H_steer - (d_cur + len(rem_lock))
                def_lk = q_lk - (d_cur - 2)
                if def_lk <= 19:
                    bud = (1 << 19) if def_lk >= 18 else _budget_for_deficit(def_lk, is_critical=True)
                    got_1and = _steer_cut_call(H_steer, q_live, rem_lock, rng, bud, n_threads, z0_mask, lift_fn)

            if got_1and is None and got_2and is None:
                need = []
                St = S_s.copy()
                for v in all_targets:
                    if _add(St, v, 0) is None:
                        need.append(v)
                if not need:
                    break
                codim_all = H_steer - (d_cur + len(need))
                if codim_all <= (d_cur - 2) + 17:
                    for slack in (12, 8, 5, 2, 0, -4):
                        nw = min(len(need), max(1, H_steer - 2 * d_cur + 2 - min(d_cur - 4, slack)))
                        bud = 1 << max(8, min(16, slack + 7))
                        got_1and = _steer_cut_call(H_steer, q_live, need[:nw], rng, bud, n_threads, z0_mask, lift_fn)
                        if got_1and is not None:
                            break
                    if got_1and is None:
                        got_1and = _steer_cut_call(H_steer, q_live, need, rng, 1 << 18, n_threads, z0_mask, lift_fn)
                if got_1and is None:
                    if d_cur >= 28 and (2 * d_cur - 5 > codim_all) and T_ext is None and len(q_live) + 1 >= cap_now:
                        got_2and = _coset_2and_call(H_steer, q_live, need, rng, max_tries=16)
                    elif create_scaffolding_monomial():
                        try_emit_ready()
                        continue

        if got_1and is not None:
            create_1and(got_1and[0], got_1and[1], got_1and[2])
            if len(anchors_steer) < n_keep_anc:
                p = got_1and[2]
                anchors_steer.append(p & mask_steer)
                _add(S_quad, p & mask_work, 0)
                for u in live_quad_vecs:
                    if u != base_hi[128]:
                        _add(S_quad, (p & u) & mask_work, 0)
                live_quad_vecs.append(p)
        elif got_2and is not None:
            create_2and(got_2and[0], got_2and[1], got_2and[2], got_2and[3], got_2and[4])
        else:
            need = []
            St = S_s.copy()
            for v in all_targets:
                if _add(St, v, 0) is None:
                    need.append(v)
            if not need:
                break
            g2 = _coset_2and_call(H_steer, q_live, need, rng, max_tries=32)
            assert g2 is not None, f"Prefix failed at H={H_steer} d={d_cur}!"
            create_2and(g2[0], g2[1], g2[2], g2[3], g2[4])

        try_emit_ready()

    # ---- PHASE 2: Committed-Batch Zero-Recreation Dynamic-Cut Streaming ----
    n_stream_1and = 0
    # Start Phase 2 committed to finishing any remaining lock pairs so all n_pref_lock emit together!
    committed_batch: list[int] = [pi for pi in range(n_pref_lock) if pi in set(unemitted)]

    def select_committed_batch(active_unemitted: list[int], S_s: dict, dead_avail: int) -> list[int]:
        """Select largest-gain subset B of active_unemitted with missing dim <= dead_avail."""
        # First check if ALL active_unemitted fit inside dead_avail!
        St_all = S_s.copy()
        for pi in active_unemitted:
            _, _, z7, F_s, G_s = pairs[pi]
            if F_s:
                _add(St_all, F_s & mask_steer, 0)
            if z7 and G_s:
                _add(St_all, G_s & mask_steer, 0)
        k_all = len(St_all) - len(S_s)
        if k_all <= max(dead_avail, 0):
            return list(active_unemitted)

        # Otherwise greedily pack pairs adding fewest missing dims (1-away first, then 2-away)
        # up to budget = max(dead_avail, 2)
        cap_k = max(dead_avail, 2)
        S_b = S_s.copy()
        chosen: list[int] = []
        used = set()
        # Pass 1: 1-away pairs (gain +1 dead net each!)
        changed = True
        while changed:
            changed = False
            for pi in active_unemitted:
                if pi in used:
                    continue
                _, _, z7, F_s, G_s = pairs[pi]
                f_m = F_s & mask_steer
                g_m = (G_s & mask_steer) if z7 else 0
                add_cnt = int(f_m != 0 and _solve(S_b, f_m) is None)
                St_t = S_b.copy()
                if f_m:
                    _add(St_t, f_m, 0)
                if g_m and _solve(St_t, g_m) is None:
                    add_cnt += 1
                if add_cnt <= 1 and (len(S_b) - len(S_s) + add_cnt) <= cap_k:
                    if f_m:
                        _add(S_b, f_m, 0)
                    if g_m:
                        _add(S_b, g_m, 0)
                    chosen.append(pi)
                    used.add(pi)
                    changed = True
        # Pass 2: 2-away pairs until cap_k is reached
        for pi in active_unemitted:
            if pi in used:
                continue
            _, _, z7, F_s, G_s = pairs[pi]
            f_m = F_s & mask_steer
            g_m = (G_s & mask_steer) if z7 else 0
            St_t = S_b.copy()
            if f_m:
                _add(St_t, f_m, 0)
            if g_m:
                _add(St_t, g_m, 0)
            new_k = len(St_t) - len(S_s)
            if new_k <= cap_k:
                S_b = St_t
                chosen.append(pi)
                used.add(pi)
                if new_k == cap_k:
                    break
        if not chosen:
            chosen = [active_unemitted[0]]
        return chosen

    while unemitted:
        if try_emit_ready():
            committed_batch = [pi for pi in committed_batch if pi in set(unemitted)]
            continue

        if not low_built:
            rem_lin = [pi for pi in unemitted if pair_ready_low(pi)]
            if not rem_lin:
                live_s = [v & mask_steer for v in q_live.values()]
                R_vecs = free_steer + [v & mask_steer for pi in unemitted for v in (pairs[pi][3], pairs[pi][4]) if v]
                keep_b = _intersect_spans(live_s, R_vecs, H_steer)
                ensure_low_built(anchors_steer + keep_b)
                committed_batch = []
                if try_emit_ready():
                    continue

        active_unemitted = [pi for pi in unemitted if pair_ready_low(pi)] if not low_built else unemitted
        S_s = _lookup(q_live, mask_steer)
        live_s = [v & mask_steer for v in q_live.values()]
        R_vecs = free_steer + [v & mask_steer for pi in unemitted for v in (pairs[pi][3], pairs[pi][4]) if v]
        keep_basis = _intersect_spans(live_s, R_vecs, H_steer)
        # True releasable dead wires MUST exclude protected anchors!
        prot_base = _span(anchors_steer + keep_basis)
        dead_avail = len(q_live) - len(prot_base)

        # Refresh committed batch when empty, OR expand to all_unemitted once it fits in dead_avail!
        committed_batch = [pi for pi in committed_batch if pi in set(active_unemitted)]
        if not committed_batch:
            committed_batch = select_committed_batch(active_unemitted, S_s, dead_avail)
        else:
            # Check if ALL remaining now fit inside dead_avail (maximizes k_B for the endgame!)
            St_all = S_s.copy()
            for pi in active_unemitted:
                _, _, z7, F_s, G_s = pairs[pi]
                if F_s:
                    _add(St_all, F_s & mask_steer, 0)
                if z7 and G_s:
                    _add(St_all, G_s & mask_steer, 0)
            if len(St_all) - len(S_s) <= dead_avail and len(committed_batch) < len(active_unemitted):
                committed_batch = list(active_unemitted)

        # Protect anchors + committed batch partial vectors + W cap R_rem (releases ONLY dead wires when dead_avail >= 1!)
        ready_halves = []
        for pi in committed_batch:
            _, _, z7, F_s, G_s = pairs[pi]
            hasF = (F_s == 0) or (_solve(S_s, F_s & mask_steer) is not None)
            hasG = (z7 == 0) or (G_s == 0) or (_solve(S_s, G_s & mask_steer) is not None)
            if hasF and not hasG and G_s:
                ready_halves.append(F_s & mask_steer)
            elif hasG and not hasF and F_s:
                ready_halves.append(G_s & mask_steer)

        if len(q_live) >= current_cap():
            protect = anchors_steer + ready_halves + keep_basis
            release_one(protect)

        # Compute missing target vectors strictly inside committed_batch!
        S_s = _lookup(q_live, mask_steer)
        d_cur = len(q_live)
        b_1away = []
        b_targets = []
        seen_t = S_s.copy()
        for pi in committed_batch:
            _, _, z7, F_s, G_s = pairs[pi]
            f_m = F_s & mask_steer
            g_m = (G_s & mask_steer) if z7 else 0
            hasF = (f_m == 0) or (_solve(S_s, f_m) is not None)
            hasG = (g_m == 0) or (_solve(S_s, g_m) is not None)
            if hasF and not hasG:
                b_1away.append(g_m)
                if _add(seen_t, g_m, 0) is None:
                    b_targets.append(g_m)
            elif hasG and not hasF:
                b_1away.append(f_m)
                if _add(seen_t, f_m, 0) is None:
                    b_targets.append(f_m)
            elif not hasF and not hasG:
                if _add(seen_t, f_m, 0) is None:
                    b_targets.append(f_m)
                if _add(seen_t, g_m, 0) is None:
                    b_targets.append(g_m)

        got_1and = None
        got_2and = None
        def_base = H_steer - (2 * d_cur - 2)
        k_b = len(b_targets)

        # 1. If a single 1-away target in B is easily 1-AND reachable (deficit <= 15), grab it immediately!
        if b_1away and (def_base - 1) <= 15:
            bud = _budget_for_deficit(def_base - 1, is_critical=False)
            got_1and = _steer_cut_call(H_steer, q_live, [b_1away[0]], rng, bud, n_threads, z0_mask, lift_fn)

        # 2. Dynamic 1-AND cut across the ENTIRE committed batch b_targets (maximizes k_b -> minimizes deficit!)
        if got_1and is None and k_b > 0:
            def_b = def_base - k_b
            if def_b <= 18:
                bud = _budget_for_deficit(def_b, is_critical=(k_b <= 6))
                got_1and = _steer_cut_call(H_steer, q_live, b_targets, rng, bud, n_threads, z0_mask, lift_fn)

        # 3. Clean 2-AND in-place coset fallback (ONLY when deficit > 18 or 1-AND missed!)
        if got_1and is None:
            t_list = [b_1away[0]] if b_1away else [b_targets[0]]
            got_2and = _coset_2and_call(H_steer, q_live, t_list, rng, max_tries=32, lift_fn=lift_fn)
            if got_2and is None:
                got_2and = _coset_2and_call(H_steer, q_live, b_targets, rng, max_tries=32, lift_fn=lift_fn)
            assert got_2and is not None, f"2-AND failed at H={H_steer} d={d_cur} k={k_b}"

        if got_1and is not None:
            create_1and(got_1and[0], got_1and[1], got_1and[2])
            n_stream_1and += 1
        else:
            create_2and(got_2and[0], got_2and[1], got_2and[2], got_2and[3], got_2and[4])

        try_emit_ready()
        committed_batch = [pi for pi in committed_batch if pi in set(unemitted)]

    if not low_built:
        ensure_low_built(anchors_steer)

    # ---- PHASE 3: Exact Replay + Pure-High Residual Completion ----
    all_hist = list(base_hi.values())
    for ev in events:
        if ev[0] == "A1":
            all_hist.append(ev[4])
        elif ev[0] == "A2":
            all_hist.append(ev[6])
    S_hist: dict[int, tuple[int, int]] = {}
    for idx_h, vh in enumerate(all_hist):
        _add(S_hist, vh, 1 << idx_h)

    q_sim = base_hi.copy()
    p_replay = []
    for ev in events:
        op = ev[0]
        if op == "A1":
            q_sim[ev[1]] = ev[4]
        elif op == "A2":
            q_sim[ev[1]] = ev[6]
        elif op == "C":
            q_sim[ev[2]] = q_sim.get(ev[2], 0) ^ q_sim[ev[1]]
        elif op == "M":
            del q_sim[ev[1]]
        elif op == "P":
            _, wG, wF, s_int, y7, z7, _, _ = ev
            valG = 0
            for w in _bits(wG):
                valG ^= q_sim[w]
            valF = 0
            for w in _bits(wF):
                valF ^= q_sim[w]
            p_replay.append((s_int, y7, z7, valG, valF))

    # Compute exact A-bit residuals for all n_active columns
    res_A = [_pack_bits_col(D_active[:, b]) for b in range(n_active)]
    for s_int, y7, z7, valG, valF in p_replay:
        y8 = y7 << 1
        z8 = z7 << 1
        if z7 == 0:
            # Single: (y8) * valF (no G term)
            p_vec = 0
            for h in range(H_tot):
                if (valF >> h) & 1:
                    byte = y8
                    if h == H_tot - 1 and rem != 0:
                        byte &= (1 << rem) - 1
                    p_vec |= byte << (8 * h)
        else:
            c00 = y8 & z8
            c01 = y8 & (z8 ^ 255)
            c10 = (y8 ^ 255) & z8
            c11 = (y8 ^ 255) & (z8 ^ 255)
            p_vec = 0
            for h in range(H_tot):
                gb = (valG >> h) & 1
                fb = (valF >> h) & 1
                byte = (c11 if fb else c10) if gb else (c01 if fb else c00)
                if h == H_tot - 1 and rem != 0:
                    byte &= (1 << rem) - 1
                p_vec |= byte << (8 * h)
        for b in _bits(s_int):
            res_A[b] ^= p_vec

    high_targets: list[int] = []
    low_targets_7: list[int] = [0] * n_active
    full_A_mask = (1 << A) - 1
    for b in range(n_active):
        r = res_A[b]
        ht = 0
        for h in range(H_tot):
            if (r >> (8 * h)) & 1:
                ht |= 1 << h
        rem_r = r
        for h in range(H_tot):
            if (ht >> h) & 1:
                byte = 255 if (h < H_tot - 1 or rem == 0) else ((1 << rem) - 1)
                rem_r ^= byte << (8 * h)
        l_byte = rem_r & 255
        assert (l_byte & 1) == 0, f"Residual non-zero at a=0 col {b}"
        for h in range(H_tot):
            exp_b = l_byte if (h < H_tot - 1 or rem == 0) else (l_byte & ((1 << rem) - 1))
            got_b = (rem_r >> (8 * h)) & (255 if (h < H_tot - 1 or rem == 0) else ((1 << rem) - 1))
            assert got_b == exp_b, f"Mixed residual mismatch col={b} bank={h}: got={got_b} exp={exp_b}"
        high_targets.append(ht)
        low_targets_7[b] = l_byte >> 1

    for _, g_int in pure_high_b65:
        high_targets.append(g_int)

    # Complete any missing pure-high targets in S_hist (minimizing CCX!)
    n_extra_hi = 0
    while any(_solve(S_hist, ht) is None for ht in high_targets):
        assert n_extra_hi < 64, f"Too many extra pure-high completions ({n_extra_hi})"
        missing_hts = [ht for ht in high_targets if _solve(S_hist, ht) is None]
        St_need = S_hist.copy()
        for ht in missing_hts:
            _add(St_need, ht, 0)
        dim_needed = len(St_need) - len(S_hist)
        dim_rem_full = H_tot - len(S_hist)

        if len(q_live) >= current_cap():
            release_one(anchors_steer)

        found_1 = None
        found_2 = None
        S_qcur = _lookup(q_live)

        if dim_needed == dim_rem_full:
            # ANY new direction outside S_hist helps (0 steering cost -> 1 CCX!)
            all_w = [w for w in q_live if w != 128]
            for _ in range(2000):
                wa = 0
                wb = 0
                for w in all_w:
                    if int(rng.integers(0, 2)):
                        wa ^= 1 << w
                    if int(rng.integers(0, 2)):
                        wb ^= 1 << w
                if wa == 0 or wb == 0 or wa == wb:
                    continue
                vx = 0
                for w in _bits(wa):
                    vx ^= q_live[w]
                vy = 0
                for w in _bits(wb):
                    vy ^= q_live[w]
                pv = vx & vy
                if _solve(S_qcur, pv) is None and _solve(S_hist, pv) is None:
                    found_1 = (wa, wb, pv)
                    break
        else:
            # Steer specifically into missing_hts (modulo S_hist, or into span(W + missing_hts) \ S_hist)
            # First try 1-AND steer into missing_hts (over H_tot)
            cand = _steer_cut_call(H_tot, q_live, missing_hts, rng, 1 << 18, n_threads, 0, None)
            if cand is not None and _solve(S_hist, cand[2]) is None:
                found_1 = (cand[0], cand[1], cand[2])
            if found_1 is None:
                # Try 2-AND in-place directly hitting missing_hts[0]
                g2 = _coset_2and_call(H_tot, q_live, [missing_hts[0]], rng, max_tries=32)
                if g2 is not None and _solve(S_hist, g2[4]) is None:
                    found_2 = g2

        if found_1 is not None:
            create_1and(found_1[0], found_1[1], found_1[2])
            _add(S_hist, found_1[2], 1 << len(all_hist))
            all_hist.append(found_1[2])
        elif found_2 is not None:
            create_2and(found_2[0], found_2[1], found_2[2], found_2[3], found_2[4])
            _add(S_hist, found_2[4], 1 << len(all_hist))
            all_hist.append(found_2[4])
        else:
            raise RuntimeError("Failed to complete missing pure-high target")
        n_extra_hi += 1

    # ---- PHASE 4: Clean Terminal Combo-HMR Release ----
    n_term_extra = 0
    end_events = combo_hmr_schedule(base_hi, q_live, H_tot)
    while end_events is None:
        assert n_term_extra < 12, "Terminal combo-HMR failed to converge"
        release_one(anchors_steer)
        S_cur_full = _lookup(q_live)
        src_pool = [v for v in live_quad_vecs if v != base_hi[128] and _solve(S_cur_full, v) is not None]
        if len(src_pool) < 2:
            src_pool = [q_live[w] for w in base_hi if w != 128]
        n_src = len(src_pool)
        best_g = -1
        best_c = None
        for _ in range(256):
            mx = int(rng.integers(1, 1 << min(n_src, 30)))
            my = int(rng.integers(1, 1 << min(n_src, 30)))
            if mx == my:
                continue
            vx = _xor_vecs(src_pool, mx)
            vy = _xor_vecs(src_pool, my)
            pv = vx & vy
            if _solve(S_cur_full, pv) is not None:
                continue
            Sq = S_quad.copy()
            g = int(_add(Sq, pv, 0) is None)
            for u in live_quad_vecs:
                if u != base_hi[128] and _add(Sq, pv & u, 0) is None:
                    g += 1
            if g > best_g:
                wa = _solve(S_cur_full, vx)
                wb = _solve(S_cur_full, vy)
                best_g = g
                best_c = (wa, wb, pv)
        assert best_c is not None
        create_1and(best_c[0], best_c[1], best_c[2])
        pv = best_c[2]
        anchors_steer.append(pv & mask_steer)
        _add(S_quad, pv, 0)
        for u in live_quad_vecs:
            if u != base_hi[128]:
                _add(S_quad, pv & u, 0)
        live_quad_vecs.append(pv)
        _add(S_hist, pv, 1 << len(all_hist))
        all_hist.append(pv)
        n_term_extra += 1
        end_events = combo_hmr_schedule(base_hi, q_live, H_tot)

    # ---- PHASE 5: Emit Physical Kickmix Circuit ----
    n_out_high = len(high_targets)
    high_fan = [0] * len(all_hist)
    for b in range(n_out_high):
        sol = _solve(S_hist, high_targets[b])
        assert sol is not None
        for idx_h in _bits(sol):
            high_fan[idx_h] |= 1 << b

    low_fan = [0] * 7
    for b in range(n_active):
        anf = _solve(S_lo, low_targets_7[b])
        assert anf is not None
        for idx_m in _bits(anf):
            low_fan[idx_m] |= 1 << b

    def out_wire(b: int) -> int:
        if b < n_active:
            wj, bb = active_map[b]
            return ns + brot * wj + bb
        wj, _ = pure_high_b65[b - n_active]
        return ns + brot * wj + (brot - 1)

    em = CircuitEmitter(ns, brot, J)
    if sign_cx_mask:
        em.emit_sign_pair_cx(sign_cx_mask)

    for idx_b, w_wire in enumerate(base_hi.keys()):
        for b in _bits(high_fan[idx_b]):
            tw = out_wire(b)
            if w_wire == 128:
                em.add("X", tw)
            else:
                em.add("CX", w_wire, tw)

    pos_hist = len(base_hi)
    for ev in events:
        op = ev[0]
        if op == "L_BUILD":
            em.add("CCX", 0, 1, lo_wires[0])
            em.add("CCX", 0, 2, lo_wires[1])
            em.add("CCX", 1, 2, lo_wires[2])
            em.add("CCX", lo_wires[0], 2, lo_wires[3])
            for idx_m, lw in enumerate(lo_wire_for_bit):
                for b in _bits(low_fan[idx_m]):
                    em.add("CX", lw, out_wire(b))
        elif op == "A1":
            _, t_w, wa, wb, _ = ev
            c_u = 1 if (wa >> 128) & 1 else 0
            c_v = 1 if (wb >> 128) & 1 else 0
            U = [w for w in _bits(wa) if w != 128]
            V = [w for w in _bits(wb) if w != 128]
            em.emit_product_to_target(U, c_u, V, c_v, t_w)
            for b in _bits(high_fan[pos_hist]):
                em.add("CX", t_w, out_wire(b))
            pos_hist += 1
        elif op == "A2":
            _, t_w, wa1, wb1, wa2, wb2, _ = ev
            for wa, wb in ((wa1, wb1), (wa2, wb2)):
                c_u = 1 if (wa >> 128) & 1 else 0
                c_v = 1 if (wb >> 128) & 1 else 0
                U = [w for w in _bits(wa) if w != 128]
                V = [w for w in _bits(wb) if w != 128]
                em.emit_product_to_target(U, c_u, V, c_v, t_w)
            for b in _bits(high_fan[pos_hist]):
                em.add("CX", t_w, out_wire(b))
            pos_hist += 1
        elif op == "C":
            em.add("CX", ev[1], ev[2])
        elif op == "M":
            em.emit_hmr_repair(ev[1], ev[2])
        elif op == "P":
            _, wG, wF, s_int, y7, z7, _, _ = ev
            targets = [out_wire(b) for b in _bits(s_int)]
            if z7 == 0:
                c_v = 1 if (wF >> 128) & 1 else 0
                U = low_wires_from_tt7(y7)
                V = [w for w in _bits(wF) if w != 128]
                em.emit_product_fanout(U, 0, V, c_v, targets)
            else:
                c_u = 1 if (wG >> 128) & 1 else 0
                c_v = 1 if (wF >> 128) & 1 else 0
                U = [w for w in _bits(wG) if w != 128] + low_wires_from_tt7(y7)
                V = [w for w in _bits(wF) if w != 128] + low_wires_from_tt7(z7)
                em.emit_product_fanout(U, c_u, V, c_v, targets)

    assert pos_hist == len(all_hist)
    for ev in end_events:
        if ev[0] == "C":
            em.add("CX", ev[1], ev[2])
        elif ev[0] == "M":
            em.emit_hmr_repair(ev[1], ev[2])

    em.emit_hmr_repair(lo_wires[3], [(lo_wires[0], 2)])
    em.emit_hmr_repair(lo_wires[2], [(1, 2)])
    em.emit_hmr_repair(lo_wires[1], [(0, 2)])
    em.emit_hmr_repair(lo_wires[0], [(0, 1)])
    if sign_cx_mask:
        em.emit_sign_pair_cx(sign_cx_mask)

    raw_kmb = encode_kmb(em.ops, ns=ns, brot=brot, J=J, qubit_cap=128)
    v_info = None
    if verify:
        v_info = verify_kmb_full(
            raw_kmb, A, prev_J, next_J,
            ns=ns, brot=brot, J=J,
            strict_xor=(not carrier_mode),
            run_mutations=True,
            run_kickmix=run_kickmix,
            shots_per_address=shots_per_address,
            seed=seed,
        )

    return {
        "engine": "dynamic_38",
        "mode": "carrier" if carrier_mode else "strict_xor",
        "A": A,
        "H8": H_tot,
        "r_mix": r_mix,
        "W_pairs": W_cnt,
        "lo_ccx": 4,
        "hi_ccx": n_high_ccx,
        "hi_floor": H_sub_all - n_base,
        "n_2and": n_2and_used,
        "n_scaff": n_scaff_used,
        "n_extra_hi": n_extra_hi,
        "n_term_extra": n_term_extra,
        "stage_l0": stage_l0,
        "terminal_T": T_ext is not None,
        "n_carriers": len(carrier_wires_used),
        "ccx": em.ccx_count,
        "hmr": em.next_bit,
        "nq": v_info["nq"] if v_info else 128,
        "elapsed_s": round(time.time() - t0, 3),
        "verify": v_info,
        "kmb": raw_kmb,
    }


# ---------------------------------------------------------------------------
# ENGINE 2: 4|7 + exp-f207 (Encoded Low on High Wires) + exp-f229 Combo-HMR
# ---------------------------------------------------------------------------

# 15 non-constant ANF monomial masks on {q0, q1, q2, q3}:
# Linear (4): 1, 2, 4, 8
# Nonlinear (11), ordered so last 5 ALL share q3 as second control!
_LO4_NONLIN_ORDER = [
    (3,  (0, 1)),   # m0: q0*q1
    (5,  (0, 2)),   # m1: q0*q2
    (6,  (1, 2)),   # m2: q1*q2
    (7,  (3, 2)),   # m3: m0*q2 = q0*q1*q2
    (9,  (0, 3)),   # m4: q0*q3
    (10, (1, 3)),   # m5: q1*q3
    (12, (2, 3)),   # m6: q2*q3
    (11, (3, 3)),   # m7: m0*q3 = q0*q1*q3
    (13, (5, 3)),   # m8: m1*q3 = q0*q2*q3
    (14, (6, 3)),   # m9: m2*q3 = q1*q2*q3
    (15, (7, 3)),   # m10: m3*q3 = q0*q1*q2*q3
]


def _anf4_from_tt15(tt15: int) -> int:
    """Convert 15-bit truth table on l=1..15 (bit l-1) to 15-bit ANF mask (bit m-1 for mask m=1..15)."""
    # Möbius transform on 4 variables with f(0)=0
    f = [0] + [((tt15 >> (l - 1)) & 1) for l in range(1, 16)]
    for b in range(4):
        step = 1 << b
        for i in range(16):
            if i & step:
                f[i] ^= f[i ^ step]
    out = 0
    for m in range(1, 16):
        if f[m]:
            out |= 1 << (m - 1)
    return out


def _solve_47_grouped_cover(
    D_active: np.ndarray,
    group_sizes: list[int],
    *,
    seed: int = 103,
    beam_w: int = 64,
    restarts: int = 4,
) -> tuple[list[tuple], int, int, int]:
    """Solve 4|7 paired-plane cover with output groups + cross-group kills."""
    A, n_cols = D_active.shape
    H_full = A // 16
    rem = A % 16
    H_tot = (A + 15) // 16

    # Pad partial last bank cleanly if rem >= 2
    if rem >= 2:
        pad = np.zeros((H_tot * 16, n_cols), dtype=np.uint8)
        pad[:A] = D_active
        for l in range(rem, 16):
            pad[H_full * 16 + l] = D_active[H_full * 16] ^ D_active[l] ^ D_active[0]
        n_banks = H_tot
        H_steer = H_tot
        D_use = pad
    else:
        n_banks = H_full
        H_steer = H_full
        D_use = D_active[: H_full * 16]

    G = D_use.reshape(n_banks, 16, n_cols)
    Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (n_banks-1, 15, n_cols)
    basis_cols, col_expand = _gf2_col_basis(Mix.reshape(-1, n_cols))
    r_mix = len(basis_cols)
    if r_mix == 0:
        return [], H_steer, H_tot, 0

    Mix_b = Mix[:, :, basis_cols].copy()  # (n_banks-1, 15, r_mix)
    n_h = n_banks - 1

    # Partition basis outputs [0..r_mix-1] according to group_sizes
    groups = []
    pos = 0
    for gs in group_sizes:
        if pos >= r_mix:
            break
        take = min(gs, r_mix - pos)
        groups.append(list(range(pos, pos + take)))
        pos += take
    while pos < r_mix:
        take = min(6, r_mix - pos)
        groups.append(list(range(pos, pos + take)))
        pos += take

    all_pairs: list[list] = []  # [s_basis, y15, z15, F_int, G_int]

    for gi, g_cols in enumerate(groups):
        m = len(g_cols)
        # Cross-group kill: check if earlier pairs can zero out low coords (prefer highest ANF coords!)
        active_coords = list(range(15))
        if all_pairs and len(all_pairs) >= n_h:
            # Try killing coordinates one by one (e.g., l=14 -> l0l1l2l3, then l=13, ...)
            for l_cand in reversed(range(15)):
                if len(active_coords) <= 2:
                    break
                # Build bank-row matrix of earlier pairs' contributions at low coord l_cand
                P_mat = np.zeros((n_h, len(all_pairs)), dtype=np.uint8)
                for pi, (_, y15, z15, F_i, G_i) in enumerate(all_pairs):
                    yv = (y15 >> l_cand) & 1
                    zv = (z15 >> l_cand) & 1
                    vec = (F_i if yv else 0) ^ (G_i if zv else 0)
                    for h in range(n_h):
                        if (vec >> (h + 1)) & 1:
                            P_mat[h, pi] = 1
                # Solve P_mat @ X = Mix_b[:, l_cand, g_cols]
                rhs = Mix_b[:, l_cand, :][:, g_cols]  # (n_h, m)
                X_kill = _gf2_solve_mat(P_mat, rhs)
                if X_kill is None:
                    continue
                # Apply re-fanout to all_pairs and update Mix_b for g_cols across ALL 15 coords!
                for pi in range(len(all_pairs)):
                    add_s = 0
                    for j_loc, bc in enumerate(g_cols):
                        if X_kill[pi, j_loc]:
                            add_s |= 1 << bc
                    if not add_s:
                        continue
                    all_pairs[pi][0] ^= add_s
                    _, y15, z15, F_i, G_i = all_pairs[pi]
                    for l in range(15):
                        yv = (y15 >> l) & 1
                        zv = (z15 >> l) & 1
                        vec = (F_i if yv else 0) ^ (G_i if zv else 0)
                        if vec == 0:
                            continue
                        for j_loc, bc in enumerate(g_cols):
                            if X_kill[pi, j_loc]:
                                for h in range(n_h):
                                    if (vec >> (h + 1)) & 1:
                                        Mix_b[h, l, bc] ^= 1
                assert not np.any(Mix_b[:, l_cand, :][:, g_cols])
                active_coords.remove(l_cand)
                break  # 1 kill per group (2 kills needs >= 2*n_h pairs)

        L = len(active_coords)
        sub_Mix = Mix_b[:, active_coords, :][:, :, g_cols]  # (n_h, L, m)
        active_rows = [h for h in range(n_h) if np.any(sub_Mix[h])]
        if not active_rows:
            continue
        M_flat = sub_Mix[active_rows].reshape(len(active_rows), L * m)
        phi0 = _gf2_nullspace(M_flat)
        d_phi = phi0.shape[0]

        raw_pairs = None
        if d_phi > 0 and L * m <= 256 and m <= 13:
            phi_L = np.zeros((d_phi, L), dtype=np.uint32)
            wts = np.uint32(1) << np.arange(m, dtype=np.uint32)
            for l in range(L):
                phi_L[:, l] = (phi0[:, l * m : (l + 1) * m].astype(np.uint32) @ wts).astype(np.uint32)
            phi_c = np.ascontiguousarray(phi_L, dtype=np.uint32)
            phi_ptr = phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))

            # Practical tight upper bound for fast L<=15 FWHT search
            max_dt = min(d_phi, 32, (L * m - len(active_rows)))
            if m <= 6:
                max_dt = min(d_phi, max_dt, 14)
            elif m == 7:
                max_dt = min(d_phi, 17)
            elif m == 8:
                max_dt = min(d_phi, 18)
            elif m == 9:
                max_dt = min(d_phi, 20)
            elif m == 10:
                max_dt = min(d_phi, 22)
            elif m <= 12:
                max_dt = min(d_phi, 28)
            if ((L * m - max_dt) & 1) != 0:
                max_dt -= 1

            out_s = np.zeros(256, dtype=np.uint32)
            out_y = np.zeros(256, dtype=np.uint32)
            out_z = np.zeros(256, dtype=np.uint32)
            npairs = ctypes.c_int(0)

            for dt in range(max_dt, 0, -2):
                ok = _lib.solve_pairs_l15_group(
                    L, m, d_phi, dt, beam_w, phi_ptr,
                    ctypes.c_uint64(seed + 1009 * gi + 37 * dt), restarts,
                    out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ctypes.byref(npairs),
                )
                if ok:
                    npv = int(npairs.value)
                    raw_pairs = [(int(out_s[i]), int(out_y[i]), int(out_z[i])) for i in range(npv)]
                    break

        if raw_pairs is None:
            # Closed-form exact basis for L*m cells: ceil(L*m / 2) products
            raw_pairs = []
            # Pair consecutive coords for each output, stagger last coord across pairs of outputs
            if L % 2 == 0:
                for o in range(m):
                    s = 1 << o
                    for l in range(0, L, 2):
                        raw_pairs.append((s, 1 << l, 1 << (l + 1)))
            else:
                for o in range(0, m - 1, 2):
                    s0, s1 = 1 << o, 1 << (o + 1)
                    for l in range(0, L - 3, 2):
                        raw_pairs.append((s0, 1 << l, 1 << (l + 1)))
                        raw_pairs.append((s1, 1 << l, 1 << (l + 1)))
                    # Last 3 coords (L-3, L-2, L-1) for 2 outputs = 3 pairs
                    a, b, c = 1 << (L - 3), 1 << (L - 2), 1 << (L - 1)
                    raw_pairs.append((s0, a, b))
                    raw_pairs.append((s1, a, c))
                    raw_pairs.append((s0 | s1, c, b))
                if m & 1:
                    s_last = 1 << (m - 1)
                    for l in range(0, L - 1, 2):
                        raw_pairs.append((s_last, 1 << l, 1 << (l + 1)))
                    raw_pairs.append((s_last, 1 << (L - 1), 0))

        # Solve H_act for this group
        feat_cols = []
        pf_idx = []
        for sv, yv, zv in raw_pairs:
            s_bits = np.array([(sv >> o) & 1 for o in range(m)], dtype=np.uint8)
            col1 = np.zeros(L * m, dtype=np.uint8)
            for l in range(L):
                if (yv >> l) & 1:
                    col1[l * m : (l + 1) * m] = s_bits
            i1 = len(feat_cols)
            feat_cols.append(col1)
            if zv != 0:
                col2 = np.zeros(L * m, dtype=np.uint8)
                for l in range(L):
                    if (zv >> l) & 1:
                        col2[l * m : (l + 1) * m] = s_bits
                i2 = len(feat_cols)
                feat_cols.append(col2)
            else:
                i2 = -1
            pf_idx.append((i1, i2))

        B_mat = np.stack(feat_cols, axis=1)
        H_act = _gf2_solve_mat(B_mat, M_flat.T)
        assert H_act is not None, f"4|7 group {gi} GF(2) solve failed!"

        for (sv, yv, zv), (i1, i2) in zip(raw_pairs, pf_idx):
            s_bas = 0
            for o in _bits(sv):
                s_bas |= 1 << g_cols[o]
            y15 = 0
            for l in _bits(yv):
                y15 |= 1 << active_coords[l]
            z15 = 0
            for l in _bits(zv):
                z15 |= 1 << active_coords[l]
            f_int = 0
            for idx_r in np.flatnonzero(H_act[i1]):
                f_int |= 1 << (active_rows[int(idx_r)] + 1)
            g_int = 0
            if i2 >= 0:
                for idx_r in np.flatnonzero(H_act[i2]):
                    g_int |= 1 << (active_rows[int(idx_r)] + 1)
            all_pairs.append([s_bas, y15, z15, f_int, g_int])

    # Expand basis fanouts -> full n_cols fanouts
    pairs_full = []
    for s_bas, y15, z15, F_i, G_i in all_pairs:
        s_full = 0
        for bi in _bits(s_bas):
            s_full ^= col_expand[bi]
        pairs_full.append((s_full, y15, z15, F_i, G_i))
    return pairs_full, H_steer, H_tot, r_mix


def _solve_encoding_masks(
    forms: list[tuple[int, int]],
    allowed_wires: list[int],
    n_enc: int,
) -> list[int] | None:
    """Solve for n_enc bitmasks M_t over allowed_wires such that for every form
    (hi_wire_mask, want_enc_mask), parity(hi_wire_mask & M_t) == (want_enc_mask >> t) & 1.
    """
    n_vars = len(allowed_wires)
    w_pos = {w: i for i, w in enumerate(allowed_wires)}
    # Build RREF over the form vectors restricted to allowed_wires
    piv: dict[int, tuple[int, int]] = {}  # lead_bit -> (row_vec, rhs_bits_mask)
    for h_mask, want in forms:
        v = 0
        for w in _bits(h_mask):
            if w in w_pos:
                v |= 1 << w_pos[w]
        rhs = want
        while v:
            p = v.bit_length() - 1
            if p in piv:
                pv, pr = piv[p]
                v ^= pv
                rhs ^= pr
            else:
                piv[p] = (v, rhs)
                break
        else:
            if rhs != 0:
                return None
    # Back-substitute for each t = 0..n_enc-1
    pbits = sorted(piv.keys())
    masks = [0] * n_enc
    for t in range(n_enc):
        sol = 0
        for p in pbits:
            pv, pr = piv[p]
            bit_rhs = (pr >> t) & 1
            cur_par = (pv & sol).bit_count() & 1
            if cur_par != bit_rhs:
                sol |= 1 << p
        wm = 0
        for idx in _bits(sol):
            wm |= 1 << allowed_wires[idx]
        masks[t] = wm
    return masks


def compile_47_combo(
    prev_J: np.ndarray,
    next_J: np.ndarray,
    *,
    ns: int = 11,
    brot: int = 7,
    J: int = 5,
    carrier_mode: bool = False,
    group_sizes: list[int] | None = None,
    seed: int = 103,
    beam_w: int = 64,
    restarts: int = 4,
    verify: bool = True,
    run_kickmix: bool = True,
    shots_per_address: int = 64,
) -> dict[str, Any]:
    """Compile one batch using 4|7 + exp-f207 encoded low wires + exp-f229 combo-HMR.
    Requires H_work - n_base <= 76 (so >= 6 dedicated low wires exist and all
    <= 5 omitted low monomials share q3 as second control).
    """
    t0 = time.time()
    info = analyze_transition(prev_J, next_J, brot=brot, J=J, low_bits=4, carrier_mode=carrier_mode)
    A = info["A"]
    D_active = info["D_active"]
    active_map = info["active_map"]
    n_active = D_active.shape[1]
    sign_cx_mask = info["sign_cx_mask"]
    carrier_high = info["carrier_high"]
    pure_high_b65 = info["pure_high_b65"]

    H_full = A // 16
    rem = A % 16
    H_tot = (A + 15) // 16

    # Pick default group_sizes based on r_mix if not provided
    G_tmp = D_active[: H_full * 16].reshape(H_full, 16, n_active)
    Mix_tmp = (G_tmp ^ G_tmp[:, :1, :] ^ G_tmp[:1, :, :] ^ G_tmp[:1, :1, :])[1:, 1:, :]
    bcols_tmp, _ = _gf2_col_basis(Mix_tmp.reshape(-1, n_active))
    r_est = len(bcols_tmp)
    if group_sizes is None:
        if r_est <= 12:
            group_sizes = [r_est] if r_est > 0 else [1]
        elif r_est == 15:
            group_sizes = [8, 7]
        elif r_est == 16:
            group_sizes = [8, 8]
        elif r_est == 20:
            group_sizes = [10, 10]
        elif r_est == 24:
            group_sizes = [8, 8, 8]
        elif r_est == 25:
            group_sizes = [9, 8, 8]
        else:
            group_sizes = [8] * (r_est // 8) + ([r_est % 8] if r_est % 8 else [])

    pairs, H_steer, H_tot, r_mix = _solve_47_grouped_cover(
        D_active, group_sizes, seed=seed, beam_w=beam_w, restarts=restarts,
    )
    W_cnt = len(pairs)
    mask_steer = (1 << H_steer) - 1

    # Base high wires: const(128) + h0..h6 (q4..q10) + independent carriers
    base_hi: dict[int, int] = {128: (1 << H_tot) - 1}
    for j in range(ns - 4):
        base_hi[4 + j] = sum((((h >> j) & 1) << h) for h in range(H_tot))
    S_bc = _span([v & mask_steer for v in base_hi.values()])
    carrier_wires_used = []
    if carrier_mode:
        for j, g_int in carrier_high.items():
            if _add(S_bc, g_int & mask_steer, 0) is None:
                wq = ns + brot * j + (brot - 1)
                base_hi[wq] = g_int
                carrier_wires_used.append(wq)
    n_base = len(base_hi)

    # D-CHEM-0032 terminal functional if rem == 1
    T_ext = None
    if rem == 1 and H_steer == H_tot - 1 and W_cnt > 0:
        D_cols_all = [_pack_bits_col(D_active[:, c]) for c in range(n_active)]
        for _, g_int in pure_high_b65:
            col_b65 = 0
            for h in range(H_tot):
                if (g_int >> h) & 1:
                    col_b65 |= 1 << (16 * h)
            D_cols_all.append(col_b65)
        T_ext = solve_terminal_hyperplane(D_cols_all, list(base_hi.values()), pairs, H_steer, 4)

    lift_fn = (lambda v: v | (((T_ext & v).bit_count() & 1) << H_steer)) if T_ext is not None else None
    H_work = H_steer if T_ext is not None else H_tot
    C_hi = H_work - n_base
    if C_hi > 76:
        raise ValueError(f"4|7 complete high cache needs C_hi={C_hi} > 76 (H_work={H_work}, n_base={n_base})")

    first_scr = ns + brot * J  # 46
    hi_wires = list(range(first_scr, first_scr + C_hi))
    ded_wires = list(range(first_scr + C_hi, 128))
    n_ded = min(11, len(ded_wires))
    n_enc = 11 - n_ded  # <= 5 (all omitted monomials depend on dedicated wires + q3!)

    # Build complete pure-high cache on hi_wires (quadratic monomials first for trivial HMR)
    rng = random.Random(seed + 4700)
    q_hi = base_hi.copy()
    hi_build_ops: list[tuple[int, int, int, int]] = []  # (target_w, wa, wb, val)
    mask_w = (1 << H_work) - 1
    S_hi = _lookup(q_hi, mask_w)
    # Try quadratic pairs of base wires first
    b_keys = [w for w in base_hi if w != 128]
    for w1, w2 in combinations(b_keys, 2):
        if len(hi_build_ops) >= C_hi:
            break
        v = q_hi[w1] & q_hi[w2]
        if lift_fn is not None and lift_fn(v & mask_steer) != v:
            continue
        if _solve(S_hi, v & mask_w) is None:
            tw = hi_wires[len(hi_build_ops)]
            q_hi[tw] = v
            _add(S_hi, v & mask_w, 1 << tw)
            hi_build_ops.append((tw, 1 << w1, 1 << w2, v))

    # Fill remaining high cache wires via random products of live wires
    while len(hi_build_ops) < C_hi:
        tw = hi_wires[len(hi_build_ops)]
        keys = [w for w in q_hi if w != 128]
        for _ in range(2000):
            wa = 0
            wb = 0
            for w in keys:
                if rng.randrange(2):
                    wa ^= 1 << w
                if rng.randrange(2):
                    wb ^= 1 << w
            if wa == 0 or wb == 0 or wa == wb:
                continue
            va = 0
            for w in _bits(wa):
                va ^= q_hi[w]
            vb = 0
            for w in _bits(wb):
                vb ^= q_hi[w]
            v = va & vb
            if lift_fn is not None and lift_fn(v & mask_steer) != v:
                continue
            if _solve(S_hi, v & mask_w) is None:
                q_hi[tw] = v
                _add(S_hi, v & mask_w, 1 << tw)
                hi_build_ops.append((tw, wa, wb, v))
                break
        else:
            raise RuntimeError(f"Failed to complete 4|7 high cache at {len(hi_build_ops)}/{C_hi}")

    # Map every non-constant low ANF mask (1..15) to dedicated wire or encoded index
    # Linear masks: 1->q0, 2->q1, 4->q2, 8->q3
    mask_to_ded_wire: dict[int, int] = {1: 0, 2: 1, 4: 2, 8: 3}
    ded_build_info: list[tuple[int, int, int]] = []  # (wire, ctrl_a, ctrl_b)
    for idx in range(n_ded):
        m_id, (pa, pb) = _LO4_NONLIN_ORDER[idx]
        w_a = mask_to_ded_wire[1 << pa] if pa in (0, 1, 2, 3) and idx < 3 else (
            pa if pa < 4 else mask_to_ded_wire[pa]
        )
        # Careful: in _LO4_NONLIN_ORDER, (0,1)->q0,q1; (3,2)->mask3,q2; (5,3)->mask5,q3
        ctrl_a = pa if pa < 4 and m_id in (3, 5, 6, 9, 10, 12) else mask_to_ded_wire[pa]
        ctrl_b = pb
        dw = ded_wires[idx]
        mask_to_ded_wire[m_id] = dw
        ded_build_info.append((dw, ctrl_a, ctrl_b))

    enc_info: list[tuple[int, int, int]] = []  # (m_id, ctrl_a_wire, ctrl_b_wire)
    mask_to_enc_idx: dict[int, int] = {}
    for idx in range(n_ded, 11):
        m_id, (pa, pb) = _LO4_NONLIN_ORDER[idx]
        ctrl_a = pa if (pa < 4 and m_id in (3, 5, 6, 9, 10, 12)) else mask_to_ded_wire[pa]
        ctrl_b = pb
        mask_to_enc_idx[m_id] = len(enc_info)
        enc_info.append((m_id, ctrl_a, ctrl_b))

    # Express every pair's F, G in S_hi and y15, z15 in ANF (dedicated + encoded bits)
    pair_items = []
    for pi, (s_int, y15, z15, F_s, G_s) in enumerate(pairs):
        wF = _solve(S_hi, F_s & mask_w) if F_s else 0
        wG = _solve(S_hi, G_s & mask_w) if (z15 and G_s) else 0
        assert wF is not None and wG is not None
        anf_y = _anf4_from_tt15(y15)
        anf_z = _anf4_from_tt15(z15) if z15 else 0

        def split_anf(anf15: int) -> tuple[list[int], int]:
            ded_ws = []
            enc_m = 0
            for bit_i in _bits(anf15):
                m_id = bit_i + 1
                if m_id in mask_to_ded_wire:
                    ded_ws.append(mask_to_ded_wire[m_id])
                else:
                    enc_m |= 1 << mask_to_enc_idx[m_id]
            return ded_ws, enc_m

        ded_y, enc_y = split_anf(anf_y)
        ded_z, enc_z = split_anf(anf_z)
        pair_items.append((pi, s_int, y15, z15, wG, wF, ded_y, enc_y, ded_z, enc_z))

    # Compute exact residuals (pure-high + pure-low) from pairs
    res_A = [_pack_bits_col(D_active[:, b]) for b in range(n_active)]
    for _, s_int, y15, z15, wG, wF, _, _, _, _ in pair_items:
        valG = 0
        for w in _bits(wG):
            valG ^= q_hi[w]
        valF = 0
        for w in _bits(wF):
            valF ^= q_hi[w]
        y16 = y15 << 1
        z16 = z15 << 1
        if z15 == 0:
            p_vec = 0
            for h in range(H_tot):
                if (valF >> h) & 1:
                    w16 = y16 if (h < H_tot - 1 or rem == 0) else (y16 & ((1 << rem) - 1))
                    p_vec |= w16 << (16 * h)
        else:
            c00 = y16 & z16
            c01 = y16 & (z16 ^ 0xFFFF)
            c10 = (y16 ^ 0xFFFF) & z16
            c11 = (y16 ^ 0xFFFF) & (z16 ^ 0xFFFF)
            p_vec = 0
            for h in range(H_tot):
                gb = (valG >> h) & 1
                fb = (valF >> h) & 1
                w16 = (c11 if fb else c10) if gb else (c01 if fb else c00)
                if h == H_tot - 1 and rem != 0:
                    w16 &= (1 << rem) - 1
                p_vec |= w16 << (16 * h)
        for b in _bits(s_int):
            res_A[b] ^= p_vec

    high_targets = []
    low_anf_targets = [0] * n_active
    for b in range(n_active):
        r = res_A[b]
        ht = 0
        for h in range(H_tot):
            if (r >> (16 * h)) & 1:
                ht |= 1 << h
        rem_r = r
        for h in range(H_tot):
            if (ht >> h) & 1:
                w16 = 0xFFFF if (h < H_tot - 1 or rem == 0) else ((1 << rem) - 1)
                rem_r ^= w16 << (16 * h)
        l16 = rem_r & 0xFFFF
        assert (l16 & 1) == 0
        for h in range(H_tot):
            exp16 = l16 if (h < H_tot - 1 or rem == 0) else (l16 & ((1 << rem) - 1))
            got16 = (rem_r >> (16 * h)) & (0xFFFF if (h < H_tot - 1 or rem == 0) else ((1 << rem) - 1))
            assert got16 == exp16, f"4|7 residual mismatch col={b} bank={h}"
        high_targets.append(ht)
        low_anf_targets[b] = _anf4_from_tt15(l16 >> 1)

    for _, g_int in pure_high_b65:
        high_targets.append(g_int)

    # ---- exp-f207 Batching + exp-f229 Combo-HMR Cleanup Planning ----
    # Full-address truth tables (A bits) for base wires and scratch wires
    def lift_hi_to_A(h_val: int) -> int:
        res = 0
        for h in range(H_tot):
            if (h_val >> h) & 1:
                w16 = 0xFFFF if (h < H_tot - 1 or rem == 0) else ((1 << rem) - 1)
                res |= w16 << (16 * h)
        return res

    addr_tt = [sum((((a >> i) & 1) << a) for a in range(A)) for i in range(ns)]
    base_A: dict[int, int] = {128: (1 << A) - 1}
    for i in range(ns):
        base_A[i] = addr_tt[i]
    for wq in carrier_wires_used:
        base_A[wq] = lift_hi_to_A(base_hi[wq])

    state_A: dict[int, int] = base_A.copy()
    for tw, _, _, vh in hi_build_ops:
        state_A[tw] = lift_hi_to_A(vh)
    for dw, ca, cb in ded_build_info:
        state_A[dw] = state_A[ca] & state_A[cb]
    enc_A = [state_A[ca] & state_A[cb] for (_, ca, cb) in enc_info]

    def out_wire(b: int) -> int:
        if b < n_active:
            wj, bb = active_map[b]
            return ns + brot * wj + bb
        wj, _ = pure_high_b65[b - n_active]
        return ns + brot * wj + (brot - 1)

    # Pure-low fanout targets for each encoded monomial t (merged into first encoding CCX!)
    enc_pure_low_targets: list[list[int]] = [[] for _ in range(n_enc)]
    for b in range(n_active):
        for bit_i in _bits(low_anf_targets[b]):
            m_id = bit_i + 1
            if m_id in mask_to_enc_idx:
                enc_pure_low_targets[mask_to_enc_idx[m_id]].append(out_wire(b))

    if n_enc == 0:
        batches = [pair_items]
        batch_masks = [[]]
        terminal_masks = []
        end_events = combo_hmr_schedule(base_hi, q_hi, H_work)
        assert end_events is not None
        hmr_uses_full_A = False
    else:
        # Partition pairs: free batch (enc_y == 0 and enc_z == 0) + encoded batches
        free_items = [it for it in pair_items if it[7] == 0 and it[9] == 0]
        need_items = [it for it in pair_items if it[7] != 0 or it[9] != 0]

        allowed_mid = hi_wires + [4 + j for j in range(ns - 4)]  # borrow q4..q10 on intermediate batches!
        allowed_end = list(hi_wires)  # clean address wires before exp-f229 combo-HMR!

        best_plan = None
        for trial in range(16):
            cur_need = list(need_items)
            if trial > 0:
                rng.shuffle(cur_need)
            b_groups: list[list] = []
            b_masks: list[list[int]] = []
            rem_items = cur_need
            ok = True
            while rem_items:
                # Try fitting ALL remaining into the final batch (allowed_end) first!
                all_forms = []
                for it in rem_items:
                    all_forms.append((it[4], it[7]))
                    if it[3] != 0:
                        all_forms.append((it[5], it[9]))
                m_end = _solve_encoding_masks(all_forms, allowed_end, n_enc)
                if m_end is not None:
                    b_groups.append(rem_items)
                    b_masks.append(m_end)
                    rem_items = []
                    break
                # Otherwise greedily pack an intermediate batch using allowed_mid
                cur_b = []
                cur_forms = []
                next_rem = []
                # Pack up to len(allowed_mid)//2 - 1 pairs
                for it in rem_items:
                    add_f = [(it[4], it[7])] + ([(it[5], it[9])] if it[3] != 0 else [])
                    if _solve_encoding_masks(cur_forms + add_f, allowed_mid, n_enc) is not None:
                        cur_b.append(it)
                        cur_forms.extend(add_f)
                    else:
                        next_rem.append(it)
                if not cur_b:
                    ok = False
                    break
                m_mid = _solve_encoding_masks(cur_forms, allowed_mid, n_enc)
                assert m_mid is not None
                b_groups.append(cur_b)
                b_masks.append(m_mid)
                rem_items = next_rem
            if not ok:
                continue

            # Try exp-f229 combo-HMR keeping as many of the final batch's encoded masks as possible!
            end_m = b_masks[-1] if b_masks else [0] * n_enc
            best_keep = None
            best_sched = None
            for keep in sorted(range(1 << n_enc), key=int.bit_count, reverse=True):
                cand_term = [end_m[t] if ((keep >> t) & 1) else 0 for t in range(n_enc)]
                st_test = state_A.copy()
                for t, wm in enumerate(cand_term):
                    for w in _bits(wm):
                        st_test[w] ^= enc_A[t]
                sched = combo_hmr_schedule(base_A, st_test, A)
                if sched is not None:
                    best_keep = cand_term
                    best_sched = sched
                    break
            if best_sched is None:
                continue

            # Compute exact transition CCX cost (incl. any pure_low_targets for unused e_t)
            seq = [[0] * n_enc] + b_masks + [best_keep]
            trans_ccx = 0
            used_e = [False] * n_enc
            for prev_m, cur_m in zip(seq, seq[1:]):
                for t in range(n_enc):
                    if prev_m[t] != cur_m[t]:
                        trans_ccx += 1
                        used_e[t] = True
            for t in range(n_enc):
                if not used_e[t] and enc_pure_low_targets[t]:
                    trans_ccx += 1

            if best_plan is None or trans_ccx < best_plan[0]:
                best_plan = (trans_ccx, [free_items] + b_groups, [[0] * n_enc] + b_masks, best_keep, best_sched)
                # Optimal lower bound is n_enc if 1 batch and all kept
                if trans_ccx <= n_enc:
                    break

        assert best_plan is not None, "exp-f207/f229 planning failed!"
        _, batches, batch_masks, terminal_masks, end_events = best_plan
        hmr_uses_full_A = True

    # ---- Emit Physical 4|7 Circuit ----
    em = CircuitEmitter(ns, brot, J)
    if sign_cx_mask:
        em.emit_sign_pair_cx(sign_cx_mask)

    # 1. Build pure-high cache and dedicated low monomials
    for tw, wa, wb, _ in hi_build_ops:
        c_u = 1 if (wa >> 128) & 1 else 0
        c_v = 1 if (wb >> 128) & 1 else 0
        U = [w for w in _bits(wa) if w != 128]
        V = [w for w in _bits(wb) if w != 128]
        em.emit_product_to_target(U, c_u, V, c_v, tw)

    for dw, ca, cb in ded_build_info:
        em.add("CCX", ca, cb, dw)

    # 2. Emit pure-high and dedicated pure-low linear layers (while all wires are unencoded!)
    for b, ht in enumerate(high_targets):
        sol = _solve(S_hi, ht & mask_w)
        assert sol is not None
        tw = out_wire(b)
        for w in _bits(sol):
            if w == 128:
                em.add("X", tw)
            else:
                em.add("CX", w, tw)

    for b in range(n_active):
        tw = out_wire(b)
        for bit_i in _bits(low_anf_targets[b]):
            m_id = bit_i + 1
            if m_id in mask_to_ded_wire:
                em.add("CX", mask_to_ded_wire[m_id], tw)

    # 3. Emit write batches with exp-f207 transitions
    cur_enc_masks = [0] * n_enc
    pure_low_emitted = [False] * n_enc

    def apply_enc_transition(next_masks: list[int]):
        for t in range(n_enc):
            diff = cur_enc_masks[t] ^ next_masks[t]
            targets = list(_bits(diff))
            if not pure_low_emitted[t] and enc_pure_low_targets[t] and targets:
                targets = targets + enc_pure_low_targets[t]
                pure_low_emitted[t] = True
            if targets:
                _, ca, cb = enc_info[t]
                em.emit_product_fanout([ca], 0, [cb], 0, targets)
            cur_enc_masks[t] = next_masks[t]

    for grp, target_m in zip(batches, batch_masks):
        if n_enc > 0:
            apply_enc_transition(target_m)
        for _, s_int, y15, z15, wG, wF, ded_y, enc_y, ded_z, enc_z in grp:
            targets = [out_wire(b) for b in _bits(s_int)]
            if z15 == 0:
                c_v = 1 if (wF >> 128) & 1 else 0
                U = ded_y
                V = [w for w in _bits(wF) if w != 128]
                em.emit_product_fanout(U, 0, V, c_v, targets)
            else:
                c_u = 1 if (wG >> 128) & 1 else 0
                c_v = 1 if (wF >> 128) & 1 else 0
                U = [w for w in _bits(wG) if w != 128] + ded_y
                V = [w for w in _bits(wF) if w != 128] + ded_z
                em.emit_product_fanout(U, c_u, V, c_v, targets)

    if n_enc > 0:
        apply_enc_transition(terminal_masks)
        for t in range(n_enc):
            if not pure_low_emitted[t] and enc_pure_low_targets[t]:
                _, ca, cb = enc_info[t]
                em.emit_product_fanout([ca], 0, [cb], 0, enc_pure_low_targets[t])
                pure_low_emitted[t] = True

    # 4. Emit exp-f229 combo-HMR reverse cleanup!
    for ev in end_events:
        if ev[0] == "C":
            em.add("CX", ev[1], ev[2])
        elif ev[0] == "M":
            em.emit_hmr_repair(ev[1], ev[2])

    if not hmr_uses_full_A:
        # Uncompute dedicated low monomials in reverse order (0 CCX)
        for dw, ca, cb in reversed(ded_build_info):
            em.emit_hmr_repair(dw, [(ca, cb)])

    if sign_cx_mask:
        em.emit_sign_pair_cx(sign_cx_mask)

    raw_kmb = encode_kmb(em.ops, ns=ns, brot=brot, J=J, qubit_cap=128)
    v_info = None
    if verify:
        v_info = verify_kmb_full(
            raw_kmb, A, prev_J, next_J,
            ns=ns, brot=brot, J=J,
            strict_xor=(not carrier_mode),
            run_mutations=True,
            run_kickmix=run_kickmix,
            shots_per_address=shots_per_address,
            seed=seed,
        )

    return {
        "engine": "47_combo_hmr",
        "mode": "carrier" if carrier_mode else "strict_xor",
        "A": A,
        "H16": H_tot,
        "r_mix": r_mix,
        "group_sizes": group_sizes,
        "W_pairs": W_cnt,
        "hi_ccx": C_hi,
        "n_ded_lo": n_ded,
        "n_enc_lo": n_enc,
        "n_batches": len(batches),
        "terminal_kept_enc": sum(1 for m in terminal_masks if m != 0),
        "terminal_T": T_ext is not None,
        "n_carriers": len(carrier_wires_used),
        "ccx": em.ccx_count,
        "hmr": em.next_bit,
        "nq": v_info["nq"] if v_info else 128,
        "elapsed_s": round(time.time() - t0, 3),
        "verify": v_info,
        "kmb": raw_kmb,
    }


def compile_batch_best(
    prev_J: np.ndarray,
    next_J: np.ndarray,
    *,
    carrier_mode: bool = False,
    seed: int = 103,
    n_threads: int = 2,
    try_47: bool = True,
    try_38: bool = True,
    verify: bool = True,
    run_kickmix: bool = True,
    shots_per_address: int = 64,
) -> dict[str, Any]:
    """Run applicable engines (Dynamic-Cut 3|8 and 4|7+exp-f207/f229) and return cheapest verified."""
    candidates = []
    if try_38:
        try:
            r38 = compile_dynamic_38(
                prev_J, next_J, carrier_mode=carrier_mode, seed=seed,
                n_threads=n_threads, verify=verify, run_kickmix=run_kickmix,
                shots_per_address=shots_per_address,
            )
            candidates.append(r38)
        except Exception as e:
            print(f"[warn] dynamic_38 failed: {e}")

    if try_47:
        A = next_J.shape[0]
        H16 = (A + 15) // 16
        # 4|7 fits complete high cache up to H16 <= 84 (strict) / 89 (carrier), or 93 with rem==1 + T_ext
        max_h16 = 93 if (carrier_mode and (A % 16 == 1)) else (89 if carrier_mode else 84)
        if H16 <= max_h16:
            try:
                r47 = compile_47_combo(
                    prev_J, next_J, carrier_mode=carrier_mode, seed=seed,
                    verify=verify, run_kickmix=run_kickmix,
                    shots_per_address=shots_per_address,
                )
                candidates.append(r47)
            except Exception as e:
                print(f"[warn] 47_combo failed: {e}")

    assert candidates, "No compiler engine succeeded!"
    candidates.sort(key=lambda x: x["ccx"])
    return candidates[0]


def main():
    ap = argparse.ArgumentParser(description="V9-TITAN Dynamic-Cut 3|8 + 4|7 Combo-HMR Compiler")
    ap.add_argument("--npz", required=True, help="Input NPZ with angle_words")
    ap.add_argument("--batch", type=int, default=-1, help="Single batch k (0..14), or -1 for all 15")
    ap.add_argument("--mode", choices=("strict", "carrier"), default="strict")
    ap.add_argument("--engine", choices=("best", "38", "47"), default="best")
    ap.add_argument("--out-dir", default=None, help="Directory to write verified angle_k_*.kmb")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=103)
    ap.add_argument("--shots", type=int, default=64)
    args = ap.parse_args()

    d = np.load(args.npz)
    aw = d["angle_words"]
    A = aw.shape[0]
    batches = range(15) if args.batch < 0 else [args.batch]
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    tot_ccx = 0
    summary = []
    for k in batches:
        nxt = aw[:, k * 5 : (k + 1) * 5].astype(np.int64)
        prv = np.zeros_like(nxt) if k == 0 else aw[:, (k - 1) * 5 : k * 5].astype(np.int64)
        res = compile_batch_best(
            prv, nxt,
            carrier_mode=(args.mode == "carrier"),
            seed=args.seed + 17 * k,
            n_threads=args.threads,
            try_38=(args.engine in ("best", "38")),
            try_47=(args.engine in ("best", "47")),
            verify=True,
            run_kickmix=True,
            shots_per_address=args.shots,
        )
        if out_dir:
            (out_dir / f"angle_k_{k}.kmb").write_bytes(res["kmb"])
        tot_ccx += res["ccx"]
        row = {kk: vv for kk, vv in res.items() if kk != "kmb"}
        row["k"] = k
        summary.append(row)
        print(f"B{k:2d}: {res['engine']:12s} ({res['mode']}) ccx={res['ccx']:3d} nq={res['nq']} W={res['W_pairs']} t={res['elapsed_s']}s PASS")
    print(f"TOTAL CCX/pass = {tot_ccx} (A={A})")
    if out_dir:
        (out_dir / "compile_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
