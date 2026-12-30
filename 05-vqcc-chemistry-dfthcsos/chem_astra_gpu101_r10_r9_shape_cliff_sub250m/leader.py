# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# Adapted #94, symbolic gates only.
# SPDX-License-Identifier: Apache-2.0
"""Astra 89 exposes beam width and restart count. Astra 86. Single-worker adaptation of the clean-room Apache-2.0 3+8 Streaming Leader Engine (#77)
for FeMoCo76o113e variable private-group count, brot = 7, J = 5, M = 8, Q = 405, width <= 128.

Compatible with M=16 pure-high sign-gauge invariants G_0..G_4(a >> 4) lifted to M=8,
allowing seamless hybrid compilation alongside 4+7 follower batches on the same table!
"""
from __future__ import annotations

import ctypes
from itertools import combinations
import os
from pathlib import Path
import time
import numpy as np

from gates77 import InvolutionBuilder

lib = ctypes.CDLL(str(Path(__file__).parent / "leader.dll"))

lib.solve_pairs_beam_l7_gen.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
]
lib.solve_pairs_beam_l7_gen.restype = ctypes.c_int

lib.steer_subspace_192_mt.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64),
]
lib.steer_subspace_192_mt.restype = ctypes.c_int

lib.order_greedy_suf_192.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int),
]
lib.order_greedy_suf_192.restype = ctypes.c_int


def _bits(x: int):
    while x:
        lsb = x & -x
        yield lsb.bit_length() - 1
        x ^= lsb


def _pack192(ints: list[int]):
    arr = (ctypes.c_uint64 * (len(ints) * 3))()
    m64 = (1 << 64) - 1
    for i, x in enumerate(ints):
        arr[3 * i] = x & m64
        arr[3 * i + 1] = (x >> 64) & m64
        arr[3 * i + 2] = (x >> 128) & m64
    return arr


def _mul_basis(mask: int, vecs: list[int]) -> int:
    r = 0
    for i in _bits(mask):
        r ^= vecs[i]
    return r


def _add(S: dict, x: int, tag: int = 0):
    t = tag
    while x:
        p = x.bit_length() - 1
        if p in S:
            vx, vt = S[p]
            x ^= vx; t ^= vt
        else:
            S[p] = (x, t)
            return None
    return t


def _span(vecs) -> dict:
    S = {}
    for x in vecs: _add(S, x, 0)
    return S


def _solve(S: dict, x: int):
    t = 0
    while x:
        p = x.bit_length() - 1
        if p in S:
            vx, vt = S[p]
            x ^= vx; t ^= vt
        else:
            return None
    return t


def _lookup(q_dict: dict[int, int], mask: int | None = None) -> dict:
    S = {}
    for i, x in q_dict.items():
        v = (x & mask) if mask is not None else x
        res = _add(S, v, 1 << i)
        assert res is None, f"Linearly dependent live wire {i}!"
    return S


def _gf2_nullspace(M: np.ndarray) -> np.ndarray:
    R, C = M.shape
    piv = {}
    for r in range(R):
        v = 0
        for c in np.flatnonzero(M[r]): v |= 1 << int(c)
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv: v ^= piv[b]
            else: piv[b] = v; break
    pbits = sorted(piv.keys())
    for b in reversed(pbits):
        vb = piv[b]
        for b2 in pbits:
            if b2 < b and ((piv[b2] >> b) & 1): piv[b2] ^= vb
    free = [c for c in range(C) if c not in piv]
    ns = np.zeros((len(free), C), dtype=np.uint8)
    for idx, fb in enumerate(free):
        ns[idx, fb] = 1
        for pb, pv in piv.items():
            if (pv >> fb) & 1: ns[idx, pb] = 1
    return ns


def _gf2_solve_mat(A_mat: np.ndarray, B_mat: np.ndarray) -> np.ndarray:
    R, N = A_mat.shape
    _, K = B_mat.shape
    piv = {}
    for ci in range(N):
        v = 0
        for r in np.flatnonzero(A_mat[:, ci]): v |= 1 << int(r)
        c = 1 << ci
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                pv, pc = piv[b]; v ^= pv; c ^= pc
            else:
                piv[b] = (v, c); break
    X = np.zeros((N, K), dtype=np.uint8)
    for k in range(K):
        v = 0
        for r in np.flatnonzero(B_mat[:, k]): v |= 1 << int(r)
        c = 0
        while v:
            b = (v & -v).bit_length() - 1
            assert b in piv, f"GF(2) system unsolvable at col {k}, bit {b}!"
            pv, pc = piv[b]; v ^= pv; c ^= pc
        for ci in _bits(c): X[ci, k] = 1
    return X


def solve_m8_paired_planes(D_active: np.ndarray, Z_dead_banks: list[int], d_target_list: list[int], seed: int = 77, n_threads: int = 1, beam=128, restarts=8):
    A, m = D_active.shape
    assert 1024<A<=192*8 and m==30
    H=(A+7)//8
    # Additive completion of illegal cells only, so the mixed part is zero there.
    G=np.empty((H,8,m),'u1')
    G.reshape(-1,m)[:A]=D_active
    if A%8:G[-1,A%8:]=G[-1,0]^G[0,A%8:]^G[0,0]
    Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]
    Z_set = set(Z_dead_banks)
    for h in Z_set:
        assert h >= 1 and not np.any(Mix[h - 1])

    active_rows = [h - 1 for h in range(1, H) if h not in Z_set]
    M_flat = Mix[active_rows].reshape(len(active_rows), 7 * m)
    phi0 = _gf2_nullspace(M_flat)
    d_phi = phi0.shape[0]
    phi_7 = np.zeros((d_phi, 7), dtype=np.uint64)
    wts = np.uint64(1) << np.arange(m, dtype=np.uint64)
    for l in range(7):
        phi_7[:, l] = (phi0[:, l * m : (l + 1) * m].astype(np.uint64) @ wts).astype(np.uint64)

    out_s = np.zeros(256, dtype=np.uint64)
    out_y = np.zeros(256, dtype=np.uint32)
    out_z = np.zeros(256, dtype=np.uint32)
    out_qlo = np.zeros(32, dtype=np.uint64)
    out_qhi = np.zeros(32, dtype=np.uint64)
    npairs = ctypes.c_int(0)
    phi_c = np.ascontiguousarray(phi_7, dtype=np.uint64)
    phi_ptr = phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))

    chosen = None
    for dt in d_target_list:
        if dt > d_phi or (7 * m - dt) % 2 != 0:
            continue
        t0 = time.time()
        bw = beam
        ok = lib.solve_pairs_beam_l7_gen(
            m, d_phi, dt, bw, phi_ptr, seed + 1000 * dt, restarts, n_threads,
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_qlo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_qhi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.byref(npairs),
        )
        if ok:
            npv = int(npairs.value)
            chosen = (dt, npv, out_s[:npv].copy(), out_y[:npv].copy(), out_z[:npv].copy())
            break
    assert chosen is not None, f"Paired-plane solver failed for d_target_list={d_target_list}!"
    dt, npv, s_arr, y_arr, z_arr = chosen

    B_mat = np.zeros((7 * m, 2 * npv), dtype=np.uint8)
    for i in range(npv):
        sv = int(s_arr[i]); yv = int(y_arr[i]); zv = int(z_arr[i])
        s_bits = np.array([(sv >> o) & 1 for o in range(m)], dtype=np.uint8)
        for l in range(7):
            if (yv >> l) & 1: B_mat[l * m : (l + 1) * m, 2 * i] = s_bits
            if (zv >> l) & 1: B_mat[l * m : (l + 1) * m, 2 * i + 1] = s_bits
    H_act = _gf2_solve_mat(B_mat, M_flat.T)
    assert np.array_equal((B_mat @ H_act) & 1, M_flat.T)

    pairs = []
    for i in range(npv):
        f_int = 0
        for idx_r in np.flatnonzero(H_act[2 * i]): f_int |= 1 << (active_rows[int(idx_r)] + 1)
        g_int = 0
        for idx_r in np.flatnonzero(H_act[2 * i + 1]): g_int |= 1 << (active_rows[int(idx_r)] + 1)
        pairs.append((int(s_arr[i]), int(y_arr[i]), int(z_arr[i]), f_int, g_int))
    return pairs, dt


def _choose_phi_184(live_vals_184: list[int], protect_184: list[int], free_184: list[int], H: int = 184) -> int:
    S = _span(free_184)
    T = _span(live_vals_184)
    for x in protect_184:
        if len(T) == len(S) + 1 and _solve(T, x) is not None:
            if _solve(S, x) is None: continue
        else:
            _add(S, x, 0); _add(T, x, 0)
        if len(S) == H - 1: break
    for x in live_vals_184:
        v = x
        while v and (v.bit_length() - 1) in S: v ^= S[v.bit_length() - 1][0]
        if v:
            m_bit = v.bit_length() - 1
            phi = 1 << m_bit
            for j in sorted(S):
                if j > m_bit and (S[j][0] & phi).bit_count() & 1: phi ^= 1 << j
            return phi
    raise ValueError("Cannot release any non-free live direction!")


def _measure_185(q185: dict[int, int], t_wire: int, H: int = 185):
    v = q185.pop(t_wire)
    S = {}; terms = []
    for i, x in q185.items():
        if _add(S, x, 1 << len(terms)) is None: terms.append((i,))
    fix = _solve(S, v)
    if fix is None:
        keys_nc = [a for a in reversed(list(q185.keys())) if a != 128]
        for j, k in combinations(keys_nc, 2):
            if _add(S, q185[j] & q185[k], 1 << len(terms)) is None:
                terms.append((j, k))
                fix = _solve(S, v)
                if fix is not None: break
                if len(S) == H:
                    fix = _solve(S, v); break
    assert fix is not None, f"Quadratic phase repair over H={H} failed at |q|={len(q185)}!"
    return ("M", t_wire, [terms[i] for i in _bits(fix)])


def _extend_quad(S, terms, live, i, H):
    if _add(S, live[i], 1 << len(terms)) is None: terms.append((i,))
    for j in live:
        if i == 128 or j == 128 or i == j: continue
        if len(S) == H: break
        if _add(S, live[i] & live[j], 1 << len(terms)) is None: terms.append((j, i))


def _terminal_185(base185: dict[int, int], cache185: dict[int, int], H: int = 185):
    live = base185.copy(); q = cache185.copy()
    pending = [i for i in q if i not in base185]
    S = {}; terms = []; fix = []; events = []
    for i in live: _extend_quad(S, terms, live, i, H)
    shift = 8192
    while pending:
        R = S.copy(); hit_i = None; hit_w = None
        for i in pending:
            w = _add(R, q[i], 1 << (shift + i))
            if w is not None: hit_i = i; hit_w = w; break
        if hit_i is None: return None
        cx = (hit_w >> shift) ^ (1 << hit_i)
        for j in _bits(cx):
            q[hit_i] ^= q[j]; events.append(("C", j, hit_i))
        live[hit_i] = q[hit_i]; pending.remove(hit_i)
        m_mask = hit_w & ((1 << shift) - 1)
        fix.append(("M", hit_i, [terms[j] for j in _bits(m_mask)]))
        _extend_quad(S, terms, live, hit_i, H)
    return events + fix[::-1]


def _intersect_spans(A_vecs: list[int], B_vecs: list[int], H: int = 184) -> list[int]:
    Sa = _span(A_vecs); Sb = _span(B_vecs); piv = {}
    for v, _ in Sa.values():
        x = (v << H) | v
        while x:
            p = x.bit_length() - 1
            if p in piv: x ^= piv[p]
            else: piv[p] = x; break
    for v, _ in Sb.values():
        x = v << H
        while x:
            p = x.bit_length() - 1
            if p in piv: x ^= piv[p]
            else: piv[p] = x; break
    return [val for p, val in piv.items() if p < H]


def _steer_call(H_steer: int, q185: dict[int, int], goals_184: list[int], rng_py, budget: int, n_threads: int, z0_mask: int = 1):
    mask184 = (1 << H_steer) - 1
    W_184 = [q185[w] & mask184 for w in q185]
    S_cur = _span(W_184)
    Z_184 = [g & mask184 for g in goals_184 if _solve(S_cur, g & mask184) is None]
    if not Z_184: return None

    use_sub = (z0_mask != 0) and all((g & z0_mask) == 0 for g in Z_184)
    if use_sub:
        piv_z = {}; u_top = []; u_bot = []
        order_w = [128] + [w for w in q185 if w != 128]
        for w in order_w:
            v184 = q185[w] & mask184; wm = 1 << w; vz = v184 & z0_mask
            while vz:
                p = vz.bit_length() - 1
                if p in piv_z:
                    pvz, pv184, pwm = piv_z[p]; vz ^= pvz; v184 ^= pv184; wm ^= pwm
                else:
                    piv_z[p] = (vz, v184, wm); u_top.append((v184, wm)); break
            else:
                u_bot.append((v184, wm))
        x_start = len(u_top); u_all = u_top + u_bot
        cov_bot = 0
        for v_b, _ in u_bot: cov_bot |= v_b
        if (cov_bot | z0_mask) != mask184: use_sub = False
    if not use_sub:
        x_start = 1
        order_w = [128] + [w for w in q185 if w != 128]
        u_all = [(q185[w] & mask184, 1 << w) for w in order_w]
        z0_mask = 0
    if x_start >= len(u_all): return None

    U_184 = [u[0] for u in u_all]
    out = (ctypes.c_uint64 * 4)()
    sd = int(rng_py.integers(1, (1 << 62) - 1))
    steps = lib.steer_subspace_192_mt(
        H_steer, len(U_184), x_start, len(Z_184),
        _pack192(U_184), _pack192(Z_184), _pack192([z0_mask]),
        sd, budget, n_threads, out,
    )
    if steps < 0: return None
    idx_a = int(out[0]) | (int(out[1]) << 63)
    idx_b = int(out[2]) | (int(out[3]) << 64)
    wire_a = 0
    for i in _bits(idx_a): wire_a ^= u_all[i][1]
    wire_b = 0
    for i in _bits(idx_b): wire_b ^= u_all[i][1]
    xa_185 = 0
    for w in _bits(wire_a): xa_185 ^= q185[w]
    xb_185 = 0
    for w in _bits(wire_b): xb_185 ^= q185[w]
    prod_185 = xa_185 & xb_185
    assert _solve(S_cur, prod_185 & mask184) is None
    assert _solve(_span(W_184 + Z_184), prod_185 & mask184) is not None
    return wire_a, wire_b, prod_185, steps

