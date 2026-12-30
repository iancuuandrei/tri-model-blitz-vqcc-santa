# SPDX-License-Identifier: Apache-2.0
# Adapted for V5 from Neon #61 compiler61.py, Apache-2.0.
"""Native 3+8 count-only projection. No gate generation or serialization.

The suffix 184 on a variable denotes the steering domain, 185 the full
domain including a possible singleton. Both sizes depend on the input.
Padding is additive within a partial bank. An isolated last address is
carried separately in the high domain, exactly as in the 1473-row case.
"""
from __future__ import annotations

import ctypes
from itertools import combinations
import json
import math
import os
from pathlib import Path
import time
import numpy as np

from readback import dm, digest

_LIB_NAME = "involution61.dll" if os.name == "nt" else "involution61.so"
DLL_PATH = str(Path(__file__).resolve().parent / _LIB_NAME)
lib = ctypes.CDLL(DLL_PATH)

lib.solve_pairs_beam_l7_gen.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
]
lib.solve_pairs_beam_l7_gen.restype = ctypes.c_int

lib.steer_192_mt.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
]
lib.steer_192_mt.restype = ctypes.c_int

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
            x ^= vx
            t ^= vt
        else:
            S[p] = (x, t)
            return None
    return t


def _span(vecs) -> dict:
    S = {}
    for x in vecs:
        _add(S, x, 0)
    return S


def _solve(S: dict, x: int):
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


def _gf2_solve_mat(A_mat: np.ndarray, B_mat: np.ndarray) -> np.ndarray:
    R, N = A_mat.shape
    _, K = B_mat.shape
    piv = {}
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
            assert b in piv, f"GF(2) system unsolvable at col {k}, bit {b}!"
            pv, pc = piv[b]
            v ^= pv
            c ^= pc
        for ci in _bits(c):
            X[ci, k] = 1
    return X


def solve_m8_paired_planes_61(D_active: np.ndarray, Z_dead_banks: list[int], d_target_list: list[int], seed: int = 42, n_threads: int = 1):
    """Find paired-plane decomposition of D_active (A, 30) on M=8 respecting killed banks Z_dead_banks!
    Every returned (s_int, y_7, z_7, F_184_int, G_184_int) has bit 0 == 0 AND bit h == 0 for all h in Z_dead_banks!
    """
    A, m = D_active.shape
    assert 1024<A<=1473 and m==30
    H=(A+6)//8
    G=complete(D_active)[:H*8].reshape(H,8,m)
    Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (183, 7, 30)
    Z_set = set(Z_dead_banks)
    for h in Z_set:
        assert h >= 1 and not np.any(Mix[h - 1]), f"Expected zero Mix row at killed bank h={h}!"

    active_rows = [h - 1 for h in range(1, H) if h not in Z_set]
    M_flat = Mix[active_rows].reshape(len(active_rows), 7 * m)
    # Separable M16 checks make the ordinary unconstrained beam pool
    # highly degenerate. Factor that subspace explicitly before searching.
    if A==1473:
        from scoreboard import mixed,pivots
        if len(pivots(mixed(D_active,16))[0])<30:
            from paired import bounded
            return bounded(D_active)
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
        bw = 96 if dt >= 18 else 48
        nr = 2 if dt >= 18 else 3
        ok = lib.solve_pairs_beam_l7_gen(
            m, d_phi, dt, bw, phi_ptr, seed + 1000 * dt, nr, n_threads,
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
            print(f"    [pairs] d_phi={d_phi} hit d_target={dt} -> W={npv} ({time.time()-t0:.2f}s)", flush=True)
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
    H_act = _gf2_solve_mat(B_mat, M_flat.T)  # (2*npv, len(active_rows))
    assert np.array_equal((B_mat @ H_act) & 1, M_flat.T)

    pairs = []
    for i in range(npv):
        f_int = 0
        for idx_r in np.flatnonzero(H_act[2 * i]):
            h_bank = active_rows[int(idx_r)] + 1
            f_int |= 1 << h_bank
        g_int = 0
        for idx_r in np.flatnonzero(H_act[2 * i + 1]):
            h_bank = active_rows[int(idx_r)] + 1
            g_int |= 1 << h_bank
        pairs.append((int(s_arr[i]), int(y_arr[i]), int(z_arr[i]), f_int, g_int))
    return pairs, dt


def _choose_phi_184(live_vals_184: list[int], protect_184: list[int], free_184: list[int], H: int = 184) -> int:
    """Find linear functional phi in F_2^H orthogonal to `free_184` and as many vectors of `protect_184`
    (in priority order!) as possible, while NOT orthogonal to `live_vals_184`."""
    S = _span(free_184)
    T = _span(live_vals_184)
    for x in protect_184:
        if len(T) == len(S) + 1 and _solve(T, x) is not None:
            if _solve(S, x) is None:
                continue
        else:
            _add(S, x, 0)
            _add(T, x, 0)
        if len(S) == H - 1:
            break
    for x in live_vals_184:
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
    raise ValueError("Cannot release any non-free live direction!")


def _measure_185(q185: dict[int, int], t_wire: int, H: int = 185):
    v = q185.pop(t_wire)
    S = {}
    terms = []
    for i, x in q185.items():
        if _add(S, x, 1 << len(terms)) is None:
            terms.append((i,))
    fix = _solve(S, v)
    if fix is None:
        # Put high scratch wires FIRST (highest randomness) so S spans v in ~90 pairs instead of 4,000!
        keys_nc = [a for a in reversed(list(q185.keys())) if a != 128]
        for j, k in combinations(keys_nc, 2):
            if _add(S, q185[j] & q185[k], 1 << len(terms)) is None:
                terms.append((j, k))
                fix = _solve(S, v)
                if fix is not None:
                    break
                if len(S) == H:
                    fix = _solve(S, v)
                    break
    assert fix is not None, f"Quadratic phase repair over H={H} failed at |q|={len(q185)}!"
    return ("M", t_wire, [terms[i] for i in _bits(fix)])


def _extend_quad(S, terms, live, i, H):
    if _add(S, live[i], 1 << len(terms)) is None:
        terms.append((i,))
    for j in live:
        if i == 128 or j == 128 or i == j:
            continue
        if len(S) == H:
            break
        if _add(S, live[i] & live[j], 1 << len(terms)) is None:
            terms.append((j, i))


def _terminal_185(base185: dict[int, int], cache185: dict[int, int], H: int = 185):
    live = base185.copy()
    q = cache185.copy()
    pending = [i for i in q if i not in base185]
    S = {}
    terms = []
    fix = []
    events = []
    for i in live:
        _extend_quad(S, terms, live, i, H)
    shift = 8192
    while pending:
        R = S.copy()
        hit_i = None
        hit_w = None
        for i in pending:
            w = _add(R, q[i], 1 << (shift + i))
            if w is not None:
                hit_i = i
                hit_w = w
                break
        if hit_i is None:
            return None
        cx = (hit_w >> shift) ^ (1 << hit_i)
        for j in _bits(cx):
            q[hit_i] ^= q[j]
            events.append(("C", j, hit_i))
        live[hit_i] = q[hit_i]
        pending.remove(hit_i)
        m_mask = hit_w & ((1 << shift) - 1)
        fix.append(("M", hit_i, [terms[j] for j in _bits(m_mask)]))
        _extend_quad(S, terms, live, hit_i, H)
    return events + fix[::-1]


def _intersect_spans(A_vecs: list[int], B_vecs: list[int], H: int = 184) -> list[int]:
    """Exact GF(2) Zassenhaus basis of span(A_vecs) intersect span(B_vecs) over F_2^H."""
    Sa = _span(A_vecs)
    Sb = _span(B_vecs)
    piv = {}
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
    out = [val for p, val in piv.items() if p < H]
    return out


def _steer_call(H_steer: int, q185: dict[int, int], goals_184: list[int], rng_py, budget: int, n_threads: int, z0_mask: int = 1):
    """Subspace-aware 1-CCX steering inside T_k^0 = {v : (v & z0_mask) == 0}!
    Automatically shrinks quotient dimension from `H - d - a` to `H_sub - d - a` on dead-bank batches!
    """
    mask184 = (1 << H_steer) - 1
    W_184 = [q185[w] & mask184 for w in q185]
    S_cur = _span(W_184)
    Z_184 = [g & mask184 for g in goals_184 if _solve(S_cur, g & mask184) is None]
    if not Z_184:
        return None

    # Change of basis on q185: u_top spans z0_mask (with const 1 first!), u_bot is 0 on z0_mask!
    use_sub = (z0_mask != 0) and all((g & z0_mask) == 0 for g in Z_184)
    if use_sub:
        piv_z = {}
        u_top = []
        u_bot = []
        order_w = [128] + [w for w in q185 if w != 128]
        for w in order_w:
            v184 = q185[w] & mask184
            wm = 1 << w
            vz = v184 & z0_mask
            while vz:
                p = vz.bit_length() - 1
                if p in piv_z:
                    pvz, pv184, pwm = piv_z[p]
                    vz ^= pvz; v184 ^= pv184; wm ^= pwm
                else:
                    piv_z[p] = (vz, v184, wm)
                    u_top.append((v184, wm))
                    break
            else:
                u_bot.append((v184, wm))
        x_start = len(u_top)
        u_all = u_top + u_bot
        # Safety check: ONLY use T_k^0 subspace restriction when u_bot covers EVERY live bit outside z0_mask!
        # (Otherwise an affine-dependent bit h* in Z_union \ Z_k where G_0..G_4 == 0 would stay locked at 0!)
        cov_bot = 0
        for v_b, _ in u_bot:
            cov_bot |= v_b
        if (cov_bot | z0_mask) != mask184:
            use_sub = False
    if not use_sub:
        x_start = 1
        order_w = [128] + [w for w in q185 if w != 128]
        u_all = [(q185[w] & mask184, 1 << w) for w in order_w]
        z0_mask = 0

    if x_start >= len(u_all):
        return None

    U_184 = [u[0] for u in u_all]
    out = (ctypes.c_uint64 * 4)()
    sd = int(rng_py.integers(1, (1 << 62) - 1))
    steps = lib.steer_subspace_192_mt(
        H_steer, len(U_184), x_start, len(Z_184),
        _pack192(U_184), _pack192(Z_184), _pack192([z0_mask]),
        sd, budget, n_threads, out,
    )
    if steps < 0:
        return None
    idx_a = int(out[0]) | (int(out[1]) << 63)
    idx_b = int(out[2]) | (int(out[3]) << 64)
    wire_a = 0
    for i in _bits(idx_a):
        wire_a ^= u_all[i][1]
    wire_b = 0
    for i in _bits(idx_b):
        wire_b ^= u_all[i][1]
    xa_185 = 0
    for w in _bits(wire_a):
        xa_185 ^= q185[w]
    xb_185 = 0
    for w in _bits(wire_b):
        xb_185 ^= q185[w]
    prod_185 = xa_185 & xb_185
    assert _solve(S_cur, prod_185 & mask184) is None
    assert _solve(_span(W_184 + Z_184), prod_185 & mask184) is not None
    if use_sub:
        assert ((prod_185 & mask184) & z0_mask) == 0
    return wire_a, wire_b, prod_185, steps


def compile_batch_61(
    aw: np.ndarray,
    k: int,
    G_high: list[int],
    Z_dead_banks: list[int],
    d_target_list: list[int] | None = None,
    seed: int = 61,
    n_threads: int = 1,
    n_anc_override: int | None = None,
    lock_slack: int = 21,
    n_pref_lock_override: int | None = None,
    sched_seed: int | None = None,
    pairs_cached: tuple | None = None,
):
    """Count batch k of prepared words (A, 75) at J=5, M=8 with:
      - k == 0: 0 word controls on G_j, cap_emit = 87 (in-place word fanout), writes G_0..G_4 into word_j[6]^word_j[5]!
      - k >= 1: 5 planted pure-high sign-gauge word controls G_0..G_4(h) on wires {17,24,31,38,45},
                cap_emit = 92 (2*92 = 184 == H_steer!), ZERO anchors (n_anc=0 default),
                Dynamic Opportunity Emission + 1-Away Target Steering + Retired-First Belady Eviction!
    """
    t0 = time.time()
    A = aw.shape[0]
    assert 1024<A<=1473
    ns, brot, J = 11, 7, 5
    next_J = aw[:, k * J : (k + 1) * J].astype(np.int64).copy()
    prev_J = np.zeros_like(next_J) if k == 0 else aw[:, (k - 1) * J : k * J].astype(np.int64).copy()
    D_J = prev_J ^ next_J

    # Verify sign-gauge invariant on all legal rows
    for a in range(A):
        h = a >> 3
        for j in range(J):
            b65 = ((int(next_J[a, j]) >> 6) ^ (int(next_J[a, j]) >> 5)) & 1
            assert b65 == ((G_high[j] >> h) & 1), f"Bad sign-gauge at k={k} a={a} j={j}"
            if k > 0:
                d65 = ((int(D_J[a, j]) >> 6) ^ (int(D_J[a, j]) >> 5)) & 1
                assert d65 == 0, f"Sign-gauge delta nonzero at k={k} a={a} j={j}"

    m = 6 * J  # 30 active bits per batch
    D_active = np.stack([(D_J[:, j] >> b) & 1 for j in range(J) for b in range(6)], axis=1).astype(np.uint8)
    if d_target_list is None:
        d_target_list = [18, 16, 14]

    if pairs_cached is not None:
        pairs_raw, dt_used = pairs_cached
    else:
        pairs_raw, dt_used = solve_m8_paired_planes_61(
            D_active, Z_dead_banks, d_target_list, seed=seed + 7919 * k, n_threads=n_threads
        )
    W_cnt = len(pairs_raw)
    s_sched = seed if sched_seed is None else sched_seed

    H_full=(A+7)//8
    H_steer=(A+6)//8
    mask184=(1<<H_steer)-1
    D_active=complete(D_active)
    # Permanent high basis: wire 128 = const 1, wires 3..10 = h0..h7, plus (if k>=1) 5 sign-gauge wires 17,24,31,38,45!
    base185 = {128: (1 << H_full) - 1}
    for j in range(8):
        base185[3 + j] = sum((((h >> j) & 1) << h) for h in range(H_full))
    if k >= 1:
        for j in range(J):
            base185[ns + brot * j + 6] = G_high[j]
    free184 = [v & mask184 for v in base185.values()]
    n_base = len(base185)

    first_scr = ns + brot * J  # 46
    all_scr = list(range(first_scr, 128))  # 82 clean scratch qubits!
    # Reserve 4 scratch qubits for low monomials (q01, q02, q12, q012); ZERO tmp_q needed thanks to in-place fanout!
    lo_wires = all_scr[:4]          # q46, q47, q48, q49
    hi_scr = list(all_scr[4:])      # 78 high scratch qubits (q50 .. q127)!
    cap_emit = n_base + len(hi_scr) # 92 for k>=1, 87 for k==0!

    # Compute exact subspace dimension H_sub = dim(span(base184 + all pair targets))
    all_pair_vecs = [x for (_, _, _, F, G) in pairs_raw for x in (F, G)]
    H_sub_184 = len(_span(free184 + all_pair_vecs))
    hi_min_exact = H_sub_184 - n_base
    z0_mask = 1 | sum(1 << h for h in Z_dead_banks)

    # Zero dummy anchors! Protect the first `n_keep_anc` useful suffix-target vectors
    # (k>=1: 2 anchors -> quad185 >= 118, 118+76=194 >> 185; k==0: 9 anchors -> quad185 >= 127, 127+69=196 > 185).
    n_anc = n_anc_override if n_anc_override is not None else 0
    n_keep_anc = 9 if k == 0 else 2

    rng = np.random.default_rng(s_sched + 1009 * k)
    q185 = base185.copy()
    events = []  # ("L_BUILD",) | ("A", t, wa, wb, p185) | ("C", src, dst) | ("M", t, terms) | ("P", wa, wb, s_mask, y7, z7, F184, G184)
    n_high_ccx = 0

    def free_hi_wires():
        used = set(q185.keys())
        return [w for w in hi_scr if w not in used]

    def create_high(wire_a: int, wire_b: int, prod_185: int) -> int:
        nonlocal n_high_ccx
        fw = free_hi_wires()
        assert fw, f"No free high scratch wire! |q|={len(q185)}"
        t = fw[0]
        events.append(("A", t, wire_a, wire_b, prod_185))
        q185[t] = prod_185
        n_high_ccx += 1
        return t

    def release_high(protect_184: list[int]):
        live_184 = [v & mask184 for v in q185.values()]
        phi = _choose_phi_184(live_184, protect_184, free184, H_steer)
        hits = [w for w, v in q185.items() if ((v & mask184) & phi).bit_count() & 1]
        assert hits and min(hits) >= first_scr
        t = hits[0]
        for w in hits[1:]:
            q185[w] ^= q185[t]
            events.append(("C", t, w))
        events.append(_measure_185(q185, t, H_full))

    # Build 4 low monomials at start (4 CCX, uncomputed at end via 0-CCX HMR+CZ):
    events.append(("L_BUILD",))

    # Track quadratic closure of (base185 + protected target-anchors) to guarantee n_term == 0!
    S_quad185 = {}
    live_quad_vecs = list(base185.values())
    for v in live_quad_vecs:
        _add(S_quad185, v, 0)
    b_nc = [v for w, v in base185.items() if w != 128]
    for x, y in combinations(b_nc, 2):
        _add(S_quad185, x & y, 0)

    anchors_184 = []
    # Optional explicit dummy anchors ONLY if explicitly requested via n_anc_override > 0
    for anc_i in range(n_anc):
        S184 = _lookup(q185, mask184)
        src_pool = b_nc if anc_i < 1 else [v for v in live_quad_vecs if v != base185[128]]
        n_src = len(src_pool)
        best_gain = -1; best_cand = None
        for _ in range(80):
            mx = int(rng.integers(1, 1 << n_src))
            my = int(rng.integers(1, 1 << n_src))
            if mx == my: continue
            vx = _mul_basis(mx, src_pool); vy = _mul_basis(my, src_pool)
            p = vx & vy
            if _solve(S184, p & mask184) is not None: continue
            St = S_quad185.copy()
            g = int(_add(St, p, 0) is None)
            for u in live_quad_vecs:
                if u != base185[128] and _add(St, p & u, 0) is None: g += 1
            if g > best_gain:
                best_gain = g; best_cand = (vx, vy, p)
        assert best_cand is not None
        vx, vy, p = best_cand
        wa = _solve(S184, vx & mask184); wb = _solve(S184, vy & mask184)
        create_high(wa, wb, p)
        anchors_184.append(p & mask184)
        _add(S_quad185, p, 0)
        for u in live_quad_vecs:
            if u != base185[128]: _add(S_quad185, p & u, 0)
        live_quad_vecs.append(p)

    # Low monomial wire map for y_7 / z_7
    lo_tt = [sum((((l & idx) == idx) << (l - 1)) for l in range(1, 8)) for idx in range(1, 8)]
    S_lo = {}
    for idx_m, tt in enumerate(lo_tt):
        _add(S_lo, tt, 1 << idx_m)
    lo_wire_for_bit = [0, 1, lo_wires[0], 2, lo_wires[1], lo_wires[2], lo_wires[3]]

    def low_wires_from_tt7(tt7: int) -> list[int]:
        anf = _solve(S_lo, tt7)
        assert anf is not None
        return [lo_wire_for_bit[b] for b in _bits(anf)]

    # Count-only greedy-suffix scheduling.
    pairs_pack = [x & mask184 for (_, _, _, F, G) in pairs_raw for x in (F, G)]
    anc_pack_full = free184 + anchors_184
    n_pref_lock = n_pref_lock_override if n_pref_lock_override is not None else (15 if k == 0 else 15)
    ord_arr = (ctypes.c_int * W_cnt)()
    suf_rk = lib.order_greedy_suf_192(
        W_cnt, len(anc_pack_full), _pack192(anc_pack_full), _pack192(pairs_pack),
        min(W_cnt, n_pref_lock), 1500, s_sched + 503 * k, ord_arr,
    )
    pairs = [pairs_raw[int(ord_arr[i])] for i in range(W_cnt)]
    lock_targets = [x for (_, _, _, F, G) in pairs[:n_pref_lock] for x in (F, G)]
    suf_targets_init = [x for (_, _, _, F, G) in pairs[n_pref_lock:] for x in (F, G)]
    all_targets = lock_targets + suf_targets_init

    # Dynamic Opportunity Emission + Lock-Prefix Targeting + Exact KEEP = span(q185) ∩ R Eviction!
    unemitted = list(range(W_cnt))
    emitted_pairs_in_order = []

    def try_emit_ready():
        nonlocal unemitted
        S184 = _lookup(q185, mask184)
        still = []
        emitted_now = 0
        for pi in unemitted:
            s_int, y7, z7, F184, G184 = pairs[pi]
            wF = _solve(S184, F184)
            wG = _solve(S184, G184)
            if wF is not None and wG is not None:
                events.append(("P", wG, wF, s_int, y7, z7, F184, G184))
                emitted_pairs_in_order.append((pi, wG, wF))
                emitted_now += 1
            else:
                still.append(pi)
        unemitted = still
        return emitted_now

    # Step 2: Grow cache to cap_emit (92 on k>=1, 87 on k==0)!
    # First `n_keep_anc` target-anchors are steered from `suf_targets_init` (0 extra protected slots outside KEEP!).
    try_emit_ready()
    while unemitted and len(q185) < cap_emit:
        d_cur = len(q185)
        S184 = _lookup(q185, mask184)
        rem_lock = []
        St_lk = S184.copy()
        for v in lock_targets:
            if _add(St_lk, v, 0) is None:
                rem_lock.append(v)

        got = None
        if len(anchors_184) < n_keep_anc:
            # Steer useful target-anchors inside `suf_targets_init` so they stay inside KEEP for free!
            need_suf = []
            St = S184.copy()
            for v in suf_targets_init + lock_targets:
                if _add(St, v, 0) is None:
                    need_suf.append(v)
                if len(St) == H_sub_184:
                    break
            if not need_suf:
                break
            nw = min(len(need_suf), max(1, H_sub_184 - 2 * d_cur + 6))
            n_try = 12 if k == 0 else 4
            best_g = -1
            for _ in range(n_try):
                cand = _steer_call(H_steer, q185, need_suf[:nw], rng, 8192, n_threads, z0_mask)
                if cand is None:
                    continue
                p = cand[2]
                Sq = S_quad185.copy()
                g = int(_add(Sq, p, 0) is None)
                for u in live_quad_vecs:
                    if u != base185[128] and _add(Sq, p & u, 0) is None:
                        g += 1
                if g > best_g:
                    best_g = g; got = cand
            if got is None:
                got = _steer_call(H_steer, q185, need_suf, rng, 2_000_000, n_threads, z0_mask)
        else:
            # Strict Lock-Prefix Steering with fast capped budgets!
            if rem_lock and (2 * d_cur + len(rem_lock) >= H_sub_184 - lock_slack):
                ex_est = (H_sub_184 + 2) - 2 * d_cur - len(rem_lock)
                if ex_est >= 20:
                    bud = 4_000_000
                elif ex_est >= 17:
                    bud = 1_500_000
                else:
                    bud = 300_000
                got = _steer_call(H_steer, q185, rem_lock, rng, bud, n_threads, z0_mask)
            if got is None:
                need = []
                St = S184.copy()
                for v in all_targets:
                    if _add(St, v, 0) is None:
                        need.append(v)
                    if len(St) == H_sub_184:
                        break
                if not need:
                    break
                for slack in (12, 8, 6, 4, 2, 0, -2, -6):
                    nw = min(len(need), max(1, H_sub_184 - 2 * d_cur + 2 - min(d_cur - 4, slack)))
                    bud = 1 << max(7, min(18, slack + 8))
                    got = _steer_call(H_steer, q185, need[:nw], rng, bud, n_threads, z0_mask)
                    if got is not None:
                        break
                if got is None:
                    got = _steer_call(H_steer, q185, need, rng, 4_000_000, n_threads, z0_mask)

        assert got is not None, f"Prefix steer failed at k={k} d={d_cur}!"
        create_high(got[0], got[1], got[2])
        if len(anchors_184) < n_keep_anc:
            p = got[2]
            anchors_184.append(p & mask184)
            _add(S_quad185, p, 0)
            for u in live_quad_vecs:
                if u != base185[128]: _add(S_quad185, p & u, 0)
            live_quad_vecs.append(p)
        try_emit_ready()

    # Step 3: Streaming Phase — Exact Zero-Waste `KEEP = span(q185) ∩ R` Eviction + Single-Target Steering!
    n_stream_steers = 0
    while unemitted:
        if try_emit_ready():
            continue
        S184 = _lookup(q185, mask184)
        one_away_goals = []
        ready_halves = []
        two_away_goals = []
        for pi in unemitted:
            _, _, _, F184, G184 = pairs[pi]
            hasF = _solve(S184, F184) is not None
            hasG = _solve(S184, G184) is not None
            if hasF and not hasG:
                ready_halves.append(F184)
                one_away_goals.append(G184)
            elif hasG and not hasF:
                ready_halves.append(G184)
                one_away_goals.append(F184)
            else:
                two_away_goals.append(F184)
                two_away_goals.append(G184)

        # EXACT ZERO-WASTE BELADY EVICTION:
        # Compute KEEP = span(q185) intersect span(free184 + all unemitted F, G)!
        # Any live direction outside span(anchors + KEEP) is 100% RETIRED forever -> ZERO rebuilds!
        live_184 = [v & mask184 for v in q185.values()]
        R_vecs = free184 + [v for pi in unemitted for v in (pairs[pi][3], pairs[pi][4])]
        keep_basis = _intersect_spans(live_184, R_vecs, H_steer)
        protect = anchors_184 + ready_halves + keep_basis
        release_high(protect)

        # Recompute S184 after eviction and steer directly into 1-away (or first unemitted pair)!
        S184 = _lookup(q185, mask184)
        cur_1away = []
        cur_all = []
        for pi in unemitted:
            _, _, _, F184, G184 = pairs[pi]
            hasF = _solve(S184, F184) is not None
            hasG = _solve(S184, G184) is not None
            if hasF and not hasG:
                cur_1away.append(G184); cur_all.append(G184)
            elif hasG and not hasF:
                cur_1away.append(F184); cur_all.append(F184)
            elif not hasF and not hasG:
                cur_all.append(F184); cur_all.append(G184)

        got = None
        if cur_1away:
            got = _steer_call(H_steer, q185, [cur_1away[0]], rng, 2_000_000 if k >= 1 else 16_000_000, n_threads, z0_mask)
            if got is None and len(cur_1away) > 1:
                got = _steer_call(H_steer, q185, cur_1away[: min(4, len(cur_1away))], rng, 8_000_000, n_threads, z0_mask)
            if got is None:
                got = _steer_call(H_steer, q185, cur_1away, rng, 16_000_000, n_threads, z0_mask)
        if got is None:
            got = _steer_call(H_steer, q185, [cur_all[0]], rng, 2_000_000 if k >= 1 else 16_000_000, n_threads, z0_mask)
            if got is None and len(cur_all) > 1:
                got = _steer_call(H_steer, q185, cur_all[: min(6, len(cur_all))], rng, 16_000_000, n_threads, z0_mask)
            if got is None:
                got = _steer_call(H_steer, q185, cur_all, rng, 32_000_000, n_threads, z0_mask)
        assert got is not None, f"Streaming steer failed at k={k}, rem_pairs={len(unemitted)}!"
        create_high(got[0], got[1], got[2])
        n_stream_steers += 1
        try_emit_ready()

    # Step 4: Ensure all 30 pure-high residual vectors (over ALL 185 rows, including a=1472 AND k=0's G_0..G_4!)
    # are spanned by the full history of `base185 + all created A vectors`!
    all_hist_185 = list(base185.values()) + [ev[4] for ev in events if ev[0] == "A"]
    S_hist185 = {}
    for idx_h, v185 in enumerate(all_hist_185):
        _add(S_hist185, v185, 1 << idx_h)

    # Compute exact residuals of all 35 (or 30) output bits after all emitted paired-plane writes!
    # Wait: each emitted event ("P", wG, wF, s_int, y7, z7, F184, G184) actually evaluated:
    #   (val(wG) ^ y_lin(l)) AND (val(wF) ^ z_lin(l))
    # over ALL 185 high rows (including bit 184 = a=1472, where val(wG) and val(wF) have their EXACT 185th bit!)!
    # So let's replay the exact 185-bit values of q185 at the time of each ("P", ...) event!
    q_sim = base185.copy()
    p_replay = []
    for ev in events:
        op = ev[0]
        if op == "A":
            q_sim[ev[1]] = ev[4]
        elif op == "C":
            q_sim[ev[2]] ^= q_sim[ev[1]]
        elif op == "M":
            del q_sim[ev[1]]
        elif op == "P":
            _, wG, wF, s_int, y7, z7, _, _ = ev
            valG_185 = 0
            for w in _bits(wG): valG_185 ^= q_sim[w]
            valF_185 = 0
            for w in _bits(wF): valF_185 ^= q_sim[w]
            p_replay.append((s_int, y7, z7, valG_185, valF_185))

    # Reconstruct full 1473-bit contribution of all P events to each of the 30 active output bits!
    # For row a = 8*h + l (0 <= a < 1473):
    #   bit (l-1) of y7 is y_val (0 if l==0), bit (l-1) of z7 is z_val (0 if l==0).
    res_1473 = [0] * m
    for b in range(m):
        v = 0
        for a in np.flatnonzero(D_active[:, b]):
            v |= 1 << int(a)
        res_1473[b] = v

    for s_int, y7, z7, valG_185, valF_185 in p_replay:
        # Compute 1473-bit product vector p_1473
        # For each h in 0..183: byte at h is ((g_h * 255) ^ (y7<<1)) & ((f_h * 255) ^ (z7<<1))
        # For h = 184 (a = 1472, l = 0): single bit ((valG_185>>184)&1) & ((valF_185>>184)&1)
        y8 = y7 << 1
        z8 = z7 << 1
        c00 = y8 & z8
        c01 = y8 & (z8 ^ 255)
        c10 = (y8 ^ 255) & z8
        c11 = (y8 ^ 255) & (z8 ^ 255)
        p_vec = 0
        for h in range(H_steer):
            gb = (valG_185 >> h) & 1
            fb = (valF_185 >> h) & 1
            byte = (c11 if fb else c10) if gb else (c01 if fb else c00)
            p_vec |= byte << (8 * h)
        if ((valG_185 >> H_steer) & 1) and ((valF_185 >> H_steer) & 1):
            p_vec |= 1 << (8*H_steer)
        for b in _bits(s_int):
            res_1473[b] ^= p_vec

    # Decompose each res_1473[b] into pure-high (185-bit) + pure-low (7-bit)!
    # For k == 0, ALSO append the 5 pure-high sign-gauge outputs G_0..G_4 (target bits 30..34 -> word_j[6])!
    n_out_high = 35 if k == 0 else 30
    high_targets_185 = []
    low_targets_7 = [0] * 30
    for b in range(30):
        r = res_1473[b]
        h185 = 0
        for h in range(H_full):
            if (r >> (8 * h)) & 1:
                h185 |= 1 << h
        # Subtract lifted h185 -> must be pure-low repeated across all 184 banks!
        rem = r
        for h in range(H_steer):
            if (h185 >> h) & 1:
                rem ^= 255 << (8 * h)
        if (h185 >> H_steer) & 1:
            rem ^= 1 << (8*H_steer)
        l_byte = rem & 255
        assert (l_byte & 1) == 0
        for h in range(H_steer):
            assert ((rem >> (8 * h)) & 255) == l_byte, f"Residual not separable at k={k} b={b} h={h}!"
        assert ((rem >> (8*H_steer)) & 1) == 0
        high_targets_185.append(h185)
        low_targets_7[b] = l_byte >> 1
    if k == 0:
        for j in range(J):
            high_targets_185.append(G_high[j])

    # Check if every high_targets_185[b] is already in S_hist185!
    # If bit 184 (a = 1472) is missing from S_hist185, unlock e_{184} in EXACTLY 1 CCX via x in T_k^0, y in q185!
    n_extra_185 = 0
    # Low-rank structured covers can leave more than a singleton missing.
    # Complete the full-history span by independent live ANDs. These are
    # charged to hi, with all witnesses rechecked during schedule replay.
    if H_sub_184<H_steer and not Z_dead_banks:
        while any(_solve(S_hist185,ht) is None for ht in high_targets_185):
            if len(q185)>=cap_emit: release_high(anchors_184)
            wires=[w for w in q185 if w!=128]
            for _ in range(2000):
                a,b=(sum(int(z)<<w for z,w in zip(rng.integers(0,2,len(wires)),wires)) for _ in range(2))
                prod=_mask_value(q185,a)&_mask_value(q185,b)
                if _solve(S_hist185,prod) is not None:continue
                if len(S_hist185)<H_steer and _solve(_span([x&mask184 for x in all_hist_185]),prod&mask184) is not None:
                    continue
                create_high(a,b,prod)
                _add(S_hist185,prod,1<<len(all_hist_185))
                all_hist_185.append(prod)
                n_extra_185+=1
                break
            else:raise ValueError("unable to extend the high span")
    if any(_solve(S_hist185, ht) is None for ht in high_targets_185):
        assert H_full>H_steer
        release_high(anchors_184)
        # Build basis of span(q185) intersect T_k^0 so every (x & y) has (x & y)&mask184 in V_k!
        piv_z = {}
        u_bot = []
        for w in [128] + [ww for ww in q185 if ww != 128]:
            v184 = q185[w] & mask184
            wm = 1 << w
            vz = v184 & z0_mask
            while vz:
                p = vz.bit_length() - 1
                if p in piv_z:
                    pvz, pv184, pwm = piv_z[p]
                    vz ^= pvz; v184 ^= pv184; wm ^= pwm
                else:
                    piv_z[p] = (vz, v184, wm)
                    break
            else:
                u_bot.append(wm)
        all_w = [w for w in q185 if w != 128]
        S_qcur = _lookup(q185)
        found = None
        for _ in range(500):
            # Pick random x in T_k^0 (nonzero) and random y in q185
            wa = 0
            for wm in u_bot:
                if int(rng.integers(0, 2)):
                    wa ^= wm
            if wa == 0:
                continue
            wb = 0
            for w in all_w:
                if int(rng.integers(0, 2)):
                    wb ^= 1 << w
            if wb == 0 or wb == wa:
                continue
            vx = 0
            for w in _bits(wa): vx ^= q185[w]
            vy = 0
            for w in _bits(wb): vy ^= q185[w]
            p185 = vx & vy
            if _solve(S_qcur, p185) is not None:
                continue
            St = S_hist185.copy()
            if _add(St, p185, 0) is None and _solve(St, 1 << H_steer) is not None:
                found = (wa, wb, p185)
                break
        assert found is not None, f"Could not unlock e_184 at k={k}!"
        create_high(found[0], found[1], found[2])
        _add(S_hist185, found[2], 1 << len(all_hist_185))
        all_hist_185.append(found[2])
        n_extra_185 += 1
        for ht in high_targets_185:
            assert _solve(S_hist185, ht) is not None, f"high_target still unsolved after e_184 unlock at k={k}!"

    # Step 5: Exact Terminal Erasure Tower over ALL 185 rows!
    n_term = 0
    end_events = _terminal_185(base185, q185, H_full)
    while end_events is None:
        assert n_term < 12, f"Terminal tower failed after 12 anchors at k={k}!"
        release_high(anchors_184)
        # Build products from live_quad_vecs (which are protected in q185!) to grow S_quad185 monotonically!
        S185_cur = _lookup(q185)
        src_pool = [v for v in live_quad_vecs if v != base185[128] and _solve(S185_cur, v) is not None]
        if len(src_pool) < 2:
            src_pool = [q185[w] for w in base185 if w != 128]
        n_src = len(src_pool)
        best_g = -1; found = None
        for _ in range(200):
            mx = int(rng.integers(1, 1 << min(n_src, 30)))
            my = int(rng.integers(1, 1 << min(n_src, 30)))
            if mx == my: continue
            vx = _mul_basis(mx, src_pool); vy = _mul_basis(my, src_pool)
            p185 = vx & vy
            if _solve(S185_cur, p185) is not None:
                continue
            St = S_quad185.copy()
            g = int(_add(St, p185, 0) is None)
            for u in live_quad_vecs:
                if u != base185[128] and _add(St, p185 & u, 0) is None: g += 1
            if g > best_g:
                wa = _solve(S185_cur, vx); wb = _solve(S185_cur, vy)
                best_g = g; found = (wa, wb, p185)
        assert found is not None
        create_high(found[0], found[1], found[2])
        p185 = found[2]
        anchors_184.append(p185 & mask184)
        _add(S_quad185, p185, 0)
        for u in live_quad_vecs:
            if u != base185[128]: _add(S_quad185, p185 & u, 0)
        live_quad_vecs.append(p185)
        _add(S_hist185, p185, 1 << len(all_hist_185))
        all_hist_185.append(p185)
        n_term += 1
        end_events = _terminal_185(base185, q185, H_full)

    # Solve exact high fanout masks across all_hist_185 (base185 + all A events)
    high_fan = [0] * len(all_hist_185)
    for b in range(n_out_high):
        sol = _solve(S_hist185, high_targets_185[b])
        assert sol is not None
        for idx_h in _bits(sol):
            high_fan[idx_h] |= 1 << b

    # Solve exact low fanout masks across the 7 low monomials {q0, q1, lo0, q2, lo1, lo2, lo3}
    low_fan = [0] * 7
    for b in range(30):
        anf = _solve(S_lo, low_targets_7[b])
        assert anf is not None
        for idx_m in _bits(anf):
            low_fan[idx_m] |= 1 << b


    # V5 validates all high products and measurement repair witnesses.
    sim=base185.copy()
    peak=len(sim)
    for ev in events+end_events:
        op=ev[0]
        if op=='A':
            _,dst,ma,mb,val=ev
            assert dst not in sim and 50<=dst<128
            assert val==(_mask_value(sim,ma)&_mask_value(sim,mb))
            sim[dst]=val
            peak=max(peak,len(sim))
        elif op=='C':
            sim[ev[2]]^=sim[ev[1]]
        elif op=='M':
            val=sim.pop(ev[1])
            for term in ev[2]:
                val^=sim[term[0]] if len(term)==1 else sim[term[0]]&sim[term[1]]
            assert not val
        elif op=='P':
            _,mg,mf,fan,y,z,F,G=ev
            assert (_mask_value(sim,mg)&mask184)==G and (_mask_value(sim,mf)&mask184)==F
            assert y and z and y!=z and fan
        else: assert op=='L_BUILD'
    assert sim==base185 and peak<=cap_emit
    assert len(p_replay)==W_cnt and len(all_hist_185)-n_base==n_high_ccx
    # Residual high and low fanouts must reproduce the recovered truth vectors.
    for b in range(n_out_high):
        rebuilt=0
        for col,mask in zip(all_hist_185,high_fan):
            if (mask>>b)&1: rebuilt^=col
        assert rebuilt==high_targets_185[b]
        if b<30:
            low=0
            for col,mask in zip(lo_tt,low_fan):
                if (mask>>b)&1: low^=col
            assert low==low_targets_7[b]
    return dict(k=k,W=W_cnt,d_target=dt_used,lo=4,hi=n_high_ccx,
                hi_min_exact=hi_min_exact,hi_overhead=n_high_ccx-hi_min_exact,
                H_steer=H_steer,H_full=H_full,peak_basis=peak,capacity=cap_emit,
                extra=n_extra_185,n_term=n_term,ccx=W_cnt+4+n_high_ccx,
                n_stream_steers=n_stream_steers,peak_width=50+peak-n_base,
                truth_replayed=True,phase_witnesses_replayed=True)

def _mask_value(sim, mask):
    val=0
    for bit in _bits(mask): val^=sim[bit]
    return val


def plant_sign_gauge(aw: np.ndarray, edges: np.ndarray, J: int, G_high: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Plant pure-high sign-gauge functions G_0..G_{J-1}(h) (where bit h of G_j is value on high bank h = a>>3)
    into `(angle_words[a, k] >> 6) ^ ((angle_words[a, k] >> 5) & 1) == G_{k%J}(a >> 3)`.
    Returns (aw_new, u_new_all) with exact max|u_new - (+-1)*u_orig| < 1e-14!
    """
    A, m = aw.shape
    w = aw.astype(np.int64).copy()
    v = np.zeros((A, J), dtype=np.int64)
    for a in range(A):
        h = a >> 3
        for j in range(J):
            v[a, j] = (G_high[j] >> h) & 1
    s = np.zeros((A, m + 1), dtype=np.int64)
    for k in reversed(range(m)):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        t = (w[:, k] * (1 - 2 * (s[:, p] ^ s[:, c]))) % 128
        change = (t >> 6) ^ ((t >> 5) & 1) ^ v[:, k % J]
        w[:, k] = t ^ (change << 6)
        s[:, p] ^= change
    assert np.array_equal((w >> 6) ^ ((w >> 5) & 1), v[:, np.arange(m) % J])
    u_orig = dm.reconstruct_u_vectors(aw.astype(np.float64) / 64.0, edges)
    u_new = dm.reconstruct_u_vectors(w.astype(np.float64) / 64.0, edges)
    err = float(np.max(np.abs(u_new - (1 - 2 * s[:, :1]) * u_orig)))
    assert err < 1e-13, f"Sign-gauge decode error {err}!"
    return w, u_new



def complete(D):
    A=len(D)
    if A%8<2: return D
    a=np.arange(A,(A+7)//8*8)
    return np.vstack([D,D[a%8]^D[0]^D[A//8*8]])

def price_file(path,seed=6174,limit=15):
    path=Path(path)
    with np.load(path,allow_pickle=False) as z:
        q=z["angle_words"]; edges=z["tree_edges"]
    H=(len(q)+7)//8
    rng=np.random.default_rng(seed)
    # Live coverage on every nonzero high label. No dead-bank edits are assumed.
    v=np.r_[0,rng.integers(1,32,H-1)]
    gauge=[sum(int((b>>j)&1)<<i for i,b in enumerate(v)) for j in range(5)]
    aw,_=plant_sign_gauge(q,edges,5,gauge)
    out=[]
    for k in range(limit):
        result=compile_batch_61(aw,k,gauge,[],seed=seed,n_threads=1)
        print(k,result,flush=True)
        out.append(result)
    return dict(sha256=digest(path),seed=seed,gauge=gauge,rows=len(q),batches=out,
                total=sum(x['ccx'] for x in out),complete=len(out)==15,
                sign_rewrite=True,dead_bank_search=False,mode="count-only 3+8")

if __name__=="__main__":
    import sys
    from working_set import limit_rss,peak_rss
    limit_rss(330)
    for fn in sys.argv[1:]:
        assert Path(fn).resolve().is_relative_to(Path(__file__).parent.resolve())
        report=price_file(fn)
        print('peak RSS',peak_rss(),flush=True)
        Path(fn).with_suffix('.schedule.json').write_text(json.dumps(report,indent=2,default=int)+'\n')
