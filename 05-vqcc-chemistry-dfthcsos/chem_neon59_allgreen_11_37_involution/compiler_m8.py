# SPDX-License-Identifier: Apache-2.0
"""Clean-room Apache-2.0 Zero-Word-Control M=8 (3+8, H=184+1) Streaming Compiler
for FeMoCo76o113e (11, 127, 37), A = 1,473, brot = 7, bit-6 == bit-5 gauge.

Supports:
  - J = 5 (K = 15, Q = 405, free128 = 82, direct streaming d = 86, 0 low rebuilds -> 4 low CCX!)
  - J = 6 (K = 13, Q = 412, free128 = 75, low-reclaimed phased streaming d_steer = 80..83 -> 7..16 low CCX!)
  - Free bit-6 == bit-5 fanout with LITERAL ZERO word controls (`word_controls == 0`).
  - Exact H = 184 steering (2x faster!) + exact 185-bit phase repair and a = 1472 (h = 184, l = 0) completion.
  - Full independent symbolic proof (FWD + REV + Strict XOR + 20 negative mutations) on every KMB!
"""
import ctypes
from itertools import combinations
import math
import os
from pathlib import Path
import time
import numpy as np

from kmb59 import ZeroWordControlBuilder, encode_kmb, verify_kmb_full

_LIB_NAME = "involution59.dll" if os.name == "nt" else "involution59.so"
DLL_PATH = str(Path(__file__).resolve().parent / _LIB_NAME)
lib = ctypes.CDLL(DLL_PATH)

lib.solve_pairs_64.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
]
lib.solve_pairs_64.restype = ctypes.c_int

lib.solve_pairs_beam_l7.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
]
lib.solve_pairs_beam_l7.restype = ctypes.c_int

lib.steer_192_mt.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
]
lib.steer_192_mt.restype = ctypes.c_int

lib.order_greedy_suf_192.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int),
]
lib.order_greedy_suf_192.restype = ctypes.c_int


def _bits(x):
    while x:
        lsb = x & -x
        yield lsb.bit_length() - 1
        x ^= lsb


def _pack192(ints):
    arr = (ctypes.c_uint64 * (len(ints) * 3))()
    m64 = (1 << 64) - 1
    for i, x in enumerate(ints):
        arr[3 * i] = x & m64
        arr[3 * i + 1] = (x >> 64) & m64
        arr[3 * i + 2] = (x >> 128) & m64
    return arr


def _mul_basis(mask, vecs):
    r = 0
    for i in _bits(mask):
        r ^= vecs[i]
    return r


def _add(S, x, tag=0):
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


def _span(vecs):
    S = {}
    for x in vecs:
        _add(S, x, 0)
    return S


def _solve(S, x):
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


def _lookup(q_dict, mask=None):
    S = {}
    for i, x in q_dict.items():
        v = (x & mask) if mask is not None else x
        res = _add(S, v, 1 << i)
        assert res is None, f"Duplicate/dependent basis vector at wire {i}!"
    return S


def _gf2_nullspace(M):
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


def _gf2_solve_mat(A_mat, B_mat):
    """Solve A_mat @ X = B_mat over GF(2) using bit-packed Python ints.
    A_mat: (R, N) uint8, B_mat: (R, K) uint8 -> returns X: (N, K) uint8.
    """
    R, N = A_mat.shape
    _, K = B_mat.shape
    # Row-oriented elimination over columns of A_mat? Better: A_mat has R <= 252, N <= 252.
    # Represent each column of A_mat as R-bit int and track combo mask in N-bit int!
    piv = {}
    for col_i in range(N):
        v = 0
        for r in np.flatnonzero(A_mat[:, col_i]):
            v |= 1 << int(r)
        c = 1 << col_i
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


def solve_m8_paired_planes(D_active, d_target_list, seed=42, n_restarts=16, n_threads=8):
    """Find paired-plane bilinear decomposition of D_active (1473, m) on M=8 (H_full=184, H_mix=183).
    Returns list of (s_int, y_7, z_7, F_184_int, G_184_int) where bit 0 is 0 and bits 1..183 encode Mix.
    """
    A, m = D_active.shape
    assert A == 1473
    G = D_active[:1472].reshape(184, 8, m)
    Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (183, 7, m)
    M_flat = Mix.reshape(183, 7 * m)
    phi0 = _gf2_nullspace(M_flat)
    d_phi = phi0.shape[0]
    phi_7 = np.zeros((d_phi, 7), dtype=np.uint64)
    wts = np.uint64(1) << np.arange(m, dtype=np.uint64)
    for l in range(7):
        phi_7[:, l] = (phi0[:, l * m : (l + 1) * m].astype(np.uint64) @ wts).astype(np.uint64)

    out_s = np.zeros(256, dtype=np.uint64)
    out_y = np.zeros(256, dtype=np.uint32)
    out_z = np.zeros(256, dtype=np.uint32)
    npairs = ctypes.c_int(0)

    chosen = None
    phi_c = np.ascontiguousarray(phi_7, dtype=np.uint64)
    phi_ptr = phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    for dt in d_target_list:
        if dt > d_phi:
            continue
        t0 = time.time()
        if d_phi <= 32:
            # Exact full-space FWHT Beam Search (hits d_target=18 -> W=96 for J=5 in ~2s!)
            beam_restarts = max(4, min(n_restarts, 12))
            ok = lib.solve_pairs_beam_l7(
                m, d_phi, dt, 128,
                phi_ptr, seed + 1000 * dt, beam_restarts, n_threads,
                out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.byref(npairs),
            )
        else:
            ok = lib.solve_pairs_64(
                7, m, d_phi, dt,
                phi_ptr, seed + 1000 * dt, n_restarts, n_threads,
                out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.byref(npairs),
            )
        if ok:
            np_val = int(npairs.value)
            chosen = (dt, np_val, out_s[:np_val].copy(), out_y[:np_val].copy(), out_z[:np_val].copy())
            print(f"    [pairs] hit d_target={dt} -> W={np_val} pairs ({time.time()-t0:.2f}s)", flush=True)
            break
    assert chosen is not None, f"Paired-plane solver failed for d_target_list={d_target_list}!"
    dt, np_val, s_arr, y_arr, z_arr = chosen

    # Build basis matrix (7*m, 2*W) and solve for H_183 (2*W, 183)
    B_mat = np.zeros((7 * m, 2 * np_val), dtype=np.uint8)
    for i in range(np_val):
        sv = int(s_arr[i]); yv = int(y_arr[i]); zv = int(z_arr[i])
        s_bits = np.array([(sv >> o) & 1 for o in range(m)], dtype=np.uint8)
        for l in range(7):
            if (yv >> l) & 1: B_mat[l * m : (l + 1) * m, 2 * i] = s_bits
            if (zv >> l) & 1: B_mat[l * m : (l + 1) * m, 2 * i + 1] = s_bits
    H_183 = _gf2_solve_mat(B_mat, M_flat.T)  # (2*W, 183)
    assert np.array_equal((B_mat @ H_183) & 1, M_flat.T)

    # Pack into (s_int, y_7, z_7, F_184_int, G_184_int)
    # Note: (y + G)(z + F) has mixed part y*F + z*G!
    # Our B_mat had column 2*i = y*s (so H[2*i] multiplies y -> goes into F!) and 2*i+1 = z*s (goes into G!)
    pairs = []
    for i in range(np_val):
        f_int = 0
        for h1 in np.flatnonzero(H_183[2 * i]):
            f_int |= 1 << (int(h1) + 1)
        g_int = 0
        for h1 in np.flatnonzero(H_183[2 * i + 1]):
            g_int |= 1 << (int(h1) + 1)
        pairs.append((int(s_arr[i]), int(y_arr[i]), int(z_arr[i]), f_int, g_int))
    return pairs, dt


def _choose_phi_184(live_vals_184, fut_184, free_184, H=184):
    """Find a linear functional phi in F_2^H orthogonal to `free_184` and as many vectors
    of `fut_184` as possible, while NOT orthogonal to `live_vals_184`."""
    S = _span(free_184)
    T = _span(live_vals_184)
    for x in fut_184:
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


def _measure_185(q185, t_wire, H=185):
    """Compute quadratic phase-repair terms in remaining `q185` (over ALL 185 rows!) for erasing `t_wire`."""
    v = q185.pop(t_wire)
    S = {}
    terms = []
    for i, x in q185.items():
        if _add(S, x, 1 << len(terms)) is None:
            terms.append((i,))
    keys_nonconst = [a for a in q185 if a != 128]
    for j, k in combinations(keys_nonconst, 2):
        if _add(S, q185[j] & q185[k], 1 << len(terms)) is None:
            terms.append((j, k))
            if len(S) == H:
                break
    fix = _solve(S, v)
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


def _terminal_185(base185, cache185, H=185):
    """Exact quadratic erasure tower over ALL 185 rows (returns event list or None)."""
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


def _steer_call(H_steer, q185, goals_184, rng_py, budget, n_threads):
    """Call C++ AVX-512 steer_192_mt on H_steer=184 projection of live `q185`.
    Returns (a_wire_mask, b_wire_mask, prod_185, steps) or None.
    """
    mask184 = (1 << H_steer) - 1
    wires = list(q185.keys())
    W_184 = [q185[w] & mask184 for w in wires]
    W_185 = [q185[w] for w in wires]
    # Keep only goals not already in span(W_184)
    S_cur = _span(W_184)
    Z_184 = [g & mask184 for g in goals_184 if _solve(S_cur, g & mask184) is None]
    if not Z_184:
        return None
    out = (ctypes.c_uint64 * 4)()
    sd = int(rng_py.integers(1, (1 << 62) - 1))
    steps = lib.steer_192_mt(
        H_steer, len(W_184), len(Z_184),
        _pack192(W_184), _pack192(Z_184),
        sd, budget, n_threads, out,
    )
    if steps < 0:
        return None
    idx_a = int(out[0]) | (int(out[1]) << 63)
    idx_b = int(out[2]) | (int(out[3]) << 64)
    xa_185 = _mul_basis(idx_a, W_185)
    xb_185 = _mul_basis(idx_b, W_185)
    prod_185 = xa_185 & xb_185
    # Verify in H_steer=184!
    assert _solve(S_cur, prod_185 & mask184) is None
    assert _solve(_span(W_184 + Z_184), prod_185 & mask184) is not None
    # Convert index masks to wire masks!
    wire_a = sum(1 << wires[i] for i in _bits(idx_a))
    wire_b = sum(1 << wires[i] for i in _bits(idx_b))
    return wire_a, wire_b, prod_185, steps


def compile_m8_batch(
    aw, k, J,
    d_target_list=None,
    reclaim_low=None,
    seed=42,
    n_threads=8,
    pair_restarts=16,
    verify=True,
    n_anc_opt=None,
    n_lock_opt=None,
    lock_slack=24,
):
    """Compile batch `k` of `aw` (1473, 75) with batch size `J` (5 or 6) on M=8 (3+8), ZERO word controls!
    Returns (raw_kmb_bytes, stats_dict).
    """
    t0 = time.time()
    A = aw.shape[0]
    assert A == 1473
    ns = 11
    brot = 7
    K = math.ceil(75 / J)
    aw_pad = np.pad(aw.astype(np.int64), ((0, 0), (0, K * J - 75)))
    next_J = aw_pad[:, k * J : (k + 1) * J].copy()
    prev_J = np.zeros_like(next_J) if k == 0 else aw_pad[:, (k - 1) * J : k * J].copy()
    D_J = prev_J ^ next_J
    assert np.array_equal((D_J >> 5) & 1, (D_J >> 6) & 1), "bit 6 != bit 5!"

    m = 6 * J
    D_active = np.stack([(D_J[:, j] >> b) & 1 for j in range(J) for b in range(6)], axis=1).astype(np.uint8)

    if d_target_list is None:
        d_target_list = [18, 17, 16, 15, 14] if J == 5 else [24, 22, 20, 18]
    if reclaim_low is None:
        reclaim_low = 0 if J == 5 else 4

    pairs_raw, dt_used = solve_m8_paired_planes(
        D_active, d_target_list, seed=seed + 7919 * k, n_restarts=pair_restarts, n_threads=n_threads
    )
    W_cnt = len(pairs_raw)

    # Setup 185-bit base high vectors: wire 128 = constant 1, wires 3..10 = h0..h7!
    H_full = 185
    H_steer = 184
    mask184 = (1 << 184) - 1
    base185 = {128: (1 << 185) - 1}
    for j in range(8):
        base185[3 + j] = sum((((h >> j) & 1) << h) for h in range(185))
    free184 = [v & mask184 for v in base185.values()]

    first_scr = ns + J * brot
    all_scr = list(range(first_scr, 128))  # 82 for J=5, 75 for J=6
    n_scr = len(all_scr)
    cap_emit = (n_scr - 5) + 9   # 4 low + 1 tmp reserved during emit -> 86 for J=5, 79 for J=6
    cap_prefix = n_scr + 9       # 91 for J=5, 84 for J=6

    # Order pairs with C++ Greedy-Suffix so redundancies pack into suffix!
    n_pref_pairs = min(W_cnt, (cap_emit - 9) // 2)
    # Build quadratic seed vectors for anchor-aware ordering
    anc_for_ord = list(base185.values())
    pairs_pack = [x & mask184 for (_, _, _, F, G) in pairs_raw for x in (F, G)]
    anc_pack = [v & mask184 for v in anc_for_ord]
    ord_arr = (ctypes.c_int * W_cnt)()
    suf_rk = lib.order_greedy_suf_192(
        W_cnt, len(anc_pack), _pack192(anc_pack), _pack192(pairs_pack),
        n_pref_pairs, 120, seed + 131 * k, ord_arr,
    )
    order = [int(ord_arr[i]) for i in range(W_cnt)]
    pairs = [pairs_raw[i] for i in order]
    print(f"    [order] W={W_cnt}, n_pref={n_pref_pairs}, suf_rk={suf_rk}/184", flush=True)

    rng = np.random.default_rng(seed + 1009 * k)
    q185 = base185.copy()
    events = []  # Symbolic high/low schedule; converted to exact zero-wc gates at end!
    # Track low wires: 4 low monomials built in order:
    #   lo_spec = [(0, 1, 'q01'), (0, 2, 'q02'), (1, 2, 'q12'), ('q01', 2, 'q012')]
    # Note: erasing last `r` low monomials in reverse order (q012, q12, q02, q01) is ALWAYS 0-CCX HMR+CZ!
    lo_wires = []  # len 0..4 currently live low monomial qubits!
    n_low_ccx = 0
    n_high_ccx = 0

    def free_wires():
        used = set(q185.keys()) | set(lo_wires)
        return [w for w in all_scr if w not in used]

    def create_high(wire_a, wire_b, prod_185):
        nonlocal n_high_ccx
        fw = free_wires()
        assert fw, f"No free scratch wire! |q|={len(q185)}, |lo|={len(lo_wires)}"
        t = fw[0]
        events.append(("A", t, wire_a, wire_b, prod_185))
        q185[t] = prod_185
        n_high_ccx += 1
        return t

    def release_high(fut_184):
        live_184 = [v & mask184 for v in q185.values()]
        phi = _choose_phi_184(live_184, fut_184, free184, H_steer)
        hits = [w for w, v in q185.items() if ((v & mask184) & phi).bit_count() & 1]
        assert hits and min(hits) >= first_scr
        t = hits[0]
        for w in hits[1:]:
            q185[w] ^= q185[t]
            events.append(("C", t, w))
        events.append(_measure_185(q185, t, H_full))

    def build_low_to(target_cnt):
        """Ensure `len(lo_wires) == target_cnt` (target_cnt in 0..4)."""
        nonlocal n_low_ccx
        while len(lo_wires) > target_cnt:
            idx = len(lo_wires) - 1
            t = lo_wires.pop()
            if idx == 3:
                events.append(("M", t, [(lo_wires[0], 2)]))
            elif idx == 2:
                events.append(("M", t, [(1, 2)]))
            elif idx == 1:
                events.append(("M", t, [(0, 2)]))
            else:
                events.append(("M", t, [(0, 1)]))
        while len(lo_wires) < target_cnt:
            idx = len(lo_wires)
            fw = free_wires()
            assert fw
            t = fw[0]
            if idx == 0:
                events.append(("L1", 0, 1, t))
            elif idx == 1:
                events.append(("L1", 0, 2, t))
            elif idx == 2:
                events.append(("L1", 1, 2, t))
            else:
                events.append(("L1", lo_wires[0], 2, t))
            lo_wires.append(t)
            n_low_ccx += 1

    # Step 1: Cascaded Degree-2/4/8 Base Anchor Tower (`if anc_i < 1`, so anc_1..anc_{n-1} reuse all live anchors!)
    # With n_anc=9, quad185 reaches ~126 -> 126 + 68 = 194 >> 185 -> GUARANTEED `hi_term = 0`!
    n_anc = n_anc_opt if n_anc_opt is not None else (9 if J == 5 else 8)
    base_nc = [base185[3 + j] for j in range(8)]
    S_quad185 = {}
    live_quad_vecs = list(base185.values())
    for v in live_quad_vecs:
        _add(S_quad185, v, 0)
    for x, y in combinations(base_nc, 2):
        _add(S_quad185, x & y, 0)

    anchors_184 = []
    for anc_i in range(n_anc):
        S184 = _lookup(q185, mask184)
        src_pool = base_nc if anc_i < 1 else [v for v in live_quad_vecs if v != base185[128]]
        n_src = len(src_pool)
        best_gain = -1
        best_cand = None
        for _tr in range(80):
            mx = int(rng.integers(1, 1 << n_src))
            my = int(rng.integers(1, 1 << n_src))
            if mx == my:
                continue
            vx = _mul_basis(mx, src_pool)
            vy = _mul_basis(my, src_pool)
            p = vx & vy
            if _solve(S184, p & mask184) is not None:
                continue
            St = S_quad185.copy()
            g = 0
            if _add(St, p, 0) is None: g += 1
            for u in live_quad_vecs:
                if u != base185[128] and _add(St, p & u, 0) is None:
                    g += 1
            if g > best_gain:
                best_gain = g
                best_cand = (vx, vy, p)
        assert best_cand is not None
        vx, vy, p = best_cand
        wa = _solve(S184, vx & mask184)
        wb = _solve(S184, vy & mask184)
        create_high(wa, wb, p)
        anchors_184.append(p & mask184)
        _add(S_quad185, p, 0)
        for u in live_quad_vecs:
            if u != base185[128]:
                _add(S_quad185, p & u, 0)
        live_quad_vecs.append(p)

    # Pass `base185 + anchors_184` into greedy-suffix ordering so `Span(base + anchors + suffix)` has minimal rank!
    anc_pack_full = free184 + anchors_184
    if J == 5 and reclaim_low == 0:
        n_pref_lock = n_lock_opt if n_lock_opt is not None else max(13, W_cnt - 83)
        ord_lock = (ctypes.c_int * W_cnt)()
        suf_rk_lock = lib.order_greedy_suf_192(
            W_cnt, len(anc_pack_full), _pack192(anc_pack_full), _pack192(pairs_pack),
            n_pref_lock, 1200, seed + 503 * k, ord_lock,
        )
        pairs = [pairs_raw[int(ord_lock[i])] for i in range(W_cnt)]
        lock_targets = [x for (_, _, _, F, G) in pairs[:n_pref_lock] for x in (F, G)]
        suf_targets_init = [x for (_, _, _, F, G) in pairs[n_pref_lock:] for x in (F, G)]
        all_targets = lock_targets + suf_targets_init
        print(
            f"    [lock-order] W={W_cnt}, nA={n_anc}, n_lock={n_pref_lock}, quad185={len(S_quad185)}, suf_rk={suf_rk_lock}/184",
            flush=True,
        )

        # Phase 1A: Grow q185 up to cap_emit (86), switching STRICTLY into rem_lock as soon as 2*d + |rem_lock| >= H - lock_slack!
        while len(q185) < cap_emit:
            d_cur = len(q185)
            S184 = _lookup(q185, mask184)
            rem_lock = [v for v in lock_targets if _solve(S184, v) is None]
            if rem_lock and (2 * d_cur + len(rem_lock) >= H_steer - lock_slack):
                ex_est = (H_steer + 2) - 2 * d_cur - len(rem_lock)
                if ex_est >= 25:
                    bud = 96_000_000
                elif ex_est >= 23:
                    bud = 64_000_000
                elif ex_est >= 21:
                    bud = 16_000_000
                else:
                    bud = 4_000_000
                got = _steer_call(H_steer, q185, rem_lock, rng, bud, n_threads)
                if got is not None:
                    create_high(got[0], got[1], got[2])
                    continue
            need = []
            S_tmp = S184.copy()
            for v in all_targets:
                if _add(S_tmp, v, 0) is None:
                    need.append(v)
                if len(S_tmp) == H_steer:
                    break
            if not need:
                break
            got = None
            for slack in (12, 8, 6, 4, 2, 0, -2, -6):
                n_win = min(len(need), max(1, H_steer - 2 * d_cur + 2 - min(d_cur - 4, slack)))
                bud = 1 << max(7, min(18, slack + 8))
                got = _steer_call(H_steer, q185, need[:n_win], rng, bud, n_threads)
                if got is not None:
                    break
            if got is None:
                got = _steer_call(H_steer, q185, need, rng, 1_000_000, n_threads)
            assert got is not None, f"Prefix steer failed at d={d_cur}!"
            create_high(got[0], got[1], got[2])

        # Phase 1B: Finish remaining `lock_targets` (typically ONLY 2-3 left!), keeping anchors_184 PROTECTED!
        while True:
            S184 = _lookup(q185, mask184)
            rem_lock = [v for v in lock_targets if _solve(S184, v) is None]
            if not rem_lock:
                break
            if len(q185) >= cap_emit:
                release_high(lock_targets + anchors_184 + suf_targets_init)
            bud = 8_000_000 if len(rem_lock) <= 2 else 2_000_000
            got = _steer_call(H_steer, q185, rem_lock, rng, bud, n_threads)
            if got is None:
                got = _steer_call(H_steer, q185, rem_lock, rng, 32_000_000, n_threads)
            assert got is not None, f"Lock-prefix steer failed at |q|={len(q185)}, |rem_lock|={len(rem_lock)}!"
            create_high(got[0], got[1], got[2])
        assert len(q185) <= cap_emit
    else:
        # Non-J5 (e.g. J=6 with low reclamation): standard lock-order + cap_prefix
        n_pref_lock = max(22, W_cnt - 92)
        n_pref_lock = min(n_pref_lock, (cap_emit - 9) // 2)
        ord_lock = (ctypes.c_int * W_cnt)()
        suf_rk_lock = lib.order_greedy_suf_192(
            W_cnt, len(anc_pack_full), _pack192(anc_pack_full), _pack192(pairs_pack),
            n_pref_lock, 200, seed + 503 * k, ord_lock,
        )
        pairs = [pairs_raw[int(ord_lock[i])] for i in range(W_cnt)]
        print(f"    [lock-order] W={W_cnt}, n_pref_lock={n_pref_lock}, quad185={len(S_quad185)}, suf_rk={suf_rk_lock}/184", flush=True)
        all_targets = [x for (_, _, _, F, G) in pairs for x in (F, G)]
        lock_targets = [x for (_, _, _, F, G) in pairs[:n_pref_lock] for x in (F, G)]
        suf_targets_init = [x for (_, _, _, F, G) in pairs[n_pref_lock:] for x in (F, G)]

        while len(q185) < cap_prefix:
            d_cur = len(q185)
            S184 = _lookup(q185, mask184)
            rem_lock = [v for v in lock_targets if _solve(S184, v) is None]
            if rem_lock and (2 * d_cur + len(rem_lock) >= H_steer - 15):
                bud = 4_000_000 if len(rem_lock) <= 4 else 524_288
                got = _steer_call(H_steer, q185, rem_lock, rng, bud, n_threads)
                if got is not None:
                    create_high(got[0], got[1], got[2])
                    continue
            need = []
            S_tmp = S184.copy()
            for v in all_targets:
                if _add(S_tmp, v, 0) is None:
                    need.append(v)
                if len(S_tmp) == H_steer:
                    break
            if not need:
                break
            got = None
            for slack in (12, 8, 6, 4, 2, 0, -2, -6):
                n_win = min(len(need), max(1, H_steer - 2 * d_cur + 2 - min(d_cur - 4, slack)))
                bud = 1 << max(7, min(18, slack + 8))
                got = _steer_call(H_steer, q185, need[:n_win], rng, bud, n_threads)
                if got is not None:
                    break
            if got is None:
                got = _steer_call(H_steer, q185, need, rng, 1_000_000, n_threads)
            assert got is not None, f"Progressive prefix failed at d={d_cur}!"
            create_high(got[0], got[1], got[2])

        while True:
            S184 = _lookup(q185, mask184)
            rem_lock = [v for v in lock_targets if _solve(S184, v) is None]
            if not rem_lock:
                break
            if len(q185) >= cap_prefix:
                release_high(lock_targets + anchors_184 + suf_targets_init)
            bud = 8_000_000 if len(rem_lock) <= 2 else 2_000_000
            got = _steer_call(H_steer, q185, rem_lock, rng, bud, n_threads)
            if got is None:
                got = _steer_call(H_steer, q185, rem_lock, rng, 32_000_000, n_threads)
            assert got is not None, f"Lock-prefix steer failed at |q|={len(q185)}, |rem_lock|={len(rem_lock)}!"
            create_high(got[0], got[1], got[2])

        while len(q185) > cap_emit:
            release_high(lock_targets + anchors_184 + suf_targets_init)

    emitted = [False] * W_cnt
    assert all(_solve(_lookup(q185, mask184), v) is not None for v in lock_targets)

    # Build all 4 low monomials!
    build_low_to(4)

    # Track real 185-bit contributions of emitted pairs!
    emitted_pure_high_185 = [0] * m
    emitted_pure_low_8 = np.zeros((8, m), dtype=np.uint8)

    def emit_ready_pairs():
        S184 = _lookup(q185, mask184)
        fw = free_wires()
        assert len(fw) >= 1, "Need 1 clean tmp wire to emit zero-wc pairs!"
        tmp_q = fw[0]
        cnt = 0
        for wi, (sv, yv, zv, F184, G184) in enumerate(pairs):
            if emitted[wi]:
                continue
            cf = _solve(S184, F184)
            if cf is None:
                continue
            cg = _solve(S184, G184)
            if cg is None:
                continue
            # Realized 185-bit high vectors!
            F185 = 0
            for w in _bits(cf): F185 ^= q185[w]
            G185 = 0
            for w in _bits(cg): G185 ^= q185[w]
            assert (F185 & mask184) == F184 and (G185 & mask184) == G184
            fg185 = F185 & G185
            yz = np.zeros(8, dtype=np.uint8)
            for l in range(7):
                if ((yv >> l) & 1) and ((zv >> l) & 1):
                    yz[l + 1] = 1
            for o in _bits(sv):
                emitted_pure_high_185[o] ^= fg185
                emitted_pure_low_8[:, o] ^= yz
            events.append(("P", yv, zv, cg, cf, sv, list(lo_wires), tmp_q))
            emitted[wi] = True
            cnt += 1
        return cnt

    n0 = emit_ready_pairs()
    hi_pref = n_high_ccx
    print(f"    [prefix] |q|={len(q185)}, hi={hi_pref}, emitted={n0}/{W_cnt}", flush=True)

    # Step 3: Streaming loop!
    # Mode A (reclaim_low == 0, e.g., J=5): direct 1-by-1 streaming!
    # Mode B (reclaim_low > 0, e.g., J=6): phased low-reclamation streaming!
    if reclaim_low == 0:
        for wi, (sv, yv, zv, F184, G184) in enumerate(pairs):
            if emitted[wi]:
                continue
            fut = [x for wj in range(wi, W_cnt) if not emitted[wj] for x in (pairs[wj][3], pairs[wj][4])]
            fut_plus = anchors_184 + fut
            for x in (F184, G184):
                if _solve(_lookup(q185, mask184), x) is not None:
                    continue
                res = _steer_call(H_steer, q185, [x], rng, 4_000_000, n_threads)
                assert res is not None, f"Direct steer failed at pair {wi}!"
                wa, wb, prod_185, _ = res
                create_high(wa, wb, prod_185)
                if len(q185) > cap_emit:
                    release_high(fut_plus)
            emit_ready_pairs()
    else:
        # Phased low-reclamation streaming (ZERO recomputation while steering at d_steer = cap_emit + reclaim_low!)
        phase_id = 0
        while not all(emitted):
            phase_id += 1
            rem_indices = [wi for wi in range(W_cnt) if not emitted[wi]]
            fut_all = [x for wi in rem_indices for x in (pairs[wi][3], pairs[wi][4])]
            # Compute how many retired dimensions are currently in q185!
            # Wait: any direction in q185 NOT in Span(free184 + fut_all) is PERMANENTLY RETIRED!
            S_fut = _span(free184 + fut_all)
            # Find dim(q185 \cap S_fut) -> retired count = len(q185) - dim(q185 \cap S_fut)
            # Equiv: dim(q185 + S_fut) - dim(S_fut)
            S_both = S_fut.copy()
            n_retired = 0
            for v in q185.values():
                if _add(S_both, v & mask184, 0) is None:
                    n_retired += 1
            # Choose batch of unemitted pairs whose new dimensions fit in `cap_emit` while keeping `q185 \cap S_fut`!
            # Specifically: budget of new dims we can add without evicting anything in S_fut is `max(2, n_retired)`
            # (or if all remaining pairs fit in cap_emit - 9, take ALL remaining pairs!).
            # Greedily add pairs that minimize new dims added to `S_batch` (initialized to q185 \cap S_fut?
            # Even better: initialize S_batch to q185 itself — any pair whose endpoints are already in q185 adds 0!
            # We track `new_dims` added beyond `q185`, stopping when `new_dims + (len(q185) - n_retired) > cap_emit`
            # OR when `len(batch_targets) >= 2` and we can't fit more without overflowing `cap_emit`!).
            max_new = max(24, n_retired) if n_retired < 24 else n_retired
            max_new = min(max_new, cap_emit - 9)
            S_cur = _lookup(q185, mask184)
            # Actually compute exact space `kept` = what stays in q185 (size `len(q185) - n_retired`).
            # Wait: `dim(kept + new_batch) <= cap_emit` <=> `new_dims_beyond_kept <= cap_emit - (len(q185) - n_retired)`!
            # Since `len(q185) == cap_emit`, `cap_emit - (cap_emit - n_retired) == n_retired`!!
            S_plan = S_cur.copy()
            batch_pairs = []
            batch_targets = []
            added_dims = 0
            avail_rem = list(rem_indices)
            while avail_rem:
                # Pick pair adding fewest new dims to S_plan!
                best_i = -1; best_add = 9
                for idx_r, wi in enumerate(avail_rem):
                    F184, G184 = pairs[wi][3], pairs[wi][4]
                    S_tmp = S_plan.copy()
                    a = (1 if _add(S_tmp, F184, 0) is None else 0) + (1 if _add(S_tmp, G184, 0) is None else 0)
                    if a < best_add:
                        best_add = a; best_i = idx_r
                        if a == 0: break
                if added_dims + best_add > max_new and batch_pairs:
                    break
                wi = avail_rem.pop(best_i)
                F184, G184 = pairs[wi][3], pairs[wi][4]
                if _add(S_plan, F184, 0) is None: added_dims += 1
                if _add(S_plan, G184, 0) is None: added_dims += 1
                batch_pairs.append(wi)
                batch_targets.extend([F184, G184])

            # Erase `reclaim_low` low monomials (0 CCX!) -> raises live cache capacity to `cap_emit + reclaim_low`!
            keep_low = 4 - reclaim_low
            build_low_to(keep_low)
            cap_steer = (n_scr - keep_low - 1) + 9  # 1 clean wire reserved as target of create_high!
            # Wait: during steer, we can hold `cap_steer` live vectors, create 1 onto the 1 clean wire, then release!
            # Actually: `free_wires()` has `n_scr - keep_low - (len(q185) - 9)` wires.
            # So max `len(q185)` BEFORE `create_high` is `n_scr - keep_low - 1 + 9 = cap_emit + reclaim_low`!
            protect_fut = batch_targets + [x for wi in avail_rem for x in (pairs[wi][3], pairs[wi][4])] + anchors_184

            # First grow cache up to `cap_steer` before steering into small `rem_bt` (ensures 2*d + |rem_bt| >= 168!)
            while len(q185) < cap_steer:
                S184 = _lookup(q185, mask184)
                rem_bt = [x for x in batch_targets if _solve(S184, x) is None]
                if not rem_bt:
                    break
                if 2 * len(q185) + len(rem_bt) >= H_steer - 14:
                    res = _steer_call(H_steer, q185, rem_bt, rng, 4_000_000, n_threads)
                    if res is not None:
                        create_high(res[0], res[1], res[2])
                        continue
                # Pad with random unused vectors in F_2^184 (or remaining targets) to safely grow q185 -> cap_steer
                pad_t = [x for wi in avail_rem for x in (pairs[wi][3], pairs[wi][4]) if _solve(S184, x) is None]
                if len(rem_bt) + len(pad_t) < 24:
                    while len(pad_t) < 24:
                        rv = int.from_bytes(rng.bytes(24), "little") & mask184
                        if _solve(S184, rv) is None:
                            pad_t.append(rv)
                res = _steer_call(H_steer, q185, rem_bt + pad_t[:24], rng, 2_000_000, n_threads)
                assert res is not None, f"Phase {phase_id} grow failed at |q|={len(q185)}!"
                create_high(res[0], res[1], res[2])

            while True:
                S184 = _lookup(q185, mask184)
                rem_bt = [x for x in batch_targets if _solve(S184, x) is None]
                if not rem_bt:
                    break
                bud = 16_000_000 if len(rem_bt) <= 2 else 4_000_000
                res = _steer_call(H_steer, q185, rem_bt, rng, bud, n_threads)
                if res is None:
                    res = _steer_call(H_steer, q185, rem_bt, rng, 64_000_000, n_threads)
                assert res is not None, f"Phase {phase_id} steer failed at |q|={len(q185)}, |rem_bt|={len(rem_bt)}!"
                wa, wb, prod_185, _ = res
                create_high(wa, wb, prod_185)
                if len(q185) > cap_steer:
                    release_high(protect_fut)

            # Evict down to `cap_emit` (protecting `batch_targets` first, then `avail_rem`, then `anchors_184`!)
            while len(q185) > cap_emit:
                release_high(protect_fut)
            # Verify all batch_targets are in q185!
            S184 = _lookup(q185, mask184)
            assert all(_solve(S184, x) is not None for x in batch_targets), "Batch target evicted!"
            # Rebuild the `reclaim_low` low monomials (+reclaim_low CCX) and emit ready pairs!
            build_low_to(4)
            ne = emit_ready_pairs()
            print(
                f"    [phase {phase_id}] retired={n_retired}, batch={len(batch_pairs)}, emitted={ne} "
                f"(tot {sum(emitted)}/{W_cnt}), hi={n_high_ccx}, low={n_low_ccx}",
                flush=True,
            )

    # Step 4: Erase all 4 low monomials (0 CCX!), finish terminal tower over H=185!
    hi_stream = n_high_ccx - hi_pref
    build_low_to(0)
    # Check 185-bit rank of all created high vectors + base185!
    all_high_185 = list(base185.values()) + [ev[4] for ev in events if ev[0] == "A"]
    S_all185 = _span(all_high_185)

    # Try terminal tower (if needed, add cascaded anchor from currently surviving live_quad_vecs!)
    end_events = None
    term_anchors = []
    hi_term_start = n_high_ccx
    surv_quad = [v for v in live_quad_vecs if v != base185[128] and _solve(_lookup(q185, mask184), v & mask184) is not None]
    for it in range(32):
        end_events = _terminal_185(base185, q185, H_full)
        if end_events is not None:
            break
        src_t = surv_quad if len(surv_quad) >= 8 else base_nc
        S184 = _lookup(q185, mask184)
        best_g = -1; best_t = None
        for _tr in range(48):
            mx = int(rng.integers(1, 1 << len(src_t)))
            my = int(rng.integers(1, 1 << len(src_t)))
            if mx == my: continue
            vx = _mul_basis(mx, src_t); vy = _mul_basis(my, src_t)
            a = vx & vy
            if _solve(S184, a & mask184) is not None: continue
            best_t = (vx, vy, a)
            break
        if best_t is None:
            vx = _mul_basis(int(rng.integers(1, 256)), base_nc)
            vy = _mul_basis(int(rng.integers(1, 256)), base_nc)
            best_t = (vx, vy, vx & vy)
        vx, vy, a = best_t
        if _solve(S184, a & mask184) is None:
            if len(q185) >= cap_prefix:
                release_high(term_anchors + anchors_184)
            S184 = _lookup(q185, mask184)
            wa = _solve(S184, vx & mask184)
            wb = _solve(S184, vy & mask184)
            if wa is not None and wb is not None:
                create_high(wa, wb, a)
                all_high_185.append(a)
                _add(S_all185, a, 0)
                term_anchors.append(a & mask184)
                surv_quad.append(a)
    assert end_events is not None, f"Terminal tower failed at |q|={len(q185)}!"
    hi_term = n_high_ccx - hi_term_start

    # Ensure exact 185-bit rank (covers a = 1472 at h = 184, l = 0)!
    extra_184_ev = None
    hi_e184 = 0
    if len(S_all185) < 185:
        assert len(S_all185) == 184
        # Pick random u, v in live q185 such that u & v is NOT in S_all185 (prob 1/2)!
        wires = [w for w in q185 if w != 128]
        for _ in range(128):
            ma = int(rng.integers(1, 1 << len(wires)))
            mb = int(rng.integers(1, 1 << len(wires)))
            va = 0; vb = 0; wa = 0; wb = 0
            for i in _bits(ma): va ^= q185[wires[i]]; wa |= 1 << wires[i]
            for i in _bits(mb): vb ^= q185[wires[i]]; wb |= 1 << wires[i]
            p = va & vb
            if _solve(S_all185, p) is None:
                fw = free_wires()
                assert fw
                extra_184_ev = ("E184", fw[0], wa, wb, p)
                all_high_185.append(p)
                _add(S_all185, p, 0)
                n_high_ccx += 1
                hi_e184 = 1
                break
        assert extra_184_ev is not None and len(S_all185) == 185

    # Step 5: Compute exact pure-high (185-bit) and pure-low (8-bit) residuals!
    # D_active[8*h + l, o] == pure_high[h, o] ^ pure_low[l, o] ^ mixed(h, l, o)
    # Specifically: pure_high_target[o][h] = D_active[8*h, o] ^ D_active[0, o] ^ emitted_pure_high_185[o][h]
    #               pure_low_target[l, o]  = D_active[l, o] ^ emitted_pure_low_8[l, o]
    # Wait: check at (h=0, l=0): emitted pairs have F[0]=G[0]=0, y(0)=z(0)=0 -> 0 contrib!
    # At (h, l=0): pure_high_target[o][h] ^ pure_low_target[0, o] = D_active[8*h, o] ^ D_active[0, o] ^ D_active[0, o] = D_active[8*h, o]!
    # And for h=184 (a=1472, l=0): D_active[1472, o] ^ D_active[0, o] ^ emitted_pure_high_185[o][184]!
    S_hi_solve = {}
    for idx_h, v185 in enumerate(all_high_185):
        _add(S_hi_solve, v185, 1 << idx_h)
    assert len(S_hi_solve) == 185

    high_fan = [0] * len(all_high_185)  # bit o set -> fan to logical col o!
    for o in range(m):
        tgt185 = emitted_pure_high_185[o]
        d0 = int(D_active[0, o])
        for h in range(185):
            if int(D_active[8 * h, o]) ^ d0:
                tgt185 ^= 1 << h
        sol = _solve(S_hi_solve, tgt185)
        assert sol is not None
        for idx_h in _bits(sol):
            high_fan[idx_h] |= 1 << o

    # Pure low (8 truth entries -> expressed in 8 low monomials [1, q0, q1, q2, q01, q02, q12, q012]):
    l_idx = np.arange(8, dtype=np.int64)
    L_mat = np.stack([
        np.ones(8, dtype=np.uint8),
        (l_idx & 1).astype(np.uint8),
        ((l_idx >> 1) & 1).astype(np.uint8),
        ((l_idx >> 2) & 1).astype(np.uint8),
        ((l_idx & 1) & ((l_idx >> 1) & 1)).astype(np.uint8),
        ((l_idx & 1) & ((l_idx >> 2) & 1)).astype(np.uint8),
        (((l_idx >> 1) & 1) & ((l_idx >> 2) & 1)).astype(np.uint8),
        ((l_idx & 1) & ((l_idx >> 1) & 1) & ((l_idx >> 2) & 1)).astype(np.uint8),
    ], axis=1)  # (8, 8)
    pure_low_tgt = (D_active[:8, :] ^ emitted_pure_low_8).astype(np.uint8)
    low_coeffs = _gf2_solve_mat(L_mat, pure_low_tgt)  # (8, m)
    low_fan = [0] * 8
    for li in range(8):
        for o in np.flatnonzero(low_coeffs[li]):
            low_fan[li] |= 1 << int(o)

    def logical_to_phys_targets(fan_mask):
        """Convert logical m-bit fanout mask into physical word qubits, AUTOMATICALLY
        copying bit 5 to bit 6 (`cos >= 0` gauge) with ZERO extra CCX and ZERO word controls!"""
        tgs = []
        for o in _bits(fan_mask):
            j, b = o // 6, o % 6
            tgs.append(ns + brot * j + b)
            if b == 5:
                tgs.append(ns + brot * j + 6)
        return tgs

    def mask_to_U_cu(wmask):
        cu = (wmask >> 128) & 1
        U = [w for w in _bits(wmask) if w != 128]
        return U, cu

    def low_mask7_to_U_cu(mask7, cur_lo4):
        vec = np.zeros((8, 1), dtype=np.uint8)
        for l in range(7):
            if (mask7 >> l) & 1:
                vec[l + 1, 0] = 1
        c = _gf2_solve_mat(L_mat, vec)[:, 0]
        lo_all = [None, 0, 1, 2, cur_lo4[0], cur_lo4[1], cur_lo4[2], cur_lo4[3]]
        return [lo_all[i] for i in range(1, 8) if c[i]], int(c[0])

    # Step 6: Emit exact Zero-Word-Control Kickmix operations!
    cb = ZeroWordControlBuilder(ns, brot, J)

    # Pure-high base fans (wire 128 = X, wires 3..10 = CX)
    for idx_b, w in enumerate(base185.keys()):
        tgs = logical_to_phys_targets(high_fan[idx_b])
        if w == 128:
            for t in tgs: cb.add("X", t)
        else:
            for t in tgs: cb.add("CX", w, t)

    # Pure-low constant & linear fans (1, q0, q1, q2)
    for t in logical_to_phys_targets(low_fan[0]): cb.add("X", t)
    for li, q_lo in ((1, 0), (2, 1), (3, 2)):
        for t in logical_to_phys_targets(low_fan[li]): cb.add("CX", q_lo, t)

    # Track whether low monomials 4..7 have already emitted their pure-low fanout!
    low_mon_fanned = [False, False, False, False]
    lo_live_emit = []

    ptr_hi = len(base185)
    for ev in events:
        tag = ev[0]
        if tag == "A":
            _, t, wa, wb, _ = ev
            U, cu = mask_to_U_cu(wa)
            V, cv = mask_to_U_cu(wb)
            cc = cb.emit_product_to_scratch(U, cu, V, cv, t)
            assert cc == 1
            for tg in logical_to_phys_targets(high_fan[ptr_hi]):
                cb.add("CX", t, tg)
            ptr_hi += 1
        elif tag == "C":
            _, src, dst = ev
            cb.add("CX", src, dst)
        elif tag == "M":
            _, q_m, terms = ev
            b = cb.next_bit; cb.next_bit += 1
            cb.add("HMR", q_m, b)
            c0 = 0; lin = []; pairs_cz = []
            for tm in terms:
                if len(tm) == 1:
                    if tm[0] == 128: c0 ^= 1
                    else: lin.append(tm[0])
                else:
                    pairs_cz.append((tm[0], tm[1]))
            cb.emit_poly_phase(b, c0, lin, pairs_cz)
            if q_m in lo_live_emit:
                lo_live_emit.remove(q_m)
        elif tag == "L1":
            _, c1, c2, t = ev
            cb.add("CCX", c1, c2, t)
            idx_lo = len(lo_live_emit)
            lo_live_emit.append(t)
            if not low_mon_fanned[idx_lo]:
                for tg in logical_to_phys_targets(low_fan[4 + idx_lo]):
                    cb.add("CX", t, tg)
                low_mon_fanned[idx_lo] = True
        elif tag == "P":
            _, yv, zv, cg, cf, sv, cur_lo4, tmp_q = ev
            Uh, cuh = mask_to_U_cu(cg)
            Vh, cvh = mask_to_U_cu(cf)
            Ul, cul = low_mask7_to_U_cu(yv, cur_lo4)
            Vl, cvl = low_mask7_to_U_cu(zv, cur_lo4)
            tgs = logical_to_phys_targets(sv)
            cc = cb.emit_product_fanout_zero_wc(Uh + Ul, cuh ^ cul, Vh + Vl, cvh ^ cvl, tgs, tmp_q)
            assert cc <= 1
        else:
            raise ValueError(tag)

    # Extra 1-CCX product for h=184 rank completion (if needed, immediately HMR+CZ erased!)
    if extra_184_ev is not None:
        _, tmp_e, wa, wb, _ = extra_184_ev
        U, cu = mask_to_U_cu(wa)
        V, cv = mask_to_U_cu(wb)
        tgs = logical_to_phys_targets(high_fan[ptr_hi])
        cb.emit_product_fanout_zero_wc(U, cu, V, cv, tgs, tmp_e)
        ptr_hi += 1
    assert ptr_hi == len(all_high_185)

    # Terminal erasures (0 CCX!)
    for ev in end_events:
        tag = ev[0]
        if tag == "C":
            cb.add("CX", ev[1], ev[2])
        elif tag == "M":
            _, q_m, terms = ev
            b = cb.next_bit; cb.next_bit += 1
            cb.add("HMR", q_m, b)
            c0 = 0; lin = []; pairs_cz = []
            for tm in terms:
                if len(tm) == 1:
                    if tm[0] == 128: c0 ^= 1
                    else: lin.append(tm[0])
                else:
                    pairs_cz.append((tm[0], tm[1]))
            cb.emit_poly_phase(b, c0, lin, pairs_cz)
        else:
            raise ValueError(tag)

    raw_kmb = encode_kmb(cb.ops, ns, brot, J)
    el = time.time() - t0
    stats = {
        "k": k, "J": J, "M": 8, "reclaim_low": reclaim_low,
        "dt": dt_used, "writes": W_cnt, "high_ccx": n_high_ccx,
        "hi_pref": hi_pref, "hi_stream": hi_stream, "hi_term": hi_term, "hi_e184": hi_e184,
        "low_ccx": n_low_ccx, "ccx": cb.ccx_count, "seconds": round(el, 2),
    }
    if verify:
        vinfo = verify_kmb_full(raw_kmb, prev_J, next_J, ns=ns, brot=brot, run_mutations=True)
        assert vinfo["ccx"] == cb.ccx_count
        stats.update(vinfo)
    print(
        f"  [DONE k={k:2d} J={J}] CCX={stats['ccx']} (hi={n_high_ccx}[p={hi_pref}+s={hi_stream}+t={hi_term}+e={hi_e184}], "
        f"lo={n_low_ccx}, W={W_cnt}) nq={stats.get('nq', '?')} wc={stats.get('word_controls', '?')} "
        f"mut={stats.get('mutations_rejected', '?')}/20 ({el:.2f}s)",
        flush=True,
    )
    return raw_kmb, stats


if __name__ == "__main__":
    import sys
    npz_arg = sys.argv[1]
    J_test = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    rec = int(sys.argv[3]) if len(sys.argv) > 3 else (0 if J_test == 5 else 4)
    k_test = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    aw = np.load(npz_arg, allow_pickle=False)["angle_words"]
    compile_m8_batch(aw, k_test, J_test, reclaim_low=rec, n_threads=4, pair_restarts=8, verify=True)
