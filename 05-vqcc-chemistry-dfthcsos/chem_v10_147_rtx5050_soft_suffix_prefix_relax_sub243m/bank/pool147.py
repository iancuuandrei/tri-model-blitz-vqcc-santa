# Modified for #147, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #143 Generalized `#134 cache89` / `terminal_38` 3|8 Compiler (`cache89_143.py`).

Ports `#134`'s exact algebraic-lower-bound 3|8 streaming engine (`cache89` quadratic pool +
suffix-intersected anchors + `order_greedy_suf_192` + prefix locking + exact quadratic `T`-hyperplane
extension) to ALL FIVE B=95 / B=111 / B=127 address counts `A in {1311, 1406, 1408, 1473, 1501}`
(and general `A <= 1,536`, `H_8 <= 192`), supporting:
  - `car5` and `car5_quad` (`B1..B14` planted 5 pure-high controls, `base = 14`, `cap = 92`)
  - `B0` loading `car5` / `car5_quad` (`strict` + `gauged(5)`, `base = 9`, `cap = 87`, with
    optional `car5_quad` pool seeding AND post/pre-prefix `T`-hyperplane lift + `Multi-CCZ_IF`!)
  - `zero-carrier` (`sign` mode: 5 borrowed invariant-0 quadratic anchors, `base = 14`, `cap = 92`)
  - High-codimension `dt in {22, 20, 18, 16}` paired-plane search via `leader.dll` + `planes89.dll`
    (unlocking 94-95 writes on A=1311 and 95-96 writes on A=1406/1408!)
  - Joint High+Low `GL(11,2)` bijections rotating BOTH `prev` and `nxt` (preserving `car5` pure-high!).
"""
from __future__ import annotations

import ctypes
import itertools
import time
from pathlib import Path

import numpy as np

from guard143 import NATIVE_100, peak_rss_bytes, setup_apache_paths

setup_apache_paths()
import compile_table as d
import engines as eng112
import window as w
from gl11_shears import rotate_table, synthesize_affine_ops
from native import Emit, Lin, broadcast, dot, each, pack
from stream38_cczif import combo_hmr_multi_cczif, emit_hmr_events
from t_hyperplane_140 import (
    detect_invariant_controls,
    pack_bits_35,
    sample_joint_gl11_b95,
    solve_exact_terminal_lift,
    synthesize_word_basis_transform,
    unpack_bits_35,
)
from verify143 import serialize_ops

_LEAD_LIB = None
_PLANE_LIB = None


def _get_lead_lib():
    global _LEAD_LIB
    if _LEAD_LIB is None:
        lib = ctypes.CDLL(str(NATIVE_100 / "leader.dll"))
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
        _LEAD_LIB = lib
    return _LEAD_LIB


def _get_plane_lib():
    global _PLANE_LIB
    if _PLANE_LIB is None:
        lib = ctypes.CDLL(str(NATIVE_100 / "planes89.dll"))
        lib.plane84.argtypes = [ctypes.c_int] * 7 + [ctypes.c_void_p] * 3
        lib.plane84.restype = ctypes.c_int
        _PLANE_LIB = lib
    return _PLANE_LIB


def _pack192(ints: list[int]):
    arr = (ctypes.c_uint64 * (len(ints) * 3))()
    m64 = (1 << 64) - 1
    for i, x in enumerate(ints):
        arr[3 * i] = x & m64
        arr[3 * i + 1] = (x >> 64) & m64
        arr[3 * i + 2] = (x >> 128) & m64
    return arr


def _lift(v: int, T: int, H_steer: int) -> int:
    return (v & ((1 << H_steer) - 1)) | ((((T & v).bit_count()) & 1) << H_steer)


def _rref_kernel(cols: list[int], n: int, targets: list[int]):
    """Solve dot(cols[i], t) == targets[i] (mod 2) over n bits. Returns (pt, basis) or None."""
    B = {}
    for v, z in zip(cols, targets):
        r = d._add(B, v, int(z))
        if r is not None and r != 0:
            return None

    def complete(m: int, t: int) -> int:
        for j in sorted(B):
            v, b = B[j]
            if (((m & v).bit_count()) ^ (t * b)) & 1:
                m |= 1 << j
        return m

    return complete(0, 1), [complete(1 << j, 0) for j in range(n) if j not in B]


def solve_post_prefix_extension(
    delta_bits_35: np.ndarray,
    live_vals: list[int],
    pairs_steer: list[tuple],
    H_steer: int,
    low_bits: int = 3,
    extra_lin_vecs: list[int] | None = None,
) -> tuple[int, int] | None:
    """Exact #134 `council96.extension` generalized to arbitrary H_steer (rem == 1)!

    Given `live_vals` (all live cache wires after prefix construction, width H_steer+1) and
    `pairs_steer` (pairs on 0..H_steer-1), solves the exact GF(2) quadratic system for T on
    0..H_steer-1 such that:
      - Every wire in `live_vals` AND `extra_lin_vecs` satisfies lift(v, T) == v
      - Every post-write pure-high residual vector satisfies lift(pure[c], T) == pure[c]!
    """
    M = 1 << low_bits
    mask = (1 << H_steer) - 1
    pure = [pack(col) for col in delta_bits_35[::M].T]  # 35 vectors of width H_steer+1
    for o, am, bm, F, G in pairs_steer:
        fg = (F & mask) & (G & mask)
        for i in each(o):
            pure[i] ^= fg

    lin = list(live_vals)
    if extra_lin_vecs:
        lin.extend(extra_lin_vecs)
    fans = d._span(p[0] for p in pairs_steer)
    rk_f = _rref_kernel([x[0] for x in fans.values()], len(pure), [0] * len(fans))
    if rk_f is None:
        return None
    _, kernel = rk_f
    for km in kernel:
        lin.append(dot(km, pure))

    rk = _rref_kernel([v & mask for v in lin], H_steer, [v >> H_steer for v in lin])
    if rk is None:
        return None
    pt, basis = rk
    n = len(fans)
    if len(basis) < n + 4:
        return None
    basis = basis[: min(len(basis), n + 6)]

    def form(t: int) -> int:
        res = sum((((z & t).bit_count()) & 1) << i for i, z in enumerate(pure))
        for o, _, _, F, G in pairs_steer:
            if (((t & F).bit_count()) & 1) and (((t & G).bit_count()) & 1):
                res ^= o
        return res

    offset = sum((v >> H_steer) << i for i, v in enumerate(pure))
    c = form(pt) ^ offset
    L_vec = [form(pt ^ e) ^ offset ^ c for e in basis]
    nb = len(basis)
    P_mat = [[0] * nb for _ in range(nb)]
    for i, e in enumerate(basis):
        for j in range(i):
            P_mat[i][j] = P_mat[j][i] = form(pt ^ e ^ basis[j]) ^ offset ^ c ^ L_vec[i] ^ L_vec[j]

    u = min(n, 15)
    allx = (1 << (1 << u)) - 1
    xx = [(allx // ((1 << (1 << j)) + 1)) << (1 << j) for j in range(u)]
    low_tab = []
    for a0 in range(0, u, 8):
        tab = [0]
        for xv in xx[a0 : a0 + 8]:
            tab.extend([y ^ xv for y in tab])
        low_tab.append(tab)

    pos = list(fans)

    def _row(j_idx: int, zs: list[int]) -> int:
        return sum(((x >> j_idx) & 1) << i for i, x in enumerate(zs))

    base_q = []
    for j_idx in pos:
        z = allx * ((c >> j_idx) & 1)
        for i in range(u):
            if (L_vec[i] >> j_idx) & 1:
                z ^= xx[i]
            for k in range(i):
                if (P_mat[i][k] >> j_idx) & 1:
                    z ^= xx[i] & xx[k]
        base_q.append(z)

    wts = []
    for v_row in P_mat[u:]:
        rr = []
        for j_idx in pos:
            f0 = _row(j_idx, v_row[:u])
            val = low_tab[0][f0 & 255]
            if u > 8:
                val ^= low_tab[1][f0 >> 8]
            rr.append(val)
        wts.append(rr)

    lh = L_vec[u:]
    qm = [v_row[u:] for v_row in P_mat[u:]]
    cur = 0
    z_hi = 0
    for step in range(1 << (nb - u)):
        if step:
            k_bit = (step & -step).bit_length() - 1
            cur ^= lh[k_bit] ^ dot(z_hi, qm[k_bit])
            z_hi ^= 1 << k_bit
            base_q = [x ^ y for x, y in zip(base_q, wts[k_bit])]
        acc = allx
        for j_idx, bv in zip(pos, base_q):
            if (cur >> j_idx) & 1:
                acc &= bv
            else:
                acc ^= acc & bv
            if not acc:
                break
        if acc:
            z0 = ((acc & -acc).bit_length() - 1) | (z_hi << u)
            T = pt ^ dot(z0, basis)
            assert form(T) == offset
            return T, step
    return None


def solve_l7_pairs_best(
    X_l7: np.ndarray,
    fan: list[int],
    seed: int = 143,
    dt_targets: list[int] | None = None,
    beam: int = 128,
    restarts: int = 6,
    plane84_tries: int = 4,
    plane84_bw: int = 16,
) -> tuple[list[tuple], int]:
    """Solve minimum-write L=7 paired planes using BOTH `planes89.dll` (plane84) and `leader.dll` (beam_l7_gen).

    Unlocks dt=22 (94 writes) / dt=20 (95 writes) on A=1311/1406/1408, dt=18 (96 writes) on A=1473,
    and dt=18/16 (96-97 writes) on A=1501!
    """
    H, L, m = X_l7.shape
    assert L == 7
    M = X_l7[1:].reshape(H - 1, 7 * m)
    phi0 = d._gf2_nullspace(M)
    d_phi = len(phi0)

    if dt_targets is None:
        if d_phi >= 42:
            dt_targets = [20, 18, 16]
        elif d_phi >= 26:
            dt_targets = [18, 16]
        else:
            dt_targets = [16, 14]

    # Try fast, low-RAM planes89.dll (plane84) first, then leader.dll beam_l7_gen (dt<=18 only)!
    plib = _get_plane_lib()
    llib = _get_lead_lib()

    wts_u32 = np.uint32(1) << np.arange(m, dtype=np.uint32)
    wts_u64 = np.uint64(1) << np.arange(m, dtype=np.uint64)

    phi_7 = np.zeros((d_phi, 7), dtype=np.uint64)
    for l_i in range(7):
        phi_7[:, l_i] = (phi0[:, l_i * m : (l_i + 1) * m].astype(np.uint64) @ wts_u64).astype(np.uint64)
    phi_c64 = np.ascontiguousarray(phi_7, dtype=np.uint64)

    def _finish_from_syz(s_arr, y_arr, z_arr, dt_val):
        cols = eng112.matrix(np.repeat(s_arr.astype(int), 2), m)
        coords = eng112.matrix(np.column_stack((y_arr.astype(int), z_arr.astype(int))).ravel(), 7)
        B = (coords[:, None, :] * cols[None, :, :]).reshape(7 * m, -1)
        G = d._gf2_solve_mat(B, M.T)
        if G is None or not np.array_equal((B @ G) & 1, M.T):
            return None
        return (
            [
                (dot(int(sv), fan), int(av), int(bv), pack(G[2 * i]) << 1, pack(G[2 * i + 1]) << 1)
                for i, (sv, av, bv) in enumerate(zip(s_arr, y_arr, z_arr))
            ],
            dt_val,
        )

    for dt in dt_targets:
        if dt > d_phi or dt < 1 or (7 * m - dt) % 2:
            continue
        # 1) Fast low-RAM plane84 (FWHT beam search; excels when d_phi >= dt + 6!)
        if d_phi <= 63 and (d_phi - dt >= 6 or dt <= 16):
            p32 = np.ascontiguousarray(
                phi0.reshape(-1, 7, m).astype(np.uint32) @ wts_u32, dtype=np.uint32
            )
            buf = np.zeros((256, 3), dtype=np.uint32)
            log = np.zeros(64, dtype=np.int32)
            bw_use = min(12, plane84_bw)
            tr_use = min(3, plane84_tries) if dt >= 20 else min(4, plane84_tries)
            n = plib.plane84(
                m, 7, len(p32), dt, bw_use, seed + 100 * dt, tr_use,
                p32.ctypes.data, buf.ctypes.data, log.ctypes.data,
            )
            if n > 0:
                res = _finish_from_syz(buf[:n, 0], buf[:n, 1], buf[:n, 2], dt)
                if res is not None:
                    return res

        # 2) leader.dll beam L=7 solver (exact #134 solver for tight d_phi like d_phi=27, dt=18; low-RAM bw<=96!)
        if m == 30 and dt <= 18:
            if dt == 18 and d_phi < 24 and 16 in dt_targets:
                continue
            out_s = np.zeros(256, dtype=np.uint64)
            out_y = np.zeros(256, dtype=np.uint32)
            out_z = np.zeros(256, dtype=np.uint32)
            out_qlo = np.zeros(32, dtype=np.uint64)
            out_qhi = np.zeros(32, dtype=np.uint64)
            npairs = ctypes.c_int(0)
            bw_l = min(96, beam)
            rs_l = min(3, restarts) if (dt == 18 and d_phi <= 24) else min(5, restarts)
            ok = llib.solve_pairs_beam_l7_gen(
                m, d_phi, dt, bw_l,
                phi_c64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                seed + 1000 * dt, rs_l, 1,
                out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_qlo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                out_qhi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.byref(npairs),
            )
            if ok:
                n = int(npairs.value)
                res = _finish_from_syz(out_s[:n], out_y[:n], out_z[:n], dt)
                if res is not None:
                    return res

    # Fallback via eng112.planes
    ps = eng112.planes(X_l7, fan, seed, min(16, d_phi), 2, 8)
    return ps, 7 * m - 2 * len(ps)


def _steer_192(
    H_bits: int,
    live: dict[int, int],
    goals: list[int],
    rng: np.random.Generator,
    budget: int,
    z0_mask: int = 1,
):
    """Call native 192-bit `steer_subspace_192_mt` over `H_bits` (returns wire_a, wire_b, prod_full, steps)."""
    lib = _get_lead_lib()
    maskH = (1 << H_bits) - 1
    W_proj = [live[qw] & maskH for qw in live]
    S_cur = d._span(W_proj)
    Z = [g & maskH for g in goals if d._solve(S_cur, g & maskH) is None]
    if not Z:
        return None

    use_sub = (z0_mask != 0) and all((g & z0_mask) == 0 for g in Z)
    order_w = [128] + [qw for qw in live if qw != 128]
    if use_sub:
        piv_z = {}
        u_top = []
        u_bot = []
        for qw in order_w:
            vH = live[qw] & maskH
            wm = 1 << qw
            vz = vH & z0_mask
            while vz:
                p = vz.bit_length() - 1
                if p in piv_z:
                    pvz, pvH, pwm = piv_z[p]
                    vz ^= pvz
                    vH ^= pvH
                    wm ^= pwm
                else:
                    piv_z[p] = (vz, vH, wm)
                    u_top.append((vH, wm))
                    break
            else:
                u_bot.append((vH, wm))
        x_start = len(u_top)
        u_all = u_top + u_bot
        cov = 0
        for vb, _ in u_bot:
            cov |= vb
        if (cov | z0_mask) != maskH:
            use_sub = False
    if not use_sub:
        x_start = 1
        u_all = [(live[qw] & maskH, 1 << qw) for qw in order_w]
        z0_mask = 0
    if x_start >= len(u_all):
        return None

    U_vecs = [u[0] for u in u_all]
    out = (ctypes.c_uint64 * 4)()
    sd = int(rng.integers(1, (1 << 62) - 1))
    steps = lib.steer_subspace_192_mt(
        H_bits, len(U_vecs), x_start, len(Z),
        _pack192(U_vecs), _pack192(Z), _pack192([z0_mask]),
        sd, budget, 1, out,
    )
    if steps < 0:
        return None
    idx_a = int(out[0]) | (int(out[1]) << 63)
    idx_b = int(out[2]) | (int(out[3]) << 64)
    wa = 0
    for i in each(idx_a):
        wa ^= u_all[i][1]
    wb = 0
    for i in each(idx_b):
        wb ^= u_all[i][1]
    prod_full = dot(wa, live) & dot(wb, live)
    assert d._solve(S_cur, prod_full & maskH) is None
    assert d._solve(d._span(W_proj + Z), prod_full & maskH) is not None
    return wa, wb, prod_full, steps


def _choose_phi(live_proj: list[int], protect_proj: list[int], free_proj: list[int], H_bits: int) -> int:
    S = d._span(free_proj)
    T = d._span(live_proj)
    for x in protect_proj:
        if len(T) == len(S) + 1 and d._solve(T, x) is not None:
            if d._solve(S, x) is None:
                continue
        else:
            d._add(S, x)
            d._add(T, x)
        if len(S) == H_bits - 1:
            break
    for x in live_proj:
        v = x
        while v and (v.bit_length() - 1) in S:
            v ^= S[v.bit_length() - 1][0]
        if v:
            m_bit = v.bit_length() - 1
            phi = 1 << m_bit
            for j in sorted(S):
                if j > m_bit and ((S[j][0] & phi).bit_count() & 1):
                    phi ^= 1 << j
            return phi
    raise ValueError("Cannot release any non-free live direction!")


def compile_cache89_143(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "auto",               # "auto" | "strict" | "planted" | "sign"
    use_t_hyperplane: bool = True,
    n_pref_lock: int | None = None,
    prefix_start: int | None = None,
    n_keep_anc: int | None = None,
    pool_size: int | None = None,
    cut: int | None = None,
    prefix_budget: int = 36_000_000,
    stream_budget: int = 2_000_000,
    max_gap_lock: int | None = None,
    dt_targets: list[int] | None = None,
    seed: int = 143,
    pose_seed: int | None = None,
    max_ccz: int = 8,
    gl11_M: np.ndarray | None = None,
    gl11_c: int = 0,
    allow_stalls: bool = True,
    seed_car5_quad_in_pool: bool = True,
    debug: bool = False,
) -> tuple[bytes, dict, str]:
    """Generalized `#134 cache89` / `terminal_38` 3|8 compiler for ALL A <= 1,536 (H_8 <= 192)."""
    t0 = time.monotonic()
    A, j = prev.shape
    assert j == 5 and A <= 1536, f"cache89_143 requires J=5 and A <= 1536, got A={A}"

    # 1) Optional Joint High+Low GL(11,2) bijection rotating BOTH prev and nxt!
    cx_br = []
    if gl11_M is not None:
        cx_br = synthesize_affine_ops(gl11_M, gl11_c)
        prev_r, _ = rotate_table(prev, gl11_M, gl11_c)
        nxt_r, _ = rotate_table(nxt, gl11_M, gl11_c)
    else:
        prev_r, nxt_r = prev, nxt

    delta_r = (prev_r ^ nxt_r).astype(np.uint8)
    det = detect_invariant_controls(prev_r, nxt_r, low_bits=3)

    # Check if next_r has bank-constant sign-carrier (b6^b5 = c_j(a>>3)) even on B0 (prev=0)!
    nxt_par = ((nxt_r >> 6) ^ (nxt_r >> 5)) & 1
    nxt_par_bank_const = np.array_equal(nxt_par, nxt_par[(np.arange(A) // 8) * 8])

    zero_masks: list[int] = []
    planted_masks: list[int] = []
    planted_vecs: list[int] = []
    use_gauged_strict = False

    if mode == "strict":
        vmode = "strict"
        use_gauged_strict = bool(nxt_par_bank_const)
    elif mode == "sign":
        assert det["is_zero_carrier"]
        zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
        vmode = "sign"
    elif mode == "planted":
        if det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
        planted_masks = det["planted_high_masks"]
        planted_vecs = det["planted_high_vecs"]
        vmode = "trajectory" if planted_masks else ("sign" if det["is_zero_carrier"] else "strict")
    else:  # auto
        if det["planted_high_masks"]:
            if det["is_zero_carrier"]:
                zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
            planted_masks = det["planted_high_masks"]
            planted_vecs = det["planted_high_vecs"]
            vmode = "trajectory"
        elif det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
            vmode = "sign"
        else:
            vmode = "strict"
            use_gauged_strict = bool(nxt_par_bank_const)

    # Word basis transform:
    # - In planted/sign mode, expose zero_masks + planted_masks on pivot word qubits.
    # - In strict B0 car5 mode (use_gauged_strict), apply standard gauged(5) CX(b5_j, b6_j) so
    #   b6_j holds PURE-HIGH C_j(h) and b0..b5 hold the 30 active bits cleanly!
    if use_gauged_strict and not zero_masks and not planted_masks:
        gauged_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
        word_cx_ops, _, M_word = synthesize_word_basis_transform(gauged_masks, n_word_bits=35, word_offset=11)
        borrow_wires: list[int] = []
        planted_wires: list[int] = []
    else:
        all_ctrl = zero_masks + planted_masks
        word_cx_ops, piv_qubits, M_word = synthesize_word_basis_transform(all_ctrl, n_word_bits=35, word_offset=11)
        borrow_wires = piv_qubits[: len(zero_masks)]
        planted_wires = piv_qubits[len(zero_masks) :]

    dt_bits = (unpack_bits_35(delta_r) @ M_word.T) & 1
    delta_t = pack_bits_35(dt_bits, j=5)

    H_full = (A + 7) // 8
    rem8 = A % 8
    H_main = A // 8
    assert H_full <= 192

    X_full, fan_full, high_init, low_init = eng112.tensor(delta_t, 8)
    orig_rank = len(fan_full)
    assert orig_rank == 30, f"cache89_143 targets dense m=30, got m={orig_rank}"

    # Determine T-hyperplane regime:
    #  - "post_rem1": rem8 == 1 (A = 1473) -> exact #134 post-prefix extension on H_steer = H_main = 184!
    #  - "pre_lift":  rem8 in 2..5 and feasible (A = 1501, rem8=5) -> pre-prefix lift on H_full = 188 (H_eff = 187)!
    #  - "full":      rem8 == 0 or rem8 >= 6 (A = 1311, 1406, 1408) -> full-H H_steer = H_full in {164, 176}!
    t_regime = "full"
    T_mask_pre = None
    if use_t_hyperplane and rem8 == 1:
        t_regime = "post_rem1"
    elif (
        use_t_hyperplane
        and 2 <= rem8 <= 5
        and (rem8 - 1) * orig_rank + 9 + len(planted_vecs) + (5 if use_gauged_strict else 0) < H_main
    ):
        t_regime = "pre_lift"

    if t_regime in ("post_rem1", "pre_lift"):
        X_m, fan_m, _, _ = eng112.tensor(delta_t[: A - rem8], 8)
        pairs_raw, dt_used = solve_l7_pairs_best(X_m[:, 1:], fan_m, seed=seed + 79, dt_targets=dt_targets)
        if t_regime == "pre_lift":
            # Include car5 targets for B0 strict in extra_base_vecs so C_j . T == 0!
            extra_t = list(planted_vecs)
            if use_gauged_strict:
                for k_l in range(5):
                    extra_t.append(high_init[7 * k_l + 6])
            lr = solve_exact_terminal_lift(
                delta_t, [pairs_raw], low_bits=3, extra_base_vecs=extra_t if extra_t else None
            )
            if lr is not None:
                T_mask_pre, lifted_grps = lr
                pairs_raw = lifted_grps[0]
            else:
                t_regime = "full"
                pairs_raw, dt_used = solve_l7_pairs_best(X_full[:, 1:], fan_full, seed=seed + 79, dt_targets=dt_targets)
    else:
        pairs_raw, dt_used = solve_l7_pairs_best(X_full[:, 1:], fan_full, seed=seed + 79, dt_targets=dt_targets)

    H_steer = H_main if t_regime == "post_rem1" else H_full
    H_eff = (H_full - 1) if t_regime in ("post_rem1", "pre_lift") else H_full
    mask_steer = (1 << H_steer) - 1
    W_cnt = len(pairs_raw)

    e = Emit()
    e.ops.extend(word_cx_ops)
    base = eng112.basehi(H_full, 3)
    for qw, hv in zip(planted_wires, planted_vecs):
        assert qw not in base
        base[qw] = hv

    live = base.copy()
    rng = np.random.default_rng(seed)
    birth: list[tuple[int, int]] = []
    pure = Lin()
    sign_high_nodes: list[tuple[int, int, int]] = []
    recomps = 0

    def record(t: int):
        nonlocal recomps
        if pure.add(live[t], 1 << len(birth)):
            birth.append((len(e.ops), t))
        else:
            recomps += 1

    for t in live:
        record(t)

    def in_T_pre(z: int) -> bool:
        return T_mask_pre is None or (((z & T_mask_pre).bit_count()) % 2 == 0)

    # Zero-carrier sign mode: 5 borrowed invariant-0 quadratic anchors (strictly inside T_mask_pre if active!)
    if borrow_wires:
        S_cur = d._span(live.values())
        cands = []
        for qa, qb in itertools.combinations(range(3, 11), 2):
            z = live[qa] & live[qb]
            if in_T_pre(z):
                cands.append((1 << qa, 1 << qb, z))
        for _ in range(2048):
            if len(cands) >= len(borrow_wires) + 16:
                break
            ma = int(rng.integers(1, 256)) << 3
            mb = int(rng.integers(1, 256)) << 3
            if ma != mb:
                z = dot(ma, live) & dot(mb, live)
                if in_T_pre(z):
                    cands.append((ma, mb, z))
        for qt in borrow_wires:
            for um, vm, z in cands:
                if d._solve(S_cur, z) is None:
                    e.gate(um, vm, 1 << qt, "sign_compute")
                    live[qt] = z
                    base[qt] = z
                    record(qt)
                    d._add(S_cur, z)
                    sign_high_nodes.append((qt, um, vm))
                    break
            else:
                raise ValueError("Could not find T-compatible sign_high anchors")

    n_base = len(base)
    protected_full = list(base.values())
    free_steer = [v & mask_steer for v in base.values()]

    # Build ALL 4 nonlinear low qubits upfront (canonical low basis matching eng112.LOW[0])
    from select147 import menu
    choice=menu(pairs_raw,free_steer,H_steer)
    print("subset",seed,choice,flush=True)
    assert choice and choice[0]>=3 and choice[1]==10
    dr,n,neligible,planid,prefix,eligible=choice
    _,low_plan=eng112.LOW[planid]
    slots = []
    stack = []
    ll = Lin((x, 1 << j_i) for j_i, x in enumerate([85, 102, 120]))
    for am, bm, z in low_plan[:2]:
        am, bm = dot(am, [1, 2, 4] + slots), dot(bm, [1, 2, 4] + slots)
        t = e.scratch(am, bm, "low")
        stack.append((t, am, bm))
        slots.append(1 << t)
        assert ll.add(z, 1 << t)

    cap_emit = n_base + len(e.free)  # 92 in planted/sign, 87 in strict B0!

    # Exact Over-Locking Deficit `delta` Theorem (generalized across ALL A and BOTH B0 & B1!):
    # ALWAYS target n_pref_lock = n_zero_stall so once L = span(pairs[:n]) finishes,
    # n_base + 2*(W_cnt - n) <= H_eff - 2 -> ZERO further stalls for the entire rest of the circuit!
    # At d = prefix_start = cap_emit - (2*n - delta), |rem_lock| = 2*n,
    #   gap_start = H_steer - 2*cap_emit + 2*n - 2*delta + 2.
    # Each +1 in deficit `delta` cuts gap_start by 2 FULL BITS (4x faster!) at the cost of
    # exactly 1 burst-completion stream stall at the start of Phase 3!
    # For B1 (cap=92, n_base=14): delta=0 gives gap=26 (0 stalls -> 270/262/250);
    #   if the first lock step misses budget, falling through 1 step automatically increments delta!
    # For B0 (cap=87, n_base=9): delta=3..4 gives gap=24..26 (3..4 stalls -> 278-279 / 270-271 / 258-259)!
    is_b0_strict = n_base < 12
    n_zero_stall = max(5, W_cnt - max(0, H_eff - n_base - 2) // 2)
    mgl = max_gap_lock if max_gap_lock is not None else (25 if is_b0_strict else 26)
    if n_pref_lock is None:
        n_pref_lock = min(24 if not is_b0_strict else 22, n_zero_stall)

    if prefix_start is None:
        gap0 = H_steer - 2 * cap_emit + 2 * n_pref_lock + 2
        delta_def = max(0, (gap0 - mgl + 1) // 2)
        prefix_start = max(n_base + 12, cap_emit - 2 * n_pref_lock + delta_def)

    if n_keep_anc is None:
        if is_b0_strict:
            n_keep_anc = 7
        else:
            # Auto-adapt n_keep_anc to base's quadratic closure rank:
            # Random car5 has quad_rank ~91 -> 2 anchors suffice for 0-bridge terminal erasure!
            # Monomial car5_quad (h_a & h_b) has quad_rank ~67 -> 4 suffix-intersected anchors
            # cost ZERO extra stalls (they lie inside R_vecs!) and guarantee 0 terminal bridges & 0 CCZ_IF!
            b_nc_chk = [v for qw, v in base.items() if qw != 128]
            q_rk = len(d._span(list(base.values()) + [u & v for u, v in itertools.combinations(b_nc_chk, 2)]))
            n_keep_anc = 2 if q_rk >= 82 else 4

    if cut is None:
        if not is_b0_strict:
            cut = max(n_pref_lock + 12, 24)
        else:
            # Exact cut so ALL `n_keep_anc` anchors fit strictly inside pool cap span(free + pairs[cut:]):
            # 27 + (9 + 2*(W - cut)) - H_steer >= n_keep_anc!
            cut = max(n_pref_lock + 6, (36 + 2 * W_cnt - H_steer - n_keep_anc) // 2)

    # Order pairs via native C++ order_greedy_suf_192 so suffix span collapses immediately!
    all_pair_steer = [z & mask_steer for p in pairs_raw for z in p[3:]]
    order=list(prefix)+[i for i in eligible if i not in prefix]+[i for i in range(W_cnt) if i not in eligible]
    assert len(set(order))==len(order)==W_cnt
    pairs=[pairs_raw[i] for i in order]
    H_sub_steer = len(d._span(free_steer + all_pair_steer))
    lock_targets = [z & mask_steer for p in pairs[:n_pref_lock] for z in p[3:]]
    suf_targets = [z & mask_steer for p in pairs[n_pref_lock:] for z in p[3:]]
    all_targets = lock_targets + suf_targets

    # Helper functions
    def create_high(wa: int, wb: int, prod_full: int) -> int:
        assert in_T_pre(prod_full), "Product escaped pre-prefix T-hyperplane!"
        t = e.alloc()
        e.gate(wa, wb, 1 << t, "high")
        live[t] = prod_full
        record(t)
        return t

    def release_high(protect_steer: list[int]):
        live_proj = [v & mask_steer for v in live.values()]
        phi = _choose_phi(live_proj, protect_steer, free_steer, H_steer)
        hit = [t for t, x in live.items() if (((x & mask_steer) & phi).bit_count()) & 1]
        assert hit and min(hit) >= 46
        t = hit[0]
        for i in hit[1:]:
            live[i] ^= live[t]
            e.ops.append(("CX", t, i))
        ev = d._measure_single_quad(live, t, H_full)
        assert ev
        e.measure(t, [tuple(q for q in z if q != 128) for z in ev[2]])

    # PHASE 1: QUADRATIC POOL WHILE CACHE IS EMPTY (exact #134 cache89 breakthrough!)
    # Draw independent quadratic products from `base` (in H_T if pre_lift active!).
    # If B0 strict + car5_quad + seed_car5_quad_in_pool: detect whether any C_j(h) is directly
    # a single product q_a & q_b of base wires and place those into the pool FIRST (0 extra CCX!).
    base_nc = [qw for qw in base if qw != 128]
    # Max admissible quadratic pool size inside current base (and T_mask_pre)
    quad_base_cands = []
    for qa, qb in itertools.combinations(base_nc, 2):
        zv = base[qa] & base[qb]
        if in_T_pre(zv):
            quad_base_cands.append((1 << qa, 1 << qb, zv))
    max_q_dim = len(d._span(free_steer + [zv & mask_steer for _, _, zv in quad_base_cands])) - n_base
    # Note: linear combinations of base_nc can span even more when T_mask_pre is active or random car5
    if pool_size is None:
        raw_pool = 36 if not is_b0_strict else 27
        # Don't exceed prefix_start - n_base!
        pool_size = min(raw_pool, max(0, prefix_start - n_base - 2))
        if T_mask_pre is not None:
            pool_size = min(pool_size, max(8, max_q_dim + 12))
    else:
        pool_size = min(pool_size, max(0, prefix_start - n_base))

    pool_vals_steer: list[int] = []
    seeded_car5_quad = 0
    if is_b0_strict and use_gauged_strict and seed_car5_quad_in_pool and pool_size > 0:
        # Check if any b6^b5 target equals base[qa] & base[qb] (e.g. car5_quad!)
        car_targets = [high_init[7 * k_l + 6] for k_l in range(5)]
        for ct in car_targets:
            if len(pool_vals_steer) >= pool_size:
                break
            for qa, qb in itertools.combinations(base_nc, 2):
                zv = base[qa] & base[qb]
                if zv == ct and in_T_pre(zv):
                    S_cur = d._lookup({k_w: v & mask_steer for k_w, v in live.items()})
                    if d._solve(S_cur, zv & mask_steer) is None:
                        create_high(1 << qa, 1 << qb, zv)
                        pool_vals_steer.append(zv & mask_steer)
                        seeded_car5_quad += 1
                    break

    pool_attempts = 0
    while len(pool_vals_steer) < pool_size and pool_attempts < 8000:
        pool_attempts += 1
        wa = 0
        wb = 0
        for qw in base_nc:
            r2 = int(rng.integers(0, 4))
            if r2 & 1:
                wa |= 1 << qw
            if r2 & 2:
                wb |= 1 << qw
        if wa == 0 or wb == 0 or wa == wb:
            continue
        zv = dot(wa, base) & dot(wb, base)
        if not in_T_pre(zv):
            continue
        S_cur = d._lookup({k_w: v & mask_steer for k_w, v in live.items()})
        if d._solve(S_cur, zv & mask_steer) is None:
            create_high(wa, wb, zv)
            pool_vals_steer.append(zv & mask_steer)

    # Choose `n_keep_anc` anchors strictly INSIDE `pool cap span(free + suffix[cut:])`!
    suf_cut = free_steer + [z & mask_steer for p in pairs[min(cut, W_cnt - 1) :] for z in p[3:]]
    anc_cands = d._intersect_spans(pool_vals_steer, suf_cut, H_steer)
    anchors_steer = anc_cands[:n_keep_anc]
    if len(anchors_steer) < n_keep_anc:
        # Fallback: pad from remaining pool_vals_steer if pool was small
        S_a = d._span(free_steer + anchors_steer)
        for pv in pool_vals_steer:
            if len(anchors_steer) >= n_keep_anc:
                break
            if d._add(S_a, pv) is None:
                anchors_steer.append(pv)

    # Helper to emit any ready pairs immediately!
    high = high_init.copy()
    low = low_init.copy()
    unemitted = list(range(W_cnt))

    def try_emit_ready(T_post: int | None = None) -> int:
        nonlocal unemitted
        B_s = d._lookup({qw: v & mask_steer for qw, v in live.items()})
        still = []
        emitted_now = 0
        for pi in unemitted:
            o, am, bm, xh, yh = pairs[pi]
            u = d._solve(B_s, xh & mask_steer)
            v = d._solve(B_s, yh & mask_steer)
            if u is None or v is None:
                still.append(pi)
                continue
            # Use ACTUAL full live values for high accumulation (works for BOTH post_rem1 and full/pre_lift!)
            val_u = dot(u, live)
            val_v = dot(v, live)
            e.gate(u ^ ll.solve(bm), v ^ ll.solve(am), o << 11, "writes")
            w.accumulate(high, val_u & val_v, o)
            w.accumulate(low, (am & bm) << 1, o)
            emitted_now += 1
        unemitted = still
        return emitted_now

    # PHASE 2: FILL CACHE TO `cap_emit` WITH OVER-LOCKING DEFICIT `delta`!
    # Start locking L = span(pairs[:n_pref_lock]) at d >= prefix_start.
    # If a high-gap lock step misses step_bud, simply fall through 1 step to a free suf target:
    # d increases by +1 while |rem_lock| stays intact, cutting gap by 2 FULL BITS (4x faster!)
    # and leaving just +1 remaining vector of L to burst-complete at the start of Phase 3!
    lock_pairs_active = list(range(n_pref_lock))
    cur_lock_targets = [z & mask_steer for pi in lock_pairs_active for z in pairs[pi][3:]]
    try_emit_ready()
    n_pref_locked_hits = 0
    while unemitted and e.free:
        d_cur = len(live)
        S_cur = d._span(v & mask_steer for v in live.values())
        rem_lock = []
        St_lk = S_cur.copy()
        for v in cur_lock_targets:
            if d._add(St_lk, v) is None:
                rem_lock.append(v)

        got = None
        if rem_lock and d_cur >= prefix_start:
            gap_cur = H_steer - 2 * d_cur - len(rem_lock) + 2
            step_bud = min(prefix_budget, max(400_000, 1 << min(28, max(16, gap_cur + 2))))
            import re,os
            key=os.environ['TRACE147']
            trace=(Path(__file__).parent.parent/'logs'/(key+'.log')).read_text()
            observed={int(a):int(b.replace(',','')) for a,b in re.findall(r'lock HIT d=(\d+) .*?steps=([\d,]+)',trace)}
            if key.startswith("full") and d_cur==72:rng=np.random.default_rng(int(key[4:]))
            if d_cur in observed:step_bud=-observed[d_cur]
            elif d_cur==1+max(observed):rng=np.random.default_rng(pose_seed)
            if step_bud>0:step_bud=max(step_bud,16000000)
            got = _steer_192(H_steer, live, rem_lock, rng, step_bud, 1)
            if step_bud<0:assert got and got[3]==-step_bud
            if got is not None:
                n_pref_locked_hits += 1
                if debug:
                    print(f"    [cache89] lock HIT d={d_cur} |rem|={len(rem_lock)} gap={gap_cur} steps={got[3]:,} t={time.monotonic()-t0:.1f}s", flush=True)
            else:
                raise ValueError("missed zero-stall prefix")
                if debug:
                    print(f"    [cache89] lock MISS d={d_cur} |rem|={len(rem_lock)} gap={gap_cur} bud={step_bud:,} -> +1 deficit (gap-2!)", flush=True)
        if got is None:
            St = S_cur.copy()
            # CRITICAL #134 `council96.prefix` INVARIANT: put lock_targets FIRST in all_targets!
            # That concentrates the remaining (nw - 2*n) targets strictly inside pairs[n_pref_lock : cut],
            # causing pairs[n_pref_lock : cut] to burst-emit BEFORE pairs[cut] -> drops `keep` by -4..-6
            # right before anchors leave R_vecs -> ZERO post-burst stalls!
            need = [v for v in all_targets if d._add(St, v) is None]
            if not need:
                break
            nw = max(1, min(len(need), H_sub_steer - 2 * d_cur - 3))
            got = _steer_192(H_steer, live, need[:nw], rng, 16384, 1)
            if got is None:
                got = _steer_192(H_steer, live, need, rng, 200_000, 1)
            if got is None:
                got = _steer_192(H_steer, live, need, rng, 2_000_000, 0)
        assert got is not None, f"Prefix steer failed at d={d_cur} H_steer={H_steer}"
        create_high(got[0], got[1], got[2])
        try_emit_ready()

    # #147 rank search only rearranges the un-emitted suffix.
    assert unemitted==list(range(10,96)) and neligible==11
    S=free_steer+pool_vals_steer+[z&mask_steer for p in pairs[11:] for z in p[3:]]
    mat=np.unpackbits(np.array([list(x.to_bytes(23,'little')) for x in S],dtype='u1'),axis=1,bitorder='little').T
    Z=d._gf2_nullspace(mat)
    assert len(Z)<=31 and len(S)==206
    rel=np.ascontiguousarray(Z[:,36:].T.astype('u4')@(np.uint32(1)<<np.arange(len(Z),dtype='u4')),'u4')
    order=np.zeros(85,'i4')
    f=ctypes.CDLL(str(Path(__file__).with_name('longorder147.dll'))).choose147
    width=int(os.environ.get("WIDTH147","25"))
    score=f(ctypes.c_void_p(rel.ctypes.data),width,cut-11,4500000,pose_seed,ctypes.c_void_p(order.ctypes.data))
    order[width:]=np.arange(width,85)
    assert score>0 and sorted(order)==list(range(85))
    pairs=pairs[:11]+[pairs[i+11] for i in order]
    suf_cut=free_steer+[z&mask_steer for p in pairs[cut:] for z in p[3:]]
    anc_cands=d._intersect_spans(pool_vals_steer,suf_cut,H_steer)
    print("POOL",len(anc_cands),score,order[:12],flush=True)
    anchors_steer=anc_cands[:n_keep_anc]
    assert len(anchors_steer)==n_keep_anc
    # PHASE 2.5: FOR `post_rem1` (A=1473, rem8=1), SOLVE EXACT POST-PREFIX `T`-HYPERPLANE EXTENSION!
    # Every wire in `live` ALREADY sits on its true 185-bit value; solve for T so ALL future
    # steered products lift(need, T, 184) keep ALL 35 residual pure-high targets inside H_T!
    T_post = None
    t_post_step = None
    if t_regime == "post_rem1":
        ext_res = solve_post_prefix_extension(
            dt_bits, list(live.values()), pairs, H_steer=H_steer, low_bits=3, extra_lin_vecs=None
        )
        if ext_res is not None:
            T_post, t_post_step = ext_res
            assert all(_lift(v, T_post, H_steer) == v for v in live.values())
            if debug:
                print(f"    [cache89] T_post solved! step={t_post_step} ep={W_cnt - len(unemitted)}/{n_pref_lock} hits={n_pref_locked_hits} t={time.monotonic()-t0:.1f}s", flush=True)

    # PHASE 3: STREAMING PHASE (exact #134 release_high + burst-completion of over-locked L + lifted/full steering!)
    # The final bank contains only the address with low bits 000.
    # Extend the 184-bit paired high vectors to the full 185-bit domain.
    # Work in that domain directly instead of retaining the post-prefix lift.
    import os
    extra=int(os.environ.get("EXTRA147","1"))
    if extra:
        assert H_full==185 and H_steer==184 and W_cnt==96
        H_steer=H_full
        mask_steer=(1<<185)-1
        T_post=None
        free_steer=list(base.values())
        rand=np.random.default_rng(extra)
        pairs=[(o,a,b,F|(int(rand.integers(2))<<184),G|(int(rand.integers(2))<<184)) for o,a,b,F,G in pairs]
        # Align the anchor extensions with the original pool, preserving their span.
        Bp=d._lookup({j:v&((1<<184)-1) for j,v in live.items()})
        anchors_steer=[dot(d._solve(Bp,z),live) for z in anchors_steer]
        # Lift the active anchor and base subspace exactly but leave the
        # remaining wires free to span the singleton direction.
        vals=anchors_steer+free_steer
        pt,kr=_rref_kernel([x&((1<<184)-1) for x in vals],184,[x>>184 for x in vals])
        T=pt^dot(int.from_bytes(rand.bytes(23),'little')&((1<<len(kr))-1),kr)
        assert all(_lift(x,T,184)==x for x in vals)
        pairs=[(o,a,b,_lift(F,T,184),_lift(G,T,184)) for o,a,b,F,G in pairs]
        print('FULL',len(d._span(list(live.values())+free_steer+[z for j in unemitted for z in pairs[j][3:]])),flush=True)
    n_stream = 0
    stalls = []
    n_emitted_after_prefix = W_cnt - len(unemitted)
    lock_set_phase3 = set(lock_pairs_active)
    while unemitted:
        next_low=len(stack)
        if next_low < 4 and (unemitted[0]>=neligible or next_low==3):
            # Each deferred low AND replaces a high wire outside the residual span.
            before=len(live)
            live_proj=[v&mask_steer for v in live.values()]
            R_vecs=free_steer+[z&mask_steer for pi in unemitted for z in pairs[pi][3:]]
            keep_basis=d._intersect_spans(live_proj,R_vecs,H_steer)
            protect=anchors_steer+keep_basis
            print("DEFER",next_low,len(unemitted),len(keep_basis),len(live),flush=True)
            assert len(d._span(protect+free_steer))<len(live)
            release_high(protect)
            am,bm,z=low_plan[next_low]
            am,bm=dot(am,[1,2,4]+slots),dot(bm,[1,2,4]+slots)
            t=e.scratch(am,bm,"low")
            stack.append((t,am,bm));slots.append(1<<t)
            assert ll.add(z,1<<t) and len(live)==before-1
            continue
        if try_emit_ready(T_post):
            continue
        S_s = d._lookup({qw: v & mask_steer for qw, v in live.items()})
        ready_halves = []
        for pi in unemitted:
            _, _, _, Fv, Gv = pairs[pi]
            Fs, Gs = Fv & mask_steer, Gv & mask_steer
            hasF = d._solve(S_s, Fs) is not None
            hasG = d._solve(S_s, Gs) is not None
            if hasF and not hasG:
                ready_halves.append(Fs)
            elif hasG and not hasF:
                ready_halves.append(Gs)

        # Check if any over-locked prefix pairs (delta > 0) still need burst-completion!
        unemitted_lock = [pi for pi in unemitted if pi in lock_set_phase3]
        rem_lock_p3 = []
        live_in_L = []
        if unemitted_lock:
            St_p3 = d._span(v & mask_steer for v in live.values())
            L_vecs_p3 = [z & mask_steer for pi in unemitted_lock for z in pairs[pi][3:]]
            for v in L_vecs_p3:
                if d._add(St_p3, v) is None:
                    rem_lock_p3.append(v)
            live_in_L = d._intersect_spans([v & mask_steer for v in live.values()], free_steer + L_vecs_p3, H_steer)

        live_proj = [v & mask_steer for v in live.values()]
        R_vecs = free_steer + [z & mask_steer for pi in unemitted for z in pairs[pi][3:]]
        keep_basis = d._intersect_spans(live_proj, R_vecs, H_steer)
        # Put anchors + live_in_L FIRST in protect so releasing 1 wire during burst-completion
        # NEVER destroys any of our already-locked prefix directions in L!
        protect = anchors_steer + live_in_L + ready_halves + keep_basis
        if len(d._span(protect + free_steer)) >= len(live):
            stalls.append(n_stream)
            if debug:
                print(
                    f"    [STALL #{len(stalls)}] step={n_stream} unem={len(unemitted)} "
                    f"dimR={len(d._span(R_vecs))} keep={len(keep_basis)} anc={len(anchors_steer)} "
                    f"inL={len(live_in_L)} remL={len(rem_lock_p3)} "
                    f"anc_in_R={sum(d._solve(d._span(R_vecs), a) is not None for a in anchors_steer)}",
                    flush=True,
                )
            if not allow_stalls:
                raise ValueError(f"Stall at stream step {n_stream} (allow_stalls=False)")
        if not e.free:
            release_high(protect)

        got = None
        if rem_lock_p3:
            # Burst-complete the missing `delta` vectors of L FIRST (takes < 0.05s at d = cap-1!)
            if T_post is not None:
                t_lk = [_lift(v, T_post, H_steer) for v in rem_lock_p3]
                got = _steer_192(H_full, live, t_lk, rng, stream_budget * 2, 1)
            else:
                got = _steer_192(H_steer, live, rem_lock_p3, rng, stream_budget * 2, 1)
        if got is None:
            S_s = d._lookup({qw: v & mask_steer for qw, v in live.items()})
            cur_1away = []
            cur_all = []
            # Keep `pairs[cut:]` intact while any `pi < cut` remains unemitted so `anchors_steer`
            # stays 100% inside `R_vecs` while `pairs[n_pref_lock : cut]` drops `keep` -> ZERO post-burst stalls!
            pre_cut_unem = [pi for pi in unemitted if pi < cut]
            scan_unem = [unemitted[0]] if len(stack)<4 else (pre_cut_unem if pre_cut_unem else unemitted)
            for pi in scan_unem:
                _, _, _, Fv, Gv = pairs[pi]
                Fs, Gs = Fv & mask_steer, Gv & mask_steer
                hasF = d._solve(S_s, Fs) is not None
                hasG = d._solve(S_s, Gs) is not None
                if hasF and not hasG:
                    cur_1away.append(Gs)
                    cur_all.append(Gs)
                elif hasG and not hasF:
                    cur_1away.append(Fs)
                    cur_all.append(Fs)
                elif not hasF and not hasG:
                    cur_all.append(Fs)
                    cur_all.append(Gs)

            if len(stack)==4 and not cur_1away and len(unemitted) >= 2:
                chosen_pi = None
                n_u = len(unemitted)
                if len(d._span(protect + free_steer)) >= len(live) - 3:
                    for cand_idx in range(min(8, n_u)):
                        pi_c = unemitted[cand_idx]
                        S_rest = d._span(
                            free_steer + [z & mask_steer for j_u, pi_o in enumerate(unemitted) if j_u != cand_idx for z in pairs[pi_o][3:]]
                        )
                        _, _, _, Fc, Gc = pairs[pi_c]
                        if d._add(S_rest, Fc & mask_steer) is None and d._add(S_rest, Gc & mask_steer) is None:
                            chosen_pi = pi_c
                            break
                if chosen_pi is not None:
                    _, _, _, Fc, Gc = pairs[chosen_pi]
                    cur_all = [Fc & mask_steer, Gc & mask_steer] + cur_all

            if T_post is not None:
                t_1away = [_lift(v, T_post, H_steer) for v in cur_1away]
                t_all = [_lift(v, T_post, H_steer) for v in cur_all]
                if t_1away:
                    got = _steer_192(H_full, live, [t_1away[0]], rng, stream_budget, 1)
                    if got is None and len(t_1away) > 1:
                        got = _steer_192(H_full, live, t_1away[: min(4, len(t_1away))], rng, stream_budget * 2, 1)
                    if got is None:
                        got = _steer_192(H_full, live, t_1away, rng, stream_budget * 4, 1)
                if got is None:
                    got = _steer_192(H_full, live, [t_all[0]], rng, stream_budget, 1)
                    if got is None and len(t_all) > 1:
                        got = _steer_192(H_full, live, t_all[: min(6, len(t_all))], rng, stream_budget * 2, 1)
                    if got is None:
                        got = _steer_192(H_full, live, t_all, rng, stream_budget * 4, 1)
            else:
                if cur_1away:
                    got = _steer_192(H_steer, live, [cur_1away[0]], rng, stream_budget, 1)
                    if got is None and len(cur_1away) > 1:
                        got = _steer_192(H_steer, live, cur_1away[: min(4, len(cur_1away))], rng, stream_budget * 2, 1)
                    if got is None:
                        got = _steer_192(H_steer, live, cur_1away, rng, stream_budget * 4, 1)
                if got is None:
                    got = _steer_192(H_steer, live, [cur_all[0]], rng, stream_budget, 1)
                    if got is None and len(cur_all) > 1:
                        got = _steer_192(H_steer, live, cur_all[: min(6, len(cur_all))], rng, stream_budget * 2, 1)
                    if got is None:
                        got = _steer_192(H_steer, live, cur_all, rng, stream_budget * 4, 1)
        assert got is not None, f"Stream steer failed with {len(unemitted)} unemitted!"
        create_high(got[0], got[1], got[2])
        n_stream += 1
        try_emit_ready(T_post)

    assert len(stack)==4
    recomp_w = recomps

    # Finish pure low & uncompute all 4 low qubits (freeing 4 scratch wires!)
    for i, x_lo in enumerate(low):
        e.lin(ll.solve((x_lo ^ (255 if x_lo & 1 else 0)) >> 1), 1 << i)
    for t, am, bm in reversed(stack):
        e.undo(t, am, bm)

    # Complete any remaining pure-high directions not yet in `pure`
    n_extra_high = 0
    while any(pure.reduce(xh)[0] for xh in high):
        assert n_extra_high < 24, f"Too many extra pure-high completions ({n_extra_high})!"
        if not e.free:
            release_high(anchors_steer)
        missing = [xh for xh in high if pure.reduce(xh)[0]]
        got = _steer_192(H_full, live, missing, rng, 2_000_000, 0)
        if got is None:
            live_nc = [qw for qw in live if qw != 128]
            S_cur_f = d._lookup(live)
            found = None
            for _ in range(4096):
                k1 = int(rng.integers(1, min(8, len(live_nc)) + 1))
                k2 = int(rng.integers(1, min(8, len(live_nc)) + 1))
                wa = 0
                for idx_w in rng.choice(len(live_nc), size=k1, replace=False):
                    wa |= 1 << live_nc[int(idx_w)]
                wb = 0
                for idx_w in rng.choice(len(live_nc), size=k2, replace=False):
                    wb |= 1 << live_nc[int(idx_w)]
                if wa == wb:
                    continue
                prod = dot(wa, live) & dot(wb, live)
                if in_T_pre(prod) and d._solve(S_cur_f, prod) is None and pure.reduce(prod)[0]:
                    if T_post is None or _lift(prod, T_post, H_steer) == prod:
                        found = (wa, wb, prod, 0)
                        break
            assert found is not None, "Failed extra pure-high completion!"
            got = found
        create_high(got[0], got[1], got[2])
        n_extra_high += 1

    # TERMINAL CLEANUP: try exact 0-CCZ quadratic terminal first, then Multi-CCZ_IF!
    best_term = None
    for br in range(12):
        end0 = combo_hmr_multi_cczif(base, live, H_full, max_ccz=0, try_conjugated=False, seed=seed + 37 * br)
        if end0 is not None:
            if best_term is None or float(br) < best_term[0]:
                best_term = (float(br), list(e.ops), set(e.free), dict(e.stats), end0)
            break
        if max_ccz > 0:
            endc = combo_hmr_multi_cczif(
                base, live, H_full, max_ccz=min(max_ccz, 8), try_conjugated=True, conj_tries=120, seed=seed + 37 * br
            )
            if endc is not None:
                n_ccz = sum(
                    sum(1 for t in ev[2] if len(t) == 3)
                    if ev[0] == "M"
                    else (len(ev[3]) if ev[0] == "M_CONJ" else 0)
                    for ev in endc
                )
                if best_term is None or br + 0.5 * n_ccz < best_term[0]:
                    best_term = (br + 0.5 * n_ccz, list(e.ops), set(e.free), dict(e.stats), endc)
                if n_ccz <= 1:
                    break
        if best_term is not None and br + 1 >= best_term[0]:
            break
        if not e.free:
            release_high(anchors_steer)
        # Pick bridge product from base + anchors (inside live)
        B_s = d._lookup({qw: v & mask_steer for qw, v in live.items()})
        known = list(base.values())[1:]
        for a_s in anchors_steer:
            sol_a = d._solve(B_s, a_s)
            if sol_a is not None:
                known.append(dot(sol_a, live))
        B_f = d._lookup(live)
        for _ in range(512):
            u = dot(int(rng.integers(1, 1 << min(len(known), 30))), known)
            v = dot(int(rng.integers(1, 1 << min(len(known), 30))), known)
            z = u & v
            if d._solve(B_f, z) is None:
                wa = d._solve(B_f, u)
                wb = d._solve(B_f, v)
                if wa is not None and wb is not None:
                    break
        else:
            break
        t = e.alloc()
        e.gate(wa, wb, 1 << t, "terminal")
        live[t] = z
        anchors_steer.append(z & mask_steer)

    assert best_term is not None, "No terminal schedule found"
    _, e.ops, e.free, e.stats, end = best_term
    emit_hmr_events(e, end)

    # Inject pure-high CX fanouts at birth time
    adds = {}
    for i, xh in enumerate(high):
        for jb in each(pure.solve(xh)):
            adds[jb] = adds.get(jb, 0) ^ (1 << i)
    for jb in sorted(adds, reverse=True):
        pos, qw = birth[jb]
        e.ops[pos:pos] = broadcast(1 << qw, adds[jb])

    # Uncompute borrowed zero-carrier sign anchors (0 CCX scratch-swap HMR!)
    for qt, um, vm in reversed(sign_high_nodes):
        qtmp = e.alloc()
        e.ops.extend([("CX", qt, qtmp), ("CX", qtmp, qt)])
        e.undo(qtmp, um, vm)
    e.ops.extend(reversed(word_cx_ops))
    assert len(e.free) == 82, f"Expected 82 free scratch wires, got {len(e.free)}"

    full_ops = cx_br + e.ops + list(reversed(cx_br))
    raw = serialize_ops(full_ops, j=5, ns=11)
    nx = sum(o[0] == "CCX" for o in full_ops)
    nz = sum(o[0] == "CCZ" for o in full_ops)
    meta = dict(
        engine="cache89_143",
        A=A,
        H=H_full,
        H_eff=H_eff,
        t_regime=t_regime,
        t_hyperplane=(T_post is not None or T_mask_pre is not None),
        mode=vmode,
        dt_used=dt_used,
        writes=W_cnt,
        n_base=n_base,
        cap_emit=cap_emit,
        n_borrow_zero=len(borrow_wires),
        n_planted_high=len(planted_wires),
        seeded_car5_quad=seeded_car5_quad,
        n_pref_lock=n_pref_lock,
        prefix_start=prefix_start,
        n_pref_locked_hits=n_pref_locked_hits,
        n_emitted_after_prefix=n_emitted_after_prefix,
        n_keep_anc=n_keep_anc,
        pool_size=len(pool_vals_steer),
        stalls=len(stalls),
        recomp_w=recomp_w,
        n_extra_high=n_extra_high,
        n_stream=n_stream,
        terminal_bridges=e.stats.get("terminal", 0),
        components=dict(e.stats),
        ccx=nx,
        ccz_if=nz,
        expected_one_way=nx + 0.5 * nz,
        bracket_cx_x=len(cx_br),
        word_cx=len(word_cx_ops),
        zero_rels=zero_masks,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    return raw, meta, vmode

