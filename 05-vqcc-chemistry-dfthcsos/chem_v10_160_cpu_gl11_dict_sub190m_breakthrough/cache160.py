# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #153 Generalized 3|8 Compiler (`cache89_153.py`) for ALL `A in [900..1536]`.

Extends `#143 cache89_143.py` with:
  1) Full `A in [900..1536]` (`ns in {10, 11}`) generality: fixed `cut` intersection bound for low `A`,
     general `n_pref_lock`, `ns`-aware `Emit153`/`basehi_153`, `pre_lift` feasibility check (`>= 34`
     residual DOF), and `post_rem1` (`A=1297, 1473`, any `A % 8 == 1`).
  2) `#148` `B0` Early-Anchor & Rolling Quadratic Protection generalized across ALL THREE regimes
     (`post_rem1`, `pre_lift`, `full`) — starts `B0` with `n_keep_anc = 4` (saving `-2..-3` early
     stream stalls!) and rolls 6 live-modulo-pending quadratic targets once the cache opens up!
  3) `#152` Batched `k`-Qubit Shared-Factor `CCZ_IF` Merging (`1 - 2^{-k}`) integrated directly into
     terminal cleanup (`combo_hmr_batched_cczif`), strictly beating BOTH unbatched `0.5*k` `CCZ_IF`
     and `1.000`-CCX terminal bridges!
"""
from __future__ import annotations

import ctypes
import itertools
import time

import numpy as np

from guard153 import NATIVE_100, peak_rss_bytes, setup_apache_paths

setup_apache_paths()
import compile_table as d
import engines as eng112
import window as w
from batched_cczif_153 import Emit153, broadcast_153, combo_hmr_batched_cczif, emit_hmr_events_v153
from gl11_shears import rotate_table, synthesize_affine_ops
from gl_general_153 import (
    basehi_153,
    detect_invariant_controls_153,
    pack_bits_35,
    solve_exact_terminal_lift_153,
    synthesize_word_basis_transform,
    unpack_bits_35,
)
from native import Lin, dot, each, pack
from verify153 import analyze_toffoli_expectation, serialize_ops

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
    """Exact post-prefix T-hyperplane extension for arbitrary `H_steer` when `A % (1<<low_bits) == 1`."""
    M = 1 << low_bits
    mask = (1 << H_steer) - 1
    pure = [pack(col) for col in delta_bits_35[::M].T]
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
    seed: int = 153,
    dt_targets: list[int] | None = None,
    beam: int = 128,
    restarts: int = 5,
    plane84_tries: int = 4,
    plane84_bw: int = 16,
) -> tuple[list[tuple], int]:
    """Solve minimum-write L=7 paired planes using `planes89.dll` (plane84) and `leader.dll`."""
    H, L, m = X_l7.shape
    assert L == 7
    M = X_l7[1:].reshape(H - 1, 7 * m)
    phi0 = d._gf2_nullspace(M)
    d_phi = len(phi0)
    if d_phi > 63:
        rng_p = np.random.default_rng(seed + 71)
        phi0 = phi0[rng_p.permutation(d_phi)[:63]]
        d_phi = 63

    if dt_targets is None:
        if d_phi >= 44:
            dt_targets = [20, 18, 16]
        elif d_phi >= 26:
            dt_targets = [18, 16]
        else:
            dt_targets = [16, 14]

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

        if m == 30 and dt <= 18:
            if dt == 18 and d_phi < 25 and 16 in dt_targets:
                continue
            out_s = np.zeros(256, dtype=np.uint64)
            out_y = np.zeros(256, dtype=np.uint32)
            out_z = np.zeros(256, dtype=np.uint32)
            out_qlo = np.zeros(32, dtype=np.uint64)
            out_qhi = np.zeros(32, dtype=np.uint64)
            npairs = ctypes.c_int(0)
            bw_l = min(96, beam)
            rs_l = min(4, restarts)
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


def compile_cache89_153(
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
    seed: int = 153,
    pose_seed: int | None = None,
    max_ccz: int = 8,
    gl11_M: np.ndarray | None = None,
    gl11_c: int = 0,
    allow_stalls: bool = True,
    seed_car5_quad_in_pool: bool = True,
    use_rolling_b0: bool = True,
    rolling_start: int | None = None,
    use_batched_cczif: bool = True,
    debug: bool = False,
) -> tuple[bytes, dict, str]:
    """Generalized `#153 cache89` 3|8 compiler for ALL `A in [900..1536]` (`H_8 <= 192`, `ns in {10,11}`)."""
    t0 = time.monotonic()
    A, j = prev.shape
    ns = 11  # #160 fixed public layout. Inner table uses q0..q9 only.
    assert j == 5 and A <= 1536 and ns in (10, 11), f"cache89_153 requires J=5, A<=1536, ns in (10,11); got A={A}"
    hi_bits = 10 - 3

    cx_br = []
    if gl11_M is not None:
        cx_br = synthesize_affine_ops(gl11_M, gl11_c)
        prev_r, _ = rotate_table(prev, gl11_M, gl11_c)
        nxt_r, _ = rotate_table(nxt, gl11_M, gl11_c)
    else:
        prev_r, nxt_r = prev, nxt

    delta_r = (prev_r ^ nxt_r).astype(np.uint8)
    det = detect_invariant_controls_153(prev_r, nxt_r, low_bits=3)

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
    else:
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

    if use_gauged_strict and not zero_masks and not planted_masks:
        gauged_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
        word_cx_ops, _, M_word = synthesize_word_basis_transform(gauged_masks, n_word_bits=35, word_offset=ns)
        borrow_wires: list[int] = []
        planted_wires: list[int] = []
    else:
        all_ctrl = zero_masks + planted_masks
        word_cx_ops, piv_qubits, M_word = synthesize_word_basis_transform(all_ctrl, n_word_bits=35, word_offset=ns)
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
    assert orig_rank == 30, f"cache89_153 targets dense m=30, got m={orig_rank}"

    # Determine T-hyperplane regime cleanly (with exact >= 34 DOF pre_lift guard!)
    t_regime = "full"
    T_mask_pre = None
    pre_dof = H_main - ((rem8 - 1) * orig_rank + (hi_bits + 1) + len(planted_vecs) + (5 if use_gauged_strict else 0))
    if use_t_hyperplane and rem8 == 1:
        t_regime = "post_rem1"
    elif use_t_hyperplane and 2 <= rem8 <= 5 and pre_dof >= 34:
        t_regime = "pre_lift"

    if t_regime in ("post_rem1", "pre_lift"):
        X_m, fan_m, _, _ = eng112.tensor(delta_t[: A - rem8], 8)
        pairs_raw, dt_used = solve_l7_pairs_best(X_m[:, 1:], fan_m, seed=seed + 79, dt_targets=dt_targets)
        if t_regime == "pre_lift":
            extra_t = list(planted_vecs)
            if use_gauged_strict:
                for k_l in range(5):
                    extra_t.append(high_init[7 * k_l + 6])
            lr = solve_exact_terminal_lift_153(
                delta_t, [pairs_raw], low_bits=3, extra_base_vecs=extra_t if extra_t else None
            )
            if lr is None and use_gauged_strict:
                # Retry without explicit extra_t (pure-high targets are already enforced via D_cols!)
                lr = solve_exact_terminal_lift_153(delta_t, [pairs_raw], low_bits=3, extra_base_vecs=None)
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

    e = Emit153(ns=ns, j=5)
    e.ops.extend(word_cx_ops)
    base = basehi_153(H_full, 3, 10)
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

    if borrow_wires:
        S_cur = d._span(live.values())
        cands = []
        for qa, qb in itertools.combinations(range(3, 10), 2):
            z = live[qa] & live[qb]
            if in_T_pre(z):
                cands.append((1 << qa, 1 << qb, z))
        hi_rng = 1 << hi_bits
        for _ in range(2048):
            if len(cands) >= len(borrow_wires) + 16:
                break
            ma = int(rng.integers(1, hi_rng)) << 3
            mb = int(rng.integers(1, hi_rng)) << 3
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
    free_steer = [v & mask_steer for v in base.values()]

    # Build ALL 4 nonlinear low qubits upfront
    _, low_plan = eng112.LOW[0]
    slots = []
    stack = []
    ll = Lin((x, 1 << j_i) for j_i, x in enumerate([85, 102, 120]))
    for am, bm, z in low_plan:
        am, bm = dot(am, [1, 2, 4] + slots), dot(bm, [1, 2, 4] + slots)
        t = e.scratch(am, bm, "low")
        stack.append((t, am, bm))
        slots.append(1 << t)
        assert ll.add(z, 1 << t)

    cap_emit = n_base + len(e.free)  # 92 (ns=11 planted/sign), 87 (ns=11 B0), +0/-1 for ns=10
    is_b0_strict = n_base < 12

    # Exact Over-Locking Deficit `delta` Theorem generalized for ALL A in [900..1536]!
    n_zero_stall = max(5, W_cnt - max(0, H_eff - n_base - 2) // 2)
    mgl = max_gap_lock if max_gap_lock is not None else (26 if (is_b0_strict and use_rolling_b0) else (25 if is_b0_strict else 26))
    if n_pref_lock is None:
        max_n_fit = max(6, (cap_emit - n_base - 14) // 2)
        n_pref_lock = min(max_n_fit, n_zero_stall)

    if prefix_start is None:
        gap0 = H_steer - 2 * cap_emit + 2 * n_pref_lock + 2
        delta_def = max(0, (gap0 - mgl + 1) // 2)
        prefix_start = max(n_base + 12, cap_emit - 2 * n_pref_lock + delta_def)
        # Ensure prefix_start leaves room for a meaningful pool and stays < cap_emit - 2
        prefix_start = min(prefix_start, cap_emit - 4)

    # `#148` Early-Anchor Protection on B0: use `n_keep_anc = 4` + rolling 6 quadratic targets after
    # `rolling_start` (instead of pinning 7 anchors from step 0 -> saves -2..-3.5 CCX on B0!)
    active_rolling_b0 = bool(is_b0_strict and use_rolling_b0)
    if n_keep_anc is None:
        if active_rolling_b0:
            n_keep_anc = 4
        elif is_b0_strict:
            n_keep_anc = 7
        else:
            b_nc_chk = [v for qw, v in base.items() if qw != 128]
            q_rk = len(d._span(list(base.values()) + [u & v for u, v in itertools.combinations(b_nc_chk, 2)]))
            n_keep_anc = 2 if q_rk >= 82 else 4

    # Estimate pool_size BEFORE choosing `cut` so `pool cap span(free + pairs[cut:])` ALWAYS >= n_keep_anc!
    base_nc = [qw for qw in base if qw != 128]
    quad_base_cands = []
    for qa, qb in itertools.combinations(base_nc, 2):
        zv = base[qa] & base[qb]
        if in_T_pre(zv):
            quad_base_cands.append((1 << qa, 1 << qb, zv))
    max_q_dim = len(d._span(free_steer + [zv & mask_steer for _, _, zv in quad_base_cands])) - n_base
    if pool_size is None:
        raw_pool = 36 if not is_b0_strict else 27
        pool_size = min(raw_pool, max(0, prefix_start - n_base - 2))
        if T_mask_pre is not None:
            pool_size = min(pool_size, max(8, max_q_dim + 12))
    else:
        pool_size = min(pool_size, max(0, prefix_start - n_base))

    if cut is None:
        # Exact intersection guarantee: pool_size + n_base + 2*(W_cnt - cut) - H_steer >= n_keep_anc + 1!
        max_cut_ok = (pool_size + n_base + 2 * W_cnt - H_steer - n_keep_anc - 2) // 2
        if not is_b0_strict:
            desired_cut = max(n_pref_lock + 10, 24)
            cut = min(desired_cut, max(n_pref_lock + 4, max_cut_ok))
        elif active_rolling_b0:
            # Matches #148's cut=19 on A=1473 (W=96, n_pref_lock=10, H=184 -> max_cut_ok=20)!
            desired_cut = max(n_pref_lock + 8, 19)
            cut = min(desired_cut, max(n_pref_lock + 4, max_cut_ok))
        else:
            cut = max(n_pref_lock + 6, max_cut_ok)
        cut = max(n_pref_lock + 2, min(cut, W_cnt - 2))

    # Order pairs via native C++ order_greedy_suf_192
    all_pair_steer = [z & mask_steer for p in pairs_raw for z in p[3:]]
    ord_arr = (ctypes.c_int * W_cnt)()
    p_sd = (seed + 503) if pose_seed is None else pose_seed
    _get_lead_lib().order_greedy_suf_192(
        W_cnt, len(free_steer), _pack192(free_steer), _pack192(all_pair_steer),
        min(W_cnt, n_pref_lock), 12000, p_sd, ord_arr,
    )
    pairs = [pairs_raw[int(ord_arr[i])] for i in range(W_cnt)]
    H_sub_steer = len(d._span(free_steer + all_pair_steer))
    lock_targets = [z & mask_steer for p in pairs[:n_pref_lock] for z in p[3:]]
    suf_targets = [z & mask_steer for p in pairs[n_pref_lock:] for z in p[3:]]
    all_targets = lock_targets + suf_targets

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
        assert hit and min(hit) >= e.public
        t = hit[0]
        for i in hit[1:]:
            live[i] ^= live[t]
            e.ops.append(("CX", t, i))
        ev = d._measure_single_quad(live, t, H_full)
        assert ev
        e.measure(t, [tuple(q for q in z if q != 128) for z in ev[2]])

    # PHASE 1: QUADRATIC POOL WHILE CACHE IS EMPTY
    pool_vals_steer: list[int] = []
    seeded_car5_quad = 0
    if is_b0_strict and use_gauged_strict and seed_car5_quad_in_pool and pool_size > 0:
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

    # Choose `n_keep_anc` anchors strictly inside `pool cap span(free + suffix[cut:])`
    suf_cut = free_steer + [z & mask_steer for p in pairs[min(cut, W_cnt - 1) :] for z in p[3:]]
    anc_cands = d._intersect_spans(pool_vals_steer, suf_cut, H_steer)
    anchors_steer = anc_cands[:n_keep_anc]
    if len(anchors_steer) < n_keep_anc:
        S_a = d._span(free_steer + anchors_steer)
        for pv in pool_vals_steer:
            if len(anchors_steer) >= n_keep_anc:
                break
            if d._add(S_a, pv) is None:
                anchors_steer.append(pv)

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
            val_u = dot(u, live)
            val_v = dot(v, live)
            e.gate(u ^ ll.solve(bm), v ^ ll.solve(am), o << ns, "writes")
            w.accumulate(high, val_u & val_v, o)
            w.accumulate(low, (am & bm) << 1, o)
            emitted_now += 1
        unemitted = still
        return emitted_now

    # PHASE 2: FILL CACHE TO `cap_emit` WITH OVER-LOCKING DEFICIT `delta`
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
            got = _steer_192(H_steer, live, rem_lock, rng, step_bud, 1)
            if got is not None:
                n_pref_locked_hits += 1
                if debug and gap_cur >= 20:
                    print(f"    [cache89_153] lock HIT d={d_cur} |rem|={len(rem_lock)} gap={gap_cur} steps={got[3]:,} t={time.monotonic()-t0:.1f}s", flush=True)
            elif debug:
                print(f"    [cache89_153] lock MISS d={d_cur} |rem|={len(rem_lock)} gap={gap_cur} bud={step_bud:,} -> +1 deficit", flush=True)
        if got is None:
            St = S_cur.copy()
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

    # PHASE 2.5: FOR `post_rem1` (rem8 == 1, e.g. A=1297, 1473), SOLVE EXACT `T_post`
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
                print(f"    [cache89_153] T_post solved! step={t_post_step} ep={W_cnt - len(unemitted)}/{n_pref_lock} t={time.monotonic()-t0:.1f}s", flush=True)

    # PHASE 3: STREAMING PHASE (+ `#148` GENERALIZED ROLLING QUADRATIC PROTECTION ON B0!)
    rolling: list[int] = []
    r_start = rolling_start if rolling_start is not None else max(24, min(48, (H_eff - cap_emit) // 2))
    n_stream = 0
    stalls = []
    n_emitted_after_prefix = W_cnt - len(unemitted)
    lock_set_phase3 = set(lock_pairs_active)
    while unemitted:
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

        # `#148` Rolling Quadratic Protection generalized across `post_rem1`, `pre_lift`, AND `full`!
        extra_roll: list[int] = []
        if active_rolling_b0 and n_stream >= r_start and not rem_lock_p3:
            if T_post is not None:
                pending_f = [_lift(v, T_post, H_steer) for v in R_vecs]
                lin_f = [_lift(v, T_post, H_steer) for v in free_steer + anchors_steer]
            else:
                pending_f = R_vecs
                lin_f = free_steer + anchors_steer
            if not rolling:
                # Activate once keep + anchors has comfortable room (or n_stream >= r_start + 8)
                cur_prot_dim = len(d._span(anchors_steer + ready_halves + keep_basis + free_steer))
                if cur_prot_dim <= len(live) - 3 or n_stream >= r_start + 8:
                    quad_f = [x & y for x, y in itertools.combinations(lin_f, 2)]
                    Q_sp = d._span(lin_f)
                    for z_r in d._intersect_spans(quad_f, list(live.values()) + pending_f, H_full):
                        if in_T_pre(z_r) and d._add(Q_sp, z_r) is None:
                            rolling.append(z_r)
                        if len(rolling) >= max(0, 10 - n_keep_anc):
                            break
                    if debug:
                        print(f"    [cache89_153] rolling_b0 armed at step={n_stream}: {len(rolling)} quad targets", flush=True)
            if rolling:
                L_mod = d._span(pending_f)
                for x_l in live.values():
                    d._add(L_mod, x_l, x_l)
                for z_r in rolling:
                    sol_r = d._solve(L_mod, z_r)
                    if sol_r is not None:
                        extra_roll.append(sol_r & mask_steer)

        protect = anchors_steer + extra_roll + live_in_L + ready_halves + keep_basis
        if len(d._span(protect + free_steer)) >= len(live):
            stalls.append(n_stream)
            if debug:
                print(
                    f"    [STALL #{len(stalls)}] step={n_stream} unem={len(unemitted)} "
                    f"dimR={len(d._span(R_vecs))} keep={len(keep_basis)} anc={len(anchors_steer)} "
                    f"roll={len(extra_roll)} inL={len(live_in_L)} remL={len(rem_lock_p3)}",
                    flush=True,
                )
            if not allow_stalls:
                raise ValueError(f"Stall at stream step {n_stream} (allow_stalls=False)")
        if not e.free:
            release_high(protect)

        got = None
        if rem_lock_p3:
            if T_post is not None:
                t_lk = [_lift(v, T_post, H_steer) for v in rem_lock_p3]
                got = _steer_192(H_full, live, t_lk, rng, stream_budget * 2, 1)
            else:
                got = _steer_192(H_steer, live, rem_lock_p3, rng, stream_budget * 2, 1)
        if got is None:
            S_s = d._lookup({qw: v & mask_steer for qw, v in live.items()})
            cur_1away = []
            cur_all = []
            pre_cut_unem = [pi for pi in unemitted if pi < cut]
            scan_unem = pre_cut_unem if pre_cut_unem else unemitted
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

            if not cur_1away and len(unemitted) >= 2:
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

    recomp_w = recomps

    # Finish pure low & uncompute all 4 low qubits
    for i, x_lo in enumerate(low):
        e.lin(ll.solve((x_lo ^ (255 if x_lo & 1 else 0)) >> 1), 1 << i)
    for t, am, bm in reversed(stack):
        e.undo(t, am, bm)

    # Complete any remaining pure-high directions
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

    # TERMINAL CLEANUP: 0-CCZ quadratic first, then `#152` Batched Shared-Factor CCZ_IF (`1 - 2^{-k}`)!
    best_term = None
    for br in range(12):
        res0 = combo_hmr_batched_cczif(base, live, H_full, max_cost=0.0, seed=seed + 37 * br)
        if res0 is not None:
            end0, _ = res0
            if best_term is None or float(br) < best_term[0]:
                best_term = (float(br), list(e.ops), set(e.free), dict(e.stats), end0)
            break
        if max_ccz > 0:
            rem_cap = min(float(max_ccz) * 0.5, (best_term[0] - br - 1e-6) if best_term is not None else 4.0)
            if rem_cap >= 0.5:
                resc = combo_hmr_batched_cczif(
                    base, live, H_full,
                    max_cost=rem_cap,
                    max_pair_tries=2400 if use_batched_cczif else 320,
                    seed=seed + 37 * br,
                    enable_batching=use_batched_cczif,
                )
                if resc is not None:
                    endc, c_extra = resc
                    if best_term is None or br + c_extra < best_term[0] - 1e-9:
                        best_term = (br + c_extra, list(e.ops), set(e.free), dict(e.stats), endc)
                    if c_extra < 1.0 - 1e-9:
                        # Strictly beats adding +1 bridge (`1.000` CCX) — unbeatable!
                        break
        if best_term is not None and br + 1 >= best_term[0] - 1e-9:
            break
        if not e.free:
            release_high(anchors_steer)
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
    emit_hmr_events_v153(e, end)

    # Inject pure-high CX fanouts at birth time (ns-aware!)
    adds = {}
    for i, xh in enumerate(high):
        for jb in each(pure.solve(xh)):
            adds[jb] = adds.get(jb, 0) ^ (1 << i)
    for jb in sorted(adds, reverse=True):
        pos, qw = birth[jb]
        e.ops[pos:pos] = broadcast_153(1 << qw, adds[jb], ns=ns)

    for qt, um, vm in reversed(sign_high_nodes):
        qtmp = e.alloc()
        e.ops.extend([("CX", qt, qtmp), ("CX", qtmp, qt)])
        e.undo(qtmp, um, vm)
    e.ops.extend(reversed(word_cx_ops))
    assert len(e.free) == 128 - e.public, f"Expected {128 - e.public} free scratch wires, got {len(e.free)}"

    full_ops = cx_br + e.ops + list(reversed(cx_br))
    raw = serialize_ops(full_ops, j=5, ns=ns)
    tstat = analyze_toffoli_expectation(full_ops)
    meta = dict(
        engine="cache89_153",
        A=A,
        ns=ns,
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
        rolling_b0_targets=len(rolling),
        pool_size=len(pool_vals_steer),
        stalls=len(stalls),
        recomp_w=recomp_w,
        n_extra_high=n_extra_high,
        n_stream=n_stream,
        terminal_bridges=e.stats.get("terminal", 0),
        components=dict(e.stats),
        ccx=tstat["ccx"],
        ccz_if=tstat["ccz_total"],
        ccz_batched_ks=tstat["ccz_batched_ks"],
        expected_one_way=float(tstat["expected_one_way"]),
        bracket_cx_x=len(cx_br),
        word_cx=len(word_cx_ops),
        zero_rels=zero_masks,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    return raw, meta, vmode

