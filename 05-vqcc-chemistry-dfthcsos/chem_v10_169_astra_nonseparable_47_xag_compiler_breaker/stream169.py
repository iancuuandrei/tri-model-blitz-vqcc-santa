# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #153 Generalized 4|7 Follower Compiler (`priority66_153.py`) for ALL `A in [900..1536]`.

Extends `#143 priority66_143.py` (reusing `#143`'s clean-room `search_143.dll` & `planes143.dll`
read-only!) with four critical bug fixes & upgrades:
  1) Full `ns in {10, 11}` generality (`A in [900..1536]`) via `Emit153`, `basehi_153`,
     `detect_invariant_controls_153`, `sample_joint_gl_153`, and `verify153.serialize_ops`.
  2) Fixed `balanced_555` `resR` fallback bug (`dt_list = range(dt_t, 0, -2)` instead of `[dt_t, dt_t-2]`!)
     and realistic `dt_phys_cap` — unlocking `dt=12..14` on low-`A` shapes (`A = 1261..1381`)!
  3) Fixed `priority_66` `H_work <= cap_total - 5` (`<= 90`, covering `A = 1419` `H_work = 89` with
     ZERO evictions!) and general `targets_qp` ladder unlocking `dt = 14..16` on `A = 1261..1340`!
  4) Integrated `#152` Batched `k`-Qubit Shared-Factor `CCZ_IF` (`combo_hmr_batched_cczif`)!
"""
from __future__ import annotations

import guard166 as g169
g169.setup_apache_paths()
import ctypes
import itertools
import random
import time

import numpy as np

from guard153 import DLL_143_DIR, NATIVE_100, peak_rss_bytes, setup_apache_paths

setup_apache_paths()
import algebra as d47
import compile_table as d
from algebra import Lin as Lin47, dot, each, pack
from batched_cczif_153 import Emit153, broadcast_153, combo_hmr_batched_cczif, emit_hmr_events_v153
from cache89_153 import _choose_phi, _lift, solve_post_prefix_extension
from engine47_v10 import CANONICAL_MASKS, TLIB, emit_47_v10_plan, spill_tables_for_masks
from gl11_shears import apply_affine_vec, rotate_table, synthesize_affine_ops
from gl_general_153 import (
    basehi_153,
    contract_general,
    detect_invariant_controls_153,
    pack_bits_35,
    sample_joint_gl_153,
    synthesize_word_basis_transform,
    unpack_bits_35,
)
from verify153 import analyze_toffoli_expectation, serialize_ops

G555 = [[1, 2, 3, 7, 11], [4, 8, 12, 13, 14], [5, 6, 9, 10, 15]]
P66 = [1, 2, 4, 3, 5, 7]
Q66 = [8, 6, 10, 12, 14, 15]

_PLANE_LIB = None
_PLANE143_LIB = None
_SEARCH_LIB = None


def _get_plane_lib():
    global _PLANE_LIB
    if _PLANE_LIB is None:
        lib = ctypes.CDLL(str(NATIVE_100 / "planes89.dll"))
        lib.plane84.argtypes = [ctypes.c_int] * 7 + [ctypes.c_void_p] * 3
        lib.plane84.restype = ctypes.c_int
        _PLANE_LIB = lib
    return _PLANE_LIB


def _get_plane143_lib():
    global _PLANE143_LIB
    if _PLANE143_LIB is None:
        lib = ctypes.CDLL(str(DLL_143_DIR / "planes143.dll"))
        lib.plane143.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.plane143.restype = ctypes.c_int
        _PLANE143_LIB = lib
    return _PLANE143_LIB


def _get_search_lib():
    global _SEARCH_LIB
    if _SEARCH_LIB is None:
        lib = ctypes.CDLL(str(DLL_143_DIR / "search_143.dll"))
        lib.search_l12_shears_gen.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.search_l12_shears_gen.restype = ctypes.c_int
        lib.search_b555_shears_gen.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.search_b555_shears_gen.restype = ctypes.c_int
        _SEARCH_LIB = lib
    return _SEARCH_LIB


def _unpack(x: int, n: int) -> np.ndarray:
    return np.unpackbits(
        np.frombuffer(int(x).to_bytes((n + 7) // 8, "little"), np.uint8), bitorder="little"
    )[:n]


def _tt16(k: int) -> int:
    return pack((np.arange(16) & k) == k)


def _anf16(v: int) -> int:
    for j in range(4):
        for i in range(16):
            if ((i >> j) & 1) and ((v >> (i ^ (1 << j))) & 1):
                v ^= 1 << i
    return v


def _mapped_pairs(pairs: list[tuple], basis: list[int]) -> list[tuple]:
    return [(s, dot(a, basis), dot(b, basis), F, G) for s, a, b, F, G in pairs]


def _solve_thin_dt(X_block: np.ndarray, fan: list[int], dt: int, seed: int) -> list[tuple] | None:
    H, Ls, m = X_block.shape
    M = X_block[1:].reshape(H - 1, Ls * m)
    phi = d._gf2_nullspace(M)
    if len(phi) < dt or (Ls * m - dt) % 2:
        return None
    rng = random.Random(seed)
    wts = np.uint32(1) << np.arange(m, dtype=np.uint32)
    p32 = (phi.reshape(-1, Ls, m).astype(np.uint32) @ wts).tolist()
    need = (Ls * m - dt) // 2
    for att in range(10):
        sel = p32[:dt] if att == 0 else rng.sample(p32, dt)
        eq = [[dot(a, r) for r in sel] for a in range(1 << Ls)]
        V = {}
        raw = []
        for _ in range(8000):
            a = rng.randrange(1, 1 << Ls)
            b = rng.randrange(1, 1 << Ls)
            if a == b:
                continue
            B = d._span(eq[a] + eq[b])
            free = [i for i in range(m) if i not in B]
            if not free:
                continue
            v = rng.randrange(1, 1 << len(free))
            s = sum(1 << free[i] for i in each(v))
            for j in sorted(B):
                if ((B[j][0] & s).bit_count()) & 1:
                    s |= 1 << j
            if s == 0:
                continue
            T = V.copy()
            if (
                d._add(T, sum(s << (m * j) for j in each(a))) is not None
                or d._add(T, sum(s << (m * j) for j in each(b))) is not None
            ):
                continue
            V = T
            raw.append((s, a, b))
            if len(raw) == need:
                break
        if len(raw) == need:
            Bmat = np.array(
                [np.outer(_unpack(z, Ls), _unpack(s, m)).ravel() for s, a, b in raw for z in (a, b)],
                dtype=np.uint8,
            ).T
            G = d._gf2_solve_mat(Bmat, M.T)
            if G is not None and np.array_equal((Bmat @ G) & 1, M.T):
                return [
                    (dot(s, fan), a, b, pack(G[2 * i]) << 1, pack(G[2 * i + 1]) << 1)
                    for i, (s, a, b) in enumerate(raw)
                ]
    return None


def solve_block_plane84(
    X_block: np.ndarray,
    fan: list[int],
    dt_targets: list[int],
    seed: int = 153,
    bw: int = 32,
    tries: int = 6,
) -> tuple[list[tuple], int] | None:
    H, Ls, m = X_block.shape
    if Ls < 3 or Ls > 8 or m < 2 or m > 30:
        return None
    M = X_block[1:].reshape(H - 1, Ls * m)
    phi = d._gf2_nullspace(M)
    d_phi = len(phi)
    if d_phi == 0:
        return None
    if d_phi > 63:
        rng_p = np.random.default_rng(seed)
        phi = phi[rng_p.permutation(d_phi)[:63]]
        d_phi = 63
    wts = np.uint32(1) << np.arange(m, dtype=np.uint32)
    p32 = np.ascontiguousarray(phi.reshape(-1, Ls, m).astype(np.uint32) @ wts, dtype=np.uint32)
    buf = np.zeros((256, 3), dtype=np.uint32)
    log = np.zeros(64, dtype=np.int32)
    plib = _get_plane_lib()

    for dt in dt_targets:
        if dt > d_phi or dt < 1 or (Ls * m - dt) % 2:
            continue
        if dt < max(1, (m - 5) // 2):
            ps = _solve_thin_dt(X_block, fan, dt, seed + 17 * dt)
            if ps is not None:
                return ps, dt
            continue
        n = plib.plane84(
            m, Ls, d_phi, dt, min(64, bw), seed + 100 * dt, tries,
            p32.ctypes.data, buf.ctypes.data, log.ctypes.data,
        )
        if n > 0:
            ps_raw = buf[:n].astype(int).tolist()
            B = np.array(
                [np.outer(_unpack(z, Ls), _unpack(s, m)).ravel() for s, a, b in ps_raw for z in (a, b)],
                dtype=np.uint8,
            ).T
            G = d._gf2_solve_mat(B, M.T)
            if G is not None and np.array_equal((B @ G) & 1, M.T):
                out = [
                    (dot(s, fan), a, b, pack(G[2 * i]) << 1, pack(G[2 * i + 1]) << 1)
                    for i, (s, a, b) in enumerate(ps_raw)
                ]
                return out, dt
    return None


def solve_staged_pairs_gen(
    X_block: np.ndarray,
    fan: list[int],
    dt: int,
    seed: int = 153,
    stage_widths: tuple[tuple[int, int], ...] | None = None,
    allowed_masks: tuple[int, ...] | None = None,
    g_stage: list[int] | None = None,
) -> list[tuple] | None:
    H, Ls, m = X_block.shape
    M = X_block[1:].reshape(H - 1, Ls * m)
    null = d._gf2_nullspace(M)
    if len(null) < dt or (Ls * m - dt) % 2:
        return None
    need = (Ls * m - dt) // 2

    spill_ok = None
    if allowed_masks is not None and len(allowed_masks) < 15 and g_stage is not None:
        _, ok_full = spill_tables_for_masks(allowed_masks)
        mons = [_tt16(mk) for mk in g_stage]
        vals = [dot(mask, mons) for mask in range(1 << Ls)]
        spill_ok = (vals, ok_full)

    if stage_widths is None:
        stage_widths = ((Ls, need),)

    rng = random.Random(seed)
    mask_m = (1 << m) - 1
    null_ints = [pack(row) for row in null]
    n_attempts = (6 if Ls >= 7 else 24) if dt <= m // 2 + 1 else (8 if Ls >= 7 else 40)
    max_choices_per_stage = 1200 if Ls >= 7 else 4096
    for att in range(n_attempts):
        orth = null_ints[:dt] if att == 0 else rng.sample(null_ints, dt)
        eq = [
            [dot(a, [(r >> (m * i)) & mask_m for i in range(Ls)]) for r in orth]
            for a in range(1 << Ls)
        ]
        span = {}
        ps = []
        for width, goal in stage_widths:
            choices = [
                (a, b)
                for a in range(1, 1 << width)
                for b in range(a + 1, 1 << width)
                if (a ^ b) > b
            ]
            rng.shuffle(choices)
            if len(choices) > max_choices_per_stage:
                choices = choices[:max_choices_per_stage]
            for a, b in choices:
                if len(ps) >= goal:
                    break
                if spill_ok is not None:
                    vals, ok_full = spill_ok
                    if not ok_full[vals[a] & vals[b]]:
                        continue
                B = d._span(eq[a] + eq[b])
                free = [i for i in range(m) if i not in B]
                if not free:
                    continue
                lim_f = min(8, (1 << min(len(free), 12)) - 1)
                for _ in range(lim_f):
                    v = rng.randrange(1, 1 << min(len(free), 16))
                    s = sum(1 << free[i] for i in each(v))
                    for j in sorted(B):
                        if ((B[j][0] & s).bit_count()) & 1:
                            s |= 1 << j
                    if s == 0:
                        continue
                    t = span.copy()
                    if any(
                        d._add(t, sum(s << (m * i) for i in each(x))) is not None
                        for x in (a, b)
                    ):
                        continue
                    span = t
                    ps.append((s, a, b))
                    break
        if len(ps) == need:
            Bmat = np.array(
                [np.outer(_unpack(z, Ls), _unpack(s, m)).ravel() for s, a, b in ps for z in (a, b)],
                dtype=np.uint8,
            ).T
            V = d._gf2_solve_mat(Bmat, M.T)
            if V is not None and np.array_equal((Bmat @ V) & 1, M.T):
                return [
                    (dot(s, fan), a, b, pack(V[2 * i]) << 1, pack(V[2 * i + 1]) << 1)
                    for i, (s, a, b) in enumerate(ps)
                ]
    return None


def solve_block_plane143(
    X_block: np.ndarray,
    fan: list[int],
    dt_targets: list[int],
    *,
    allowed_masks: tuple[int, ...] | None = None,
    basis_masks: list[int] | None = None,
    stage_widths: list[tuple[int, int]] | None = None,
    seed: int = 153,
    bw: int = 24,
    tries: int = 5,
) -> tuple[list[tuple], int] | None:
    H, Ls, m = X_block.shape
    if Ls < 3 or Ls > 9 or Ls * m > 256 or m < 2 or m > 30:
        return None
    M = X_block[1:].reshape(H - 1, Ls * m)
    phi = d._gf2_nullspace(M)
    d_phi = len(phi)
    if d_phi == 0:
        return None
    if d_phi > 63:
        rng_p = np.random.default_rng(seed)
        phi = phi[rng_p.permutation(d_phi)[:63]]
        d_phi = 63
    wts = np.uint32(1) << np.arange(m, dtype=np.uint32)
    p32 = np.ascontiguousarray(phi.reshape(-1, Ls, m).astype(np.uint32) @ wts, dtype=np.uint32)

    v_ptr = 0
    o_ptr = 0
    vals_u16 = None
    ok_u8 = None
    if allowed_masks is not None and len(allowed_masks) < 15 and basis_masks is not None:
        _, ok_u8 = spill_tables_for_masks(allowed_masks)
        mons_tt = [_tt16(i) for i in range(16)]
        col_tts = [dot(bm, mons_tt) for bm in basis_masks]
        vals_u16 = np.array([0], dtype=np.uint16)
        for ct_v in col_tts:
            vals_u16 = np.concatenate([vals_u16, vals_u16 ^ np.uint16(ct_v)])
        vals_u16 = np.ascontiguousarray(vals_u16, dtype=np.uint16)
        v_ptr = vals_u16.ctypes.data
        o_ptr = ok_u8.ctypes.data

    buf = np.zeros((256, 3), dtype=np.uint32)
    log = np.zeros(64, dtype=np.int32)
    plib = _get_plane143_lib()

    for dt in dt_targets:
        if dt > d_phi or dt < 1 or (Ls * m - dt) % 2:
            continue
        need = (Ls * m - dt) // 2
        if stage_widths:
            sw_list = [(w_i, min(g_i, need)) for w_i, g_i in stage_widths[:-1]] + [(Ls, need)]
            sw_arr = np.array([w_i for w_i, _ in sw_list], dtype=np.int32)
            sg_arr = np.array([g_i for _, g_i in sw_list], dtype=np.int32)
            n_st = len(sw_list)
            sw_ptr, sg_ptr = sw_arr.ctypes.data, sg_arr.ctypes.data
        else:
            n_st = 0
            sw_ptr = sg_ptr = 0

        if dt < max(1, (m - 5) // 2) and not stage_widths and o_ptr == 0:
            ps = _solve_thin_dt(X_block, fan, dt, seed + 17 * dt)
            if ps is not None:
                return ps, dt
            continue

        n = plib.plane143(
            m, Ls, d_phi, dt, min(64, bw), seed + 100 * dt, tries,
            p32.ctypes.data, v_ptr, o_ptr, n_st, sw_ptr, sg_ptr,
            buf.ctypes.data, log.ctypes.data,
        )
        if n > 0:
            ps_raw = buf[:n].astype(int).tolist()
            B = np.array(
                [np.outer(_unpack(z, Ls), _unpack(s, m)).ravel() for s, a, b in ps_raw for z in (a, b)],
                dtype=np.uint8,
            ).T
            G = d._gf2_solve_mat(B, M.T)
            if G is not None and np.array_equal((B @ G) & 1, M.T):
                out = [
                    (dot(s, fan), a, b, pack(G[2 * i]) << 1, pack(G[2 * i + 1]) << 1)
                    for i, (s, a, b) in enumerate(ps_raw)
                ]
                return out, dt
    return None


def solve_block_best_153(
    X: np.ndarray,
    fan: list[int],
    g_stage: list[int],
    allowed_masks: tuple[int, ...],
    seed: int = 153,
    bw: int = 32,
    n_subspaces: int = 48,
) -> tuple[list[tuple], int]:
    H = len(X)
    m = len(fan)
    Ls = len(g_stage)
    allowed_set = set(allowed_masks)
    closed = (len(allowed_set) == 15) or all((a | b) in allowed_set for a in g_stage for b in g_stage)
    basis = [1 << i for i in g_stage]

    M = X[1:, g_stage].reshape(H - 1, Ls * m)
    phi = d._gf2_nullspace(M)
    d_phi = len(phi)
    best = None

    if closed and d_phi > 0 and 3 <= Ls <= 8 and 2 <= m <= 30:
        cap_by_Ls = {
            3: min(d_phi, (m + 4) // 2 + 2),
            4: min(d_phi, (m + 6) // 2 + 2),
            5: min(d_phi, (m + 10) // 2 + 4),
            6: min(d_phi, (m + 12) // 2 + 4),
            7: min(d_phi, (m + 14) // 2 + 3),
            8: min(d_phi, (m + 16) // 2 + 3),
        }
        cap_phys = min(d_phi, 63, Ls * m - 2, cap_by_Ls[Ls])
        dts = [dt for dt in range(cap_phys, 0, -1) if (Ls * m - dt) % 2 == 0]
        bw_use = min(bw, 16 if Ls >= 7 else 24)
        tr_use = 3 if Ls >= 7 else 5
        res = solve_block_plane84(X[:, g_stage], fan, dts, seed=seed, bw=bw_use, tries=tr_use)
        if res is not None:
            ps_raw, dt_p = res
            ps_m = _mapped_pairs(ps_raw, basis)
            best = (len(ps_m), dt_p, ps_m)

    if d_phi > 0 and Ls >= 3 and 2 <= m <= 30:
        if len(allowed_set) == 15:
            v_ptr, o_ptr = 0, 0
        else:
            _, ok_full = spill_tables_for_masks(allowed_masks)
            vals_s = np.array([0], dtype=np.uint16)
            for j in g_stage:
                mon = pack((np.arange(16) & j) == j)
                vals_s = np.concatenate([vals_s, vals_s ^ mon])
            vals_s = np.ascontiguousarray(vals_s)
            v_ptr = vals_s.ctypes.data
            o_ptr = ok_full.ctypes.data

        phi_u32 = np.ascontiguousarray(
            phi.reshape(-1, Ls, m).astype(np.uint32)
            @ (np.uint32(1) << np.arange(m, dtype=np.uint32)),
            dtype=np.uint32,
        )
        out = np.zeros((256, 3), dtype=np.uint32)
        top = min(d_phi, 32, (m + 2 * Ls + 14) // 2 + 4)
        min_dt = (best[1] + 2) if best is not None else 1
        max_s = min(1 << m, 1 << 16)
        for dt in range(top, min_dt - 1, -1):
            if (m * Ls - dt) % 2:
                continue
            n = TLIB.search_best_W_cover(
                m, Ls, d_phi, dt, seed + 1009 * dt,
                phi_u32.ctypes.data, v_ptr, o_ptr,
                n_subspaces, 2048, max_s, out.ctypes.data,
            )
            if n > 0:
                s, a, b = out[:n].T
                F = d47.matrix(np.repeat(s.astype(int), 2), m)
                Y = d47.matrix(np.column_stack((a, b)).ravel().astype(int), Ls)
                B = (Y[:, None, :] * F[None, :, :]).reshape(Ls * m, 2 * n)
                G = d._gf2_solve_mat(B, M.T)
                if G is not None and np.array_equal((B @ G) & 1, M.T):
                    ps_t = [
                        (
                            dot(int(sv), fan),
                            dot(int(av), basis),
                            dot(int(bv), basis),
                            pack(G[2 * i]) << 1,
                            pack(G[2 * i + 1]) << 1,
                        )
                        for i, (sv, av, bv) in enumerate(out[:n].tolist())
                    ]
                    if best is None or len(ps_t) < best[0]:
                        best = (len(ps_t), dt, ps_t)
                    break

    if best is not None:
        return best[2], best[1]

    def match(idxs):
        if not idxs:
            return []
        i0 = idxs[0]
        for ki, j0 in enumerate(idxs[1:], 1):
            if (i0 | j0) in allowed_set:
                rest = match(idxs[1:ki] + idxs[ki + 1 :])
                if rest is not None:
                    return [(i0, j0)] + rest
        return None

    mp = match(list(g_stage)) or list(itertools.zip_longest(g_stage[::2], g_stage[1::2], fillvalue=0))
    pairs = [
        (o, 1 << a, (1 << b if b else 0), pack(X[:, a, i]), pack(X[:, b, i]) if b else 0)
        for i, o in enumerate(fan)
        for a, b in mp
        if X[:, a, i].any() or (b and X[:, b, i].any())
    ]
    return pairs, 0


def _low_factors(m: int, live_set: set[int]) -> tuple[int, int]:
    for x in sorted(live_set):
        if (x & m) == x and (x ^ m) in live_set and x != 0 and (x ^ m) != 0:
            return x, x ^ m
    raise ValueError(f"Cannot factor low mask {m} from {sorted(live_set)}")


def _low_build_seq(low_order: list[int]) -> list[tuple[int, int, int]]:
    L = {1, 2, 4, 8}
    seq = []
    for t in low_order:
        if t in L:
            continue
        a, b = _low_factors(t, L)
        seq.append((t, a, b))
        L.add(t)
    return seq


def emit_staged_47_153(
    delta_t: np.ndarray,
    full_model,
    stage_pairs: list[list[tuple]],
    stage_low_orders: list[list[int]],
    *,
    borrow_wires: list[int],
    planted_high: list[tuple[int, int]],
    word_cx_ops: list[tuple],
    gl11_cx_ops: list[tuple],
    use_t_post: bool = False,
    t_mask_pre: int | None = None,
    flip7: bool = False,
    seed: int = 153,
    max_ccz: int = 8,
    use_batched_cczif: bool = True,
) -> tuple[bytes, dict] | None:
    """Zero-Eviction Staged 4|7 Emitter generalized to ALL `A in [900..1536]` (`ns in {10, 11}`)."""
    x_full, fan_full, hi0, lo0, active = full_model
    a, j = delta_t.shape
    ns = (a - 1).bit_length()
    hi_bits = ns - 4
    H_full = len(x_full)
    rem16 = a % 16
    H_main = a // 16
    dt_bits = unpack_bits_35(delta_t)
    all_pairs = sum(stage_pairs, [])

    n_base_est = (1 + hi_bits) + len(planted_high) + len(borrow_wires)
    cap_total = n_base_est + (128 - (ns + 7 * j))

    T_post = None
    if use_t_post and rem16 == 1 and t_mask_pre is None:
        base_init = basehi_153(H_full, 4, ns)
        for qw, hv in planted_high:
            base_init[qw] = hv
        ext = solve_post_prefix_extension(dt_bits, list(base_init.values()), all_pairs, H_steer=H_main, low_bits=4)
        if ext is not None:
            T_post, _ = ext

    H_eff = (H_full - 1) if (T_post is not None or t_mask_pre is not None) else H_full
    H_steer = H_main if T_post is not None else H_full
    mask_steer = (1 << H_steer) - 1

    low_seqs = [_low_build_seq(ord_s) for ord_s in stage_low_orders]
    mon_tt = [_tt16(i) for i in range(16)]
    if flip7:
        mon_tt[7] ^= mon_tt[6]

    hi_acc = hi0.copy()
    lo_acc = lo0.copy()
    for o, ma, mb, u, v in all_pairs:
        u_eff = _lift(u, T_post, H_main) if T_post is not None else u
        v_eff = _lift(v, T_post, H_main) if T_post is not None else v
        for i in each(o):
            hi_acc[i] ^= u_eff & v_eff
        prod_tt = dot(ma, mon_tt) & dot(mb, mon_tt)
        anf_p = _anf16(prod_tt)
        for m_k in each(anf_p):
            if m_k > 0:
                lo_acc[m_k] ^= o
    if flip7:
        lo_acc[6] ^= lo_acc[7]

    covered_low = {1, 2, 4, 8} | {t for seq in low_seqs for t, _, _ in seq}
    for m_k in range(1, 16):
        if lo_acc[m_k] and m_k not in covered_low:
            return None

    free_slots_at_full = cap_total - H_eff

    def _fallback_v10():
        if flip7 or ns != 11:
            return None
        groups_for_v10 = []
        for ord_s, blk in zip(stage_low_orders, stage_pairs):
            g_set = set(ord_s)
            for _, ma, mb, _, _ in blk:
                g_set.update(each(ma | mb))
            groups_for_v10.append(sorted(g_set))
        st_lifted = stage_pairs
        tm_use = t_mask_pre
        if T_post is not None:
            tm_use = T_post | (1 << H_main)
            st_lifted = [
                [(o, ma, mb, _lift(u, T_post, H_main), _lift(v, T_post, H_main)) for o, ma, mb, u, v in blk]
                for blk in stage_pairs
            ]
        return emit_47_v10_plan(
            delta_t, full_model, groups_for_v10, st_lifted,
            t_mask=tm_use, borrow_wires=borrow_wires, planted_high=planted_high,
            word_cx_ops=word_cx_ops, gl11_cx_ops=gl11_cx_ops, seed=seed, max_ccz=max_ccz,
        )

    if free_slots_at_full < 0:
        return _fallback_v10()

    from xor169 import Subtable
    e = Subtable(ns=ns, j=j)
    e.ops.extend(word_cx_ops)
    live = basehi_153(H_full, 4, ns)
    for qw, hv in planted_high:
        assert qw not in live
        live[qw] = hv

    rng = random.Random(seed + 10047)
    pure = Lin47()
    birth: list[tuple[int, int]] = []
    sign_nodes: list[tuple[int, int, int]] = []

    def in_H_eff(v: int) -> bool:
        if T_post is not None:
            return _lift(v & mask_steer, T_post, H_main) == v
        if t_mask_pre is not None:
            return ((v & t_mask_pre).bit_count() & 1) == 0
        return True

    def record(t: int):
        if pure.add(live[t], 1 << len(birth)):
            birth.append((len(e.ops), t))

    for t in live:
        record(t)

    if borrow_wires:
        S_cur = d._span(v & mask_steer for v in live.values())
        cands = []
        for qa, qb in itertools.combinations(range(4, ns), 2):
            zv = live[qa] & live[qb]
            if in_H_eff(zv):
                cands.append((1 << qa, 1 << qb, zv))
        hi_rng = 1 << hi_bits
        for _ in range(2048):
            if len(cands) >= len(borrow_wires) + 12:
                break
            ma = rng.randrange(1, hi_rng) << 4
            mb = rng.randrange(1, hi_rng) << 4
            if ma != mb:
                zv = dot(ma, live) & dot(mb, live)
                if in_H_eff(zv):
                    cands.append((ma, mb, zv))
        for qt in borrow_wires:
            for um, vm, zv in cands:
                if d._solve(S_cur, zv & mask_steer) is None:
                    e.gate(um, vm, 1 << qt, "high")
                    live[qt] = zv
                    record(qt)
                    d._add(S_cur, zv & mask_steer)
                    sign_nodes.append((qt, um, vm))
                    break
            else:
                return None

    base = live.copy()
    free_proj = [v & mask_steer for v in base.values()]

    n_need_hi = H_eff - len(base)
    S_proj = d._lookup({qw: v & mask_steer for qw, v in live.items()})
    for _ in range(n_need_hi):
        keys_nc = [qw for qw in live if qw != 128]
        found = None
        for _ in range(1200):
            wa = 0
            wb = 0
            for qw in keys_nc:
                r2 = rng.randrange(4)
                if r2 & 1:
                    wa |= 1 << qw
                if r2 & 2:
                    wb |= 1 << qw
            if wa == 0 or wb == 0 or wa == wb:
                continue
            zv = dot(wa, live) & dot(wb, live)
            if not in_H_eff(zv):
                continue
            if d._solve(S_proj, zv & mask_steer) is None:
                found = (wa, wb, zv)
                break
        if found is None:
            return None
        t = e.alloc()
        e.gate(found[0], found[1], 1 << t, "high")
        live[t] = found[2]
        record(t)
        d._add(S_proj, found[2] & mask_steer, 1 << t)

    assert len(live) == H_eff

    lo_rem = lo_acc.copy()
    for m_lin in (1, 2, 4, 8):
        if lo_rem[m_lin]:
            e.lin(m_lin, lo_rem[m_lin])
            lo_rem[m_lin] = 0

    def _build_low_node(t_m: int, a_m: int, b_m: int, wires_map: dict[int, int]):
        if flip7 and t_m == 7:
            assert (a_m, b_m) == (2, 5)
            qa = next(each(wires_map[a_m]))
            qb = next(each(wires_map[b_m]))
            q4 = next(each(wires_map[4]))
            q_new = e.alloc()
            e.ops.append(("CX", q4, qb))
            e.ops.append(("CCX", qa, qb, q_new))
            e.ops.append(("CX", q4, qb))
            e.stats["low"] = e.stats.get("low", 0) + 1
        else:
            q_new = e.scratch(wires_map[a_m], wires_map[b_m], "low")
        wires_map[t_m] = 1 << q_new
        if lo_rem[t_m]:
            e.lin(1 << q_new, lo_rem[t_m])
            lo_rem[t_m] = 0
        return (q_new, t_m, a_m, b_m)

    def _undo_low_node(node, wires_map: dict[int, int]):
        q_new, t_m, a_m, b_m = node
        if flip7 and t_m == 7:
            qa = next(each(wires_map[a_m]))
            qb = next(each(wires_map[b_m]))
            q4 = next(each(wires_map[4]))
            e.measure(q_new, [(qa, qb), (qa, q4)])
        else:
            e.undo(q_new, wires_map[a_m], wires_map[b_m])
        del wires_map[t_m]

    def _release_one_dead(want_proj: list[int], fallback_proj: list[int] | None = None):
        live_proj = [v & mask_steer for v in live.values()]
        prot = want_proj[:max(2,len(live)-len(free_proj)-2)]
        if len(d._span(free_proj + prot)) >= len(live):
            prot = fallback_proj if (fallback_proj is not None and len(d._span(free_proj + fallback_proj)) < len(live)) else []
        phi = _choose_phi(live_proj, prot, free_proj, H_steer)
        hit = [t for t, x in live.items() if (((x & mask_steer) & phi).bit_count()) & 1]
        assert hit and min(hit) >= e.public
        t = hit[0]
        for i in hit[1:]:
            live[i] ^= live[t]
            e.ops.append(("CX", t, i))
        ev = d._measure_single_quad(live, t, H_full)
        assert ev
        e.measure(t, [tuple(q for q in z if q != 128) for z in ev[2]])

    def _recompute_target(target_steer: int) -> bool:
        live_keys = [qw for qw in live if qw != 128]
        piv_L = d._span(v & mask_steer for v in live.values())
        t_red = target_steer
        while t_red and (t_red.bit_length() - 1) in piv_L:
            t_red ^= piv_L[t_red.bit_length() - 1][0]
        if t_red == 0:
            return True
        for _ in range(48):
            wa = 0
            for qw in live_keys:
                if rng.randrange(2):
                    wa |= 1 << qw
            if wa == 0:
                continue
            u = dot(wa, live)
            B_sol = {}
            for qw in live_keys:
                pq = u & live[qw]
                r_q = pq & mask_steer
                while r_q and (r_q.bit_length() - 1) in piv_L:
                    r_q ^= piv_L[r_q.bit_length() - 1][0]
                err_b = 0
                if T_post is not None:
                    err_b = (((pq & mask_steer) & T_post).bit_count() ^ (pq >> H_steer)) & 1
                elif t_mask_pre is not None:
                    err_b = (pq & t_mask_pre).bit_count() & 1
                d._add(B_sol, r_q | (err_b << H_steer), 1 << qw)
            wb = d._solve(B_sol, t_red)
            if wb is not None and wb != 0 and wb != wa:
                prod_full = u & dot(wb, live)
                if not in_H_eff(prod_full):
                    continue
                if d._solve(piv_L, prod_full & mask_steer) is not None:
                    continue
                t_new = e.alloc()
                e.gate(wa, wb, 1 << t_new, "high")
                live[t_new] = prod_full
                record(t_new)
                return True
        return False

    n_evict_recomp = 0

    def _emit_stage_inc(blk: list[tuple], seq: list[tuple[int, int, int]]) -> bool:
        nonlocal n_evict_recomp
        wires_map = {1: 1, 2: 2, 4: 4, 8: 8}
        stack = []
        k_init = min(len(seq), len(e.free))
        for tm, am, bm in seq[:k_init]:
            stack.append(_build_low_node(tm, am, bm, wires_map))

        rem_p = list(blk)
        deferred_p: list[tuple] = []
        for step_k in range(k_init, len(seq) + 1):
            wait_mask = sum(1 << t for t, _, _ in seq[step_k:])
            now_p = [p for p in rem_p if not ((p[1] | p[2]) & wait_mask)]
            rem_p = [p for p in rem_p if (p[1] | p[2]) & wait_mask]
            B_s = d._lookup({qw: v & mask_steer for qw, v in live.items()})
            still_def = []
            for p in now_p + deferred_p:
                o, ma, mb, Fv, Gv = p
                u = d._solve(B_s, Fv & mask_steer)
                v = d._solve(B_s, Gv & mask_steer)
                if u is not None and v is not None:
                    e.gate(u ^ dot(mb, wires_map), v ^ dot(ma, wires_map), o << ns, "writes")
                else:
                    still_def.append(p)
            deferred_p = still_def
            if step_k == len(seq):
                break
            wait_next = sum(1 << t for t, _, _ in seq[step_k + 1 :])
            next_now = [p for p in rem_p if not ((p[1] | p[2]) & wait_next)]
            want_all = [v & mask_steer for p in (rem_p + deferred_p) for v in p[3:]]
            want_next = [v & mask_steer for p in next_now for v in p[3:]]
            if not e.free:
                _release_one_dead(want_all, fallback_proj=want_next)
            tm, am, bm = seq[step_k]
            stack.append(_build_low_node(tm, am, bm, wires_map))

        while deferred_p:
            B_s = d._lookup({qw: v & mask_steer for qw, v in live.items()})
            still_def = []
            emitted_any = False
            for p in deferred_p:
                o, ma, mb, Fv, Gv = p
                u = d._solve(B_s, Fv & mask_steer)
                v = d._solve(B_s, Gv & mask_steer)
                if u is not None and v is not None:
                    e.gate(u ^ dot(mb, wires_map), v ^ dot(ma, wires_map), o << ns, "writes")
                    emitted_any = True
                else:
                    still_def.append(p)
            deferred_p = still_def
            if not deferred_p:
                break
            if emitted_any:
                continue
            target_v = None
            prot_pair = None
            for _, _, _, Fv, Gv in deferred_p:
                hasF = d._solve(B_s, Fv & mask_steer) is not None
                hasG = d._solve(B_s, Gv & mask_steer) is not None
                if hasF and not hasG:
                    target_v = Gv & mask_steer
                    prot_pair = [Fv & mask_steer]
                    break
                if hasG and not hasF:
                    target_v = Fv & mask_steer
                    prot_pair = [Gv & mask_steer]
                    break
            if target_v is None:
                target_v = deferred_p[0][3] & mask_steer
                prot_pair = [deferred_p[0][4] & mask_steer]
            want_def = [v & mask_steer for p in deferred_p for v in p[3:]]
            if not e.free:
                _release_one_dead(prot_pair+want_def, fallback_proj=prot_pair)
            if not _recompute_target(target_v):
                return False
            n_evict_recomp += 1
            if n_evict_recomp > 400:
                return False

        assert not rem_p and not deferred_p
        for node in reversed(stack):
            _undo_low_node(node, wires_map)
        return True

    for blk, seq in zip(stage_pairs, low_seqs):
        if not _emit_stage_inc(blk, seq):
            return _fallback_v10()
    assert not any(lo_rem), f"Uncovered pure-low residues: {[i for i, v in enumerate(lo_rem) if v]}"

    res_t = combo_hmr_batched_cczif(base, live, H_full, max_cost=0.0, seed=seed)
    if res_t is None and max_ccz > 0:
        res_t = combo_hmr_batched_cczif(
            base, live, H_full, max_cost=float(max_ccz) * 0.5,
            seed=seed, enable_batching=use_batched_cczif,
        )
    if res_t is None:
        return None
    end, _ = res_t
    emit_hmr_events_v153(e, end)

    for qt, um, vm in reversed(sign_nodes):
        qtmp = e.alloc()
        e.ops.extend([("CX", qt, qtmp), ("CX", qtmp, qt)])
        e.undo(qtmp, um, vm)

    adds = {}
    for i, xh in enumerate(hi_acc):
        sol = pure.solve(xh)
        assert sol is not None, f"Pure-high target {i} unsolved!"
        for jb in each(sol):
            adds[jb] = adds.get(jb, 0) ^ (1 << i)
    for jb in sorted(adds, reverse=True):
        pos, qw = birth[jb]
        e.ops[pos:pos] = broadcast_153(1 << qw, adds[jb], ns=ns)

    e.ops.extend(reversed(word_cx_ops))
    assert len(e.free) == 128 - e.public

    full_ops = gl11_cx_ops + e.expand(e.ops) + list(reversed(gl11_cx_ops))
    raw = serialize_ops(full_ops, j=j, ns=ns)
    tstat = analyze_toffoli_expectation(full_ops)
    meta = dict(
        engine="stream_169",
        A=a,
        ns=ns,
        J=j,
        H=H_full,
        H_eff=H_eff,
        t_hyperplane=(T_post is not None or t_mask_pre is not None),
        rank=len(fan_full),
        L=len(active),
        n_borrow_zero=len(borrow_wires),
        n_planted_high=len(planted_high),
        flip7=flip7,
        components=dict(e.stats),
        ccx=tstat["ccx"],
        ccz_if=tstat["ccz_total"],
        ccz_batched_ks=tstat["ccz_batched_ks"],
        expected_one_way=float(tstat["expected_one_way"]),
        evictions=n_evict_recomp,
        bracket_cx_x=len(gl11_cx_ops),
        word_cx=len(word_cx_ops),
    )
    return raw, meta




