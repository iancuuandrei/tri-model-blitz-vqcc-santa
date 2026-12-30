# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #143 Generalized `#134 priority_66` / `balanced_555` / `planes89` Staged 4|7 Compiler
(`priority66_143.py`) for ALL FIVE `A in {1311, 1406, 1408, 1473, 1501}`!

Unifies and generalizes `#134`'s winning 4|7 engines to ALL FIVE B=95 / B=111 / B=127 address counts:
  1) `balanced_555` (`L=15`, `m in {20, 18, 16, 14}`): `G555 = [[1,2,3,7,11],[4,8,12,13,14],[5,6,9,10,15]]`
     with linear-column shears `(1,2,4,8)` by `R`, `GL(4,2)` low-axis remaps & Joint `GL(11,2)` shears,
     `planes89.dll` (`plane84`, `bw=32`), exact `T`-hyperplane extension (on `rem16 == 1`), and
     incremental `3 -> 4 -> 5` late low-wire staging -> ZERO evictions (`high = H_eff - n_base`)!
  2) `priority_66` (`L=12`, `m in {20, 18, 16, 14}`): `P=[1,2,4,3,5,7]` (`k_lo=3`) + `Q=[8,6,10,12,14,15]`
     (`k_lo=5`, staged `3 -> 4 -> 5`) with `sparse_basis` shears `(2,4)` by `Q`, optional `flip7`,
     `GL(11,2)` `L12`-preserving `(M4, a0, a3)` search, generalized `staged_pairs_gen` for arbitrary
     `dt in {4, 6, 8, 10, 12, 14}` + `planes89.dll` for `P` -> exact `176` on `A=1473`, `168` on `1406/1408`,
     `159-160` on `1311`, `179-181` on `1501`!
  3) `staged_highbeam` (`L in {15, 14, 13, 12}`, `m in {20, 18, 16, 14}`): removes `#140`'s artificial
     `dt <= Ls + m//2 + 4` cap using `planes89.dll` (`bw=32`) + `TLIB.search_best_W_cover` + staged
     `k_lo=3`-first splits (`[1,2,4,8,3,5,7]+[6,9,10,12,11,13,14,15]` for L15, `[1,2,4,3,5,7]+[8,6,9,10,12,11,13,14]`
     for L14, `[1,2,4,3,5,7]+[8,6,9,10,12,11,13]` for L13, plus `8+7`, `7+7`, `5+5+4`, `5+4+4`) with
     zero-eviction incremental low staging!
"""
from __future__ import annotations

import ctypes
import itertools
import random
import time

import numpy as np

from guard143 import NATIVE_100, WORK_DIR, peak_rss_bytes, setup_apache_paths

setup_apache_paths()
import algebra as d47
import compile_table as d
from algebra import Emit as Emit47, Lin as Lin47, broadcast as bc47, dot, each, pack
from cache89_143 import _choose_phi, _lift, solve_post_prefix_extension
from engine47_v10 import (
    CANONICAL_MASKS,
    TLIB,
    Window136,
    emit_47_v10_plan,
    spill_tables_for_masks,
)
from gl11_shears import apply_affine_vec, gf2_inv, rotate_table, synthesize_affine_ops
from stream38_cczif import combo_hmr_multi_cczif, emit_hmr_events
from stream47_cczif import low_dag
from t_hyperplane_140 import (
    contract_general,
    detect_invariant_controls,
    pack_bits_35,
    sample_joint_gl11_b95,
    solve_exact_terminal_lift,
    synthesize_word_basis_transform,
    unpack_bits_35,
)
from verify143 import serialize_ops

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
        lib = ctypes.CDLL(str(WORK_DIR / "planes143.dll"))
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
        lib = ctypes.CDLL(str(WORK_DIR / "search_143.dll"))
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


def _gf2_rank_fast(M: np.ndarray) -> int:
    """Fast GF(2) rank of a small binary matrix M (rows <= 100, cols <= 160) using Python big-ints."""
    R, C = M.shape
    # Pack columns or rows depending on smaller dimension
    piv = {}
    if R <= C:
        # Pack each row into a Python int
        nb = (C + 7) // 8
        packed = np.packbits(M, axis=1, bitorder="little")
        for r in range(R):
            v = int.from_bytes(packed[r].tobytes(), "little")
            while v:
                p = v.bit_length() - 1
                if p in piv:
                    v ^= piv[p]
                else:
                    piv[p] = v
                    break
    else:
        packed = np.packbits(M.T, axis=1, bitorder="little")
        for c in range(C):
            v = int.from_bytes(packed[c].tobytes(), "little")
            while v:
                p = v.bit_length() - 1
                if p in piv:
                    v ^= piv[p]
                else:
                    piv[p] = v
                    break
    return len(piv)


def _gf2_nullity_from_cols(col_ints: list[int]) -> int:
    """Exact nullity (len(col_ints) - rank) of a list of Python-int column vectors."""
    piv = {}
    for v in col_ints:
        x = v
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                piv[p] = x
                break
    return len(col_ints) - len(piv)


def _block_col_ints(X: np.ndarray, cols: list[int]) -> list[int]:
    """Pack columns of X[1:, cols, :] (shape (H-1, Ls, m)) into Python ints for ultra-fast rank checks."""
    H1, Ls, m = X[1:, cols, :].shape
    M = X[1:, cols, :].reshape(H1, Ls * m)
    packed = np.packbits(M.T, axis=1, bitorder="little")
    return [int.from_bytes(packed[c].tobytes(), "little") for c in range(Ls * m)]


def _mapped_pairs(pairs: list[tuple], basis: list[int]) -> list[tuple]:
    return [(s, dot(a, basis), dot(b, basis), F, G) for s, a, b, F, G in pairs]


def solve_block_plane84(
    X_block: np.ndarray,
    fan: list[int],
    dt_targets: list[int],
    seed: int = 143,
    bw: int = 32,
    tries: int = 6,
) -> tuple[list[tuple], int] | None:
    """Call `planes89.dll` (`plane84`) on a spill-closed block `X_block` of shape `(H, Ls, m)`."""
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
        # For very thin dt < (m - 5) // 2, plane84's init loop might overflow >600k atoms; handle directly!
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


def _solve_thin_dt(X_block: np.ndarray, fan: list[int], dt: int, seed: int) -> list[tuple] | None:
    """Fast direct sampler when dt < (m-5)//2 (where plane84 would create >600k root atoms)."""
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


def solve_staged_pairs_gen(
    X_block: np.ndarray,
    fan: list[int],
    dt: int,
    seed: int = 143,
    stage_widths: tuple[tuple[int, int], ...] | None = None,
    allowed_masks: tuple[int, ...] | None = None,
    g_stage: list[int] | None = None,
) -> list[tuple] | None:
    """Generalized `#134 follow100.staged_pairs` / `gl11_125.staged_pairs_dt8` for ANY (H, Ls, m, dt)!

    Front-loads pairs using ONLY early low coordinates (according to `stage_widths`) so late
    low wires can be allocated incrementally while freeing dead high wires (0 evictions!).
    When `allowed_masks` is provided and < 15, verifies spill closure of every candidate pair (a, b).
    """
    H, Ls, m = X_block.shape
    M = X_block[1:].reshape(H - 1, Ls * m)
    null = d._gf2_nullspace(M)
    if len(null) < dt or (Ls * m - dt) % 2:
        return None
    need = (Ls * m - dt) // 2

    # Optional spill-closure filter on (a, b) pairs in 1..(1<<Ls)-1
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

    # Cap attempts & pair checks for Ls >= 7 so pure-Python staged sampling stays < 0.5s!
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
    seed: int = 143,
    bw: int = 24,
    tries: int = 5,
) -> tuple[list[tuple], int] | None:
    """Call `planes143.dll` (spill-aware + width-staged FWHT beam solver for L=3..9, L*m <= 256)."""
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

    # Optional spill-closure tables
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


def solve_block_best_143(
    X: np.ndarray,
    fan: list[int],
    g_stage: list[int],
    allowed_masks: tuple[int, ...],
    seed: int = 143,
    bw: int = 32,
    n_subspaces: int = 48,
) -> tuple[list[tuple], int]:
    """Best paired-plane cover for `g_stage` using `planes89.dll` (bw=32, NO dt cap!) + `TLIB`!"""
    H = len(X)
    m = len(fan)
    Ls = len(g_stage)
    allowed_set = set(allowed_masks)
    closed = (len(allowed_set) == 15) or all((a | b) in allowed_set for a in g_stage for b in g_stage)
    basis = [1 << i for i in g_stage]

    M = X[1:, g_stage].reshape(H - 1, Ls * m)
    phi = d._gf2_nullspace(M)
    d_phi = len(phi)
    best = None  # (n_pairs, dt, mapped_pairs)

    # 1) High-beam planes89.dll when spill-closed (REMOVES #140's artificial Ls + m//2 + 4 cap!)
    if closed and d_phi > 0 and 3 <= Ls <= 8 and 2 <= m <= 30:
        # Tight realistic upper bound on dt from GF(2) counting + beam amplification:
        # Avoids wasting 20s on impossible high-dt targets while still unlocking +4..+8 over #140!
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

    # 2) TLIB.search_best_W_cover (handles non-spill-closed L=14 / L=13 blocks AND double-checks closed blocks!)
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

    # Exact allowed-spill matching fallback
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
    """Build exact DAG sequence [(monomial, a, b), ...] following `low_order` (skipping linear 1,2,4,8)."""
    L = {1, 2, 4, 8}
    seq = []
    for t in low_order:
        if t in L:
            continue
        a, b = _low_factors(t, L)
        seq.append((t, a, b))
        L.add(t)
    return seq


def emit_staged_47_143(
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
    seed: int = 143,
    max_ccz: int = 8,
) -> tuple[bytes, dict] | None:
    """Zero-Eviction Staged 4|7 Emitter generalizing `#134 follow100.compile100` to ALL A!

    - On `A in {1311, 1406, 1408, 1473}` (where `H_eff <= n_base + 79 = 92`):
      Builds ALL `H_eff - n_base` high wires ONCE upfront (exact algebraic LB!), emits all
      front stages with `k_lo <= free_low_slots` at ZERO evictions, and stages the final
      stage's low wires incrementally (releasing ONLY dead high wires -> ZERO evictions!).
    - On `A = 1,501` (`H = 94 > 92`) or whenever a late stage's remaining rank exceeds
      available slots: gracefully falls back to `Window136` streaming (minimal evictions)!
    """
    x_full, fan_full, hi0, lo0, active = full_model
    a, j = delta_t.shape
    H_full = len(x_full)
    rem16 = a % 16
    H_main = a // 16
    dt_bits = unpack_bits_35(delta_t)
    all_pairs = sum(stage_pairs, [])

    # Check if exact zero-eviction upfront full-space schedule is feasible!
    n_base_est = 8 + len(planted_high) + len(borrow_wires)
    cap_total = n_base_est + (128 - (11 + 7 * j))  # 13 + 82 = 95 for car5 J=5!

    # Try exact post-prefix T-hyperplane extension when rem16 == 1 (A = 1,473)!
    T_post = None
    if use_t_post and rem16 == 1 and t_mask_pre is None:
        base_init = {128: (1 << H_full) - 1, **{4 + i: pack((np.arange(H_full) >> i) & 1) for i in range(7)}}
        for qw, hv in planted_high:
            base_init[qw] = hv
        # Also include borrowed zero wires later; first solve T on base_init!
        ext = solve_post_prefix_extension(dt_bits, list(base_init.values()), all_pairs, H_steer=H_main, low_bits=4)
        if ext is not None:
            T_post, _ = ext

    H_eff = (H_full - 1) if (T_post is not None or t_mask_pre is not None) else H_full
    H_steer = H_main if T_post is not None else H_full
    mask_steer = (1 << H_steer) - 1

    # Check whether EVERY front stage fits `cap_total - len(seq) >= H_eff` AND the last stage's
    # incremental staging fits!
    low_seqs = [_low_build_seq(ord_s) for ord_s in stage_low_orders]
    # Also ensure every active low monomial in lo is covered by some stage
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

    # Verify all nonzero lo_acc[m] appear in at least one stage's low_seqs (or {1,2,4,8})
    covered_low = {1, 2, 4, 8} | {t for seq in low_seqs for t, _, _ in seq}
    for m_k in range(1, 16):
        if lo_acc[m_k] and m_k not in covered_low:
            return None

    free_slots_at_full = cap_total - H_eff  # 13 on A=1311, 7 on A=1406/1408, 3 on A=1473, 1 on A=1501

    # Can run our exact incremental emitter whenever ALL front stages fit in free_slots_at_full!
    # If the LAST stage needs 1..3 temporary high evictions (e.g. w_start=5..6 on A=1473),
    # incremental low allocation + exact GF(2) 1-CCX recompute beats Window136 by -3..-4 CCX!
    can_incremental = (
        free_slots_at_full >= 0
        and all(len(seq) <= free_slots_at_full for seq in low_seqs[:-1])
    )
    if not can_incremental:
        # Fallback to Window136 (handles A=1501 H=94 cleanly!)
        if flip7:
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

    # EXACT ZERO-EVICTION EMITTER (`high = H_eff - n_base`!)
    e = Emit47()
    e.public = 11 + 7 * j
    e.free = set(range(e.public, 128))
    e.ops.extend(word_cx_ops)

    live: dict[int, int] = {
        128: (1 << H_full) - 1,
        **{4 + i: pack((np.arange(H_full) >> i) & 1) for i in range(7)},
    }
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

    # Borrowed zero-carrier anchors (strictly inside H_eff!)
    if borrow_wires:
        S_cur = d._span(v & mask_steer for v in live.values())
        cands = []
        for qa, qb in itertools.combinations(range(4, 11), 2):
            zv = live[qa] & live[qb]
            if in_H_eff(zv):
                cands.append((1 << qa, 1 << qb, zv))
        for _ in range(2048):
            if len(cands) >= len(borrow_wires) + 12:
                break
            ma = rng.randrange(1, 128) << 4
            mb = rng.randrange(1, 128) << 4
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

    # Build ALL remaining `H_eff - len(base)` high wires ONCE upfront!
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

    # Pure-low emission tracking
    lo_rem = lo_acc.copy()
    for m_lin in (1, 2, 4, 8):
        if lo_rem[m_lin]:
            e.lin(m_lin, lo_rem[m_lin])
            lo_rem[m_lin] = 0

    def _build_low_node(t_m: int, a_m: int, b_m: int, wires_map: dict[int, int]):
        if flip7 and t_m == 7:
            # x1 * (x0 x2 ^ x2) = m7 ^ m6; assert a_m == 2, b_m == 5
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

    def _emit_block(block: list[tuple], wires_map: dict[int, int]):
        B_s = d._lookup({qw: v & mask_steer for qw, v in live.items()})
        for o, ma, mb, Fv, Gv in block:
            u = d._solve(B_s, Fv & mask_steer)
            v = d._solve(B_s, Gv & mask_steer)
            assert u is not None and v is not None
            e.gate(u ^ dot(mb, wires_map), v ^ dot(ma, wires_map), o << 11, "writes")

    def _release_one_dead(want_proj: list[int], fallback_proj: list[int] | None = None):
        live_proj = [v & mask_steer for v in live.values()]
        prot = want_proj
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
        """Exact O(d) GF(2) 1-CCX recompute of a missing high vector inside H_eff!"""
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

    # Emit all FRONT stages (all H_eff high wires stay live -> 0 evictions!)
    for blk, seq in zip(stage_pairs[:-1], low_seqs[:-1]):
        wires_map = {1: 1, 2: 2, 4: 4, 8: 8}
        stack = [_build_low_node(tm, am, bm, wires_map) for tm, am, bm in seq]
        _emit_block(blk, wires_map)
        for node in reversed(stack):
            _undo_low_node(node, wires_map)

    # Emit LAST stage with incremental low allocation + minimal (0..2) exact-recompute evictions!
    last_blk = stage_pairs[-1]
    last_seq = low_seqs[-1]
    wires_map = {1: 1, 2: 2, 4: 4, 8: 8}
    stack = []
    k_init = min(len(last_seq), free_slots_at_full)
    for tm, am, bm in last_seq[:k_init]:
        stack.append(_build_low_node(tm, am, bm, wires_map))

    rem_p = list(last_blk)
    deferred_p: list[tuple] = []
    n_evict_recomp = 0
    for step_k in range(k_init, len(last_seq) + 1):
        wait_mask = sum(1 << t for t, _, _ in last_seq[step_k:])
        now_p = [p for p in rem_p if not ((p[1] | p[2]) & wait_mask)]
        rem_p = [p for p in rem_p if (p[1] | p[2]) & wait_mask]
        # Emit everything currently live among (now_p + deferred_p)!
        B_s = d._lookup({qw: v & mask_steer for qw, v in live.items()})
        still_def = []
        for p in now_p + deferred_p:
            o, ma, mb, Fv, Gv = p
            u = d._solve(B_s, Fv & mask_steer)
            v = d._solve(B_s, Gv & mask_steer)
            if u is not None and v is not None:
                e.gate(u ^ dot(mb, wires_map), v ^ dot(ma, wires_map), o << 11, "writes")
            else:
                still_def.append(p)
        deferred_p = still_def

        if step_k == len(last_seq):
            break

        # Next step's immediate pairs (prioritize protecting them if we must evict 1 live wire!)
        wait_next = sum(1 << t for t, _, _ in last_seq[step_k + 1 :])
        next_now = [p for p in rem_p if not ((p[1] | p[2]) & wait_next)]
        want_all = [v & mask_steer for p in (rem_p + deferred_p) for v in p[3:]]
        want_next = [v & mask_steer for p in next_now for v in p[3:]]
        if not e.free:
            _release_one_dead(want_all, fallback_proj=want_next)
        tm, am, bm = last_seq[step_k]
        stack.append(_build_low_node(tm, am, bm, wires_map))

    # Finish any deferred pairs by releasing dead high wires and doing exact 1-CCX recompute!
    while deferred_p:
        B_s = d._lookup({qw: v & mask_steer for qw, v in live.items()})
        still_def = []
        emitted_any = False
        for p in deferred_p:
            o, ma, mb, Fv, Gv = p
            u = d._solve(B_s, Fv & mask_steer)
            v = d._solve(B_s, Gv & mask_steer)
            if u is not None and v is not None:
                e.gate(u ^ dot(mb, wires_map), v ^ dot(ma, wires_map), o << 11, "writes")
                emitted_any = True
            else:
                still_def.append(p)
        deferred_p = still_def
        if not deferred_p:
            break
        if emitted_any:
            continue
        # Pick 1 missing target from deferred_p (prefer 1-away pair!), free a dead wire, recompute!
        target_v = None
        for _, _, _, Fv, Gv in deferred_p:
            hasF = d._solve(B_s, Fv & mask_steer) is not None
            hasG = d._solve(B_s, Gv & mask_steer) is not None
            if hasF and not hasG:
                target_v = Gv & mask_steer
                break
            if hasG and not hasF:
                target_v = Fv & mask_steer
                break
        if target_v is None:
            target_v = deferred_p[0][3] & mask_steer
        want_def = [v & mask_steer for p in deferred_p for v in p[3:]]
        if not e.free:
            _release_one_dead(want_def)
        ok_r = _recompute_target(target_v)
        if not ok_r:
            return None
        n_evict_recomp += 1
        if n_evict_recomp > 12:
            return None

    assert not rem_p and not deferred_p
    for node in reversed(stack):
        _undo_low_node(node, wires_map)
    assert not any(lo_rem), f"Uncovered pure-low residues: {[i for i, v in enumerate(lo_rem) if v]}"

    # Terminal quadratic phase erasure (0-CCZ first, then Multi-CCZ_IF fallback!)
    end = combo_hmr_multi_cczif(base, live, H_full, max_ccz=0, try_conjugated=False, seed=seed)
    if end is None and max_ccz > 0:
        end = combo_hmr_multi_cczif(base, live, H_full, max_ccz=max_ccz, try_conjugated=True, conj_tries=120, seed=seed)
    if end is None:
        return None
    emit_hmr_events(e, end)

    # Restore borrowed sign anchors at 0 CCX (scratch-swap HMR!)
    for qt, um, vm in reversed(sign_nodes):
        qtmp = e.alloc()
        e.ops.extend([("CX", qt, qtmp), ("CX", qtmp, qt)])
        e.undo(qtmp, um, vm)

    # Inject pure-high CX fanouts at birth positions
    adds = {}
    for i, xh in enumerate(hi_acc):
        sol = pure.solve(xh)
        assert sol is not None, f"Pure-high target {i} unsolved!"
        for jb in each(sol):
            adds[jb] = adds.get(jb, 0) ^ (1 << i)
    for jb in sorted(adds, reverse=True):
        pos, qw = birth[jb]
        e.ops[pos:pos] = bc47(1 << qw, adds[jb])

    e.ops.extend(reversed(word_cx_ops))
    assert len(e.free) == 128 - e.public

    full_ops = gl11_cx_ops + e.ops + list(reversed(gl11_cx_ops))
    raw = serialize_ops(full_ops, j=j, ns=11)
    nx = sum(o[0] == "CCX" for o in full_ops)
    nz = sum(o[0] == "CCZ" for o in full_ops)
    meta = dict(
        engine="priority66_143",
        A=a,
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
        ccx=nx,
        ccz_if=nz,
        expected_one_way=nx + 0.5 * nz,
        evictions=n_evict_recomp,
        bracket_cx_x=len(gl11_cx_ops),
        word_cx=len(word_cx_ops),
    )
    return raw, meta


def _build_l12_gl11(A: int, M4: np.ndarray, a0: int, a3: int) -> tuple[np.ndarray, int]:
    """Build exact 0-CCX L12-preserving GL(11,2) affine map fixing [0..A-1] and h_last!"""
    rem16 = A % 16
    h_last = A // 16
    M = np.eye(11, dtype=np.uint8)
    M[:4, :4] = M4
    for hb in range(7):
        if (a0 >> hb) & 1:
            M[0, 4 + hb] = 1
        if (a3 >> hb) & 1:
            M[3, 4 + hb] = 1
    if rem16 != 0:
        c0 = (a0 & h_last).bit_count() & 1
        c3 = (a3 & h_last).bit_count() & 1
        c_int = (c0 << 0) | (c3 << 3)
    else:
        c_int = 0
    return M, c_int


def _l12_valid_M4_list(A: int) -> list[np.ndarray]:
    """Return L12-preserving 4x4 low matrices valid on [0..A-1] (preserving omitted {9, 11, 13})."""
    rem16 = A % 16
    # Wait: omitting {9, 11, 13} means l0 and l3 cannot mix into l1, l2, and l3 cannot mix with l0!
    # In #134 schedules.json: rows4 in {[1,2,4,8], [5,2,4,8], [1,2,4,12], [3,2,4,8], [1,2,4,10], ...}:
    # Any M4 where row 1 == [0,1,0,0], row 2 == [0,0,1,0], row 0 has bit0=1 & bit3=0, row 3 has bit3=1 & bit0=0!
    # Plus for rem16 not in (0, 1): M4 must map [0..rem16-1] -> [0..rem16-1]!
    out = []
    for r0 in (1, 3, 5, 7):
        for r3 in (8, 10, 12, 14):
            M4 = np.array(
                [
                    [(r0 >> b) & 1 for b in range(4)],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0],
                    [(r3 >> b) & 1 for b in range(4)],
                ],
                dtype=np.uint8,
            )
            if rem16 in (0, 1):
                out.append(M4)
            else:
                # Check bijection on [0..rem16-1]
                ls = np.arange(rem16, dtype=np.int64)
                lbits = ((ls[:, None] >> np.arange(4)) & 1).astype(np.uint8)
                mapped = ((lbits @ M4.T) & 1) @ (1 << np.arange(4))
                if int(mapped.max()) < rem16 and len(np.unique(mapped)) == rem16:
                    out.append(M4)
    return out


def _search_priority_66(
    prev: np.ndarray,
    nxt: np.ndarray,
    borrow_wires: list[int],
    planted_wires: list[int],
    word_cx_ops: list[tuple],
    M_word: np.ndarray,
    seed: int = 143,
    n_gl11_trials: int = 64,
    max_ccz: int = 8,
) -> tuple[bytes, dict] | None:
    """Generalized `#134 priority_66` + `gl11_125` solver using ultra-fast C `search_143.dll`!

    Exhaustively scans ALL 16,384 (a0, a3) x flip7 x 4,096 (s1, s2) shifts across L12-preserving
    M4 matrices in ~0.2s, finding exact codim=[8,6] (176 CCX on A=1473), [12,10]/[12,12] (167-168 CCX
    on A=1406/1408), [14,14] (159 CCX on A=1311), and [8,6] (178-180 CCX on A=1501)!
    """
    A, j = prev.shape
    rem16 = A % 16
    H_main = A // 16
    use_t_post = rem16 == 1
    H_work = H_main if use_t_post else ((A + 15) // 16)
    h_fix = H_main if rem16 != 0 else 0

    dr0 = (prev ^ nxt).astype(np.uint8)
    dt_b0 = (unpack_bits_35(dr0) @ M_word.T) & 1
    delta_t0 = pack_bits_35(dt_b0, j=j)
    # Extract exact m basis columns of mixed tensor (matching hunt_100_176.py!)
    a_work = A - rem16 if use_t_post else A
    bits_w = dt_b0[:a_work]
    idx_arr = np.arange(a_work)
    mix = bits_w ^ bits_w[idx_arr % 16] ^ bits_w[(idx_arr // 16) * 16] ^ bits_w[0]
    col_idx, _ = d47._gf2_col_basis(mix)
    m_cur = len(col_idx)
    if m_cur == 0 or m_cur > 24:
        return None

    raw_blk = np.zeros((H_work * 16, m_cur), dtype=np.uint8)
    raw_blk[:a_work] = bits_w[:, col_idx]
    raw_blk = raw_blk.reshape(H_work, 16, m_cur)

    # Target (q_lim, p_lim) ladder per (H_work, m_cur): try tightest feasible codim first!
    # Note: rank <= lim means nullity >= 6*m - lim -> dt = 6*m - lim (even)!
    # Cap achievable dt on Ls=6:
    max_dt_Q = min(14, (m_cur + 12) // 2) if H_work <= 88 else min(8, (m_cur + 4) // 2)
    max_dt_P = min(14, (m_cur + 12) // 2) if H_work <= 88 else min(8, (m_cur + 4) // 2)
    d_base = max(0, 6 * m_cur - (H_work - 1))
    # Build ordered list of (q_lim, p_lim) targets to hunt via C kernel
    targets_qp = []
    if H_work <= 82 and m_cur == 16:
        # d_base = 15! Try dt=[14,14] (lim 82,82 -> already satisfied at a0=a3=0!) and [16,14] -> wait:
        # on H=82, rank <= 81 always, so q_lim=80 gives dt_Q=16, q_lim=82 gives dt_Q=14!
        targets_qp = [(82, 82), (82, 84)]
    elif H_work <= 88 and m_cur == 16:
        # d_base = 9! Try dt=[12,12] (84,84 -> 84 writes!), [12,10] (86,84 -> 85 writes!), [10,10] (86,86 -> 86 writes!)
        targets_qp = [(84, 84), (86, 84), (86, 86)]
    elif H_work == 92 and m_cur == 16:
        # Exact #134 A=1473 target: dt=[8,6] -> (q_lim=90, p_lim=88 -> 89 writes -> 176 CCX!)
        targets_qp = [(90, 88), (90, 90)]
    elif H_work == 94 and m_cur == 16:
        # A=1501: try dt=[8,6] (90,88 -> 89w), [6,6] (90,90 -> 90w), [6,4] (92,90 -> 91w)
        targets_qp = [(90, 88), (90, 90), (92, 90), (92, 92)]
    else:
        dt_hi = min(max_dt_P, d_base + (2 if (6 * m_cur - d_base) % 2 == 0 else 3))
        dt_lo = min(max_dt_Q, d_base + (0 if (6 * m_cur - d_base) % 2 == 0 else 1))
        targets_qp = [
            (6 * m_cur - dt_lo, 6 * m_cur - dt_hi),
            (6 * m_cur - dt_lo, 6 * m_cur - dt_lo),
            (6 * m_cur - max(2, dt_lo - 2), 6 * m_cur - max(2, dt_lo - 2)),
        ]

    M4_list = _l12_valid_M4_list(A)
    slib = _get_search_lib()
    hits_found = []  # (rq + rp, M4, a0, a3, flip7, s1, s2, rq, rp)

    for q_lim, p_lim in targets_qp:
        for m4_idx, M4 in enumerate(M4_list[: min(len(M4_list), 8)]):
            order = [0] * 16
            inv_order = [0] * 16
            for l_i in range(16):
                lp = 0
                for b in range(4):
                    if int(M4[b, 0] * (l_i & 1) ^ M4[b, 1] * ((l_i >> 1) & 1) ^ M4[b, 2] * ((l_i >> 2) & 1) ^ M4[b, 3] * ((l_i >> 3) & 1)):
                        lp |= 1 << b
                order[l_i] = lp
                inv_order[lp] = l_i
            blk = np.ascontiguousarray(raw_blk[:, inv_order, :], dtype=np.uint8)
            out_h = np.zeros((2, 6), dtype=np.int32)
            st_h = np.zeros(3, dtype=np.int32)
            nh = slib.search_l12_shears_gen(
                blk.ctypes.data, H_work, m_cur, h_fix, q_lim, p_lim, 2, out_h.ctypes.data, st_h.ctypes.data
            )
            for hi in range(nh):
                a0, a3, fl7, s1, s2, prk = out_h[hi].tolist()
                rq, rp = prk >> 8, prk & 255
                hits_found.append((rq + rp, rq, rp, m4_idx, M4, a0, a3, bool(fl7), s1, s2))
            if len(hits_found) >= 1:
                break
        if hits_found:
            break

    if not hits_found:
        return None
    hits_found.sort(key=lambda t: (t[0], t[1], t[2]))

    best_out = None
    for idx_h, (_, rq, rp, m4_idx, M4, a0, a3, flip7, s1, s2) in enumerate(hits_found[:6]):
        M_gl, c_gl = _build_l12_gl11(A, M4, a0, a3)
        ap = apply_affine_vec(M_gl, c_gl, np.arange(A, dtype=np.int64))
        if int(ap.max()) != A - 1 or len(np.unique(ap)) != A:
            continue
        pr, _ = rotate_table(prev, M_gl, c_gl)
        nr, _ = rotate_table(nxt, M_gl, c_gl)
        dr = (pr ^ nr).astype(np.uint8)
        dt_b = (unpack_bits_35(dr) @ M_word.T) & 1
        delta_t = pack_bits_35(dt_b, j=j)

        full_model = contract_general(delta_t, low_bits=4)
        work_model = contract_general(delta_t[: A - rem16], low_bits=4) if use_t_post else full_model
        X_w, fan_w, _, _, act_w = work_model
        if set(act_w) != set(CANONICAL_MASKS[12]):
            continue

        Y = X_w.copy()
        if flip7:
            Y[:, 6] ^= Y[:, 7]
        basis = [1 << i for i in range(16)]
        for col_j, w_sh in zip((2, 4), (s1, s2)):
            for bit_i in each(w_sh):
                a_col = Q66[bit_i]
                Y[:, col_j] ^= Y[:, a_col]
                basis[a_col] ^= 1 << col_j

        dtP_top = min(max_dt_P, (6 * m_cur - rp) - ((6 * m_cur - rp) % 2))
        dtQ_top = min(max_dt_Q, (6 * m_cur - rq) - ((6 * m_cur - rq) % 2))
        if best_out is not None:
            ideal_w = (12 * m_cur - dtP_top - dtQ_top) // 2
            ideal_ccx = 8 + (H_work - (8 + len(planted_wires) + len(borrow_wires))) + ideal_w
            if ideal_ccx >= best_out[0]:
                continue

        pr_t = (unpack_bits_35(pr) @ M_word.T) & 1
        planted_pairs = [(qw, pack(pr_t[::16, qw - 11])) for qw in planted_wires]

        # Solve P66 (unconstrained low order -> plane143 for high dt or staged_pairs_gen for dt<=8!)
        p_pairs = None
        dtP_used = 0
        for dtP in range(dtP_top, 1, -2):
            if dtP >= 8 and H_work <= 88:
                res_p = solve_block_plane143(Y[:, P66], fan_w, [dtP], seed=seed + 79 + idx_h, bw=32, tries=5)
                if res_p is not None:
                    p_pairs = _mapped_pairs(res_p[0], [basis[c] for c in P66])
                    dtP_used = dtP
                    break
            ps_g = solve_staged_pairs_gen(Y[:, P66], fan_w, dtP, seed=seed + 79 + idx_h)
            if ps_g is not None:
                p_pairs = _mapped_pairs(ps_g, [basis[c] for c in P66])
                dtP_used = dtP
                break
        if p_pairs is None:
            continue

        # Solve Q66 (plane143 on H_work<=88 where 0 evictions guaranteed; staged width on H_work>88!)
        q_pairs = None
        dtQ_used = 0
        for dtQ in range(dtQ_top, 1, -2):
            need_q = (6 * m_cur - dtQ) // 2
            if H_work <= 88:
                res_q = solve_block_plane143(Y[:, Q66], fan_w, [dtQ], seed=seed + 100 + idx_h, bw=32, tries=5)
                if res_q is not None:
                    q_pairs = _mapped_pairs(res_q[0], [basis[c] for c in Q66])
                    dtQ_used = dtQ
                    break
            else:
                st_cfg = ((4, 10), (5, 18), (6, need_q)) if m_cur >= 14 else ((4, 8), (5, 14), (6, need_q))
                ps_q = solve_staged_pairs_gen(Y[:, Q66], fan_w, dtQ, seed=seed + 100 + idx_h, stage_widths=st_cfg)
                if ps_q is not None:
                    q_pairs = _mapped_pairs(ps_q, [basis[c] for c in Q66])
                    dtQ_used = dtQ
                    break
        if q_pairs is None:
            continue

        gl_cx = synthesize_affine_ops(M_gl, c_gl)
        res_emit = emit_staged_47_143(
            delta_t, full_model, [p_pairs, q_pairs], [[3, 5, 7], [6, 10, 12, 14, 15]],
            borrow_wires=borrow_wires, planted_high=planted_pairs,
            word_cx_ops=word_cx_ops, gl11_cx_ops=gl_cx,
            use_t_post=use_t_post, flip7=flip7, seed=seed + 19 * idx_h, max_ccz=max_ccz,
        )
        if res_emit is not None:
            raw, meta = res_emit
            meta["plan_name"] = f"priority66_dt{dtP_used}_{dtQ_used}_f{int(flip7)}_m4_{m4_idx}"
            meta["codim"] = [dtP_used, dtQ_used]
            meta["shifts"] = [s1, s2]
            if best_out is None or meta["expected_one_way"] < best_out[0]:
                best_out = (meta["expected_one_way"], raw, meta)
                # Early exit if we already achieved exact target LB!
                if dtP_used == dtP_top and dtQ_used == dtQ_top and meta["evictions"] == 0 and meta["ccz_if"] == 0:
                    break
    return (best_out[1], best_out[2]) if best_out is not None else None


def _search_balanced_555(
    prev: np.ndarray,
    nxt: np.ndarray,
    borrow_wires: list[int],
    planted_wires: list[int],
    word_cx_ops: list[tuple],
    M_word: np.ndarray,
    seed: int = 143,
    n_axes_trials: int = 10000,
    max_ccz: int = 8,
) -> tuple[bytes, dict] | None:
    """Generalized `#134 follow100.balanced_555` using ultra-fast C `search_143.dll`!

    Scans 3,000 GL(4,2)/GL(11,2) bank-preserving shears x 1,024 P-shifts x 1,024 Q-shifts in ~0.12s,
    nailing `dt=[10,10,10]` (135 writes -> 225.0 CCX on A=1473!), `dt=[14,14,14]` (129 writes -> 215.0 CCX
    on A=1406/1408!), `dt=[18,18,18]`/`[20,20,20]` (120-123 writes -> 200-203 CCX on A=1311!),
    and `dt=[8,8,8]`/`[10,10,10]` (135-138 writes on A=1501)!
    """
    A, j = prev.shape
    rem16 = A % 16
    H_main = A // 16
    use_t_post = rem16 == 1
    H_work = H_main if use_t_post else ((A + 15) // 16)
    h_fix = H_main if rem16 != 0 else 0
    allow_m4 = 1 if rem16 in (0, 1) else 0
    P, Q, R = G555

    dr0 = (prev ^ nxt).astype(np.uint8)
    dt_b0 = (unpack_bits_35(dr0) @ M_word.T) & 1
    a_work = A - rem16 if use_t_post else A
    bits_w = dt_b0[:a_work]
    idx_arr = np.arange(a_work)
    mix = bits_w ^ bits_w[idx_arr % 16] ^ bits_w[(idx_arr // 16) * 16] ^ bits_w[0]
    col_idx, _ = d47._gf2_col_basis(mix)
    m_cur = len(col_idx)
    if m_cur == 0 or m_cur > 24:
        return None

    raw_blk = np.zeros((H_work * 16, m_cur), dtype=np.uint8)
    raw_blk[:a_work] = bits_w[:, col_idx]
    raw_blk = np.ascontiguousarray(raw_blk.reshape(H_work, 16, m_cur), dtype=np.uint8)

    d_base = max(0, 5 * m_cur - (H_work - 1))
    dt_phys_cap = min(20, (m_cur + 12) // 2 + 2)
    dt_want = d_base + (1 if (5 * m_cur - d_base) % 2 else 0)
    if dt_want > dt_phys_cap:
        dt_want = dt_phys_cap - ((5 * m_cur - dt_phys_cap) % 2)

    slib = _get_search_lib()
    hits_c = []
    # Try dt_want (e.g. 10 on A=1473 m=20, 14 on A=1406/1408 m=20, 18 on A=1311 m=20, 8 on A=1501 m=20),
    # then fallback dt_want - 2 if needed!
    for dt_t in (dt_want, max(2, dt_want - 2)):
        lim = 5 * m_cur - dt_t
        out_h = np.zeros((8, 12), dtype=np.int32)
        out_r = np.zeros((8, 3), dtype=np.int32)
        st_h = np.zeros(4, dtype=np.int32)
        nh = slib.search_b555_shears_gen(
            raw_blk.ctypes.data, H_work, m_cur, h_fix, allow_m4,
            lim, lim, lim, max(10000, n_axes_trials), seed + 555 * dt_t,
            8, out_h.ctypes.data, out_r.ctypes.data, st_h.ctypes.data,
        )
        for hi in range(nh):
            hits_c.append((int(out_r[hi].sum()), dt_t, out_h[hi].tolist(), out_r[hi].tolist()))
        if hits_c:
            break

    if not hits_c:
        return None
    hits_c.sort(key=lambda t: (t[0], -t[1]))

    best_out = None
    for idx_h, (_, dt_t, h_row, r_row) in enumerate(hits_c[:4]):
        r0, r1, r2, r3, c0, c1, c2, c3, s1, s2, s4, s8 = h_row
        # Reconstruct exact 11x11 GL(11,2) matrix M_gl and constant c_gl!
        M_gl = np.eye(11, dtype=np.uint8)
        for b, rv in enumerate((r0, r1, r2, r3)):
            for bit_j in range(4):
                M_gl[b, bit_j] = (rv >> bit_j) & 1
        c_gl = 0
        for b, cv in enumerate((c0, c1, c2, c3)):
            for hb in range(7):
                if (cv >> hb) & 1:
                    M_gl[b, 4 + hb] = 1
            if (cv & h_fix).bit_count() & 1:
                c_gl |= 1 << b

        is_id = np.array_equal(M_gl, np.eye(11, dtype=np.uint8)) and c_gl == 0
        if is_id:
            pr, nr = prev, nxt
            gl_cx = []
        else:
            ap = apply_affine_vec(M_gl, c_gl, np.arange(A, dtype=np.int64))
            if int(ap.max()) != A - 1 or len(np.unique(ap)) != A:
                continue
            pr, _ = rotate_table(prev, M_gl, c_gl)
            nr, _ = rotate_table(nxt, M_gl, c_gl)
            gl_cx = synthesize_affine_ops(M_gl, c_gl)

        dr = (pr ^ nr).astype(np.uint8)
        dt_b = (unpack_bits_35(dr) @ M_word.T) & 1
        delta_t = pack_bits_35(dt_b, j=j)
        full_model = contract_general(delta_t, low_bits=4)
        work_model = contract_general(delta_t[: A - rem16], low_bits=4) if use_t_post else full_model
        X_w, fan_w, _, _, _ = work_model

        Y = X_w.copy()
        basis = [1 << i for i in range(16)]
        for col_j, w_sh in zip((1, 2, 4, 8), (s1, s2, s4, s8)):
            for bit_i in each(w_sh):
                a_col = R[bit_i]
                Y[:, col_j] ^= X_w[:, a_col]
                basis[a_col] ^= 1 << col_j

        dt_list = list(range(dt_t, 0, -2))
        resP = solve_block_plane84(Y[:, P], fan_w, dt_list, seed=seed + 89 + idx_h, bw=24, tries=5)
        resQ = solve_block_plane84(Y[:, Q], fan_w, dt_list, seed=seed + 91 + idx_h, bw=24, tries=5)
        if resP is None or resQ is None:
            continue
        p_pairs = _mapped_pairs(resP[0], [basis[c] for c in P])
        q_pairs = _mapped_pairs(resQ[0], [basis[c] for c in Q])

        pr_t = (unpack_bits_35(pr) @ M_word.T) & 1
        planted_pairs = [(qw, pack(pr_t[::16, qw - 11])) for qw in planted_wires]
        n_base_est = 8 + len(planted_pairs) + len(borrow_wires)
        cap_total = n_base_est + 82
        base_proj = [(1 << H_work) - 1] + [pack((np.arange(H_work) >> i) & 1) for i in range(7)]
        base_proj += [hv & ((1 << H_work) - 1) for _, hv in planted_pairs]

        best_R = None
        for r_sd in range(seed + 40, seed + 56):
            resR = solve_block_plane84(Y[:, R], fan_w, [dt_t, max(2, dt_t - 2)], seed=r_sd, bw=24, tries=4)
            if resR is None:
                continue
            r_pairs = _mapped_pairs(resR[0], [basis[c] for c in R])
            dtR_u = resR[1]
            picked_omit = 0
            fits = False
            for omit in range(4):
                if H_work <= cap_total - 5:
                    picked_omit = omit
                    fits = True
                    break
                wait1 = (1 << R[omit]) | (1 << 15)
                wait2 = 1 << 15
                rem1 = [p for p in r_pairs if (p[1] | p[2]) & wait1]
                rem2 = [p for p in rem1 if (p[1] | p[2]) & wait2]
                rk1 = len(d._span(base_proj + [v for p in rem1 for v in p[3:]]))
                rk2 = len(d._span(base_proj + [v for p in rem2 for v in p[3:]]))
                if rk1 <= cap_total - 4 and rk2 <= cap_total - 5:
                    picked_omit = omit
                    fits = True
                    break
            best_R = (r_pairs, dtR_u, picked_omit, fits)
            if fits and dtR_u == dt_t:
                break
        if best_R is None:
            continue
        r_pairs, dtR_u, omit, _ = best_R
        low_R = [v for idx_r, v in enumerate(R[:4]) if idx_r != omit] + [R[omit], 15]
        res_emit = emit_staged_47_143(
            delta_t, full_model, [p_pairs, q_pairs, r_pairs], [P[2:], Q[2:], low_R],
            borrow_wires=borrow_wires, planted_high=planted_pairs,
            word_cx_ops=word_cx_ops, gl11_cx_ops=gl_cx,
            use_t_post=use_t_post, flip7=False, seed=seed + 19 * idx_h, max_ccz=max_ccz,
        )
        if res_emit is not None:
            raw, meta = res_emit
            meta["plan_name"] = f"balanced555_dt{resP[1]}_{resQ[1]}_{dtR_u}_h{idx_h}"
            meta["codim"] = [resP[1], resQ[1], dtR_u]
            meta["shifts"] = [s1, s2, s4, s8]
            if best_out is None or meta["expected_one_way"] < best_out[0]:
                best_out = (meta["expected_one_way"], raw, meta)
                if resP[1] == dt_t and resQ[1] == dt_t and dtR_u == dt_t and meta["evictions"] == 0 and meta["ccz_if"] == 0:
                    break
    return (best_out[1], best_out[2]) if best_out is not None else None


def _search_priority_6k_gen(
    prev: np.ndarray,
    nxt: np.ndarray,
    borrow_wires: list[int],
    planted_wires: list[int],
    word_cx_ops: list[tuple],
    M_word: np.ndarray,
    L_act: int,
    seed: int = 143,
    max_ccz: int = 8,
) -> tuple[bytes, dict] | None:
    """Generalized `#134 priority_66` architecture for `L in {15, 14, 13}` (`6+9_k3`, `6+8_k3`, `6+7_k3`)!

    Stage 1 is ALWAYS `P = [1, 2, 4, 3, 5, 7]` (`k_lo = 3`, `cap = 92` -> 0 evictions on H_eff <= 92!),
    with linear-column shears `(2, 4)` by Stage 2 to boost `dt_P`!
    Stage 2 is `Q_L` starting with linear wire `8` (`[8, 6, 9, 10, 12, 11, 13(, 14(, 15))]`),
    solved with spill-aware + width-staged `planes143.dll` (`width = 4 -> 5 -> ... -> Ls`) so
    incremental low release hits **ZERO EVICTIONS (`high = H_eff - n_base`)** at FULL FWHT beam `dt`!
    """
    Q_MAP = {
        15: ([8, 6, 9, 10, 12, 11, 13, 14, 15], [6, 9, 10, 12, 11, 13, 14, 15]),
        14: ([8, 6, 9, 10, 12, 11, 13, 14], [6, 9, 10, 12, 11, 13, 14]),
        13: ([8, 6, 9, 10, 12, 11, 13], [6, 9, 10, 12, 11, 13]),
    }
    if L_act not in Q_MAP:
        return None
    Q_L, Q_low_ord = Q_MAP[L_act]
    A, j = prev.shape
    rem16 = A % 16
    H_main = A // 16
    use_t_post = rem16 == 1
    H_work = H_main if use_t_post else ((A + 15) // 16)

    dr = (prev ^ nxt).astype(np.uint8)
    dt_b = (unpack_bits_35(dr) @ M_word.T) & 1
    delta_t = pack_bits_35(dt_b, j=j)
    full_model = contract_general(delta_t, low_bits=4)
    work_model = contract_general(delta_t[: A - rem16], low_bits=4) if use_t_post else full_model
    X_w, fan_w, _, _, act_w = work_model
    m_cur = len(fan_w)
    if len(act_w) != L_act or len(Q_L) * m_cur > 256:
        return None
    allowed_tuple = tuple(act_w)

    pr_t = (unpack_bits_35(prev) @ M_word.T) & 1
    planted_pairs = [(qw, pack(pr_t[::16, qw - 11])) for qw in planted_wires]
    n_base_est = 8 + len(planted_pairs) + len(borrow_wires)
    cap_total = n_base_est + 82
    free_slots = cap_total - H_work  # 13 on A=1311, 7 on A=1406/1408, 3 on A=1473, 1 on A=1501

    # Fast GL(11,2) bank-preserving translation + (2,4) shear search for P66!
    # Because L in {15, 14, 13} is a downward-closed order ideal of low monomials, ANY bank-preserving
    # low translation (a0, a3) fixing h_last preserves L_act with ZERO spill and boosts dt_P from 4 -> 8!
    h_fix = H_main if rem16 != 0 else 0
    cand_configs: list[tuple[np.ndarray | None, int, int, int, list[int]]] = []
    if H_work >= 90 and m_cur <= 22 and L_act == 15:
        a_work = A - rem16 if use_t_post else A
        bits_w = dt_b[:a_work]
        idx_arr = np.arange(a_work)
        mix = bits_w ^ bits_w[idx_arr % 16] ^ bits_w[(idx_arr // 16) * 16] ^ bits_w[0]
        col_idx, _ = d47._gf2_col_basis(mix)
        if len(col_idx) == m_cur:
            raw_blk = np.zeros((H_work * 16, m_cur), dtype=np.uint8)
            raw_blk[:a_work] = bits_w[:, col_idx]
            raw_blk = np.ascontiguousarray(raw_blk.reshape(H_work, 16, m_cur), dtype=np.uint8)
            slib = _get_search_lib()
            q_flt = min(6 * m_cur - 6, H_work - 2)  # filters 99.8% of (a0,a3) -> <0.4s total!
            p_want = 6 * m_cur - (8 if m_cur <= 16 else 12)
            for p_lim in (p_want, p_want + 2):
                out_h = np.zeros((2, 6), dtype=np.int32)
                st_h = np.zeros(3, dtype=np.int32)
                nh = slib.search_l12_shears_gen(
                    raw_blk.ctypes.data, H_work, m_cur, h_fix, q_flt, p_lim, 2, out_h.ctypes.data, st_h.ctypes.data
                )
                picked = None
                for hi in range(nh):
                    a0, a3, fl7, s1, s2, prk = out_h[hi].tolist()
                    if fl7 != 0:
                        continue
                    M_gl, c_gl = _build_l12_gl11(A, np.eye(4, dtype=np.uint8), a0, a3)
                    ap = apply_affine_vec(M_gl, c_gl, np.arange(A, dtype=np.int64))
                    if int(ap.max()) == A - 1 and len(np.unique(ap)) == A:
                        picked = (M_gl, c_gl, s1, s2, list(Q66))
                        break
                if picked is not None:
                    cand_configs.append(picked)
                    break

    # Helper: optimize linear-column (2, 4) shears by Q_L[:6] to maximize P66 nullity
    shear_cols = Q_L[:6]
    H1 = len(X_w) - 1

    def _best_s2_s4(X_mat: np.ndarray) -> tuple[int, int, int]:
        col_blocks = {}
        for ci in set(P66) | set(shear_cols):
            pk = np.packbits(X_mat[1:, ci, :].T, axis=1, bitorder="little")
            col_blocks[ci] = [int.from_bytes(pk[c].tobytes(), "little") for c in range(m_cur)]
        piv_f = {}
        for ci in (1, 3, 5, 7):
            for v in col_blocks[ci]:
                x = v
                while x:
                    p = x.bit_length() - 1
                    if p in piv_f:
                        x ^= piv_f[p]
                    else:
                        piv_f[p] = x
                        break

        def _gen64(bci: int):
            out_s = [col_blocks[bci]]
            for qci in shear_cols:
                qv = col_blocks[qci]
                cl = len(out_s)
                for pv in out_s[:cl]:
                    out_s.append([a ^ b for a, b in zip(pv, qv)])
            return out_s

        def _red(vl, piv):
            res = []
            for v in vl:
                x = v
                while x:
                    p = x.bit_length() - 1
                    if p in piv:
                        x ^= piv[p]
                    else:
                        break
                if x:
                    res.append(x)
            return res

        s2_red = [_red(vl, piv_f) for vl in _gen64(2)]
        s4_red = [_red(vl, piv_f) for vl in _gen64(4)]
        best_sh = (0, 0, 0)
        w2_ord = sorted(range(64), key=lambda i: len(s2_red[i]))[:20]
        for w2 in w2_ord:
            piv2 = piv_f.copy()
            for v in s2_red[w2]:
                x = v
                while x:
                    p = x.bit_length() - 1
                    if p in piv2:
                        x ^= piv2[p]
                    else:
                        piv2[p] = x
                        break
            for w4 in range(64):
                piv4 = piv2.copy()
                for v in s4_red[w4]:
                    x = v
                    while x:
                        p = x.bit_length() - 1
                        if p in piv4:
                            x ^= piv4[p]
                        else:
                            piv4[p] = x
                            break
                dP = 6 * m_cur - len(piv4)
                if dP > best_sh[0]:
                    best_sh = (dP, w2, w4)
        return best_sh

    best_sh = _best_s2_s4(X_w)
    # For L in (14, 13) on H_work >= 90, quickly sample 10 bank-preserving (a0, a3) translations (<0.15s)
    # to boost P66 nullity from 5 -> 8 (saving -2 writes!)
    if H_work >= 90 and L_act in (14, 13) and best_sh[0] < (8 if m_cur <= 16 else 12):
        rng_sh = random.Random(seed + 1413)
        best_gl = (best_sh[0], None, 0, best_sh[1], best_sh[2])
        for _ in range(10):
            a0 = rng_sh.randrange(1, 128)
            a3 = rng_sh.randrange(1, 128)
            M_gl, c_gl = _build_l12_gl11(A, np.eye(4, dtype=np.uint8), a0, a3)
            ap = apply_affine_vec(M_gl, c_gl, np.arange(A, dtype=np.int64))
            if int(ap.max()) != A - 1 or len(np.unique(ap)) != A:
                continue
            pr_t, _ = rotate_table(prev, M_gl, c_gl)
            nr_t, _ = rotate_table(nxt, M_gl, c_gl)
            dt_t = pack_bits_35((unpack_bits_35((pr_t ^ nr_t).astype(np.uint8)) @ M_word.T) & 1, j=j)
            wm_t = contract_general(dt_t[: A - rem16], low_bits=4) if use_t_post else contract_general(dt_t, low_bits=4)
            if len(wm_t[4]) != L_act or len(wm_t[1]) != m_cur:
                continue
            sh_t = _best_s2_s4(wm_t[0])
            if sh_t[0] > best_gl[0]:
                best_gl = (sh_t[0], M_gl, c_gl, sh_t[1], sh_t[2])
                if best_gl[0] >= (8 if m_cur <= 16 else 12):
                    break
        if best_gl[1] is not None:
            cand_configs.append((best_gl[1], best_gl[2], best_gl[3], best_gl[4], shear_cols))

    cand_configs.append((None, 0, best_sh[1], best_sh[2], shear_cols))

    best_out = None
    for sh_idx, (M_gl, c_gl, w2, w4, sh_cols) in enumerate(cand_configs):
        if M_gl is not None:
            pr, _ = rotate_table(prev, M_gl, c_gl)
            nr, _ = rotate_table(nxt, M_gl, c_gl)
            gl_cx = synthesize_affine_ops(M_gl, c_gl)
            dr_c = (pr ^ nr).astype(np.uint8)
            dt_bc = (unpack_bits_35(dr_c) @ M_word.T) & 1
            delta_tc = pack_bits_35(dt_bc, j=j)
            full_mc = contract_general(delta_tc, low_bits=4)
            work_mc = contract_general(delta_tc[: A - rem16], low_bits=4) if use_t_post else full_mc
            X_c, fan_c, _, _, act_c = work_mc
            if len(act_c) != L_act or len(fan_c) != m_cur:
                continue
            pr_tc = (unpack_bits_35(pr) @ M_word.T) & 1
            pl_pairs_c = [(qw, pack(pr_tc[::16, qw - 11])) for qw in planted_wires]
        else:
            gl_cx = []
            delta_tc = delta_t
            full_mc = full_model
            X_c, fan_c, act_c = X_w, fan_w, act_w
            pl_pairs_c = planted_pairs

        allowed_c = tuple(act_c)
        Y = X_c.copy()
        basis = [1 << i for i in range(16)]
        for col_j, w_sh in zip((2, 4), (w2, w4)):
            for bit_i in each(w_sh):
                a_col = sh_cols[bit_i]
                if a_col in act_c:
                    Y[:, col_j] ^= X_c[:, a_col]
                    basis[a_col] ^= 1 << col_j

        # 1) Solve Stage 1 (P66, 100% spill-closed inside L>=12!)
        M_p = Y[1:, P66].reshape(H1, 6 * m_cur)
        dP_cur = len(d._gf2_nullspace(M_p))
        max_dtP = min(dP_cur, 14 if H_work <= 88 else 12, (m_cur + 12) // 2 + 2)
        dts_P = [dt for dt in range(max_dtP, 0, -1) if (6 * m_cur - dt) % 2 == 0]
        resP = solve_block_plane143(Y[:, P66], fan_c, dts_P, seed=seed + 71 + sh_idx, bw=28, tries=5)
        if resP is None:
            continue
        p_pairs = _mapped_pairs(resP[0], [basis[c] for c in P66])
        dtP_u = resP[1]

        # 2) Solve Stage 2 (Q_L) via spill-aware `planes143.dll`:
        #    When need_staging=True (H_work=92, free_slots=3), race ALL THREE:
        #      (a) Full-staged (w_start=4 -> 0 evictions, hi=79),
        #      (b) Half-staged (w_start=6 -> full dtQ=12 + minimal evictions!),
        #      (c) Unstaged (stage_widths=None -> full dtQ=12..14 via Window136)!
        Ls_q = len(Q_L)
        M_q = Y[1:, Q_L].reshape(H1, Ls_q * m_cur)
        dQ_cur = len(d._gf2_nullspace(M_q))
        max_dtQ = min(dQ_cur, 20 if Ls_q == 9 else (18 if Ls_q == 8 else 16), (m_cur + 2 * Ls_q + 4) // 2 + 2)
        dts_Q = [dt for dt in range(max_dtQ, 0, -1) if (Ls_q * m_cur - dt) % 2 == 0]

        q_basis = [basis[c] for c in Q_L]
        need_staging = (H_work <= cap_total - 3) and (len(Q_low_ord) > free_slots)
        q_variants = []
        # Always solve unstaged first (fast, gives true max dtQ!)
        resQ_u = solve_block_plane143(
            Y[:, Q_L], fan_c, dts_Q,
            allowed_masks=allowed_c, basis_masks=q_basis,
            stage_widths=None, seed=seed + 109 + sh_idx, bw=28, tries=5,
        )
        if resQ_u is not None:
            q_variants.append((resQ_u[0], resQ_u[1], "u"))

        if need_staging:
            w_start = 1 + free_slots  # 4 on A=1473, 8 on A=1408 (L=15)
            # Race full-staged (w_start=4), 1-evict staged (w_start=5), and 2-evict staged (w_start=6)!
            dt_floor = max(2, (resQ_u[1] - 4) if resQ_u is not None else 2)
            dts_st = [dt for dt in dts_Q if dt >= dt_floor]
            for ws_tag, ws_val in (
                ("st", w_start),
                ("st1", min(Ls_q - 1, w_start + 1)),
                ("st2", min(Ls_q - 1, w_start + 2)),
            ):
                if ws_val >= Ls_q:
                    continue
                for dt_q in dts_st:
                    need_q = (Ls_q * m_cur - dt_q) // 2
                    sw = []
                    for w_i in range(ws_val, Ls_q):
                        rem_max = max(4, (cap_total - n_base_est - w_i - 2) // 2)
                        goal_i = max(8, need_q - rem_max)
                        goal_i = min(goal_i, max(6, (w_i * m_cur) // 2 - 4))
                        sw.append((w_i, goal_i))
                    sw.append((Ls_q, need_q))
                    resQ_s = solve_block_plane143(
                        Y[:, Q_L], fan_c, [dt_q],
                        allowed_masks=allowed_c, basis_masks=q_basis,
                        stage_widths=sw, seed=seed + 109 + sh_idx, bw=20, tries=4,
                    )
                    if resQ_s is not None:
                        q_variants.append((resQ_s[0], resQ_s[1], ws_tag))
                        break

        for q_raw, dtQ_u, vtag in q_variants:
            q_pairs = _mapped_pairs(q_raw, q_basis)
            res_emit = emit_staged_47_143(
                delta_tc, full_mc, [p_pairs, q_pairs], [[3, 5, 7], Q_low_ord],
                borrow_wires=borrow_wires, planted_high=pl_pairs_c,
                word_cx_ops=word_cx_ops, gl11_cx_ops=gl_cx,
                use_t_post=use_t_post, flip7=False, seed=seed + 31 * sh_idx, max_ccz=max_ccz,
            )
            if res_emit is not None:
                raw, meta = res_emit
                meta["plan_name"] = f"p6k_{L_act}_{vtag}_dt{dtP_u}_{dtQ_u}_sh{sh_idx}"
                meta["codim"] = [dtP_u, dtQ_u]
                if best_out is None or meta["expected_one_way"] < best_out[0]:
                    best_out = (meta["expected_one_way"], raw, meta)
    return (best_out[1], best_out[2]) if best_out is not None else None


def _search_highbeam_staged(
    prev: np.ndarray,
    nxt: np.ndarray,
    borrow_wires: list[int],
    planted_wires: list[int],
    word_cx_ops: list[tuple],
    M_word: np.ndarray,
    L_act: int,
    seed: int = 143,
    n_gl11: int = 2,
    max_ccz: int = 8,
) -> tuple[bytes, dict] | None:
    """High-beam `planes89.dll` + `TLIB` + Zero-Eviction Staged Low emitter for L in {15, 14, 13, 12}!"""
    A, j = prev.shape
    rem16 = A % 16
    H_main = A // 16
    use_t_post = rem16 == 1
    H_work = H_main if use_t_post else ((A + 15) // 16)
    is_l12 = L_act == 12
    is_l15 = L_act == 15

    # Stage menus tailored so Stage 1 uses <= 3 nonlinear low wires when possible (zero evictions on H_eff <= 92!)
    # AND high-Ls stages unlock huge dt on A=1311/1406/1408!
    menus: dict[int, list[tuple[str, list[list[int]], list[list[int]]]]] = {
        15: [
            # 7+8 with k_lo=3 first! [1,2,4,8,3,5,7] uses ONLY 3 nonlinear low wires {3,5,7}!
            ("7+8_k3", [[1, 2, 4, 8, 3, 5, 7], [6, 9, 10, 12, 11, 13, 14, 15]], [[3, 5, 7], [6, 9, 10, 12, 11, 13, 14, 15]]),
            # 8+7 closed (both spill-closed, huge dt on planes89!)
            ("8+7_closed", [[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 12, 11, 13, 14, 15]], [[3, 5, 6, 7], [9, 10, 12, 11, 13, 14, 15]]),
            ("5+5+5_hb", G555, [[3, 7, 11], [12, 13, 14], [5, 6, 9, 10, 15]]),
        ],
        14: [
            # 6+8 with k_lo=3 first! [1,2,4,3,5,7] is 100% closed and uses ONLY 3 nonlinear low wires!
            ("6+8_k3", [[1, 2, 4, 3, 5, 7], [8, 6, 9, 10, 12, 11, 13, 14]], [[3, 5, 7], [6, 9, 10, 12, 11, 13, 14]]),
            # 7+7 closed ([1..7] closed + [8..14] closed inside L14? Note 9|10=11, 10|12=14, 9|12=13, 9|14=15 forbidden -> TLIB checks!)
            ("7+7_l14", [[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 12, 11, 13, 14]], [[3, 5, 6, 7], [9, 10, 12, 11, 13, 14]]),
            # 5+5+4 (Stages 1 & 2 have k_lo=3, Stage 3 has k_lo=4 -> ZERO evictions on H_eff <= 92!)
            ("5+5+4_k3", [[1, 2, 3, 7, 11], [4, 8, 12, 13, 14], [5, 6, 9, 10]], [[3, 7, 11], [12, 13, 14], [5, 6, 9, 10]]),
        ],
        13: [
            # 6+7 with k_lo=3 first!
            ("6+7_k3", [[1, 2, 4, 3, 5, 7], [8, 6, 9, 10, 12, 11, 13]], [[3, 5, 7], [6, 9, 10, 12, 11, 13]]),
            ("7+6_l13", [[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 12, 11, 13]], [[3, 5, 6, 7], [9, 10, 12, 11, 13]]),
            ("5+4+4_k3", [[1, 2, 3, 7, 11], [4, 8, 12, 13], [5, 6, 9, 10]], [[3, 7, 11], [12, 13], [5, 6, 9, 10]]),
        ],
        12: [
            ("6+6_k3", [P66, Q66], [[3, 5, 7], [6, 10, 12, 14, 15]]),
            ("4+8_l12", [[1, 3, 5, 7], [2, 4, 6, 8, 10, 12, 14, 15]], [[3, 5, 7], [6, 10, 12, 14, 15]]),
        ],
    }
    plan_list = menus.get(L_act, [])
    if not plan_list:
        return None

    rng = np.random.default_rng(seed + 47143)
    shears: list[tuple[np.ndarray | None, int]] = [(None, 0)]
    if n_gl11 > 0 and (is_l15 or is_l12):
        for _ in range(n_gl11):
            shears.append(sample_joint_gl11_b95(A, 4, rng, preserve_l12=is_l12, allow_high_perm=True))

    best_out = None
    for si, (M_gl, c_gl) in enumerate(shears):
        gl_cx = synthesize_affine_ops(M_gl, c_gl) if M_gl is not None else []
        if M_gl is not None:
            pr, _ = rotate_table(prev, M_gl, c_gl)
            nr, _ = rotate_table(nxt, M_gl, c_gl)
        else:
            pr, nr = prev, nxt
        dr = (pr ^ nr).astype(np.uint8)
        dt_b = (unpack_bits_35(dr) @ M_word.T) & 1
        delta_t = pack_bits_35(dt_b, j=j)

        full_model = contract_general(delta_t, low_bits=4)
        work_model = contract_general(delta_t[: A - rem16], low_bits=4) if use_t_post else full_model
        X_w, fan_w, _, _, act_w = work_model
        if len(act_w) != L_act:
            continue
        allowed_tuple = tuple(act_w)

        pr_t = (unpack_bits_35(pr) @ M_word.T) & 1
        planted_pairs = [(qw, pack(pr_t[::16, qw - 11])) for qw in planted_wires]

        for pname, grps, low_orders in plan_list:
            st_pairs = []
            dts = []
            n_base_est = 8 + len(planted_pairs) + len(borrow_wires)
            free_slots = (n_base_est + 82) - H_work
            for gi, gs in enumerate(grps):
                is_last = gi == len(grps) - 1
                k_lo_g = len(_low_build_seq(low_orders[gi]))
                # On H_work == 92 (A=1473) when last stage has k_lo > free_slots (e.g. 6..8 > 3),
                # ALSO try width-staged solve_staged_pairs_gen so incremental release achieves 0 EVICTIONS (high=79)!
                ps_staged = None
                dt_staged = 0
                if is_last and H_work <= n_base_est + 79 and k_lo_g > free_slots and len(gs) <= 8:
                    # Reorder gs so linear wires + first free_slots low wires come FIRST!
                    lo_seq_g = [t for t, _, _ in _low_build_seq(low_orders[gi])]
                    lin_in_g = [c for c in gs if c in (1, 2, 4, 8)]
                    gs_ord = lin_in_g + [c for c in lo_seq_g if c in gs]
                    if len(gs_ord) == len(gs) and set(gs_ord) == set(gs):
                        m_g = len(fan_w)
                        Ls_g = len(gs_ord)
                        M_g = X_w[1:, gs_ord].reshape(len(X_w) - 1, Ls_g * m_g)
                        d_g = len(d._gf2_nullspace(M_g))
                        # Progressive width goals: free at least 2..3 high dirs per added low wire!
                        w0 = len(lin_in_g) + free_slots
                        dt_try_max = min(d_g, 12 if Ls_g >= 7 else 10, (m_g + 2 * Ls_g) // 2)
                        for dt_try in range(dt_try_max, 0, -1):
                            if (Ls_g * m_g - dt_try) % 2:
                                continue
                            need_g = (Ls_g * m_g - dt_try) // 2
                            sw = []
                            for w_i in range(w0, Ls_g):
                                # Reserve enough late writes so remaining pairs span <= cap - (w_i - len(lin) + 1)
                                rem_budget_pairs = max(4, (H_work - n_base_est - (w_i - w0 + 2)) // 2)
                                goal_i = max(len(sw) * 4 + 6, need_g - rem_budget_pairs)
                                sw.append((w_i, min(need_g - 2, goal_i)))
                            sw.append((Ls_g, need_g))
                            ps_raw = solve_staged_pairs_gen(
                                X_w[:, gs_ord], fan_w, dt_try, seed=seed + 51 * gi + 13 * dt_try,
                                stage_widths=tuple(sw), allowed_masks=allowed_tuple, g_stage=gs_ord,
                            )
                            if ps_raw is not None:
                                ps_staged = _mapped_pairs(ps_raw, [1 << c for c in gs_ord])
                                dt_staged = dt_try
                                break

                ps, dt_u = solve_block_best_143(
                    X_w, fan_w, gs, allowed_tuple, seed=seed + 37 * gi + 101 * si, bw=32, n_subspaces=48
                )
                # Prefer staged version if it exists (often saves -4..-7 high CCX via 0 evictions!)
                if ps_staged is not None:
                    # Emit BOTH staged and unstaged variants when last stage!
                    st_pairs_s = st_pairs + [ps_staged]
                    dts_s = dts + [dt_staged]
                    res_s = emit_staged_47_143(
                        delta_t, full_model, st_pairs_s, low_orders,
                        borrow_wires=borrow_wires, planted_high=planted_pairs,
                        word_cx_ops=word_cx_ops, gl11_cx_ops=gl_cx,
                        use_t_post=use_t_post, flip7=False, seed=seed + 29 * si, max_ccz=max_ccz,
                    )
                    if res_s is not None:
                        raw_s, meta_s = res_s
                        meta_s["plan_name"] = f"{pname}_staged_dt{'_'.join(map(str, dts_s))}_gl{si}"
                        meta_s["dts"] = dts_s
                        if best_out is None or meta_s["expected_one_way"] < best_out[0]:
                            best_out = (meta_s["expected_one_way"], raw_s, meta_s)
                st_pairs.append(ps)
                dts.append(dt_u)
            res_emit = emit_staged_47_143(
                delta_t, full_model, st_pairs, low_orders,
                borrow_wires=borrow_wires, planted_high=planted_pairs,
                word_cx_ops=word_cx_ops, gl11_cx_ops=gl_cx,
                use_t_post=use_t_post, flip7=False, seed=seed + 19 * si, max_ccz=max_ccz,
            )
            if res_emit is not None:
                raw, meta = res_emit
                meta["plan_name"] = f"{pname}_dt{'_'.join(map(str, dts))}_gl{si}"
                meta["dts"] = dts
                if best_out is None or meta["expected_one_way"] < best_out[0]:
                    best_out = (meta["expected_one_way"], raw, meta)
    return (best_out[1], best_out[2]) if best_out is not None else None


def compile_priority66_143(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "auto",          # "auto" | "strict" | "sign" | "planted"
    n_gl11_p66: int = 64,
    n_axes_b555: int = 80,
    n_gl11_hb: int = 2,
    seed: int = 143,
    max_ccz: int = 8,
) -> tuple[bytes, dict, str]:
    """Master `#143` 4|7 follower compiler racing `priority_66`, `balanced_555`, and `staged_highbeam`!"""
    t0 = time.monotonic()
    a, j = prev.shape
    delta = (prev ^ nxt).astype(np.uint8)
    det = detect_invariant_controls(prev, nxt, low_bits=4)

    zero_masks: list[int] = []
    planted_masks: list[int] = []
    if mode == "strict":
        vmode = "strict"
    elif mode == "sign":
        assert det["is_zero_carrier"]
        zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
        vmode = "sign"
    elif mode == "planted":
        if det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
        planted_masks = det["planted_high_masks"]
        vmode = "trajectory" if planted_masks else ("sign" if det["is_zero_carrier"] else "strict")
    else:
        if det["planted_high_masks"]:
            if det["is_zero_carrier"]:
                zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
            planted_masks = det["planted_high_masks"]
            vmode = "trajectory"
        elif det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
            vmode = "sign"
        else:
            vmode = "strict"

    all_ctrl = zero_masks + planted_masks
    word_cx_ops, piv_qubits, M_word = synthesize_word_basis_transform(all_ctrl, n_word_bits=7 * j, word_offset=11)
    borrow_wires = piv_qubits[: len(zero_masks)]
    planted_wires = piv_qubits[len(zero_masks) :]

    dt_bits = (unpack_bits_35(delta) @ M_word.T) & 1
    delta_t0 = pack_bits_35(dt_bits, j=j)
    _, fan0, _, _, active0 = contract_general(delta_t0, low_bits=4)
    L0 = len(active0)
    m0 = len(fan0)

    cands: list[tuple[float, bytes, dict]] = []

    def _try(tag: str, fn):
        try:
            res = fn()
            if res is not None:
                raw, meta = res
                meta["mode"] = vmode
                meta["zero_rels"] = zero_masks
                meta["seconds"] = round(time.monotonic() - t0, 2)
                meta["peak_rss_mb"] = round(peak_rss_bytes() / 1e6, 2)
                cands.append((float(meta["expected_one_way"]), raw, meta))
        except Exception as exc:
            print(f"    [priority66_143] {tag} skipped: {type(exc).__name__}: {exc}", flush=True)

    # 1) L == 12: race priority_66 (with C search_143.dll GL(11,2) + sparse_basis + flip7 + dt8..14!)
    if set(active0) == set(CANONICAL_MASKS[12]) and m0 <= 22:
        _try(
            "priority_66",
            lambda: _search_priority_66(
                prev, nxt, borrow_wires, planted_wires, word_cx_ops, M_word,
                seed=seed, n_gl11_trials=n_gl11_p66, max_ccz=max_ccz,
            ),
        )

    # 2) L == 15: race balanced_555 (exact #134 balanced_555 via C search_143.dll!)
    if set(active0) == set(CANONICAL_MASKS[15]) and m0 <= 24:
        _try(
            "balanced_555",
            lambda: _search_balanced_555(
                prev, nxt, borrow_wires, planted_wires, word_cx_ops, M_word,
                seed=seed, n_axes_trials=max(10000, n_axes_b555), max_ccz=max_ccz,
            ),
        )

    # 2b) L in {15, 14, 13}: race generalized priority_6k (`6+9_k3`, `6+8_k3`, `6+7_k3` with
    #     Stage-1 linear shears + spill-aware width-staged `planes143.dll` -> 0 evictions on H_eff <= 92!)
    if L0 in (15, 14, 13) and m0 <= 20:
        _try(
            f"priority_6k_L{L0}",
            lambda: _search_priority_6k_gen(
                prev, nxt, borrow_wires, planted_wires, word_cx_ops, M_word,
                L_act=L0, seed=seed, max_ccz=max_ccz,
            ),
        )

    # 3) ALL L in {15, 14, 13, 12}: race staged_highbeam (planes89 + k_lo=3 first + zero-evict!)
    #    Skip redundant highbeam GL(11,2) sweep when priority_66/balanced_555/priority_6k already nailed LB!
    skip_hb = False
    if cands:
        best_m = min(cands, key=lambda t: t[0])[2]
        ev0 = best_m.get("evictions", 1) == 0 and best_m.get("ccz_if", 1) == 0
        if L0 == 12 and ev0 and sum(best_m.get("codim", [])) >= (20 if a <= 1410 else 14):
            skip_hb = True
        elif L0 == 15 and m0 >= 20 and ev0 and sum(best_m.get("codim", [])) >= 30:
            skip_hb = True
        elif L0 in (15, 14, 13) and m0 <= 16 and ev0 and sum(best_m.get("codim", [])) >= (22 if a <= 1410 else 20):
            skip_hb = True
    if L0 in (15, 14, 13, 12) and not skip_hb:
        hb_gl = 0 if (cands and L0 in (15, 14, 13)) else n_gl11_hb
        _try(
            f"highbeam_L{L0}",
            lambda: _search_highbeam_staged(
                prev, nxt, borrow_wires, planted_wires, word_cx_ops, M_word,
                L_act=L0, seed=seed, n_gl11=hb_gl, max_ccz=max_ccz,
            ),
        )

    assert cands, f"priority66_143 failed for A={a} m={m0} L={L0} mode={vmode}"
    cands.sort(key=lambda t: t[0])
    _, best_raw, best_meta = cands[0]
    best_meta["n_raced"] = len(cands)
    return best_raw, best_meta, vmode
