#!/usr/bin/env python3
# Copyright 2026 Moonshot Research Lab #3 (Arena FeMoCo #4)
# SPDX-License-Identifier: Apache-2.0
#
# Lineage & Attribution (Apache-2.0):
# - Original VQCC chemistry loader compiler lineage: Syed Asad Ali
#   (syed3000/vqcc-own-circuit-portfolio, Apache-2.0).
# - Bilinear 4|7 group-step, C-4 68-AND cache, cross-group column/row kills,
#   exact GF(2^16) linear matroid parity pairing, and symbolic 35-bit full-XOR
#   certification concepts build on public Apache-2.0 VQCC research by Team ThemBones,
#   Aaron Flouro, James Barlow (manwithacat), Jake D'Amico, acceleratorer-vqcc,
#   and contributors; cleanly implemented from scratch here for 100% full-XOR
#   signed-gauge (bit 6 == bit 5) chemistry loaders with zero word-qubit controls.
"""Clean-from-source 100% Full-XOR 4|7 Chemistry ANGLE_k Loader Compiler & Symbolic Prover."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "3")
for _extra_p in (
    "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix",
    "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers",
):
    if os.path.isdir(_extra_p) and _extra_p not in sys.path:
        sys.path.insert(0, _extra_p)

import numpy as np


def _load_fast_gf16():
    base = Path(__file__).resolve().parent
    so_path = base / ("fast_gf16.dll" if os.name == "nt" else "fast_gf16.so")
    if not so_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.c_parity_rank_blocks.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        lib.c_parity_rank_blocks.restype = ctypes.c_int
        lib.c_parity_self_reduce.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
        ]
        lib.c_parity_self_reduce.restype = ctypes.c_int
        return lib
    except Exception:
        return None


_FAST_GF16 = _load_fast_gf16()


# =============================================================================
# GF(2) Bitset Linear Algebra & GF(2^16) Vectorized Rank (Lovasz Matroid Parity)
# =============================================================================


def iter_bits(x: int):
    while x:
        lsb = x & -x
        yield lsb.bit_length() - 1
        x ^= lsb


class GF2Span:
    """Incremental GF(2) row-echelon span over Python int bitsets with exact solve()."""

    __slots__ = ("piv", "added")

    def __init__(self) -> None:
        self.piv: dict[int, tuple[int, int]] = {}
        self.added: int = 0

    def copy(self) -> "GF2Span":
        s = GF2Span()
        s.piv = dict(self.piv)
        s.added = self.added
        return s

    @property
    def rank(self) -> int:
        return len(self.piv)

    def contains(self, v: int) -> bool:
        while v:
            p = v.bit_length() - 1
            entry = self.piv.get(p)
            if entry is None:
                return False
            v ^= entry[0]
        return True

    def add(self, v: int) -> bool:
        idx = self.added
        self.added += 1
        comb = 1 << idx
        while v:
            p = v.bit_length() - 1
            entry = self.piv.get(p)
            if entry is None:
                self.piv[p] = (v, comb)
                return True
            v ^= entry[0]
            comb ^= entry[1]
        return False

    def add_if_indep(self, v: int) -> bool:
        r = v
        comb = 1 << self.added
        while r:
            p = r.bit_length() - 1
            entry = self.piv.get(p)
            if entry is None:
                self.piv[p] = (r, comb)
                self.added += 1
                return True
            r ^= entry[0]
            comb ^= entry[1]
        return False

    def solve(self, v: int) -> list[int] | None:
        comb = 0
        while v:
            p = v.bit_length() - 1
            entry = self.piv.get(p)
            if entry is None:
                return None
            v ^= entry[0]
            comb ^= entry[1]
        return list(iter_bits(comb))


def gf2_nullspace(rows: list[int], width: int) -> list[int]:
    """Basis of {x in GF(2)^width : popcount(x & r) % 2 == 0 for all r in rows}."""
    piv: dict[int, int] = {}
    for r in rows:
        v = r
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p]
            else:
                for q in sorted(piv.keys(), reverse=True):
                    if q < p and ((v >> q) & 1):
                        v ^= piv[q]
                for q in list(piv):
                    if (piv[q] >> p) & 1:
                        piv[q] ^= v
                piv[p] = v
                break
    out: list[int] = []
    for f in range(width):
        if f in piv:
            continue
        x = 1 << f
        for p, v in piv.items():
            if (v >> f) & 1:
                x |= 1 << p
        out.append(x)
    return out


def gf2_rank(rows: list[int]) -> int:
    piv: dict[int, int] = {}
    for r in rows:
        v = r
        while v:
            p = v.bit_length() - 1
            pv = piv.get(p)
            if pv is None:
                piv[p] = v
                break
            v ^= pv
    return len(piv)


# ---- GF(2^16) tables (x^16 + x^12 + x^3 + x + 1 = 0x1100B) ----
_EXP16 = np.empty(2 * 65535, dtype=np.uint16)
_LOG16 = np.zeros(65536, dtype=np.int32)
_v16 = 1
for _i16 in range(65535):
    _EXP16[_i16] = _v16
    _EXP16[_i16 + 65535] = _v16
    _LOG16[_v16] = _i16
    _v16 <<= 1
    if _v16 & 0x10000:
        _v16 ^= 0x1100B


def gf16_rank(mat: np.ndarray) -> int:
    """Fast vectorized rank of a square uint16 matrix over GF(2^16) (modifies copy)."""
    M = mat.copy()
    u = M.shape[0]
    r = 0
    for c in range(u):
        if r >= u:
            break
        nz = np.flatnonzero(M[r:, c])
        if nz.size == 0:
            continue
        p = r + int(nz[0])
        if p != r:
            M[[r, p]] = M[[p, r]]
        inv_piv = int(_EXP16[65535 - _LOG16[int(M[r, c])]])
        below = np.flatnonzero(M[r + 1 :, c])
        if below.size:
            rb = r + 1 + below
            row_r = M[r, c:]
            nzc = np.flatnonzero(row_r)
            lf = _LOG16[_EXP16[_LOG16[M[rb, c]] + _LOG16[inv_piv]]]
            lr = _LOG16[row_r[nzc]]
            M[np.ix_(rb, c + nzc)] ^= _EXP16[lf[:, None] + lr[None, :]]
        r += 1
    return r


def _feature_vec(y: int, s: int, n: int, b: int) -> int:
    v = 0
    for o in iter_bits(s):
        v |= y << (o * n)
    return v


def _kernel_for_fanout(phi: list[int], s: int, n: int) -> list[int]:
    """Basis of Y(s) = {y in GF(2)^n : <f, y (x) s> = 0 for all f in phi}."""
    mask_n = (1 << n) - 1
    eqs: list[int] = []
    outs = list(iter_bits(s))
    for f in phi:
        m = 0
        for o in outs:
            m ^= (f >> (o * n)) & mask_n
        if m:
            eqs.append(m)
    return gf2_nullspace(eqs, n)


def _pack_blocks_for_c(blocks: list[tuple[int, list[int], np.ndarray]], u: int):
    nb = len(blocks)
    bs = np.empty(nb, dtype=np.int32)
    boff = np.empty(nb, dtype=np.int32)
    blen = np.empty(nb, dtype=np.int32)
    ys_all = []
    vs_all = []
    off = 0
    for i, (s, ys, vecs) in enumerate(blocks):
        d = len(ys)
        bs[i] = s
        boff[i] = off
        blen[i] = d
        off += d
        ys_all.extend(ys)
        vs_all.append(np.ascontiguousarray(vecs, dtype=np.uint8))
    ys_arr = np.asarray(ys_all, dtype=np.uint32)
    vs_arr = np.ascontiguousarray(np.vstack(vs_all) if vs_all else np.zeros((0, u), dtype=np.uint8), dtype=np.uint8)
    return bs, boff, blen, ys_arr, vs_arr


def _parity_rank_blocks(blocks: list[tuple[int, list[int], np.ndarray]], u: int, seed_or_rng) -> int:
    """2*nu = rank_{GF(2^16)}(sum_s B_s Z_s B_s^T) with random alternating Z_s."""
    if not blocks:
        return 0
    if _FAST_GF16 is not None and isinstance(seed_or_rng, (int, np.integer)):
        _bs, boff, blen, _ys, vs = _pack_blocks_for_c(blocks, u)
        return int(
            _FAST_GF16.c_parity_rank_blocks(
                len(blocks),
                boff.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                blen.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                vs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                int(u),
                ctypes.c_uint64(int(seed_or_rng) & 0xFFFFFFFFFFFFFFFF),
            )
        )
    rng = np.random.default_rng(int(seed_or_rng)) if isinstance(seed_or_rng, (int, np.integer)) else seed_or_rng
    M = np.zeros((u, u), dtype=np.uint16)
    for _s, _ys, vecs in blocks:
        d = vecs.shape[0]
        if d < 2:
            continue
        for i in range(d):
            ai = vecs[i]
            for j in range(i + 1, d):
                z = int(rng.integers(1, 65536))
                cj = vecs[j]
                alt = np.bitwise_xor(np.outer(ai, cj), np.outer(cj, ai))
                M ^= alt.astype(np.uint16) * np.uint16(z)
    return gf16_rank(M)


def _u_coords_basis(phi: list[int], width: int) -> tuple[list[int], GF2Span]:
    basis = gf2_nullspace(phi, width)
    sp = GF2Span()
    for bvec in basis:
        sp.add(bvec)
    return basis, sp


def _price_matroid_parity(
    n: int,
    b: int,
    phi: list[int],
    seed: int = 0,
) -> int:
    """Fast Lovasz linear matroid parity price estimate: dim(U) - nu(U) (no self-reduction)."""
    width = n * b
    basis_u, sp_u = _u_coords_basis(phi, width)
    u = len(basis_u)
    if u == 0:
        return 0
    blocks: list[tuple[int, list[int], np.ndarray]] = []
    for s in range(1, 1 << b):
        ker = _kernel_for_fanout(phi, s, n)
        if len(ker) < 2:
            continue
        arr_list = []
        for y in ker:
            idx = sp_u.solve(_feature_vec(y, s, n, b))
            assert idx is not None, "feature outside U"
            arr = np.zeros(u, dtype=np.uint8)
            arr[idx] = 1
            arr_list.append(arr)
        blocks.append((s, ker, np.stack(arr_list, axis=0)))
    if not blocks:
        return u
    r = _parity_rank_blocks(blocks, u, int(seed))
    return u - r // 2


def solve_group_matroid_parity(
    rows: list[int],
    n: int,
    b: int,
    phi: list[int],
    seed: int = 0,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]] | None:
    """Exact linear matroid parity pairing inside U = Phi^perp for a group of b outputs on n low coords."""
    width = n * b
    basis_u, sp_u = _u_coords_basis(phi, width)
    u = len(basis_u)
    if u == 0:
        return [], []

    def coords_u(v: int) -> np.ndarray:
        idx = sp_u.solve(v)
        assert idx is not None, "feature outside U"
        arr = np.zeros(u, dtype=np.uint8)
        arr[idx] = 1
        return arr

    blocks: list[tuple[int, list[int], np.ndarray]] = []
    for s in range(1, 1 << b):
        ker = _kernel_for_fanout(phi, s, n)
        if len(ker) < 2:
            continue
        vecs = np.stack([coords_u(_feature_vec(y, s, n, b)) for y in ker], axis=0)
        blocks.append((s, ker, vecs))

    if not blocks:
        return None

    sp = GF2Span()
    chosen: list[tuple[int, int]] = []
    prods: list[tuple[int, int]] = []

    if _FAST_GF16 is not None:
        bs, boff, blen, ys_arr, vs_arr = _pack_blocks_for_c(blocks, u)
        max_p = u
        out_s = np.empty(max_p, dtype=np.int32)
        out_y1 = np.empty(max_p, dtype=np.uint32)
        out_y2 = np.empty(max_p, dtype=np.uint32)
        n_pairs = int(
            _FAST_GF16.c_parity_self_reduce(
                len(blocks),
                bs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                boff.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                blen.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ys_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                vs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                int(u),
                ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
                out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                out_y1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_y2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                max_p,
            )
        )
        if n_pairs == 0:
            return None
        for idx_p in range(n_pairs):
            s_i, y1_i, y2_i = int(out_s[idx_p]), int(out_y1[idx_p]), int(out_y2[idx_p])
            v1 = _feature_vec(y1_i, s_i, n, b)
            v2 = _feature_vec(y2_i, s_i, n, b)
            if sp.contains(v1):
                continue
            sp2 = sp.copy()
            sp2.add(v1)
            if not sp2.add(v2):
                continue
            sp = sp2
            i1 = len(chosen)
            chosen.append((y1_i, s_i))
            chosen.append((y2_i, s_i))
            prods.append((i1, i1 + 1))
    else:
        r_max = max(_parity_rank_blocks(blocks, u, int(seed) + 17 * t) for t in range(2))
        if r_max == 0:
            return None

        for i in range(len(blocks) - 1, -1, -1):
            trial = blocks[:i] + blocks[i + 1 :]
            rt = _parity_rank_blocks(trial, u, int(seed) + 1000 + 31 * i)
            if rt < r_max:
                rt = max(rt, _parity_rank_blocks(trial, u, int(seed) + 2000 + 31 * i))
            if rt == r_max:
                blocks = trial

        py_rng = random.Random(seed ^ 0xABCDEF12)
        for i in range(len(blocks)):
            while True:
                s_i, ys_i, vecs_i = blocks[i]
                d = len(ys_i)
                if d <= 2:
                    break
                shrunk = False
                for att in range(8):
                    drop = py_rng.randrange(d)
                    new_ys: list[int] = []
                    new_vecs: list[np.ndarray] = []
                    for j in range(d):
                        if j == drop:
                            continue
                        yj = ys_i[j]
                        vj = vecs_i[j].copy()
                        if py_rng.getrandbits(1):
                            yj ^= ys_i[drop]
                            vj ^= vecs_i[drop]
                        new_ys.append(yj)
                        new_vecs.append(vj)
                    trial = list(blocks)
                    trial[i] = (s_i, new_ys, np.stack(new_vecs, axis=0))
                    rt = _parity_rank_blocks(trial, u, int(seed) + 5000 + 97 * i + 7 * att)
                    if rt == r_max:
                        blocks = trial
                        shrunk = True
                        break
                if not shrunk:
                    break

        for s_i, ys_i, _ in blocks:
            for j in range(0, len(ys_i) - 1, 2):
                v1 = _feature_vec(ys_i[j], s_i, n, b)
                v2 = _feature_vec(ys_i[j + 1], s_i, n, b)
                if sp.contains(v1):
                    continue
                sp2 = sp.copy()
                sp2.add(v1)
                if not sp2.add(v2):
                    continue
                sp = sp2
                i1 = len(chosen)
                chosen.append((ys_i[j], s_i))
                chosen.append((ys_i[j + 1], s_i))
                prods.append((i1, i1 + 1))

    def is_covered() -> bool:
        return all(sp.contains(rw) for rw in rows)

    if not is_covered():
        for s in range(1, 1 << b):
            for y in _kernel_for_fanout(phi, s, n):
                v = _feature_vec(y, s, n, b)
                if not sp.contains(v):
                    sp.add(v)
                    chosen.append((y, s))
                    prods.append((len(chosen) - 1, -1))
                    if is_covered():
                        break
            if is_covered():
                break
    if not is_covered():
        return None
    return chosen, prods


def solve_group_greedy(
    rows: list[int],
    n: int,
    b: int,
    phi: list[int],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]] | None:
    sp = GF2Span()
    chosen: list[tuple[int, int]] = []
    prods: list[tuple[int, int]] = []
    kernels = [_kernel_for_fanout(phi, s, n) for s in range(1, 1 << b)]

    def is_covered() -> bool:
        return all(sp.contains(rw) for rw in rows)

    done = is_covered()
    for _ in range(4):
        if done:
            break
        for s_idx, ys in enumerate(kernels):
            s = s_idx + 1
            if done:
                break
            for i in range(len(ys) - 1):
                if done:
                    break
                v1 = _feature_vec(ys[i], s, n, b)
                if sp.contains(v1):
                    continue
                for j in range(i + 1, len(ys)):
                    v2 = _feature_vec(ys[j], s, n, b)
                    sp2 = sp.copy()
                    sp2.add(v1)
                    if not sp2.add(v2):
                        continue
                    sp = sp2
                    i1 = len(chosen)
                    chosen.append((ys[i], s))
                    chosen.append((ys[j], s))
                    prods.append((i1, i1 + 1))
                    done = is_covered()
                    break

    for s_idx, ys in enumerate(kernels):
        if done:
            break
        s = s_idx + 1
        for y in ys:
            v = _feature_vec(y, s, n, b)
            if sp.contains(v):
                continue
            sp.add(v)
            chosen.append((y, s))
            prods.append((len(chosen) - 1, -1))
            if is_covered():
                done = True
                break
    if not done:
        return None
    return chosen, prods


@dataclass
class GroupProduct:
    y1: int
    y2: int
    s: int
    a1: int
    a2: int


def _products_from_choice(
    rows: list[int],
    n: int,
    b: int,
    chosen: list[tuple[int, int]],
    prods: list[tuple[int, int]],
) -> list[GroupProduct]:
    sp = GF2Span()
    for y, s in chosen:
        assert sp.add(_feature_vec(y, s, n, b)), "chosen features not independent"
    carried = [0] * len(chosen)
    for h_i, rw in enumerate(rows):
        idx = sp.solve(rw)
        assert idx is not None, "row outside chosen features"
        for f_i in idx:
            carried[f_i] |= 1 << h_i
    out: list[GroupProduct] = []
    for f1, f2 in prods:
        y1, s = chosen[f1]
        a1 = carried[f1]
        if f2 >= 0:
            y2, s2 = chosen[f2]
            assert s2 == s
            a2 = carried[f2]
        else:
            y2, a2 = 0, 0
        if a1 == 0 and a2 == 0:
            continue
        if a1 == 0 and a2 != 0:
            y1, a1, y2, a2 = y2, a2, 0, 0
        out.append(GroupProduct(y1=y1, y2=y2, s=s, a1=a1, a2=a2))
    return out


def solve_group_best(
    rows: list[int],
    n: int,
    b: int,
    seed: int = 0,
    tries: int = 8,
    use_parity: bool = True,
) -> list[GroupProduct]:
    width = n * b
    dim_w = gf2_rank(rows)
    if dim_w == 0:
        return []
    floor_p = (dim_w + 1) // 2
    perp = gf2_nullspace(rows, width)
    rng = random.Random(seed * 0x9E3779B97F4A7C15 + 1337)

    def random_phi(dim_e: int) -> list[int]:
        if dim_e == 0:
            return []
        if dim_e >= len(perp):
            return list(perp)
        sp = GF2Span()
        out: list[int] = []
        for _ in range(64 * (dim_e + 1)):
            v = 0
            for p in perp:
                if rng.getrandbits(1):
                    v ^= p
            if v and sp.add_if_indep(v):
                out.append(v)
                if len(out) == dim_e:
                    break
        return out

    best_prods: list[GroupProduct] | None = None

    e_std = min(len(perp), max(0, n - 2))
    for t in range(max(1, tries)):
        phi = random_phi(e_std)
        res = solve_group_greedy(rows, n, b, phi)
        if res is not None:
            gp = _products_from_choice(rows, n, b, res[0], res[1])
            if best_prods is None or len(gp) < len(best_prods):
                best_prods = gp
                if len(best_prods) <= floor_p:
                    return best_prods

    if use_parity and b <= 6 and (best_prods is None or len(best_prods) > floor_p):
        exact_floor = floor_p
        if dim_w % 2 == 0 and perp:
            p_w = _price_matroid_parity(n, b, perp, seed=seed * 73 + 11)
            if dim_w - p_w < dim_w // 2:
                exact_floor += 1
        if best_prods is not None and len(best_prods) <= exact_floor:
            return best_prods

        e_lo = min(len(perp), max(0, n - 2))
        e_hi = min(len(perp), n + 2)
        cands: list[list[int]] = []
        for e_try in range(e_lo, e_hi + 1):
            if best_prods is not None and (width - e_try + 1) // 2 >= len(best_prods):
                continue
            n_tr = 3 if e_try <= n else 2
            for _ in range(n_tr):
                phi = random_phi(e_try)
                if len(phi) == e_try:
                    cands.append(phi)
        if cands:
            priced = sorted(
                ((_price_matroid_parity(n, b, phi, seed=seed * 101 + idx * 17), idx) for idx, phi in enumerate(cands)),
                key=lambda x: x[0],
            )
            for pr_est, idx in priced[:3]:
                if best_prods is not None and pr_est >= len(best_prods):
                    break
                res = solve_group_matroid_parity(rows, n, b, cands[idx], seed=seed * 100 + idx * 13 + 7)
                if res is not None:
                    gp = _products_from_choice(rows, n, b, res[0], res[1])
                    if best_prods is None or len(gp) < len(best_prods):
                        best_prods = gp
                        if len(best_prods) <= exact_floor:
                            return best_prods

    if best_prods is None:
        for e_try in range(e_std - 1, -1, -1):
            phi = random_phi(e_try)
            res = solve_group_greedy(rows, n, b, phi)
            if res is not None:
                best_prods = _products_from_choice(rows, n, b, res[0], res[1])
                break
    assert best_prods is not None, f"solve_group_best failed for n={n}, b={b}, dim_w={dim_w}"
    return best_prods


# =============================================================================
# Cross-Group Column / Row Kills + Live Low Basis
# =============================================================================


class LowBasis:
    def __init__(self, n: int, killed_dirs: list[int]) -> None:
        self.n = n
        self.basis = gf2_nullspace(killed_dirs, n) if killed_dirs else [1 << i for i in range(n)]
        self.dim = len(self.basis)
        self.sp = GF2Span()
        for bv in self.basis:
            self.sp.add(bv)

    def compress_mask(self, y: int) -> int:
        idx = self.sp.solve(y)
        assert idx is not None, "low vector outside live subspace after column kill"
        out = 0
        for i in idx:
            out |= 1 << i
        return out

    def lift_mask(self, c: int) -> int:
        y = 0
        for i in iter_bits(c):
            y ^= self.basis[i]
        return y


@dataclass
class PoolItem:
    step_idx: int
    y1: int
    y2: int
    a1: int
    a2: int
    P_rows: list[int]
    value_bitset: int


def _solve_kills_free(
    tensor_X: list[list[int]],
    group_outs: list[int],
    pool: list[PoolItem],
    free_prods: list[list[int]],
    n: int,
    Hn: int,
    v_dirs: list[int],
    z_rows: list[int],
) -> tuple[list[list[int]], list[list[int]]] | None:
    """Solve joint column-kill (v_dirs) + row-kill (z_rows) linear system using pool + free padded cells."""
    k = len(v_dirs)
    d = len(z_rows)
    if k == 0 and d == 0:
        return ([[] for _ in group_outs], [[] for _ in group_outs])
    if not pool and not free_prods:
        return None
    z_lists = [list(iter_bits(z)) for z in z_rows]

    def coef(rows_oh: list[int]) -> int:
        c = 0
        pos = 0
        for vj in v_dirs:
            for h in range(Hn):
                if (rows_oh[h] & vj).bit_count() & 1:
                    c |= 1 << pos
                pos += 1
        for zl in z_lists:
            m = 0
            for h in zl:
                m ^= rows_oh[h]
            c |= m << pos
            pos += n
        return c

    sp = GF2Span()
    n_pool = len(pool)
    for p in pool:
        sp.add(coef(p.P_rows))
    for fp in free_prods:
        sp.add(coef(fp))
    pool_toggles: list[list[int]] = []
    free_toggles: list[list[int]] = []
    for o in group_outs:
        sol = sp.solve(coef(tensor_X[o]))
        if sol is None:
            return None
        pt = [i for i in sol if i < n_pool]
        ft = [i - n_pool for i in sol if i >= n_pool]
        pool_toggles.append(pt)
        free_toggles.append(ft)
    return pool_toggles, free_toggles


# =============================================================================
# 100% Full-XOR 4|7 Loader Compiler + KMX Emitter + Symbolic 35-Bit Prover
# =============================================================================


@dataclass
class CompiledLoader:
    k: int
    num_qubits: int
    toffoli_count: int
    cache_ccx: int
    output_ccx: int
    indep_outputs: int
    sparse_outputs: int
    used_c4: bool
    kmx_text: str
    group_sizes: list[int] = field(default_factory=list)
    group_products: list[int] = field(default_factory=list)


def _solve_c4_bank_set(
    targets_bits: list[int],
    A: int,
    low: int,
    n_sel: int,
    seed: int = 0,
) -> tuple[int, list[list[int]]] | None:
    L = 1 << low
    H = (A + L - 1) >> low
    lvalid = A - ((H - 1) << low)
    if lvalid == L or lvalid == 0:
        return None

    eqs: list[tuple[int, int]] = []
    eqs.append(((1 << H) - 1, 0))
    for i in range(n_sel - low):
        r = 0
        for h in range(H):
            if (h >> i) & 1:
                r |= 1 << h
        eqs.append((r, 0))
    eqs.append((1 << (H - 1), 1))
    for f in targets_bits:
        for l in range(lvalid):
            r = 0
            for h in range(H):
                a1 = (h << low) | l
                if a1 < A and ((f >> a1) & 1):
                    r |= 1 << h
            eqs.append((r, 0))

    piv: list[tuple[int, int, int]] = []
    for mask, rhs in eqs:
        for col, pm, pr in piv:
            if (mask >> col) & 1:
                mask ^= pm
                rhs ^= pr
        if mask == 0:
            if rhs:
                return None
            continue
        col = (mask & -mask).bit_length() - 1
        for idx in range(len(piv)):
            c2, pm2, pr2 = piv[idx]
            if (pm2 >> col) & 1:
                piv[idx] = (c2, pm2 ^ mask, pr2 ^ rhs)
        piv.append((col, mask, rhs))

    piv_cols = {c for c, _, _ in piv}
    rng = random.Random(seed * 997 + 17)
    V_mask = 0
    for h in range(H):
        if h not in piv_cols and rng.getrandbits(1):
            V_mask |= 1 << h
    for col, pm, pr in piv:
        val = pr ^ (((pm & ~(1 << col)) & V_mask).bit_count() & 1)
        if val:
            V_mask |= 1 << col

    n_pad = H * L - A
    pads: list[list[int]] = []
    for f in targets_bits:
        kappa = 0
        for h in iter_bits(V_mask):
            kappa ^= (f >> (h << low)) & 1
        row_pad = [0] * n_pad
        for a in range(A, H * L):
            l = a & (L - 1)
            s = 0
            for h in iter_bits(V_mask):
                if h < H - 1:
                    s ^= (f >> ((h << low) | l)) & 1
            row_pad[a - A] = kappa ^ s
        pads.append(row_pad)
    return V_mask, pads


def compile_loader_fullxor(
    words: np.ndarray,
    k: int,
    *,
    J: int = 5,
    brot: int = 7,
    low: int = 4,
    qubit_cap: int = 128,
    tries: int = 8,
    use_parity: bool = True,
    use_kills: bool = True,
    try_c4: bool = True,
    seed: int = 0,
) -> CompiledLoader:
    words = np.asarray(words, dtype=np.int64)
    A, n_cols = words.shape
    n_sel = max(1, (A - 1).bit_length())
    L = 1 << low
    H = (A + L - 1) >> low

    top_diff = ((words >> (brot - 1)) ^ (words >> (brot - 2))) & 1
    if np.any(top_diff):
        raise ValueError(f"Table is NOT in exact signed gauge (bit {brot-1} == bit {brot-2}): {int(top_diff.sum())} violations")

    def get_batch(bk: int) -> np.ndarray:
        out = np.zeros((A, J), dtype=np.int64)
        for j in range(J):
            col = bk * J + j
            if 0 <= col < n_cols:
                out[:, j] = words[:, col]
        return out

    cur_b = get_batch(k)
    prev_b = get_batch(k - 1) if k > 0 else np.zeros((A, J), dtype=np.int64)
    delta = cur_b ^ prev_b

    def word_q(j: int, b: int) -> int:
        return n_sel + j * brot + b

    targets_phys: list[list[int]] = []
    targets_bits: list[int] = []
    for j in range(J):
        for b in range(brot - 1):
            qs = [word_q(j, b)]
            if b == brot - 2:
                qs.append(word_q(j, brot - 1))
            targets_phys.append(qs)
            bv = 0
            col_bits = ((delta[:, j] >> b) & 1).tolist()
            for a, bit in enumerate(col_bits):
                if bit:
                    bv |= 1 << a
            targets_bits.append(bv)

    best_compiled: CompiledLoader | None = None
    c4_modes = [True, False] if try_c4 else [False]

    for use_c4 in c4_modes:
        c4_res = _solve_c4_bank_set(targets_bits, A, low, n_sel, seed=seed + k) if use_c4 else None
        if use_c4 and c4_res is None:
            continue
        V_mask, pads = c4_res if c4_res is not None else (0, [[0] * (H * L - A) for _ in targets_bits])
        try:
            comp = _compile_single_mode(
                targets_phys=targets_phys,
                targets_bits=targets_bits,
                A=A,
                n_sel=n_sel,
                J=J,
                brot=brot,
                low=low,
                H=H,
                qubit_cap=qubit_cap,
                k=k,
                use_c4=(c4_res is not None),
                V_mask=V_mask,
                pads=pads,
                tries=tries,
                use_parity=use_parity,
                use_kills=use_kills,
                seed=seed + k * 37,
            )
        except RuntimeError:
            continue
        if best_compiled is None or comp.toffoli_count < best_compiled.toffoli_count:
            best_compiled = comp

    assert best_compiled is not None, f"Failed to compile loader k={k}"
    return best_compiled


def _compile_single_mode(
    targets_phys: list[list[int]],
    targets_bits: list[int],
    *,
    A: int,
    n_sel: int,
    J: int,
    brot: int,
    low: int,
    H: int,
    qubit_cap: int,
    k: int,
    use_c4: bool,
    V_mask: int,
    pads: list[list[int]],
    tries: int,
    use_parity: bool,
    use_kills: bool,
    seed: int,
) -> CompiledLoader:
    L = 1 << low
    n_low = L - 1
    full_A = (1 << A) - 1
    first_scratch = n_sel + J * brot
    next_q = first_scratch

    syms_q: list[int] = list(range(n_sel))
    syms_val: list[int] = []
    for i in range(n_sel):
        v = 0
        for a in range(A):
            if (a >> i) & 1:
                v |= 1 << a
        syms_val.append(v)

    cache_ops: list[tuple[str, Any]] = []

    def alloc_scratch() -> int:
        nonlocal next_q
        if next_q >= qubit_cap:
            raise RuntimeError(f"Exceeded qubit cap {qubit_cap}")
        q = next_q
        next_q += 1
        return q

    def emit_cache_and(
        q_a: int,
        q_b: int,
        val_a: int,
        val_b: int,
        extra_xor_on_b: int | None = None,
        neg_b: bool = False,
    ) -> int:
        qt = alloc_scratch()
        cache_ops.append(("and", (q_a, q_b, qt, extra_xor_on_b, neg_b)))
        syms_q.append(qt)
        eff_b = (val_b ^ full_A) if neg_b else val_b
        syms_val.append(val_a & eff_b)
        return len(syms_q) - 1

    def low_vec(v: int) -> int:
        return v & ((1 << L) - 1)

    lows = GF2Span()
    lows.add((1 << L) - 1)
    low_syms: list[int] = []
    for i in range(low):
        lows.add(low_vec(syms_val[i]))
        low_syms.append(i)

    mono_sym: dict[int, int] = {1 << i: i for i in range(low)}
    for deg in range(2, low + 1):
        for m in range(1, L):
            if m.bit_count() != deg:
                continue
            top = m.bit_length() - 1
            prev_m = m ^ (1 << top)
            sa = mono_sym[prev_m]
            sb = top
            sc = emit_cache_and(syms_q[sa], syms_q[sb], syms_val[sa], syms_val[sb])
            mono_sym[m] = sc
            assert lows.add(low_vec(syms_val[sc]))
            low_syms.append(sc)
    assert lows.rank == L

    def bank_vec(v: int) -> int:
        r = 0
        for h in range(H):
            if (v >> (h << low)) & 1:
                r |= 1 << h
        return r

    def vsum_bank(bv: int) -> int:
        return (bv & V_mask).bit_count() & 1

    highs = GF2Span()
    highs.add((1 << H) - 1)
    high_syms: list[int] = []
    frontier: list[int] = []
    for i in range(low, n_sel):
        bv = bank_vec(syms_val[i])
        if highs.add_if_indep(bv):
            high_syms.append(i)
            frontier.append(i)

    target_high_rank = H - 1 if use_c4 else H
    while highs.rank < target_high_rank:
        nxt: list[int] = []
        for s_idx in frontier:
            for i in range(low, n_sel):
                if highs.rank >= target_high_rank:
                    break
                if s_idx == i:
                    continue
                val_prod = syms_val[s_idx] & syms_val[i]
                bv = bank_vec(val_prod)
                extra_xor = None
                neg_b = False
                if use_c4 and vsum_bank(bv):
                    found = False
                    # First try negating b (X on q_b): val_a & (~val_b) = val_a ^ (val_a & val_b)
                    val_neg = syms_val[s_idx] & (syms_val[i] ^ full_A)
                    bv_neg = bank_vec(val_neg)
                    if not vsum_bank(bv_neg) and not highs.contains(bv_neg):
                        val_prod = val_neg
                        bv = bv_neg
                        neg_b = True
                        found = True
                    if not found:
                        for c2 in high_syms:
                            if c2 == s_idx or c2 == i:
                                continue
                            if not vsum_bank(bank_vec(syms_val[s_idx] & syms_val[c2])):
                                continue
                            val_prod2 = syms_val[s_idx] & (syms_val[i] ^ syms_val[c2])
                            bv2 = bank_vec(val_prod2)
                            if not highs.contains(bv2):
                                val_prod = val_prod2
                                bv = bv2
                                extra_xor = syms_q[c2]
                                found = True
                                break
                    if not found:
                        continue
                if highs.contains(bv):
                    continue
                sc = emit_cache_and(
                    syms_q[s_idx],
                    syms_q[i],
                    syms_val[s_idx],
                    syms_val[i] if extra_xor is None else (syms_val[i] ^ syms_val[syms_q.index(extra_xor)]),
                    extra_xor_on_b=extra_xor,
                    neg_b=neg_b,
                )
                assert highs.add_if_indep(bv)
                high_syms.append(sc)
                nxt.append(sc)
        if not nxt:
            raise RuntimeError("High basis stopped growing (C-4 infeasible)")
        frontier = nxt

    Hn = len(high_syms)
    cache_ccx = len(cache_ops)

    have = GF2Span()
    have.add(full_A)
    for sv in syms_val:
        have.add(sv)
    first_basis = have.added

    basis_tidx: list[int] = []
    reaches_tidx: list[list[int]] = []
    for j, f in enumerate(targets_bits):
        sol = have.solve(f)
        if sol is not None:
            for idx in sol:
                if idx >= first_basis:
                    reaches_tidx[idx - first_basis].append(j)
        else:
            have.add(f)
            basis_tidx.append(j)
            reaches_tidx.append([j])

    r = len(basis_tidx)

    tensor_X: list[list[int]] = [[0] * Hn for _ in range(r)]
    for o in range(r):
        tj = basis_tidx[o]
        want = targets_bits[tj]
        pad_o = pads[tj]
        g_bank = [0] * L
        for h in range(H):
            col_l = 0
            for l in range(L):
                a = (h << low) | l
                bit = ((want >> a) & 1) if a < A else (pad_o[a - A] if use_c4 else 0)
                if bit:
                    col_l |= 1 << l
            sol_l = lows.solve(col_l)
            assert sol_l is not None
            for c_idx in sol_l:
                g_bank[c_idx] |= 1 << h
        for c_idx in range(1, L):
            sol_h = highs.solve(g_bank[c_idx])
            if sol_h is None:
                raise RuntimeError("C-4 bank function outside U")
            for h_idx in sol_h:
                if h_idx >= 1:
                    tensor_X[o][h_idx - 1] |= 1 << (c_idx - 1)

    supp_masks = []
    for o in range(r):
        sm = 0
        for h in range(Hn):
            sm |= tensor_X[o][h]
        supp_masks.append(sm)

    sparse_outs = [o for o in range(r) if 0 < supp_masks[o].bit_count() <= 4]
    dense_outs = [o for o in range(r) if o not in sparse_outs]

    out_steps: list[dict[str, Any]] = []
    pool: list[PoolItem] = []
    group_sizes: list[int] = []
    group_products: list[int] = []

    def eval_low(ymask: int) -> int:
        v = 0
        for t in iter_bits(ymask):
            v ^= syms_val[low_syms[t]]
        return v

    def eval_high(amask: int) -> int:
        v = 0
        for h in iter_bits(amask):
            v ^= syms_val[high_syms[h]]
        return v

    def add_group_products(gp_list: list[GroupProduct], G_outs: list[int], lb: LowBasis) -> None:
        for gp in gp_list:
            y1_full = lb.lift_mask(gp.y1)
            y2_full = lb.lift_mask(gp.y2) if gp.y2 else 0
            fan_tidxs: set[int] = set()
            for go_i in iter_bits(gp.s):
                o_idx = G_outs[go_i]
                for tj in reaches_tidx[o_idx]:
                    if tj in fan_tidxs:
                        fan_tidxs.remove(tj)
                    else:
                        fan_tidxs.add(tj)
            val = (eval_low(y1_full) ^ eval_high(gp.a2)) & (eval_low(y2_full) ^ eval_high(gp.a1))
            P_rows = [0] * Hn
            for h in iter_bits(gp.a1):
                P_rows[h] ^= y1_full
            for h in iter_bits(gp.a2):
                P_rows[h] ^= y2_full
            step_idx = len(out_steps)
            out_steps.append(
                {
                    "y1": y1_full,
                    "a1": gp.a1,
                    "y2": y2_full,
                    "a2": gp.a2,
                    "fan_tidxs": fan_tidxs,
                    "val": val,
                }
            )
            pool.append(PoolItem(step_idx=step_idx, y1=y1_full, y2=y2_full, a1=gp.a1, a2=gp.a2, P_rows=P_rows, value_bitset=val))

    # Build free padded-address rank-1 toggles on h = H - 1 (when not using C-4)
    free_prods: list[list[int]] = []
    alpha_last_mask = 0
    if not use_c4:
        lvalid = A - ((H - 1) << low)
        if 0 < lvalid < L:
            sol_h_last = highs.solve(1 << (H - 1))
            if sol_h_last is not None:
                alpha_rows = [h_idx - 1 for h_idx in sol_h_last if h_idx >= 1]
                for hr in alpha_rows:
                    alpha_last_mask |= 1 << hr
                for l_pad in range(lvalid, L):
                    sol_l_pad = lows.solve(1 << l_pad)
                    if sol_l_pad is None:
                        continue
                    beta_mask = 0
                    for c_idx in sol_l_pad:
                        if c_idx >= 1:
                            beta_mask |= 1 << (c_idx - 1)
                    if beta_mask:
                        fp = [0] * Hn
                        for hr in alpha_rows:
                            fp[hr] = beta_mask
                        free_prods.append(fp)

    def _make_row_kills(count: int, prefer_alpha: bool = True) -> list[int]:
        if count <= 0:
            return []
        out: list[int] = []
        sp_z = GF2Span()
        if prefer_alpha and alpha_last_mask:
            sp_z.add(alpha_last_mask)
            out.append(alpha_last_mask)
        for h in range(Hn - 1, -1, -1):
            if len(out) >= count:
                break
            m = 1 << h
            if sp_z.add_if_indep(m):
                out.append(m)
        return out

    def build_partitions(outs: list[int]) -> list[list[list[int]]]:
        m = len(outs)
        if m == 0:
            return [[]]
        parts: list[list[list[int]]] = []
        # P1: greedy 6s (standard)
        p1, i = [], 0
        while i < m:
            sz = 6 if m - i >= 6 else m - i
            p1.append(outs[i : i + sz]); i += sz
        parts.append(p1)
        # P2: 5s first, 6s at the end
        if m >= 10:
            n6 = m % 5
            n5 = (m - 6 * n6) // 5
            if n5 >= 0 and 5 * n5 + 6 * n6 == m:
                p2, i = [], 0
                for _ in range(n5):
                    p2.append(outs[i : i + 5]); i += 5
                for _ in range(n6):
                    p2.append(outs[i : i + 6]); i += 6
                if p2 not in parts:
                    parts.append(p2)
                # P2b: 6s first, 5s at the end (e.g. [6,5,5] for m=16: G0 builds larger pool for row kills on G1,G2!)
                p2b, i = [], 0
                for _ in range(n6):
                    p2b.append(outs[i : i + 6]); i += 6
                for _ in range(n5):
                    p2b.append(outs[i : i + 5]); i += 5
                if p2b not in parts:
                    parts.append(p2b)
        # P3: 6s with trailing 7 when m >= 19 and m % 6 == 1 (e.g. [6,6,6,7] for m=25: col-kill fires on b=7!)
        if m >= 19 and m % 6 == 1:
            p3, i = [], 0
            while m - i > 7:
                p3.append(outs[i : i + 6]); i += 6
            p3.append(outs[i:])
            if p3 not in parts:
                parts.append(p3)
        return parts

    best_part_run = None
    for p_idx, groups_dense in enumerate(build_partitions(dense_outs)):
        out_steps = []
        pool = []
        group_sizes = []
        group_products = []

        for gi, G_outs in enumerate(groups_dense):
            b = len(G_outs)
            best_choice = None
            avail = len(pool) + len(free_prods)

            # Candidate (v_dirs, z_rows) pairs: pure row kills (alpha_last first!), pure col kills, and joint col+row kills!
            kill_pairs: list[tuple[list[int], list[int]]] = [([], [])]
            if use_kills and avail >= n_low:
                # Row kills alone: alpha_last only costs max(0, n_low - len(free_prods)) pool eqs!
                free_sav = min(n_low, len(free_prods)) if alpha_last_mask else 0
                eff_pool_0 = len(pool) + free_sav
                max_d0 = min(Hn - 2, max(0, eff_pool_0 // n_low))
                for d_try in (max_d0, max_d0 - 1):
                    if d_try >= 1:
                        kill_pairs.append(([], _make_row_kills(d_try, prefer_alpha=True)))
                # 1 column kill (try unit + random low directions to hit full rank over pool!) + remaining row kills
                if len(pool) >= Hn - 2:
                    rng_k = random.Random(seed + p_idx * 313 + gi * 41)
                    v1_cands = [1 << (n_low - 1), 1 << (n_low - 2), 1]
                    for _ in range(8):
                        rv = rng_k.randrange(1, 1 << n_low)
                        if rv not in v1_cands:
                            v1_cands.append(rv)
                    rem1 = len(pool) - Hn + max(0, free_sav - 1)
                    max_d1 = min(Hn - 2, max(0, rem1 // (n_low - 1)))
                    got_v1 = False
                    for rv in v1_cands:
                        v1 = [rv]
                        if _solve_kills_free(tensor_X, G_outs, pool, free_prods, n_low, Hn, v1, []) is not None:
                            kill_pairs.append((v1, []))
                            for d_try in (max_d1, max_d1 - 1):
                                if d_try >= 1:
                                    kill_pairs.append((v1, _make_row_kills(d_try, prefer_alpha=True)))
                            got_v1 = True
                            break
                    if not got_v1 and len(pool) >= Hn:
                        kill_pairs.append(([1 << (n_low - 1)], []))
                # 2 column kills + remaining row kills
                if len(pool) >= 2 * Hn - 4:
                    for pair_t in ((n_low - 1, n_low - 2), (n_low - 1, n_low - 3)):
                        v2 = [1 << pair_t[0], 1 << pair_t[1]]
                        kill_pairs.append((v2, []))
                        rem2 = len(pool) - 2 * Hn + max(0, free_sav - 2)
                        max_d2 = min(Hn - 2, max(0, rem2 // (n_low - 2)))
                        for d_try in (max_d2, max_d2 - 1):
                            if d_try >= 1:
                                kill_pairs.append((v2, _make_row_kills(d_try, prefer_alpha=True)))

            for kc_i, (v_dirs, z_rows) in enumerate(kill_pairs):
                solved = _solve_kills_free(tensor_X, G_outs, pool, free_prods, n_low, Hn, v_dirs, z_rows)
                if solved is None:
                    continue
                pool_toggles, free_toggles = solved
                lb = LowBasis(n_low, v_dirs)
                nl = lb.dim
                rows_g = [0] * Hn
                for go_i, o in enumerate(G_outs):
                    cur_rows = list(tensor_X[o])
                    for pi in pool_toggles[go_i]:
                        pr = pool[pi].P_rows
                        for h in range(Hn):
                            cur_rows[h] ^= pr[h]
                    for fi in free_toggles[go_i]:
                        fp = free_prods[fi]
                        for h in range(Hn):
                            cur_rows[h] ^= fp[h]
                    for h in range(Hn):
                        cm = lb.compress_mask(cur_rows[h])
                        if cm:
                            rows_g[h] |= cm << (go_i * nl)
                gp_list = solve_group_best(
                    rows_g,
                    nl,
                    b,
                    seed=seed + p_idx * 997 + gi * 101 + kc_i * 7,
                    tries=tries,
                    use_parity=use_parity,
                )
                if best_choice is None or len(gp_list) < best_choice[0]:
                    best_choice = (len(gp_list), v_dirs, pool_toggles, gp_list, lb)

            assert best_choice is not None
            _, v_dirs, pool_toggles, gp_list, lb = best_choice
            for go_i, o in enumerate(G_outs):
                for pi in pool_toggles[go_i]:
                    st = out_steps[pool[pi].step_idx]
                    for tj in reaches_tidx[o]:
                        if tj in st["fan_tidxs"]:
                            st["fan_tidxs"].remove(tj)
                        else:
                            st["fan_tidxs"].add(tj)
            add_group_products(gp_list, G_outs, lb)
            group_sizes.append(b)
            group_products.append(len(gp_list))

        cand_cost = len(out_steps)
        if best_part_run is None or cand_cost < best_part_run[0]:
            best_part_run = (cand_cost, out_steps, pool, group_sizes, group_products)

    _, out_steps, pool, group_sizes, group_products = best_part_run

    if sparse_outs:
        union_mask = 0
        for o in sparse_outs:
            union_mask |= supp_masks[o]
        killed_dirs = [1 << t for t in range(n_low) if not ((union_mask >> t) & 1)]
        lb_sp = LowBasis(n_low, killed_dirs)
        nl_sp = lb_sp.dim
        idx_s = 0
        while idx_s < len(sparse_outs):
            G_sp = sparse_outs[idx_s : idx_s + 6]
            idx_s += len(G_sp)
            b_sp = len(G_sp)
            rows_sp = [0] * Hn
            for go_i, o in enumerate(G_sp):
                for h in range(Hn):
                    cm = lb_sp.compress_mask(tensor_X[o][h])
                    if cm:
                        rows_sp[h] |= cm << (go_i * nl_sp)
            gp_sp = solve_group_best(
                rows_sp,
                nl_sp,
                b_sp,
                seed=seed + 999 + idx_s,
                tries=tries,
                use_parity=use_parity,
            )
            add_group_products(gp_sp, G_sp, lb_sp)
            group_sizes.append(b_sp)
            group_products.append(len(gp_sp))

    out_steps = [st for st in out_steps if st["fan_tidxs"]]

    lacks = list(targets_bits)
    for st in out_steps:
        val = st["val"]
        for tj in st["fan_tidxs"]:
            lacks[tj] ^= val

    cache_span = GF2Span()
    cache_span.add(full_A)
    for sv in syms_val:
        cache_span.add(sv)

    linear_sols: list[list[int]] = []
    for tj, lk in enumerate(lacks):
        sol = cache_span.solve(lk)
        if sol is None:
            raise RuntimeError(f"Linear layer unsolvable for target {tj} (C-4={use_c4})")
        linear_sols.append(sol)

    num_qubits = next_q
    lines: list[str] = []
    try:
        import kickmix as _km_hdr
        bt = _km_hdr.CircuitBuilder()
        bt.create_quantum_register(n_sel, "selection")
        for j in range(J):
            bt.create_quantum_register(brot, f"word_{j}")
        rem_q = num_qubits - (n_sel + J * brot)
        if rem_q > 0:
            bt.alloc_qubits(rem_q)
        hdr = str(bt.finish_circuit()).strip()
        if hdr:
            lines.extend(hdr.splitlines())
    except ImportError:
        lines.append('REGISTER r0 "selection"')
        for i in range(n_sel):
            lines.append(f"APPEND_TO_REGISTER r0 q{i}")
        for j in range(J):
            lines.append(f'REGISTER r{j + 1} "word_{j}"')
            for b in range(brot):
                lines.append(f"APPEND_TO_REGISTER r{j + 1} q{n_sel + j * brot + b}")

    for _kind, (qa, qb, qt, ex, neg_b) in cache_ops:
        if ex is not None:
            lines.append(f"CX q{ex} q{qb}")
        if neg_b:
            lines.append(f"X q{qb}")
        lines.append(f"CCX q{qa} q{qb} q{qt}")
        if neg_b:
            lines.append(f"X q{qb}")
        if ex is not None:
            lines.append(f"CX q{ex} q{qb}")

    for st in out_steps:
        qset1 = [syms_q[low_syms[t]] for t in iter_bits(st["y1"])] + [
            syms_q[high_syms[h]] for h in iter_bits(st["a2"])
        ]
        qset2 = [syms_q[low_syms[t]] for t in iter_bits(st["y2"])] + [
            syms_q[high_syms[h]] for h in iter_bits(st["a1"])
        ]
        s1 = set(qset1)
        s2 = set(qset2)
        assert s1 and s2 and s1 != s2
        diff1 = [q for q in qset1 if q not in s2]
        if diff1:
            first, second = qset1, qset2
            p1 = min(diff1)
        else:
            diff2 = [q for q in qset2 if q not in s1]
            assert diff2
            first, second = qset2, qset1
            p1 = min(diff2)
        p2 = min(second)
        assert p1 != p2 and p1 not in second

        phys_tgts: list[int] = []
        for tj in sorted(st["fan_tidxs"]):
            phys_tgts.extend(targets_phys[tj])
        phys_tgts = sorted(set(phys_tgts))
        assert phys_tgts
        t0, t_rest = phys_tgts[0], phys_tgts[1:]

        fwd: list[str] = []
        for q in sorted(first):
            if q != p1:
                fwd.append(f"CX q{q} q{p1}")
        for q in sorted(second):
            if q != p2:
                fwd.append(f"CX q{q} q{p2}")
        for tr in t_rest:
            fwd.append(f"CX q{t0} q{tr}")
        lines.extend(fwd)
        lines.append(f"CCX q{p1} q{p2} q{t0}")
        lines.extend(reversed(fwd))

    for tj, sol in enumerate(linear_sols):
        phys = targets_phys[tj]
        for idx in sol:
            if idx == 0:
                for q in phys:
                    lines.append(f"X q{q}")
            else:
                q_src = syms_q[idx - 1]
                for q in phys:
                    lines.append(f"CX q{q_src} q{q}")

    for _kind, (qa, qb, qt, ex, neg_b) in reversed(cache_ops):
        if ex is not None:
            lines.append(f"CX q{ex} q{qb}")
        if neg_b:
            lines.append(f"X q{qb}")
        lines.append(f"HMR q{qt} b0")
        lines.append(f"CZ q{qa} q{qb} if b0")
        if neg_b:
            lines.append(f"X q{qb}")
        if ex is not None:
            lines.append(f"CX q{ex} q{qb}")

    kmx_text = "\n".join(lines) + "\n"
    out_ccx = len(out_steps)
    return CompiledLoader(
        k=k,
        num_qubits=num_qubits,
        toffoli_count=cache_ccx + out_ccx,
        cache_ccx=cache_ccx,
        output_ccx=out_ccx,
        indep_outputs=r,
        sparse_outputs=len(sparse_outs),
        used_c4=use_c4,
        kmx_text=kmx_text,
        group_sizes=group_sizes,
        group_products=group_products,
    )


# =============================================================================
# Standalone Symbolic 35-Bit Arbitrary-Initial-z Full-XOR + All-Outcome Prover
# =============================================================================


def certify_fullxor_kmx(
    kmx_text: str,
    delta_batch: np.ndarray,
    *,
    A: int,
    n_sel: int,
    J: int = 5,
    brot: int = 7,
    qubit_cap: int = 128,
) -> dict[str, Any]:
    mask_A = (1 << A) - 1
    n_wbits = J * brot
    max_q = n_sel + n_wbits - 1
    ops: list[list[str]] = []
    for raw in kmx_text.splitlines():
        toks = raw.split()
        if not toks or toks[0] in ("REGISTER", "APPEND_TO_REGISTER"):
            continue
        for tok in toks[1:]:
            if tok.startswith("q"):
                max_q = max(max_q, int(tok[1:]))
        ops.append(toks)

    num_qubits = max_q + 1
    assert num_qubits <= qubit_cap, f"Qubit cap violated: {num_qubits} > {qubit_cap}"

    q = [0] * num_qubits
    for i in range(n_sel):
        v = 0
        for a in range(A):
            if (a >> i) & 1:
                v |= 1 << a
        q[i] = v
    for w_i in range(n_wbits):
        q[n_sel + w_i] = 1 << (A + w_i)
    init = list(q)

    pending: dict[str, int] = {}
    ccx_cnt = 0
    hmr_cnt = 0

    for line_no, toks in enumerate(ops, 1):
        op = toks[0]
        if op == "Z_POW":
            raise AssertionError(f"Forbidden Z_POW at op {line_no}")
        if op in ("NEG", "Z", "CZ"):
            assert len(toks) >= 3 and toks[-2] == "if", f"Unconditional phase op {toks}"
            bname = toks[-1]
            assert bname in pending, f"Phase fixup for unknown bit {bname}"
            val = mask_A
            for arg in toks[1:-2]:
                qi = int(arg[1:])
                assert (q[qi] & ~mask_A) == 0, f"Initial word bit leaked into {op} at op {line_no}!"
                val &= q[qi]
            pending[bname] ^= val
        elif op == "HMR":
            qi = int(toks[1][1:])
            bname = toks[2]
            assert (pending.get(bname, 0) & mask_A) == 0, f"Uncancelled prior phase on {bname} before reuse"
            assert (q[qi] & ~mask_A) == 0, f"Initial word bit leaked into HMR q{qi} at op {line_no}!"
            pending[bname] = q[qi] & mask_A
            q[qi] = 0
            hmr_cnt += 1
        elif op == "X":
            assert "if" not in toks
            qi = int(toks[1][1:])
            q[qi] ^= mask_A
        elif op == "CX":
            assert "if" not in toks
            c, t = int(toks[1][1:]), int(toks[2][1:])
            q[t] ^= q[c]
        elif op == "CCX":
            assert "if" not in toks
            c1, c2, t = int(toks[1][1:]), int(toks[2][1:]), int(toks[3][1:])
            assert (q[c1] & ~mask_A) == 0 and (q[c2] & ~mask_A) == 0, (
                f"FULL-XOR VIOLATION: initial word bit entered CCX control at op {line_no}!"
            )
            q[t] ^= (q[c1] & q[c2]) & mask_A
            ccx_cnt += 1
        else:
            raise AssertionError(f"Unsupported op {toks} at op {line_no}")

    for bname, rem in pending.items():
        assert (rem & mask_A) == 0, f"Residual phase error on {bname}: {(rem & mask_A).bit_count()} addresses"

    expected = []
    for j in range(J):
        for b in range(brot):
            ev = 0
            for a in range(A):
                if (int(delta_batch[a, j]) >> b) & 1:
                    ev |= 1 << a
            expected.append(ev)

    for i in range(n_sel):
        assert q[i] == init[i], f"Selection qubit {i} not restored"
    for w_i in range(n_wbits):
        want_w = init[n_sel + w_i] ^ expected[w_i]
        assert q[n_sel + w_i] == want_w, f"Word bit {w_i} full-XOR mismatch!"
    for qi in range(n_sel + n_wbits, num_qubits):
        assert q[qi] == 0, f"Scratch qubit q{qi} not clean!"

    return {
        "ok": True,
        "num_qubits": num_qubits,
        "ccx": ccx_cnt,
        "hmr": hmr_cnt,
        "addresses": A,
        "symbolic_word_bits": n_wbits,
    }


def compile_family_fullxor(
    words: np.ndarray,
    out_dir: Path,
    *,
    J: int = 5,
    brot: int = 7,
    tries: int = 8,
    use_parity: bool = True,
    use_kills: bool = True,
    try_c4: bool = True,
    write_kmb: bool = True,
    seed: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    words = np.asarray(words, dtype=np.int64)
    A, n_cols = words.shape
    n_sel = max(1, (A - 1).bit_length())
    K = (n_cols + J - 1) // J

    km = None
    if write_kmb:
        import kickmix as _km
        km = _km

    t0 = time.time()
    per_loader = []
    tot_ccx = 0
    max_q = 0

    for k in range(K):
        tk = time.time()
        comp = compile_loader_fullxor(
            words,
            k,
            J=J,
            brot=brot,
            tries=tries,
            use_parity=use_parity,
            use_kills=use_kills,
            try_c4=try_c4,
            seed=seed,
        )
        cur_b = np.zeros((A, J), dtype=np.int64)
        prev_b = np.zeros((A, J), dtype=np.int64)
        for j in range(J):
            if k * J + j < n_cols:
                cur_b[:, j] = words[:, k * J + j]
            if k > 0 and (k - 1) * J + j < n_cols:
                prev_b[:, j] = words[:, (k - 1) * J + j]
        cert = certify_fullxor_kmx(comp.kmx_text, cur_b ^ prev_b, A=A, n_sel=n_sel, J=J, brot=brot)
        assert cert["ccx"] == comp.toffoli_count and cert["num_qubits"] == comp.num_qubits

        if write_kmb and km is not None:
            circ = km.Circuit(comp.kmx_text)
            kmb_path = out_dir / f"angle_k_{k}.kmb"
            circ.to_file(str(kmb_path), format="kmb")
            stats = circ.operation_statistics()
            assert int(stats.num_toffoli_like) == comp.toffoli_count
            assert int(circ.num_qubits) == comp.num_qubits
            sha = hashlib.sha256(kmb_path.read_bytes()).hexdigest()
        else:
            kmx_path = out_dir / f"angle_k_{k}.kmx"
            kmx_path.write_text(comp.kmx_text, encoding="utf-8")
            sha = hashlib.sha256(kmx_path.read_bytes()).hexdigest()

        tot_ccx += comp.toffoli_count
        max_q = max(max_q, comp.num_qubits)
        rec = {
            "k": k,
            "ccx": comp.toffoli_count,
            "cache_ccx": comp.cache_ccx,
            "output_ccx": comp.output_ccx,
            "qubits": comp.num_qubits,
            "indep_outputs": comp.indep_outputs,
            "sparse_outputs": comp.sparse_outputs,
            "used_c4": comp.used_c4,
            "group_sizes": comp.group_sizes,
            "group_products": comp.group_products,
            "hmr": cert["hmr"],
            "fullxor_certified": True,
            "sha256": sha,
            "seconds": round(time.time() - tk, 2),
        }
        per_loader.append(rec)
        if verbose:
            print(
                f"  [loader {k:2d}] CCX={comp.toffoli_count:3d} (cache={comp.cache_ccx:2d}, out={comp.output_ccx:3d}, "
                f"r={comp.indep_outputs:2d}, sp={comp.sparse_outputs}, c4={int(comp.used_c4)}) "
                f"Q={comp.num_qubits:3d} FULL-XOR=CERTIFIED ({rec['seconds']:.2f}s)",
                flush=True,
            )

    summary = {
        "A": A,
        "J": J,
        "brot": brot,
        "num_loaders": K,
        "total_ccx_per_pass": tot_ccx,
        "max_qubits": max_q,
        "all_fullxor_certified": True,
        "elapsed_seconds": round(time.time() - t0, 2),
        "loaders": per_loader,
    }
    if verbose:
        print(
            f"[FULL-XOR FAMILY] total_ccx_per_pass={tot_ccx} (2x={2*tot_ccx}), max_Q={max_q}, "
            f"15/15 SYMBOLICALLY CERTIFIED in {summary['elapsed_seconds']:.1f}s",
            flush=True,
        )
    return summary


def _self_test() -> None:
    print("[SELF-TEST] Synthetic (8, 127, 54) A=1092 H=69 signed-gauge tapered-relation table...", flush=True)
    rng = np.random.default_rng(2026)
    A = 76 + 8 * 127  # 1092
    J, brot = 5, 7
    sw = rng.integers(-32, 32, size=(A, 75), dtype=np.int64)
    words = sw % 128
    addr = np.arange(A)
    lo, hi = addr & 15, addr >> 4
    plan_rels = {
        0: 0, 1: 5, 2: 5,
        3: 9, 4: 9, 5: 9, 6: 9, 7: 9,
        8: 12, 9: 12, 10: 12, 11: 12,
        12: 15, 13: 15, 14: 15,
    }
    for k in range(1, 15):
        nrel = plan_rels[k]
        cnt = 0
        for bit in range(3):
            for sl in range(J):
                if cnt >= nrel:
                    break
                g = rng.integers(0, 2, size=16, dtype=np.int64)
                h = rng.integers(0, 2, size=int(hi.max()) + 1, dtype=np.int64)
                want_d = g[lo] ^ h[hi]
                prev_bit = (words[:, (k - 1) * J + sl] >> bit) & 1
                new_bit = prev_bit ^ want_d
                words[:, k * J + sl] = (words[:, k * J + sl] & ~(1 << bit)) | (new_bit << bit)
                cnt += 1
        b5 = (words[:, k * J : (k + 1) * J] >> 5) & 1
        words[:, k * J : (k + 1) * J] = (words[:, k * J : (k + 1) * J] & ~(1 << 6)) | (b5 << 6)

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        has_km = True
        try:
            import kickmix  # noqa: F401
        except ImportError:
            has_km = False
        res = compile_family_fullxor(
            words,
            Path(td),
            J=J,
            brot=brot,
            tries=6,
            use_parity=True,
            use_kills=True,
            try_c4=True,
            write_kmb=has_km,
            seed=42,
            verbose=True,
        )
        T_tot = 6658 + 2 * res["total_ccx_per_pass"]
        proj_score = 46.865 * T_tot * 404
        print(
            f"[SELF-TEST PASS] (8,127,54) H=69 Full-XOR CCX/pass={res['total_ccx_per_pass']} "
            f"-> T_tot={T_tot}, Q=404 -> projected score @ 46.865 = {proj_score:,.1f} "
            f"(vs Full-XOR SOTA 251.51M, Overall SOTA 243.996M)",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--words", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--tries", type=int, default=8)
    ap.add_argument("--no-parity", action="store_true")
    ap.add_argument("--no-kills", action="store_true")
    ap.add_argument("--no-c4", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        return
    if not args.words or not args.out_dir:
        ap.error("Provide --self-test or both --words and --out-dir")
    if args.words.suffix == ".npz":
        words = np.load(args.words, allow_pickle=False)["angle_words"]
    else:
        words = np.load(args.words, allow_pickle=False)
    res = compile_family_fullxor(
        words,
        args.out_dir,
        tries=args.tries,
        use_parity=not args.no_parity,
        use_kills=not args.no_kills,
        try_c4=not args.no_c4,
        write_kmb=True,
        seed=args.seed,
        verbose=True,
    )
    (args.out_dir / "fullxor_compile_report.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
