# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #166 Deliverable 2: Clean-Room Global 3-Slice & Multi-Peel `4+7` Gentle Follower Compiler
(`global3slice_47_166.py`) + 64-Shot Kickmix Verified Price Table across `A in {1024, 1219, 1340, 1408, 1473, 1501}`.

Supports ALL gentle follower ranks `m in {24, 23, 22, 20}` (`bit 0` separable / bank-constant + 0..3 `bit 1`
parities; full 7-bit precision elsewhere) across:
  1) `A = 1,024` (`K = 1,024`, `H = 64`, `rem16 = 0`, `ns = 10`!):
       - Generalized `Peel2-47` (`L = 13`, 2-slice Free-F' + Free-R) AND **Global 3-Slice Peel (`L = 12`)**!
       - Target: `~172–185 CCX` per gentle `m = 23..24` follower (`nq <= 116 << 128`)!
  2) `A = 1,219` (`9/127/45` / `9/127/48`, `H_eff = 76`, `rem16 = 3`, `ns = 11`):
       - Generalized `Peel2-47` (`L = 13`, 3-slice `[8,8,8]` / `[7,8,8]` / `[7,6,6,5]` staged covers + Exact H_c)
       - **Global 3-Slice Peel (`L = 12`)** with `planted_gentle` (`bit 0` bank-constant shared + `1..2 bit 1` shared)
         AND `low_quad` / `car5_quad` separable `bit 0`!
       - Target: `<= 198–200 CCX` on `A = 1,219`!
  3) `A in {1340, 1408, 1473, 1501}` (`16/79/25`, `12/111/35`, `11/127/35`, `15/95/27`):
       - Generalized `Peel2-47` (whenever `H_eff - n_hi_base + n_low <= 79`, e.g. `A = 1,340` `planted_gentle`!)
       - Clean-room **`QFold47_166`** (Global Output-Sliced Quotient-Folded `L = 15` Cover using `involution_engine.dll`,
         zero selectors, exact H_c / T_post, zero evictions when `n_low + H_eff - n_hi_base <= 82`!)
       - Uncapped `G555` (`balanced_555` with `bw = 48`) AND `cache89_soft_159` (`3|8`) head-to-head race!

100% Clean-Room Apache-2.0. NEVER reads `guarded.npz`. Every circuit verified via unmodified 64-shot
bidirectional Kickmix `recover_words_from_circuits` (`Q <= 128`, `0` errors, `0 Z_POW`, `>= 11` mut rejections).
100% CPU-Only, Single-Threaded, <= 220 MB WS / <= 240 MB Peak RSS.
"""
from __future__ import annotations

import ctypes
import gc
import sys
import time
from pathlib import Path
import numpy as np

import guard166 as g

g.setup_apache_paths()
import compile_table as d
from algebra import dot, each, pack
from batched_cczif_153 import Emit153, broadcast_153, combo_hmr_batched_cczif, emit_hmr_events_v153
from car5_quad_143 import make_car5_quad_rows
from gl_general_153 import (
    basehi_153,
    contract_general,
    detect_invariant_controls_153,
    pack_bits_35,
    synthesize_word_basis_transform,
    unpack_bits_35,
)
from priority66_153 import (
    G555,
    _mapped_pairs,
    compile_priority66_153,
    emit_staged_47_153,
    solve_block_plane84,
)
from soft_backends_159 import compile_balanced47_soft_159, compile_cache89_soft_159
from verify153 import analyze_toffoli_expectation, serialize_ops, verify_single_kmb

# Read-only reference to our own clean-room Apache-2.0 C/AVX2 engine DLL!
INVOL_DIR = g.SOTA_DIR / "chem_neon_xhigh_involution_sub195m"
_INVOL_LIB = None


def _get_invol_lib():
    global _INVOL_LIB
    if _INVOL_LIB is None:
        lib = ctypes.CDLL(str(INVOL_DIR / "involution_engine.dll"))
        lib.solve_paired_block_full.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint32,
            ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ]
        lib.solve_paired_block_full.restype = ctypes.c_int
        lib.find_witnesses_gray_masked.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.find_witnesses_gray_masked.restype = ctypes.c_int
        lib.find_free_R_basis.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.find_free_R_basis.restype = ctypes.c_int
        _INVOL_LIB = lib
    return _INVOL_LIB


# =============================================================================
# Clean-Room GF(2) Linear Algebra Primitives (self-contained, <= 128-bit ints)
# =============================================================================
def odd_par(x: int) -> int:
    return int(x).bit_count() & 1


def int_span(vecs: list[int]) -> dict[int, tuple[int, int]]:
    S = {}
    for i, v in enumerate(vecs):
        x, y = int(v), 1 << i
        while x:
            b = (x & -x).bit_length() - 1
            if b in S:
                px, py = S[b]
                x ^= px
                y ^= py
            else:
                S[b] = (x, y)
                break
    return S


def int_solve(S: dict[int, tuple[int, int]], target: int) -> int | None:
    x, y = int(target), 0
    while x:
        b = (x & -x).bit_length() - 1
        if b not in S:
            return None
        px, py = S[b]
        x ^= px
        y ^= py
    return y


def int_kernel(vecs: list[int]) -> list[int]:
    S = {}
    ker = []
    for i, v in enumerate(vecs):
        x, y = int(v), 1 << i
        while x:
            b = (x & -x).bit_length() - 1
            if b in S:
                px, py = S[b]
                x ^= px
                y ^= py
            else:
                S[b] = (x, y)
                break
        else:
            ker.append(y)
    return ker


def int_perp(rows: list[int], n_bits: int) -> list[int]:
    S = int_span(rows)
    out = []
    for i in range(n_bits):
        if i not in S:
            v = 1 << i
            for b, (px, _) in S.items():
                if (px >> i) & 1:
                    pass
            out.append(v)
    # Build exact perp using RREF over n_bits
    # Put S in RREF (clear pivot bits above!)
    pivs = sorted(S.keys())
    rref = {b: S[b][0] for b in pivs}
    for i_idx in range(len(pivs) - 1, -1, -1):
        pb = pivs[i_idx]
        pv = rref[pb]
        for j_idx in range(i_idx):
            jb = pivs[j_idx]
            if (rref[jb] >> pb) & 1:
                rref[jb] ^= pv
    perp = []
    for i in range(n_bits):
        if i in rref:
            continue
        v = 1 << i
        for pb, pv in rref.items():
            if (pv >> i) & 1:
                v |= 1 << pb
        perp.append(v)
    return perp


def int_mul_basis(mask: int, basis: list[int]) -> int:
    r = 0
    m = int(mask)
    while m:
        lb = m & -m
        r ^= basis[lb.bit_length() - 1]
        m ^= lb
    return r


def pack_u128_arr(ints: list[int]) -> np.ndarray:
    arr = np.zeros(2 * len(ints), dtype=np.uint64)
    m64 = (1 << 64) - 1
    for i, x in enumerate(ints):
        arr[2 * i] = x & m64
        arr[2 * i + 1] = (x >> 64) & m64
    return arr


def gf2_rref(A: np.ndarray) -> tuple[np.ndarray, list[int]]:
    M = A.copy().astype(np.uint8)
    r, c = M.shape
    pivs = []
    rk = 0
    for col in range(c):
        p = -1
        for i in range(rk, r):
            if M[i, col]:
                p = i
                break
        if p < 0:
            continue
        if p != rk:
            M[[rk, p]] = M[[p, rk]]
        mask = M[:, col].astype(bool)
        mask[rk] = False
        if np.any(mask):
            M[mask] ^= M[rk]
        pivs.append(col)
        rk += 1
        if rk == r:
            break
    return M, pivs


def gf2_rank(A: np.ndarray) -> int:
    return len(gf2_rref(A)[1])


def gf2_nullspace(A: np.ndarray) -> np.ndarray:
    return d._gf2_nullspace(A.astype(np.uint8))


def gf2_solve(A: np.ndarray, B: np.ndarray) -> tuple[bool, np.ndarray | None]:
    """Solve `A @ X == B (mod 2)` where A is (m, n), B is (m,) or (m, k)."""
    is_1d = (B.ndim == 1)
    B2 = B[:, None].astype(np.uint8) if is_1d else B.astype(np.uint8)
    m_r, n_c = A.shape
    k_c = B2.shape[1]
    aug = np.concatenate([A.astype(np.uint8), B2], axis=1)
    pivs = []
    rk = 0
    for col in range(n_c):
        p = -1
        for i in range(rk, m_r):
            if aug[i, col]:
                p = i
                break
        if p < 0:
            continue
        if p != rk:
            aug[[rk, p]] = aug[[p, rk]]
        mask = aug[:, col].astype(bool)
        mask[rk] = False
        if np.any(mask):
            aug[mask] ^= aug[rk]
        pivs.append(col)
        rk += 1
        if rk == m_r:
            break
    if np.any(aug[rk:, n_c:]):
        return False, None
    X = np.zeros((n_c, k_c), dtype=np.uint8)
    for row_i, col in enumerate(pivs):
        X[col] = aug[row_i, n_c:]
    return True, (X[:, 0] if is_1d else X)


# =============================================================================
# Clean-Room Generalized Circuit Emitter Wrapper (ns in {10, 11}, Q <= 128!)
# =============================================================================
class CleanBuilder166:
    """Minimal clean-room op builder emitting exact verify153-compatible ops (`serialize_ops`)."""

    def __init__(self, ns: int, j: int = 5):
        self.ns = ns
        self.j = j
        self.ops: list[tuple] = []
        self.nb = 0  # HMR outcome index counter
        self.ccx_cnt = 0

    def add(self, op: str, *args):
        self.ops.append((op, *args))
        if op == "CCX":
            self.ccx_cnt += 1

    def emit_linear_xor(self, qs: list[int], const_bit: int, target: int):
        if const_bit:
            self.add("X", target)
        for q in qs:
            self.add("CX", q, target)

    def emit_product_xor(self, U: list[int], cu: int, V: list[int], cv: int, targets: list[int]) -> int:
        """Compute `(XOR(U) ^ cu) & (XOR(V) ^ cv)` into `targets` using 1 CCX (clean in-place linear fold!)."""
        # Deduplicate modulo 2
        u_set = set()
        for q in U:
            if q in u_set: u_set.remove(q)
            else: u_set.add(q)
        v_set = set()
        for q in V:
            if q in v_set: v_set.remove(q)
            else: v_set.add(q)
        U_l = sorted(u_set)
        V_l = sorted(v_set)
        if not U_l and not cu:
            return 0
        if not V_l and not cv:
            return 0
        if not U_l:
            for t in targets:
                self.emit_linear_xor(V_l, cv, t)
            return 0
        if not V_l:
            for t in targets:
                self.emit_linear_xor(U_l, cu, t)
            return 0
        # Exact bug-free pivot selection guaranteeing pu NOT in V_l and pu != pv!
        if u_set == v_set:
            if cu == cv:
                for t in targets:
                    self.emit_linear_xor(U_l, cu, t)
            return 0
        u_only = sorted(u_set - v_set)
        if u_only:
            pu = u_only[0]
            pv = V_l[0]
        else:
            # v_set - u_set MUST be nonempty since u_set != v_set! Swap (U, cu) <-> (V, cv)!
            v_only = sorted(v_set - u_set)
            U_l, cu, V_l, cv = V_l, cv, U_l, cu
            pu = v_only[0]
            pv = V_l[0]
        assert pu != pv and pu not in V_l

        # Now guarantee: pu NOT in V_l!
        # Step 1: fold U_l \ {pu} into pu (+ X if cu)
        u_rest = [q for q in U_l if q != pu]
        v_rest = [q for q in V_l if q != pv]
        for q in u_rest:
            self.add("CX", q, pu)
        if cu:
            self.add("X", pu)
        # Step 2: fold V_l \ {pv} into pv (+ X if cv) — safe since pu not in V_l!
        for q in v_rest:
            self.add("CX", q, pv)
        if cv:
            self.add("X", pv)
        # Step 3: CCX into targets[0] with fanout to targets[1:]!
        t0 = targets[0]
        t_rest = targets[1:]
        for t in t_rest:
            self.add("CX", t0, t)
        self.add("CCX", pu, pv, t0)
        for t in reversed(t_rest):
            self.add("CX", t0, t)
        # Step 4: Unfold V then U (exact reverse!)
        if cv:
            self.add("X", pv)
        for q in reversed(v_rest):
            self.add("CX", q, pv)
        if cu:
            self.add("X", pu)
        for q in reversed(u_rest):
            self.add("CX", q, pu)
        return 1

    def emit_hmr_and_quad_phase(self, q_anc: int, U: list[int], cu: int, V: list[int], cv: int):
        """0-CCX measurement uncomputation of `q_anc = (XOR(U)^cu) & (XOR(V)^cv)` via HMR + CZ_IF/Z_IF!"""
        b_idx = self.nb
        self.nb += 1
        self.add("HMR", q_anc, b_idx)
        # Expand (XOR(U)^cu) & (XOR(V)^cv) mod 2 into linear Z_IF and quadratic CZ_IF terms!
        u_set = set()
        for q in U:
            if q in u_set: u_set.remove(q)
            else: u_set.add(q)
        v_set = set()
        for q in V:
            if q in v_set: v_set.remove(q)
            else: v_set.add(q)
        lin = set()
        quad = set()
        if cu and cv:
            self.add("NEG", b_idx)
        if cu:
            for q in v_set:
                if q in lin: lin.remove(q)
                else: lin.add(q)
        if cv:
            for q in u_set:
                if q in lin: lin.remove(q)
                else: lin.add(q)
        for a in u_set:
            for b in v_set:
                if a == b:
                    if a in lin: lin.remove(a)
                    else: lin.add(a)
                else:
                    pair = (a, b) if a < b else (b, a)
                    if pair in quad: quad.remove(pair)
                    else: quad.add(pair)
        for q in sorted(lin):
            self.add("Z", q, b_idx)
        for a, b in sorted(quad):
            self.add("CZ", a, b, b_idx)


# =============================================================================
# Generalized Output-Sliced Quotient-Folded Solver (ANY H_eff <= 128, ANY L <= 15!)
# =============================================================================
def _def_c_int(fh: int, gh: int, c_hi_int: int) -> int:
    f_last = odd_par(fh & c_hi_int)
    g_last = odd_par(gh & c_hi_int)
    cfg = odd_par((fh & gh) & c_hi_int)
    return (f_last & g_last) ^ cfg


def _contract_stage_gen(
    X_out: list[list[int]],
    sl: list[int],
    prev_prods: list[tuple[int, int, int, int]],
    H_rows: int,
    L: int,
    rng: np.random.Generator,
    force_lows: tuple[int, ...] = (),
    extra_lows: tuple[int, ...] = (),
    nfirst: int = 0,
):
    b = len(sl)
    prefix: list[int] = []
    Y_res: list[list[int]] = []
    chosen_masks: list[int] = []
    nM = len(prev_prods)

    for j, o in enumerate(sl):
        Z = int_perp(prefix, H_rows)
        d_rem = len(Z)

        def proj_high(x: int) -> int:
            res = 0
            for zi, zv in enumerate(Z):
                if odd_par(zv & x):
                    res |= 1 << zi
            return res

        def eval_low_vec(v_mask: int, mat_list: list[int]) -> int:
            r = 0
            m_ = v_mask
            while m_:
                lb = m_ & -m_
                r ^= mat_list[lb.bit_length() - 1]
                m_ ^= lb
            return r

        def pool_on_v(v_mask: int, projected: bool = False) -> list[int]:
            out_list = []
            for ym, zm, fh, gh in prev_prods:
                val = (fh if odd_par(ym & v_mask) else 0) ^ (gh if odd_par(zm & v_mask) else 0)
                out_list.append(proj_high(val) if projected else val)
            rhs = eval_low_vec(v_mask, X_out[o])
            out_list.append(proj_high(rhs) if projected else rhs)
            return out_list

        current_v = list(force_lows) + (list(extra_lows) if j < nfirst else [])
        u_cols = [0] * (nM + 1)
        pen = 0
        for v_mask in current_v:
            cvals = pool_on_v(v_mask, projected=False)
            for idx_c in range(nM + 1):
                u_cols[idx_c] |= cvals[idx_c] << pen
            pen += H_rows

        if pen > 0:
            S_piv = int_span(u_cols[:-1])
            sol_mask = int_solve(S_piv, u_cols[-1])
            if sol_mask is None:
                return None
        else:
            sol_mask = 0

        if d_rem > 0 and nM > pen:
            max_probes = min(L - len(current_v), (nM - pen + 2) // d_rem)
            C_piv = int_span(current_v)
            for _ in range(max_probes):
                hit = None
                for _it in range(6):
                    v_try = int(rng.integers(1, 1 << L))
                    if int_solve(C_piv, v_try) is not None:
                        continue
                    cvals = pool_on_v(v_try, projected=True)
                    a_cols = [u_cols[idx_c] | (cvals[idx_c] << pen) for idx_c in range(nM + 1)]
                    S_try = int_span(a_cols[:-1])
                    sol_try = int_solve(S_try, a_cols[-1])
                    if sol_try is not None:
                        hit = (v_try, a_cols, sol_try)
                        break
                if hit is None:
                    break
                v_try, u_cols, sol_mask = hit
                pen += d_rem
                current_v.append(v_try)
                C_piv = int_span(current_v)

        if pen > 0:
            ker = int_kernel(u_cols[:-1])
            if ker:
                for ki in range(len(ker)):
                    if rng.integers(0, 2):
                        sol_mask ^= ker[ki]

        y_list = list(X_out[o])
        m_ = sol_mask
        while m_:
            lb = m_ & -m_
            pi = lb.bit_length() - 1
            m_ ^= lb
            ym, zm, fh, gh = prev_prods[pi]
            for li in range(L):
                if (ym >> li) & 1:
                    y_list[li] ^= fh
                if (zm >> li) & 1:
                    y_list[li] ^= gh
        Y_res.append(y_list)
        prefix.extend(y_list)
        chosen_masks.append(sol_mask)

    Q_low = int_perp(list(force_lows), L)
    n_low = len(Q_low)
    T_low = int_span(Q_low)

    rows_H = []
    for h1 in range(H_rows):
        rv = 0
        for j in range(b):
            lv = 0
            for li in range(L):
                if (Y_res[j][li] >> h1) & 1:
                    lv |= 1 << li
            coord = int_solve(T_low, lv) if force_lows else lv
            assert coord is not None
            rv |= coord << (n_low * j)
        rows_H.append(rv)

    r_paid = len(int_span(rows_H))
    phi0 = int_perp(rows_H, n_low * b)
    return Y_res, chosen_masks, Q_low, n_low, rows_H, r_paid, phi0


def solve_staged_output_cover_gen(
    X_out: list[list[int]],
    H_rows: int,
    L: int,
    stage_plan: list[int],
    *,
    c_hi_int: int = 0,
    need_init: np.ndarray | None = None,
    check_need: bool = False,
    seed: int = 166,
) -> tuple[list[int], list[tuple[int, int, int, int, int]]] | None:
    """Generalized multi-slice (3-slice or 4-slice!) output-sliced quotient-folded cover
    backed by `involution_engine.dll` for ANY `H_rows <= 128`, `L <= 15`, `m <= 30`!
    """
    lib = _get_invol_lib()
    m = len(X_out)
    rng = np.random.default_rng(seed)
    c_lo = c_hi_int & ((1 << 64) - 1)
    c_hi = (c_hi_int >> 64) & ((1 << 64) - 1)

    order = list(range(m))
    stages = []
    off = 0
    for sz in stage_plan:
        stages.append(order[off : off + sz])
        off += sz
    assert off == m

    all1 = (1 << L) - 1
    prev_prods: list[tuple[int, int, int, int]] = []
    all_pairs: list[tuple[int, int, int, int, int]] = []
    stage_counts: list[int] = []

    for st_i, sl in enumerate(stages):
        b = len(sl)
        n_prev = len(prev_prods)
        prev_defs = [_def_c_int(fh, gh, c_hi_int) for (_, _, fh, gh) in prev_prods] if check_need else []

        f_opts: list[tuple[int, ...]] = [()]
        if n_prev >= H_rows:
            f_opts.insert(0, (all1,))
        if n_prev >= 2 * H_rows:
            f_opts.insert(0, (all1, all1 ^ 1))

        best_res = None
        best_np = 64
        for fl in f_opts:
            n_low = L - len(fl)
            if n_low * b > 126:
                continue
            ex_list: list[tuple[tuple[int, ...], int]] = [((), 0)]
            if st_i >= 1 and b >= 3 and n_prev >= H_rows * (len(fl) + 1) + 2:
                v_ex = all1 if len(fl) == 0 else (all1 ^ (1 << ((st_i + 1) % L)))
                if v_ex not in fl:
                    ex_list.insert(0, ((v_ex,), b - 1))
            for ex, nf in ex_list:
                c_out = _contract_stage_gen(X_out, sl, prev_prods, H_rows, L, rng, force_lows=fl, extra_lows=ex, nfirst=nf)
                if c_out is None:
                    continue
                Y_res, chosen_masks, Q_low, n_low_c, rows_H, r_paid, phi0 = c_out
                d_phi = len(phi0)
                if d_phi > 58:
                    continue
                min_np_here = (r_paid + 1) // 2
                d_cap_lb = min(d_phi, n_low_c + b + 4)
                min_np_fiber = (n_low_c * b - d_cap_lb + 1) // 2
                start_cap = max(min_np_here, min_np_fiber)
                if start_cap >= best_np:
                    continue

                need_mask = 0
                if check_need and need_init is not None:
                    for j_l, o_idx in enumerate(sl):
                        nd = int(need_init[o_idx])
                        mm = chosen_masks[j_l]
                        while mm:
                            lb = mm & -mm
                            pi = lb.bit_length() - 1
                            mm ^= lb
                            nd ^= prev_defs[pi]
                        if nd:
                            need_mask |= 1 << j_l

                align_q = 0
                if st_i <= 1:
                    for qi, qv in enumerate(Q_low):
                        if odd_par(qv & all1):
                            align_q |= 1 << qi

                rows_u128 = pack_u128_arr(rows_H)
                phi_u128 = pack_u128_arr(phi0)
                out_buf = np.zeros(4 * 512, dtype=np.uint64)
                npairs_c = ctypes.c_int(0)

                for cap_try in range(start_cap, best_np):
                    d_target = max(0, n_low_c * b - 2 * cap_try)
                    if d_target > d_phi:
                        continue
                    n_drop = d_phi - d_target
                    nsols = lib.solve_paired_block_full(
                        n_low_c, b, H_rows,
                        rows_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        phi_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        d_phi, n_drop, int(rng.integers(1, 1 << 62)), align_q,
                        1 if check_need else 0,
                        ctypes.c_uint64(c_lo), ctypes.c_uint64(c_hi), ctypes.c_uint32(need_mask),
                        out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        1, ctypes.byref(npairs_c),
                    )
                    if nsols > 0:
                        npairs = int(npairs_c.value)
                        pairs_lifted = []
                        for pi in range(npairs):
                            off_b = pi * 7
                            s_m = int(out_buf[off_b])
                            y_q = int(out_buf[off_b + 1])
                            z_q = int(out_buf[off_b + 2])
                            f_h = int(out_buf[off_b + 3]) | (int(out_buf[off_b + 4]) << 64)
                            g_h = int(out_buf[off_b + 5]) | (int(out_buf[off_b + 6]) << 64)
                            pairs_lifted.append((int_mul_basis(y_q, Q_low), int_mul_basis(z_q, Q_low), f_h, g_h, s_m))
                        best_np = npairs
                        best_res = (pairs_lifted, chosen_masks)
                        break
        if best_res is None:
            return None
        pairs_lifted, chosen_masks = best_res
        stage_counts.append(len(pairs_lifted))
        n_prev_cur = len(prev_prods)
        for o_idx, cmask in zip(sl, chosen_masks):
            mm = cmask
            while mm:
                lb = mm & -mm
                pi = lb.bit_length() - 1
                mm ^= lb
                ym0, zm0, fh0, gh0, sfull0 = all_pairs[pi]
                all_pairs[pi] = (ym0, zm0, fh0, gh0, sfull0 ^ (1 << o_idx))
        for ym, zm, fh, gh, s_m in pairs_lifted:
            s_full = 0
            for j_l, o_idx in enumerate(sl):
                if (s_m >> j_l) & 1:
                    s_full |= 1 << o_idx
            prev_prods.append((ym, zm, fh, gh))
            all_pairs.append((ym, zm, fh, gh, s_full))

    return stage_counts, all_pairs


def _build_W0_gen(
    H_full_main: int,
    hi_bits: int,
    H_0: int,
    must_contain: list[np.ndarray],
    planted_vecs: list[np.ndarray],
    c_last: np.ndarray | None = None,
    seed: int = 166,
):
    """Build H_0-dim basis W0 (H_full_main, H_0) starting from const + hi_bits + planted_vecs,
    enforcing optional `c_last` hyperplane and steering all `must_contain` vectors inside W0!
    """
    rng = np.random.default_rng(seed)
    h_idx = np.arange(H_full_main, dtype=np.int64)
    B0 = [np.ones(H_full_main, dtype=np.uint8)] + [((h_idx >> b) & 1).astype(np.uint8) for b in range(hi_bits)]
    vecs = [v.copy() for v in B0]
    for pv in planted_vecs:
        B_tmp = np.stack(vecs, axis=1)
        if gf2_rank(np.concatenate([B_tmp, pv[:, None]], axis=1)) > B_tmp.shape[1]:
            vecs.append(pv.copy())
    n_base = len(vecs)
    recipes: list[tuple[list[int], int, list[int], int]] = []

    def in_Hc(u, v) -> bool:
        if c_last is None:
            return True
        uL = int(np.dot(c_last, u)) & 1
        vL = int(np.dot(c_last, v)) & 1
        cuv = int(np.dot(c_last, u & v)) & 1
        return ((uL & vL) ^ cuv) == 0

    n_pre = max(n_base, H_0 - len(must_contain))
    n_pre = min(n_pre, H_0)
    while len(vecs) < n_pre:
        B = np.stack(vecs, axis=1)
        d_c = B.shape[1]
        c1 = rng.integers(0, 2, size=d_c, dtype=np.uint8)
        c2 = rng.integers(0, 2, size=d_c, dtype=np.uint8)
        u = (B @ c1) & 1
        v = (B @ c2) & 1
        if not in_Hc(u, v):
            continue
        p = u & v
        if gf2_rank(np.concatenate([B, p[:, None]], axis=1)) > d_c:
            vecs.append(p)
            recipes.append(([i for i in range(1, d_c) if c1[i]], int(c1[0]), [i for i in range(1, d_c) if c2[i]], int(c2[0])))

    for tv in must_contain:
        B = np.stack(vecs, axis=1)
        d_c = B.shape[1]
        ok_in, _ = gf2_solve(B, tv)
        if ok_in:
            continue
        if d_c >= H_0:
            return None
        B_perp = gf2_nullspace(B.T)
        rhs_p = (B_perp @ tv) & 1
        found = False
        for _ in range(160):
            c1 = rng.integers(0, 2, size=d_c, dtype=np.uint8)
            u = (B @ c1) & 1
            M_u = (B_perp @ (u[:, None] & B)) & 1
            if c_last is not None:
                uL = int(np.dot(c_last, u)) & 1
                hc_row = np.array(
                    [(uL & (int(np.dot(c_last, B[:, j])) & 1)) ^ (int(np.dot(c_last, u & B[:, j])) & 1) for j in range(d_c)],
                    dtype=np.uint8,
                )
                M_aug = np.vstack([M_u, hc_row[None, :]])
                rhs_aug = np.concatenate([rhs_p, np.array([0], dtype=np.uint8)])
            else:
                M_aug, rhs_aug = M_u, rhs_p
            ok_s, c2 = gf2_solve(M_aug, rhs_aug)
            if ok_s:
                v = (B @ c2) & 1
                if not in_Hc(u, v):
                    continue
                p = u & v
                if gf2_rank(np.concatenate([B, p[:, None]], axis=1)) > d_c:
                    vecs.append(p)
                    recipes.append(([i for i in range(1, d_c) if c1[i]], int(c1[0]), [i for i in range(1, d_c) if c2[i]], int(c2[0])))
                    found = True
                    break
        if not found:
            return None

    while len(vecs) < H_0:
        B = np.stack(vecs, axis=1)
        d_c = B.shape[1]
        c1 = rng.integers(0, 2, size=d_c, dtype=np.uint8)
        c2 = rng.integers(0, 2, size=d_c, dtype=np.uint8)
        u = (B @ c1) & 1
        v = (B @ c2) & 1
        if not in_Hc(u, v):
            continue
        p = u & v
        if gf2_rank(np.concatenate([B, p[:, None]], axis=1)) > d_c:
            vecs.append(p)
            recipes.append(([i for i in range(1, d_c) if c1[i]], int(c1[0]), [i for i in range(1, d_c) if c2[i]], int(c2[0])))

    W0 = np.stack(vecs, axis=1)
    assert W0.shape == (H_full_main, H_0) and gf2_rank(W0) == H_0
    return W0, recipes, n_base


def _solve_group_sys(A_eff, B_eff, S_w, resid, group_rows):
    W_cnt = A_eff.shape[0]
    m = S_w.shape[1]
    n_vars = 2 * W_cnt + m
    eq_rows = []
    eq_rhs = []
    for h in group_rows:
        for o in range(m):
            row = np.zeros(n_vars, dtype=np.uint8)
            for i in np.flatnonzero(S_w[:, o]):
                row[i] = B_eff[i, h]
                row[W_cnt + i] = A_eff[i, h]
            row[2 * W_cnt + o] = 1
            eq_rows.append(row)
            eq_rhs.append(resid[h, o])
    if not eq_rows:
        return np.zeros(W_cnt, dtype=np.uint8), np.zeros(W_cnt, dtype=np.uint8), np.zeros(m, dtype=np.uint8)
    ok, sol = gf2_solve(np.stack(eq_rows, axis=0), np.array(eq_rhs, dtype=np.uint8))
    if not ok:
        return None
    u_v = sol[:W_cnt].copy()
    v_v = sol[W_cnt : 2 * W_cnt].copy()
    d_v = sol[2 * W_cnt :].copy()
    uv = u_v & v_v
    d_adj = d_v.copy()
    for o in range(m):
        d_adj[o] ^= int(np.dot(S_w[:, o], uv)) & 1
    return u_v, v_v, d_adj


def _partition_solve_slice(A_eff, B_eff, S_w, resid, max_sels: int, rng: np.random.Generator):
    H_main = resid.shape[0]
    m = resid.shape[1]
    W_cnt = A_eff.shape[0]
    bad_rows = [int(h) for h in range(H_main) if np.any(resid[h])]
    if not bad_rows:
        return []
    cap_per_bin = 2 * W_cnt + m
    tot_eq = len(bad_rows) * m
    for n_g in range(1, max_sels + 1):
        if tot_eq > n_g * cap_per_bin + 8:
            continue
        n_tries = 12 if n_g <= 3 else 4
        for tr in range(n_tries):
            order = list(bad_rows)
            if tr > 0:
                rng.shuffle(order)
            bins = [order[i::n_g] for i in range(n_g)]
            if max(len(b_r) * m for b_r in bins) > cap_per_bin:
                continue
            sols = []
            ok_all = True
            for b_rows in bins:
                res = _solve_group_sys(A_eff, B_eff, S_w, resid, b_rows)
                if res is None:
                    ok_all = False
                    break
                sols.append((b_rows, res[0], res[1], res[2]))
            if ok_all:
                return sols
    return None


def compile_gentle_47_global_166(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    peel_count: int = 2,
    stage_plans: list[list[int]] | None = None,
    seed: int = 166,
) -> tuple[bytes, dict, str] | None:
    """Generalized Clean-Room `4+7` Global Multi-Slice & Peel (`peel_count in {0, 2, 3}`) Compiler!

    Supports ANY `A in [900..1536]` (`ns in {10, 11}`) where the full basis + selectors fit `Q <= 128`
    (`83` scratch for `ns = 10`, `82` scratch for `ns = 11`)!
      - `peel_count = 0`: Clean `QFold47_166` (`L = 15`, zero selectors, quotient-folded output cover!)
      - `peel_count = 2`: Generalized `Peel2-47` (`L = 13`, Free-F' + Free-R + Exact H_c, 2..5 selectors!)
      - `peel_count = 3`: **Global 3-Slice Peel (`L = 12`, `[8,8,8]` / `[8,8,7]` / `[6,6,6,6]`!)**
        where `(l_main, l_sec)` use Free-F' + Free-R and `l_third` uses direct selectors (unlocking
        `108–120` writes on `A = 1,024` AND `A = 1,219` `planted_gentle`!)
    """
    t0 = time.monotonic()
    A, j = prev.shape
    ns = (A - 1).bit_length()
    assert j == 5 and ns in (10, 11)
    hi_bits = ns - 4
    rem16 = A % 16
    H_main = A // 16
    H_full_banks = (A + 15) // 16
    max_scratch = 128 - (ns + 35)  # 83 for ns=10, 82 for ns=11

    # Detect exact invariant controls:
    # Check BOTH pure-high planted controls (car5_quad, shared bit 0, shared bit 1)
    # AND low-quadratic invariant controls (b5^b6 = {a0a1, a0a2, a1a2, a0a3, a1a3})!
    delta = (prev ^ nxt).astype(np.uint8)
    bx = unpack_bits_35(prev)
    bd = unpack_bits_35(delta)

    # Check if low-quadratic b5^b6 invariant holds (all 5 lanes have b5^b6 == {a0a1,a0a2,a1a2,a0a3,a1a3})
    l_all = np.arange(A) & 15
    a0 = (l_all >> 0) & 1; a1 = (l_all >> 1) & 1; a2 = (l_all >> 2) & 1; a3 = (l_all >> 3) & 1
    low_quad_targets = [a0 & a1, a0 & a2, a1 & a2, a0 & a3, a1 & a3]
    is_low_quad_gauge = True
    for ln in range(5):
        p_par = ((prev[:, ln] >> 5) ^ (prev[:, ln] >> 6)) & 1
        n_par = ((nxt[:, ln] >> 5) ^ (nxt[:, ln] >> 6)) & 1
        if not (np.array_equal(p_par, low_quad_targets[ln]) and np.array_equal(n_par, low_quad_targets[ln])):
            is_low_quad_gauge = False
            break

    det = detect_invariant_controls_153(prev, nxt, low_bits=4)
    planted_masks = list(det["planted_high_masks"])

    if is_low_quad_gauge:
        # Expose 5 low-quad invariants via 5 CNOTs CX(word_j[6], word_j[5]) -> 6 low CCX!
        # Plus any OTHER planted pure-high invariant controls (e.g. shared bit 0, bit 1)!
        low_quad_masks = [(1 << (7 * ln + 5)) | (1 << (7 * ln + 6)) for ln in range(5)]
        all_ctrl = low_quad_masks + planted_masks
        word_cx_ops, piv_qubits, M_word = synthesize_word_basis_transform(all_ctrl, n_word_bits=35, word_offset=ns)
        low_inv_qs = piv_qubits[:5]
        planted_qs = piv_qubits[5:]
        n_low_ands = 6
    else:
        word_cx_ops, piv_qubits, M_word = synthesize_word_basis_transform(planted_masks, n_word_bits=35, word_offset=ns)
        low_inv_qs = []
        planted_qs = piv_qubits
        n_low_ands = 11

    bx_t = (bx @ M_word.T) & 1
    bd_t = (bd @ M_word.T) & 1

    # Pure-high base vectors (on 0..H_main-1, or 0..H_full_banks-1 if no H_c!)
    # Decide whether H_c hyperplane handles partial last bank (possible when rem16 in 1..5 and DOF ok!)
    use_Hc = (1 <= rem16 <= 5)
    H_work = H_main if use_Hc else H_full_banks
    H_rows = H_work - 1  # rows 1..H_work-1

    # Pad bd_t to H_work * 16 if not use_Hc
    if use_Hc:
        G_grid = bd_t[: H_main * 16].reshape(H_main, 16, 35)
    else:
        pad_bd = np.zeros((H_work * 16, 35), dtype=np.uint8)
        pad_bd[:A] = bd_t
        G_grid = pad_bd.reshape(H_work, 16, 35)

    M_all = (G_grid ^ G_grid[:, :1, :] ^ G_grid[:1, :, :] ^ G_grid[:1, :1, :])[1:, 1:, :]  # (H_rows, 15, 35)

    # Find independent output columns in M_all
    piv_c = {}
    ind_cols = []
    for c in range(35):
        v = 0
        for idx_i in np.flatnonzero(M_all[:, :, c].ravel()):
            v |= 1 << int(idx_i)
        if v == 0:
            continue
        vc = v
        while vc:
            bit = (vc & -vc).bit_length() - 1
            if bit in piv_c:
                vc ^= piv_c[bit]
            else:
                piv_c[bit] = vc
                ind_cols.append(c)
                break
    m = len(ind_cols)
    if m < 10 or m > 26:
        return None

    # Pure-high table P (H_full_banks, 35)
    P_hi = np.zeros((H_full_banks, 35), dtype=np.uint8)
    for h in range(H_full_banks):
        P_hi[h] = bd_t[16 * h] ^ bd_t[0]

    # Classify dependent columns: zero-mixed columns vs linear-dep mixed columns
    M_ind_flat = M_all[:, :, ind_cols].reshape(H_rows * 15, m)
    zero_cols = []
    dep_cols = []
    for c in range(35):
        if c in ind_cols:
            continue
        if not np.any(M_all[:, :, c]):
            if np.any(bd_t[:, c]):
                zero_cols.append(c)
        else:
            ok_d, coeff = gf2_solve(M_ind_flat, M_all[:, :, c].ravel())
            assert ok_d
            dep_cols.append((c, coeff))

    # Build planted pure-high vectors on 0..H_work-1
    planted_vecs_work = []
    for qw in planted_qs:
        col_w = qw - ns
        v_p = np.zeros(H_work, dtype=np.uint8)
        for h in range(H_work):
            v_p[h] = bx_t[min(A - 1, 16 * h), col_w]
        planted_vecs_work.append(v_p)

    # Check scratch budget BEFORE searching!
    n_hi_base = 1 + hi_bits + len(planted_vecs_work)
    n_base_prods = n_low_ands + (H_work - n_hi_base)
    max_sels_avail = max_scratch - n_base_prods
    if max_sels_avail < 0:
        return None
    if peel_count == 2 and max_sels_avail < 2:
        return None
    if peel_count == 3 and max_sels_avail < 4:
        return None

    # Solve exact H_c hyperplane if use_Hc (rem16 in 1..5)!
    c_last = None
    c_hi_int = 0
    need_init = np.zeros(m, dtype=np.uint8)
    if use_Hc:
        M_rem = np.zeros((rem16 - 1, 35), dtype=np.uint8)
        for li in range(rem16 - 1):
            l = li + 1
            M_rem[li] = bd_t[16 * H_main + l] ^ bd_t[16 * H_main] ^ bd_t[l] ^ bd_t[0]
        h_idx = np.arange(H_main, dtype=np.int64)
        B0 = np.stack([np.ones(H_main, dtype=np.uint8)] + [((h_idx >> b) & 1).astype(np.uint8) for b in range(hi_bits)], axis=1)
        b0_last = np.array([1] + [(H_main >> b) & 1 for b in range(hi_bits)], dtype=np.uint8)
        eqs = [B0[:, i] for i in range(1 + hi_bits)]
        rhs = [int(b0_last[i]) for i in range(1 + hi_bits)]
        for pv, qw in zip(planted_vecs_work, planted_qs):
            eqs.append(pv)
            rhs.append(int(bx_t[16 * H_main, qw - ns]))
        for o, col in enumerate(ind_cols):
            for li in range(rem16 - 1):
                row = np.zeros(H_main, dtype=np.uint8)
                row[1:] = M_all[:, li, col]
                eqs.append(row)
                rhs.append(int(M_rem[li, col]))
        for c_col in zero_cols:
            eqs.append(P_hi[:H_main, c_col])
            rhs.append(int(P_hi[H_main, c_col]))
        for c_dep, coeff in dep_cols:
            v = P_hi[:H_main, c_dep].copy()
            r_v = int(P_hi[H_main, c_dep])
            for o in np.flatnonzero(coeff):
                v ^= P_hi[:H_main, ind_cols[o]]
                r_v ^= int(P_hi[H_main, ind_cols[o]])
            eqs.append(v)
            rhs.append(r_v)
        ok_c, c_last = gf2_solve(np.stack(eqs, axis=0), np.array(rhs, dtype=np.uint8))
        if not ok_c:
            return None
        for h1 in range(H_rows):
            if c_last[h1 + 1]:
                c_hi_int |= 1 << h1
        for o, col in enumerate(ind_cols):
            need_init[o] = int(P_hi[H_main, col]) ^ (int(np.dot(c_last, P_hi[:H_main, col])) & 1)

    # Choose peeled slices (never peel l in 1..rem16-1 when use_Hc!)
    safe_peel_pool = [l for l in range(max(1, rem16 if use_Hc else 1), 16)]
    peeled = safe_peel_pool[-peel_count:] if peel_count > 0 else []
    active_lows = [l for l in range(1, 16) if l not in peeled]
    L_act = len(active_lows)

    X_out = []
    for o in range(m):
        col = ind_cols[o]
        sl_ints = []
        for l_code in active_lows:
            v = 0
            for h1 in np.flatnonzero(M_all[:, l_code - 1, col]):
                v |= 1 << int(h1)
            sl_ints.append(v)
        X_out.append(sl_ints)

    # Default multi-slice stage plans (including GLOBAL 3-SLICE `[8,8,8]`, `[9,8,7]`, `[8,8,7]`, `[8,7,7]`!)
    if stage_plans is None:
        if L_act <= 12:
            stage_plans = {
                24: [[8, 8, 8], [9, 8, 7], [7, 8, 9], [6, 6, 6, 6]],
                23: [[8, 8, 7], [9, 7, 7], [7, 8, 8], [6, 6, 6, 5]],
                22: [[8, 7, 7], [9, 7, 6], [7, 8, 7], [6, 6, 5, 5]],
                20: [[7, 7, 6], [8, 6, 6], [6, 6, 4, 4]],
            }.get(m, [[m // 3, m // 3, m - 2 * (m // 3)]])
        elif L_act == 13:
            stage_plans = {
                24: [[8, 8, 8], [7, 6, 6, 5], [7, 7, 6, 4], [6, 6, 6, 6]],
                23: [[8, 8, 7], [7, 8, 8], [7, 6, 6, 4], [6, 6, 6, 5]],
                22: [[8, 7, 7], [7, 7, 8], [7, 6, 5, 4], [6, 6, 5, 5]],
                20: [[7, 7, 6], [8, 6, 6], [6, 6, 4, 4]],
            }.get(m, [[6] * (m // 6) + ([m % 6] if m % 6 else [])])
        else:
            # L_act == 15 (QFold47, zero selectors!): b <= 8 since 15*8 = 120 <= 126!
            stage_plans = {
                24: [[8, 8, 8], [6, 6, 6, 6], [7, 6, 6, 5]],
                23: [[8, 8, 7], [6, 6, 6, 5], [7, 6, 5, 5]],
                22: [[8, 7, 7], [6, 6, 5, 5]],
                20: [[7, 7, 6], [6, 6, 5, 3], [6, 6, 4, 4]],
            }.get(m, [[6] * (m // 6) + ([m % 6] if m % 6 else [])])

    best_st = None
    for pi_idx, pl in enumerate(stage_plans):
        if any(b_s * L_act > 126 for b_s in pl):
            continue
        res = solve_staged_output_cover_gen(
            X_out, H_rows, L_act, pl,
            c_hi_int=c_hi_int, need_init=need_init, check_need=use_Hc,
            seed=seed + 37 * pi_idx,
        )
        if res is None:
            continue
        st_cnts, all_pairs = res
        w_tot = sum(st_cnts)
        if best_st is None or w_tot < best_st[0]:
            best_st = (w_tot, pl, st_cnts, all_pairs)
    if best_st is None:
        return None
    W_cnt, best_pl, st_cnts, all_pairs = best_st

    # Build Y_w, Z_w (W_cnt, 16), F_w, G_w (W_cnt, H_work), S_w (W_cnt, m)
    Y_w = np.zeros((W_cnt, 16), dtype=np.uint8)
    Z_w = np.zeros((W_cnt, 16), dtype=np.uint8)
    F_w = np.zeros((W_cnt, H_work), dtype=np.uint8)
    G_w = np.zeros((W_cnt, H_work), dtype=np.uint8)
    S_w = np.zeros((W_cnt, m), dtype=np.uint8)
    for i, (ym, zm, fh, gh, s_full) in enumerate(all_pairs):
        for li, l_code in enumerate(active_lows):
            if (ym >> li) & 1: Y_w[i, l_code] = 1
            if (zm >> li) & 1: Z_w[i, l_code] = 1
        for h1 in range(H_rows):
            if (fh >> h1) & 1: F_w[i, h1 + 1] = 1
            if (gh >> h1) & 1: G_w[i, h1 + 1] = 1
        for o in range(m):
            if (s_full >> o) & 1: S_w[i, o] = 1

    pure_h_ind = np.zeros((H_work, m), dtype=np.uint8)
    for o, col in enumerate(ind_cols):
        pure_h_ind[:, o] = P_hi[:H_work, col].copy()
        for i in np.flatnonzero(S_w[:, o]):
            pure_h_ind[:, o] ^= (F_w[i] & G_w[i])

    must_W0 = [P_hi[:H_work, c_col].copy() for c_col in zero_cols]
    for c_dep, coeff in dep_cols:
        v = P_hi[:H_work, c_dep].copy()
        for o in np.flatnonzero(coeff):
            v ^= P_hi[:H_work, ind_cols[o]]
        must_W0.append(v)

    rng = np.random.default_rng(seed + 997)
    lib = _get_invol_lib()

    # =========================================================================
    # Build High Basis W0 + Mixed-High Peel p' + Selectors
    # =========================================================================
    if peel_count == 0:
        # Pure QFold47 (ZERO selectors, H_0 = H_work, k_mix = 0!)
        w0_res = _build_W0_gen(H_work, hi_bits, H_work, must_W0, planted_vecs_work, c_last=c_last, seed=seed + 17)
        if w0_res is None:
            return None
        W0, W0_recipes, n_base_actual = w0_res
        H_0 = H_work
        k_mix = 0
        ok_g, coeff_G = gf2_solve(W0, G_w.T)
        ok_f, coeff_F = gf2_solve(W0, F_w.T)
        ok_p, coeff_P = gf2_solve(W0, pure_h_ind)
        assert ok_g and ok_f and ok_p
        sels_all = []
        p_info = None
        c_off_map: dict[int, np.ndarray] = {}
    else:
        # Peel 2 (or 3!) slices: l_main, l_sec use Free-F' + Free-R; optional l_third uses direct selectors!
        l_main, l_sec = peeled[0], peeled[1]
        l_third = peeled[2] if peel_count == 3 else None

        T_grid = G_grid[:, :, ind_cols]  # (H_work, 16, m)
        M_target = T_grid ^ T_grid[:, :1, :] ^ T_grid[:1, :, :] ^ T_grid[:1, :1, :]

        S_u32 = np.zeros(W_cnt, dtype=np.uint32)
        for i in range(W_cnt):
            val = 0
            for o in range(m):
                if S_w[i, o]:
                    val |= 1 << o
            S_u32[i] = val

        def in_Hc(u, v) -> bool:
            if c_last is None:
                return True
            return (((int(np.dot(c_last, u)) & 1) & (int(np.dot(c_last, v)) & 1)) ^ (int(np.dot(c_last, u & v)) & 1)) == 0

        # Choose k_mix = m + 1 (so E[witnesses] = H_work * (1 - e^-2) = 0.865 * H_work >> H_0 = H_work - k_mix!)
        k_mix = min(m + 1, 25)
        H_0 = H_work - k_mix
        if H_0 < n_hi_base + len(must_W0) + 4:
            k_mix = m
            H_0 = H_work - k_mix
        if H_0 < n_hi_base + len(must_W0) + 2:
            return None

        w0_res = _build_W0_gen(H_work, hi_bits, H_0, must_W0, planted_vecs_work, c_last=c_last, seed=seed + 17)
        if w0_res is None:
            return None
        W0, W0_recipes, n_base_actual = w0_res

        H_full = W0.copy()
        while H_full.shape[1] < H_work:
            c1 = rng.integers(0, 2, size=H_0, dtype=np.uint8)
            c2 = rng.integers(0, 2, size=H_0, dtype=np.uint8)
            u = (W0 @ c1) & 1
            v = (W0 @ c2) & 1
            if not in_Hc(u, v):
                continue
            z = u & v
            cand = np.concatenate([H_full, z[:, None]], axis=1)
            if gf2_rank(cand) > H_full.shape[1]:
                H_full = cand
        Z_init = H_full[:, H_0:]
        W0_perp = gf2_nullspace(W0.T)

        ok_g, coeff_G = gf2_solve(H_full, G_w.T)
        ok_f, coeff_F = gf2_solve(H_full, F_w.T)
        ok_p, coeff_P = gf2_solve(H_full, pure_h_ind)
        assert ok_g and ok_f and ok_p
        alpha = coeff_G[H_0:, :].T.copy()
        beta = coeff_F[H_0:, :].T.copy()
        gamma_p = coeff_P[H_0:, :].T.copy()

        M_rand = np.eye(k_mix, dtype=np.uint8)
        for _ in range(4 * k_mix):
            r1 = int(rng.integers(0, k_mix)); r2 = int(rng.integers(0, k_mix))
            if r1 != r2: M_rand[r1] ^= M_rand[r2]
        alpha_t = (alpha @ M_rand) & 1
        beta_t = (beta @ M_rand) & 1
        gamma_t = (gamma_p @ M_rand) & 1

        Q_pairs = np.zeros((k_mix, k_mix), dtype=np.uint32)
        for i in range(W_cnt):
            si = int(S_u32[i])
            ai = np.flatnonzero(alpha_t[i]); bi = np.flatnonzero(beta_t[i])
            for a_idx in ai:
                for b_idx in bi:
                    if a_idx == b_idx: Q_pairs[a_idx, a_idx] ^= si
                    else: Q_pairs[a_idx, b_idx] ^= si; Q_pairs[b_idx, a_idx] ^= si

        gamma_u32 = np.zeros(k_mix, dtype=np.uint32)
        for jj in range(k_mix):
            gv = 0
            for o in range(m):
                if gamma_t[o, jj]: gv |= 1 << o
            gamma_u32[jj] = gv

        L_cols = np.zeros((k_mix, H_work), dtype=np.uint32)
        for jj in range(k_mix):
            contrib = (F_w & alpha_t[:, jj : jj + 1]) ^ (G_w & beta_t[:, jj : jj + 1])
            for h in range(H_work):
                idxs = np.flatnonzero(contrib[:, h])
                lv = int(np.bitwise_xor.reduce(S_u32[idxs])) if len(idxs) else 0
                L_cols[jj, h] = lv ^ int(gamma_u32[jj])

        n_offs = 6 if k_mix <= 23 else (4 if k_mix == 24 else 2)
        wit = {}
        lmask_all = np.full(H_work, (1 << m) - 1, dtype=np.uint32)
        for l_star in (l_main, l_sec):
            targ0 = np.zeros(H_work, dtype=np.uint32)
            for h in range(H_work):
                val = 0
                for o in range(m):
                    if M_target[h, l_star, o]: val |= 1 << o
                targ0[h] = val
            best_w = None
            for oi in range(n_offs):
                c_off_u32 = np.uint32(0) if oi == 0 else np.uint32(int(rng.integers(1, 1 << m)))
                targ = targ0 ^ c_off_u32
                out_found = np.zeros(H_work, dtype=np.uint8)
                out_xt = np.zeros(H_work, dtype=np.uint32)
                cnt = lib.find_witnesses_gray_masked(
                    k_mix, H_work,
                    np.ascontiguousarray(L_cols, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    np.ascontiguousarray(Q_pairs, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    targ.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    lmask_all.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    1 << k_mix,
                    out_found.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_xt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                )
                if best_w is None or cnt > best_w[0]:
                    out_x = np.zeros(H_work, dtype=np.uint32)
                    for h in range(H_work):
                        if out_found[h]:
                            xt_bits = np.array([(int(out_xt[h]) >> b) & 1 for b in range(k_mix)], dtype=np.uint8)
                            x_bits = (M_rand @ xt_bits) & 1
                            out_x[h] = sum((1 << b) for b in range(k_mix) if x_bits[b])
                    c_off_vec = np.array([(int(c_off_u32) >> o) & 1 for o in range(m)], dtype=np.uint8)
                    best_w = (cnt, out_found, out_x, c_off_vec)
                    if cnt >= H_0 + 4:
                        break
            wit[l_star] = best_w

        # Try both orderings of (l_main, l_sec)
        best_peel = None
        for lm_c, ls_c in [(l_main, l_sec), (l_sec, l_main)]:
            avail_m = np.flatnonzero(wit[lm_c][1])
            _, rp_m = gf2_rref(W0[avail_m, :].T)
            if len(rp_m) < H_0:
                continue
            S_fit_main = avail_m[rp_m]
            X_main_mat = np.array([[(int(wit[lm_c][2][h]) >> jj) & 1 for jj in range(k_mix)] for h in S_fit_main], dtype=np.uint8)
            ok_G, C_G = gf2_solve(W0[S_fit_main, :], X_main_mat)
            if not ok_G:
                continue
            G_prime = (W0 @ C_G) & 1

            avail_s = np.flatnonzero(wit[ls_c][1])
            _, rp_s = gf2_rref(W0[avail_s, :].T)
            avail_s_ind = avail_s[rp_s]

            R_found = None
            for nr in range(min(len(avail_s_ind), H_0 - 4), max(0, H_0 - 15), -1):
                S_2 = avail_s_ind[:nr]
                d_K = H_0 - nr
                X_2 = np.array([[(int(wit[ls_c][2][h]) >> jj) & 1 for jj in range(k_mix)] for h in S_2], dtype=np.uint8)
                ok_b, C_base = gf2_solve(W0[S_2, :], X_2)
                if not ok_b:
                    continue
                F_base = (W0 @ C_base) & 1
                K_ns = gf2_nullspace(W0[S_2, :])
                K_vecs = (W0 @ K_ns.T) & 1

                M_r = np.eye(k_mix, dtype=np.uint8)
                for _ in range(4 * k_mix):
                    r1 = int(rng.integers(0, k_mix)); r2 = int(rng.integers(0, k_mix))
                    if r1 != r2: M_r[r1] ^= M_r[r2]
                Gp_m = (G_prime @ M_r) & 1
                Fb_m = (F_base @ M_r) & 1
                Zi_m = (Z_init @ M_r) & 1

                weights_km = (1 << np.arange(k_mix, dtype=np.uint32))
                bit_hc = np.uint32(1 << k_mix) if (c_last is not None) else np.uint32(0)
                Gp_mL = ((c_last @ Gp_m) & 1) if c_last is not None else np.zeros(k_mix, dtype=np.uint8)
                Fb_mL = ((c_last @ Fb_m) & 1) if c_last is not None else np.zeros(k_mix, dtype=np.uint8)
                Kv_L = ((c_last @ K_vecs) & 1) if c_last is not None else np.zeros(d_K, dtype=np.uint8)

                A_mat = np.zeros((k_mix, d_K), dtype=np.uint32)
                for jj in range(k_mix):
                    prods_j = Gp_m[:, jj : jj + 1] & K_vecs
                    proj_j = (W0_perp @ prods_j) & 1
                    hc_j = (((Gp_mL[jj] & Kv_L) ^ ((c_last @ prods_j) & 1)).astype(np.uint32)) if c_last is not None else np.zeros(d_K, dtype=np.uint32)
                    A_mat[jj] = (proj_j.T.astype(np.uint32) @ weights_km) | (hc_j * bit_hc)

                L_vec = (((W0_perp @ Zi_m) & 1).T.astype(np.uint32) @ weights_km).astype(np.uint32)

                Q_r = np.zeros((k_mix, k_mix), dtype=np.uint32)
                for a_i in range(k_mix):
                    p_aa = Gp_m[:, a_i] & Fb_m[:, a_i]
                    pa = (W0_perp @ p_aa) & 1
                    hc_a = int((Gp_mL[a_i] & Fb_mL[a_i]) ^ (int(np.dot(c_last, p_aa)) & 1)) if c_last is not None else 0
                    Q_r[a_i, a_i] = np.uint32(int(np.dot(pa.astype(np.uint32), weights_km))) | (bit_hc if hc_a else np.uint32(0))
                    for b_i in range(a_i + 1, k_mix):
                        p_ab = (Gp_m[:, a_i] & Fb_m[:, b_i]) ^ (Gp_m[:, b_i] & Fb_m[:, a_i])
                        pab = (W0_perp @ p_ab) & 1
                        hc_ab = int((Gp_mL[a_i] & Fb_mL[b_i]) ^ (Gp_mL[b_i] & Fb_mL[a_i]) ^ (int(np.dot(c_last, p_ab)) & 1)) if c_last is not None else 0
                        v = np.uint32(int(np.dot(pab.astype(np.uint32), weights_km))) | (bit_hc if hc_ab else np.uint32(0))
                        Q_r[a_i, b_i] = v; Q_r[b_i, a_i] = v

                out_r = np.zeros(k_mix, dtype=np.uint32)
                out_c = np.zeros(k_mix, dtype=np.uint32)
                nf = lib.find_free_R_basis(
                    k_mix, d_K,
                    np.ascontiguousarray(A_mat, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    np.ascontiguousarray(L_vec, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    np.ascontiguousarray(Q_r, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    1 << k_mix,
                    out_r.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                )
                if nf == k_mix:
                    R_mat = np.zeros((k_mix, k_mix), dtype=np.uint8)
                    G_new = np.zeros((H_work, k_mix), dtype=np.uint8)
                    F_new = np.zeros((H_work, k_mix), dtype=np.uint8)
                    for tt in range(k_mix):
                        rt_m = np.array([(int(out_r[tt]) >> b) & 1 for b in range(k_mix)], dtype=np.uint8)
                        rt = (M_r @ rt_m) & 1
                        R_mat[tt] = rt
                        ct = np.array([(int(out_c[tt]) >> u) & 1 for u in range(d_K)], dtype=np.uint8)
                        G_new[:, tt] = (G_prime @ rt) & 1
                        F_new[:, tt] = ((F_base @ rt) ^ (K_vecs @ ct)) & 1
                    ok_inv, R_inv = gf2_solve(R_mat, np.eye(k_mix, dtype=np.uint8))
                    if not ok_inv:
                        continue
                    T_diff = (G_new & F_new) ^ ((Z_init @ R_mat.T) & 1)
                    ok_t, T_W = gf2_solve(W0, T_diff)
                    if not ok_t:
                        continue
                    shift_main = (G_new @ R_inv.T) & 1
                    shift_sec = (F_new @ R_inv.T) & 1
                    R_found = (nr, R_mat, R_inv, G_new, F_new, T_W, shift_main, shift_sec)
                    break
            if R_found is None:
                continue

            nr, R_mat, R_inv, G_new, F_new, T_W, shift_main, shift_sec = R_found
            c_off_main = wit[lm_c][3]
            c_off_sec = wit[ls_c][3]

            # Solve selectors for l_main, l_sec, AND optional l_third (3-slice peel!)
            sels_cur = []
            ok_sels = True
            slice_specs = [(lm_c, shift_main, c_off_main), (ls_c, shift_sec, c_off_sec)]
            if l_third is not None:
                slice_specs.append((l_third, np.zeros((H_work, k_mix), dtype=np.uint8), np.zeros(m, dtype=np.uint8)))
            rem_budget = max_sels_avail
            for sl_idx, (l_st, smat, coff) in enumerate(slice_specs):
                A_eff = G_w ^ ((alpha @ smat.T) & 1)
                B_eff = F_w ^ ((beta @ smat.T) & 1)
                delta_w = (A_eff & B_eff) ^ (G_w & F_w)
                out_l = ((delta_w.T @ S_w) & 1) ^ ((smat @ gamma_p.T) & 1) ^ coff[None, :]
                resid = out_l ^ M_target[:, l_st, :]
                sols_sl = _partition_solve_slice(A_eff, B_eff, S_w, resid, max_sels=min(10, rem_budget), rng=rng)
                if sols_sl is None:
                    ok_sels = False
                    break
                rem_budget -= len(sols_sl)
                for g_rows, u_v, v_v, d_adj in sols_sl:
                    sels_cur.append((l_st, g_rows, u_v, v_v, d_adj))
            if not ok_sels or len(sels_cur) > max_sels_avail:
                continue
            if best_peel is None or len(sels_cur) < len(best_peel["sels"]):
                best_peel = dict(
                    lm=lm_c, ls=ls_c, lt=l_third,
                    R_inv=R_inv, G_new=G_new, F_new=F_new, T_W=T_W,
                    sels=sels_cur,
                    c_off_map={lm_c: c_off_main, ls_c: c_off_sec},
                )
        if best_peel is None:
            return None
        sels_all = best_peel["sels"]
        p_info = best_peel
        c_off_map = best_peel["c_off_map"]

    # =========================================================================
    # Emit Clean-Room Circuit Ops -> Serialize -> 64-Shot Kickmix Verify!
    # =========================================================================
    cb = CleanBuilder166(ns=ns, j=j)
    # 1. Word basis transform
    for op in word_cx_ops:
        cb.add(*op)

    # Scratch allocator starting at ns + 35 (45 for ns=10, 46 for ns=11)
    next_q = ns + 35

    def alloc_q() -> int:
        nonlocal next_q
        q = next_q
        next_q += 1
        assert q < 128, f"Exceeded Q=128 (allocated q={q})!"
        return q

    # 2. Low basis L_16 (`6` CCX if low_quad gauge, else `11` CCX!)
    l_idx = np.arange(16, dtype=np.int64)
    a0_l = (l_idx >> 0) & 1; a1_l = (l_idx >> 1) & 1; a2_l = (l_idx >> 2) & 1; a3_l = (l_idx >> 3) & 1
    L16_mat = np.stack([
        np.ones(16, dtype=np.uint8), a0_l, a1_l, a2_l, a3_l,
        a0_l & a1_l, a0_l & a2_l, a1_l & a2_l, a0_l & a3_l, a1_l & a3_l, a2_l & a3_l,
        a0_l & a1_l & a2_l, a0_l & a1_l & a3_l, a0_l & a2_l & a3_l, a1_l & a2_l & a3_l, a0_l & a1_l & a2_l & a3_l,
    ], axis=1).astype(np.uint8)

    low_uncomp = []
    if is_low_quad_gauge:
        q_a0a1, q_a0a2, q_a1a2, q_a0a3, q_a1a3 = low_inv_qs
        q_a2a3 = alloc_q(); cb.add("CCX", 2, 3, q_a2a3); low_uncomp.append((q_a2a3, [2], 0, [3], 0))
        q_012 = alloc_q(); cb.add("CCX", q_a0a1, 2, q_012); low_uncomp.append((q_012, [q_a0a1], 0, [2], 0))
        q_013 = alloc_q(); cb.add("CCX", q_a0a1, 3, q_013); low_uncomp.append((q_013, [q_a0a1], 0, [3], 0))
        q_023 = alloc_q(); cb.add("CCX", q_a0a2, 3, q_023); low_uncomp.append((q_023, [q_a0a2], 0, [3], 0))
        q_123 = alloc_q(); cb.add("CCX", q_a1a2, 3, q_123); low_uncomp.append((q_123, [q_a1a2], 0, [3], 0))
        q_0123 = alloc_q(); cb.add("CCX", q_012, 3, q_0123); low_uncomp.append((q_0123, [q_012], 0, [3], 0))
        low_qs = [None, 0, 1, 2, 3, q_a0a1, q_a0a2, q_a1a2, q_a0a3, q_a1a3, q_a2a3, q_012, q_013, q_023, q_123, q_0123]
    else:
        q_a0a1 = alloc_q(); cb.add("CCX", 0, 1, q_a0a1); low_uncomp.append((q_a0a1, [0], 0, [1], 0))
        q_a0a2 = alloc_q(); cb.add("CCX", 0, 2, q_a0a2); low_uncomp.append((q_a0a2, [0], 0, [2], 0))
        q_a1a2 = alloc_q(); cb.add("CCX", 1, 2, q_a1a2); low_uncomp.append((q_a1a2, [1], 0, [2], 0))
        q_a0a3 = alloc_q(); cb.add("CCX", 0, 3, q_a0a3); low_uncomp.append((q_a0a3, [0], 0, [3], 0))
        q_a1a3 = alloc_q(); cb.add("CCX", 1, 3, q_a1a3); low_uncomp.append((q_a1a3, [1], 0, [3], 0))
        q_a2a3 = alloc_q(); cb.add("CCX", 2, 3, q_a2a3); low_uncomp.append((q_a2a3, [2], 0, [3], 0))
        q_012 = alloc_q(); cb.add("CCX", q_a0a1, 2, q_012); low_uncomp.append((q_012, [q_a0a1], 0, [2], 0))
        q_013 = alloc_q(); cb.add("CCX", q_a0a1, 3, q_013); low_uncomp.append((q_013, [q_a0a1], 0, [3], 0))
        q_023 = alloc_q(); cb.add("CCX", q_a0a2, 3, q_023); low_uncomp.append((q_023, [q_a0a2], 0, [3], 0))
        q_123 = alloc_q(); cb.add("CCX", q_a1a2, 3, q_123); low_uncomp.append((q_123, [q_a1a2], 0, [3], 0))
        q_0123 = alloc_q(); cb.add("CCX", q_012, 3, q_0123); low_uncomp.append((q_0123, [q_012], 0, [3], 0))
        low_qs = [None, 0, 1, 2, 3, q_a0a1, q_a0a2, q_a1a2, q_a0a3, q_a1a3, q_a2a3, q_012, q_013, q_023, q_123, q_0123]

    def low_vec_to_form(vec16):
        ok, c = gf2_solve(L16_mat, vec16)
        assert ok
        return int(c[0]), [low_qs[i] for i in range(1, 16) if c[i]]

    def low_ind_form(l_code: int):
        v = np.zeros(16, dtype=np.uint8); v[l_code] = 1
        return low_vec_to_form(v)

    # 3. Pure-high W0 basis
    # Map base indices: 0=const, 1..hi_bits=a4..a_{ns-1}, then independent planted_qs!
    W0_qs: list[int | None] = [None] + list(range(4, ns))
    # Add whichever planted_qs were kept by _build_W0_gen
    h_idx_chk = np.arange(H_work, dtype=np.int64)
    cur_B = np.stack([np.ones(H_work, dtype=np.uint8)] + [((h_idx_chk >> b) & 1).astype(np.uint8) for b in range(hi_bits)], axis=1)
    for pv, qw in zip(planted_vecs_work, planted_qs):
        if gf2_rank(np.concatenate([cur_B, pv[:, None]], axis=1)) > cur_B.shape[1]:
            cur_B = np.concatenate([cur_B, pv[:, None]], axis=1)
            W0_qs.append(qw)
    assert len(W0_qs) == n_base_actual

    W0_uncomp = []
    for u_idxs, cu, v_idxs, cv in W0_recipes:
        q_w = alloc_q()
        U = [W0_qs[i] for i in u_idxs]
        V = [W0_qs[i] for i in v_idxs]
        assert cb.emit_product_xor(U, cu, V, cv, [q_w]) == 1
        W0_qs.append(q_w)
        W0_uncomp.append((q_w, U, cu, V, cv))

    # 4. Mixed-high p' products (if peel_count >= 2)
    p_qs = []
    p_uncomp = []
    if p_info is not None:
        c_lm, U_lm = low_ind_form(p_info["lm"])
        c_ls, U_ls = low_ind_form(p_info["ls"])
        ok_fn, C_Fn = gf2_solve(W0, p_info["F_new"])
        ok_gn, C_Gn = gf2_solve(W0, p_info["G_new"])
        assert ok_fn and ok_gn
        for tt in range(k_mix):
            q_p = alloc_q()
            U_h = [W0_qs[i] for i in range(1, H_0) if C_Fn[i, tt]]
            V_h = [W0_qs[i] for i in range(1, H_0) if C_Gn[i, tt]]
            cu = int(C_Fn[0, tt]) ^ c_lm
            cv = int(C_Gn[0, tt]) ^ c_ls
            assert cb.emit_product_xor(U_h + U_lm, cu, V_h + U_ls, cv, [q_p]) == 1
            p_qs.append(q_p)
            p_uncomp.append((q_p, U_h + U_lm, cu, V_h + U_ls, cv))

    def hfull_coeff_to_form(c_W, c_Z=None):
        if p_info is None:
            return int(c_W[0]), [W0_qs[i] for i in range(1, H_0) if c_W[i]]
        c_p = (p_info["R_inv"].T @ c_Z) & 1
        c_W_eff = (c_W ^ ((p_info["T_W"] @ c_p) & 1)) & 1
        qs = [W0_qs[i] for i in range(1, H_0) if c_W_eff[i]] + [p_qs[tt] for tt in range(k_mix) if c_p[tt]]
        return int(c_W_eff[0]), qs

    # 5. Selectors (if peel_count >= 2)
    sel_qs = []
    sel_uncomp = []
    if p_info is not None and sels_all:
        F_new, G_new = p_info["F_new"], p_info["G_new"]
        P_main_m = np.concatenate([W0, (F_new & G_new) ^ G_new], axis=1)
        P_sec_m = np.concatenate([W0, (F_new & G_new) ^ F_new], axis=1)
        P_plain_m = np.concatenate([W0, (F_new & G_new)], axis=1)
        Wp_qs = W0_qs + p_qs
        for sl_l, g_rows, u_v, v_v, d_adj in sels_all:
            q_s = alloc_q()
            ind_vec = np.zeros(H_work, dtype=np.uint8)
            for h in g_rows:
                ind_vec[h] = 1
            mat_use = P_main_m if sl_l == p_info["lm"] else (P_sec_m if sl_l == p_info["ls"] else P_plain_m)
            ok_s, c_s = gf2_solve(mat_use, ind_vec)
            assert ok_s
            U_h = [Wp_qs[i] for i in range(1, H_work) if c_s[i]]
            cu = int(c_s[0])
            c_li, V_li = low_ind_form(sl_l)
            assert cb.emit_product_xor(U_h, cu, V_li, c_li, [q_s]) == 1
            sel_qs.append(q_s)
            sel_uncomp.append((q_s, U_h, cu, V_li, c_li))

    # 6. Output writes!
    for i in range(W_cnt):
        if p_info is None:
            c_gh, U_gh = hfull_coeff_to_form(coeff_G[:, i])
            c_fh, V_fh = hfull_coeff_to_form(coeff_F[:, i])
        else:
            c_gh, U_gh = hfull_coeff_to_form(coeff_G[:H_0, i], coeff_G[H_0:, i])
            c_fh, V_fh = hfull_coeff_to_form(coeff_F[:H_0, i], coeff_F[H_0:, i])
        c_yl, U_yl = low_vec_to_form(Y_w[i])
        c_zl, V_zl = low_vec_to_form(Z_w[i])
        U_sel = [sel_qs[ks] for ks in range(len(sels_all)) if sels_all[ks][2][i]]
        V_sel = [sel_qs[ks] for ks in range(len(sels_all)) if sels_all[ks][3][i]]

        targets = [ns + ind_cols[o] for o in np.flatnonzero(S_w[i])]
        for c_dep, coeff in dep_cols:
            if int(np.dot(coeff, S_w[i])) & 1:
                targets.append(ns + c_dep)
        cb.emit_product_xor(U_gh + U_yl + U_sel, c_gh ^ c_yl, V_fh + V_zl + V_sel, c_fh ^ c_zl, targets)

    # 7. Selector direct d_adj (0 CCX)
    for ks, (_, _, _, _, d_adj) in enumerate(sels_all):
        q_s = sel_qs[ks]
        for o in np.flatnonzero(d_adj):
            cb.add("CX", q_s, ns + ind_cols[o])
        for c_dep, coeff in dep_cols:
            if int(np.dot(coeff, d_adj)) & 1:
                cb.add("CX", q_s, ns + c_dep)

    # 8. Pure-high finish (0 CCX)
    for o, col in enumerate(ind_cols):
        if p_info is None:
            c0, qs = hfull_coeff_to_form(coeff_P[:, o])
        else:
            c0, qs = hfull_coeff_to_form(coeff_P[:H_0, o], coeff_P[H_0:, o])
        cb.emit_linear_xor(qs, c0, ns + col)
    for c_col in zero_cols:
        ok_b0, c_w = gf2_solve(W0, P_hi[:H_work, c_col])
        assert ok_b0
        qs = [W0_qs[i] for i in range(1, H_0) if c_w[i]]
        cb.emit_linear_xor(qs, int(c_w[0]), ns + c_col)
    for c_dep, coeff in dep_cols:
        v_diff = P_hi[:H_work, c_dep].copy()
        for o in np.flatnonzero(coeff):
            v_diff ^= P_hi[:H_work, ind_cols[o]]
        ok_df, c_wdf = gf2_solve(W0, v_diff)
        assert ok_df
        if p_info is None:
            cW_sum = np.zeros(H_0, dtype=np.uint8)
            for o in np.flatnonzero(coeff):
                cW_sum ^= coeff_P[:, o]
            c0, qs = hfull_coeff_to_form((cW_sum ^ c_wdf) & 1)
        else:
            cW_sum = np.zeros(H_0, dtype=np.uint8)
            cZ_sum = np.zeros(k_mix, dtype=np.uint8)
            for o in np.flatnonzero(coeff):
                cW_sum ^= coeff_P[:H_0, o]
                cZ_sum ^= coeff_P[H_0:, o]
            c0, qs = hfull_coeff_to_form((cW_sum ^ c_wdf) & 1, cZ_sum)
        cb.emit_linear_xor(qs, c0, ns + c_dep)

    # 9. Pure-low finish (0 CCX)
    yz_w = Y_w & Z_w
    for o, col in enumerate(ind_cols):
        low_t = bd_t[:16, col].copy()
        for i in np.flatnonzero(S_w[:, o]):
            low_t ^= yz_w[i]
        for l_k, coff_v in c_off_map.items():
            low_t[l_k] ^= coff_v[o]
        c0, qs = low_vec_to_form(low_t)
        cb.emit_linear_xor(qs, c0, ns + col)
    for c_col in zero_cols:
        c0, qs = low_vec_to_form(bd_t[:16, c_col])
        cb.emit_linear_xor(qs, c0, ns + c_col)
    for c_dep, coeff in dep_cols:
        low_t = bd_t[:16, c_dep].copy()
        for i in range(W_cnt):
            if int(np.dot(coeff, S_w[i])) & 1:
                low_t ^= yz_w[i]
        for l_k, coff_v in c_off_map.items():
            low_t[l_k] ^= int(np.dot(coeff, coff_v)) & 1
        c0, qs = low_vec_to_form(low_t)
        cb.emit_linear_xor(qs, c0, ns + c_dep)

    # 10. Reverse-LIFO 0-CCX HMR uncomputation!
    for q_s, U, cu, V, cv in reversed(sel_uncomp):
        cb.emit_hmr_and_quad_phase(q_s, U, cu, V, cv)
    for q_p, U, cu, V, cv in reversed(p_uncomp):
        cb.emit_hmr_and_quad_phase(q_p, U, cu, V, cv)
    for q_w, U, cu, V, cv in reversed(W0_uncomp):
        cb.emit_hmr_and_quad_phase(q_w, U, cu, V, cv)
    for q_l, U, cu, V, cv in reversed(low_uncomp):
        cb.emit_hmr_and_quad_phase(q_l, U, cu, V, cv)

    # 11. Reverse word basis transform!
    for op in reversed(word_cx_ops):
        cb.add(*op)

    raw = serialize_ops(cb.ops, j=j, ns=ns)
    tstat = analyze_toffoli_expectation(cb.ops)
    vmode = "trajectory" if (is_low_quad_gauge or planted_masks) else "strict"
    meta = dict(
        engine=f"global3slice_peel{peel_count}_166",
        A=A, ns=ns, H_work=H_work, use_Hc=use_Hc,
        m=m, L_act=L_act, peel_count=peel_count, peeled=peeled,
        stage_plan=best_pl, stage_writes=st_cnts,
        stored_base=n_base_prods, n_sels=len(sels_all),
        stored_total=n_base_prods + len(sels_all),
        writes=W_cnt,
        n_low_ands=n_low_ands, n_planted_hi=len(planted_vecs_work),
        is_low_quad_gauge=is_low_quad_gauge,
        qubits=next_q,
        ccx=tstat["ccx"], ccz_if=tstat["ccz_total"],
        expected_one_way=float(tstat["expected_one_way"]),
        mode=vmode,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    return raw, meta, vmode


# =============================================================================
# Synthetic Gentle Follower Fixture Generator (100% Clean-Room!)
# =============================================================================
def make_gentle_fixture(
    A: int,
    m: int,
    *,
    regime: str = "car5_separable",
    seed: int = 166,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate clean-room gentle follower pair `(prev, nxt)` with exact rank `m in {24, 23, 22, 20}`:
      - `bit 0`: separable (`h(h) ^ l(l)`) in `car5_separable` / `lowquad_separable`, OR bank-constant shared in `planted_gentle`!
      - `bit 1`: `25 - m` exact bit-1 parities (so `m=24`: 1 parity; `m=23`: 2 parities; `m=22`: 3 parities)!
      - `bits 2..5`: full unrestricted 7-bit precision (`L = 15`)!
      - `bit 6`: exact sign gauge (`b5 ^ b6 = car5_quad` OR `low_quad = {a0a1,a0a2,a1a2,a0a3,a1a3}`)!
    """
    rng = np.random.default_rng(seed)
    H = (A + 15) // 16
    hi_idx = np.arange(A) // 16
    lo_idx = np.arange(A) % 16

    # Sign gauge bit5 ^ bit6
    if regime == "lowquad_separable":
        a0 = (lo_idx >> 0) & 1; a1 = (lo_idx >> 1) & 1; a2 = (lo_idx >> 2) & 1; a3 = (lo_idx >> 3) & 1
        gauge = np.stack([a0 & a1, a0 & a2, a1 & a2, a0 & a3, a1 & a3], axis=1).astype(np.uint8)
    else:
        gauge = make_car5_quad_rows(A).astype(np.uint8)

    prev = rng.integers(0, 64, size=(A, 5), dtype=np.uint8)
    nxt = rng.integers(0, 64, size=(A, 5), dtype=np.uint8)

    # Bit 0: separable (delta bit 0 = h_d[h] ^ l_d[l]), or shared bank-constant in planted_gentle!
    if regime == "planted_gentle":
        b0_hi = rng.integers(0, 2, size=(H, 5), dtype=np.uint8)[hi_idx]
        prev = (prev & np.uint8(0xFE)) | b0_hi
        nxt = (nxt & np.uint8(0xFE)) | b0_hi
    else:
        b0_h = rng.integers(0, 2, size=(H, 5), dtype=np.uint8)[hi_idx]
        b0_l = rng.integers(0, 2, size=(16, 5), dtype=np.uint8)[lo_idx]
        b0_delta = b0_h ^ b0_l
        nxt = (nxt & np.uint8(0xFE)) | (((prev & np.uint8(1)) ^ b0_delta) & np.uint8(1))

    # Bit 1 parities: `n_par = 25 - m` exact bit-1 relations!
    n_par = 25 - m
    assert 0 <= n_par <= 5
    for pi in range(n_par):
        if regime == "planted_gentle":
            # Bank-constant shared bit-1 parity (adds +1 planted pure-high control!)
            # Lane (4 - pi) bit 1 == bank-constant shared!
            ln = 4 - pi
            b1_hi = rng.integers(0, 2, size=H, dtype=np.uint8)[hi_idx]
            prev[:, ln] = (prev[:, ln] & np.uint8(0xFD)) | (b1_hi << np.uint8(1))
            nxt[:, ln] = (nxt[:, ln] & np.uint8(0xFD)) | (b1_hi << np.uint8(1))
        else:
            # Cross-lane separable bit-1 parity: delta bit 1 of lane (4 - pi) == XOR of earlier lanes' bit 1 ^ sep!
            ln = 4 - pi
            # Make lane ln bit-1 XOR lane 0 bit-1 separable (or lane ln bit-1 itself separable!)
            b1_h = rng.integers(0, 2, size=H, dtype=np.uint8)[hi_idx]
            b1_l = rng.integers(0, 2, size=16, dtype=np.uint8)[lo_idx]
            ref_d = ((prev[:, 0] ^ nxt[:, 0]) >> np.uint8(1)) & np.uint8(1) if ln > 0 else np.zeros(A, dtype=np.uint8)
            d_ln = ref_d ^ b1_h ^ b1_l
            nxt[:, ln] = (nxt[:, ln] & np.uint8(0xFD)) | ((((prev[:, ln] >> np.uint8(1)) & np.uint8(1)) ^ d_ln) << np.uint8(1))

    # Set bit 6 = bit 5 ^ gauge on both prev and nxt
    prev = (prev & 63) | (((((prev >> 5) & 1) ^ gauge) << 6).astype(np.uint8))
    nxt = (nxt & 63) | (((((nxt >> 5) & 1) ^ gauge) << 6).astype(np.uint8))

    # Verify exact mixed rank == m!
    X_chk, fan_chk, _, _, act_chk = contract_general((prev ^ nxt).astype(np.uint8), low_bits=4)
    assert len(fan_chk) == m and len(act_chk) == 15, f"Got m={len(fan_chk)} L={len(act_chk)}, want m={m} L=15"
    return prev, nxt


def bench_gentle_price_table():
    """Benchmark & 64-shot Kickmix verify gentle m in {24, 23, 22} across A in {1024, 1219, 1340, 1408, 1473, 1501}."""
    out_dir = g.WORK_DIR / "kmb_d2_gentle"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []

    A_list = [1024, 1219, 1340, 1408, 1473, 1501]
    m_list = [24, 23, 22]

    for A in A_list:
        print(f"\n================ A = {A} (ns={(A-1).bit_length()}, H16={(A+15)//16}, rem={A%16}) ================", flush=True)
        for m in m_list:
            for regime in ("lowquad_separable", "planted_gentle"):
                # Skip lowquad_separable for A >= 1408 where car5_separable is standard? No — test car5_separable on A>=1340!
                reg_use = regime
                if regime == "lowquad_separable" and A >= 1340:
                    reg_use = "car5_separable"

                prev, nxt = make_gentle_fixture(A, m, regime=reg_use, seed=16600 + A + 13 * m)
                kmb_name = f"gentle_A{A}_m{m}_{reg_use}.kmb"
                kmb_path = out_dir / kmb_name
                if kmb_path.exists():
                    best_raw = kmb_path.read_bytes()
                    best_vmode = "trajectory"
                    ver = verify_single_kmb(
                        best_raw, prev, nxt, mode=best_vmode,
                        salt=f"d2-A{A}-m{m}-{reg_use}", repeats=16,
                    )
                    assert (
                        ver["verified"] and ver["qubits"] <= 128 and ver["z_pow"] == 0
                        and ver["mutations_rejected"] >= 11 and ver["word_errors"] == 0
                        and ver["phase_errors"] == 0 and ver["selection_errors"] == 0
                        and ver["scratch_errors"] == 0
                    )
                    rec = dict(
                        A=A, m=m, regime=reg_use,
                        best_ccx=float(ver["expected_one_way"]),
                        observed_mean=float(ver["observed_mean_one_way"]),
                        qubits=int(ver["qubits"]),
                        mutations_rejected=int(ver["mutations_rejected"]),
                        engine="verified_cached_kmb_166",
                        kmb=kmb_name,
                    )
                    records.append(rec)
                    print(
                        f"  A={A:4d} m={m} [{reg_use:17s}] -> {rec['best_ccx']:5.1f} CCX "
                        f"(RE-VERIFIED 64-shot Q={rec['qubits']}, obs={rec['observed_mean']:.5f}, mut={rec['mutations_rejected']})",
                        flush=True,
                    )
                    gc.collect()
                    continue

                cands = []

                # 1) Try Global 3-Slice Peel (L = 12!) when scratch allows (A=1024 and A=1219 planted_gentle!)
                if A <= 1219:
                    try:
                        r3 = compile_gentle_47_global_166(prev, nxt, peel_count=3, seed=166 + A + m)
                        if r3 is not None:
                            cands.append(r3)
                    except Exception as exc:
                        print(f"    [peel3 A={A} m={m} {reg_use}] skipped: {exc}", flush=True)

                # 2) Try Peel2-47 (L = 13, Free-F' + Free-R + Exact H_c!) when scratch allows
                if A <= 1340:
                    try:
                        r2 = compile_gentle_47_global_166(prev, nxt, peel_count=2, seed=166 + A + m)
                        if r2 is not None:
                            cands.append(r2)
                    except Exception as exc:
                        print(f"    [peel2 A={A} m={m} {reg_use}] skipped: {exc}", flush=True)

                # 3) Try QFold47 (L = 15, zero selectors, output-sliced quotient fold!) when scratch allows
                if A <= 1473:
                    try:
                        r0 = compile_gentle_47_global_166(prev, nxt, peel_count=0, seed=166 + A + m)
                        if r0 is not None:
                            cands.append(r0)
                    except Exception as exc:
                        print(f"    [qfold0 A={A} m={m} {reg_use}] skipped: {exc}", flush=True)

                # 4) Race against #159 soft backends (`balanced47_soft_159`, `priority66_153`, plus `cache89_soft_159` when A<=1340)!
                if reg_use != "lowquad_separable":
                    f_list = [
                        ("p66", lambda: compile_priority66_153(prev, nxt, mode="auto", n_gl11_p66=16, n_axes_b555=10000, n_gl11_hb=0, seed=166)),
                        ("bal47", lambda: compile_balanced47_soft_159(prev, nxt, mode="auto", seed=166)),
                    ]
                    if A <= 1340:
                        f_list.append(("c89soft", lambda: compile_cache89_soft_159(prev, nxt, mode="auto", prefix_budget=4_000_000, seed=166)))
                    for lbl, fn in f_list:
                        try:
                            cands.append(fn())
                        except Exception:
                            pass

                assert cands, f"No compiler succeeded for A={A} m={m} {reg_use}!"
                cands.sort(key=lambda x: (float(x[1]["expected_one_way"]), int(x[1].get("ccz_if", 0))))
                best_raw, best_meta, best_vmode = cands[0]

                # 64-shot bidirectional Kickmix verify!
                ver = verify_single_kmb(
                    best_raw, prev, nxt, mode=best_vmode,
                    salt=f"d2-A{A}-m{m}-{reg_use}", repeats=16,
                )
                assert (
                    ver["verified"]
                    and ver["qubits"] <= 128
                    and ver["z_pow"] == 0
                    and ver["mutations_rejected"] >= 11
                    and ver["word_errors"] == 0
                    and ver["phase_errors"] == 0
                    and ver["selection_errors"] == 0
                    and ver["scratch_errors"] == 0
                ), f"Verification failed: {ver}"

                kmb_name = f"gentle_A{A}_m{m}_{reg_use}.kmb"
                (out_dir / kmb_name).write_bytes(best_raw)
                all_raced = [dict(eng=c[1]["engine"], ccx=float(c[1]["expected_one_way"]), writes=c[1].get("writes"), stored=c[1].get("stored_total")) for c in cands]
                rec = dict(
                    A=A, m=m, regime=reg_use,
                    best_ccx=float(best_meta["expected_one_way"]),
                    observed_mean=float(ver["observed_mean_one_way"]),
                    qubits=int(ver["qubits"]),
                    mutations_rejected=int(ver["mutations_rejected"]),
                    engine=best_meta["engine"],
                    stored_total=best_meta.get("stored_total"),
                    writes=best_meta.get("writes"),
                    n_sels=best_meta.get("n_sels"),
                    peel_count=best_meta.get("peel_count"),
                    stage_writes=best_meta.get("stage_writes"),
                    all_raced=all_raced,
                    kmb=kmb_name,
                )
                records.append(rec)
                raced_s = ", ".join(f"{x['eng']}:{x['ccx']:.0f}" for x in all_raced)
                print(
                    f"  A={A:4d} m={m} [{reg_use:17s}] -> {rec['best_ccx']:5.1f} CCX "
                    f"(eng={rec['engine']}, stored={rec['stored_total']}, W={rec['writes']}, sels={rec['n_sels']}, Q={rec['qubits']}, mut={rec['mutations_rejected']}) "
                    f"[{raced_s}]",
                    flush=True,
                )
                gc.collect()

    # Compute exact projected walk scores via unmodified `dfthcsos.verify.heuristic_costs`!
    from v10_mega_compile_v153 import compute_walk_score
    by_key = {(r["A"], r["m"], r["regime"]): r["best_ccx"] for r in records}
    projections = []
    # 1) A=1219 (9/127/45): 5 dense leaders (247 + 4*239 = 1203) + 10 gentle followers!
    for m_g in (24, 23, 22):
        for reg_g in ("planted_gentle", "lowquad_separable"):
            if (1219, m_g, reg_g) in by_key:
                tot = 247.0 + 4 * 239.0 + 10 * by_key[(1219, m_g, reg_g)]
                sc = compute_walk_score((9, 127, 45), tot, 46.94, j=5, brot=7, max_angle_qubits=128)
                projections.append(dict(family=f"9/127/45_5L_10F_m{m_g}_{reg_g}", ccx_pass=tot, **sc))
    # 2) K=1024 (A=1024): 13/127/32 & 14/95/29 with 5 leaders (B0=214 + 4*208 = 1046 est) + 10 gentle followers!
    for shp, nm_s in [((13, 127, 32), "K1024_13_127_32"), ((14, 95, 29), "K1024_14_95_29")]:
        for m_g in (24, 23, 22):
            if (1024, m_g, "planted_gentle") in by_key:
                tot = 214.0 + 4 * 208.0 + 10 * by_key[(1024, m_g, "planted_gentle")]
                sc = compute_walk_score(shp, tot, 46.94, j=5, brot=7, max_angle_qubits=128)
                projections.append(dict(family=f"{nm_s}_5L_10F_m{m_g}_planted", ccx_pass=tot, **sc))

    out = dict(
        deliverable="2_global_3slice_gentle_m23_m24_price_table",
        A_values=A_list,
        m_values=m_list,
        records=records,
        walk_score_projections=projections,
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    g.safe_dump_json(g.WORK_DIR / "price_table_gentle_m23_m24_v166.json", out)
    print("\n=== PROJECTED WALK SCORES (unmodified heuristic_costs @ lam=46.94) ===", flush=True)
    for pr in projections:
        print(f"  {pr['family']:38s}: CCX/pass={pr['ccx_pass']:6.1f} T={pr['T_total']:8.1f} Q={pr['Q']} -> SCORE = {pr['walk_score']:,.2f}", flush=True)
    print(f"\nDONE D2 price table! total_verified={len(records)} peak_rss={out['peak_rss_mb']}MB", flush=True)


if __name__ == "__main__":
    bench_gentle_price_table()
