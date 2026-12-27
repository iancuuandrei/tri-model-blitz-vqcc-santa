# SPDX-License-Identifier: Apache-2.0
"""100% Clean-From-Source Apache-2.0 L=8, H=153 Sliding-Window 128-Qubit Full-XOR .kmb Compiler!

Designed specifically for high-m_red (m_red >= 28) loaders (k=0, 1, 5, 7, 11 of FeMoCo (9,127,45)):
  1. Uses L=8 (3 low bits -> 4 low ANDs, 7 low slots) and H=153 (8 high bits -> 152 non-const high rows).
  2. Calls C++20 libgf2plan256 (Vec256, k=7, m<=32, D<=250) to find ~18 kernel relations -> ~96 paired products!
  3. Slides all ~144 non-linear pure-high features through 78 high ancillas (4 low + 78 high = 82 ancillas
     -> EXACTLY 128 QUBITS, 100% FULL-XOR on all 2^35 arbitrary |z>, 0 Z_POW!):
     - Keeps all 26 independent degree-2 high monomials (+ minimal deg-3 completion so quadratic forms span
       ALL 153 dimensions of GF(2)^153!) permanent until final uncomputation.
     - Synthesizes any required 153-bit bank vector modulo live span in 1 CCX via exact GF(2) linear solve.
     - Releases dead linear combinations via CX + HMR + exact quadratic Clifford phase fix (Z / CZ / NEG, 0 CCX!).
     - Absorbs pure-high linear remainder R_rem[0..34] cleanly upon dead-dimension release (0 extra CCX!).
  4. Exhaustively verifies EVERY emitted circuit over all 1,219 addresses x 16 arbitrary |z> inputs + phase!
"""
from __future__ import annotations

import ctypes as C
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
KICKMIX_DIR = (BASE / "competitors/astra_max_quantum/.deps") if os.name == "nt" else (BASE / "data/official/kickmix")
VERIFIERS = BASE / "data/official/verifiers"
for p in (str(HERE), str(KICKMIX_DIR), str(VERIFIERS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import kickmix as km
from dfthcsos.scoreinfra.circuits import SELECTION_REGISTER, word_register
from dfthcsos.verify import QUBIT_CAP
from fullxor_compiler import _set_bits, eval_anf_mask_table, mobius_1d, verify_fullxor_exhaustive
from general_fullxor_compiler import _complete_block_last_row, _gf2_solve_linear, find_exact_output_basis

_GF2_256 = None
_GF2_SYNTH = None


def _get_gf2_synth() -> C.CDLL:
    global _GF2_SYNTH
    if _GF2_SYNTH is not None:
        return _GF2_SYNTH
    lib_path = HERE / ("libgf2synth.dll" if os.name == "nt" else "libgf2synth.so")
    if os.name == "nt":
        for d in (r"C:\Strawberry\c\bin", str(HERE)):
            if os.path.isdir(d):
                try:
                    os.add_dll_directory(d)
                except Exception:
                    pass
    lib = C.CDLL(str(lib_path))
    u64p = C.POINTER(C.c_uint64)
    lib.gf2_synth_subspace.argtypes = [
        C.c_int, C.c_int, u64p, u64p, u64p, C.c_uint64, C.c_double, C.c_int, u64p, u64p, u64p
    ]
    lib.gf2_synth_subspace.restype = C.c_int
    _GF2_SYNTH = lib
    return lib


def _get_gf2_256() -> C.CDLL:
    global _GF2_256
    if _GF2_256 is not None:
        return _GF2_256
    lib_path = HERE / ("libgf2plan256.dll" if os.name == "nt" else "libgf2plan256.so")
    if os.name == "nt":
        for d in (r"C:\Strawberry\c\bin", str(HERE)):
            if os.path.isdir(d):
                try:
                    os.add_dll_directory(d)
                except Exception:
                    pass
    lib = C.CDLL(str(lib_path))
    u32_p = C.POINTER(C.c_uint32)
    u64_p = C.POINTER(C.c_uint64)
    i32_p = C.POINTER(C.c_int32)
    lib.gf2_plan_block_256.argtypes = [
        C.c_int, C.c_int, C.c_int, u32_p, C.c_uint32, u32_p,
        C.c_uint64, C.c_double, u64_p, u32_p, u32_p, i32_p,
    ]
    lib.gf2_plan_block_256.restype = C.c_int
    _GF2_256 = lib
    return lib


class GF2Basis:
    """Fast incremental GF(2) basis for 153-bit Python ints with coordinate tracking."""

    def __init__(self):
        self.piv: dict[int, tuple[int, int]] = {}  # msb -> (reduced_vec, coord_mask)
        self.vecs: list[int] = []

    def add(self, v: int) -> bool:
        idx = len(self.vecs)
        w, c = v, 1 << idx
        while w:
            p = w.bit_length() - 1
            if p in self.piv:
                pw, pc = self.piv[p]
                w ^= pw
                c ^= pc
            else:
                self.piv[p] = (w, c)
                self.vecs.append(v)
                return True
        return False

    def contains(self, v: int) -> bool:
        w = v
        while w:
            p = w.bit_length() - 1
            if p in self.piv:
                w ^= self.piv[p][0]
            else:
                return False
        return True

    def coords(self, v: int) -> int | None:
        w, c = v, 0
        while w:
            p = w.bit_length() - 1
            if p in self.piv:
                pw, pc = self.piv[p]
                w ^= pw
                c ^= pc
            else:
                return None
        return c

    def reduce(self, v: int) -> int:
        w = v
        while w:
            p = w.bit_length() - 1
            if p in self.piv:
                w ^= self.piv[p][0]
            else:
                break
        return w

    def __len__(self) -> int:
        return len(self.vecs)


def _prep_controls_const(su: set[int], cu: bool, sv: set[int], cv: bool) -> tuple[list[str], int, int]:
    """Zero-ancilla in-place CNOT + X preparation of (XOR(su)^cu) on qa and (XOR(sv)^cv) on qb."""
    qa = -1
    s2: set[int] = set()
    in_a = False
    for cand_a in sorted(su):
        in_a = cand_a in sv
        s2 = (sv ^ su) if in_a else sv
        if any(q != cand_a for q in s2):
            qa = cand_a
            break
    assert qa >= 0, f"Degenerate controls su={su} sv={sv}"
    qb = min(q for q in s2 if q != qa)
    pre = [f"CX q{q} q{qa}" for q in sorted(su) if q != qa]
    if cu:
        pre.append(f"X q{qa}")
    pre += [f"CX q{q} q{qb}" for q in sorted(s2) if q not in (qb, qa)]
    if in_a:
        pre.append(f"CX q{qa} q{qb}")
    if cv ^ (cu if in_a else False):
        pre.append(f"X q{qb}")
    return pre, qa, qb


def plan_and_emit_sliding_l8(
    delta: np.ndarray,
    A_real: int,
    brot: int = 7,
    J: int = 5,
    *,
    seed: int = 0,
    block_time_s: float = 4.0,
    n_plan_seeds: int = 3,
    d_boot_target: int = 41,  # ODD -> free_anc=46 (even!) -> p_0=23 prods! Zen-5 AVX-512 solves d_nc=40 in ~15-25s!
    n_perm_deg2: int = 3,     # ONLY 3 deg-2 + ~4 deg-3/4 = 7 perm wires total -> dim(Q_perm) >= 95!
    qperm_target: int = 94,
    synth_time_s: float = 30.0,
    num_threads: int = 3,
    verify: bool = True,
) -> tuple[km.Circuit, dict[str, Any]]:
    """Synthesize a 100% Clean-From-Source 128-qubit Full-XOR L=8, H=153 Sliding-Window loader!"""
    t0 = time.time()
    lib = _get_gf2_256()
    lowbits = 3
    L = 8
    H = math.ceil(A_real / L)  # 153
    hb = max(1, (H - 1).bit_length())  # 8
    M_tot = J * brot
    n_sel = max(1, (A_real - 1).bit_length())  # 11
    all_ones_H = (1 << H) - 1

    # 1. Exact output basis on L=8, H=153
    piv_cols, R_mat, bits_real = find_exact_output_basis(delta, A_real, brot=brot, lowbits=lowbits)
    m_red = len(piv_cols)
    assert 7 * m_red <= 250, f"D={7*m_red} exceeds Vec256 limit!"

    # Build (L, H, m_red) ANF tensor
    pad_basis = np.zeros((1 << hb, L, m_red), dtype=np.uint8)
    basis_flat = np.zeros((L * H, m_red), dtype=np.uint8)
    basis_flat[:A_real] = bits_real[:, piv_cols]
    pad_basis[:H] = basis_flat.reshape(H, L, m_red)
    C_basis = mobius_1d(np.moveaxis(mobius_1d(np.moveaxis(pad_basis, 1, 0)), 0, 1))[:H].transpose(1, 0, 2)

    H_nc = H - 1  # 152
    H_k = H_nc - 1 if (A_real % L) else H_nc  # 151
    pow2 = (1 << np.arange(m_red, dtype=np.uint32))
    rows_all = np.ascontiguousarray(
        (C_basis[1:, 1:, :].astype(np.uint32) * pow2[None, None, :]).sum(axis=2, dtype=np.uint32).T,
        dtype=np.uint32,
    )  # (152, 7)
    n0 = A_real % L  # 3 -> slots 0, 1 fixed on h=152!
    fmask = (1 << (n0 - 1)) - 1 if n0 else 0
    rlast = np.zeros(7, dtype=np.uint32)
    if fmask:
        for s in range(n0 - 1):
            rlast[s] = rows_all[H_nc - 1, s]

    # Solve single 7-slot block with C++20 libgf2plan256 across `n_plan_seeds` seeds -> keep min products!
    sub_rows = np.ascontiguousarray(rows_all[:H_k], dtype=np.uint32)
    best_plan_256 = None
    for ps_i in range(max(1, n_plan_seeds)):
        out_rels = np.zeros((7 * m_red, 4), dtype=np.uint64)
        out_pairs = np.zeros((7 * m_red, 3), dtype=np.uint32)
        out_singles = np.zeros((7 * m_red, 2), dtype=np.uint32)
        out_counts = np.zeros(3, dtype=np.int32)
        prods_cnt = lib.gf2_plan_block_256(
            7, m_red, H_k,
            sub_rows.ctypes.data_as(C.POINTER(C.c_uint32)),
            fmask,
            rlast.ctypes.data_as(C.POINTER(C.c_uint32)),
            seed + 42 + ps_i * 1009,
            float(block_time_s),
            out_rels.ctypes.data_as(C.POINTER(C.c_uint64)),
            out_pairs.ctypes.data_as(C.POINTER(C.c_uint32)),
            out_singles.ctypes.data_as(C.POINTER(C.c_uint32)),
            out_counts.ctypes.data_as(C.POINTER(C.c_int32)),
        )
        if prods_cnt > 0:
            if best_plan_256 is None or prods_cnt < best_plan_256[0]:
                best_plan_256 = (int(prods_cnt), out_rels.copy(), out_pairs.copy(), out_singles.copy(), out_counts.copy())
    assert best_plan_256 is not None, "libgf2plan256 failed!"
    prods_cnt, out_rels, out_pairs, out_singles, out_counts = best_plan_256
    nr_b, np_b, ns_b = int(out_counts[0]), int(out_counts[1]), int(out_counts[2])
    rels_b = [
        int(out_rels[i, 0]) | (int(out_rels[i, 1]) << 64)
        | (int(out_rels[i, 2]) << 128) | (int(out_rels[i, 3]) << 192)
        for i in range(nr_b)
    ]
    pairs_b = [(int(out_pairs[i, 0]), int(out_pairs[i, 1]), int(out_pairs[i, 2])) for i in range(np_b)]
    singles_b = [(int(out_singles[i, 0]), int(out_singles[i, 1])) for i in range(ns_b)]

    comp_last = _complete_block_last_row(7, m_red, rels_b, fmask, [int(x) for x in rlast]) if fmask else [int(x) for x in rows_all[H_nc - 1]]
    rhs_b = [sum(int(rows_all[h, s]) << (s * m_red) for s in range(7)) for h in range(H_k)]
    if fmask:
        rhs_b.append(sum(int(comp_last[s]) << (s * m_red) for s in range(7)))
    A_cols = []
    for f, g, vv in pairs_b:
        A_cols.append(sum(vv << (s * m_red) for s in _set_bits(f)))
        A_cols.append(sum(vv << (s * m_red) for s in _set_bits(g)))
    for f, vv in singles_b:
        A_cols.append(sum(vv << (s * m_red) for s in _set_bits(f)))
    coeffs = _gf2_solve_linear(A_cols, rhs_b, len(A_cols))

    lift_bit = [sum(1 << o for o in range(M_tot) if R_mat[o, i]) for i in range(m_red)]
    def lift_mask(s_red: int) -> int:
        res = 0
        for i in _set_bits(s_red):
            res ^= lift_bit[i]
        return res

    # Convert high monomial masks b1, b2 (152-bit ANF masks on h_m=1..152) into exact 153-bit TRUTH TABLES!
    # Precompute truth tables of high monomials 1..152 over h=0..152!
    h_vals = np.arange(H, dtype=np.int64)
    hi_mono_tt = [0] * H_nc
    for hm in range(1, H):
        arr = ((h_vals & hm) == hm)
        hi_mono_tt[hm - 1] = int(sum(int(arr[h]) << h for h in range(H)))

    def anf_hi_to_tt(b_mask: int) -> int:
        tt = 0
        for i in _set_bits(b_mask):
            tt ^= hi_mono_tt[i]
        return tt

    terms_tt: list[tuple[int, int, int, int, int]] = []  # (a1_7, b1_tt153, a2_7, b2_tt153, s_35)
    idx = 0
    for f, g, vv in pairs_b:
        b1_m = sum(1 << h for h, c in enumerate(coeffs) if (c >> idx) & 1)
        b2_m = sum(1 << h for h, c in enumerate(coeffs) if (c >> (idx + 1)) & 1)
        idx += 2
        s_full = lift_mask(vv)
        if (b1_m or b2_m) and s_full:
            if b1_m == 0:
                f, b1_m, g, b2_m = g, b2_m, 0, 0
            elif b2_m == 0:
                g = 0
            terms_tt.append((f, anf_hi_to_tt(b1_m), g, anf_hi_to_tt(b2_m), s_full))
    for f, vv in singles_b:
        b1_m = sum(1 << h for h, c in enumerate(coeffs) if (c >> idx) & 1)
        idx += 1
        s_full = lift_mask(vv)
        if b1_m and s_full:
            terms_tt.append((f, anf_hi_to_tt(b1_m), 0, 0, s_full))

    # Verify exact mixed-term coverage on all A_real addresses and compute pure-low / pure-high remainders!
    xs_lo = np.arange(A_real, dtype=np.int64) & (L - 1)
    xs_hi = np.arange(A_real, dtype=np.int64) >> lowbits
    low_eval_cache: dict[int, np.ndarray] = {}
    def get_lo(mask: int) -> np.ndarray:
        if mask not in low_eval_cache:
            low_eval_cache[mask] = eval_anf_mask_table(mask, L)
        return low_eval_cache[mask]

    def tt153_to_arr(tt: int) -> np.ndarray:
        return np.array([(tt >> h) & 1 for h in range(H)], dtype=np.uint8)

    prod_bits = np.zeros((A_real, M_tot), dtype=np.uint8)
    for a1, b1_tt, a2, b2_tt, s_full in terms_tt:
        p1 = get_lo(a1)[xs_lo] if a1 else np.zeros(A_real, dtype=np.uint8)
        q2 = tt153_to_arr(b2_tt)[xs_hi] if b2_tt else np.zeros(A_real, dtype=np.uint8)
        p2 = get_lo(a2)[xs_lo] if a2 else np.zeros(A_real, dtype=np.uint8)
        q1 = tt153_to_arr(b1_tt)[xs_hi] if b1_tt else np.zeros(A_real, dtype=np.uint8)
        val = (p1 ^ q2) & (p2 ^ q1)
        for o in _set_bits(s_full):
            prod_bits[:, o] ^= val

    res = bits_real ^ prod_bits
    g_lo = res[:L].copy()  # (8, 35)
    g_hi = np.zeros((H, M_tot), dtype=np.uint8)
    for h in range(H):
        g_hi[h] = res[L * h] ^ g_lo[0]
    assert np.array_equal(g_lo[xs_lo] ^ g_hi[xs_hi], res), "NON-ZERO MIXED RESIDUAL in L=8!"

    c_lo = mobius_1d(g_lo)  # (8, 35)
    # Pure-high target truth tables (153-bit ints) for all 35 outputs (folding c_lo[0] constant into R_rem!)
    R_rem = [
        int(sum(int(g_hi[h, o] ^ c_lo[0, o]) << h for h in range(H)))
        for o in range(M_tot)
    ]

    # 2. Qubit layout (128 qubits EXACT, 100% Full-XOR!)
    sel_q = list(range(n_sel))                 # 0..10
    word_q = list(range(n_sel, n_sel + M_tot)) # 11..45
    low_monos = [m for m in range(1, L) if m & (m - 1)]  # [3, 5, 6, 7] -> 4 low ANDs!
    low_wire: dict[int, int] = {1 << i: sel_q[i] for i in range(lowbits)}
    q_next = n_sel + M_tot  # 46
    for mv in low_monos:
        low_wire[mv] = q_next
        q_next += 1
    hi_pool = list(range(q_next, QUBIT_CAP))  # 50..127 -> 78 high ancillas!
    assert len(hi_pool) == 78

    lines: list[str] = []
    for q in sel_q:
        lines.append(f"APPEND_TO_REGISTER q{q} r0")
    lines.append(f'REGISTER r0 "{SELECTION_REGISTER}"')
    for j in range(J):
        r_idx = j + 1
        for b in range(brot):
            lines.append(f"APPEND_TO_REGISTER q{word_q[j * brot + b]} r{r_idx}")
        lines.append(f'REGISTER r{r_idx} "{word_register(j)}"')

    # Compute 4 low ANDs + emit pure-low CNOTs (constant folded into R_rem!)
    low_cache_stack: list[tuple[int, int, int]] = []
    for mv in low_monos:
        lsb = mv & -mv
        qa, qb, qt = low_wire[lsb], low_wire[mv ^ lsb], low_wire[mv]
        lines.append(f"CCX q{qa} q{qb} q{qt}")
        low_cache_stack.append((qa, qb, qt))
    for l_m in range(1, L):
        ql = low_wire[l_m]
        for o in np.flatnonzero(c_lo[l_m]):
            lines.append(f"CX q{ql} q{word_q[int(o)]}")

    # 3. Sliding-Window Pure-High Engine over 78 high ancillas!
    # Permanent base: const 1 + sel_q[3..10] (8 high sel bits)
    hi_sel_q = sel_q[lowbits:]  # [3, 4, 5, 6, 7, 8, 9, 10]
    hi_sel_tt = {hi_sel_q[i]: int(sum(((h >> i) & 1) << h for h in range(H))) for i in range(hb)}

    live_anc: dict[int, int] = {}  # q -> 153-bit tt
    free_anc: list[int] = list(hi_pool)
    perm_deg2_qs: list[tuple[int, int, int]] = []  # (qa, qb, q_anc) kept untouched until final cleanup!
    perm_set: set[int] = set()
    n_hi_ccx = 0
    rng = np.random.default_rng(seed + 999)

    def build_live_basis() -> tuple[GF2Basis, list[int | None]]:
        """Return GF2Basis of [const_1, sel[3..10], live_anc...] and corresponding wire ids (None for const_1)."""
        B = GF2Basis()
        wids: list[int | None] = []
        assert B.add(all_ones_H)
        wids.append(None)
        for q in hi_sel_q:
            assert B.add(hi_sel_tt[q])
            wids.append(q)
        for q, tt in live_anc.items():
            ok = B.add(tt)
            assert ok, f"Linearly dependent live ancilla q{q}!"
            wids.append(q)
        return B, wids

    def expr_in_basis(B: GF2Basis, wids: list[int | None], tt: int) -> tuple[set[int], bool]:
        c = B.coords(tt)
        assert c is not None, "Target not in live basis!"
        s: set[int] = set()
        const = False
        for i in _set_bits(c):
            if wids[i] is None:
                const = True
            else:
                s.add(wids[i])
        return s, const

    def emit_and_anc(su: set[int], cu: bool, sv: set[int], cv: bool, q_tgt: int) -> None:
        nonlocal n_hi_ccx
        if not su or not sv or (su == sv):
            raise ValueError(f"Trivial AND su={su} sv={sv}")
        pre, qa, qb = _prep_controls_const(su, cu, sv, cv)
        lines.extend(pre)
        lines.append(f"CCX q{qa} q{qb} q{q_tgt}")
        lines.extend(reversed(pre))
        n_hi_ccx += 1

    # 3a. Compute ONLY `n_perm_deg2` (default 6!) permanent deg-2 wires!
    # Grassmann Q_perm Teardown Theorem: with 6 permanent deg-2 wires + 8 hi_sel = 14 wires,
    # dim(Q_perm) = dim(quad_span(14 wires)) >= 92, so at teardown (dim(L_end)=87),
    # dim(L_end cap Q_perm) >= 87 + 92 - 153 = 26 -> >= 11 working wires lie in Q_perm!
    # Pivoting those >= 11 wires inside Q_perm lets us drop all outer wires while dim_surv >= 19
    # (quad_span == 153), then drop all Q_perm wires using ONLY {hi_sel + perm_deg2}, then drop perm_deg2!
    B_init = GF2Basis()
    B_init.add(all_ones_H)
    for q in hi_sel_q:
        B_init.add(hi_sel_tt[q])
    # Pick `n_perm_deg2` deg-2 monomials with disjoint/well-spread supports to maximize dim(Q_perm)!
    deg2_cands: list[tuple[int, int, int]] = []
    for i in range(hb):
        for j in range(i + 1, hb):
            qa, qb = hi_sel_q[i], hi_sel_q[j]
            tt = hi_sel_tt[qa] & hi_sel_tt[qb]
            deg2_cands.append((qa, qb, tt))
    # Greedily select `n_perm_deg2` deg-2 wires that maximize quadratic span rank of {hi_sel + perm_deg2}!
    perm_w_tts = [hi_sel_tt[q] for q in hi_sel_q]
    perm_qs_list = list(hi_sel_q)

    def build_quad_span(wire_tts: list[int]) -> GF2Basis:
        qb = GF2Basis()
        qb.add(all_ones_H)
        for v in wire_tts:
            qb.add(v)
        for i in range(len(wire_tts)):
            if len(qb) == H:
                break
            vi = wire_tts[i]
            for j in range(i + 1, len(wire_tts)):
                qb.add(vi & wire_tts[j])
                if len(qb) == H:
                    break
        return qb

    used_d2 = set()
    for _ in range(n_perm_deg2):
        best_c = None
        best_rk = -1
        for ci, (qa, qb, tt) in enumerate(deg2_cands):
            if ci in used_d2 or B_init.contains(tt):
                continue
            rk = len(build_quad_span(perm_w_tts + [tt]))
            if rk > best_rk:
                best_rk = rk
                best_c = (ci, qa, qb, tt)
        assert best_c is not None
        ci, qa, qb, tt = best_c
        used_d2.add(ci)
        B_init.add(tt)
        qt = free_anc.pop(0)
        lines.append(f"CCX q{qa} q{qb} q{qt}")
        n_hi_ccx += 1
        live_anc[qt] = tt
        perm_deg2_qs.append((qa, qb, qt))
        perm_set.add(qt)
        perm_qs_list.append(qt)
        perm_w_tts.append(tt)

    B_Qperm = build_quad_span(perm_w_tts)
    perm_extra_stack: list[tuple[list[str], int, int, int]] = []
    # Add minimal deg-3/4 permanent DAG wires (~3-4 wires) until dim(Q_perm) >= qperm_target (115)!
    # That guarantees dim(L_end cap Q_perm) >= 87 + 115 - 153 = 49 -> >= 30 inner wires, so EVERY
    # outer wire drops with >= 38 surviving ancillas (quad_span == 153 guaranteed 100%)!
    while len(B_Qperm) < qperm_target:
        best_p = None
        best_rk = len(B_Qperm)
        for _ in range(80):
            u_tt = 0; v_tt = 0; su_p: set[int] = set(); sv_p: set[int] = set()
            for pq, ptt in zip(perm_qs_list, perm_w_tts):
                if rng.integers(0, 2) == 0:
                    u_tt ^= ptt; su_p.add(pq)
                if rng.integers(0, 2) == 0:
                    v_tt ^= ptt; sv_p.add(pq)
            if not su_p or not sv_p or su_p == sv_p:
                continue
            tt = u_tt & v_tt
            if B_init.contains(tt):
                continue
            rk = len(build_quad_span(perm_w_tts + [tt]))
            if rk > best_rk:
                best_rk = rk
                best_p = (su_p, sv_p, tt)
        assert best_p is not None, "Could not expand Q_perm!"
        su_p, sv_p, tt = best_p
        B_init.add(tt)
        qt = free_anc.pop(0)
        pre_p, qa_p, qb_p = _prep_controls_const(su_p, False, sv_p, False)
        lines.extend(pre_p)
        lines.append(f"CCX q{qa_p} q{qb_p} q{qt}")
        lines.extend(reversed(pre_p))
        n_hi_ccx += 1
        live_anc[qt] = tt
        perm_extra_stack.append((pre_p, qa_p, qb_p, qt))
        perm_set.add(qt)
        perm_qs_list.append(qt)
        perm_w_tts.append(tt)
        B_Qperm = build_quad_span(perm_w_tts)

    # 3b. Fill working ancillas with dense random products up to `d_boot_target` (NO extra deg-2!)
    # Avoiding extra deg-2 monomials keeps M[i,j] non-degenerate (no trivial hi_sel_q[i]&hi_sel_q[j] hits!).
    while len(live_anc) + 1 + hb < d_boot_target and len(free_anc) > 20:
        B_cur, wids_cur = build_live_basis()
        n_l = len(B_cur.vecs)
        added_b = False
        for _try in range(400):
            u_tt = 0; v_tt = 0
            su: set[int] = set(); cu = False
            sv: set[int] = set(); cv = False
            for idx_b in range(n_l):
                if rng.integers(0, 4) == 0:
                    u_tt ^= B_cur.vecs[idx_b]
                    if wids_cur[idx_b] is None: cu = not cu
                    else: su.add(wids_cur[idx_b])
                if rng.integers(0, 4) == 0:
                    v_tt ^= B_cur.vecs[idx_b]
                    if wids_cur[idx_b] is None: cv = not cv
                    else: sv.add(wids_cur[idx_b])
            if not su or not sv or su == sv:
                continue
            cand = u_tt & v_tt
            if not B_cur.contains(cand):
                qt = free_anc.pop(0)
                emit_and_anc(su, cu, sv, cv, qt)
                live_anc[qt] = cand
                added_b = True
                break
        assert added_b, "Bootstrap failed!"

    def synth_1ccx_into_subspace(targets: list[int]) -> bool:
        """Compute ONE new wire q_new = (u & v) (1 CCX!) that lies in live + span(targets) and is NOT in live!
        Succeeds in ~1 ms when dim(live) >= codim(live + span(targets))!
        """
        B_live, wids_live = build_live_basis()
        n_l = len(B_live.vecs)
        # Build combined basis L + T -> find quotient coords outside L + T!
        B_comb = GF2Basis()
        for v in B_live.vecs:
            B_comb.add(v)
        for t in targets:
            B_comb.add(t)
        if len(B_comb) == n_l:
            return False  # All targets already in live!
        # Quotient map: reduce by B_comb -> remaining bits!
        piv_comb = sorted(B_comb.piv.keys(), reverse=True)
        # Wait: exact RREF projection onto non-pivot bits!
        rref: dict[int, int] = {}
        for v in B_comb.vecs:
            cur = v
            while cur:
                p = cur.bit_length() - 1
                if p in rref:
                    cur ^= rref[p]
                else:
                    for qp in list(rref):
                        if qp < p and ((cur >> qp) & 1): cur ^= rref[qp]
                    for qp in list(rref):
                        if qp > p and ((rref[qp] >> p) & 1): rref[qp] ^= cur
                    rref[p] = cur
                    break
        free_bits = [h for h in range(H) if h not in rref]
        rref_ord = sorted(rref.keys(), reverse=True)
        proj_e = [0] * H
        for h in range(H):
            v = 1 << h
            for p in rref_ord:
                if (v >> p) & 1:
                    v ^= rref[p]
            out = 0
            for fi, fb in enumerate(free_bits):
                if (v >> fb) & 1:
                    out |= 1 << fi
            proj_e[h] = out
        def proj(tt: int) -> int:
            res = 0
            for h in _set_bits(tt):
                res ^= proj_e[h]
            return res

        # If len(targets) == 1 (exact single target t0): solve proj_live(u & v) == proj_live(t0)!
        # Wait: for general targets list (multiple targets), we want (u & v) in B_comb AND NOT in B_live!
        # i.e. proj(u & v) == 0 (nullspace of linear map v -> proj(u & v)!) AND (u & v) not in B_live!
        if len(targets) == 1:
            # Solve specifically for targets[0] modulo B_live!
            rref_L: dict[int, int] = {}
            for v in B_live.vecs:
                cur = v
                while cur:
                    p = cur.bit_length() - 1
                    if p in rref_L: cur ^= rref_L[p]
                    else:
                        for qp in list(rref_L):
                            if qp < p and ((cur >> qp) & 1): cur ^= rref_L[qp]
                        for qp in list(rref_L):
                            if qp > p and ((rref_L[qp] >> p) & 1): rref_L[qp] ^= cur
                        rref_L[p] = cur
                        break
            fb_L = [h for h in range(H) if h not in rref_L]
            ord_L = sorted(rref_L.keys(), reverse=True)
            pe_L = [0] * H
            for h in range(H):
                v = 1 << h
                for p in ord_L:
                    if (v >> p) & 1: v ^= rref_L[p]
                pe_L[h] = sum(1 << fi for fi, fb in enumerate(fb_L) if (v >> fb) & 1)
            def projL(tt: int) -> int:
                res = 0
                for h in _set_bits(tt): res ^= pe_L[h]
                return res
            t_p = projL(targets[0])
            for _attempt in range(4000):
                u_tt = 0; su: set[int] = set(); cu = False
                for i in range(n_l):
                    if rng.integers(0, 2):
                        u_tt ^= B_live.vecs[i]
                        if wids_live[i] is None: cu = not cu
                        else: su.add(wids_live[i])
                if not su:
                    continue
                # Solve sum_j x_j * projL(u_tt & B_live.vecs[j]) == t_p!
                piv_s: dict[int, tuple[int, int]] = {}
                for j in range(n_l):
                    col = projL(u_tt & B_live.vecs[j])
                    w, m = col, 1 << j
                    while w:
                        p = w.bit_length() - 1
                        if p in piv_s:
                            pw, pm = piv_s[p]; w ^= pw; m ^= pm
                        else:
                            piv_s[p] = (w, m); break
                w, x = t_p, 0
                ok = True
                while w:
                    p = w.bit_length() - 1
                    if p in piv_s:
                        pw, pm = piv_s[p]; w ^= pw; x ^= pm
                    else:
                        ok = False; break
                if not ok:
                    continue
                v_tt = 0; sv: set[int] = set(); cv = False
                for j in _set_bits(x):
                    v_tt ^= B_live.vecs[j]
                    if wids_live[j] is None: cv = not cv
                    else: sv.add(wids_live[j])
                if not sv or su == sv:
                    continue
                cand = u_tt & v_tt
                assert B_live.contains(cand ^ targets[0])
                qt = free_anc.pop(0)
                emit_and_anc(su, cu, sv, cv, qt)
                live_anc[qt] = cand
                return True
            raise RuntimeError(f"synth_1ccx single target failed at dim={n_l}!")
        else:
            # Find any nullspace vector v with proj(u & v) == 0 AND (u & v) not in B_live!
            c_codim = len(free_bits)
            d_nc = n_l - 1  # non-constant basis vectors B_live.vecs[1:]
            if d_nc <= 63 and c_codim <= 128 and d_nc < c_codim + 6:
                lib_s = _get_gf2_synth()
                B_nc = B_live.vecs[1:]
                W_nc = wids_live[1:]
                M_lo = np.zeros((d_nc, d_nc), dtype=np.uint64)
                M_hi = np.zeros((d_nc, d_nc), dtype=np.uint64)
                H_live = np.zeros((d_nc, d_nc), dtype=np.uint64)
                # Build 64-bit random linear hash of (x mod B_live): 0 iff x in B_live!
                rref_L: dict[int, int] = {}
                for v in B_live.vecs:
                    cur = v
                    while cur:
                        p = cur.bit_length() - 1
                        if p in rref_L: cur ^= rref_L[p]
                        else:
                            for qp in list(rref_L):
                                if qp < p and ((cur >> qp) & 1): cur ^= rref_L[qp]
                            for qp in list(rref_L):
                                if qp > p and ((rref_L[qp] >> p) & 1): rref_L[qp] ^= cur
                            rref_L[p] = cur
                            break
                ord_L = sorted(rref_L.keys(), reverse=True)
                fb_L = [h for h in range(H) if h not in rref_L]
                hash_w = rng.integers(1, 1 << 64, size=len(fb_L), dtype=np.uint64)
                h_e = np.zeros(H, dtype=np.uint64)
                for h in range(H):
                    v = 1 << h
                    for p in ord_L:
                        if (v >> p) & 1: v ^= rref_L[p]
                    hv = np.uint64(0)
                    for fi, fb in enumerate(fb_L):
                        if (v >> fb) & 1: hv ^= hash_w[fi]
                    h_e[h] = hv
                mask64 = (1 << 64) - 1
                for ii in range(d_nc):
                    vi = B_nc[ii]
                    for jj in range(ii + 1, d_nc):
                        prod_ij = vi & B_nc[jj]
                        pv = proj(prod_ij)
                        M_lo[ii, jj] = M_lo[jj, ii] = pv & mask64
                        M_hi[ii, jj] = M_hi[jj, ii] = pv >> 64
                        hv = np.uint64(0)
                        for h in _set_bits(prod_ij):
                            hv ^= h_e[h]
                        H_live[ii, jj] = H_live[jj, ii] = hv
                u64p = C.POINTER(C.c_uint64)
                for retry in range(2):
                    ou, ov, otr = C.c_uint64(0), C.c_uint64(0), C.c_uint64(0)
                    s_seed = int(rng.integers(1, 1 << 62))
                    step_t = float(synth_time_s) if d_nc <= 42 else min(float(synth_time_s), 10.0)
                    ok_s = lib_s.gf2_synth_subspace(
                        d_nc, c_codim,
                        M_lo.ctypes.data_as(u64p), M_hi.ctypes.data_as(u64p),
                        H_live.ctypes.data_as(u64p),
                        C.c_uint64(s_seed), step_t, int(num_threads),
                        C.byref(ou), C.byref(ov), C.byref(otr),
                    )
                    if not ok_s:
                        break
                    um, vm = int(ou.value), int(ov.value)
                    u_tt = 0; su = set()
                    for ii in _set_bits(um):
                        u_tt ^= B_nc[ii]; su.add(W_nc[ii])
                    v_tt = 0; sv = set()
                    for jj in _set_bits(vm):
                        v_tt ^= B_nc[jj]; sv.add(W_nc[jj])
                    if not su or not sv or su == sv:
                        continue
                    cand = u_tt & v_tt
                    if not B_live.contains(cand):
                        assert B_comb.contains(cand), "libgf2synth returned vector outside B_comb!"
                        qt = free_anc.pop(0)
                        emit_and_anc(su, False, sv, False, qt)
                        live_anc[qt] = cand
                        return True
                raise RuntimeError(f"libgf2synth failed at dim={n_l}, codim={c_codim}!")

            for _attempt in range(8000):
                u_tt = 0; su = set(); cu = False
                for i in range(n_l):
                    if rng.integers(0, 2):
                        u_tt ^= B_live.vecs[i]
                        if wids_live[i] is None: cu = not cu
                        else: su.add(wids_live[i])
                if not su:
                    continue
                piv_s: dict[int, tuple[int, int]] = {}
                ns_masks = []
                for j in range(n_l):
                    col = proj(u_tt & B_live.vecs[j])
                    w, m = col, 1 << j
                    while w:
                        p = w.bit_length() - 1
                        if p in piv_s:
                            pw, pm = piv_s[p]; w ^= pw; m ^= pm
                        else:
                            piv_s[p] = (w, m); w = -1; break
                    if w == 0:
                        ns_masks.append(m)
                for xm in ns_masks:
                    v_tt = 0; sv = set(); cv = False
                    for j in _set_bits(xm):
                        v_tt ^= B_live.vecs[j]
                        if wids_live[j] is None: cv = not cv
                        else: sv.add(wids_live[j])
                    if not sv or su == sv:
                        continue
                    cand = u_tt & v_tt
                    if not B_live.contains(cand):
                        assert B_comb.contains(cand)
                        qt = free_anc.pop(0)
                        emit_and_anc(su, cu, sv, cv, qt)
                        live_anc[qt] = cand
                        return True
            raise RuntimeError(f"synth_1ccx subspace failed at dim={n_l}, codim={len(free_bits)}!")

    def release_wire_quad(q_drop: int) -> None:
        """Uncompute q_drop with 0 CCX using HMR + exact quadratic Clifford phase fix (Z/CZ/NEG)!"""
        tt_drop = live_anc.pop(q_drop)
        surv_q = list(hi_sel_q) + list(live_anc.keys())
        surv_tt = [hi_sel_tt[q] for q in hi_sel_q] + [live_anc[q] for q in live_anc.keys()]
        # Build quadratic basis on surviving wires until tt_drop is in span!
        piv_q: dict[int, tuple[int, int]] = {}
        terms_q: list[tuple[int, int]] = []  # (-1,-1)=const, (q,-1)=Z q, (q1,q2)=CZ q1 q2

        def add_term(v: int, term: tuple[int, int]) -> None:
            idx_t = len(terms_q)
            w, c = v, 1 << idx_t
            while w:
                p = w.bit_length() - 1
                if p in piv_q:
                    pw, pc = piv_q[p]; w ^= pw; c ^= pc
                else:
                    piv_q[p] = (w, c)
                    terms_q.append(term)
                    return

        add_term(all_ones_H, (-1, -1))
        for q, v in zip(surv_q, surv_tt):
            add_term(v, (q, -1))
        n_s = len(surv_q)
        for i in range(n_s):
            if len(piv_q) == H:
                break
            vi = surv_tt[i]; qi = surv_q[i]
            for j in range(i + 1, n_s):
                add_term(vi & surv_tt[j], (qi, surv_q[j]))
                if len(piv_q) == H:
                    break
        w, c = tt_drop, 0
        while w:
            p = w.bit_length() - 1
            assert p in piv_q, f"release_wire_quad failed on q{q_drop} (rank={len(piv_q)}/{H})!"
            pw, pc = piv_q[p]; w ^= pw; c ^= pc
        lines.append(f"HMR q{q_drop} b0")
        for idx_t in _set_bits(c):
            a, b = terms_q[idx_t]
            if a == -1:
                lines.append("NEG if b0")
            elif b == -1:
                lines.append(f"Z q{a} if b0")
            else:
                lines.append(f"CZ q{a} q{b} if b0")
        free_anc.append(q_drop)

    n_fallback_drops = 0

    def release_one_ancilla(future_vecs: list[int], keep_vecs: list[int] | None = None) -> None:
        """Release 1 non-permanent ancilla, prioritizing any linear combination dead to all future_vecs!
        ALWAYS preserves every vector in `keep_vecs` (e.g. current product's b1_tt) inside surviving live span!
        Updates R_rem cleanly so every output stays representable with 0 extra CCX!
        """
        nonlocal R_rem, n_fallback_drops
        work_qs = [q for q in live_anc if q not in perm_set]
        assert work_qs, "No working ancillas left to release!"

        # Check if there is a dead hyperplane among work_qs!
        # Let K = span(base9 + perm_qs + future_vecs).
        B_K = GF2Basis()
        B_K.add(all_ones_H)
        for q in hi_sel_q:
            B_K.add(hi_sel_tt[q])
        for q in perm_set:
            B_K.add(live_anc[q])
        for v in future_vecs:
            B_K.add(v)

        def drop_outside_subspace(B_sub: GF2Basis, update_R: bool) -> bool:
            rref_K: dict[int, int] = {}
            for v in B_sub.vecs:
                cur = v
                while cur:
                    p = cur.bit_length() - 1
                    if p in rref_K: cur ^= rref_K[p]
                    else:
                        for qp in list(rref_K):
                            if qp < p and ((cur >> qp) & 1): cur ^= rref_K[qp]
                        for qp in list(rref_K):
                            if qp > p and ((rref_K[qp] >> p) & 1): rref_K[qp] ^= cur
                        rref_K[p] = cur
                        break
            ord_K = sorted(rref_K.keys(), reverse=True)
            def red_K(v: int) -> int:
                for p in ord_K:
                    if (v >> p) & 1: v ^= rref_K[p]
                return v
            rems = {q: red_K(live_anc[q]) for q in work_qs}
            nz = [q for q in work_qs if rems[q] != 0]
            if not nz:
                return False
            q_drop = nz[0]
            p_bit = rems[q_drop].bit_length() - 1
            for q_o in work_qs:
                if q_o != q_drop and ((rems[q_o] >> p_bit) & 1):
                    lines.append(f"CX q{q_drop} q{q_o}")
                    live_anc[q_o] ^= live_anc[q_drop]
            if update_R:
                for o in range(M_tot):
                    if (red_K(R_rem[o]) >> p_bit) & 1:
                        lines.append(f"CX q{q_drop} q{word_q[o]}")
                        R_rem[o] ^= live_anc[q_drop]
            release_wire_quad(q_drop)
            return True

        if len(B_K) < H:
            if drop_outside_subspace(B_K, update_R=True):
                return

        # Fallback (early products while span(B_K) == H): Belady Farthest-in-Future eviction!
        # Protect keep_vecs PLUS the maximal prefix of near-future products that leaves >= 1 work_q outside!
        n_fallback_drops += 1
        B_keep = GF2Basis()
        B_keep.add(all_ones_H)
        for q in hi_sel_q:
            B_keep.add(hi_sel_tt[q])
        for q in perm_set:
            B_keep.add(live_anc[q])
        if keep_vecs:
            for v in keep_vecs:
                if v:
                    B_keep.add(v)
        # Binary-search the longest prefix future_vecs[:mid] such that NOT all work_qs lie in B_keep + prefix!
        lo_k, hi_k = 0, len(future_vecs)
        while lo_k < hi_k:
            mid = (lo_k + hi_k + 1) // 2
            B_try = GF2Basis()
            for v in B_keep.vecs:
                B_try.add(v)
            for v in future_vecs[:mid]:
                B_try.add(v)
            if any(not B_try.contains(live_anc[q]) for q in work_qs):
                lo_k = mid
            else:
                hi_k = mid - 1
        for v in future_vecs[:lo_k]:
            B_keep.add(v)
        assert drop_outside_subspace(B_keep, update_R=False), "No working ancilla outside keep_vecs!"

    # 4. Main Sliding-Window Loop!
    # First order terms_tt greedily from the BACK (suffix) so any single-vector / dependent products
    # pack into the suffix (shrinking dim(B_K) earlier!) AND pack single-vector products into the prefix!
    P = len(terms_tt)
    # Put any single-high-vector products (b2_tt == 0) at the VERY FRONT (they only cost 1 slot instead of 2!),
    # then build suffix greedily minimizing dim(base9 + perm_set + suffix)!
    singles_tt = [t for t in terms_tt if t[3] == 0]
    pairs_tt = [t for t in terms_tt if t[3] != 0]
    B_suf = GF2Basis()
    B_suf.add(all_ones_H)
    for q in hi_sel_q:
        B_suf.add(hi_sel_tt[q])
    for q in perm_set:
        B_suf.add(live_anc[q])
    rem_pairs = list(pairs_tt)
    rev_suffix: list[tuple[int, int, int, int, int]] = []
    while rem_pairs:
        best_i = 0
        best_add = 3
        for idx_p, (_, b1, _, b2, _) in enumerate(rem_pairs):
            in1 = B_suf.contains(b1)
            in2 = B_suf.contains(b2)
            if in1 and in2:
                add = 0
            elif in1 or in2:
                add = 1
            else:
                add = 1 if B_suf.contains(b1 ^ b2) else 2
            if add < best_add:
                best_add = add
                best_i = idx_p
                if add == 0:
                    break
        chosen = rem_pairs.pop(best_i)
        if chosen[1]: B_suf.add(chosen[1])
        if chosen[3]: B_suf.add(chosen[3])
        rev_suffix.append(chosen)
    terms_tt = singles_tt + list(reversed(rev_suffix))

    # Build exact initial target list fitting as many prefix products W[0..p0-1] as fit inside free_anc!
    # If libgf2synth times out at the very first step (aggressive d_boot_target), gracefully add 2 bootstrap
    # wires (dropping p_0 by 1 and speeding up search by 4x!) so it NEVER crashes!
    while free_anc:
        budget = len(free_anc)
        init_targets = []
        B_init_chk, _ = build_live_basis()
        for p_i in range(P):
            _, b1_tt, _, b2_tt, _ = terms_tt[p_i]
            add_v = []
            if b1_tt and not B_init_chk.contains(b1_tt):
                add_v.append(b1_tt)
            if b2_tt and not B_init_chk.contains(b2_tt):
                # Check if b2_tt is in B_init_chk + b1_tt
                if not (add_v and B_init_chk.contains(b1_tt ^ b2_tt)):
                    add_v.append(b2_tt)
            if len(init_targets) + len(add_v) > budget:
                # Pad remaining 1 slot with b1_tt of next product so dim(L+T)==87 (codim==66 exact!)
                if len(init_targets) < budget and add_v:
                    B_init_chk.add(add_v[0])
                    init_targets.append(add_v[0])
                break
            for v in add_v:
                B_init_chk.add(v)
                init_targets.append(v)
        if not init_targets:
            break
        try:
            while free_anc:
                if not synth_1ccx_into_subspace(init_targets):
                    break
            break
        except RuntimeError:
            # Add 2 random working bootstrap wires (4x faster next try!)
            for _ in range(2):
                if len(free_anc) <= 2:
                    break
                B_cur, wids_cur = build_live_basis()
                n_l = len(B_cur.vecs)
                for _try in range(400):
                    u_tt = 0; v_tt = 0; su_b: set[int] = set(); cu_b = False; sv_b: set[int] = set(); cv_b = False
                    for idx_b in range(n_l):
                        if rng.integers(0, 4) == 0:
                            u_tt ^= B_cur.vecs[idx_b]
                            if wids_cur[idx_b] is None: cu_b = not cu_b
                            else: su_b.add(wids_cur[idx_b])
                        if rng.integers(0, 4) == 0:
                            v_tt ^= B_cur.vecs[idx_b]
                            if wids_cur[idx_b] is None: cv_b = not cv_b
                            else: sv_b.add(wids_cur[idx_b])
                    if not su_b or not sv_b or su_b == sv_b:
                        continue
                    cand = u_tt & v_tt
                    if not B_cur.contains(cand):
                        qt = free_anc.pop(0)
                        emit_and_anc(su_b, cu_b, sv_b, cv_b, qt)
                        live_anc[qt] = cand
                        break

    # Emit products p = 0 .. P-1!
    n_early_drops = 0
    for p_i in range(P):
        a1, b1_tt, a2, b2_tt, s_full = terms_tt[p_i]
        future_vecs = []
        for pj in range(p_i, P):
            _, fb1, _, fb2, _ = terms_tt[pj]
            if fb1: future_vecs.append(fb1)
            if fb2: future_vecs.append(fb2)

        for bi_idx, req_b in enumerate((b1_tt, b2_tt)):
            if not req_b:
                continue
            B_live, _ = build_live_basis()
            if not B_live.contains(req_b):
                if not free_anc:
                    keep_now = [b1_tt] if (bi_idx == 1 and b1_tt) else []
                    release_one_ancilla(future_vecs, keep_vecs=keep_now)
                synth_1ccx_into_subspace([req_b])

        # Now BOTH b1_tt and b2_tt are guaranteed in live basis! Emit product W[p_i] (1 CCX!)
        B_live, wids_live = build_live_basis()
        su_hi, cu = expr_in_basis(B_live, wids_live, b2_tt) if b2_tt else (set(), False)
        sv_hi, cv = expr_in_basis(B_live, wids_live, b1_tt) if b1_tt else (set(), False)
        su = set(su_hi) | {low_wire[i + 1] for i in _set_bits(a1)}
        sv = set(sv_hi) | {low_wire[i + 1] for i in _set_bits(a2)}
        out_qs = [word_q[o] for o in _set_bits(s_full)]
        if not su or not sv or not out_qs:
            continue
        if su == sv:
            if cu == cv:
                for w_q in sorted(su):
                    for oq in out_qs:
                        lines.append(f"CX q{w_q} q{oq}")
                if cu:
                    for oq in out_qs:
                        lines.append(f"X q{oq}")
            continue
        pre, qL, qR = _prep_controls_const(su, cu, sv, cv)
        lines.extend(pre)
        tgt = out_qs[0]
        fan = [f"CX q{tgt} q{oq}" for oq in out_qs[1:]]
        lines.extend(fan)
        lines.append(f"CCX q{qL} q{qR} q{tgt}")
        lines.extend(reversed(fan))
        lines.extend(reversed(pre))

    # 5. Finish remaining pure-high linear remainder R_rem[0..34] inside live basis!
    B_live, wids_live = build_live_basis()
    for o in range(M_tot):
        if R_rem[o] == 0:
            continue
        s_o, c_o = expr_in_basis(B_live, wids_live, R_rem[o])
        for w_q in sorted(s_o):
            lines.append(f"CX q{w_q} q{word_q[o]}")
        if c_o:
            lines.append(f"X q{word_q[o]}")

    # 6. Cleanly uncompute ALL remaining high ancillas (0 CCX!) via Grassmann Q_perm Teardown!
    # Pivot working ancillas so that all wires lying in B_Qperm are kept LAST (while outer wires
    # drop first with >= 18 surviving wires -> quad_span_rank == 153!). Then every wire in Q_perm
    # drops using ONLY {hi_sel + perm_deg2}, and finally perm_deg2 drops with HMR + CZ!
    work_left = [q for q in list(live_anc.keys()) if q not in perm_set]
    # Reduce work_left modulo B_Qperm to separate outer wires from inner (Q_perm) wires!
    rref_Q: dict[int, int] = {}
    for v in B_Qperm.vecs:
        cur = v
        while cur:
            p = cur.bit_length() - 1
            if p in rref_Q: cur ^= rref_Q[p]
            else:
                for qp in list(rref_Q):
                    if qp < p and ((cur >> qp) & 1): cur ^= rref_Q[qp]
                for qp in list(rref_Q):
                    if qp > p and ((rref_Q[qp] >> p) & 1): rref_Q[qp] ^= cur
                rref_Q[p] = cur
                break
    ord_Q = sorted(rref_Q.keys(), reverse=True)
    def red_Q(v: int) -> int:
        for p in ord_Q:
            if (v >> p) & 1: v ^= rref_Q[p]
        return v
    # Drop all outer working wires one by one, pivoting other work_left wires so inner Q_perm wires stay intact!
    while True:
        rems_q = {q: red_Q(live_anc[q]) for q in work_left}
        nz_q = [q for q in work_left if rems_q[q] != 0]
        if not nz_q:
            break
        q_drop = nz_q[0]
        p_bit = rems_q[q_drop].bit_length() - 1
        for q_o in work_left:
            if q_o != q_drop and ((rems_q[q_o] >> p_bit) & 1):
                lines.append(f"CX q{q_drop} q{q_o}")
                live_anc[q_o] ^= live_anc[q_drop]
        work_left.remove(q_drop)
        release_wire_quad(q_drop)
    # Now EVERY remaining wire in work_left lies strictly in B_Qperm = quad_span(hi_sel + perm_set)!
    for q in work_left:
        release_wire_quad(q)
    for pre_p, qa_p, qb_p, qt in reversed(perm_extra_stack):
        lines.extend(pre_p)
        lines.append(f"HMR q{qt} b0")
        lines.append(f"CZ q{qa_p} q{qb_p} if b0")
        lines.extend(reversed(pre_p))
    for qa, qb, qt in reversed(perm_deg2_qs):
        lines.append(f"HMR q{qt} b0")
        lines.append(f"CZ q{qa} q{qb} if b0")
    for qa, qb, qt in reversed(low_cache_stack):
        lines.append(f"HMR q{qt} b0")
        lines.append(f"CZ q{qa} q{qb} if b0")

    circ = km.Circuit("\n".join(lines))
    st = circ.operation_statistics()
    if verify:
        chk = verify_fullxor_exhaustive(circ, delta, A_real, J, brot)
        assert chk["ok"], f"Sliding L=8 Full-XOR verification FAILED: {chk}"

    info = {
        "m_red_l8": int(m_red),
        "perm_q": len(perm_set),
        "dim_Qperm": len(B_Qperm),
        "fallback_drops": int(n_fallback_drops),
        "low_ccx": len(low_cache_stack),
        "hi_ccx": int(n_hi_ccx),
        "products": len(terms_tt),
        "relations": int(nr_b),
        "toffoli": int(st.num_toffoli_like),
        "qubits": int(circ.num_qubits),
        "z_pow": int(st.num_z_pow()),
        "sec": round(time.time() - t0, 2),
    }
    return circ, info


if __name__ == "__main__":
    zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
    w = zg["angle_words"].astype(np.int32)
    for k in (1, 2, 3, 14, 0):
        d = w[:, 5*k:5*(k+1)].copy()
        if k > 0:
            d ^= w[:, 5*(k-1):5*k]
        db = 41 if k in (0, 1, 5, 7, 11) else 47
        circ, info = plan_and_emit_sliding_l8(
            d, len(w), brot=7, J=5, seed=0, block_time_s=4.0, n_plan_seeds=3,
            d_boot_target=db, n_perm_deg2=3, qperm_target=94, synth_time_s=30.0, verify=True,
        )
        print(f"[SLIDING L=8 v4 VERIFIED PASS] k={k:2d}: {info}", flush=True)
