# SPDX-License-Identifier: Apache-2.0
"""Test 2: Exact 64-Shot Native Windows Kickmix Compiler Pricing for K = 32, 48, 64.

Synthesizes REAL Q <= 128, 100% strict-XOR (Eq. 72 arbitrary-z) KMB loaders for:
  - A = 1,501 (15/95/29, H16 = 94) and A = 1,588 (24/63/24, H16 = 100)
  - K in {32, 48, 64} donor 16-row banks with exact 76 one-body exceptions (h in 0..4)
  - Both:
      (a) Zero-CCX Affine High-Mask: W[h, l] = W_base[pi_K(h), l] ^ (A * h)
      (b) Arbitrary Per-Bank Pure-High Mask: W[h, l] = W_base[pi_K(h), l] ^ C_h
  - Active mixed output ranks r in {30, 24, 20, 16} (plus r = 35 check!)

Implements THREE clean-room Apache-2.0 engines and takes the verified lowest-CCX circuit:
  1. `compile_compact_38_k32`: Exact zero-streaming 3|8 cache for K=32 (68 hi + 4 lo + W writes, Q <= 118)
  2. `compile_compact_47_k`:   Exact zero-streaming 4|7 cache for K in {32, 48, 64} (32/48/62 hi + 11 lo + W writes, Q <= 119)
  3. `compile_subalg_stream_38`: Exact subalgebra-compressed dynamic-cut 3|8 for K in {32, 48, 64}
     (and optional arbitrary pure-high C_h layer!) with Q <= 128, 0 2-ANDs!

Every emitted KMB is verified via:
  - Exhaustive bit-sliced symbolic forward + reverse + 4 arbitrary-z probes (strict-XOR!)
  - 23/23 negative mutation rejections
  - Native Windows `kickmix.Simulator` bidirectional simulation at 64 shots/address (chunk 12)
  - Official `dfthcsos.verify.heuristic_costs` projected score arithmetic.
"""
from __future__ import annotations

import ctypes as ct
import json
import os
import random
import sys
import time
from itertools import combinations
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

# Enforce strict <= 265 MB Windows working-set ceiling (well below 300 MB cap)
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1), 2**20, 265_000_000, 4)

import numpy as np

WORK_DIR = Path(__file__).resolve().parent
SOTA_DIR = WORK_DIR.parent
D103 = SOTA_DIR / "chem_v9_103_dynamic38_compiler"
D112 = SOTA_DIR / "chem_v9_112_hybrid_compiler_a1501"
VROOT = r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers"
KM_WIN = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra\_km"

for p in (KM_WIN, str(D103), VROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import compile_table as ct103
from kmb_codec import CircuitEmitter, encode_kmb, verify_kmb_full
from dfthcsos.verify import heuristic_costs

# Optional #112 plane84 DLL for even tighter 3|8 paired-plane write counts!
_PLANE112 = None
if (D112 / "planes112.dll").exists():
    _PLANE112 = ct.CDLL(str(D112 / "planes112.dll"))
    _PLANE112.plane84.argtypes = [ct.c_int] * 7 + [ct.c_void_p] * 3
    _PLANE112.plane84.restype = ct.c_int


def peak_rss_mb() -> float:
    v = (ct.c_size_t * 11)()
    assert ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), v, ct.sizeof(v))
    return v[1] / 1e6


def pi_hw(h: int, K: int) -> int:
    """Hardware-optimal K-bank donor map pi_K(h) for K in {32, 48, 64}."""
    if K == 32:
        return h & 31
    elif K == 64:
        return h & 63
    elif K == 48:
        # S_hi = h_5 & (1 ^ h_4): maps [32..47] and [96..99] to 32 + (h & 15), rest to h & 31
        if ((h >> 5) & 1) == 1 and ((h >> 4) & 1) == 0:
            return 32 + (h & 15)
        return h & 31
    else:
        raise ValueError(f"Unsupported hardware K={K}")


def make_synthetic_kbank_transition(
    A: int,
    K: int,
    r_mix: int = 30,
    pure_high_mode: str = "affine",  # "affine" or "perbank"
    seed: int = 116,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic (prev_J, next_J) batch transition with exact K-bank structure,
    exact 76 one-body exceptions (h in 0..4), active mixed rank r_mix, and affine A*h or per-bank C_h.
    """
    rng = np.random.default_rng(seed)
    H16 = (A + 15) // 16
    # Start from sign-paired 6-bit words (bit6 == bit5) if r_mix <= 30, else 7-bit
    use_7bit = r_mix > 30
    prev_J = np.zeros((A, 5), dtype=np.int64)
    next_J = np.zeros((A, 5), dtype=np.int64)

    # Exact 76 one-body words (independent per row, projecting delta onto r_mix subspace when r_mix < n_act_max)
    def rand_words(shape, full7=False):
        if full7:
            return rng.integers(0, 128, size=shape, dtype=np.int64)
        w = rng.integers(0, 64, size=shape, dtype=np.int64)
        return w | (((w >> 5) & 1) << 6)

    n_act_max = 35 if use_7bit else 30
    assert r_mix <= n_act_max
    if r_mix == n_act_max:
        prev_1b = rand_words((76, 5), full7=use_7bit)
        next_1b = rand_words((76, 5), full7=use_7bit)
        W_base_prev = rand_words((K, 16, 5), full7=use_7bit)
        W_base_next = rand_words((K, 16, 5), full7=use_7bit)
    else:
        P_mix = np.zeros((r_mix, n_act_max), dtype=np.int64)
        P_mix[:, :r_mix] = np.eye(r_mix, dtype=np.int64)
        if n_act_max > r_mix:
            P_mix[:, r_mix:] = rng.integers(0, 2, size=(r_mix, n_act_max - r_mix), dtype=np.int64)

        def make_delta_words(n_rows: int) -> np.ndarray:
            B_bits = rng.integers(0, 2, size=(n_rows, r_mix), dtype=np.int64)
            D_bits = (B_bits @ P_mix) & 1
            D_words = np.zeros((n_rows, 5), dtype=np.int64)
            nb = 7 if use_7bit else 6
            for j in range(5):
                for b in range(nb):
                    D_words[:, j] |= D_bits[:, j * nb + b] << b
                if not use_7bit:
                    D_words[:, j] |= ((D_words[:, j] >> 5) & 1) << 6
            return D_words

        prev_1b = rand_words((76, 5), full7=use_7bit)
        next_1b = prev_1b ^ make_delta_words(76)
        W_base_prev = rand_words((K, 16, 5), full7=use_7bit)
        W_base_next = W_base_prev ^ make_delta_words(K * 16).reshape(K, 16, 5)

    # Build pure-high modulation M(h): affine A*h (full 7-bit including bit6!) or arbitrary per-bank C_h
    if pure_high_mode == "affine":
        A_prev = rng.integers(0, 128, size=(7, 5), dtype=np.int64)
        A_next = rng.integers(0, 128, size=(7, 5), dtype=np.int64)
        # Keep h=4's bit6^bit5 == 0 so mixed bank h=4 has pure-high bit6^bit5 across all A!
        # (Wait: h=4 has bit2=1 only, so keep bit6==bit5 on A[2] or use sign-paired A when r_mix<=30,
        # OR even better: let A flip bit6 freely on bit 0,1,3,4,5,6 and check!)
        if not use_7bit:
            # Make A_prev[2] ^ A_next[2] have bit6 == bit5 so h=4 (which has l=0..11 one-body) has uniform b6^b5=0!
            for A_arr in (A_prev, A_next):
                A_arr[2] = (A_arr[2] & 63) | (((A_arr[2] >> 5) & 1) << 6)
        M_prev = np.zeros((H16, 5), dtype=np.int64)
        M_next = np.zeros((H16, 5), dtype=np.int64)
        for h in range(H16):
            for bit in range(7):
                if (h >> bit) & 1:
                    M_prev[h] ^= A_prev[bit]
                    M_next[h] ^= A_next[bit]
    elif pure_high_mode == "perbank":
        M_prev = rng.integers(0, 128, size=(H16, 5), dtype=np.int64)
        M_next = rng.integers(0, 128, size=(H16, 5), dtype=np.int64)
        if not use_7bit:
            M_prev[4] = (M_prev[4] & 63) | (((M_prev[4] >> 5) & 1) << 6)
            M_next[4] = (M_next[4] & 63) | (((M_next[4] >> 5) & 1) << 6)
    else:
        raise ValueError(pure_high_mode)

    for a in range(A):
        if a < 76:
            prev_J[a] = prev_1b[a]
            next_J[a] = next_1b[a]
        else:
            h, l = a // 16, a % 16
            d = pi_hw(h, K)
            prev_J[a] = W_base_prev[d, l] ^ M_prev[h]
            next_J[a] = W_base_next[d, l] ^ M_next[h]

    return prev_J, next_J


def _pad_d_active_donor(D_active: np.ndarray, K: int) -> np.ndarray:
    """Pad partial last 16-row bank (addresses A..16*H16-1) by copying Mix from an earlier bank
    sharing the exact same donor class pi_hw(h, K) (so the ragged last bank adds 0 extra bank dims!).
    """
    A, n_cols = D_active.shape
    H16 = (A + 15) // 16
    if A == H16 * 16:
        return D_active
    pad = np.zeros((H16 * 16, n_cols), dtype=np.uint8)
    pad[:A] = D_active
    h_last = H16 - 1
    d_last = pi_hw(h_last, K)
    h_ref = next(h for h in range(5, h_last) if pi_hw(h, K) == d_last)
    base_diff = pad[h_last * 16] ^ pad[h_ref * 16]
    for l in range(A - h_last * 16, 16):
        pad[h_last * 16 + l] = pad[h_ref * 16 + l] ^ base_diff
    return pad


def _best_pairs_38(D_active: np.ndarray, seed: int = 116):
    """Find minimum-CCX 3|8 paired-plane cover with strictly bounded memory (<= 30 MB).
    Uses #112 plane84 first (fast, low-RAM), then falls back to bounded #103 FWHT (dt <= 18).
    """
    A, n_cols = D_active.shape
    H_tot = (A + 7) // 8
    G = D_active[: H_tot * 8].reshape(H_tot, 8, n_cols)
    Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]
    bcols, col_exp = ct103._gf2_col_basis(Mix.reshape(-1, n_cols))
    m = len(bcols)
    if m == 0:
        return [], H_tot, H_tot, 0

    best_pairs = None

    if _PLANE112 is not None and m <= 30:
        Mix_b = Mix[:, :, bcols]
        act = [h for h in range(H_tot - 1) if np.any(Mix_b[h])]
        M_flat = Mix_b[act].reshape(len(act), 7 * m)
        phi0 = ct103._gf2_nullspace(M_flat)
        d_phi = len(phi0)
        if d_phi > 0:
            # plane84 requires n_null <= 32! Use a dense random full-rank slice of up to 32 nullspace rows.
            rng_p = np.random.default_rng(seed + 911)
            n_slice = min(32, d_phi)
            if d_phi > 32:
                R_sl = rng_p.integers(0, 2, size=(n_slice, d_phi), dtype=np.uint8)
                phi_use = (R_sl @ phi0) & 1
            else:
                phi_use = phi0
            p = np.ascontiguousarray(
                phi_use.reshape(-1, 7, m).astype("u4") @ (np.uint32(1) << np.arange(m, dtype="u4")),
                dtype="u4",
            )
            buf = np.zeros((256, 3), dtype="u4")
            log = np.zeros(64, dtype="i4")
            max_dt = min(n_slice, 20 if m >= 28 else (18 if m >= 22 else (16 if m >= 18 else 14)))
            if (7 * m - max_dt) & 1:
                max_dt -= 1
            min_dt = max(2, (m - 6) // 2)
            for dt in range(max_dt, min_dt - 1, -2):
                n_p = int(_PLANE112.plane84(m, 7, len(p), dt, 6, seed + 100 * dt, 3, p.ctypes.data, buf.ctypes.data, log.ctypes.data))
                if n_p > 0:
                    raw = [(int(buf[i, 0]), int(buf[i, 1]), int(buf[i, 2])) for i in range(n_p)]
                    feat_cols = []
                    pf_idx = []
                    for sv, yv, zv in raw:
                        sb = np.array([(sv >> o) & 1 for o in range(m)], dtype=np.uint8)
                        c1 = np.zeros(7 * m, dtype=np.uint8)
                        for l in range(7):
                            if (yv >> l) & 1:
                                c1[l * m : (l + 1) * m] = sb
                        i1 = len(feat_cols); feat_cols.append(c1)
                        c2 = np.zeros(7 * m, dtype=np.uint8)
                        for l in range(7):
                            if (zv >> l) & 1:
                                c2[l * m : (l + 1) * m] = sb
                        i2 = len(feat_cols); feat_cols.append(c2)
                        pf_idx.append((i1, i2))
                    B_mat = np.stack(feat_cols, axis=1)
                    H_act = ct103._gf2_solve_mat(B_mat, M_flat.T)
                    if H_act is not None and np.array_equal((B_mat @ H_act) & 1, M_flat.T):
                        best_pairs = []
                        for (sv, yv, zv), (i1, i2) in zip(raw, pf_idx):
                            s_full = 0
                            for bi in ct103._bits(sv):
                                s_full ^= col_exp[bi]
                            f_int = 0
                            for idx_r in np.flatnonzero(H_act[i1]):
                                f_int |= 1 << (act[int(idx_r)] + 1)
                            g_int = 0
                            for idx_r in np.flatnonzero(H_act[i2]):
                                g_int |= 1 << (act[int(idx_r)] + 1)
                            best_pairs.append((s_full, yv, zv, f_int, g_int))
                        break

    if best_pairs is not None:
        return best_pairs, H_tot, H_tot, m

    # Bounded FWHT fallback (d_target_hint <= 18, beam_w = 48 -> <= 12 MB RAM!)
    pairs_103, H_steer, H_tot, r_mix = ct103._solve_paired_planes_38(
        D_active, seed=seed, n_threads=1, beam_w=48, restarts=4, d_target_hint=min(18, (m + 10) // 2)
    )
    return pairs_103, H_steer, H_tot, r_mix


def _build_complete_monomial_tree(
    em: CircuitEmitter,
    addr_wires: list[int],
    q_live: dict[int, int],
    free_scr: list[int],
) -> list[tuple[int, int, int]]:
    """Build all nonlinear monomials of addr_wires in degree order (2^k - k - 1 CCXs).
    Returns stack of (target_wire, ctrl_a, ctrl_b) for trivial reverse HMR + CZ uncomputation.
    """
    k = len(addr_wires)
    mask_to_wire = {1 << i: addr_wires[i] for i in range(k)}
    stack = []
    # Build in popcount order 2..k
    for deg in range(2, k + 1):
        for comb in combinations(range(k), deg):
            m = sum(1 << i for i in comb)
            lsb = m & -m
            parent_m = m ^ lsb
            wa = mask_to_wire[parent_m]
            wb = mask_to_wire[lsb]
            tw = free_scr.pop(0)
            em.add("CCX", wa, wb, tw)
            q_live[tw] = q_live[wa] & q_live[wb]
            mask_to_wire[m] = tw
            stack.append((tw, wa, wb))
    return stack


def _add_product_from_span(
    em: CircuitEmitter,
    q_live: dict[int, int],
    S_live: dict[int, tuple[int, int]],
    free_scr: list[int],
    val_a: int,
    val_b: int,
) -> tuple[int, list[int], int, list[int], int]:
    """Create one scratch wire holding val_a & val_b using linear combos in S_live.
    Returns (tw, U, c_u, V, c_v) for exact quadratic HMR repair!
    """
    wa = ct103._solve(S_live, val_a)
    wb = ct103._solve(S_live, val_b)
    assert wa is not None and wb is not None
    c_u = 1 if (wa >> 128) & 1 else 0
    c_v = 1 if (wb >> 128) & 1 else 0
    U = [w for w in ct103._bits(wa) if w != 128]
    V = [w for w in ct103._bits(wb) if w != 128]
    tw = free_scr.pop(0)
    em.emit_product_to_target(U, c_u, V, c_v, tw)
    prod = val_a & val_b
    q_live[tw] = prod
    ct103._add(S_live, prod, 1 << tw)
    return tw, U, c_u, V, c_v


def _hmr_product_repair_terms(
    U: list[int], c_u: int, V: list[int], c_v: int,
    q_live: dict[int, int] | None = None, mask: int | None = None,
) -> list[tuple]:
    """Expand (c_u ^ XOR(U)) * (c_v ^ XOR(V)) into Z/CZ/NEG repair terms (exact!).
    Optionally prunes identically-zero terms over valid addresses [0..H-1] so no dead CZ is emitted.
    """
    terms = {}
    u_items = ([128] if c_u else []) + list(U)
    v_items = ([128] if c_v else []) + list(V)
    for a in u_items:
        for b in v_items:
            if a == 128 and b == 128:
                key = (128,)
            elif a == 128:
                key = (b,)
            elif b == 128:
                key = (a,)
            elif a == b:
                key = (a,)
            else:
                key = (min(a, b), max(a, b))
            terms[key] = terms.get(key, 0) ^ 1
    out = []
    for k, v in terms.items():
        if not (v & 1):
            continue
        if q_live is not None and mask is not None:
            if len(k) == 1 and k[0] != 128 and (q_live[k[0]] & mask) == 0:
                continue
            if len(k) == 2 and (q_live[k[0]] & q_live[k[1]] & mask) == 0:
                continue
        out.append(k)
    return out


def _append_pure_high_perbank_stage(
    em: CircuitEmitter,
    A: int,
    H16: int,
    rem_pure_hi16: list[tuple[int, int]],  # list of (out_wire, h16_int_mask)
    free_scr: list[int],
    ns: int = 11,
    seed: int = 116,
) -> int:
    """Synthesize arbitrary pure-high 16-row bank residual functions (H16 <= 100) using ALL free scratch
    wires (<= 82!) after the mixed stage has uncomputed, via exact dynamic-cut + combo-HMR.
    Returns number of extra pure-high CCXs added.
    """
    mask16 = (1 << H16) - 1
    base16: dict[int, int] = {128: mask16}
    for j in range(ns - 4):
        base16[4 + j] = sum((((h >> j) & 1) << h) for h in range(H16))
    q_live = base16.copy()
    S_live = ct103._lookup(q_live, mask16)

    # First peel off anything already in affine base16 (0 CCX!)
    need_targets = []
    out_targets = []
    for ow, hv in rem_pure_hi16:
        hv_m = hv & mask16
        if hv_m == 0:
            continue
        sol = ct103._solve(S_live, hv_m)
        if sol is not None:
            c_b = 1 if (sol >> 128) & 1 else 0
            ws = [w for w in ct103._bits(sol) if w != 128]
            em.emit_linear_xor(ws, c_b, ow)
        else:
            out_targets.append((ow, hv_m))
            need_targets.append(hv_m)

    if not need_targets:
        return 0

    # Keep only linearly independent targets mod base16
    S_t = S_live.copy()
    uniq_targets = []
    for hv_m in need_targets:
        if ct103._add(S_t, hv_m, 0) is None:
            uniq_targets.append(hv_m)

    # Seed quadratic monomials of q4..q10 (<= 21, guaranteeing 2*d - 2 >> H16 and trivial combo-HMR!)
    # Wait: only build as many scaffolding monomials as needed so 2*d - 2 >= H16 - k + 6
    rng = np.random.default_rng(seed + 777)
    pool = list(free_scr)
    added_ccx = 0
    created_vecs = []  # (wire, val)

    # Add up to 14 quadratic anchors from q4..q10 if needed
    quad_pairs = list(combinations(range(4, ns), 2))
    # First check if steer_cut_256 already finds 1-AND cuts directly into uniq_targets!
    def missing_targets():
        S_c = ct103._lookup(q_live, mask16)
        return [v for v in uniq_targets if ct103._solve(S_c, v) is None]

    # Build a small quadratic basis of size ~min(16, ...) so 1-AND cuts succeed with 0 extra scaffolding!
    # Actually: try steer_cut FIRST; only add a quadratic monomial if steer_cut returns None!
    q_idx = 0
    while True:
        miss = missing_targets()
        if not miss:
            break
        assert pool, f"Out of scratch wires in pure-high stage (H16={H16}, live={len(q_live)})"
        d_cur = len(q_live)
        def_est = H16 - (2 * d_cur - 2) - len(miss)
        cand = None
        if def_est <= 16:
            bud = 1 << max(10, min(17, def_est + 6))
            cand = ct103._steer_cut_call(H16, q_live, miss, rng, bud, 1, z0_mask=0)
        if cand is not None:
            wa, wb, prod, _ = cand
            c_u = 1 if (wa >> 128) & 1 else 0
            c_v = 1 if (wb >> 128) & 1 else 0
            U = [w for w in ct103._bits(wa) if w != 128]
            V = [w for w in ct103._bits(wb) if w != 128]
            tw = pool.pop(0)
            em.emit_product_to_target(U, c_u, V, c_v, tw)
            q_live[tw] = prod & mask16
            added_ccx += 1
        else:
            # Add next linearly independent quadratic monomial from q4..q10
            S_c = ct103._lookup(q_live, mask16)
            added_q = False
            while q_idx < len(quad_pairs):
                a, b = quad_pairs[q_idx]
                q_idx += 1
                prod = (q_live[a] & q_live[b]) & mask16
                if ct103._solve(S_c, prod) is None:
                    tw = pool.pop(0)
                    em.add("CCX", a, b, tw)
                    q_live[tw] = prod
                    added_ccx += 1
                    added_q = True
                    break
            if not added_q:
                # Fallback 2-AND coset
                g2 = ct103._coset_2and_call(H16, q_live, miss, rng, max_tries=32)
                assert g2 is not None, "Pure-high stage coset failed!"
                wa1, wb1, wa2, wb2, prod = g2
                tw = pool.pop(0)
                for wa, wb in ((wa1, wb1), (wa2, wb2)):
                    c_u = 1 if (wa >> 128) & 1 else 0
                    c_v = 1 if (wb >> 128) & 1 else 0
                    U = [w for w in ct103._bits(wa) if w != 128]
                    V = [w for w in ct103._bits(wb) if w != 128]
                    em.emit_product_to_target(U, c_u, V, c_v, tw)
                    added_ccx += 1
                q_live[tw] = prod & mask16

    # Emit all pure-high XORs into output wires (0 CCX!)
    S_fin = ct103._lookup(q_live, mask16)
    for ow, hv_m in out_targets:
        sol = ct103._solve(S_fin, hv_m)
        assert sol is not None
        c_b = 1 if (sol >> 128) & 1 else 0
        ws = [w for w in ct103._bits(sol) if w != 128]
        em.emit_linear_xor(ws, c_b, ow)

    # Clean terminal combo-HMR of all scratch wires created in this stage!
    for _ in range(12):
        sched = ct103.combo_hmr_schedule(base16, q_live, H16)
        if sched is not None:
            break
        # Add 1 bridge quadratic monomial
        S_c = ct103._lookup(q_live, mask16)
        b_keys = [w for w in q_live if w != 128]
        for _ in range(512):
            w1, w2 = int(rng.choice(b_keys)), int(rng.choice(b_keys))
            if w1 == w2:
                continue
            prod = (q_live[w1] & q_live[w2]) & mask16
            if ct103._solve(S_c, prod) is None:
                tw = pool.pop(0)
                em.add("CCX", w1, w2, tw)
                q_live[tw] = prod
                added_ccx += 1
                break
    assert sched is not None, "Pure-high combo-HMR failed!"
    for ev in sched:
        if ev[0] == "C":
            em.add("CX", ev[1], ev[2])
        else:
            em.emit_hmr_repair(ev[1], ev[2])
    return added_ccx


def compile_compact_47_k(
    prev_J: np.ndarray,
    next_J: np.ndarray,
    K: int,
    *,
    ns: int = 11,
    brot: int = 7,
    J: int = 5,
    seed: int = 116,
    shots_per_address: int = 64,
    run_kickmix: bool = True,
) -> dict:
    """Exact zero-streaming 4|7 compact-cache compiler for K in {32, 48, 64} + exact 76 one-body
    exceptions + 0-CCX affine A*h (or optional arbitrary per-bank pure-high C_h stage).
    100% strict-XOR arbitrary-z, Q <= 128!
    """
    t0 = time.perf_counter()
    info = ct103.analyze_transition(prev_J, next_J, brot=brot, J=J, low_bits=4, carrier_mode=False)
    A = info["A"]
    D_active = info["D_active"]
    active_map = info["active_map"]
    n_active = D_active.shape[1]
    sign_cx_mask = info["sign_cx_mask"]
    pure_high_b65 = info["pure_high_b65"]
    H16 = (A + 15) // 16
    mask16 = (1 << H16) - 1

    D_pad = _pad_d_active_donor(D_active, K)
    # Choose optimal 4|7 output groups for paired-plane cover
    G_tmp = D_pad.reshape(H16, 16, n_active)
    Mix_tmp = (G_tmp ^ G_tmp[:, :1, :] ^ G_tmp[:1, :, :] ^ G_tmp[:1, :1, :])[1:, 1:, :]
    bcols_tmp, _ = ct103._gf2_col_basis(Mix_tmp.reshape(-1, n_active))
    r_est = len(bcols_tmp)
    if r_est <= 8:
        gsizes = [max(1, r_est)]
    elif r_est == 16:
        gsizes = [8, 8]
    elif r_est == 20:
        gsizes = [7, 7, 6]
    elif r_est == 24:
        gsizes = [8, 8, 8]
    elif r_est == 30:
        gsizes = [8, 8, 7, 7]
    else:
        gsizes = [8] * (r_est // 8) + ([r_est % 8] if r_est % 8 else [])

    pairs, H_steer, H_tot, r_mix = ct103._solve_47_grouped_cover(
        D_pad, gsizes, seed=seed, beam_w=32, restarts=3
    )
    W_cnt = len(pairs)

    em = CircuitEmitter(ns=ns, brot=brot, J=J)
    if sign_cx_mask:
        em.emit_sign_pair_cx(sign_cx_mask)

    first_scr = ns + brot * J  # 46
    free_scr = list(range(first_scr, 128))

    # Build base high wires (const + q4..q10)
    q_live: dict[int, int] = {128: mask16}
    for j in range(ns - 4):
        q_live[4 + j] = sum((((h >> j) & 1) << h) for h in range(H16))

    # Build exact K-bank + 5 one-body exception cache!
    mon_stack = []
    prod_stack = []  # (tw, U, c_u, V, c_v)
    if K == 32:
        mon_stack = _build_complete_monomial_tree(em, [4, 5, 6, 7, 8], q_live, free_scr)  # 26 CCXs
        S_live = ct103._lookup(q_live, mask16)
        v_e0 = (mask16 ^ q_live[9]) & (mask16 ^ q_live[10])
        prod_stack.append(_add_product_from_span(em, q_live, S_live, free_scr, mask16 ^ q_live[9], mask16 ^ q_live[10]))
        for k_ob in range(5):
            ind_mod = sum(((1 if (h & 31) == k_ob else 0) << h) for h in range(H16))
            prod_stack.append(_add_product_from_span(em, q_live, S_live, free_scr, v_e0, ind_mod))
    elif K == 48:
        mon_stack = _build_complete_monomial_tree(em, [4, 5, 6, 7, 8], q_live, free_scr)  # 26 CCXs
        S_live = ct103._lookup(q_live, mask16)
        v_shi = q_live[9] & (mask16 ^ q_live[8])
        prod_stack.append(_add_product_from_span(em, q_live, S_live, free_scr, q_live[9], mask16 ^ q_live[8]))
        # 15 non-const functions of (q4..q7) multiplied by v_shi
        for m4 in range(1, 16):
            fm = mask16
            for b in ct103._bits(m4):
                fm &= q_live[4 + b]
            prod_stack.append(_add_product_from_span(em, q_live, S_live, free_scr, v_shi, fm))
        v_e0 = (mask16 ^ q_live[9]) & (mask16 ^ q_live[10])
        prod_stack.append(_add_product_from_span(em, q_live, S_live, free_scr, mask16 ^ q_live[9], mask16 ^ q_live[10]))
        for k_ob in range(5):
            ind_mod = sum(((1 if (h & 31) == k_ob else 0) << h) for h in range(H16))
            prod_stack.append(_add_product_from_span(em, q_live, S_live, free_scr, v_e0, ind_mod))
    elif K == 64:
        mon_stack = _build_complete_monomial_tree(em, [4, 5, 6, 7, 8, 9], q_live, free_scr)  # 57 CCXs
        S_live = ct103._lookup(q_live, mask16)
        v_not10 = mask16 ^ q_live[10]
        for k_ob in range(5):
            ind_mod = sum(((1 if (h & 63) == k_ob else 0) << h) for h in range(H16))
            prod_stack.append(_add_product_from_span(em, q_live, S_live, free_scr, v_not10, ind_mod))
    else:
        raise ValueError(K)

    hi_ccx = em.ccx_count

    # Build all 11 nonlinear low monomials on dedicated scratch wires (Q <= 46 + 62 + 11 = 119 <= 128!)
    lo_mask_to_w = {1: 0, 2: 1, 4: 2, 8: 3}
    lo_stack = []
    for m_id, (pa, pb) in ct103._LO4_NONLIN_ORDER:
        ctrl_a = pa if (pa < 4 and m_id in (3, 5, 6, 9, 10, 12)) else lo_mask_to_w[pa]
        ctrl_b = pb
        dw = free_scr.pop(0)
        em.add("CCX", ctrl_a, ctrl_b, dw)
        lo_mask_to_w[m_id] = dw
        lo_stack.append((dw, ctrl_a, ctrl_b))
    lo_ccx = 11

    def out_wire(col_idx: int) -> int:
        wj, wb = active_map[col_idx]
        return ns + brot * wj + wb

    def low_wires_from_tt15(tt15: int) -> list[int]:
        if tt15 == 0:
            return []
        anf = ct103._anf4_from_tt15(tt15)
        return [lo_mask_to_w[b + 1] for b in ct103._bits(anf)]

    # Compute exact A-bit residuals as we emit all W paired writes
    res_A = [ct103._pack_bits_col(D_active[:, b]) for b in range(n_active)]
    for s_int, y15, z15, F_i, G_i in pairs:
        wF = ct103._solve(S_live, F_i & mask16) if F_i else 0
        wG = ct103._solve(S_live, G_i & mask16) if (z15 and G_i) else 0
        assert wF is not None and wG is not None, f"High vector outside K={K} cache!"
        targets = [out_wire(b) for b in ct103._bits(s_int)]
        if z15 == 0:
            c_v = 1 if (wF >> 128) & 1 else 0
            U = low_wires_from_tt15(y15)
            V = [w for w in ct103._bits(wF) if w != 128]
            em.emit_product_fanout(U, 0, V, c_v, targets)
            y16 = y15 << 1
            p_vec = 0
            for h in range(H16):
                if (F_i >> h) & 1:
                    seg = y16
                    if 16 * h + 16 > A:
                        seg &= (1 << (A - 16 * h)) - 1
                    p_vec |= seg << (16 * h)
        else:
            c_u = 1 if (wG >> 128) & 1 else 0
            c_v = 1 if (wF >> 128) & 1 else 0
            U = [w for w in ct103._bits(wG) if w != 128] + low_wires_from_tt15(y15)
            V = [w for w in ct103._bits(wF) if w != 128] + low_wires_from_tt15(z15)
            em.emit_product_fanout(U, c_u, V, c_v, targets)
            y16 = y15 << 1
            z16 = z15 << 1
            c00 = y16 & z16
            c01 = y16 & (z16 ^ 0xFFFF)
            c10 = (y16 ^ 0xFFFF) & z16
            c11 = (y16 ^ 0xFFFF) & (z16 ^ 0xFFFF)
            p_vec = 0
            for h in range(H16):
                gb = (G_i >> h) & 1
                fb = (F_i >> h) & 1
                seg = (c11 if fb else c10) if gb else (c01 if fb else c00)
                if 16 * h + 16 > A:
                    seg &= (1 << (A - 16 * h)) - 1
                p_vec |= seg << (16 * h)
        for b in ct103._bits(s_int):
            res_A[b] ^= p_vec

    # Peel off pure-low residuals (l = 0..15, 0 CCX!) and pure-high residuals inside S_live (0 CCX!)
    rem_pure_hi = []
    for b in range(n_active):
        rv = res_A[b]
        ow = out_wire(b)
        low_b = rv & 0xFFFF
        c0 = low_b & 1
        # Pure-low part (l = 1..15)
        lo_nonconst = (low_b ^ (0xFFFF if c0 else 0)) >> 1
        if lo_nonconst:
            em.emit_linear_xor(low_wires_from_tt15(lo_nonconst), 0, ow)
        # Pure-high part: value at l=0 for each bank h
        hv = 0
        for h in range(H16):
            if (rv >> (16 * h)) & 1:
                hv |= 1 << h
        sol = ct103._solve(S_live, hv & mask16)
        if sol is not None:
            c_b = 1 if (sol >> 128) & 1 else 0
            ws = [w for w in ct103._bits(sol) if w != 128]
            em.emit_linear_xor(ws, c_b, ow)
        else:
            rem_pure_hi.append((ow, hv & mask16))

    for wj, g_int in pure_high_b65:
        ow = ns + brot * wj + (brot - 1)
        sol = ct103._solve(S_live, g_int & mask16)
        if sol is not None:
            c_b = 1 if (sol >> 128) & 1 else 0
            ws = [w for w in ct103._bits(sol) if w != 128]
            em.emit_linear_xor(ws, c_b, ow)
        else:
            rem_pure_hi.append((ow, g_int & mask16))

    # Uncompute 11 low wires + prod_stack + mon_stack in EXACT reverse order (trivial 1-term HMR!)
    for dw, ca, cb in reversed(lo_stack):
        em.emit_hmr_repair(dw, [(ca, cb)])
    for tw, U, c_u, V, c_v in reversed(prod_stack):
        em.emit_hmr_repair(tw, _hmr_product_repair_terms(U, c_u, V, c_v, q_live, mask16))
    for tw, ca, cb in reversed(mon_stack):
        em.emit_hmr_repair(tw, [(ca, cb)])

    # If arbitrary per-bank pure-high residual exists (outside K-cache + affine), synthesize cleanly now!
    extra_ph_ccx = 0
    if rem_pure_hi:
        extra_ph_ccx = _append_pure_high_perbank_stage(
            em, A, H16, rem_pure_hi, list(range(first_scr, 128)), ns=ns, seed=seed
        )

    if sign_cx_mask:
        em.emit_sign_pair_cx(sign_cx_mask)

    raw_kmb = encode_kmb(em.ops, ns=ns, brot=brot, J=J, qubit_cap=128)
    v_info = verify_kmb_full(
        raw_kmb, A, prev_J, next_J,
        ns=ns, brot=brot, J=J,
        strict_xor=True,
        run_mutations=True,
        run_kickmix=run_kickmix,
        shots_per_address=shots_per_address,
        seed=seed,
    )
    return dict(
        engine="compact_47_k",
        A=A, K=K, r_mix=r_mix,
        hi_ccx=hi_ccx, lo_ccx=lo_ccx, writes_ccx=W_cnt, extra_ph_ccx=extra_ph_ccx,
        ccx=em.ccx_count, nq=v_info["nq"],
        elapsed_s=round(time.perf_counter() - t0, 2),
        verify=v_info, kmb=raw_kmb,
    )


def compile_compact_38_k32(
    prev_J: np.ndarray,
    next_J: np.ndarray,
    *,
    ns: int = 11,
    brot: int = 7,
    J: int = 5,
    seed: int = 116,
    shots_per_address: int = 64,
    run_kickmix: bool = True,
) -> dict:
    """Exact zero-streaming 3|8 compact-cache compiler for K=32 (68 hi + 4 lo + W writes, Q <= 118)."""
    t0 = time.perf_counter()
    info = ct103.analyze_transition(prev_J, next_J, brot=brot, J=J, low_bits=3, carrier_mode=False)
    A = info["A"]
    D_active = info["D_active"]
    active_map = info["active_map"]
    n_active = D_active.shape[1]
    sign_cx_mask = info["sign_cx_mask"]
    pure_high_b65 = info["pure_high_b65"]
    H8 = (A + 7) // 8
    H16 = (A + 15) // 16
    mask8 = (1 << H8) - 1

    D_pad = _pad_d_active_donor(D_active, 32)[: H8 * 8]
    pairs, H_steer, H_tot, r_mix = _best_pairs_38(D_pad, seed=seed)
    W_cnt = len(pairs)

    em = CircuitEmitter(ns=ns, brot=brot, J=J)
    if sign_cx_mask:
        em.emit_sign_pair_cx(sign_cx_mask)

    first_scr = ns + brot * J  # 46
    free_scr = list(range(first_scr, 128))

    # Base high wires for 3|8: const(128) + q3..q10 (9 wires)
    q_live: dict[int, int] = {128: mask8}
    for j in range(ns - 3):
        q_live[3 + j] = sum((((h >> j) & 1) << h) for h in range(H8))

    # Build complete 6-bit monomial tree on (q3..q8) = 57 CCXs
    mon_stack = _build_complete_monomial_tree(em, [3, 4, 5, 6, 7, 8], q_live, free_scr)
    S_live = ct103._lookup(q_live, mask8)
    # Build E0 = (1 ^ q9) & (1 ^ q10) + 10 one-body 8-row indicators I_{h8=0..9} = 11 CCXs
    prod_stack = []
    v_e0 = (mask8 ^ q_live[9]) & (mask8 ^ q_live[10])
    prod_stack.append(_add_product_from_span(em, q_live, S_live, free_scr, mask8 ^ q_live[9], mask8 ^ q_live[10]))
    for k_ob in range(10):
        ind_mod = sum(((1 if (h & 63) == k_ob else 0) << h) for h in range(H8))
        prod_stack.append(_add_product_from_span(em, q_live, S_live, free_scr, v_e0, ind_mod))
    hi_ccx = em.ccx_count  # 68

    # Build 4 nonlinear low wires for 3|8: q0&q1, q0&q2, q1&q2, (q0&q1)&q2
    lo_w = [free_scr.pop(0) for _ in range(4)]
    em.add("CCX", 0, 1, lo_w[0])
    em.add("CCX", 0, 2, lo_w[1])
    em.add("CCX", 1, 2, lo_w[2])
    em.add("CCX", lo_w[0], 2, lo_w[3])
    lo_ccx = 4

    lo_tt = [sum((((l & idx) == idx) << (l - 1)) for l in range(1, 8)) for idx in range(1, 8)]
    S_lo = {}
    for idx_m, tt in enumerate(lo_tt):
        ct103._add(S_lo, tt, 1 << idx_m)
    lo_wire_for_bit = [0, 1, lo_w[0], 2, lo_w[1], lo_w[2], lo_w[3]]

    def low_wires_from_tt7(tt7: int) -> list[int]:
        if tt7 == 0:
            return []
        anf = ct103._solve(S_lo, tt7)
        assert anf is not None
        return [lo_wire_for_bit[b] for b in ct103._bits(anf)]

    def out_wire(col_idx: int) -> int:
        wj, wb = active_map[col_idx]
        return ns + brot * wj + wb

    res_A = [ct103._pack_bits_col(D_active[:, b]) for b in range(n_active)]
    for s_int, y7, z7, F_i, G_i in pairs:
        wF = ct103._solve(S_live, F_i & mask8) if F_i else 0
        wG = ct103._solve(S_live, G_i & mask8) if (z7 and G_i) else 0
        assert wF is not None and wG is not None, "3|8 K=32 vector outside cache!"
        targets = [out_wire(b) for b in ct103._bits(s_int)]
        if z7 == 0:
            c_v = 1 if (wF >> 128) & 1 else 0
            U = low_wires_from_tt7(y7)
            V = [w for w in ct103._bits(wF) if w != 128]
            em.emit_product_fanout(U, 0, V, c_v, targets)
            y8 = y7 << 1
            p_vec = 0
            for h in range(H8):
                if (F_i >> h) & 1:
                    seg = y8
                    if 8 * h + 8 > A:
                        seg &= (1 << (A - 8 * h)) - 1
                    p_vec |= seg << (8 * h)
        else:
            c_u = 1 if (wG >> 128) & 1 else 0
            c_v = 1 if (wF >> 128) & 1 else 0
            U = [w for w in ct103._bits(wG) if w != 128] + low_wires_from_tt7(y7)
            V = [w for w in ct103._bits(wF) if w != 128] + low_wires_from_tt7(z7)
            em.emit_product_fanout(U, c_u, V, c_v, targets)
            y8 = y7 << 1
            z8 = z7 << 1
            c00 = y8 & z8
            c01 = y8 & (z8 ^ 255)
            c10 = (y8 ^ 255) & z8
            c11 = (y8 ^ 255) & (z8 ^ 255)
            p_vec = 0
            for h in range(H8):
                gb = (G_i >> h) & 1
                fb = (F_i >> h) & 1
                seg = (c11 if fb else c10) if gb else (c01 if fb else c00)
                if 8 * h + 8 > A:
                    seg &= (1 << (A - 8 * h)) - 1
                p_vec |= seg << (8 * h)
        for b in ct103._bits(s_int):
            res_A[b] ^= p_vec

    # Peel pure-low + pure-high in S_live; any leftover pure-high (from arbitrary C_h) must be 16-row bank invariant!
    rem_pure_hi16 = []
    for b in range(n_active):
        rv = res_A[b]
        ow = out_wire(b)
        low_b = rv & 255
        c0 = low_b & 1
        lo_nc = (low_b ^ (255 if c0 else 0)) >> 1
        if lo_nc:
            em.emit_linear_xor(low_wires_from_tt7(lo_nc), 0, ow)
        hv8 = 0
        for h in range(H8):
            if (rv >> (8 * h)) & 1:
                hv8 |= 1 << h
        sol = ct103._solve(S_live, hv8 & mask8)
        if sol is not None:
            c_b = 1 if (sol >> 128) & 1 else 0
            ws = [w for w in ct103._bits(sol) if w != 128]
            em.emit_linear_xor(ws, c_b, ow)
        else:
            # Verify it is constant across each pair (2*h16, 2*h16+1) mod S_live -> compress to H16!
            # Actually, split hv8 = (hv8_even_l3=0 part on H16) + difference on l3=1 (which MUST be in S_live!)
            hv16 = 0
            for h16 in range(H16):
                if (hv8 >> (2 * h16)) & 1:
                    hv16 |= 1 << h16
            # Reconstruct expanded 8-bank version of hv16
            exp8 = 0
            for h in range(H8):
                if (hv16 >> (h >> 1)) & 1:
                    exp8 |= 1 << h
            diff8 = (hv8 ^ exp8) & mask8
            sol_d = ct103._solve(S_live, diff8)
            assert sol_d is not None, "Non-16-bank pure-high residual outside K=32 3|8 cache!"
            c_b = 1 if (sol_d >> 128) & 1 else 0
            ws = [w for w in ct103._bits(sol_d) if w != 128]
            em.emit_linear_xor(ws, c_b, ow)
            rem_pure_hi16.append((ow, hv16))

    for wj, g_int in pure_high_b65:
        ow = ns + brot * wj + (brot - 1)
        sol = ct103._solve(S_live, g_int & mask8)
        if sol is not None:
            c_b = 1 if (sol >> 128) & 1 else 0
            ws = [w for w in ct103._bits(sol) if w != 128]
            em.emit_linear_xor(ws, c_b, ow)
        else:
            hv16 = 0
            for h16 in range(H16):
                if (g_int >> (2 * h16)) & 1:
                    hv16 |= 1 << h16
            exp8 = 0
            for h in range(H8):
                if (hv16 >> (h >> 1)) & 1:
                    exp8 |= 1 << h
            diff8 = (g_int ^ exp8) & mask8
            sol_d = ct103._solve(S_live, diff8)
            assert sol_d is not None
            em.emit_linear_xor([w for w in ct103._bits(sol_d) if w != 128], 1 if (sol_d >> 128) & 1 else 0, ow)
            rem_pure_hi16.append((ow, hv16))

    # Reverse uncompute 4 low + 11 prod + 57 mon
    em.emit_hmr_repair(lo_w[3], [(lo_w[0], 2)])
    em.emit_hmr_repair(lo_w[2], [(1, 2)])
    em.emit_hmr_repair(lo_w[1], [(0, 2)])
    em.emit_hmr_repair(lo_w[0], [(0, 1)])
    for tw, U, c_u, V, c_v in reversed(prod_stack):
        em.emit_hmr_repair(tw, _hmr_product_repair_terms(U, c_u, V, c_v, q_live, mask8))
    for tw, ca, cb in reversed(mon_stack):
        em.emit_hmr_repair(tw, [(ca, cb)])

    extra_ph_ccx = 0
    if rem_pure_hi16:
        extra_ph_ccx = _append_pure_high_perbank_stage(
            em, A, H16, rem_pure_hi16, list(range(first_scr, 128)), ns=ns, seed=seed
        )

    if sign_cx_mask:
        em.emit_sign_pair_cx(sign_cx_mask)

    raw_kmb = encode_kmb(em.ops, ns=ns, brot=brot, J=J, qubit_cap=128)
    v_info = verify_kmb_full(
        raw_kmb, A, prev_J, next_J,
        ns=ns, brot=brot, J=J,
        strict_xor=True,
        run_mutations=True,
        run_kickmix=run_kickmix,
        shots_per_address=shots_per_address,
        seed=seed,
    )
    return dict(
        engine="compact_38_k32",
        A=A, K=32, r_mix=r_mix,
        hi_ccx=hi_ccx, lo_ccx=lo_ccx, writes_ccx=W_cnt, extra_ph_ccx=extra_ph_ccx,
        ccx=em.ccx_count, nq=v_info["nq"],
        elapsed_s=round(time.perf_counter() - t0, 2),
        verify=v_info, kmb=raw_kmb,
    )


def compile_subalg_stream_38(
    prev_J: np.ndarray,
    next_J: np.ndarray,
    K: int,
    *,
    ns: int = 11,
    brot: int = 7,
    J: int = 5,
    seed: int = 116,
    shots_per_address: int = 64,
    run_kickmix: bool = True,
) -> dict:
    """Exact subalgebra-compressed dynamic-cut 3|8 streaming compiler for K in {48, 64}!

    Compresses the H8=188/199 banks onto the H_eff = 2K + 10 equivalence classes of the exact
    K-bank + 1-body subalgebra V_eff. Since 2*85 - 2 = 168 > H_eff (106 or 138), every single
    dynamic cut is a 1-AND cut (0 2-ANDs, 0 recreations!), reaching the exact 3|8 floor!
    Affine A*h is peeled off at 0 CCX; optional arbitrary C_h uses the clean post-stage!
    """
    t0 = time.perf_counter()
    info = ct103.analyze_transition(prev_J, next_J, brot=brot, J=J, low_bits=3, carrier_mode=False)
    A = info["A"]
    D_active = info["D_active"]
    active_map = info["active_map"]
    n_active = D_active.shape[1]
    sign_cx_mask = info["sign_cx_mask"]
    pure_high_b65 = info["pure_high_b65"]
    H8 = (A + 7) // 8
    H16 = (A + 15) // 16
    mask8 = (1 << H8) - 1

    D_pad = _pad_d_active_donor(D_active, K)[: H8 * 8]
    pairs, H_steer, H_tot, r_mix = _best_pairs_38(D_pad, seed=seed)
    W_cnt = len(pairs)

    # Define the equivalence class c(h8) for h8 in 0..H8-1
    # Classes 0..9: exact one-body 8-row banks h8 = 0..9
    # Classes 10..: unique (pi_hw(h8 >> 1, K), h8 & 1) for h8 >= 10
    cls_map = {}
    h8_to_cls = []
    cls_rep_h8 = []
    for h8 in range(H8):
        key = ("ob", h8) if h8 < 10 else ("d", pi_hw(h8 >> 1, K), h8 & 1)
        if key not in cls_map:
            cls_map[key] = len(cls_rep_h8)
            cls_rep_h8.append(h8)
        h8_to_cls.append(cls_map[key])
    H_eff = len(cls_rep_h8)  # 106 for K=48, 138 for K=64
    mask_eff = (1 << H_eff) - 1

    def compress(v_h8: int) -> int | None:
        out = 0
        for cid, rh in enumerate(cls_rep_h8):
            bit = (v_h8 >> rh) & 1
            if bit:
                out |= 1 << cid
        # Verify v_h8 is actually constant on every class!
        for h8, cid in enumerate(h8_to_cls):
            if ((v_h8 >> h8) & 1) != ((out >> cid) & 1):
                return None
        return out

    # Compress all pair F, G vectors into H_eff bits!
    pairs_eff = []
    for s_int, y7, z7, F_i, G_i in pairs:
        Fc = compress(F_i) if F_i else 0
        Gc = compress(G_i) if (z7 and G_i) else 0
        assert Fc is not None and Gc is not None, f"Pair high vector not in K={K} subalgebra!"
        pairs_eff.append((s_int, y7, z7, Fc, Gc, F_i, G_i))

    # Pre-compute exact A-bit residual (both pure-low AND pure-high!) of all pairs BEFORE emitting!
    res_tmp = [ct103._pack_bits_col(D_active[:, b]) for b in range(n_active)]
    for s_int, y7, z7, _, _, F_i, G_i in pairs_eff:
        y8 = y7 << 1
        if z7 == 0:
            p_vec = 0
            for h in range(H8):
                if (F_i >> h) & 1:
                    seg = y8
                    if 8 * h + 8 > A:
                        seg &= (1 << (A - 8 * h)) - 1
                    p_vec |= seg << (8 * h)
        else:
            z8 = z7 << 1
            c00 = y8 & z8
            c01 = y8 & (z8 ^ 255)
            c10 = (y8 ^ 255) & z8
            c11 = (y8 ^ 255) & (z8 ^ 255)
            p_vec = 0
            for h in range(H8):
                gb = (G_i >> h) & 1
                fb = (F_i >> h) & 1
                seg = (c11 if fb else c10) if gb else (c01 if fb else c00)
                if 8 * h + 8 > A:
                    seg &= (1 << (A - 8 * h)) - 1
                p_vec |= seg << (8 * h)
        for b in ct103._bits(s_int):
            res_tmp[b] ^= p_vec

    # Full 8-bank linear wires (const + q3..q10) to peel off affine A*h BEFORE checking subalgebra!
    full_lin = {128: mask8}
    for j in range(ns - 3):
        full_lin[3 + j] = sum((((h >> j) & 1) << h) for h in range(H8))
    # Build exact generator basis of V_eff on H_eff bits!
    em = CircuitEmitter(ns=ns, brot=brot, J=J)
    if sign_cx_mask:
        em.emit_sign_pair_cx(sign_cx_mask)

    first_scr = ns + brot * J  # 46
    lo_w = [first_scr + i for i in range(4)]
    hi_pool = list(range(first_scr + 4, 128))  # 78 scratch wires!

    # Build 4 nonlinear low wires
    em.add("CCX", 0, 1, lo_w[0])
    em.add("CCX", 0, 2, lo_w[1])
    em.add("CCX", 1, 2, lo_w[2])
    em.add("CCX", lo_w[0], 2, lo_w[3])
    lo_ccx = 4

    # Build exact subalgebra base wires on H_eff bits (ALL kept live until end -> trivial reverse HMR!)
    # Notice: t2=(1^q8)(1^q7), t4=(1^q5)(1^q4), t5=t4&q6, and w_eob=t3&(1^q6^t5) ALL live INSIDE V_eff!
    # Only t1=(1^q10)(1^q9) and t3=t1&t2 sit outside V_eff (just +2 CCX overhead for exact 76 1-body rows!).
    base_eff: dict[int, int] = {128: mask_eff}
    base_gen_stack = []  # (tw, U, c_u, V, c_v) uncomputed in reverse at the very end

    if K == 48:
        for qid in range(3, 9):
            base_eff[qid] = compress(full_lin[qid])
        w_shi = hi_pool.pop(0)
        em.emit_product_to_target([9], 0, [8], 1, w_shi)
        base_eff[w_shi] = compress(full_lin[9] & (mask8 ^ full_lin[8]))
        base_gen_stack.append((w_shi, [9], 0, [8], 1))
    elif K == 64:
        for qid in range(3, 10):
            base_eff[qid] = compress(full_lin[qid])
    else:
        raise ValueError(f"compile_subalg_stream_38 supports K in {{48, 64}}, got {K}")

    # Build exact E_ob04 = I_{h16 in 0..4} = I_{h8 in 0..9}
    t1, t2, t3, t4, t5, w_eob = [hi_pool.pop(0) for _ in range(6)]
    em.emit_product_to_target([10], 1, [9], 1, t1)
    base_gen_stack.append((t1, [10], 1, [9], 1))
    em.emit_product_to_target([8], 1, [7], 1, t2)
    base_gen_stack.append((t2, [8], 1, [7], 1))
    em.emit_product_to_target([t1], 0, [t2], 0, t3)
    base_gen_stack.append((t3, [t1], 0, [t2], 0))
    em.emit_product_to_target([5], 1, [4], 1, t4)
    base_gen_stack.append((t4, [5], 1, [4], 1))
    em.emit_product_to_target([t4], 0, [6], 0, t5)
    base_gen_stack.append((t5, [t4], 0, [6], 0))
    em.emit_product_to_target([t3], 0, [6, t5], 1, w_eob)
    base_gen_stack.append((w_eob, [t3], 0, [6, t5], 1))

    v_t2 = (mask8 ^ full_lin[8]) & (mask8 ^ full_lin[7])
    v_t4 = (mask8 ^ full_lin[5]) & (mask8 ^ full_lin[4])
    v_t5 = v_t4 & full_lin[6]
    v_eob = sum(((1 if h < 10 else 0) << h) for h in range(H8))
    base_eff[t2] = compress(v_t2)
    base_eff[t4] = compress(v_t4)
    base_eff[t5] = compress(v_t5)
    base_eff[w_eob] = compress(v_eob)
    init_hi_ccx = em.ccx_count - lo_ccx

    # Split each pure-high residual hv8 into: (affine part in q4..q10 [0 CCX!]) + (V_eff part) + (optional non-V_eff H16 part)
    # Wait: check which pure-high residuals are ALREADY in span(full_lin) + V_eff!
    # Build basis of V_eff + full_lin over H8 to decompose any pure-high residual cleanly!
    # Any vector in span(full_lin) + V_eff can be split uniquely mod (full_lin cap V_eff) into lin_part + veff_part!
    eff_basis_h8 = []
    for cid in range(H_eff):
        v = 0
        for h8, c_id in enumerate(h8_to_cls):
            if c_id == cid:
                v |= 1 << h8
        eff_basis_h8.append(v)

    # Map every basis vector of full_lin (1, q3..q10) and eff_basis_h8 to decompose hv8 = lin_vec ^ veff_vec
    S_decomp: dict[int, tuple[int, int]] = {}
    # Add eff_basis_h8 first with tags 1 << cid, then full_lin with tags 1 << (H_eff + k)
    for cid, v in enumerate(eff_basis_h8):
        ct103._add(S_decomp, v, 1 << cid)
    lin_wires_ordered = [128] + list(range(3, ns))
    for li, lw in enumerate(lin_wires_ordered):
        ct103._add(S_decomp, full_lin[lw], 1 << (H_eff + li))

    def out_wire(col_idx: int) -> int:
        wj, wb = active_map[col_idx]
        return ns + brot * wj + wb

    veff_pure_targets = []   # (out_wire, vc_eff)
    lin_pure_ops = []        # (out_wire, lin_wire_list, const_bit)
    rem_pure_hi16 = []       # (out_wire, hv16) for arbitrary C_h outside V_eff + affine!

    def classify_pure_hi(ow: int, hv8: int):
        sol = ct103._solve(S_decomp, hv8 & mask8)
        if sol is not None:
            vc_eff = sol & mask_eff
            lin_m = sol >> H_eff
            lin_ws = []
            c_b = 0
            for li in ct103._bits(lin_m):
                w_id = lin_wires_ordered[li]
                if w_id == 128:
                    c_b ^= 1
                else:
                    lin_ws.append(w_id)
            if lin_ws or c_b:
                lin_pure_ops.append((ow, lin_ws, c_b))
            if vc_eff:
                veff_pure_targets.append((ow, vc_eff))
        else:
            # Must be arbitrary per-bank C_h: extract H16 part (at even 8-banks) + V_eff+lin difference!
            hv16 = 0
            for h16 in range(H16):
                if (hv8 >> (2 * h16)) & 1:
                    hv16 |= 1 << h16
            exp8 = 0
            for h in range(H8):
                if (hv16 >> (h >> 1)) & 1:
                    exp8 |= 1 << h
            diff8 = (hv8 ^ exp8) & mask8
            sol_d = ct103._solve(S_decomp, diff8)
            assert sol_d is not None, "Pure-high residual neither V_eff+affine nor 16-bank C_h!"
            vc_eff = sol_d & mask_eff
            lin_m = sol_d >> H_eff
            lin_ws = [lin_wires_ordered[li] for li in ct103._bits(lin_m) if lin_wires_ordered[li] != 128]
            c_b = 1 if any(lin_wires_ordered[li] == 128 for li in ct103._bits(lin_m)) else 0
            if lin_ws or c_b:
                lin_pure_ops.append((ow, lin_ws, c_b))
            if vc_eff:
                veff_pure_targets.append((ow, vc_eff))
            rem_pure_hi16.append((ow, hv16))

    for b in range(n_active):
        hv8 = 0
        for h in range(H8):
            if (res_tmp[b] >> (8 * h)) & 1:
                hv8 |= 1 << h
        classify_pure_hi(out_wire(b), hv8)
    for wj, g_int in pure_high_b65:
        classify_pure_hi(ns + brot * wj + (brot - 1), g_int)

    # Low truth table helper (3|8)
    lo_tt = [sum((((l & idx) == idx) << (l - 1)) for l in range(1, 8)) for idx in range(1, 8)]
    S_lo = {}
    for idx_m, tt in enumerate(lo_tt):
        ct103._add(S_lo, tt, 1 << idx_m)
    lo_wire_for_bit = [0, 1, lo_w[0], 2, lo_w[1], lo_w[2], lo_w[3]]

    def low_wires_from_tt7(tt7: int) -> list[int]:
        if tt7 == 0:
            return []
        anf = ct103._solve(S_lo, tt7)
        assert anf is not None
        return [lo_wire_for_bit[b] for b in ct103._bits(anf)]

    # Dynamic-cut streaming strictly INSIDE V_eff (dimension H_eff = 106 or 138, live cap = len(base_eff) + len(hi_pool) = 83..84!)
    # Since 2*83 - 2 = 164 > 138, EVERY cut is 1-AND (0 2-ANDs, 0 recreations!)
    q_live = base_eff.copy()
    free_eff = list(base_eff.values())
    all_pair_goals = [v for (_, _, z7, Fc, Gc, _, _) in pairs_eff for v in (Fc, Gc if z7 else 0) if v]
    all_pure_goals = [vc for (_, vc) in veff_pure_targets]
    all_goals = all_pair_goals + all_pure_goals

    # Track birth history of every wire ever created in V_eff so pure-high targets are broadcast at birth!
    hist_vecs = list(base_eff.values())
    hist_wires = list(base_eff.keys())
    S_hist: dict[int, tuple[int, int]] = {}
    for idx_h, vh in enumerate(hist_vecs):
        ct103._add(S_hist, vh, 1 << idx_h)
    birth_events = []  # list of (op_index_in_em, wire_id) corresponding to hist_vecs

    # Base wires are born right now (before streaming loop)
    for w_id in hist_wires:
        birth_events.append((len(em.ops), w_id))

    # Order pairs for locality using #103's order_pairs_256 to eliminate wire re-creations!
    n_base = len(base_eff)
    cap_live = n_base + len(hi_pool)
    rng = np.random.default_rng(seed + 3800)
    anchors = []
    n_anc = 6 if H_eff <= 115 else 9
    stream_pool = list(hi_pool)

    if W_cnt > 0:
        n_pref_lock = min(W_cnt, max(8, (cap_live - n_base - n_anc - 4) // 2))
        pairs_pack = [x for (_, _, z7, Fc, Gc, _, _) in pairs_eff for x in (Fc, Gc if z7 else 0)]
        ord_arr = (ct.c_int * W_cnt)()
        ct103._lib.order_pairs_256(
            W_cnt, len(free_eff), ct103._pack256(free_eff), ct103._pack256(pairs_pack),
            n_pref_lock, 12000, ct.c_uint64(seed + 503), ord_arr,
        )
        pairs_eff = [pairs_eff[int(ord_arr[i])] for i in range(W_cnt)]
    else:
        n_pref_lock = 0

    lock_goals = [v for (_, _, z7, Fc, Gc, _, _) in pairs_eff[:n_pref_lock] for v in (Fc, Gc if z7 else 0) if v]
    suf_goals = [v for (_, _, z7, Fc, Gc, _, _) in pairs_eff[n_pref_lock:] for v in (Fc, Gc if z7 else 0) if v]
    all_goals = lock_goals + suf_goals + all_pure_goals
    unemitted = list(range(W_cnt))

    def free_wires():
        return [w for w in stream_pool if w not in q_live]

    def emit_ready():
        nonlocal unemitted
        S_cur = ct103._lookup(q_live, mask_eff)
        still = []
        done_any = 0
        for pi in unemitted:
            s_int, y7, z7, Fc, Gc, _, _ = pairs_eff[pi]
            wF = ct103._solve(S_cur, Fc) if Fc else 0
            wG = ct103._solve(S_cur, Gc) if (z7 and Gc) else 0
            if wF is not None and wG is not None:
                targets = [out_wire(b) for b in ct103._bits(s_int)]
                if z7 == 0:
                    c_v = 1 if (wF >> 128) & 1 else 0
                    em.emit_product_fanout(low_wires_from_tt7(y7), 0, [w for w in ct103._bits(wF) if w != 128], c_v, targets)
                else:
                    c_u = 1 if (wG >> 128) & 1 else 0
                    c_v = 1 if (wF >> 128) & 1 else 0
                    U = [w for w in ct103._bits(wG) if w != 128] + low_wires_from_tt7(y7)
                    V = [w for w in ct103._bits(wF) if w != 128] + low_wires_from_tt7(z7)
                    em.emit_product_fanout(U, c_u, V, c_v, targets)
                done_any += 1
            else:
                still.append(pi)
        unemitted = still
        return done_any

    def create_1and_eff(wa: int, wb: int, prod: int):
        fw = free_wires()
        assert fw
        tw = fw[0]
        c_u = 1 if (wa >> 128) & 1 else 0
        c_v = 1 if (wb >> 128) & 1 else 0
        U = [w for w in ct103._bits(wa) if w != 128]
        V = [w for w in ct103._bits(wb) if w != 128]
        em.emit_product_to_target(U, c_u, V, c_v, tw)
        q_live[tw] = prod & mask_eff
        if ct103._add(S_hist, prod & mask_eff, 1 << len(hist_vecs)) is None:
            hist_vecs.append(prod & mask_eff)
            hist_wires.append(tw)
            birth_events.append((len(em.ops), tw))
        return tw

    def release_one_eff(protect_vecs: list[int]):
        phi = ct103._choose_release_phi(list(q_live.values()), protect_vecs, free_eff, H_eff)
        hits = [w for w, v in q_live.items() if (v & phi).bit_count() & 1]
        assert hits and min(hits) in set(stream_pool)
        t = hits[0]
        for w in hits[1:]:
            q_live[w] ^= q_live[t]
            em.add("CX", t, w)
        m_ev = ct103._measure_single_quad(q_live, t, H_eff)
        assert m_ev is not None, f"Subalgebra single HMR failed at |q|={len(q_live)}"
        em.emit_hmr_repair(m_ev[1], m_ev[2])

    # Pre-seed quadratic monomials over base_eff wires (only until 2*d - 2 >= H_eff - len(need) + 4)
    base_nc = [w for w in base_eff if w != 128]
    quad_cands = list(combinations(base_nc, 2))
    qc_idx = 0
    stream_2and = 0

    emit_ready()
    # Phase 1: Fill live pool cleanly with 1-AND cuts into lock_goals FIRST (anchors from suf_goals!)
    while unemitted and len(q_live) < cap_live:
        S_cur = ct103._lookup(q_live, mask_eff)
        if len(anchors) < n_anc:
            goal_src = suf_goals + all_pure_goals + lock_goals
        else:
            rem_lk = []
            St_l = S_cur.copy()
            for v in lock_goals:
                if ct103._add(St_l, v, 0) is None:
                    rem_lk.append(v)
            goal_src = rem_lk if rem_lk else all_goals
        rem_g = []
        St = S_cur.copy()
        for v in goal_src:
            if ct103._add(St, v, 0) is None:
                rem_g.append(v)
        if not rem_g:
            break
        d_cur = len(q_live)
        def_est = H_eff - (2 * d_cur - 2) - len(rem_g)
        cand = None
        if def_est <= 16:
            bud = 1 << max(10, min(17, def_est + 6))
            cand = ct103._steer_cut_call(H_eff, q_live, rem_g, rng, bud, 1, z0_mask=0)
        if cand is not None:
            create_1and_eff(cand[0], cand[1], cand[2])
            if len(anchors) < n_anc:
                anchors.append(cand[2] & mask_eff)
        else:
            added_q = False
            while qc_idx < len(quad_cands):
                w1, w2 = quad_cands[qc_idx]
                qc_idx += 1
                prod = (q_live[w1] & q_live[w2]) & mask_eff
                if ct103._solve(S_cur, prod) is None:
                    create_1and_eff(1 << w1, 1 << w2, prod)
                    if len(anchors) < n_anc:
                        anchors.append(prod)
                    added_q = True
                    break
            if not added_q:
                keys = [w for w in q_live if w != 128]
                for _ in range(256):
                    w1, w2 = int(rng.choice(keys)), int(rng.choice(keys))
                    if w1 == w2:
                        continue
                    prod = (q_live[w1] & q_live[w2]) & mask_eff
                    if ct103._solve(S_cur, prod) is None:
                        create_1and_eff(1 << w1, 1 << w2, prod)
                        if len(anchors) < n_anc:
                            anchors.append(prod)
                        break
        emit_ready()

    # Phase 2: Committed-Batch Zero-Recreation Streaming inside H_eff (0 2-ANDs, ~0 recreations!)
    committed = [pi for pi in range(n_pref_lock) if pi in set(unemitted)]

    def pick_committed(S_cur, dead_avail: int) -> list[int]:
        St_all = S_cur.copy()
        for pi in unemitted:
            _, _, z7, Fc, Gc, _, _ = pairs_eff[pi]
            if Fc: ct103._add(St_all, Fc, 0)
            if z7 and Gc: ct103._add(St_all, Gc, 0)
        if len(St_all) - len(S_cur) <= max(dead_avail, 0):
            return list(unemitted)
        cap_k = max(dead_avail, 2)
        S_b = S_cur.copy()
        chosen = []
        used = set()
        changed = True
        while changed:
            changed = False
            for pi in unemitted:
                if pi in used: continue
                _, _, z7, Fc, Gc, _, _ = pairs_eff[pi]
                add_c = int(Fc != 0 and ct103._solve(S_b, Fc) is None)
                St_t = S_b.copy()
                if Fc: ct103._add(St_t, Fc, 0)
                if z7 and Gc and ct103._solve(St_t, Gc) is None: add_c += 1
                if add_c <= 1 and (len(S_b) - len(S_cur) + add_c) <= cap_k:
                    if Fc: ct103._add(S_b, Fc, 0)
                    if z7 and Gc: ct103._add(S_b, Gc, 0)
                    chosen.append(pi); used.add(pi); changed = True
        for pi in unemitted:
            if pi in used: continue
            _, _, z7, Fc, Gc, _, _ = pairs_eff[pi]
            St_t = S_b.copy()
            if Fc: ct103._add(St_t, Fc, 0)
            if z7 and Gc: ct103._add(St_t, Gc, 0)
            if len(St_t) - len(S_cur) <= cap_k:
                S_b = St_t; chosen.append(pi); used.add(pi)
                if len(S_b) - len(S_cur) == cap_k: break
        return chosen or [unemitted[0]]

    while unemitted:
        if emit_ready():
            committed = [pi for pi in committed if pi in set(unemitted)]
            continue
        S_cur = ct103._lookup(q_live, mask_eff)
        R_vecs = free_eff + [v for pi in unemitted for v in (pairs_eff[pi][3], pairs_eff[pi][4] if pairs_eff[pi][2] else 0) if v]
        keep = ct103._intersect_spans(list(q_live.values()), R_vecs, H_eff)
        dead_avail = len(q_live) - len(ct103._span(anchors + keep))
        committed = [pi for pi in committed if pi in set(unemitted)]
        if not committed:
            committed = pick_committed(S_cur, dead_avail)
        ready_halves = []
        for pi in committed:
            _, _, z7, Fc, Gc, _, _ = pairs_eff[pi]
            hasF = (Fc == 0) or (ct103._solve(S_cur, Fc) is not None)
            hasG = (z7 == 0) or (Gc == 0) or (ct103._solve(S_cur, Gc) is not None)
            if hasF and not hasG and Gc: ready_halves.append(Fc)
            elif hasG and not hasF and Fc: ready_halves.append(Gc)
        if len(q_live) >= cap_live:
            release_one_eff(anchors + ready_halves + keep)
        S_cur = ct103._lookup(q_live, mask_eff)
        miss = []
        b1 = []
        St = S_cur.copy()
        for pi in committed:
            _, _, z7, Fc, Gc, _, _ = pairs_eff[pi]
            hasF = (Fc == 0) or (ct103._solve(S_cur, Fc) is not None)
            hasG = (z7 == 0) or (Gc == 0) or (ct103._solve(S_cur, Gc) is not None)
            if hasF and not hasG:
                b1.append(Gc)
                if ct103._add(St, Gc, 0) is None: miss.append(Gc)
            elif hasG and not hasF:
                b1.append(Fc)
                if ct103._add(St, Fc, 0) is None: miss.append(Fc)
            else:
                for v in (Fc, Gc if z7 else 0):
                    if v and ct103._add(St, v, 0) is None: miss.append(v)
        cand = ct103._steer_cut_call(H_eff, q_live, b1[:1], rng, 16384, 1, z0_mask=0) if b1 else None
        if cand is None and miss:
            cand = ct103._steer_cut_call(H_eff, q_live, miss, rng, 65536, 1, z0_mask=0)
        if cand is not None:
            create_1and_eff(cand[0], cand[1], cand[2])
        else:
            g2 = ct103._coset_2and_call(H_eff, q_live, miss[:1], rng, max_tries=32)
            assert g2 is not None
            fw = free_wires(); tw = fw[0]
            for wa, wb in ((g2[0], g2[1]), (g2[2], g2[3])):
                c_u = 1 if (wa >> 128) & 1 else 0
                c_v = 1 if (wb >> 128) & 1 else 0
                em.emit_product_to_target([w for w in ct103._bits(wa) if w != 128], c_u, [w for w in ct103._bits(wb) if w != 128], c_v, tw)
            q_live[tw] = g2[4] & mask_eff
            if ct103._add(S_hist, g2[4] & mask_eff, 1 << len(hist_vecs)) is None:
                hist_vecs.append(g2[4] & mask_eff)
                hist_wires.append(tw)
                birth_events.append((len(em.ops), tw))
            stream_2and += 1
        emit_ready()
        committed = [pi for pi in committed if pi in set(unemitted)]

    # Phase 3: Finish any missing V_eff pure-high targets
    while True:
        miss_p = [vc for (_, vc) in veff_pure_targets if ct103._solve(S_hist, vc) is None]
        if not miss_p:
            break
        if len(q_live) >= cap_live:
            release_one_eff(anchors)
        cand = ct103._steer_cut_call(H_eff, q_live, miss_p, rng, 65536, 1, z0_mask=0)
        assert cand is not None
        create_1and_eff(cand[0], cand[1], cand[2])

    # Broadcast V_eff pure-high targets at the exact birth point of each hist wire (0 CCX!)
    adds_by_idx: dict[int, list[int]] = {}
    for ow, vc in veff_pure_targets:
        sol = ct103._solve(S_hist, vc)
        assert sol is not None
        for idx_h in ct103._bits(sol):
            adds_by_idx.setdefault(idx_h, []).append(ow)
    for idx_h in sorted(adds_by_idx.keys(), reverse=True):
        op_pos, w_src = birth_events[idx_h]
        ins = [("X", ow) if w_src == 128 else ("CX", w_src, ow) for ow in adds_by_idx[idx_h]]
        em.ops[op_pos:op_pos] = ins

    # Emit pure-low residuals (0 CCX!) and affine A*h pure-high residuals (0 CCX!)
    for b in range(n_active):
        ow = out_wire(b)
        low_b = res_tmp[b] & 255
        c0 = low_b & 1
        lo_nc = (low_b ^ (255 if c0 else 0)) >> 1
        if lo_nc:
            em.emit_linear_xor(low_wires_from_tt7(lo_nc), 0, ow)
    for ow, lin_ws, c_b in lin_pure_ops:
        em.emit_linear_xor(lin_ws, c_b, ow)

    # Terminal combo-HMR for all streaming scratch wires back to base_eff!
    for _ in range(12):
        sched = ct103.combo_hmr_schedule(base_eff, q_live, H_eff)
        if sched is not None:
            break
        if len(q_live) >= cap_live:
            release_one_eff(anchors)
        S_cur = ct103._lookup(q_live, mask_eff)
        keys = [w for w in q_live if w != 128]
        for _ in range(512):
            w1, w2 = int(rng.choice(keys)), int(rng.choice(keys))
            if w1 == w2:
                continue
            prod = (q_live[w1] & q_live[w2]) & mask_eff
            if ct103._solve(S_cur, prod) is None:
                create_1and_eff(1 << w1, 1 << w2, prod)
                anchors.append(prod)
                break
    assert sched is not None, "Subalgebra combo-HMR failed!"
    for ev in sched:
        if ev[0] == "C":
            em.add("CX", ev[1], ev[2])
        else:
            em.emit_hmr_repair(ev[1], ev[2])

    # Uncompute base_gen_stack and 4 low wires in reverse!
    for tw, U, c_u, V, c_v in reversed(base_gen_stack):
        em.emit_hmr_repair(tw, _hmr_product_repair_terms(U, c_u, V, c_v))
    em.emit_hmr_repair(lo_w[3], [(lo_w[0], 2)])
    em.emit_hmr_repair(lo_w[2], [(1, 2)])
    em.emit_hmr_repair(lo_w[1], [(0, 2)])
    em.emit_hmr_repair(lo_w[0], [(0, 1)])

    hi_ccx_total = em.ccx_count - lo_ccx - W_cnt

    # Optional arbitrary per-bank C_h pure-high stage!
    extra_ph_ccx = 0
    if rem_pure_hi16:
        extra_ph_ccx = _append_pure_high_perbank_stage(
            em, A, H16, rem_pure_hi16, list(range(first_scr, 128)), ns=ns, seed=seed
        )

    if sign_cx_mask:
        em.emit_sign_pair_cx(sign_cx_mask)

    raw_kmb = encode_kmb(em.ops, ns=ns, brot=brot, J=J, qubit_cap=128)
    v_info = verify_kmb_full(
        raw_kmb, A, prev_J, next_J,
        ns=ns, brot=brot, J=J,
        strict_xor=True,
        run_mutations=True,
        run_kickmix=run_kickmix,
        shots_per_address=shots_per_address,
        seed=seed,
    )
    return dict(
        engine="subalg_stream_38",
        A=A, K=K, H_eff=H_eff, r_mix=r_mix,
        hi_ccx=hi_ccx_total, lo_ccx=lo_ccx, writes_ccx=W_cnt, extra_ph_ccx=extra_ph_ccx,
        stream_2and=stream_2and,
        ccx=em.ccx_count, nq=v_info["nq"],
        elapsed_s=round(time.perf_counter() - t0, 2),
        verify=v_info, kmb=raw_kmb,
    )


def project_official_score(shape_tag: str, ccx_per_loader: int, lam_eff: float = 46.95) -> dict:
    if shape_tag == "15_95_29":
        R, B, C = 15, 95, 29
    elif shape_tag == "24_63_24":
        R, B, C = 24, 63, 24
    else:
        raise ValueError(shape_tag)
    hc = heuristic_costs(76, R, B, C, 7)
    T_nl = hc["toffoli"]
    Q_tot = hc["persistent_qubits"] + 35 + max(hc["temporary_qubits"], 82)
    P_pass = 15 * ccx_per_loader
    T_tot = T_nl + 2 * P_pass
    score_m = lam_eff * Q_tot * T_tot / 1e6
    return dict(
        T_nl=T_nl, Q_tot=Q_tot, P_pass=P_pass, T_tot=T_tot,
        lambda_eff_assumed=lam_eff, projected_score_M=round(score_m, 3),
        sub_200M=(score_m < 200.0),
    )


def main():
    out_dir = WORK_DIR / "kmb_verified"
    out_dir.mkdir(exist_ok=True)
    log_path = WORK_DIR / "test2_compiler.jsonl"
    done = set()
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                done.add((d["shape"], d["K"], d["r_mix"], d["pure_high_mode"], d["engine"]))

    configs = []
    for shape_tag, A in (("15_95_29", 1501), ("24_63_24", 1588)):
        for K in (32, 48, 64):
            # Affine A*h across active ranks r = 30, 24, 20, 16 (and 35 at K=32!)
            ranks = (30, 24, 20, 16, 35) if K == 32 else (30, 24, 20, 16)
            for r_mix in ranks:
                configs.append((shape_tag, A, K, r_mix, "affine"))
            # Arbitrary per-bank pure-high C_h at r = 30 and r = 16
            for r_mix in (30, 16):
                configs.append((shape_tag, A, K, r_mix, "perbank"))

    for shape_tag, A, K, r_mix, ph_mode in configs:
        prev_J, next_J = make_synthetic_kbank_transition(
            A, K, r_mix=r_mix, pure_high_mode=ph_mode, seed=11600 + A + 10 * K + r_mix + (0 if ph_mode == "affine" else 7)
        )
        engines_to_try = []
        if K == 32:
            engines_to_try.append("compact_38_k32")
            engines_to_try.append("compact_47_k")
        else:
            engines_to_try.append("subalg_stream_38")
            engines_to_try.append("compact_47_k")

        for eng in engines_to_try:
            if (shape_tag, K, r_mix, ph_mode, eng) in done:
                continue
            if eng == "compact_38_k32":
                res = compile_compact_38_k32(prev_J, next_J, seed=116, shots_per_address=64, run_kickmix=True)
            elif eng == "compact_47_k":
                res = compile_compact_47_k(prev_J, next_J, K, seed=116, shots_per_address=64, run_kickmix=True)
            else:
                res = compile_subalg_stream_38(prev_J, next_J, K, seed=116, shots_per_address=64, run_kickmix=True)

            kmb_name = f"kmb_{shape_tag}_K{K}_r{r_mix}_{ph_mode}_{eng}.kmb"
            (out_dir / kmb_name).write_bytes(res["kmb"])
            proj_4695 = project_official_score(shape_tag, res["ccx"], lam_eff=46.95)
            proj_4686 = project_official_score(shape_tag, res["ccx"], lam_eff=46.86)
            rec = {
                "experiment": "test2_compiler",
                "status": "VERIFIED_64SHOT_KICKMIX_STRICT_XOR",
                "shape": shape_tag,
                "A": A,
                "K": K,
                "r_mix": r_mix,
                "actual_r_mix": res["r_mix"],
                "pure_high_mode": ph_mode,
                "engine": eng,
                "ccx": res["ccx"],
                "hi_ccx": res["hi_ccx"],
                "lo_ccx": res["lo_ccx"],
                "writes_ccx": res["writes_ccx"],
                "extra_ph_ccx": res["extra_ph_ccx"],
                "nq": res["nq"],
                "kmb_file": kmb_name,
                "sha256": res["verify"]["sha256"],
                "kickmix_shots_per_dir": res["verify"]["kickmix_shots_per_dir"],
                "mutations_rejected": f"{res['verify']['mutations_rejected']}/{res['verify']['mutations_total']}",
                "arb_z_probes": res["verify"]["arb_z_probes_passed"],
                "proj_4695": proj_4695,
                "proj_4686": proj_4686,
                "elapsed_s": res["elapsed_s"],
                "peak_rss_mb": round(peak_rss_mb(), 1),
            }
            print(json.dumps(rec), flush=True)
            with open(log_path, "a") as fp:
                fp.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()

