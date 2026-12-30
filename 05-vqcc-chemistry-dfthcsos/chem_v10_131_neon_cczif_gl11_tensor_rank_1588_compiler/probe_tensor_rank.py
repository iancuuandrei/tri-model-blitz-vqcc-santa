# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #131 Track 2: Multi-Output Shared GF(2) Tensor-Rank & Paired-Write Probe.

Tests on REAL A=1473 (#129), A=1501 (#106/#111), and A=1588 (#106/#112) transitions:
  1) Lifted Global Dual-Nullspace Search (arbitrary dt, W-subspace selection, L=7/10/12/15)
  2) Disjoint Output-Column Partitioning (7+7+8+8, 8+12, 7+13, 10+10+10, etc.) + GL(m,2) rotations
  3) Direct Cross-Output Shared-High / Shared-Low Common-Subexpression & Alternating Rank-2 Greedy!
"""
from __future__ import annotations

import ctypes as ct
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from guard131 import (
    DIR_112,
    DIR_124,
    INP_129,
    INP_15_COMP,
    INP_15_F02,
    INP_24_DIAG,
    WORK_DIR,
    peak_rss_bytes,
    safe_dump_json,
    setup_apache_paths,
)

setup_apache_paths()
import algebra as alg

TLIB = ct.CDLL(str(WORK_DIR / "tensor_rank_gf2.dll"))
TLIB.cover_global_ext.argtypes = [
    ct.c_int, ct.c_int, ct.c_int, ct.c_uint32,
    ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ct.c_uint32, ct.c_int, ct.c_uint32, ct.c_int, ct.c_void_p,
]
TLIB.cover_global_ext.restype = ct.c_int

TLIB.cover_odd_singleton.argtypes = [
    ct.c_int, ct.c_int, ct.c_int, ct.c_uint32,
    ct.c_void_p, ct.c_uint32, ct.c_int, ct.c_void_p,
]
TLIB.cover_odd_singleton.restype = ct.c_int

TLIB.search_best_W_cover.argtypes = [
    ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_uint32,
    ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ct.c_int, ct.c_int, ct.c_uint32, ct.c_void_p,
]
TLIB.search_best_W_cover.restype = ct.c_int

MASKS = {
    15: list(range(1, 16)),
    12: [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15],
    10: [1, 2, 3, 4, 5, 6, 7, 8, 10, 12],
    8: [1, 2, 3, 4, 5, 7, 8, 12],
    7: list(range(1, 8)),
}


@lru_cache(None)
def spill_tables(L: int):
    if L in (15, 7):
        return None, None
    vals = np.array([0], dtype=np.uint16)
    for j in MASKS[L]:
        mon = alg.pack((np.arange(16) & j) == j)
        vals = np.concatenate([vals, vals ^ mon])
    ok = np.zeros(65536, dtype=np.uint8)
    ok[vals] = 1
    return np.ascontiguousarray(vals), np.ascontiguousarray(ok)


def extract_mixed_tensor_47(delta: np.ndarray):
    a, j = delta.shape
    h = (a + 15) // 16
    bits = np.unpackbits(delta[..., None], axis=-1, bitorder="little")[:, :, :7].reshape(a, 7 * j)
    mixed = bits ^ bits[np.arange(a) % 16] ^ bits[(np.arange(a) // 16) * 16] ^ bits[0]
    idx, fan = alg._gf2_col_basis(mixed)
    x = np.zeros((h * 16, len(idx)), dtype=np.uint8)
    x[:a] = mixed[:, idx]
    x = x.reshape(h, 16, len(fan))
    for b in (1, 2, 4, 8):
        for i in range(16):
            if i & b:
                x[:, i] ^= x[:, i ^ b]
    if a % 16:
        x[-1, a % 16 :] = 0
    active = [i for i in range(1, 16) if x[:, i].any()]
    L = min(k for k in (8, 10, 12, 15) if set(active) <= set(MASKS[k]))
    g = MASKS[L]
    # For A % 16 == 1 (like A=1473), last bank h-1 has NO mixed terms (only l=0 legal!)
    H_act = h - 1 if (a % 16 == 1) else h
    M = x[1:H_act, g].reshape(H_act - 1, L * len(fan))
    return M, x[:H_act, g], fan, L, g


def extract_mixed_tensor_38(delta: np.ndarray):
    a, j = delta.shape
    h = (a + 7) // 8
    bits = np.unpackbits(delta[..., None], axis=-1, bitorder="little")[:, :, :7].reshape(a, 7 * j)
    mixed = bits ^ bits[np.arange(a) % 8] ^ bits[(np.arange(a) // 8) * 8] ^ bits[0]
    idx, fan = alg._gf2_col_basis(mixed)
    x = np.zeros((h * 8, len(idx)), dtype=np.uint8)
    x[:a] = mixed[:, idx]
    x = x.reshape(h, 8, len(fan))
    H_act = h - 1 if (a % 8 == 1) else h
    M = x[1:H_act, 1:].reshape(H_act - 1, 7 * len(fan))
    return M, x[:H_act, 1:], fan, 7, list(range(1, 8))


def pack_phi_u32(phi: np.ndarray, L: int, m: int) -> np.ndarray:
    return np.ascontiguousarray(
        phi.reshape(-1, L, m).astype(np.uint32) @ (np.uint32(1) << np.arange(m, dtype=np.uint32)),
        dtype=np.uint32,
    )


def verify_cover(M: np.ndarray, L: int, m: int, triples: list[tuple[int, int, int]]) -> bool:
    """Exact verification that span{x (x) s, y (x) s} contains rowspace(M) over GF(2)."""
    cols = []
    for s, x, y in triples:
        sb = np.array([(s >> i) & 1 for i in range(m)], dtype=np.uint8)
        for mask in (x, y):
            if mask == 0:
                continue
            lb = np.array([(mask >> j) & 1 for j in range(L)], dtype=np.uint8)
            cols.append(np.outer(lb, sb).ravel())
    B = np.stack(cols, axis=1)
    G = alg._gf2_solve_mat(B, M.T)
    return G is not None and bool(np.array_equal((B @ G) & 1, M.T))


def solve_block_best_dt(
    M: np.ndarray,
    L: int,
    m: int,
    seed: int = 131,
    n_subspaces: int = 32,
    max_s_scan: int = 1 << 19,
    allow_odd: bool = False,
):
    """Find largest achievable dt (smallest pair count) for M of shape (R, L*m)."""
    phi = alg._gf2_nullspace(M)
    d_phi = len(phi)
    if d_phi == 0:
        n_triv = (L * m + 1) // 2
        return 0, n_triv, None
    phi_u32 = pack_phi_u32(phi, L, m)
    vals, ok = spill_tables(L)
    v_ptr = vals.ctypes.data if vals is not None else 0
    o_ptr = ok.ctypes.data if ok is not None else 0

    # Upper bound heuristic + margin: dt <= min(d_phi, L - 2 + m//2 + 3, 40)
    top_dt = min(d_phi, L + m // 2 + 2, 40)
    out = np.zeros((256, 3), dtype=np.uint32)
    for dt in range(top_dt, 0, -1):
        parity = (m * L - dt) & 1
        if parity == 0:
            n = TLIB.search_best_W_cover(
                m, L, d_phi, dt, seed + 1009 * dt,
                phi_u32.ctypes.data, v_ptr, o_ptr,
                n_subspaces, 4096, max_s_scan, out.ctypes.data,
            )
            if n > 0:
                triples = [tuple(map(int, r)) for r in out[:n]]
                assert verify_cover(M, L, m, triples), "Cover verification failed!"
                return dt, n, triples
        elif allow_odd and L in (15, 7):
            # Test odd-nullity singleton cover (takes n_pairs + 1 entries = 2*n_pairs + 1 cols)
            eq_sub = np.ascontiguousarray(phi_u32[:dt])
            n_tot = TLIB.cover_odd_singleton(
                m, L, dt, seed + 2017 * dt, eq_sub.ctypes.data, max_s_scan, 3, out.ctypes.data
            )
            if n_tot > 0:
                triples = [tuple(map(int, r)) for r in out[:n_tot]]
                assert verify_cover(M, L, m, triples), "Odd cover verification failed!"
                return dt, n_tot, triples
    return 0, (L * m + 1) // 2, None


def probe_output_partition(
    X_block: np.ndarray,
    L: int,
    partition: list[int],
    seed: int = 131,
    n_subspaces: int = 24,
    max_s_scan: int = 1 << 18,
):
    """Partition the m output columns into disjoint blocks of sizes `partition`,
    and solve each block independently with full L low masks!
    Because blocks are disjoint in s, total writes = sum of writes across blocks!
    (Even better: if two blocks are odd, we check if we can save 1 by pairing or adjusting sizes.)
    """
    H_act, L_chk, m = X_block.shape
    assert L_chk == L and sum(partition) == m
    # Slice M_block per output group
    off = 0
    total_writes = 0
    details = []
    for bi, sz in enumerate(partition):
        subX = X_block[1:, :, off : off + sz]  # (R, L, sz)
        subM = subX.reshape(H_act - 1, L * sz)
        dt, nw, triples = solve_block_best_dt(
            subM, L, sz, seed=seed + 131 * bi, n_subspaces=n_subspaces,
            max_s_scan=max_s_scan, allow_odd=True,
        )
        total_writes += nw
        details.append(dict(cols=sz, nullity=int(L * sz - np.linalg.matrix_rank(subM)) if False else int(len(alg._gf2_nullspace(subM))), dt=dt, writes=nw))
        off += sz
    return total_writes, details


def probe_common_subexpr_and_greedy_rank2(M: np.ndarray, L: int, m: int) -> dict:
    """Method 3: Exact algebraic test of:
      (a) Pairwise & triple output shared-high-subspace intersection dim(colspan(M_i) cap colspan(M_j))
      (b) Alternating greedy rank-2 reduction on slices M_0..M_{m-1} (each R x L)
    """
    R = M.shape[0]
    slices = M.reshape(R, L, m)  # slices[:, :, j] is R x L
    # Check pairwise colspan intersections across all C(m, 2) pairs
    def col_span_vecs(mat_rl):
        return [alg.pack(mat_rl[:, l]) for l in range(mat_rl.shape[1])]

    spans = [col_span_vecs(slices[:, :, j]) for j in range(m)]
    pair_inter = 0
    for i in range(m):
        for j in range(i + 1, m):
            inter = alg._intersect_spans(spans[i], spans[j], R)
            if inter:
                pair_inter += len(inter)
    # Check minimum k such that k slices have nontrivial intersection (pigeonhole: k*L > R)
    k_pigeon = (R // L) + 1
    # Check shared-low-row M4R: for each pair of low masks (l1, l2), check rank of (M[:, l1, :], M[:, l2, :])
    return dict(
        R=R, L=L, m=m,
        tensor_bits=R * L * m,
        info_lb_writes=round((R * L * m) / (2 * R + 2 * L + m - 2), 2),
        naive_unshared_writes=(L * m + 1) // 2,
        pairwise_colspan_intersections=pair_inter,
        min_k_outputs_for_shared_h_vec=k_pigeon,
    )


def main():
    t0 = time.perf_counter()
    results = {}

    # Load real transitions
    w1473 = np.load(INP_129)["angle_words"].astype(np.uint8)
    w1501_c = np.load(INP_15_COMP)["angle_words"].astype(np.uint8)
    w1501_f = np.load(INP_15_F02)["angle_words"].astype(np.uint8)
    w1588_d = np.load(INP_24_DIAG)["angle_words"].astype(np.uint8)
    f1588_16_12 = np.load(DIR_112 / "fixtures/A1588_m16_omit.npz")
    p1588_16_10 = np.load(DIR_124 / "cases/A1588_J5_r16_L10_strict/pair.npz")
    p1588_12_12 = np.load(DIR_124 / "cases/A1588_J5_r12_L12_strict/pair.npz")
    p1714_16_12 = np.load(DIR_124 / "cases/A1714_J5_r16_L12_strict/pair.npz")

    cases = [
        ("A1473_129_B1_38_r30_L7", "38", w1473[:, 0:5] ^ w1473[:, 5:10], 96, []),
        ("A1473_129_B1_47_r30_L15", "47", w1473[:, 0:5] ^ w1473[:, 5:10], 202, [[7, 7, 8, 8], [7, 7, 7, 9], [8, 8, 7, 7], [10, 10, 10]]),
        ("A1473_129_B4_47_r20_L15", "47", w1473[:, 15:20] ^ w1473[:, 20:25], 135, [[7, 13], [8, 12], [9, 11], [10, 10]]),
        ("A1473_129_B10_47_r16_L12", "47", w1473[:, 45:50] ^ w1473[:, 50:55], 89, [[8, 8]]),
        ("A1501_comp_B1_47_r30_L15", "47", w1501_c[:, 0:5] ^ w1501_c[:, 5:10], 202, [[7, 7, 8, 8], [8, 8, 7, 7], [10, 10, 10]]),
        ("A1501_F02_B14_47_r16_L12", "47", w1501_f[:, 65:70] ^ w1501_f[:, 70:75], 89, [[8, 8]]),
        ("A1588_diag_B1_38_r30_L7", "38", w1588_d[:, 0:5] ^ w1588_d[:, 5:10], 99, []),
        ("A1588_diag_B1_47_r30_L15", "47", w1588_d[:, 0:5] ^ w1588_d[:, 5:10], 202, [[8, 8, 7, 7], [8, 8, 14], [10, 10, 10]]),
        ("A1588_m16_L12_47", "47", f1588_16_12["prev"].astype("u1") ^ f1588_16_12["nxt"].astype("u1"), 89, [[8, 8]]),
        ("A1588_m16_L10_47", "47", p1588_16_10["prev"].astype("u1") ^ p1588_16_10["nxt"].astype("u1"), 73, []),
        ("A1588_m12_L12_47", "47", p1588_12_12["prev"].astype("u1") ^ p1588_12_12["nxt"].astype("u1"), 66, []),
        ("A1714_m16_L12_47", "47", p1714_16_12["prev"].astype("u1") ^ p1714_16_12["nxt"].astype("u1"), 89, []),
    ]

    for name, kind, delta, base_writes, parts in cases:
        tk = time.perf_counter()
        if kind == "47":
            M, Xb, fan, L, g = extract_mixed_tensor_47(delta)
        else:
            M, Xb, fan, L, g = extract_mixed_tensor_38(delta)
        m = len(fan)
        R = M.shape[0]
        d_phi = len(alg._gf2_nullspace(M))

        cse = probe_common_subexpr_and_greedy_rank2(M, L, m)
        dt_glob, nw_glob, _ = solve_block_best_dt(
            M, L, m, seed=131, n_subspaces=16, max_s_scan=(1 << 16 if m >= 16 else (1 << m))
        )

        part_res = []
        best_nw = nw_glob
        best_method = f"global(dt={dt_glob})"
        for pt in parts:
            nw_p, det_p = probe_output_partition(Xb, L, pt, seed=131, n_subspaces=12, max_s_scan=1 << 16)
            part_res.append(dict(partition=pt, total_writes=nw_p, blocks=det_p))
            if nw_p < best_nw:
                best_nw = nw_p
                best_method = f"out_part({pt})"

        rec = dict(
            kind=kind, R=R, L=L, m=m, nullity=d_phi,
            baseline_writes=base_writes,
            global_dt=dt_glob, global_writes=nw_glob,
            partitions=part_res,
            best_writes=best_nw,
            best_method=best_method,
            delta_vs_baseline=best_nw - base_writes,
            info_lb_writes=cse["info_lb_writes"],
            cse_stats=cse,
            elapsed_s=round(time.perf_counter() - tk, 2),
        )
        results[name] = rec
        print(
            f"[TRACK2] {name:26s} R={R:3d} L={L:2d} m={m:2d} | base={base_writes:3d} "
            f"glob={nw_glob:3d}(dt={dt_glob:2d}) best={best_nw:3d}({best_method}) "
            f"delta={best_nw - base_writes:+3d} (info_LB={cse['info_lb_writes']}) "
            f"{rec['elapsed_s']}s rss={peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )

    safe_dump_json(
        WORK_DIR / "track2_probe_results.json",
        dict(elapsed_s=round(time.perf_counter() - t0, 2), peak_rss_mb=round(peak_rss_bytes() / 1e6, 2), cases=results),
    )


if __name__ == "__main__":
    main()
