"""synth_quad_k_clfs.py — Exact Depth-1 Symplectic-Rank GF(2) Quadratic Synthesizer for c8_end, f8_div2, f9_ho!
By Dickson's Theorem over GF(2), ANY quadratic Boolean function f(x) = c0 ^ l^T x ^ sum_{i<j} Q_{ij} x_i x_j
decomposes into EXACTLY r = rank(Q + Q^T) / 2 disjoint LEAF ANDs:
    f(x) = L_0(x) ^ (A_1(x) & B_1(x)) ^ ... ^ (A_r(x) & B_r(x))
which requires:
  - ZERO internal temporary ancilla wires!
  - STRICTLY r Toffolis forward (even with 0 clean tmps)!
  - STRICTLY 0 Toffolis to erase via HMR + r conditional CZs!
"""
from __future__ import annotations

import os
import json
import sys
import time
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import norm_root_m
from verify_ho_c18_h4_3m import eval_2zone_ho_h4
from synth_bool import BoolNet, BoolNode


def gf2_rank_u64(rows_int: list[int]) -> int:
    basis = []
    for r in rows_int:
        v = r
        for b in basis:
            # Find MSB of b
            lb = b.bit_length() - 1
            if (v >> lb) & 1:
                v ^= b
        if v:
            basis.append(v)
            basis.sort(reverse=True)
    return len(basis)


def symplectic_decompose(k: int, Q_upper: np.ndarray) -> tuple[list[tuple[list[int], list[int]]], list[int]]:
    """Exact Dickson decomposition of quadratic form sum_{i<j} Q_upper[i,j] x_i x_j over GF(2).
    Returns (list of (lin_a, lin_b) pairs, residual linear terms).
    """
    A = (Q_upper ^ Q_upper.T).astype(np.uint8)
    # Track basis vectors as rows of B (each row is a linear form in original x_0..x_{k-1}, initially identity)
    # Using exact symplectic elimination: while A != 0, pick (i, j) with A[i,j] == 1:
    # Let u = row i of A (Wait: A[i,:] is linear form a_i(x); A[j,:] is linear form a_j(x)!)
    # Check identity!
    #   Let L1 = sum_m A[i, m] x_m  (contains x_j since A[i,j]=1, does NOT contain x_i since A[i,i]=0)
    #   Let L2 = sum_m A[j, m] x_m  (contains x_i since A[j,i]=1, does NOT contain x_j since A[j,j]=0)
    #   Consider product P = L1 * L2 = (x_j + u) * (x_i + v) where u = L1 ^ x_j, v = L2 ^ x_i:
    #   Wait: quadratic part of L1 * L2 has skew-symmetric matrix:
    #     B_{ab} = L1_a L2_b ^ L2_a L1_b!
    #   Check row i of B: since L1_i = 0, L2_i = 1 => B_{i, b} = L1_b = A[i, b]!!
    #   Check row j of B: since L1_j = 1, L2_j = 0 => B_{j, b} = L2_b = A[j, b]!!
    #   SO A' = A ^ B HAS BOTH ROW i, COL i, ROW j, COL j IDENTICALLY ZERO, AND rank(A') = rank(A) - 2!!
    #   And diagonal terms of L1 * L2: sum_m (L1_m & L2_m) * x_m^2 = sum_m (L1_m & L2_m) * x_m (purely linear!)!
    #   EXACT 6-LINE DICKSON ALGORITHM!!
    pairs = []
    lin_fix = np.zeros(k, dtype=np.uint8)
    while True:
        nz = np.argwhere(A)
        if len(nz) == 0:
            break
        i, j = int(nz[0, 0]), int(nz[0, 1])
        L1 = A[i].copy()
        L2 = A[j].copy()
        pairs.append((np.nonzero(L1)[0].tolist(), np.nonzero(L2)[0].tolist()))
        # Subtract quadratic part B = (L1[:,None] & L2[None,:]) ^ (L2[:,None] & L1[None,:])
        B = (L1[:, None] & L2[None, :]) ^ (L2[:, None] & L1[None, :])
        A ^= B
        # Subtract linear diagonal L1 & L2 (since x_m^2 = x_m in GF(2))!
        lin_fix ^= (L1 & L2)
    return pairs, np.nonzero(lin_fix)[0].tolist()


def solve_min_rank_quad(X: np.ndarray, y: np.ndarray, name: str, max_iters: int = 800) -> BoolNet:
    """Solve M v = y over GF(2) for quadratic form, then minimize rank(A)/2 via subspace restriction + nullspace descent!"""
    N, k = X.shape
    # First try restricting to smallest subset of variables (greedy or random subsets of size m)
    # Wait: with m variables, skew matrix is m x m -> rank <= 2*floor(m/2) -> r <= floor(m/2)!!
    # Even better: build FULL quadratic system (1 + k + k*(k-1)//2 cols) AND search for smallest-r solution!
    # First try greedy subset of variables of size m = 10..k to see smallest m where quadratic is feasible!
    rng = np.random.default_rng(42)

    def try_quad_on_cols(cols: list[int]):
        m = len(cols)
        Xs = X[:, cols]
        n_quad = m * (m - 1) // 2
        n_vars = 1 + m + n_quad
        # Build bit-packed rows (Python ints!) for ultra-fast GF(2) RREF!
        pair_list = [(i, j) for i in range(m) for j in range(i + 1, m)]
        # Build feature matrix F of shape (N, n_vars)
        F = np.empty((N, n_vars), dtype=np.uint8)
        F[:, 0] = 1
        F[:, 1 : 1 + m] = Xs
        for idx, (i, j) in enumerate(pair_list):
            F[:, 1 + m + idx] = Xs[:, i] & Xs[:, j]

        # GF(2) elimination on augmented [F | y]
        M = np.empty((N, n_vars + 1), dtype=np.uint8)
        M[:, :n_vars] = F
        M[:, n_vars] = y
        piv_cols = []
        r = 0
        for c in range(n_vars):
            ones = np.nonzero(M[r:, c])[0]
            if len(ones) == 0:
                continue
            p = r + int(ones[0])
            if p != r:
                M[[r, p]] = M[[p, r]]
            others = np.nonzero(M[:, c])[0]
            others = others[others != r]
            if len(others):
                M[others] ^= M[r]
            piv_cols.append(c)
            r += 1
            if r == N:
                break
        if np.any(M[r:, n_vars]):
            return None
        # Particular solution (free vars = 0):
        sol = np.zeros(n_vars, dtype=np.uint8)
        for ri, ci in enumerate(piv_cols):
            sol[ci] = M[ri, n_vars]
        # Nullspace basis vectors: one per free column!
        piv_set = set(piv_cols)
        free_cols = [c for c in range(n_vars) if c not in piv_set]
        null_vecs = []
        for fc in free_cols:
            nv = np.zeros(n_vars, dtype=np.uint8)
            nv[fc] = 1
            for ri, ci in enumerate(piv_cols):
                nv[ci] = M[ri, fc]
            null_vecs.append(nv)

        def vec_to_skew_rows(v: np.ndarray) -> list[int]:
            rows = [0] * m
            qpart = v[1 + m :]
            for idx, (i, j) in enumerate(pair_list):
                if qpart[idx]:
                    rows[i] |= (1 << j)
                    rows[j] |= (1 << i)
            return rows

        # Optimize sol by random + greedy combinations of null_vecs to minimize skew rank!
        best_v = sol.copy()
        best_rk = gf2_rank_u64(vec_to_skew_rows(best_v))

        # Precompute skew rows for each null vector for O(m) XOR!
        null_skews = [vec_to_skew_rows(nv) for nv in null_vecs]
        cur_v = best_v.copy()
        cur_sk = vec_to_skew_rows(cur_v)
        cur_rk = best_rk

        if len(null_vecs) > 0:
            # First do pure greedy pass over single null vectors + pairs!
            for _ in range(max_iters):
                idx = int(rng.integers(0, len(null_vecs)))
                nsk = null_skews[idx]
                cand_sk = [a ^ b for a, b in zip(cur_sk, nsk)]
                rk = gf2_rank_u64(cand_sk)
                if rk <= cur_rk:
                    cur_sk = cand_sk
                    cur_v ^= null_vecs[idx]
                    cur_rk = rk
                    if rk < best_rk:
                        best_rk = rk
                        best_v = cur_v.copy()
                        if best_rk <= 2:
                            break
        # Verify exact eval!
        pred = (F @ best_v) & 1
        assert np.array_equal(pred, y), "Quad eval mismatch!"
        return best_rk // 2, best_v, pair_list

    # Try smallest feasible variable count m!
    t0 = time.perf_counter()
    best_overall = None
    # Start with all k columns, AND try random/first subsets of size m = 12..k!
    # Wait: with fewer columns m, skew matrix is m x m -> automatically caps r <= m//2!
    for m in range(min(k, 10), k + 1):
        n_tries = 1 if m == k else 15
        for tr in range(n_tries):
            cols = list(range(k)) if m == k else sorted(rng.choice(k, size=m, replace=False).tolist())
            res = try_quad_on_cols(cols)
            if res is not None:
                r_ands, bv, plist = res
                if best_overall is None or r_ands < best_overall[0]:
                    best_overall = (r_ands, cols, bv, plist)
                    print(f"  [{name}] m={m:2d} (try {tr:2d}): FEASIBLE with r = {r_ands} DEPTH-1 LEAF ANDs! ({time.perf_counter()-t0:.1f}s)", flush=True)
        if best_overall is not None and best_overall[0] <= 5:
            break

    assert best_overall is not None
    r_ands, cols, bv, plist = best_overall
    m = len(cols)
    # Build Q_upper in full k coordinates and apply Dickson decomposition!
    Q_u = np.zeros((k, k), dtype=np.uint8)
    for idx, (i, j) in enumerate(plist):
        if bv[1 + m + idx]:
            ci, cj = cols[i], cols[j]
            if ci > cj: ci, cj = cj, ci
            Q_u[ci, cj] ^= 1
    pairs, lin_fix = symplectic_decompose(k, Q_u)
    assert len(pairs) == r_ands

    lin = np.zeros(k, dtype=np.uint8)
    for i, ci in enumerate(cols):
        lin[ci] = bv[1 + i]
    for ci in lin_fix:
        lin[ci] ^= 1
    out_const = int(bv[0])
    nodes = [BoolNode(0, tuple(la), 0, tuple(lb)) for la, lb in pairs]
    out_lin = tuple(sorted(np.nonzero(lin)[0].tolist() + [k + i for i in range(len(nodes))]))
    net = BoolNet(k=k, nodes=nodes, out_const=out_const, out_lin=out_lin)
    assert np.array_equal(net.eval(X), y), f"Final BoolNet mismatch for {name}!"
    print(f"==> [{name}] FINAL VERIFIED: {len(nodes)} DEPTH-1 LEAF ANDs (0 internal tmps, 0-Tof HMR erase!)\n", flush=True)
    return net


def main():
    # Generate all x = 1..255 (the exact 255 rows where s3 == 7!)
    xs = np.arange(1, 256, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128
    f8 = ((k == 8) | (k == 9)).astype(np.uint8)
    f9 = ((k == 9) | (k == 10)).astype(np.uint8)
    c8 = (k >= 8).astype(np.uint8)

    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18):
        D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8.astype(np.int64)), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    raw_N, _, _, _, _ = eval_2zone_ho_h4(P19, off=0, za_shift=2)
    N20 = imodel._wrap(raw_N ^ f9.astype(np.int64), 20)
    y_m, V_rem = imodel.main_div(Q, N20, tail=7, top=18)

    # 1. c8_end (ALL 28 available non-s3 wires at END: v0..v3, y3..y27, rem0, rem1 = 31 inputs!)
    c8_names = [f"v{i}" for i in range(4)] + [f"y{j}" for j in range(3, 28)] + ["rem0", "rem1"]
    X_c8 = np.column_stack(
        [((v7 >> i) & 1) for i in range(4)]
        + [y_m[j] for j in range(3, 28)]
        + [V_rem & 1, (V_rem >> 1) & 1]
    ).astype(np.uint8)
    net_c8 = solve_min_rank_quad(X_c8, c8, "c8_end", max_iters=1500)

    # 2. f9_ho (v0..v6, n0..n19 = 27 inputs!)
    f9_names = [f"v{i}" for i in range(7)] + [f"n{i}" for i in range(20)]
    X_f9 = np.column_stack(
        [((v7 >> i) & 1) for i in range(7)]
        + [((N20 >> i) & 1) for i in range(20)]
    ).astype(np.uint8)
    net_f9 = solve_min_rank_quad(X_f9, f9, "f9_ho", max_iters=1500)

    # 3. f8_div2 (v0..v6, f9, d2_0..d2_17 = 26 inputs!)
    f8_names = [f"v{i}" for i in range(7)] + ["f9"] + [f"d2_{i}" for i in range(18)]
    X_f8 = np.column_stack(
        [((v7 >> i) & 1) for i in range(7)]
        + [f9]
        + [((D_div2 >> i) & 1) for i in range(18)]
    ).astype(np.uint8)
    net_f8 = solve_min_rank_quad(X_f8, f8, "f8_div2", max_iters=1500)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    kclf_path = os.path.join(base_dir, "k_classifiers.json")
    with open(kclf_path) as fp:
        old = json.load(fp)
    def pack(net: BoolNet, names: list[str]) -> dict:
        return {
            "k": net.k,
            "in_names": names,
            "nodes": [{"ca": nd.const_a, "la": list(nd.lin_a), "cb": nd.const_b, "lb": list(nd.lin_b)} for nd in net.nodes],
            "out_const": net.out_const,
            "out_lin": list(net.out_lin),
        }
    old["c8_end"] = pack(net_c8, c8_names)
    old["f9_ho"] = pack(net_f9, f9_names)
    old["f8_div2"] = pack(net_f8, f8_names)
    with open(kclf_path, "w") as fp:
        json.dump(old, fp, indent=2)
    print(f"Updated {kclf_path} with Depth-1 Leaf-AND nets!", flush=True)


if __name__ == "__main__":
    main()
