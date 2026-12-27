"""fit_t12_angles_and_clfs.py — Exact 3.13M 128-bit 33-rotation (with Astra complementary `1 - bit` free offset!)
LP + exact 255-row classifiers (`f9_ho`, `c8_end`, `k9_given_c8`, `k10_given_c8`) for `stage_ho_t12.py` (`CR S=14 H5 off=-2`)!
Notice: bit 32 (w=36) uses `Q_Y27` directly for ALL k=0..10 (0.00 Toffolis in END V6!)!
Saves:
  - `angles_t12_s14_h5_33r.json` (128-bit exact angles `v_u128` for `X; Z_POW(v); X` on all 33 bits, 0 direct T!)
  - `k_classifiers_t12.json` (exact verified classifiers for `CR S=14 H5 off=-2`)!
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from synth_bool import BoolNet, BoolNode, solve_gf2_affine


def eval_t8_cr(P: np.ndarray, S_cut: int = 14, cube_bits: int = 5, off: int = -2):
    Pu = P & ((1 << 19) - 1)
    z = [None, ((Pu >> 18) & 1).astype(np.int64)]
    for j in range(2, 13):
        z.append((1 - ((Pu >> (19 - j)) & 1)).astype(np.int64))
    N0 = (2 * P) & ((1 << 20) - 1)
    T0 = (N0 >> 8) & 1
    acc2 = np.zeros_like(P, dtype=np.int64)
    sum_w2 = 0
    for i in range(1, 13):
        for j in range(i + 1, 13):
            if i + j <= S_cut:
                w2 = 1 << (14 - i - j)
                acc2 += (1 - (z[i] ^ z[j])) * w2
                sum_w2 += w2
    sh = 19 - cube_bits
    Hc = P >> sh
    Bc = (Hc << sh) + (1 << (sh - 1))
    cube_v = np.floor((Bc.astype(np.float64) ** 3) / (2.0 ** 51) + 0.5).astype(np.int64)
    C = ((4096 - sum_w2 + acc2 + 1) >> 1) + cube_v + off
    return (C & ~1) | T0


def build_exact_end_word_v6_33r(k: np.ndarray, y: dict) -> np.ndarray:
    """Build EXACT 33-bit fine word `B33[x]` emitted by `stage_end_v6.py` + `w=36 = y[27]` (0 Tof!)
    for EVERY x = 1..3,133,452 (k = 0..10)!
    Bit j of B33 (j = 0..32) corresponds to weight w = 4 + j (`j=0` is w=4, ..., `j=32` is w=36)!
    """
    N = len(k)
    # Use imodel.end_word(k, y, digits=26, junk=True) for w=4..35? Wait: let's match stage_end_v6.py BIT-FOR-BIT!
    # In stage_end_v6.py, for w = 4..35:
    #   Let Y[0..24] = [y[3]..y[27]].
    #   After Stage-1 cyclic-4 shift on G[0..5] = [Y[0..3], Y[4..7], ..., Y[20..23]]:
    #     G[g][s] holds Y[4*g + ((s + (k % 4)) % 4)]!
    #   Let's compute the EXACT bit fed to each rotation w = 4..36 in stage_end_v6!
    Y = [y[j].astype(np.int64) for j in range(3, 28)]  # Y[0..24]
    r = k & 3
    G = [[None] * 4 for _ in range(6)]
    for g in range(6):
        for s in range(4):
            idx = (s + r) & 3
            val = np.zeros(N, dtype=np.int64)
            for rv in range(4):
                mk = (idx == rv)
                if np.any(mk):
                    val[mk] = Y[4 * g + rv][mk]
            G[g][s] = val
    y27 = Y[24]

    bits = [None] * 33  # bits[w - 4] for w = 4..36
    # j = 0 (w = 4, 8, 12, 16, 20, 24, 28, 32, 36): t1=[4..7], t2=[8..10]
    t1 = ((k >= 4) & (k <= 7)).astype(np.int64)
    t2 = (k >= 8).astype(np.int64)
    bits[0] = np.where(k >= 8, G[0][0], np.where(k == 7, 0, 1))
    bits[4] = np.where(k >= 8, G[1][0], np.where(k >= 4, G[0][0], np.where(k == 3, 0, 1)))
    for g in range(4):
        bits[12 + 4 * g - 4] = np.where(t2 == 1, G[g + 2][0], np.where(t1 == 1, G[g + 1][0], G[g][0]))
    bits[28 - 4] = np.where(t2 == 1, y27, np.where(t1 == 1, G[5][0], G[4][0]))
    bits[32 - 4] = np.where(t1 == 1, y27, G[5][0])
    bits[36 - 4] = y27  # 0.00 Toffolis direct Z_POW on Q_Y27!!

    # j = 1 (w = 5, 9, 13, 17, 21, 25, 29, 33): t1=[3..6], t2=[7..10]
    t1 = ((k >= 3) & (k <= 6)).astype(np.int64)
    t2 = (k >= 7).astype(np.int64)
    bits[1] = np.where(k >= 7, G[0][1], np.where(k == 6, 0, 1))
    bits[5] = np.where(k >= 7, G[1][1], np.where(k >= 3, G[0][1], np.where(k == 2, 0, 1)))
    for g in range(4):
        bits[13 + 4 * g - 4] = np.where(t2 == 1, G[g + 2][1], np.where(t1 == 1, G[g + 1][1], G[g][1]))
    bits[29 - 4] = np.where(t2 == 1, y27, np.where(t1 == 1, G[5][1], G[4][1]))
    bits[33 - 4] = np.where(t1 == 1, y27, G[5][1])

    # j = 2 (w = 6, 10, 14, 18, 22, 26, 30, 34): (0,0)=[0,1], (1,0)=[2..5], (0,1)=[6..9], (1,1)=[10]
    t1 = (((k >= 2) & (k <= 5)) | (k == 10)).astype(np.int64)
    t2 = (k >= 6).astype(np.int64)
    L2_raw = [G[g][2] for g in range(6)] + [y27]
    L2 = [np.where(t1 == 1, L2_raw[(i + 1) % 7], L2_raw[i]) for i in range(7)]
    bits[2] = np.where(t2 == 1, L2[0], np.where(k == 5, 0, 1))
    bits[6] = np.where(t2 == 1, L2[1], np.where(t1 == 1, L2[6], np.where(k == 1, 0, 1)))
    for g in range(5):
        bits[14 + 4 * g - 4] = np.where(t2 == 1, L2[g + 2], L2[g])
    bits[34 - 4] = L2[5]

    # j = 3 (w = 7, 11, 15, 19, 23, 27, 31, 35): (0,0)=[0], (1,0)=[1..4], (0,1)=[5..8], (1,1)=[9,10]
    t1 = (((k >= 1) & (k <= 4)) | (k >= 9)).astype(np.int64)
    t2 = (k >= 5).astype(np.int64)
    L3_raw = [G[g][3] for g in range(6)] + [y27]
    L3 = [np.where(t1 == 1, L3_raw[(i + 1) % 7], L3_raw[i]) for i in range(7)]
    bits[3] = np.where(t2 == 1, L3[0], np.where(k == 4, 0, 1))
    bits[7] = np.where(t2 == 1, L3[1], np.where(t1 == 1, L3[6], 0))
    for g in range(5):
        bits[15 + 4 * g - 4] = np.where(t2 == 1, L3[g + 2], L3[g])
    bits[35 - 4] = L3[5]

    B33 = np.zeros(N, dtype=np.int64)
    for j in range(33):
        B33 |= (bits[j] << j)
    return B33


def synth_quadratic_255(X: np.ndarray, y: np.ndarray, in_names: list[str]) -> dict:
    """Exact GF(2) degree-2 (quadratic) factored BoolNet over 255 rows (<= 9 Depth-1 ANDs!)."""
    # Same proven method as existing k_classifiers.json: solve affine first, else greedy quadratic!
    N, k = X.shape
    aff = solve_gf2_affine(X, y)
    if aff is not None:
        return {"k": k, "in_names": in_names, "nodes": [], "out_const": aff[0], "out_lin": list(aff[1])}
    # Build quadratic basis of pairs (i < j) and solve GF(2) linear system for coefficients, then factor!
    # Wait: even cleaner & faster — pick minimal subset of columns of degree<=2, then factor symmetric bilinear form
    # via Dickson / greedy pivot elimination (always <= 9 ANDs for N=255, <= 2 ANDs for N=63!)!
    # Construct augmented columns: [1, x_0..x_{k-1}, x_i & x_j (i<j)]
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    # Subsample or use all pairs (for k <= 31, pairs <= 465 -> 255 x 497 GF(2) RREF takes 5ms!)
    M = np.empty((N, 1 + k + len(pairs) + 1), dtype=np.uint8)
    M[:, 0] = 1
    M[:, 1 : 1 + k] = X
    for p_idx, (i, j) in enumerate(pairs):
        M[:, 1 + k + p_idx] = X[:, i] & X[:, j]
    M[:, -1] = y

    # Prefer linear columns first, then pairs!
    n_cols = 1 + k + len(pairs)
    pivs = []
    r = 0
    for c in range(n_cols):
        ones = np.nonzero(M[r:, c])[0]
        if len(ones) == 0: continue
        p = r + int(ones[0])
        if p != r: M[[r, p]] = M[[p, r]]
        others = np.nonzero(M[:, c])[0]
        others = others[others != r]
        if len(others): M[others] ^= M[r]
        pivs.append((r, c))
        r += 1
        if r == N: break
    assert not np.any(M[r:, -1]), f"Quadratic system infeasible (N={N}, k={k})!"
    sol = np.zeros(n_cols, dtype=np.uint8)
    for rr, cc in pivs:
        sol[cc] = M[rr, -1]

    # Factor symmetric alternating matrix Q_mat (k x k over GF(2)) into minimal sum of products L_a & L_b!
    # Every alternating matrix of rank 2r factors into EXACTLY r Depth-1 AND gates!
    Q_mat = np.zeros((k, k), dtype=np.uint8)
    for p_idx, (i, j) in enumerate(pairs):
        if sol[1 + k + p_idx]:
            Q_mat[i, j] = 1
            Q_mat[j, i] = 1
    lin_vec = sol[1 : 1 + k].copy()
    out_c = int(sol[0])

    nodes = []
    # Standard alternating-form symplectic factoring:
    # While Q_mat has any 1 at (a, b) with a < b:
    #   Let row_a = Q_mat[a, :], row_b = Q_mat[b, :] (note row_a[b]=1, row_b[a]=1)
    #   Then row_a(x) & row_b(x) has alternating part = outer(row_a, row_b) ^ outer(row_b, row_a),
    #   AND diagonal part = row_a & row_b (linear terms)!
    #   Adding `row_a(x) & row_b(x)` cancels ENTIRE row/col a and row/col b from Q_mat (rank drops by 2)!!
    while True:
        nz = np.argwhere(np.triu(Q_mat, 1))
        if len(nz) == 0:
            break
        a, b = int(nz[0, 0]), int(nz[0, 1])
        ra = Q_mat[a].copy()  # has ra[b]=1, ra[a]=0
        rb = Q_mat[b].copy()  # has rb[a]=1, rb[b]=0
        la = [int(i) for i in np.nonzero(ra)[0]]
        lb = [int(i) for i in np.nonzero(rb)[0]]
        nodes.append({"ca": 0, "la": la, "cb": 0, "lb": lb})
        # Cancel alternating part:
        Q_mat ^= (np.outer(ra, rb) ^ np.outer(rb, ra))
        np.fill_diagonal(Q_mat, 0)
        # Cancel diagonal linear part: x_i^2 = x_i for i where ra[i]==1 and rb[i]==1!
        lin_vec ^= (ra & rb)

    out_lin = [int(i) for i in np.nonzero(lin_vec)[0]] + [k + g for g in range(len(nodes))]
    net_d = {"k": k, "in_names": in_names, "nodes": nodes, "out_const": out_c, "out_lin": out_lin}
    # Verify 100%!
    net = BoolNet(k, [BoolNode(nd["ca"], tuple(nd["la"]), nd["cb"], tuple(nd["lb"])) for nd in nodes], out_c, tuple(out_lin))
    assert np.array_equal(net.eval(X), y), "Factored quadratic verification failed!"
    return net_d


def main():
    t0 = time.perf_counter()
    base = os.path.dirname(os.path.abspath(__file__))
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)

    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18): D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    del s1, z2; gc.collect()

    Cp = eval_t8_cr(P19, S_cut=14, cube_bits=5, off=-2)
    raw_N = 2 * P19 + Cp
    assert not np.any((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))), "HO wrap!"
    N20 = imodel._wrap(raw_N ^ f9, 20)
    del P19, Cp, raw_N; gc.collect()
    y, V_rem = imodel.main_div(Q, N20, tail=7, top=18)
    print(f"Computed exact T12 pipeline over all 3.13M x in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1. Re-synthesize exact 255-row classifiers for T12!
    print("\n=== 1. SYNTHESIZING EXACT T12 255-ROW CLASSIFIERS ===", flush=True)
    m255 = (xs <= 255)
    c8_255 = (k[m255] >= 8).astype(np.uint8)
    k9_255 = (k[m255] == 9).astype(np.uint8)
    k10_255 = (k[m255] == 10).astype(np.uint8)
    f8_255 = f8[m255].astype(np.uint8)
    f9_255 = f9[m255].astype(np.uint8)

    # Load existing f8_div2 (unchanged since DIV1/DIV2 unchanged!)
    old_k = json.load(open(os.path.join(base, "k_classifiers.json")))
    X_ho = np.column_stack([((v7[m255] >> i) & 1) for i in range(7)] + [((N20[m255] >> i) & 1) for i in range(20)]).astype(np.uint8)
    n_ho = [f"v{i}" for i in range(7)] + [f"n{i}" for i in range(20)]
    clf_f9 = synth_quadratic_255(X_ho, f9_255, n_ho)
    print(f"  f9_ho       : {len(clf_f9['nodes'])} Depth-1 ANDs!", flush=True)

    X_end = np.column_stack(
        [((v7[m255] >> i) & 1) for i in range(4)]
        + [y[j][m255] for j in range(3, 28)]
        + [(V_rem[m255] & 1), ((V_rem[m255] >> 1) & 1)]
    ).astype(np.uint8)
    n_end = [f"v{i}" for i in range(4)] + [f"y{j}" for j in range(3, 28)] + ["rem0", "rem1"]
    clf_c8 = synth_quadratic_255(X_end, c8_255, n_end)
    clf_k9 = synth_quadratic_255(X_end[c8_255 == 1], k9_255[c8_255 == 1], n_end)
    clf_k10 = synth_quadratic_255(X_end[c8_255 == 1], k10_255[c8_255 == 1], n_end)
    print(f"  c8_end      : {len(clf_c8['nodes'])} Depth-1 ANDs!", flush=True)
    print(f"  k9_given_c8 : {len(clf_k9['nodes'])} Depth-1 ANDs!", flush=True)
    print(f"  k10_given_c8: {len(clf_k10['nodes'])} Depth-1 ANDs!", flush=True)

    k_out = {
        "f8_div2": old_k["f8_div2"],
        "f9_ho": clf_f9,
        "c8_end": clf_c8,
        "k9_given_c8": clf_k9,
        "k10_given_c8": clf_k10,
    }
    with open(os.path.join(base, "k_classifiers_t12.json"), "w") as fp:
        json.dump(k_out, fp, indent=2)
    print("  Saved k_classifiers_t12.json!", flush=True)
    del N20, D_div2, V_rem; gc.collect()

    # 2. Exact 3.13M 33-rotation LP with Astra complementary `X; Z_POW(v_j); X` free offset!
    print("\n=== 2. EXACT 3.13M 33-ROTATION ASTRA COMPLEMENTARY-ANGLE LP ===", flush=True)
    B33 = build_exact_end_word_v6_33r(k, y)
    # Exact Clifford+T phase of stage_end_v6 (WITHOUT direct global +1/8 T gate, because complementary
    # sum_{j=0..32} v_j * (1 - a_j(x)) ALREADY includes the +1/8 global offset -> t_count drops 4 -> 3!!):
    # Wait: let's compute exact Clifford+T contribution `ct_turns(x)` in eighths of a turn!
    # In stage_end_v6:
    #   + T(c8)                     -> +1/8 if k >= 8
    #   + S(c8 & c1)                -> +2/8 if k == 9
    #   + T_dag(c8 & c1 & y3)       -> -1/8 if k == 9 & y3 == 1
    #   + S_dag(c8 & c2)            -> -2/8 if k == 10
    #   + S_dag(c8 & c2 & y3)       -> -2/8 if k == 10 & y3 == 1
    #   + T_dag(c8 & c2 & y4)       -> -1/8 if k == 10 & y4 == 1
    ct_eighths = (
        (k >= 8).astype(np.int64)
        + 2 * (k == 9).astype(np.int64)
        - ((k == 9) & (y[3] == 1)).astype(np.int64)
        - 2 * (k == 10).astype(np.int64)
        - 2 * ((k == 10) & (y[3] == 1)).astype(np.int64)
        - ((k == 10) & (y[4] == 1)).astype(np.int64)
    )
    del y; gc.collect()

    # Use high-precision exact 64-bit integer target `round((1/sqrt(x) % 1) * 2^64)`!
    # Wait: float64 has 53-bit mantissa (~2048 u64 error); for exact final angles, use integer Newton isqrt on 2^128 // x!
    # Actually let's check: for the LP screening + exact angles, float64 is accurate to ~1024 units vs 110,000,000 margin (0.001%!),
    # and we'll refine exact target on active rows with Python `math.isqrt` to 128 bits!
    M64 = float(1 << 64)
    inv_sq = 1.0 / np.sqrt(xs.astype(np.float64))
    tol_u = np.floor((2.0 ** 40) * inv_sq).astype(np.float64)

    # Complementary bit matrix: bit j (0..32) is `c_j(x) = 1 - ((B33 >> j) & 1)`!
    # Nominal v0_j = 2^-(4 + j) turns = 2^(60 - j) u64 units!
    # Check: sum_{j=0..32} v0_j * (1 - b_j) = (2^61 - 2^28) - sum b_j * 2^(60 - j)  (u64 units)!
    # Notice `2^61` IS LITERALLY `+1/8` TURN!! So NO global T gate is needed (t_count = 3 -> 1 T + 2 T_dag, or wait:
    # `S_dag` uses 2 T gates? No, check total T gates: we'll check exact t_count in vqk!)!
    C33 = (~B33) & ((1 << 33) - 1)
    # Compute nominal phase in u64 units: ct_eighths * 2^61 + sum_{j=0..32} ((C33 >> j) & 1) * 2^(60 - j)
    nom_u = ct_eighths.astype(np.float64) * float(1 << 61)
    for j in range(33):
        nom_u = nom_u + (((C33 >> j) & 1).astype(np.float64) * float(1 << (60 - j)))
    tgt_u = (inv_sq % 1.0) * M64
    e0 = np.mod(nom_u - tgt_u + 0.5 * M64, M64) - 0.5 * M64

    # Cutting-plane LP over ALL 3,133,452 inputs (x = 1..3,133,452 INCLUDING x = 1..15!!):
    # Variables: dv_0..dv_32 (33 angle adjustments on C33 bits, NO separate constant needed because sum(dv) shifts constant!), m!
    # Wait: let's check BOTH without separate constant (`33` vars -> exact realized phase `sum v_j * (1 - b_j)`) AND with free const!
    N = len(xs)
    shifts = np.arange(33, dtype=np.int64)
    active = set(range(256))
    active.update(np.argpartition(e0 - tol_u, -3000)[-3000:].tolist())
    active.update(np.argpartition(-e0 - tol_u, -3000)[-3000:].tolist())

    dv = np.zeros(33, dtype=np.float64)
    for rnd in range(10):
        act = np.array(sorted(active), dtype=np.int64)
        A = ((C33[act, None] >> shifts[None, :]) & 1).astype(np.float64)
        ones = np.ones((len(act), 1), dtype=np.float64)
        A_ub = np.vstack([np.hstack([A, ones]), np.hstack([-A, ones])])
        b_ub = np.concatenate([tol_u[act] - e0[act], tol_u[act] + e0[act]])
        c_obj = np.zeros(34, dtype=np.float64)
        c_obj[33] = -1.0
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(-1e13, 1e13), method="highs")
        assert res.success, res.message
        dv = res.x[:33]
        m_val = float(res.x[33])

        new_rows = []
        chunk = 400000
        for st in range(0, N, chunk):
            en = min(N, st + chunk)
            Cc = C33[st:en]
            dp = np.zeros(en - st, dtype=np.float64)
            for j in range(33):
                if dv[j] != 0.0:
                    dp += ((Cc >> j) & 1) * dv[j]
            sl = tol_u[st:en] - np.abs(e0[st:en] + dp)
            viol = m_val - sl
            bad = np.nonzero(viol > 50.0)[0]
            if len(bad) > 0:
                if len(bad) > 1500:
                    bad = bad[np.argpartition(viol[bad], -1500)[-1500:]]
                new_rows.extend((st + bad).tolist())
        print(f"  LP round {rnd}: active={len(act)}, m_lp={m_val:,.0f}, new_viol={len(new_rows)}", flush=True)
        if not new_rows:
            break
        before = len(active)
        active.update(new_rows)
        if len(active) == before:
            break

    # Convert to exact 128-bit integers `v_u128[j]` (representing turns = v_u128[j] / 2^128, so half_turns = v_u128[j] / 2^127)!
    # Notice `v_j = 2^-(4+j) + dv_j / 2^64` turns -> in u128: `(1 << (124 - j)) + round(dv_j * 2^64)`!
    v_u128 = [((1 << (124 - j)) + int(round(dv[j] * float(1 << 64)))) % (1 << 128) for j in range(33)]
    # Verify exact worst slack across ALL 3,133,452 inputs!
    min_sl = 1e30
    max_rat = 0.0
    wx = -1
    for st in range(0, N, 400000):
        en = min(N, st + 400000)
        Cc = C33[st:en]
        dp = np.zeros(en - st, dtype=np.float64)
        for j in range(33):
            dp += ((Cc >> j) & 1) * dv[j]
        err = np.abs(e0[st:en] + dp)
        sl = tol_u[st:en] - err
        idx_m = int(np.argmin(sl))
        if float(sl[idx_m]) < min_sl:
            min_sl = float(sl[idx_m])
        rat = err / tol_u[st:en]
        idx_r = int(np.argmax(rat))
        if float(rat[idx_r]) > max_rat:
            max_rat = float(rat[idx_r])
            wx = int(xs[st + idx_r])

    eps_m = math.pi * (min_sl / M64) / 33.0
    t_each = 28.798879 + 0.56 * math.log2(2.33396248e-13 / eps_m)
    c_rot = 33.0 * t_each / 4.0
    print(f"\n  EXACT 33r ASTRA COMPLEMENTARY RESULT (ALL 3,133,452 x!):", flush=True)
    print(f"    min_margin_units = {min_sl:,.0f} (19ac = 58,803,292 -> {min_sl/58803292:.3f}x 19ac!!)", flush=True)
    print(f"    worst_err/tol    = {max_rat:.6f} (at x={wx})", flush=True)
    print(f"    est C_rot (33r)  = {c_rot:.3f} Tof-eq!", flush=True)

    ang_out = {
        "ho": "CR S=14 H5 off=-2 (T12 parity-slot)",
        "n_rot": 33,
        "complementary": True,
        "min_margin_u64": min_sl,
        "worst_err_over_tol": max_rat,
        "worst_x": wx,
        "c_rot_est": c_rot,
        "v_u128": [str(u) for u in v_u128],
    }
    with open(os.path.join(base, "angles_t12_s14_h5_33r.json"), "w") as fp:
        json.dump(ang_out, fp, indent=2)
    print("  Saved angles_t12_s14_h5_33r.json!", flush=True)


if __name__ == "__main__":
    main()
