"""Terracini check: dimension of the B-th secant variety of the Segre-Veronese variety
   SV = P^(C-1) x v_2(P^(N-1))  (one DF-THC group: sum_b w_b (x) u_b u_b^T in R^C (x) Sym^2 R^N).

Expected (non-defective) affine dimension: min( B (N - 1 + C), C N(N+1)/2 ).
The tangent space at a generic point is sum_b [ R^C (x) p_b  +  w_b (x) T_{p_b} v_2 ], so its dimension is the
rank of the Jacobian of (u, w) -> Y.  We verify it numerically (exact rank by SVD) on reduced sizes and print
the real-size parameter count for FeMoCo (N = 76), where a dense SVD would not fit in 500 MB.
"""
import math
import numpy as np
import fx_common as fx

def jac_rank(N, B, C, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(B, N)); w = rng.normal(size=(B, C))
    ti, tj = np.tril_indices(N)
    sc = np.where(ti == tj, 1.0, np.sqrt(2.0))
    npair = ti.size
    cols = []
    for b in range(B):
        p = u[b][ti] * u[b][tj] * sc
        for c in range(C):                          # d/dw_bc : e_c (x) p_b
            col = np.zeros((C, npair)); col[c] = p; cols.append(col.ravel())
        for k in range(N):                          # d/du_bk : w_b (x) d p_b
            du = np.zeros(N); du[k] = 1.0
            dp = (du[ti] * u[b][tj] + u[b][ti] * du[tj]) * sc
            cols.append(np.outer(w[b], dp).ravel())
    s = np.linalg.svd(np.array(cols), compute_uv=False)
    return int((s > 1e-9 * s[0]).sum())

rows = []
for (N, B, C) in [(6, 3, 3), (6, 5, 4), (8, 6, 5), (8, 10, 4), (10, 8, 6), (10, 13, 5), (12, 10, 5), (12, 20, 7), (8, 30, 5), (10, 40, 6)]:
    exp = min(B * (N - 1 + C), C * N * (N + 1) // 2)
    r = jac_rank(N, B, C)
    rows.append({"N": N, "B": B, "C": C, "rank": r, "expected": exp, "ambient": C * N * (N + 1) // 2, "defect": exp - r})
    print(rows[-1])
real = []
for (B, C) in [(63, 28), (79, 35), (105, 45), (127, 45), (127, 32), (127, 28)]:
    amb = C * 2926
    real.append({"B": B, "C": C, "secant_dim_B(75+C)": B * (75 + C), "ambient_C*2926": amb,
                 "fraction": B * (75 + C) / amb, "generic_rank_ceil": math.ceil(amb / (75 + C))})
    print(real[-1])
fx.dump_json(fx.HERE / "results" / "11_terracini.json", {"reduced_size_checks": rows, "femoco_counts": real})
