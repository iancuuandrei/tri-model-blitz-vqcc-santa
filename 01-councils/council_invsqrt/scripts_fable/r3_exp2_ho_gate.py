# SPDX-License-Identifier: Apache-2.0
"""ROUND 3 / Contender A gate - what the higher-order block of direct division must do, m = 4, 5, 6.

N = 2^27 (1 - u)^(-1/2) = 2^27 + 2P + C(u),  u = P / 2^25,  C = quadratic (3/8 u^2) + tail.
For each m, on the reachable range of P (Neon's real DIV1/DIV2):
  - size of the quadratic and of the tail, and the polynomial degree in u needed to hold
    C to +-0.5 and +-0.9 N-LSB (0.9 = half a unit of Astra's 9/4-scaled, 2-bit-parked numerator)
  - XOR-pair bits of the square at three cuts (each pair bit is one adder cell, each direction)
  - segments of a piecewise-linear tail at +-0.9 N-LSB, and its value / slope widths
  - partial products of an arithmetic tail  tail = S * g(u)  truncated at half a unit
  - injectivity of Astra's map  P -> 4*floor(9 N(P)/16 + 1/2)  on every consecutive P
"""
import importlib.util
import json
import time

import numpy as np
from numpy.polynomial import chebyshev as cheb

import fable_lib as fl

spec = importlib.util.spec_from_file_location("neon17", str(fl.HERE.parent / "scripts_neon" / "exp17_zero_coll_pascal_cert.py"))
neon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(neon)
t0 = time.time()
k, n = fl.norm_k_n()
CFG = {6: (5, 2, 19, 19, 5, 5), 5: (5, 2, 20, 20, 6, 5), 4: (5, 2, 21, 21, 8, 7)}
out = {}
for m in (4, 5, 6):
    f1, f2, r1, r2, s_seg, du = CFG[m]
    d = fl.root_d(n, m)
    a = d << (9 - m)
    D1 = neon.nr_div_tapered(-(n - a * a), d, 19 - 2 * m, r1, f1)
    P = neon.nr_div_tapered(D1, d, r1 - m - 3, r2, f2)
    pmin, pmax = int(P.min()), int(P.max())
    del D1, P, d, a
    Pc = np.arange(pmin, pmax + 1, dtype=np.int64)
    u = Pc / float(1 << 25)
    Cex = float(1 << 27) * ((1.0 - u) ** -0.5 - 1.0 - 0.5 * u)
    quad = float(1 << 27) * 0.375 * u * u
    tail = Cex - quad
    # polynomial degree of C(u)
    deg = {}
    xs = np.linspace(u[0], u[-1], 20001)
    ys = float(1 << 27) * ((1.0 - xs) ** -0.5 - 1.0 - 0.5 * xs)
    for tolv in (0.5, 0.9):
        for D in range(2, 10):
            c = cheb.Chebyshev.fit(xs, ys, D)
            if float(np.max(np.abs(c(xs) - ys))) <= tolv:
                deg[tolv] = D
                break
    WM = 25 - m
    pairs = {cut: sum(1 for i in range(WM) for j in range(i + 1, WM) if i + j >= 26 - cut) for cut in (5, 4, 3)}
    # piecewise-linear tail: segments so that |T''| h^2 / 8 <= 0.9
    t2 = float(np.max(np.abs(np.gradient(np.gradient(tail, u), u))))
    h = np.sqrt(0.9 * 8 / t2)
    segs = int(np.ceil((u[-1] - u[0]) / h))
    slope = float(np.max(np.abs(np.gradient(tail, u)))) * h
    # arithmetic tail: S (square, top bits) times g = tail / S
    g = np.max(np.abs(tail[np.abs(quad) > 1] / quad[np.abs(quad) > 1]))
    s_bits = int(np.ceil(np.log2(quad.max()))) - int(np.floor(np.log2(0.5 / g)))
    g_bits = int(np.ceil(np.log2(g * quad.max() / 0.5)))
    pp = sum(max(0, min(g_bits, i + 2)) for i in range(1, s_bits + 1))
    # Astra's doubled, 2-bit-parked numerator: injectivity on consecutive P (Neon's real C table)
    C = neon.compute_zero_coll_ho(Pc.astype(np.int32), m, s_seg=s_seg, du_bits=du)["C_full"].astype(np.int64)
    Nv = (1 << 27) + 2 * Pc + C
    M = 4 * ((9 * Nv + 8) >> 4)
    inj = int(np.diff(M).min())
    inj_rps1_plain = int(np.diff(2 * ((Nv + 1) >> 1)).min())
    rec = dict(P_range=[pmin, pmax], u_max=float(np.abs(u).max()), quad_max=float(quad.max()),
               tail_range=[float(tail.min()), float(tail.max())], poly_degree=deg, pair_bits=pairs,
               pwl_segments=segs, pwl_value_bits=int(np.ceil(np.log2(np.abs(tail).max()))) + 1,
               pwl_slope_bits=int(np.ceil(np.log2(slope))) + 1, arith_tail_S_bits=s_bits,
               arith_tail_g_bits=g_bits, arith_tail_partial_products=pp,
               astra_map_min_step=inj, plain_even_min_step=inj_rps1_plain)
    out[f"m{m}"] = rec
    print(f"m={m}: |u|<=2^{np.log2(np.abs(u).max()):.2f}  quad<= {quad.max():,.0f}  tail [{tail.min():,.0f}, {tail.max():,.0f}]  "
          f"degree(0.5/0.9 LSB) {deg}  pair bits {pairs}  PWL segs {segs} ({rec['pwl_value_bits']}+{rec['pwl_slope_bits']} bits)  "
          f"arith tail {s_bits}x{g_bits} bits -> {pp} products  min step: Astra map {inj}, plain even-N {inj_rps1_plain}", flush=True)
    del Pc, u, Cex, quad, tail, C, Nv, M
json.dump(out, open(fl.HERE / "r3_exp2_results.json", "w"), indent=1)
print("done", round(time.time() - t0, 1), "s")
