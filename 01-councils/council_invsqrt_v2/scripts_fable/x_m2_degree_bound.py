# SPDX-License-Identifier: Apache-2.0
"""M2: rigorous AND-count lower bound for one fused radix-2^r step of  R -> 2^r R mod D.

A circuit only has to be right on the legal domain (D odd, top bit set, R < D), so the bound must
hold for EVERY Boolean extension.  For each quotient bit q_i (i = 1..r) of the fused step we find
the minimum algebraic degree over all extensions, by GF(2) elimination on the legal points:
the smallest d such that q_i restricted to the legal points lies in the span of the monomials of
degree <= d.  Multiplicative complexity >= degree - 1, so a fused step needs at least
max_i (deg_min(q_i) - 1) ANDs (Toffolis), per direction.
"""
import numpy as np
import v2lib as L

OUT = {}
for k in (4, 5, 6, 7):
    nv = 2 * k - 2                                    # R (k bits) + middle bits of D (k-2)
    pts, Rs, Ds = [], [], []
    for dm in range(1 << (k - 2)):
        D = (1 << (k - 1)) | (dm << 1) | 1
        for R in range(D):
            pts.append(R | (dm << k)); Rs.append(R); Ds.append(D)
    pts = np.array(pts, dtype=np.int64); Rs = np.array(Rs); Ds = np.array(Ds)
    P = len(pts)

    def pack(boolvec):
        return int.from_bytes(np.packbits(boolvec, bitorder="little").tobytes(), "little")

    masks = sorted(range(1 << nv), key=lambda m_: bin(m_).count("1"))
    degs = [bin(m_).count("1") for m_ in masks]
    # quotient bits of four consecutive ticks
    q, Rc = [], Rs.copy()
    for i in range(4):
        q.append(pack(2 * Rc >= Ds)); Rc = (2 * Rc) % Ds
    basis = {}                                        # pivot bit -> vector

    def reduce(v):
        while v:
            hb = v.bit_length() - 1
            if hb not in basis:
                return v
            v ^= basis[hb]
        return 0

    res = {}
    pos = 0
    for d in range(nv + 1):
        while pos < len(masks) and degs[pos] <= d:
            mu = masks[pos]
            v = reduce(pack((pts & mu) == mu))
            if v:
                basis[v.bit_length() - 1] = v
            pos += 1
        for i in range(4):
            if i not in res and reduce(q[i]) == 0:
                res[i] = d
        if len(res) == 4:
            break
    row = dict(k=k, legal_points=P, variables=nv,
               min_degree_quotient_bit={f"q{i + 1}": res[i] for i in range(4)})
    for r in (1, 2, 4):
        lb = max(res[i] for i in range(r)) - 1
        row[f"r={r}"] = dict(ands_per_fused_step_lower_bound=lb, per_output_bit=round(lb / r, 2),
                             construction_per_output_bit=2 * k - 1)
    OUT[f"k={k}"] = row
    print(row, flush=True)
L.dump("x_m2_degree_results.json", OUT)
