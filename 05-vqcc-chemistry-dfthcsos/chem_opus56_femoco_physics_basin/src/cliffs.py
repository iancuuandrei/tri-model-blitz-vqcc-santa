# SPDX-License-Identifier: Apache-2.0
"""Read the exact sweep: qubit levels, cliffs, loader budgets for the named shapes."""
import guard

import csv
import json
import math

import numpy as np

N, CAP = 76, 128
LAM_FLOOR = 46.786180
f = np.load(guard.WORK / "sweep_raw.npz")
G = f["grid"].astype(np.int64)
BROT, RS, BS, CS = (list(map(int, f[k])) for k in ("brot", "R", "B", "C"))
JS = range(4, 11)
Rg, Bg, Cg = np.meshgrid(RS, BS, CS, indexing="ij")
SEL = np.ceil(np.log2(N + Rg * Bg)).astype(int)
T = G[..., 0] + G[..., 1] + G[..., 2]


def qubits(ib, J):
    ang = np.maximum(0, CAP - SEL - J * BROT[ib])
    return G[ib, ..., 3] + J * BROT[ib] + np.maximum(np.maximum(G[ib, ..., 4], G[ib, ..., 5]), ang)


def loaders(J):
    return math.ceil(75 / J)


def and_bound(A, m, n):
    """Fewest ANDs t for which t-AND circuits can number at least 2^(A m) (counting bound, generic table)."""
    b = 2 * n + m
    return (-b + math.sqrt(b * b + 4 * max(0.0, (A - n - 1) * m))) / 2


def at(R, B, C, brot, J):
    i = (BROT.index(brot), RS.index(R), BS.index(B), CS.index(C))
    return int(qubits(i[0], J)[i[1:]]), int(T[i])


if __name__ == "__main__":
    # 1. Is loader width ever charged?
    charged = 0
    for ib, b in enumerate(BROT):
        for J in JS:
            heur = np.maximum(G[ib, ..., 4], G[ib, ..., 5])
            charged += int((np.maximum(0, CAP - SEL - J * b) > heur).sum())
    print("points where a full-width 128-qubit loader raises Q:", charged, "of", len(BROT) * len(JS) * Rg.size)

    # 2. Qubit levels: which discrete quantity moves Q.
    print("\ninner temporary / persistent qubits along B (R=9, C=45):")
    for ib, b in enumerate(BROT):
        prev, runs = None, []
        for j, B in enumerate(BS):
            cur = (int(G[ib, 8, j, 30, 5]), int(G[ib, 8, j, 30, 3]))
            if cur != prev:
                runs.append((B, *cur))
                prev = cur
        print(" brot", b, "first B of each level -> (temp, persistent):", runs)

    # 3. Steps in Toffolis along B at the reference (R, C) = (9, 45).
    ib = BROT.index(7)
    t = T[ib, 8, :, 30]
    step = [(BS[j], int(t[j]), int(t[j] - t[j - 1])) for j in range(1, len(BS)) if abs(t[j] - t[j - 1]) > 150]
    print("\nT_heur steps > 150 along B at (9, B, 45), brot 7:", step)

    # 4. Named shapes.
    named = [(9, 127, 45), (9, 127, 40), (9, 127, 38), (9, 127, 36), (8, 127, 44), (8, 127, 42), (8, 127, 40),
             (9, 105, 45), (9, 105, 42), (9, 105, 38), (9, 105, 36), (9, 95, 45), (10, 94, 40), (10, 94, 45), (10, 95, 38), (10, 95, 36), (10, 95, 34),
             (8, 111, 45), (12, 79, 34), (13, 73, 31), (14, 67, 29), (15, 63, 27), (15, 63, 30), (20, 47, 22), (9, 111, 45), (8, 95, 45), (18, 63, 25), (24, 63, 18),
             (12, 127, 34), (13, 127, 33), (15, 127, 28), (16, 127, 25), (9, 170, 45), (9, 200, 45), (7, 135, 58)]
    rows = []
    for (R, B, C) in named:
        for b in BROT:
            for J in (5, 6, 7, 8):
                Q, th = at(R, B, C, b, J)
                A = N + R * B
                n = math.ceil(math.log2(A))
                K = loaders(J)
                tb = and_bound(A, J * b, n)
                budget = (200e6 / (LAM_FLOOR * Q) - th) / 2
                rows.append(dict(R=R, B=B, C=C, brot=b, J=J, A=A, address_bits=n, RC=R * C, Q=Q, T_heur=th,
                                 floor_M=LAM_FLOOR * Q * th / 1e6, loaders=K, budget_200M=budget, budget_per_loader=budget / K,
                                 generic_and_bound_per_loader=tb, budget_over_bound=budget / K / tb))
    with open(guard.WORK / "named_shapes.csv", "w", newline="") as h:
        w = csv.DictWriter(h, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("\nshape            b J   A    n  RC   Q   T_heur floor(M) CCX/pass<200M  /loader  bound/loader ratio")
    for r in rows:
        if r["brot"] in (6, 7) and r["J"] in (5, 6) or (r["brot"] == 8 and r["J"] == 6 and r["R"] == 7):
            print(f"({r['R']:2d},{r['B']:3d},{r['C']:2d})  {r['brot']} {r['J']} {r['A']:5d} {r['address_bits']:2d} {r['RC']:4d} {r['Q']:4d} {r['T_heur']:6d} {r['floor_M']:7.1f} {r['budget_200M']:10.0f} {r['budget_per_loader']:9.1f} {r['generic_and_bound_per_loader']:9.1f} {r['budget_over_bound']:8.2f}")
