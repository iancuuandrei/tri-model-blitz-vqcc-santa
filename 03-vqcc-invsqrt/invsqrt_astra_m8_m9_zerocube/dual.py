# SPDX-License-Identifier: Apache-2.0
from fractions import Fraction
import numpy as np
import math, warnings
def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def exact_dual(M):
    """Solve M.T @ w = (0,...,0,1) by exact elimination on a simplex support."""
    n, c = M.shape
    rows = [
        [Fraction(int(v)) for v in column] + [Fraction(j == c - 1)] for j, column in enumerate(M.T)
    ]
    piv = []
    for j in range(n):
        pos = next((k for k in range(len(piv), len(rows)) if rows[k][j]), None)
        if pos is None:
            continue
        row = rows.pop(pos)
        a = row[j]
        row = [v / a for v in row]
        for k, r in enumerate(rows):
            if r[j]:
                rows[k] = [x - r[j] * y for x, y in zip(r, row)]
        rows.insert(len(piv), row)
        piv.append(j)
    check(all(r[-1] == 0 for r in rows[len(piv) :]), "inconsistent rational support")
    lam = [Fraction(0)] * n
    for i, p in enumerate(piv):
        lam[p] = rows[i][-1]
    check(min(lam) >= 0 and sum(lam) == 1, "dual infeasible")
    d = math.lcm(*(x.denominator for x in lam))
    z = [int(x * d) for x in lam]
    check(
        all(sum(zz * int(v) for zz, v in zip(z, column)) == 0 for column in M.T[:-1]),
        "bad cancellation",
    )
    return z


def witness(a, e, t, u, pool, j=None, fixed=None):
    from scipy.optimize import linprog, OptimizeWarning

    n = len(pool)
    x = a[:, pool].T
    if j is not None:
        shift = fixed - u[j]
        err = e[pool] + x[:, j] * np.int64(shift)
        x = np.delete(x, j, axis=1)
    else:
        err = e[pool]
        shift = 0
    M = np.column_stack([np.vstack([x, -x]), np.ones(2 * n, dtype=np.int8)])
    rhs = np.r_[t[pool] - err, t[pool] + err]
    scale = max(1 << 26, abs(shift) // 32)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=OptimizeWarning, message="Unrecognized options.*"
        )
        sol = linprog(
            np.r_[np.zeros(x.shape[1]), -1.0],
            A_ub=M,
            b_ub=rhs / scale,
            bounds=(None, None),
            method="highs-ds",
            options=dict(
                threads=1,
                parallel=False,
                primal_feasibility_tolerance=1e-9,
                dual_feasibility_tolerance=1e-9,
            ),
        )
    check(sol.success, sol.message)
    hit = np.flatnonzero(sol.ineqlin.marginals < 0)
    weights = exact_dual(M[hit])
    num = sum(int(rhs[i]) * w for w, i in zip(weights, hit))
    den = sum(weights)
    support = [[int(pool[i % n]) + 1, 1 if i < n else -1, w] for w, i in zip(weights, hit) if w]
    return dict(
        column=j,
        fixed_units=fixed,
        numerator=num,
        denominator=den,
        upper_floor=num // den,
        terms=support,
    )


