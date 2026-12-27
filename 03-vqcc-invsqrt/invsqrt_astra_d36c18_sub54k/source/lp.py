# SPDX-License-Identifier: Apache-2.0
# Adapted from the local Fusion rotation_lp.py.
from __future__ import annotations
import argparse, json, math, os, sys, warnings
from fractions import Fraction
from decimal import Decimal, localcontext
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, OptimizeWarning

SCALE = 1 << 26
MOD = 1 << 64
def fit(masks, err, tol, *, seed=(), stop_if_infeasible=False, nround=65):
    """Solve max t subject to |err + masks.T @ delta| + t <= tol for each x.

    The restricted primal objective is an upper bound. An integer angle vector
    checked on every x gives the reported lower bound, even with LP roundoff.
    """
    base = tol - np.abs(err)
    cuts = set(np.argpartition(base, 384)[:384].tolist()) | set(range(256)) | set(seed)
    cuts.update(np.linspace(0, len(err) - 1, 192, dtype=int).tolist())
    n = len(masks)
    for it in range(nround):
        idx = np.array(sorted(cuts), dtype=int)
        a = masks[:, idx].T.astype(np.float64)
        mat = np.column_stack([np.vstack([a, -a]), np.ones(2 * len(a))])
        rhs = np.r_[tol[idx] - err[idx], tol[idx] + err[idx]] / SCALE
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=OptimizeWarning, message="Unrecognized options.*"
            )
            res = linprog(
                np.r_[np.zeros(n), -1.0],
                A_ub=mat,
                b_ub=rhs,
                bounds=(None, None),
                method="highs-ds",
                options=dict(
                    threads=1,
                    parallel=False,
                    primal_feasibility_tolerance=1e-8,
                    dual_feasibility_tolerance=1e-8,
                ),
            )
        if not res.success:
            raise RuntimeError(res.message)
        upper = -res.fun * SCALE
        if stop_if_infeasible and upper < -10:
            return dict(restricted_upper=upper, rounds=it + 1, rows=len(idx), rejected=True), idx
        delta = np.rint(res.x[:-1] * SCALE).astype(np.int64)
        assert np.max(np.abs(delta)) < 2**53
        resid = err.copy()
        for row, d in zip(masks, delta):
            if d:
                resid += row * d
        margin = tol - np.abs(resid)
        w = int(margin.argmin())
        low = int(margin[w])
        # Include the worst constraints of both signs. A rounding unit per
        # coefficient leaves a safe stopping tolerance for the integer fit.
        if low >= upper - n - 2:
            return dict(
                margin=low,
                worst_x=w + 1,
                failures=int((margin < 0).sum()),
                rows=len(idx),
                input_count=len(err),
                rounds=it + 1,
                restricted_upper=upper,
                delta=delta.tolist(),
                rejected=False,
            ), idx
        bad = np.flatnonzero(margin < upper - n - 2)
        if len(bad) > 128:
            bad = bad[np.argpartition(margin[bad], 127)[:128]]
        old = len(cuts)
        cuts.update(bad.tolist())
        if len(cuts) == old:
            raise RuntimeError(("stuck", low, upper))
    raise RuntimeError("HiGHS cutting plane round limit")

