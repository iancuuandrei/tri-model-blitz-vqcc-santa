#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate and independently check rational dual certificates for this exact phase basis.
The chart fixes the integer number of turns already selected on each x.
"""

from __future__ import annotations
from pathlib import Path
from fractions import Fraction
import hashlib, json, math, sys, os, warnings
from itertools import chain
import numpy as np
from build import ROOT, sha


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


# Local unmodified copy of the Apache-2.0 independent simulator.
sys.path.insert(0,str(ROOT/'vendor'))
os.environ['QHDL_INVSQRT_REF_CACHE']=str(ROOT/'tmp/reference.npz')
import qhdl_bitsim as B

SOURCE = ROOT / "output/invsqrt.kmx"
DEST = ROOT / "analysis/angle_certificate.json"
N = 3_133_452


def matrix(xs=None):
    ops, hdr, xq, nq = B.load(SOURCE)
    inds = [i for i, o in enumerate(ops) if o.code == B.C_ZPOW and o.angle % (1 << 61)]
    check(len(inds) == 33, "expected 33 non-T phases")
    units = [ops[i].angle if ops[i].angle < (1 << 63) else ops[i].angle - (1 << 64) for i in inds]
    # Complemented observations are converted back to positive coefficients.
    check(all(0 < abs(u) < 1 << 61 for u in units), "unexpected fine angle")
    s = B.BitSim(ops, num_qubits=nq, x_qubits=xq, rows=xs)
    m = np.empty((len(inds), s.n), np.int8)

    def capture(i, sim):
        check(ops[i].cond < 0 and sim.act is None, "guarded rotation")
        m[inds.index(i)] = B.unpack_bits(sim.q[ops[i].q[0]], sim.n)

    s.run(snaps=inds, on_snap=capture)
    check(s.x_restored() and s.scratch_clean() and not s.dirty, "failed zero-branch simulation")
    if xs is None:
        from model import ref as reference

        target, tol = reference(np.arange(1, N + 1))
    else:
        rs = [math.isqrt((1 << 130) // int(x)) for x in xs]
        target = np.array([((r + 1) // 2) % (1 << 64) for r in rs], np.uint64)
        tol = np.array([r >> 25 for r in rs], np.int64)
    e = (s.phase_units() - target).view(np.int64)
    m[np.array(units) < 0] ^= 1
    m = np.vstack([m, np.ones((1, len(e)), dtype=np.int8)])
    return m, e, tol.astype(np.int64), [abs(x) for x in units] + [0], inds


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


# Routines adapted from the local Q39 mathematical certificate. See NOTICE.
M = 1 << 61


def find(xs, A, tol, trial=0):
    # Pick a square minor by a sequence of unit pivots.
    a = A.T.astype(np.int64)
    n, m = a.shape
    weight = tol.astype(float) / 1e9
    cols = []
    src = []
    rng = np.random.default_rng(515 + trial)
    for k in range(m):
        avail = np.abs(a) == 1
        ids = np.flatnonzero(avail.any(axis=1))
        if not len(ids):
            return None
        magnitude = np.abs(a).sum(axis=1)
        cost = magnitude * (1.0 + 0.08 * np.log1p(weight))
        if trial:
            cost *= rng.uniform(0.82, 1.18, n)
        ix = int(ids[np.argmin(cost[ids])])
        cand = np.flatnonzero(avail[ix])
        freq = np.abs(a[:, cand]).sum(axis=0).astype(float)
        j = int(cand[np.argmin(freq)])
        sign = int(a[ix, j])
        cols.append(j)
        src.append(int(xs[ix]))
        pivot = a[ix].copy() * sign
        f = a[:, j].copy()
        a -= f[:, None] * pivot
        weight += np.abs(f) * weight[ix]
        a[ix] = 0
    # Invert with integer operations only. The forward pivots were units.
    mat = [
        [int(A[k, np.searchsorted(xs, x)]) for k in cols] + [int(i == j) for j in range(m)]
        for i, x in enumerate(src)
    ]
    for k in range(m):
        if abs(mat[k][k]) != 1:
            return None
        mat[k] = [mat[k][k] * v for v in mat[k]]
        for j in range(m):
            if k != j and mat[j][k]:
                mat[j] = [x - mat[j][k] * y for x, y in zip(mat[j], mat[k])]
    inv = [mat[cols.index(k)][m:] for k in range(m)]
    return dict(observations=src, inverse=inv)


def certify(cert):
    xs = cert["observations"]
    b = cert["inverse"]
    q, e, t, u, _ = matrix(np.array(xs, dtype=np.int64))
    n = len(q)
    check(
        len(xs) == n and len(b) == n and len(set(xs)) == n and all(1 <= x <= N for x in xs),
        "bad minor",
    )
    check(all(abs(int(z)) <= int(y) for z, y in zip(e, t)), "invalid anchor")
    for j, w in enumerate(b):
        check(len(w) == n and all(type(v) == int for v in w), "non-integral inverse")
        for k, r in enumerate(q):
            check(sum(int(v) * c for v, c in zip(r, w)) == int(j == k), "inverse identity failed")
    bound = [sum(abs(c) * (int(y) + abs(int(z))) for c, y, z in zip(w, t, e)) for w in b]
    return dict(
        modulus=M,
        coordinate_bounds=bound,
        sum_bounds=sum(bound),
        twice_max_tolerance=1 << 41,
        unique_unwrap=(sum(bound) + (1 << 41) < M // 2),
        max_absolute_coefficient=max(abs(v) for row in b for v in row),
    )


def build_certificate():
    a, e, t, u, inds = matrix()
    slack = t - np.abs(e)
    print("observed", slack.min(), slack.argmin() + 1, flush=True)
    check(int(slack.min()) == int(json.loads((SOURCE.parent/"vqk.json").read_text())["min_margin_units"]), "validator mismatch")
    pool = np.unique(
        np.r_[
            np.arange(256),
            np.argpartition(slack, 512)[:512],
            np.linspace(0, N - 1, 199, dtype=int),
        ]
    )
    optimum = witness(a, e, t, u, pool)
    print("dual", optimum["numerator"], optimum["denominator"], optimum["upper_floor"], flush=True)
    xs = np.unique(
        np.r_[
            np.arange(1, 1024),
            np.linspace(1024, N, 8192, dtype=np.int64),
            np.random.default_rng(85).integers(1, N + 1, 6144),
        ]
    )
    inv = None
    for i in range(50):
        inv = find(xs, a[:, xs - 1], t[xs - 1], i)
        if inv is None:
            continue
        report = certify(inv)
        if report["unique_unwrap"]:
            break
    check(inv and report["unique_unwrap"], "no valid integer inverse")
    print("unwrapped", report["sum_bounds"], flush=True)
    # The free constant may not be achievable with a particular orientation.
    # Record a second upper bound for the actual complement mask.
    oriented=a[:-1].copy()
    ops,_,_,_=B.load(SOURCE)
    for k,i in enumerate(inds):
        if ops[i].angle >= (1<<63):oriented[k]-=1
    fixed_mask=witness(oriented,e,t,u,pool)
    print('fixed-mask bound',fixed_mask['upper_floor'],flush=True)
    records = []
    for j in range(33):
        for f in (0, M):
            r = witness(a, e, t, u, pool, j, f)
            if r["numerator"] >= 0:
                err = e + np.int64(f - u[j]) * a[j]
                more = np.unique(np.r_[pool, np.argpartition(t - np.abs(err), 2000)[:2000]])
                r = witness(a, e, t, u, more, j, f)
            records.append(r)
        print("column", j, *[r["upper_floor"] for r in records[-2:]], flush=True)
    data = dict(
        circuit=sha(SOURCE),
        n=N,
        units=u,
        ops=inds,
        primal_minimum=int(slack.min()),
        worst_x=int(slack.argmin()) + 1,
        primal_failures=int((slack < 0).sum()),
        full=optimum,
        fixed_mask=fixed_mask,
        restricted=records,
        unwrap={**inv, **report},
    )
    DEST.write_text(json.dumps(data, indent=2) + "\n")


def verify(d=None):
    if d is None:
        d = json.loads(DEST.read_text())
    check(sha(SOURCE) == d["circuit"] and d["n"] == N, "different circuit")
    check(certify(d["unwrap"])["unique_unwrap"], "bad modular bound")
    rows = [d["full"],d["fixed_mask"]] + d["restricted"]
    xx = sorted({x for rec in rows for x, s, w in rec["terms"]})
    check(all(1 <= x <= N for x in xx), "illegal x")
    index = {x: i for i, x in enumerate(xx)}
    a, e, t, u, inds = matrix(np.array(xx, dtype=np.int64))
    check(inds == d["ops"] and u == d["units"], "different basis")
    ops,_,_,_=B.load(SOURCE)
    amat=a.copy()
    for k,i in enumerate(inds):
        if ops[i].angle >= (1<<63):amat[k]-=1
    amat[-1]=0
    proof = set()
    for rec in rows:
        j = rec["column"]
        grid = rec["fixed_units"]
        acc = [0] * len(u)
        num = den = 0
        for x, s, w in rec["terms"]:
            check(type(w) == int and w > 0 and s in (1, -1), "invalid dual multiplier")
            i = index[x]
            ee = int(e[i])
            if j is not None:
                ee += int(a[j, i]) * (grid - u[j])
            num += w * (int(t[i]) - s * ee)
            den += w
            for k in range(len(u)):
                acc[k] += w * s * int((amat if rec is d["fixed_mask"] else a)[k,i])
        check(
            den > 0 and not any(v for k, v in enumerate(acc) if k != j),
            "dual fails to eliminate a free angle",
        )
        check(
            num == rec["numerator"]
            and den == rec["denominator"]
            and num // den == rec["upper_floor"],
            "wrong exact bound",
        )
        if j is not None and num < 0:
            proof.add((j, grid))
    excluded = [j for j in range(33) if (j, 0) in proof and (j, M) in proof]
    result = dict(
        sha256=d["circuit"],
        checked_duals=len(rows),
        distinct_witness_inputs=len(xx),
        margin_floor=d["full"]["upper_floor"],
        fixed_mask_bound=d["fixed_mask"]["upper_floor"],
        primal_minimum_recorded=d["primal_minimum"],
        negative_bounds=len(proof),
        excluded_columns=excluded,
        all_33_excluded=len(excluded) == 33,
        largest_restricted_floor=max(r["upper_floor"] for r in d["restricted"]),
    )
    print(json.dumps(result), flush=True)
    (DEST.parent / "angle_proof_check.json").write_text(json.dumps(result, indent=2) + "\n")
    return result



if __name__=='__main__':
    for job in (x for x in sys.argv[1:] if x!="--verify"):
        SOURCE=ROOT/job/'invsqrt.kmx'
        DEST=SOURCE.parent/'angle_certificate.json'
        try:
            if '--verify' not in sys.argv:
                build_certificate()
            verify()
        except Exception:
            import traceback;traceback.print_exc()
            raise
