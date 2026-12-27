# SPDX-License-Identifier: Apache-2.0
# Q36 change: move the optional local simulation cache into tmp/.
"""Exact-domain angle fitting on qhdl BitSim observables with HiGHS and integer certification."""

from __future__ import annotations
import argparse, json, math, os, sys, warnings
from fractions import Fraction
from decimal import Decimal, localcontext
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, OptimizeWarning

ROOT = Path(__file__).resolve().parent
os.environ["QHDL_INVSQRT_REF_CACHE"] = str(ROOT / "tmp/reference.npz")
TOOLS = Path(
    os.environ.get(
        "T", ROOT.parents[2] / "00-alphaevolve-arena/research/sota_repos/manwithacat-tools"
    )
)
sys.path.insert(0, str(TOOLS / "scripts"))
import qhdl_bitsim as B

SCALE = 1 << 26
MOD = 1 << 64


def observe(path, snapshots=False):
    ops, hdr, xq = B.parse_kmx(path)
    inds = [i for i, o in enumerate(ops) if o.code == B.C_ZPOW and o.angle % (1 << 61)]
    nq = max(max(op.q, default=0) for op in ops) + 1
    masks = np.empty((len(inds), B.MAX_X), dtype=np.int8)
    snap = {}
    sim = B.BitSim(ops, num_qubits=nq, x_qubits=xq, count_toffoli=True)

    def capture(i, s):
        assert s.act is None and ops[i].cond < 0, "conditioned rotation requires a separate fit"
        k = inds.index(i)
        masks[k] = B.unpack_bits(s.q[ops[i].q[0]], s.n)
        if snapshots and min(ops[i].angle, MOD - ops[i].angle) < (1 << 32):
            snap[k] = s.q.copy()

    sim.run(snaps=inds, on_snap=capture)
    assert sim.x_restored() and sim.scratch_clean() and sim.dirty == 0
    target, tol = B.invsqrt_reference()
    err = (sim.phase_units() - target).view(np.int64)
    assert np.abs(err).max() < 2**45, "outside the local unwrapped LP chart"
    units = [ops[i].angle if ops[i].angle < MOD // 2 else ops[i].angle - MOD for i in inds]
    print(
        "observed",
        len(inds),
        "rotations, margin",
        int((tol.astype(np.int64) - np.abs(err)).min()),
        "units",
        units,
        flush=True,
    )
    return masks, err, tol.astype(np.int64), units, inds, snap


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


def charge(n, margin):
    if margin <= 0:
        return None
    return n / 4 * (0.56 * math.log2(MOD * n / (math.pi * margin)) + 5.3)


def render(path, out, inds, newunits, extra=None):
    ops, hdr, _ = B.parse_kmx(path)
    text = [o.text for o in ops]
    for k, i in enumerate(inds):
        t = newunits[k] % MOD
        q = ops[i].q[0]
        if t:
            with localcontext() as ctx:
                ctx.prec = 80
                frac = format(Decimal(t) / Decimal(1 << 63), "f")
            text[i] = f"Z_POW q{q} {frac}"
        else:
            text[i] = ""
        if extra and k in extra:
            before, after = extra[k]
            text[i] = "\n".join([*before, text[i], *after])
    out.write_text("\n".join(hdr + [s for s in text if s]) + "\n", encoding="ascii", newline="\n")


def solve(path, folder, drop=3):
    folder.mkdir(parents=True, exist_ok=True)
    a, err, tol, u, inds, snap = observe(path, True)
    base, cuts = fit(a, err, tol)
    base["synth_equivalent"] = charge(len(a), base["margin"])
    report = dict(
        input=str(path), source_units=u, rotation_op_indices=inds, fit=base, drop_trials=[]
    )
    print("base fit", base, flush=True)
    np.savez(
        folder / "features.npz",
        a=a,
        err=err,
        tol=tol,
        indices=inds,
        units=u,
        cuts=cuts,
        **{f"gate{k}": v for k, v in snap.items()},
    )
    render(path, folder / "refit.kmx", inds, [v + d for v, d in zip(u, base["delta"])])
    for j in np.argsort(np.abs(u))[:drop]:
        keep = [i for i in range(len(a)) if i != j]
        delta = err - a[j] * np.int64(u[j])
        trial, _ = fit(a[keep], delta, tol, seed=cuts, stop_if_infeasible=True)
        trial.update(removed=int(j), removed_units=u[j])
        if "margin" in trial:
            trial["synth_equivalent"] = charge(len(a) - 1, trial["margin"])
            v = [u[i] + trial["delta"][keep.index(i)] if i != j else 0 for i in range(len(a))]
            if trial["margin"] > 0:
                render(path, folder / f"drop{j}.kmx", inds, v)
        print("drop", trial, flush=True)
        report["drop_trials"].append(trial)
    (folder / "lp.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kmx", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--drop", type=int, default=3)
    args = p.parse_args()
    solve(args.kmx, args.output, args.drop)
