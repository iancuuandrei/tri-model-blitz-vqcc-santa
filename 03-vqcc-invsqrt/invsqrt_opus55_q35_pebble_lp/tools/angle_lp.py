#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact all-x minimax LP for the fine rotation angles of an invsqrt kickmix circuit (HiGHS via scipy).

  python angle_lp.py IN.kmx [OUT.kmx] [--drop J,..] [--report R.json]

1. Simulates every legal x (1..3,133,452) in the HMR-outcome-0 branch (qhdl_bitsim), records the value of the wire of
   every unconditional fine rotation (Z_POW not a multiple of 1/4 turn) and the phase of everything else.
2. Solves  max m  s.t.  |err0(x) + sum_j d_j b_j(x)| <= tol(x) - m  for all x  (d_j = angle change, units 2^-64 turn)
   by cutting planes (start from the tightest rows, add violated rows until none is violated on all x).
3. Reports margin, eps = pi m / n_rot and the verifier's rotation charge n_rot (0.56 log2(1/eps) + 5.3) / 4,
   and writes OUT.kmx with the refitted angles (rounded to the 2^-64 grid; re-checked on all x after rounding).
--drop removes rotations (by index among fine rotations) before the fit (their wires are left unrotated).
Phase convention as the official verifier: target and tol from r = isqrt(2^130 / x).
"""
import argparse
import json
import math
import os
import sys
import time
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, os.environ.get('QHDL_SCRIPTS', '/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import qhdl_bitsim as B  # noqa: E402

TWO64 = 1 << 64


def fine(o):
    if o.code != B.C_ZPOW:
        return False
    a = o.angle % TWO64
    return a % (1 << 61) != 0          # not a multiple of 1/8 turn (Clifford or T)


def collect(path):
    ops, header, xq, nq = B.load(path)
    idx = [i for i, o in enumerate(ops) if fine(o)]
    sim = B.BitSim(ops, num_qubits=nq, x_qubits=xq, outcome='zero')
    bits = []
    stack_depth = []

    def snap(i, s):
        o = ops[i]
        act = s.act
        m = s.q[o.q[0]] if act is None else (s.q[o.q[0]] & act)
        if o.cond >= 0:
            m = m & s._bit(o.cond)
        bits.append(B.unpack_bits(m, s.n))
        stack_depth.append(len(s.stack) + (o.cond >= 0))
    sim.run(snaps=idx, on_snap=snap)
    phase = sim.phase_units()
    angles = np.array([ops[i].angle % TWO64 for i in idx], dtype=object)
    bmat = np.array(bits, dtype=bool)
    rot = np.zeros(sim.n, np.uint64)
    for j in range(len(idx)):
        rot[bmat[j]] += np.uint64(int(angles[j]))
    base = phase - rot                    # uint64 wraps: phase of everything except the fine rotations
    return ops, header, idx, bmat, angles, base, stack_depth, sim


def solve(bmat, base, angles, target, tol, keep, max_iter=60, verbose=True):
    """returns new integer angles (list) for the kept rotations and the margin (units)."""
    J = len(keep)
    A = bmat[keep].T.astype(np.float64)                     # (n, J)
    rot0 = np.zeros(len(base), np.uint64)
    for jj, j in enumerate(keep):
        rot0[bmat[j]] += np.uint64(int(angles[j]))
    err0 = (base + rot0 - target).view(np.int64).astype(np.float64)
    tolf = tol.astype(np.float64)
    # initial rows: tightest under the current angles + a stratified sample
    slack = tolf - np.abs(err0)
    rows = set(np.argsort(slack)[:3000].tolist())
    rng = np.random.default_rng(1)
    rows |= set(rng.choice(len(base), 3000, replace=False).tolist())
    rows |= set(range(0, 2000))
    d = np.zeros(J)
    for it in range(max_iter):
        R = np.array(sorted(rows))
        # variables: d_0..d_{J-1}, m ; maximize m -> minimize -m
        c = np.zeros(J + 1)
        c[-1] = -1.0
        Ar = A[R]
        # err0 + A d <= tol - m   ->  A d + m <= tol - err0
        # -(err0 + A d) <= tol - m -> -A d + m <= tol + err0
        A_ub = np.vstack([np.hstack([Ar, np.ones((len(R), 1))]), np.hstack([-Ar, np.ones((len(R), 1))])])
        b_ub = np.concatenate([tolf[R] - err0[R], tolf[R] + err0[R]])
        scale = 1e9
        res = linprog(c, A_ub=A_ub / 1.0, b_ub=b_ub / scale, bounds=[(None, None)] * (J + 1), method='highs')
        if res.status != 0:
            raise RuntimeError(res.message)
        d = res.x[:J] * scale
        m = res.x[-1] * scale
        e = err0 + A @ d
        viol = np.abs(e) - (tolf - m)
        bad = np.where(viol > 1.0)[0]
        if verbose:
            print(f'  iter {it}: rows {len(R)}, LP margin {m:,.0f}, violated on all x: {len(bad)}', flush=True)
        if len(bad) == 0:
            break
        rows |= set(bad[np.argsort(-viol[bad])[:4000]].tolist())
    newang = [(int(angles[j]) + int(round(d[jj]))) % TWO64 for jj, j in enumerate(keep)]
    return newang, m


def evaluate(bmat, base, angs, keep, target, tol):
    rot = np.zeros(len(base), np.uint64)
    for jj, j in enumerate(keep):
        rot[bmat[j]] += np.uint64(angs[jj])
    err = (base + rot - target).view(np.int64)
    used = np.abs(err).astype(np.uint64)
    margin = int((tol.astype(np.int64) - used.astype(np.int64)).min())
    ratio = used / tol
    return margin, float(ratio.max()), int(np.argmax(ratio)) + 1


def charge(n_rot, margin_units):
    if margin_units <= 0:
        return float('inf'), 0.0
    eps = math.pi * margin_units / TWO64 / n_rot
    t = 0.56 * math.log2(1 / eps) + 5.3
    return n_rot * t / 4, eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out', nargs='?')
    ap.add_argument('--drop', default='')
    ap.add_argument('--report', default=None)
    a = ap.parse_args()
    t0 = time.time()
    ops, header, idx, bmat, angles, base, depth, sim = collect(a.inp)
    target, tol = B.invsqrt_reference()
    print(f'{len(idx)} fine rotations (conditioned depth {sorted(set(depth))}); simulated in {time.time() - t0:.1f} s')
    keep_all = list(range(len(idx)))
    m0, r0, x0 = evaluate(bmat, base, [int(v) for v in angles], keep_all, target, tol)
    c0, e0 = charge(len(idx), m0)
    print(f'current: margin {m0:,} units, worst ratio {r0:.6f} at x={x0}, eps {e0:.4e}, rotation charge {c0:.4f}')
    drop = [int(s) for s in a.drop.split(',') if s]
    keep = [j for j in keep_all if j not in drop]
    newang, mlp = solve(bmat, base, angles, target, tol, keep)
    m1, r1, x1 = evaluate(bmat, base, newang, keep, target, tol)
    c1, e1 = charge(len(keep), m1)
    print(f'refit ({len(keep)} rotations): margin {m1:,} units (LP {mlp:,.0f}), worst ratio {r1:.6f} at x={x1}, '
          f'eps {e1:.4e}, rotation charge {c1:.4f} (delta {c1 - c0:+.4f})')
    rep = dict(n_rot_before=len(idx), margin_before=m0, charge_before=c0, n_rot=len(keep), margin=m1, charge=c1,
               worst_ratio=r1, worst_x=x1, eps=e1, angles_units=[int(v) for v in newang], kept=keep, drop=drop)
    if a.report:
        json.dump(rep, open(a.report, 'w'), indent=1)
    if a.out:
        lines = []
        kj = {idx[j]: jj for jj, j in enumerate(keep)}
        dropped = {idx[j] for j in drop}
        for i, o in enumerate(ops):
            if i in dropped:
                continue
            if i in kj:
                t = o.text.split()
                fr = Fraction(newang[kj[i]], 1 << 63)
                t[2] = str(fr)
                lines.append(' '.join(t))
            else:
                lines.append(o.text)
        B.write_kmx(a.out, header, lines)
        print('wrote', a.out)


if __name__ == '__main__':
    main()
