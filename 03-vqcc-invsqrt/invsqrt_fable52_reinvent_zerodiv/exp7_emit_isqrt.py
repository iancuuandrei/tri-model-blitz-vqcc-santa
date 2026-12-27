"""Paradigm 3, gate-level: in-place non-restoring integer square root to P bits followed by
ONE non-restoring division 2^(P+Br)/(2s+1), emitted and executed on ALL 3,133,452 inputs.
NORM / END credited at V30-grade prices; everything else is real gates on the tape.
"""
import json, math, sys, time
import numpy as np
import common
from rsim import Tape
import rarith as R

P = int(sys.argv[1]) if len(sys.argv) > 1 else 25
BR = 25
xs = common.all_x()
L, f = common.normalise(xs)
tgt, tol = common.reference()
e = L >> 1
n22 = xs.astype(np.int64) << (2 * (10 - e)).astype(np.int64)
N = len(xs)


def addsub(t, a, b, sgn):            # a += b if sgn == 0 else a -= b
    for q in a: t.cx(sgn, q)
    R.add(t, a, b)
    for q in a: t.cx(sgn, q)


def addsub_inv(t, a, b, sgn):
    for q in a: t.cx(sgn, q)
    R.sub(t, a, b)
    for q in a: t.cx(sgn, q)


t = Tape(N)
kw = t.load_int(10 - e, 4)
nw = t.load_int(n22, 22)
one = t.new(); t.x(one)
with t.stage("root"):
    D = [t.new() for _ in range(2 * (P - 11))] + nw          # radicand, LSB first
    W = [t.new(), t.new()]
    Qb = []
    for i in reversed(range(P)):
        W = [D[2 * i], D[2 * i + 1]] + W
        ql = Qb[-1] if Qb else one
        t1 = t.new(); t.cx(ql, t1); t.x(t1)
        addsub(t, W, [one, t1] + Qb[::-1], ql)
        t.x(t1); t.cx(ql, t1); t.free(t1)
        top = W.pop(); assert np.array_equal(t.w[top], t.w[W[-1]]); t.x(top); Qb.append(top)   # sign copy -> root bit
root = t.read_int(Qb[::-1])
ref = np.floor(np.sqrt((n22 << (2 * (P - 11))).astype(np.float64))).astype(np.int64)
for _ in range(3):                                           # exact integer correction
    ref -= (ref * ref > (n22 << (2 * (P - 11))))
    ref += ((ref + 1) * (ref + 1) <= (n22 << (2 * (P - 11))))
assert np.array_equal(root, ref), "root mismatch"
root_fwd = t.tof
with t.stage("divide"):
    dv = [one] + Qb[::-1]
    cb = int(round(1.4142 * 2 ** (P - 1)))                    # rounding constant ~ s
    assert cb < 1 << (BR + 1)
    V = [t.new() for _ in range(P + 2)]; t.x(V[P - 1])
    digs = []
    for i in reversed(range(BR + 1)):
        nb = t.new()
        if (cb >> i) & 1: t.x(nb)
        V = [nb] + V
        addsub(t, V, dv, digs[-1] if digs else one)
        top = V.pop(); assert np.array_equal(t.w[top], t.w[V[-1]]); t.x(top); digs.append(top)  # sign copy -> digit
fwd = t.tof
# digit of a row is fixed by the PREVIOUS sign: Q = 2^Br + sum_{i<Br} (2 b_{i+1} - 1) 2^i - (1 - b_0)
Y = np.full(N, 1 << BR, dtype=np.int64)
for r in range(BR):
    Y += (2 * t.bits(digs[r]).astype(np.int64) - 1) << (BR - 1 - r)
Y -= 1 - t.bits(digs[BR]).astype(np.int64)
assert np.array_equal(Y, ((1 << (P + BR)) + cb) // (2 * ref + 1)), "quotient mismatch"
del ref, root
live_phase = t.live()
margin, wx, ratio = common.word_margin(Y, e, BR, tgt, tol)
del Y
with t.stage("divide (undo)"):
    for i in range(BR + 1):
        top = digs.pop(); t.x(top); V.append(top)
        addsub_inv(t, V, dv, digs[-1] if digs else one)
        nb = V.pop(0)
        if (cb >> i) & 1: t.x(nb)
        t.free(nb)
    t.x(V[P - 1])
    for q in V: t.free(q)
with t.stage("root (undo)"):
    for i in range(P):
        top = Qb.pop(); t.x(top); W.append(top)
        ql = Qb[-1] if Qb else one
        t1 = t.new(); t.cx(ql, t1); t.x(t1)
        addsub_inv(t, W, [one, t1] + Qb[::-1], ql)
        t.x(t1); t.cx(ql, t1); t.free(t1)
        W = W[2:]
    for q in W: t.free(q)
    for q in D[: 2 * (P - 11)]: t.free(q)
t.x(one); t.free(one)
assert np.array_equal(t.read_int(nw), n22) and t.live() == 26
n_rot = 10 + BR - 3                                       # the word is affine in the BR+1 sign bits
c_rot = common.rot_toffoli_eq(n_rot, margin, 1)
T = t.tof + common.NORM_CREDIT + common.END_CREDIT
Q = max(t.peak, live_phase + 10 + 2)
res = dict(P=P, Br=BR, all_inputs=N, margin_units=margin, worst_x=wx, worst_err_over_tol=ratio,
           status="PASS" if margin > 0 else "FAIL", n_rot=n_rot, c_rot=c_rot, core_toffoli=t.tof,
           core_forward=fwd, root_forward=root_fwd, T_total=T, Q=Q, peak_emitted=t.peak,
           live_at_phase=live_phase, score=Q * (T + c_rot),
           stages=dict(t.by_stage), peak_by_stage=t.peak_stage)
print(json.dumps(res, indent=1))
json.dump(res, open(f"exp7_emit_isqrt_P{P}.json", "w"), indent=1)
