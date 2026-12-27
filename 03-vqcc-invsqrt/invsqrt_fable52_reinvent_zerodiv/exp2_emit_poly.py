"""Paradigm 1, step B: gate-level emission of the zero-division piecewise-quadratic oracle
(p = 8, 256 segments, Horner form, coefficients QROM-loaded, +/- row multipliers, measured
unloading) simulated on ALL 3,133,452 inputs.  NORM and END are credited at V30-grade
prices (they are needed unchanged); everything between them is emitted and executed.

Variants:  wide   - short growing product windows kept alive (fewest Toffolis)
           narrow - products accumulated straight into R1 / ACC (fewest wires)
"""
import json, sys, time
import numpy as np
import common
from rsim import Tape
import rarith as R
import rblocks as B
from poly_model import fit_segments

P, D, H = 8, 14, 11
Q1, Q2 = 30, 26               # |beta1| * 2^30 (22 bits, 3 guard bits), beta2 * 2^26 (11 bits)
UX, BR = 30, 25               # ACC unit 2^-30, rotated mantissa bits 25  -> 32 rotations
xs = common.all_x()
L, f = common.normalise(xs)
N = len(xs)
del xs
e = L >> 1
jidx = ((L & 1) << 7) | (f >> D)          # the official reference is loaded only for the check

b = fit_segments(P, 2)
beta2 = b[:, 2]
beta1 = -(b[:, 1] - b[:, 2])              # g = beta0 - tau*(beta1 - beta2*tau)
A1 = np.rint(beta1 * 2.0 ** Q1).astype(np.int64)
A2 = np.rint(beta2 * 2.0 ** Q2).astype(np.int64)
assert A1.max() < 1 << 22 and A2.max() < 1 << 11
SH_IN = H + 1 + Q2 - Q1                     # = 8
SH_OUT = Q1 + D + 2 - UX                    # = 16
NR1 = 24
# inner rows r_b = (A2 << (b+1)) >> SH_IN ;  inner = (S_in + K_in)/2 + (A2 >> SH_IN)
K_in = sum(((A2 << (bb + 1)) >> SH_IN) for bb in range(H))
WN_IN = 16                                 # signed window width reached by the inner rows
TA1 = 2 * A1 - K_in - 2 * (A2 >> SH_IN)    # R1x = TA1 - S_in  (= 2 a)


def build(TA0, narrow, signed_read=False):
    t = Tape(N)
    Lw = t.load_int(L, 5)
    fw = t.load_int(f, 21)
    addr = fw[14:21] + [Lw[0]]
    dl, th = fw[0:14], fw[14 - H:14]
    with t.stage("QROM load"):
        ACC = [t.new() for _ in range(31)]
        R1 = [t.new() for _ in range(NR1)]
        R2 = [t.new() for _ in range(11)]
        ta1 = TA1 + ((1 << (WN_IN - 1)) if not narrow else 0)
        packed = [int(TA0[j]) | (int(ta1[j]) << 31) | (int(A2[j]) << (31 + NR1)) for j in range(256)]
        R.qrom_xor(t, addr, packed, ACC + R1 + R2)
    undo = []
    rows_in = [(th[bb], max(0, SH_IN - 1 - bb), max(0, bb + 1 - SH_IN)) for bb in range(H)]
    rows_out = [(dl[bb], SH_OUT - bb, 0) for bb in range(D)]
    with t.stage("inner product"):
        if narrow:
            for q in R1: t.x(q)
            _, lg = B.pm_rows(t, R1, R2, rows_in, grow=False)
            for q in R1: t.x(q)
            def u_in(lg=lg):
                for q in R1: t.x(q)
                B.pm_rows_undo(t, R1, R2, lg)
                for q in R1: t.x(q)
            undo.append(("inner product", u_in))
        else:
            W1, lg = B.pm_rows(t, [], R2, rows_in)
            assert len(W1) == WN_IN
            t.x(W1[-1])
            R.sub(t, R1, W1)
            def u_in(W1=W1, lg=lg):
                R.add(t, R1, W1); t.x(W1[-1]); B.pm_rows_undo(t, W1, R2, lg)
            undo.append(("inner product", u_in))
    with t.stage("outer product"):
        if narrow:
            for q in ACC: t.x(q)
            _, lg = B.pm_rows(t, ACC, R1, rows_out, grow=False)
            R.add(t, ACC, R1[2:])                       # + R1x/4  (K~)
            for q in ACC: t.x(q)
            def u_out(lg=lg):
                for q in ACC: t.x(q)
                for q in ACC: t.x(q)
                R.add(t, ACC, R1[2:])
                for q in ACC: t.x(q)
                B.pm_rows_undo(t, ACC, R1, lg)
                for q in ACC: t.x(q)
            undo.append(("outer product", u_out))
        else:
            W2, lg = B.pm_rows(t, [], R1, rows_out)
            ext = t.new(); t.cx(W2[-1], ext); W2.append(ext)
            R.add(t, W2, R1[2:])                        # W2 = S + R1x/4 >= 0
            R.sub(t, ACC, W2[:-1])
            def u_out(W2=W2, lg=lg):
                R.add(t, ACC, W2[:-1])
                for q in W2: t.x(q)
                R.add(t, W2, R1[2:])
                for q in W2: t.x(q)
                q = W2.pop(); t.cx(W2[-1], q); t.free(q)
                B.pm_rows_undo(t, W2, R1, lg)
            undo.append(("outer product", u_out))
    word = t.read_int(ACC, signed=signed_read)
    live_at_phase = t.live()
    fwd = t.tof
    for name, fn in reversed(undo):
        with t.stage(name + " (undo)"):
            fn()
    with t.stage("QROM unload"):
        B.qrom_unload(t, addr, packed, ACC + R1 + R2)
    assert np.array_equal(t.read_int(fw), f) and np.array_equal(t.read_int(Lw), L)
    assert t.live() == 26
    return t, word, fwd, live_at_phase


out = {}
for narrow in (False, True):
    t0 = time.time()
    _, V, _, _ = build(np.zeros(256, dtype=np.int64), narrow, True)    # calibration pass
    mx = np.full(256, -np.inf); mn = np.full(256, np.inf)
    for a0 in range(0, N, common.CHUNK):                       # residual per segment, chunked
        sl = slice(a0, a0 + common.CHUNK)
        resid = common.mantissa(L[sl], f[sl]) * 2.0 ** UX + (1 << (UX - BR - 1)) - V[sl]
        np.maximum.at(mx, jidx[sl], resid); np.minimum.at(mn, jidx[sl], resid)
    del V
    TA0 = np.rint((mx + mn) / 2).astype(np.int64)
    assert TA0.min() >= 0 and TA0.max() < 1 << 31
    t, word, fwd, live_ph = build(TA0, narrow)
    assert word.min() >= 0 and word.max() < 1 << 31
    word >>= (UX - BR)
    tgt, tol = common.reference()
    margin, wx, ratio = common.word_margin(word, e, BR, tgt, tol)
    del word, tgt, tol
    n_rot = 10 + BR - 3
    c_rot = common.rot_toffoli_eq(n_rot, margin, 1)
    core = t.tof
    T = core + common.NORM_CREDIT + common.END_CREDIT
    Qp = max(t.peak, live_ph + 10 + 2)     # 10 pad wires for the exponent shift + 2 carries
    key = "narrow" if narrow else "wide"
    out[key] = dict(all_inputs=N, margin_units=margin, worst_x=wx, worst_err_over_tol=ratio,
                    n_rot=n_rot, c_rot=c_rot, core_toffoli=core, core_forward=fwd,
                    core_reverse=core - fwd, norm_credit=common.NORM_CREDIT,
                    end_credit=common.END_CREDIT, T_total=T, Q=Qp, peak_emitted=t.peak,
                    live_at_phase=live_ph, score=Qp * (T + c_rot),
                    stages={k: round(v, 2) for k, v in t.by_stage.items()},
                    peak_by_stage=t.peak_stage)
    print(key, json.dumps(out[key], indent=1), round(time.time() - t0, 1), flush=True)
json.dump(out, open("exp2_emit_poly.json", "w"), indent=1)
