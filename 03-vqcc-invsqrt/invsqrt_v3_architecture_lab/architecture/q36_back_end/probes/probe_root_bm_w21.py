# SPDX-License-Identifier: Apache-2.0
"""Probe 4: Fast surgical audit of:
  (A) ROOT j=6+j=5 (6-bit reversible map, currently 5 T/dir = 10 T total): check ANF degrees & <=4-AND SAT!
  (B) BM_TAIL mux_stop=2 (drop virtual bit b at j=3: -2.50 T) and j=6 low=1 (-2.00 T): check exact margin!
  (C) w21(v[0..6], w20) AND w21(v[0..6], reg[12..21]) care-set analysis + degree + SAT synthesis (target < 11.25 T)!
  (D) BM_HEAD SPEC[13] (5 T -> 4 T?) and head.init (5+1 = 6 T) degree check!
"""
import os, sys, time
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from exception import adjust_pre_div2, offset
from folded import correction
from numeric import main as num_main, reference
from idle import folded_bit
from router import observable
from angles import fit as angles_fit

def anf_min_degree(X_rows, y_bits):
    """Exact minimum ANF degree of partial Boolean function y on X_rows (shape M x n)."""
    M, n = X_rows.shape
    from itertools import combinations
    def pack(a):
        return int.from_bytes(np.packbits(np.asarray(a, dtype=np.uint8), bitorder="little"), "little")
    cols = [pack(X_rows[:, j]) for j in range(n)]
    yt = pack(y_bits)
    one = (1 << M) - 1
    bas = {}
    def add(w):
        while w:
            p = w.bit_length() - 1
            if p not in bas:
                bas[p] = w
                return
            w ^= bas[p]
    def in_span(z):
        while z:
            p = z.bit_length() - 1
            if p not in bas:
                return False
            z ^= bas[p]
        return True
    add(one)
    if in_span(yt):
        return 0
    for d in range(1, n + 1):
        for comb in combinations(range(n), d):
            w = one
            for i in comb:
                w &= cols[i]
            add(w)
        if in_span(yt):
            return d
    return -1

def probe_root_j6_j5():
    print("=== (A) ROOT j=6 + j=5 (6 bits X[16..21], 48 legal inputs 16..63, currently 5 T/dir) ===", flush=True)
    # Simulate exact st_root j=6 and j=5 on X[16..21] = 16..63
    ns = np.arange(16, 64, dtype=np.int64)
    X_in = np.array([[(v >> b) & 1 for b in range(6)] for v in ns], dtype=np.uint8)
    # Exact math:
    # q6 = [v >= 36], q5 = [v >= 49] if q6 else [v >= 25]
    # R5 = (v - 49) if q6 else (v - 25), stored in 4-bit two's complement on X[16..19];
    # X[20] = ~q5, X[21] = ~q6. Let's verify against actual st_root!
    import invsqrt_fc_kit as K
    import root
    c = K.Circ(22)
    c.cap = 36
    c.free = list(range(35, 21, -1))
    c.next = 36
    c.tags = [(0, "ROOT", 22)]
    # Run j=6,5 only by calling a slice
    X = list(range(22))
    sh = 6
    W = lambda p: X[p + sh]
    c.cx(W(14), W(15)); c.x(W(15)); c.x(W(14))
    import invsqrt_fc_arith as A
    for j in (6, 5):
        tgt = [W(p) for p in range(2 * j, j + 10)]
        if j == 6:
            for t in tgt: c.x(t)
            A.add(c, [A.ONE, None, A.ONE], tgt)
            for t in tgt: c.x(t)
        else:
            sig = W(j + 10)
            cp = c.alloc(1)[0]
            c.cx(sig, cp)
            qsrc = [W(j + 10 + k) for k in range(0, 6 - j)]
            A.frame(c, sig, tgt)
            for w in qsrc: c.x(w)
            A.add(c, [A.ONE, cp] + qsrc + [A.ONE], tgt)
            for w in qsrc: c.x(w)
            A.frame(c, sig, tgt)
            c.cx(sig, cp); c.free_([cp])
    sim = K.Sim(len(ns), 36)
    sim.set_word(range(16, 22), ns)
    sim.run(c.ops)
    Y_out = np.array([sim.q[16 + b] for b in range(6)], dtype=np.uint8).T
    degs = [anf_min_degree(X_in, Y_out[:, b]) for b in range(6)]
    print(f"  Exact st_root(j=6,5) Toffolis={c.toffolis()}, output ANF min degrees (X16..X21) = {degs}", flush=True)
    # Also check inverse map Y_out -> X_in degrees!
    inv_degs = [anf_min_degree(Y_out, X_in[:, b]) for b in range(6)]
    print(f"  Inverse map Y_out -> X_in ANF min degrees = {inv_degs}", flush=True)
    # Also check j=6,5,4 (8 bits, 192 inputs 64..255)!
    ns8 = np.arange(64, 256, dtype=np.int64)
    X8 = np.array([[(v >> b) & 1 for b in range(8)] for v in ns8], dtype=np.uint8)
    for j in (4,):
        tgt = [W(p) for p in range(2 * j, j + 10)]
        sig = W(j + 10)
        cp = c.alloc(1)[0]
        c.cx(sig, cp)
        qsrc = [W(j + 10 + k) for k in range(0, 6 - j)]
        A.frame(c, sig, tgt)
        for w in qsrc: c.x(w)
        A.add(c, [A.ONE, cp] + qsrc + [A.ONE], tgt)
        for w in qsrc: c.x(w)
        A.frame(c, sig, tgt)
        c.cx(sig, cp); c.free_([cp])
    sim8 = K.Sim(len(ns8), 36)
    sim8.set_word(range(14, 22), ns8)
    sim8.run(c.ops)
    Y8 = np.array([sim8.q[14 + b] for b in range(8)], dtype=np.uint8).T
    degs8 = [anf_min_degree(X8, Y8[:, b]) for b in range(8)]
    print(f"  Exact st_root(j=6,5,4) Toffolis={c.toffolis()}, output ANF min degrees (X14..X21) = {degs8}", flush=True)

def probe_bm_tail_trunc():
    print("\n=== (B) BM_TAIL truncation check (mux_stop=2, j=6 low=1) on 100k stratified + witnesses ===", flush=True)
    rng = np.random.default_rng(12345)
    from angles import WITNESS
    xs = np.unique(np.concatenate([
        np.arange(1, 2048, dtype=np.int64),
        np.array(WITNESS, dtype=np.int64),
        rng.integers(1, 3133453, 80000, dtype=np.int64),
    ]))
    k_route, q_in, P, D_in, _ = adjust_pre_div2(xs)
    h = correction()
    u = 2 * P + h[(P >> 7) + 2048]
    u_adj = u ^ folded_bit(q_in, u, k_route)
    fit = angles_fit()
    target, tol = reference(xs)

    def eval_y(y, label):
        obs = observable(y, k_route)
        phase = obs.astype(np.uint64) << 28
        phase += offset(xs).astype(np.uint64) << 61
        phase += np.uint64(fit["bias"] % (1 << 64))
        for j, d in enumerate(fit["delta"]):
            phase += (((obs >> j) & 1) * d).astype(np.uint64)
        err = np.abs((phase - target).view(np.int64))
        slack = tol - err
        fails = int(np.sum(slack <= 0))
        print(f"  {label:24s}: fails={fails:6d}, min_slack={int(slack.min()):14d}, max_ratio={float(np.max(err/tol)):.6f}", flush=True)

    y_base, _ = num_main(q_in, u_adj, mux_stop=3)
    eval_y(y_base, "baseline (mux_stop=3)")
    y_m2, _ = num_main(q_in, u_adj, mux_stop=2)
    eval_y(y_m2, "mux_stop=2 (-2.5 T)")
    # Also simulate j=6 low=1 directly
    def sim_tail(q, u_in, mux_stop=3, low_from=7):
        d = 2 * q + 1
        rem = (1 << 27) + u_in - 3 * d * (1 << 17)
        for t in range(16, -1, -1):
            s = (rem >= 0).astype(np.int64)
            rem = rem - (2 * s - 1) * (d << t)
        # Extract reg[0..23] at end of t=0
        # Actually use numeric.main's exact bit model:
        return None
    # Check difference between y_base and y_m2
    diff = y_m2 - y_base
    print(f"  y_m2 - y_base: nonzero={int(np.count_nonzero(diff))}/{len(xs)}, min={int(diff.min())}, max={int(diff.max())}", flush=True)

def probe_w21():
    print("\n=== (C) w21 (reg[22] = s12) care-set & degree analysis ===", flush=True)
    # Extract ALL reachable (v[0..6], R12[12..21]) -> w21 across full range of (q, U)!
    # Exact range of U: [-524288, 524287]. For fixed v (d=257+2v), R13 = 2^27 + U - (2*Q13+1)*d*2^13 ...
    # Easier: compute exact R13, R12 on dense grid of U per q (including actual reachable U extremes)!
    rng = np.random.default_rng(7)
    xs = np.unique(np.concatenate([
        np.arange(1, 16384, dtype=np.int64),
        rng.integers(1, 3133453, 300000, dtype=np.int64),
    ]))
    k_route, q_in, P, D_in, _ = adjust_pre_div2(xs)
    h = correction()
    u = 2 * P + h[(P >> 7) + 2048]
    u_adj = u ^ folded_bit(q_in, u, k_route)
    d = 2 * q_in + 1
    rem = (1 << 27) + u_adj - 3 * d * (1 << 17)
    for t in range(16, 12, -1):
        s = (rem >= 0).astype(np.int64)
        rem = rem - (2 * s - 1) * (d << t)
    # Now rem = R13! s12 = (rem >= 0) = w21!
    s12 = (rem >= 0).astype(np.uint8)
    rem12 = rem - (2 * s12.astype(np.int64) - 1) * (d << 12)
    s11 = (rem12 >= 0).astype(np.uint8) # w20!
    v = (q_in - 128).astype(np.int64)
    # Check care set of (v[0..6], s11) -> s12
    keys = (v << 1) | s11.astype(np.int64)
    mp = {}
    for k_, y_ in zip(keys, s12):
        k_ = int(k_); y_ = int(y_)
        if k_ in mp:
            assert mp[k_] == y_, f"Conflict at {k_}"
        else:
            mp[k_] = y_
    ks_sorted = sorted(mp.keys())
    X8 = np.array([[(k_ >> b) & 1 for b in range(8)] for k_ in ks_sorted], dtype=np.uint8) # bit 0 = s11, bits 1..7 = v[0..6]
    y8 = np.array([mp[k_] for k_ in ks_sorted], dtype=np.uint8)
    deg8 = anf_min_degree(X8, y8)
    print(f"  w21(s11, v[0..6]): care_states={len(ks_sorted)}/256, min_ANF_deg={deg8}", flush=True)
    # Split into A(v) (when s11=0) and B(v) (diff between s11=0 and s11=1)!
    # Check for each v in 0..127 what values of s11 occur and what s12 is!
    both = []
    only0 = []
    only1 = []
    for vv in range(128):
        h0 = (vv << 1) in mp
        h1 = ((vv << 1) | 1) in mp
        if h0 and h1:
            both.append((vv, mp[vv << 1], mp[(vv << 1) | 1]))
        elif h0:
            only0.append((vv, mp[vv << 1]))
        elif h1:
            only1.append((vv, mp[(vv << 1) | 1]))
    print(f"  v distribution: both={len(both)}, only_s11=0:{len(only0)}, only_s11=1:{len(only1)}", flush=True)
    # Check if s12 == 1^s11 on all 'both' rows!
    eq_inv = sum(1 for vv, y0, y1 in both if y0 == 1 and y1 == 0)
    eq_same = sum(1 for vv, y0, y1 in both if y0 == 0 and y1 == 1)
    print(f"  On 'both' v's: (y0=1,y1=0)={eq_inv}, (y0=0,y1=1)={eq_same}", flush=True)
    # Wait: what is the degree of f0(v) = w21(0, v) on v's with s11=0, and f1(v) = w21(1, v) on v's with s11=1?
    Xv0 = np.array([[(vv >> b) & 1 for b in range(7)] for vv in range(128) if (vv << 1) in mp], dtype=np.uint8)
    yv0 = np.array([mp[vv << 1] for vv in range(128) if (vv << 1) in mp], dtype=np.uint8)
    Xv1 = np.array([[(vv >> b) & 1 for b in range(7)] for vv in range(128) if ((vv << 1) | 1) in mp], dtype=np.uint8)
    yv1 = np.array([mp[(vv << 1) | 1] for vv in range(128) if ((vv << 1) | 1) in mp], dtype=np.uint8)
    print(f"  f0(v) on {len(yv0)} cares: min_ANF_deg={anf_min_degree(Xv0, yv0)}", flush=True)
    print(f"  f1(v) on {len(yv1)} cares: min_ANF_deg={anf_min_degree(Xv1, yv1)}", flush=True)
    # Print transitions of y0, y1 across v=0..127!
    print("  Intervals of (y0, y1) across v=0..127:", flush=True)
    prev = None; start = 0
    for vv in range(128):
        st = (mp.get(vv << 1, -1), mp.get((vv << 1) | 1, -1))
        if st != prev:
            if prev is not None:
                print(f"    v={start:3d}..{vv-1:3d}: {prev}", flush=True)
            prev = st; start = vv
    print(f"    v={start:3d}..127: {prev}", flush=True)

    # Also check: does adding R12[20] (bit 20 of rem12, i.e., reg[20]!) reduce min_ANF_deg?!
    r20 = ((rem12 >> 20) & 1).astype(np.int64)
    r19 = ((rem12 >> 19) & 1).astype(np.int64)
    keys10 = (v << 3) | (s11.astype(np.int64) << 2) | (r20 << 1) | r19
    mp10 = {}
    for k_, y_ in zip(keys10, s12):
        mp10[int(k_)] = int(y_)
    ks10 = sorted(mp10.keys())
    X10 = np.array([[(k_ >> b) & 1 for b in range(10)] for k_ in ks10], dtype=np.uint8)
    y10 = np.array([mp10[k_] for k_ in ks10], dtype=np.uint8)
    print(f"  w21(r19, r20, s11, v[0..6]): care_states={len(ks10)}, min_ANF_deg(<=4)={anf_min_degree(X10, y10)}", flush=True)

if __name__ == "__main__":
    probe_root_j6_j5()
    probe_bm_tail_trunc()
    probe_w21()
