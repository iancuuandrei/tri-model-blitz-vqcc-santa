# SPDX-License-Identifier: Apache-2.0
"""Test:
  1. BM_TAIL j=6, j=5, j=4 with low=1 AND reg[0] allowed inside cin (0.00 T, saving -2.0/-2.0/-2.5 T each!)
  2. Exact GF(2) idle.py (0-T CNOT taps) + 33-angle minimax LP refit for:
     - cin3 = v0 ^ s ^ ref (-2.50 T! Already proved 0 impossible inputs on ALL 3.13M!)
     - cin3 = v0 ^ s ^ ref + j=6 low=1 (best cin6 with reg[0]!) (-4.50 T!)
     - cin3 = v0 ^ s ^ ref + j=5,6 low=1 (-6.50 T!)
"""
import os, sys, time, math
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
from numeric import reference
from router import observable
from angles import fit as angles_fit, WITNESS
from probe_bm_tail_lp import solve_minimax_lp

def sim_main_reg0(q, u, mux_stop=3, low_from=7, cin_fns=None):
    """Exact bit-accurate BM + BM_TAIL where cin_fns[j](d, s, ref, reg0) can read reg[0] when low=1!"""
    cin_fns = cin_fns or {}
    d = 2 * q + 1
    v = (1 << 27) + u
    h = v // (2 * d)
    v = v - (2 * h + 1) * d
    y = 2 * h + (v >= 0)
    reg = v & 0x3FF
    ref = None
    for j in range(1, 8):
        s = (reg >> (10 - j)) & 1
        if j == 2:
            ref = s
        low = int(j >= low_from)
        width = 10 - j - low
        mask_w = (1 << width) - 1
        win = (reg >> low) & mask_w
        f = 1 - s
        f_mask = np.where(f == 1, mask_w, 0)
        win_f = win ^ f_mask
        sub = d >> (j + low)
        if j in cin_fns:
            cin = cin_fns[j](d, s, ref if ref is not None else s, reg & 1)
        elif j == 1:
            cin = s
        elif j == 2:
            cin = 1 - s
        elif j == 3 and mux_stop >= 3:
            cin = np.where(s == ref, (d >> 1) & 1, (d >> 2) & 1)
        else:
            cin = (d >> (j + low - 1)) & 1
        win_new_f = (win_f + sub + cin) & mask_w
        win_new = win_new_f ^ f_mask
        reg = (reg & ~(mask_w << low)) | (win_new << low)
        qbit = 1 - ((reg >> (9 - j)) & 1)
        y = y * 2 + qbit
    return y, reg & 3

def screen_low1_with_reg0():
    N = 3133452
    h = correction()
    fit = angles_fit()
    bias_u = np.uint64(fit["bias"] % (1 << 64))
    deltas = [int(d) for d in fit["delta"]]
    rng = np.random.default_rng(2026)
    xs = np.unique(np.concatenate([
        np.arange(1, 8192, dtype=np.int64),
        np.array(WITNESS, dtype=np.int64),
        rng.integers(1, N + 1, 80000, dtype=np.int64),
    ]))
    k_r, q_i, P_i, _, _ = adjust_pre_div2(xs)
    u_raw = 2 * P_i + h[(P_i >> 7) + 2048]
    target, tol = reference(xs)
    off61 = offset(xs).astype(np.uint64) << 61

    def eval_slack(y):
        obs = observable(y, k_r)
        ph = (obs.astype(np.uint64) << 28) + off61 + bias_u
        for j, d_ in enumerate(deltas): ph += (((obs >> j) & 1) * d_).astype(np.uint64)
        return tol - np.abs((ph - target).view(np.int64))

    def mk_cin(m, b1, b2):
        # bits: 0=1, 1=d[b1], 2=d[b2], 3=s, 4=reg0
        def fn(d, s, ref, r0):
            out = np.full_like(d, m & 1)
            if (m >> 1) & 1: out ^= (d >> b1) & 1
            if (m >> 2) & 1: out ^= (d >> b2) & 1
            if (m >> 3) & 1: out ^= s
            if (m >> 4) & 1: out ^= r0
            return out
        return fn

    def fmt(m, n1, n2):
        ns = ["1", n1, n2, "s", "r0"]
        p = [ns[i] for i in range(5) if (m >> i) & 1]
        return "^".join(p) if p else "0"

    print("=== 1. Screen j=6 low=1 (-2.00 T) with cin6 in span(1, v4, v5, s, reg0) ===", flush=True)
    res6 = []
    for m in range(32):
        fn = mk_cin(m, 5, 6)
        y0, _ = sim_main_reg0(q_i, u_raw & ~1, mux_stop=3, low_from=6, cin_fns={6: fn})
        y1, _ = sim_main_reg0(q_i, u_raw | 1,  mux_stop=3, low_from=6, cin_fns={6: fn})
        best = np.maximum(eval_slack(y0), eval_slack(y1))
        res6.append((int(np.sum(best <= 0)), -int(best.min()), m, int(best.min())))
    res6.sort()
    for imp, _, m, mn in res6[:8]:
        print(f"  j=6 cin6={fmt(m,'v4','v5'):16s} (m={m:2d}): imp={imp:4d}, min_best={mn:14d}", flush=True)

    print("\n=== 2. Screen j=5 low=1 (-2.00 T) with cin5 in span(1, v3, v4, s, reg0) (j=6 normal or low=1) ===", flush=True)
    best_m6 = res6[0][2]
    res5 = []
    for m in range(32):
        fn5 = mk_cin(m, 4, 5)
        fn6 = mk_cin(best_m6, 5, 6)
        y0, _ = sim_main_reg0(q_i, u_raw & ~1, mux_stop=3, low_from=5, cin_fns={5: fn5, 6: fn6})
        y1, _ = sim_main_reg0(q_i, u_raw | 1,  mux_stop=3, low_from=5, cin_fns={5: fn5, 6: fn6})
        best = np.maximum(eval_slack(y0), eval_slack(y1))
        res5.append((int(np.sum(best <= 0)), -int(best.min()), m, int(best.min())))
    res5.sort()
    for imp, _, m, mn in res5[:6]:
        print(f"  j=5,6 cin5={fmt(m,'v3','v4'):16s} (m={m:2d}): imp={imp:4d}, min_best={mn:14d}", flush=True)

    print("\n=== 3. Full 3.13M check of top j=6 low=1 (with reg0!) AND combined with cin3=v0^s^ref (-4.50 T!) ===", flush=True)
    def cin3_fn(d, s, ref, r0):
        return ((d >> 1) & 1) ^ s ^ ref

    for label, ms, lf, fns in [
        (f"j=6 low=1 cin6={fmt(res6[0][2],'v4','v5')}", 3, 6, {6: mk_cin(res6[0][2], 5, 6)}),
        (f"j=6 low=1 cin6={fmt(res6[1][2],'v4','v5')}", 3, 6, {6: mk_cin(res6[1][2], 5, 6)}),
        (f"cin3+j6low1 ({fmt(res6[0][2],'v4','v5')}) (-4.5T)", 2, 6, {3: cin3_fn, 6: mk_cin(res6[0][2], 5, 6)}),
        (f"cin3+j5,6low1 (-6.5T)", 2, 5, {3: cin3_fn, 5: mk_cin(res5[0][2], 4, 5), 6: mk_cin(res6[0][2], 5, 6)}),
    ]:
        imp = 0; forced = 0; mn_all = 1 << 62; wx = -1; ex = []
        for lo in range(1, N + 1, 262144):
            hi = min(lo + 262144, N + 1)
            xf = np.arange(lo, hi, dtype=np.int64)
            kf, qf, Pf, _, _ = adjust_pre_div2(xf)
            uf = 2 * Pf + h[(Pf >> 7) + 2048]
            tf, tolf = reference(xf)
            of61 = offset(xf).astype(np.uint64) << 61
            def es(y):
                obs = observable(y, kf)
                ph = (obs.astype(np.uint64) << 28) + of61 + bias_u
                for j, d_ in enumerate(deltas): ph += (((obs >> j) & 1) * d_).astype(np.uint64)
                return tolf - np.abs((ph - tf).view(np.int64))
            y0, _ = sim_main_reg0(qf, uf & ~1, mux_stop=ms, low_from=lf, cin_fns=fns)
            y1, _ = sim_main_reg0(qf, uf | 1,  mux_stop=ms, low_from=lf, cin_fns=fns)
            s0 = es(y0); s1 = es(y1)
            best = np.maximum(s0, s1)
            m_b = int(best.min())
            if m_b < mn_all: mn_all = m_b; wx = int(xf[int(best.argmin())])
            bads = np.flatnonzero(best <= 0)
            imp += len(bads)
            for bi in bads[:5]: ex.append((int(xf[bi]), int(kf[bi]), int(best[bi])))
            forced += int(np.sum((s0 > 0) != (s1 > 0)))
        print(f"  FULL 3.13M {label:42s}: imp={imp:3d}, forced={forced:4d}, min_best={mn_all:13d} (x={wx}), ex={ex[:4]}", flush=True)

if __name__ == "__main__":
    screen_low1_with_reg0()
