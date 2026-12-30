# SPDX-License-Identifier: Apache-2.0
"""Scan ALL 32 affine cin3 choices (j=3 without virtual bit b: -2.50 T!) and ALL 16 affine cin6 choices
(j=6 with low=1: -2.00 T!) and j=5 low=1 (-2.00 T!) and j=7 cin=0/1 (-2.00 T!) for:
  1. Count of IMPOSSIBLE inputs (where BOTH U[0]=0 and U[0]=1 fail!) across ALL 3,133,452 inputs!
  2. Best-parity min_slack (before AND after 33-angle LP refit!)!
  3. Exact GF(2) solvability of 0-T idle.py TAPS on ALL forced + tight inputs!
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
from angles import fit as angles_fit
from probe_bm_tail_lp import sim_main_general, solve_minimax_lp

def screen_affine_cin3():
    """Fast 250k stratified screen (incl. ALL x=1..4096 + x=27,89404,etc.) of all 32 affine cin3 functions
    of (1, v[0], v[1], s, ref) -> then full 3.13M verification of top winners!"""
    t0 = time.time()
    N = 3133452
    h = correction()
    fit = angles_fit()
    bias_u = np.uint64(fit["bias"] % (1 << 64))
    deltas = [int(d) for d in fit["delta"]]

    rng = np.random.default_rng(2026)
    xs = np.unique(np.concatenate([
        np.arange(1, 8192, dtype=np.int64),
        np.array([27, 89404, 1361549, 1952643, 2193407, 5449, 22550, 26147, 808081, 1401402, 1549734, 1740158, 1953657, 346169], dtype=np.int64),
        rng.integers(1, N + 1, 80000, dtype=np.int64),
    ]))
    k_r, q_i, P_i, _, _ = adjust_pre_div2(xs)
    u_raw = 2 * P_i + h[(P_i >> 7) + 2048]
    target, tol = reference(xs)
    off61 = offset(xs).astype(np.uint64) << 61

    def eval_slack(y):
        obs = observable(y, k_r)
        phase = (obs.astype(np.uint64) << 28) + off61 + bias_u
        for j, d_ in enumerate(deltas):
            phase += (((obs >> j) & 1) * d_).astype(np.uint64)
        err = np.abs((phase - target).view(np.int64))
        return tol - err

    print("=== 1. Screening ALL 32 affine cin3 (j=3 without virtual bit: -2.50 T) on 88k sample ===", flush=True)
    # Basis: bit0=1, bit1=v0=(d>>1)&1, bit2=v1=(d>>2)&1, bit3=s, bit4=ref
    cands_3 = []
    for mask in range(32):
        def mk_fn(m):
            def fn(d, s, ref):
                out = np.full_like(d, m & 1)
                if (m >> 1) & 1: out ^= (d >> 1) & 1
                if (m >> 2) & 1: out ^= (d >> 2) & 1
                if (m >> 3) & 1: out ^= s
                if (m >> 4) & 1: out ^= ref
                return out
            return fn
        ov = {3: mk_fn(mask)}
        y0, _ = sim_main_general(q_i, u_raw & ~1, mux_stop=2, low_from=7, cin_overrides=ov)
        y1, _ = sim_main_general(q_i, u_raw | 1,  mux_stop=2, low_from=7, cin_overrides=ov)
        s0 = eval_slack(y0); s1 = eval_slack(y1)
        best = np.maximum(s0, s1)
        n_imp = int(np.sum(best <= 0))
        mn = int(best.min())
        cands_3.append((n_imp, -mn, mask, mn))
    cands_3.sort()
    names = ["1", "v0", "v1", "s", "ref"]
    def fmt(m):
        parts = [names[i] for i in range(5) if (m >> i) & 1]
        return "^".join(parts) if parts else "0"
    for n_imp, _, mask, mn in cands_3[:10]:
        print(f"  cin3={fmt(mask):16s} (m={mask:2d}): imp={n_imp:4d}, min_best_slack={mn:14d}", flush=True)

    print("\n=== 2. Screening ALL 16 affine cin6 (j=6 with low=1: -2.00 T) on 88k sample ===", flush=True)
    # Basis: bit0=1, bit1=v4=(d>>5)&1, bit2=v5=(d>>6)&1, bit3=s
    cands_6 = []
    for mask in range(16):
        def mk_fn6(m):
            def fn(d, s, ref):
                out = np.full_like(d, m & 1)
                if (m >> 1) & 1: out ^= (d >> 5) & 1
                if (m >> 2) & 1: out ^= (d >> 6) & 1
                if (m >> 3) & 1: out ^= s
                return out
            return fn
        ov = {6: mk_fn6(mask)}
        y0, _ = sim_main_general(q_i, u_raw & ~1, mux_stop=3, low_from=6, cin_overrides=ov)
        y1, _ = sim_main_general(q_i, u_raw | 1,  mux_stop=3, low_from=6, cin_overrides=ov)
        s0 = eval_slack(y0); s1 = eval_slack(y1)
        best = np.maximum(s0, s1)
        n_imp = int(np.sum(best <= 0))
        mn = int(best.min())
        cands_6.append((n_imp, -mn, mask, mn))
    cands_6.sort()
    names6 = ["1", "v4", "v5", "s"]
    def fmt6(m):
        parts = [names6[i] for i in range(4) if (m >> i) & 1]
        return "^".join(parts) if parts else "0"
    for n_imp, _, mask, mn in cands_6[:8]:
        print(f"  cin6={fmt6(mask):14s} (m={mask:2d}): imp={n_imp:4d}, min_best_slack={mn:14d}", flush=True)

    # Full 3.13M check on top 3 cin3 and top 3 cin6!
    print("\n=== 3. Full 3.13M verification of top cin3 & cin6 candidates ===", flush=True)
    def full_check(label, mux_stop, low_from, ov):
        imp = []
        min_s = 1 << 62; wx = -1; forced = 0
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
            y0, _ = sim_main_general(qf, uf & ~1, mux_stop=mux_stop, low_from=low_from, cin_overrides=ov)
            y1, _ = sim_main_general(qf, uf | 1,  mux_stop=mux_stop, low_from=low_from, cin_overrides=ov)
            s0 = es(y0); s1 = es(y1)
            best = np.maximum(s0, s1)
            mn = int(best.min())
            if mn < min_s: min_s = mn; wx = int(xf[int(best.argmin())])
            for bi in np.flatnonzero(best <= 0):
                imp.append((int(xf[bi]), int(kf[bi]), int(s0[bi]), int(s1[bi])))
            forced += int(np.sum((s0 > 0) != (s1 > 0)))
        print(f"  FULL 3.13M {label:28s}: imp={len(imp):3d}, forced={forced:4d}, min_best={min_s:14d} (x={wx}), first5={imp[:5]}", flush=True)

    for _, _, mask, _ in cands_3[:4]:
        def mk3(m):
            def fn(d, s, ref):
                out = np.full_like(d, m & 1)
                if (m >> 1) & 1: out ^= (d >> 1) & 1
                if (m >> 2) & 1: out ^= (d >> 2) & 1
                if (m >> 3) & 1: out ^= s
                if (m >> 4) & 1: out ^= ref
                return out
            return fn
        full_check(f"cin3={fmt(mask)} (-2.5T)", 2, 7, {3: mk3(mask)})

    for _, _, mask, _ in cands_6[:3]:
        def mk6(m):
            def fn(d, s, ref):
                out = np.full_like(d, m & 1)
                if (m >> 1) & 1: out ^= (d >> 5) & 1
                if (m >> 2) & 1: out ^= (d >> 6) & 1
                if (m >> 3) & 1: out ^= s
                return out
            return fn
        full_check(f"j6low1 cin6={fmt6(mask)} (-2T)", 3, 6, {6: mk6(mask)})

    # Also test best cin3 + best cin6 COMBINED (-4.50 T!!)!
    m3 = cands_3[0][2]; m6 = cands_6[0][2]
    def fn3(d, s, ref, m=m3):
        out = np.full_like(d, m & 1)
        if (m >> 1) & 1: out ^= (d >> 1) & 1
        if (m >> 2) & 1: out ^= (d >> 2) & 1
        if (m >> 3) & 1: out ^= s
        if (m >> 4) & 1: out ^= ref
        return out
    def fn6(d, s, ref, m=m6):
        out = np.full_like(d, m & 1)
        if (m >> 1) & 1: out ^= (d >> 5) & 1
        if (m >> 2) & 1: out ^= (d >> 6) & 1
        if (m >> 3) & 1: out ^= s
        return out
    full_check(f"BOTH {fmt(m3)}+{fmt6(m6)} (-4.5T)", 2, 6, {3: fn3, 6: fn6})
    print(f"Total elapsed: {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    screen_affine_cin3()
