# SPDX-License-Identifier: Apache-2.0
"""Test FULL 3,133,452-input joint idle.py (0-T CNOT taps) + angles.py (33-angle minimax LP) for:
  1. BM_TAIL j=3 cin3 = v0 ^ s ^ ref (-2.50 T!! Already proved 0 impossible inputs on 3.13M!)
  2. BM_TAIL j=5,6 low=1 (cin5 = v4, cin6 = v5) (-4.00 T!! Proved 0 impossible inputs on 88k!)
  3. Check EXACT net score change (Delta_arith + Delta_phase) on ALL 3,133,452 inputs!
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
from probe_bmtail_reg0_cin import sim_main_reg0
from probe_bm_tail_lp import solve_minimax_lp

def extract_all_tap_features(q, u, k):
    """Extract ALL legal 0-T CNOT tap features available in BM_HEAD + BM (excluding wire 0 of course, and wire 23 at init)!
    Returns (names, X_feat) where X_feat is shape (len(q), num_features) uint8.
    Note: u here is u & ~1 (bit 0 stripped, since bit 0 is the target reg[0] being XORed!).
    """
    d = 2 * q + 1
    feats = []
    names = []
    def add(nm, arr):
        names.append(nm)
        feats.append(arr.astype(np.uint8) & 1)

    add("const:0", np.ones_like(u))
    for i in range(1, 20):
        add(f"seed:{i}", (u >> i) & 1)
    for i in range(7):
        add(f"v:{i}", (q >> i) & 1)
    kc = np.minimum(k, 7)
    for i in range(3):
        add(f"k:{i}", (kc >> i) & 1)
    rem = (1 << 27) + (u & ~1) - 3 * d * (1 << 17)
    for i in range(18, 23): # init touches 18..22 (note 23 excluded from init in reduced.py!)
        add(f"init:{i}", (rem >> i) & 1)
    for t in (16, 15, 14):
        s = (rem >= 0).astype(np.int64)
        # orient{t}: reg[14] is the frame pivot (and reg[14..22] framed by s)
        add(f"orient{t}:14", ((rem >> 14) & 1) ^ s)
        rem = rem - (2 * s - 1) * (d << t)
        for i in range(t, 23):
            add(f"post{t}:{i}", ((rem >> i) & 1) ^ s)
        if t == 14:
            add("post14:23", (rem >> 23) & 1)
    for t in range(13, 0, -1):
        rem = rem - np.where(rem < 0, -d, d) * (1 << t)
        for i in range(t, t + 10):
            if i < 23:
                add(f"post{t}:{i}", (rem >> i) & 1)
    return names, np.column_stack(feats)

def solve_gf2(A, b):
    """Solve A @ x = b over GF(2) (A is M x D uint8, b is M uint8). Returns x (len D) or None."""
    M, D = A.shape
    # Pack columns as Python ints (bit i = row i)
    def pk(v):
        return int.from_bytes(np.packbits(v, bitorder="little"), "little")
    cols = [pk(A[:, j]) for j in range(D)]
    rhs = pk(b)
    basis = {}
    for j, w in enumerate(cols):
        cm = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, cm)
                break
            bw, bcm = basis[p]
            w ^= bw; cm ^= bcm
    sol = 0; z = rhs
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None
        bw, bcm = basis[p]
        z ^= bw; sol ^= bcm
    return np.array([(sol >> j) & 1 for j in range(D)], dtype=np.uint8)

def test_bmtail_config(label, mux_stop, low_from, cin_fns, toff_save):
    t0 = time.time()
    N = 3133452
    h = correction()
    fit0 = angles_fit()
    d_vec = np.array(fit0["delta"], dtype=np.int64)
    bias = int(fit0["bias"])

    print(f"\n================ {label} (T_save = -{toff_save:.2f} T) ================", flush=True)
    # Step 1: Full 3.13M check of BOTH U[0]=0 and U[0]=1 -> find best-parity y* on ALL 3.13M!
    # Also refit 33-angle minimax LP on the BEST-PARITY y* (or alternating: LP -> best-parity -> LP)!
    # First check with initial angles:
    for outer_round in range(2):
        bias_u = np.uint64(bias % (1 << 64))
        deltas = [int(dv) for dv in d_vec]
        imp = 0; mn_best = 1 << 62; wx_best = -1
        forced_x = []; forced_par = []
        ws_x_list = [np.arange(1, 1024, dtype=np.int64), np.array(WITNESS, dtype=np.int64)]
        ws_par_list = []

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
            y0, _ = sim_main_reg0(qf, uf & ~1, mux_stop=mux_stop, low_from=low_from, cin_fns=cin_fns)
            y1, _ = sim_main_reg0(qf, uf | 1,  mux_stop=mux_stop, low_from=low_from, cin_fns=cin_fns)
            s0 = es(y0); s1 = es(y1)
            best = np.maximum(s0, s1)
            best_p = (s1 > s0).astype(np.uint8)
            mn = int(best.min())
            if mn < mn_best:
                mn_best = mn; wx_best = int(xf[int(best.argmin())])
            imp += int(np.sum(best <= 0))
            # Collect forced inputs (where one parity fails <= 0 or < target_m)
            f_ix = np.flatnonzero((s0 <= 0) ^ (s1 <= 0))
            if len(f_ix):
                forced_x.append(xf[f_ix])
                forced_par.append(best_p[f_ix])
            # Collect tight inputs (< 45M) for LP refit
            t_ix = np.flatnonzero(best < 45_000_000)
            if len(t_ix):
                if len(t_ix) > 400:
                    ord_t = np.argsort(best[t_ix])[:400]
                    t_ix = t_ix[ord_t]
                ws_x_list.append(xf[t_ix])

        fx = np.concatenate(forced_x) if forced_x else np.array([], dtype=np.int64)
        fp = np.concatenate(forced_par) if forced_par else np.array([], dtype=np.uint8)
        print(f"  [Round {outer_round}] Best-parity 3.13M: imp={imp}, forced(<=0)={len(fx)}, min_best={mn_best} (x={wx_best})", flush=True)

        if outer_round == 0:
            # Refit 33-angle LP on best-parity y* over tight working set!
            ws_x = np.unique(np.concatenate(ws_x_list + [np.random.default_rng(7).integers(1, N + 1, 25000, dtype=np.int64)]))
            kw, qw, Pw, _, _ = adjust_pre_div2(ws_x)
            uw = 2 * Pw + h[(Pw >> 7) + 2048]
            tw, tolw = reference(ws_x)
            ofw = offset(ws_x).astype(np.uint64) << 61
            def esw(y):
                obs = observable(y, kw)
                ph = (obs.astype(np.uint64) << 28) + ofw + bias_u
                for j, d_ in enumerate(deltas): ph += (((obs >> j) & 1) * d_).astype(np.uint64)
                return tolw - np.abs((ph - tw).view(np.int64))
            yw0, _ = sim_main_reg0(qw, uw & ~1, mux_stop=mux_stop, low_from=low_from, cin_fns=cin_fns)
            yw1, _ = sim_main_reg0(qw, uw | 1,  mux_stop=mux_stop, low_from=low_from, cin_fns=cin_fns)
            yw_best = np.where(esw(yw1) > esw(yw0), yw1, yw0)
            lp = solve_minimax_lp(ws_x, kw, yw_best)
            if lp is not None:
                d_vec, bias, lp_m = lp
                print(f"  [Round 0 -> LP refit] lp_m = {lp_m:.0f}", flush=True)
            else:
                break

    # Now check GF(2) solvability of idle.py on the forced inputs (and check total available rank!)
    if imp == 0 and len(fx) > 0:
        kf, qf, Pf, _, _ = adjust_pre_div2(fx)
        uf = 2 * Pf + h[(Pf >> 7) + 2048]
        names, A_feat = extract_all_tap_features(qf, uf, kf)
        # Desired folded_bit = fp ^ (uf & 1)!
        want = fp ^ (uf & 1).astype(np.uint8)
        sol = solve_gf2(A_feat, want)
        print(f"  GF(2) idle.py solve on {len(fx)} forced inputs with {A_feat.shape[1]} 0-T tap features: SOLVED = {sol is not None}!", flush=True)
        if sol is not None:
            # Verify on ALL 3,133,452 inputs!!
            active_idx = np.flatnonzero(sol)
            print(f"    Active taps: {len(active_idx)} CNOTs!", flush=True)
            bias_u = np.uint64(bias % (1 << 64))
            deltas = [int(dv) for dv in d_vec]
            min_s = 1 << 62; wx = -1; fails = 0
            for lo in range(1, N + 1, 262144):
                hi = min(lo + 262144, N + 1)
                xf = np.arange(lo, hi, dtype=np.int64)
                kf, qf, Pf, _, _ = adjust_pre_div2(xf)
                uf = 2 * Pf + h[(Pf >> 7) + 2048]
                _, Af = extract_all_tap_features(qf, uf, kf)
                fb = (Af[:, active_idx].sum(axis=1) & 1).astype(np.int64)
                yf, _ = sim_main_reg0(qf, uf ^ fb, mux_stop=mux_stop, low_from=low_from, cin_fns=cin_fns)
                obs = observable(yf, kf)
                ph = (obs.astype(np.uint64) << 28) + (offset(xf).astype(np.uint64) << 61) + bias_u
                for j, d_ in enumerate(deltas): ph += (((obs >> j) & 1) * d_).astype(np.uint64)
                tf, tolf = reference(xf)
                sl = tolf - np.abs((ph - tf).view(np.int64))
                mn = int(sl.min())
                if mn < min_s: min_s = mn; wx = int(xf[int(sl.argmin())])
                fails += int(np.sum(sl <= 0))
            print(f"    *** FULL 3.13M CHECK WITH NEW IDLE TAPS: fails={fails}, min_slack={min_s} (x={wx}) ***", flush=True)
            if fails == 0 and min_s > 0:
                eps = math.pi * min_s / (2**64) / 33
                ph_eq = 33 * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0
                dph = ph_eq - 238.634442596504
                net = -toff_save + dph
                print(f"    *** JACKPOT VERIFIED!! phase={ph_eq:.4f} (dph={dph:+.4f}), T_save=-{toff_save:.2f} -> NET={net:+.4f} T ({net*36:+.2f} pts) ***", flush=True)
    print(f"  Elapsed: {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    def cin3_fn(d, s, ref, r0): return ((d >> 1) & 1) ^ s ^ ref
    def cin5_fn(d, s, ref, r0): return (d >> 5) & 1
    def cin6_fn(d, s, ref, r0): return (d >> 6) & 1
    test_bmtail_config("j=5,6 low=1 (-4.00 T)", 3, 5, {5: cin5_fn, 6: cin6_fn}, 4.0)
    test_bmtail_config("j=3 cin3=v0^s^ref (-2.50 T)", 2, 7, {3: cin3_fn}, 2.5)
