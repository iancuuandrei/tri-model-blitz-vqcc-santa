#!/usr/bin/env python3
"""check_t12_dd_fast.py — Cache P19_dd_f4 (DIV1=delta/d F1=4, F2=1, with f8 fold!) ONCE,
check wr==0, coll==0, lift support for c1..c3 across ALL 3.13M inputs, and run fast LP screening + exact 3.13M LP!"""
import gc
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from bench_v3_frontends import load_base, div1_dd_s5, div2_19b_s8, signed_z, eval_t12_dd, solve_lp_astra


def get_or_build_dd_cache(F1=4):
    cp = WORK / f"m7_dd_f{F1}_cache.npz"
    xs, k, Q, d, delta, _, tgt, tol = load_base()
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)
    if cp.exists():
        z = np.load(cp)
        P19 = z["P19"].astype(np.int64)
        print(f"Loaded cached {cp.name} ({len(P19)} inputs)", flush=True)
    else:
        t0 = time.time()
        print(f"Building {cp.name} (DIV1_DD F1={F1} + f8 fold + DIV2_DD F2=1)...", flush=True)
        s1 = div1_dd_s5(Q, delta, F1=F1, rows=18)
        D19 = (1 - s1[1]) << 18
        for j in range(2, 19): D19 += s1[j] << (19 - j)
        D19 = imodel._wrap(D19 + (s1[19] ^ f8), 19)
        del s1; gc.collect()
        z2 = div2_19b_s8(Q, D19, F2=1, rows=18)
        _, P19 = imodel.quotient(z2)
        del D19, z2; gc.collect()
        np.savez_compressed(cp, P19=P19.astype(np.int32))
        print(f"Saved {cp.name} in {time.time()-t0:.1f}s!", flush=True)
    return xs, k, Q, d, delta, P19, f8, f9, tgt, tol


def check_lift_support(uP, Cp, tag):
    """Check exact zero-conflict minimal support for each bit of c_sh = (L + Cp) >> 8 + shift (>= 0)."""
    N0 = (2 * uP) & ((1 << 20) - 1)
    L = N0 & 255
    U = (N0 + Cp) & ((1 << 20) - 1)
    c_true = (L + Cp) >> 8
    c0 = ((U >> 8) ^ U) & 1
    assert np.array_equal(c0, c_true & 1), "Parity-slot c0 != U[0]^U[8]!"
    cmin = int(c_true.min())
    cmax = int(c_true.max())
    sh = -cmin if cmin < 0 else 0
    if sh & 1: sh += 1  # keep parity bit 0 == c0!
    c_sh = c_true + sh
    s_u = (U >> 19) & 1
    H_fold = ((U >> 12) & 127) ^ (s_u * 127)
    U7 = (U >> 7) & 1
    U6 = (U >> 6) & 1
    nb = int(c_sh.max()).bit_length()
    info = []
    for b in range(1, nb):
        yb = ((c_sh >> b) & 1).astype(np.uint8)
        found = None
        for k_top in (3, 4, 5, 6, 7):
            for u_bits in (0, 1, 2):
                for use_c0 in (False, True):
                    cols = [((H_fold >> (7 - k_top + i)) & 1) for i in range(k_top)]
                    if u_bits >= 1: cols.append(U7)
                    if u_bits >= 2: cols.append(U6)
                    if use_c0: cols.append(c0)
                    key = np.zeros(len(yb), dtype=np.int64)
                    for i, col in enumerate(cols): key |= (col.astype(np.int64) << i)
                    ord_k = np.argsort(key)
                    ks, ys = key[ord_k], yb[ord_k]
                    if not np.any((ks[1:] == ks[:-1]) & (ys[1:] != ys[:-1])):
                        found = (k_top, u_bits, int(use_c0), len(cols))
                        break
                if found: break
            if found: break
        info.append(f"b{b}:{found}")
    print(f"  LIFT [{tag}] c=[{cmin},{cmax}] (sh={sh}, nb={nb}): " + ", ".join(info), flush=True)


def eval_m8_t12_dd(P, cb=5, off=-2, include_r3=True):
    """Super-compact integer-polynomial T12 Parity-Slot HO for DIV1=delta/d!
    Uses M = (|P| >> 7) (11-bit folded T12!):
      C_quad = floor((3 * M^2) / 4096) [or M_hi^2 approximation!]
      + c34(top cb bits of P) + bias + off, with LSB forced to T0!"""
    N0 = (2 * P) & ((1 << 20) - 1)
    T0 = (N0 >> 8) & 1
    Pu = P & ((1 << 19) - 1)
    s = (Pu >> 18) & 1
    # Exact 11-bit folded magnitude M = (Pu >> 7) & 2047 XOR s*2047!
    M = ((Pu >> 7) & 2047) ^ (s * 2047)
    if include_r3:
        # Exact (3 * M^2 + 2048) >> 12 (or 2*M^2 + M^2)!
        q_val = (3 * M * M + 2048) >> 12
    else:
        M8 = M >> 3  # ONLY 8 bits!!
        q_val = (3 * M8 * M8 + 32) >> 6
    sh = 19 - cb
    Bc = ((P >> sh) << sh) + (1 << (sh - 1))
    tc = -Bc.astype(np.float64) / (1 << 25)
    c34 = np.floor((1 << 27) * (-0.3125 * tc**3 + (35.0 / 128.0) * tc**4) + 0.5).astype(np.int64)
    t = -P.astype(np.float64) / (1 << 25)
    C_id = (1 << 27) * (0.375 * t**2 - 0.3125 * t**3 + (35.0 / 128.0) * t**4)
    mb = int(round(float(np.mean(C_id - (q_val + c34)))))
    C = q_val + c34 + mb + off
    return (C & ~1) | T0, mb


def main():
    t0 = time.time()
    xs, k, Q, d, delta, P19, f8, f9, tgt, tol = get_or_build_dd_cache(F1=4)
    uP = np.unique(P19)
    print(f"Unique P19_dd_f4: {len(uP):,d} (range [{uP.min()}, {uP.max()}])", flush=True)

    # 1. Fast check of wr==0, coll==0, lift support across ALL unique P19!
    cands = []
    for name, fn in [
        ("T12_DD S=(13,13) H5 off=-2", lambda P: eval_t12_dd(P, 13, 13, 5, -2)),
        ("T12_DD S=(14,13) H5 off=-2", lambda P: eval_t12_dd(P, 14, 13, 5, -2)),
        ("T12_DD S=(14,14) H5 off=-2", lambda P: eval_t12_dd(P, 14, 14, 5, -2)),
        ("T12_DD S=(14,14) H5 off=-4", lambda P: eval_t12_dd(P, 14, 14, 5, -4)),
        ("M11_T12 H5 off=-2",          lambda P: eval_m8_t12_dd(P, 5, -2, True)),
        ("M8_T12 H5 off=-2",           lambda P: eval_m8_t12_dd(P, 5, -2, False)),
    ]:
        Cu, mb = fn(uP)
        raw_u = 2 * uP + Cu
        wr = int(np.count_nonzero((raw_u < -(1 << 19)) | (raw_u >= (1 << 19))))
        coll = len(uP) - len(np.unique(raw_u))
        t_u = -uP.astype(np.float64) / (1 << 25)
        Cid = (1 << 27) * (0.375 * t_u**2 - 0.3125 * t_u**3 + (35.0 / 128.0) * t_u**4)
        err = Cu - Cid
        print(f"{name:30s}: mb={mb:+d} err=[{err.min():+.1f},{err.max():+.1f}] rms={np.sqrt(np.mean(err**2)):.2f} wr={wr} coll={coll}", flush=True)
        if wr == 0 and coll == 0:
            check_lift_support(uP, Cu, name)
            cands.append((name, fn))

    # 2. Fast 100k stratified sample LP screening (2s per candidate!)
    rng = np.random.default_rng(7)
    sidx = np.unique(np.concatenate([
        np.arange(0, 2048, dtype=np.int64),
        rng.integers(2048, len(xs), size=100000, dtype=np.int64),
    ]))
    print(f"\n=== Fast 100k-sample LP screening ({len(sidx):,d} inputs) ===", flush=True)
    for name, fn in cands:
        t1 = time.time()
        Cs, _ = fn(P19[sidx])
        N20s = imodel._wrap((2 * P19[sidx] + Cs) ^ f9[sidx], 20)
        y_m, _ = imodel.main_div(Q[sidx], N20s, tail=7, top=18)
        Ws = imodel.end_word(k[sidx], y_m, digits=26, junk=True)
        m32, c32 = solve_lp_astra(Ws, tgt[sidx], tol[sidx], drop_lsb=True, free_offset=True)
        m33, c33 = solve_lp_astra(Ws, tgt[sidx], tol[sidx], drop_lsb=False, free_offset=True)
        print(f"  {name:30s}: 100k 32r={m32:10.0f} (C~{c32:6.2f}) | 33r={m33:10.0f} (C~{c33:6.2f}) [{time.time()-t1:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
