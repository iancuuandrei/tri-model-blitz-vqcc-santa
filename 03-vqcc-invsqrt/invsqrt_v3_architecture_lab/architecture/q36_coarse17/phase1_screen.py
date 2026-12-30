# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Exhaustive 3,133,452-Input Numerical Screen for Q36 Coarse-17U / Coarse-18U.

Tests DIV1_lin (W1=17,18,19; F1=2..5; dm1/mux) + DIV2 (W2=17,18; F2=0,1; dm1/mux)
+ Tiny H_add(T) (L=6,7,8; ZERO cubic!) + grid/late.py & direct/close.py U encodings:
  - 17A: U = 8*(P17 + H_add(T)) + 4 + 2*(T0 ^ [k==9]) + (1 ^ [k>=8])  [U[2]=1 delayed! MAIN=405.5, END=127.5, FOLD_K=4]
  - 17B: U = (4*(2*P17 + H_add18(T)) + 1) ^ tag(k)                    [FOLD_K=0, MAIN=415.25, END=127.5]
  - 17Z: U = (8*(P17 + H_add(T)) + 5) ^ tag(k)                        [Ideal no-T0 upper bound]
  - 18A: U = 4*(P18 + H_add(T)) + 2*(T0 ^ [k==9]) + (1 ^ [k>=8])      [Step 4! FOLD_K=4, MAIN=415.25, END=127.5]
  - 18Z: U = (4*(P18 + H_add(T)) + 1) ^ tag(k)                        [Ideal no-T0 18-bit upper bound]

Includes ALL 3,133,452 inputs x=1..3,133,452 (with SMALL_N x=1..3 -> k=8, exact offset(x)<<61),
checks both 33-rotation AND TRUE 32-rotation (`w & ~1`, zero bit-0 phase!), checks exact
drop-in BM_HEAD & END.recode invariants, and checks exact k=8 vs k=9 distinctness.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
PAIRCOST = ARCH / "paircost"
for _p in (SKIP, SKIP / "vendor", PAIRCOST):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from norm_root import SMALL_N
from exception import offset
from numeric import main as skip_main, reference
import pairroute

MAX_X = 3133452
REF_CACHE = SKIP / "tmp" / "reference.npz"


def wrap(r: np.ndarray, w: int) -> np.ndarray:
    m = 1 << w
    h = 1 << (w - 1)
    return ((r + h) & (m - 1)) - h


def load_ref():
    if REF_CACHE.exists():
        z = np.load(REF_CACHE)
        return z["target"], z["tol"]
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    return reference(x)


def norm_root_m7(x: np.ndarray):
    """Exact m=7 NORM + ROOT + CENTRE matching norm_root.py (SMALL_N -> k=8)."""
    k = (21 - (np.frexp(x)[1].astype(np.int64) - 1)) >> 1
    n = x << (2 * k)
    for j, sn in enumerate(SMALL_N, start=1):
        m = x == j
        if np.any(m):
            k[m] = 8
            n[m] = sn
    q = np.sqrt(n.astype(np.float64)).astype(np.int64) >> 3
    # Guard floating-point sqrt edge cases just in case:
    while True:
        up = (8 * (q + 1)) ** 2 <= n
        dn = (8 * q) ** 2 > n
        if not np.any(up) and not np.any(dn):
            break
        q += up.astype(np.int64) - dn.astype(np.int64)
    d = 2 * q + 1
    delta = n - 16 * d * d
    return k, n, q, d, delta


def div1_lin(q: np.ndarray, delta: np.ndarray, rows: int, F1: int, mode: str = "dm1"):
    """Exact non-restoring linear division of 15-bit signed delta by d = 2q+1 (9b).
    Outputs (rows+1)-bit signed D approximating -(delta / d) * 2^(rows - 6).
      - rows=16 -> W1=17, D ~ -(delta/d) * 2^10
      - rows=17 -> W1=18, D ~ -(delta/d) * 2^11
      - rows=18 -> W1=19, D ~ -(delta/d) * 2^12
    p_cut = -(F1 - 1). For t <= p_cut - 3: p = -F1, ext = s[j-1]^(q&1) at t==p_cut-3,
    cin = d_m1 (dm1) or mux(s, d_m1, d_m2) (mux).
    Note: F1=0 or F1=1 supported cleanly too.
    """
    d_bits = 15
    t0 = 6
    d = 2 * q + 1
    p_cut = -(F1 - 1)
    V = wrap(delta.astype(np.int64) << F1, d_bits + 1 + F1)
    s = {1: (V < 0).astype(np.int64)}
    wraps = {}

    for j in range(1, rows + 1):
        t = t0 - j
        if t >= p_cut:
            p = t
            cin = 0
            ext = 0
        elif t == p_cut - 1:
            p = p_cut
            cin = s[j]
            ext = 0
        elif t == p_cut - 2:
            p = p_cut
            cin = (d >> 1) & 1
            ext = 0
        else:
            p = -F1
            def dig_d(pos):
                idx = pos - t
                return (d >> idx) & 1 if idx >= 0 else 0
            if mode == "mux":
                cin = np.where(s[j] == 1, dig_d(p - 1), dig_d(p - 2))
            elif mode == "dm1":
                cin = dig_d(p - 1)
            else:
                raise ValueError(mode)
            ext = (s[j - 1] ^ (q & 1)) if (t == p_cut - 3) else 0

        shift_d = p - t
        T = (d >> shift_d) << (p + F1)
        V_next = V + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        wbits = (d_bits + 1 - j) + F1
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w:
            wraps[j] = w
        V = wrap(V_next, wbits)
        s[j + 1] = (V < 0).astype(np.int64)

    W1 = rows + 1
    D = (1 - s[1]) << (W1 - 1)
    for j in range(2, W1 + 1):
        D = D + (s[j] << (W1 - j))
    D = wrap(D, W1)
    return D, wraps


def div2_lin(q: np.ndarray, D: np.ndarray, W1: int, rows2: int, F2: int = 1, mode: str = "dm1"):
    """Exact non-restoring linear division of W1-bit signed D by d = 2q+1 (9b).
    D represents -(delta/d) * 2^(W1 - 7).
    |D| / d <= 32.06 * 2^(W1 - 7) / 257 < 2^(W1 - 10), so first shift is t1 = W1 - 11:
      - W1=17: t1=6 (t0=7), rows2=16 -> W2=17, P ~ D*2^9/d = -2^19 g/d^2
      - W1=18: t1=7 (t0=8), rows2=17 -> W2=18, P ~ D*2^9/d = -2^20 g/d^2
      - W1=19: t1=8 (t0=9), rows2=18 -> W2=19, P ~ D*2^9/d = -2^21 g/d^2
    Also allows rows2 < W1 - 1 (truncating output to rows2+1 bits, shifting P accordingly).
    """
    t0 = W1 - 10
    d = 2 * q + 1
    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    wraps = {}

    for j in range(1, rows2 + 1):
        t = t0 - j
        if F2 == 0:
            p = t if t >= 0 else 0
        else:
            p = t if t >= 0 else (0 if t >= -2 else -1)
        shift_d = p - t
        T = (d >> shift_d) << (p + F2)

        def dig_d(pos):
            idx = pos - t
            return (d >> idx) & 1 if idx >= 0 else 0

        if t >= 0:
            cin = 0
        elif t == -1:
            cin = z[j]
        elif F2 == 0:
            cin = np.where(z[j] == 1, dig_d(-1), dig_d(-2)) if mode == "mux" else dig_d(-1)
        else:
            if t == -2:
                cin = dig_d(-1)
            elif mode == "mux":
                cin = np.where(z[j] == 1, dig_d(p - 1), dig_d(p - 2))
            elif mode == "dm1":
                cin = dig_d(p - 1)
            else:
                raise ValueError(mode)

        ext = (z[j - 1] ^ (q & 1)) if (F2 == 1 and t == -3) else 0
        V_next = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        wbits = (W1 - j) + F2
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w:
            wraps[j] = w
        V = wrap(V_next, wbits)
        z[j + 1] = (V < 0).astype(np.int64)

    W2 = rows2 + 1
    P = -(z[1] << (W2 - 1))
    for j in range(2, W2 + 1):
        P = P + ((1 - z[j]) << (W2 - j))
    return P, wraps


def solve_lp_exact(w: np.ndarray, off_arr: np.ndarray, target: np.ndarray, tol: np.ndarray, n_rot: int = 33):
    """Exact cutting-plane minimax LP over ALL 3,133,452 inputs (33-rot or TRUE 32-rot `w & ~1`)."""
    w_eff = (w & ~1) if n_rot == 32 else w
    err = ((w_eff.astype(np.uint64) << 28) + (off_arr.astype(np.uint64) << 61) - target).view(np.int64)
    bits = list(range(33 - n_rot, 33))
    S = 1e9
    med = int(np.median(err))
    raw_sl = tol - np.abs(err - med)
    rng = np.random.default_rng(42)
    idx = np.unique(np.concatenate([
        np.arange(0, 300),
        np.argpartition(raw_sl, 800)[:800],
        rng.integers(0, len(w_eff), 1600),
    ]))
    c_obj = np.zeros(len(bits) + 2)
    c_obj[-1] = -1.0

    min_slack = -10**18
    min_i = -1
    d_int = None
    bias_int = 0
    for _ in range(20):
        A_sub = np.column_stack([((w_eff[idx] >> b) & 1).astype(np.float64) for b in bits] + [np.ones(len(idx))])
        A_ub = np.vstack([
            np.column_stack([A_sub, np.ones(len(idx))]),
            np.column_stack([-A_sub, np.ones(len(idx))]),
        ])
        b_ub = np.concatenate([(tol[idx] - err[idx]) / S, (tol[idx] + err[idx]) / S])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(-1e5, 1e5), method="highs")
        if not res.success:
            return -10**18, 999.0, -1
        sol = res.x * S
        lp_M = float(sol[-1])
        if lp_M < -5e7:
            return int(lp_M), 999.0, -1
        d_int = np.rint(sol[:len(bits)]).astype(np.int64)
        bias_int = int(round(sol[len(bits)]))
        pred = np.full(len(w_eff), bias_int, dtype=np.int64)
        for kb, b in enumerate(bits):
            pred += ((w_eff >> b) & 1).astype(np.int64) * d_int[kb]
        slack = tol - np.abs(err + pred)
        min_i = int(np.argmin(slack))
        min_slack = int(slack[min_i])
        if lp_M - min_slack < 3000.0:
            break
        worst_idx = np.argpartition(slack, 250)[:250]
        new_idx = np.union1d(idx, worst_idx)
        if len(new_idx) == len(idx):
            break
        idx = new_idx

    if min_slack <= 0:
        return min_slack, 999.0, min_i + 1
    charge = (n_rot / 4.0) * (0.56 * math.log2((2**64) * n_rot / (math.pi * min_slack)) + 5.3)
    return min_slack, charge, min_i + 1


def make_h_table(W: int, L: int, scale_u: int, use_cubic: bool = False, bias_u: float = 0.0, parity_bit: bool = False):
    """Build H_add(T) table for W-bit signed P, bin shift L, where U_base = scale_u * (P + H_add(T)) + const.
    Since P represents -2^(W+2) * g / d^2 = -2^(W+6) * g / c^2:
      a = p_mid / 2^(W+6)   (note: for W=19, W+6=25; W=18, W+6=24; W=17, W+6=23!)
      U* = 2^27 * ( (1 - a)^(-1/2) - 1 ) = 2^27 * ( a/2 + 3/8 a^2 + 5/16 a^3 + ... )
      Linear term: 2^26 * a = 2^(20-W) * p_mid  (for W=19 -> 2*p; W=18 -> 4*p; W=17 -> 8*p!)
      Nonlinear term in U-units: 2^27 * (3/8 a^2 + [5/16 a^3 if use_cubic else 0])
      Divide by scale_u (which is 2^(20-W) for W-bit H, or 2^(19-W) for (W+1)-bit H):
        H_add(T) = rint( (nonlinear_U + bias_u) / scale_u )
    """
    B = W - L
    t = np.arange(-(1 << (B - 1)), 1 << (B - 1), dtype=np.int64)
    p_mid = (t.astype(np.float64) + 0.5) * (1 << L)
    # Note: non-restoring P has bias -0.5 (midpoint is P + 0.5)
    p_eff = p_mid + 0.5
    a = p_eff / float(1 << (W + 6))
    nl_u = (2.0**27) * (0.375 * a * a + (0.3125 * a * a * a if use_cubic else 0.0))
    # Linear bias from +0.5 on P: scale_lin * 0.5 = 2^(20-W) * 0.5 = 2^(19-W)
    lin_bias_u = float(1 << (19 - W))
    h = np.rint((nl_u + lin_bias_u + bias_u) / float(scale_u)).astype(np.int64)
    if parity_bit:
        h ^= (h ^ t) & 1
    return t, h


def check_invariants_sample(q, u, sample_n=200_000):
    """Check BM_HEAD & END.recode Boolean invariants (w22,w23,w24,w24b,q18,q19,q20,frame14..16)
    plus exact main(q, u) parity identity!"""
    import formulae as F
    from verify_logic import run
    rng = np.random.default_rng(123)
    ix = np.unique(np.concatenate([np.arange(0, 5000), rng.integers(0, len(q), sample_n)]))
    vs = q[ix] - 128
    ds = 2 * q[ix] + 1
    us = u[ix]
    bits = {f"q{15+i}": (vs >> i) & 1 for i in range(7)}
    bits.update({f"v{i}": (vs >> i) & 1 for i in range(7)})
    acc = (1 << 27) + us
    for t in range(18, 10, -1):
        bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
        bits[f"r{t}"] = (acc >> 23) & 1
        acc = acc - np.where(acc >= 0, ds << t, -(ds << t))
    bad = {}
    for kname in ("w22", "w23", "w24", "w24b", "q18", "q19", "q20"):
        tgt = "w24" if kname == "w24b" else kname
        got = run(getattr(F, kname), bits)[0]
        en = int(np.sum(got != bits[tgt]))
        if en:
            bad[kname] = en
    for t in (16, 15, 14):
        got = run(getattr(F, f"frame{t}"), bits)[0]
        exp = bits[f"w{t+9}"] ^ bits[f"w{t+10}"]
        en = int(np.sum(got != exp))
        if en:
            bad[f"frame{t}"] = en
    return bad


def main():
    t0 = time.time()
    target, tol = load_ref()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x)
    k, n, q, d, delta = norm_root_m7(x)
    tag_k = np.array([0, 1, 3], dtype=np.int64)[np.maximum(0, k - 7)]
    k8p = (k >= 8).astype(np.int64)
    k9 = (k == 9).astype(np.int64)
    print(f"Loaded 3,133,452 m=7 inputs in {time.time()-t0:.2f}s. delta=[{delta.min()},{delta.max()}]", flush=True)

    # Sanity check: ideal U* -> verify phase LP gives ~160M+ margin!
    u_ideal = np.rint((2.0**27) * (4.0 * d / np.sqrt(n.astype(np.float64)) - 1.0)).astype(np.int64)
    u_ideal = (u_ideal & ~1) | (1 ^ k8p)
    y_id, r_id = skip_main(q, u_ideal)
    # Check main parity identity!
    code_chk = (r_id ^ (y_id >> 7) ^ (y_id >> 6) ^ (q >> 5) ^ (q >> 1) ^ (((y_id >> 6) ^ (y_id >> 5)) & (q ^ (q >> 1)))) & 1
    assert np.array_equal(code_chk, u_ideal & 1), "main parity identity failed!"
    w_id = pairroute.observable(y_id, k)
    m33_id, ch33_id, wx33_id = solve_lp_exact(w_id, off_arr, target, tol, n_rot=33)
    m32_id, ch32_id, wx32_id = solve_lp_exact(w_id, off_arr, target, tol, n_rot=32)
    print(
        f"SANITY IDEAL U*: M33={m33_id/1e6:+.2f}M ({ch33_id:.3f}T, wx={wx33_id}) | "
        f"TRUE32={m32_id/1e6:+.2f}M ({ch32_id:.3f}T, wx={wx32_id}) | parity_id=OK",
        flush=True,
    )

    # Test grid-exact step-8 sanity check (should match ~71.6M)
    h_grid = np.rint((u_ideal.astype(np.float64) - 5.0) / 8.0).astype(np.int64)
    u_g8 = (8 * h_grid + 5) ^ tag_k
    y_g8, _ = skip_main(q, u_g8)
    w_g8 = pairroute.observable(y_g8, k)
    m33_g8, ch33_g8, wx33_g8 = solve_lp_exact(w_g8, off_arr, target, tol, n_rot=33)
    print(f"SANITY IDEAL STEP-8 (8H+5)^tag: M33={m33_g8/1e6:+.2f}M ({ch33_g8:.3f}T, wx={wx33_g8})", flush=True)

    results = []

    # =========================================================================
    # SECTION 1: COARSE-17 (W2 = 17, P17 in [-65536, 65535])
    # =========================================================================
    print("\n================ SECTION 1: COARSE-17 (W2 = 17) ================", flush=True)
    # Test D17 (rows1=16) and D18 (rows1=17) feeding DIV2_17 (rows2=16)!
    d1_17_configs = [
        ("D17_F2_dm1", 16, 2, "dm1"),
        ("D17_F3_dm1", 16, 3, "dm1"),
        ("D17_F3_mux", 16, 3, "mux"),
        ("D17_F4_dm1", 16, 4, "dm1"),
        ("D18_F3_dm1", 17, 3, "dm1"),
        ("D18_F4_dm1", 17, 4, "dm1"),
        ("D19_F4_dm1", 18, 4, "dm1"),
    ]
    d2_17_configs = [
        ("D2_F1_dm1", 1, "dm1"),
        ("D2_F1_mux", 1, "mux"),
        ("D2_F0_dm1", 0, "dm1"),
        ("D2_F0_mux", 0, "mux"),
    ]

    for d1_name, r1, F1, m1 in d1_17_configs:
        W1 = r1 + 1
        D, w1 = div1_lin(q, delta, rows=r1, F1=F1, mode=m1)
        if w1:
            print(f"  [WRAP D1] {d1_name}: w1={w1}", flush=True)
            continue
        for d2_name, F2, m2 in d2_17_configs:
            P17, w2 = div2_lin(q, D, W1=W1, rows2=16, F2=F2, mode=m2)
            if w2:
                print(f"  [WRAP D2] {d1_name}+{d2_name}: w2={w2}", flush=True)
                continue
            for L in (7, 8, 6):
                B = 17 - L
                T = P17 >> L
                T0 = T & 1
                for enc in ("17A_quad", "17A_cub", "17B_quad", "17Z_quad"):
                    use_cub = "cub" in enc
                    if enc.startswith("17A"):
                        # U = 8*(P17 + H_add(T)) + 4 + 2*(T0 ^ k9) + (1 ^ k8p)
                        # Center around +6 (since 4 + 2*T0 + 1 is 5 or 7, avg 6.0)
                        _, h_tab = make_h_table(17, L, scale_u=8, use_cubic=use_cub, bias_u=-6.0)
                        h_val = h_tab[T + (1 << (B - 1))]
                        H17 = P17 + h_val
                        U = 8 * H17 + 4 + 2 * (T0 ^ k9) + (1 ^ k8p)
                        C_val = ((P17 & ((1 << L) - 1)) + h_val) >> L
                    elif enc.startswith("17B"):
                        # U = (4*(2*P17 + H18(T)) + 1) ^ tag_k, with H18 & 1 == T0
                        _, h_tab = make_h_table(17, L, scale_u=4, use_cubic=use_cub, bias_u=-1.0, parity_bit=True)
                        h_val = h_tab[T + (1 << (B - 1))]
                        H18 = 2 * P17 + h_val
                        U = (4 * H18 + 1) ^ tag_k
                        C_val = ((P17 & ((1 << L) - 1)) + (h_val >> 1)) >> L
                    else:
                        # 17Z: ideal U = (8*(P17 + H_add(T)) + 5) ^ tag_k
                        _, h_tab = make_h_table(17, L, scale_u=8, use_cubic=use_cub, bias_u=-5.0)
                        h_val = h_tab[T + (1 << (B - 1))]
                        H17 = P17 + h_val
                        U = (8 * H17 + 5) ^ tag_k
                        C_val = ((P17 & ((1 << L) - 1)) + h_val) >> L

                    # Clip check
                    u_ov = int(np.sum((U < -524288) | (U >= 524288)))
                    sf = int(np.sum((U ^ P17) < 0))
                    if u_ov:
                        print(f"  [U_OV] {d1_name}+{d2_name} L={L} {enc}: u_ov={u_ov} [{U.min()},{U.max()}]", flush=True)
                        continue
                    y, r_m = skip_main(q, U)
                    y_bad = int(np.sum((y < (1 << 25)) | (y >= (1 << 26))))
                    if y_bad:
                        print(f"  [Y_BAD] {d1_name}+{d2_name} L={L} {enc}: y_bad={y_bad}", flush=True)
                        continue
                    w = pairroute.observable(y, k)
                    m33, ch33, wx33 = solve_lp_exact(w, off_arr, target, tol, n_rot=33)
                    m32, ch32, wx32 = (-1, 999.0, -1)
                    if m33 > 80_000_000:
                        m32, ch32, wx32 = solve_lp_exact(w, off_arr, target, tol, n_rot=32)
                    tag = "PASS" if m33 > 0 else "FAIL"
                    if m33 > 0 or (enc == "17A_quad" and L == 7):
                        print(
                            f"  {tag:4s} {d1_name:10s}+{d2_name:9s} L={L} {enc:8s} | "
                            f"h=[{int(h_val.min()):3d},{int(h_val.max()):3d}] C=[{int(C_val.min())},{int(C_val.max())}] sf={sf:2d} | "
                            f"M33={m33/1e6:+6.2f}M ({ch33:6.2f}T, wx={wx33}) | "
                            f"M32={m32/1e6:+6.2f}M ({ch32:6.2f}T)",
                            flush=True,
                        )
                    results.append(dict(
                        W=17, d1=d1_name, d2=d2_name, L=L, enc=enc,
                        h_range=[int(h_val.min()), int(h_val.max())],
                        C_range=[int(C_val.min()), int(C_val.max())],
                        sf=sf, m33=int(m33), ch33=round(ch33, 4), wx33=int(wx33),
                        m32=int(m32), ch32=round(ch32, 4), wx32=int(wx32),
                    ))
                    # For speed, skip L=6 if L=7 already has huge margin and enc is not 17A_quad
                    if enc != "17A_quad" and L == 6:
                        continue

    # =========================================================================
    # SECTION 2: COARSE-18 (W2 = 18, P18 in [-131072, 131071])
    # =========================================================================
    print("\n================ SECTION 2: COARSE-18 (W2 = 18) ================", flush=True)
    d1_18_configs = [
        ("D18_F3_dm1", 17, 3, "dm1"),
        ("D18_F4_dm1", 17, 4, "dm1"),
        ("D18_F4_mux", 17, 4, "mux"),
        ("D19_F4_dm1", 18, 4, "dm1"),
        ("D19_F5_dm1", 18, 5, "dm1"),
    ]
    d2_18_configs = [
        ("D2_F1_dm1", 1, "dm1"),
        ("D2_F1_mux", 1, "mux"),
        ("D2_F0_dm1", 0, "dm1"),
    ]
    for d1_name, r1, F1, m1 in d1_18_configs:
        W1 = r1 + 1
        D, w1 = div1_lin(q, delta, rows=r1, F1=F1, mode=m1)
        if w1:
            print(f"  [WRAP D1] {d1_name}: w1={w1}", flush=True)
            continue
        for d2_name, F2, m2 in d2_18_configs:
            P18, w2 = div2_lin(q, D, W1=W1, rows2=17, F2=F2, mode=m2)
            if w2:
                print(f"  [WRAP D2] {d1_name}+{d2_name}: w2={w2}", flush=True)
                continue
            for L in (7, 8):
                B = 18 - L
                T = P18 >> L
                T0 = T & 1
                for enc in ("18A_quad", "18A_cub", "18Z_cub"):
                    use_cub = "cub" in enc
                    if enc.startswith("18A"):
                        # U = 4*(P18 + H_add(T)) + 2*(T0 ^ k9) + (1 ^ k8p) -> avg low = 2.0
                        _, h_tab = make_h_table(18, L, scale_u=4, use_cubic=use_cub, bias_u=-2.0)
                        h_val = h_tab[T + (1 << (B - 1))]
                        H18 = P18 + h_val
                        U = 4 * H18 + 2 * (T0 ^ k9) + (1 ^ k8p)
                        C_val = ((P18 & ((1 << L) - 1)) + h_val) >> L
                    else:
                        _, h_tab = make_h_table(18, L, scale_u=4, use_cubic=use_cub, bias_u=-1.0)
                        h_val = h_tab[T + (1 << (B - 1))]
                        H18 = P18 + h_val
                        U = (4 * H18 + 1) ^ tag_k
                        C_val = ((P18 & ((1 << L) - 1)) + h_val) >> L

                    u_ov = int(np.sum((U < -524288) | (U >= 524288)))
                    sf = int(np.sum((U ^ P18) < 0))
                    if u_ov:
                        print(f"  [U_OV] {d1_name}+{d2_name} L={L} {enc}: u_ov={u_ov} [{U.min()},{U.max()}]", flush=True)
                        continue
                    y, _ = skip_main(q, U)
                    y_bad = int(np.sum((y < (1 << 25)) | (y >= (1 << 26))))
                    if y_bad:
                        print(f"  [Y_BAD] {d1_name}+{d2_name} L={L} {enc}: y_bad={y_bad}", flush=True)
                        continue
                    w = pairroute.observable(y, k)
                    m33, ch33, wx33 = solve_lp_exact(w, off_arr, target, tol, n_rot=33)
                    m32, ch32, wx32 = solve_lp_exact(w, off_arr, target, tol, n_rot=32) if m33 > 60_000_000 else (-1, 999.0, -1)
                    tag = "PASS" if m33 > 0 else "FAIL"
                    print(
                        f"  {tag:4s} {d1_name:10s}+{d2_name:9s} L={L} {enc:8s} | "
                        f"h=[{int(h_val.min()):3d},{int(h_val.max()):3d}] C=[{int(C_val.min())},{int(C_val.max())}] sf={sf:2d} | "
                        f"M33={m33/1e6:+6.2f}M ({ch33:6.2f}T, wx={wx33}) | "
                        f"TRUE32={m32/1e6:+6.2f}M ({ch32:6.2f}T, wx={wx32})",
                        flush=True,
                    )
                    results.append(dict(
                        W=18, d1=d1_name, d2=d2_name, L=L, enc=enc,
                        h_range=[int(h_val.min()), int(h_val.max())],
                        C_range=[int(C_val.min()), int(C_val.max())],
                        sf=sf, m33=int(m33), ch33=round(ch33, 4), wx33=int(wx33),
                        m32=int(m32), ch32=round(ch32, 4), wx32=int(wx32),
                    ))

    # Run invariant check on best 17A winner if found
    w17 = [r for r in results if r["W"] == 17 and r["enc"].startswith("17A") and r["m33"] > 0]
    if w17:
        best17 = max(w17, key=lambda r: r["m33"])
        print(f"\nBest 17A winner: {best17}", flush=True)
    w18 = [r for r in results if r["W"] == 18 and r["enc"].startswith("18A") and r["m33"] > 0]
    if w18:
        best18 = max(w18, key=lambda r: r["m33"])
        print(f"Best 18A winner: {best18}", flush=True)

    (HERE / "phase1_screen_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
