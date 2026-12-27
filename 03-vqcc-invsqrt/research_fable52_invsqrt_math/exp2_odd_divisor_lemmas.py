# SPDX-License-Identifier: Apache-2.0
"""EXP 2 - exhaustive checks of the odd-divisor lemmas behind the MAIN tail and the
"remainder-parked scale" (RPS) construction.  All 3,133,452 inputs, m = 7, 6, 5.

 L1  After the exact rows (t = top..0) of a non-restoring division by an odd d:
        N mod 4 is an AFFINE function of (R mod 4, sign of row t=0, d_1):
        N_0 = 1 ^ r0 ,   N_1 = 1 ^ r0 ^ r1 ^ d1 ^ s0 .
 L2  Exact fractional rows R' = 2R - sigma d with R odd are bijections on the odd residues,
     and the consumed sign is affine in the new remainder:  s = 1 ^ d1 ^ r'_1  (r'_0 = 1).
 L3  The record's one-AND tail rules reproduce the EXACT fractional division on rows -1, -2, -3
     (carry-ins = the virtual low remainder bits: constant, affine, quadratic) and only start to
     approximate from row -4 on.
 L4  RPS decode: with N = N_hi + p, N_hi = 0 (mod 4), p in {0,1,2,3} a passenger, the passenger is
     recovered from the two lowest physical wires after ALL rows (exact + truncated tail) by undoing
     the 2-bit slice of the row additions:  p = (U_fin + sum_rows sigma_row * op_row) mod 4,
     i.e. bit 0 is affine + the rows' own rule-ANDs, bit 1 needs one carry AND per tail row.
"""
import json
import time

import numpy as np

import lab

t0 = time.time()
x = lab.all_x()
k, n = lab.normalize(x)
out = {}

for m in (7, 6, 5):
    d, c, delta = lab.root_centre(n, m)
    Nr = lab.ideal_numerator(n, c)
    N = np.rint(Nr).astype(np.int64)
    d1 = (d >> 1) & 1
    top = 25 - m

    # ---------------- L1
    R = N.copy()
    s0 = None
    for t in range(top, -1, -1):
        s = (R < 0).astype(np.int64)
        R = R - (1 - 2 * s) * (d << t)
        s0 = s
    r0, r1 = R & 1, (R >> 1) & 1
    ok0 = np.all((N & 1) == (1 ^ r0))
    ok1 = np.all(((N >> 1) & 1) == (1 ^ r0 ^ r1 ^ d1 ^ s0))
    print(f"m={m} L1 affine N mod 4 after exact rows: bit0 {bool(ok0)} bit1 {bool(ok1)}", flush=True)

    # ---------------- L2 + L3: exact fractional rows vs the record's truncated tail
    Rex = R.copy()                      # exact remainder * 2^j of the EXACT division (its own signs)
    Rself = R.copy()                    # exact remainder * 2^j under the CIRCUIT's signs
    Rtr = R.copy()                      # truncated register (integer wires at positions >= 0)
    ref = None
    agree, lin_ok, dev_v30 = [], [], []
    for j in range(1, m + 1):
        s_ex = (Rex < 0).astype(np.int64)
        s_tr = (Rtr < 0).astype(np.int64)
        if j == 2:
            ref = s_tr
        cin = lab.tail_carry("v30", j, s_tr, ref, d)
        Rtr = Rtr - (1 - 2 * s_tr) * ((d >> j) + cin)
        lim = 1 << (m + 2 - j)
        Rtr = ((Rtr + lim) & (2 * lim - 1)) - lim
        Rself = 2 * Rself - (1 - 2 * s_tr) * d
        Rex_new = 2 * Rex - (1 - 2 * s_ex) * d
        if j >= 2:  # Rex odd from the first fractional row on (L2):  s = d1 ^ r'_1,  r'_0 = 1
            lin_ok.append(bool(np.all(s_ex == (d1 ^ ((Rex_new >> 1) & 1))) and np.all((Rex_new & 1) == 1)))
        Rex = Rex_new
        agree.append(float(np.mean(s_ex == s_tr)))
        # deviation of the truncated register from the exact remainder under its own signs (N-LSB)
        dv = Rtr - Rself / float(1 << j)
        dev_v30.append([float(dv.min()), float(dv.max())])
    print(f"m={m} L2 sign affine in new remainder (rows 2..{m}): {lin_ok}")
    print(f"m={m} L3 P[truncated sign == exact sign] per tail row: {[round(a, 6) for a in agree]}")
    print(f"m={m} L3 register - exact remainder (own signs), min/max per tail row: {dev_v30}", flush=True)
    # quotient error against the real quotient 2^m N / d, for three tails
    q_real = N.astype(np.float64) * float(1 << m) / d
    for rule in ("v30", "plain"):
        e = lab.main_div(N, d, m, rule) - q_real
        print(f"m={m} L3 quotient error y - 2^m N/d  [{rule:5s}]: [{e.min():+.3f}, {e.max():+.3f}]  rms {np.sqrt(np.mean(e*e)):.3f}")
    Rq = R.copy(); yq = np.zeros_like(R)
    for j in range(1, m + 1):
        s = (Rq < 0).astype(np.int64); Rq = 2 * Rq - (1 - 2 * s) * d
    # exact non-restoring quotient = (2^m N - Rq) / d ; binary y bit convention adds (Rq >= 0) - 1
    y_ex = ((N << m) - Rq) // d
    e = (y_ex - (Rq < 0)) - q_real
    print(f"m={m} L3 quotient error  exact fractional rows  : [{e.min():+.3f}, {e.max():+.3f}]  rms {np.sqrt(np.mean(e*e)):.3f}", flush=True)

    # ---------------- L4: RPS decode through exact rows + truncated tail
    res = {}
    for pbits in (1, 2):
        step = 1 << pbits
        rng = np.random.default_rng(12345 + m + pbits)
        p = rng.integers(0, step, size=len(N), dtype=np.int64)       # arbitrary passengers
        Ncap = (d << (top + 1)) - 4
        Np = np.minimum(N >> pbits << pbits, Ncap) + p
        y, signs, ops, Rf = lab.main_div(Np, d, m, "v30", return_low=True)
        acc = Rf & 3
        for s, op in zip(signs, ops):
            acc = (acc + (1 - 2 * s) * op) & 3
        ok = bool(np.all((acc & (step - 1)) == p))
        res[pbits] = ok
        print(f"m={m} L4 RPS-{pbits} decode from 2 low wires + signs + d: {ok}")
        # bit-0 closed form: affine part + rule ANDs of rows 3,4,5
        b0 = (Rf & 1) ^ 1                                              # exact rows: N_0 = 1 ^ r0
        for j in range(1, m + 1):
            b0 = b0 ^ ops[top + j]                                     # (d>>j)+c: bit 0 = d_j ^ c_j
        b0 = b0 & 1
        print(f"m={m} L4 bit-0 closed form (XOR of row low operand bits): {bool(np.all(b0 == (p & 1)))}")
    out[f"m{m}"] = dict(L1=[bool(ok0), bool(ok1)], L2=lin_ok, L3_sign_agree=agree, L3_dev=dev_v30, L4=res)

json.dump(out, open(lab.HERE / "exp2_results.json", "w"), indent=1)
print("done", round(time.time() - t0, 1), "s")
