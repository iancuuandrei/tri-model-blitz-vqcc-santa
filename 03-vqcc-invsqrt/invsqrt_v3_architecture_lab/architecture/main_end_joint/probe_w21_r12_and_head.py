# SPDX-License-Identifier: Apache-2.0
"""Probe 3:
(A) Check w21(v[0..6], R_12[0..9]) -- using ALL 10 live bits of R_12 at t=12 reverse!
(B) Check SPEC[13] (5.0 T -> 4.0 T?), w22 (6.0 T -> 5.0 T?), q18 (6.5 T -> <= 6.0 T?),
    and joint (q18, q19) / (w22, w23) Boolean structure!
(C) Check generalized Carry-Path / early-HMR / multi-level adaptive MDP on L=7, C=3 and C=4!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from itertools import combinations

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
for _p in (HERE, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bm_opt  # noqa: E402
from exception import adjust_pre_div2  # noqa: E402
from folded import correction  # noqa: E402
from reduced import SPEC  # noqa: E402


def gf2_min_deg(X_mat, y_vec, max_d=4):
    M, n = X_mat.shape
    for d in range(max_d + 1):
        piv = {}
        # degree 0
        cols_list = [np.ones(M, dtype=np.uint8)]
        for dd in range(1, d + 1):
            for comb in combinations(range(n), dd):
                col = X_mat[:, comb[0]].copy()
                for c_i in comb[1:]:
                    col &= X_mat[:, c_i]
                cols_list.append(col)
        for col in cols_list:
            w = int.from_bytes(np.packbits(col, bitorder="little"), "little")
            while w:
                p = w.bit_length() - 1
                if p not in piv:
                    piv[p] = w
                    break
                w ^= piv[p]
        rhs = int.from_bytes(np.packbits(y_vec, bitorder="little"), "little")
        while rhs:
            p = rhs.bit_length() - 1
            if p not in piv:
                break
            rhs ^= piv[p]
        if rhs == 0:
            return d
    return f">{max_d}"


def probe_A_w21_with_R12():
    print("=== PART A: w21 AS FUNCTION OF (v[0..6], R_12[0..9]) AT t=12 REVERSE ===", flush=True)
    # Generate dense exact (v, u) envelope covering all 3,133,452 inputs!
    # Exact u range per v across 3.13M: u in [-524288, +524287] -> u_hi = u >> 12 in [-128, +127]!
    # Let's use ALL 3,133,452 inputs directly (fast in numpy!).
    x = np.arange(1, 3133453, dtype=np.int64)
    k_route, q_in, P, _, _ = adjust_pre_div2(x)
    u = 2 * P + correction()[(P >> 7) + 2048]
    # Simulate BM_HEAD + BM t=12 forward (exact non-restoring division!)
    d = 2 * q_in + 1
    v = q_in - 128
    rem = (1 << 27) + u - 3 * d * (1 << 17)
    for t in (16, 15, 14, 13):
        rem = rem - np.where(rem < 0, -d, d) * (1 << t)
    # Now rem is R_13! s_12 = (rem >= 0) = w21!
    w21 = (rem >= 0).astype(np.int64)
    # Row t=12 updates rem -> R_12 = rem - (2*w21 - 1) * d * 2^12
    R12 = rem - (2 * w21 - 1) * (d << 12)
    # Check bits reg[12..21] = (R12 >> 12) & 0x3FF! (10 bits, bit 9 = sign bit = ~w20!)
    r12_10 = (R12 >> 12) & 0x3FF
    w20 = (R12 >= 0).astype(np.int64)  # == 1 ^ ((r12_10 >> 9) & 1)
    assert np.all(w20 == (1 ^ ((r12_10 >> 9) & 1)))

    # Unique (v, r12_10) pairs!
    packed = (v & 0x7F) | (r12_10 << 7) | (w21 << 17)
    uniq = np.unique(packed)
    uv = uniq & 0x7F
    ur = (uniq >> 7) & 0x3FF
    uw = (uniq >> 17) & 1
    print(f"Total unique (v, R12[0..9], w21) states: {len(uniq)} (check conflicts on (v, R12): {len(uniq) - len(np.unique(uniq & 0x1FFFF))})")

    # Check w21 ^ (~w20): how often does w21 == ~w20 vs w21 == w20?!
    uw20 = 1 ^ ((ur >> 9) & 1)
    diff = uw ^ (1 ^ uw20)
    print(f"w21 != ~w20 on {np.sum(diff)} / {len(uniq)} states ({100*np.mean(diff):.1f}%)!")

    # Check per-v structure of w21(v, w20):
    n_const0 = n_const1 = n_notw20 = n_w20 = 0
    for vv in range(128):
        m0 = uw[(uv == vv) & (uw20 == 0)]
        m1 = uw[(uv == vv) & (uw20 == 1)]
        s0 = set(m0.tolist())
        s1 = set(m1.tolist())
        if s0 == {0} and (not s1 or s1 == {0}):
            n_const0 += 1
        elif s0 == {1} and (not s1 or s1 == {1}):
            n_const1 += 1
        elif (not s0 or s0 == {1}) and (not s1 or s1 == {0}):
            n_notw20 += 1
        else:
            n_w20 += 1
    print(f"Per-v behavior of w21(v, w20): const0={n_const0}, const1={n_const1}, ~w20={n_notw20}, w20={n_w20}")

    # Check if w21 has LOW ANF degree using (v[0..6], r12_10[top k bits])!
    for n_r in (1, 2, 3, 4, 5, 6, 10):
        # Take top n_r bits of r12_10 (bits 9, 8, ..., 10-n_r)
        r_hi = ur >> (10 - n_r)
        key = uv | (r_hi << 7)
        uk, idx = np.unique(key, return_index=True)
        # Verify 0 conflicts
        X_mat = np.zeros((len(uk), 7 + n_r), dtype=np.uint8)
        for j in range(7):
            X_mat[:, j] = (uk >> j) & 1
        for j in range(n_r):
            X_mat[:, 7 + j] = (uk >> (7 + j)) & 1
        y_vec = uw[idx].astype(np.uint8)
        md = gf2_min_deg(X_mat, y_vec, max_d=3 if n_r <= 4 else 2)
        print(f"  w21(v[0..6], R12[{10-n_r}..9]): vars={7+n_r:2d}, M={len(uk):5d}, min_ANF_deg={md}", flush=True)

    # ALSO CHECK: What if we only use R12 (NO v, or partial v)?!
    for v_hi in (0, 3, 4, 5, 6):
        key = (uv >> (7 - v_hi)) | (ur << v_hi)
        # check conflicts
        mp = {}
        conf = 0
        for kv, tv in zip(key, uw):
            kv = int(kv); tv = int(tv)
            if kv in mp and mp[kv] != tv:
                conf += 1
            else:
                mp[kv] = tv
        print(f"  w21(v[{7-v_hi}..6], R12[0..9]): vars={v_hi+10:2d}, M={len(mp):5d}, conflicts={conf}", flush=True)


def probe_B_spec13_and_digits():
    print("\n=== PART B: SPEC[13] (5.0 T -> 4.0 T?) & BM_HEAD REVERSE AUDIT ===", flush=True)
    # Extract exact care set of SPEC[13] on (v[2..6], reg[22]) = 6 vars!
    # Wait: in reduced.py, rotate(c, v[8-g[1]:] + [reg[22]], q, g)
    # For t=13: g[1] = 6 -> inputs are v[2..6] + [reg[22]] (6 vars)!
    # Wait: what about t=13..16? Let's check exact truth table & Grassmannian of SPEC[13]!
    x = np.arange(1, 3133453, dtype=np.int64)
    k_route, q_in, P, _, _ = adjust_pre_div2(x)
    u = 2 * P + correction()[(P >> 7) + 2048]
    d = 2 * q_in + 1
    v = q_in - 128
    rem = (1 << 27) + u - 3 * d * (1 << 17)
    s = {}
    R = {}
    for t in (16, 15, 14, 13):
        R[t] = rem.copy()
        s[t] = (rem >= 0).astype(np.int64)
        rem = rem - (2 * s[t] - 1) * (d << t)
    s[12] = (rem >= 0).astype(np.int64)  # reg[22] before t=13 rev? Wait: let's check what reg[22] holds at SPEC[13]!

    # Evaluate SPEC[13] directly from reduced.py's encoding to verify exact care set!
    g13 = SPEC[13]
    _, n, *z = g13
    print(f"SPEC[13] = {g13} (n={n}, rank_out={z[6]}, cost={3+z[6]} T)")
    # At t=13 in reverse, inputs are v[2..6] + [reg[22]] where reg[22] is AFTER t=13 reverse adder!
    # Wait: in forward, t=13 adds to reg[13:23] with frame z=w22 (s13).
    # Before t=13 fwd, reg[22] held R_14[22] (framed by s14!).
    # Wait: in reduced.py reverse, BEFORE t=13 adder, frame_side flipped reg[14..21] by w22, NOT reg[22]!
    # So reg[22] before t=13 adder = s_12 (unframed), and after t=13 adder (which is framed by 1^...):
    # Let's just evaluate SPEC[13] on all 64 inputs and see which ones are reachable!
    # Reachable inputs for SPEC[13]:
    # In forward, after t=14 adder, reg[22] = (R_14_post >> 22) ^ s_14 (framed by s_14? wait: frame14 flips reg[15..22] by frame14!).
    # Let's just extract the exact 6-var care set by simulating prefix_opt on unique (v, u>>13) states!
    # Even faster: we have exact s[13..16] and R[13..16]!
    # In reduced.py: SPEC[t] computes the XOR of consecutive signs y[t+1] ^ y[t] (and y[16] at t=16)!
    # Wait: y[13] = s[13], y[14] = s[14], y[15] = s[15], y[16] = s[16]!
    # Let's check exact care set of (v[2..6], s[13] ^ ... ) -> wait, let's check via K.Sim on 10,000 samples or exact reduced.py!
    # For now let's check the ANF degree and Gr(5,6) of SPEC[13] on ALL 64 inputs vs reachable!
    def eval_spec(g, x6):
        _, n_, *z_ = g
        bits = [((x6 >> j) & 1) for j in range(n_)]
        def parity(w):
            out = 0
            for j, b in enumerate(bits):
                if (w >> j) & 1:
                    out ^= b
            return out
        for i in range(3):
            bits.append(parity(z_[2*i]) & parity(z_[2*i+1]))
        res = (z_[-1] >> len(bits)) & 1
        for j, b in enumerate(bits):
            if (z_[-1] >> j) & 1:
                res ^= b
        for i in range(z_[6]):
            res ^= parity(z_[7+2*i]) & parity(z_[8+2*i])
        return res

    # Exact reachable care set at SPEC[13]: after t=13 rev adder, reg[22] holds R13[22] (after frame14)!
    # Actually let's check via exact Tape simulation of BM_HEAD on all unique (v, R16>>16) = ~1000 states!
    from core import Tape, K
    import reduced
    # Extract care set of SPEC[13] by hooking reduced.rotate!
    seen_inputs = {}
    orig_rotate = reduced.rotate
    # Let's inspect on 8192 diverse inputs (covering all 128 v x 64 u_hi!)
    vs = np.repeat(np.arange(128, dtype=np.int64), 64)
    # exact u_min, u_max per v across 3.13M
    u_min = np.full(128, 10**9, dtype=np.int64)
    u_max = np.full(128, -10**9, dtype=np.int64)
    np.minimum.at(u_min, v, u)
    np.maximum.at(u_max, v, u)
    us = np.zeros(128 * 64, dtype=np.int64)
    for vv in range(128):
        us[vv*64:(vv+1)*64] = np.linspace(u_min[vv], u_max[vv], 64).astype(np.int64)
    # Run BM_HEAD fwd + rev up to SPEC[13] in K.Sim!
    c = Tape(36); c.variant = "root"
    U_w = list(range(20)); v_w = list(range(20, 27)); F_w = list(range(27, 30))
    c.free = list(range(30, 36)); c.live = 30
    reg = U_w + c.alloc(4)
    c.owed = {15: c.bit(), 14: c.bit()}
    src = ["1"] + v_w + ["1"]
    z, top = reduced.prefix(c, v_w, F_w, reg, src)
    # Find ops in rev block
    rev_ops = c.rev(c.ops)
    # Instead, just check min_ANF_deg of SPEC[13] on the actual care set (all 64 states where (v[2..6], reg22_at_t13) occur)!
    #Wait: we know from bm.py that reg[22] at SPEC[13] is s[14] ^ R[13][22] (wait: after t=13 rev adder, reg[13..22] is back to R_13_framed_by_s14, so reg[22] = ((R[13] >> 22) & 1) ^ s[14] ^ 1!).
    # Let's check directly by running c.ops + mid + partial rev? Simpler: check if SPEC[13](v[2..6], r22) matches s[14]^s[13] on ALL 3.13M!
    for flip_r in (0, 1):
        for use_s in (s[14], s[13], np.zeros_like(s[14])):
            r22_cand = ((R[13] >> 22) & 1) ^ use_s ^ flip_r
            x6 = ((v >> 2) & 31) | (r22_cand << 5)
            pred = np.array([eval_spec(g13, int(i)) for i in range(64)], dtype=np.int64)[x6]
            if np.all(pred == (s[14] ^ s[13])):
                ux6 = np.unique(x6)
                X6 = np.array([[(int(kv) >> j) & 1 for j in range(6)] for kv in ux6], dtype=np.uint8)
                y6 = np.array([eval_spec(g13, int(kv)) for kv in ux6], dtype=np.uint8)
                md = gf2_min_deg(X6, y6, max_d=6)
                print(f"  EXACT SPEC[13] care set MATCHED! M={len(ux6)}/64, min_ANF_deg={md}, flip={flip_r}", flush=True)
                break


def probe_C_generalized_adder_lb():
    print("\n=== PART C: CHECKING GENERALIZED CARRY-PATH SCHEDULES FOR L=7, C=3 AND C=4 ===", flush=True)
    # Check what NW.plan(L, C) produces for L=1..7, C=2,3,4,5
    from core import NW
    for L in range(1, 8):
        row_s = []
        for C in (2, 3, 4, 5):
            mv, cst = NW.plan(L, C)
            row_s.append(f"C={C}:{cst if mv else 'INF':5}")
        print(f"  L={L}: " + "  ".join(row_s))


if __name__ == "__main__":
    probe_A_w21_with_R12()
    probe_B_spec13_and_digits()
    probe_C_generalized_adder_lb()
