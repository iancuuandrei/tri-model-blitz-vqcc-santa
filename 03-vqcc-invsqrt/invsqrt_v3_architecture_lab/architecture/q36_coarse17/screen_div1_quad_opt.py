# SPDX-License-Identifier: Apache-2.0
"""ULTRA-HIGH-UPSIDE SCREEN: Optimize skip's DIV1_quad (320.50 T) + DIV2 (243.00 T)
while keeping skip's EXACT 119.00 T FIVE + LIFT + RECOVER!!

Baseline council58/skip = 1,659.88 T (59,755.84). Target < 58,000 = 1,611.11 T (-48.77 T!).
q36_back_end (r160 taps + rank-2 END + pairroute) ALREADY saves ~-6.5 T -> ONLY NEED -42.3 T from DIV1_quad + DIV2!!

Tests across ALL 3,133,452 inputs:
  - DIV1_quad with p_min in {-5, -4, -3} (dropping r[-5] saves ~35-40 T!! dropping r[-4] saves ~65 T!!)
  - DIV1_quad mux_upto in {6..15} (replacing mux with dm1 on j > mux_upto saves ~2-4 T per row!)
  - DIV1_quad j=6 centering (cin = a vs 1-a vs dig(-4))
  - DIV2 mode in {dm1 (-13 T!), m15 (-9 T), m16 (-7 T), m17 (-4 T), m18 (-2 T), full (0 T)}
  - Paired with skip's EXACT 119.00 T FIVE + LIFT + RECOVER (spec(8, 13, 4, -3, 0, linear_low=True))!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36_BE = ARCH / "q36_back_end"
for _p in (Q36_BE, SKIP / "vendor", SKIP, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import bm_opt
import endpoint_opt
from folded import correction


def div1_quad_sim(q, delta, p_min=-5, mux_upto=15, j6_cin="a", dm1_tail="dig"):
    """Exact bit-accurate vector simulation of skip's DIV1_quad with arbitrary (p_min, mux_upto)!
    Matches council58/skip/front.py EXACTLY when p_min=-5, mux_upto=15, j6_cin='a'!
    Returns (D_18_signed, wraps_count).
    """
    N = len(q)
    v = q - 128  # 7 bits: v[0..6]
    # r[k] for k in [p_min .. 14]; initially delta sits in r[0..14] (signed 15-bit in 2's complement)
    # Wait: track remainder R shifted by (-p_min) bits? Even cleaner: track exact bit dict `r`!
    r = {}
    for k in range(15):
        r[k] = (delta >> k) & 1
    sig = {}
    wraps = 0

    for j in range(1, 18):
        sig[j] = r[15 - j].copy()
        a = sig[j]
        if j == 5 and p_min <= -1:
            r[-1] = 1 ^ sig[4] ^ sig[3]
            if p_min <= -2:
                r[-2] = np.ones(N, dtype=np.int64)
        if j == 6 and p_min <= -3:
            r[-3] = 1 ^ sig[5] ^ sig[4]
        if j == 7 and p_min <= -4:
            r[-4] = sig[6] ^ sig[4]
            if p_min <= -5:
                r[-5] = sig[6] ^ sig[5]

        p_orig = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        p = max(p_orig, p_min)

        def dig(k):
            if k == 13 - j:
                return np.ones(N, dtype=np.int64)
            i = k + j - 6
            if i >= 0:
                return (v >> i) & 1
            return sig.get(-i, np.zeros(N, dtype=np.int64))

        width = (15 - j) - p  # number of bits in tgt = [r[p], ..., r[14-j]]
        # Build integer values of `tgt` and `bits` (in frame: tgt ^= (1 ^ a))
        tgt_val = np.zeros(N, dtype=np.int64)
        for idx, k in enumerate(range(p, 15 - j)):
            tgt_val |= (r[k] ^ 1 ^ a) << idx

        bits_val = np.zeros(N, dtype=np.int64)
        if j <= 2:
            # bits = [ONE, a, ~a, dig(p+3)..dig(13-j), 0]
            # Wait: in skip/front.py:
            #   bits = [dig(k) for k in range(p, 14-j)] + [None]
            #   bits[:2] = [ONE, -1 (a)], bits[2] = -2 (~a), neg = bits[2:2+j] (flipped except -2!)
            #   For j=1: p=2, k=2..12 -> idx 0: ONE, idx 1: a, idx 2: ~a, idx 3..10: dig(5..12) [all v/ONE]
            #   For j=2: p=0, k=0..11 -> idx 0: ONE, idx 1: a, idx 2: ~a, idx 3: ~sig[1], idx 4..11: dig(4..11)
            bits_val |= 1
            bits_val |= a << 1
            bits_val |= (1 ^ a) << 2
            for idx, k in enumerate(range(p + 3, 14 - j), start=3):
                b = dig(k)
                if k + j < 6:
                    b = 1 ^ b
                bits_val |= b << idx
            cin = np.zeros(N, dtype=np.int64)
        else:
            for idx, k in enumerate(range(p, 14 - j)):
                b = dig(k)
                if k < 6 - j:
                    b = 1 ^ b
                bits_val |= b << idx

            if j <= 5:
                cin = 1 ^ dig(p - 1) if (p - 1) < 6 - j else dig(p - 1)
            elif j == 6:
                if p == -3:
                    if j6_cin == "a":
                        cin = a
                    elif j6_cin == "1ma":
                        cin = 1 ^ a
                    elif j6_cin == "dm1":
                        cin = 1 ^ dig(p - 1)
                    else:
                        cin = np.zeros(N, dtype=np.int64)
                else:
                    # p > -3 (e.g. p = -2): dig(p-1) = dig(-3)
                    cin = 1 ^ dig(p - 1)
            elif j <= mux_upto:
                # Exact mux on (dig(p-2), dig(p-1)) controlled by (a ^ sig[6] ^ ...)
                x = dig(p - 2)
                y = dig(p - 1)
                if (p - 2) + j < 6: x = 1 ^ x
                if (p - 1) + j < 6: y = 1 ^ y
                # Wait: check skip/front.py line 109:
                #   x, y = dig(-7), dig(-6)
                #   flip = [dig(k) for k in (-7, -6) if k + j < 6]
                #   c.flip(flip)
                #   ctl = a ^ sig[6] ^ (1 if sig[6] in flip else 0)  [note: BEFORE flip, sig[6] is flipped if in flip]
                #   Actually let's mirror skip/front.py EXACTLY:
                #   After c.flip(flip), `x` and `y` are already flipped if k+j < 6!
                #   And what is `c.xor(a, x, sig[6], ONE if sig[6] in flip else None)`?
                #   If sig[6] was flipped (which happens when sig[6] is x or y, i.e., j=12 or j=13 for p=-5),
                #   then (sig[6]_flipped ^ ONE) == sig[6]_orig!
                #   So ctl_after_xor = a ^ x_flipped ^ sig[6]_orig!
                #   And MAJ(x_flipped, y_flipped, ctl_after_xor) = x_flipped ^ ((x_flipped ^ y_flipped) & (a ^ sig[6]_orig))!
                #   Wait: check! When a ^ sig[6]_orig == 0 -> x_flipped; when == 1 -> y_flipped!
                #   Wait: for p = -5: x = dig(-7), y = dig(-6).
                #   Generalizing to any p: x = dig(p-2), y = dig(p-1), select between x and y by (a ^ sig[6])?
                #   Wait: why did skip use sig[6]? Because r[p-1] = r[-6] was dropped at j=6, where s_6 = sig[6] was the sign!
                #   For p = -4: r[-5] was dropped at j=6 -> wait: r[-5] = sig[6] ^ sig[5], so at p = -4, the dropped bit is r[-5] = sig[6] ^ sig[5]!
                #   Wait: for p = -5, r[-6] was NEVER initialized, and in skip, for j >= 7, sig[6] is the bit that differentiates the half-way point!
                #   Let's check BOTH (a ^ sig[6]) and plain (a) when p != -5!
                sel = a ^ sig[6] if p == -5 else (a ^ sig[6] ^ sig[5] if p == -4 else a)
                cin = np.where(sel == 0, x, y)
            else:
                # dm1 (NO mux!): cin = dig(p-1) (with flip if p-1+j < 6)!
                if dm1_tail == "dig":
                    cin = dig(p - 1)
                    if (p - 1) + j < 6:
                        cin = 1 ^ cin
                elif dm1_tail == "zero":
                    cin = np.zeros(N, dtype=np.int64)
                elif dm1_tail == "a":
                    cin = a
                else:
                    cin = 1 ^ a

        s_out = tgt_val + bits_val + cin
        # Check no wrap on top bit? Wait: remainder wraps modulo 2^width, check top carry!
        # In skip, remainder is signed in [-2^(14-j), 2^(14-j) - 1]: adding divisor to negative framed remainder
        # MUST NOT overflow width+1 -> actually check signed range via D_18!
        s_mod = s_out & ((1 << width) - 1)
        for idx, k in enumerate(range(p, 15 - j)):
            r[k] = ((s_mod >> idx) & 1) ^ 1 ^ a

    sig[18] = r[-3].copy()
    # D_18 = [sig[18], sig[17], ..., sig[2], 1 ^ sig[1]] (unsigned 18-bit -> signed in [-131072, 131071]!)
    D = np.zeros(N, dtype=np.int64)
    for idx, i in enumerate(range(18, 0, -1)):
        bit = (1 ^ sig[i]) if i == 1 else sig[i]
        D |= bit << idx
    # Convert 18-bit two's complement (MSB is bit 17 = 1 ^ sig[1]):
    D = np.where(D >= (1 << 17), D - (1 << 18), D)
    return D


def div2_skip_sim(q, D_signed, mode="full", j10_mode="s"):
    """Exact bit-accurate simulation of skip's DIV2 taking 18-bit signed D (with sign-extension -> 19-bit)!
    Matches council58/skip/front.py EXACTLY when mode='full', j10_mode='s'!
    """
    N = len(q)
    v = q - 128
    # D_18_u = D_signed & ((1<<18)-1); sign = (D_signed < 0)
    D_u = D_signed & ((1 << 18) - 1)
    sign = (D_u >> 17) & 1
    u = {i: (D_u >> i) & 1 for i in range(18)}
    u[18] = sign.copy()
    div = [np.ones(N, dtype=np.int64)] + [(v >> i) & 1 for i in range(7)] + [np.ones(N, dtype=np.int64)]

    # j = 1..11
    for j in range(1, 12):
        t = 9 - j
        lo = t if j <= 9 else 0
        s = u[19 - j].copy()
        win_ks = list(range(lo, 19 - j))
        w = len(win_ks)
        tgt_val = np.zeros(N, dtype=np.int64)
        for idx, k in enumerate(win_ks):
            tgt_val |= (u[k] ^ 1 ^ s) << idx
        src_list = div[lo - t :]
        src_val = np.zeros(N, dtype=np.int64)
        for idx, b in enumerate(src_list):
            if idx < w:
                src_val |= b << idx
        if j <= 9:
            cin = np.zeros(N, dtype=np.int64)
        elif j == 10:
            cin = s if j10_mode == "s" else (1 ^ s)
        else:
            cin = div[1]  # v[0]
        s_out = (tgt_val + src_val + cin) & ((1 << w) - 1)
        for idx, k in enumerate(win_ks):
            u[k] = ((s_out >> idx) & 1) ^ 1 ^ s

    u8 = u[8].copy()
    if mode == "dm1":
        # Exact telescoping virtual u[-1] for j = 12..18 (matches div2_coarse.py!)
        for j in range(12, 18):
            sj = u[19 - j].copy()
            c_in = div[j - 11]
            a_lo = div[j - 10]
            # um1_virt = u8 ^ a_lo (Wait: check div2_coarse.py! At j=12, um1 = u8 ^ v[0] = u8 ^ div[1] = u8 ^ div[j-11]?
            # Let's check exact recurrence: start um1 = u8 ^ v[0]; each dm1 step: um1 ^= div[j-11] ^ div[j-10] -> um1 = u8 ^ div[j-11]!
            #Wait: in div2_coarse.py: c_in = div[j-11], a_lo = div[j-10], um1_before_j = u8 ^ div[j-11] = u8 ^ c_in!
            um1 = u8 ^ c_in
            um1_f = um1 ^ 1 ^ sj
            cout = ((a_lo + um1_f + c_in) >= 2).astype(np.int64)
            win_ks = list(range(0, 19 - j))
            w = len(win_ks)
            tgt_val = np.zeros(N, dtype=np.int64)
            for idx, k in enumerate(win_ks):
                tgt_val |= (u[k] ^ 1 ^ sj) << idx
            src_list = div[j - 9 :]
            src_val = np.zeros(N, dtype=np.int64)
            for idx, b in enumerate(src_list):
                if idx < w:
                    src_val |= b << idx
            s_out = (tgt_val + src_val + cout) & ((1 << w) - 1)
            for idx, k in enumerate(win_ks):
                u[k] = ((s_out >> idx) & 1) ^ 1 ^ sj
        # j = 18:
        s18 = u[1]
        um1 = u8 ^ div[7]  # u8 ^ v[6]
        um1_f = um1 ^ 1 ^ s18
        u[0] = u[0] ^ um1_f ^ div[7] ^ (um1_f & div[7])
        # Wait: check div2_coarse.py lines 85-88!
        # u[0] ^= v[6] ^ (~(s18 ^ u8) & ~v[6])? Let's verify exact algebra:
        # In j=18 dm1: b18 = div[7] = v[6]; x18 = (u8 ^ v[6]) ^ 1 ^ s18.
        # y18 ^= x18 ^ b18 ^ (x18 & b18) = x18 | b18!
        # Let's check: when b18=1: x18 | 1 = 1 (flips y18). When b18=0: x18 | 0 = x18 = ~(s18 ^ u8)!
        # Matches div2_coarse.py: cx(v6, u0); ccx(~(s18^u8), ~v6, u0) -> v6 ^ (~(s18^u8) & ~v6) = v6 | ~(s18^u8)! EXACT!
    else:
        mu = 18 if mode == "full" else int(mode[1:])
        u[-1] = u8 ^ div[1]  # u8 ^ v[0]
        for j in range(12, 18):
            t = 9 - j
            s = u[19 - j].copy()
            a, b = div[-3 - t], div[-2 - t]
            win_ks = list(range(-1, 19 - j))
            w = len(win_ks)
            tgt_val = np.zeros(N, dtype=np.int64)
            for idx, k in enumerate(win_ks):
                tgt_val |= (u[k] ^ 1 ^ s) << idx
            src_list = div[-1 - t :]
            src_val = np.zeros(N, dtype=np.int64)
            for idx, bb in enumerate(src_list):
                if idx < w:
                    src_val |= bb << idx
            cin = np.where(s == 0, a, b) if j <= mu else b
            s_out = (tgt_val + src_val + cin) & ((1 << w) - 1)
            for idx, k in enumerate(win_ks):
                u[k] = ((s_out >> idx) & 1) ^ 1 ^ s
        s18 = u[1]
        a18, b18 = div[6], div[7]
        h18 = np.where(s18 == 0, a18, b18) if mu >= 18 else b18
        x18 = u[-1] ^ 1 ^ s18
        u[0] = u[0] ^ x18 ^ h18 ^ (x18 & h18)

    # skip/front.py line 585: c.flip(D); return D + [sign] -> P[0..17] = ~u[0..17], P[18] = u[18]!
    P = np.zeros(N, dtype=np.int64)
    for i in range(18):
        P |= (1 ^ u[i]) << i
    P |= u[18] << 18
    P = np.where(P >= (1 << 18), P - (1 << 19), P)
    return P


def apply_skip_five_lift(P, spec_d):
    """Apply skip's EXACT 119.00 T FIVE + LIFT + RECOVER (correction()) to signed 19-bit P -> signed 20-bit U!"""
    L = 7
    T = P >> L  # 12-bit signed in [-2048, +2047]
    # Look up exact h(T) from skip's correction()!
    # Wait: check how skip's hsearch/folded defines h(T)!
    h_tab = np.array(spec_d["table"], dtype=np.int64)
    h = h_tab[T + 2048]
    H = P + h
    ok_range = (int(H.max()) <= 262143) and (int(H.min()) >= -262144)
    ok_sign = int(np.sum((H ^ P) < 0)) == 0
    C = ((P & 127) + h) >> 7
    ok_C = (int(C.min()) >= -1) and (int(C.max()) <= 8)
    U = (H << 1) | (T & 1)
    return U, ok_range, ok_sign, ok_C, (int(C.min()), int(C.max()))


def main():
    t0 = time.time()
    h_u = np.asarray(correction(), dtype=np.int64)
    h_tab = h_u >> 1  # P-units: U = 2*P + h_u = 2*(P + h_tab) + (T & 1)!
    print(f"skip correction shape={h_tab.shape}, h_p min={h_tab.min()}, max={h_tab.max()}", flush=True)

    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]

    D_cache = {}
    def eval_config(label, p_min, mux_upto, j6_cin, d2_mode, j10_mode, fk_pos="D"):
        ckey = (p_min, mux_upto, j6_cin)
        if ckey not in D_cache:
            D_cache[ckey] = div1_quad_sim(q, delta, p_min=p_min, mux_upto=mux_upto, j6_cin=j6_cin)
        D = D_cache[ckey]
        D_in = (D ^ code_k) if fk_pos == "D" else D
        P = div2_skip_sim(q, D_in, mode=d2_mode, j10_mode=j10_mode)
        P_in = (P ^ code_k) if fk_pos == "P" else P
        T = P_in >> 7
        # Test small constant shifts sh in [0, 1, -1, 2, -2] (0 T in skip FIVE!)
        best_r = None
        for sh in (0, 1, -1, 2, -2):
            h = h_tab[T + 2048] + sh
            H = P_in + h
            if int(H.max()) > 262143 or int(H.min()) < -262144: continue
            if int(np.sum((H ^ P_in) < 0)) > 0: continue
            C = ((P_in & 127) + h) >> 7
            if int(C.min()) < -1 or int(C.max()) > 8: continue
            U = ((H << 1) | (T & 1)) ^ (code_k if fk_pos == "U" else 0)
            y0, _ = bm_opt.adjusted(q, U, k)
            if int(np.sum((y0 < (1 << 25)) | (y0 >= (1 << 26)))): continue
            w0 = endpoint_opt.observable(y0, k)
            m33, ch33, _ = ps.solve_lp_exact(w0, off, target, tol, 33)
            y1, _ = bm_opt.adjusted(q, U ^ 1, k)
            w1 = endpoint_opt.observable(y1, k)
            e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            med = int(np.median(e0))
            wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
            mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
            if best_r is None or mr33 > best_r[0]:
                best_r = (mr33, chr33, m33, ch33, sh, int(C.min()), int(C.max()))
            if sh == 0 and m33 > 20e6:
                break
        if best_r is None:
            print(f"  {label:38s}: OVERFLOW/C_RANGE!", flush=True)
            return None
        mr33, chr33, m33, ch33, sh, cmin, cmax = best_r
        tag = "WIN!" if (m33 > 0 or mr33 > 0) else "FAIL"
        print(
            f"  {label:38s}: {tag} sh={sh:+d} C=[{cmin:+d},{cmax}] | "
            f"33={m33/1e6:+6.1f}M({ch33:6.2f}T) R33={mr33/1e6:+6.1f}M({chr33:6.2f}T)",
            flush=True,
        )
        return dict(label=label, p_min=p_min, mux_upto=mux_upto, j6_cin=j6_cin, d2_mode=d2_mode,
                    j10_mode=j10_mode, fk_pos=fk_pos, sh=sh, m33=int(m33), ch33=round(ch33, 4),
                    mr33=int(mr33), chr33=round(chr33, 4))

    print("\n=== 1. SANITY CHECK: EXACT council58/skip BASELINE ===", flush=True)
    eval_config("SKIP_BASE (p=-5,m15,D2full,D)", -5, 15, "a", "full", "s", "D")

    print("\n=== 2. DROP r[-5] (p_min=-4, SAVES ~35-40 T!) + DROP MUXES + DIV2_dm1 ===", flush=True)
    configs = [
        # p=-5 with cheaper DIV1 mux_upto + DIV2_dm1:
        ("p=-5,m15,D2dm1,D",     -5, 15, "a",   "dm1",  "s",   "D"),
        ("p=-5,m15,D2dm1,1ms,D", -5, 15, "a",   "dm1",  "1ms", "D"),
        ("p=-5,m6(NOmux),D2full",-5,  6, "a",   "full", "s",   "D"),
        ("p=-5,m6(NOmux),D2dm1", -5,  6, "a",   "dm1",  "s",   "D"),
        ("p=-5,m6,D2dm1,1ms,D",  -5,  6, "a",   "dm1",  "1ms", "D"),
        ("p=-5,m10,D2dm1,D",     -5, 10, "a",   "dm1",  "s",   "D"),
        # p=-4 (DROP r[-5]!! HUGE -35 to -50 T!):
        ("p=-4,m15,D2full,D",    -4, 15, "a",   "full", "s",   "D"),
        ("p=-4,m15,D2dm1,D",     -4, 15, "a",   "dm1",  "s",   "D"),
        ("p=-4,m15,D2m17,D",     -4, 15, "a",   "m17",  "s",   "D"),
        ("p=-4,m15,D2dm1,1ms,D", -4, 15, "a",   "dm1",  "1ms", "D"),
        ("p=-4,m6(NOmux),D2full",-4,  6, "a",   "full", "s",   "D"),
        ("p=-4,m6(NOmux),D2m17", -4,  6, "a",   "m17",  "s",   "D"),
        ("p=-4,m6(NOmux),D2dm1", -4,  6, "a",   "dm1",  "s",   "D"),
        ("p=-4,m6,j6=1ma,D2dm1", -4,  6, "1ma", "dm1",  "1ms", "D"),
        ("p=-4,m10,D2full,D",    -4, 10, "a",   "full", "s",   "D"),
        ("p=-4,m10,D2dm1,D",     -4, 10, "a",   "dm1",  "s",   "D"),
        ("p=-4,m6,D2full,U",     -4,  6, "a",   "full", "s",   "U"),
        ("p=-4,m6,D2dm1,U",      -4,  6, "a",   "dm1",  "1ms", "U"),
        # p=-3 (DROP r[-5] AND r[-4]!! INSANE -65 T!):
        ("p=-3,m15,D2full,D",    -3, 15, "a",   "full", "s",   "D"),
        ("p=-3,m6,D2full,D",     -3,  6, "a",   "full", "s",   "D"),
        ("p=-3,m6,D2dm1,D",      -3,  6, "a",   "dm1",  "1ms", "D"),
    ]
    res = []
    for args in configs:
        r = eval_config(*args)
        if r is not None:
            res.append(r)

    (HERE / "screen_div1_quad_opt_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
