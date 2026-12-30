#!/usr/bin/env python3
"""Deep probe of Q35 m=7 MAIN + END Boolean functions:
1. w21(v[0..6], w20) = f0(v) ^ (f1(v) & w20): check f1(v), exact care set, compression!
2. q17(q16, w19..w25) = g0(w) ^ (g1(w) & q16) or linear in w19: check exact structure!
3. q17 after q19 (from q16, q18, q19, w19..w21, w23..w25) and q18 without q17!
4. SPEC[16..13] exact truth tables, care sets, min degrees, and 2-ancilla synthesis!
5. w22 exact shear-style 2-ancilla synthesis!
6. 29-bit POST_Q2_STUMP search without q17!
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, itertools
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "src"
C58 = Path(__file__).resolve().parents[1] / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import core, formulae, reduced, scale, idle, folded, exception as E
from prefix import solve

base = np.load(C58 / "base.npy", mmap_mode="r")
N = len(base)

def collect_tabs():
    w21_tab = {}
    q17_tab = {}
    q17_after19 = {}
    q18_no17 = {}
    w22_tab = {}
    spec_tabs = {t: {} for t in (16, 15, 14, 13)}
    # Check exact inputs of SPEC[t] by evaluating reduced.rotate on random/real inputs or directly simulating!
    for lo in range(0, N, 500000):
        sl = slice(lo, min(lo + 500000, N))
        d0 = base[sl]
        q = d0["q"].astype(np.int64)
        v = q - 128
        u = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
        d = 2 * q + 1
        y, r = idle.main(q, u)
        q16 = (v >> 1) & 1
        q17 = (v >> 2) & 1
        q18 = (v >> 3) & 1
        q19 = (v >> 4) & 1
        w19_25 = (y >> 18) & 0x7F
        w19_21 = (y >> 18) & 0x7
        w23_25 = (y >> 22) & 0x7

        def upd(tab, keys, vals):
            uk = np.unique((keys.astype(np.int64) << 1) | vals.astype(np.int64))
            for z in uk.tolist():
                k, val = z >> 1, z & 1
                if k in tab and tab[k] != val: tab[k] = -1
                elif k not in tab: tab[k] = val

        upd(w21_tab, (v << 1) | ((y >> 19) & 1), (y >> 20) & 1)
        upd(w22_tab, ((v >> 1) << 1) | ((y >> 20) & 1), (y >> 21) & 1)
        upd(q17_tab, (w19_25 << 1) | q16, q17)
        upd(q18_no17, (w19_25 << 1) | q16, q18)
        upd(q17_after19, (q19 << 8) | (q18 << 7) | (w23_25 << 4) | (w19_21 << 1) | q16, q17)

        # Also trace SPEC[16..13] care sets!
        # In reduced.py: rem = (1<<27)+u - 3*d*(1<<17).
        # At t=16,15,14,13: s_t = (rem >= 0). Next rem_next = rem - (2*s_t - 1)*(d << t).
        # In 23-bit frame, after t=13: pivot is framed by ~s13 (w22).
        # Actually let's check what reduced.rotate computes on v[8-n:] + [reg[22]] directly!
        rem = (1 << 27) + u - 3 * d * (1 << 17)
        s_prev = np.zeros_like(q) # at t=16, init flipped r[17:], wait: let's record raw rem bit 22 & s_t!
        for t in (16, 15, 14, 13):
            s_t = (rem >= 0).astype(np.int64)
            # In reduced.py reverse, BEFORE rotate(SPEC[t]), tgt = reg[t:23] was just un-added,
            # so reg[22] is the bit 22 of rem (in the frame of s_{t+1} for t<16, or ~init for t=16)!
            # Actually let's evaluate reduced.SPEC[t] directly on v[8-g[1]:] + [r22] using the exact circuit!
            g = reduced.SPEC[t]
            n = g[1]
            # At entry to step t forward (before orienting), rem is R_t.
            # In 23-bit frame, R_t mod 2^23 is in [0, 2^23), bit 22 is (rem >> 22) & 1.
            # Note: in reverse, reg[22] is NEVER flipped by frame() (frame() only flips reg[14:22], pivot=reg[13])!
            # Wait: check reduced.py line 82!
            # In reduced.py: init flips r[17:], then frame_side flips reg[14:22] with pivot=reg[13]!
            # So reg[22] is ALWAYS ~((rem >> 22) & 1) before t=16, wait: let's verify via K.Sim!
            if t == 16:
                out = s_t
            else:
                out = s_t ^ s_prev
            r22 = ((rem >> 22) & 1) ^ 1 # complemented by init? Let's verify both!
            vhi = v >> (8 - n)
            key = (vhi << 1) | r22
            upd(spec_tabs[t], key, out)
            rem = rem - (2 * s_t - 1) * (d << t)
            s_prev = s_t
    return w21_tab, w22_tab, q17_tab, q18_no17, q17_after19, spec_tabs

w21_tab, w22_tab, q17_tab, q18_no17, q17_after19, spec_tabs = collect_tabs()

print("=== 1. Linearity of w21(v, w20) in w20 ===")
both_v = [v for v in range(128) if ((v<<1)|0) in w21_tab and ((v<<1)|1) in w21_tab]
f1_vals = {v: w21_tab[(v<<1)|0] ^ w21_tab[(v<<1)|1] for v in both_v}
print(f"  v with both w20=0,1: {len(both_v)}/128; f1==1 count: {sum(f1_vals.values())}/{len(both_v)}, f1==0 count: {len(both_v)-sum(f1_vals.values())}")
# Check w21 ^ w20 as a function of v ONLY!!
w21_xor_w20 = {}
confl = 0
for k, val in w21_tab.items():
    v, w20 = k >> 1, k & 1
    vv = val ^ w20
    if v in w21_xor_w20 and w21_xor_w20[v] != vv:
        confl += 1
    w21_xor_w20[v] = vv
print(f"  w21 ^ w20 as function of v ONLY: conflicts = {confl}")
# Check min_deg of f0(v) = w21 ^ w20 if confl==0!
if confl == 0:
    pts = sorted(w21_xor_w20.keys())
    y_val = sum(w21_xor_w20[p] << i for i, p in enumerate(pts))
    cols = []
    for deg in range(8):
        for item in itertools.combinations(range(7), deg):
            m = sum(1 << j for j in item)
            cols.append(sum(int((p & m) == m) << i for i, p in enumerate(pts)))
        if solve(cols, y_val) is not None:
            print(f"  WHOA!! w21(v, w20) == f0(v) ^ w20 EXACTLY! min_deg(f0(v)) = {deg} on 128 points!!")
            break

print("\n=== 2. Linearity of q17(q16, w19..w25) in q16 AND in w19 ===")
for bit_name, shift in [("q16", 0), ("w19", 1)]:
    other_map = {}
    confl_xor = 0
    confl_same = 0
    both_cnt = 0
    diff_ones = 0
    for k, val in q17_tab.items():
        b = (k >> shift) & 1
        rest = ((k >> (shift + 1)) << shift) | (k & ((1 << shift) - 1))
        other_map.setdefault(rest, {})[b] = val
    for rest, d in other_map.items():
        if len(d) == 2:
            both_cnt += 1
            if d[0] != d[1]: diff_ones += 1
    print(f"  q17 vs {bit_name}: both_cnt={both_cnt}, diff==1: {diff_ones}, diff==0: {both_cnt - diff_ones}")

# Check q17 ^ q16 as function of w19..w25 ONLY, and q17 ^ w19 as function of (q16, w20..w25)!
for bit_name, shift in [("q16", 0), ("w19", 1)]:
    fmap = {}
    c_xor = 0
    for k, val in q17_tab.items():
        b = (k >> shift) & 1
        rest = ((k >> (shift + 1)) << shift) | (k & ((1 << shift) - 1))
        vv = val ^ b
        if rest in fmap and fmap[rest] != vv: c_xor += 1
        fmap[rest] = vv
    print(f"  q17 ^ {bit_name} as function of other 7 bits: cares={len(fmap)}/128, conflicts={c_xor}")
    if c_xor == 0:
        pts = sorted(fmap.keys())
        y_val = sum(fmap[p] << i for i, p in enumerate(pts))
        cols = []
        for deg in range(8):
            for item in itertools.combinations(range(7), deg):
                m = sum(1 << j for j in item)
                cols.append(sum(int((p & m) == m) << i for i, p in enumerate(pts)))
            if solve(cols, y_val) is not None:
                print(f"  WHOA!! q17 == g(7 bits) ^ {bit_name} EXACTLY! min_deg = {deg} on {len(pts)} cares!!")
                break

print("\n=== 3. Check q17 after q19 (WITHOUT w22!) ===")
confl19 = sum(1 for v in q17_after19.values() if v == -1)
print(f"  q17(q16, w19..21, w23..25, q18, q19): cares={len(q17_after19)}/512, conflicts={confl19}")

print("\n=== 4. Check SPEC[16..13] ===")
for t in (16, 15, 14, 13):
    tab = spec_tabs[t]
    confl = sum(1 for v in tab.values() if v == -1)
    n = reduced.SPEC[t][1]
    print(f"  SPEC[{t}] (n={n}): cares={len(tab)}/{1<<n}, conflicts={confl}")
