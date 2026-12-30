# SPDX-License-Identifier: Apache-2.0
"""Inspect the 8 affine-rewritable CCXs in baseline short_div1 AND check r[-3]_after_8,
plus check ALL j=1..18 rows for ANY hidden linear/affine/quadratic/wrap invariants on legal inputs!"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COUNCIL = ROOT / "council58"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine" / "vendor"))
sys.path.insert(0, str(SHORT))

import core, short_div1, affine_erase as AE
from short_audit import FD, VFC, E, SPECS
from prefix import solve

def inspect_8_ccxs():
    print("=== 1. EXACT LOCATION & MEANING OF THE 8 AFFINE-REWRITABLE CCXs ===")
    c, w, left = short_div1.build(retire=True)
    rev = c.rev(c.ops)
    xs = np.unique(np.r_[np.arange(1, 513), np.linspace(513, 3133452, 2048, dtype=np.int64)])
    k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SPECS[0]['small_n'])
    c_all = core.Tape(35); c_all.ops = c.ops + rev; c_all.nbits = c.nbits
    lines = core.K.kmx_text(c_all, list(range(26))).splitlines()
    fwd_lines = len(core.K.kmx_text(c, list(range(26))).splitlines())

    # Map every op index in rev to which forward row j it belongs to!
    # In c.ops, each BBEG/BEND has bid 0..18 (0..17 = j=1..18, 18 = retire)
    one = AE.packed(np.ones(len(xs)))
    wbits = [0] * 35
    for i in range(16): wbits[i] = AE.packed((dr >> i) & 1)
    for i in range(6): wbits[16 + i] = AE.packed(((q - 64) >> i) & 1)
    for i in range(4): wbits[22 + i] = AE.packed((k >> i) & 1)

    enabled = []; inverted = set()
    for i, line in enumerate(lines):
        t = line.split(); op = t[0]
        if op == 'BIT_INVERT': inverted.symmetric_difference_update([t[-1]]); continue
        if op == 'PUSH_CONDITION': enabled.append(t[-1] in inverted); continue
        if op == 'POP_CONDITION': enabled.pop(); continue
        if not all(enabled) or 'if' in t: continue
        qs = [int(e[1:]) for e in t[1:] if e.startswith('q')]
        if op == 'X': wbits[qs[0]] ^= one
        elif op == 'CX': wbits[qs[1]] ^= wbits[qs[0]]
        elif op == 'HMR': wbits[qs[0]] = 0
        elif op == 'SWAP': wbits[qs[0]], wbits[qs[1]] = wbits[qs[1]], wbits[qs[0]]
        elif op == 'CCX':
            a, b, z = qs
            prod = wbits[a] & wbits[b]
            wbits[z] ^= prod
            basis = wbits[:]; basis[z] = 0; basis.append(one)
            for name, test in [('linear', prod), ('erase', wbits[z])]:
                sol = solve(basis, test)
                if sol is not None:
                    taps = [f"q{k}" if k < 35 else "1" for k in range(36) if (sol >> k) & 1]
                    side = "FWD" if i < fwd_lines else "REV"
                    print(f"  [{side} line {i}] {name:6s} {line:20s} -> taps={'^'.join(taps) if taps else '0'}")
                    # Print 3 surrounding lines
                    for d in range(-2, 3):
                        if 0 <= i + d < len(lines):
                            mark = ">>>" if d == 0 else "   "
                            print(f"      {mark} {i+d}: {lines[i+d]}")
                    break

def inspect_top_bits():
    print("\n=== 2. CHECK ALL TOP-BIT / SIGN-BIT RELATIONS ON LEGAL INPUTS (65536) ===")
    xs = np.arange(1, 65537, dtype=np.int64)
    k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SPECS[0]['small_n'])
    s1, u_end, w1 = VFC.div1_a1_m6_exact_ext(q, dr, m=6, F1=5)
    # Check if there is ANY algebraic relation among (v, s[1..19]) or U bits before each step!
    # Specifically check why CCX in j=4,5,6 reverse was affine!
    # Wait: in short_div1, block 5=j6, block 4=j5, block 3=j4, WAIT:
    # Let's check exact rev line ranges by counting KMX lines directly from rev ops!
    c, w, left = short_div1.build(retire=True)
    # Emit KMX with comments for each BBEG/BEND? Just check which op in c.ops/rev corresponds to line 4673..5081!
    c_fwd = core.Tape(35); c_fwd.ops = c.ops; c_fwd.nbits = c.nbits
    pos = len(core.K.kmx_text(c_fwd, list(range(26))).splitlines())
    # Reconstruct mirror_blocks with tags
    out = []
    i = len(c.ops) - 1; seg = []
    segs = []
    while i >= 0:
        o = c.ops[i]
        if o[0] == "BEND":
            if seg:
                m = core.K.Circ.mirror(list(reversed(seg)))
                segs.append(("mirror", m)); seg = []
            bid = o[1]
            segs.append((f"block_{bid}", c.blocks[bid]))
            while c.ops[i][0] != "BBEG" or c.ops[i][1] != bid: i -= 1
            i -= 1; continue
        seg.append(o); i -= 1
    if seg:
        segs.append(("mirror", core.K.Circ.mirror(list(reversed(seg)))))
    cur = pos
    for name, ops in segs:
        t = core.Tape(35); t.ops = ops; t.nbits = c.nbits
        n_ln = len(core.K.kmx_text(t, list(range(26))).splitlines()) - 27
        if cur <= 5100 and cur + n_ln >= 4600:
            print(f"  EXACT REV {name:12s}: lines {cur}..{cur+n_ln-1} (len={n_ln})")
        cur += n_ln

def check_rm3_after_8():
    print("\n=== 3. CHECK r[-3]_after_8 AND c3(j=8) ===")
    # vars (s3, s4, s5, s6, s7, s8) -> 64 rows
    def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)
    s = [[(m >> i) & 1 for m in range(64)] for i in range(6)]  # s3..s8
    s3, s4, s5, s6, s7, s8 = s
    w1 = [(s6[m] ^ s7[m]) & (s7[m] ^ s8[m]) for m in range(64)]
    w2 = [(1 ^ s5[m] ^ s6[m] ^ s8[m]) & (s5[m] ^ s6[m] ^ w1[m]) for m in range(64)]
    c1_7 = [1 ^ s6[m] ^ (s5[m] & s7[m]) ^ (s6[m] & s7[m]) ^ (s5[m] & s6[m] & s7[m]) for m in range(64)]
    rm3_pre8 = [(1 ^ s4[m]) ^ s5[m] ^ c1_7[m] for m in range(64)]
    c1_8 = [maj(1 ^ s7[m], 1 ^ s6[m], 1 ^ s8[m]) for m in range(64)]
    rm5_pre8 = [s7[m] ^ s8[m] for m in range(64)]
    rm4_pre8 = [(s5[m] ^ (s6[m] & s7[m])) ^ 1 ^ s8[m] for m in range(64)]
    c2_8 = [maj(1 ^ s5[m], rm5_pre8[m], c1_8[m]) for m in range(64)]
    c3_8 = [maj(1 ^ s4[m], rm4_pre8[m], c2_8[m]) for m in range(64)]
    # r[-3]_after_8 (unframed) = (~s3) ^ rm3_pre8 ^ c3_8
    rm3_post8 = [(1 ^ s3[m]) ^ rm3_pre8[m] ^ c3_8[m] for m in range(64)]

    # Check ANF of rm3_post8!
    a = list(rm3_post8)
    for i in range(6):
        step = 1 << i
        for j in range(0, 64, 2 * step):
            for k in range(step):
                a[j + k + step] ^= a[j + k]
    vn = ["s3", "s4", "s5", "s6", "s7", "s8"]
    terms = ["*".join(vn[i] for i in range(6) if (m >> i) & 1) or "1" for m in range(64) if a[m]]
    mdeg = max(bin(m).count("1") for m in range(64) if a[m])
    print(f"  r[-3]_after_8 ANF (deg={mdeg}, {len(terms)} terms): {' ^ '.join(terms)}")

    # Check if rm3_post8 is QUADRATIC in (s3..s8, w1, w2)!
    def pack64(arr):
        v = 0
        for i, b in enumerate(arr): v |= (b << i)
        return v
    ONE64 = (1 << 64) - 1
    vs = [pack64(x) for x in (s3, s4, s5, s6, s7, s8, w1, w2)]
    vns = ["s3", "s4", "s5", "s6", "s7", "s8", "w1", "w2"]
    q_vecs = [ONE64] + vs[:] + [vs[i] & vs[j] for i in range(8) for j in range(i + 1, 8)]
    q_names = ["1"] + vns[:] + [f"{vns[i]}*{vns[j]}" for i in range(8) for j in range(i + 1, 8)]
    sol = solve(q_vecs, pack64(rm3_post8))
    if sol is not None:
        qt = [q_names[i] for i in range(len(q_names)) if (sol >> i) & 1]
        print(f"  r[-3]_after_8 IS QUADRATIC in (s3..s8, w1, w2)!! ({len(qt)} terms): {' ^ '.join(qt)}")
    else:
        print("  r[-3]_after_8 is NOT quadratic in (s3..s8, w1, w2)")
    # Also check if rm3_post8 ^ s3 is 1-AND from (s4..s8, w1, w2) or quadratic in (s4..s8, w2)!!
    vs_no_w1 = [pack64(x) for x in (s3, s4, s5, s6, s7, s8, w2)]
    vns_no_w1 = ["s3", "s4", "s5", "s6", "s7", "s8", "w2"]
    q2 = [ONE64] + vs_no_w1[:] + [vs_no_w1[i] & vs_no_w1[j] for i in range(7) for j in range(i + 1, 7)]
    q2n = ["1"] + vns_no_w1[:] + [f"{vns_no_w1[i]}*{vns_no_w1[j]}" for i in range(7) for j in range(i + 1, 7)]
    sol2 = solve(q2, pack64(rm3_post8))
    if sol2 is not None:
        qt2 = [q2n[i] for i in range(len(q2n)) if (sol2 >> i) & 1]
        print(f"  OH MY GOD!! r[-3]_after_8 IS QUADRATIC in (s3..s8, w2) WITHOUT w1!! ({len(qt2)} terms): {' ^ '.join(qt2)}")

if __name__ == "__main__":
    inspect_8_ccxs()
    inspect_top_bits()
    check_rm3_after_8()
