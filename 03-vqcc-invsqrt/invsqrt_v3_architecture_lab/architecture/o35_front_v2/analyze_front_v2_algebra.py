# SPDX-License-Identifier: Apache-2.0
"""Exact Boolean ANF, factorization, and row-by-row Toffoli cost analysis for:
  1. F1=5, j6_1, D1_dm1 (j=8..18 + retire)
  2. F1=4, j6=s, j7=sym_s, tail=sym_s (and s_to17) (j=6..18 + retire)
  3. F2=1, D2_dm1 (j=14..19 + D2_LOW) and partial D2_mux<=18 / D2_mux<=17
"""
from __future__ import annotations
import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
for _p in (ARCH / "council58/engine", ARCH / "council58/engine/vendor", ARCH / "o35_div1"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core, div1_opt
from prefix import solve


def anf(tt, names):
    n = len(names)
    a = list(tt)
    for i in range(n):
        step = 1 << i
        for j in range(1 << n):
            if j & step:
                a[j] ^= a[j ^ step]
    terms = []
    for m, v in enumerate(a):
        if v:
            terms.append("1" if m == 0 else "*".join(names[i] for i in range(n) if (m >> i) & 1))
    return " ^ ".join(terms) if terms else "0"


def maj(a, b, c):
    return (a & b) ^ (a & c) ^ (b & c)


def check_1and(tt, names):
    n = len(names); N = 1 << n
    vecs = [(1 << N) - 1] + [sum((((x >> i) & 1) << x) for x in range(N)) for i in range(n)]
    vnames = ["1"] + list(names)
    tgt = sum((tt[x] << x) for x in range(N))
    s = solve(vecs, tgt)
    if s is not None:
        return "LINEAR: " + (" ^ ".join(vnames[i] for i in range(len(vecs)) if (s >> i) & 1) or "0")
    best = None
    for am in range(2, 1 << len(vecs)):
        A = 0
        for i in range(len(vecs)):
            if (am >> i) & 1: A ^= vecs[i]
        s = solve(vecs + [A & v for v in vecs], tgt)
        if s is not None:
            l0 = s & ((1 << len(vecs)) - 1); bm = s >> len(vecs)
            sc = am.bit_count() + bm.bit_count() + l0.bit_count()
            if best is None or sc < best[0]:
                best = (sc, l0, am, bm)
    if best:
        _, l0, am, bm = best
        fmt = lambda m: " ^ ".join(vnames[i] for i in range(len(vecs)) if (m >> i) & 1) or "0"
        return f"1-AND: ({fmt(l0)}) ^ (({fmt(am)}) & ({fmt(bm)}))"
    return "NOT 1-AND"


def check_hmr_cost(tt, names):
    n = len(names); N = 1 << n
    vecs = [(1 << N) - 1] + [sum((((x >> i) & 1) << x) for x in range(N)) for i in range(n)]
    vnames = ["1"] + list(names)
    quads = vecs[:]; qnames = vnames[:]
    for i in range(1, len(vecs)):
        for j in range(i + 1, len(vecs)):
            quads.append(vecs[i] & vecs[j]); qnames.append(f"{vnames[i]}*{vnames[j]}")
    tgt = sum((tt[x] << x) for x in range(N))
    s = solve(quads, tgt)
    if s is not None:
        return "0.0T CLIFFORD: " + (" ^ ".join(qnames[i] for i in range(len(quads)) if (s >> i) & 1) or "0")
    for am in range(2, 1 << len(vecs)):
        if am.bit_count() > 2: continue
        A = 0
        for i in range(len(vecs)):
            if (am >> i) & 1: A ^= vecs[i]
        for bm in range(am + 1, 1 << len(vecs)):
            if bm.bit_count() > 3: continue
            B = 0
            for i in range(len(vecs)):
                if (bm >> i) & 1: B ^= vecs[i]
            AB = A & B
            if AB == 0: continue
            s = solve(quads + [AB & v for v in vecs], tgt)
            if s is not None:
                qp = s & ((1 << len(quads)) - 1); cm = s >> len(quads)
                if cm == 0: continue
                fmt = lambda m: " ^ ".join(vnames[i] for i in range(len(vecs)) if (m >> i) & 1) or "0"
                qe = " ^ ".join(qnames[i] for i in range(len(quads)) if (qp >> i) & 1) or "0"
                return f"0.5T 1-CCZ: ({fmt(am)})&({fmt(bm)})&({fmt(cm)}) ^ {qe}"
    return ">0.5T"


def game_cost(L, C):
    if L == 0: return 1.0
    c = core.Tape(35)
    n = L + 2
    tgt = list(range(n)); src = list(range(n, 2 * n - 1)) + [None]; cin = 2 * n - 1
    c.free = list(range(2 * n, 2 * n + C)); c.live = 35 - C
    div1_opt.game_add_opt(c, src, tgt, cin, {}, C, use_pay2=True)
    return c.toffolis_exp()


print("=== 0. EXACT game_add_opt REVERSE COSTS (L, C) ===")
for L in range(1, 12):
    row = [f"C={C}:{game_cost(L, C):.2f}" for C in (4, 5, 6, 7) if C <= L + 1]
    print(f"  L={L:2d} (n={L+2:2d}, fwd={L+1:2d}): " + ", ".join(row))

# =====================================================================
# 1. F1=5, j6_1, D1_dm1: Exact Boolean algebra for j=8 and j=9!
# =====================================================================
print("\n=== 1. F1=5, j6_1, D1_dm1: j=8 & j=9 ALGEBRA ===")
names = ["s3", "s4", "s5", "s6", "s7", "s8"]
out = {k: [] for k in ["rm5_a8", "rm4_a8", "rm3_a8", "c1_j8", "c2_j8", "c3_j8"]}
for x in range(1 << 6):
    s3, s4, s5, s6, s7, s8 = [(x >> i) & 1 for i in range(6)]
    # Pre-j8 in j6_1: r[-5]=s6^s7, r[-4]=s5^s7, r[-3]=s4^s5^s6^s7
    # Wait! Verify pre-j8 r[-5] in j6_1!
    # At j=7, r[-5] didn't exist; before j=8 in F1=5, wait: j=6 had sq_pos=-6 (2^-6 = bit -1 of F1=5? Wait: let's check!)
    # In probe_j61_algebra.py: pre-j8 r[-5] = s6^s7, r[-4] = rm4_a7 = s5^s7, r[-3] = rm3_a7 = s4^s5^s6^s7!
    # Under D1_dm1 at j=8: cin = d_m1 = b6 = 1 ^ s6!
    f8 = 1 ^ s8
    t_m5 = (s6 ^ s7) ^ f8
    t_m4 = (s5 ^ s7) ^ f8
    t_m3 = (s4 ^ s5 ^ s6 ^ s7) ^ f8
    c0 = 1 ^ s6
    rm5_a8 = (t_m5 ^ (1 ^ s5) ^ c0) ^ f8
    c1 = maj(t_m5, 1 ^ s5, c0)
    rm4_a8 = (t_m4 ^ (1 ^ s4) ^ c1) ^ f8
    c2 = maj(t_m4, 1 ^ s4, c1)
    rm3_a8 = (t_m3 ^ (1 ^ s3) ^ c2) ^ f8
    c3 = maj(t_m3, 1 ^ s3, c2)
    for k, v in [("rm5_a8", rm5_a8), ("rm4_a8", rm4_a8), ("rm3_a8", rm3_a8),
                 ("c1_j8", c1), ("c2_j8", c2), ("c3_j8", c3)]:
        out[k].append(v)

for k, tt in out.items():
    print(f"  {k:8s} = {anf(tt, names)}")
    print(f"           1-AND: {check_1and(tt, names)} | HMR: {check_hmr_cost(tt, names)}")

# =====================================================================
# 2. F1=4, j6=s, j7=sym_s, tail=sym_s: Exact Boolean algebra for j=6, j=7!
# =====================================================================
print("\n=== 2. F1=4, j6=s, j7=sym_s, tail=sym_s: PRE-STATES & j=6, j=7 ALGEBRA ===")
# Let's check exact U_after_5 in F1=4!
# In F1=4: U = delta << 4.
# j=1..4: sq_pos = 4, 2, 0, -2.
#   j=4: sq_pos=-2 -> 2^-2 of delta = bit 2 of U (r[-2]).
#        sh_lin = 9-8+4 = 5 (r[1]).
#        T_4 = B_acc<<5 + b4<<4 + (1+2s4)<<2.
#        In bits [-4..-1] of delta (bits [0..3] of U):
#          r[-1] (bit 3 of U): from j=4 we add/sub (1+2s4)*2^2 -> bit 3 is s4, bit 2 is 1!
#          Specifically, U_after_4 mod 16 (bits r[-4..r[-1]]):
#            0 - (1 - 2*s4)*(4 + 8*s4) mod 16:
#              s4=0: -4 mod 16 = 12 = 1100 -> r[-1]=1, r[-2]=1, r[-3]=0, r[-4]=0
#              s4=1: +12 mod 16 = 12 = 1100 -> r[-1]=1, r[-2]=1, r[-3]=0, r[-4]=0!!
#          Wait! ALWAYS 12 mod 16! And borrow into r[0]: -1 if s4=0, +0 if s4=1!
#          Check: at j=4 in F1=5, pos=1, cin=~s4! Why? Let's verify exact U mod 16 after j=4 and j=5!
for label, F1 in [("F1=5 (check)", 5), ("F1=4 (NEW!)", 4)]:
    print(f"\n  --- Checking exact low {F1} bits after j=4, 5, 6, 7 for {label} ---")
    # Verify on all combinations of (s4, s5, s6, s7) (with fixed delta=0 mod 16, Q=64):
    # Wait: U_0 = delta << F1 is 0 mod 2^F1!
    # j=1,2,3 have sq_pos >= 0, so T_1, T_2, T_3 are 0 mod 2^F1!
    # Thus BEFORE j=4, low F1 bits of U are ALL ZERO!
    tts = {k: [] for k in ["u_a4", "u_a5", "u_a6", "u_a7"]}
    for x in range(1 << 4):
        s4, s5, s6, s7 = [(x >> i) & 1 for i in range(4)]
        U = 0
        for j, sj in [(4, s4), (5, s5), (6, s6), (7, s7)]:
            bj = 1 - sj
            sq_pos = 6 - 2 * j
            sh_lin = 9 - 2 * j + F1
            # Low bits only depend on bits of B_acc that fall below bit F1!
            # B_acc before j=4 has [Q, b1, b2, b3]; bit 0 is b3.
            # Actually let's set b3=0 for j=4 (since sh_lin = 1+F1 >= F1 -> B_acc doesn't touch low F1 bits at j=4!)
            # At j=5: sh_lin = -1+F1! So bit 0 of B_acc (= b4) enters bit (F1-1) = r[-1]!
            # At j=6: sh_lin = -3+F1! So b4 enters r[-2], b5 enters r[-3] (wait: B_full = [..., b4, b5, b6]!)
            if j == 4:
                T_lo = (bj << (sq_pos + 2 + F1)) + ((1 + 2 * sj) << (sq_pos + F1))
                cin = 0
            elif j == 5:
                b4 = 1 - s4
                T_lo = (b4 << (F1 - 1)) + (bj << (sq_pos + 2 + F1)) + ((1 + 2 * sj) << (sq_pos + F1))
                cin = 0
            elif j == 6:
                b4, b5 = 1 - s4, 1 - s5
                B_lo = (b4 << 2) | (b5 << 1) | bj
                if F1 == 5:
                    T_lo = B_lo << 1; cin = 1
                else:
                    T_lo = B_lo; cin = sj
            elif j == 7:
                b4, b5, b6 = 1 - s4, 1 - s5, 1 - s6
                B_lo = (b4 << 3) | (b5 << 2) | (b6 << 1) | bj
                if F1 == 5:
                    T_lo = B_lo >> 1; cin = sj
                else:
                    T_lo = B_lo >> 2
                    dm1 = (B_lo >> 1) & 1; dm2 = B_lo & 1
                    cin = dm1 if sj == 1 else dm2
            U = (U - (1 - 2 * sj) * (T_lo + cin)) & ((1 << F1) - 1)
            tts[f"u_a{j}"].append(U)
    nm4 = ["s4", "s5", "s6", "s7"]
    for j in (4, 5, 6, 7):
        print(f"    After j={j}:")
        for b in range(F1 - 1, -1, -1):
            bit_tt = [(u >> b) & 1 for u in tts[f"u_a{j}"]]
            pos_lbl = f"r[{b - F1}]"
            print(f"      {pos_lbl:5s} = {anf(bit_tt, nm4)}  ({check_1and(bit_tt, nm4)})")
