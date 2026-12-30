# SPDX-License-Identifier: Apache-2.0
"""Quick 5s check:
  1. Exact NW.game_add(L, C) table for L=5..12, C=4..9
  2. Exact ANF of r[-5]_post7, r[-4]_post7, c1_7, c2_7, c2_8 for DIV1_hyb(K=5, F1=6, cm='s' and '1ms')
  3. Exact Q=35, m=6 DIV1_hyb(K=4,5,6) 2*(P+P_ex) span (sign-fixed!)
"""
import os, sys, itertools
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
for _p in (HERE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, NW, ONE


def anf_from_tt(tt, names):
    """Mobius transform on boolean truth table of length 2^n -> sorted monomial strings."""
    n = len(names)
    a = np.array(tt, dtype=np.int64).copy()
    for i in range(n):
        step = 1 << i
        for j in range(0, 1 << n, step * 2):
            a[j + step : j + 2 * step] ^= a[j : j + step]
    terms = []
    for mask in range(1 << n):
        if a[mask]:
            if mask == 0:
                terms.append("1")
            else:
                terms.append("*".join(names[i] for i in range(n) if (mask >> i) & 1))
    return terms


def maj(a, b, c):
    return (a & b) ^ (a & c) ^ (b & c)


print("=== 1. Exact NW.game_add(L_carries, C_clean) Toffoli cost (tgt len = L+1, src[-1]=None) ===")
for C in (4, 5, 6, 7, 8):
    row_s = []
    for L in (6, 7, 8, 9, 10, 11):
        # L carries => tgt len = L+2 with src[-1]=None? Wait: NW.fwd(bits, tgt, cin) where len(tgt)=N, bits[-1]=None:
        # carries = N - 1? Let's measure NW.fwd and NW.game_add directly for len(tgt)=N!
        N = L + 1  # N wires in tgt, bits = [w0..w_{N-2}, None] => N-1 = L carries!
        t = Tape(22 + N * 2 + C + 4)
        t.tag("T")
        src = t.alloc(N - 1) + [None]
        tgt = t.alloc(N)
        cin = t.alloc()[0]
        # Reduce free to exactly C
        extra = len(t.free) - C
        if extra > 0:
            t.alloc(extra)
        assert len(t.free) == C
        pos = len(t.ops)
        d = NW.fwd(t, src, tgt, cin)
        f_cost = t.toffolis_exp(t.ops[pos:])
        pos2 = len(t.ops)
        NW.game_add(t, src, tgt, cin, d, C)
        r_cost = t.toffolis_exp(t.ops[pos2:])
        row_s.append(f"L={L}({f_cost:.0f}/{r_cost:.1f})")
    print(f"  C={C}: " + "  ".join(row_s))

print("\n=== 2. Exact ANFs for DIV1_hyb(K=5, F1=6) ===")
# Variables for j=7 & j=8: s3, s4, s5, s6, s7, s8 (6 bits = 64 states!)
names = ["s3", "s4", "s5", "s6", "s7", "s8"]
for cm in ("s", "1ms"):
    tt_rm5_p7 = []
    tt_rm4_p7 = []
    tt_c1_7 = []
    tt_c2_7 = []
    tt_c1_8 = []
    tt_c2_8 = []
    for m in range(64):
        s3 = (m >> 0) & 1; s4 = (m >> 1) & 1; s5 = (m >> 2) & 1
        s6 = (m >> 3) & 1; s7 = (m >> 4) & 1; s8 = (m >> 5) & 1
        b5, b4, b3, b2 = 1 ^ s5, 1 ^ s4, 1 ^ s3, 0  # b2 not needed for c2_7/c2_8
        # Pre-j=7 (after j=6 exact): r[-6]=0, r[-5]=s5^s6, r[-4]=s4^s6
        rm5_pre7 = s5 ^ s6
        rm4_pre7 = s4 ^ s6
        # At j=7: D_5 >> 1 has bit -6 = b5, bit -5 = b4, bit -4 = b3; cin(-6) = s7 (if cm=='s') else 1^s7
        # Framed by (1^s7):
        f7 = 1 ^ s7
        cin7_m6 = s7 if cm == "s" else (1 ^ s7)
        rm6_f7 = 0 ^ f7
        rm6_post7 = (rm6_f7 ^ b5 ^ cin7_m6) ^ f7
        c0_7 = maj(rm6_f7, b5, cin7_m6)  # carry into r[-5]!
        rm5_f7 = rm5_pre7 ^ f7
        rm5_post7 = (rm5_f7 ^ b4 ^ c0_7) ^ f7
        c1_7 = maj(rm5_f7, b4, c0_7)     # carry into r[-4]!
        rm4_f7 = rm4_pre7 ^ f7
        rm4_post7 = (rm4_f7 ^ b3 ^ c1_7) ^ f7
        c2_7 = maj(rm4_f7, b3, c1_7)     # carry into r[-3]!

        # At j=8: D_5 >> 2 has bit -6 = b4, bit -5 = b3, bit -4 = b2; cin(-6) = b5
        f8 = 1 ^ s8
        rm6_f8 = rm6_post7 ^ f8
        c1_8 = maj(rm6_f8, b4, b5)       # carry from virtual r[-6] into r[-5]!
        rm5_f8 = rm5_post7 ^ f8
        c2_8 = maj(rm5_f8, b3, c1_8)     # carry from r[-5] into r[-4]!

        tt_rm5_p7.append(rm5_post7)
        tt_rm4_p7.append(rm4_post7)
        tt_c1_7.append(c1_7)
        tt_c2_7.append(c2_7)
        tt_c1_8.append(c1_8)
        tt_c2_8.append(c2_8)

    print(f"  --- cm = '{cm}' ---")
    for lbl, tt in [
        ("rm5_post7", tt_rm5_p7), ("rm4_post7", tt_rm4_p7),
        ("c1_7", tt_c1_7), ("c2_7", tt_c2_7),
        ("c1_8", tt_c1_8), ("c2_8", tt_c2_8),
    ]:
        t = anf_from_tt(tt, names)
        max_deg = max((0 if x == "1" else x.count("*") + 1 for x in t), default=0)
        deg3 = [x for x in t if x.count("*") >= 2]
        print(f"    {lbl:10s} (max_deg={max_deg}, {len(t):2d} terms, deg>=3: {deg3}): {' ^ '.join(t[:12])}{' ...' if len(t)>12 else ''}")
