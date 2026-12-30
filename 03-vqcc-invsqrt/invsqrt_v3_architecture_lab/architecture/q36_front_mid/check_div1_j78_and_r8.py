# SPDX-License-Identifier: Apache-2.0
"""Check 3 huge DIV1 micro-wins on m=7:
1. Exact ANF & cubic-CCZ structure of rm4_post7, c3_8 (for freeing BOTH rm5 & rm4 inside j=8!).
2. Exact symplectic rank & AND-count of (rm5_post8, rm4_post8) for restore_bundle (-1.00 T if <=3 ANDs!).
3. Exact NW.game_add vs pay2+CREDIT cost for L=6..11 at C=5, 6, 7!
"""
import sys
from pathlib import Path
import numpy as np

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "o35_div1"))

from core import Tape, NW
from div1_opt import game_add_opt

print("=== 1. EXACT NW.game_add vs game_add_opt FOR L=6..11, C=5,6,7 ===")
for C in (5, 6, 7):
    line = f"  C={C}: "
    for L in range(6, 12):
        # n = L + 2 (so L carries + 1 top)
        n = L + 2
        c1 = Tape(64); c1.tag("T")
        sw = c1.alloc(n-1) + [None]; tw = c1.alloc(n); cin = c1.alloc(1)[0]
        extra = len(c1.free) - C
        if extra > 0: c1.alloc(extra)
        debts = {k: c1.bit() for k in range(1, n-1)}
        NW.game_add(c1, sw, tw, cin, debts, C)
        t_nw = c1.toffolis_exp()
        c2 = Tape(64); c2.tag("T")
        sw2 = c2.alloc(n-1) + [None]; tw2 = c2.alloc(n); cin2 = c2.alloc(1)[0]
        extra2 = len(c2.free) - C
        if extra2 > 0: c2.alloc(extra2)
        debts2 = {k: c2.bit() for k in range(1, n-1)}
        game_add_opt(c2, sw2, tw2, cin2, debts2, C)
        t_opt = c2.toffolis_exp()
        line += f"L={L}:{t_nw:.2f}/{t_opt:.2f} "
    print(line)

print("\n=== 2. EXACT ANFs OF rm5_post7, rm4_post7, rm5_post8, rm4_post8, c3_8 ===")
# Simulate j=7 and j=8 on ALL 2^8 = 256 states of (s1..s8) and (rm3_post7, rm2_post7)!
# Wait: rm5_post7, rm4_post7, rm5_post8, rm4_post8 ONLY depend on (s1..s8) (actually s2..s8!)!
# Let's check dig(j, k) for j=7, 8 on m=7:
#   i = k + j - 6 => v[i] if i>=0 else sig[-i]
#   neg = [dig(k) for k in range(-5, 6-j)] -> for j=7: range(-5, -1) = -5,-4,-3,-2; for j=8: range(-5, -2) = -5,-4,-3
#   flip = [dig(k) for k in (-7, -6) if k+j < 6] -> for j=7: (-7,-6) -> (0,-1) so k=-7 (0<6? No 0>=0 -> v[0]? Wait: k+j<6 -> -7+7=0<6, -6+7=1<6! BOTH flipped! Wait: dig(-7) has i=-7+7-6=-6 -> sig[6]; dig(-6) has i=-5 -> sig[5]!)
# Let's simulate EXACTLY matching div1_m7_opt.py!
def sim_j7_j8_256():
    # Variables: idx = s1 + 2*s2 + 4*s3 + 8*s4 + 16*s5 + 32*s6 + 64*s7 + 128*s8 (256 states)
    # Also track rm3_post7 as var 8 (512 states) if needed for c3_8!
    N = 256
    s = {j: np.array([(m >> (j - 1)) & 1 for m in range(N)], dtype=np.int8) for j in range(1, 9)}
    rm4 = s[6] ^ s[4]
    rm5 = s[6] ^ s[5]
    def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)
    def run_low(j, rm5_in, rm4_in):
        a = s[j]
        def dig(k):
            i = k + j - 6
            assert i < 0, (j, k, i)
            return s[-i]
        b0 = dig(-5) ^ (1 if -5 < 6 - j else 0)
        b1 = dig(-4) ^ (1 if -4 < 6 - j else 0)
        x = dig(-7) ^ (1 if -7 + j < 6 else 0)
        y = dig(-6) ^ (1 if -6 + j < 6 else 0)
        # frame tgt with 1^a
        r5 = rm5_in ^ 1 ^ a
        r4 = rm4_in ^ 1 ^ a
        # c.xor(a, x, s6, ONE if s6 in flip else None)
        s6_f = s[6] ^ (1 if any(k + j < 6 and dig(k) is s[6] for k in (-7, -6)) else 0)
        # Wait: check exact flip list: flip = [dig(k) for k in (-7, -6) if k+j < 6]
        # For j=7: dig(-7)=s6, dig(-6)=s5 -> flip=[s6, s5] -> s6 IS in flip -> ONE!
        # For j=8: dig(-7)=s5, dig(-6)=s4 -> flip=[s5, s4] -> s6 NOT in flip -> None!
        s6_in_flip = 1 if (j == 7) else 0
        cin0 = a ^ x ^ s[6] ^ s6_in_flip
        c1 = maj(x, y, cin0)
        r5_out = r5 ^ b0 ^ c1
        c2 = maj(b0, r5, c1)
        r4_out = r4 ^ b1 ^ c2
        c3 = maj(b1, r4, c2)
        return r5_out ^ 1 ^ a, r4_out ^ 1 ^ a, c1, c2, c3
    rm5_7, rm4_7, c1_7, c2_7, c3_7 = run_low(7, rm5, rm4)
    rm5_8, rm4_8, c1_8, c2_8, c3_8 = run_low(8, rm5_7, rm4_7)
    return s, rm5_7, rm4_7, rm5_8, rm4_8, c1_7, c2_7, c3_7, c1_8, c2_8, c3_8

def anf(tt):
    a = tt.copy()
    n = len(a).bit_length() - 1
    for i in range(n):
        for j in range(1 << n):
            if j & (1 << i): a[j] ^= a[j ^ (1 << i)]
    return a

def fmt_anf(a, names):
    terms = []
    maxd = 0
    for m, v in enumerate(a):
        if not v: continue
        bits = [names[i] for i in range(len(names)) if (m >> i) & 1]
        maxd = max(maxd, len(bits))
        terms.append("*".join(bits) if bits else "1")
    return maxd, len(terms), " ^ ".join(terms[:24]) + (" ..." if len(terms) > 24 else "")

s, rm5_7, rm4_7, rm5_8, rm4_8, c1_7, c2_7, c3_7, c1_8, c2_8, c3_8 = sim_j7_j8_256()
names8 = [f"s{i}" for i in range(1, 9)]
for nm, vec in [("rm5_post7", rm5_7), ("rm4_post7", rm4_7), ("c2_7", c2_7), ("rm5_post8", rm5_8), ("rm4_post8", rm4_8), ("c1_8", c1_8), ("c2_8", c2_8), ("c3_8", c3_8)]:
    d, nt, st = fmt_anf(anf(vec), names8)
    print(f"  {nm:10s} (deg={d}, terms={nt:2d}): {st}")

# Check symplectic rank of rm5_post8 (deg 2!) and check if rm4_post8 can be factored with rm5_post8!
a_r58 = anf(rm5_8)
M = np.zeros((8, 8), dtype=np.int8)
for m, v in enumerate(a_r58):
    if v and bin(m).count("1") == 2:
        idx = [i for i in range(8) if (m >> i) & 1]
        M[idx[0], idx[1]] = 1; M[idx[1], idx[0]] = 1
# Compute GF(2) rank of skew-symmetric M -> symplectic rank = rank / 2!
M2 = M.copy()
r = 0
for c_i in range(8):
    p = -1
    for i in range(r, 8):
        if M2[i, c_i]: p = i; break
    if p < 0: continue
    M2[[r, p]] = M2[[p, r]]
    for i in range(8):
        if i != r and M2[i, c_i]: M2[i] ^= M2[r]
    r += 1
print(f"\n  Symplectic rank of rm5_post8 (deg 2): rank/2 = {r // 2} (needs {r // 2} ANDs!)")

# Check degree of c3_8! If deg(c3_8) == 3, check if it is 1-CCZ or 2-CCZ!
# Wait: also check if c3_8 has deg <= 3 in terms of (s1..s8)!
# Note: c3_8 in run_low is MAJ(b1_8, rm4_7_framed, c2_8) — which ONLY depends on s1..s8!
a_c38 = anf(c3_8)
cubics_c38 = [tuple(i for i in range(8) if (m>>i)&1) for m, v in enumerate(a_c38) if v and bin(m).count("1") == 3]
quartics_c38 = [tuple(i for i in range(8) if (m>>i)&1) for m, v in enumerate(a_c38) if v and bin(m).count("1") >= 4]
print(f"  c3_8: #cubics={len(cubics_c38)}, #deg>=4={len(quartics_c38)}")
if quartics_c38:
    print("    deg>=4 terms of c3_8:", [[names8[i] for i in t] for t in quartics_c38[:12]])
