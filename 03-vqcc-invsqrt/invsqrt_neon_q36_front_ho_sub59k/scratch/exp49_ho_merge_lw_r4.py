"""Exact analysis + CEGAR synthesis of merging last_word + row 4 in HO FIVE!
Also measures exact Tape(36) costs of FIVE adders and 3:2 CSA of (row 4, row 3, row 2).
"""
import sys, time
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr")
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/vendor")
import numpy as np
from core import Tape, plus, ONE
from folded import overflow
from minand_struct import solve_cegar, evaluate

# Part 1: Exact adder costs for FIVE rearrangements
print("=== PART 1: EXACT FIVE ADDER COSTS (Tape(36), 6 free before carry[1], 5 free after) ===", flush=True)
def measure_adder(kind, n, held, src_len, with_cin=True):
    c = Tape(36)
    c.alloc(36 - 6 - (n - 8))  # 30 live for n=8 (6 free), 31 live for n=9 (5 free)
    # Wait: exact free wires in FIVE:
    # Live = F(3)+v(7)+P(19)+c0(1) = 30 -> 6 free before carry[1] (n=8), 5 free after carry[1] (n=9)
    c = Tape(36)
    c.alloc(29 - 12 - 7)  # F(3)+v(7)=10
    L = c.alloc(7)
    T = c.alloc(12)
    c0 = c.alloc()[0]
    tgt = L + [c0]
    if n == 9:
        c1 = c.alloc()[0]
        tgt = L + [c0, c1]
    extra = c.alloc(held)
    cin = extra[0] if (with_cin and held > 0) else (T[0] if with_cin else None)
    src = T[:src_len]
    i0 = len(c.ops)
    if kind == 'overflow':
        overflow(c, src, tgt, cin)
    else:
        plus(c, src, tgt, cin)
    ops = c.ops[i0:]
    fwd = c.toffolis_exp(ops)
    rev = c.toffolis_exp(c.rev(ops))
    return fwd, rev, fwd + rev

for kind in ('overflow', 'plus'):
    for n, sl in [(8, 5), (8, 6), (8, 8), (9, 8), (9, 9)]:
        row = []
        for held in (0, 1, 2, 3, 4):
            try:
                f, r, tot = measure_adder(kind, n, held, sl)
                row.append(f"h{held}:{f:.2f}/{r:.2f}={tot:.2f}")
            except Exception as e:
                row.append(f"h{held}:ERR")
        print(f"  {kind:8s} n={n} sl={sl}: " + "  ".join(row), flush=True)

# Part 2: Exact truth table of M0 = W_lw + (W_4 - c4 - t8) as a function of 6 variables (a, b, t5, s, x, y)!
# Recall:
#   W_lw = x + a + 2*(b + y) + 4*(1-s) + 8
#   W_4 - c4 = t8 + 2*t7 + 4*t6 + 8*t5 + 32, where t7 = 1^(a^t5), t6 = 1^(b^t5).
# Notice M_full = W_lw + (W_4 - c4) = t8 + M0, where:
#   M0 = x + a + 2*(b + y + (1^(a^t5))) + 4*((1-s) + (1^(b^t5))) + 8*(1 + t5) + 32
# Wait: what if we put t8 into M0? Let's check BOTH:
#   (i) 6-var M0(a, b, t5, s, x, y) (7 bits, with t8 left out -> wait, we still have c4 as cin, so t8 MUST be in M_full OR we merge c4+t8+x+a!)
#   (ii) 7-var M_full(a, b, t5, s, x, y, t8) -> outputs (m0, m1, m2, m3, m4, m6) where m5 = 1 ^ m6!
pats6 = {}
pats7 = {}
vals6 = set()
vals7 = set()
for a in (0, 1):
    for b in (0, 1):
        for t5 in (0, 1):
            t7 = 1 ^ a ^ t5
            t6 = 1 ^ b ^ t5
            for s in (0, 1):
                for x in (0, 1):
                    for y in (0, 1):
                        M0 = x + a + 2*(b + y + t7) + 4*((1 - s) + t6) + 8*(1 + t5) + 32
                        vals6.add(M0)
                        b5, b6 = (M0 >> 5) & 1, (M0 >> 6) & 1
                        assert b5 == (1 ^ b6), f"M0={M0}"
                        pats6[(a, b, t5, s, x, y)] = tuple((M0 >> j) & 1 for j in [0, 1, 2, 3, 4, 6])
                        for t8 in (0, 1):
                            M = M0 + t8
                            vals7.add(M)
                            b5, b6 = (M >> 5) & 1, (M >> 6) & 1
                            assert b5 == (1 ^ b6), f"M={M}"
                            pats7[(a, b, t5, s, x, y, t8)] = tuple((M >> j) & 1 for j in [0, 1, 2, 3, 4, 6])

print(f"\n=== PART 2: M0 in [{min(vals6)}, {max(vals6)}], M_full in [{min(vals7)}, {max(vals7)}] ===", flush=True)
# Note m0 = a^x (in M0) and m0 = a^x^t8 (in M_full) are LINEAR!
# Also in M0: m1 = (a&x) ^ b ^ y ^ (1^a^t5). Let's check Q = (M_full - m0) // 2!
# Even better: check min-AND synthesis of (m1, m2, m3, m4, m6) from (a, b, t5, s, x, y) (6 vars, 64 rows)!
pats6_hi = {k: v[1:] for k, v in pats6.items()}  # 5 outputs: m1, m2, m3, m4, m6
# And check (m2, m3, m4, m6) from (a, b, t5, s, x, y) if c1 = a&x is precomputed (7 vars, 64 rows -> only 4 outputs!)
pats6_q = {(a, b, t5, s, x, y, a & x): pats6[(a, b, t5, s, x, y)][2:] for (a, b, t5, s, x, y) in pats6}
# Wait: M_full has 3 bits at bit 0 (a, x, t8), so c1 = maj(a, x, t8) (1 AND!).
# Given c1 = maj(a, x, t8), M_full - m0 - 2*c1 = ... NO, M_full = m0 + 2*(c1 + b + y + t7 + 2*(~s + t6) + 4*(1+t5) + 16)!
# Let's define Q7(a, b, t5, s, y, c1) = (b + y + (1^a^t5) + c1) + 2*((1-s) + (1^b^t5)) + 4*(1 + t5) + 16!
# NOTICE x AND t8 COMPLETELY VANISH ONCE c1 = maj(a, x, t8) IS COMPUTED!!
# WAIT A SECOND!! Q7 ONLY DEPENDS ON 6 VARIABLES: (a, b, t5, s, y, c1) -> 64 ROWS, AND m1 IS LINEAR (1^a^b^t5^y^c1)!!
# SO ONLY 4 NONLINEAR OUTPUTS (m2, m3, m4, m6) ON 6 VARIABLES (a, b, t5, s, y, c1)!!
pats_q4 = {}
for a in (0, 1):
    for b in (0, 1):
        for t5 in (0, 1):
            t7 = 1 ^ a ^ t5
            t6 = 1 ^ b ^ t5
            for s in (0, 1):
                for y in (0, 1):
                    for c1 in (0, 1):
                        val = (b + y + t7 + c1) + 2*((1 - s) + t6) + 4*(1 + t5) + 16
                        # bit 0 of val is m1 = b^y^t7^c1 (LINEAR!)
                        assert (val & 1) == (1 ^ a ^ b ^ t5 ^ y ^ c1)
                        # bit 4 and bit 5 of val are m5 and m6 (m5 == 1^m6!)
                        assert ((val >> 4) & 1) == (1 ^ ((val >> 5) & 1))
                        pats_q4[(a, b, t5, s, y, c1)] = ((val >> 1) & 1, (val >> 2) & 1, (val >> 3) & 1, (val >> 5) & 1)

# WAIT: notice a ONLY enters val through t7 = 1^a^t5!
# Let u = t7 = 1^a^t5, v = t6 = 1^b^t5, ns = 1-s!
# Then val = (b + y + u + c1) + 2*(ns + v) + 4*(1 + t5) + 16!
# Wait: u, b, t5 -> t6 = 1^b^t5! So in terms of (u, b, t5, ns, y, c1), the 6 variables are INDEPENDENT!
# Let's check algebraic degrees of (m2, m3, m4, m6) in (u, b, t5, ns, y, c1)!
print("\nTesting min-AND CEGAR on 4-output Q4(a, b, t5, s, y, c1) (64 rows, 6 vars):", flush=True)
for k_g in (5, 6, 7):
    t0 = time.time()
    prog, nused = solve_cegar(pats_q4, 6, 4, k_g, 'cadical195', start=32, add=8, seed=1)
    dt = time.time() - t0
    print(f"  Q4 k={k_g}: {'SAT' if prog else 'UNSAT'} (used={nused}, {dt:.2f}s)", flush=True)
    if prog:
        assert all(evaluate(prog, 6, k) == v for k, v in pats_q4.items())
        print("  PROG:", prog, flush=True)
        break
