"""Scratch Exp 2: Deep Surgical Analysis of NORM (currently 51.0 / 43.25 = 94.25 T -> target <= 83.78 T!).
Analyzes:
  1. Exact gate breakdown and control dependencies of NET11 (17) and NET10 (15).
  2. Exact reverse NORM HMR + CREDIT-chain savings (can we eliminate _recreate_excess_P AND/OR shrink reverse switches?).
  3. True minimum CSWAP shift network for L=11, K=10 and L=10, K=10 (beyond power-of-2 butterflies!).
  4. Binary / hybrid / zero-supported shift architectures & priority-encoder uncomputation!
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work\vendor")))
import norm_root

print("=== NET11 (17 swaps) ===")
for idx, (j, a, b, terms) in enumerate(norm_root.NET11):
    print(f"  {idx:2d}: stage={j} ({a:2d},{b:2d}) terms={terms}")

print("\n=== NET10 (15 swaps) ===")
for idx, (j, a, b, terms) in enumerate(norm_root.NET10):
    print(f"  {idx:2d}: stage={j} ({a:2d},{b:2d}) terms={terms}")

# Check WHICH P[t] are actually referenced in NET11 and NET10!
used11 = sorted({t for _, _, _, ts in norm_root.NET11 for t in ts if t > 0})
used10 = sorted({t for _, _, _, ts in norm_root.NET10 for t in ts if t > 0})
print("\nUsed P[t] in NET11:", used11)
print("Used P[t] in NET10:", used10)

# Check linear span (mod 2) of the 17 control truth tables in NET11!
# Wait: for each swap in NET11, express its control bit as a Boolean function of k in 0..10 (4 binary bits f0,f1,f2,f3)!
print("\n=== NET11 control truth tables as functions of k in 0..10 and F=(f3,f2,f1,f0) ===")
def to_anf4(truth11):
    # Find simplest ANF on (f0,f1,f2,f3) matching k=0..10 (don't cares at k=11..15!)
    # Brute force over 2^5 = 32 don't-care completions to find minimum nonlinear degree / minimum terms!
    best = None
    for dc in range(32):
        tt = [((truth11 >> k) & 1) if k <= 10 else ((dc >> (k - 11)) & 1) for k in range(16)]
        # Mobius transform
        anf = tt[:]
        for bit in range(4):
            for m in range(16):
                if m & (1 << bit):
                    anf[m] ^= anf[m ^ (1 << bit)]
        nonlin = [m for m in range(16) if anf[m] and bin(m).count('1') >= 2]
        terms = [m for m in range(16) if anf[m]]
        score = (len(nonlin), max((bin(m).count('1') for m in terms), default=0), len(terms))
        if best is None or score < best[0]:
            best = (score, terms)
    return best

unique_ctrls = {}
for idx, (j, a, b, terms) in enumerate(norm_root.NET11):
    tr = 0
    for k in range(11):
        v = sum(1 for t in terms if k >= t) & 1
        tr |= v << k
    unique_ctrls.setdefault(tr, []).append((j, a, b, terms))

print(f"Distinct control truth tables in NET11: {len(unique_ctrls)}")
for tr, ops in unique_ctrls.items():
    (score, anf_terms) = to_anf4(tr)
    names = []
    for m in anf_terms:
        if m == 0: names.append("1")
        else: names.append("*".join(f"f{i}" for i in range(4) if m & (1 << i)))
    print(f"  tt={tr:011b} ({len(ops):2d} swaps): {' ^ '.join(names) or '0'} | ops={[(a,b) for _,a,b,_ in ops]}")

# WAIT A SECOND!! Look at the distinct control truth tables of NET11!
# How many nonlinear functions of (f0,f1,f2,f3) are needed to span ALL of them?!
# Let's check!!
print("\n=== CHECK REVERSE NORM: WHAT NONLINEAR FUNCTIONS OF F ARE ACTUALLY NEEDED BY NET11?! ===")
basis_lin = [0b11111111111] + [sum(((k >> i) & 1) << k for k in range(11)) for i in range(4)]
all_tt = list(unique_ctrls.keys())
# Reduce each tt modulo linear span of {1, f0, f1, f2, f3}!
def rank_gf2(vecs):
    b = []
    for v in vecs:
        x = v
        for p in b:
            x = min(x, x ^ p)
        if x:
            b.append(x)
            b.sort(reverse=True)
    return len(b), b

r_lin, b_lin = rank_gf2(basis_lin)
r_tot, b_tot = rank_gf2(basis_lin + all_tt)
print(f"Linear span dim = {r_lin}, Total span dim (lin + NET11 controls) = {r_tot} -> ONLY {r_tot - r_lin} NONLINEAR BASIS BITS NEEDED!!")
for tr in all_tt:
    # Check if tr is in linear span
    x = tr
    for p in b_lin: x = min(x, x ^ p)
    print(f"  tt={tr:011b}: {'LINEAR!' if x == 0 else 'NONLINEAR (rem=' + format(x, '011b') + ')'}")
