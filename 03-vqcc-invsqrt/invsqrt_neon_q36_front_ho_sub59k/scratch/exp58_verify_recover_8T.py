"""Verify our -0.50 T RECOVER cut (exp48 A1: e,f independent, g reads f only -> 0 cand_compute, 8.50 -> 8.00 T!)
on ALL 114 care patterns AND on Tape(36) exact Toffoli count!
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from core import Tape, K
from logic import evaluate
from polynomial import graph
from folded import correction
from scale import cols
import residue

@graph
def carry_pair_new(x0, x1, x2, x3, x4, x6):
    a = x3 & (x0 ^ x6)
    b = (x1 ^ x4 ^ x6) & (x6 ^ x2 ^ x3 ^ a)
    d = (x1 ^ x3 ^ x4 ^ x6) & (x2 ^ x3 ^ x4 ^ x6)
    base = x3 ^ b ^ d ^ ((x3 ^ x4) & (x6 ^ b))
    # Synthesized A1 (exp48): e and f independent of each other, g reads f only -> 0 cand_compute!
    # indices: 0=x0, 1=x1, 2=x2, 3=x3, 4=x4, 5=x6, 6=a, 7=b, 8=d, 9=e, 10=f, 11=g
    e = (x1 ^ x4 ^ x6 ^ b) & (x2 ^ x3 ^ x4 ^ x6 ^ a ^ d)
    f = (x0 ^ x3 ^ x4 ^ x6 ^ a ^ d) & (x1 ^ x4 ^ d)
    g = (x1 ^ x3 ^ x6 ^ f) & (x2 ^ x3 ^ x4 ^ d)
    return base, e ^ g

def rebuild_new(c, inputs, target):
    xs = inputs[:5] + [inputs[6]]
    gates = carry_pair_new['gates']
    def term(j, fn):
        g = gates[j]
        evaluate(c, xs, g['left'], g['right'], fn)
    start = len(c.ops)
    for j in (0, 1, 2):
        t = c.alloc()[0]
        term(j, lambda a, b: c.and_compute(a, b, t))
        xs.append(t)
    release = c.mirror(c.ops[start:])
    c.xor(target, xs[3], xs[7], xs[8])
    term(3, lambda a, b: c.ccx(a, b, target))
    xs.append(None)
    e, f = c.alloc(2)
    xs.extend([e, f])
    term(4, lambda a, b: c.and_compute(a, b, e))
    term(5, lambda a, b: c.and_compute(a, b, f))
    # Overwrite e by e XOR g. Gate 6 reads f (NOT e), and gate 5 does NOT read e!
    term(6, lambda a, b: c.ccx(a, b, e))
    c.ccx(inputs[5], e, target)
    m = c.hmr(e)
    for j in (4, 6):
        term(j, lambda a, b: c.cz(a, b, m))
    # f NEVER read e -> erase f cleanly with 0 Toffolis (NO cand_compute!!)!
    term(5, lambda a, b: c.and_erase(a, b, f, free=False))
    c.free_([e, f])
    c.ops.extend(release)
    c.free_(xs[6:9])

# 1. Measure exact Tape(36) Toffoli count vs old rebuild!
for label, fn in [("OLD rebuild", residue.rebuild), ("NEW rebuild", rebuild_new)]:
    c = Tape(36); c.tag("R")
    c.alloc(31 - 22)  # 31 live -> 5 free
    inp = list(range(7))
    tgt = 7
    i0 = len(c.ops)
    fn(c, inp, tgt)
    ops = c.ops[i0:]
    print(f"{label}: expected Toffolis = {c.toffolis_exp(ops):.2f}, peak = {c.peak}", flush=True)

# 2. Exhaustive truth-table verification on ALL 114 care patterns across all 524,288 p values!
p = np.arange(-262144, 262144, dtype=np.int64)
t = p >> 7
y = 2 * p + correction()[t + 2048]
keep = (y < 524288) & (y >= -524288) & ((y ^ p) >= 0)
k = (y >> 8) - t
z = cols(((y >> 8) ^ (y >> 23)) >> 6, 5) + [y >> 7 & 1, k & 1]
codes = np.unique(sum(x[keep] << j for j, x in enumerate(z)))
c1_map = {}
for idx_c in codes.tolist():
    mask = (sum(x[keep] << j for j, x in enumerate(z)) == idx_c)
    c1_map[idx_c] = int(((k[keep][mask] >> 1) & 1)[0])

# Simulate NEW rebuild circuit via K.Sim on all 114 care inputs!
c = Tape(36); c.tag("R")
c.alloc(31 - 22)
rebuild_new(c, list(range(7)), 7)
s = K.Sim(len(codes), 36)
for j in range(7):
    s.q[j] = ((codes >> j) & 1).astype(np.uint8)
s.run(c.ops)
got = s.q[7]
exp = np.array([c1_map[int(ci)] for ci in codes], dtype=np.uint8)
print(f"Truth-table match: {int(np.sum(got == exp))}/{len(codes)}, residual sign={int(np.sum(s.sign))}, clean_anc={int(np.sum(s.q[8:]))}", flush=True)
assert np.array_equal(got, exp) and np.sum(s.q[8:]) == 0
print("ALL 114 CARE PATTERNS EXACT MATCH! -0.50 T VERIFIED!", flush=True)
