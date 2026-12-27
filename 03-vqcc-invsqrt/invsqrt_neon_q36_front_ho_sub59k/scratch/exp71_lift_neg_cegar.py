"""CEGAR min-AND synthesis on lift_neg (HO LIFT: currently 3 ANDs + 0.50 T release = 6.50 T)!
Tests:
  A) Exact 5-var reachable care set (c0, c1, z0, z1, z2): k=2 (-2.50 T!) and k=3 depth-2 (-0.50 T!)
  B) Extended care set with FREE already-live wires z3, z4, L[6]: k=2 (-2.50 T!) and k=3 depth-2 (-0.50 T!)
  C) Also check if `lift_neg` output 1 (high[1] = sign bit) + output 0 (high[0]) can be 2 ANDs total!
"""
import sys, time
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr")
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/vendor")
import numpy as np
from minand_struct import solve_cegar, evaluate
from formulae import lift_neg
from folded import correction
from scale import cols

# Build EXACT reachable care set of lift_neg from all 524,288 P values (and ALSO from actual 3.13M domain? Let's use all 523,267 sign-preserving P first!)
p = np.arange(-262144, 262144, dtype=np.int64)
t = p >> 7
y = 2 * p + correction()[t + 2048]
keep = (y < 524288) & (y >= -524288) & ((y ^ p) >= 0)
pk = p[keep]; tk = t[keep]; yk = y[keep]
# carry = (y >> 8) - t (mod 4) -> c0, c1
k_lift = (yk >> 8) - tk
c0 = k_lift & 1
c1 = (k_lift >> 1) & 1
# Folded top bits of T_old (t): z0, z1, z2, z3, z4 (Note: in folded.py, fold(c, T, 3) returns T[-4:-1] XOR T[-1] -> [z2, z1, z0]? Check order!)
# Check exact order against formulae.lift_neg!
# In folded.py: carry + fold(c, T, 3) where fold(c, T, 3) = [T[-4]^s, T[-3]^s, T[-2]^s] = [T[8]^s, T[9]^s, T[10]^s]!
s_t = (tk >> 11) & 1
f0 = ((tk >> 8) & 1) ^ s_t   # T[-4]^s
f1 = ((tk >> 9) & 1) ^ s_t   # T[-3]^s
f2 = ((tk >> 10) & 1) ^ s_t  # T[-2]^s
f3 = ((tk >> 7) & 1) ^ s_t   # T[-5]^s (extra free wire!)
f4 = ((tk >> 6) & 1) ^ s_t   # T[-6]^s (extra free wire!)
L6 = (yk >> 7) & 1           # L[6] (extra free wire!)

# Check exact match with formulae.lift_neg and exact signed value!
# Note: in folded.py, before LIFT_ADD: c.cx(carry[0], carry[1]); c.flip(target); plus(carry + high + [high[1]]*7, target)!
# Wait: that adds -(c0 + 2*(c0^c1) + 4*h0 - 8*h1) = k_lift!
# Check exact match with evaluate(lift_neg, 5, (c0, c1, f0, f1, f2))!
pats5 = {}
pats6_z3 = {}
pats7_z3L6 = {}
for i in range(len(pk)):
    u5 = (int(c0[i]), int(c1[i]), int(f0[i]), int(f1[i]), int(f2[i]))
    if u5 not in pats5:
        h0, h1 = evaluate(lift_neg, 5, u5)
        # Verify exact arithmetic: -(c0 + 2*(c0^c1) + 4*h0 - 8*h1) == k_lift?
        # Wait: flip(target) adds ~(-target) -> let's verify k_lift == -(u5[0] + 2*(u5[0]^u5[1]) + 4*h0 - 8*h1) or +!
        val = (u5[0] + 2*(u5[0]^u5[1]) + 4*h0 - 8*h1)
        assert -val == int(k_lift[i]), f"u5={u5} val={val} k_lift={k_lift[i]}"
        pats5[u5] = (h0, h1)
    u6 = u5 + (int(f3[i]),)
    if u6 not in pats6_z3:
        pats6_z3[u6] = pats5[u5]
    u7 = u6 + (int(L6[i]),)
    if u7 not in pats7_z3L6:
        pats7_z3L6[u7] = pats5[u5]

print(f"Care sets: pats5={len(pats5)}/32, pats6_z3={len(pats6_z3)}/64, pats7_z3L6={len(pats7_z3L6)}/128", flush=True)
for label, pats, n in [("5-var (c0,c1,z0,z1,z2)", pats5, 5), ("6-var (+z3)", pats6_z3, 6), ("7-var (+z3,L6)", pats7_z3L6, 7)]:
    for cname, k_g, alw in [
        ("k=2 any DAG (-2.50 T!!)", 2, {0: set(), 1: {0}}),
        ("k=3 depth-2 (0, 1->0, 2->0: -0.50 T!)", 3, {0: set(), 1: {0}, 2: {0}}),
        ("k=3 flat (0, 1, 2 indep: -0.50 T!)", 3, {0: set(), 1: set(), 2: set()}),
    ]:
        t0 = time.time()
        prog, nu = solve_cegar(pats, n, 2, k_g, 'cadical195', start=min(len(pats), 24), add=8, seed=1, allowed=alw)
        print(f"  [{label}] {cname}: {'SAT' if prog else 'UNSAT'} ({time.time()-t0:.2f}s)", flush=True)
        if prog:
            assert all(evaluate(prog, n, a) == b for a, b in pats.items())
            print("    PROG:", prog, flush=True)
