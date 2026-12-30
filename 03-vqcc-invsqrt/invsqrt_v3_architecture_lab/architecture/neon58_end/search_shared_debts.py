import os, sys, time, random
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from itertools import combinations
from prefix import solve
from logic import factors

# Build exact (v, u) bin care sets
v_arr = np.repeat(np.arange(128, dtype=np.int64), 256)
u_arr = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d_arr = 257 + 2 * v_arr
use = (u_arr <= (1 << 27) // (d_arr - 1) + 16) & (u_arr + 4095 >= -(1 << 27) // (d_arr + 1) - 16)
v_arr, d_arr, u_arr = v_arr[use], d_arr[use], u_arr[use]
bits = {f"q{15+i}": (v_arr >> i) & 1 for i in range(7)}
acc = (1 << 27) + u_arr
for t in range(18, 10, -1):
    bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
    acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

def get_table(in_names, out_name):
    keys = np.zeros(len(v_arr), dtype=np.int64)
    for j, nm in enumerate(in_names):
        keys |= bits[nm] << j
    mp = {}
    for k, val in zip(keys, bits[out_name]):
        k = int(k); val = int(val)
        assert k not in mp or mp[k] == val
        mp[k] = val
    pts = sorted(mp.keys()); m = len(pts); n = len(in_names); one = (1 << m) - 1
    cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(n)]
    tt = sum(mp[pt] << i for i, pt in enumerate(pts))
    return n, m, one, cs, tt

def symp_rank(n, pairs, qmask):
    rows = [0] * n
    mm = qmask
    while mm:
        lsb = mm & -mm
        i, j = pairs[lsb.bit_length() - 1]
        rows[i] |= 1 << j
        rows[j] |= 1 << i
        mm ^= lsb
    pivs = {}
    for rw in rows:
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs:
                pivs[p] = rw
                break
            rw ^= pivs[p]
    return len(pivs) // 2

def quad_best(cs, one, tt, n_null_samp=64):
    n = len(cs)
    pairs = list(combinations(range(n), 2))
    all_cols = [one] + cs + [cs[i] & cs[j] for i, j in pairs]
    basis = {}; nulls = []
    for idx, w in enumerate(all_cols):
        m = 1 << idx
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m); break
            a, b = basis[p]; w ^= a; m ^= b
        else:
            nulls.append(m)
    z = tt; part = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis: return None, None
        a, b = basis[p]; z ^= a; part ^= b
    off = 1 + n
    qnulls = [nv for nv in nulls if (nv >> off)]
    best = (symp_rank(n, pairs, part >> off), part)
    if len(qnulls) <= 10:
        for cm in range(1 << len(qnulls)):
            sol = part
            for bi in range(len(qnulls)):
                if (cm >> bi) & 1: sol ^= qnulls[bi]
            rk = symp_rank(n, pairs, sol >> off)
            if rk < best[0]: best = (rk, sol)
    else:
        rng = random.Random(7)
        for _ in range(n_null_samp):
            sol = part
            for nv in qnulls:
                if rng.getrandbits(1): sol ^= nv
            rk = symp_rank(n, pairs, sol >> off)
            if rk < best[0]: best = (rk, sol)
    return best

def decode_quad(n, sol, names):
    pairs = list(combinations(range(n), 2))
    terms = []
    if sol & 1: terms.append(())
    for i in range(n):
        if (sol >> (1 + i)) & 1: terms.append((i,))
    for idx, (i, j) in enumerate(pairs):
        if (sol >> (1 + n + idx)) & 1: terms.append((i, j))
    lin, prods = factors(terms)
    return lin, prods

# ==================================================================
# TEST 1: Can j=1 (q19) use A = J ^ (w23 & (w24 ^ w25)) so restore18's
#         0.5 T CANDC debt (-1)^(g * (q17^w20^w22^w24) * w23 * (w24^w25))
#         is paid for ZERO Toffolis?!
# ==================================================================
# In endpoint.py j=1:
#   xs = (q18, w21, w22, w23, w24, w25)   [indices 0,1,2,3,4,5; J = w22 = xs[2]]
#   q = J ^ P_A(xs)      [does NOT use J in P_A! So after HMR(q), phase debt is J ^ P_A; J repaid in reduced.py!]
#   t = J ^ P_B(xs)      [CAN use J! After cx(q, t), t = P_A ^ P_B, measured into c.join_sign -> repaid in reduced.py!]
#   front = [q18, w21, w23, w24, w25, q, t]  (J is replaced by q19!)
#   Wait: q19 MUST be quadratic of rank 2 in front = [q18, w21, w23, w24, w25, q, t]!
#   AND P_A MUST be quadratic in (q18, w21, w23, w24, w25) (NO J!), AND P_B quadratic in (q18, w21, w22, w23, w24, w25)!
#   WAIT A SECOND! Check if P_A = w23 & (w24 ^ w25) works!
print("=== TEST 1: j=1 (q19) with P_A = w23 & (w24 ^ w25) (eliminates restore18's 0.5 T CANDC!) ===")
n19, m19, one19, cs19, tt19 = get_table(["q18","w21","w22","w23","w24","w25"], "q19")
# First verify existing endpoint.py j=1!
J = cs19[2]
tgt19 = tt19 ^ J
q_old = J ^ (cs19[4] & (cs19[3] ^ cs19[5]))
t_old = J ^ ((cs19[0]^cs19[1]^cs19[2]^cs19[3]^cs19[4]) & (cs19[2]^cs19[3]^cs19[5]))
front_old = [cs19[0], cs19[1], cs19[3], cs19[4], cs19[5], q_old, t_old]
rk_old, _ = quad_best(front_old, one19, tgt19)
print(f"  Verify existing (q19 ^ J) rank: {rk_old} (expected 2)")

# Now fix P_A = w23 & (w24 ^ w25) -> q_new = J ^ (cs19[3] & (cs19[4] ^ cs19[5]))!
# And search over ALL quadratic P_B = La(xs) & Lb(xs) for rank <= 2!
# Wait: also allow P_A = (w23 & (w24 ^ w25)) ^ linear(no J) since linear CZ is free!
def eval_lin(cs, one, mask):
    res = one if (mask & 1) else 0
    m = mask >> 1; j = 0
    while m:
        if m & 1: res ^= cs[j]
        m >>= 1; j += 1
    return res

P_A_target = cs19[3] & (cs19[4] ^ cs19[5])  # w23 & (w24 ^ w25)
q_new = J ^ P_A_target
rng = random.Random(2026)
t0 = time.time()
found_q19 = None
# Also try ALL 63*63 = 3969 pairs of linear forms on xs (no constant needed if we include constant: 127*127/2 = 8000 pairs!)
# Wait: only 8000 total possible pairs (La, Lb) on 6 variables! We can check ALL of them in ~0.3 seconds!!
all_lin = [eval_lin(cs19, one19, m) for m in range(1, 1 << (n19 + 1))]
# Actually, test 4000 random pairs first (or systematic without constant)!
for tr in range(6000):
    ma = rng.randrange(2, 1 << (n19 + 1))
    mb = rng.randrange(2, 1 << (n19 + 1))
    if ma == mb: continue
    P_B = eval_lin(cs19, one19, ma) & eval_lin(cs19, one19, mb)
    # Wait: check that P_B's J-dependence is LINEAR in J (so c.join_sign = P_A ^ P_B has quadratic J-term that matches reduced.py's CZ(pivot, a, c.join_sign)!!)!
    # OH!! GOOD CATCH!! Look at reduced.py line 71:
    #   for a in (v[3], v[4], reg[22]): c.cz(pivot, a, c.join_sign)
    # That means the coefficient of J (= w22 = pivot!) in P_B MUST BE A LINEAR FORM ON (q18, q19, w21, w23, w24, w25) — ANY linear form on (v, reg[22]) is fine because we can update reduced.py line 71!!
    # Specifically, P_B = La & Lb: if BOTH La and Lb contain J, then J*J = J, so coeff of J is (La_noJ ^ Lb_noJ ^ 1), which is LINEAR in (q18, w21, w23, w24, w25)!
    # Wait: w23, w24, w25 are NOT live at reduced.py line 71! Look at endpoint.py lines 85-96:
    #   At endpoint.py line 85 (after J swapped out), w23, w24, w25 ARE STILL LIVE, and w22 is NOT!
    #   The ONLY terms deferred to reduced.py line 71 are terms involving J (= w22)!
    #   Look at endpoint.py: P_B = (q18^w21^w22^w23^w24) & (w22^w23^w25):
    #   Its J-part is J & (q18^w21^w23^w24 ^ w23^w25 ^ 1) = J & (1 ^ q18 ^ w21 ^ w24 ^ w25)??
    #   WAIT: why did reduced.py line 71 ONLY have (v[3], v[4], reg[22]) = (q18, q19, w21) AND endpoint.py line 96 have c.cz(q20, w24, c.join_sign)?!
    #   Because q18, w21, q19, q20 ARE live at reduced.py line 71 (and w24 = word[23] is live at j=2)!
    #   For J-terms to be repayable at reduced.py line 71, the J-coefficient of P_B MUST ONLY involve (1, q18, w21) (i.e. NOT w23, w24, w25, OR wait: w23, w24, w25 cancel in La ^ Lb!!)!
    #   CHECK endpoint.py: La = q18^w21^J^w23^w24, Lb = J^w23^w25 -> La^Lb = q18^w21^w24^w25 -> wait: w24^w25 didn't cancel?!
    #   HOLD ON! In endpoint.py: c.cz(q, J, m); c.cz(q, w24, m); c.cz(q, w25, m) -> because q = J ^ w24(w23^w25),
    #   q & (w24 ^ w25) = J & (w24 ^ w25) ^ ... CANCELLED J & (w24 ^ w25)!! SO SMART!!
    #   And here with q_new = J ^ w23(w24 ^ w25), q_new & (w23 ^ w24 ^ w25) = J & (w23 ^ w24 ^ w25) ^ 0 (or q_new & w23 = J & w23 ^ w23(w24^w25), q_new & (w24^w25) = J & (w24^w25) ^ w23(w24^w25))!!
    #   SO ANY J-coefficient whose (w23, w24, w25) part is in span{w23, w24^w25} (which is 4 combinations!) CAN BE CANCELLED BY CZ(q_new, ..., m) BEFORE HMR(q_new)!!
    t_new = J ^ P_B
    front = [cs19[0], cs19[1], cs19[3], cs19[4], cs19[5], q_new, t_new]
    rk, sol = quad_best(front, one19, tgt19, n_null_samp=8)
    if rk is not None and rk <= 2:
        # Check J-coefficient of P_B!
        j_in_a = (ma >> 3) & 1
        j_in_b = (mb >> 3) & 1
        j_coeff = 0
        if j_in_a and j_in_b:
            j_coeff = (ma ^ mb ^ 1) & ~(1 << 3)
        elif j_in_a:
            j_coeff = mb & ~(1 << 3)
        elif j_in_b:
            j_coeff = ma & ~(1 << 3)
        # Extract bits for w23 (bit 4), w24 (bit 5), w25 (bit 6)
        w23_b = (j_coeff >> 4) & 1
        w24_b = (j_coeff >> 5) & 1
        w25_b = (j_coeff >> 6) & 1
        # Valid if w24_b == w25_b (i.e. in span{w23, w24^w25})!
        if w24_b == w25_b:
            found_q19 = (rk, ma, mb, sol, j_coeff)
            print(f"  JACKPOT!! q19 with P_A = w23&(w24^w25) FOUND on trial {tr} ({time.time()-t0:.2f}s)! rk={rk}, ma={ma}, mb={mb}, j_coeff={bin(j_coeff)}")
            break

if found_q19 is None:
    print(f"  No rank-2 q19 with P_A = w23&(w24^w25) in 6000 trials ({time.time()-t0:.2f}s)")
    # Also check WITHOUT the w24_b == w25_b filter just to see if ANY P_B works!
    cnt_any = 0
    for tr in range(2000):
        ma = rng.randrange(2, 1 << (n19 + 1))
        mb = rng.randrange(2, 1 << (n19 + 1))
        P_B = eval_lin(cs19, one19, ma) & eval_lin(cs19, one19, mb)
        front = [cs19[0], cs19[1], cs19[3], cs19[4], cs19[5], q_new, J ^ P_B]
        rk, sol = quad_best(front, one19, tgt19, n_null_samp=4)
        if rk is not None and rk <= 2:
            cnt_any += 1
            if cnt_any <= 3:
                print(f"    unfiltered hit: rk={rk}, ma={ma}, mb={mb}")
    print(f"  unfiltered hits in 2000 trials: {cnt_any}")

# ==================================================================
# TEST 2: Can restore18 (q18) use m0 = w24 & (w23 ^ w25) (existing q19's P_A!)
#         OR check if q18 has a 6.0-T ZERO-CANDC circuit or a circuit sharing m0 with q19?!
# ==================================================================
print("\n=== TEST 2: Check restore18 (q18) sharing m0 with q19's P_A = w24 & (w23 ^ w25)! ===")
# Wait: in restore18, x = [q17, w20, w21, w22, w23, w24, w25] (indices 0..6)
# q19's existing P_A = w24 & (w23 ^ w25) = x[5] & (x[4] ^ x[6])!
# Look at formulae.py q18:
#   m0 = (q17 ^ w20 ^ w22 ^ w24) & (w23)
#   m1 = (q17 ^ w20 ^ w21 ^ w23 ^ w25 ^ m0) & (w24 ^ w25)
#   m2 = (q17 ^ w20 ^ w22 ^ w23 ^ w24 ^ m0 ^ m1) & (w21 ^ w22 ^ w25 ^ m0)
#   m3 = (w20 ^ w21 ^ w23) & (w24 ^ m0 ^ m1 ^ m2)
#   m4 = (q17 ^ w20 ^ w21 ^ w25 ^ m1 ^ m2) & (w22 ^ w25)
#   m5 = (q17 ^ w21 ^ w23 ^ w24 ^ m1) & (w20 ^ w21 ^ w23 ^ m0 ^ m2)
# WAIT A SECOND!! STOP!! LOOK AT m1 IN shear.py / formulae.py!!
# In shear.py, m0 is used in m1, m2, m3, m5.
# Look at the ACTUAL cubic debt of g = hmr(b) in shear.py:
#   b = m0 ^ m1(x, m0)
#   cubic part of b = m0 & (w24 ^ w25) = (q17 ^ w20 ^ w22 ^ w24) & w23 & (w24 ^ w25)!
# WAIT A SECOND!! WHAT IF WE KEEP a = m0? No, we overwrote a with m0 ^ m2p.
# WHAT IF WE JUST CHECK ALL 3 FACTOR PAIRS OF m0 & (w24 ^ w25):
#   Pair 1: w23 & (w24 ^ w25)            <- tested above!
#   Pair 2: (q17^w20^w22^w24) & w23      <- contains q17, w20 (not in q19 inputs)
#   Pair 3: (q17^w20^w22^w24) & (w24^w25)<- contains q17, w20
# What if we test ALL P_A in q19 that ONLY use (w22, w23, w24, w25)?
# First check if P_B in q19 can be w23 & (w24 ^ w25) instead of P_A!
print("=== TEST 1B: j=1 (q19) with P_B = w23 & (w24 ^ w25) (NO J in P_B! Even cleaner!) ===")
# If P_B = w23 & (w24 ^ w25), then BEFORE c.cx(J, t), wire t LITERALLY HOLDS w23 & (w24 ^ w25)!!
# And we emit c.cz(t, q17^w20^w22^w24, g) -> 0.0 T!!
# Wait: then P_A CAN depend on J or not — wait: P_A is measured into c.top_measure (which only has c.z(pivot, top) in reduced.py!).
# So P_A must have NO J-dependence (so q = J ^ P_A has J-part == J!).
# And P_B = w23 & (w24 ^ w25) ALSO has NO J-dependence!
# So t = J ^ P_B, then cx(q, t) -> t = P_A ^ P_B has NO J-dependence AT ALL (EVEN SIMPLER IN reduced.py!!)!
t_fixed = J ^ P_A_target
found_b = None
for tr in range(4000):
    # P_A without J (indices 0,1,3,4,5)
    ma = rng.randrange(2, 1 << (n19 + 1)) & ~(1 << 3)
    mb = rng.randrange(2, 1 << (n19 + 1)) & ~(1 << 3)
    if ma < 2 or mb < 2 or ma == mb: continue
    P_A = eval_lin(cs19, one19, ma) & eval_lin(cs19, one19, mb)
    front = [cs19[0], cs19[1], cs19[3], cs19[4], cs19[5], J ^ P_A, t_fixed]
    rk, sol = quad_best(front, one19, tgt19, n_null_samp=8)
    if rk is not None and rk <= 2:
        found_b = (rk, ma, mb, sol)
        print(f"  JACKPOT 1B!! q19 with P_B = w23&(w24^w25) FOUND on trial {tr}! rk={rk}, ma={ma}, mb={mb}")
        break
if found_b is None:
    print("  No rank-2 q19 with P_B = w23&(w24^w25) (J-free P_A)")
    # Allow J in P_A (then swap roles of q and t!)
    for tr in range(4000):
        ma = rng.randrange(2, 1 << (n19 + 1))
        mb = rng.randrange(2, 1 << (n19 + 1))
        if ma == mb: continue
        P_A = eval_lin(cs19, one19, ma) & eval_lin(cs19, one19, mb)
        front = [cs19[0], cs19[1], cs19[3], cs19[4], cs19[5], J ^ P_A, t_fixed]
        rk, sol = quad_best(front, one19, tgt19, n_null_samp=4)
        if rk is not None and rk <= 2:
            print(f"  HIT 1B (with J in P_A)! tr={tr}, rk={rk}, ma={ma}, mb={mb}")
            break
