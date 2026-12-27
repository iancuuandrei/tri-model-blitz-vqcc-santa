"""Test THREE major HO cuts on work_cr (currently 134.75 T: FIVE 95.50, LIFT 30.75, RECOVER 8.50):
1. Extract exact 7-variable care set of RECOVER `carry[1]` across ALL 3,133,452 legal inputs,
   and run PySAT to test 5-AND and 6-AND single-output synthesis (8.50 T -> 6.00 T = -2.50 T!).
2. Test `A = 6` split (`L = P[:6]`, 6 low bits) over all 3,133,452 inputs: check exact range of
   `(P[:6] + C_low) >> 6`, how many folded bits determine `high`, and exact FIVE + LIFT Toffoli cost!
3. Check if `RECOVER` (`carry[1]`) even needs `T[0]` or `L[6]`, and check exact care-set size!
"""
import sys, time
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr")
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/vendor")
import numpy as np
from exception import adjust_pre_div2
from folded import correction
from pysat.solvers import Solver

x = np.arange(1, 3133453, dtype=np.int64)
k_route, q_in, P, D_in, _ = adjust_pre_div2(x)
h_cor = correction()
C = h_cor[(P >> 7) + 2048]
u = 2 * P + C

# 1. Extract EXACT 7-var truth table & care set of RECOVER carry[1]!
# Recall work_cr/folded.py:
#   P[:7] = L (bits 0..6 of P), T = P[7:] (bits 7..18 of P).
#   In FIVE: L_new + 128*c0 + 256*c1 = (P[:7] + (C >> 1) + 344) mod 512?
#   Wait: let's compute EXACT c0, c1 from u and P!
#   In h1: [slot] + L_new + T_after = u (20 bits: u[0]=slot, u[1..7]=L_new, u[8..19]=T_after)!
#   Wait: u = 2*P + C -> bits 1..7 of u are L_new = (P[:7] + (C >> 1)) mod 128!
#   And T_after = (u >> 8) = T_before + ((P[:7] + (C >> 1)) >> 7) ... wait:
#   Let's check exact carry[0], carry[1] directly against residue.py's carry_pair!
from residue import carry_pair

# Wait: in folded.py line 264-273:
#   slot = carry[0]
#   c.cx(T[0], slot)        -> slot = carry[0] ^ T_after[0]
#   c.tag('RECOVER')
#   repair:
#     z = fold(c, T, 5)     -> [T_after[6]^s, T_after[7]^s, T_after[8]^s, T_after[9]^s, T_after[10]^s]
#     c.cx(slot, T[0])      -> T[0] temporarily becomes T_after[0] ^ slot = carry[0]!!
#     rebuild(c, z + [L_new[6], T[0]], carry[1])
#     c.cx(slot, T[0])
#   So inputs to carry_pair are:
#     x0..x4 = fold(T_after, 5) = (T_after[6..10] ^ T_after[11])
#     x5     = L_new[6] = (u >> 7) & 1
#     x6     = carry[0] = (T_after[0] ^ u[0]) ... wait: u[0] = slot = carry[0] ^ T_after[0], so carry[0] = T_after[0] ^ (u & 1)!
#   Wait: let's verify carry[1] using low_words exact arithmetic!
#   In low_words: `c.cx(carry[0], carry[1]); c.x(carry[0])` adds 256 (wait: in carry[0..1], +1 to carry[0] = +128!
#   Wait: carry[0] has weight 128, carry[1] has weight 256! `cx(c0, c1); x(c0)` adds +1 to (c0, c1) = +128 in L units = +256 in U units!).
#   And in h1 line 251: `c.cx(carry[0], carry[1])` BEFORE LIFT_ADD (and `cx(carry[0], carry[1])` AFTER LIFT_ADD)!
#   Wait: let's compute exact (c0, c1) by directly simulating `carry_pair` on all inputs, AND cross-check with `(P[:7] + (C>>1) + 172)`!

T_aft = (u >> 8) & 0xFFF
s_aft = (T_aft >> 11) & 1
z0 = ((T_aft >> 6) & 1) ^ s_aft
z1 = ((T_aft >> 7) & 1) ^ s_aft
z2 = ((T_aft >> 8) & 1) ^ s_aft
z3 = ((T_aft >> 9) & 1) ^ s_aft
z4 = ((T_aft >> 10) & 1) ^ s_aft
L6 = (u >> 7) & 1
c0 = (T_aft & 1) ^ (u & 1)  # carry[0]

# Compute exact carry[1] from carry_pair (we know work_cr passes 100% of all 3.13M inputs!):
a = z3 & (z0 ^ c0)
b = (z1 ^ z4 ^ c0) & (c0 ^ z2 ^ z3 ^ a)
d = (z1 ^ z3 ^ z4 ^ c0) & (z2 ^ z3 ^ z4 ^ c0)
base = z3 ^ b ^ d ^ ((z3 ^ z4) & (c0 ^ b))
e = (z1 ^ z3 ^ c0) & (z2 ^ z4 ^ b)
f = (z1 ^ z3 ^ z4 ^ e) & (c0 ^ a ^ b)
g = (z0 ^ z1 ^ z2 ^ a ^ d) & (c0 ^ a ^ b ^ f)
c1_exact = base ^ (L6 & (e ^ g))

# Pack 7-bit input index: bit0=z0, bit1=z1, bit2=z2, bit3=z3, bit4=z4, bit5=L6, bit6=c0
idx7 = z0 | (z1 << 1) | (z2 << 2) | (z3 << 3) | (z4 << 4) | (L6 << 5) | (c0 << 6)
seen = {}
for iv, ov in zip(idx7, c1_exact):
    iv = int(iv); ov = int(ov)
    if iv in seen: assert seen[iv] == ov
    seen[iv] = ov
print(f"RECOVER 7-var care set: {len(seen)} / 128 reachable patterns!", flush=True)
care0 = sum(1 for k in seen if not ((k >> 5) & 1))
care1 = sum(1 for k in seen if ((k >> 5) & 1))
print(f"  L6=0: {care0}/64, L6=1: {care1}/64", flush=True)

# Run PySAT exact multiplicative complexity synthesis on this 7-var partial Boolean function!
# Check K = 4, 5, 6 AND gates!
def synth_mc(n_vars, care_dict, K, max_conflicts=300000):
    """Find a K-AND XOR-AND circuit matching care_dict[x] for all x in care_dict."""
    xs = sorted(care_dict.keys())
    M = len(xs)
    nv = 0
    def new_var():
        nonlocal nv; nv += 1; return nv
    clauses = []
    def add_and(a, b):
        z = new_var()
        clauses.append([-z, a]); clauses.append([-z, b]); clauses.append([z, -a, -b])
        return z
    def add_xor2(a, b):
        z = new_var()
        clauses.append([-z, a, b]); clauses.append([-z, -a, -b])
        clauses.append([z, -a, b]); clauses.append([z, a, -b])
        return z
    def add_xor_list(vs):
        cur = vs[0]
        for v in vs[1:]:
            cur = add_xor2(cur, v)
        return cur

    # Gate g in 0..K-1 has left mask L[g] (len 1 + n_vars + g) and right mask R[g] (len 1 + n_vars + g)
    # Output mask O (len 1 + n_vars + K)
    L_var = [[new_var() for _ in range(1 + n_vars + g)] for g in range(K)]
    R_var = [[new_var() for _ in range(1 + n_vars + g)] for g in range(K)]
    O_var = [new_var() for _ in range(1 + n_vars + K)]

    # Symmetry breaking: force output to use gate K-1? Yes, if K is minimal, gate K-1 must be used in O!
    clauses.append([O_var[1 + n_vars + K - 1]])

    # Evaluate on every care input x in xs!
    for idx_x, xv in enumerate(xs):
        # Input values (known constants): [1, bit0, ..., bit_{n-1}]
        vals = [1] + [(xv >> b) & 1 for b in range(n_vars)]
        gate_vars = []
        for g in range(K):
            # Left linear form: XOR over j where vals[j]=1 of L_var[g][j] + XOR over h<g of (L_var[g][1+n+h] & gate_vars[h])
            l_terms = [L_var[g][j] for j in range(1 + n_vars) if vals[j]]
            r_terms = [R_var[g][j] for j in range(1 + n_vars) if vals[j]]
            for h in range(g):
                l_terms.append(add_and(L_var[g][1 + n_vars + h], gate_vars[h]))
                r_terms.append(add_and(R_var[g][1 + n_vars + h], gate_vars[h]))
            lv = add_xor_list(l_terms)
            rv = add_xor_list(r_terms)
            gv = add_and(lv, rv)
            gate_vars.append(gv)
        o_terms = [O_var[j] for j in range(1 + n_vars) if vals[j]]
        for h in range(K):
            o_terms.append(add_and(O_var[1 + n_vars + h], gate_vars[h]))
        ov = add_xor_list(o_terms)
        want = care_dict[xv]
        clauses.append([ov] if want else [-ov])

    with Solver(name='cadical153', bootstrap_with=clauses) as s:
        s.conf_budget(max_conflicts)
        res = s.solve_limited()
        if res is None: return "TIMEOUT"
        if not res: return "UNSAT"
        model = set(s.get_model())
        gates = []
        for g in range(K):
            lm = [j for j in range(1 + n_vars + g) if L_var[g][j] in model]
            rm = [j for j in range(1 + n_vars + g) if R_var[g][j] in model]
            gates.append((lm, rm))
        om = [j for j in range(1 + n_vars + K) if O_var[j] in model]
        return ("SAT", gates, om)

for K in (5, 6, 7):
    t0 = time.time()
    r = synth_mc(7, seen, K, max_conflicts=200000)
    print(f"  RECOVER 7-var K={K}: {r if not isinstance(r, tuple) else 'SAT!!'} ({time.time()-t0:.2f}s)", flush=True)
    if isinstance(r, tuple):
        print("    gates:", r[1])
        print("    out:  ", r[2])
        break

# === 2. CHECK A = 6 SPLIT (`L = P[:6]`, 6 low bits!) ===
print("\n=== TEST A = 6 SPLIT (L = P[:6], T = P[6:]) ===", flush=True)
# Note: u = 2*P + C. Bits 1..6 of u are L_new6 = (P[:6] + (C>>1)) & 63.
# Bits 7..19 of u are T_after6 = (u >> 7) & 0x1FFF (13 bits).
# T_before6 = (P >> 6) & 0x1FFF.
# Delta6 = (T_after6 - T_before6) signed = (P[:6] + (C >> 1)) >> 6!
delta6 = ((u >> 7) - (P >> 6))
print(f"  delta6 = (P[:6] + (C>>1)) >> 6: min={delta6.min()}, max={delta6.max()}")
# Check how many folded bits of T_before (z0, z1, ..., z_{k-1} from P[18..]) plus (c0, c1) = delta6 & 3
# uniquely determine delta6 (BOTH before and after LIFT_ADD)!
T_bef7 = (P >> 7) & 0xFFF
s_bef = (T_bef7 >> 11) & 1
for nb in (3, 4, 5):
    # top nb folded bits of P[17..18-nb]: bits 10, 9, ..., 11-nb of T_bef7
    key_b = (delta6 & 3)
    key_a = (delta6 & 3)
    for j in range(nb):
        bit_b = ((T_bef7 >> (10 - j)) & 1) ^ s_bef
        bit_a = ((T_aft >> (10 - j)) & 1) ^ s_aft
        key_b = key_b | (bit_b << (2 + j))
        key_a = key_a | (bit_a << (2 + j))
    # Check collisions
    mp_b = {}
    col_b = 0
    for k, d in zip(key_b, delta6):
        k = int(k); d = int(d)
        if k in mp_b and mp_b[k] != d: col_b += 1
        mp_b[k] = d
    mp_a = {}
    col_a = 0
    for k, d in zip(key_a, delta6):
        k = int(k); d = int(d)
        if k in mp_a and mp_a[k] != d: col_a += 1
        mp_a[k] = d
    agree = sum(1 for k, d in mp_b.items() if k in mp_a and mp_a[k] == d)
    print(f"  A=6 with 2 carry bits + {nb} folded bits: col_before={col_b}, col_after={col_a}, keys_b={len(mp_b)}, agree={agree}/{len(mp_b)}", flush=True)
