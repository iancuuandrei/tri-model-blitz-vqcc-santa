"""Test TWO high-leverage HO optimizations:
1. Exact PySAT multiplicative complexity of Q(a, b, t5, s, y, c1) -> (m2, m3, m4, m6) for merged (last_word + row 4)!
   Also check exact MC of the 5-bit vector (m1, m2, m3, m4, m6) and 4-bit (m2, m3, m4, m6) where m6 is degree 6!
2. Check exact cost of EVERY permutation of {c4_w, ma_w, mb_w, mabz_w} across the 5 rows of FIVE!
   (Wait: in work_cr, c4_w [2 wires] is on row 4 [n=8, C=4 -> 15.0 T], ma_w [1 wire] on row 3 [n=8, C=5 -> 14.5 T],
    mb_w [1 wire] on row 2 [overflow n=9, C=4->5 -> 16.0 T], mabz_w [1 wire] on row 1 [n=9, C=4 -> 17.5 T]!
    Check if putting c4_w on row 2 [overflow!] or reordering rows 4,3,2,1 saves 0.5-1.5 T immediately!)
"""
import sys, time
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr")
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/vendor")
from pysat.solvers import Solver
import invsqrt_fc_narrow as NW
from core import Tape, plus
from folded import overflow

# === PART 1: EXACT ROW-SCHEDULE COST CHECK FOR FIVE ===
print("=== PART 1: EXACT COST OF FIVE ADDER ROWS vs FREE WIRES ===")
for kind, n, cin_wires in [
    ("overflow", 8, 4),  # last_word (7 free - c0 - 4 temps = 2 -> C_rev=3)
    ("overflow", 8, 3),  # 3 temps
    ("overflow", 8, 2),  # 2 temps
    ("overflow", 8, 1),  # 1 temp
    ("plus",     8, 2),  # row 4 with c4_w (g_w, c4_w -> C=4)
    ("plus",     8, 1),  # row 3/4 with 1 wire -> C=5
    ("overflow", 9, 2),  # row 2 with c4_w (7 - c0 - c1 - 2 = 3 -> C_rev=4)
    ("overflow", 9, 1),  # row 2 with 1 wire (7 - c0 - c1 - 1 = 4 -> C_rev=5)
    ("plus",     9, 2),  # row 1 with c4_w (7 - c0 - c1 - 2 = 3 -> C=3)
    ("plus",     9, 1),  # row 1 with 1 wire (7 - c0 - c1 - 1 = 4 -> C=4)
]:
    t = Tape(36); t.tag("T")
    P = list(range(19))
    t.alloc(7)  # 7 free wires left (like HO entry)
    carry = t.alloc(1 if n == 8 else 2)
    temps = t.alloc(cin_wires)
    src = P[7:7+n-1]
    s0 = len(t.ops)
    if kind == "overflow":
        overflow(t, src, P[:7] + carry, P[18])
    else:
        plus(t, src, P[:7] + carry, P[18])
    ops = t.ops[s0:]
    fwd = t.toffolis_exp(ops)
    rev = t.toffolis_exp(t.rev(ops))
    print(f"  {kind:8s} n={n} held={cin_wires} (C_fwd={len(t.free)}): fwd={fwd:5.2f}, rev={rev:5.2f}, tot={fwd+rev:5.2f}")

# === PART 2: EXACT PySAT FOR Q(a, b, t5, s, y, c1) -> (m2, m3, m4, m6) ===
print("\n=== PART 2: PySAT FOR Q(a, b, t5, s, y, c1) -> (m2, m3, m4, m6) ===", flush=True)
care = [{}, {}, {}, {}]  # m2, m3, m4, m6
for m in range(64):
    a = (m >> 0) & 1; b = (m >> 1) & 1; t5 = (m >> 2) & 1
    s = (m >> 3) & 1; y = (m >> 4) & 1; c1 = (m >> 5) & 1
    t7 = 1 ^ a ^ t5; t6 = 1 ^ b ^ t5
    H = 20 + c1 + y + b + t7 + 2 * ((1 ^ s) + t6) + 4 * t5
    Q = H >> 1  # in 10..16
    care[0][m] = (Q >> 0) & 1
    care[1][m] = (Q >> 1) & 1
    care[2][m] = (Q >> 2) & 1
    care[3][m] = (Q >> 4) & 1

# Note: m6 has degree 6 (a*b*t5*(~s)*y*c1), so at least 5 ANDs are needed just to reach degree 6!
# Check K = 5 and K = 6 ANDs!
def synth_multi(n_vars, care_list, K, max_conflicts=200000):
    xs = list(range(1 << n_vars))
    n_out = len(care_list)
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
        for v in vs[1:]: cur = add_xor2(cur, v)
        return cur
    L_var = [[new_var() for _ in range(1 + n_vars + g)] for g in range(K)]
    R_var = [[new_var() for _ in range(1 + n_vars + g)] for g in range(K)]
    O_var = [[new_var() for _ in range(1 + n_vars + K)] for _ in range(n_out)]
    for xv in xs:
        vals = [1] + [(xv >> b) & 1 for b in range(n_vars)]
        gvars = []
        for g in range(K):
            lt = [L_var[g][j] for j in range(1 + n_vars) if vals[j]]
            rt = [R_var[g][j] for j in range(1 + n_vars) if vals[j]]
            for h in range(g):
                lt.append(add_and(L_var[g][1 + n_vars + h], gvars[h]))
                rt.append(add_and(R_var[g][1 + n_vars + h], gvars[h]))
            gvars.append(add_and(add_xor_list(lt), add_xor_list(rt)))
        for oi in range(n_out):
            ot = [O_var[oi][j] for j in range(1 + n_vars) if vals[j]]
            for h in range(K):
                ot.append(add_and(O_var[oi][1 + n_vars + h], gvars[h]))
            ov = add_xor_list(ot)
            clauses.append([ov] if care_list[oi][xv] else [-ov])
    with Solver(name='cadical153', bootstrap_with=clauses) as s:
        s.conf_budget(max_conflicts)
        res = s.solve_limited()
        if res is None: return "TIMEOUT"
        if not res: return "UNSAT"
        model = set(s.get_model())
        gates = [([j for j in range(1 + n_vars + g) if L_var[g][j] in model],
                  [j for j in range(1 + n_vars + g) if R_var[g][j] in model]) for g in range(K)]
        outs = [[j for j in range(1 + n_vars + K) if O_var[oi][j] in model] for oi in range(n_out)]
        return ("SAT", gates, outs)

for K in (5, 6):
    t0 = time.time()
    r = synth_multi(6, care, K, max_conflicts=250000)
    print(f"  Q (m2,m3,m4,m6) K={K}: {r if not isinstance(r, tuple) else 'SAT!!'} ({time.time()-t0:.2f}s)", flush=True)
    if isinstance(r, tuple):
        print("    gates:", r[1])
        print("    outs: ", r[2])
        break
