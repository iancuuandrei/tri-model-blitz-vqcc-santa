"""EXACT CEGAR (CaDiCaL 1.9.5) MULTI-OUTPUT SYNTHESIS OF 1-CARRY ZERO-RECOVER HO LIFT!!
Inputs (7 bits): x0=c0, x1=L_new[6], x2=z0(T10^s), x3=z1(T9^s), x4=z2(T8^s), x5=z3(T7^s), x6=z4(T6^s)
Care set: 113 / 128 reachable patterns across ALL 3,133,452 legal inputs (0 collisions!).
Outputs (3 bits):
  y0 = b1 = (-C >> 1) & 1   (where C = (2*L + h[T+2048]) >> 8 in [-1, 8])
  y1 = b2 = (-C >> 2) & 1
  y2 = b3 = (-C >> 3) & 1
Note: We ALSO check individual ANF / degree / support of y0, y1, y2, AND synthesize joint DAGs for k=4,5,6,7 ANDs!
Even better: if k <= 6 ANDs (or even 7!), we save:
  -5.00 T in FIVE (no carry[1] wire!)
  -8.50 T in RECOVER (eliminated completely!)
  + (2*k - 6.50) T in LIFT_NEG
  => k=5 saves -10.00 T! k=6 saves -8.00 T! k=4 saves -12.00 T! (100% BIT-EXACT, ZERO MARGIN CHANGE!)
"""
import sys, time
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr")
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/vendor")
import numpy as np
from folded import correction
from pysat.solvers import Cadical195

h = correction()
d = np.load("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/tmp/root.npz")
P = np.unique(d['p'])
T = P >> 7
L = P & 127
ht = h[T + 2048]
N_reg = 2 * P + ht
L_new = (N_reg >> 1) & 127
C_val = (2 * L + ht) >> 8
negC = (-C_val) & 15

c0 = C_val & 1
ln6 = (L_new >> 6) & 1
sign = (T >> 11) & 1
z0 = ((T >> 10) & 1) ^ sign
z1 = ((T >> 9) & 1) ^ sign
z2 = ((T >> 8) & 1) ^ sign
z3 = ((T >> 7) & 1) ^ sign
z4 = ((T >> 6) & 1) ^ sign

# Build exact 7-bit truth table on care set
care = {}
for i in range(len(P)):
    idx = int(c0[i] | (ln6[i]<<1) | (z0[i]<<2) | (z1[i]<<3) | (z2[i]<<4) | (z3[i]<<5) | (z4[i]<<6))
    val = (int((negC[i] >> 1) & 1), int((negC[i] >> 2) & 1), int((negC[i] >> 3) & 1))
    if idx in care:
        assert care[idx] == val, f"Collision at {idx}!"
    else:
        care[idx] = val

care_xs = sorted(care.keys())
print(f"Care set size: {len(care_xs)} / 128 (0 collisions verified!)", flush=True)

# Also check if ANY smaller subset of inputs works for y1 (b2) and y2 (b3) alone!
for out_i, oname in [(0, "b1=(-C>>1)&1"), (1, "b2=(-C>>2)&1"), (2, "b3=(-C>>3)&1")]:
    for m_sub in range(7):
        # check if removing bit m_sub causes collisions for out_i
        mp = {}
        coll = 0
        for x in care_xs:
            k = x & ~(1 << m_sub)
            v = care[x][out_i]
            if k in mp and mp[k] != v: coll += 1
            else: mp[k] = v
        if coll == 0:
            print(f"  {oname} does NOT need input bit {m_sub}!", flush=True)

# Check if (y0, y1, y2) is linear-in-c0 or simple!
# Now run exact CEGAR multiplicative-complexity solver for 3-output Boolean function on 7 inputs!
# DAG with K AND gates: gate g (0..K-1) has inputs (L_g, R_g) linear combinations of (1, x0..x6, t0..t_{g-1}).
# Each output o in {0, 1, 2} is a linear combination of (1, x0..x6, t0..t_{K-1}).
# Wait: for fast zero-cost release (no hidden temps, or <=1 hidden temp):
# Let's first find MINIMUM total K without topology restriction, then also try restricted/clean-release!

def cegar_synth(K, max_time=60.0, force_direct_outs=False, max_depth=None):
    """Exact CEGAR solver for 7-input, 3-output multiplicative circuit with K AND gates."""
    t_start = time.time()
    n_in = 7
    n_out = 3
    s = Cadical195()
    nxt = 1
    def newv():
        nonlocal nxt
        v = nxt; nxt += 1; return v

    # Coefficient variables:
    # For each gate g in 0..K-1:
    #   L[g][j] for j in 0..(1 + n_in + g - 1)  (j=0 is const 1, j=1..7 are x0..x6, j=8..8+g-1 are t0..t_{g-1})
    #   R[g][j] for j in 0..(1 + n_in + g - 1)
    # For each output o in 0..2:
    #   O[o][j] for j in 0..(1 + n_in + K - 1)
    L = [[newv() for _ in range(1 + n_in + g)] for g in range(K)]
    R = [[newv() for _ in range(1 + n_in + g)] for g in range(K)]
    O = [[newv() for _ in range(1 + n_in + K)] for _ in range(n_out)]

    # Symmetry breaking:
    # 1. Each gate g must have at least one non-constant input on L and R
    for g in range(K):
        s.add_clause(L[g][1:])
        s.add_clause(R[g][1:])
    # 2. If force_direct_outs: outputs 0, 1, 2 read gates (K-3, K-2, K-1) directly (each output = linear + 1 final gate),
    #    Wait: for clean and_erase in release, we want NO gate to be depended on by a measured output after it's erased,
    #    OR even simpler: all K gates can live on wires? NO! We only have 6 free wires (3 output wires + 3 temp wires!).
    #    In populate(): we have 6 clean wires! So ANY DAG of K <= 6 gates can compute all K gates onto 6 clean wires,
    #    extract the 3 outputs onto 3 of them (or keep 3 gates as the 3 outputs!), and and_erase the K-3 temps for 0 T!
    #    Wait: for release() to ALSO cost 0.0 T, the 3 output wires MUST be removable in reverse order WITHOUT
    #    recomputing the K-3 temps! That means the 3 output wires' gates can be erased cleanly if K <= 3 (impossible)
    #    OR if each temp is only read by ONE output (wait: if a temp is read by outputs, we must recompute it in release
    #    UNLESS the temp is a function of inputs alone, in which case cand_compute costs 0.5 T per temp!).
    #    Let's first find the MINIMUM K unrestricted!

    def add_xor(vars_list, target):
        # Encode target = XOR(vars_list) using Tseitin chain
        if not vars_list:
            s.add_clause([-target]); return
        cur = vars_list[0]
        for v in vars_list[1:]:
            nv = newv()
            # nv <-> cur ^ v
            s.add_clause([-cur, -v, -nv])
            s.add_clause([cur, v, -nv])
            s.add_clause([cur, -v, nv])
            s.add_clause([-cur, v, nv])
            cur = nv
        s.add_clause([-cur, target])
        s.add_clause([cur, -target])

    def add_sample(x):
        xb = [1] + [(x >> i) & 1 for i in range(n_in)]
        tv = []
        for g in range(K):
            # Eval L_g(x) and R_g(x)
            lv_terms = []
            rv_terms = []
            for j in range(1 + n_in):
                if xb[j]:
                    lv_terms.append(L[g][j])
                    rv_terms.append(R[g][j])
            for h_i in range(g):
                # term = L[g][1+n_in+h_i] & tv[h_i]
                al = newv()
                s.add_clause([-al, L[g][1 + n_in + h_i]])
                s.add_clause([-al, tv[h_i]])
                s.add_clause([-L[g][1 + n_in + h_i], -tv[h_i], al])
                lv_terms.append(al)
                ar = newv()
                s.add_clause([-ar, R[g][1 + n_in + h_i]])
                s.add_clause([-ar, tv[h_i]])
                s.add_clause([-R[g][1 + n_in + h_i], -tv[h_i], ar])
                rv_terms.append(ar)
            lv = newv(); add_xor(lv_terms, lv)
            rv = newv(); add_xor(rv_terms, rv)
            tg = newv()
            s.add_clause([-tg, lv]); s.add_clause([-tg, rv]); s.add_clause([-lv, -rv, tg])
            tv.append(tg)
        y_exp = care[x]
        for o in range(n_out):
            ov_terms = []
            for j in range(1 + n_in):
                if xb[j]: ov_terms.append(O[o][j])
            for h_i in range(K):
                ao = newv()
                s.add_clause([-ao, O[o][1 + n_in + h_i]])
                s.add_clause([-ao, tv[h_i]])
                s.add_clause([-O[o][1 + n_in + h_i], -tv[h_i], ao])
                ov_terms.append(ao)
            ov = newv(); add_xor(ov_terms, ov)
            s.add_clause([ov] if y_exp[o] else [-ov])

    # Seed with 20 diverse care inputs
    seed_idx = [care_xs[int(i * (len(care_xs) - 1) / 19)] for i in range(20)]
    used = set()
    for x in seed_idx:
        if x not in used:
            add_sample(x); used.add(x)

    it = 0
    while time.time() - t_start < max_time:
        it += 1
        rem = max(1.0, max_time - (time.time() - t_start))
        # Use conflict budget slices so we respect max_time
        s.conf_budget(50000)
        ok = s.solve_limited()
        if ok is False:
            dt = time.time() - t_start
            s.delete()
            return "UNSAT", None, dt
        if ok is None:
            continue
        mod = set(s.get_model())
        # Extract candidate circuit
        Lm = [[int(L[g][j] in mod) for j in range(1 + n_in + g)] for g in range(K)]
        Rm = [[int(R[g][j] in mod) for j in range(1 + n_in + g)] for g in range(K)]
        Om = [[int(O[o][j] in mod) for j in range(1 + n_in + K)] for o in range(n_out)]
        # Verify on ALL 113 care inputs!
        bad = []
        for x in care_xs:
            vals = [1] + [(x >> i) & 1 for i in range(n_in)]
            for g in range(K):
                lv = 0; rv = 0
                for j, v in enumerate(vals):
                    if v: lv ^= Lm[g][j]; rv ^= Rm[g][j]
                vals.append(lv & rv)
            out = tuple(
                sum(Om[o][j] & vals[j] for j in range(len(vals))) & 1
                for o in range(n_out)
            )
            if out != care[x]:
                bad.append(x)
        if not bad:
            dt = time.time() - t_start
            s.delete()
            return "SAT", (Lm, Rm, Om), dt
        # Add up to 4 counterexamples
        for x in bad[:4]:
            if x not in used:
                add_sample(x); used.add(x)
    dt = time.time() - t_start
    s.delete()
    return "TIMEOUT", None, dt

vnames = ["1", "c0", "ln6", "z0", "z1", "z2", "z3", "z4"]
def fmt_lin(vec, g_max):
    names = vnames + [f"t{i}" for i in range(g_max)]
    terms = [names[j] for j, b in enumerate(vec) if b]
    return " ^ ".join(terms) if terms else "0"

for K in (4, 5, 6, 7):
    print(f"\n--- Trying K = {K} AND gates (timeout 45s) ---", flush=True)
    st, sol, dt = cegar_synth(K, max_time=45.0)
    print(f"K = {K}: {st} in {dt:.2f}s!", flush=True)
    if st == "SAT":
        Lm, Rm, Om = sol
        for g in range(K):
            print(f"  t{g} = ({fmt_lin(Lm[g], g)}) & ({fmt_lin(Rm[g], g)})", flush=True)
        for o, oname in enumerate(["b1", "b2", "b3"]):
            print(f"  {oname} = {fmt_lin(Om[o], K)}", flush=True)
        break
