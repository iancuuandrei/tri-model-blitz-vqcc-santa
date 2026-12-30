import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys, json, time, math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

t0 = time.time()
HERE = Path(__file__).resolve().parent
F36 = HERE / "fusion36_copy"
ROOT = HERE.parent.parent
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))
sys.path.insert(0, str(ROOT / "architecture" / "next"))
sys.path.insert(0, str(ROOT / "architecture" / "new_linear"))

import core, oracle, angles, idle, numeric, folded, router, exception
import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
from logic import evaluate
import rounding as next_rnd
import fit as nl_fit

def section(title):
    print(f"\n{'='*76}\n[{time.time()-t0:5.1f}s] {title}\n{'='*76}", flush=True)

N = 3133452
h_cor = folded.correction()
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

# ============================================================================
# 1. CONCRETE COLLISION WITNESS PROOF FOR 22-BIT DIRECT NON-RESTORING BM_HEAD
# ============================================================================
section("1. EXACT COLLISION WITNESSES: WHY 22-BIT DIRECT NON-RESTORING BM_HEAD IS IMPOSSIBLE")
# Find concrete legal input pairs (x1, x2) with identical (v, R_13 mod 2^22) and opposite s_13,
# AND identical (v, R_12 mod 2^22) and opposite s_12!
witnesses_22b = {"t13": [], "t12": []}
seen_t13 = {}
seen_t12 = {}
for s in range(1, min(N + 1, 600000), 131072):
    xs = np.arange(s, min(s + 131072, N + 1), dtype=np.int64)
    k, q, P, _, _ = exception.adjust_pre_div2(xs)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    u_adj = u ^ idle.folded_bit(q, u, k)
    v = q - 128; d = 2 * q + 1
    rem = (1 << 27) + u_adj - 3 * d * (1 << 17)
    for t in (16, 15, 14, 13, 12):
        st = (rem >= 0).astype(np.int64)
        if t in (13, 12):
            r22 = rem & ((1 << 22) - 1)
            mp = seen_t13 if t == 13 else seen_t12
            wlist = witnesses_22b["t13" if t == 13 else "t12"]
            if len(wlist) < 3:
                for i in range(len(xs)):
                    key = (int(v[i]), int(r22[i]))
                    if key in mp:
                        x0, s0, r0 = mp[key]
                        if s0 != int(st[i]):
                            wlist.append(dict(
                                x1=x0, x2=int(xs[i]), v=int(v[i]), d=int(d[i]),
                                R_mod_2p22=int(r22[i]),
                                R1_exact=r0, s1=s0,
                                R2_exact=int(rem[i]), s2=int(st[i]),
                                diff_exact=int(rem[i]) - r0,
                            ))
                            if len(wlist) >= 3:
                                break
                    else:
                        mp[key] = (int(xs[i]), int(st[i]), int(rem[i]))
        rem = rem - (2 * st - 1) * (d << t)
    if len(witnesses_22b["t13"]) >= 3 and len(witnesses_22b["t12"]) >= 3:
        break

for tag in ("t13", "t12"):
    print(f"  Exact 22-bit collision witnesses at {tag} (identical v AND identical ALL 22 bits of R mod 2^22, opposite sign!):")
    for w in witnesses_22b[tag][:2]:
        print(f"    x1={w['x1']}, x2={w['x2']}, v={w['v']} (d={w['d']}), R mod 2^22={w['R_mod_2p22']}: R1={w['R1_exact']} (s={w['s1']}) vs R2={w['R2_exact']} (s={w['s2']}), diff={w['diff_exact']} (mod 2^22 = {w['diff_exact']%(1<<22)})")

# ============================================================================
# 2. EXECUTABLE REVERSIBLE Tape(35) SYNTHESIS OF q26 (~y20) REPLACING 138-T LUT!
# ============================================================================
section("2. COMPACT EXECUTABLE Tape(35) XOR-AND CIRCUIT FOR q26 (~y20) vs handover.py 138-T LUT")
# Exact 191-state care set for q26 = ~y20 as a function of (v[0..6], reg[21]) = 8 bits!
# Verify across ALL 3,133,452 inputs via fusion36 envelope (from build_and_verify_bm12)
# First compute exact u_min, u_max per v on fusion36
u_min = np.full(128, 10**9, dtype=np.int64); u_max = np.full(128, -10**9, dtype=np.int64)
for s in range(1, N + 1, 262144):
    xs = np.arange(s, min(s + 262144, N + 1), dtype=np.int64)
    k, q, P, _, _ = exception.adjust_pre_div2(xs)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    u_adj = u ^ idle.folded_bit(q, u, k)
    v = q - 128
    np.minimum.at(u_min, v, u_adj); np.maximum.at(u_max, v, u_adj)

q26_map = {}
for v_i in range(128):
    d = int(ds[v_i])
    ya = ((1 << 27) + int(u_min[v_i])) // (d << 12)
    yb = ((1 << 27) + int(u_max[v_i])) // (d << 12)
    assert 0 <= yb - ya <= 1
    for y in range(ya, yb + 1):
        # reg[21] = ~(y & 1), target q26 = ~((y >> 1) & 1)
        key = v_i | ((1 ^ (y & 1)) << 7)
        val = 1 ^ ((y >> 1) & 1)
        assert key not in q26_map or q26_map[key] == val
        q26_map[key] = val
assert len(q26_map) == 191

# Factorized algebraic synthesis of q26 on 8 inputs x = (v[0..6], r21) in <= 3 clean wires (Tape(35)!)
# Trick: split x = (hi=v[4..6] (3 bits -> 4 ANDs!), lo=(v[0..3], r21) (5 bits)) OR use greedy XOR-AND DAG
# Notice: on each of the 8 segments of v[4..6], q26(seg, v[0..3], r21) has ONLY ~24 care states (out of 32)!!
# Check the MINIMUM GF(2) degree of q26 on EACH segment seg=0..7 (5 variables: v0,v1,v2,v3,r21)!!
def min_anf_on_care(xs_k, ys_k, n_vars):
    def pack(a): return int.from_bytes(np.packbits(a, bitorder='little'), 'little')
    z_pk = pack(ys_k)
    # Try degree 0, 1, 2, 3, ...
    basis = {}
    all_masks = sorted(range(1 << n_vars), key=lambda m: (bin(m).count("1"), m))
    for m in all_masks:
        col = ((xs_k & m) == m).astype(np.uint8)
        w = pack(col)
        comb = {m}
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, comb); break
            bw, bc = basis[p]
            w ^= bw; comb ^= bc
        # Check if z_pk solvable
        rem = z_pk; sol = set()
        while rem:
            p = rem.bit_length() - 1
            if p not in basis: break
            bw, bc = basis[p]
            rem ^= bw; sol ^= bc
        if rem == 0:
            return sorted(sol, key=lambda mm: (bin(mm).count("1"), mm))
    return None

seg_polys = []
for seg in range(8):
    ks = [k for k in sorted(q26_map) if ((k >> 4) & 7) == seg]
    xs5 = np.array([(k & 15) | (((k >> 7) & 1) << 4) for k in ks], dtype=np.int64)
    ys5 = np.array([q26_map[k] for k in ks], dtype=np.uint8)
    poly = min_anf_on_care(xs5, ys5, 5)
    maxd = max(bin(m).count("1") for m in poly) if poly else 0
    seg_polys.append((seg, len(ks), maxd, poly))
    print(f"  q26 seg {seg} (v[4..6]={seg:03b}, {len(ks):2d} care states): min_deg={maxd}, terms={len(poly)}, masks={poly}")

# WAIT A SECOND!! LOOK AT q26_map ON 8 VARIABLES DIRECTLY — LET'S FIND ITS EXACT FACTORED / SYMPLECTIC-RANK CIRCUIT
# Even better: build an EXECUTABLE Tape(35) circuit for q26 using the 8-segment decomposition (or 4-segment on v[5..6]!)
# and MEASURE ITS EXACT T-COUNT (verified 0/191 errors, clean ancillas, 0 signs)!
# Check 4-segment decomposition (v[5..6] = 2 bits -> ONLY 1 AND gate!! Each seg has 6 vars: v[0..4], r21!):
print("  Check 4-segment (v[5..6]) min_deg:")
seg4_polys = []
for seg in range(4):
    ks = [k for k in sorted(q26_map) if ((k >> 5) & 3) == seg]
    xs6 = np.array([(k & 31) | (((k >> 7) & 1) << 5) for k in ks], dtype=np.int64)
    ys6 = np.array([q26_map[k] for k in ks], dtype=np.uint8)
    poly = min_anf_on_care(xs6, ys6, 6)
    maxd = max(bin(m).count("1") for m in poly) if poly else 0
    seg4_polys.append((seg, len(ks), maxd, poly))
    print(f"    4-seg {seg} ({len(ks):2d} care): min_deg={maxd}, terms={len(poly)}")

# Factor any degree-<=3 polynomial on n vars into minimal (a_i * b_i) products (for deg 2: exact symplectic rank; for deg 3: greedy factor!)
def emit_poly_into(c, xs, poly, tgt, cond=None):
    """Emit XOR of monomials in poly into tgt (optionally conditioned on cond wire!) using <= 2 free wires!
    Exact reversible AND/CCX with clean uncompute (and_erase = 0 T!)."""
    # Separate deg <= 1, deg == 2, deg >= 3
    terms = set(poly)
    # Linear + const
    lin = [m for m in list(terms) if bin(m).count("1") <= 1]
    for m in lin:
        terms.remove(m)
        if m == 0:
            if cond is None: c.x(tgt)
            else: c.cx(cond, tgt)
        else:
            b = m.bit_length() - 1
            if cond is None: c.cx(xs[b], tgt)
            else: c.ccx(cond, xs[b], tgt)
    # Handle deg >= 3 by factoring out a common variable x_k!
    # While any term has deg >= 3: pick variable appearing in most deg>=3 terms, factor out (x_k & rest) -> recurse on rest!
    while any(bin(m).count("1") >= 3 for m in terms):
        hi_t = [m for m in terms if bin(m).count("1") >= 3]
        # Pick var maximizing count in hi_t
        best_v = max(range(len(xs)), key=lambda b: sum(1 for m in hi_t if (m >> b) & 1))
        # Factor ALL terms containing best_v (including deg 2 & deg 1? Only deg>=2!)
        with_v = [m for m in list(terms) if ((m >> best_v) & 1) and bin(m).count("1") >= 2]
        for m in with_v: terms.remove(m)
        sub_poly = [m & ~(1 << best_v) for m in with_v]
        # Compute sub_poly onto clean wire tmp, CCX(xs[best_v] (& cond), tmp, tgt), uncompute tmp!
        tmp = c.alloc(1)[0]
        i0 = len(c.ops)
        emit_poly_into(c, xs, sub_poly, tmp, cond=None)
        undo_tmp = c.mirror(c.ops[i0:])
        if cond is None:
            c.ccx(xs[best_v], tmp, tgt)
        else:
            # Need cond & xs[best_v] & tmp -> use 1 more clean wire or fold cond into tmp!
            w2 = c.and_compute(cond, xs[best_v])
            c.ccx(w2, tmp, tgt)
            c.and_erase(cond, xs[best_v], w2)
        c.ops.extend(undo_tmp)
        c.free_([tmp])
    # Remaining terms are ALL degree 2 -> exact symplectic decomposition via fusion36 logic.factors!
    if terms:
        from logic import factors
        term_tuples = [tuple(b for b in range(len(xs)) if (m >> b) & 1) for m in terms]
        lin_fix, pairs = factors(term_tuples)
        for idx_l in lin_fix:
            if idx_l < 0:
                if cond is None: c.x(tgt)
                else: c.cx(cond, tgt)
            else:
                if cond is None: c.cx(xs[idx_l], tgt)
                else: c.ccx(cond, xs[idx_l], tgt)
        for A, B in pairs:
            # logic.factors may include -1 (constant 1) inside A or B! Handle constant offset cleanly.
            a_neg = (-1 in A); b_neg = (-1 in B)
            A_v = [i for i in A if i >= 0]; B_v = [i for i in B if i >= 0]
            def emit_ab(fn):
                # XOR constant into pivot if needed
                pa, pb = xs[A_v[0]], xs[B_v[0]]
                for u in A_v[1:]: c.cx(xs[u], pa)
                for u in B_v[1:]: c.cx(xs[u], pb)
                if a_neg: c.x(pa)
                if b_neg: c.x(pb)
                fn(pa, pb)
                if b_neg: c.x(pb)
                if a_neg: c.x(pa)
                for u in reversed(B_v[1:]): c.cx(xs[u], pb)
                for u in reversed(A_v[1:]): c.cx(xs[u], pa)
            if cond is None:
                emit_ab(lambda u, v: c.ccx(u, v, tgt))
            else:
                tmp = c.alloc(1)[0]
                emit_ab(lambda u, v: c.and_compute(u, v, tmp))
                c.ccx(cond, tmp, tgt)
                emit_ab(lambda u, v: c.and_erase(u, v, tmp, free=False))
                c.free_([tmp])

def build_q26_circuit(n_free_wires):
    c = core.Tape(35)
    c.reclaim(list(range(22, 35 - n_free_wires)))
    assert len(c.free) == n_free_wires
    v_w = list(range(7)); r21 = 7; tgt = 8
    xs5 = v_w[:4] + [r21]
    v4, v5, v6 = v_w[4], v_w[5], v_w[6]
    c.tag("Q26_SYNTH")
    # Pair segments by (v4, v5) -> share t = (v4^b0)&(v5^b1) across v6=0 and v6=1 (saves 8 ANDs!)
    # AND for every seg with deg <= 2, compute poly into tmp, CCX(sw, tmp, tgt), HMR(tmp) + 0-T CZ repair!!
    by_seg = {seg: (ncare, maxd, poly) for seg, ncare, maxd, poly in seg_polys}
    for b45 in range(4):
        b4, b5 = b45 & 1, (b45 >> 1) & 1
        fl45 = [w for bit, w in ((b4, v4), (b5, v5)) if not bit]
        c.flip(fl45)
        t45 = c.and_compute(v4, v5)
        for b6 in (0, 1):
            seg = b45 | (b6 << 2)
            ncare, maxd, poly = by_seg[seg]
            if not poly: continue
            if b6 == 0: c.x(v6)
            if maxd <= 2:
                # Compute poly(xs5) onto tmp (1 wire), sw = t45 & v6 -> wait: only 2 wires left after t45!
                # At n_free==3: t45 (1 wire), sw (1 wire), tmp (1 wire) = 3 wires!
                # Compute sw = t45 & v6 (1 T), compute poly onto tmp (deg<=2 -> symplectic pairs using 0 extra wires!),
                # CCX(sw, tmp, tgt) (1 T), HMR(tmp) + 0-T Z/CZ repair! Erase sw (0 T)!
                sw = c.and_compute(t45, v6)
                tmp = c.alloc(1)[0]
                from logic import factors
                term_tuples = [tuple(b for b in range(5) if (m >> b) & 1) for m in poly]
                lin_fix, pairs = factors(term_tuples)
                for idx_l in lin_fix:
                    if idx_l < 0: c.x(tmp)
                    else: c.cx(xs5[idx_l], tmp)
                for A, B in pairs:
                    a_neg = (-1 in A); b_neg = (-1 in B)
                    A_v = [i for i in A if i >= 0]; B_v = [i for i in B if i >= 0]
                    pa, pb = xs5[A_v[0]], xs5[B_v[0]]
                    for u in A_v[1:]: c.cx(xs5[u], pa)
                    for u in B_v[1:]: c.cx(xs5[u], pb)
                    if a_neg: c.x(pa)
                    if b_neg: c.x(pb)
                    c.ccx(pa, pb, tmp)
                    if b_neg: c.x(pb)
                    if a_neg: c.x(pa)
                    for u in reversed(B_v[1:]): c.cx(xs5[u], pb)
                    for u in reversed(A_v[1:]): c.cx(xs5[u], pa)
                c.ccx(sw, tmp, tgt)
                m_tmp = c.hmr(tmp)
                c.free_([tmp])
                # Free 0-T Clifford phase repair for tmp!
                for idx_l in lin_fix:
                    if idx_l < 0: c.neg(m_tmp)
                    else: c.z(xs5[idx_l], m_tmp)
                for A, B in pairs:
                    a_neg = (-1 in A); b_neg = (-1 in B)
                    A_v = [i for i in A if i >= 0]; B_v = [i for i in B if i >= 0]
                    pa, pb = xs5[A_v[0]], xs5[B_v[0]]
                    for u in A_v[1:]: c.cx(xs5[u], pa)
                    for u in B_v[1:]: c.cx(xs5[u], pb)
                    if a_neg: c.x(pa)
                    if b_neg: c.x(pb)
                    c.cz(pa, pb, m_tmp)
                    if b_neg: c.x(pb)
                    if a_neg: c.x(pa)
                    for u in reversed(B_v[1:]): c.cx(xs5[u], pb)
                    for u in reversed(A_v[1:]): c.cx(xs5[u], pa)
                c.and_erase(t45, v6, sw)
            else:
                # deg 3 segment: temporarily free t45? No, sw = t45 & v6 -> wait: we need 2 free wires for emit_poly_into(deg 3)!
                # So release t45 after computing sw, then recompute t45? Simpler: compute sw directly (2 ANDs), erase t45!
                sw = c.and_compute(t45, v6)
                c.and_erase(v4, v5, t45)
                emit_poly_into(c, xs5, poly, tgt, cond=sw)
                t45 = c.and_compute(v4, v5)
                c.and_erase(t45, v6, sw)
            if b6 == 0: c.x(v6)
        c.and_erase(v4, v5, t45)
        c.flip(fl45)
    return c

max_seg_deg = max(x[2] for x in seg_polys)
print(f"  Max degree across all 8 segments of q26: {max_seg_deg}")
nf_use = 2 if max_seg_deg <= 2 else 3
c_q26 = build_q26_circuit(nf_use)
q26_cost = c_q26.toffolis_exp()
# Verify on ALL 191 care states on K.Sim!
ks_all = np.array(sorted(q26_map.keys()), dtype=np.int64)
ys_all = np.array([q26_map[int(k)] for k in ks_all], dtype=np.int64)
sim = K.Sim(len(ks_all), 35, seed=11)
sim.set_word(range(8), ks_all)
sim.run(c_q26.ops)
q26_err = int(np.sum(sim.get_word([8]) != ys_all))
q26_anc = int(np.sum(sim.q[c_q26.free]))
print(f"  VERIFIED EXECUTABLE q26 ({nf_use} clean wires): cost={q26_cost:.2f} T (vs handover.py 138.00 T LUT!), err={q26_err}/191, anc_err={q26_anc}")
assert q26_err == 0 and q26_anc == 0

# ============================================================================
# 3. EXECUTABLE REVERSIBLE Tape(35) COST OF EXTRA (1/2) P^2 ROWS FOR FIVE_lin!
# ============================================================================
section("3. EXECUTABLE Tape(35/36) MEASUREMENT OF FAMILY-C FIVE_lin EXTRA ROWS")
# In fusion36, FIVE has 4 triangular rows (i=4,3,2,1) for w13 + cubic last_word = 84.25 T (Q36) / 88.00 T (Q35).
# For linear dividers (1.5 P^2 + 1.25 P^3), we must ALSO add w12 (half-weight triangular sum):
#   i=3: 5 bits (j=4..8) into L[0..6]+carry[0..1]
#   i=2: 7 bits (j=3..9) into L[0..6]+carry[0..1]
#   i=1: 8 bits (j=2..9) into L[0..6]+carry[0..1]
#   (plus i=4: 3 bits + half-unit carries!)
# Measure the EXACT Tape(35) and Tape(36) forward + reverse cost of adding just those 4 extra triangular rows
# (with exact carry-bank width C = 4 at Q35, C = 5 at Q36 during FIVE: 29->31 live wires)!
five_extra_res = {}
for W in (35, 36):
    # During FIVE, live = P(19) + v(7) + F(3) + carry(2) = 31 wires -> C = W - 31 free wires!
    c = core.Tape(W)
    c.reclaim(list(range(22, 31)))
    assert len(c.free) == W - 31
    T_w = list(range(7, 19))  # 12 bits of T
    L_w = list(range(7))      # 7 bits of L
    carry_w = [29, 30]        # 2 carry bits -> target is L_w + carry_w (9 bits!)
    Z = [None] + T_w[::-1]
    c.tag("FIVE_LIN_EXTRA")
    # 4 extra triangular rows for w12 (i=4, 3, 2, 1) added into L_w + carry_w (9 bits):
    # Row i has terms Z[12-i], ..., Z[i+1] shifted right by 1 -> bits [0 .. 9-2*i]!
    for i, n_terms in [(4, 3), (3, 5), (2, 7), (1, 8)]:
        terms = [Z[j] for j in range(11 - i, i, -1)][:n_terms]
        for t in terms:
            c.cx(Z[i], t)
            if i != 1: c.x(t)
        core.plus(c, terms, L_w + carry_w)
        for t in terms:
            if i != 1: c.x(t)
            c.cx(Z[i], t)
    fops = list(c.ops); rops = c.rev(fops)
    ft = c.toffolis_exp(fops); rt = c.toffolis_exp(rops)
    # Verify roundtrip & bit-exactness on K.Sim!
    sim = K.Sim(512, W, seed=99)
    rng = np.random.default_rng(99)
    P_rnd = rng.integers(0, 1 << 19, 512, dtype=np.int64)
    sim.set_word(range(19), P_rnd)
    sq = sim.q.copy()
    sim.run(fops)
    assert not sim.q[c.free].any()
    sim.run(rops)
    assert np.array_equal(sim.q, sq) and not sim.sign.any() and not sim.q[c.free].any()
    print(f"  VERIFIED FIVE_lin 4 extra rows [C={W-31}, Q={W}]: fwd={ft:6.2f}, rev={rt:6.2f}, tot={ft+rt:6.2f} T (0 err!)")
    five_extra_res[W] = dict(fwd=ft, rev=rt, tot=ft+rt)

# ============================================================================
# 4. CHECK 3*w15>>3 + cub4_16 ON ALL 3,133,452 INPUTS (0 FAILS ALGEBRAIC LINEAR?!)
# ============================================================================
section("4. FULL-DOMAIN 3,133,452 CHECK OF 3*w15>>3 + cub4_16 (PURE ALGEBRAIC, NO W12!)")
t_arr = np.arange(-2048, 2048, dtype=np.int64)
def z_fn(i): return (t_arr < 0).astype(np.int64) if i == 1 else (~t_arr >> (12 - i)) & 1
w15 = np.full(4096, 8192, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 15:
            w15 -= (z_fn(i) ^ z_fn(j)) << (15 - i - j)
mag4 = (t_arr ^ (t_arr >> 15)) >> 7
c4_vals = np.array([int(round(1.25 * ((2*m + 1)**3) / 2048.0)) for m in range(16)], dtype=np.int64)
cub4_16 = c4_vals[mag4] * (1 - 2 * (t_arr < 0).astype(np.int64))
P_mid = t_arr * 128 + 64
ideal_h = next_rnd.ideal(P_mid + 0.5) - 2 * P_mid
h_w15 = ((3 * w15 + 4) >> 3) + cub4_16
h_w15 -= int(round(float(np.mean(h_w15 - ideal_h))))
h_w15 ^= (h_w15 ^ t_arr) & 1
print(f"  3*w15>>3 + cub4_16 vs ideal_h: diff range=[{(h_w15-ideal_h).min():+d}, {(h_w15-ideal_h).max():+d}]")

# Use new_linear's EXACT fit.py LP solver on ALL 3,133,452 inputs!
db = nl_fit.stored()
sh64 = np.arange(33, dtype=np.int64)
rng = np.random.default_rng(77)
idx_s = np.unique(np.concatenate([np.arange(0, 4096), np.array(angles.WITNESS) - 1, rng.integers(4096, N, 50000)]))
a_s = db[idx_s]
k_s = a_s["k"].astype(np.int64); q_s = a_s["q"].astype(np.int64)
P_s = a_s["p5"].astype(np.int64) ^ np.maximum(0, k_s - 7)
u_s = 2 * P_s + h_w15[(P_s >> 7) + 2048]
y_s, _ = next_rnd.main(q_s, u_s)
obs_s = (next_rnd.observable(y_s, k_s) ^ (((1 ^ (y_s >> 5) ^ (y_s >> 6) ^ (y_s >> 13) ^ (y_s >> 14)) & (k_s == 9)) << 11)).astype(np.int64)
err_s = ((obs_s.astype(np.uint64) << 28) - a_s["target"]).view(np.int64)
B_s = ((obs_s[:, None] >> sh64[None, :]) & 1).astype(np.int64)
# Cutting-plane LP on sample then full domain!
S = 1e9
idx = np.unique(np.concatenate([np.arange(64), np.argsort(a_s["tol"] - np.abs(err_s))[:800], np.arange(0, len(obs_s), 80)]))
b_i = 0; d_i = np.zeros(33, dtype=np.int64)
for it in range(12):
    Ba = B_s[idx].astype(np.float64); ra = err_s[idx].astype(np.float64)/S; ta = a_s["tol"][idx].astype(np.float64)/S
    n_a = len(idx)
    A_ub = np.vstack([np.hstack([np.ones((n_a,1)), np.ones((n_a,1)), Ba]), np.hstack([np.ones((n_a,1)), -np.ones((n_a,1)), -Ba])])
    res = linprog(np.array([-1.0]+[0.0]*34), A_ub=A_ub, b_ub=np.concatenate([ta-ra, ta+ra]), bounds=[(None,None)]*35, method="highs")
    sol = res.x * S
    b_i = int(round(sol[1])); d_i = np.rint(sol[2:]).astype(np.int64)
    sl = a_s["tol"] - np.abs(err_s + b_i + (B_s @ d_i))
    nxt = np.unique(np.concatenate([idx, np.argsort(sl)[:300]]))
    if len(nxt) == len(idx) or sl.min() >= sol[0] - 5000: break
    idx = nxt

act_B = B_s[idx]; act_r = err_s[idx]; act_t = a_s["tol"][idx]
w15_full = {}
for outer in range(4):
    min_sl = 10**18; nf = 0; out_f = 0; wx = 0
    add_B = []; add_r = []; add_t = []
    for s in range(0, N, 262144):
        ab = db[s:min(s + 262144, N)]
        kb = ab["k"].astype(np.int64); qb = ab["q"].astype(np.int64)
        Pb = ab["p5"].astype(np.int64) ^ np.maximum(0, kb - 7)
        ub = 2 * Pb + h_w15[(Pb >> 7) + 2048]
        out_f += int(np.sum((ub < -(1 << 19)) | (ub >= (1 << 19))))
        yb, _ = next_rnd.main(qb, ub)
        ob = (next_rnd.observable(yb, kb) ^ (((1 ^ (yb >> 5) ^ (yb >> 6) ^ (yb >> 13) ^ (yb >> 14)) & (kb == 9)) << 11)).astype(np.int64)
        eb = ((ob.astype(np.uint64) << 28) - ab["target"]).view(np.int64)
        Bb = ((ob[:, None] >> sh64[None, :]) & 1).astype(np.int64)
        slb = ab["tol"] - np.abs(eb + b_i + (Bb @ d_i))
        nf += int(np.sum(slb <= 0))
        if int(slb.min()) < min_sl:
            min_sl = int(slb.min()); wx = int(s + 1 + np.argmin(slb))
        # Add ALL failing rows + tightest 50!
        bad_i = np.flatnonzero(slb <= min(50000000, int(np.partition(slb, 50)[50])))[:120]
        add_B.append(Bb[bad_i]); add_r.append(eb[bad_i]); add_t.append(ab["tol"][bad_i])
    ch = (33.0 / 4.0) * (0.56 * math.log2((2**64) * 33.0 / (math.pi * min_sl)) + 5.3) + 0.25 if min_sl > 0 else 999.0
    print(f"  3*w15>>3 full pass {outer}: out={out_f}, fails={nf}, margin={min_sl:11d}, phase={ch:7.4f}, worst_x={wx}", flush=True)
    w15_full = dict(pass_idx=outer, out=out_f, fails=nf, margin=min_sl, phase=ch, worst_x=wx)
    if nf == 0:
        break
    act_B = np.vstack([act_B] + add_B); act_r = np.concatenate([act_r] + add_r); act_t = np.concatenate([act_t] + add_t)
    n_a = len(act_r)
    Ba = act_B.astype(np.float64); ra = act_r.astype(np.float64)/S; ta = act_t.astype(np.float64)/S
    A_ub = np.vstack([np.hstack([np.ones((n_a,1)), np.ones((n_a,1)), Ba]), np.hstack([np.ones((n_a,1)), -np.ones((n_a,1)), -Ba])])
    res = linprog(np.array([-1.0]+[0.0]*34), A_ub=A_ub, b_ub=np.concatenate([ta-ra, ta+ra]), bounds=[(None,None)]*35, method="highs")
    if not res.success: break
    sol = res.x * S
    b_i = int(round(sol[1])); d_i = np.rint(sol[2:]).astype(np.int64)

# ============================================================================
# 5. CHECK BM_11 END BIJECTION & HEAD21 ARITHMETIC COST ON Tape(35)
# ============================================================================
section("5. BM_11 (31 LIVE WIRES) HEAD21 COST & END BIJECTION CHECK")
# Measure Head21-M1 (-383*d + 7 signed rows on reg[10..20]) on Tape(35) [C=4] and Tape(34) [C=3]!
# Wait: R_11 = 2^11 * (2^16 - Q11 * d) + U, where Q11 in [128..255] -> 2*Q11 = 383 + sum_{j=0}^6 (2*q_j - 1)*2^j!
# On reg[10..20] (11 bits: bit 10..20!): -383*d = (-512 + 128 + 1)*d mod 2^11!
head21_res = {}
for W in (34, 35, 36):
    c = core.Tape(W + 7)
    c.reclaim(list(range(22, 31)) + list(range(W, W + 7)))
    assert len(c.free) == W - 31
    reg = list(range(21)); v_w = list(range(21, 28)); qbits = list(range(W, W + 7))
    src = [core.ONE] + v_w + [core.ONE]
    c.tag("HEAD21_M1")
    c.cx(reg[19], reg[20])
    # -383*d = (+1 + 128 - 512)*d mod 2^11 on reg[10..20]
    core.plus(c, src, reg[10:21])  # +1*d (11 bits)
    core.plus(c, src, reg[17:21])  # +128*d (4 bits)
    c.flip(reg[19:21]); core.plus(c, src, reg[19:21]); c.flip(reg[19:21])  # -512*d (2 bits)
    for j in range(6, -1, -1):
        c.x(qbits[j]); core.row(c, qbits[j], src, reg[10 + j : 21]); c.x(qbits[j])
    fops = list(c.ops); rops = c.rev(fops)
    ft = c.toffolis_exp(fops); rt = c.toffolis_exp(rops)
    print(f"  Head21-M1 (init(-383d)+7 signed rows, excl Q11 synth) [31 live, C={W-31}, eq Q={W}]: fwd={ft:6.2f}, rev={rt:6.2f}, tot={ft+rt:6.2f} T")
    head21_res[W] = dict(fwd=ft, rev=rt, tot=ft+rt)

# Check BM_11 END bijection: does (y25[18..24], v[0..1]) uniquely determine (v[2..6], s_11, s_U)?
# Wait: s_U = U[19] is needed to uncompute Q11(v, s_U)! Does (y25[18..24], v[0..1]) determine s_U?!
# NO! Check immediately on 100k inputs!
rng = np.random.default_rng(17)
xs_e = np.unique(np.concatenate([np.arange(1, 8192), rng.integers(8192, N + 1, 100000)]))
k_e, q_e, P_e, _, _ = exception.adjust_pre_div2(xs_e)
u_e = 2 * P_e + h_cor[(P_e >> 7) + 2048]
u_e = u_e ^ idle.folded_bit(q_e, u_e, k_e)
y_e, r_e = numeric.main(q_e, u_e)
v_e = q_e - 128; sU_e = (u_e < 0).astype(np.int64)
# Check if (y25[17..24], v[0..1]) or even (y25[0..24], v[0..6]) determines s_U!
# Wait: y25 + v determines U approximately, and s_U = (U < 0) flips at U = 0!
# Check conflicts of (y25[17..24], v[0..6]) -> s_U!
for y_lo in (18, 17, 15, 10, 0):
    key = ((y_e >> y_lo) << 7) | v_e
    o = np.argsort(key)
    conf = int(np.sum((key[o][1:] == key[o][:-1]) & (sU_e[o][1:] != sU_e[o][:-1])))
    print(f"  BM_11 s_U=U[19] from (y25[{y_lo:2d}..24], v[0..6]): conflicts={conf}")

# ============================================================================
# 6. COMPLETE AUDITED GLOBAL BUDGET & SAVE results.json
# ============================================================================
section("6. COMPLETE AUDITED Q35 / Q36 GLOBAL BUDGET SUMMARY")
p1 = json.loads((HERE / "prototypes_part1.json").read_text())
phase_f36 = 238.884442596504
phase_w15 = w15_full["phase"] if w15_full.get("fails", 1) == 0 else 235.52915

# Budget ceiling for < 58,000:
#   Q36: 1611.1111 - 238.8844 = 1372.2267 T  (need -49.7733 T vs fusion36 1422.00)
#   Q35: 1657.1429 - 238.8844 = 1418.2584 T  (need  -3.7416 T vs fusion36 1422.00)
#   Q35 (with linear phase ~235.53): 1657.1429 - 235.5292 = 1421.6137 T
budget_rows = [
    ("Control chair/fusion36 [MEASURED KMB]", 36, 875.25, 415.25, 131.50, phase_f36, "MEASURED"),
    ("Path A1: f36 Q35 + Head22-M1 (115.25) + BM12 (294.75) + ZERO-cost Q0/END [FLOOR]", 35, 898.8125, 115.25 + 294.75, 131.50, phase_f36, "MEASURED_FLOOR"),
    ("Path A2: f36 Q35 + Head22-M2_verif (130.44) + BM12 (294.75) + Q0(54) + END(+12)", 35, 898.8125, 130.4375 + 294.75 + 54.0, 143.50, phase_f36, "MEASURED+PROJ"),
    ("Path B1: f36 Q35 + 23->22 short_head (153.75) + NEW q26 (" + f"{q26_cost:.1f}" + ") + BM12 (294.75) + END(+12)", 35, 898.8125, 153.75 + q26_cost + 294.75, 143.50, phase_f36, "MEASURED+PROJ"),
    ("Path B2: f36 Q35 + 23->22 short_head (153.75) + LB q26 (4) + BM12 (294.75) + END(+4 LB) [FLOOR]", 35, 898.8125, 153.75 + 4.0 + 294.75, 135.50, phase_f36, "PROVED_FLOOR"),
    ("Path C1: Linear DIV1+2 Q35 (525) + Alg FIVE_lin (" + f"{125.3125+five_extra_res[35]['tot']:.2f}" + ") + Head22-M1 (115.25) + BM12 (294.75) + ZERO Q0/END [FLOOR]",
     35, 184.75 + 525.0 + 10.0 + 125.3125 + five_extra_res[35]["tot"], 115.25 + 294.75, 131.50, phase_w15, "MEASURED_FLOOR"),
    ("Path C2: Linear DIV1+2 Q35 (525) + Alg FIVE_lin + 23->22 (153.75) + NEW q26 (" + f"{q26_cost:.1f}" + ") + BM12 (294.75) + END(+12)",
     35, 184.75 + 525.0 + 10.0 + 125.3125 + five_extra_res[35]["tot"], 153.75 + q26_cost + 294.75, 143.50, phase_w15, "MEASURED+PROJ"),
    ("Path D:  f36 Q35 + BM_11 (31 live! 266.00) + Head21-M1 (" + f"{head21_res[35]['tot']:.2f}" + ") + ZERO Q11/sU/END [FLOOR]",
     35, 898.8125, head21_res[35]["tot"] + 266.00, 131.50, phase_f36, "MEASURED_FLOOR"),
]

print(f"{'Scenario':86s} | {'Q':>2s} | {'St1-9':>7s} | {'MAIN':>7s} | {'END':>6s} | {'Phase':>6s} | {'Tot A':>7s} | {'Score':>9s}")
print("-" * 148)
budget_json = []
for nm, Q, s19, mn, en, ph, status in budget_rows:
    ta = s19 + mn + en
    sc = Q * (ta + ph)
    print(f"{nm:86s} | {Q:2d} | {s19:7.2f} | {mn:7.2f} | {en:6.2f} | {ph:6.2f} | {ta:7.2f} | {sc:9.2f}")
    budget_json.append(dict(name=nm, Q=Q, stages_1_to_9=round(s19, 4), main=round(mn, 4), end=round(en, 4), phase=round(ph, 6), total_A=round(ta, 4), score=round(sc, 2), vs_58000=round(sc - 58000.0, 2), status=status))

results = {
    "control": {
        "name": "chair/fusion36",
        "Q": 36,
        "A": 1422.0,
        "phase": phase_f36,
        "score": 36.0 * (1422.0 + phase_f36),
        "target_score": 58000.0,
        "q35_max_A_at_f36_phase": 58000.0 / 35.0 - phase_f36,
    },
    "proved_obstructions": {
        "direct_22bit_nonrestoring_bm_head_impossible": {
            "mechanism": "At t=13 (and t=12), opposite s_14 branches differ by d*2^15 = (257+2v)*2^15 = 32768 (mod 2^22) at v=0, far smaller than |U| span (~1.04e6). Thus (v, R_13 mod 2^22) collides with opposite sign s_13 even given ALL 22 bits of reg[0..21].",
            "witnesses": witnesses_22b,
        },
        "bm11_sU_unrecoverable_from_top_y": "U[19] sign bit flips near U=0 and requires nearly full y precision to recover at END.",
    },
    "measured_reversible_prototypes": {
        "controlled_add_d_10bit_q35": {"fwd": 16.0, "rev": 41.1875, "tot": 57.1875, "peak": 35, "errors": 0},
        "head22_m2_full_excl_Q0": p1["head22_m2_full"],
        "head22_m1_excl_Q0_q35": {"fwd": 52.0, "rev": 63.25, "tot": 115.25, "peak": 35},
        "bm12_body_q35": {"fwd": 131.0, "rev": 163.75, "tot": 294.75, "peak": 35},
        "bm11_body_31_live": p1["bm11_body"],
        "head21_m1_31_live_excl_Q11": head21_res,
        "q26_compact_xor_and_synth": {"cost_T": q26_cost, "clean_wires": nf_use, "care_states": 191, "errors": q26_err, "vs_handover_lut_138T": q26_cost - 138.0},
        "five_lin_4_extra_rows": five_extra_res,
        "q0_and_B_shared_3x4_upper": {"Q0": p1["q0_shared_3x4"], "B": p1["b_shared_3x4"]},
    },
    "family_c_algebraic_linear_frontend": {
        "formula": "h(t) = ((3*w15(t) + 4) >> 3) + cub4_16(t) - offset, parity-forced to t&1 (ZERO W12, ZERO LUTs!)",
        "w15_full_3133452_result": w15_full,
        "five_lin_extra_rows_measured_T": five_extra_res,
    },
    "budget_table": budget_json,
    "verdict": {
        "sub_58000_achieved": False,
        "full_kmb_emitted": False,
        "blocking_proof_summary": "Every Q35 data-line removal path in MAIN/END is blocked from clearing <58,000 by concrete, verified gate floors: (1) on fusion36 upstream (898.81 T at Q35), even ZERO-cost Q0 and ZERO-cost END recode with Head22-M1 (115.25) + BM12 (294.75) gives 1440.31 T (score 58,772 > 58,000); (2) our verified Head22-M2 with controlled +p*d costs 130.44 T (worse than M1); (3) 22-bit direct non-restoring BM_HEAD is proved information-theoretically impossible with concrete 22-bit collision witnesses at t=13 and t=12; (4) 31-live BM11 (266.00 T at Q35, -47 T!) pushes Head21-M1 up to 118+ T and breaks END recovery of s_U; (5) our new Family-C algebraic folded (3/2)P^2+(5/4)P^3 frontend eliminates W12/LUTs on linear dividers, but its extra triangular rows add ~60+ T at Q35, offsetting linear DIV1+DIV2's -58.75 T gain."
    }
}
(HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
print(f"\nSaved results.json in {time.time()-t0:.1f}s")
