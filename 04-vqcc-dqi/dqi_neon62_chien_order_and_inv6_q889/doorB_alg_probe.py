#!/usr/bin/env python3
"""
Door B1: Exact Algebraic & SAT Exploration of Non-Norm / Cubic-Tower / Addition-Chain
GF(64) Inversion (x -> x^62) and 12-Wire Deferred-Debt Pebbling!
"""
import time, json, itertools
from pysat.solvers import Cadical195

# GF(64) with standard kickmix modulus: check what km.GF2Field(6) uses!
# Wait: GF(64) is unique up to linear isomorphism, so MC is invariant to modulus!
# Let's use x^6 + x + 1 (0x43, primitive poly for GF(64)).
MOD6 = 0x43
EXP6 = [0] * 126
LOG6 = [-1] * 64
_v = 1
for _i in range(63):
    EXP6[_i] = _v
    LOG6[_v] = _i
    _v <<= 1
    if _v & 64:
        _v ^= MOD6
EXP6[63:] = EXP6[:63]

def mul6(a, b):
    return EXP6[LOG6[a] + LOG6[b]] if (a and b) else 0

def pow6(a, e):
    if a == 0:
        return 0
    return EXP6[(LOG6[a] * e) % 63]

def inv6(a):
    return pow6(a, 62)

# Verify field
assert all(mul6(x, inv6(x)) == 1 for x in range(1, 64))

def truth_tables(fn, n_out=6):
    tt = [0] * n_out
    for x in range(64):
        y = fn(x)
        for k in range(n_out):
            if (y >> k) & 1:
                tt[k] |= 1 << x
    return tt

def gf2_rank(vecs):
    bas = []
    for v in vecs:
        x = v
        for b in bas:
            if (x ^ b) < x:
                x ^= b
        if x:
            bas.append(x)
            bas.sort(reverse=True)
    return len(bas), bas

def anf_degree(tt):
    # Mobius transform on 64-bit truth table
    a = [(tt >> i) & 1 for i in range(64)]
    for b in range(6):
        step = 1 << b
        for i in range(64):
            if i & step:
                a[i] ^= a[i ^ step]
    deg = 0
    for i in range(64):
        if a[i]:
            deg = max(deg, i.bit_count())
    return deg, sum(a)

def solve_mc_sat(name, target_tts, M, depth_limit=None, extra_inputs=None, conflict_budget=500000, allow_const=True):
    """
    Exact CaDiCaL SAT check: can target_tts (list of 64-bit truth tables on 6 inputs)
    be computed using M AND gates (arbitrary depth, or depth_limit) starting from
    6 inputs (plus optional extra_inputs truth tables)?
    Note: For quadratic/depth-1, depth_limit=1 is super fast; depth_limit=None is unrestricted depth!
    """
    t0 = time.time()
    n_in = 6
    base_tts = []
    for j in range(6):
        tt = 0
        for x in range(64):
            if (x >> j) & 1:
                tt |= 1 << x
        base_tts.append(tt)
    if extra_inputs:
        base_tts.extend(extra_inputs)
    K0 = len(base_tts)
    n_out = len(target_tts)

    # Check if constant term matters (all functions vanish at x=0 -> allow_const only needed if f(0)=1 or intermediate offsets!)
    # Actually, allowing constant 1 in AND inputs can help for depth>=2 (e.g. (1+a)(1+b) = 1+a+b+ab,
    # wait: by Quotient-Dimension Lemma, constant offsets in AND inputs ONLY add linear forms of earlier gates,
    # which are ALREADY in span(1, base, g_{<i})! So constant offsets in AND inputs are WLOG ZERO at EVERY depth!!
    # Let's double check: (c0 ^ L) & (d0 ^ R) = c0*d0 ^ d0*L ^ c0*R ^ (L & R).
    # Since L, R are in span(base, g_{<i}), c0*d0 ^ d0*L ^ c0*R is ALREADY in span(1, base, g_{<i})!
    # Therefore c0 = d0 = 0 is 100% WLOG for ALL depths! Only output may need constant 1 if f(0)=1!)
    need_const_out = any((tt & 1) for tt in target_tts)

    vc = 0
    def nv():
        nonlocal vc
        vc += 1
        return vc
    cl = []
    def x2(a, b, o):
        cl.extend([[-a, -b, -o], [a, b, -o], [a, -b, o], [-a, b, o]])
    def a2(a, b, o):
        cl.extend([[-o, a], [-o, b], [-a, -b, o]])

    # Gate input masks: av[i][j] for j in 0..K0+i-1 (if depth_limit==1, only j < K0!)
    av = []
    bv = []
    for i in range(M):
        lim = K0 if depth_limit == 1 else (K0 + i)
        av.append([nv() for _ in range(lim)])
        bv.append([nv() for _ in range(lim)])
    uv = [[nv() for _ in range(K0 + M)] for _ in range(n_out)]

    # Symmetry breaking: for depth 1, lexicographic order? Keep simple for small M.
    # Evaluate on all 63 nonzero inputs x = 1..63 (x=0 always gives 0 for all gates since c0=d0=0!)
    for x in range(1, 64):
        bvals = [(tt >> x) & 1 for tt in base_tts]
        gt = []
        for i in range(M):
            lim = K0 if depth_limit == 1 else (K0 + i)
            lt = [av[i][j] for j in range(K0) if bvals[j]]
            rt = [bv[i][j] for j in range(K0) if bvals[j]]
            for k in range(K0, lim):
                la = nv(); a2(av[i][k], gt[k - K0], la); lt.append(la)
                rb = nv(); a2(bv[i][k], gt[k - K0], rb); rt.append(rb)
            if not lt:
                lv = None
            else:
                cur = lt[0]
                for nx in lt[1:]:
                    o = nv(); x2(cur, nx, o); cur = o
                lv = cur
            if not rt:
                rv = None
            else:
                cur = rt[0]
                for nx in rt[1:]:
                    o = nv(); x2(cur, nx, o); cur = o
                rv = cur
            gv = nv()
            if lv is None or rv is None:
                cl.append([-gv])
            else:
                a2(lv, rv, gv)
            gt.append(gv)
        for o in range(n_out):
            ot = [uv[o][j] for j in range(K0) if bvals[j]]
            for k in range(M):
                ug = nv(); a2(uv[o][K0 + k], gt[k], ug); ot.append(ug)
            tgt = ((target_tts[o] >> x) & 1) ^ (target_tts[o] & 1)
            if not ot:
                if tgt:
                    cl.append([]) # unsat
            elif len(ot) == 1:
                cl.append([ot[0] if tgt else -ot[0]])
            else:
                cur = ot[0]
                for nx in ot[1:-1]:
                    oo = nv(); x2(cur, nx, oo); cur = oo
                last = ot[-1]
                if tgt:
                    cl.extend([[cur, last], [-cur, -last]])
                else:
                    cl.extend([[cur, -last], [-cur, last]])

    s = Cadical195(bootstrap_with=cl)
    s.conf_budget(conflict_budget)
    status = s.solve_limited()
    dt = time.time() - t0
    gates = None
    outs = None
    if status is True:
        mod = set(s.get_model())
        gates = []
        for i in range(M):
            lm = sum((1 << j) for j, v in enumerate(av[i]) if v in mod)
            rm = sum((1 << j) for j, v in enumerate(bv[i]) if v in mod)
            gates.append((lm, rm))
        outs = [sum((1 << j) for j, v in enumerate(uv[o]) if v in mod) for o in range(n_out)]
        # Independently verify on all 64 inputs!
        for x in range(64):
            w = [((tt >> x) & 1) for tt in base_tts]
            for lm, rm in gates:
                lv = sum(w[j] for j in range(len(w)) if (lm >> j) & 1) & 1
                rv = sum(w[j] for j in range(len(w)) if (rm >> j) & 1) & 1
                w.append(lv & rv)
            for o in range(n_out):
                val = (sum(w[j] for j in range(len(w)) if (outs[o] >> j) & 1) & 1) ^ (target_tts[o] & 1)
                assert val == ((target_tts[o] >> x) & 1), "Verification mismatch!"
    s.delete()
    st_str = "SAT" if status is True else ("UNSAT" if status is False else "BUDGET")
    print(f"  [{name}] M={M} depth={depth_limit} K0={K0} -> {st_str} ({dt:.2f}s)", flush=True)
    return status, gates, outs

print("=== PART 1: EXACT ANF & SUBFIELD STRUCTURE OF GF(64) POWER MAPS ===")
for name, exp in [
    ("x^3 (quad)", 3),
    ("x^5 (quad, GF4^3 step1)", 5),
    ("x^9 (N3 in GF(8), 3 bits)", 9),
    ("x^21 (N2 in GF(4), 2 bits)", 21),
    ("x^15 (deg-4)", 15),
    ("x^20 = (x^5)^4 (quad)", 20),
    ("x^31 (deg-5)", 31),
    ("x^62 = inv6 (deg-5)", 62),
]:
    tts = truth_tables(lambda x, e=exp: pow6(x, e))
    rk, bas = gf2_rank(tts)
    degs = [anf_degree(t)[0] for t in bas]
    print(f"  {name:28s}: out_dim={rk}, ANF degrees={degs}")

print("\n=== PART 2: EXACT MC OF QUADRATIC POWER MAPS (x^3, x^5, x^9) ===")
for name, exp, m_range in [
    ("x^9 (N3 in GF(8))", 9, [4, 5, 6]),
    ("x^3 (GF(64))", 3, [5, 6, 7, 8, 9]),
    ("x^5 (GF(64))", 5, [5, 6, 7, 8, 9]),
]:
    tts = truth_tables(lambda x, e=exp: pow6(x, e))
    _, bas = gf2_rank(tts)
    for m in m_range:
        st, g, o = solve_mc_sat(name, bas, m, depth_limit=1, conflict_budget=400000)
        if st is True:
            break

print("\n=== PART 3: GF(4)^3 CUBIC NORM TOWER — EXACT MC OF EACH STAGE! ===")
# Stage 1: u = x^5 (quadratic! Let's get its minimal circuit AND also check x^21 directly!)
tts_x5 = truth_tables(lambda x: pow6(x, 5))
_, bas_x5 = gf2_rank(tts_x5)
tts_x21 = truth_tables(lambda x: pow6(x, 21))
_, bas_x21 = gf2_rank(tts_x21)
assert len(bas_x21) == 2

# Check MC of N2(x) = x^21 directly from x (arbitrary depth!)
for m in [3, 4, 5, 6]:
    st, g, o = solve_mc_sat("N2=x^21 direct from x", bas_x21, m, depth_limit=None, conflict_budget=300000)
    if st is True:
        break

# Check MC of N2(x) = x^21 GIVEN x AND x^5! (depth-1 on 12 signals!)
for m in [1, 2, 3, 4]:
    st, g, o = solve_mc_sat("N2=x^21 from (x, x^5)", bas_x21, m, depth_limit=1, extra_inputs=tts_x5, conflict_budget=300000)
    if st is True:
        break

# Check MC of inv6 GIVEN x, x^5, AND x^21! (depth-1 on 14 signals!)
tts_inv6 = truth_tables(inv6)
for m in [5, 6, 7, 8, 9]:
    st, g, o = solve_mc_sat("inv6 from (x, x^5, x^21) d=1", tts_inv6, m, depth_limit=1, extra_inputs=tts_x5 + bas_x21, conflict_budget=500000)
    if st is True:
        break

print("\n=== PART 4: x^3 -> x^9 (N3) CHAIN! ===")
tts_x3 = truth_tables(lambda x: pow6(x, 3))
tts_x9 = truth_tables(lambda x: pow6(x, 9))
_, bas_x9 = gf2_rank(tts_x9)
for m in [1, 2, 3]:
    st, g, o = solve_mc_sat("N3=x^9 from (x, x^3)", bas_x9, m, depth_limit=1, extra_inputs=tts_x3, conflict_budget=200000)
    if st is True:
        break
# Check inv6 from (x, x^3, x^9^-1)!
tts_w3 = truth_tables(lambda x: pow6(x, 54)) # (x^9)^6 = x^54 = N3(x)^-1!
_, bas_w3 = gf2_rank(tts_w3)
assert len(bas_w3) == 3
for m in [6, 7, 8, 9]:
    st, g, o = solve_mc_sat("inv6 from (x, x^3, w3) d=1", tts_inv6, m, depth_limit=1, extra_inputs=tts_x3 + bas_w3, conflict_budget=500000)
    if st is True:
        break

print("\n=== PART 5: CHECK 12-WIRE DEFERRED-DEBT PEBBLING OF inverse17 (6+3+8 = 17 T)! ===")
# Import ref55/inverse17.py and ref55/half_search.py to test whether inverse17's 8 gates
# (or ANY permutation of them) can be pebbled in <= 12 wires with deferred linear x-debts!
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon62_chien_order_and_inv6_q889\ref55")
import half_search as hs
import inverse17 as i17
import inverse19 as i19

x_tt, w_tt, c_tt, d_tt = [hs.pack(i) for i in range(4)]
out_tt = [u ^ v for u, v in zip(c_tt, d_tt)] + d_tt
raw_tt = [hs.lin(x_tt[:3], u) & hs.lin(x_tt[3:], v) for u, v in i19.geometry()[2]]
base15 = x_tt + w_tt + raw_tt
# Check how many distinct linear combinations of base15 are needed by the 8 gates of inverse17!
ctrl_tts = [(hs.lin(base15, l), hs.lin(base15, r)) for l, r, _ in i17.GATES]
all_ctrl = [v for pair in ctrl_tts for v in pair]
print(f"  inverse17: 8 gates have {len(hs.rref(all_ctrl))} linearly independent controls in base15!")
# Check rank of controls + outputs modulo x!
# Wait: for deferred-debt in-place x -> inv0(x), before gate 0 we have x (6) + raw (6) -> 12 wires.
# Then we need w (3) from norm(x) (which is a 3-dim subspace of x + raw -> STILL 12 wires!!
# Wait: norm(x) is linear in (x, raw)! So x (6) + raw (6) ALREADY CONTAINS norm(x) (3) inside those 12 wires!!
# Wait: after in-place inv3 on those 3 norm wires, those 3 norm wires become w (3)!!
# So AFTER 6+3 = 9 T, we ALREADY hold 12 live wires = span(x (6), w (3), 3 projections of raw) — WITHOUT EVEN RETIRING ANY x YET!!
# Wait: what if we retire 1 or 2 bits of x BEFORE inv3? Still max 12 live wires!
# Let's check the EXACT minimum peak live wires of inverse17's 8 gates over subsets/orders:
# First: what is the dimension of the subspace of base15 used by ALL 8 gates + LINEAR?
lin_tt = [hs.lin(base15, m) for m in i17.LINEAR]
used_space = hs.rref(all_ctrl + lin_tt)
print(f"  inverse17: total dim of (controls + linear output parts) inside base15 = {len(used_space)} (out of 15)!")
# Check dim of controls ONLY modulo (x + w):
ctrl_mod_xw = hs.rref(x_tt + w_tt + all_ctrl)
print(f"  inverse17: dim(x + w + controls) = {len(ctrl_mod_xw)}, so raw bits used in controls = {len(ctrl_mod_xw) - 9}!")
# Check dim of (controls + lin_tt) modulo (x + w):
all_mod_xw = hs.rref(x_tt + w_tt + all_ctrl + lin_tt)
print(f"  inverse17: dim(x + w + controls + linear) = {len(all_mod_xw)}, so raw bits used total = {len(all_mod_xw) - 9}!")
# Check how many of the 6 x-bits are needed!
ctrl_mod_wraw = hs.rref(w_tt + raw_tt + all_ctrl + lin_tt)
print(f"  inverse17: dim(w + raw + controls + linear) = {len(ctrl_mod_wraw)}, so x bits used = {len(ctrl_mod_wraw) - 9}!")
