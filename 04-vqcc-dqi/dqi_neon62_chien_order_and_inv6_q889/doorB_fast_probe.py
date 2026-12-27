#!/usr/bin/env python3
"""Fast Door B1 probe: GF(4)^3 cubic tower, x^3->x^9 chain, and inverse17 12-wire pebbling."""
import sys, time
from pysat.solvers import Cadical195

MOD6 = 0x43
EXP6 = [0] * 126
LOG6 = [-1] * 64
_v = 1
for _i in range(63):
    EXP6[_i] = _v; LOG6[_v] = _i; _v <<= 1
    if _v & 64: _v ^= MOD6
EXP6[63:] = EXP6[:63]
def mul6(a, b): return EXP6[LOG6[a] + LOG6[b]] if (a and b) else 0
def pow6(a, e): return EXP6[(LOG6[a] * e) % 63] if a else 0
def inv6(a): return pow6(a, 62)

def truth_tables(fn, n_out=6):
    tt = [0] * n_out
    for x in range(64):
        y = fn(x)
        for k in range(n_out):
            if (y >> k) & 1: tt[k] |= 1 << x
    return tt

def gf2_rank(vecs):
    bas = []
    for v in vecs:
        x = v
        for b in bas:
            if (x ^ b) < x: x ^= b
        if x: bas.append(x); bas.sort(reverse=True)
    return len(bas), bas

def solve_mc_sat(name, target_tts, M, depth_limit=None, extra_inputs=None, conflict_budget=150000):
    t0 = time.time()
    base_tts = [sum(((x >> j) & 1) << x for x in range(64)) for j in range(6)]
    if extra_inputs: base_tts.extend(extra_inputs)
    K0 = len(base_tts); n_out = len(target_tts)
    vc = 0
    def nv():
        nonlocal vc; vc += 1; return vc
    cl = []
    def x2(a, b, o): cl.extend([[-a,-b,-o],[a,b,-o],[a,-b,o],[-a,b,o]])
    def a2(a, b, o): cl.extend([[-o,a],[-o,b],[-a,-b,o]])
    av = [[nv() for _ in range(K0 if depth_limit == 1 else K0 + i)] for i in range(M)]
    bv = [[nv() for _ in range(K0 if depth_limit == 1 else K0 + i)] for i in range(M)]
    uv = [[nv() for _ in range(K0 + M)] for _ in range(n_out)]
    for x in range(1, 64):
        bvals = [(tt >> x) & 1 for tt in base_tts]
        gt = []
        for i in range(M):
            lim = len(av[i])
            lt = [av[i][j] for j in range(K0) if bvals[j]]
            rt = [bv[i][j] for j in range(K0) if bvals[j]]
            for k in range(K0, lim):
                la = nv(); a2(av[i][k], gt[k-K0], la); lt.append(la)
                rb = nv(); a2(bv[i][k], gt[k-K0], rb); rt.append(rb)
            cur = lt[0]
            for nx in lt[1:]: o = nv(); x2(cur, nx, o); cur = o
            lv = cur
            cur = rt[0]
            for nx in rt[1:]: o = nv(); x2(cur, nx, o); cur = o
            rv = cur
            gv = nv(); a2(lv, rv, gv); gt.append(gv)
        for o in range(n_out):
            ot = [uv[o][j] for j in range(K0) if bvals[j]]
            for k in range(M):
                ug = nv(); a2(uv[o][K0+k], gt[k], ug); ot.append(ug)
            tgt = ((target_tts[o] >> x) & 1) ^ (target_tts[o] & 1)
            cur = ot[0]
            for nx in ot[1:-1]: oo = nv(); x2(cur, nx, oo); cur = oo
            last = ot[-1]
            if tgt: cl.extend([[cur,last],[-cur,-last]])
            else: cl.extend([[cur,-last],[-cur,last]])
    s = Cadical195(bootstrap_with=cl)
    s.conf_budget(conflict_budget)
    st = s.solve_limited()
    dt = time.time() - t0
    s.delete()
    print(f"  [{name:32s}] M={M:2d} d={str(depth_limit):4s} K0={K0:2d} -> {'SAT' if st is True else ('UNSAT' if st is False else 'BUDGET'):6s} ({dt:.2f}s)", flush=True)
    return st

# 1. Check inverse17 wire pressure & signal space!
print("=== 1. inverse17 (6+3+8=17 T) WIRE-COUNT AUDIT ===")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon62_chien_order_and_inv6_q889\ref55")
import half_search as hs
x_tt, w_tt, c_tt, d_tt = [hs.pack(i) for i in range(4)]
out_tt = [u ^ v for u, v in zip(c_tt, d_tt)] + d_tt
raw_pairs = [(6,5),(2,4),(7,6),(1,3),(4,1),(5,2)]
raw_tt = [hs.lin(x_tt[:3], u) & hs.lin(x_tt[3:], v) for u, v in raw_pairs]
LINEAR = (21568,30486,7455,14944,6256,24908)
GATES = ((32,25437,9),(2353,17279,7),(2842,29730,2),(3283,14303,6),
         (4042,21809,63),(4092,12567,24),(10521,18459,27),(15031,21205,45))
base15 = x_tt + w_tt + raw_tt
ctrl_tts = [(hs.lin(base15, l), hs.lin(base15, r)) for l, r, _ in GATES]
all_ctrl = [v for pair in ctrl_tts for v in pair]
lin_tt = [hs.lin(base15, m) for m in LINEAR]
print("  dim(all_ctrl):", len(hs.rref(all_ctrl)), "dim(all_ctrl+lin):", len(hs.rref(all_ctrl + lin_tt)))
print("  dim(x+w+all_ctrl):", len(hs.rref(x_tt + w_tt + all_ctrl)), "-> raw bits in ctrl:", len(hs.rref(x_tt + w_tt + all_ctrl)) - 9)
print("  dim(x+w+all_ctrl+lin):", len(hs.rref(x_tt + w_tt + all_ctrl + lin_tt)), "-> raw bits total:", len(hs.rref(x_tt + w_tt + all_ctrl + lin_tt)) - 9)
print("  dim(w+raw+all_ctrl+lin):", len(hs.rref(w_tt + raw_tt + all_ctrl + lin_tt)), "-> x bits total:", len(hs.rref(w_tt + raw_tt + all_ctrl + lin_tt)) - 9)

# 2. Check GF(4)^3 cubic tower stages!
print("\n=== 2. GF(4)^3 CUBIC NORM TOWER STAGES ===")
tts_x5 = truth_tables(lambda x: pow6(x, 5))
tts_x21 = truth_tables(lambda x: pow6(x, 21))
_, bas_x21 = gf2_rank(tts_x21)
tts_inv6 = truth_tables(inv6)
# x^5 quadratic MC: test M=9, 8, 7 (descending so SAT hits fast!)
for m in [9, 8, 7, 6]:
    st = solve_mc_sat("x^5 (quad)", tts_x5, m, depth_limit=1, conflict_budget=100000)
    if st is not True: break
# x^3 quadratic MC: test M=9, 8, 7, 6
tts_x3 = truth_tables(lambda x: pow6(x, 3))
for m in [9, 8, 7, 6]:
    st = solve_mc_sat("x^3 (quad)", tts_x3, m, depth_limit=1, conflict_budget=100000)
    if st is not True: break
# N2 = x^21 from (x, x^5)
for m in [1, 2, 3, 4]:
    st = solve_mc_sat("N2=x^21 from (x, x^5)", bas_x21, m, depth_limit=1, extra_inputs=tts_x5, conflict_budget=80000)
    if st is True: break
# N2 = x^21 direct from x (arbitrary depth!)
for m in [3, 4, 5, 6]:
    st = solve_mc_sat("N2=x^21 direct from x", bas_x21, m, depth_limit=None, conflict_budget=80000)
    if st is True: break
# inv6 from (x, x^5, N2) depth-1
for m in [9, 8, 7, 6]:
    st = solve_mc_sat("inv6 from (x, x^5, N2) d=1", tts_inv6, m, depth_limit=1, extra_inputs=tts_x5 + bas_x21, conflict_budget=120000)
    if st is not True: break
# N3 = x^9 from (x, x^3)
tts_x9 = truth_tables(lambda x: pow6(x, 9))
_, bas_x9 = gf2_rank(tts_x9)
for m in [1, 2, 3]:
    st = solve_mc_sat("N3=x^9 from (x, x^3)", bas_x9, m, depth_limit=1, extra_inputs=tts_x3, conflict_budget=80000)
    if st is True: break
# inv6 from (x, x^3, w3=x^54) depth-1
tts_w3 = truth_tables(lambda x: pow6(x, 54))
_, bas_w3 = gf2_rank(tts_w3)
for m in [9, 8, 7, 6]:
    st = solve_mc_sat("inv6 from (x, x^3, w3) d=1", tts_inv6, m, depth_limit=1, extra_inputs=tts_x3 + bas_w3, conflict_budget=120000)
    if st is not True: break
