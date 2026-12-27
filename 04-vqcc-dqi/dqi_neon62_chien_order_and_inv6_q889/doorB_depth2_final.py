#!/usr/bin/env python3
"""
Door B2b:
  1. Test bw from (aw, b, w) [9 wires!] and (aw, b, w, PROJ) [12 wires!] in <= 5 / <= 4 ANDs
     (both depth-1 and arbitrary depth, PLUS check 0-T retirement of PROJ!).
     WAIT: If (aw, b, w) -> bw takes <= 5 ANDs (using aw!), then narrow19 IMMEDIATELY drops
     from 19 T -> 18 T (or 17 T!) IN THE EXACT SAME 12 WIRES WITH ZERO EXTRA PEBBLING!
  2. Test direct quotient-space C++/Python check on (aw, b, w) [9 wires] and (aw, b, w, PROJ) [12 wires].
  3. LNS-SAT on inverse17 (17 -> 16 and 17 -> 15 non-norm arbitrary depth!) by unfreezing
     inv3 + subsets of norm/final gates!
"""
import sys, time
from itertools import combinations
sys.path.insert(0, "ref55")
import half_search as hs
from pysat.solvers import Cadical195

x, w, aw, bw = [hs.pack(i) for i in range(4)]

def check_sub(name, sigs, tgts, M, depth_limit=1, budget=250000):
    t0 = time.time()
    K0 = len(sigs); n_out = len(tgts)
    vc = 0
    def nv():
        nonlocal vc; vc += 1; return vc
    cl = []
    def x2(a, b, o): cl.extend([[-a,-b,-o],[a,b,-o],[a,-b,o],[-a,b,o]])
    def a2(a, b, o): cl.extend([[-o,a],[-o,b],[-a,-b,o]])
    av = [[nv() for _ in range(K0 if depth_limit == 1 else K0 + i)] for i in range(M)]
    bv = [[nv() for _ in range(K0 if depth_limit == 1 else K0 + i)] for i in range(M)]
    uv = [[nv() for _ in range(K0 + M)] for _ in range(n_out)]
    for t in range(1, 64):
        bvals = [(tt >> t) & 1 for tt in sigs]
        gt = []
        for i in range(M):
            lim = len(av[i])
            lt = [av[i][j] for j in range(K0) if bvals[j]]
            rt = [bv[i][j] for j in range(K0) if bvals[j]]
            for k in range(K0, lim):
                la = nv(); a2(av[i][k], gt[k - K0], la); lt.append(la)
                rb = nv(); a2(bv[i][k], gt[k - K0], rb); rt.append(rb)
            if not lt:
                lv = None
            else:
                cur = lt[0]
                for nx in lt[1:]: o = nv(); x2(cur, nx, o); cur = o
                lv = cur
            if not rt:
                rv = None
            else:
                cur = rt[0]
                for nx in rt[1:]: o = nv(); x2(cur, nx, o); cur = o
                rv = cur
            gv = nv()
            if lv is None or rv is None: cl.append([-gv])
            else: a2(lv, rv, gv)
            gt.append(gv)
        for o in range(n_out):
            ot = [uv[o][j] for j in range(K0) if bvals[j]]
            for k in range(M):
                ug = nv(); a2(uv[o][K0 + k], gt[k], ug); ot.append(ug)
            tgt = (tgts[o] >> t) & 1
            cur = ot[0]
            for nx in ot[1:-1]: oo = nv(); x2(cur, nx, oo); cur = oo
            last = ot[-1]
            if tgt: cl.extend([[cur, last], [-cur, -last]])
            else: cl.extend([[cur, -last], [-cur, last]])
    s = Cadical195(bootstrap_with=cl)
    s.conf_budget(budget)
    st = s.solve_limited()
    dt = time.time() - t0
    gates = None; outs = None
    if st is True:
        mod = set(s.get_model())
        gates = [(sum((1 << j) for j, v in enumerate(av[i]) if v in mod),
                  sum((1 << j) for j, v in enumerate(bv[i]) if v in mod)) for i in range(M)]
        outs = [sum((1 << j) for j, v in enumerate(uv[o]) if v in mod) for o in range(n_out)]
        # Verify on all 64 inputs!
        for t in range(64):
            wv = [(tt >> t) & 1 for tt in sigs]
            for lm, rm in gates:
                lv = sum(wv[j] for j in range(len(wv)) if (lm >> j) & 1) & 1
                rv = sum(wv[j] for j in range(len(wv)) if (rm >> j) & 1) & 1
                wv.append(lv & rv)
            for o in range(n_out):
                val = sum(wv[j] for j in range(len(wv)) if (outs[o] >> j) & 1) & 1
                assert val == ((tgts[o] >> t) & 1)
    s.delete()
    lbl = "SAT!!!" if st is True else ("UNSAT" if st is False else "BUDGET")
    print(f"  [{name:34s}] M={M} d={str(depth_limit):4s} -> {lbl:6s} ({dt:.2f}s)", flush=True)
    if gates:
        print("    GATES:", gates)
        print("    OUTS: ", outs)
    return st, gates, outs

print("=== 1. EXACT QUOTIENT CHECK: CAN bw BE COMPUTED FROM (aw, b, w) [9 WIRES!] IN <= 5 ANDs? ===")
# First check depth-1 EXACTLY by enumerating all (511*510)/6 = 43,435 AND-planes on (aw, b, w)!
sigs9 = aw + x[3:] + w
def exact_quotient_check_3out(label, sigs, tgts):
    # Check if tgts (3 outputs) can be computed in <= 5 depth-1 ANDs from sigs!
    # With 5 ANDs for 3 outputs, off-target residue space has dim <= 2 (0, 1, or 2: single grp, 2 grps, or triangle!)
    # Wait: even 4 ANDs has dim <= 1 (1 group of rk 3!)!
    # Build quotient modulo span(sigs, tgts)
    piv = {}
    def put(v, tag=0):
        while v:
            j = (v & -v).bit_length() - 1
            if j not in piv:
                piv[j] = (v, tag); return True
            u, t = piv[j]; v ^= u; tag ^= t
        return False
    for v in sigs: assert put(v, 0)
    for k, v in enumerate(tgts): assert put(v, 1 << k)
    def red(v):
        h = 0; o = 0
        while v:
            j = (v & -v).bit_length() - 1
            if j in piv:
                u, t = piv[j]; v ^= u; h ^= t
            else:
                o |= 1 << j; v &= v - 1
        return o, h
    d = len(sigs)
    vs = [0] * (1 << d)
    for i in range(1, 1 << d):
        lb = (i & -i).bit_length() - 1
        vs[i] = vs[i & (i - 1)] ^ sigs[lb]
    from collections import defaultdict
    by_res = defaultdict(list)
    for a in range(1, 1 << d):
        va = vs[a]
        for b in range(a + 1, 1 << d):
            if (a ^ b) > b:
                r, h = red(va & vs[b])
                by_res[r].append((h, a, b))
    # Compute rank of each residue group
    def rk3(masks):
        b = []
        for m in masks:
            v = m
            for u in b:
                if (v ^ u) < v: v ^= u
            if v: b.append(v); b.sort(reverse=True)
        return len(b), b
    z_rk, z_b = rk3([h for h, _, _ in by_res.get(0, [])])
    grps = []
    for r, items in by_res.items():
        if r == 0: continue
        h0 = items[0][0]
        rk, bas = rk3([h ^ h0 for h, _, _ in items])
        if rk > 0:
            grps.append((r, h0, rk, bas, items))
    max_g = max((g[2] for g in grps), default=0)
    # Check 4-gate (dim<=1 -> z + g == 3), 5-gate (dim<=2 -> 2 grps or triangle!)
    hit4 = any(rk3(z_b + g[3])[0] == 3 for g in grps)
    hit5_2g = False
    for i in range(len(grps)):
        for j in range(i + 1, len(grps)):
            if rk3(z_b + grps[i][3] + grps[j][3])[0] == 3:
                hit5_2g = True; break
        if hit5_2g: break
    hit5_tri = None
    for i in range(len(grps)):
        r1, h1, _, b1, _ = grps[i]
        for j in range(i + 1, len(grps)):
            r2, h2, _, b2, _ = grps[j]
            r3 = r1 ^ r2
            if r3 in by_res:
                items3 = by_res[r3]
                h3 = items3[0][0]
                _, b3 = rk3([h ^ h3 for h, _, _ in items3])
                if rk3(z_b + b1 + b2 + b3 + [h1 ^ h2 ^ h3])[0] == 3:
                    hit5_tri = (r1, r2, r3); break
        if hit5_tri: break
    # Also check triangle of 3 singletons? Wait: 3 singletons can only give 1 output (h1^h2^h3), not 3!
    # What about 1 group of rk>=1 + 2 singletons? That's only 2 outputs!
    # Wait: what about 2 groups + 1 singleton? Caught above!
    # What about 1 group of rk>=2 + 1 singleton + 1 singleton? That's r1^r2^r3=0 where r1 has rk>=2 ->
    # Check ALL groups g1 of rk>=2 paired with ANY residue r2!
    if not hit5_tri:
        for r1, h1, rk1, b1, _ in grps:
            if rk1 < 2: continue
            for r2, items2 in by_res.items():
                if r2 == 0 or r2 == r1: continue
                r3 = r1 ^ r2
                if r3 in by_res:
                    h2 = items2[0][0]; h3 = by_res[r3][0][0]
                    if rk3(z_b + b1 + [h1 ^ h2 ^ h3])[0] == 3:
                        hit5_tri = (r1, r2, r3); break
            if hit5_tri: break
    print(f"  [EXACT DEPTH-1 {label:24s}] d={d} grps={len(grps)} z_rk={z_rk} max_g={max_g} | hit4(17T)={hit4} hit5_2g(18T)={hit5_2g} hit5_tri(18T)={hit5_tri is not None}", flush=True)
    if hit5_tri:
        print("    *** WITNESS TRIANGLE:", hit5_tri)
        for r in hit5_tri:
            print(f"      res={r}: {by_res[r][:6]}")
    return hit4, hit5_2g, hit5_tri

exact_quotient_check_3out("bw from (aw, b, w)", sigs9, bw)
# Also test bw from (aw, b, w) at ARBITRARY DEPTH via SAT (M=5, 4)!
for m in [5, 4]:
    check_sub("bw from (aw, b, w) [9w] all-d", sigs9, bw, m, depth_limit=None, budget=250000)

# Test bw from (aw, b, w, PROJ) [12w] with narrow19's PROJ=(6,17,40) via SAT!
RAW = (72, 6199, 3295, 7622, 38, 2049)
PROJ = (6, 17, 40)
def wedge(a, b): return sum(((((a >> j) & (b >> i)) ^ ((b >> j) & (a >> i))) & 1) << k for k, (i, j) in enumerate((i, j) for j in range(6) for i in range(j)))
planes = {wedge(i, j): (i, j) for i, j in combinations(range(1, 64), 2) if i ^ j > j}
raw = [hs.lin(x, planes[r][0]) & hs.lin(x, planes[r][1]) for r in RAW]
proj = [hs.lin(raw, p) for p in PROJ]
sigs12 = aw + x[3:] + w + proj
print("\n=== 2. CHECK bw FROM (aw, b, w, PROJ) [12 WIRES!] (DEPTH-1 + ALL-DEPTH SAT) ===")
for m in [5, 4]:
    check_sub("bw from (aw, b, w, PROJ) d=1", sigs12, bw, m, depth_limit=1, budget=250000)
for m in [5, 4]:
    check_sub("bw from (aw, b, w, PROJ) d=*", sigs12, bw, m, depth_limit=None, budget=250000)

# ALSO check: in narrow19, is PROJ quadratic in (aw, bw, w) + linear in x?
#Wait: check if ANY 3-dim subset of raw can be retired after bw (when live = (aw, bw, w, proj))!
print("\n=== 3. CHECK IF raw/PROJ CAN BE RETIRED AFTER (aw, bw, w) LIVE ===")
live9 = aw + bw + w
quad9 = live9 + [a & b for a, b in combinations(live9, 2)] + x
for idx, r in enumerate(raw):
    print(f"  raw[{idx}] quadratic in (aw,bw,w) + linear(x)? {hs.rowrep(r, quad9) is not None}")
for idx, p in enumerate(proj):
    print(f"  proj[{idx}] quadratic in (aw,bw,w) + linear(x)? {hs.rowrep(p, quad9) is not None}")
# Check if w is quadratic in (aw, bw) + linear(x) (we know erase_norm does this!)
quad6 = aw + bw + [a & b for a, b in combinations(aw + bw, 2)]
print("  w quadratic in (aw, bw)?", [hs.rowrep(wi, quad6) is not None for wi in w])

print("\n=== 4. LNS-SAT ON inverse17 (17 -> 16 AND 17 -> 15 NON-NORM ARBITRARY DEPTH!) ===")
# Build the exact 17 truth tables of inverse17:
# 6 raw gates + 3 inv3 gates + 8 final gates = 17 gates!
raw17_pairs = [(6,5),(2,4),(7,6),(1,3),(4,1),(5,2)]
raw17_tt = [hs.lin(x[:3], u) & hs.lin(x[3:], v) for u, v in raw17_pairs]
# inv3 truth tables: w = inv3(norm) (3 bits); note norm = (a^2 + ab + 5b^2) is in span(x, raw17_tt)!
# The 8 final gates of inverse17:
GATES17 = ((32,25437,9),(2353,17279,7),(2842,29730,2),(3283,14303,6),
           (4042,21809,63),(4092,12567,24),(10521,18459,27),(15031,21205,45))
base15 = x + w + raw17_tt
fin17_tt = [hs.lin(base15, l) & hs.lin(base15, r) for l, r, _ in GATES17]
out17_tt = [u ^ v for u, v in zip(aw, bw)] + bw

# LNS Test A: Keep the 6 raw17 gates -> can we replace (3 inv3 + 8 final = 11 gates) with 10 (16 T!) arbitrary-depth gates?!
# Wait: 10 free arbitrary-depth gates is big, try first keeping 6 raw17 + 3 inv3 (= w) and replacing 8 final with 7 arbitrary-depth gates!
check_sub("LNS: (x,w,raw17) -> inv6 in 7 d*", base15, out17_tt, 7, depth_limit=None, budget=300000)
# LNS Test B: Keep 6 raw17 + 4 of the 8 final gates (freeze 10? No, keep w + raw17 + 3 fin17, replace 5 fin17 with 4 d*!)
for keep_ids in [(0,1,2,3), (4,5,6,7), (0,2,4,6)]:
    frozen = base15 + [fin17_tt[i] for i in keep_ids]
    check_sub(f"LNS: (base15+4fin{keep_ids}) -> 3 d*", frozen, out17_tt, 3, depth_limit=None, budget=150000)
# LNS Test C: Keep ONLY x + 6 raw17 (NO w!! Unfreeze inv3!) + 3 fin17? No, fin17 used w!
# Keep x + 6 raw17 (6 gates) -> replace remaining 11 gates with 10? Too big? Let's test 10 with 200k budget!
check_sub("LNS: (x, raw17) -> inv6 in 10 d*", x + raw17_tt, out17_tt, 10, depth_limit=None, budget=250000)
