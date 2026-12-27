# SPDX-License-Identifier: Apache-2.0
"""Fast 3|8 optimization probe:
1. Test lower init (goal=21..27, n_quad=18..26, max_junk=0..3) on k=1 to beat init+tail=150 (83+67)!
2. Check dead-word counts (bits 2..4 free!) on k=0,1,5,7,11!
3. Check k=0 with 32 outputs (absorbing the 2 wire outputs l0*l3, l1*l3 into planes)!"""
import os, sys, time
from ctypes import CDLL, POINTER, c_int, c_uint64
from itertools import combinations
from pathlib import Path
from random import Random
import numpy as np

SRC = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\src")
WORK = SRC.parent
WAVE2 = WORK / "wave2"
sys.path.insert(0, str(SRC))
os.chdir(str(SRC))

import steer
if os.name == "nt" and Path("C:/Strawberry/c/bin").exists():
    os.add_dll_directory("C:/Strawberry/c/bin")
fast_lib = CDLL(str((SRC / "cuts_fast.dll").resolve()))
fast_lib.cut.argtypes = [c_int, c_int, POINTER(c_uint64), c_uint64, c_int, POINTER(c_uint64)]
fast_lib.order38.argtypes = [c_int, POINTER(c_uint64), c_int, c_int, c_int, POINTER(c_int), POINTER(c_int)]
steer.lib = fast_lib

from polish_all5_96 import load_short_covers
from optimize_38_worker import *
from synth import deadmask

# 1. Check dead words in k=0,1,5,7,11 on our certified factor.npz!
d = np.load(WORK / "coded_best_mega" / "factor.npz")
w = d["angle_words"].astype(np.int64)
tree = d["tree_edges"].astype(np.int64)
dm = deadmask(w, tree)
print("=== Dead word counts on uncoded batches k=0,1,5,7,11 ===", flush=True)
for k in [0, 1, 5, 7, 11]:
    per_slot = [int(dm[:, 5*k + s].sum()) for s in range(5)]
    print(f"  k={k:2d}: dead per slot={per_slot} total_dead_words={sum(per_slot)} (x3 free bits 2..4 = {3*sum(per_slot)})", flush=True)

# 2. Test init+tail frontier on k=1 across (goal, n_quad, max_junk) using exacttail.dll!
fn_tail = CDLL(str((SRC / "exacttail.dll").resolve())).chronology
def to_arr(a):
    return (c_uint64 * (len(a) * 3))(*(m for x in a for m in (x & ((1 << 64) - 1), (x >> 64) & ((1 << 64) - 1), x >> 128)))

covers_k1 = load_short_covers(1, WORK / "super_planes_v2")
print(f"\nLoaded {len(covers_k1)} covers for k=1, best n_planes={covers_k1[0][0]}", flush=True)

def build_prefix_flex(terms, goal, rng, n_quad=26, max_junk=3, max_gap=24, protect=5, cap=77):
    q = qbase.copy(); events = []; junk = 0; cuts = 0
    def create(a, b):
        W = list(q.values()); ids = list(q)
        x = mul(a, W) & mul(b, W)
        t = next(i for i in range(50, 127) if i not in q)
        assert linear_lookup(q, x) is None
        events.append([fmt(sum(1 << ids[i] for i in bits(a)), sum(1 << ids[i] for i in bits(b)), t), t, x])
        q[t] = x
    def release(ns):
        phi = choose_phi(list(q.values()), ns, [])
        hits = [j for j, x in q.items() if (x & phi).bit_count() & 1]
        assert hits and min(hits) >= 50
        t = hits[0]
        if len(hits) > 1:
            for j in hits[1:]: q[j] ^= q[t]
            events.append(["c " + str(t) + " > " + " ".join(map(str, hits[1:])), None, None])
        events.append([measure(q, t), None, None])

    quad_pairs = list(combinations(range(1, 9), 2))
    rng.shuffle(quad_pairs)
    made_q = 0
    for i, j in quad_pairs:
        if made_q >= n_quad: break
        if linear_lookup(q, FREE[i] & FREE[j]) is None:
            create(1 << i, 1 << j)
            made_q += 1
    Q = list(q.values())[9:]
    allneeds = [h for _, _, a, b, _ in terms for h in (a, b)]
    Z = allneeds[: goal * 2]
    Q0 = inter(Q, FREE + allneeds[goal * 2 + 14 :])
    U = span(FREE); anchors = []
    for choices in (Q0, Q):
        for _ in range(32):
            if len(anchors) >= protect or not choices: break
            v = mul(rng.getrandbits(len(choices)), choices)
            if add(U, v, 0) is None: anchors.append(v)

    while True:
        S = span(q.values())
        if all(solve(S, x) is not None for x in Z):
            # IMPORTANT: DO NOT artificially force len(q) == cap + 9 if we already covered Z?!
            # Wait: check BOTH stopping early (len(q) <= cap+9) AND filling to cap+9!
            if len(q) == cap + 9: break
            # Add next plane into Z (1 or 2 directions) to fill remaining window slots cleanly!
            goal += 1
            Z = allneeds[: min(len(allneeds), goal * 2)]
            continue
        if len(q) == cap + 9:
            release(anchors + Z + allneeds[goal * 2 :])
        W = list(q.values()); d_w = len(W)
        SZ = S.copy()
        for x in Z: add(SZ, x, 0)
        u = 153 - len(SZ); gap = u - (d_w - 1)
        p = None
        if gap <= max_gap:
            b_use = (1 << 24) if gap >= 23 else (1 << 23) if gap == 22 else (1 << 22)
            p = steer_once(W, Z, rng, b_use)
        if p is not None:
            create(p[0], p[1]); cuts += 1
        else:
            junk += 1
            if junk > max_junk:
                return None, None, dict(initial=999, junk=junk, cuts=cuts, failed_gap=gap)
            while True:
                a, b = (rng.getrandbits(len(q)) & ~1 for _ in range(2))
                if solve(span(W + Z), mul(a, W) & mul(b, W)) is None: break
            create(a, b)
    init_c = sum(t is not None for _, t, _ in events)
    return q, events, dict(initial=init_c, junk=junk, cuts=cuts, goal=goal, n_quad=made_q)

def test_config(goal, n_quad, max_junk, protect=5, trials=4):
    best_tot = 999
    for ti in range(trials):
        _, _, _, terms = covers_k1[ti % len(covers_k1)]
        rng = Random(77000 + goal * 1000 + n_quad * 31 + ti)
        ordered, info = layout(terms, goal, 50000, 91000 + ti * 13 + goal)
        t0 = time.time()
        q, events, st = build_prefix_flex(ordered, goal, rng, n_quad=n_quad, max_junk=max_junk, max_gap=24, protect=protect)
        if q is None:
            print(f"  goal={goal} nq={n_quad} mj={max_junk} t={ti}: FAIL gap={st['failed_gap']} junk={st['junk']} ({time.time()-t0:.1f}s)", flush=True)
            continue
        # Run exacttail chronology!
        W_list = list(q.values())
        g_fin = st["goal"]
        rest = ordered[g_fin:]
        m_r = len(rest)
        need_r = [v for _, _, a, b, _ in rest for v in (a, b)]
        out_ord = (c_int * m_r)()
        tail_c = fn_tail(len(W_list), to_arr(W_list), m_r, to_arr(need_r), 2000, 1234 + ti, out_ord)
        tot_h = st["initial"] + tail_c
        ccx = 4 + tot_h + len(ordered)
        best_tot = min(best_tot, ccx)
        print(f"  goal={goal}->{g_fin} nq={n_quad} mj={max_junk} t={ti}: init={st['initial']} (junk={st['junk']}) tail={tail_c} init+tail={tot_h} -> CCX={ccx} ({time.time()-t0:.1f}s)", flush=True)
    return best_tot

print("\n=== Probing lower init+tail on k=1 (current best: init=83 + tail=67 = 150 -> 250 CCX) ===", flush=True)
# Notice! Why did goal=27 have init=83? Because 26 quad + 54 Z = 80 > 77!
# Try:
# (1) goal=25, n_quad=26, max_junk=2 (26+50=76 <= 77! NO evictions during init!!)
# (2) goal=26, n_quad=25, max_junk=2 (25+52=77! NO evictions during init!!)
# (3) goal=26, n_quad=22, max_junk=2 (22+52=74 -> 3 extra slots for cuts/junk!)
# (4) goal=27, n_quad=23, max_junk=2 (23+54=77!)
# (5) goal=27, n_quad=20, max_junk=2 (20+54=74!)
# (6) goal=24, n_quad=26, max_junk=2 (26+48=74!)
for (g, nq, mj) in [(25, 26, 2), (26, 25, 2), (26, 22, 2), (27, 23, 2), (27, 20, 2), (24, 26, 2), (27, 26, 2)]:
    test_config(g, nq, mj, protect=5, trials=3)
