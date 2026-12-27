# SPDX-License-Identifier: Apache-2.0
"""Verify cuts_gpu.py against known hits at gap=22..32 AND sweep k=1 for init=77..82 -> CCX=244..249!"""
import os, sys, time
from ctypes import CDLL, c_int, c_uint64
from itertools import combinations
from pathlib import Path
from random import Random
import numpy as np

SRC = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\src")
WORK = SRC.parent
WAVE2 = WORK / "wave2"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(WAVE2))
os.chdir(str(SRC))

from polish_all5_96 import load_short_covers
from optimize_38_worker import qbase, FREE, layout, linear_lookup, mul, span, add, solve, inter, choose_phi, measure, fmt, bits
from cuts_gpu import GPUCutSearcher, steer_once_gpu

fn_tail = CDLL(str((SRC / "exacttail.dll").resolve())).chronology
def to_arr(a):
    return (c_uint64 * (len(a) * 3))(*(m for x in a for m in (x & ((1 << 64) - 1), (x >> 64) & ((1 << 64) - 1), x >> 128)))

searcher = GPUCutSearcher()
covers = load_short_covers(1, WORK / "super_planes_v2")
_, _, _, terms = covers[0]

# 1. Sanity check: gap=24, 26, 28, 30 on k=1 (add 3, 2, 1, 0 junk)!
ordered, info = layout(terms, 27, 50000, 91001)
Z = [h for _, _, a, b, _ in ordered[:27] for h in (a, b)]
q0 = qbase.copy()
for i, j in combinations(range(1, 9), 2):
    v = FREE[i] & FREE[j]
    if linear_lookup(q0, v) is None:
        q0[50 + len(q0) - 9] = v

rng = Random(42)
W_cur = list(q0.values())
for n_junk in [0, 1, 2, 3]:
    if n_junk > 0:
        while True:
            a, b = (rng.getrandbits(len(W_cur)) & ~1 for _ in range(2))
            v = mul(a, W_cur) & mul(b, W_cur)
            if solve(span(W_cur + Z), v) is None:
                W_cur.append(v); break
    S = span(W_cur); SZ = S.copy()
    for x in Z: add(SZ, x, 0)
    u = 153 - len(SZ); gap = u - (len(W_cur) - 1)
    ts = time.time()
    steps = 1 << min(31, max(25, gap + 1))
    res = steer_once_gpu(searcher, W_cur, Z, Random(100 + n_junk), total_steps=steps, max_rounds=3 if gap >= 30 else 2)
    dt = time.time() - ts
    print(f"Sanity n_junk={n_junk} d={len(W_cur)} u={u} gap={gap}: "
          f"{'HIT in ' + str(round(dt,2)) + 's (steps=' + str(res[2]) + ')' if res else 'miss (' + str(round(dt,2)) + 's)'}", flush=True)

# 2. Full GPU prefix builder + exacttail chronology test for goal=27 (junk=0,1,2) and goal=26 (junk=0)!
def build_prefix_gpu(terms_in, goal, rng_in, max_junk=0, n_quad=26, protect=5, cap=77):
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

    made_q = 0
    for i, j in combinations(range(1, 9), 2):
        if made_q >= n_quad: break
        if linear_lookup(q, FREE[i] & FREE[j]) is None:
            create(1 << i, 1 << j); made_q += 1
    Q = list(q.values())[9:]
    allneeds = [h for _, _, a, b, _ in terms_in for h in (a, b)]
    Z = allneeds[: goal * 2]
    Q0 = inter(Q, FREE + allneeds[goal * 2 + 14 :])
    U = span(FREE); anchors = []
    for choices in (Q0, Q):
        for _ in range(32):
            if len(anchors) >= protect or not choices: break
            v = mul(rng_in.getrandbits(len(choices)), choices)
            if add(U, v, 0) is None: anchors.append(v)

    while True:
        S = span(q.values())
        if all(solve(S, x) is not None for x in Z):
            if len(q) == cap + 9: break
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
        if d_w <= 44 and u <= 96 and gap <= 32:
            b_steps = 1 << min(30, max(23, gap))
            rounds = 6 if gap >= 31 else (4 if gap >= 29 else 2)
            p = steer_once_gpu(searcher, W, Z, rng_in, total_steps=b_steps, max_rounds=rounds)
        elif gap <= 24:
            import steer
            p = steer.steer_once(W, Z, rng_in, 1 << 23)
        if p is not None:
            create(p[0], p[1]); cuts += 1
        else:
            junk += 1
            if junk > max_junk:
                return None, None, dict(initial=999, junk=junk, cuts=cuts, failed_gap=gap)
            while True:
                a, b = (rng_in.getrandbits(len(q)) & ~1 for _ in range(2))
                if solve(span(W + Z), mul(a, W) & mul(b, W)) is None: break
            create(a, b)
    init_c = sum(t is not None for _, t, _ in events)
    return q, events, dict(initial=init_c, junk=junk, cuts=cuts, goal=goal)

print("\n=== FULL GPU PREFIX + EXACTTAIL TEST ON k=1 ===", flush=True)
for goal, mj in [(27, 1), (27, 0), (26, 0)]:
    ts = time.time()
    ord_t, _ = layout(terms, goal, 50000, 91500 + goal)
    q, ev, st = build_prefix_gpu(ord_t, goal, Random(500 + goal * 10 + mj), max_junk=mj)
    if q is None:
        print(f"  goal={goal} mj={mj}: FAIL ({st}) in {time.time()-ts:.1f}s", flush=True)
        continue
    W_list = list(q.values())
    rest = ord_t[st["goal"]:]
    m_r = len(rest)
    need_r = [v for _, _, a, b, _ in rest for v in (a, b)]
    out_ord = (c_int * m_r)()
    tail_c = fn_tail(len(W_list), to_arr(W_list), m_r, to_arr(need_r), 3000, 1234, out_ord)
    tot = st["initial"] + tail_c
    ccx = 4 + tot + len(ord_t)
    print(f"  >>> goal={goal}->{st['goal']} mj={mj}: init={st['initial']} (junk={st['junk']}) tail={tail_c} "
          f"init+tail={tot} -> CCX={ccx} ({time.time()-ts:.1f}s) <<<", flush=True)
