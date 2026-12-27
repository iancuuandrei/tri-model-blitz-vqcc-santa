# SPDX-License-Identifier: Apache-2.0
"""Turbo83 v2: never wastes a golden gap=24 hit by starving gap=23/22!
Uses budget 2^25 for gap=24 & 23, 2^24 for gap=22, 2^23 for gap=21, 2^22 for <=20.
PID-isolated temp files so parallel workers never collide.
"""
import json, os, sys, time
from ctypes import CDLL, POINTER, c_int, c_uint64
from itertools import combinations
from pathlib import Path
from random import Random
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
WORK = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))
os.chdir(SRC_DIR)

import steer
if os.name == "nt" and Path("C:/Strawberry/c/bin").exists():
    os.add_dll_directory("C:/Strawberry/c/bin")
fast_lib = CDLL(str((SRC_DIR / ("cuts_fast.dll" if os.name == "nt" else "cuts_fast.so")).resolve()))
fast_lib.cut.argtypes = [c_int, c_int, POINTER(c_uint64), c_uint64, c_int, POINTER(c_uint64)]
fast_lib.order38.argtypes = [c_int, POINTER(c_uint64), c_int, c_int, c_int, POINTER(c_int), POINTER(c_int)]
steer.lib = fast_lib

from polish_all5_96 import load_short_covers
from optimize_38_worker import *


def build_prefix_v2(terms, goal, rng, max_junk=3, max_gap=24, protect=5, cap=77):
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

    for i, j in combinations(range(1, 9), 2):
        if linear_lookup(q, FREE[i] & FREE[j]) is None:
            create(1 << i, 1 << j)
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
            if len(q) == cap + 9: break
            goal += 1
            Z = allneeds[: min(len(allneeds), goal * 2)]
            continue
        if len(q) == cap + 9:
            release(anchors + Z + allneeds[goal * 2 :])
        W = list(q.values()); d = len(W)
        SZ = S.copy()
        for x in Z: add(SZ, x, 0)
        u = 153 - len(SZ); gap = u - (d - 1)

        p = None
        if gap <= max_gap:
            if gap >= 23: b_use = 1 << 25
            elif gap == 22: b_use = 1 << 24
            elif gap == 21: b_use = 1 << 23
            else: b_use = 1 << 22
            p = steer_once(W, Z, rng, b_use)
        if p is not None:
            create(p[0], p[1]); cuts += 1
        else:
            junk += 1
            if junk > max_junk:
                return None, None, dict(initial=999, junk=junk, cuts=cuts, failed_at_gap=gap)
            while True:
                a, b = (rng.getrandbits(len(q)) & ~1 for _ in range(2))
                if solve(span(W + Z), mul(a, W) & mul(b, W)) is None: break
            create(a, b)
    return q, events, dict(initial=sum(t is not None for _, t, _ in events), junk=junk, cuts=cuts, goal=goal)


def run_v2(k, words, planes_dir, out_dir, max_junk=3, max_trials=6, seed=29100):
    pid = os.getpid()
    out_dir = Path(out_dir); out_dir.mkdir(exist_ok=True, parents=True)
    covers = load_short_covers(k, planes_dir)
    n_p = covers[0][0]
    dest_plan = out_dir / f"angle_k_{k}.plan"
    best_ccx = sum(l.startswith("s ") for l in dest_plan.read_text().splitlines()) if dest_plan.exists() else 9999
    target_ccx = (80 + max_junk) + 67 + 4 + n_p + (2 if k == 0 else 0)
    print(f"\n=== TURBO83_V2 k={k} (min_p={n_p}, cur_best={best_ccx}, target_ccx={target_ccx}) ===", flush=True)
    if best_ccx <= target_ccx:
        print(f"  Already at {best_ccx} <= {target_ccx}, skipping!", flush=True)
        return best_ccx

    fn = CDLL(str((SRC_DIR / ("exacttail.dll" if os.name == "nt" else "exacttail.so")).resolve())).chronology
    def array(a):
        return (c_uint64 * (len(a) * 3))(*(m for x in a for m in (x & ((1 << 64) - 1), (x >> 64) & ((1 << 64) - 1), x >> 128)))
    delta_k = words[:, 5 * k : 5 * k + 5] ^ (words[:, 5 * k - 5 : 5 * k] if k else 0)

    for ti in range(max_trials):
        cur_disk = sum(l.startswith("s ") for l in dest_plan.read_text().splitlines()) if dest_plan.exists() else 9999
        if cur_disk <= target_ccx:
            print(f"  Disk already reached {cur_disk} <= {target_ccx}, stopping!", flush=True)
            return cur_disk
        _, waste, cname, terms = covers[ti % len(covers)]
        rng = Random(seed + 19013 * k + 911 * ti)
        goal = 27
        tmpl, _ = layout(terms, goal, 400000, rng.getrandbits(30))
        t0 = time.time()
        q_init, events, pinfo = build_prefix_v2(tmpl, goal, rng, max_junk=max_junk, max_gap=24, protect=5)
        if q_init is None:
            print(f"  [k={k:2d} t={ti} {cname}] aborted junk={pinfo['junk']} cuts={pinfo['cuts']} failed_gap={pinfo.get('failed_at_gap')} ({time.time()-t0:.1f}s)", flush=True)
            continue
        init_c = pinfo["initial"]
        fl = init_c + 67 + 4 + n_p + (2 if k == 0 else 0)
        print(f"  [k={k:2d} t={ti} {cname}] HIT init={init_c} (junk={pinfo['junk']} cuts={pinfo['cuts']}) floor={fl} ({time.time()-t0:.1f}s)!", flush=True)

        pref_path = out_dir / f"_v2_k{k}_{pid}_{ti}.plan"
        lines = ["plan 1", "sel 11", "words 5 7", "scratch 81",
                 "s 46 = 0 * 1", "s 47 = 0 * 2", "s 48 = 1 * 2", "s 49 = 46 * 2"] + [s for s, _, _ in events]
        pref_path.write_text("\n".join(lines) + "\n")
        S = span(q_init.values())
        free = [t for t in tmpl if solve(S, t[2]) is not None and solve(S, t[3]) is not None]
        rest = [t for t in tmpl if not (solve(S, t[2]) is not None and solve(S, t[3]) is not None)]
        Q = inter([*FREE, *quad], list(q_init.values()))
        Ta = span(FREE); buf = [x for x in Q if add(Ta, x, 0) is None]

        for n_pref in (32, 30, 34, 28):
            rest_sh = list(rest); rng.shuffle(rest_sh)
            n_use = min(n_pref, max(8, len(rest_sh) - 4))
            order, features = right_kernel(list(q_init.values()), rest_sh, rng.getrandbits(30), 60000, n_use)
            H = [h for _, _, x, y, _ in order for h in (x, y)]
            quot = features["quotient"]; p_anc = 4
            if len(buf) < p_anc: continue
            out = (c_uint64 * (3 * 240))(); hist = (c_int * 81)()
            t_hit = fn(array(list(q_init.values())), len(q_init), array(H), len(H),
                       array(buf), len(buf), p_anc, 4500, rng.getrandbits(31), quot, out, hist)
            if not t_hit: continue
            tail_cost = int(hist[80])
            v = [sum(int(out[3 * i + j]) << (64 * j) for j in range(3)) for i in range(p_anc + tail_cost)]
            tmp_out = out_dir / f"_tmpv2_k{k}_{pid}.plan"
            cost, stat = compile38(k, free + order, words, tmp_out, Random(rng.getrandbits(30)),
                                   len(free), 0, p_anc, 77, pref_path, v[:p_anc], iter(v[p_anc:]))
            assert cost is not None
            cur_disk = sum(l.startswith("s ") for l in dest_plan.read_text().splitlines()) if dest_plan.exists() else 9999
            if cost < cur_disk:
                pr = prove_plan_pure(tmp_out, delta_k)
                assert pr["ccx"] == cost and pr["word_controls"] == 0 and pr["z_pow"] == 0 and pr["qubits"] <= 128
                best_ccx = cost
                dest_plan.write_bytes(tmp_out.read_bytes())
                rec = dict(k=k, ccx=cost, high=init_c + tail_cost, initial=init_c, tail=tail_cost,
                           planes=stat["planes"], p=p_anc, n_pref=n_use, cover=cname,
                           qubits=pr["qubits"], ops=pr["ops"])
                (out_dir / f"best38_k_{k}.json").write_text(json.dumps(rec, indent=2) + "\n")
                print(f"  >>> PROVED V2 BEST k={k:2d}: CCX={cost} (init={init_c}+tail={tail_cost}={init_c+tail_cost}, planes={stat['planes']}, Q={pr['qubits']}) <<<", flush=True)
                break
        if best_ccx <= target_ccx: break
    return best_ccx


if __name__ == "__main__":
    npz_path, planes_dir, out_dir = sys.argv[1:4]
    max_junk, max_trials = int(sys.argv[4]), int(sys.argv[5])
    ks = list(map(int, sys.argv[6:]))
    words = np.load(npz_path)["angle_words"].astype(np.int64)
    for k in ks:
        run_v2(k, words, planes_dir, out_dir, max_junk=max_junk, max_trials=max_trials)
