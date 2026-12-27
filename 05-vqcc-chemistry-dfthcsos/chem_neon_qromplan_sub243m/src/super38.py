# SPDX-License-Identifier: Apache-2.0
"""Super38 v2: Zero-junk initial steering + exact Belady tail for 3|8 loaders.
Key discoveries:
  1. run27 paid initial=85..87 (26 free quads + 54 cuts + 5..6 junk = 85..87),
     while exacttail ALREADY hit tail=67 == quotient (0 wasted tail creations!).
  2. Reducing n_quad (16..24 instead of 26) AND steering stalled cuts into extended
     real plane controls Z_ext (instead of random junk!) drops initial from 85..87
     down to 77..80 while STILL covering >= 26..28 complete planes!
  3. Allows completing Z_pri (up to max_init=81 via Belady release if needed) OR
     strict zero-eviction (initial=77) with fast exacttail.so (chron_tests=2000).
"""
import json, os, sys, time
from ctypes import CDLL, c_int, c_uint64
from itertools import combinations
from pathlib import Path
from random import Random
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
os.chdir(SRC_DIR)

from retime import *


def build_steered_prefix(terms, n_quad, goal, ext_extra, max_init, rng,
                         budget_pri=1 << 18, budget_ext=1 << 16, cap=77):
    """Build an initial 77-live-qubit cache W_0 covering goal planes (or stopping at max_init)."""
    q = qbase.copy()
    events = []

    def create(a, b):
        W = list(q.values())
        ids = list(q)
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
            for j in hits[1:]:
                q[j] ^= q[t]
            events.append(["c " + str(t) + " > " + " ".join(map(str, hits[1:])), None, None])
        events.append([measure(q, t), None, None])

    # Create n_quad linearly independent free bank quadratics
    pairs = list(combinations(range(1, 9), 2))
    rng.shuffle(pairs)
    for i, j in pairs:
        if len(q) - 9 >= n_quad:
            break
        if linear_lookup(q, FREE[i] & FREE[j]) is None:
            create(1 << i, 1 << j)

    Q_init = list(q.values())[9:]
    allneeds = [h for _, _, a, b, _ in terms for h in (a, b)]
    Z_pri = allneeds[: min(len(allneeds), goal * 2)]
    Z_ext = allneeds[: min(len(allneeds), (goal + ext_extra) * 2)]
    Z_ext2 = allneeds[: min(len(allneeds), (goal + ext_extra + 18) * 2)]

    # Protect 5 quadratic anchors inside Q_init if we ever release during prefix
    U = span(FREE)
    anchors = []
    Q0 = inter(Q_init, FREE + allneeds[goal * 2 + 14 :])
    for pool_q in (Q0, Q_init):
        for _ in range(32):
            if len(anchors) >= 5:
                break
            if not pool_q:
                break
            v = mul(rng.getrandbits(len(pool_q)), pool_q)
            if add(U, v, 0) is None:
                anchors.append(v)

    pri_cuts = 0
    ext_cuts = 0
    junk = 0
    evicts = 0
    cur_goal = goal

    while True:
        S = span(q.values())
        pri_done = all(solve(S, x) is not None for x in Z_pri)
        # ALWAYS complete Z_pri (so free >= goal!) AND fill cache to cap+9!
        if pri_done and len(q) == cap + 9:
            break
        if pri_done:
            while cur_goal < len(terms) and all(solve(S, x) is not None for x in allneeds[: cur_goal * 2]):
                cur_goal += 1
            Z_pri = allneeds[: min(len(allneeds), cur_goal * 2)]
            Z_ext = allneeds[: min(len(allneeds), (cur_goal + ext_extra) * 2)]
            Z_ext2 = allneeds[: min(len(allneeds), (cur_goal + ext_extra + 18) * 2)]

        if len(q) == cap + 9:
            release(anchors + Z_pri + allneeds[cur_goal * 2 :])
            evicts += 1

        W = list(q.values())
        p = steer_once(W, Z_pri, rng, budget_pri)
        if p is not None:
            a, b, _ = p
            create(a, b)
            pri_cuts += 1
            continue

        p = steer_once(W, Z_ext, rng, budget_ext)
        if p is not None:
            a, b, _ = p
            create(a, b)
            ext_cuts += 1
            continue

        p = steer_once(W, Z_ext2, rng, budget_ext)
        if p is not None:
            a, b, _ = p
            create(a, b)
            ext_cuts += 1
            continue

        junk += 1
        while True:
            a, b = (rng.getrandbits(len(q)) & ~1 for _ in range(2))
            if solve(span(W + Z_pri), mul(a, W) & mul(b, W)) is None:
                break
        create(a, b)

    assert len(q) == cap + 9
    initial = sum(t is not None for _, t, _ in events)
    return q, events, dict(n_quad=n_quad, goal_in=goal, goal_out=cur_goal,
                           pri_cuts=pri_cuts, ext_cuts=ext_cuts, junk=junk,
                           evicts=evicts, initial=initial)


def write_prefix_plan(events, path):
    lines = ["plan 1", "sel 11", "words 5 7", "scratch 81",
             "s 46 = 0 * 1", "s 47 = 0 * 2", "s 48 = 1 * 2", "s 49 = 46 * 2"]
    for s, _, _ in events:
        lines.append(s)
    Path(path).write_text("\n".join(lines) + "\n")


def solve_tail_from_prefix(k, q_init, initial_cost, prefix_plan_path, terms, words, dest_plan, rng,
                           rk_trials=35000, rk_ns=(28, 32, 36), ps=(4, 3), chron_tests=2000, best_high=154):
    S = span(q_init.values())
    free = []
    rest = []
    single_hits = 0
    for t in terms:
        h0 = solve(S, t[2]) is not None
        h1 = solve(S, t[3]) is not None
        if h0 and h1:
            free.append(t)
        else:
            if h0 or h1:
                single_hits += 1
            rest.append(t)

    Q = inter([*FREE, *quad], list(q_init.values()))
    Ta = span(FREE)
    buf = []
    for x in Q:
        if add(Ta, x, 0) is None:
            buf.append(x)

    def array(a):
        return (c_uint64 * (len(a) * 3))(*(m for x in a for m in (x & ((1 << 64) - 1), (x >> 64) & ((1 << 64) - 1), x >> 128)))

    fn = CDLL(str((SRC_DIR / "exacttail.so").resolve())).chronology
    best_res = None

    print(f"    tail_setup: init={initial_cost} free={len(free)} single={single_hits} rest={len(rest)} buf={len(buf)} target_high<{best_high}", flush=True)
    if initial_cost + 67 >= best_high:
        return None, best_high

    for n_pref in rk_ns:
        rest_shuf = list(rest)
        rng.shuffle(rest_shuf)
        n_use = min(n_pref, max(8, len(rest_shuf) - 4))
        order, features = right_kernel(list(q_init.values()), rest_shuf, rng.getrandbits(30), rk_trials, n_use)
        H = [h for _, _, x, y, _ in order for h in (x, y)]
        quot = features["quotient"]

        for p_anc in ps:
            if len(buf) < p_anc:
                continue
            cur_lim = min(best_high - initial_cost - 1, quot + 12)
            while cur_lim >= quot:
                out = (c_uint64 * (3 * 240))()
                hist = (c_int * 81)()
                t_hit = fn(array(list(q_init.values())), len(q_init), array(H), len(H),
                           array(buf), len(buf), p_anc, chron_tests,
                           rng.getrandbits(31), cur_lim, out, hist)
                nz_hist = {i: int(hist[i]) for i in range(81) if hist[i]}
                if not t_hit:
                    print(f"      [n={n_use} p={p_anc} lim={cur_lim}] miss hist={nz_hist}", flush=True)
                    break
                tail_cost = int(hist[80])
                total_high = initial_cost + tail_cost
                v = [sum(int(out[3 * i + j]) << (64 * j) for j in range(3)) for i in range(p_anc + tail_cost)]
                choices = v[:p_anc]
                traj = iter(v[p_anc:])
                tmp_out = Path(dest_plan).parent / f"_tmp38_k{k}.plan"
                cost, stat = compile38(k, free + order, words, tmp_out, Random(rng.getrandbits(30)),
                                       len(free), 0, p_anc, 77, prefix_plan_path, choices, traj)
                assert cost is not None and next(traj, None) is None
                print(f"      *** HIT k={k}: CCX={cost} high={initial_cost}+{tail_cost}={total_high} (n={n_use} p={p_anc} step={t_hit}) ***", flush=True)
                if total_high < best_high:
                    best_high = total_high
                    Path(dest_plan).write_bytes(tmp_out.read_bytes())
                    best_res = (cost, total_high, dict(free=len(free), single_hits=single_hits, rest=len(rest),
                                                       buf=len(buf), p=p_anc, n_pref=n_use, quot=quot,
                                                       initial=initial_cost, tail_cost=tail_cost, high=total_high,
                                                       ccx=cost, planes=stat["planes"], step=int(t_hit)))
                cur_lim = tail_cost - 1
    return best_res, best_high


def load_candidate_covers(k, enc_dir):
    enc_dir = Path(enc_dir)
    cands = []
    seed_plan = enc_dir / f"seed/initial38_27/angle_k_{k}.plan"
    if seed_plan.exists():
        seedterms = extract(str(seed_plan))[0]
        cands.append(("seed", [t for t in seedterms if t[2] not in FREE + [0] or t[3] not in FREE + [0]]))
    pfile = enc_dir / f"planes/{k}.jsonl"
    if pfile.exists():
        for idx, l in enumerate(pfile.read_text().splitlines()):
            if l.strip():
                cands.append((f"p{idx}", [t for t in json.loads(l)[-1] if t[-1]]))
    cands.sort(key=lambda x: len(x[1]))
    return cands


def optimize_38(npz_path, enc_dir, out_dir, ks=(7, 1, 5, 11, 0), seed=2026):
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    words = np.load(npz_path)["angle_words"]
    summary = []
    # Sweep goal=21..26 with Z_ext replacing random junk AND deep budget_pri=1<<20!
    # Formula: initial ~ 68.5 + goal - (Gray gain), so goal=21..25 hits initial=79..83!
    configs = [
        (26, 23, 18, 999),  # ~79..81 initial, 23+ free planes!
        (26, 24, 18, 999),  # ~80..82 initial, 24+ free planes!
        (26, 22, 20, 999),  # ~78..80 initial, 22+ free planes!
        (26, 25, 16, 999),  # ~81..83 initial, 25+ free planes!
        (26, 21, 22, 999),  # ~77..79 initial, 21+ free planes!
        (26, 26, 14, 999),  # ~82..84 initial, 26+ free planes!
    ]
    for k in ks:
        t0 = time.time()
        cands = load_candidate_covers(k, enc_dir)
        print(f"\n=== SUPER38v3 k={k} ({len(cands)} covers, min_len={len(cands[0][1])}) ===", flush=True)
        best_ccx = 9999
        best_high = 154
        best_info = None
        dest_plan = out_dir / f"angle_k_{k}.plan"

        for r_i, (n_quad, goal, ext_extra, max_init) in enumerate(configs):
            cname, terms = cands[0]  # ALWAYS start from shortest cover!
            rng = Random(seed + 10007 * k + 97 * r_i)
            tmpl, linfo = layout(terms, goal, 250000, rng.getrandbits(30))
            q_init, events, pinfo = build_steered_prefix(
                tmpl, n_quad, goal, ext_extra, max_init, rng, budget_pri=1 << 20, budget_ext=1 << 17
            )
            pref_path = out_dir / f"_pref_k{k}.plan"
            write_prefix_plan(events, pref_path)
            print(f"  [k={k} cfg={r_i} {cname} q={n_quad} g={goal}] pref={pinfo} def={linfo['deficiency']}", flush=True)
            res, best_high = solve_tail_from_prefix(
                k, q_init, pinfo["initial"], pref_path, tmpl, words, dest_plan, rng,
                rk_trials=40000, rk_ns=(28, 32, 36), ps=(4, 3), chron_tests=2500, best_high=best_high
            )
            if res is not None and res[0] < best_ccx:
                best_ccx = res[0]
                best_info = {**res[2], "cover": cname, "prefix": pinfo, "round": r_i}
            if best_high <= 145:
                print(f"  >>> SMASHED <= 145 ON k={k}!! <<<", flush=True)
                break

        print(f"=== DONE k={k}: best_ccx={best_ccx} best_high={best_high} ({time.time()-t0:.1f}s) ===", flush=True)
        if best_info:
            summary.append(dict(k=k, **best_info))
            (out_dir / f"report_k_{k}.json").write_text(json.dumps(best_info, indent=2) + "\n")
        (out_dir / "summary38.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    npz_path = sys.argv[1]
    enc_dir = sys.argv[2]
    out_dir = sys.argv[3]
    ks = tuple(map(int, sys.argv[4:])) if len(sys.argv) > 4 else (7, 1, 5, 11, 0)
    optimize_38(npz_path, enc_dir, out_dir, ks=ks)
