# SPDX-License-Identifier: Apache-2.0
"""Super38 Greedy: Minimizes prefix rank mod (FREE + quad) (52/54 vs 54/54!),
steers with deep budget (2^21) and Z_ext fallback, and runs exacttail.so (p=3,4)
to shatter the 153..154 bank-creation wall on 3|8 uncoded loaders (k=0,1,5,7,11)!
Also compiles fresh 3|8 covers via gen_dfthcsos_compile if factor.npz changed.
"""
import json, os, subprocess, sys, time
from ctypes import CDLL, c_int, c_uint64
from itertools import combinations
from pathlib import Path
from random import Random
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
WORK = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))
os.chdir(SRC_DIR)

from retime import *


def greedy_min_rank_order(terms, goal, rng, n_starts=60):
    """Select `goal` planes minimizing rank(Z mod (FREE + quad)) — cuts initial creations directly!"""
    S0 = span(FREE + quad)
    pivs = sorted(S0, reverse=True)
    pairs = []
    for _, _, u, v, _ in terms:
        ru, rv = u, v
        for b in pivs:
            if (ru >> b) & 1: ru ^= S0[b][0]
            if (rv >> b) & 1: rv ^= S0[b][0]
        pairs.append((ru, rv))
    n = len(pairs)
    best_rank = 999
    best_chosen = None
    order_starts = list(range(n))
    rng.shuffle(order_starts)
    for st in order_starts[:n_starts]:
        S = {}
        chosen = [st]
        used = {st}
        add(S, pairs[st][0], 0); add(S, pairs[st][1], 0)
        while len(chosen) < goal:
            cands = []
            best_add = 9
            for i in range(n):
                if i in used:
                    continue
                T = S.copy()
                a = (1 if add(T, pairs[i][0], 0) is None else 0) + (1 if add(T, pairs[i][1], 0) is None else 0)
                if a < best_add:
                    best_add = a
                    cands = [i]
                elif a == best_add:
                    cands.append(i)
            pick = rng.choice(cands)
            chosen.append(pick)
            used.add(pick)
            add(S, pairs[pick][0], 0); add(S, pairs[pick][1], 0)
        if len(S) < best_rank:
            best_rank = len(S)
            best_chosen = chosen
    rest = [i for i in range(n) if i not in set(best_chosen)]
    rng.shuffle(rest)
    return [terms[i] for i in best_chosen + rest], best_rank


def build_greedy_prefix(terms, goal, rng, budget_pri=1 << 21, budget_ext=1 << 17, cap=77):
    """Steer W_0 covering all `goal` planes with deep Gray budget and Z_ext instead of random junk."""
    q = qbase.copy()
    events = []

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

    Q_init = list(q.values())[9:]
    allneeds = [h for _, _, a, b, _ in terms for h in (a, b)]
    Z_pri = allneeds[: goal * 2]
    # Small Z_ext (only 6 extra planes = 12 dims) so ext cuts can actually help complete tail planes!
    Z_ext = allneeds[: min(len(allneeds), (goal + 10) * 2)]

    U = span(FREE); anchors = []
    Q0 = inter(Q_init, FREE + allneeds[goal * 2 + 14 :])
    for pool_q in (Q0, Q_init):
        for _ in range(32):
            if len(anchors) >= 5 or not pool_q: break
            v = mul(rng.getrandbits(len(pool_q)), pool_q)
            if add(U, v, 0) is None: anchors.append(v)

    pri_cuts = 0; ext_cuts = 0; junk = 0; evicts = 0
    while True:
        S = span(q.values())
        if all(solve(S, x) is not None for x in Z_pri):
            if len(q) == cap + 9:
                break
            # Fill any remaining slots with next planes!
            goal += 1
            Z_pri = allneeds[: min(len(allneeds), goal * 2)]
            Z_ext = allneeds[: min(len(allneeds), (goal + 10) * 2)]
            continue
        if len(q) == cap + 9:
            release(anchors + Z_pri + allneeds[goal * 2 :])
            evicts += 1
        W = list(q.values())
        p = steer_once(W, Z_pri, rng, budget_pri)
        if p is not None:
            create(p[0], p[1]); pri_cuts += 1; continue
        p = steer_once(W, Z_ext, rng, budget_ext)
        if p is not None:
            create(p[0], p[1]); ext_cuts += 1; continue
        junk += 1
        while True:
            a, b = (rng.getrandbits(len(q)) & ~1 for _ in range(2))
            if solve(span(W + Z_pri), mul(a, W) & mul(b, W)) is None:
                break
        create(a, b)

    initial = sum(t is not None for _, t, _ in events)
    return q, events, dict(goal=goal, pri_cuts=pri_cuts, ext_cuts=ext_cuts, junk=junk, evicts=evicts, initial=initial)


def get_fresh_covers(k, words, work_dir, n_seeds=3):
    """Generate fresh 3|8 plane covers on `words` via gen_dfthcsos_compile --no-wires --engine 38."""
    w_npy = Path(work_dir) / "_words_tmp.npy"
    np.save(w_npy, words.astype(np.int64))
    bin_c = WORK / "bin/gen_dfthcsos_compile"
    covers = []
    for sd in range(1, n_seeds + 1):
        out_s = Path(work_dir) / f"_cov_k{k}_s{sd}"
        out_s.mkdir(exist_ok=True, parents=True)
        env = os.environ.copy()
        env["VQ_E38_EARLY"] = "26"
        env["VQ_E38_PEEL"] = "1"
        env["VQ_E38_BUDGET"] = "14"  # fast 1-2s cover extraction!
        p = subprocess.run([str(bin_c), str(w_npy), str(out_s), "--k", str(k), "--no-wires", "--engine", "38", "--seed", str(sd)],
                           env=env, capture_output=True, text=True)
        plan_f = out_s / f"angle_k_{k}.plan"
        if plan_f.exists():
            ts = extract(str(plan_f))[0]
            ts_clean = [t for t in ts if t[2] not in FREE + [0] or t[3] not in FREE + [0]]
            covers.append((f"fresh_s{sd}", ts_clean))
    covers.sort(key=lambda x: len(x[1]))
    return covers


def run_k(k, words, enc_dir, out_dir, use_fresh=False, seed=303):
    out_dir = Path(out_dir); out_dir.mkdir(exist_ok=True, parents=True)
    if use_fresh:
        cands = get_fresh_covers(k, words, out_dir, n_seeds=4)
    else:
        cands = []
        sp = Path(enc_dir) / f"seed/initial38_27/angle_k_{k}.plan"
        if sp.exists():
            ts = extract(str(sp))[0]
            cands.append(("seed", [t for t in ts if t[2] not in FREE + [0] or t[3] not in FREE + [0]]))
        pf = Path(enc_dir) / f"planes/{k}.jsonl"
        if pf.exists():
            for idx, l in enumerate(pf.read_text().splitlines()):
                if l.strip():
                    cands.append((f"p{idx}", [t for t in json.loads(l)[-1] if t[-1]]))
        cands.sort(key=lambda x: len(x[1]))

    print(f"\n=== SUPER38_GREEDY k={k} ({len(cands)} covers, lens={[len(c[1]) for c in cands[:5]]}) ===", flush=True)
    dest_plan = out_dir / f"angle_k_{k}.plan"
    best_ccx = 9999
    best_high = 155
    best_info = None

    fn = CDLL(str((SRC_DIR / "exacttail.so").resolve())).chronology
    def array(a):
        return (c_uint64 * (len(a) * 3))(*(m for x in a for m in (x & ((1 << 64) - 1), (x >> 64) & ((1 << 64) - 1), x >> 128)))

    # Try goals 26, 27, 28 with greedy min-rank prefix!
    trials = [
        (0, 27, 1 << 21),
        (0, 26, 1 << 21),
        (1, 27, 1 << 21),
        (0, 28, 1 << 21),
        (2, 27, 1 << 21),
    ]
    for t_i, (ci, goal, b_pri) in enumerate(trials):
        cname, terms = cands[ci % len(cands)]
        rng = Random(seed + 7919 * k + 131 * t_i)
        tmpl, grank = greedy_min_rank_order(terms, goal, rng, n_starts=60)
        q_init, events, pinfo = build_greedy_prefix(tmpl, goal, rng, budget_pri=b_pri, budget_ext=1 << 17)
        pref_path = out_dir / f"_pref_k{k}.plan"
        lines = ["plan 1", "sel 11", "words 5 7", "scratch 81",
                 "s 46 = 0 * 1", "s 47 = 0 * 2", "s 48 = 1 * 2", "s 49 = 46 * 2"] + [s for s, _, _ in events]
        pref_path.write_text("\n".join(lines) + "\n")

        S = span(q_init.values())
        free = [t for t in tmpl if solve(S, t[2]) is not None and solve(S, t[3]) is not None]
        rest = [t for t in tmpl if not (solve(S, t[2]) is not None and solve(S, t[3]) is not None)]
        Q = inter([*FREE, *quad], list(q_init.values()))
        Ta = span(FREE); buf = [x for x in Q if add(Ta, x, 0) is None]
        print(f"  [k={k} t={t_i} {cname} g={goal} grank={grank}] init={pinfo['initial']} (pri={pinfo['pri_cuts']} ext={pinfo['ext_cuts']} junk={pinfo['junk']}) free={len(free)} rest={len(rest)} buf={len(buf)}", flush=True)

        if pinfo["initial"] + 67 >= best_high and best_ccx < 9999:
            continue

        for n_pref in (30, 32, 34):
            rest_sh = list(rest); rng.shuffle(rest_sh)
            n_use = min(n_pref, max(8, len(rest_sh) - 4))
            order, features = right_kernel(list(q_init.values()), rest_sh, rng.getrandbits(30), 50000, n_use)
            H = [h for _, _, x, y, _ in order for h in (x, y)]
            quot = features["quotient"]
            for p_anc in (4, 3):
                if len(buf) < p_anc: continue
                cur_lim = min(best_high - pinfo["initial"] - 1, quot + 5)
                if cur_lim < quot: continue
                while cur_lim >= quot:
                    out = (c_uint64 * (3 * 240))(); hist = (c_int * 81)()
                    t_hit = fn(array(list(q_init.values())), len(q_init), array(H), len(H),
                               array(buf), len(buf), p_anc, 3000, rng.getrandbits(31), cur_lim, out, hist)
                    if not t_hit:
                        break
                    tail_cost = int(hist[80])
                    tot_high = pinfo["initial"] + tail_cost
                    v = [sum(int(out[3 * i + j]) << (64 * j) for j in range(3)) for i in range(p_anc + tail_cost)]
                    tmp_out = out_dir / f"_tmp_k{k}.plan"
                    cost, stat = compile38(k, free + order, words, tmp_out, Random(rng.getrandbits(30)),
                                           len(free), 0, p_anc, 77, pref_path, v[:p_anc], iter(v[p_anc:]))
                    assert cost is not None
                    print(f"    *** HIT k={k}: CCX={cost} (high={pinfo['initial']}+{tail_cost}={tot_high}, planes={stat['planes']}, p={p_anc}, n={n_use}, step={t_hit}) ***", flush=True)
                    if cost < best_ccx:
                        best_ccx = cost; best_high = tot_high
                        dest_plan.write_bytes(tmp_out.read_bytes())
                        best_info = dict(k=k, ccx=cost, high=tot_high, initial=pinfo["initial"], tail=tail_cost,
                                         planes=stat["planes"], grank=grank, p=p_anc, n_pref=n_use, cover=cname)
                    cur_lim = tail_cost - 1
    print(f"=== RESULT k={k}: best_ccx={best_ccx} best_high={best_high} ===", flush=True)
    return best_info


if __name__ == "__main__":
    npz_path = sys.argv[1]
    enc_dir = sys.argv[2]
    out_dir = sys.argv[3]
    use_fresh = sys.argv[4] == "fresh"
    ks = list(map(int, sys.argv[5:]))
    words = np.load(npz_path)["angle_words"]
    res = []
    for k in ks:
        r = run_k(k, words, enc_dir, out_dir, use_fresh=use_fresh)
        if r: res.append(r)
        (Path(out_dir) / "summary38_greedy.json").write_text(json.dumps(res, indent=2) + "\n")
