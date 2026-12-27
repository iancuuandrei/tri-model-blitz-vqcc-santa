# SPDX-License-Identifier: Apache-2.0
"""Multi-seed 3|8 optimizer for coded_best_2250/factor.npz:
  1. Generates `n_covers` fresh 3|8 covers via fast_plane38 (picking minimum piece count, e.g. 96!).
  2. Runs multi-seed steer.py initial-cache search (budget 2^21, goal=27 & 26, layout 300k trials + greedy min-rank)
     to beat run27's single-seed initial=85..87 down to 83..85!
  3. Runs exacttail.so chronology (p=4 and p=3, 3500 tests, n_pref in (30, 32, 34)) on the best prefixes
     to achieve tail=67 == quotient (0 wasted tail creations!).
  4. Immediately verifies every winning plan with emit.emit() + emit.prove()!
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

def prove_plan_pure(plan_path, table):
    """Exact 35-bit arbitrary-z symbolic Full-XOR prover directly on plan text (no kickmix needed!)."""
    n = len(table); full = (1 << n) - 1
    lines_txt = Path(plan_path).read_text().splitlines()
    scratch = int(next(l.split()[1] for l in lines_txt if l.startswith("scratch ")))
    assert 0 < scratch <= 81
    num_q = 46 + scratch + 1
    assert num_q <= 128
    vals = [0] * num_q
    for i in range(11):
        vals[i] = int.from_bytes(np.packbits((np.arange(n) >> i) & 1, bitorder="little").tobytes(), "little")
    for i in range(35):
        vals[11 + i] = 1 << (n + i)
    desired = vals.copy()
    for i in range(35):
        desired[11 + i] ^= int.from_bytes(np.packbits((table[:, i // 7] >> (i % 7)) & 1, bitorder="little").tobytes(), "little")
    made = {}; ccx = 0; dst = set(range(11, 46))
    def eval_form(toks):
        v = 0
        for tk in toks:
            if tk == "~": v ^= full
            else:
                q = int(tk)
                assert q not in dst, "word control!"
                v ^= vals[q]
        assert v <= full
        return v
    for raw in lines_txt:
        p = raw.split("#")[0].split()
        if not p or p[0] in ("plan", "sel", "words", "scratch"): continue
        op = p[0]; t = int(p[1])
        if op == "s":
            j = p.index("*"); k_i = p.index(">") if ">" in p else len(p)
            a, b, fan = p[3:j], p[j + 1 : k_i], [int(x) for x in p[k_i + 1 :]]
            prod = eval_form(a) & eval_form(b)
            ccx += 1
            if t >= 46:
                assert not fan and vals[t] == 0
                made[t] = (a, b)
                vals[t] ^= prod
            else:
                for q in [t, *fan]:
                    assert q in dst
                    vals[q] ^= prod
        elif op == "c":
            assert t not in dst
            for q in [int(x) for x in p[3:]]: vals[q] ^= vals[t]
        elif op == "l":
            v = 0
            if "~" in p: v ^= full
            for tk in p[p.index("=") + 1 :]:
                q = int(tk)
                assert q not in dst
                v ^= vals[q]
            vals[t] ^= v
        elif op == "e":
            a, b = made.pop(t)
            assert vals[t] == (eval_form(a) & eval_form(b))
            vals[t] = 0
        elif op == "m":
            assert t >= 46 and vals[t] <= full
            # Verify measurement sign correction equals vals[t] identically!
            fix = 0
            for term in p[3:]:
                if term == "~": fix ^= full
                elif "." in term:
                    q1, q2 = map(int, term.split("."))
                    assert q1 not in dst and q2 not in dst
                    fix ^= (vals[q1] & vals[q2])
                else:
                    q1 = int(term)
                    assert q1 not in dst
                    fix ^= vals[q1]
            assert fix == vals[t], f"phase mismatch on m {t}"
            vals[t] = 0; made.pop(t, None)
        else:
            raise ValueError(f"Unsupported {raw}")
    assert vals == desired, "truth-table mismatch!"
    return dict(ccx=ccx, qubits=num_q, z_pow=0, word_controls=0, ops=len(lines_txt))


def generate_covers(k, words, n_covers, seed_base, enc_dir=None, include_existing=False):
    bin_p = str(WORK / ("win_bin/fast_plane38.exe" if os.name == "nt" else "bin/fast_plane38"))
    env = os.environ.copy()
    if os.name == "nt":
        env["PATH"] = r"C:\Strawberry\c\bin;" + env.get("PATH", "")
    dk = words[:, 5 * k : 5 * k + 5] ^ (words[:, 5 * k - 5 : 5 * k] if k else 0)
    inp = np.ascontiguousarray(dk, np.uint8).tobytes()
    t0 = time.time()
    p = subprocess.Popen([bin_p, str(n_covers), str(seed_base)], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    out, _ = p.communicate(inp)
    assert p.returncode == 0
    cands = []
    hist = {}
    for i, line in enumerate(out.decode().splitlines()):
        v = line.split()
        dim_r, waste, n_p = int(v[0]), int(v[1]), int(v[2])
        hist[n_p] = hist.get(n_p, 0) + 1
        terms = [(int(y), int(z), int(a, 16), int(b, 16), int(s))
                 for y, z, a, b, s in zip(*[v[u::5] for u in range(3, 8)])]
        cands.append((len(terms), waste, f"fp_{seed_base+i}", terms))
    if include_existing and enc_dir is not None:
        enc_dir = Path(enc_dir)
        sp = enc_dir / f"seed/initial38_27/angle_k_{k}.plan"
        if sp.exists():
            ts = [t for t in extract(str(sp))[0] if t[2] not in FREE + [0] or t[3] not in FREE + [0]]
            cands.append((len(ts), 0, "seed", ts))
        pf = enc_dir / f"planes/{k}.jsonl"
        if pf.exists():
            for idx, l in enumerate(pf.read_text().splitlines()):
                if l.strip():
                    ts = [t for t in json.loads(l)[-1] if t[-1]]
                    cands.append((len(ts), 1, f"old_{idx}", ts))
    cands.sort(key=lambda x: (x[0], x[1]))
    print(f"[k={k:2d}] generated {n_covers} covers in {time.time()-t0:.1f}s: min_pieces={cands[0][0]}, hist={dict(sorted(hist.items()))}", flush=True)
    return cands


def build_prefix_only(terms, goal, rng, pow2=21, protect=5, cap=77):
    """Exact steer.py prefix builder (stops the instant all Z are covered and len(q)==86!)."""
    q = qbase.copy()
    events = []
    junk = 0
    cuts = 0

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

    budget = 1 << pow2
    while True:
        S = span(q.values())
        if all(solve(S, x) is not None for x in Z):
            if len(q) == cap + 9:
                break
            # Fill remaining slots from next planes
            goal += 1
            Z = allneeds[: min(len(allneeds), goal * 2)]
            continue
        if len(q) == cap + 9:
            release(anchors + Z + allneeds[goal * 2 :])
        W = list(q.values())
        p = steer_once(W, Z, rng, budget)
        if p is not None:
            create(p[0], p[1]); cuts += 1
        else:
            junk += 1
            if junk > 12:
                return None, None, dict(initial=999, junk=junk, cuts=cuts)
            while True:
                a, b = (rng.getrandbits(len(q)) & ~1 for _ in range(2))
                if solve(span(W + Z), mul(a, W) & mul(b, W)) is None:
                    break
            create(a, b)
    initial = sum(t is not None for _, t, _ in events)
    return q, events, dict(initial=initial, junk=junk, cuts=cuts, goal=goal)


def optimize_loader(k, words, out_dir, enc_dir, n_covers=16, n_prefix_trials=5, include_existing=False, seed=700):
    out_dir = Path(out_dir); out_dir.mkdir(exist_ok=True, parents=True)
    cands = generate_covers(k, words, n_covers, seed + 1000 * k, enc_dir, include_existing)

    # Phase 1: Build n_prefix_trials candidate prefixes (picking shortest covers!) and keep the lowest-initial ones!
    prefixes = []
    for ti in range(n_prefix_trials):
        n_p, waste, cname, terms = cands[ti % min(len(cands), 4)]
        goal = 27 if ti != 3 else 26
        pow2 = 21 if ti < 3 else 20
        rng = Random(seed + 9929 * k + 137 * ti)
        tmpl, linfo = layout(terms, goal, 250000, rng.getrandbits(30))
        t0 = time.time()
        q_init, events, pinfo = build_prefix_only(tmpl, goal, rng, pow2=pow2, protect=5)
        if q_init is None:
            print(f"  [k={k:2d} pref {ti} {cname} p={n_p} g={goal}] aborted junk={pinfo['junk']}", flush=True)
            continue
        # Score = initial + n_p (exact theoretical floor if tail == 67!)
        fl_score = pinfo["initial"] + 67 + 4 + n_p + (2 if k == 0 else 0)
        print(f"  [k={k:2d} pref {ti} {cname} p={n_p} g={goal} pow2={pow2}] init={pinfo['initial']} (junk={pinfo['junk']}, cuts={pinfo['cuts']}) -> floor_CCX={fl_score} ({time.time()-t0:.1f}s)", flush=True)
        prefixes.append((fl_score, pinfo["initial"], n_p, ti, cname, tmpl, q_init, events, pinfo))

    prefixes.sort(key=lambda x: (x[0], x[1]))

    # Phase 2: Run exacttail on the top 3 prefixes (lowest floor_CCX first!)
    fn = CDLL(str((SRC_DIR / ("exacttail.dll" if os.name == "nt" else "exacttail.so")).resolve())).chronology
    def array(a):
        return (c_uint64 * (len(a) * 3))(*(m for x in a for m in (x & ((1 << 64) - 1), (x >> 64) & ((1 << 64) - 1), x >> 128)))

    delta_k = words[:, 5 * k : 5 * k + 5] ^ (words[:, 5 * k - 5 : 5 * k] if k else 0)
    dest_plan = out_dir / f"angle_k_{k}.plan"
    best_ccx = 9999
    best_rec = None

    for fl_score, init_c, n_p, ti, cname, tmpl, q_init, events, pinfo in prefixes[:3]:
        if fl_score >= best_ccx:
            break
        pref_path = out_dir / f"_pref_k{k}_{ti}.plan"
        lines = ["plan 1", "sel 11", "words 5 7", "scratch 81",
                 "s 46 = 0 * 1", "s 47 = 0 * 2", "s 48 = 1 * 2", "s 49 = 46 * 2"] + [s for s, _, _ in events]
        pref_path.write_text("\n".join(lines) + "\n")

        S = span(q_init.values())
        free = [t for t in tmpl if solve(S, t[2]) is not None and solve(S, t[3]) is not None]
        rest = [t for t in tmpl if not (solve(S, t[2]) is not None and solve(S, t[3]) is not None)]
        Q = inter([*FREE, *quad], list(q_init.values()))
        Ta = span(FREE); buf = [x for x in Q if add(Ta, x, 0) is None]
        rng = Random(seed + 17017 + 97 * k + ti * 31)

        for n_pref in (32, 30, 34):
            rest_sh = list(rest); rng.shuffle(rest_sh)
            n_use = min(n_pref, max(8, len(rest_sh) - 4))
            order, features = right_kernel(list(q_init.values()), rest_sh, rng.getrandbits(30), 60000, n_use)
            H = [h for _, _, x, y, _ in order for h in (x, y)]
            quot = features["quotient"]
            for p_anc in (4, 3):
                if len(buf) < p_anc: continue
                max_tail = min(quot + 4, best_ccx - init_c - 4 - n_p - (2 if k == 0 else 0) - 1)
                if max_tail < quot: continue
                cur_lim = max_tail
                while cur_lim >= quot:
                    out = (c_uint64 * (3 * 240))(); hist = (c_int * 81)()
                    t_hit = fn(array(list(q_init.values())), len(q_init), array(H), len(H),
                               array(buf), len(buf), p_anc, 3500, rng.getrandbits(31), cur_lim, out, hist)
                    if not t_hit:
                        break
                    tail_cost = int(hist[80])
                    v = [sum(int(out[3 * i + j]) << (64 * j) for j in range(3)) for i in range(p_anc + tail_cost)]
                    tmp_out = out_dir / f"_tmp_k{k}.plan"
                    cost, stat = compile38(k, free + order, words, tmp_out, Random(rng.getrandbits(30)),
                                           len(free), 0, p_anc, 77, pref_path, v[:p_anc], iter(v[p_anc:]))
                    assert cost is not None
                    if cost < best_ccx:
                        # Immediately prove full-XOR!
                        pr = prove_plan_pure(tmp_out, delta_k)
                        assert pr["ccx"] == cost and pr["word_controls"] == 0 and pr["z_pow"] == 0 and pr["qubits"] <= 128
                        best_ccx = cost
                        dest_plan.write_bytes(tmp_out.read_bytes())
                        best_rec = dict(k=k, ccx=cost, high=init_c + tail_cost, initial=init_c, tail=tail_cost,
                                        planes=stat["planes"], p=p_anc, n_pref=n_use, cover=cname,
                                        qubits=pr["qubits"], ops=pr["ops"])
                        print(f"  >>> PROVED NEW BEST k={k:2d}: CCX={cost} (init={init_c} + tail={tail_cost} = {init_c+tail_cost}, planes={stat['planes']}, Q={pr['qubits']}, p={p_anc}) <<<", flush=True)
                    cur_lim = tail_cost - 1
            if best_ccx == fl_score:
                break
    assert best_rec is not None, f"Failed to find valid 3|8 schedule for k={k}"
    (out_dir / f"best38_k_{k}.json").write_text(json.dumps(best_rec, indent=2) + "\n")
    return best_rec


if __name__ == "__main__":
    npz_path = sys.argv[1]
    out_dir = sys.argv[2]
    enc_dir = sys.argv[3]
    n_covers = int(sys.argv[4])
    n_pref = int(sys.argv[5])
    inc_old = sys.argv[6] == "1"
    ks = list(map(int, sys.argv[7:]))
    words = np.load(npz_path)["angle_words"].astype(np.int64)
    recs = []
    for k in ks:
        r = optimize_loader(k, words, out_dir, enc_dir, n_covers=n_covers, n_prefix_trials=n_pref, include_existing=inc_old)
        recs.append(r)
    print(f"WORKER DONE ks={ks}: sum={sum(r['ccx'] for r in recs)} -> {[(r['k'], r['ccx']) for r in recs]}", flush=True)
