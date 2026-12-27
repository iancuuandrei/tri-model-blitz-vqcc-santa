# SPDX-License-Identifier: Apache-2.0
"""Fast, focused 3|8 optimizer EXCLUSIVELY on 96-piece (or shorter!) covers from super_planes_v2/.
Hunts for init <= 84 (junk <= 4 or cuts <= 53) across multiple 96-piece covers with pow2=21,
then runs fast exacttail.dll (p=4, n_pref in (32, 30, 34)) to lock tail=67!
Proves every winning plan immediately with prove_plan_pure!
"""
import json, os, sys, time
from ctypes import CDLL, c_int, c_uint64
from pathlib import Path
from random import Random
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
WORK = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))
os.chdir(SRC_DIR)

from optimize_38_worker import *


def load_short_covers(k, planes_dir):
    pf = Path(planes_dir) / f"{k}.jsonl"
    covers = []
    for idx, line in enumerate(pf.read_text().splitlines()):
        if not line.strip(): continue
        sd, waste, terms = json.loads(line)
        # Filter out any dummy terms with s==0
        clean = [t for t in terms if t[-1]]
        covers.append((len(clean), waste, f"sp2_{sd}", clean))
    covers.sort(key=lambda x: (x[0], x[1]))
    min_p = covers[0][0]
    return [c for c in covers if c[0] == min_p]


def run_loader_96(k, words, planes_dir, out_dir, n_trials=8, target_init=84, seed=4000):
    out_dir = Path(out_dir); out_dir.mkdir(exist_ok=True, parents=True)
    covers = load_short_covers(k, planes_dir)
    n_p = covers[0][0]
    print(f"\n=== POLISH96 k={k} ({len(covers)} covers at min_pieces={n_p}) ===", flush=True)

    # Check existing best in out_dir
    dest_plan = out_dir / f"angle_k_{k}.plan"
    best_ccx = 9999
    if dest_plan.exists():
        best_ccx = sum(l.startswith("s ") for l in dest_plan.read_text().splitlines())
        print(f"  existing best k={k}: CCX={best_ccx}", flush=True)

    prefixes = []
    for ti in range(n_trials):
        _, waste, cname, terms = covers[ti % len(covers)]
        # Alternate goal=27 (default) and goal=26 (sometimes hits init=84 with 52 cuts + 6 junk!)
        goal = 27 if ti % 4 != 3 else 26
        pow2 = 21 if ti < 6 else 22
        rng = Random(seed + 10007 * k + 313 * ti)
        tmpl, linfo = layout(terms, goal, 300000, rng.getrandbits(30))
        t0 = time.time()
        q_init, events, pinfo = build_prefix_only(tmpl, goal, rng, pow2=pow2, protect=5)
        if q_init is None:
            continue
        fl = pinfo["initial"] + 67 + 4 + n_p + (2 if k == 0 else 0)
        print(f"  [k={k:2d} t={ti} {cname} g={goal} p2={pow2}] init={pinfo['initial']} (junk={pinfo['junk']} cuts={pinfo['cuts']}) floor={fl} ({time.time()-t0:.1f}s)", flush=True)
        prefixes.append((pinfo["initial"], ti, cname, tmpl, q_init, events, pinfo))
        if pinfo["initial"] <= target_init:
            print(f"  >>> HIT TARGET init={pinfo['initial']} ON k={k}! <<<", flush=True)
            break

    prefixes.sort(key=lambda x: x[0])
    fn = CDLL(str((SRC_DIR / ("exacttail.dll" if os.name == "nt" else "exacttail.so")).resolve())).chronology
    def array(a):
        return (c_uint64 * (len(a) * 3))(*(m for x in a for m in (x & ((1 << 64) - 1), (x >> 64) & ((1 << 64) - 1), x >> 128)))
    delta_k = words[:, 5 * k : 5 * k + 5] ^ (words[:, 5 * k - 5 : 5 * k] if k else 0)

    for init_c, ti, cname, tmpl, q_init, events, pinfo in prefixes[:3]:
        fl = init_c + 67 + 4 + n_p + (2 if k == 0 else 0)
        if fl >= best_ccx:
            break
        pref_path = out_dir / f"_p96_k{k}_{ti}.plan"
        lines = ["plan 1", "sel 11", "words 5 7", "scratch 81",
                 "s 46 = 0 * 1", "s 47 = 0 * 2", "s 48 = 1 * 2", "s 49 = 46 * 2"] + [s for s, _, _ in events]
        pref_path.write_text("\n".join(lines) + "\n")

        S = span(q_init.values())
        free = [t for t in tmpl if solve(S, t[2]) is not None and solve(S, t[3]) is not None]
        rest = [t for t in tmpl if not (solve(S, t[2]) is not None and solve(S, t[3]) is not None)]
        Q = inter([*FREE, *quad], list(q_init.values()))
        Ta = span(FREE); buf = [x for x in Q if add(Ta, x, 0) is None]
        rng = Random(seed + 55555 + 97 * k + ti * 19)

        for n_pref in (32, 30, 34, 28):
            rest_sh = list(rest); rng.shuffle(rest_sh)
            n_use = min(n_pref, max(8, len(rest_sh) - 4))
            order, features = right_kernel(list(q_init.values()), rest_sh, rng.getrandbits(30), 60000, n_use)
            H = [h for _, _, x, y, _ in order for h in (x, y)]
            quot = features["quotient"]
            p_anc = 4
            if len(buf) < p_anc: continue
            max_tail = min(quot + 3, best_ccx - init_c - 4 - n_p - (2 if k == 0 else 0) - 1)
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
                tmp_out = out_dir / f"_tmp96_k{k}.plan"
                cost, stat = compile38(k, free + order, words, tmp_out, Random(rng.getrandbits(30)),
                                       len(free), 0, p_anc, 77, pref_path, v[:p_anc], iter(v[p_anc:]))
                assert cost is not None
                if cost < best_ccx:
                    pr = prove_plan_pure(tmp_out, delta_k)
                    assert pr["ccx"] == cost and pr["word_controls"] == 0 and pr["z_pow"] == 0 and pr["qubits"] <= 128
                    best_ccx = cost
                    dest_plan.write_bytes(tmp_out.read_bytes())
                    rec = dict(k=k, ccx=cost, high=init_c + tail_cost, initial=init_c, tail=tail_cost,
                               planes=stat["planes"], p=p_anc, n_pref=n_use, cover=cname,
                               qubits=pr["qubits"], ops=pr["ops"])
                    (out_dir / f"best38_k_{k}.json").write_text(json.dumps(rec, indent=2) + "\n")
                    print(f"  >>> PROVED NEW BEST k={k:2d}: CCX={cost} (init={init_c}+tail={tail_cost}={init_c+tail_cost}, planes={stat['planes']}, Q={pr['qubits']}) <<<", flush=True)
                cur_lim = tail_cost - 1
            if best_ccx == fl:
                break
    print(f"=== DONE k={k:2d}: best_ccx={best_ccx} ===", flush=True)
    return best_ccx


if __name__ == "__main__":
    npz_path = sys.argv[1]
    planes_dir = sys.argv[2]
    out_dir = sys.argv[3]
    n_trials = int(sys.argv[4])
    ks = list(map(int, sys.argv[5:]))
    words = np.load(npz_path)["angle_words"].astype(np.int64)
    tot = 0
    for k in ks:
        tot += run_loader_96(k, words, planes_dir, out_dir, n_trials=n_trials)
    print(f"ALL DONE ks={ks}: sum={tot}", flush=True)
