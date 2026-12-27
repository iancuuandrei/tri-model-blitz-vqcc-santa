# SPDX-License-Identifier: Apache-2.0
"""Deep g=27 ONLY (pow2=22, 4M Gray steps!) optimizer for 96-piece covers!
Because g=27 leaves rest=69 (2*69 - 73 = 65 <= 67), exacttail.dll hits tail=67 in < 2s!
Targets init <= target_init (84 -> 251/253 CCX, 83 -> 250/252 CCX!).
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

from polish_all5_96 import load_short_covers
from optimize_38_worker import *


def deep_g27(k, words, planes_dir, out_dir, target_init=84, max_trials=10, pow2=22, seed=8000):
    out_dir = Path(out_dir); out_dir.mkdir(exist_ok=True, parents=True)
    covers = load_short_covers(k, planes_dir)
    n_p = covers[0][0]
    dest_plan = out_dir / f"angle_k_{k}.plan"
    best_ccx = sum(l.startswith("s ") for l in dest_plan.read_text().splitlines()) if dest_plan.exists() else 9999
    target_ccx = target_init + 67 + 4 + n_p + (2 if k == 0 else 0)
    print(f"\n=== DEEP_G27 k={k} (min_p={n_p}, cur_best={best_ccx}, target_init={target_init} -> target_ccx={target_ccx}) ===", flush=True)
    if best_ccx <= target_ccx:
        print(f"  Already at {best_ccx} <= {target_ccx}, skipping!", flush=True)
        return best_ccx

    fn = CDLL(str((SRC_DIR / ("exacttail.dll" if os.name == "nt" else "exacttail.so")).resolve())).chronology
    def array(a):
        return (c_uint64 * (len(a) * 3))(*(m for x in a for m in (x & ((1 << 64) - 1), (x >> 64) & ((1 << 64) - 1), x >> 128)))
    delta_k = words[:, 5 * k : 5 * k + 5] ^ (words[:, 5 * k - 5 : 5 * k] if k else 0)

    for ti in range(max_trials):
        _, waste, cname, terms = covers[ti % len(covers)]
        rng = Random(seed + 13007 * k + 577 * ti)
        # Try g=27 always (sometimes g=28? No, g=27 is optimal: 54 cuts, rest=69 -> tail=67!)
        goal = 27
        tmpl, linfo = layout(terms, goal, 400000, rng.getrandbits(30))
        t0 = time.time()
        q_init, events, pinfo = build_prefix_only(tmpl, goal, rng, pow2=pow2, protect=5)
        if q_init is None:
            continue
        init_c = pinfo["initial"]
        fl = init_c + 67 + 4 + n_p + (2 if k == 0 else 0)
        print(f"  [k={k:2d} t={ti} {cname} g=27 p2={pow2}] init={init_c} (junk={pinfo['junk']} cuts={pinfo['cuts']}) floor={fl} ({time.time()-t0:.1f}s)", flush=True)
        if fl >= best_ccx:
            continue

        # Immediately solve exacttail for this winning prefix!
        pref_path = out_dir / f"_dp27_k{k}_{ti}.plan"
        lines = ["plan 1", "sel 11", "words 5 7", "scratch 81",
                 "s 46 = 0 * 1", "s 47 = 0 * 2", "s 48 = 1 * 2", "s 49 = 46 * 2"] + [s for s, _, _ in events]
        pref_path.write_text("\n".join(lines) + "\n")
        S = span(q_init.values())
        free = [t for t in tmpl if solve(S, t[2]) is not None and solve(S, t[3]) is not None]
        rest = [t for t in tmpl if not (solve(S, t[2]) is not None and solve(S, t[3]) is not None)]
        Q = inter([*FREE, *quad], list(q_init.values()))
        Ta = span(FREE); buf = [x for x in Q if add(Ta, x, 0) is None]

        for n_pref in (32, 30, 34):
            rest_sh = list(rest); rng.shuffle(rest_sh)
            n_use = min(n_pref, max(8, len(rest_sh) - 4))
            order, features = right_kernel(list(q_init.values()), rest_sh, rng.getrandbits(30), 60000, n_use)
            H = [h for _, _, x, y, _ in order for h in (x, y)]
            quot = features["quotient"]
            p_anc = 4
            if len(buf) < p_anc: continue
            out = (c_uint64 * (3 * 240))(); hist = (c_int * 81)()
            t_hit = fn(array(list(q_init.values())), len(q_init), array(H), len(H),
                       array(buf), len(buf), p_anc, 3500, rng.getrandbits(31), quot, out, hist)
            if not t_hit:
                continue
            tail_cost = int(hist[80])
            v = [sum(int(out[3 * i + j]) << (64 * j) for j in range(3)) for i in range(p_anc + tail_cost)]
            tmp_out = out_dir / f"_tmpdp_k{k}.plan"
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
                break
        if best_ccx <= target_ccx:
            break
    return best_ccx


if __name__ == "__main__":
    npz_path = sys.argv[1]
    planes_dir = sys.argv[2]
    out_dir = sys.argv[3]
    target_init = int(sys.argv[4])
    max_trials = int(sys.argv[5])
    pow2 = int(sys.argv[6])
    ks = list(map(int, sys.argv[7:]))
    words = np.load(npz_path)["angle_words"].astype(np.int64)
    for k in ks:
        deep_g27(k, words, planes_dir, out_dir, target_init=target_init, max_trials=max_trials, pow2=pow2)
