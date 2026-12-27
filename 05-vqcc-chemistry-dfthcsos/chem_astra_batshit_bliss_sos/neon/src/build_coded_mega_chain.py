# SPDX-License-Identifier: Apache-2.0
"""Build unified coded_best_mega/ directory starting from coded_best_2250/factor.npz:
  - Keeps k=0..7 untouched (k=2:227, k=3:222, k=4:227, k=6:227, and uncoded k=0:253, k=1:251, k=5:251, k=7:251)!
  - Chain A (k=8 -> k=9 -> k=10):
      k=8:  226 (b6_35_2low_2c)
      k=9:  223 (b5_32_last1/dir)
      k=10: 223 (b6_36_lin1h1 + b5_32_lin2h1)
    (Note: k=11 will be re-compiled cleanly on the updated w[:, 50:55]!)
  - Chain B (k=12 -> k=13 -> k=14):
      k=12: 226 (b6_35_2low_1c)
      k=13: 222 (b5_31_hash2)
      k=14: 222 (10_common+1_lin+2_hash) or 223 (b5_32_dir)
  - Proves EVERY single modified coded loader immediately with prove_plan_pure (35-bit arbitrary-z)!
"""
import json, os, shutil, sys, time
from pathlib import Path
from random import Random
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
WORK = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))
os.chdir(SRC_DIR)

from holes_mega import *
from optimize_38_worker import prove_plan_pure


def solve_one_coded_mega(k, w_in, tree, out_dir, target_ccx, seed=303):
    w_orig = w_in.copy()
    dead = deadmask(w_orig, tree)
    forb = detect_forbidden_next_bits(w_orig, k)
    c0 = Cache()
    t0 = wordcols(w_orig[:, k*5:k*5+5] ^ w_orig[:, k*5-5:k*5])
    out, reach = basis(c0, t0)
    r = len(out)
    K, pure = c4kernel(t0, out, reach)
    rng0 = Random(seed + 1009 * k)
    best_V = None; best_sc = None
    n_v = 4096 if k in (10, 12, 14) else 2048
    for _ in range(n_v):
        Vc = mul(rng0.getrandbits(len(K)), K)
        if not (Vc >> 75): continue
        hh = paired_holes_for_V(w_orig, dead, k, reach, Vc, forb)
        ls = sorted(len(x) for x in hh)
        sc = (ls[-5], ls[-2], sum(ls[6:])) if r == 23 else (ls[-6], ls[-2], sum(ls[6:]))
        if best_sc is None or sc > best_sc:
            best_sc = sc; best_V = Vc
    V = best_V
    holes0 = paired_holes_for_V(w_orig, dead, k, reach, V, forb)
    lens0 = [len(x) for x in holes0]
    by_h = sorted(range(r), key=lambda i: (lens0[i], out[i]//7, out[i]))
    print(f"\n=== CHAIN k={k:2d} r={r} target={target_ccx} forb={sorted(forb)} holes={sorted(lens0)} ===", flush=True)

    for attempt_outer in range(4):
        if k == 10:
            idx = by_h[:6] + by_h[6:12] + [by_h[15],by_h[16],by_h[17],by_h[18],by_h[19],by_h[20]] + [by_h[12],by_h[13],by_h[14],by_h[21],by_h[22]]
        else:
            idx = list(by_h)
        w = w_orig.copy(); targets = t0.copy()
        rng = Random(seed + 7001 * k + 997 * attempt_outer)
        cache = Narrow(V, Random(77 * k + 19 + attempt_outer))
        pool = []; prods = []; hows = []; failed = False
        ts = time.time()

        for j in range(0, r, 6):
            sl = sorted(idx[j:j+6], key=lambda i: (lens0[i], out[i]//7, out[i]))
            b = len(sl)
            X = [mixed(targets[out[i]])[:75] for i in sl]
            need = sum((((pure[out[i]] & V).bit_count()) & 1) << u for u, i in enumerate(sl))
            hh_sl = [holes0[i] for i in sl]
            caps = [len(pool) + len(h) for h in hh_sl]
            min_c, max_c = min(caps), max(caps)
            res = None; how = ""

            if j == 0:
                for att in range(30):
                    t = c4solve([mixed(targets[out[i]]) for i in sl], need, pool, V, rng, 6, 1)
                    if t: res = t; how = "c4_38"; break
                    if att >= 4:
                        a_s = rng.randrange(6); b_s = rng.randrange(6, 12)
                        idx[a_s], idx[b_s] = idx[b_s], idx[a_s]
                        sl = list(idx[:6])
                        need = sum((((pure[out[i]] & V).bit_count()) & 1) << u for u, i in enumerate(sl))
            elif b == 6:
                if j == 18 and k == 8 and min_c >= 176 and caps[-2] >= 200:
                    res = solve_b6_2low_mega(X, need, pool, hh_sl, V, rng, 5, 2, 2, 1, effort=40, lin_tries=20)
                    if res: how = "b6_35_2low_2c"
                if res is None and j == 18 and k == 12 and min_c >= 163 and caps[-2] >= 188:
                    res = solve_b6_2low_mega(X, need, pool, hh_sl, V, rng, 5, 1, 2, 2, effort=6, lin_tries=8000)
                    if res: how = "b6_35_2low_1c"
                if res is None and min_c >= 115:
                    res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 3, "direct", effort=35)
                    if res: how = "b6_36_dir"
                if res is None and min_c >= 101 and max_c >= 113:
                    res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 3, "last1", effort=45)
                    if res: how = "b6_36_last1"
                if res is None and min_c >= 89 and caps[-2] >= 104:
                    res = solve_b6_1low_lin1h1(X, need, pool, hh_sl, V, rng, effort=35, lin_tries=25)
                    if res: how = "b6_36_lin1h1"
                if res is None and min_c >= 89:
                    res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 1, "direct", effort=35)
                    if res: how = "b6_37_dir"
                if res is None:
                    t = c4solve([mixed(targets[out[i]]) for i in sl], need, pool, V, rng, 6, 25)
                    if t: res = t; how = "c4_38"
            elif b == 5:
                if k == 13 and min_c >= 165 and caps[-2] >= 172:
                    res = solve_b5_mega(X, need, pool, hh_sl, V, rng, 13, 11, 0, 2, effort=250, lin_tries=1)
                    if res: how = "b5_31_hash2"
                if res is None and k == 14 and target_ccx <= 222 and min_c >= 150 and caps[-2] >= 170:
                    res = solve_b5_mega(X, need, pool, hh_sl, V, rng, 13, 10, 1, 2, effort=4, lin_tries=6000)
                    if res: how = "b5_31_10c1l2h"
                if res is None and min_c >= 165:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 11, "direct", effort=35)
                    if res: how = "b5_32_dir"
                if res is None and min_c >= 150 and max_c >= 162:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 11, "last1", effort=40)
                    if res: how = "b5_32_last1"
                if res is None and min_c >= 120 and caps[-2] >= 152:
                    res = solve_b5_mega(X, need, pool, hh_sl, V, rng, 11, 8, 2, 1, effort=40, lin_tries=20)
                    if res: how = "b5_32_lin2h1"
                if res is None and min_c >= 135:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 9, "direct", effort=30)
                    if res: how = "b5_33_dir"

            if res is None:
                failed = True; break
            terms_out, masks, moves, tr = res
            apply_block_solution(sl, terms_out, masks, pool, holes0, reach, targets, w, dead, k)
            prods.append(len(terms_out)); hows.append(f"{how}[t={tr}]")

        if failed:
            print(f"  attempt {attempt_outer} failed at j={j}", flush=True)
            continue

        tmp = Path(out_dir) / f"_chain_k_{k}.plan"
        ccx = cache.compile(targets, pool, tmp)
        diff = w != w_orig
        assert not np.any(diff & ~dead), "Modified LIVE cell!"
        dk = w[:, 5*k:5*k+5] ^ w[:, 5*k-5:5*k]
        pr = prove_plan_pure(tmp, dk)
        assert pr["ccx"] == ccx and pr["word_controls"] == 0 and pr["z_pow"] == 0 and pr["qubits"] <= 128
        print(f"  [att={attempt_outer}] PROVED k={k:2d}: CCX={ccx} prods={prods} hows={hows} Q={pr['qubits']} edits={int(diff.sum())} ({time.time()-ts:.1f}s)", flush=True)
        if ccx <= target_ccx:
            (Path(out_dir) / f"angle_k_{k}.plan").write_bytes(tmp.read_bytes())
            return ccx, w, dict(k=k, ccx=ccx, prods=prods, hows=hows, qubits=pr["qubits"], edits=int(diff.sum()))
    raise RuntimeError(f"k={k} did not hit target {target_ccx}")


def main():
    src = WORK / "coded_best_2250"
    dst = WORK / "coded_best_mega"
    dst.mkdir(exist_ok=True, parents=True)
    # Copy untouched coded plans k=2,3,4,6
    for k in [2, 3, 4, 6]:
        shutil.copyfile(src / f"angle_k_{k}.plan", dst / f"angle_k_{k}.plan")
    d = dict(np.load(src / "factor.npz"))
    w = d["angle_words"].astype(np.int64).copy()
    tree = d["tree_edges"].astype(np.int64)

    reps = []
    # Chain A: k=8(226) -> k=9(223) -> k=10(223)
    # Chain B: k=12(226) -> k=13(222) -> k=14(223 or 222!)
    k14_tgt = int(sys.argv[1]) if len(sys.argv) > 1 else 223
    for k, tgt in [(8, 226), (9, 223), (10, 223), (12, 226), (13, 222), (14, k14_tgt)]:
        ccx, w, rep = solve_one_coded_mega(k, w, tree, dst, tgt)
        reps.append(rep)
        d["angle_words"] = w
        np.savez(dst / "factor.npz", **d)

    # Final audit of ALL 10 coded plans against unified factor.npz!
    tot = 0
    print("\n=== UNIFIED CODED_BEST_MEGA AUDIT ===", flush=True)
    for k in CODED:
        p = dst / f"angle_k_{k}.plan"
        dk = w[:, 5*k:5*k+5] ^ w[:, 5*k-5:5*k]
        pr = prove_plan_pure(p, dk)
        tot += pr["ccx"]
        print(f"  k={k:2d}: CCX={pr['ccx']} Q={pr['qubits']} wc={pr['word_controls']} zp={pr['z_pow']} PROVED!", flush=True)
    print(f"=== TOTAL CODED (10 loaders) = {tot} CCX! ===", flush=True)
    (dst / "summary.json").write_text(json.dumps(dict(total=tot, updated=reps), indent=2) + "\n")


if __name__ == "__main__":
    main()
