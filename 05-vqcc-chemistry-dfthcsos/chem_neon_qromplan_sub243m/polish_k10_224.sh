#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
WORK=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m
cd "$WORK/src"
"$PY" - <<'EOF'
import json
import numpy as np
from pathlib import Path
from random import Random
from holes_super import *

work = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m")
d = dict(np.load(work / "coded_super_v2_polish/factor.npz"))
w0 = d["angle_words"].astype(np.int64).copy()
tree = d["tree_edges"].astype(np.int64)
dead = deadmask(w0, tree)
k = 10
cache0 = Cache()
targets0 = wordcols(w0[:, k*5:k*5+5] ^ w0[:, k*5-5:k*5])
out, reach = basis(cache0, targets0)
r = len(out)
K, pure = c4kernel(targets0, out, reach)

out_dir = work / "coded_super_v2_polish"
for seed in [11, 22, 33, 44, 55]:
    rng0 = Random(seed + 1009 * k)
    best_V = None; best_sc = None
    for _ in range(256):
        Vc = mul(rng0.getrandbits(len(K)), K)
        if not (Vc >> 75): continue
        hh = paired_holes_for_V(w0, dead, k, reach, Vc, set())
        lens = sorted(len(x) for x in hh)
        sc = (sum(lens[12:]), lens[-5], sum(lens))
        if best_sc is None or sc > best_sc:
            best_sc = sc; best_V = Vc
    V = best_V
    holes0 = paired_holes_for_V(w0, dead, k, reach, V, set())
    lens0 = [len(x) for x in holes0]
    by_h = sorted(range(r), key=lambda i: (lens0[i], out[i] // 7, out[i]))
    # Put TWO of the 44-hole outputs ([21, 22]) at the end of Block 2 so b6_36_meet2 gets caps[-2]=120 >= 103!
    # Keep the OTHER two 44-hole outputs ([19, 20]) + three 20-hole outputs ([15, 16, 17]) in Block 3 (caps=[132,132,132,156,156] -> b5_33_last1 or b5_32_meet2!!)!
    idx = by_h[:6] + by_h[6:12] + [by_h[12], by_h[13], by_h[14], by_h[18], by_h[21], by_h[22]] + [by_h[15], by_h[16], by_h[17], by_h[19], by_h[20]]
    w = w0.copy(); targets = targets0.copy()
    rng = Random(seed * 997)
    cache = Narrow(V, Random(seed + 77 * k))
    pool = []; groups = []; ok_all = True
    for j in range(0, r, 6):
        sl = sorted(idx[j:j+6], key=lambda i: (lens0[i], out[i]//7, out[i]))
        b = len(sl)
        X = [mixed(targets[out[i]])[:75] for i in sl]
        need = sum((((pure[out[i]] & V).bit_count()) & 1) << u for u, i in enumerate(sl))
        hh_sl = [holes0[i] for i in sl]
        caps = [len(pool) + len(h) for h in hh_sl]
        res = None; how = ""
        if j == 0:
            for att in range(30):
                if att > 4:
                    a_s = rng.randrange(6); b_s = rng.randrange(6, 12)
                    idx[a_s], idx[b_s] = idx[b_s], idx[a_s]
                    sl = list(idx[:6])
                    need = sum((((pure[out[i]] & V).bit_count()) & 1) << u for u, i in enumerate(sl))
                res = c4solve([mixed(targets[out[i]]) for i in sl], need, pool, V, rng, 6, 1)
                if res: how = "c4_38"; break
        elif b == 6:
            if j == 12:
                res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 3, "meet2", effort=80)
                if res: how = "b6_36_meet2"
                if res is None:
                    res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 1, "direct", effort=40)
                    if res: how = "b6_37_dir"
            if res is None:
                res = c4solve([mixed(targets[out[i]]) for i in sl], need, pool, V, rng, 6, 20)
                if res: how = "c4_38"
        elif b == 5:
            # Try 32 (9+2 meet2!) then 33 (8+1 last1 or 7+2 meet2!)
            if min(caps) >= 131:
                res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 11, "meet2", effort=60)
                if res: how = "b5_32_meet2"
            if res is None:
                res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 9, "last1", effort=40)
                if res: how = "b5_33_last1"
            if res is None:
                res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 9, "meet2", effort=40)
                if res: how = "b5_33_meet2"
        if res is None:
            ok_all = False; break
        terms_out, masks, moves, tr = res
        apply_block_solution(sl, terms_out, masks, pool, holes0, reach, targets, w, dead, k)
        groups.append(dict(products=len(terms_out), how=how, caps=caps))
    if not ok_all:
        print(f"seed={seed}: failed", flush=True); continue
    tmp_p = out_dir / f"_k10_s{seed}.plan"
    cost = cache.compile(targets, pool, tmp_p)
    print(f"k=10 seed={seed}: CCX={cost} prods={[g['products'] for g in groups]} hows={[g['how'] for g in groups]}", flush=True)
    if cost <= 224:
        (out_dir / "angle_k_10.plan").write_bytes(tmp_p.read_bytes())
        d["angle_words"] = w
        np.savez(out_dir / "factor.npz", **d)
        print(f"  >>> HIT k=10 CCX={cost}!! <<<", flush=True)
        if cost <= 223:
            break
EOF
