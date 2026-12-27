import json, random, sys, os
from pathlib import Path
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m/src")
os.chdir("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m/src")
from window import *

enc = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_encoded_fullxor_sub243m")
for k in [7, 0, 1, 5, 11]:
    terms = [t for t in extract(str(enc / f"seed/initial38_27/angle_k_{k}.plan"))[0] if t[2] not in FREE + [0] or t[3] not in FREE + [0]]
    S0 = span(FREE + quad)
    pairs = []
    for _, _, u, v, _ in terms:
        ru, rv = u, v
        for b in sorted(S0, reverse=True):
            if (ru >> b) & 1: ru ^= S0[b][0]
            if (rv >> b) & 1: rv ^= S0[b][0]
        pairs.append((ru, rv))
    n = len(pairs)
    # Check rank of ALL n pairs mod (FREE+quad)
    S_all = {}
    for u, v in pairs:
        add(S_all, u, 0); add(S_all, v, 0)
    rng = random.Random(42)
    best_r = 999
    for _ in range(3000):
        idx = rng.sample(range(n), 27)
        S = {}
        for i in idx:
            add(S, pairs[i][0], 0); add(S, pairs[i][1], 0)
        if len(S) < best_r: best_r = len(S)
    # Greedy: start from a pair and add plane adding min rank
    best_g = 999
    for st in range(min(n, 30)):
        S = {}; chosen = {st}
        add(S, pairs[st][0], 0); add(S, pairs[st][1], 0)
        while len(chosen) < 27:
            best_i = None; best_add = 9
            for i in range(n):
                if i in chosen: continue
                T = S.copy()
                a = (1 if add(T, pairs[i][0], 0) is None else 0) + (1 if add(T, pairs[i][1], 0) is None else 0)
                if a < best_add:
                    best_add = a; best_i = i
                    if a == 0: break
            chosen.add(best_i)
            add(S, pairs[best_i][0], 0); add(S, pairs[best_i][1], 0)
        if len(S) < best_g: best_g = len(S)
    # Also check: how many planes can be covered inside rank <= 45, 48, 50, 51?
    # And check dual-based rank!
    # Wait: if we pick 27 planes via greedy, what is their rank mod FREE vs mod FREE+quad?
    print(f"k={k:2d} (n={n}, total_mod_fq={len(S_all)}): rand27_min={best_r}/54, greedy27_min={best_g}/54", flush=True)
