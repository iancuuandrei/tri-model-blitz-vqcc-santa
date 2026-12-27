# SPDX-License-Identifier: Apache-2.0
"""Read-only fast probe: test randomized greedy-suffix + a5/a4 + d_target=20 on all 5 3+8 leaders (k=0,1,5,7,11)."""
import time
import numpy as np
from compiler_38 import (
    extract_38_delta,
    solve_38_paired_writes,
    _v_to_int,
    _bit_basis_build,
    _bit_basis_solve,
)

def fast_reduce(piv, x):
    v = x
    while v:
        b = (v & -v).bit_length() - 1
        if b in piv:
            v ^= piv[b]
        else:
            return v, b
    return 0, -1

def fast_add_count(piv, F, G):
    v1, b1 = fast_reduce(piv, F)
    if v1 == 0:
        v2, _ = fast_reduce(piv, G)
        return 0 if v2 == 0 else 1
    # F adds pivot at b1; check G against piv + {b1: v1}
    v2 = G
    while v2:
        b = (v2 & -v2).bit_length() - 1
        if b in piv:
            v2 ^= piv[b]
        elif b == b1:
            v2 ^= v1
        else:
            return 2
    return 1

def fast_insert(piv, x):
    v, b = fast_reduce(piv, x)
    if v:
        piv[b] = v
        return True
    return False

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
aw = np.load(GUARDED)["angle_words"].astype(np.int64)

h = np.arange(153, dtype=np.int64)
B0 = [_v_to_int(np.ones(153, np.uint8))] + [_v_to_int(((h >> i) & 1).astype(np.uint8)) for i in range(8)]
a5 = {0: B0[0]}
for b in range(5):
    a5[1 << b] = B0[1 + b]
for m in range(1, 32):
    if m not in a5:
        lsb = m & -m
        a5[m] = a5[lsb] & a5[m ^ lsb]

anc_a5 = list(B0) + [a5[m] for m in [3, 12, 17, 6, 24]]
u = 0; v = 0
for b in range(len(anc_a5)):
    if (980 >> b) & 1: u ^= anc_a5[b]
    if (12876 >> b) & 1: v ^= anc_a5[b]
anc_a5.append(u & v)

scaf_vecs = list(B0) + [a5[m] for m in range(1, 32) if m.bit_count() >= 2] + [anc_a5[-1]]

print("=== PROBE 1: Fast randomized greedy-suffix suf_rk on k=0,1,5,7,11 (a5, |E|=15) ===", flush=True)
t_all = time.time()
for k in [0, 1, 5, 7, 11]:
    _, _, D_35, active_30 = extract_38_delta(aw, k)
    pairs = solve_38_paired_writes(D_35[:, active_30], d_target_list=(20, 18), seed=42 + 17 * k)
    pairs_int = [(sv, yv, zv, _v_to_int(F), _v_to_int(G)) for (sv, yv, zv, F, G) in pairs]
    W_cnt = len(pairs_int)
    cap_live = 87 if k == 0 else 90
    rng = np.random.default_rng(123 + k)
    for n_pref in ([25, 26, 27] if k == 0 else [27, 28, 29]):
        n_suf = W_cnt - n_pref
        best_sr = 153
        best_pdim = 153
        t0 = time.time()
        for tr in range(100):
            rem = list(range(W_cnt))
            rng.shuffle(rem)
            suf_piv = {}
            for x in anc_a5:
                fast_insert(suf_piv, x)
            for _ in range(n_suf):
                best_i = -1; best_add = 9
                for idx in rem:
                    _, _, _, F, G = pairs_int[idx]
                    add = fast_add_count(suf_piv, F, G)
                    if add < best_add:
                        best_add = add; best_i = idx
                        if add == 0: break
                rem.remove(best_i)
                _, _, _, F, G = pairs_int[best_i]
                fast_insert(suf_piv, F)
                fast_insert(suf_piv, G)
            sr = len(suf_piv)
            pref_piv = {}
            for x in scaf_vecs:
                fast_insert(pref_piv, x)
            for idx in rem:
                _, _, _, F, G = pairs_int[idx]
                fast_insert(pref_piv, F)
                fast_insert(pref_piv, G)
            pd = len(pref_piv)
            if sr < best_sr or (sr == best_sr and pd < best_pdim):
                best_sr = sr; best_pdim = pd
        print(f"  k={k:2d} W={W_cnt} n_pref={n_pref} (n_suf={n_suf}): best suf_rk={best_sr}/153 (S_perp={153-best_sr}), pref_dim={best_pdim} (cap={cap_live}) [{time.time()-t0:.2f}s]", flush=True)
print(f"Total elapsed: {time.time()-t_all:.1f}s", flush=True)
