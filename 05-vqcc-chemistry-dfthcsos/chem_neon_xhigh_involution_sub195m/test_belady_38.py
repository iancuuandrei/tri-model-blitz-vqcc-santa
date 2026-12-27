# SPDX-License-Identifier: Apache-2.0
"""Fast 20-second diagnostic: simulate exact Belady max(retire - need) Step-4 scheduling on o33 (k=0, 1)."""
import time
import numpy as np
from compiler_38 import (
    extract_38_delta,
    solve_38_paired_writes,
    _v_to_int,
    _fast_reduce,
    _fast_insert,
    _fast_add_count,
)

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
aw = np.load(GUARDED)["angle_words"].astype(np.int64)

h = np.arange(153, dtype=np.int64)
B0 = [_v_to_int(np.ones(153, np.uint8))] + [_v_to_int(((h >> i) & 1).astype(np.uint8)) for i in range(8)]
a5 = {0: B0[0]}
for b in range(5): a5[1 << b] = B0[1 + b]
for m in range(1, 32):
    if m not in a5:
        lsb = m & -m
        a5[m] = a5[lsb] & a5[m ^ lsb]

# Build o33 (|E|=15, qdim=84, scaffold=38) and A4+o33 (|E|=15, qdim=84, scaffold=23)
anc_o33 = list(B0) + [a5[m] for m in [3, 12, 17]]
for (m1, m2) in [(1279, 2626), (1620, 1511), (14320, 12443)]:
    u = 0; v = 0
    for bi in range(len(anc_o33)):
        if (m1 >> bi) & 1: u ^= anc_o33[bi]
        if (m2 >> bi) & 1: v ^= anc_o33[bi]
    anc_o33.append(u & v)

scaf_A5 = list(B0) + [a5[m] for m in range(1, 32) if m.bit_count() >= 2] + anc_o33[12:]
scaf_A4 = list(B0) + [a5[m] for m in range(1, 16) if m.bit_count() >= 2] + [a5[17]] + anc_o33[12:]

def sim_step4(pairs_int, anc_vs, scaf_vs, cap_live, label):
    W = len(pairs_int)
    rng = np.random.default_rng(7)
    # Find best prefix/suffix split via 40 randomized greedy-suffix trials
    n_pref = (cap_live - len(scaf_vs)) // 2
    best_key = (999, 999); best_ord = None
    for np_try in (n_pref, n_pref + 1, n_pref + 2):
        n_suf = W - np_try
        for tr in range(40):
            rem = list(range(W))
            if tr > 0: rng.shuffle(rem)
            sp = {}
            for x in anc_vs: _fast_insert(sp, x)
            suf = []
            for _ in range(n_suf):
                bi = -1; ba = 9
                for idx in rem:
                    a = _fast_add_count(sp, pairs_int[idx][3], pairs_int[idx][4])
                    if a < ba:
                        ba = a; bi = idx
                        if a == 0: break
                rem.remove(bi); suf.append(bi)
                _fast_insert(sp, pairs_int[bi][3]); _fast_insert(sp, pairs_int[bi][4])
            pp = {}
            for x in scaf_vs: _fast_insert(pp, x)
            for idx in rem:
                _fast_insert(pp, pairs_int[idx][3]); _fast_insert(pp, pairs_int[idx][4])
            ovf = max(0, len(pp) - cap_live)
            key = (len(sp) + 3 * ovf, len(sp), len(pp))
            if key < best_key:
                best_key = key
                best_ord = (list(rem), list(suf), len(sp), len(pp))
    rem, suf, sr, pd = best_ord
    # Simulate exact live basis at end of Step 3: scaf + rem padded to cap_live
    live_p = {}
    for x in scaf_vs: _fast_insert(live_p, x)
    emitted = [False] * W
    for idx in rem:
        if len(live_p) + _fast_add_count(live_p, pairs_int[idx][3], pairs_int[idx][4]) <= cap_live:
            _fast_insert(live_p, pairs_int[idx][3]); _fast_insert(live_p, pairs_int[idx][4])
            emitted[idx] = True
    # Also fire any other write already inside live_p!
    for idx in range(W):
        if not emitted[idx] and _fast_add_count(live_p, pairs_int[idx][3], pairs_int[idx][4]) == 0:
            emitted[idx] = True
    em0 = sum(emitted)

    # Simulate exact Belady Step 4: live_dim = cap_live; track exact free_slots = dim(live) - dim(live cap S_fut)
    # Wait: exact simulation of `live` subspace!
    live_vecs = list(live_p.values())
    # Pad to cap_live with vectors from next unemitted writes
    for idx in suf:
        if len(live_vecs) >= cap_live: break
        for v in (pairs_int[idx][3], pairs_int[idx][4]):
            if len(live_vecs) < cap_live and _fast_insert(live_p, v):
                live_vecs.append(v)
    for idx in range(W):
        if not emitted[idx] and _fast_add_count(live_p, pairs_int[idx][3], pairs_int[idx][4]) == 0:
            emitted[idx] = True

    def calc_S_fut(exclude_wi=-1):
        sp = {}
        for x in anc_vs: _fast_insert(sp, x)
        for idx in range(W):
            if not emitted[idx] and idx != exclude_wi:
                _fast_insert(sp, pairs_int[idx][3]); _fast_insert(sp, pairs_int[idx][4])
        return sp

    fb = 0
    while not all(emitted):
        # Compute S_fut and dim(live + S_fut)
        S_all = calc_S_fut()
        dS = len(S_all)
        unem = [i for i in range(W) if not emitted[i]]
        # For each unemitted wi, compute need and exact retire = dS - dim(S_fut without wi)!
        best_wi = -1; best_score = (-999, -999)
        for wi in unem:
            nd = _fast_add_count(live_p, pairs_int[wi][3], pairs_int[wi][4])
            if nd == 0:
                best_wi = wi; break
            Sw = calc_S_fut(wi)
            ret = dS - len(Sw)
            sc = (ret - nd, -nd)
            if sc > best_score:
                best_score = sc; best_wi = wi
        wi = best_wi
        for v in (pairs_int[wi][3], pairs_int[wi][4]):
            if _fast_reduce(live_p, v)[0] != 0:
                # Need 1 eviction! Check if live has ANY direction outside S_all!
                U = dict(S_all)
                n_out = 0
                out_idx = -1
                for li, lv in enumerate(live_vecs):
                    if _fast_reduce(U, lv)[0] != 0:
                        n_out += 1; out_idx = li; break
                if out_idx < 0:
                    fb += 1
                    # Evict a non-anc direction (longest-horizon / arbitrary non-perm)
                    out_idx = len(live_vecs) - 1
                live_vecs.pop(out_idx)
                live_vecs.append(v)
                live_p = {}
                for lv in live_vecs: _fast_insert(live_p, lv)
        emitted[wi] = True
        # Fire any newly ready writes
        for idx in range(W):
            if not emitted[idx] and _fast_add_count(live_p, pairs_int[idx][3], pairs_int[idx][4]) == 0:
                emitted[idx] = True
    print(f"  [{label}] cap={cap_live} scaf={len(scaf_vs)} suf_rk={sr} pref_dim={pd} em0={em0} -> EXACT BELADY fb={fb} (high={144+fb}!)")

for k in [0, 1]:
    _, _, D_35, active_30 = extract_38_delta(aw, k)
    pairs = solve_38_paired_writes(D_35[:, active_30], d_target_list=(18,), seed=42 + 17 * k)
    pairs_int = [(sv, yv, zv, _v_to_int(F), _v_to_int(G)) for (sv, yv, zv, F, G) in pairs]
    cap = 87 if k == 0 else 90
    print(f"\n=== k={k} (W={len(pairs_int)}, cap={cap}) ===", flush=True)
    sim_step4(pairs_int, anc_o33, scaf_A5, cap, "A5 + o33 (|E|=15, term_new=0)")
    sim_step4(pairs_int, anc_o33, scaf_A4, cap, "A4 + o33 (|E|=15, term_new=0)")
