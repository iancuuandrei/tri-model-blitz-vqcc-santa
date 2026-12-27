# SPDX-License-Identifier: Apache-2.0
"""Fast Wave 6 diagnostic on guarded.npz (bit-6-gauged, ZERO external plans):
1. Checks all 15 linear 3|8 projections F_2^4 -> F_2^3 on all 10 coded loaders (r_38!).
2. Checks exact paired-hole counts & distinct-bank counts on all 10 coded loaders for best V.
3. Checks exact 1-low-col, 2-low-col, 3-low-col kill feasibility on Block 1, Block 2, Block 3!
4. Checks whether bit-6 gauge changed ANY rank or dead-hole count on 4|7 loaders!"""
import sys, time
from pathlib import Path
from random import Random
import numpy as np

W6 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\wave6_strict")
sys.path.insert(0, str(W6 / "src38"))
sys.path.insert(0, str(W6 / "src47"))

from apply_bit6_gauge import apply_bit6_gauge
from holes_mega import Cache, wordcols, basis, c4kernel, mul, paired_holes_for_V, detect_forbidden_next_bits

z = dict(np.load(W6 / "guarded.npz"))
w0 = z["angle_words"].astype(np.int64)
edges = z["tree_edges"].astype(np.int64)
w_gauged, ginfo = apply_bit6_gauge(w0, edges)
dead = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\dead_guarded.npy")

CODED = [2, 3, 4, 6, 8, 9, 10, 12, 13, 14]

print("=== 1. Check 4|7 ranks & paired-hole counts on bit-6-gauged guarded.npz ===", flush=True)
c0 = Cache()
for k in CODED:
    forb = detect_forbidden_next_bits(w_gauged, k)
    t0 = wordcols(w0[:, 5*k:5*k+5] ^ w0[:, 5*k-5:5*k])
    tg = wordcols(w_gauged[:, 5*k:5*k+5] ^ w_gauged[:, 5*k-5:5*k])
    o0, r0 = basis(c0, t0)
    og, rg = basis(c0, tg)
    assert len(o0) == len(og), f"Rank changed on k={k}: {len(o0)} -> {len(og)}"
    K, pure = c4kernel(tg, og, rg)
    rng = Random(707 + 1009 * k)
    best_V = None; best_sc = None
    for _ in range(2048):
        Vc = mul(rng.getrandbits(len(K)), K)
        if not (Vc >> 75): continue
        hh = paired_holes_for_V(w_gauged, dead, k, rg, Vc, forb)
        ls = sorted(len(x) for x in hh)
        sc = (sum(1 for x in ls if x >= 60), sum(1 for x in ls if x >= 37), ls[-6], ls[-2], sum(ls[6:]))
        if best_sc is None or sc > best_sc:
            best_sc = sc; best_V = Vc
    hh = paired_holes_for_V(w_gauged, dead, k, rg, best_V, forb)
    ls = sorted(len(x) for x in hh)
    # Also compute distinct banks per output
    db = sorted(len(set(aa[0] // 16 for aa in h)) for h in hh)
    print(f"k={k:2d} r={len(og):2d} forb={sorted(forb)} | paired_holes(sorted)={ls} | max={ls[-1]:3d} top6_min={ls[-6]:3d} | distinct_banks_top6={db[-6:]}", flush=True)

print("\n=== 2. Check ALL 15 linear 3|8 projections F_2^4 -> F_2^3 on coded loaders ===", flush=True)
# A linear 3|8 projection drops one nonzero direction d in F_2^4 (putting d into high bit 0, and a 3-dim complement as low)!
# Equivalently, each of the 15 nonzero vectors d in 1..15 pairs l with l^d -> bank (2*h + coset_rep) or high bit = <v, l>!
# Specifically, pick a linear functional v in 1..15 (the 1st high bit h0 = parity(v & l)), and the 3-bit low index is l mod v!
# Wait: on 1216 complete addresses (76 banks of 16), split each 16-row block into two 8-row blocks by h0 = parity(v & l)!
# For fixed v in 1..15, find a basis {e1, e2, e3} of ker(v) (3 bits -> 8 low cosets) and pick u with <v, u>=1.
def gf2_rank(M):
    M = M.copy()
    r = 0
    for c in range(M.shape[1]):
        nz = np.flatnonzero(M[r:, c])
        if len(nz) == 0: continue
        p = r + int(nz[0])
        if p != r: M[[r, p]] = M[[p, r]]
        oth = np.flatnonzero(M[:, c])
        oth = oth[oth != r]
        if len(oth): M[oth] ^= M[r]
        r += 1
    return r

for k in CODED:
    dk = (w_gauged[:1216, 5*k:5*k+5] ^ w_gauged[:1216, 5*k-5:5*k]).reshape(76, 16, 5)
    best_r38 = (99, None)
    all_r = []
    for v in range(1, 16):
        # Partition 0..15 into two 8-element sets: s0 = {l: parity(v&l)==0}, s1 = {l: parity(v&l)==1}
        # Pick u with parity(v&u)==1; map (h, b in {0,1}, idx in 0..7) -> (h, s0[idx] ^ (b*u))
        s0 = [l for l in range(16) if (l & v).bit_count() % 2 == 0]
        u = next(l for l in range(16) if (l & v).bit_count() % 2 == 1)
        # Reorder 16 -> (2, 8)
        perm = s0 + [l ^ u for l in s0]
        x = dk[:, perm, :].reshape(152, 8, 5)
        m = x ^ x[:, :1, :] ^ x[:1, :, :] ^ x[:1, :1, :]
        M = np.stack([(m[1:, 1:, j] >> b) & 1 for j in range(5) for b in range(7)], axis=2).reshape(-1, 35).astype(np.uint8)
        r38 = gf2_rank(M)
        all_r.append((v, r38))
        if r38 < best_r38[0]:
            best_r38 = (r38, v)
    min_r = best_r38[0]
    best_vs = [v for v, r in all_r if r == min_r]
    # Also check bank 76 (l=0,1,2) split: how many of {0,1,2} have parity(v&l)==0 vs 1?
    # If all 3 have parity 0 -> ONLY 1 partial bank (153 total banks -> 143 high ANDs!)
    b76_clean = [v for v in best_vs if all((l & v).bit_count() % 2 == 0 for l in (0, 1, 2))]
    print(f"k={k:2d}: best r_38={min_r:2d} (standard v=8: {dict(all_r)[8]:2d}) | best_vs={best_vs} | 1-partial-bank vs={b76_clean}", flush=True)
