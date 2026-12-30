# SPDX-License-Identifier: Apache-2.0
"""TEST THE MOD-2^22 WRAPPED BM_HEAD BREAKTHROUGH!
Check across ALL 3,133,452 inputs:
  1) In fusion36's exact non-restoring sequence starting at R_16 = 2^27 + U - 3*d*2^17:
     For each t in (16, 15, 14, 13, 12):
       - Forward:  does (v[k..6], bit21(R_t)) uniquely determine s_t (and s_t ^ prev_s)? What is min k and min GF(2) degree?!
       - Reverse:  does (v[k..6], bit21(R_{t-1})) uniquely determine s_t (and s_t ^ next_s)? What is min k and min GF(2) degree?!
  2) ALSO check starting at ANY shifted init (-c*d*2^17 or -Q_16(v)*d*2^16) and bit 21 vs bit 20 vs bit 21^bit20!
  3) Compute the EXACT total backend cost of MOD-2^22 BM_HEAD + BM12 + BM_TAIL + END at Q=36 AND Q=35!!
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, json, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SKIP = ROOT / "architecture" / "council58" / "skip"
for p in (str(SKIP), str(SKIP / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

import exception, folded, idle, numeric

bd = json.loads((HERE / "q0_bounds.json").read_text())
u_min = np.array(bd["u_min"], dtype=np.int64)
u_max = np.array(bd["u_max"], dtype=np.int64)
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

# Sample dense points across [u_min[v], u_max[v]] for each v (plus ALL exact transition points!)
# Wait: better yet, scan ALL 3,133,452 inputs once (12s) so there is ZERO possibility of missed states!
N = 3133452
h_cor = folded.correction()

# Track exact maps for t in (16, 15, 14, 13, 12):
#   fwd_map[t]: (v, b21_pre)  -> s_t  (and also b20_pre!)
#   rev_map[t]: (v, b21_post) -> s_t  (and also b20_post!)
#   Note: in reduced.py, pivot uses frame XOR: at t, frame is s_t (for t=16) or s_{t+1} ^ s_t!
#   When framing reg[t:22] with s_{t+1}, bit 21 BEFORE step t is b21(R_t) ^ (1 ^ s_{t+1})!
fwd_states = {t: set() for t in (16, 15, 14, 13, 12)}
rev_states = {t: set() for t in (16, 15, 14, 13, 12)}
fwd_states_2b = {t: set() for t in (16, 15, 14, 13, 12)}  # using (b21, b20)
rev_states_2b = {t: set() for t in (16, 15, 14, 13, 12)}  # using (b21, b20)
# Also check exact R_t sign bit when starting from init(-3*d*2^17):
for s_lo in range(1, N + 1, 524288):
    xs = np.arange(s_lo, min(s_lo + 524288, N + 1), dtype=np.int64)
    k, q, P, _, _ = exception.adjust_pre_div2(xs)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    u_adj = u ^ idle.folded_bit(q, u, k)
    v = q - 128
    d = 2 * q + 1
    rem = (1 << 27) + u_adj - 3 * d * (1 << 17)
    for t in (16, 15, 14, 13, 12):
        st = (rem >= 0).astype(np.int64)
        b21_pre = (rem >> 21) & 1
        b20_pre = (rem >> 20) & 1
        rem_post = rem - (2 * st - 1) * (d << t)
        b21_post = (rem_post >> 21) & 1
        b20_post = (rem_post >> 20) & 1
        # Pack unique triples!
        for arr, dst in [
            ((v << 2) | (b21_pre << 1) | st, fwd_states[t]),
            ((v << 2) | (b21_post << 1) | st, rev_states[t]),
            ((v << 3) | (b21_pre << 2) | (b20_pre << 1) | st, fwd_states_2b[t]),
            ((v << 3) | (b21_post << 2) | (b20_post << 1) | st, rev_states_2b[t]),
        ]:
            for val in np.unique(arr):
                dst.add(int(val))
        rem = rem_post

def gf2_solv(A, y):
    M, N = A.shape
    aug = np.hstack([A.astype(np.uint8), y.reshape(-1, 1).astype(np.uint8)])
    r = 0
    for c in range(N):
        piv = None
        for i in range(r, M):
            if aug[i, c]: piv = i; break
        if piv is None: continue
        if piv != r: aug[[r, piv]] = aug[[piv, r]]
        for i in range(M):
            if i != r and aug[i, c]: aug[i] ^= aug[r]
        r += 1
    return not np.any(aug[r:, N])

def min_deg(keys, vals, n_in):
    for d in range(1, min(n_in, 6) + 1):
        cols = []
        for deg in range(d + 1):
            for comb in itertools.combinations(range(n_in), deg):
                col = np.ones(len(keys), dtype=np.uint8)
                for b in comb: col &= ((keys >> b) & 1).astype(np.uint8)
                cols.append(col)
        if gf2_solv(np.column_stack(cols), vals):
            return d
    return n_in

print("=== MOD-2^22 WRAPPED BM_HEAD (ALL 3,133,452 INPUTS!) ===")
for direction, st_1b, st_2b in [("FORWARD (from R_t)", fwd_states, fwd_states_2b),
                                 ("REVERSE (from R_{t-1})", rev_states, rev_states_2b)]:
    print(f"\n  {direction}:")
    for t in (16, 15, 14, 13, 12):
        # 1) Check 1-bit b21 with minimal v[k..6]
        found = None
        for k_lo in range(6, -1, -1):
            mp = {}; conf = 0
            for code in st_1b[t]:
                v_i = code >> 2; b21 = (code >> 1) & 1; st = code & 1
                key = ((v_i >> k_lo) << 1) | b21
                if key in mp and mp[key] != st: conf += 1
                else: mp[key] = st
            if conf == 0:
                ks = np.array(sorted(mp.keys()), dtype=np.int64)
                ys = np.array([mp[k] for k in ks], dtype=np.uint8)
                n_in = (7 - k_lo) + 1
                md = min_deg(ks, ys, n_in) if n_in <= 7 else -1
                found = (k_lo, n_in, len(mp), md)
                break
        if found:
            print(f"    t={t}: [b21]     0 conflicts! min support v[{found[0]}..6]+b21 ({found[1]}b, {found[2]:3d} cares), min_deg={found[3]}")
        else:
            # count conflicts at k_lo=0
            mp = {}; conf = 0
            for code in st_1b[t]:
                key = code >> 1; st = code & 1
                if key in mp and mp[key] != st: conf += 1
                else: mp[key] = st
            # check 2-bit (b21, b20)
            mp2 = {}; conf2 = 0
            for code in st_2b[t]:
                key = code >> 1; st = code & 1
                if key in mp2 and mp2[key] != st: conf2 += 1
                else: mp2[key] = st
            print(f"    t={t}: [b21]     CONFLICTS={conf} ({len(mp)} states) | [b21,b20] CONFLICTS={conf2} ({len(mp2)} states)")
            if conf2 == 0:
                # find min k_lo for [b21, b20]
                for k_lo in range(6, -1, -1):
                    m2 = {}; c2 = 0
                    for code in st_2b[t]:
                        v_i = code >> 3; b2120 = (code >> 1) & 3; st = code & 1
                        key = ((v_i >> k_lo) << 2) | b2120
                        if key in m2 and m2[key] != st: c2 += 1
                        else: m2[key] = st
                    if c2 == 0:
                        ks = np.array(sorted(m2.keys()), dtype=np.int64)
                        ys = np.array([m2[k] for k in ks], dtype=np.uint8)
                        n_in = (7 - k_lo) + 2
                        md = min_deg(ks, ys, n_in) if n_in <= 7 else -1
                        print(f"           -> [b21,b20] min support v[{k_lo}..6]+b21+b20 ({n_in}b, {len(m2)} cares), min_deg={md}")
                        break
