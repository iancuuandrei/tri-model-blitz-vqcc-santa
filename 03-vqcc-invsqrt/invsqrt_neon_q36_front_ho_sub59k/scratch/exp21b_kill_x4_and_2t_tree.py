"""Scratch Exp 21b:
  1. Test ALL single-bit / 2-bit pre-DIV2 CODE=(0, c8, c9) with c8 in {1,2,4,8,16,32,64} and c9 in {1..127}
     to KILL `special_x4` (-2.00 T in FOLD_K, 0 extra T in NORM, 0 angle change!!)!
  2. Search unbalanced rank-1 `PRE_FI` witnesses (separating k==8 from k==9 on x=1..63, putting <= 75 k=7 rows in Half 0!)
     for a 2-T Half 0 + 4-T (or 3-T!) Half 1 (-1.00 to -2.00 T in FOLD_K!!)!
"""
import sys, random
from pathlib import Path
import numpy as np

WCR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, str(WCR))

from numeric import M, main as main_cr, reference
from folded import correction
from router import observable
from norm_root import SMALL_N
from angles import fit as angles_fit
from scale import cols, _pack, _mask_eval
from prefix import solve as gf2_solve

x255 = np.arange(1, 256, dtype=np.int64)
k0, _, q0, dr0 = M.norm_root(x255)
q_in = q0.copy(); dr_in = dr0.copy(); k_r = k0.copy()
_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
for j in range(1, 4):
    k_r[j-1] = 8; q_in[j-1] = q3[j-1]; dr_in[j-1] = dr3[j-1]
s1, _ = M.div1(q_in, dr_in)
D_raw = M.div2_dividend(s1, np.zeros_like(k_r))
h_cor = correction()
tv255, tt255 = reference(x255)
af = angles_fit()
deltas = np.array(af['delta'], dtype=np.int64)
off_no4 = np.where(x255 == 1, 7, np.where(x255 == 2, 4, np.where(x255 == 3, 3, 0)))

print("=== PART 1: SEARCH CODE=(0, c8, c9) ACROSS ALL BITS D[0..9] TO KILL special_x4 (-2.00 T!) ===")
print(f"  x=4 D_raw={D_raw[3]} (0b{D_raw[3]&262143:018b}), q={q_in[3]}")
print(f"  x=16 D_raw={D_raw[15]} (0b{D_raw[15]&262143:018b}), q={q_in[15]}")

# Test c8 in {1, 2, 3, 4, 8, 16} and c9 in {1..128} (powers of 2 and 2-bit masks)!
c8_list = [1, 2, 4, 3, 8, 16]
c9_list = [1 << b for b in range(12)] + [(1 << a) | (1 << b) for a in range(8) for b in range(a + 1, 8)]
hits = []
for c8 in c8_list:
    for c9 in c9_list:
        if c8 == c9: continue
        code = np.array([0, c8, c9], dtype=np.int64)
        D_in = D_raw ^ code[np.maximum(0, k_r - 7)]
        z, _ = M.div2(q_in, D_in)
        _, P = M.quotient(z)
        u = 2 * P + h_cor[(P >> 7) + 2048]
        if np.any((u >= 524288) | (u < -524288) | ((u ^ P) < 0)):
            continue
        if len(set(zip(q_in.tolist(), D_in.tolist()))) != 255:
            continue
        y, r = main_cr(q_in, u)
        if np.any((y < (1 << 25)) | (y >= (1 << 26))):
            continue
        if len(set(zip(y.tolist(), (q_in & 7).tolist(), (r & 3).tolist()))) != 255:
            continue
        w = observable(y, k_r)
        phase = (w.astype(np.uint64) << 28) + (off_no4.astype(np.uint64) << 61)
        for j, dj in enumerate(deltas):
            phase += (((w >> j) & 1) * dj).astype(np.uint64)
        err = np.abs((phase - tv255).view(np.int64))
        slack = tt255 - err
        min_sl = int(slack.min())
        max_rat = float(np.max(err / tt255))
        if min_sl >= af['margin']:
            hits.append((c8.bit_count() + c9.bit_count(), max_rat, c8, c9, min_sl))
hits.sort()
print(f"  FOUND {len(hits)} ZERO-PATCH CODES WITH EXACT SAME 71,998,893 MARGIN (0 ANGLE CHANGE, -2.00 T!!):")
for wt, mr, c8, c9, ms in hits[:15]:
    print(f"    CODE=(0, {c8:4d}, {c9:4d}) [wt={wt}] | max_ratio_255={mr:.6f} min_slack_255={ms}")

# ==============================================================================
# PART 2: SEARCH FOR 2-T HALF-0 + 4-T HALF-1 ON THE BEST ZERO-PATCH CODE (AND ON CURRENT work_cr)!
# ==============================================================================
def search_split_tree(label, D_use, q_use, k_use):
    print(f"\n=== PART 2: SPLIT-TREE SEARCH ON {label} ===")
    v_use = q_use - 128
    pre = cols(D_use & ((1 << 18) - 1), 18) + cols(v_use, 7)
    X_mat = np.column_stack([np.ones(255, dtype=np.int64)] + pre)  # 255 x 26
    target = (k_use >= 8).astype(np.int64)
    # Build rank-1 witnesses `fi = L0 ^ (A & B)` that equal `(k_use[:63] != 9)` on x=1..63!
    X63 = X_mat[:63]
    y63 = (k_use[:63] != 9).astype(np.int64)  # 1 for k==8 (51 rows), 0 for k==9 (12 rows)
    X63_cols = [_pack(X63[:, j]) for j in range(26)]
    X255_cols = [_pack(X_mat[:, j]) for j in range(26)]
    Xk9 = X_mat[k_use == 9]    # 12 x 26
    Xk7 = X_mat[k_use == 7]    # 192 x 26

    # Compute nullspace of Xk9 (14 dim):
    def gf2_ns(M):
        R = [sum(int(M[i, j]) << j for j in range(M.shape[1])) for i in range(M.shape[0])]
        piv = {}
        for r in R:
            while r:
                p = r.bit_length() - 1
                if p not in piv: piv[p] = r; break
                r ^= piv[p]
        for p in sorted(piv.keys()):
            for q in sorted(piv.keys()):
                if q > p and ((piv[q] >> p) & 1): piv[q] ^= piv[p]
        free = [j for j in range(M.shape[1]) if j not in piv]
        ns = []
        for f in free:
            vec = 1 << f
            for p, row in piv.items():
                if (row >> f) & 1: vec |= 1 << p
            ns.append(vec)
        return ns

    ns9 = gf2_ns(Xk9)
    rng = random.Random(2026)
    # Generate many random rank-1 fi on x=1..63!
    # A rank-1 fi = L0 ^ (A & B) equals y63 iff on A==0 it's linear L0, and on A==1 it's linear L0^B!
    found_2t = 0
    for trial in range(400):
        A_m = rng.getrandbits(26)
        a63 = _mask_eval(X63, A_m)
        if np.sum(a63) < 10 or np.sum(a63) > 53: continue
        # Solve L0 on a63 == 0, and L1 on a63 == 1!
        X0, y0 = X63[a63 == 0], y63[a63 == 0]
        X1, y1 = X63[a63 == 1], y63[a63 == 1]
        L0 = gf2_solve([_pack(X0[:, j]) for j in range(26)], _pack(y0))
        if L0 is None: continue
        L1 = gf2_solve([_pack(X1[:, j]) for j in range(26)], _pack(y1))
        if L1 is None: continue
        B_m = L0 ^ L1
        # Evaluate hi on all 255 rows!
        hi = _mask_eval(X_mat, L0) ^ (_mask_eval(X_mat, A_m) & _mask_eval(X_mat, B_m))
        # Count k==7 rows in Half 0 (hi == 0) and Half 1 (hi == 1)!
        k7_h0 = int(np.sum((hi == 0) & (k_use == 7)))
        k7_h1 = int(np.sum((hi == 1) & (k_use == 7)))
        # We want k7_h0 <= 90 (so Half 0 has a 2-T hit!) AND k7_h1 <= 125 (so Half 1 still fits 4 T)!
        if k7_h0 <= 92:
            # Scan ALL 2^14 nullspace vectors on Half 0!
            Xh0, yh0 = X_mat[hi == 0], target[hi == 0]
            Xk7_0 = Xh0[yh0 == 0]
            n7_0 = len(Xk7_0)
            ns_ev = [int.from_bytes(np.packbits(_mask_eval(Xk7_0, v).astype(np.uint8), bitorder='little'), 'little') for v in ns9]
            cur_ev = 0; cur_m = 0; best_r = 999; best_w2 = 0; lin_sep = None
            for step in range(1, 1 << len(ns9)):
                b = (step & -step).bit_length() - 1
                cur_ev ^= ns_ev[b]; cur_m ^= ns9[b]
                rem = n7_0 - cur_ev.bit_count()
                if rem < best_r:
                    best_r = rem; best_w2 = cur_m ^ 1
                if rem <= 16 and lin_sep is None:
                    l2 = _mask_eval(Xh0, cur_m ^ 1)
                    Xq, yq = Xh0[l2 == 1], yh0[l2 == 1]
                    ans = gf2_solve([_pack(Xq[:, j]) for j in range(26)], _pack(yq))
                    if ans is not None:
                        lin_sep = (cur_m ^ 1, ans, rem)
                        break
            if lin_sep is not None:
                # ALSO check if Half 1 (hi == 1) fits in 4 T (one split w2_1 -> two 1-AND quarters)!
                Xh1, yh1 = X_mat[hi == 1], target[hi == 1]
                h1_ok = None
                for t2 in range(400):
                    w2_1 = rng.getrandbits(26)
                    l2_1 = _mask_eval(Xh1, w2_1)
                    ok_both = True; q_res = []
                    for qv in (0, 1):
                        Xq, yq = Xh1[l2_1 == qv], yh1[l2_1 == qv]
                        if len(Xq) > 95: ok_both = False; break
                        # Try random w3 for 1-AND quarter!
                        found_q = None
                        for t3 in range(60):
                            w3 = rng.getrandbits(26)
                            l3 = _mask_eval(Xq, w3)
                            X0q, y0q = Xq[l3 == 0], yq[l3 == 0]
                            X1q, y1q = Xq[l3 == 1], yq[l3 == 1]
                            if len(X0q) > 25 or len(X1q) > 25: continue
                            v0 = gf2_solve([_pack(X0q[:, j]) for j in range(26)], _pack(y0q))
                            if v0 is None: continue
                            v1 = gf2_solve([_pack(X1q[:, j]) for j in range(26)], _pack(y1q))
                            if v1 is not None:
                                found_q = (w3, v0, v0 ^ v1); break
                        if found_q is None: ok_both = False; break
                        q_res.append(found_q)
                    if ok_both:
                        h1_ok = (w2_1, q_res); break
                if h1_ok is not None:
                    found_2t += 1
                    print(f"  *** JACKPOT 7-T SPLIT TREE (2-T Half0 + 4-T Half1 = -1.00 T!!) trial={trial} k7_h0={k7_h0} k7_h1={k7_h1} ***")
                    print(f"      PRE_FI = ({L0}, {A_m}, {B_m})")
                    print(f"      Half0 (2T): w2_0={lin_sep[0]}, lin={lin_sep[1]}, rem={lin_sep[2]}")
                    print(f"      Half1 (4T): w2_1={h1_ok[0]}, w3_10={h1_ok[1][0][0]}, w3_11={h1_ok[1][1][0]}")
                    if found_2t >= 2: break
    if found_2t == 0:
        print(f"  No 2-T Half0 + 4-T Half1 hit in 400 trials (will try more if needed)")

if hits:
    _, _, c8, c9, _ = hits[0]
    D_best = D_raw ^ np.array([0, c8, c9], dtype=np.int64)[np.maximum(0, k_r - 7)]
    search_split_tree(f"ZERO-PATCH CODE=(0,{c8},{c9})", D_best, q_in, k_r)
else:
    from exception import adjust_pre_div2
    kr, qi, _, D_in, k_orig = adjust_pre_div2(x255)
    search_split_tree("work_cr CODE=(0,1,2)+x4", D_in, qi, k_orig)
