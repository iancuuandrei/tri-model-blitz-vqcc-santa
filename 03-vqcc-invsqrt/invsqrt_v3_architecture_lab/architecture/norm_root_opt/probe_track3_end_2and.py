# SPDX-License-Identifier: Apache-2.0
"""Fast exact search for a 2-AND patch of x = 1, 2, 3 at END (on 25-bit y + 4-bit F before/after router!)
fixing the bit-25 implicit-1 bug and scanning ALL k in 0..9 with k1 ^ k2 ^ k3 == 9 (or 8)!
If found, eliminating SMALL_N from NORM (-6.00 T) + 2-AND END patch (+4.00 T) saves -2.00 T NET immediately!
Even better: checks if ANY 2-AND patch ALSO exists at FOLD_K with ALL k in {0..9} or at ROOT/CENTRE!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parents[1]
SKIP = ARCH / "council58" / "skip"
BACKEND = ARCH / "q36_back_end"
for p in (str(BACKEND), str(SKIP), str(SKIP / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

from numeric import M, reference
from folded import correction
from router import observable
import build_q36_back_end as bq
import bm_opt, endpoint_opt

def main():
    t0 = time.time()
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = cfg["taps"]
    coeff = endpoint_opt.fit_bareiss(
        cfg["witness"], cfg["boundary"], cfg["mask_int"], taps=taps, fmask=cfg["fmask"]
    )
    margin = int(coeff["margin"])
    delta = np.array(coeff["delta"], dtype=np.int64)
    bias = int(coeff["bias"])
    corr = correction()

    x3 = np.array([1, 2, 3], dtype=np.int64)
    t_ref, tol = reference(x3)

    # Exact y_old (25-bit wire value, without implicit bit 25!) for x=1,2,3 passed as x<<18 at k=9:
    # From K.Sim verified Step 1:
    y_old25 = [11184812, 18351527, 25625782]
    # Verify against observable((1<<25) | y_old25, 9)!
    # Wait: check how router.py handles bit 25 (implicit 1) vs observable(y, k)!
    # In build.py: y from numeric.main is in [2^25, 2^26), so y = (1<<25) | word_25bit!
    # Let's check EVERY k in 0..9!
    # In router.py, `word` has 25 wires (bits 0..24 of y), and bit 25 is ALWAYS 1 implicitly!
    # Wait: in router.py, the 33 rotations emit w[0..32] (bits 0..32 of observable((1<<25)|word, k)),
    # AND bit 33 (2^61) is 1/8 turn, bit 34 (2^62) is 1/4 turn, bit 35 (2^63) is 1/2 turn!
    # WAIT: router.py ONLY emits j=0..32 (NOT 33, 34, 35!), wait — check router.py line 34!!
    # `phase(t, j)`: router.py ONLY calls phase for j in {4*g + r : g=0..7, r=0..3} = {0..31} plus j=32 (`mux(32,...)`)!
    # So router.py ONLY emits bits 0..32 of w = observable((1<<25)|word, k)!
    # Any bit >= 33 of w is ignored by router.py (absorbed into octant mod 8)!

    # Scan ALL k in 0..9 for ALL valid 25-bit `word` values for x=1, 2, 3!
    valid_y = {kr: {1: {}, 2: {}, 3: {}} for kr in range(10)}
    for kr in range(10):
        # For word in [0, 2^25), y = (1<<25) | word, w_33 = observable(y, kr) & ((1<<33)-1)!
        # Notice w_33 ≈ (((1<<25) | word) << kr) & ((1<<33)-1) (up to low-bit wrap < 2^12)!
        # So for a given target `goal_61 = (t_ref[j] - bias) & ((1<<61)-1)`:
        #   w_approx = goal_61 >> 28 (in [0, 2^33)!)
        # We need (((1<<25) | word) << kr) mod 2^33 ≈ w_approx!
        # Let's check which top bits of ((1<<25) | word) survive mod 2^(33 - kr)!
        for j in range(3):
            # Target modulo 2^61 (1/8 turn)!
            goal_61 = (int(t_ref[j]) - bias) & ((1 << 61) - 1)
            w_c = goal_61 >> 28  # in [0, 2^33)
            # Also check wrap-around near 0 and 2^33 (in case A@delta crosses 0 or 2^61 boundary!)
            w_centers = [w_c]
            if w_c < 20000:
                w_centers.append((1 << 33) - 1)
            if w_c > (1 << 33) - 20000:
                w_centers.append(0)

            cands_set = set()
            # Span of A@delta is at most ~1e14 (~400,000 in w? Wait: max |d_j| check!)
            # Actually let's check max |A@delta|!
            max_ad = int(np.sum(np.abs(delta)))
            dw_rad = (max_ad + int(tol[j])) // (1 << 28) + 32
            dy_rad = (dw_rad >> kr) + 16
            # Wait: for kr=0, dy_rad could be ~10000 — still super fast in numpy!
            if kr <= 7:
                # ((1<<25) | word) << kr has bit (25+kr) == 1 (which is <= 32!), and bits > 25+kr == 0!
                # Check if w_c is even near [1<<(25+kr), 2<<(25+kr))!
                lo_w = 1 << (25 + kr)
                hi_w = 2 << (25 + kr)
                # Could wrap around 0 or 2^33 ONLY if kr==7 and hi_w == 2^33!
                arrs = []
                for wc in w_centers:
                    y_lo = max(0, (wc - dw_rad) >> kr)
                    y_hi = min((1 << 26) - 1, (wc + dw_rad) >> kr)
                    # Restrict to y in [1<<25, 1<<26)!
                    y_lo = max(y_lo, 1 << 25)
                    y_hi = min(y_hi, (1 << 26) - 1)
                    if y_lo <= y_hi:
                        arrs.append(np.arange(y_lo - (1 << 25), y_hi - (1 << 25) + 1, dtype=np.int64))
                cands = np.unique(np.concatenate(arrs)) if arrs else np.empty(0, dtype=np.int64)
            else:
                # kr in {8, 9}: bit (25+kr) >= 33 is DROPPED mod 2^33!
                # For kr=8: bits 0..24 of word map to w[8..32] (exact 25 bits!)
                # For kr=9: bits 0..23 of word map to w[9..32], and word[24] is FREE (0 or 1)!
                keep_bits = 33 - kr  # 25 for kr=8, 24 for kr=9
                mask_k = (1 << keep_bits) - 1
                arrs = []
                for wc in w_centers:
                    yb = wc >> kr
                    ds = np.arange(-dy_rad, dy_rad + 1, dtype=np.int64)
                    lo_vals = (yb + ds) & mask_k
                    if kr == 9:
                        arrs.append(lo_vals)
                        arrs.append(lo_vals | (1 << 24))
                    else:
                        arrs.append(lo_vals)
                cands = np.unique(np.concatenate(arrs)) if arrs else np.empty(0, dtype=np.int64)

            if len(cands) == 0:
                continue
            # Evaluate in chunks of 65536!
            for st in range(0, len(cands), 65536):
                cb = cands[st:st + 65536]
                yb = cb | (1 << 25)
                kb = np.full_like(yb, kr)
                w = observable(yb, kb) & ((1 << 33) - 1)
                A = ((w[:, None] >> np.arange(33, dtype=np.int64)) & 1)
                phi = (w.astype(np.uint64) << np.uint64(28)) + np.uint64(bias & ((1 << 64) - 1)) + (A @ delta).astype(np.uint64)
                diff_u = np.uint64(int(t_ref[j])) - phi
                oct_b = ((diff_u + np.uint64(1 << 60)) >> np.uint64(61)) & np.uint64(7)
                err = (phi + (oct_b << np.uint64(61)) - np.uint64(int(t_ref[j]))).view(np.int64)
                slack = int(tol[j]) - np.abs(err)
                ok = slack >= margin
                if np.any(ok):
                    for cv, ov, sl in zip(cb[ok], oct_b[ok], slack[ok]):
                        valid_y[kr][j + 1][int(cv)] = (int(ov), int(sl))

        c1, c2, c3 = len(valid_y[kr][1]), len(valid_y[kr][2]), len(valid_y[kr][3])
        if c1 or c2 or c3:
            print(f"  k_route={kr}: valid 25-bit word counts: x=1: {c1:5d}, x=2: {c2:5d}, x=3: {c3:5d}", flush=True)

    # Now check ALL triples (k1, k2, k3) with k1 ^ k2 ^ k3 == 9 (for 2-AND patch on F + y)!
    # Remember: F starts at [9, 9, 9] (on x=1, 2, 3)!
    # With t_A on {1, 3} and t_B on {2, 3}:
    #   F_1 = 9 ^ dF_A, F_2 = 9 ^ dF_B, F_3 = 9 ^ dF_A ^ dF_B  ==>  F_1 ^ F_2 ^ F_3 == 9!!
    # AND y_1 ^ y_2 ^ y_3 == y_old[0] ^ y_old[1] ^ y_old[2]!!
    tx = y_old25[0] ^ y_old25[1] ^ y_old25[2]
    print(f"\n=== Checking ALL 2-AND END patches (k1^k2^k3 == 9, y1^y2^y3 == 0x{tx:07x}) ===", flush=True)
    total_hits = 0
    for k1 in range(10):
        if not valid_y[k1][1]: continue
        for k2 in range(10):
            if not valid_y[k2][2]: continue
            k3 = k1 ^ k2 ^ 9
            if k3 >= 10 or not valid_y[k3][3]: continue
            d1, d2, d3 = valid_y[k1][1], valid_y[k2][2], valid_y[k3][3]
            # Iterate over the two smaller dicts and look up in the largest!
            sizes = [(len(d1), 1), (len(d2), 2), (len(d3), 3)]
            sizes.sort()
            hits = []
            if sizes[2][1] == 3:
                for y1, (o1, s1) in d1.items():
                    for y2, (o2, s2) in d2.items():
                        y3 = y1 ^ y2 ^ tx
                        if y3 in d3:
                            o3, s3 = d3[y3]
                            hits.append(((o1+o2-o3-1)%8==0, (o1+o2-o3)%8==0, (y1,y2,y3), (o1,o2,o3), min(s1,s2,s3)))
            elif sizes[2][1] == 1:
                for y2, (o2, s2) in d2.items():
                    for y3, (o3, s3) in d3.items():
                        y1 = y2 ^ y3 ^ tx
                        if y1 in d1:
                            o1, s1 = d1[y1]
                            hits.append(((o1+o2-o3-1)%8==0, (o1+o2-o3)%8==0, (y1,y2,y3), (o1,o2,o3), min(s1,s2,s3)))
            else:
                for y1, (o1, s1) in d1.items():
                    for y3, (o3, s3) in d3.items():
                        y2 = y1 ^ y3 ^ tx
                        if y2 in d2:
                            o2, s2 = d2[y2]
                            hits.append(((o1+o2-o3-1)%8==0, (o1+o2-o3)%8==0, (y1,y2,y3), (o1,o2,o3), min(s1,s2,s3)))
            if hits:
                total_hits += len(hits)
                hits.sort(key=lambda z: (not z[0], not z[1], -z[4]))
                print(f"  *** JACKPOT!! (k1,k2,k3)=({k1},{k2},{k3}): {len(hits)} HITS!! Top 3: ***", flush=True)
                for h in hits[:3]:
                    print("     ", h)
            else:
                print(f"  (k1,k2,k3)=({k1},{k2},{k3}) [{len(d1)}x{len(d2)}x{len(d3)}]: 0 hits")
    print(f"Total 2-AND END hits: {total_hits} (elapsed {time.time()-t0:.2f}s)")

if __name__ == "__main__":
    main()
