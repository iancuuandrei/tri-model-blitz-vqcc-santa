# SPDX-License-Identifier: Apache-2.0
"""Exhaustive 3.13M screen of BM_TAIL width reductions (j=4, 5, 6 low=1, and pairs!)
with EVERY legal 0-T affine cin choice (0, 1, v_{j-1}, v_{j-2}, s, reg[0]^s^1, reg[0]^s, etc.)!
Checks BOTH:
  - imp (impossible inputs where BOTH U[0]=0 and U[0]=1 fail!)
  - forced(<=0) (inputs where one parity fails -> MUST be <= ~160 for 0-T idle.py GF(2) solve!)
  - min_best (global 3.13M minimax lower bound at skip's angles!)
"""
import os, sys, time
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from exception import adjust_pre_div2, offset
from folded import correction
from numeric import reference
from router import observable
from angles import fit as angles_fit
from probe_bmtail_reg0_cin import sim_main_reg0

H_CORR = correction()
FIT0 = angles_fit()
DELTAS = [int(dv) for dv in FIT0["delta"]]
BIAS_U = np.uint64(int(FIT0["bias"]) % (1 << 64))

def eval_sample(xs, low_set, cin_fns):
    """Evaluate BOTH parities on array xs. low_set = set of j in {4,5,6,7} that use low=1."""
    kf, qf, Pf, _, _ = adjust_pre_div2(xs)
    uf = 2 * Pf + H_CORR[(Pf >> 7) + 2048]
    tf, tolf = reference(xs)
    of61 = offset(xs).astype(np.uint64) << 61

    def sim_custom(q, u):
        d = 2 * q + 1
        v = (1 << 27) + u
        h = v // (2 * d)
        v = v - (2 * h + 1) * d
        y = 2 * h + (v >= 0)
        reg = v & 0x3FF
        ref = None
        for j in range(1, 8):
            s = (reg >> (10 - j)) & 1
            if j == 2:
                ref = s
            low = 1 if (j == 7 or j in low_set) else 0
            width = 10 - j - low
            mask_w = (1 << width) - 1
            win = (reg >> low) & mask_w
            f = 1 - s
            f_mask = np.where(f == 1, mask_w, 0)
            win_f = win ^ f_mask
            sub = d >> (j + low)
            if j in cin_fns:
                cin = cin_fns[j](d, s, ref if ref is not None else s, reg & 1)
            elif j == 1:
                cin = s
            elif j == 2:
                cin = 1 - s
            elif j == 3:
                cin = np.where(s == ref, (d >> 1) & 1, (d >> 2) & 1)
            else:
                cin = (d >> (j + low - 1)) & 1
            win_new_f = (win_f + sub + cin) & mask_w
            win_new = win_new_f ^ f_mask
            reg = (reg & ~(mask_w << low)) | (win_new << low)
            qbit = 1 - ((reg >> (9 - j)) & 1)
            y = y * 2 + qbit
        return y

    def es(y):
        obs = observable(y, kf)
        ph = (obs.astype(np.uint64) << 28) + of61 + BIAS_U
        for j, d_ in enumerate(DELTAS): ph += (((obs >> j) & 1) * d_).astype(np.uint64)
        return tolf - np.abs((ph - tf).view(np.int64))

    s0 = es(sim_custom(qf, uf & ~1))
    s1 = es(sim_custom(qf, uf | 1))
    best = np.maximum(s0, s1)
    worse = np.minimum(s0, s1)
    imp = int(np.sum(best <= 0))
    forced = int(np.sum((worse <= 0) & (best > 0)))
    return imp, forced, int(best.min()), int(xs[int(best.argmin())])

def main():
    t0 = time.time()
    N = 3133452
    rng = np.random.default_rng(77)
    # Stratified 120k screen first (takes ~0.5s per candidate!)
    xs_screen = np.unique(np.concatenate([
        np.arange(1, 20000, dtype=np.int64),
        rng.integers(20000, N + 1, 100000, dtype=np.int64),
    ]))
    print(f"Screen size: {len(xs_screen)}", flush=True)

    # Baseline check
    imp0, f0, mb0, _ = eval_sample(xs_screen, set(), {})
    print(f"  BASELINE skip: imp={imp0}, forced={f0}, min_best={mb0}", flush=True)

    def make_cins(j):
        # At step j, skip's real carry c0 = MAJ(src[j], reg[0]^s^1, src[j-1])
        # where src = [1, v0, v1, v2, v3, v4, v5, v6, 1], i.e., src[k] = (d >> k) & 1 for k=1..7!
        # Wait: d = 2*q + 1 = 257 + 2*v, so bit 0 of d is 1, bits 1..7 of d are v0..v6, bit 8 of d is 1!
        # Check: in bm.py, src = [ONE] + v + [ONE], so src[k] = (d >> k) & 1 for k=0..8!
        # At j with low=1: sub = src[j+1:], dropped bit was (src[j], reg[0]^s^1, src[j-1])!
        return [
            ("0",            lambda d, s, ref, r0, j=j: np.zeros_like(d)),
            ("1",            lambda d, s, ref, r0, j=j: np.ones_like(d)),
            (f"src[{j}]",    lambda d, s, ref, r0, j=j: (d >> j) & 1),
            (f"src[{j-1}]",  lambda d, s, ref, r0, j=j: (d >> (j - 1)) & 1),
            ("r0^s^1",       lambda d, s, ref, r0, j=j: r0 ^ s ^ 1),
            ("r0^s",         lambda d, s, ref, r0, j=j: r0 ^ s),
            ("s",            lambda d, s, ref, r0, j=j: s),
            ("1^s",          lambda d, s, ref, r0, j=j: 1 ^ s),
            (f"src[{j}]^r0^s^1", lambda d, s, ref, r0, j=j: ((d >> j) & 1) ^ r0 ^ s ^ 1),
            (f"src[{j-1}]^src[{j}]^r0^s^1", lambda d, s, ref, r0, j=j: ((d >> (j - 1)) & 1) ^ ((d >> j) & 1) ^ r0 ^ s ^ 1),
        ]

    promising = []
    for j, save_t in [(6, 2.25), (5, 2.00), (4, 2.50)]:
        print(f"\n=== Single step j={j} low=1 (-{save_t:.2f} T) ===", flush=True)
        for cname, cfn in make_cins(j):
            imp, forced, mb, wx = eval_sample(xs_screen, {j}, {j: cfn})
            print(f"  j={j} cin={cname:24s}: imp={imp:4d}, forced={forced:4d}, min_best={mb:12d}", flush=True)
            if imp == 0 or (imp <= 2 and forced < 150):
                promising.append((f"j={j} cin={cname} (-{save_t:.2f}T)", {j}, {j: cfn}, save_t))

    # Also test pairs (5, 6) with r0^s^1 and src[j]!
    print(f"\n=== Pair (5, 6) low=1 (-4.25 T) ===", flush=True)
    c5s = dict(make_cins(5)); c6s = dict(make_cins(6))
    for n5 in ("src[5]", "src[4]", "r0^s^1", "0", "1"):
        for n6 in ("src[6]", "src[5]", "r0^s^1", "0", "1"):
            imp, forced, mb, wx = eval_sample(xs_screen, {5, 6}, {5: c5s[n5], 6: c6s[n6]})
            if imp <= 3:
                print(f"  j=(5,6) cin=({n5},{n6}): imp={imp:4d}, forced={forced:4d}, min_best={mb:12d}", flush=True)
                if imp == 0:
                    promising.append((f"j=(5,6) cin=({n5},{n6}) (-4.25T)", {5, 6}, {5: c5s[n5], 6: c6s[n6]}, 4.25))

    # Full 3.13M verification of ALL promising candidates!!
    if promising:
        print(f"\n=== FULL 3,133,452 CHECK OF {len(promising)} PROMISING CANDIDATES ===", flush=True)
        for lbl, lset, cfns, st in promising:
            tot_imp = 0; tot_f = 0; mn = 1 << 62; mwx = -1
            for lo in range(1, N + 1, 262144):
                hi = min(lo + 262144, N + 1)
                xf = np.arange(lo, hi, dtype=np.int64)
                imp, forced, mb, wx = eval_sample(xf, lset, cfns)
                tot_imp += imp; tot_f += forced
                if mb < mn: mn = mb; mwx = wx
            print(f"  [3.13M] {lbl:42s}: imp={tot_imp:5d}, forced={tot_f:5d}, min_best={mn:12d} (x={mwx})", flush=True)

    print(f"\nElapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
