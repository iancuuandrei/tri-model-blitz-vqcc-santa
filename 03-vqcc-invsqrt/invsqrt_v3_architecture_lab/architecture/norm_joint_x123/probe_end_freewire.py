# SPDX-License-Identifier: Apache-2.0
"""TRACK II BREAKTHROUGH PROBE: Can we HMR-erase 1 (or 2!) of the 5 idle END wires
(v[0], v[1], v[2], r[0], r[1]) BEFORE router, unlocking router_opt_free3 (-4 to -5 T!)
or router_opt_free4 (-5 to -6 T!) + killing settle_seven (-0.50 T)?!

Checks across ALL 3,133,452 inputs:
  1. Are v[2] (=q17), v[1] (=q16), v[0] (=q15), r[0], r[1] (or any nonzero linear combo of them)
     EXACT deterministic functions of (word[0..24], F[0..3], remaining idle wires)?
  2. How many bits of `word` (e.g. top bits word[16..24]!) are needed to determine v[2] (q17),
     v[1] (q16), v[0] (q15) with 100% accuracy across ALL 3,133,452 inputs?!
  3. Exact ANF / multiplicative complexity (number of Toffolis!) to compute v[2] (and v[1]!)!
     Remember: if v[2] can be computed in <= 3.00 T (and HMR-erased before router for 0.00 T,
     repaid by Z(v[2], m) after restoring v[2] -> 0.00 T repayment!!), then:
       - router_opt_free3 saves -4.00 T (or -5.00 T with t_ab from END.class!)
       - killing settle_seven saves -0.50 T!
       - NET SAVING = -1.50 to -3.50 T (or even -4.50 T if v[2] costs 1-2 T!!)!
"""
import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parent.parent
SKIP = ARCH / "council58" / "skip"
BACKEND = ARCH / "q36_back_end"
for _p in (str(BACKEND), str(SKIP), str(SKIP / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from numeric import M
from exception import adjust_pre_div2
from folded import correction
import build_q36_back_end as bq
import bm_opt

def main():
    t0 = time.time()
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    corr = correction()

    # Generate ALL 3,133,452 inputs (takes ~1.5s vectorized!)
    N = 3133452
    xs = np.arange(1, N + 1, dtype=np.int64)
    # Process in chunks to keep memory tiny, collecting unique (top_bits, v0, v1, v2, r0, r1)!
    # First check on a dense 200,000-sample covering ALL q=128..255 and ALL k=0..9!
    # Wait: all 3,133,452 inputs fit easily in ~100MB RAM! Let's compute ALL 3,133,452 exact (q, y, r, k)!
    print("Computing exact (q, y, r, k) across ALL 3,133,452 inputs...", flush=True)
    y_all = np.empty(N, dtype=np.int32)
    v_all = np.empty(N, dtype=np.uint8)
    r_all = np.empty(N, dtype=np.uint8)
    k_all = np.empty(N, dtype=np.uint8)

    chunk = 524288
    for lo in range(0, N, chunk):
        hi = min(lo + chunk, N)
        xb = xs[lo:hi]
        kr, qi, P, _, _ = adjust_pre_div2(xb)
        u = 2 * P + corr[(P >> 7) + 2048]
        yb, rb = bm_opt.adjusted(qi, u, kr, taps=taps)
        y_all[lo:hi] = (yb & ((1 << 25) - 1)).astype(np.int32)
        v_all[lo:hi] = (qi - 128).astype(np.uint8)
        r_all[lo:hi] = rb.astype(np.uint8)
        k_all[lo:hi] = kr.astype(np.uint8)
    print(f"Done 3.13M forward model in {time.time()-t0:.2f}s!", flush=True)

    # Check exact determinism of v[2] (=q17), v[1] (=q16), v[0] (=q15), r[0], r[1]
    # as functions of top-m bits of word (word[25-m .. 24]) plus subsets of the OTHER idle wires!
    v0 = (v_all >> 0) & 1
    v1 = (v_all >> 1) & 1
    v2 = (v_all >> 2) & 1
    r0 = (r_all >> 0) & 1
    r1 = (r_all >> 1) & 1

    # Check how many bits of word determine v[2] (q17), v[1] (q16), v[0] (q15)!
    print("\n=== 1. Exact determinism of v[2] (q17), v[1] (q16), v[0] (q15) from top bits of word (w24..w_{25-m}) ===")
    for name, target, extra_bits in [
        ("v[2] (q17) from word[25-m..24] + (v0, v1)", v2, (v0.astype(np.int64) | (v1.astype(np.int64) << 1))),
        ("v[2] (q17) from word[25-m..24] ONLY", v2, np.zeros(N, dtype=np.int64)),
        ("v[1] (q16) from word[25-m..24] + (v0, v2)", v1, (v0.astype(np.int64) | (v2.astype(np.int64) << 1))),
        ("v[1] (q16) from word[25-m..24] + v0 ONLY", v1, v0.astype(np.int64)),
        ("v[0] (q15) from word[25-m..24] + (v1, v2)", v0, (v1.astype(np.int64) | (v2.astype(np.int64) << 1))),
        ("v[0] (q15) from word[25-m..24] ONLY", v0, np.zeros(N, dtype=np.int64)),
        ("r[0] from word[0..24] + (v0,v1,v2,r1)", r0, (v0.astype(np.int64) | (v1.astype(np.int64)<<1) | (v2.astype(np.int64)<<2) | (r1.astype(np.int64)<<3))),
        ("r[1] from word[0..24] + (v0,v1,v2,r0)", r1, (v0.astype(np.int64) | (v1.astype(np.int64)<<1) | (v2.astype(np.int64)<<2) | (r0.astype(np.int64)<<3))),
    ]:
        if name.startswith("r["):
            # Full 25-bit word + extra
            keys = (y_all.astype(np.int64) << 4) | extra_bits
            # Sort keys and check if any equal key has different target!
            order = np.argsort(keys)
            ks = keys[order]; ts = target[order]
            same = ks[1:] == ks[:-1]
            confl = int(np.sum(same & (ts[1:] != ts[:-1])))
            print(f"  {name}: conflicts = {confl}")
            continue
        for m in range(5, 16):
            shift = 25 - m
            keys = ((y_all.astype(np.int64) >> shift) << 2) | extra_bits
            max_k = int(keys.max()) + 1
            seen = np.full(max_k, -1, dtype=np.int8)
            # Check conflicts via bincount!
            c0 = np.bincount(keys[target == 0], minlength=max_k)
            c1 = np.bincount(keys[target == 1], minlength=max_k)
            confl = int(np.sum((c0 > 0) & (c1 > 0)))
            if confl == 0:
                used = int(np.sum((c0 > 0) | (c1 > 0)))
                print(f"  *** EXACT!! {name} at m={m} (word[{shift}..24]): 0 conflicts!! ({used}/{max_k} keys used) ***")
                break
        else:
            # Also check with ALL 25 bits of word!
            keys = (y_all.astype(np.int64) << 2) | extra_bits
            order = np.argsort(keys)
            ks = keys[order]; ts = target[order]
            confl = int(np.sum((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])))
            print(f"  {name}: m<=15 had conflicts; full 25b conflicts = {confl}")

    # ALSO check if v[3] (q18) ALREADY freed in recode() had conflicts or exact table on m bits!
    v3 = (v_all >> 3) & 1
    for m in range(4, 12):
        shift = 25 - m
        keys = ((y_all.astype(np.int64) >> shift) << 3) | (v0.astype(np.int64) | (v1.astype(np.int64)<<1) | (v2.astype(np.int64)<<2))
        max_k = int(keys.max()) + 1
        c0 = np.bincount(keys[v3 == 0], minlength=max_k)
        c1 = np.bincount(keys[v3 == 1], minlength=max_k)
        if int(np.sum((c0 > 0) & (c1 > 0))) == 0:
            print(f"  [REF] v[3] (q18) exact at m={m} (word[{shift}..24] + v[0..2])")
            break

    # ALSO check: what is the MINIMUM bit-set (ANY subset of word[0..24], v[0..2], r[0..1], F[0..3])
    # that determines v[2] (q17), v[1] (q16), v[0] (q15)?!
    # Wait: remember in endpoint.py, q18, q19, q20 ONLY used 6 inputs (`word[20..24]` + `q18`!)!
    # Wait: why did `q20` (v[5]) only need `word[22..24]` and `q19` (v[4]) only need `q18, w21..w25`?
    # Because `q` is monotonic in `y` (`y ≈ 2^33 / q`)!
    # Let's check for EACH of v[2], v[1], v[0] with +v[3..6] ALREADY restored (wait: we can restore v[2] AFTER v[3..6]? NO, v[3] uses v[2] in cz, wait: v[3..5] restore doesn't USE v[2] as an INPUT — let's check!)
    print("\n=== 2. Check exact inputs of q18, q19, q20 in endpoint.py & test v[2] from (v[3..6], word)!! ===")
    from program import program
    for nm in ("q18", "q19", "q20"):
        p = program(nm)
        print(f"  program({nm}): inputs={p['inputs']}")
    # WAIT A SECOND!! CHECK IF v[2] IS DETERMINED BY (word[17..24] + v[3..6]!) OR (word[18..24] + v[3..6])!!
    # If q18, q19, q20 do NOT use v[2] as an input, we can restore q18, q19, q20 FIRST (and delay cz(v[3],v[2],mb) until v[2] is restored!),
    # AND THEN restore v[2] using q18, q19, q20 (v[3..5]) + word!!
    v3456 = (v_all >> 3).astype(np.int64)  # 4 bits: v[3], v[4], v[5], v[6]!
    for label, tgt, ex_bits, ex_w in [
        ("v[2] from word[25-m..24] + v[3..6] (4b)", v2, v3456, 4),
        ("v[2] from word[25-m..24] + v[3..6] + v[0..1] (6b)", v2, (v3456 << 2) | (v_all & 3).astype(np.int64), 6),
        ("v[1] from word[25-m..24] + v[2..6] (5b)", v1, (v_all >> 2).astype(np.int64), 5),
        ("v[0] from word[25-m..24] + v[1..6] (6b)", v0, (v_all >> 1).astype(np.int64), 6),
    ]:
        for m in range(3, 14):
            shift = 25 - m
            keys = ((y_all.astype(np.int64) >> shift) << ex_w) | ex_bits
            max_k = int(keys.max()) + 1
            c0 = np.bincount(keys[tgt == 0], minlength=max_k)
            c1 = np.bincount(keys[tgt == 1], minlength=max_k)
            confl = int(np.sum((c0 > 0) & (c1 > 0)))
            if confl == 0:
                used = int(np.sum((c0 > 0) | (c1 > 0)))
                print(f"  *** EXACT!! {label} at m={m} (word[{shift}..24], total {m+ex_w} inputs): 0 conflicts ({used} used) ***")
                break
        else:
            print(f"  {label}: conflicts even at m=13")

    print(f"\nElapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
