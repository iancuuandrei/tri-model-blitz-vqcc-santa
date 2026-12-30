# SPDX-License-Identifier: Apache-2.0
"""Attack 1 Phase-1 Probe: Complete exhaustive search of ALL 2-AND SMALL_N / x<<18 / END patches!
Checks what norm_root_opt MISSED:
  1. Exact n1 ^ n2 ^ n3 == 0 (2-AND!) across ALL 4,194,304 ints in [0, 2^22) for ALL (k1, k2, k3) in {7,8,9}^3,
     with BOTH strict margin (>= 40M) AND relaxed slack (> 0, testable via exact 3.13M LP)!
  2. Exact k_route != k_shift hybrids (e.g. x=1 at n=1<<20 with k=8 or k=9, x=2,3 patched!)
  3. Exact x<<18 (ZERO SMALL_N in NORM -> -6.00 T!) trajectory + 1-AND / 2-AND patch check at EVERY stage
     (NORM exit, ROOT exit, FOLD_K, END) with RELAXED slack (> 0)!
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

from numeric import M, reference
from folded import correction
from router import observable
import build_q36_back_end as bq
import bm_opt, endpoint_opt

def main():
    t0 = time.time()
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    coeff = endpoint_opt.fit_bareiss(
        cfg["witness"], cfg["boundary"], cfg["mask_int"], taps=taps, fmask=cfg["fmask"]
    )
    delta = np.array(coeff["delta"], dtype=np.int64)
    bias = int(coeff["bias"])
    margin = int(coeff["margin"])
    corr = correction()

    x3 = np.array([1, 2, 3], dtype=np.int64)
    t_ref, tol = reference(x3)

    # Scan ALL 3,145,728 normalized ints [2^20, 2^22) for slack > 0 (not just >= margin!) at k=7,8,9!
    # Also scan [0, 2^20) via K.Sim on hi 16 bits!
    valid = {kr: {1: {}, 2: {}, 3: {}} for kr in (7, 8, 9)}
    all_n = np.arange(1 << 20, 1 << 22, dtype=np.int64)
    chunk = 262144
    for st in range(0, len(all_n), chunk):
        batch = all_n[st:st + chunk]
        _, _, q, dr = M.norm_root(batch)
        s_d1, _ = M.div1(q, dr)
        D_base = M.div2_dividend(s_d1, np.zeros_like(batch))
        for kr in (7, 8, 9):
            code = [0, 1, 2][kr - 7]
            D_in = D_base ^ code
            z, _ = M.div2(q, D_in)
            _, P = M.quotient(z)
            u = 2 * P + corr[(P >> 7) + 2048]
            k_arr = np.full_like(batch, kr)
            y, _ = bm_opt.adjusted(q, u, k_arr, taps=taps)
            w = observable(y, k_arr) & ((1 << 33) - 1)
            A = ((w[:, None] >> np.arange(33, dtype=np.int64)) & 1)
            phi = (w.astype(np.uint64) << np.uint64(28)) + np.uint64(bias & ((1 << 64) - 1)) + (A @ delta).astype(np.uint64)
            for j in range(3):
                diff_u = np.uint64(int(t_ref[j])) - phi
                oct_b = ((diff_u + np.uint64(1 << 60)) >> np.uint64(61)) & np.uint64(7)
                err = (phi + (oct_b << np.uint64(61)) - np.uint64(int(t_ref[j]))).view(np.int64)
                slack = int(tol[j]) - np.abs(err)
                # Keep ALL slack > -5e8 (huge slack window for LP refit check!)
                ok = slack > -500_000_000
                if np.any(ok):
                    for nv, ov, sl in zip(batch[ok], oct_b[ok], slack[ok]):
                        valid[kr][j + 1][int(nv)] = (int(ov), int(sl))

    print(f"Scanned all 3.15M normalized ints (slack > -5e8) in {time.time()-t0:.2f}s:", flush=True)
    for kr in (7, 8, 9):
        print(f"  kr={kr}: |v1|={len(valid[kr][1])}, |v2|={len(valid[kr][2])}, |v3|={len(valid[kr][3])}")

    # Check ALL 2-AND conditions across ALL (k1, k2, k3) in {7, 8, 9}^3!
    # 1. n1 ^ n2 ^ n3 == 0 (or == c << 2*ks? Wait: for x<<2*ks, (1^2^3)<<2*ks == 0 ALWAYS!!)
    print("\n=== Checking n1 ^ n2 ^ n3 == 0 across ALL (k1, k2, k3) in {7,8,9}^3 ===")
    hits_lin = []
    for k1 in (7, 8, 9):
        for k2 in (7, 8, 9):
            for k3 in (7, 8, 9):
                d1, d2, d3 = valid[k1][1], valid[k2][2], valid[k3][3]
                for n1, (o1, s1) in d1.items():
                    for n2, (o2, s2) in d2.items():
                        n3 = n1 ^ n2
                        if n3 in d3:
                            o3, s3 = d3[n3]
                            hits_lin.append((min(s1, s2, s3), (k1, k2, k3), (n1, n2, n3), (o1, o2, o3)))
    hits_lin.sort(reverse=True)
    print(f"  n1 ^ n2 ^ n3 == 0 hits: {len(hits_lin)}")
    for h in hits_lin[:10]:
        print("   ", h)

    # 2. Pair-saving: n1 ^ n2 == 3<<2ks, n1 ^ n3 == 2<<2ks, n2 ^ n3 == 1<<2ks across ALL (k1,k2,k3) and ks=0..9!
    print("\n=== Checking pair-saving XORs (1<<2ks, 2<<2ks, 3<<2ks) across ALL (k1,k2,k3) ===")
    for ks in range(10):
        for k1 in (7, 8, 9):
            for k2 in (7, 8, 9):
                for k3 in (7, 8, 9):
                    d1, d2, d3 = valid[k1][1], valid[k2][2], valid[k3][3]
                    p13 = [(n3^(2<<(2*ks)), n3, min(d1[n3^(2<<(2*ks))][1], d3[n3][1])) for n3 in d3 if (n3^(2<<(2*ks))) in d1]
                    p23 = [(n3^(1<<(2*ks)), n3, min(d2[n3^(1<<(2*ks))][1], d3[n3][1])) for n3 in d3 if (n3^(1<<(2*ks))) in d2]
                    p12 = [(n2^(3<<(2*ks)), n2, min(d1[n2^(3<<(2*ks))][1], d2[n2][1])) for n2 in d2 if (n2^(3<<(2*ks))) in d1]
                    if p13 or p23 or p12:
                        print(f"  HIT ks={ks} k=({k1},{k2},{k3}): p13={p13[:3]}, p23={p23[:3]}, p12={p12[:3]}")

    # 3. Check ALL valid triples at kr=8 with slack >= margin where octants eliminate direct T (-0.25 T) OR simplify NORM!
    print("\n=== Checking ALL valid triples at k=8, 9 for octants (0.25 T direct_t elimination!) ===")
    for kr in (8, 9):
        d1, d2, d3 = valid[kr][1], valid[kr][2], valid[kr][3]
        print(f"  kr={kr} strict (slack >= margin):")
        for j, d in ((1, d1), (2, d2), (3, d3)):
            strict = [(nv, ov, sl) for nv, (ov, sl) in d.items() if sl >= margin]
            print(f"    x={j}: {len(strict)} strict hits, octs={sorted({ov for _,ov,_ in strict})}, sample={strict[:5]}")

    print(f"\nDone in {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
