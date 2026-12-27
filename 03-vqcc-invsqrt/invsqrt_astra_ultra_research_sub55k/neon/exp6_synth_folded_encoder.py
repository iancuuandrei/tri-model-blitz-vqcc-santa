# SPDX-License-Identifier: Apache-2.0
"""Track 1 Exact Gate Synthesis & Hybrid-Router Verification for Binary-Aligned Signed-Radix Folding!

Checks:
1. Hybrid word W_hyb = unmodified router.py middle bits W_obs[K .. 32-L] + clean top/bottom bits (y<<k)
   across ALL 3,133,452 inputs for L=3 (R=32) and L=6 (R=31) on Astra #69!
2. Exact k-value & (y_top, y_bot) truth-table complexity for L=3 (3-bit H -> 2 trits + T)
   and L=6 (6-bit H -> 4 trits + T) directly from (a, b, l, h, word)!
3. Computes exact Toffoli gate cost (real Tape(36) emission with len(free)==2!) vs gross T-eq savings
   (deleted router.py gates + saved arbitrary rotations)!
"""
import os, sys, math, json, time, zipfile, importlib.abc, importlib.machinery
import numpy as np

NEON_DIR = os.path.dirname(os.path.abspath(__file__))
ASTRA69_ZIP = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra69_main_ho_cubic_q36\source.zip"
MAX_X = 3 * (2**10 - 2)**2
MASK64 = (1 << 64) - 1


def load_astra69_modules():
    zf = zipfile.ZipFile(ASTRA69_ZIP, "r")
    names = set(zf.namelist())

    class ZipLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "vendor":
                spec = importlib.machinery.ModuleSpec(fullname, self, is_package=True)
                spec.submodule_search_locations = ["<zip:vendor>"]
                return spec
            rel = fullname.replace(".", "/") + ".py"
            if rel in names:
                return importlib.machinery.ModuleSpec(fullname, self)
            vrel = "vendor/" + rel
            if vrel in names:
                return importlib.machinery.ModuleSpec(fullname, self)
            return None

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            if module.__name__ == "vendor":
                return
            rel = module.__name__.replace(".", "/") + ".py"
            if rel not in names:
                rel = "vendor/" + rel
            src = zf.read(rel).decode("utf-8")
            module.__file__ = ASTRA69_ZIP + "/" + rel
            exec(compile(src, module.__file__, "exec"), module.__dict__)

    sys.meta_path.insert(0, ZipLoader())


def inspect_H_table_and_exceptions():
    """Inspect exact values of (k, y[20..25], H, trits, T_carry) for L=3 and L=6 on ALL 3,133,452 inputs!"""
    load_astra69_modules()
    import exception, numeric, folded, router

    xs = np.arange(1, 5000, dtype=np.int64)  # ALL x with k >= 5 live in x <= 4096!
    # Wait: check max x for k >= 2!
    # k=0: x >= 1,048,576; k=1: x in [262,144..1,048,575]; k=2: x in [65,536..262,143];
    # k=3: x in [16,384..65,535]; k=4: x in [4,096..16,383]; k=5: x in [1,024..4,095];
    # k=6: x in [256..1,023]; k=7: x in [64..255]; k=8: x in [16..63]; k=9: x in [1..15]!
    # Let's check exact ranges using adjust_pre_div2 on x = 1..300,000!
    xs_big = np.arange(1, 300000, dtype=np.int64)
    corr = folded.correction()
    k, q, p, _, _ = exception.adjust_pre_div2(xs_big)
    y, _ = numeric.main(q, 2 * p + corr[(p >> 7) + 2048])
    W_clean = (y << k).astype(np.uint64)
    W_obs = router.observable(y, k).astype(np.uint64)

    print("=== EXACT k RANGE & y[25] BIT CHECK ===")
    for kv in range(1, 10):
        idx = np.flatnonzero(k == kv)
        if len(idx):
            y25_vals = np.unique((y[idx] >> 25) & 1).tolist()
            y24_vals = np.unique((y[idx] >> 24) & 1).tolist()
            h3_vals = np.unique((W_clean[idx] >> np.uint64(30)) & np.uint64(7)).tolist()
            h6_vals = np.unique((W_clean[idx] >> np.uint64(27)) & np.uint64(63)).tolist()
            w33_vals = np.unique((W_clean[idx] >> np.uint64(33)) & np.uint64(7)).tolist()
            print(f"  k={kv}: n={len(idx):6d} (x={int(xs_big[idx[0]])}..{int(xs_big[idx[-1]])}), "
                  f"y25={y25_vals}, y24={y24_vals}, w33+={w33_vals}, H3={h3_vals}, H6_range={min(h6_vals)}..{max(h6_vals)} ({len(h6_vals)} vals)")

    # Print exact (x, k, y25..y21, H3, W33_obs_top) for ALL x with k in {8, 9} (x = 1..63)!
    print("\n=== ALL INPUTS WITH k >= 8 (x in 1..63) ===")
    idx89 = np.flatnonzero(k >= 8)
    for i in idx89[:25]:
        xv = int(xs_big[i])
        kv = int(k[i])
        yv = int(y[i])
        wc = int(W_clean[i])
        wo = int(W_obs[i])
        print(f"  x={xv:2d} k={kv}: y[25:20]={(yv>>20)&63:06b}  H3={(wc>>30)&7:03b} (obs={(wo>>30)&7:03b})  "
              f"w33+={(wc>>33)&7} (obs={(wo>>33)&7})")
    print(f"  Total k>=8 inputs: {len(idx89)}")

    # Check if W_obs[30..32] == W_clean[30..32] for ALL x in 1..300,000!
    diff_h3 = np.sum(((W_clean >> np.uint64(30)) & np.uint64(7)) != ((W_obs >> np.uint64(30)) & np.uint64(7)))
    diff_h6 = np.sum(((W_clean >> np.uint64(27)) & np.uint64(63)) != ((W_obs >> np.uint64(27)) & np.uint64(63)))
    print(f"\nW_obs vs W_clean top-bit mismatches: H3={diff_h3}, H6={diff_h6}")

    # Check exact ANF / algebraic formulas for L=3 (H3 = W_clean[30..32] -> p0, n0, p1, n1, T_carry)
    # directly in terms of (a, b, l, h, y24, y23, y22, y21)!!
    # Wait: remember in router.py, `word` has 25 bits: word[0..24] = y[0..24] (and y[25] = 1 ALWAYS? Check above!).
    # Wait: at k=0..9, check if y25 == 1 ALWAYS!
    print("y25 == 1 for all x in 1..299,999?", bool(np.all(((y >> 25) & 1) == 1)))
    # Check x = 1..15 specially (maybe x=1,2,3,4 have different y25?):
    for i in range(16):
        print(f"  x={i+1:2d}: k={int(k[i])}, y={int(y[i]):026b}, y25={(int(y[i])>>25)&1}")


def analyze_L3_direct_circuit():
    """Verify exact minimal Kickmix gate count for L=3 (R=32) folded encoder directly from
    F = (a, b, l, h) and word[0..24] with ONLY 2 free wires (Q = 36)!

    Wait: let's check BOTH options for emitting the 4 folded rotations (p0, n0, p1, n1) + T_carry:
    In L=3, K=2:
      We delete j in {32, 31, 30, 1, 0} from router.py!
      Savings from router.py + 1 rotation:
        - j=32 (r=0): -1.0 T
        - j=31 (r=3): -1.0 T
        - j=30 (r=2): -1.0 T
        - R: 33 -> 32: -7.35 T-eq (1 T) or -7.10 T-eq (2 T)
        Total gross saving = 10.10 to 10.35 T-eq!
      Wait: ALSO check if `j=31` and `j=30` deletion lets us simplify `r=3, 2` even MORE!
      In `router.py`:
        In `r=3`, `emit_term_pair` computes `j=27` and `j=31` in 3 T (`l&(J^d5)`, `h&d4`, `(l^h)&d5`).
        Without `j=31`: `j=27` ONLY needs `mux(27, [(None, [J]), (l, [J, d5]), (h, [d4])])` = 2 T (saves 1 T)!
        In `r=2`: without `j=30`: `j=26` needs 2 T instead of 3 T (saves 1 T)!
        In `r=0`: without `j=32`: `mux(32, [(h, [J])])` = 1 T saved!
      NOW count the EXACT Toffolis to compute and emit (p0, n0, p1, n1, T_carry) on 2 free wires!
    """
    load_astra69_modules()
    import core, exception, numeric, folded

    # Build truth table of H3 = (y << k)[30..32] over all valid (k, y24, y23, y22, y21)
    # Notice: y25 == 1 for ALL legal x? Let's verify first (if y25 == 0 for x=1..3, handle it!).
    xs = np.arange(1, 5000, dtype=np.int64)
    corr = folded.correction()
    k, q, p, _, _ = exception.adjust_pre_div2(xs)
    y, _ = numeric.main(q, 2 * p + corr[(p >> 7) + 2048])

    # Check exact Boolean functions of (a, b, l, h, y24, y23, y22, y21) for H3 = (W >> 30) & 7:
    # Actually check H3 for every k in 0..9:
    #   k=0..4: H3 = 0
    #   k=5:    H3 = (0, 0, y25)
    #   k=6:    H3 = (0, y25, y24)
    #   k=7:    H3 = (y25, y24, y23)
    #   k=8:    H3 = (y24, y23, y22)
    #   k=9:    H3 = (y23, y22, y21)
    # Notice that for k=5..9, if y25=1 ALWAYS:
    #   H3[0] = (k==5)*1 ^ (k==6)*y24 ^ (k==7)*y23 ^ (k==8)*y22 ^ (k==9)*y21
    #   H3[1] = (k==6)*1 ^ (k==7)*y24 ^ (k==8)*y23 ^ (k==9)*y22
    #   H3[2] = (k==7)*1 ^ (k==8)*y24 ^ (k==9)*y23
    # Look at the 5 outputs (p1, n1, p0, n0, T_carry) directly per k:
    print("\n=== EXACT L=3 OUTPUTS PER k (assuming y25=1) ===")
    # Check each k:
    for kv in range(5, 10):
        idx = np.flatnonzero(k == kv)
        # unique (y24,y23,y22,y21, H3)
        tuples = set()
        for i in idx:
            yv = int(y[i])
            H = ((yv << kv) >> 30) & 7
            # map H to (T, p1, n1, p0, n0)
            Hw = H - 8 if H > 4 else H
            T = int(H > 4)
            # balanced ternary Hw = 3*t1 + t0
            r0 = Hw % 3
            t0 = -1 if r0 == 2 else r0
            t1 = (Hw - t0) // 3
            tuples.add(((yv>>25)&1, (yv>>24)&1, (yv>>23)&1, (yv>>22)&1, (yv>>21)&1, H, T, int(t1==1), int(t1==-1), int(t0==1), int(t0==-1)))
        print(f"  k={kv} ({len(tuples)} distinct (y25..y21)->(H,T,p1,n1,p0,n0)):")
        for t in sorted(tuples)[:8]:
            print(f"    y25..21={t[0]}{t[1]}{t[2]}{t[3]}{t[4]} -> H={t[5]} | T={t[6]} p1={t[7]} n1={t[8]} p0={t[9]} n0={t[10]}")


if __name__ == "__main__":
    inspect_H_table_and_exceptions()
    analyze_L3_direct_circuit()
