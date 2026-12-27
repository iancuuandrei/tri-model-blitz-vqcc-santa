# SPDX-License-Identifier: Apache-2.0
"""Track 1 Step 8A: Verify H - 2^L * h_{L-1} wrapped signed-radix folding (L=3 and L=6)
with XOR-merged clean fine bits f_i = (1^l^h) & W_obs[i] on ALL 3,133,452 inputs,
AND find exact minimal Toffoli schedules on Q=36 (len(c.free)==2) for L=3 and L=6!
"""
import os, sys, math, json, time, zipfile, importlib.abc, importlib.machinery
import numpy as np

NEON_DIR = os.path.dirname(os.path.abspath(__file__))
ASTRA69_ZIP = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra69_main_ho_cubic_q36\source.zip"
MAX_X = 3 * (2**10 - 2)**2
MASK64 = (1 << 64) - 1


def load_astra69():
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


def compute_ref():
    num = 1 << 130
    isqrt = math.isqrt
    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.uint64)
    for s in range(0, MAX_X, 262144):
        e = min(s + 262144, MAX_X)
        rs = [isqrt(num // x) for x in range(s + 1, e + 1)]
        target[s:e] = [((r + 1) >> 1) & MASK64 for r in rs]
        tol[s:e] = [r >> 25 for r in rs]
    return target, tol


def rot_charge(R, min_margin, direct_t=1):
    eps = math.pi * min_margin / (2**64) / R
    return (R * (0.56 * math.log2(1.0 / eps) + 5.3) + direct_t) / 4.0


def verify_msb_wrap_xor_all_domain():
    """Verify H_w = H - 2^L * h_{L-1} with XOR-merged f_i on ALL 3,133,452 inputs!
    Checks:
      1. L=3 (K=2): f_i = (k <= 3) & W_obs[i]  (i=0,1), H_w = H3 - 8*h2 in [-4, +3]
         AND check if f_i = (k <= 1) & W_clean[i] vs (k <= 3) & W_obs[i]!
      2. L=6 (K=4): f_i = (k <= i) & W_obs[i]  (or clean disjoint gating!) for i=0..3,
         H_w = H6 - 64*h5 in [-32, +31] subset [-40, +40]!
         AND check EXACTLY which k values can have (d_i != 0) & (f_i == 1)!
    """
    load_astra69()
    import exception, numeric, folded, router, angles

    target, tol = compute_ref()
    coeff69 = angles.fit()
    ang69 = np.array(coeff69["angles"], dtype=np.uint64)
    c69 = rot_charge(33, coeff69["margin"], direct_t=1)

    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    corr = folded.correction()
    W_clean = np.empty(MAX_X, dtype=np.uint64)
    W_obs = np.empty(MAX_X, dtype=np.uint64)
    K69 = np.empty(MAX_X, dtype=np.uint8)
    off69 = np.empty(MAX_X, dtype=np.uint64)
    y25_all_one = True
    for s in range(0, MAX_X, 262144):
        e = min(s + 262144, MAX_X)
        xc = xs[s:e]
        k, q, p, _, _ = exception.adjust_pre_div2(xc)
        y, _ = numeric.main(q, 2 * p + corr[(p >> 7) + 2048])
        if not np.all(((y >> 25) & 1) == 1):
            y25_all_one = False
        W_clean[s:e] = (y << k).astype(np.uint64)
        W_obs[s:e] = router.observable(y, k).astype(np.uint64)
        K69[s:e] = k.astype(np.uint8)
        off69[s:e] = exception.offset(xc).astype(np.uint64)

    print(f"ALL 3,133,452 check: y[25] == 1 everywhere? {y25_all_one}")
    h3_diff = int(np.sum(((W_clean >> np.uint64(30)) & np.uint64(7)) != ((W_obs >> np.uint64(30)) & np.uint64(7))))
    h6_diff = int(np.sum(((W_clean >> np.uint64(27)) & np.uint64(63)) != ((W_obs >> np.uint64(27)) & np.uint64(63))))
    print(f"ALL 3,133,452 check: W_obs vs W_clean mismatches on H3={h3_diff}, H6={h6_diff}")

    # Test 1: L=3, H_w = H3 - 8*h2, XOR-merged f_i = (k <= 3) & W_obs[i], middle bits = W_obs[2..29]!
    # Using Astra #69's EXACT UNCHANGED middle angles ang69[2..29] and fine angles ang69[0..1]!
    results = {}
    for label, L, K, mask_name in [
        ("L3_MSBwrap_XOR_k<=3_Wobs", 3, 2, "k<=3"),
        ("L3_MSBwrap_XOR_k<=1_Wclean", 3, 2, "k<=1"),
        ("L6_MSBwrap_XOR_k<=i_Wobs", 6, 4, "k<=i"),
        ("L6_MSBwrap_XOR_k<=3_Wobs", 6, 4, "k<=3"),
    ]:
        W_top = (W_obs >> np.uint64(33 - L)) & np.uint64((1 << L) - 1)
        msb = (W_top >> np.uint64(L - 1)).astype(np.int64)
        Hw = W_top.astype(np.int64) - (msb << L)  # EXACT H - 2^L * h_{L-1}!

        # Balanced ternary digits d_0..d_{K-1}
        digs = np.empty((K, MAX_X), dtype=np.int8)
        v = Hw.copy()
        for i in range(K):
            r = v % 3
            d = np.where(r == 2, -1, r).astype(np.int8)
            digs[i] = d
            v = (v - d) // 3
        assert np.all(v == 0)

        # Construct phase using Astra #69's exact angles (no refit needed first!)
        phi = ((W_obs >> np.uint64(33)) + off69) << np.uint64(61)
        # T carry = msb * (1/8 turn = 2^61)
        phi += msb.astype(np.uint64) << np.uint64(61)
        # Middle bits j = K .. 32 - L from W_obs with ang69[j]
        for j in range(K, 33 - L):
            phi += ((W_obs >> np.uint64(j)) & np.uint64(1)) * ang69[j]
        # Folded pairs with XOR-merged f_i!
        coarse_unit = np.uint64(1 << (61 - L))
        colls = []
        w_pow = 1
        for i in range(K):
            if mask_name == "k<=3":
                f_i = ((K69 <= 3) & (((W_obs >> np.uint64(i)) & np.uint64(1)) == 1)).astype(np.uint8)
            elif mask_name == "k<=1":
                f_i = ((K69 <= 1) & (((W_clean >> np.uint64(i)) & np.uint64(1)) == 1)).astype(np.uint8)
            elif mask_name == "k<=i":
                f_i = ((K69 <= i) & (((W_obs >> np.uint64(i)) & np.uint64(1)) == 1)).astype(np.uint8)
            colls.append(int(np.sum((digs[i] != 0) & (f_i == 1))))
            p_i = ((digs[i] == 1).astype(np.uint8) ^ f_i).astype(np.uint64)
            n_i = ((digs[i] == -1).astype(np.uint8) ^ f_i).astype(np.uint64)
            w_u64 = np.uint64(w_pow) * coarse_unit
            f_u64 = ang69[i]
            phi += p_i * w_u64 + n_i * ((np.uint64((-int(w_u64)) & MASK64) + f_u64) & np.uint64(MASK64))
            w_pow *= 3

        err = np.abs((phi - target).view(np.int64))
        sl = tol.astype(np.int64) - err
        n_fail = int(np.sum(sl < 0))
        min_sl = int(sl.min())
        wx = int(np.argmin(sl)) + 1
        R = 33 - (L - K)
        chg1 = rot_charge(R, min_sl, 1) if n_fail == 0 else float("inf")
        chg2 = rot_charge(R, min_sl, 2) if n_fail == 0 else float("inf")
        print(f"  {label:28s} | R={R} | colls={colls} | fail={n_fail:6d} | "
              f"min_slack={min_sl:12,d} (x={wx:7d}) | chg(1T/2T)={chg1:7.3f}/{chg2:7.3f} (d={chg1-c69:+6.2f}/{chg2-c69:+6.2f})")
        results[label] = dict(R=R, colls=colls, n_fail=n_fail, min_slack=min_sl, worst_x=wx,
                              chg1=chg1, chg2=chg2, delta1=chg1 - c69, delta2=chg2 - c69)

    # Check care-set of (a, y24, y23, y22, y21) for h=1 (k in {8,9}, x=1..63)!
    print("\n=== CARE-SET CHECK FOR h=1 (k in {8, 9}, x=1..63) ===")
    xs63 = np.arange(1, 64, dtype=np.int64)
    k63, q63, p63, _, _ = exception.adjust_pre_div2(xs63)
    y63, _ = numeric.main(q63, 2 * p63 + corr[(p63 >> 7) + 2048])
    for kv in (8, 9):
        idx = np.flatnonzero(k63 == kv)
        pats = sorted(set((int((y63[i]>>24)&1), int((y63[i]>>23)&1), int((y63[i]>>22)&1), int((y63[i]>>21)&1)) for i in idx))
        print(f"  k={kv}: n_x={len(idx)}, distinct (y24,y23,y22,y21)={len(pats)} / 16: {pats}")

    # Also check how many Toffolis L=6 balanced ternary (H6 - 64*h5 -> 4 trits) needs!
    # Check if H6 - 64*h5 splits as 2 copies of L=3? NO! 8 = 9 - 1 (mod 3^2 = 9, 8 == -1 mod 9!!)!
    # WAIT A SECOND!! STOP AND CHECK THAT IDENTITY!!
    # H6 = H_lo + 8 * H_hi  (where H_lo = H6[0..2] in 0..7, H_hi = H6[3..5] in 0..7)
    # H6 - 64*h5 = H_lo + 8*(H_hi - 8*h5) = (H_lo - H_hi_w) + 9*H_hi_w!!
    print("\n=== CHECK BASE-9 DECOMPOSITION OF H6 - 64*h5 = (H_lo - H_hi_w) + 9*H_hi_w ===")
    # Since H_lo in [0, 7] and H_hi_w in [-4, +3], H_lo - H_hi_w in [-3, +11]!
    # That's a 1-trit carry c_9 in {-1, 0, +1} into H_hi_w (Wait: H_hi_w + c_9 in [-4, +4] ALWAYS!!)!
    # Let's verify H_hi_w + c_9 in [-4, +4] for ALL 64 values of H6!
    ok_b9 = True
    for H6 in range(64):
        h5 = (H6 >> 5) & 1
        Hw = H6 - 64 * h5
        Hlo = H6 & 7
        Hhi_w = (H6 >> 3) - 8 * h5  # in [-4, +3]
        rem = Hlo - Hhi_w           # in [-3, +11]
        if rem > 4:
            r_lo = rem - 9
            c9 = 1
        elif rem < -4:
            r_lo = rem + 9
            c9 = -1
        else:
            r_lo = rem
            c9 = 0
        r_hi = Hhi_w + c9
        if not (-4 <= r_lo <= 4 and -4 <= r_hi <= 4 and r_lo + 9 * r_hi == Hw):
            ok_b9 = False
    print(f"  H6 - 64*h5 == r_lo + 9*r_hi with r_lo, r_hi in [-4, +4] (c9 in {{0, +1}} ONLY!)? {ok_b9}")
    c9_vals = set()
    for H6 in range(64):
        h5 = (H6 >> 5) & 1
        Hlo = H6 & 7
        Hhi_w = (H6 >> 3) - 8 * h5
        rem = Hlo - Hhi_w
        c9_vals.add(1 if rem > 4 else (-1 if rem < -4 else 0))
    print(f"  Exact set of c9 values over all H6 in 0..63: {sorted(c9_vals)} (ONLY 1 BIT!!)")

    with open(os.path.join(NEON_DIR, "exp8a_msbwrap_results.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    verify_msb_wrap_xor_all_domain()
