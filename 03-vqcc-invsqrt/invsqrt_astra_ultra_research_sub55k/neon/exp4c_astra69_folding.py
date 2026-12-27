# SPDX-License-Identifier: Apache-2.0
"""Track 1 BREAKTHROUGH TEST 3: Exact Astra #69 Unchanged-Word Binary-Aligned Signed-Radix Folding
+ Rounded L=9 (R=29) Test + Exact Gate Count of the H -> Trits Encoder!

Fixes the top-3-bit Clifford+T term (w >> 33) in the Astra #69 exact-word reconstruction,
verifies #69's exact 58,713,142 margin baseline, and tests:
  - A69_L3_3x2  (R=32, H=3 bits, F=2 bits -> 100% DISJOINT by k!)
  - A69_L4_3x3  (R=32, H=4 bits, F=3 bits -> 100% DISJOINT by k!)
  - A69_L6_3x4  (R=31, H=6 bits, F=4 bits -> saves 2 arbitrary rotations = -14.3 T-eq!)
  - A69_L7_3x5  (R=31, H=7 bits, F=5 bits)
  - A69_L7_3337 (R=31, H=7 bits, F=4 bits, [3,3,3,7])
  - A69_L9_3x6  (R=30, H=9 bits, F=6 bits -> saves 3 arbitrary rotations = -21.5 T-eq!)
AND checks ideal W32_L9_3x6_sh2 with exact bit-rounding at R=29!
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


def compute_ref():
    t0 = time.time()
    num = 1 << 130
    isqrt = math.isqrt
    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.uint64)
    chunk = 262144
    for s in range(0, MAX_X, chunk):
        e = min(s + chunk, MAX_X)
        rs = [isqrt(num // x) for x in range(s + 1, e + 1)]
        target[s:e] = [((r + 1) >> 1) & MASK64 for r in rs]
        tol[s:e] = [r >> 25 for r in rs]
    print(f"Ref computed in {time.time()-t0:.2f}s")
    return target, tol


def rot_charge(R, min_margin, direct_t=1):
    eps = math.pi * min_margin / (2**64) / R
    return (R * (0.56 * math.log2(1.0 / eps) + 5.3) + direct_t) / 4.0


def mixed_radix_digits(H_signed, radices):
    K = len(radices)
    digs = np.empty((K, len(H_signed)), dtype=np.int8)
    v = H_signed.astype(np.int64).copy()
    for i, b in enumerate(radices):
        half = b // 2
        r = v % b
        d = np.where(r > half, r - b, r).astype(np.int8)
        digs[i] = d
        v = (v - d) // b
    assert np.all(v == 0)
    return digs


def main():
    target, tol = compute_ref()
    load_astra69_modules()
    import exception, numeric, folded, router, angles

    t0 = time.time()
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    corr = folded.correction()
    W69 = np.empty(MAX_X, dtype=np.uint64)
    K69 = np.empty(MAX_X, dtype=np.uint8)
    off69 = np.empty(MAX_X, dtype=np.uint64)
    chunk = 262144
    for s in range(0, MAX_X, chunk):
        e = min(s + chunk, MAX_X)
        xc = xs[s:e]
        k, q, p, _, _ = exception.adjust_pre_div2(xc)
        y, _ = numeric.main(q, 2 * p + corr[(p >> 7) + 2048])
        w = router.observable(y, k)
        W69[s:e] = w.astype(np.uint64)
        K69[s:e] = k.astype(np.uint8)
        off69[s:e] = exception.offset(xc).astype(np.uint64)
    print(f"Computed Astra #69 exact W69 for all {MAX_X} inputs in {time.time()-t0:.2f}s")

    coeff69 = angles.fit()
    ang69 = np.array(coeff69["angles"], dtype=np.uint64)
    d69 = np.array(coeff69["delta"], dtype=np.int64)
    print("Astra #69 delta[27..32]:", d69[27:33].tolist())
    print("Astra #69 delta[0..5]:  ", d69[0:6].tolist())

    # Exact #69 baseline (incl. top 3 Clifford+T bits W69[33..35] + off69):
    # Note: router.observable(y, k) puts bits 0..32 into w[0..32] AND bits 33..35 into w[33..35]?
    # Let's check max(W69 >> 33)!
    print("max(W69 >> 33) =", int((W69 >> np.uint64(33)).max()))
    phi69 = ((W69 >> np.uint64(33)) << np.uint64(61)) + (off69 << np.uint64(61))
    for j in range(33):
        phi69 += ((W69 >> np.uint64(j)) & np.uint64(1)) * ang69[j]
    diff69 = (phi69 - target).view(np.int64)
    used69 = np.abs(diff69).view(np.uint64)
    slack69 = tol.astype(np.int64) - used69.astype(np.int64)
    m69 = int(slack69.min())
    c69 = rot_charge(33, m69)
    print(f"Astra #69 VERIFIED BASELINE: fail={int(np.sum(used69 > tol))}, "
          f"min_slack={m69:,} (x={int(np.argmin(slack69))+1}), charge={c69:.6f} (expected 236.101017)")

    # Check disjointness of H = W69[33-L..32] and F = W69[0..K-1] across ALL 3,133,452 inputs!
    print("\n=== ASTRA #69 EXACT-WORD BINARY-ALIGNED SIGNED-RADIX FOLDING (ALL 3,133,452 INPUTS) ===")
    results = []
    for L, radices, shift_H, nm in [
        (3, [3, 3], 0, "A69_L3_3x2_R32"),
        (4, [3, 3, 3], 0, "A69_L4_3x3_R32"),
        (6, [3, 3, 3, 3], 0, "A69_L6_3x4_R31"),
        (7, [3, 3, 3, 3, 3], 0, "A69_L7_3x5_R31"),
        (7, [3, 3, 3, 7], 0, "A69_L7_3337_R31"),
        (9, [3, 3, 3, 3, 3, 3], 2, "A69_L9_3x6_sh2_R30"),
    ]:
        K = len(radices)
        B_mid = 33 - L - K
        rots_coarse = sum(2 if b == 3 else 3 for b in radices)
        R_total = rots_coarse + B_mid
        M_prod = 1
        for b in radices:
            M_prod *= b
        half_M = (M_prod - 1) // 2
        N_sec = 1 << L

        # Low 33 bits of W69:
        W33 = W69 & np.uint64((1 << 33) - 1)
        H = (W33 >> np.uint64(33 - L)).astype(np.int64)
        H_s = (H - shift_H) % N_sec
        H_wrap = np.where(H_s > half_M, H_s - N_sec, H_s)
        oob = np.flatnonzero(np.abs(H_wrap) > half_M)
        if len(oob) > 0:
            print(f"  {nm:20s}: OOB={len(oob)}")
            continue
        digs = mixed_radix_digits(H_wrap, radices)

        # Check disjointness: for each level i, how many inputs have digs[i] != 0 AND F[i] != 0?
        overlaps = []
        for i in range(K):
            fi = (W33 >> np.uint64(i)) & np.uint64(1)
            ov = int(np.sum((digs[i] != 0) & (fi == 1)))
            overlaps.append(ov)

        # Compute exact phase mod 1 turn!
        # Top 3 bits from W69 >> 33 plus off69 plus T-carry from wrapping H_wrap mod 2^L:
        coarse_unit = np.uint64(1 << (61 - L))
        t_carry = (H - shift_H) - H_wrap  # exact multiple of 2^L -> exact multiple of 1/8 turn!
        phi = (((W69 >> np.uint64(33)) + off69) << np.uint64(61)) + (t_carry.astype(np.uint64) * coarse_unit)
        # Implicit origin shift_H * coarse_unit (0 extra rotations via X; Z_POW; X):
        phi += np.uint64(shift_H) * coarse_unit
        # Middle bits j = K .. 32 - L: keep EXACT #69 fitted angles ang69[j]!
        for j in range(K, 33 - L):
            phi += ((W33 >> np.uint64(j)) & np.uint64(1)) * ang69[j]
        # Folded coarse+fine rotations:
        weight = 1
        for i, b in enumerate(radices):
            w_u64 = np.uint64(weight) * coarse_unit
            # Can also include linear delta adjustment on coarse weight? First test pure nominal coarse + ang69[i] fine!
            f_u64 = ang69[i]
            f_bit = ((W33 >> np.uint64(i)) & np.uint64(1))
            d_i = digs[i]
            if b == 3:
                p_i = ((d_i == 1) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
                n_i = ((d_i == -1) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
                phi += p_i * w_u64 + n_i * (np.uint64((-int(w_u64)) & MASK64) + f_u64)
            elif b == 7:
                a1 = ((d_i == 1) | (d_i == 3) | (d_i == -2) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
                a2 = ((d_i == 2) | (d_i == 3) | (d_i == -1) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
                a3 = ((d_i < 0) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
                phi += a1 * w_u64 + a2 * (np.uint64(2) * w_u64) + a3 * (np.uint64((-3 * int(w_u64)) & MASK64) + f_u64)
            weight *= b

        diff_f = (phi - target).view(np.int64)
        used_f = np.abs(diff_f).view(np.uint64)
        n_fail = int(np.sum(used_f > tol))
        slack_f = tol.astype(np.int64) - used_f.astype(np.int64)
        min_s = int(slack_f.min())
        wx = int(np.argmin(slack_f)) + 1
        # Check how many extra direct T gates are needed (t_carry != 0):
        # Wait: t_carry is XORed into the EXISTING 1/8-turn T gate (or 1 extra direct T = +0.25 T-eq max)!
        # Let's price conservatively with direct_t = 2 (+0.25 T-eq) AND direct_t = 1 (fused)!
        chg_1t = rot_charge(R_total, min_s, direct_t=1) if min_s > 0 else float("inf")
        chg_2t = rot_charge(R_total, min_s, direct_t=2) if min_s > 0 else float("inf")
        print(f"  {nm:20s} | R={R_total:2d} (saved {33-R_total}) | fail={n_fail:5d} | "
              f"slack={min_s:11,d} (x={wx:7d}) | chg(1T/2T)={chg_1t:7.3f}/{chg_2t:7.3f} "
              f"(delta={chg_1t-c69:+6.2f}/{chg_2t-c69:+6.2f} T-eq) | overlaps(d!=0 & f=1)={overlaps}")
        results.append(dict(
            name=nm, L=L, radices=radices, shift_H=shift_H, R=R_total,
            n_fail=n_fail, min_slack=min_s, worst_x=wx,
            charge_1t=chg_1t, charge_2t=chg_2t,
            delta_teq_1t=chg_1t - c69, delta_teq_2t=chg_2t - c69,
            overlaps=overlaps,
        ))

    # Also check: what is the MAXIMUM k where W33[i] can be 1, and MINIMUM k where H = W33[33-L..32] can be nonzero!
    print("\n=== EXACT k-DISJOINTNESS PROFILE OF ASTRA #69 W69 ===")
    W33 = W69 & np.uint64((1 << 33) - 1)
    for j in [0, 1, 2, 3, 4, 5, 26, 27, 28, 29, 30, 31, 32]:
        idx = np.flatnonzero((W33 >> np.uint64(j)) & np.uint64(1))
        if len(idx):
            ks = np.unique(K69[idx]).tolist()
            print(f"  bit W[{j:2d}]: count={len(idx):9d}, active k values={ks}")

    out_path = os.path.join(NEON_DIR, "exp4c_astra69_folding_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved receipt to {out_path}")


if __name__ == "__main__":
    main()
