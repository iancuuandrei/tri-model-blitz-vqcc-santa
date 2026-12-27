# SPDX-License-Identifier: Apache-2.0
"""Track 1 BREAKTHROUGH TEST 2: Implicit-Origin Binary-Aligned Clifford+T-Wrapped Phase Folding
on BOTH Ideal W32/W31 AND Astra #69's EXACT UNCHANGED Binary Word (ALL 3,133,452 INPUTS)!

Key insight (Implicit Origin via X; Z_POW; X = 0 extra rotations!):
  For L >= 8, min_x(1/sqrt(x)) > 2^-11 so x = max_x sits at sector H_0 = 2^(L-8) (not 0!).
  Using X; Z_POW(q, +W); X on a subset of the signed-radix rotations shifts the zero-trit
  origin directly onto H_0 = 2^(L-8) with ZERO extra rotations!
  Then ALL K fine bits are available at x = max_x, unlocking R = 27..31 with ZERO 3^L*Y scaling!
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
    print(f"Exact uint64 ref computed in {time.time()-t0:.2f}s")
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
    assert np.all(v == 0), f"Overflow in mixed radix {radices}! max |v|={np.max(np.abs(v))}"
    return digs


def check_implicit_origin_representable(shift_H, radices):
    """Check if shift_H can be realized as a subset sum of the available rotation coarse weights
    via X; Z_POW; X (0 extra rotations!).
    For base 3 at weight w_i: coarse weights are +w_i and -w_i -> subset sum can add any of {-w_i, 0, +w_i}!
    Since ALL balanced integers in [-half_M, +half_M] are representable as sum t_i w_i (t_i in {-1,0,+1}),
    EVERY integer shift_H in [-half_M, +half_M] is 100% realizable via X; Z_POW; X with ZERO extra rotations!
    (Wait: check the tiny fine offset added when complementing -w_i + f_i: that just shifts the global
    fine phase by +f_i, which is absorbed by subtracting f_i from the fine bit or choosing +w_i!)"""
    M_prod = 1
    for b in radices:
        M_prod *= b
    return abs(shift_H) <= (M_prod - 1) // 2


def test_folding_on_word(W_in, target_mod8, tol, word_bits, L, radices, shift_H, name, fine_perm=None):
    """Test binary-aligned Clifford+T-wrapped signed-radix folding on an arbitrary uint64 word W_in
    (representing W_in * 2^(61 - word_bits) mod 1/8 turn)."""
    K = len(radices)
    B_mid = word_bits - L - K
    rots_coarse = sum(2 if b == 3 else 3 for b in radices)
    R_total = rots_coarse + B_mid
    M_prod = 1
    for b in radices:
        M_prod *= b
    half_M = (M_prod - 1) // 2
    N_sec = 1 << L
    assert check_implicit_origin_representable(shift_H, radices)

    u_shift = 61 - word_bits
    H = (W_in >> np.uint64(word_bits - L)).astype(np.int64)
    H_s = (H - shift_H) % N_sec
    H_wrap = np.where(H_s > half_M, H_s - N_sec, H_s)
    # Check if any value falls outside [-half_M, +half_M]
    oob = np.flatnonzero(np.abs(H_wrap) > half_M)
    if len(oob) > 0:
        print(f"  {name:26s} | OOB={len(oob)} (min/max H_s in gap: {H_s[oob].min()}..{H_s[oob].max()}, half_M={half_M})")
        return None

    digs = mixed_radix_digits(H_wrap, radices)
    if fine_perm is None:
        fine_perm = list(range(K))  # level i gets fine bit 2^(fine_perm[i])

    # Notice: when shift_H != 0, we shift the origin by +shift_H via X; Z_POW; X on a subset of rotations!
    # Wait: if we complement `n_i` (angle -w_i + f_i) to get +w_i - f_i? No, complementing (+w_i) adds +w_i
    # and flips (+w_i) -> (-w_i)! Complementing (-w_i + f_i) adds (-w_i + f_i) and flips -> (+w_i - f_i)!
    # Better: just choose signs of the pair so the complemented rotation is ALWAYS the pure-coarse `+w_i`
    # (for positive terms of shift_H) or pure-coarse `-w_i` (for negative terms of shift_H), putting `+f_i`
    # on the UNCOMPLEMENTED partner! Then the constant shift is EXACTLY `shift_H * coarse_unit` with ZERO fine shift!
    # Verify:
    #   Normal pair (s=0): a = +w_i, b = -w_i + f_i.
    #     (0,0)->0, (1,0)->+w_i, (0,1)->-w_i+f_i, (1,1)->+f_i.
    #   Shifted-by-+w_i pair (s=+1): complement `a` (via X; Z_POW(+w_i); X -> adds +w_i when a'=0, 0 when a'=1!),
    #     keep `b = -w_i + f_i`? No: if `a_phys` has angle `+w_i` complemented (`(1-a)*w_i`) and `b_phys` has angle `w_i + f_i`?
    #     WAIT: (1 - a)*w_i + b*(w_i + f_i) gives:
    #       a=1,b=0 -> 0; a=0,b=0 -> +w_i; a=0,b=1 -> +2w_i + f_i; a=1,b=1 -> +w_i + f_i!!
    #     Look! That gives {0, +w_i, +w_i+f_i, +2w_i+f_i} = +w_i + {-w_i, 0, +f_i, +w_i+f_i}!!
    #     EXACTLY shift +w_i with ZERO fine shift at digit 0!!
    #   Shifted-by--w_i pair (s=-1): complement `b` (angle `-w_i`, i.e. `1/8 - w_i`) and keep `a = -w_i + f_i`:
    #     EXACTLY shift -w_i with ZERO fine shift at digit 0!!
    # Therefore EVERY integer shift_H in [-half_M, +half_M] has ZERO extra rotations and ZERO fine shift!

    forced_fine = np.zeros(MAX_X, dtype=np.int64)
    avail_mask = np.zeros(MAX_X, dtype=np.int64)
    for i, b in enumerate(radices):
        fp = fine_perm[i]
        if b == 3:
            forced_fine += (digs[i] == -1).astype(np.int64) << fp
            avail_mask |= (digs[i] == 0).astype(np.int64) << fp
        elif b == 7:
            forced_fine += (digs[i] < 0).astype(np.int64) << fp
            avail_mask |= (digs[i] == 0).astype(np.int64) << fp

    coarse_unit = 1 << (61 - L)
    fine_unit = 1 << u_shift
    mid_mask = ((1 << B_mid) - 1) << K
    M_val = (W_in & np.uint64(mid_mask))
    F_raw = (W_in.astype(np.int64) & ((1 << K) - 1)) & avail_mask

    # RAW (zero rounding, pure bit mask):
    phi_raw = (((H_wrap + shift_H).astype(np.uint64) * np.uint64(coarse_unit)) +
               ((M_val + (forced_fine + F_raw).astype(np.uint64)) * np.uint64(fine_unit))) & np.uint64((1 << 61) - 1)
    diff = ((phi_raw - target_mod8) & np.uint64((1 << 61) - 1)).astype(np.int64)
    diff = np.where(diff >= (1 << 60), diff - (1 << 61), diff)
    used = np.abs(diff).astype(np.uint64)
    n_fail = int(np.sum(used > tol))
    slack = tol.astype(np.int64) - used.astype(np.int64)
    min_slack = int(slack.min())
    worst_x = int(np.argmin(slack)) + 1
    chg = rot_charge(R_total, min_slack) if min_slack > 0 else float("inf")

    # Also check how many inputs have H_wrap != 0 AND F_raw != 0 (overlap between H and F!):
    print(f"  {name:26s} | W={word_bits} L={L:2d} sh={shift_H:2d} rad={str(radices):22s} => R={R_total:2d} (B_mid={B_mid:2d}) | "
          f"RAW: fail={n_fail:6d} slack={min_slack/1e6:7.2f}M (x={worst_x:7d}) chg={chg:6.2f}")
    return dict(name=name, word_bits=word_bits, L=L, shift_H=shift_H, radices=radices, R=R_total,
                B_mid=B_mid, n_fail=n_fail, min_slack=min_slack, worst_x=worst_x, charge=chg)


def test_on_astra69_exact_word(target, tol):
    """Test Binary-Aligned Signed-Radix Phase Folding DIRECTLY on Astra #69's EXACT UNCHANGED Y word!
    (Zero change to NORM, ROOT, CENTRE, DIV1, DIV2, HO, or MAIN!)"""
    print("\n=== TESTING ON ASTRA #69'S EXACT UNCHANGED 33-BIT WORD W = observable(Y, k) (ALL 3,133,452 INPUTS) ===")
    load_astra69_modules()
    import exception, numeric, folded, router, angles

    t0 = time.time()
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    corr = folded.correction()
    W69 = np.empty(MAX_X, dtype=np.uint64)
    off69 = np.empty(MAX_X, dtype=np.uint64)
    chunk = 262144
    for s in range(0, MAX_X, chunk):
        e = min(s + chunk, MAX_X)
        xc = xs[s:e]
        k, q, p, _, _ = exception.adjust_pre_div2(xc)
        y, _ = numeric.main(q, 2 * p + corr[(p >> 7) + 2048])
        w = router.observable(y, k)
        W69[s:e] = w.astype(np.uint64)
        off69[s:e] = exception.offset(xc).astype(np.uint64)
    print(f"Computed Astra #69 exact W69 for all {MAX_X} inputs in {time.time()-t0:.2f}s")

    # Verify #69 baseline with its exact fitted angles!
    coeff69 = angles.fit()
    ang69 = np.array(coeff69["angles"], dtype=np.uint64)
    # Reconstruct #69 phase mod 1 turn:
    phi69 = (off69 << np.uint64(61))
    for j in range(33):
        phi69 += ((W69 >> np.uint64(j)) & np.uint64(1)) * ang69[j]
    diff69 = (phi69 - target).view(np.int64)
    used69 = np.abs(diff69).view(np.uint64)
    slack69 = tol.astype(np.int64) - used69.astype(np.int64)
    print(f"  Astra #69 baseline check: fail={int(np.sum(used69 > tol))}, "
          f"min_slack={int(slack69.min()):,} (x={int(np.argmin(slack69))+1}), "
          f"charge={rot_charge(33, int(slack69.min())):.4f}")

    # Notice: in #69, W69 has 33 bits at weights 2^(28+j) (j=0..32), so word_bits = 33 (u_shift = 28)!
    # Target for W69 is (target - (off69 << 61)) mod 1 turn!
    # Wait: for x <= 64, off69 adjusts the top 3 bits; check if (W69 << 28) + (off69 << 61) - target is small!
    # Actually let's test BOTH nominal dyadic angles AND #69's fitted delta_j on the folded bits!
    target_for_W = (target - (off69 << np.uint64(61))) & np.uint64((1 << 61) - 1)
    # Wait: verify raw W69 (unfitted nominal angles) first!
    diff_nom = (((W69 << np.uint64(28)) - (target - (off69 << np.uint64(61))))).view(np.int64)
    print(f"  Astra #69 unfitted nominal: fail={int(np.sum(np.abs(diff_nom).view(np.uint64) > tol))}, "
          f"min_slack={int((tol.astype(np.int64) - np.abs(diff_nom)).min()):,}")

    # Now test folding (L, radices, shift_H) on W69 USING #69'S EXACT FITTED DELTAS d[0..32]
    # transferred directly to the folded rotations!!
    # Specifically:
    # - Middle bits j in [K .. 32-L]: KEEP exact fitted angle ang69[j] = 2^(28+j) + d[j]!
    # - Coarse+Fine folded pairs i = 0..K-1:
    #     For each x with H_wrap == 0 (all trits 0 -> x > 262,144 at L=6, or x in [1M..3.13M] at L=8/9!):
    #       if we set pair i's fine offset to `ang69[i]` (INCLUDING d[i]!!),
    #       then EVERY SINGLE INPUT AT H_wrap == 0 GETS THE *EXACT BIT-FOR-BIT IDENTICAL PHASE* AS ASTRA #69!!
    # LET'S VERIFY THAT RIGHT NOW!!
    d69 = np.array(coeff69["delta"], dtype=np.int64)
    for L, radices, shift_H, nm in [
        (3, [3, 3], 0, "A69_L3_3x2_R32"),
        (4, [3, 3, 3], 0, "A69_L4_3x3_R32"),
        (6, [3, 3, 3, 3], 0, "A69_L6_3x4_R31"),
        (7, [3, 3, 3, 3, 3], 0, "A69_L7_3x5_R31"),
        (7, [3, 3, 3, 7], 0, "A69_L7_3337_R31"),
        (8, [3, 3, 3, 3, 3], 1, "A69_L8_3x5_sh1_R30"),
        (9, [3, 3, 3, 3, 3, 3], 2, "A69_L9_3x6_sh2_R30"),
        (11, [3]*7, 8, "A69_L11_3x7_sh8_R29"),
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

        H = (W69 >> np.uint64(33 - L)).astype(np.int64)
        H_s = (H - shift_H) % N_sec
        H_wrap = np.where(H_s > half_M, H_s - N_sec, H_s)
        oob = np.flatnonzero(np.abs(H_wrap) > half_M)
        if len(oob) > 0:
            print(f"  {nm:22s}: OOB={len(oob)} (x={oob[:5]+1})")
            continue
        digs = mixed_radix_digits(H_wrap, radices)

        # Build exact uint64 phase using #69's exact fitted angles on M and F (and exact nominal + linear delta on H)!
        # Wait: on coarse bits (j = 33-L .. 32), what is d[j]? Let's check max |d[j]|!
        # Using nominal coarse angles c_i * 2^(61-L) and fitted ang69[i] for fine offsets, and ang69[j] for middle!
        phi = (off69 << np.uint64(61)).copy()
        # Middle bits j = K .. 32-L:
        for j in range(K, 33 - L):
            phi += ((W69 >> np.uint64(j)) & np.uint64(1)) * ang69[j]
        # Coarse + fine folded rotations:
        coarse_unit = np.uint64(1 << (61 - L))
        # Constant shift_H * coarse_unit (realized via X; Z_POW; X at 0 extra rots!):
        phi += np.uint64(shift_H) * coarse_unit
        # Also wrap carry: if (H - shift_H) < 0 or H_s > half_M, wrapping adds +/- 2^L * coarse_unit = +/- 1/8 turn (T gate!)
        # Wait: since we work mod 1 turn (not mod 1/8!), we MUST add the exact T-gate carry `((H - shift_H) - H_wrap) * coarse_unit`!
        # Since (H - shift_H) - H_wrap is an exact multiple of 2^L, multiplying by 2^(61-L) is an exact multiple of 2^61 = 1/8 turn (Clifford+T)!
        t_carry = (H - shift_H) - H_wrap  # multiple of 2^L!
        assert np.all(t_carry % N_sec == 0)
        phi += t_carry.astype(np.uint64) * coarse_unit

        # Add each signed-radix level i with fine offset = ang69[i]:
        weight = 1
        for i, b in enumerate(radices):
            w_u64 = np.uint64(weight) * coarse_unit
            f_u64 = ang69[i]
            f_bit = ((W69 >> np.uint64(i)) & np.uint64(1)).astype(np.uint64)
            d_i = digs[i]
            if b == 3:
                # p_i = (d_i == 1) | ((d_i == 0) & f_bit) -> angle +w_u64
                # n_i = (d_i == -1) | ((d_i == 0) & f_bit) -> angle (-w_u64 + f_u64)
                p_i = ((d_i == 1) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
                n_i = ((d_i == -1) | ((d_i == 0) & (f_bit == 1))).astype(np.uint64)
                phi += p_i * w_u64 + n_i * (np.uint64(-int(w_u64) & MASK64) + f_u64)
            elif b == 7:
                # 3 rots: +w_u64, +2*w_u64, (-3*w_u64 + f_u64)
                # d in {-3,-2,-1,0,+1,+2,+3}:
                #   0 with f=0: (0,0,0); 0 with f=1: (1,1,1) -> +f_u64
                #   1:(1,0,0), 2:(0,1,0), 3:(1,1,0)
                #  -3:(0,0,1), -2:(1,0,1), -1:(0,1,1)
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
        chg = rot_charge(R_total, min_s) if min_s > 0 else float("inf")
        # Also check overlap: how many inputs have H != shift_H AND any fine bit needed?
        print(f"  {nm:22s} | R={R_total:2d} (saved {33-R_total}) | fail={n_fail:6d} | "
              f"slack={min_s:11,d} (x={wx:7d}) | chg={chg:7.3f} (delta={chg - rot_charge(33, int(slack69.min())):+6.2f} T-eq)")


def main():
    target, tol = compute_ref()
    mod8 = target & ((1 << 61) - 1)
    print("\n=== IMPLICIT-ORIGIN BINARY-ALIGNED SIGNED-RADIX FOLDING ON IDEAL W32 & W31 (ALL 3,133,452 INPUTS) ===")
    ideal_res = []
    for wb in [32, 31]:
        u_shift = 61 - wb
        W = ((mod8 + np.uint64(1 << (u_shift - 1))) >> np.uint64(u_shift)) & np.uint64((1 << wb) - 1)
        configs = [
            (3, [3, 3], 0, f"W{wb}_L3_3x2"),
            (6, [3, 3, 3, 3], 0, f"W{wb}_L6_3x4"),
            (8, [3, 3, 3, 3, 3], 1, f"W{wb}_L8_3x5_sh1"),
            (9, [3, 3, 3, 3, 3, 3], 2, f"W{wb}_L9_3x6_sh2"),
            (10, [3, 3, 3, 3, 3, 7], 4, f"W{wb}_L10_3x5_7_sh4"),
            (11, [3]*7, 8, f"W{wb}_L11_3x7_sh8"),
            (12, [3]*6 + [7], 16, f"W{wb}_L12_3x6_7_sh16"),
            (14, [3]*9, 64, f"W{wb}_L14_3x9_sh64"),
        ]
        for L, rad, sh, nm in configs:
            r = test_folding_on_word(W, mod8, tol, wb, L, rad, sh, nm)
            if r is not None:
                ideal_res.append(r)

    test_on_astra69_exact_word(target, tol)


if __name__ == "__main__":
    main()
