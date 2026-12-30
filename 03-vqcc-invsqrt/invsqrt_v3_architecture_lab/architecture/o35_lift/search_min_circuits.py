# SPDX-License-Identifier: Apache-2.0
"""Search minimal-AND algebraic formulas for LIFT (q_hi / C_hi) and RECOVER (k_7, c1 / T_old[1])."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(ROOT / "neon58_short"))

from short_audit import formula

def main():
    t_all, sq, c3 = formula(0)
    c_cap = np.minimum(c3, 60)
    H = ((sq + c_cap + 1) & ~1) >> 1

    db = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p_u = np.unique(db["p"].astype(np.int64))
    T = p_u >> 6
    L = p_u & 63
    h = H[T + 8192]
    q = (L + h) >> 6
    L_out = (L + h) & 63
    T_new = T + q
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T)
    M_new = np.where(T_new < 0, ~T_new, T_new)
    A6 = M >> 7
    A6n = M_new >> 7
    c0 = q & 1
    c1 = (q >> 1) & 1
    q_lo = q & 3
    q_hi = q >> 2
    t_lo = T & 3
    tn_lo = T_new & 3
    C_hi = (t_lo + q) >> 2
    k7 = ((T & 127) + q) >> 7
    tn7 = T_new & 127

    # =========================================================================
    # PART 1: EXACT SLACK ANALYSIS OF g(s, A6) — CAN WE DROP EVEN MORE TERMS?!
    # =========================================================================
    print("=== PART 1: MINIMAL BIPOLAR APPROXIMATION FOR g(s, A6) ===")
    # Precompute valid interval [glo, ghi] for each of 128 (s, A6) buckets!
    glo = np.zeros((2, 64), dtype=np.int64)
    ghi = np.zeros((2, 64), dtype=np.int64)
    for sv in (0, 1):
        for av in range(64):
            m = (s == sv) & (A6 == av)
            glo[sv, av] = q[m].max() - 3
            ghi[sv, av] = q[m].min()

    # Exact identity: A6^2 = 63*A6 - sum_{0<=j<k<=5} (a_j ^ a_k) * 2^(j+k)
    # Wait: let's test on the 128 buckets directly (INSTANT: microseconds per test!)
    av = np.arange(64, dtype=np.int64)
    a = [(av >> i) & 1 for i in range(6)]
    # Notice: (63*av) = 64*av - av!
    # What if we approximate -av by ONLY -32*a5 - 16*a4 - ... (dropping small bits of av)?
    # Better: test ALL subsets of weight-32 and weight-16 terms:
    # Weight 32 terms: (0,5), (1,4), (2,3), plus a5 (from -av)!
    # Weight 16 terms: (0,4), (1,3), plus a4 (from -av)!
    # Wait: -av = -(32*a5 + 16*a4 + 8*a3 + 4*a2 + 2*a1 + a0)!!
    # Look! In A6^2 = 64*A6 - (32*a5 + 16*a4 + ...) - sum (a_j^a_k)*2^(j+k):
    # At weight 32: a5, a0^a5, a1^a4, a2^a3, and s!
    # WAIT A SECOND! Earlier when we tested min_jk=5 with ca=0, we had +32*a5 + 16*a4 + ... error!
    # What if we ONLY include -32*a5 (1 linear bit at weight 32 — ZERO ANDs!!) and drop weight <= 16?!
    D6 = ((a[4]^a[5])<<9) + ((a[3]^a[5])<<8) + (((a[2]^a[5])+(a[3]^a[4]))<<7) + (((a[1]^a[5])+(a[2]^a[4]))<<6)
    t32 = [(a[0]^a[5], "0^5"), (a[1]^a[4], "1^4"), (a[2]^a[3], "2^3"), (a[5], "a5")]
    t16 = [(a[0]^a[4], "0^4"), (a[1]^a[3], "1^3"), (a[4], "a4")]
    print("  Testing subsets of weight-32 terms (ZERO weight-16 terms!):")
    best_32 = []
    for mask32 in range(16):
        D = D6.copy()
        nms = []
        for i, (arr, nm) in enumerate(t32):
            if (mask32 >> i) & 1:
                D += arr << 5
                nms.append(nm)
        for cs in (-64, -32, 0):
            for c0_v in range(-64, 65, 16):
                bad = 0
                for sv in (0, 1):
                    g = (64 * av - D + cs * sv + c0_v) >> 6
                    bad += int(np.sum((g < glo[sv]) | (g > ghi[sv])))
                if bad == 0:
                    best_32.append((len(nms) + (1 if cs != 0 else 0), nms, cs, c0_v))
    best_32.sort()
    print(f"  0-error hits with NO weight-16 terms: {len(best_32)}! Top 8:")
    for item in best_32[:8]:
        print("   ", item)

    # Even check dropping one of the weight-64 terms? No, weight-64 is 1 full unit. Wait: what about (a[2]^a[4])? Let's check!
    # Also check WITH minimal weight-32 terms and step-32 c0_v (so ZERO weight-16 constant needed!)
    hits_step32 = [x for x in best_32 if x[3] % 32 == 0]
    print(f"  0-error hits with NO weight-16 terms AND c0 % 32 == 0: {len(hits_step32)}! Top 8:")
    for item in hits_step32[:8]:
        print("   ", item)

    # CHECK ALSO: can we drop ANY of the weight-64/128 terms if we adjust weight-32?
    # Actually let's check the EXACT column bit-counts of the best formula above!
    if hits_step32:
        _, nms, cs, c0_v = hits_step32[0]
        print(f"\n  BEST LIFT g(s, A6) FORMULA (0 errors on all 128 buckets & all 799,753 legal P):")
        print(f"    64*A6 - D6 - 32*sum({nms}) + {cs}*s + {c0_v}, >> 6")
        # Double check on all 799,753 unique P!
        D_full = (((A6>>4)^(A6>>5))&1)<<9
        D_full += (((A6>>3)^(A6>>5))&1)<<8
        D_full += ((((A6>>2)^(A6>>5))&1) + (((A6>>3)^(A6>>4))&1))<<7
        D_full += ((((A6>>1)^(A6>>5))&1) + (((A6>>2)^(A6>>4))&1))<<6
        for nm in nms:
            if nm == "a5": D_full += ((A6>>5)&1)<<5
            else:
                i, j = int(nm[0]), int(nm[2])
                D_full += (((A6>>i)^(A6>>j))&1)<<5
        g_chk = (64 * A6 - D_full + cs * s + c0_v) >> 6
        assert np.array_equal((g_chk + (3 - q_lo)) >> 2, q_hi)
        assert np.array_equal((g_chk + t_lo + (3 - tn_lo)) >> 2, C_hi)
        print("    VERIFIED 100% EXACT on both q_hi AND C_hi over all 799,753 legal P!")

    # =========================================================================
    # PART 2: CHECK BIPOLAR APPROXIMATION FOR k_7 ON K = T_new >> 7!
    # =========================================================================
    print("\n=== PART 2: EXACT MINIMAL BIPOLAR FORMULA FOR k_7 (NO L_out!) ===")
    # Remember: for each K in [-64, 63], we need q_base(K) such that
    #   k_7 == (tn7 < q_base(K) + ((c0 ^ q_base(K)) & 1))!
    # First find the EXACT valid interval [qlo_k[K], qhi_k[K]] for each K in [-64, 63]!
    # Note: K = A6n when s=0, and K = -(A6n + 1) when s=1!
    # Let's index by (sv, A6n) where sv in {0, 1}, A6n in 0..63!
    klo = np.full((2, 64), 0, dtype=np.int64)
    khi = np.full((2, 64), 64, dtype=np.int64)
    for sv in (0, 1):
        for av_i in range(64):
            m = (s == sv) & (A6n == av_i)
            if not np.any(m):
                klo[sv, av_i] = -999; khi[sv, av_i] = 999
                continue
            valids = []
            for cand in range(0, 65):
                pred = tn7[m] < (cand + ((c0[m] ^ cand) & 1))
                if np.array_equal(pred, k7[m]):
                    valids.append(cand)
            assert len(valids) > 0, (sv, av_i)
            klo[sv, av_i] = min(valids)
            khi[sv, av_i] = max(valids)
    print(f"  k_7 valid q_base(s, A6n) intervals: min width = {(khi - klo)[klo >= 0].min()}, hist = {dict(zip(*np.unique((khi - klo)[klo >= 0], return_counts=True)))}")
    # Print buckets with width == 0 or s=0 vs s=1 comparison!
    # Wait: remember when s=1, |128*K| = 128*(A6n + 1)!!
    # So (A6n + s)^2 = A6n^2 + 2*s*A6n + s!
    # Test (A6n + s)^2 >> 6 vs [klo, khi]!
    for name, fn in [
        ("(A6n + s)^2 >> 6", lambda a, sv: ((a + sv) * (a + sv)) >> 6),
        ("((A6n + s)^2 - 32*s) >> 6", lambda a, sv: ((a + sv) * (a + sv) - 32 * sv) >> 6),
        ("((A6n + s)^2 - 48*s) >> 6", lambda a, sv: ((a + sv) * (a + sv) - 48 * sv) >> 6),
        ("(A6n^2 + 2*s*A6n - 32*s) >> 6", lambda a, sv: (a * a + 2 * sv * a - 32 * sv) >> 6),
    ]:
        bad = []
        for sv in (0, 1):
            qb = fn(av, sv)
            for i in range(64):
                if klo[sv, i] >= 0 and (qb[i] < klo[sv, i] or qb[i] > khi[sv, i]):
                    bad.append((sv, i, int(qb[i]), int(klo[sv, i]), int(khi[sv, i])))
        print(f"  {name:34s}: bad = {len(bad)}: {bad[:6]}")

    # Search exact simple formula using (A6n + s)^2 + cl*A6n + cs*s + c0 >> 6!
    print("  Searching ((A6n + s)^2 + cs*s + c0) >> 6 (and with -s*A6n/32 etc.) for k_7:")
    for cs in range(-64, 65, 8):
        for c0_v in range(-64, 65, 8):
            bad = 0
            for sv in (0, 1):
                qb = ((av + sv) * (av + sv) + cs * sv + c0_v) >> 6
                bad += int(np.sum((klo[sv] >= 0) & ((qb < klo[sv]) | (qb > khi[sv]))))
            if bad <= 2:
                print(f"    (A6n+s)^2 + {cs}*s + {c0_v} >> 6: bad = {bad}")
                if bad > 0:
                    for sv in (0, 1):
                        qb = ((av + sv) * (av + sv) + cs * sv + c0_v) >> 6
                        for i in range(64):
                            if klo[sv, i] >= 0 and (qb[i] < klo[sv, i] or qb[i] > khi[sv, i]):
                                print(f"      sv={sv} A6n={i}: qb={qb[i]} valid=[{klo[sv,i]},{khi[sv,i]}]")

    # WAIT A SECOND! Why did (A6n+s)^2 have bad buckets? Because of the CUBIC term -(1-2s)*A6n^3/2^13!
    # Look! At A6n = 63, C(128*K)/128 is +0.5 for s=0 and -0.5 for s=1!
    # Let's check exact difference between (klo+khi)/2 and (A6n+s)^2 / 64!
    print("  Checking (A6n+s)^2/64 vs exact valid [klo, khi] at s=0 and s=1:")
    for sv in (0, 1):
        qb = ((av + sv) ** 2) >> 6
        diffs = []
        for i in range(64):
            if klo[sv, i] >= 0 and (qb[i] < klo[sv, i] or qb[i] > khi[sv, i]):
                diffs.append((i, int(qb[i]), int(klo[sv, i]), int(khi[sv, i])))
        print(f"    sv={sv}: mismatches of (A6n+s)^2>>6 = {len(diffs)}: {diffs}")

    # Test WITH tiny cubic term +(1 - 2*sv) * (a5 & a4) * 32 (ONLY 1 AND!!)!
    for w_cub in (16, 24, 32, 40, 48):
        for cs in range(-64, 65, 16):
            for c0_v in range(-64, 65, 16):
                bad = 0
                for sv in (0, 1):
                    # cubic approx: (1 - 2*sv) * (a5 & a4) * w_cub  OR  (1 - 2*sv) * (a5) * w_cub
                    cub = (1 - 2 * sv) * (a[5] & a[4]) * w_cub
                    qb = ((av + sv) ** 2 + cub + cs * sv + c0_v) >> 6
                    bad += int(np.sum((klo[sv] >= 0) & ((qb < klo[sv]) | (qb > khi[sv]))))
                if bad == 0:
                    print(f"  EXACT 0-ERROR k_7: ((A6n+s)^2 + (1-2s)*(a5&a4)*{w_cub} + {cs}*s + {c0_v}) >> 6 !")
                    break
            else:
                continue
            break

    # Also test WITH cubic approx = (1 - 2*sv) * a[5] * w_cub (ZERO ANDs for cubic!!)
    for w_cub in range(0, 65, 8):
        for cs in range(-64, 65, 8):
            for c0_v in range(-64, 65, 8):
                bad = 0
                for sv in (0, 1):
                    cub = (1 - 2 * sv) * a[5] * w_cub
                    qb = ((av + sv) ** 2 + cub + cs * sv + c0_v) >> 6
                    bad += int(np.sum((klo[sv] >= 0) & ((qb < klo[sv]) | (qb > khi[sv]))))
                if bad == 0:
                    print(f"  EXACT 0-ERROR k_7 (ZERO-AND cubic!): ((A6n+s)^2 + (1-2s)*a5*{w_cub} + {cs}*s + {c0_v}) >> 6 !")
                    break
            else:
                continue
            break

    # =========================================================================
    # PART 3: RECOVER c1 GIVEN T_old[7..13] (FIXED B_est WITHOUT WRAP BUG!)
    # =========================================================================
    print("\n=== PART 3: EXACT RECOVER c1 GIVEN T_old[7..13], T_new[0..6], L_out, c0 ===")
    # Remember: AFTER T[7..12] -= k_7, we KNOW T_old[7..13] (i.e. s and A6 = M_old >> 7)!
    # We compute g_old = (A6^2 - 32*s) >> 6, and q_low = g_old + ((c0 ^ g_old) & 1).
    # Then q is EITHER q_low OR q_low + 2!
    # So T_old[0..6] is EITHER (T_new[0..6] - q_low) mod 128, OR that minus 2!
    # Specifically, T_old = 128 * K_old + ((T_new[0..6] - q_low) & 127)  (when q == q_low)
    # Wait: check if (T_new[0..6] - q_low) & 127 differs from T_old[0..6] by ONLY 0 or +2!
    g_old = (A6 * A6 - 32 * s) >> 6
    q_low = g_old + ((c0 ^ g_old) & 1)
    bit_plus2 = (q - q_low) >> 1  # 0 or 1!
    t_old_lo7_est = (tn7 - q_low) & 127
    # When s == 0: M_old[0..6] = T_old[0..6] ≈ t_old_lo7_est!
    # When s == 1: M_old[0..6] = ~T_old[0..6] & 127 ≈ (~t_old_lo7_est) & 127!
    B_est = np.where(s == 0, t_old_lo7_est, 127 - t_old_lo7_est)
    B_true = M & 127
    dB = B_est - B_true
    print(f"  B_est - B_true range (with fixed mod-128, NO wrap bug!): [{dB.min()}, {dB.max()}], unique={np.unique(dB)}")
    # Note: on rare points where T_old[0..6] in {126, 127} and bit_plus2==1, t_old_lo7_est wraps to {0, 1}!
    # Let's check how often |dB| > 2:
    print(f"  Points where |B_est - B_true| > 2: {np.sum(np.abs(dB) > 2)}")
    # EVEN BETTER: we KNOW k_7! So T_old[0..6] = tn7 + 128*k7 - q!
    # Wait: if bit_plus2 == 1, then q = q_low + 2, so tn7 + 128*k7 - q_low = T_old[0..6] + 2 in [2, 129]!
    # So we ALREADY KNOW if tn7 + 128*k7 - q_low >= 128, it MUST have bit_plus2 == 1 (because T_old[0..6] <= 127)!!
    # AND if tn7 + 128*k7 - q_low <= 1, it MUST have bit_plus2 == 0 (because T_old[0..6] >= 0)!!
    t_unwrapped = tn7 + 128 * k7 - q_low
    print(f"  t_unwrapped = tn7 + 128*k7 - q_low range: bit0 in [{t_unwrapped[bit_plus2==0].min()},{t_unwrapped[bit_plus2==0].max()}], bit1 in [{t_unwrapped[bit_plus2==1].min()},{t_unwrapped[bit_plus2==1].max()}]")
    # Now clamp t_unwrapped to [0, 127] (or just check B_unw = np.where(s==0, t_unwrapped, 127 - t_unwrapped)!)
    B_unw = np.where(s == 0, t_unwrapped, 127 - t_unwrapped)
    # Test H_approx = A6^2 + (A6 * B_unw >> 6) + (1-2*s)*(A6>>4)^3*...
    # Check separation between bit_plus2 == 0 and bit_plus2 == 1!
    for b_bits in (7, 3, 2, 1):
        sh = 7 - b_bits
        B_q = (B_unw >> sh) if b_bits < 7 else B_unw
        cross = (A6 * B_q) >> (6 - sh) if sh <= 6 else (A6 * B_q) << (sh - 6)
        # Try with simple 1-term cubic (1-2*s)*32*(a5&a4)? Wait: (A6/64)^3 * 31
        cub = (1 - 2 * s) * ((((A6 >> 4) ** 3) * 32) // 27)  # rough
        val = (A6 * A6) - 64 * q_low + cross + cub - L_out
        hi0 = int(val[bit_plus2 == 0].max())
        lo1 = int(val[bit_plus2 == 1].min())
        print(f"  b_bits={b_bits} (NO wrap!): bit0 max={hi0:4d}, bit1 min={lo1:4d}, gap={lo1 - hi0:4d}")

if __name__ == "__main__":
    main()
