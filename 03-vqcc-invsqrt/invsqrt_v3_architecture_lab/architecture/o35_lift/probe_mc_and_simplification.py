# SPDX-License-Identifier: Apache-2.0
"""Measure exact failures of ultra-compact approximations and analyze minimum-AND structure for LIFT & RECOVER."""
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

    # Precompute valid [glo, ghi] on (s, A6)
    glo = np.zeros((2, 64), dtype=np.int64)
    ghi = np.zeros((2, 64), dtype=np.int64)
    for sv in (0, 1):
        for av in range(64):
            m = (s == sv) & (A6 == av)
            glo[sv, av] = q[m].max() - 3
            ghi[sv, av] = q[m].min()

    av = np.arange(64, dtype=np.int64)
    a = [(av >> i) & 1 for i in range(6)]
    U = av >> 3
    V = av & 7

    # 1. Check exact best errors of ultra-compact formulas for g(s, A6)!
    print("=== 1. ULTRA-COMPACT FORMULAS FOR g(s, A6): EXACT ERROR COUNTS ===")
    # 1a. 8-SEG PWL: (8*U^2 + 2*U*V + cv*V + cs*s + c0) >> 3
    best = (999, None)
    for cv in (0, 1, 2):
        for cs in range(-8, 1):
            for c0_v in range(-8, 9):
                bad = 0
                for sv in (0, 1):
                    g = (8 * U * U + 2 * U * V + cv * V + cs * sv + c0_v) >> 3
                    bad += int(np.sum((g < glo[sv]) | (g > ghi[sv])))
                if bad < best[0]:
                    best = (bad, (cv, cs, c0_v))
    print(f"  8-SEG PWL (8*U^2 + 2*U*V + cv*V + cs*s + c0)>>3: best bad = {best[0]} at {best[1]}")
    # Print the failing buckets!
    cv, cs, c0_v = best[1]
    for sv in (0, 1):
        g = (8 * U * U + 2 * U * V + cv * V + cs * sv + c0_v) >> 3
        for i in np.flatnonzero((g < glo[sv]) | (g > ghi[sv])):
            print(f"    fail: s={sv} A6={i} (U={i>>3},V={i&7}): g={g[i]}, valid=[{glo[sv,i]},{ghi[sv,i]}]")

    # 1b. Truncated bipolar D5 (NO weight-16 terms at all!):
    # Exact: 64*A6 - A6 - D_full = A6^2.
    # Let's include -32*a5 - 16*a4 - ... OR just test ALL coefficients on weight-32!
    D5 = ((a[4]^a[5])<<9) + ((a[3]^a[5])<<8) + (((a[2]^a[5])+(a[3]^a[4]))<<7) + (((a[1]^a[5])+(a[2]^a[4]))<<6) + (((a[0]^a[5])+(a[1]^a[4])+(a[2]^a[3]))<<5)
    best_b5 = (999, None)
    for ca5 in (0, 1):
        for cs in range(-64, 1, 8):
            for c0_v in range(-64, 65, 8):
                bad = 0
                for sv in (0, 1):
                    g = (64 * av - D5 - 32 * ca5 * a[5] + cs * sv + c0_v) >> 6
                    bad += int(np.sum((g < glo[sv]) | (g > ghi[sv])))
                if bad < best_b5[0]:
                    best_b5 = (bad, (ca5, cs, c0_v))
    print(f"  Bipolar D5 (9 XOR terms, min wt=1/2): best bad = {best_b5[0]} at {best_b5[1]}")
    ca5, cs, c0_v = best_b5[1]
    for sv in (0, 1):
        g = (64 * av - D5 - 32 * ca5 * a[5] + cs * sv + c0_v) >> 6
        bads = np.flatnonzero((g < glo[sv]) | (g > ghi[sv]))
        if len(bads):
            print(f"    s={sv} fails ({len(bads)}): {[(int(i), int(g[i]), int(glo[sv,i]), int(ghi[sv,i])) for i in bads[:10]]}")

    # 1c. WAIT A SECOND! Why did we use 64*A6 - A6 - D instead of (A6 + 0.5)^2?!
    # Check: 4*(A6 + 0.5)^2 = (2*A6 + 1)^2 = 4*A6^2 + 4*A6 + 1!
    # Wait: A6^2 + A6 = 64*A6 - D_exact!
    # Look at the ACTUAL error of D5 relative to A6^2:
    # A6^2 = 64*A6 - A6 - D_exact = 64*A6 - D5 - (A6 + (D_exact - D5))!
    # Wait: what is the range of A6 + (D_exact - D5)?!
    # A6 is in [0, 63], D_exact - D5 is in [0, 54], AND ARE THEY POSITIVELY OR NEGATIVELY CORRELATED?!
    # Let's check!
    D_ex = 64 * av - av - av * av
    rem5 = av + (D_ex - D5)
    print(f"  A6 + (D_ex - D5) range: [{rem5.min()}, {rem5.max()}] (width={rem5.max()-rem5.min()})")
    rem4 = av + (D_ex - (D5 + (((a[0]^a[4]) + (a[1]^a[3]))<<4)))
    print(f"  A6 + (D_ex - D4) range: [{rem4.min()}, {rem4.max()}] (width={rem4.max()-rem4.min()})")
    # WHOA!! Check A6^2 + 32*A6 or (2*A6+1)^2? No, in q, T = 128*A6 + B, B in [0, 127], average B = 63.5 ≈ 64!
    # So (T / 128)^2 = (A6 + B/128)^2!
    # At B=0: A6^2. At B=127: (A6 + 1)^2 = A6^2 + 2*A6 + 1!
    # So q_min(A6) ≈ A6^2 / 64, and q_max(A6) ≈ (A6+1)^2 / 64 + 1 = (A6^2 + 2*A6)/64 + 1!
    # Notice: valid g MUST satisfy q_max - 3 <= g <= q_min!
    # That means g MUST be <= A6^2 / 64 (so +A6 is the WRONG sign — we want -0*A6, which IS A6^2/64, NOT (A6^2+A6)/64!!)!
    # AHAHAHA!! THAT'S WHY (A6^2 + A6) = 64*A6 - D FAILED UNTIL WE SUBTRACTED A6 (OR COMPENSATED WITH -64)!!
    # CHECK: A6^2 = 64*A6 - A6 - D_exact!
    # What if we write A6^2 using (A6 - 1)^2 or COMPLEMENTED bits?!
    # Let's check exact bipolar formula for A6^2 DIRECTLY (not A6^2 + A6)!
    # Write 2*A6 = 63 + sum_{k=0..5} (2*a[k] - 1) * 2^k!
    # Square it:
    # 4*A6^2 = 63^2 + 2*63*sum (2*a[k]-1)*2^k + (sum (2*a[k]-1)*2^k)^2
    #        = 63*64*... -> STILL has -A6 because 2*63 = 126 = 128 - 2!
    # Now check: if we subtract JUST 32*a5 + 16*a4 (ONLY 2 bits of A6!), what is the range of (A6 - 32*a5 - 16*a4) + (D_ex - D5)?!
    rem5_sub = (av - 32 * a[5] - 16 * a[4]) + (D_ex - D5)
    print(f"  (A6 - 32*a5 - 16*a4) + (D_ex - D5) range: [{rem5_sub.min()}, {rem5_sub.max()}]")
    # Check 0-error with D5 + (32*a5 + 16*a4 + 16*(a0^a4) + 16*(a1^a3)) subsets!
    t16_all = [(a[0]^a[4], "0^4"), (a[1]^a[3], "1^3"), (a[4], "a4"), (a[5], "a5@16")]
    best_16 = []
    for ca5_32 in (0, 1):
        for m16 in range(16):
            extra = (32 * ca5_32 * a[5])
            nms = (["a5@32"] if ca5_32 else [])
            for i, (arr, nm) in enumerate(t16_all):
                if (m16 >> i) & 1:
                    extra = extra + (arr << 4)
                    nms.append(nm)
            for cs in (-48, -32, -16, 0):
                for c0_v in range(-64, 65, 16):
                    bad = 0
                    for sv in (0, 1):
                        g = (64 * av - D5 - extra + cs * sv + c0_v) >> 6
                        bad += int(np.sum((g < glo[sv]) | (g > ghi[sv])))
                    if bad == 0:
                        # count weight-16 terms + weight-32 terms
                        n16 = sum(1 for x in nms if x != "a5@32") + (1 if abs(cs) % 32 == 16 else 0)
                        n32 = 3 + ca5_32 + (1 if abs(cs) >= 32 else 0)
                        best_16.append((n16, n32, nms, cs, c0_v))
    best_16.sort()
    print(f"  0-error bipolar hits with D5 + minimal wt-16: {len(best_16)} found! Best 6:")
    for item in best_16[:6]:
        print("   ", item)

    # 2. CHECK EXACT NUMBER OF TERMS NEEDED IN A DIRECT BIPOLAR FORMULA FOR g(s, A6) WITH WEIGHTS >= 32 ONLY IF WE ALLOW SIGN-DEPENDENT TERM!
    # Wait: what about dropping ONE term from D5 if we keep 2 terms at wt 16?
    # Let's check exact bit count of best_16[0]!

    # 3. NOW CHECK: HOW SMALL CAN A BOOLEAN XOR-AND CIRCUIT FOR q[2..5] OR g[0..5] BE?!
    # First check: for EACH bit q[k] (k=2,3,4,5,6) of q_hi on (s, A6, c0, c1),
    # what is its MINIMUM DEGREE over all don't-care completions?!
    print("\n=== 2. MINIMUM ALGEBRAIC DEGREE OF EACH BIT OF g(s, A6) OVER VALID INTERVALS [glo, ghi]! ===")
    # On 128 inputs (s, A6), check if each bit g[b] has fixed value (must be 0 or must be 1) vs don't-care!
    for b in range(6):
        must0 = np.all(((np.arange(65)[None, None, :] >= glo[:, :, None]) & (np.arange(65)[None, None, :] <= ghi[:, :, None])) <= (((np.arange(65)[None, None, :] >> b) & 1) == 0), axis=2)
        must1 = np.all(((np.arange(65)[None, None, :] >= glo[:, :, None]) & (np.arange(65)[None, None, :] <= ghi[:, :, None])) <= (((np.arange(65)[None, None, :] >> b) & 1) == 1), axis=2)
        dc = (~must0) & (~must1)
        print(f"  g[{b}]: must0={int(must0.sum()):3d}, must1={int(must1.sum()):3d}, dont_care={int(dc.sum()):3d} / 128")

    # 4. CHECK EXACT COMPLEXITY OF RECOVER (k_7 AND c1)!!
    # Look back at probe_split_and_recover:
    #   q - q_est0(H_app(s, M_new_top[8])) in {0, 1}!!
    # Wait: how many bits are in M_new_top[8] = A8 = M_new >> 5? 8 bits!
    # Wait: we want to know the CHEAPEST way to compute BOTH k_7 AND T_old[1] (OR all of q directly from U)!
    # WAIT A SECOND!
    # Earlier we checked:
    #   With A6n = M_new >> 7 (6 bits) + s (1 bit), k_7 == (T_new[0..6] < q_base(s, A6n) + ((c0 ^ q_base(s, A6n)) & 1))!
    #   AND remember: (A6n + s)^2 >> 6 had ONLY 3 mismatches at s=0 and 17 mismatches at s=1!
    #   WHY did s=1 have 17 mismatches? ONLY because (A6n + 1)^2/64 has a NEGATIVE cubic -C/2, so it was +1 too big!
    #   Check: what if for s=1 we subtract 16 or 24 (clamped at 0, OR since A6n>=15 for all 17 mismatches, subtract 32*s*(A6n>=16) = 32*(s & (a5|a4))?!)
    print("\n=== 3. ULTRA-CLEAN FORMULA FOR k_7's q_base(s, A6n)!! ===")
    klo = np.full((2, 64), -999, dtype=np.int64)
    khi = np.full((2, 64), 999, dtype=np.int64)
    for sv in (0, 1):
        for av_i in range(64):
            m = (s == sv) & (A6n == av_i)
            if not np.any(m):
                continue
            valids = [cand for cand in range(65) if np.array_equal(tn7[m] < (cand + ((c0[m] ^ cand) & 1)), k7[m])]
            klo[sv, av_i] = min(valids); khi[sv, av_i] = max(valids)
    # Test: ((A6n + s)^2 + (1 - 2*s) * cub_term) >> 6!
    # Wait: exact C(128*K)/2 = (1 - 2*s) * (|K|/64)^3 * 31!
    # Let's check exact difference between (A6n+s)^2 and 64*klo..64*khi+63!
    # Specifically, for each (sv, i), what adjustment delta in A6n^2 space makes ((A6n+s)^2 + delta) >> 6 in [klo, khi]?!
    for sv in (0, 1):
        base = (av + sv) ** 2
        need_lo = 64 * klo[sv] - base
        need_hi = 64 * khi[sv] + 63 - base
        # Check simple linear/quadratic delta(av) in [need_lo, need_hi] for all active i!
        active = klo[sv] >= 0
        # Fit delta = c2 * (av>>4)^2 + c1 * av + c0 or just cubic c3 * (av>>3)^3
        hits = []
        for c_a5 in range(-32, 33, 8):
            for c_a4 in range(-32, 33, 8):
                for c_54 in range(-32, 33, 8):
                    for c_0 in range(-32, 33, 8):
                        delta = c_a5 * a[5] + c_a4 * a[4] + c_54 * (a[5] & a[4]) + c_0
                        qb = np.maximum(0, (base + delta) >> 6)
                        if np.all((qb[active] >= klo[sv, active]) & (qb[active] <= khi[sv, active])):
                            hits.append((c_a5, c_a4, c_54, c_0))
        print(f"  k_7 q_base sv={sv}: 0-error hits with (c5*a5 + c4*a4 + c54*(a5&a4) + c0): {len(hits)}, ex={hits[:6]}")
        if not hits:
            # Try with c_a3 too, or check minimum bad count!
            best = (999, None)
            for c_a5 in range(-32, 33, 8):
                for c_a4 in range(-32, 33, 8):
                    for c_54 in range(-32, 33, 8):
                        for c_0 in range(-32, 33, 8):
                            delta = c_a5 * a[5] + c_a4 * a[4] + c_54 * (a[5] & a[4]) + c_0
                            qb = np.maximum(0, (base + delta) >> 6)
                            bad = int(np.sum((qb[active] < klo[sv, active]) | (qb[active] > khi[sv, active])))
                            if bad < best[0]:
                                best = (bad, (c_a5, c_a4, c_54, c_0))
            print(f"    min bad = {best[0]} at {best[1]}")

if __name__ == "__main__":
    main()
