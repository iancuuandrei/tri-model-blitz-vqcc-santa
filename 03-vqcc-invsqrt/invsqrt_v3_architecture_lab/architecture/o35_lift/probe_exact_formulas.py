# SPDX-License-Identifier: Apache-2.0
"""Verify exact algebraic formulas for k_7, g(s, A6), and q_even vs q_even+2 (RECOVER)."""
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
    c0 = q & 1
    c1 = (q >> 1) & 1
    k7 = ((T & 127) + q) >> 7
    tn7 = T_new & 127

    # 1. TEST k_7 == (T_new[0..6] < q_boundary(K, c0))!
    print("=== 1. TESTING EXACT FORMULA FOR k_7 WITHOUT L_out ===")
    K = T_new >> 7  # signed in [-63, 63]
    # Exact boundary T_old = 128*K (Wait: for K=-64? min(T_new)=-8066 -> K in [-64, 63], check K range!)
    print(f"  K = T_new >> 7 range: [{K.min()}, {K.max()}]")
    # For each K in [-64, 63], compute H(128*K) >> 6 (clamp 128*K into [-8192, 8191])
    K_vals = np.arange(-64, 64, dtype=np.int64)
    T_bnd = np.clip(128 * K_vals, -8192, 8191)
    q_bnd_tbl = H[T_bnd + 8192] >> 6
    qb = q_bnd_tbl[K + 64]
    # Parity adjusted:
    qb_adj = qb + ((c0 ^ qb) & 1)
    err_exact_hb = int(np.sum((tn7 < qb_adj) != k7))
    print(f"  Using q_b = H(128*K)>>6, q_adj = q_b + ((c0^q_b)&1): mismatches = {err_exact_hb} / {len(p_u)}")
    if err_exact_hb > 0:
        bad = np.flatnonzero((tn7 < qb_adj) != k7)[:10]
        for i in bad:
            print(f"    bad: T={T[i]} L={L[i]} T_new={T_new[i]} K={K[i]} tn7={tn7[i]} q={q[i]} qb={qb[i]} qb_adj={qb_adj[i]} k7={k7[i]}")
    # Try qb - 1 + ((c0 ^ (qb - 1)) & 1) or find exact table qb_opt(K) in [0, 64] such that (tn7 < qb_opt + ((c0^qb_opt)&1)) == k7!
    # Wait: for each (K, c0), what is the exact threshold thresh(K, c0) such that k_7 == (tn7 < thresh)?!
    thresh = np.zeros((128, 2), dtype=np.int64)
    conflicts_t = 0
    for kv in range(-64, 64):
        for cv in (0, 1):
            mask = (K == kv) & (c0 == cv)
            if not np.any(mask):
                continue
            m1 = mask & (k7 == 1)
            m0 = mask & (k7 == 0)
            hi1 = int(tn7[m1].max()) if np.any(m1) else -1
            lo0 = int(tn7[m0].min()) if np.any(m0) else 128
            if hi1 >= lo0:
                conflicts_t += 1
            thresh[kv + 64, cv] = (hi1 + 1) if hi1 >= 0 else 0
    print(f"  Does an EXACT threshold thresh(K, c0) exist with k_7 == (tn7 < thresh)? conflicts = {conflicts_t}")

    # Check if thresh(K, c0) == q_base(K) + ((c0 ^ q_base(K)) & 1) for a SINGLE q_base(K)!!
    qb_found = np.zeros(128, dtype=np.int64)
    fail_k = []
    for kv in range(-64, 64):
        ok = False
        for cand in range(0, 65):
            mask = (K == kv)
            if not np.any(mask):
                ok = True; qb_found[kv + 64] = 0; break
            pred = tn7[mask] < (cand + ((c0[mask] ^ cand) & 1))
            if np.array_equal(pred, k7[mask]):
                qb_found[kv + 64] = cand
                ok = True
                break
        if not ok:
            fail_k.append(kv)
    print(f"  Does q_base(K) exist with k_7 == (tn7 < q_base(K) + ((c0^q_base(K))&1))? fail_K = {fail_k}")

    # Check algebraic formula for q_base(K)!!
    # Note: for K >= 0, K = A6_new (in 0..63), s = 0.
    # For K < 0, K = -(A6_new + 1) (in -63..-1), s = 1!
    # Wait: 128*K = -128*(A6_new + 1) when s == 1! So |128*K| = 128*(A6_new + s)!!
    # WHOA!! CHECK THAT!!
    # When s == 0: 128*K = +128 * A6_new!
    # When s == 1: 128*K = -128 * (A6_new + 1)!!
    # SO H(128*K) >> 6 ≈ (A6_new + s)^2 / 64 = K^2 / 64 (SIGN-INDEPENDENT IN K!! JUST K^2 >> 6!!)!!
    A6_new = M_new >> 7
    print("  Testing K^2 formulas for q_base(K) (where K = T_new >> 7):")
    for cl in (-2, -1, 0, 1, 2):
        for cs in range(-64, 65, 8):
            for cc in range(-64, 65, 8):
                # K_abs = abs(K) = A6_new + s
                # Wait: K^2 == (A6_new + s)^2!
                cand_all = np.maximum(0, (K * K + cl * np.abs(K) + cs * s + cc) >> 6)
                qa = cand_all + ((c0 ^ cand_all) & 1)
                err = int(np.sum((tn7 < qa) != k7))
                if err == 0:
                    print(f"    EXACT ZERO-ERROR k_7 FORMULA: q_base = (K^2 + {cl}*|K| + {cs}*s + {cc}) >> 6 !")
                    break
            else:
                continue
            break

    # Wait: check K^2 + cs*s + cc with finer cc (step 1) just for cl=0!
    exact_k7 = []
    for cs in range(-64, 65, 4):
        for cc in range(-64, 65, 4):
            cand_all = np.maximum(0, (K * K + cs * s + cc) >> 6)
            qa = cand_all + ((c0 ^ cand_all) & 1)
            if np.array_equal((tn7 < qa), k7):
                exact_k7.append((cs, cc))
    print(f"  EXACT ZERO-ERROR (K^2 + cs*s + cc)>>6 formulas for k_7: {len(exact_k7)} found! Examples: {exact_k7[:12]}")

    # WAIT A SECOND!! CHECK IF THE EXACT SAME FORMULA WORKS FOR BOTH LIFT g(s, A6) AND k_7 q_base(K)!!
    # Remember: for LIFT, g(s, A6) = (A6^2 - 32*s) >> 6 had 0 errors!
    # For k_7, |K| = A6_new + s, so K^2 = (A6_new + s)^2 = A6_new^2 + 2*s*A6_new + s!
    # What about using K_old = T_old >> 7 for LIFT too?!
    K_old = T >> 7
    print("\n=== 2. CHECKING IF LIFT ALSO WORKS WITH K_old = T_old >> 7 (NO FOLDING NEEDED?!) ===")
    # Note: K_old^2 = A6^2 when s=0, and (A6+1)^2 when s=1!
    for cs in range(-128, 65, 8):
        for cc in range(-64, 65, 8):
            g_k = np.maximum(0, (K_old * K_old + cs * s + cc) >> 6)
            d = q - g_k
            if d.min() >= 0 and d.max() <= 3:
                print(f"  LIFT WITH K_old: g = (K_old^2 + {cs}*s + {cc}) >> 6 works! diff in [{d.min()}, {d.max()}]")
                break
        else:
            continue
        break

    # 3. NOW CHECK SUPER-CHEAP SPARSE QUADRATIC APPROXIMATION FOR BOTH g(s, A6) AND q_base(K)!!
    # Earlier we dropped small terms of A6^2/64 without adding a constant offset or s term!
    # Let's check exact minimum number of ANDs for g(s, A6) = (approx_sq(A6) - 32*s) >> 6!
    print("\n=== 3. DROPPING LOW-WEIGHT TERMS OF A6^2 - 32*s (HOW FEW ANDs FOR 0 ERRORS?!) ===")
    A6 = M >> 7
    b = [(A6 >> i) & 1 for i in range(6)]
    # Full A6^2 = sum_i b[i]*2^(2i) + sum_{i<j} (b[i]&b[j])*2^(i+j+1)
    # List all 15 quadratic terms (i, j) sorted by weight 2^(i+j+1) descending:
    pairs = sorted([(i + j + 1, i, j) for i in range(6) for j in range(i + 1, 6)], reverse=True)
    lin_exact = sum(b[i] << (2 * i) for i in range(6))
    for num_terms in range(6, 16):
        keep = pairs[:num_terms]
        sq_approx = lin_exact + sum((b[i] & b[j]) << w for w, i, j in keep)
        # Try cs in {-48, -32, -16, 0} and cc in range(-64, 128, 4)
        ok_p = None
        for cs in (-64, -48, -32, -16, 0):
            for cc in range(-32, 96, 4):
                g = np.maximum(0, (sq_approx + cs * s + cc) >> 6)
                d = q - g
                if d.min() >= 0 and d.max() <= 3:
                    ok_p = (cs, cc, [f"a{i}&a{j}(2^{w})" for w, i, j in keep])
                    break
            if ok_p:
                break
        if ok_p:
            print(f"  LIFT 0-ERROR with ONLY {num_terms} ANDs! cs={ok_p[0]}, cc={ok_p[1]}, last term={ok_p[2][-1]}")
            break
        else:
            print(f"  LIFT {num_terms} ANDs: min_dropped_term={keep[-1]}, still has errors")

    # Also test dropping linear terms b[0], b[1], b[2] too!
    for num_terms in range(6, 16):
        keep = pairs[:num_terms]
        # Only keep terms with weight >= 2^4 (or >= 2^5)!
        sq_approx = (b[5] << 10) + (b[4] << 8) + (b[3] << 6) + (b[2] << 4) + sum((b[i] & b[j]) << w for w, i, j in keep)
        found_c = None
        for cs in range(-64, 1, 8):
            for cc in range(-32, 96, 8):
                g = np.maximum(0, (sq_approx + cs * s + cc) >> 6)
                d = q - g
                if d.min() >= 0 and d.max() <= 3:
                    found_c = (cs, cc)
                    break
            if found_c:
                break
        if found_c:
            print(f"  LIFT 0-ERROR (no b0,b1) with {num_terms} ANDs! cs={found_c[0]}, cc={found_c[1]}")
            break

    # 4. CHECK RECOVER OF c1 = (q>>1)&1 GIVEN (T_old[7..13], T_new[0..6], L_out, c0, k_7)!!
    # Remember: g_old = (A6^2 - 32*s) >> 6 satisfies 0 <= q - g_old <= 3!
    # Let q_low = g_old + ((c0 ^ g_old) & 1)!
    # Then q is ALWAYS EITHER q_low OR q_low + 2!!
    # Check that!!
    print("\n=== 4. RECOVER c1: q IS ALWAYS EITHER q_low OR q_low + 2 (1-BIT DECISION!) ===")
    g_old = np.maximum(0, (A6 * A6 - 32 * s) >> 6)
    q_low = g_old + ((c0 ^ g_old) & 1)
    dq = q - q_low
    print(f"  q - q_low unique values: {np.unique(dq)} (MUST be [0, 2]!)")
    assert set(np.unique(dq)) <= {0, 2}
    bit_plus2 = (dq >> 1)  # 0 or 1! Note: c1 == ((q_low >> 1) & 1) ^ bit_plus2 !!
    # NOW LOOK AT T_old_est = T_new - q_low!!
    # Since q is either q_low or q_low + 2, T_old is either T_old_est OR T_old_est - 2!!
    # So H(T_old) ≈ H(T_old_est) to within +/- 2!!
    # AND 64*q + L_out - H(T_old) = L in [0, 63]!
    # So:
    #   If q == q_low:     64*q_low + L_out - H(T_old_est) in [-2, 65]
    #   If q == q_low + 2: 64*q_low + L_out - H(T_old_est) in [-130, -63] !!
    # WAIT A SECOND!! LOOK AT THAT HUGE GAP OF 61 UNITS BETWEEN [-130, -63] AND [-2, 65]!!
    # Let's check exact range of (H(T_old_est) - (64*q_low + L_out)) when bit_plus2 == 0 vs bit_plus2 == 1!!
    T_est = np.clip(T_new - q_low, -8192, 8191)
    H_est = H[T_est + 8192]
    diff_H = H_est - (64 * q_low + L_out)
    print(f"  bit_plus2 == 0: H(T_est) - (64*q_low + L_out) in [{diff_H[bit_plus2==0].min()}, {diff_H[bit_plus2==0].max()}]")
    print(f"  bit_plus2 == 1: H(T_est) - (64*q_low + L_out) in [{diff_H[bit_plus2==1].min()}, {diff_H[bit_plus2==1].max()}]")
    # THAT MEANS bit_plus2 == 1 IFF H(T_est) - 64*q_low - L_out >= 32 (approx)!!
    # EVEN BETTER: WHAT IS H(T_est) - 64*q_low?!
    # Since A6 = M_old >> 7 is ALREADY KNOWN, write M_old ≈ 128*A6 + B_est (where B_est = M_est & 127)!
    # Then:
    #   H(T_est) ≈ (128*A6 + B_est)^2 / 16384 = A6^2 + (A6 * B_est) / 64 + B_est^2 / 16384 !
    # AND 64 * g_old ≈ A6^2 - 32*s (specifically 64*g_old = A6^2 - 32*s - ((A6^2 - 32*s) mod 64))!!
    # **THE A6^2 TERM CANCELS COMPLETELY!!**
    # H(T_est) - 64*q_low ≈ ((A6^2 - 32*s) mod 64) + 32*s + (A6 * B_est)/64 + C(T)/2 - 64*(q_low - g_old)!!
    # WAIT A SECOND!! STOP!! CHECK THAT CANCELLATION RIGHT NOW!!
    M_est = np.where(T_est < 0, ~T_est, T_est)
    B_est = M_est & 127
    # Notice: only need top 2 bits of B_est (B2 = B_est >> 5, in 0..3) and top 3-4 bits of A6!!
    # Check exact error of linear-in-B approximation:
    #   R_approx = ((A6*A6) & 63) + (A6 * (B_est >> 4)) // 4 + (1 - 2*s)*((A6 >> 3)**3 // 16) - 64*(q_low - g_old) - L_out
    # Let's check simpler:
    rem_exact = (A6 * A6) - 64 * q_low + ((A6 * B_est) >> 6) - L_out
    print(f"  Using ONLY (A6^2 - 64*q_low) + (A6*B_est>>6) - L_out (NO cubic, NO B^2!):")
    print(f"    bit_plus2 == 0: in [{rem_exact[bit_plus2==0].min()}, {rem_exact[bit_plus2==0].max()}]")
    print(f"    bit_plus2 == 1: in [{rem_exact[bit_plus2==1].min()}, {rem_exact[bit_plus2==1].max()}]")
    # Now add tiny sign term (1-2*s)*(A6>>4)^3*2? Wait C(T)/2 is in [-31, 30]!
    # C(T)/2 ≈ (1 - 2*s) * (A6/64)^3 * 32 = (1 - 2*s) * (A6>>4)^3 / 2 (only 2 bits of A6: A6[4..5]!!)
    # Wait: test (A6>>3): 3 bits -> (A6>>3)^3 / 16 in 0..21!
    for shift_b in (4, 5):
        B_hi = B_est >> shift_b
        # A6 * B_hi << (shift_b - 6): wait for shift_b=5, B_hi is 2 bits (0..3), (A6 * B_hi) >> 1!
        # Center B_est ≈ (B_hi + 0.5) * 2^shift_b:
        cross = (A6 * (2 * B_hi + 1)) >> (7 - shift_b)
        cub_s = (1 - 2 * s) * (((2 * (A6 >> 4) + 1) ** 3) >> 4)  # ONLY 2 bits of A6!
        val = (A6 * A6) - 64 * q_low + cross + cub_s - L_out
        lo0, hi0 = int(val[bit_plus2 == 0].min()), int(val[bit_plus2 == 0].max())
        lo1, hi1 = int(val[bit_plus2 == 1].min()), int(val[bit_plus2 == 1].max())
        print(f"  B_hi={7-shift_b} bits + 2-bit cubic: bit0 in [{lo0},{hi0}], bit1 in [{lo1},{hi1}] -> SEPARATED? {hi0 < lo1} (gap={lo1-hi0})")

if __name__ == "__main__":
    main()
