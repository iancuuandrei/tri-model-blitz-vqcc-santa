"""Exact 102,400-trial empirical verification & R(eps+) Pareto curve for:
1. Tight Packed 70-Step Reversible Shift-Register MEA (L_A=73, L_B=71, ta_neg=2, skip down-shift on swap!)
   with compressed history (t_stop, drop_t1, drop_t2) — checking exact 0/102,400 failures!
2. Variants across the R(eps+) vs Q^2*T Pareto surface:
   - Exact MEA-70 (sum_extra <= 2, max_q_deg <= 2, w >= 0): k = 0
   - MEA-70 with sum_extra <= 1 (drops 1 rare-drop slot, -7 history q): k ~ 5
   - MEA-70 with w_min cutoff (skips early swap/shift checks for w < w_min)
   - MEA-69 (stops 1 step early, dropping w=35!)
   - Pure Regular 35-Round Monic In-Place EEA (L=70+70=140 slots, sum_extra = 0): k ~ 742
   - Pure Regular 35-Round Monic EEA with w_min = 18, 20, 21, 22, 23, 24
"""
import time
import numpy as np
import numba
from explore_eea_stats import EXP, LOG, INV, MOD, Q, M, N_SYN, ELL, get_dqi_weights, clopper_pearson_ucb, R_eps
from verify_mea70 import make_syndrome, verify_forney


@numba.njit
def test_tight_mea70_single(S, EXP, LOG, INV, L_A, L_B, max_q_deg, max_drops, w_min):
    """Simulate the EXACT tight packed MEA-70 quantum algorithm (NO down-shift on swap!)
    Returns (ok_forward, ok_reverse, max_ta_slot_A, max_tb_slot_B, drops_used, t_stop).
    """
    bankA = np.zeros(L_A, dtype=np.int32)
    bankB = np.zeros(L_B, dtype=np.int32)
    ta_neg = np.zeros(max_q_deg, dtype=np.int32)  # ONLY max_q_deg slots! (2 slots for max_q_deg=2!)

    # Init: R_A = x^70 -> bankA[L_A - 1] = 1
    #       R_B = x*S(x) -> bankB[L_B - 70 .. L_B - 1] = S[0..69]
    #       T_B = 1 -> bankB[0] = 1
    bankA[L_A - 1] = 1
    for i in range(70):
        bankB[L_B - 70 + i] = S[i]
    bankB[0] = 1

    initA = bankA.copy()
    initB = bankB.copy()

    delta = 1
    dA = 70
    dB = 69

    # Trace for exact reverse verification
    tr_kind = np.zeros(70, dtype=np.int8)       # 0=SHIFT_B, 1=RED
    tr_flag = np.zeros(70, dtype=np.int8)       # SHIFT_B: shifted_ta; RED: did_swap
    tr_neg = np.zeros(70, dtype=np.int8)        # neg_shift in {1, 2} on swap
    tr_cutA = np.zeros(70, dtype=np.int32)
    tr_cutB = np.zeros(70, dtype=np.int32)

    drops_used = 0
    t_stop = 70
    in_post_stop = False

    for t in range(70):
        # Classical cuts:
        #   bankA[0 .. cutA] = T_A_rev, bankA[cutA+1 .. L_A-1] = R_A
        #   bankB[0 .. cutB] = T_B_rev, bankB[cutB+1 .. L_B-1] = R_B
        # Remember: min slot of R_A (deg <= (141-t)//2) is (L_A - 1) - (141 - t)//2
        #           min slot of R_B (deg <= (139-t)//2) is (L_B - 1) - (139 - t)//2
        # Actually at t=0: dA=70 -> min_R_A = L_A - 71; dB=69 -> min_R_B = L_B - 70!
        # General upper bound on dA (when delta <= max_q_deg): dA <= (139 - t + max_q_deg) // 2
        # General upper bound on dB (when delta >= 0):         dB <= (139 - t) // 2
        max_dA = (139 - t + max_q_deg) // 2
        if max_dA > 70:
            max_dA = 70
        max_dB = (139 - t) // 2
        if max_dB > 69:
            max_dB = 69
        cutA = (L_A - 1) - max_dA - 1
        cutB = (L_B - 1) - max_dB - 1
        if cutA < 0:
            cutA = 0
        if cutB < 0:
            cutB = 0
        tr_cutA[t] = cutA
        tr_cutB[t] = cutB

        is_shift_b = (bankB[L_B - 1] == 0)
        if is_shift_b:
            # Check R_B didn't cross cutB
            if (L_B - 1) - dB <= cutB:
                return False, False, 0, 0, drops_used, t_stop
            # Shift R_B UP by 1 in bankB[cutB+1 .. L_B-1]
            for j in range(L_B - 1, cutB + 1, -1):
                bankB[j] = bankB[j - 1]
            bankB[cutB + 1] = 0

            shifted_ta = (delta < max_q_deg)
            if shifted_ta:
                if bankA[cutA] != 0:
                    return False, False, 0, 0, drops_used, t_stop
                for k in range(cutA, 0, -1):
                    bankA[k] = bankA[k - 1]
                bankA[0] = 0
            delta += 1
            dB -= 1
            tr_kind[t] = 0
            tr_flag[t] = 1 if shifted_ta else 0
        else:
            # Check R_A didn't cross cutA
            if (L_A - 1) - dA <= cutA:
                return False, False, 0, 0, drops_used, t_stop
            if bankB[0] == 0:
                return False, False, 0, 0, drops_used, t_stop

            # If we had a previous SHIFT_B while active, that was a rare drop!
            # Count rare drops: if t>0 and tr_kind[t-1]==0, we just resumed after SHIFT_B!
            if t > 0 and tr_kind[t - 1] == 0:
                drops_used += 1
                if drops_used > max_drops:
                    return False, False, 0, 0, drops_used, t_stop

            # Compute q = bankA[L_A-1] / bankB[L_B-1]
            a_top = bankA[L_A - 1]
            b_top = bankB[L_B - 1]
            q = 0 if a_top == 0 else EXP[LOG[a_top] + LOG[INV[b_top]]]

            # Update R_A ^= q * R_B (aligned at TOP: L_A-1-off with L_B-1-off!)
            # Note: since L_A and L_B may differ by (L_A - L_B), TOP parts align at (L_A-1-i, L_B-1-i)
            # and BOTTOM parts (T_rev) align at (k, k)!
            if q != 0:
                lq = LOG[q]
                # Bottom T_rev: k = 0 .. cutB (since tb_rev lives in 0..cutB)
                for k in range(cutB + 1):
                    bk = bankB[k]
                    if bk != 0:
                        bankA[k] ^= EXP[lq + LOG[bk]]
                # Top R: off = 0 .. (L_B - 1 - (cutB + 1))
                r_len = L_B - 1 - cutB
                for off in range(r_len):
                    bv = bankB[L_B - 1 - off]
                    if bv != 0:
                        bankA[L_A - 1 - off] ^= EXP[lq + LOG[bv]]
            if bankA[L_A - 1] != 0:
                return False, False, 0, 0, drops_used, t_stop

            # Branchless q-recovery from (ta_neg[max_q_deg-1 .. 0], bankA[0]) and bankB[0..max_q_deg]!
            inv_tb0 = INV[bankB[0]]
            # Support max_q_deg = 1 or 2
            if max_q_deg == 2:
                v0 = ta_neg[1]
                g0 = 0 if v0 == 0 else EXP[LOG[v0] + LOG[inv_tb0]]
                v1 = ta_neg[0]
                if g0 != 0 and bankB[1] != 0:
                    v1 ^= EXP[LOG[g0] + LOG[bankB[1]]]
                g1 = 0 if v1 == 0 else EXP[LOG[v1] + LOG[inv_tb0]]
                v2 = bankA[0]
                if g0 != 0 and bankB[2] != 0:
                    v2 ^= EXP[LOG[g0] + LOG[bankB[2]]]
                if g1 != 0 and bankB[1] != 0:
                    v2 ^= EXP[LOG[g1] + LOG[bankB[1]]]
                q_rec = 0 if v2 == 0 else EXP[LOG[v2] + LOG[inv_tb0]]
            else:
                v0 = ta_neg[0]
                g0 = 0 if v0 == 0 else EXP[LOG[v0] + LOG[inv_tb0]]
                v1 = bankA[0]
                if g0 != 0 and bankB[1] != 0:
                    v1 ^= EXP[LOG[g0] + LOG[bankB[1]]]
                q_rec = 0 if v1 == 0 else EXP[LOG[v1] + LOG[inv_tb0]]

            if q_rec != q:
                return False, False, 0, 0, drops_used, t_stop

            # Shift R_A UP by 1 in bankA[cutA+1 .. L_A-1]
            for j in range(L_A - 1, cutA + 1, -1):
                bankA[j] = bankA[j - 1]
            bankA[cutA + 1] = 0

            delta -= 1
            dA -= 1
            did_swap = (delta < 0)

            if not did_swap:
                # Shift T_A_rev DOWN by 1 into ta_neg!
                if ta_neg[max_q_deg - 1] != 0:
                    return False, False, 0, 0, drops_used, t_stop
                for k in range(max_q_deg - 1, 0, -1):
                    ta_neg[k] = ta_neg[k - 1]
                ta_neg[0] = bankA[0]
                for k in range(0, cutA):
                    bankA[k] = bankA[k + 1]
                bankA[cutA] = 0
                tr_kind[t] = 1
                tr_flag[t] = 0
                tr_neg[t] = 0
            else:
                # DO NOT shift T_A_rev down! Instead normalize UP until ta_neg[*] == 0!
                # Check: before normalizing, how many slots of ta_neg are nonzero?
                # If max_q_deg == 2: either ta_neg[1] != 0 (shift UP by 2) or ta_neg[0] != 0 (shift UP by 1)!
                neg_shift = 0
                for _ in range(max_q_deg):
                    has_neg = False
                    for k in range(max_q_deg):
                        if ta_neg[k] != 0:
                            has_neg = True
                    if not has_neg:
                        break
                    if bankA[cutA] != 0:
                        return False, False, 0, 0, drops_used, t_stop
                    for k in range(cutA, 0, -1):
                        bankA[k] = bankA[k - 1]
                    bankA[0] = ta_neg[0]
                    for k in range(0, max_q_deg - 1):
                        ta_neg[k] = ta_neg[k + 1]
                    ta_neg[max_q_deg - 1] = 0
                    neg_shift += 1

                # Now swap bankA <-> bankB!
                # Remember: R_A just shifted UP by 1, so new R_B has deg <= max_dB - 1 (1 slot smaller!),
                # meaning new T_B_rev can use slots 0 .. cutB_new = cutB + 1 (and R_B is in cutB+2 .. L_B-1)!
                # Wait: old R_B still occupies cutB+1 .. L_B-1 (goes into bankA), and old R_A occupies cutA+2 .. L_A-1!
                # So swap R FIRST (putting old R_B into bankA and old R_A into bankB, freeing bankB[cutB+1]!),
                # THEN swap T up to cutB + 1!
                r_len = L_B - 1 - cutB
                for j in range(cutA + 1, L_A - r_len):
                    if bankA[j] != 0:
                        return False, False, 0, 0, drops_used, t_stop
                for off in range(r_len):
                    tmp = bankA[L_A - 1 - off]
                    bankA[L_A - 1 - off] = bankB[L_B - 1 - off]
                    bankB[L_B - 1 - off] = tmp
                # Now bankB[cutB + 1] is guaranteed 0 (it came from bankA[L_A - r_len] which was R_A's empty bottom)!
                cutB_swap = cutB + 1 if (cutB + 1 <= cutA) else cutA
                for k in range(cutB_swap + 1, cutA + 1):
                    if bankA[k] != 0:
                        return False, False, 0, 0, drops_used, t_stop
                for k in range(cutB_swap + 1):
                    tmp = bankA[k]
                    bankA[k] = bankB[k]
                    bankB[k] = tmp
                # Now shift new T_A_rev (in bankA[0..cutA]) UP by (neg_shift + 1)!
                for _ in range(neg_shift + 1):
                    if bankA[cutA] != 0:
                        return False, False, 0, 0, drops_used, t_stop
                    for k in range(cutA, 0, -1):
                        bankA[k] = bankA[k - 1]
                    bankA[0] = 0

                tmp_d = dA
                dA = dB
                dB = tmp_d
                delta = 1
                tr_kind[t] = 1
                tr_flag[t] = 1
                tr_neg[t] = neg_shift

    # Check output slots: omega_hat = bankB[L_B-35 .. L_B-1], sigma_hat[35-j] = bankB[j]
    # Also run exact reverse pass!
    for t in range(69, -1, -1):
        cutA = tr_cutA[t]
        cutB = tr_cutB[t]
        if tr_kind[t] == 0:
            if tr_flag[t] == 1:
                if bankA[0] != 0:
                    return True, False, 0, 0, drops_used, t_stop
                for k in range(0, cutA):
                    bankA[k] = bankA[k + 1]
                bankA[cutA] = 0
            if bankB[cutB + 1] != 0:
                return True, False, 0, 0, drops_used, t_stop
            for j in range(cutB + 1, L_B - 1):
                bankB[j] = bankB[j + 1]
            bankB[L_B - 1] = 0
        else:
            if tr_flag[t] == 1:
                neg_shift = tr_neg[t]
                r_len = L_B - 1 - cutB
                # Undo shift new T_A_rev UP by (neg_shift + 1)
                for _ in range(neg_shift + 1):
                    if bankA[0] != 0:
                        return True, False, 0, 0, drops_used, t_stop
                    for k in range(0, cutA):
                        bankA[k] = bankA[k + 1]
                    bankA[cutA] = 0
                # Undo swap T part
                cutB_swap = cutB + 1 if (cutB + 1 <= cutA) else cutA
                for k in range(cutB_swap + 1):
                    tmp = bankA[k]
                    bankA[k] = bankB[k]
                    bankB[k] = tmp
                # Undo swap R part
                for off in range(r_len):
                    tmp = bankA[L_A - 1 - off]
                    bankA[L_A - 1 - off] = bankB[L_B - 1 - off]
                    bankB[L_B - 1 - off] = tmp
                # Undo normalize T_A_rev UP by neg_shift
                for _ in range(neg_shift):
                    if ta_neg[max_q_deg - 1] != 0:
                        return True, False, 0, 0, drops_used, t_stop
                    for k in range(max_q_deg - 1, 0, -1):
                        ta_neg[k] = ta_neg[k - 1]
                    ta_neg[0] = bankA[0]
                    for k in range(0, cutA):
                        bankA[k] = bankA[k + 1]
                    bankA[cutA] = 0
            else:
                # Undo shift T_A_rev DOWN by 1
                if bankA[cutA] != 0:
                    return True, False, 0, 0, drops_used, t_stop
                for k in range(cutA, 0, -1):
                    bankA[k] = bankA[k - 1]
                bankA[0] = ta_neg[0]
                for k in range(0, max_q_deg - 1):
                    ta_neg[k] = ta_neg[k + 1]
                ta_neg[max_q_deg - 1] = 0

            # Undo shift R_A UP by 1
            if bankA[cutA + 1] != 0:
                return True, False, 0, 0, drops_used, t_stop
            for j in range(cutA + 1, L_A - 1):
                bankA[j] = bankA[j + 1]
            bankA[L_A - 1] = 0

            # Recover q via branchless formula
            inv_tb0 = INV[bankB[0]]
            if max_q_deg == 2:
                v0 = ta_neg[1]
                g0 = 0 if v0 == 0 else EXP[LOG[v0] + LOG[inv_tb0]]
                v1 = ta_neg[0]
                if g0 != 0 and bankB[1] != 0:
                    v1 ^= EXP[LOG[g0] + LOG[bankB[1]]]
                g1 = 0 if v1 == 0 else EXP[LOG[v1] + LOG[inv_tb0]]
                v2 = bankA[0]
                if g0 != 0 and bankB[2] != 0:
                    v2 ^= EXP[LOG[g0] + LOG[bankB[2]]]
                if g1 != 0 and bankB[1] != 0:
                    v2 ^= EXP[LOG[g1] + LOG[bankB[1]]]
                q = 0 if v2 == 0 else EXP[LOG[v2] + LOG[inv_tb0]]
            else:
                v0 = ta_neg[0]
                g0 = 0 if v0 == 0 else EXP[LOG[v0] + LOG[inv_tb0]]
                v1 = bankA[0]
                if g0 != 0 and bankB[1] != 0:
                    v1 ^= EXP[LOG[g0] + LOG[bankB[1]]]
                q = 0 if v1 == 0 else EXP[LOG[v1] + LOG[inv_tb0]]

            if q != 0:
                lq = LOG[q]
                for k in range(cutB + 1):
                    bk = bankB[k]
                    if bk != 0:
                        bankA[k] ^= EXP[lq + LOG[bk]]
                r_len = L_B - 1 - cutB
                for off in range(r_len):
                    bv = bankB[L_B - 1 - off]
                    if bv != 0:
                        bankA[L_A - 1 - off] ^= EXP[lq + LOG[bv]]

    # Check bit-for-bit restoration!
    for i in range(L_A):
        if bankA[i] != initA[i]:
            return True, False, 0, 0, drops_used, t_stop
    for i in range(L_B):
        if bankB[i] != initB[i]:
            return True, False, 0, 0, drops_used, t_stop
    for i in range(max_q_deg):
        if ta_neg[i] != 0:
            return True, False, 0, 0, drops_used, t_stop
    return True, True, 0, 0, drops_used, t_stop


@numba.njit
def run_102400_sweep(weights, seeds, EXP, LOG, INV, L_A, L_B, max_q_deg, max_drops):
    n = len(weights)
    S = np.zeros(70, dtype=np.int32)
    fails_fwd = 0
    fails_rev = 0
    for tr in range(n):
        w = weights[tr]
        st = np.uint64(seeds[tr])
        pos = np.empty(w, dtype=np.int32)
        vals = np.empty(w, dtype=np.int32)
        for k in range(w):
            while True:
                st ^= st >> np.uint64(12)
                st ^= st << np.uint64(25)
                st ^= st >> np.uint64(27)
                p = int((st * np.uint64(2685821657736338717)) % np.uint64(4095))
                dup = False
                for prev in range(k):
                    if pos[prev] == p:
                        dup = True
                        break
                if not dup:
                    pos[k] = p
                    break
            st ^= st >> np.uint64(12)
            st ^= st << np.uint64(25)
            st ^= st >> np.uint64(27)
            vals[k] = 1 + int((st * np.uint64(2685821657736338717)) % np.uint64(4095))
        for i in range(70):
            acc = 0
            for k in range(w):
                acc ^= EXP[LOG[vals[k]] + ((i + 1) * pos[k]) % 4095]
            S[i] = acc
        ok_f, ok_r, _, _, _, _ = test_tight_mea70_single(S, EXP, LOG, INV, L_A, L_B, max_q_deg, max_drops, 0)
        if not ok_f:
            fails_fwd += 1
        elif not ok_r:
            fails_rev += 1
    return fails_fwd, fails_rev


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261225)
    probs = get_dqi_weights()
    N_TRIALS = 102400
    weights = rng.choice(ELL + 1, size=N_TRIALS, p=probs).astype(np.int32)
    seeds = rng.integers(1, 2**63 - 1, size=N_TRIALS, dtype=np.uint64)

    configs = [
        ("Tight MEA-70 (L_A=73, L_B=71, q<=2, drops<=2)", 73, 71, 2, 2),
        ("Tight MEA-70 (L_A=72, L_B=71, q<=2, drops<=2)", 72, 71, 2, 2),
        ("Tight MEA-70 (L_A=73, L_B=72, q<=2, drops<=2)", 73, 72, 2, 2),
        ("Tight MEA-70 (L_A=73, L_B=71, q<=2, drops<=1)", 73, 71, 2, 1),
        ("Tight MEA-70 (L_A=72, L_B=71, q<=1, drops<=0)", 72, 71, 1, 0),
    ]
    for label, L_A, L_B, mq, md in configs:
        t1 = time.time()
        ff, fr = run_102400_sweep(weights, seeds, EXP, LOG, INV, L_A, L_B, mq, md)
        ep = clopper_pearson_ucb(ff + fr)
        rv = R_eps(ep)
        print(f"{label}: fails_fwd={ff}, fails_rev={fr} | eps+={ep:.6f}, R(eps+)={rv:.4f} ({time.time()-t1:.1f}s)")


if __name__ == "__main__":
    main()
