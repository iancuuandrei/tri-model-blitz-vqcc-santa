"""Empirical analysis of Reed-Solomon [4095, 4025, 71] over GF(2^12) EEA trajectories
under the exact DQI weight distribution (N = 102,400 trials).
"""
import time
import numpy as np
from scipy.special import gammaln

# GF(2^12) with primitive polynomial x^12 + x^6 + x^4 + x + 1 = 0x1053
MOD = 0x1053
Q = 4096
M = 4095
N_SYN = 70
ELL = 35
R_PARAM = 2016

# Precompute log/exp tables for GF(2^12) (alpha = 2 is primitive!)
EXP = np.zeros(2 * M + 2, dtype=np.int32)
LOG = np.full(Q, -1, dtype=np.int32)
x = 1
for i in range(M):
    EXP[i] = x
    EXP[i + M] = x
    LOG[x] = i
    x <<= 1
    if x & Q:
        x ^= MOD
assert x == 1, "alpha=2 must be primitive"
assert len(set(EXP[:M])) == M

INV = np.zeros(Q, dtype=np.int32)
for a in range(1, Q):
    INV[a] = EXP[M - LOG[a]]


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return int(EXP[LOG[a] + LOG[b]])


def clopper_pearson_ucb(k: int, N: int = 102400, delta: float = 2.0**-128) -> float:
    if k == 0:
        return float(-np.expm1(np.log(delta) / N))
    lo, hi = k / N, 1.0
    log_delta = np.log(delta)
    js = np.arange(k + 1)
    log_binom = gammaln(N + 1) - gammaln(js + 1) - gammaln(N - js + 1)
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        log_terms = log_binom + js * np.log(mid) + (N - js) * np.log1p(-mid)
        m_max = np.max(log_terms)
        log_sum = m_max + np.log(np.sum(np.exp(log_terms - m_max)))
        if log_sum > log_delta:
            lo = mid
        else:
            hi = mid
    return float(hi)


def R_eps(eps: float) -> float:
    if eps >= 1.0 / 16.0:
        return float("inf")
    return float(np.log(2.0) / (-np.log(0.5 + 2.0 * np.sqrt(eps))))


def get_dqi_weights():
    A = np.zeros((ELL + 1, ELL + 1))
    for w in range(ELL + 1):
        A[w, w] = w * (Q - 2 * R_PARAM) / np.sqrt(R_PARAM * (Q - R_PARAM))
        if w > 0:
            off = np.sqrt(w * (M - w + 1))
            A[w - 1, w] = off
            A[w, w - 1] = off
    _, eigvecs = np.linalg.eigh(A)
    probs = eigvecs[:, -1] ** 2
    probs /= probs.sum()
    return probs


def poly_deg(p):
    for i in range(len(p) - 1, -1, -1):
        if p[i] != 0:
            return i
    return -1


def analyze_eea_exact(S):
    """Run exact Sugiyama EEA and record step-by-step metrics:
    - num_divisions: number of polynomial divisions
    - max_q_deg: max quotient degree (1 means purely regular!)
    - sum_extra_deg: sum of (deg(Q_i) - 1) over all divisions before stopping
    - mea_steps: number of 1-degree Shift-Register MEA steps until deg(R_B) < 35
    - max_delta_abs: max |Delta| during Shift-Register MEA
    - leading_zero_events: number of times leading coeff was 0 before stopping
    """
    # Standard EEA
    r0 = [0] * (N_SYN + 1)
    r0[N_SYN] = 1
    r1 = list(S) + [0]
    t0 = [0] * (N_SYN + 1)
    t1 = [0] * (N_SYN + 1)
    t1[0] = 1

    num_divs = 0
    max_q_deg = 0
    sum_extra_deg = 0
    zero_lead_count = 0

    d0 = N_SYN
    d1 = poly_deg(r1)
    if d1 < 0:
        return 0, 0, 0, 0, 0, 0, True

    if d1 < N_SYN - 1:
        zero_lead_count += (N_SYN - 1 - d1)

    while d1 >= ELL:
        num_divs += 1
        q_deg = d0 - d1
        if q_deg > max_q_deg:
            max_q_deg = q_deg
        if q_deg > 1:
            sum_extra_deg += q_deg - 1
        # Polynomial long division r0 = q * r1 + r_rem
        inv_lead = INV[r1[d1]]
        cur_r = list(r0)
        cur_t = list(t0)
        for shift in range(q_deg, -1, -1):
            c = cur_r[d1 + shift]
            if c != 0:
                fac = gf_mul(c, inv_lead)
                for j in range(d1 + 1):
                    if r1[j]:
                        cur_r[j + shift] ^= gf_mul(fac, r1[j])
                dt1 = poly_deg(t1)
                for j in range(dt1 + 1):
                    if t1[j]:
                        cur_t[j + shift] ^= gf_mul(fac, t1[j])
        r0, r1 = r1, cur_r
        t0, t1 = t1, cur_t
        d0 = d1
        d1 = poly_deg(r1)
        if d1 >= ELL and d1 < d0 - 1:
            zero_lead_count += (d0 - 1 - d1)

    # Also simulate exact Shift-Register MEA (1-degree step)
    # R_A starts as x^70 (stored as degree 70 coeff = 1, deg_A = 70)
    # R_B starts as x * S(x) (top at index 70, deg_B = 69, delta = 1)
    # Let's simulate the clean DCME / Shift-Register MEA step count!
    # In DCME: each step either:
    # - if b_top == 0: shift R_B left by 1, deg_B -= 1 (cost 1 step)
    # - else if a_top == 0: shift R_A left by 1, deg_A -= 1 (cost 1 step)
    # - else: eliminate top of larger-deg poly using other, shift left by 1 (deg drops by 1)
    # Notice: EVERY step decreases (deg_A + deg_B) by EXACTLY 1!!
    # Wait: if a_top == 0 at start of step, shifting R_A decreases deg_A by 1,
    # so (deg_A + deg_B) ALWAYS drops by 1 per step!
    # Initial deg_A + deg_B = 70 + 69 = 139.
    # Final deg_A + deg_B when stopping: deg_A = d0 >= 35, deg_B = d1 <= 34.
    # Wait: how many steps does MEA take to guarantee deg(R_B) < 35?
    # Let's simulate MEA explicitly to verify!
    ra = [0] * (N_SYN + 1)
    ra[N_SYN] = 1
    rb = [0] + list(S)  # shifted by x^1 so deg 69 is at slot 70!
    deg_a = N_SYN
    deg_b = N_SYN - 1
    mea_steps = 0
    max_delta = 1
    # Stop when min(deg_a, deg_b) < ELL AND top coeff of the <ELL one... wait:
    # deg_a, deg_b are UPPER BOUNDS! We know deg(R_B) < 35 as soon as deg_b < 35!
    # Wait: if true weight w < 35, deg_b doesn't know true deg until we shift out leading zeros!
    # So MEA stops when deg_b < 35 (or deg_a < 35).
    while deg_a >= ELL and deg_b >= ELL:
        mea_steps += 1
        if deg_a < deg_b:
            ra, rb = rb, ra
            deg_a, deg_b = deg_b, deg_a
        delta = deg_a - deg_b
        if delta > max_delta:
            max_delta = delta
        if rb[N_SYN] == 0:
            # Shift R_B left by 1, deg_b -= 1
            rb = [0] + rb[:-1]
            deg_b -= 1
        else:
            if ra[N_SYN] != 0:
                fac = gf_mul(ra[N_SYN], INV[rb[N_SYN]])
                for j in range(N_SYN + 1):
                    if rb[j]:
                        ra[j] ^= gf_mul(fac, rb[j])
            # Now ra[N_SYN] == 0! Shift ra left by 1, deg_a -= 1
            ra = [0] + ra[:-1]
            deg_a -= 1
    return num_divs, max_q_deg, sum_extra_deg, zero_lead_count, mea_steps, max_delta, True


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261225)
    probs = get_dqi_weights()
    N_TRIALS = 102400

    # Generate syndromes fast using numpy!
    weights = rng.choice(ELL + 1, size=N_TRIALS, p=probs)

    # Precompute alpha^{(i+1)*j} evaluation? Even faster: EXP[(i+1)*j % 4095]!
    # Actually let's run on N_TRIALS = 102400 in Python? Let's time 1000 trials first!
    # Wait: 102,400 trials in pure Python loop of 35*70 might take ~40s; let's use numba!
    try:
        import numba
        has_numba = True
    except ImportError:
        has_numba = False
    print(f"Has numba: {has_numba}")

    if has_numba:
        @numba.njit
        def run_trials_numba(weights, seeds, EXP, LOG, INV):
            n_trials = len(weights)
            # Results arrays
            out_num_divs = np.zeros(n_trials, dtype=np.int32)
            out_max_q_deg = np.zeros(n_trials, dtype=np.int32)
            out_sum_extra = np.zeros(n_trials, dtype=np.int32)
            out_mea_steps = np.zeros(n_trials, dtype=np.int32)
            out_max_delta = np.zeros(n_trials, dtype=np.int32)
            out_reg_ok = np.zeros(n_trials, dtype=np.int8)
            out_reg_stop_round = np.zeros(n_trials, dtype=np.int32)

            S = np.zeros(70, dtype=np.int32)
            ra = np.zeros(71, dtype=np.int32)
            rb = np.zeros(71, dtype=np.int32)
            r0 = np.zeros(71, dtype=np.int32)
            r1 = np.zeros(71, dtype=np.int32)

            for tr in range(n_trials):
                w = weights[tr]
                # Simple xorshift64* PRNG per trial
                st = np.uint64(seeds[tr])
                # Choose w distinct positions in 0..4094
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
                    v = 1 + int((st * np.uint64(2685821657736338717)) % np.uint64(4095))
                    vals[k] = v

                # Compute syndrome s_i = sum_k vals[k] * alpha^{(i+1)*pos[k]}
                for i in range(70):
                    acc = 0
                    for k in range(w):
                        lg = LOG[vals[k]] + ((i + 1) * pos[k]) % 4095
                        acc ^= EXP[lg]
                    S[i] = acc

                # 1. Exact EEA metrics
                for i in range(71):
                    r0[i] = 0
                    r1[i] = 0
                r0[70] = 1
                for i in range(70):
                    r1[i] = S[i]
                d0 = 70
                d1 = 69
                while d1 >= 0 and r1[d1] == 0:
                    d1 -= 1

                num_divs = 0
                max_qd = 0
                sum_ex = 0
                reg_ok = 1
                if w > 0 and d1 != 69:
                    reg_ok = 0

                while d1 >= 35:
                    num_divs += 1
                    qd = d0 - d1
                    if qd > max_qd:
                        max_qd = qd
                    if qd > 1:
                        sum_ex += qd - 1
                        reg_ok = 0
                    inv_l = INV[r1[d1]]
                    for sh in range(qd, -1, -1):
                        c = r0[d1 + sh]
                        if c != 0:
                            fac = EXP[LOG[c] + LOG[inv_l]]
                            for j in range(d1 + 1):
                                rj = r1[j]
                                if rj != 0:
                                    r0[j + sh] ^= EXP[LOG[fac] + LOG[rj]]
                    # swap r0, r1
                    for j in range(71):
                        tmp = r0[j]
                        r0[j] = r1[j]
                        r1[j] = tmp
                    d0 = d1
                    d1 = d0 - 1
                    while d1 >= 0 and r1[d1] == 0:
                        d1 -= 1
                    if d1 >= 35 and d1 != d0 - 1:
                        reg_ok = 0

                out_num_divs[tr] = num_divs
                out_max_q_deg[tr] = max_qd
                out_sum_extra[tr] = sum_ex
                out_reg_ok[tr] = reg_ok
                out_reg_stop_round[tr] = num_divs

                # 2. Shift-Register MEA step count & max_delta
                for i in range(71):
                    ra[i] = 0
                    rb[i] = 0
                ra[70] = 1
                for i in range(70):
                    rb[i + 1] = S[i]
                deg_a = 70
                deg_b = 69
                steps = 0
                max_d = 1
                while deg_a >= 35 and deg_b >= 35:
                    steps += 1
                    if deg_a < deg_b:
                        for j in range(71):
                            tmp = ra[j]
                            ra[j] = rb[j]
                            rb[j] = tmp
                        tmp = deg_a
                        deg_a = deg_b
                        deg_b = tmp
                    dd = deg_a - deg_b
                    if dd > max_d:
                        max_d = dd
                    if rb[70] == 0:
                        for j in range(70, 0, -1):
                            rb[j] = rb[j - 1]
                        rb[0] = 0
                        deg_b -= 1
                    else:
                        if ra[70] != 0:
                            fac = EXP[LOG[ra[70]] + LOG[INV[rb[70]]]]
                            for j in range(71):
                                rbj = rb[j]
                                if rbj != 0:
                                    ra[j] ^= EXP[LOG[fac] + LOG[rbj]]
                        for j in range(70, 0, -1):
                            ra[j] = ra[j - 1]
                        ra[0] = 0
                        deg_a -= 1
                out_mea_steps[tr] = steps
                out_max_delta[tr] = max_d

            return out_num_divs, out_max_q_deg, out_sum_extra, out_mea_steps, out_max_delta, out_reg_ok

        seeds = rng.integers(1, 2**63 - 1, size=N_TRIALS, dtype=np.uint64)
        num_divs, max_qd, sum_ex, mea_steps, max_d, reg_ok = run_trials_numba(
            weights.astype(np.int32), seeds, EXP, LOG, INV
        )
        print(f"Simulated {N_TRIALS} exact RS [4095, 4025, 71] DQI trials in {time.time() - t0:.2f}s!")

        k_reg_fail = int(np.sum(reg_ok == 0))
        ep_reg = clopper_pearson_ucb(k_reg_fail)
        print(f"\n=== 1. Pure Regular Degree-1 EEA (no rare degree-drop handling) ===")
        print(f"  Failures: k={k_reg_fail}/{N_TRIALS} ({k_reg_fail/N_TRIALS:.6f}), eps+={ep_reg:.6f}, R(eps+)={R_eps(ep_reg):.4f}")

        print(f"\n=== 2. Max Quotient Degree Distribution ===")
        for d in sorted(set(max_qd)):
            cnt = int(np.sum(max_qd == d))
            fail_above = int(np.sum(max_qd > d))
            ep = clopper_pearson_ucb(fail_above)
            print(f"  max_q_deg == {d}: {cnt:6d} | fail if cap={d}: k={fail_above:5d}, eps+={ep:.6f}, R={R_eps(ep):.4f}")

        print(f"\n=== 3. Sum of Extra Degree Drops (sum(deg(Q)-1)) ===")
        for s in sorted(set(sum_ex)):
            cnt = int(np.sum(sum_ex == s))
            fail_above = int(np.sum(sum_ex > s))
            ep = clopper_pearson_ucb(fail_above)
            print(f"  sum_extra == {s}: {cnt:6d} | fail if cap={s}: k={fail_above:5d}, eps+={ep:.6f}, R={R_eps(ep):.4f}")

        print(f"\n=== 4. Shift-Register MEA Step Count Distribution ===")
        print(f"  min={mea_steps.min()}, median={int(np.median(mea_steps))}, p99={np.percentile(mea_steps,99):.1f}, max={mea_steps.max()}")
        for cap in [66, 67, 68, 69, 70, 71, 72, 73, 74, 75]:
            k_fail = int(np.sum(mea_steps > cap))
            ep = clopper_pearson_ucb(k_fail)
            print(f"  MEA steps cap={cap:2d}: k_fail={k_fail:6d} ({k_fail/N_TRIALS:.6f}), eps+={ep:.6f}, R(eps+)={R_eps(ep):.4f}")

        print(f"\n=== 5. Max |Delta| in Shift-Register MEA ===")
        for d in sorted(set(max_d)):
            cnt = int(np.sum(max_d == d))
            fail_above = int(np.sum(max_d > d))
            ep = clopper_pearson_ucb(fail_above)
            print(f"  max_delta == {d}: {cnt:6d} | fail if cap={d}: k={fail_above:5d}, eps+={ep:.6f}, R={R_eps(ep):.4f}")

        print(f"\n=== 6. Early-Weight Cutoff (dropping w < w_min) ===")
        for w_min in [18, 20, 21, 22, 23, 24, 25]:
            k_fail = int(np.sum(weights < w_min))
            ep = clopper_pearson_ucb(k_fail)
            print(f"  drop w < {w_min:2d}: k_fail={k_fail:5d} ({k_fail/N_TRIALS:.6f}), eps+={ep:.6f}, R(eps+)={R_eps(ep):.4f}")

        print(f"\n=== 7. Combined: Regular EEA + skip done check for w < w_min ===")
        for w_min in [0, 20, 21, 22, 23, 24]:
            k_fail = int(np.sum((reg_ok == 0) | (weights < w_min)))
            ep = clopper_pearson_ucb(k_fail)
            print(f"  reg_only & w>={w_min:2d}: k_fail={k_fail:5d}, eps+={ep:.6f}, R(eps+)={R_eps(ep):.4f}")


if __name__ == "__main__":
    main()
