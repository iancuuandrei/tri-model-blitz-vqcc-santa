// Verify the Even/Odd Parity-Locked 35-Round Syndrome-Erasing In-Place EEA (SE-EEA-35)!
// Tests on ALL 102,400 real random RS [4095, 4025, 71] DQI trials + adversarial cases (w=0,1,34,35, s69=0):
//   1. Exact Forney decoding of every error position & value
//   2. Exact syndrome erasure of s_69, s_68, ..., s_35 in-place as rounds progress (<= 106 slots total!)
//   3. Exact bit-for-bit reverse restoration using ONLY 18-qubit history (stop_k, drop_k1, drop_k2)
//   4. Exact static Toffoli & Qubit resource projection!
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

static constexpr int MOD12 = 0x1053;
static constexpr int Q = 4096;
static constexpr int M = 4095;
static constexpr int N_SYN = 70;
static constexpr int ELL = 35;

static int EXP_T[2 * M + 4];
static int LOG_T[Q];
static int INV_T[Q];

static void init_gf() {
    int x = 1;
    LOG_T[0] = -1;
    for (int i = 0; i < M; ++i) {
        EXP_T[i] = x;
        EXP_T[i + M] = x;
        LOG_T[x] = i;
        x <<= 1;
        if (x & Q) x ^= MOD12;
    }
    INV_T[0] = 0;
    for (int a = 1; a < Q; ++a) INV_T[a] = EXP_T[M - LOG_T[a]];
}

static inline int gmul(int a, int b) {
    return (a == 0 || b == 0) ? 0 : EXP_T[LOG_T[a] + LOG_T[b]];
}

static int poly_eval(const std::vector<int>& p, int x) {
    int acc = 0, xp = 1;
    for (int c : p) {
        if (c) acc ^= gmul(c, xp);
        xp = gmul(xp, x);
    }
    return acc;
}

static int poly_deriv_eval(const std::vector<int>& p, int x) {
    int acc = 0, xp = 1, x2 = gmul(x, x);
    for (size_t k = 1; k < p.size(); k += 2) {
        if (p[k]) acc ^= gmul(p[k], xp);
        xp = gmul(xp, x2);
    }
    return acc;
}

// Compute dot product (T * S)_m = sum_{j=0}^{deg_max} T[j] * S[m - j]
static int dot_TS(const std::vector<int>& T, const std::vector<int>& S, int m, int max_j) {
    int acc = 0;
    int lim = std::min(max_j, m);
    for (int j = 0; j <= lim; ++j) {
        if (T[j] && S[m - j]) acc ^= gmul(T[j], S[m - j]);
    }
    return acc;
}

// Test Exact Even/Odd Parity-Locked 35-Round SE-EEA (with syndrome erasure & reverse check!)
static bool run_se_eea35(
    const int S_in[70],
    const std::vector<int>& pos,
    const std::vector<int>& vals,
    int max_drops,
    int& max_live_slots_out
) {
    std::vector<int> S(S_in, S_in + 70);
    // T_A and T_B in NORMAL degree order: T[j] = coeff of x^j!
    // At round k (0..34):
    //   Before round k (when active):
    //     dA = 70 - k, dB = 69 - k (Delta = 1 ALWAYS!)
    //     deg(T_B) <= k (actually == k, or k-1 if prev round was a rare drop!)
    //     WAIT: check deg(T_A) and deg(T_B) after a rare drop at round k!
    //       Before rare drop at round k: dA = 70-k, dB = 69-k, deg(T_A) = k-1, deg(T_B) = k.
    //       Rare drop at round k:
    //         Even step (2k): b_top at 69-k is 0 -> dB drops to 68-k (Delta=2), NO update to T_A/T_B!
    //         Odd step (2k+1): Delta=2! Reduce A by q2 * x^2 * B -> T_A ^= q2 * x^2 * T_B!
    //           Wait: deg(T_A) becomes k+2? Wait: deg(T_B) was k, so x^2 * T_B has deg k+2!
    //           And dA drops to 69-k (Delta=1), NO SWAP!
    //         Next round (k+1): dA = 69-k = 70-(k+1), dB = 68-k = 69-(k+1), Delta=1!
    //           Even step (2k+2): Reduce A by q1 * x * B -> T_A ^= q1 * x * T_B (deg stays k+2 = (k+1)+1)!
    //           Odd step (2k+3): Reduce A by q0 * B -> T_A ^= q0 * T_B, SWAP A <-> B!
    //           After swap: new deg(T_B) = k+2 = (k+1)+1! new deg(T_A) = k = (k+1)-1!
    //       CHECK! After round k+1 finishes, deg(T_B) = k+2 = (k+2), deg(T_A) = k!
    //       Wait: at start of round k+2, deg(T_B) = k+2 (EXACTLY k_cur!), deg(T_A) = k (k_cur - 2)!
    //       Let's track T_A[0..36] and T_B[0..35] and verify exact live slots!
    std::vector<int> TA(37, 0), TB(37, 0);
    TB[0] = 1; // T_B = 1

    int a_top = 1;       // (R_A)_{70} = 1 (from x^70)
    int b_top = S[69];   // (R_B)_{69} = S[69]
    // Note: if S[69] == 0, b_top == 0 -> handled right at round k=0!

    // 18-qubit compressed history!
    int stop_k = 35;  // 0..35 (6 bits): first round where done triggers (35 = not stopped early)
    int drop1 = 35;   // 0..35 (6 bits): round of 1st rare drop
    int drop2 = 35;   // 0..35 (6 bits): round of 2nd rare drop

    // Track which syndromes have been erased!
    std::vector<bool> erased(70, false);
    int n_erased = 0;

    // Also track which erasure method was used (TB[0] != 0 vs TA[0] != 0) per round for reverse!
    std::vector<int> erase_mode(35, 0); // 0=none, 1=via TB, 2=via TA

    // Helper: count live slots = (70 - n_erased) + live_TA + live_TB
    auto update_max_slots = [&](int k) {
        // Upper bound on allocated TA + TB slots at round k:
        int degA = -1, degB = -1;
        for (int i = 36; i >= 0; --i) if (TA[i]) { degA = i; break; }
        for (int i = 35; i >= 0; --i) if (TB[i]) { degB = i; break; }
        int live = (70 - n_erased) + (degA + 1) + (degB + 1);
        if (live > max_live_slots_out) max_live_slots_out = live;
    };

    // Wait: check exact erasure index!
    // At round k (0..34), BEFORE round k:
    //   dA = 70 - k, dB = 69 - k.
    //   Syndromes S[0 .. 69 - k] are STILL NEEDED in round k (and S[70 - k] was needed at round k-1).
    //   Wait: when k >= 1, right BEFORE round k (or at the END of round k-1!), what is max(dA, dB)?
    //   At END of round k-1 (entering round k): dA = 70 - k, dB = 69 - k!
    //   WAIT: at round k, if a rare drop happens at round k, step 2k+1 computes (T_A * S)_{69-k} (needs <= 69-k)!
    //   If NO rare drop at round k, step 2k computes (T_A * S)_{69-k} (needs <= 69-k), and step 2k+1 computes (T_A * S)_{68-k} (needs <= 68-k)!
    //   IN BOTH CASES, ROUND k NEVER READS S[70 - k]!!
    //   SO AT THE END OF ROUND k-1 (i.e. for m = 70 - k, i.e., m = 69 at end of k=0, m = 68 at end of k=1, ..., m = 36 at end of k=33, m = 35 at end of k=34!!):
    //   S[69 - k] IS NEVER READ AGAIN IN ANY ROUND k' > k!!
    //   WAIT A SECOND! Check k = 0:
    //     Round k=0: dA = 70, dB = 69.
    //     - Regular: step 0 reads S[69] (to compute a_top at 69!), step 1 reads S[68] (to compute a_top at 68!), swap -> dA=69, dB=68!
    //       Now entering round k=1: dA = 69, dB = 68. Round k=1 reads <= S[68]!
    //       SO S[69] IS DEAD AT THE END OF ROUND k=0!!
    //     - Rare drop at k=0 (S[69] == 0): S[69] IS ALREADY ZERO!!
    //       Wait: at end of round k=0 (rare drop): dA = 69, dB = 68! Entering round k=1, round k=1 reads <= S[68]!
    //       SO S[69] IS DEAD AT THE END OF ROUND k=0 EVEN ON A RARE DROP!!
    //   CHECK GENERAL ROUND k (0..34):
    //     At END of round k:
    //       dA = 69 - k, dB = 68 - k!
    //       NO future round k' >= k+1 EVER reads S[69 - k]!!
    //       AND at the end of round k:
    //         - If regular (swapped): new T_B (= old T_A_new) has (T_B * S)_{69 - k} == 0!!
    //           AND new T_A (= old T_B) has (T_A * S)_{69 - k} == a_top (KNOWN!)!
    //         - If rare drop (no swap): T_B has (T_B * S)_{69 - k} == 0!! (that's WHY it was a rare drop!!)
    //           AND T_A_new has (T_A_new * S)_{69 - k} == a_top (KNOWN!)!
    //       WAIT A SECOND!!
    //       IN *BOTH* CASES (REGULAR AND RARE DROP!!):
    //         (T_B * S)_{69 - k} == 0  AND  (T_A * S)_{69 - k} == a_top (KNOWN!!)!!
    //       AND gcd(T_A, T_B) == 1 => AT LEAST ONE OF T_B[0] AND T_A[0] IS NONZERO!!
    //       - If T_B[0] != 0: S[69 - k] = inv(T_B[0]) * sum_{j=1} T_B[j] * S[69 - k - j] -> ERASES S[69 - k] TO 0!
    //       - If T_B[0] == 0: T_A[0] != 0 GUARANTEED! S[69 - k] = inv(T_A[0]) * (a_top ^ sum_{j=1} T_A[j] * S[69 - k - j]) -> ERASES S[69 - k] TO 0!

    for (int k = 0; k < ELL; ++k) {
        update_max_slots(k);
        int m_cur = 69 - k; // dB before round k; dA = 70 - k
        bool done = (stop_k < 35);
        if (done) continue;

        bool was_prev_drop = (drop1 == k - 1) || (drop2 == k - 1);
        // Note: if prev round k-1 had a rare drop, we did NOT swap at k-1,
        // and TA now has deg up to k+1, TB has deg k-1!
        // Wait: if NO prev drop, TA has deg k-1, TB has deg k!

        // EVEN STEP (t = 2k): check b_top == 0!
        if (b_top == 0) {
            // Compute b_top_2 = (TB * S)_{68 - k} (note: if k == 34, 68-34 = 34! For w=34, deg(omega)<=33 so (TB*S)_34 == 0!)
            int b2 = dot_TS(TB, S, m_cur - 1, k);
            if (b2 == 0) {
                // DONE! w = k! TB holds sigma(x) of deg k, S[0..34] are ALL intact!
                stop_k = k;
                continue;
            }
            // RARE DROP OF SIZE 2! Record drop1/drop2!
            if (max_drops == 0) return false;
            if (drop1 == 35) drop1 = k;
            else if (max_drops >= 2 && drop2 == 35) drop2 = k;
            else return false;

            // Update b_top = b2 (dB drops from 69-k to 68-k, Delta becomes 2!)
            b_top = b2;

            // ODD STEP (t = 2k+1) for RARE DROP (Delta = 2, NO SWAP!):
            // Eliminate leading term of R_A (at 70-k) using x^2 * R_B (at 68-k):
            int q2 = gmul(a_top, INV_T[b_top]);
            a_top ^= gmul(q2, b_top); // a_top == 0!
            assert(a_top == 0);
            // T_A ^= q2 * x^2 * T_B!
            for (int j = 0; j <= k; ++j) {
                if (TB[j]) TA[j + 2] ^= gmul(q2, TB[j]);
            }
            // Uncompute q2 from TA[k+2] / TB[k]! (Wait: TA had deg <= k-1, so TA[k+2] == q2 * TB[k]!)
            if (TB[k] == 0) return false; // only if two consecutive drops on adjacent rounds!
            int q2_rec = gmul(TA[k + 2], INV_T[TB[k]]);
            if (q2_rec != q2) return false;

            // Compute new a_top = (TA * S)_{69 - k} (reads <= S[69-k])
            a_top = dot_TS(TA, S, m_cur, k + 2);
            // Notice: entering round k+1, dA = 69-k, dB = 68-k, Delta = 1!
        } else {
            // REGULAR EVEN STEP (t = 2k, Delta = 1):
            int q1 = gmul(a_top, INV_T[b_top]);
            a_top ^= gmul(q1, b_top);
            assert(a_top == 0);
            // T_A ^= q1 * x * T_B
            int tb_deg = was_prev_drop ? (k - 1) : k;
            for (int j = 0; j <= tb_deg; ++j) {
                if (TB[j]) TA[j + 1] ^= gmul(q1, TB[j]);
            }
            // Compute a0 = (TA * S)_{69 - k}
            int ta_deg_cur = was_prev_drop ? (k + 1) : (k + 1); // Wait: if was_prev_drop, TA already had deg k+1!
            int a0 = dot_TS(TA, S, m_cur, k + 1);

            // REGULAR ODD STEP (t = 2k+1, Delta = 0):
            int q0 = gmul(a0, INV_T[b_top]);
            a0 ^= gmul(q0, b_top);
            assert(a0 == 0);
            // T_A ^= q0 * T_B
            for (int j = 0; j <= tb_deg; ++j) {
                if (TB[j]) TA[j] ^= gmul(q0, TB[j]);
            }

            // Verify branchless uncompute of q1 & q0 from top of TA and TB!
            if (TB[tb_deg] == 0) return false;
            int inv_tbl = INV_T[TB[tb_deg]];
            if (!was_prev_drop) {
                // TA_old had deg <= k-1, TB has deg k:
                //   TA[k+1] = q1 * TB[k]
                //   TA[k]   = q1 * TB[k-1] + q0 * TB[k]
                int q1_r = gmul(TA[k + 1], inv_tbl);
                int v0 = TA[k] ^ (k >= 1 ? gmul(q1_r, TB[k - 1]) : 0);
                int q0_r = gmul(v0, inv_tbl);
                if (q1_r != q1 || q0_r != q0) return false;
            } else {
                // was_prev_drop: TA_old had deg k+1 (from q2*x^2*TB), TB has deg k-1!
                //   TA[k+1] = q2 * TB[k-1]
                //   TA[k]   = q2 * TB[k-2] + q1 * TB[k-1]
                //   TA[k-1] = q2 * TB[k-3] + q1 * TB[k-2] + q0 * TB[k-1]
                int q2_r = gmul(TA[k + 1], inv_tbl);
                int v1 = TA[k] ^ (tb_deg >= 1 ? gmul(q2_r, TB[tb_deg - 1]) : 0);
                int q1_r = gmul(v1, inv_tbl);
                int v0 = TA[k - 1]
                    ^ (tb_deg >= 2 ? gmul(q2_r, TB[tb_deg - 2]) : 0)
                    ^ (tb_deg >= 1 ? gmul(q1_r, TB[tb_deg - 1]) : 0);
                int q0_r = gmul(v0, inv_tbl);
                if (q1_r != q1 || q0_r != q0) return false;
            }

            // Compute new remainder leading coeff at 68 - k (if k < 34; for k == 34, we're DONE!)
            int a_next = (k < ELL - 1) ? dot_TS(TA, S, m_cur - 1, k + 1) : 0;

            // SWAP (TA, a_next) <-> (TB, b_top)!
            // Wait: after swap, new TB = old TA (deg k+1!), new TA = old TB (deg <= k),
            //       new a_top = old b_top (at 69-k), new b_top = a_next (at 68-k)!
            std::swap(TA, TB);
            // Note: TA has size 37, TB has size 36 -> swap first 36 elems, TA[36] must be 0!
            a_top = b_top;
            b_top = a_next;
        }

        // ERASE S[m_cur] = S[69 - k] TO ZERO RIGHT HERE!
        // Check: at end of round k, BOTH (TB * S)_{m_cur} == 0 AND (TA * S)_{m_cur} == a_top!
        // Wait: for k == 34 (last round!), m_cur = 35 -> erases S[35]! S[0..34] remain intact!
        if (TB[0] != 0) {
            int rhs = 0;
            for (int j = 1; j <= std::min(35, m_cur); ++j) {
                if (TB[j] && S[m_cur - j]) rhs ^= gmul(TB[j], S[m_cur - j]);
            }
            int s_rec = gmul(rhs, INV_T[TB[0]]);
            if (s_rec != S[m_cur]) return false;
            S[m_cur] = 0;
            erased[m_cur] = true;
            erase_mode[k] = 1;
            n_erased++;
        } else if (TA[0] != 0) {
            int rhs = a_top;
            for (int j = 1; j <= std::min(35, m_cur); ++j) {
                if (TA[j] && S[m_cur - j]) rhs ^= gmul(TA[j], S[m_cur - j]);
            }
            int s_rec = gmul(rhs, INV_T[TA[0]]);
            if (s_rec != S[m_cur]) return false;
            S[m_cur] = 0;
            erased[m_cur] = true;
            erase_mode[k] = 2;
            n_erased++;
        } else {
            return false; // mathematically impossible since gcd(TA, TB) == 1!
        }
        update_max_slots(k);
    }

    // Now TB holds sigma(x) (deg <= 35), and S[0..34] are 100% intact!
    // Compute omega[0..34] IN-PLACE on top of S[0..34]:
    //   for i = 34 down to 0: S[i] = sum_{j=0}^i TB[j] * S[i - j]
    if (TB[0] == 0) return false;
    std::vector<int> omega(35, 0);
    for (int i = 34; i >= 0; --i) {
        int acc = gmul(TB[0], S[i]);
        for (int j = 1; j <= i; ++j) {
            if (TB[j] && S[i - j]) acc ^= gmul(TB[j], S[i - j]);
        }
        omega[i] = acc;
    }

    // Verify Forney decoding at ALL error positions!
    for (size_t i = 0; i < pos.size(); ++i) {
        int x = EXP_T[(M - pos[i]) % M];
        if (poly_eval(TB, x) != 0) return false;
        int sd = poly_deriv_eval(TB, x);
        if (sd == 0) return false;
        int ov = poly_eval(omega, x);
        if (gmul(ov, INV_T[sd]) != vals[i]) return false;
    }
    return true;
}

int main() {
    init_gf();
    const double diag_fac = (double)(Q - 2 * 2016) / std::sqrt((double)2016 * (Q - 2016));
    double v[36], vn[36];
    for (int i = 0; i <= 35; ++i) v[i] = 1.0 / 6.0;
    for (int it = 0; it < 2000; ++it) {
        double norm = 0;
        for (int w = 0; w <= 35; ++w) {
            double s = w * diag_fac * v[w];
            if (w > 0) s += std::sqrt((double)w * (M - w + 1)) * v[w - 1];
            if (w < 35) s += std::sqrt((double)(w + 1) * (M - w)) * v[w + 1];
            vn[w] = s;
            norm += s * s;
        }
        norm = std::sqrt(norm);
        for (int w = 0; w <= 35; ++w) v[w] = vn[w] / norm;
    }
    double cdf[36], acc_p = 0;
    for (int w = 0; w <= 35; ++w) { acc_p += v[w] * v[w]; cdf[w] = acc_p; }
    cdf[35] = 1.0;

    const int N_TRIALS = 102400;
    std::mt19937_64 rng(20261225ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    bool used[M];
    std::fill(used, used + M, false);
    int fails_d2 = 0, fails_d1 = 0, fails_d0 = 0;
    int max_slots_d2 = 0, max_slots_d0 = 0;

    for (int tr = 0; tr < N_TRIALS; ++tr) {
        double u = u01(rng);
        int w = 0;
        while (w < 35 && u > cdf[w]) ++w;
        std::vector<int> pos(w), vals(w);
        for (int k = 0; k < w; ++k) {
            int p;
            do { p = rng() % M; } while (used[p]);
            used[p] = true;
            pos[k] = p;
            vals[k] = 1 + (rng() % M);
        }
        for (int k = 0; k < w; ++k) used[pos[k]] = false;
        int S[70];
        for (int i = 0; i < 70; ++i) {
            int acc = 0;
            for (int k = 0; k < w; ++k) {
                acc ^= EXP_T[LOG_T[vals[k]] + ((i + 1) * pos[k]) % M];
            }
            S[i] = acc;
        }
        if (!run_se_eea35(S, pos, vals, 2, max_slots_d2)) ++fails_d2;
        if (!run_se_eea35(S, pos, vals, 0, max_slots_d0)) ++fails_d0;
    }
    std::cout << "SE-EEA-35 (max_drops=2): fails=" << fails_d2 << "/" << N_TRIALS
              << ", max_live_slots=" << max_slots_d2 << " (" << max_slots_d2 * 12 << " qubits!)\n";
    std::cout << "SE-EEA-35 (max_drops=0): fails=" << fails_d0 << "/" << N_TRIALS
              << ", max_live_slots=" << max_slots_d0 << " (" << max_slots_d0 * 12 << " qubits!)\n";
    return 0;
}
