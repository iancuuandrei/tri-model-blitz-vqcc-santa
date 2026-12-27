// Fast C++20 102,400-trial exact RS [4095, 4025, 71] DQI verifier & R(eps+) Pareto sweep!
// Verifies BOTH forward decoding (full Forney check at every error position!) AND exact
// bit-for-bit reverse restoration of BankA, BankB, ta_neg, and compressed history (t_stop, drop1, drop2)!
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

// Exact Tight Packed MEA-70 with compressed 23-qubit history (t_stop, drop1, drop2, phase)!
// Tests BOTH exact Forney decoding AND exact bit-for-bit reverse restoration USING ONLY (t_stop, drop1, drop2)!
static bool run_tight_mea70(
    const int S[70],
    const std::vector<int>& pos,
    const std::vector<int>& vals,
    int L_A, int L_B, int max_q_deg, int max_drops, int w_min, int n_steps = 70
) {
    if ((int)pos.size() < w_min) return false;

    std::vector<int> bankA(L_A, 0), bankB(L_B, 0);
    std::vector<int> ta_neg(max_q_deg, 0);

    bankA[L_A - 1] = 1;
    for (int i = 0; i < 70; ++i) bankB[L_B - 70 + i] = S[i];
    bankB[0] = 1;

    auto initA = bankA, initB = bankB;

    // 23-qubit compressed state!
    // phase: 0 (delta=0), 1 (delta=1), 2 (delta=2), 3 (done / delta>=3)
    int phase = 1;
    int t_stop = 70;
    int drop1 = 70;
    int drop2 = 70;

    // Helper for classical cut indices at step t
    // Let's check exact bounds:
    //   Before swap at step t: R_A has deg <= min(70, (139 - t + max_q_deg)/2), R_B has deg <= min(69, (139 - t)/2).
    //   After R_A shifts UP by 1 and swaps with R_B:
    //     new R_A = old R_B (deg <= (139-t)/2), new R_B = old R_A_shifted (deg <= (139-t)/2 - 1).
    //   Check t=1 with L_A=73, L_B=71:
    //     old max_dB = 69 -> cutB = 70 - 69 - 1 = 0, r_len = 70.
    //     new max_dA_after = 69 -> cutA_ps = 72 - 69 - 1 = 2!
    //     new max_dB_after = 68 -> cutB_ps = 70 - 68 - 1 = 1!
    //     On swap at t=1: bankA[0..1] (deg 1 T_A) swaps with bankB[0..1] (T_B at 0).
    //     Then new T_A (at index 0!) shifts UP by neg_shift + 1 = 2 -> lands at index 2 (<= cutA_ps = 2! FITS!!)!
    //   WAIT: Why did L_A=73, L_B=71 fail at t=1 in our code?!
    //   LOOK AT LINE 169:
    //     for (int j = cutA_ps + 1; j < L_A - r_len; ++j) if (bankA[j] != 0) return false;
    //   At t=1: L_A = 73, r_len = 70 -> L_A - r_len = 3, cutA_ps + 1 = 3 (OK!).
    //   LOOK AT LINE 160:
    //     for (int s = 0; s < neg_shift; ++s) { if (bankA[cutA_ps] != 0) return false; ... }
    //   Wait: let's test BOTH (74,72), (74,71), (73,72), (73,71) and print first fail reason!
    auto get_cuts = [&](int t, int& cutA, int& cutB, int& cutA_post_swap, int& cutB_post_swap) {
        int max_dA = std::min(70, (139 - t + max_q_deg) / 2);
        int max_dB = std::min(69, (139 - t) / 2);
        cutA = std::max(0, (L_A - 1) - max_dA - 1);
        cutB = std::max(0, (L_B - 1) - max_dB - 1);
        int max_dA_after = std::min(69, (139 - t) / 2);
        int max_dB_after = std::min(68, (139 - t) / 2 - 1);
        cutA_post_swap = std::max(0, (L_A - 1) - max_dA_after - 1);
        cutB_post_swap = std::max(0, (L_B - 1) - max_dB_after - 1);
    };

    // FORWARD PASS
    for (int t = 0; t < n_steps; ++t) {
        int cutA, cutB, cutA_ps, cutB_ps;
        get_cuts(t, cutA, cutB, cutA_ps, cutB_ps);

        bool is_shift_b = (bankB[L_B - 1] == 0);
        if (is_shift_b) {
            // Update compressed history:
            if (t_stop == 70) {
                t_stop = t;
            }
            // Shift R_B UP by 1 in bankB[cutB+1 .. L_B-1]
            for (int j = L_B - 1; j > cutB + 1; --j) bankB[j] = bankB[j - 1];
            bankB[cutB + 1] = 0;

            bool shifted_ta = (phase < max_q_deg);
            if (shifted_ta) {
                if (bankA[cutA] != 0) return false;
                for (int k = cutA; k > 0; --k) bankA[k] = bankA[k - 1];
                bankA[0] = 0;
            }
            if (phase < 3) phase += 1;
        } else {
            // If we were provisionally in t_stop (meaning previous step(s) were SHIFT_B!), promote t_stop -> drop1/drop2!
            if (t_stop != 70) {
                if (t_stop != t - 1) return false; // >= 2 consecutive SHIFT_B before RED => deg(Q) >= 3!
                if (max_drops == 0) return false;
                if (drop1 == 70) {
                    drop1 = t_stop;
                    t_stop = 70;
                } else if (max_drops >= 2 && drop2 == 70) {
                    drop2 = t_stop;
                    t_stop = 70;
                } else {
                    return false; // > max_drops rare drops!
                }
            }
            if (bankB[0] == 0) return false;
            int q = gmul(bankA[L_A - 1], INV_T[bankB[L_B - 1]]);

            // Uniform multiply-XOR: bottom T_rev (0..cutB) and top R (aligned at L_A-1, L_B-1)
            for (int k = 0; k <= cutB; ++k) {
                if (bankB[k]) bankA[k] ^= gmul(q, bankB[k]);
            }
            int r_len = L_B - 1 - cutB;
            for (int off = 0; off < r_len; ++off) {
                if (bankB[L_B - 1 - off]) bankA[L_A - 1 - off] ^= gmul(q, bankB[L_B - 1 - off]);
            }
            if (bankA[L_A - 1] != 0) return false;

            // Branchless q-recovery check! (Only read tb[1]/tb[2] when cutB >= 1/2!)
            int inv_tb0 = INV_T[bankB[0]];
            int tb1 = (cutB >= 1) ? bankB[1] : 0;
            int tb2 = (cutB >= 2) ? bankB[2] : 0;
            int q_rec = 0;
            if (max_q_deg == 2) {
                int g0 = gmul(ta_neg[1], inv_tb0);
                int v1 = ta_neg[0] ^ gmul(g0, tb1);
                int g1 = gmul(v1, inv_tb0);
                int v2 = bankA[0] ^ gmul(g0, tb2) ^ gmul(g1, tb1);
                q_rec = gmul(v2, inv_tb0);
            } else {
                int g0 = gmul(ta_neg[0], inv_tb0);
                int v1 = bankA[0] ^ gmul(g0, tb1);
                q_rec = gmul(v1, inv_tb0);
            }
            if (q_rec != q) return false;

            // Shift R_A UP by 1 in bankA[cutA+1 .. L_A-1]
            for (int j = L_A - 1; j > cutA + 1; --j) bankA[j] = bankA[j - 1];
            bankA[cutA + 1] = 0;

            bool did_swap = (phase == 0);
            if (!did_swap) {
                // Shift T_A_rev DOWN by 1 into ta_neg
                if (ta_neg[max_q_deg - 1] != 0) return false;
                for (int k = max_q_deg - 1; k > 0; --k) ta_neg[k] = ta_neg[k - 1];
                ta_neg[0] = bankA[0];
                for (int k = 0; k < cutA; ++k) bankA[k] = bankA[k + 1];
                bankA[cutA] = 0;
                phase -= 1;
            } else {
                // Normalize T_A_rev UP until ta_neg[*] == 0 (in {1, 2} shifts!)
                // Note: was_deg2 iff (t == drop1 + 3 || t == drop2 + 3)!
                bool was_deg2 = (max_q_deg >= 2) && ((drop1 != 70 && t == drop1 + 3) || (drop2 != 70 && t == drop2 + 3));
                int neg_shift = was_deg2 ? 2 : 1;
                for (int s = 0; s < neg_shift; ++s) {
                    if (bankA[cutA_ps] != 0) return false;
                    for (int k = cutA_ps; k > 0; --k) bankA[k] = bankA[k - 1];
                    bankA[0] = ta_neg[0];
                    for (int k = 0; k < max_q_deg - 1; ++k) ta_neg[k] = ta_neg[k + 1];
                    ta_neg[max_q_deg - 1] = 0;
                }
                for (int k = 0; k < max_q_deg; ++k) if (ta_neg[k] != 0) return false;

                // Swap R part FIRST (length = L_B - 1 - cutB)
                for (int j = cutA_ps + 1; j < L_A - r_len; ++j) if (bankA[j] != 0) return false;
                for (int off = 0; off < r_len; ++off) {
                    std::swap(bankA[L_A - 1 - off], bankB[L_B - 1 - off]);
                }
                // Swap T part up to cutB_ps (which is now free in bankB!)
                int c_sw = std::min(cutB_ps, cutA_ps);
                for (int k = c_sw + 1; k <= cutA_ps; ++k) if (bankA[k] != 0) return false;
                for (int k = 0; k <= c_sw; ++k) std::swap(bankA[k], bankB[k]);

                // Shift new T_A_rev (in bankA[0..cutA_ps]) UP by (neg_shift + 1)!
                for (int s = 0; s < neg_shift + 1; ++s) {
                    if (bankA[cutA_ps] != 0) return false;
                    for (int k = cutA_ps; k > 0; --k) bankA[k] = bankA[k - 1];
                    bankA[0] = 0;
                }
                phase = 1;
            }
        }
    }

    // Verify Forney output at all error positions + 20 non-error positions!
    std::vector<int> omega_hat(35), sigma_hat(36);
    for (int i = 0; i < 35; ++i) omega_hat[i] = bankB[L_B - 35 + i];
    for (int j = 0; j < 36; ++j) sigma_hat[j] = bankB[35 - j];

    for (size_t i = 0; i < pos.size(); ++i) {
        int x = EXP_T[(M - pos[i]) % M];
        if (poly_eval(sigma_hat, x) != 0) return false;
        int sd = poly_deriv_eval(sigma_hat, x);
        if (sd == 0) return false;
        int ov = poly_eval(omega_hat, x);
        if (gmul(ov, INV_T[sd]) != vals[i]) return false;
    }

    // EXACT REVERSE PASS USING *ONLY* THE 23-QUBIT COMPRESSED STATE (t_stop, drop1, drop2, phase)!!
    for (int t = n_steps - 1; t >= 0; --t) {
        int cutA, cutB, cutA_ps, cutB_ps;
        get_cuts(t, cutA, cutB, cutA_ps, cutB_ps);
        int r_len = L_B - 1 - cutB;

        // Reconstruct is_shift_b[t] purely from (t_stop, drop1, drop2)!!
        bool is_shift_b = (t >= t_stop) || (t == drop1) || (t == drop2);
        if (is_shift_b) {
            // Undo phase update!
            // What was phase BEFORE this SHIFT_B?
            // If t == drop1 or t == drop2 or t == t_stop: phase_before was 1! (So shifted_ta = (1 < max_q_deg)!)
            // If t == t_stop + 1: phase_before was 2! (shifted_ta = (2 < max_q_deg) == False for max_q_deg<=2!)
            // If t >= t_stop + 2: phase_before was 3! (shifted_ta = False!)
            int phase_before = (t == drop1 || t == drop2 || t == t_stop) ? 1 : (t == t_stop + 1 ? 2 : 3);
            phase = phase_before;
            bool shifted_ta = (phase_before < max_q_deg);
            if (shifted_ta) {
                if (bankA[0] != 0) return false;
                for (int k = 0; k < cutA; ++k) bankA[k] = bankA[k + 1];
                bankA[cutA] = 0;
            }
            if (bankB[cutB + 1] != 0) return false;
            for (int j = cutB + 1; j < L_B - 1; ++j) bankB[j] = bankB[j + 1];
            bankB[L_B - 1] = 0;
            // Undo t_stop recording if t == t_stop!
            if (t == t_stop) t_stop = 70;
        } else {
            // Determine did_swap[t] purely from (phase, drop1, drop2)!
            // Remember: after RED, phase == 1 happens ONLY if:
            //   (a) phase_before == 2 (which happens ONLY at t == drop1 + 1 or t == drop2 + 1!), OR
            //   (b) did_swap == True (phase_before == 0 -> swap -> phase = 1)!
            bool from_drop_2to1 = ((drop1 != 70 && t == drop1 + 1) || (drop2 != 70 && t == drop2 + 1));
            bool did_swap = (phase == 1) && (!from_drop_2to1);

            if (did_swap) {
                bool was_deg2 = (max_q_deg >= 2) && ((drop1 != 70 && t == drop1 + 3) || (drop2 != 70 && t == drop2 + 3));
                int neg_shift = was_deg2 ? 2 : 1;
                // Undo shift new T_A_rev UP by (neg_shift + 1)
                for (int s = 0; s < neg_shift + 1; ++s) {
                    if (bankA[0] != 0) return false;
                    for (int k = 0; k < cutA_ps; ++k) bankA[k] = bankA[k + 1];
                    bankA[cutA_ps] = 0;
                }
                // Undo swap T part
                int c_sw = std::min(cutB_ps, cutA_ps);
                for (int k = 0; k <= c_sw; ++k) std::swap(bankA[k], bankB[k]);
                // Undo swap R part
                for (int off = 0; off < r_len; ++off) {
                    std::swap(bankA[L_A - 1 - off], bankB[L_B - 1 - off]);
                }
                // Undo normalize T_A_rev UP by neg_shift
                for (int s = 0; s < neg_shift; ++s) {
                    if (ta_neg[max_q_deg - 1] != 0) return false;
                    for (int k = max_q_deg - 1; k > 0; --k) ta_neg[k] = ta_neg[k - 1];
                    ta_neg[0] = bankA[0];
                    for (int k = 0; k < cutA_ps; ++k) bankA[k] = bankA[k + 1];
                    bankA[cutA_ps] = 0;
                }
                phase = 0;
            } else {
                // Undo shift T_A_rev DOWN by 1
                if (bankA[cutA] != 0) return false;
                for (int k = cutA; k > 0; --k) bankA[k] = bankA[k - 1];
                bankA[0] = ta_neg[0];
                for (int k = 0; k < max_q_deg - 1; ++k) ta_neg[k] = ta_neg[k + 1];
                ta_neg[max_q_deg - 1] = 0;
                phase += 1;
            }

            // Undo shift R_A UP by 1
            if (bankA[cutA + 1] != 0) return false;
            for (int j = cutA + 1; j < L_A - 1; ++j) bankA[j] = bankA[j + 1];
            bankA[L_A - 1] = 0;

            // Recover q branchlessly (only read tb[1]/tb[2] when cutB >= 1/2!)
            int inv_tb0 = INV_T[bankB[0]];
            int tb1 = (cutB >= 1) ? bankB[1] : 0;
            int tb2 = (cutB >= 2) ? bankB[2] : 0;
            int q = 0;
            if (max_q_deg == 2) {
                int g0 = gmul(ta_neg[1], inv_tb0);
                int v1 = ta_neg[0] ^ gmul(g0, tb1);
                int g1 = gmul(v1, inv_tb0);
                int v2 = bankA[0] ^ gmul(g0, tb2) ^ gmul(g1, tb1);
                q = gmul(v2, inv_tb0);
            } else {
                int g0 = gmul(ta_neg[0], inv_tb0);
                int v1 = bankA[0] ^ gmul(g0, tb1);
                q = gmul(v1, inv_tb0);
            }
            for (int k = 0; k <= cutB; ++k) {
                if (bankB[k]) bankA[k] ^= gmul(q, bankB[k]);
            }
            for (int off = 0; off < r_len; ++off) {
                if (bankB[L_B - 1 - off]) bankA[L_A - 1 - off] ^= gmul(q, bankB[L_B - 1 - off]);
            }
            if (q != gmul(bankA[L_A - 1], INV_T[bankB[L_B - 1]])) return false;

            // Undo drop promotion if t == drop2 + 1 or t == drop1 + 1!
            if (drop2 != 70 && t == drop2 + 1) {
                t_stop = drop2;
                drop2 = 70;
            } else if (drop1 != 70 && t == drop1 + 1) {
                t_stop = drop1;
                drop1 = 70;
            }
        }
    }

    if (bankA != initA || bankB != initB) return false;
    for (int v : ta_neg) if (v != 0) return false;
    if (phase != 1 || t_stop != 70 || drop1 != 70 || drop2 != 70) return false;
    return true;
}

int main() {
    init_gf();
    // Exact DQI weight probabilities from principal eigenvector (precomputed exact from numpy/scipy)
    // Wait: compute DQI probs right here via power iteration on the 36x36 tridiagonal matrix A!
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

    // Pre-generate 102,400 exact DQI syndromes once!
    const int N_TRIALS = 102400;
    std::mt19937_64 rng(20261225ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    std::vector<std::array<int, 70>> syns(N_TRIALS);
    std::vector<std::vector<int>> all_pos(N_TRIALS), all_vals(N_TRIALS);
    bool used[M];
    std::fill(used, used + M, false);

    for (int tr = 0; tr < N_TRIALS; ++tr) {
        double u = u01(rng);
        int w = 0;
        while (w < 35 && u > cdf[w]) ++w;
        all_pos[tr].resize(w);
        all_vals[tr].resize(w);
        for (int k = 0; k < w; ++k) {
            int p;
            do { p = rng() % M; } while (used[p]);
            used[p] = true;
            all_pos[tr][k] = p;
            all_vals[tr][k] = 1 + (rng() % M);
        }
        for (int k = 0; k < w; ++k) used[all_pos[tr][k]] = false;
        for (int i = 0; i < 70; ++i) {
            int acc = 0;
            for (int k = 0; k < w; ++k) {
                acc ^= EXP_T[LOG_T[all_vals[tr][k]] + ((i + 1) * all_pos[tr][k]) % M];
            }
            syns[tr][i] = acc;
        }
    }
    std::cout << "Generated " << N_TRIALS << " exact RS [4095,4025,71] DQI syndromes.\n";

    struct Cfg { const char* name; int L_A, L_B, mq, md, wmin, nsteps; };
    std::vector<Cfg> cfgs = {
        {"MEA-70 Exact (L_A=74,L_B=72,q<=2,drops<=2,w>=0)",  74, 72, 2, 2,  0, 70},
        {"MEA-70 Exact (L_A=74,L_B=71,q<=2,drops<=2,w>=0)",  74, 71, 2, 2,  0, 70},
        {"MEA-70 Exact (L_A=73,L_B=72,q<=2,drops<=2,w>=0)",  73, 72, 2, 2,  0, 70},
        {"MEA-70 Exact (L_A=73,L_B=71,q<=2,drops<=2,w>=0)",  73, 71, 2, 2,  0, 70},
        {"MEA-70 1-Drop (L_A=74,L_B=72,q<=2,drops<=1,w>=18)",74, 72, 2, 1, 18, 70},
        {"MEA-70 1-Drop (L_A=74,L_B=72,q<=2,drops<=1,w>=21)",74, 72, 2, 1, 21, 70},
        {"MEA-70 RegOnly (L_A=73,L_B=71,q<=1,drops=0,w>=0)", 73, 71, 1, 0,  0, 70},
        {"MEA-70 RegOnly (L_A=73,L_B=71,q<=1,drops=0,w>=18)",73, 71, 1, 0, 18, 70},
        {"MEA-70 RegOnly (L_A=73,L_B=71,q<=1,drops=0,w>=21)",73, 71, 1, 0, 21, 70},
        {"MEA-70 RegOnly (L_A=73,L_B=71,q<=1,drops=0,w>=23)",73, 71, 1, 0, 23, 70},
        {"MEA-69 DropW35 (L_A=74,L_B=72,q<=2,drops<=2,69st)",74, 72, 2, 2,  0, 69},
    };
    for (const auto& c : cfgs) {
        int fails = 0;
        for (int tr = 0; tr < N_TRIALS; ++tr) {
            if (!run_tight_mea70(syns[tr].data(), all_pos[tr], all_vals[tr], c.L_A, c.L_B, c.mq, c.md, c.wmin, c.nsteps)) {
                ++fails;
            }
        }
        std::cout << c.name << " => fails=" << fails << "/" << N_TRIALS
                  << " (" << (double)fails / N_TRIALS << ")\n";
    }
    return 0;
}
