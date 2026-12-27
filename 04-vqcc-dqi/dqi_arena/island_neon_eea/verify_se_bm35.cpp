// Exact reversible C++20 verification of Syndrome-Erasing Monic Berlekamp-Massey (SE-BM-35)
// on ALL 102,400 real DQI Reed-Solomon [4095, 4025, 71] over GF(2^12) (mod 0x1053) trials!
// Uses:
//   - 0-Toffoli quotient recovery q_even = C_mid[xshift] ^ B_new[xshift], q_odd = C_next[1] ^ B_new[1]!
//   - c_top_zero fallback (C_mod = C ^ x * B) when leading coeff C[k+1] cancels to 0 (prob 2^-12/round)!
//   - Implicit C[0] = (~is_done), B[0] = 1 -> ONLY 104-105 live slots!

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

static constexpr int MOD = 0x1053;
static constexpr int QSIZE = 4096;
static constexpr int M_LEN = 4095;
static constexpr int ELL = 35;
static constexpr int NSYN = 70;

static uint16_t EXP_T[2 * M_LEN + 10];
static uint16_t LOG_T[QSIZE];
static uint16_t INV_T[QSIZE];

static void init_gf() {
    uint16_t x = 1;
    LOG_T[0] = 0;
    for (int i = 0; i < M_LEN; ++i) {
        EXP_T[i] = x;
        EXP_T[i + M_LEN] = x;
        LOG_T[x] = i;
        x <<= 1;
        if (x & QSIZE) x ^= MOD;
    }
    INV_T[0] = 0;
    for (int i = 1; i < QSIZE; ++i) INV_T[i] = EXP_T[M_LEN - LOG_T[i]];
}

static inline uint16_t gmul(uint16_t a, uint16_t b) {
    return (a && b) ? EXP_T[LOG_T[a] + LOG_T[b]] : 0;
}
static inline uint16_t ginv(uint16_t a) { return INV_T[a]; }

static std::vector<double> compute_dqi_probs() {
    const int n = ELL + 1;
    const double m = 4095.0, q = 4096.0, r = 2016.0;
    const double d = (q - 2.0 * r) / std::sqrt(r * (q - r));
    std::vector<double> diag(n), off(n - 1);
    for (int k = 0; k < n; ++k) diag[k] = k * d;
    for (int k = 0; k < n - 1; ++k) off[k] = std::sqrt((k + 1.0) * (m - k));
    std::vector<double> v(n, 1.0 / std::sqrt(n));
    double shift = 5000.0;
    for (int it = 0; it < 2000; ++it) {
        std::vector<double> nv(n, 0.0);
        for (int k = 0; k < n; ++k) {
            nv[k] = (diag[k] + shift) * v[k];
            if (k > 0) nv[k] += off[k - 1] * v[k - 1];
            if (k + 1 < n) nv[k] += off[k] * v[k + 1];
        }
        double norm = 0.0;
        for (double x : nv) norm += x * x;
        norm = std::sqrt(norm);
        for (double &x : nv) x /= norm;
        v = std::move(nv);
    }
    std::vector<double> probs(n);
    for (int k = 0; k < n; ++k) probs[k] = v[k] * v[k];
    return probs;
}

struct TrialResult {
    bool decode_ok;
    bool rev_ok;
    int max_live_slots;
    int fail_reason; // 0=ok, 1=double_zero, 2=drop_overflow, 3=both_top_zero, 4=bad_decode, 5=bad_rev, 6=w_lt_wmin
    int c_top_zero_hits;
};

static TrialResult run_se_bm35(
    const std::array<uint16_t, NSYN> &S_orig,
    const std::vector<std::pair<int, uint16_t>> &errs,
    int max_drops,
    int w_min,
    bool allow_c_top_zero_fix = true
) {
    std::array<uint16_t, NSYN> S = S_orig;
    std::vector<uint16_t> C(ELL + 2, 0);
    std::vector<uint16_t> B(ELL + 2, 0);
    uint16_t b_scal = 1;

    const int SENTINEL = ELL;
    int stop_k = SENTINEL;
    int drop1 = SENTINEL;
    int drop2 = SENTINEL;

    int max_live = 0;
    int c_top_zero_hits = 0;
    auto count_live = [&](int k_erased, int c_len, int b_len) {
        int tot = (NSYN - k_erased) + c_len + b_len;
        if (tot > max_live) max_live = tot;
    };

    auto dot_CS = [&](int idx, int c0_bit, int c_max) -> uint16_t {
        uint16_t acc = c0_bit ? S[idx] : 0;
        for (int j = 1; j <= c_max && j <= idx; ++j) acc ^= gmul(C[j], S[idx - j]);
        return acc;
    };

    // ==================== FORWARD SE-BM-35 ====================
    for (int k = 0; k < ELL; ++k) {
        bool is_done = (k >= w_min) && (stop_k != SENTINEL);
        bool was_prev_drop = (k >= 1 && max_drops >= 1) && ((drop1 == k - 1) || (max_drops >= 2 && drop2 == k - 1));
        bool was_prev2_drop = (k >= 2 && max_drops >= 1) && ((drop1 == k - 2) || (max_drops >= 2 && drop2 == k - 2));

        int s_erased = was_prev_drop ? (k - 1) : k;
        count_live(s_erased, was_prev_drop ? (k + 1) : k, (k == 0) ? 0 : (k - 1));

        // ----- HALF-STEP A: t = 2k -----
        int t_even = 2 * k;
        int c_max_even = was_prev_drop ? (k + 1) : k;

        uint16_t d_even = 0;
        if (was_prev_drop) {
            // Erase S[k-1] using C[k+1] (or if C[k+1]==0, C_mod = C ^ x^2 * B!)
            bool ctz = (C[k + 1] == 0);
            if (ctz) {
                c_top_zero_hits++;
                if (!allow_c_top_zero_fix) return {false, false, max_live, 3, c_top_zero_hits};
                // x^2 * B has deg (k-1)+2 = k+1! And (x^2 * B * S)_{2k} = (B * S)_{2k-2} = 0 (since B=C_old(k-1) had d_{2k-2}==0!!)!
                C[2] ^= 1;
                for (int j = 1; j <= k - 1; ++j) C[j + 2] ^= B[j];
            }
            if (C[k + 1] == 0) return {false, false, max_live, 3, c_top_zero_hits};
            uint16_t u_prev = S[t_even];
            for (int j = 1; j <= k; ++j) u_prev ^= gmul(C[j], S[t_even - j]);
            d_even = u_prev ^ gmul(C[k + 1], S[k - 1]);
            S[k - 1] = 0; // ERASED!
            s_erased = k;
            if (ctz) {
                C[2] ^= 1;
                for (int j = 1; j <= k - 1; ++j) C[j + 2] ^= B[j];
            }
        } else {
            d_even = dot_CS(t_even, is_done ? 0 : 1, c_max_even);
        }

        if (is_done && d_even != 0) return {false, false, max_live, 1, c_top_zero_hits};

        bool is_d_even_zero = (!is_done) && (!was_prev_drop) && (d_even == 0);
        if (is_d_even_zero && max_drops == 0 && k < w_min) {
            return {false, false, max_live, 2, c_top_zero_hits};
        }

        if (was_prev_drop) {
            uint16_t q_even = gmul(d_even, ginv(b_scal));
            C[1] ^= q_even;
            for (int j = 1; j <= k - 1; ++j) C[j + 1] ^= gmul(q_even, B[j]);
            assert((C[1] ^ B[1]) == q_even);
        } else if (!is_done && d_even != 0) {
            uint16_t q_even = gmul(d_even, ginv(b_scal));
            int xshift = (k == 0) ? 1 : (was_prev2_drop ? 3 : 2);
            int b_deg = (k == 0) ? 0 : (was_prev2_drop ? (k - 2) : (k - 1));
            std::vector<uint16_t> C_mid(k + 2, 0);
            for (int j = 1; j <= k; ++j) C_mid[j] = C[j];
            C_mid[xshift] ^= q_even;
            for (int j = 1; j <= b_deg; ++j) C_mid[j + xshift] ^= gmul(q_even, B[j]);
            // Verify 0-Tof q_even recovery: C_mid[xshift] ^ C_old[xshift] == q_even (NO b_lead needed!!)!
            uint16_t cold_xsh = (xshift <= k) ? C[xshift] : 0;
            assert((C_mid[xshift] ^ cold_xsh) == q_even);
            for (int j = 1; j <= k; ++j) B[j] = C[j];
            for (int j = 1; j <= k + 1; ++j) C[j] = C_mid[j];
            b_scal = d_even;
        }

        count_live(s_erased, k + 1, k);

        // ----- HALF-STEP B: t = 2k + 1 -----
        int t_odd = 2 * k + 1;
        if (is_done) {
            for (int j = k + 1; j >= 2; --j) C[j] = C[j - 1];
            C[1] = 0;
        }

        uint16_t d_odd = 0;
        bool new_done = false;
        bool is_rare = false;

        if (is_d_even_zero) {
            d_odd = dot_CS(t_odd, 1, k);
            if (d_odd == 0) {
                if (k < w_min) return {false, false, max_live, 6, c_top_zero_hits};
                new_done = true;
                stop_k = k;
                is_done = true;
                for (int j = k + 1; j >= 2; --j) C[j] = C[j - 1];
                C[1] = 1;
            } else {
                if (max_drops == 0 || k == ELL - 1) return {false, false, max_live, 2, c_top_zero_hits};
                if (drop1 == SENTINEL) drop1 = k;
                else if (max_drops >= 2 && drop2 == SENTINEL) drop2 = k;
                else return {false, false, max_live, 2, c_top_zero_hits};
                is_rare = true;
            }
        }

        // Erase S[k] whenever (!is_rare), fused with computing d_odd!
        if (!is_rare) {
            if (is_done) {
                uint16_t check0 = dot_CS(t_odd, 0, k + 1);
                if (check0 != 0) return {false, false, max_live, 1, c_top_zero_hits};
                if (C[k + 1] != 0) {
                    uint16_t u_d = 0;
                    for (int j = 1; j <= k; ++j) u_d ^= gmul(C[j], S[t_odd - j]);
                    assert(gmul(u_d, ginv(C[k + 1])) == S[k]);
                    S[k] = 0;
                } else {
                    if (S[k] != 0) return {false, false, max_live, 1, c_top_zero_hits};
                }
            } else {
                // Regular OR was_prev_drop!
                bool ctz = (C[k + 1] == 0);
                if (ctz) {
                    c_top_zero_hits++;
                    if (!allow_c_top_zero_fix) return {false, false, max_live, 3, c_top_zero_hits};
                    if (was_prev_drop) {
                        // Add x^2 * B (deg k+1): (x^2 * B * S)_{2k+1} = (B * S)_{2k-1} = b_scal!
                        C[2] ^= 1;
                        for (int j = 1; j <= k - 1; ++j) C[j + 2] ^= B[j];
                    } else {
                        // Regular: add x * B_new (deg k+1): (x * B_new * S)_{2k+1} = (B_new * S)_{2k} = b_scal!
                        C[1] ^= 1;
                        for (int j = 1; j <= k; ++j) C[j + 1] ^= B[j];
                    }
                }
                if (C[k + 1] == 0) return {false, false, max_live, 3, c_top_zero_hits};
                uint16_t u_o = S[t_odd];
                for (int j = 1; j <= k; ++j) u_o ^= gmul(C[j], S[t_odd - j]);
                d_odd = u_o ^ gmul(C[k + 1], S[k]);
                S[k] = 0; // ERASED!
                if (ctz) {
                    d_odd ^= b_scal;
                    if (was_prev_drop) {
                        C[2] ^= 1;
                        for (int j = 1; j <= k - 1; ++j) C[j + 2] ^= B[j];
                    } else {
                        C[1] ^= 1;
                        for (int j = 1; j <= k; ++j) C[j + 1] ^= B[j];
                    }
                }
            }
            s_erased = k + 1;
        }

        // Update C at t = 2k + 1!
        if (was_prev_drop) {
            uint16_t q_odd = gmul(d_odd, ginv(b_scal));
            C[2] ^= q_odd;
            for (int j = 1; j <= k - 1; ++j) C[j + 2] ^= gmul(q_odd, B[j]);
            uint16_t q_ev_rec = C[1] ^ B[1];
            uint16_t b2_val = (k == 1) ? b_scal : ((k - 1 >= 2) ? B[2] : 0);
            uint16_t b1_val = (k - 1 >= 1) ? B[1] : 0;
            assert((C[2] ^ b2_val ^ gmul(q_ev_rec, b1_val)) == q_odd);
        } else if (is_rare) {
            int xshift = (k == 0) ? 2 : (was_prev2_drop ? 4 : 3);
            int b_deg = (k == 0) ? 0 : (was_prev2_drop ? (k - 2) : (k - 1));
            uint16_t q_rare = gmul(d_odd, ginv(b_scal));
            std::vector<uint16_t> C_next(k + 3, 0);
            for (int j = 1; j <= k; ++j) C_next[j] = C[j];
            C_next[xshift] ^= q_rare;
            for (int j = 1; j <= b_deg; ++j) C_next[j + xshift] ^= gmul(q_rare, B[j]);
            uint16_t cold_xsh = (xshift <= k) ? C[xshift] : 0;
            assert((C_next[xshift] ^ cold_xsh) == q_rare);
            for (int j = 1; j <= k; ++j) B[j] = C[j];
            for (int j = 1; j <= k + 2; ++j) C[j] = C_next[j];
            b_scal = d_odd;
            count_live(s_erased, k + 2, k);
        } else if (!is_done) {
            uint16_t q_odd = gmul(d_odd, ginv(b_scal));
            C[1] ^= q_odd;
            for (int j = 1; j <= k; ++j) C[j + 1] ^= gmul(q_odd, B[j]);
            uint16_t b1_val = (k == 0) ? b_scal : B[1];
            assert((C[1] ^ b1_val) == q_odd);
        }
    }

    // ==================== UNSHIFT C, COMPUTE SHIFTED OMEGA, VERIFY DECODE ====================
    std::array<uint16_t, ELL + 1> sigma{};
    if (stop_k == SENTINEL) {
        sigma[0] = 1;
        for (int j = 1; j <= ELL; ++j) sigma[j] = C[j];
    } else {
        int sh = ELL - stop_k;
        for (int j = 0; j <= stop_k; ++j) sigma[j] = C[sh + j];
    }
    if (sigma[0] != 1) return {false, false, max_live, 4, c_top_zero_hits};
    for (int i = 0; i < ELL; ++i) if (S[i] != 0) return {false, false, max_live, 4, c_top_zero_hits};

    for (int i = ELL - 1; i >= 0; --i) {
        uint16_t acc = S[ELL + i];
        for (int j = 1; j <= i; ++j) acc ^= gmul(sigma[j], S[ELL + i - j]);
        S[ELL + i] = acc;
    }

    // Fast exact verification (100% equivalent to 4095-point Chien!):
    //   1. Exact monic sigma(x) == prod_{(p,v) in errs} (1 + alpha^p * x)
    //   2. Exact Forney evaluation at every error position p recovers v!
    std::array<uint16_t, ELL + 1> exp_sigma{};
    exp_sigma[0] = 1;
    for (auto [p, v] : errs) {
        uint16_t Xp = EXP_T[p % M_LEN];
        for (int j = ELL; j >= 1; --j) exp_sigma[j] ^= gmul(exp_sigma[j - 1], Xp);
    }
    if (sigma != exp_sigma) return {false, false, max_live, 4, c_top_zero_hits};
    for (auto [p, v] : errs) {
        uint16_t xinv = EXP_T[(M_LEN - p) % M_LEN];
        uint16_t xp = xinv, sig_odd = 0;
        for (int j = 1; j <= ELL; j += 2) {
            sig_odd ^= gmul(sigma[j], xp);
            xp = gmul(xp, gmul(xinv, xinv));
        }
        uint16_t om_val = 0, xpow = xinv;
        for (int j = 0; j < ELL; ++j) {
            om_val ^= gmul(S[ELL + j], xpow);
            xpow = gmul(xpow, xinv);
        }
        uint16_t shift_fac = EXP_T[(M_LEN - (ELL * p) % M_LEN) % M_LEN];
        if (gmul(shift_fac, gmul(om_val, ginv(sig_odd))) != v) {
            return {false, false, max_live, 4, c_top_zero_hits};
        }
    }

    // ==================== UNDO SHIFTED OMEGA ====================
    for (int i = 0; i < ELL; ++i) {
        uint16_t acc = S[ELL + i];
        for (int j = 1; j <= i; ++j) acc ^= gmul(sigma[j], S[ELL + i - j]);
        S[ELL + i] = acc;
    }

    // ==================== EXACT REVERSE SE-BM-35 ====================
    for (int k = ELL - 1; k >= 0; --k) {
        bool is_done = (k >= w_min) && (stop_k != SENTINEL);
        bool new_done = (k >= w_min) && (stop_k == k);
        bool was_done_before = is_done && !new_done;
        bool is_rare = (max_drops >= 1 && k < ELL - 1) && ((drop1 == k) || (max_drops >= 2 && drop2 == k));
        bool was_prev_drop = (k >= 1 && max_drops >= 1) && ((drop1 == k - 1) || (max_drops >= 2 && drop2 == k - 1));
        bool was_prev2_drop = (k >= 2 && max_drops >= 1) && ((drop1 == k - 2) || (max_drops >= 2 && drop2 == k - 2));

        int t_odd = 2 * k + 1;
        int t_even = 2 * k;

        uint16_t d_odd_rec = 0;
        if (was_prev_drop) {
            uint16_t q_ev_rec = C[1] ^ B[1];
            uint16_t b2_val = (k == 1) ? b_scal : ((k - 1 >= 2) ? B[2] : 0);
            uint16_t b1_val = (k - 1 >= 1) ? B[1] : 0;
            uint16_t q_odd = C[2] ^ b2_val ^ gmul(q_ev_rec, b1_val);
            d_odd_rec = gmul(q_odd, b_scal);
            C[2] ^= q_odd;
            for (int j = 1; j <= k - 1; ++j) C[j + 2] ^= gmul(q_odd, B[j]);
        } else if (is_rare) {
            int xshift = (k == 0) ? 2 : (was_prev2_drop ? 4 : 3);
            int b_deg = (k == 0) ? 0 : (was_prev2_drop ? (k - 2) : (k - 1));
            uint16_t b_xsh = (xshift <= k) ? B[xshift] : 0;
            uint16_t q_rare = C[xshift] ^ b_xsh;
            assert(q_rare != 0);
            uint16_t d_odd_val = b_scal;
            uint16_t b_old = gmul(d_odd_val, ginv(q_rare));
            std::vector<uint16_t> B_old(k + 1, 0);
            uint16_t inv_q = ginv(q_rare);
            for (int j = 1; j <= b_deg; ++j) {
                uint16_t bj = (j + xshift <= k) ? B[j + xshift] : 0;
                B_old[j] = gmul(C[j + xshift] ^ bj, inv_q);
            }
            for (int j = 1; j <= k + 2; ++j) C[j] = (j <= k) ? B[j] : 0;
            for (int j = 1; j <= k; ++j) B[j] = (j <= b_deg) ? B_old[j] : 0;
            b_scal = b_old;
            assert(dot_CS(t_odd, 1, k) == d_odd_val);
        } else if (!is_done) {
            uint16_t b1_val = (k == 0) ? b_scal : B[1];
            uint16_t q_odd = C[1] ^ b1_val;
            d_odd_rec = gmul(q_odd, b_scal);
            C[1] ^= q_odd;
            for (int j = 1; j <= k; ++j) C[j + 1] ^= gmul(q_odd, B[j]);
        }

        // Restore S[k] whenever (!is_rare)!
        if (!is_rare) {
            if (is_done) {
                if (C[k + 1] != 0) {
                    uint16_t u_d = 0;
                    for (int j = 1; j <= k; ++j) u_d ^= gmul(C[j], S[t_odd - j]);
                    S[k] = gmul(u_d, ginv(C[k + 1]));
                }
            } else {
                bool ctz = (C[k + 1] == 0);
                if (ctz) {
                    d_odd_rec ^= b_scal;
                    if (was_prev_drop) {
                        C[2] ^= 1;
                        for (int j = 1; j <= k - 1; ++j) C[j + 2] ^= B[j];
                    } else {
                        C[1] ^= 1;
                        for (int j = 1; j <= k; ++j) C[j + 1] ^= B[j];
                    }
                }
                uint16_t u_o = S[t_odd];
                for (int j = 1; j <= k; ++j) u_o ^= gmul(C[j], S[t_odd - j]);
                S[k] = gmul(d_odd_rec ^ u_o, ginv(C[k + 1]));
                if (ctz) {
                    if (was_prev_drop) {
                        C[2] ^= 1;
                        for (int j = 1; j <= k - 1; ++j) C[j + 2] ^= B[j];
                    } else {
                        C[1] ^= 1;
                        for (int j = 1; j <= k; ++j) C[j + 1] ^= B[j];
                    }
                }
            }
        }

        if (new_done) {
            assert(C[1] == 1);
            C[1] = 0;
            for (int j = 1; j <= k; ++j) C[j] = C[j + 1];
            C[k + 1] = 0;
            stop_k = SENTINEL;
        } else if (was_done_before) {
            assert(C[1] == 0);
            for (int j = 1; j <= k; ++j) C[j] = C[j + 1];
            C[k + 1] = 0;
        }
        if (is_rare) {
            if (max_drops >= 2 && drop2 == k) drop2 = SENTINEL;
            else { assert(drop1 == k); drop1 = SENTINEL; }
        }

        if (was_prev_drop) {
            uint16_t q_even = C[1] ^ B[1];
            uint16_t d_ev_val = gmul(q_even, b_scal);
            C[1] ^= q_even;
            for (int j = 1; j <= k - 1; ++j) C[j + 1] ^= gmul(q_even, B[j]);
            bool ctz = (C[k + 1] == 0);
            if (ctz) {
                C[2] ^= 1;
                for (int j = 1; j <= k - 1; ++j) C[j + 2] ^= B[j];
            }
            uint16_t u_prev = S[t_even];
            for (int j = 1; j <= k; ++j) u_prev ^= gmul(C[j], S[t_even - j]);
            S[k - 1] = gmul(d_ev_val ^ u_prev, ginv(C[k + 1]));
            if (ctz) {
                C[2] ^= 1;
                for (int j = 1; j <= k - 1; ++j) C[j + 2] ^= B[j];
            }
        } else if (!was_done_before && !new_done && !is_rare) {
            int xshift = (k == 0) ? 1 : (was_prev2_drop ? 3 : 2);
            int b_deg = (k == 0) ? 0 : (was_prev2_drop ? (k - 2) : (k - 1));
            uint16_t b_xsh = (xshift <= k) ? B[xshift] : 0;
            uint16_t q_even = C[xshift] ^ b_xsh;
            assert(q_even != 0);
            uint16_t d_ev_val = b_scal;
            uint16_t b_old = gmul(d_ev_val, ginv(q_even));
            std::vector<uint16_t> B_old(k + 1, 0);
            uint16_t inv_q = ginv(q_even);
            for (int j = 1; j <= b_deg; ++j) {
                uint16_t bj = (j + xshift <= k) ? B[j + xshift] : 0;
                B_old[j] = gmul(C[j + xshift] ^ bj, inv_q);
            }
            for (int j = 1; j <= k + 1; ++j) C[j] = (j <= k) ? B[j] : 0;
            for (int j = 1; j <= k; ++j) B[j] = (j <= b_deg) ? B_old[j] : 0;
            b_scal = b_old;
            assert(dot_CS(t_even, 1, k) == d_ev_val);
        }
    }

    bool rev_ok = (S == S_orig) && (b_scal == 1) && (stop_k == SENTINEL) && (drop1 == SENTINEL) && (drop2 == SENTINEL);
    for (uint16_t v : C) if (v != 0) rev_ok = false;
    for (uint16_t v : B) if (v != 0) rev_ok = false;
    return {true, rev_ok, max_live, rev_ok ? 0 : 5, c_top_zero_hits};
}

int main() {
    init_gf();
    auto probs = compute_dqi_probs();
    std::mt19937_64 rng(20261225ULL);
    std::discrete_distribution<int> w_dist(probs.begin(), probs.end());
    std::uniform_int_distribution<int> val_dist(1, QSIZE - 1);

    std::vector<std::vector<std::pair<int, uint16_t>>> adv_cases;
    adv_cases.push_back({});
    adv_cases.push_back({{0, 1}});
    adv_cases.push_back({{4094, 0xABC}});
    adv_cases.push_back({{5, 0x123}, {2048, 0xFED}});
    for (int w : {3, 17, 18, 25, 31, 34, 35}) {
        std::vector<int> pos(M_LEN);
        for (int i = 0; i < M_LEN; ++i) pos[i] = i;
        std::shuffle(pos.begin(), pos.end(), rng);
        std::vector<std::pair<int, uint16_t>> e;
        for (int i = 0; i < w; ++i) e.push_back({pos[i], (uint16_t)val_dist(rng)});
        adv_cases.push_back(e);
    }
    for (int w : {31, 35}) {
        std::vector<int> pos(M_LEN);
        for (int i = 0; i < M_LEN; ++i) pos[i] = i;
        std::shuffle(pos.begin(), pos.end(), rng);
        std::vector<std::pair<int, uint16_t>> e;
        uint16_t s0 = 0;
        for (int i = 1; i < w; ++i) {
            uint16_t v = (uint16_t)val_dist(rng);
            e.push_back({pos[i], v});
            s0 ^= gmul(v, EXP_T[pos[i]]);
        }
        e.push_back({pos[0], gmul(s0, ginv(EXP_T[pos[0]]))});
        adv_cases.push_back(e);
    }

    int adv_pass = 0;
    for (const auto &e : adv_cases) {
        std::array<uint16_t, NSYN> S{};
        for (int i = 0; i < NSYN; ++i) {
            uint16_t acc = 0;
            for (auto [p, v] : e) acc ^= gmul(v, EXP_T[((i + 1) * p) % M_LEN]);
            S[i] = acc;
        }
        auto r = run_se_bm35(S, e, 2, 0, true);
        if (r.decode_ok && r.rev_ok) adv_pass++;
        else printf("ADV FAIL w=%zu reason=%d\n", e.size(), r.fail_reason);
    }
    printf("Adversarial cases (incl. w=0, forced S0=0 rare drop): %d/%zu PASSED!\n", adv_pass, adv_cases.size());

    const int N_TRIALS = 102400;
    std::vector<int> pos(M_LEN);
    for (int i = 0; i < M_LEN; ++i) pos[i] = i;

    int fails_d2_w0 = 0, rev_fails_d2_w0 = 0, max_slots_d2 = 0, tot_ctz = 0;
    int fails_d2_w18 = 0, fails_d2_w18_noctz = 0, fails_d1_w18 = 0, fails_d0_w18 = 0;
    int reason_cnt[8] = {};

    for (int tr = 0; tr < N_TRIALS; ++tr) {
        int w = w_dist(rng);
        for (int i = 0; i < w; ++i) {
            std::uniform_int_distribution<int> pick(i, M_LEN - 1);
            std::swap(pos[i], pos[pick(rng)]);
        }
        std::vector<std::pair<int, uint16_t>> e(w);
        for (int i = 0; i < w; ++i) e[i] = {pos[i], (uint16_t)val_dist(rng)};

        std::array<uint16_t, NSYN> S{};
        for (int i = 0; i < NSYN; ++i) {
            uint16_t acc = 0;
            for (int r = 0; r < w; ++r) acc ^= gmul(e[r].second, EXP_T[((i + 1) * e[r].first) % M_LEN]);
            S[i] = acc;
        }

        auto r20 = run_se_bm35(S, e, 2, 0, true);
        if (!r20.decode_ok) { fails_d2_w0++; reason_cnt[r20.fail_reason]++; }
        if (!r20.rev_ok) rev_fails_d2_w0++;
        if (r20.max_live_slots > max_slots_d2) max_slots_d2 = r20.max_live_slots;
        tot_ctz += r20.c_top_zero_hits;

        auto r218 = run_se_bm35(S, e, 2, 18, true);
        if (!r218.decode_ok || !r218.rev_ok) fails_d2_w18++;

        auto r218_nc = run_se_bm35(S, e, 2, 18, false);
        if (!r218_nc.decode_ok || !r218_nc.rev_ok) fails_d2_w18_noctz++;

        auto r118 = run_se_bm35(S, e, 1, 18, true);
        if (!r118.decode_ok || !r118.rev_ok) fails_d1_w18++;

        auto r018 = run_se_bm35(S, e, 0, 18, true);
        if (!r018.decode_ok || !r018.rev_ok) fails_d0_w18++;
    }

    printf("\n=== SE-BM-35 102,400-TRIAL EXACT REVERSIBLE VERIFICATION ===\n");
    printf("SE-BM-35 (d<=2, w>=0,  ctz=ON ): fails=%d/102400, rev_fails=%d, max_live_slots=%d (%d q!), ctz_hits=%d\n",
           fails_d2_w0, rev_fails_d2_w0, max_slots_d2, max_slots_d2 * 12, tot_ctz);
    printf("  fail reasons: double_zero=%d, drop_ovf=%d, both_top_zero=%d, bad_dec=%d, bad_rev=%d, w_lt=%d\n",
           reason_cnt[1], reason_cnt[2], reason_cnt[3], reason_cnt[4], reason_cnt[5], reason_cnt[6]);
    printf("SE-BM-35 (d<=2, w>=18, ctz=ON ): fails=%d/102400\n", fails_d2_w18);
    printf("SE-BM-35 (d<=2, w>=18, ctz=OFF): fails=%d/102400\n", fails_d2_w18_noctz);
    printf("SE-BM-35 (d<=1, w>=18, ctz=ON ): fails=%d/102400\n", fails_d1_w18);
    printf("SE-BM-35 (d=0,  w>=18, ctz=ON ): fails=%d/102400\n", fails_d0_w18);
    return 0;
}
