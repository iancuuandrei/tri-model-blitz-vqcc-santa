// SPDX-License-Identifier: Apache-2.0
// Fast C++20 Coupled 1/2/3-Angle + 2-Row Coordinated Discrete Search Engine for DF-THC.
// Single-threaded, FP64 exact verification, zero GPU, low RAM (~120 MB).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int N = 76;
constexpr int K = 75;
constexpr int D = (N * (N + 1)) / 2;  // 2926
constexpr double PI = 3.14159265358979323846;
constexpr double STEP = PI / 64.0;
constexpr double SQRT2 = 1.41421356237309504880;

struct Tables {
    double cos_tab[128];
    double sin_tab[128];
    int idx_i[D];
    int idx_j[D];
    double scale[D];
    double inv_scale[D];
    bool init = false;

    void ensure() {
        if (init) return;
        for (int m = 0; m < 128; ++m) {
            int s = (m < 64) ? m : (m - 128);
            double ang = s * STEP;
            cos_tab[m] = std::cos(ang);
            sin_tab[m] = std::sin(ang);
        }
        int d = 0;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j <= i; ++j) {
                idx_i[d] = i;
                idx_j[d] = j;
                scale[d] = (i == j) ? 1.0 : SQRT2;
                inv_scale[d] = (i == j) ? 1.0 : (1.0 / SQRT2);
                ++d;
            }
        }
        init = true;
    }
};

Tables G_TAB;

inline int wrap7(int x) { return x & 127; }

inline void decode_row(const uint8_t* q, const int32_t* edges, double* u) {
    std::memset(u, 0, sizeof(double) * N);
    u[0] = 1.0;
    for (int k = 0; k < K; ++k) {
        int p = edges[2 * k];
        int c = edges[2 * k + 1];
        uint8_t w = q[k] & 127;
        double up = u[p];
        u[c] = up * G_TAB.sin_tab[w];
        u[p] = up * G_TAB.cos_tab[w];
    }
}

inline void decode_row_amp(const uint8_t* q, const int32_t* edges, double* u, double* amp) {
    std::memset(u, 0, sizeof(double) * N);
    u[0] = 1.0;
    for (int k = 0; k < K; ++k) {
        int p = edges[2 * k];
        int c = edges[2 * k + 1];
        uint8_t w = q[k] & 127;
        double up = u[p];
        amp[k] = std::abs(up);
        u[c] = up * G_TAB.sin_tab[w];
        u[p] = up * G_TAB.cos_tab[w];
    }
}

inline void pack_u(const double* u, double* p) {
    for (int d = 0; d < D; ++d) {
        p[d] = u[G_TAB.idx_i[d]] * u[G_TAB.idx_j[d]] * G_TAB.scale[d];
    }
}

inline void unpack_sym(const double* v, double* S) {
    for (int d = 0; d < D; ++d) {
        int i = G_TAB.idx_i[d];
        int j = G_TAB.idx_j[d];
        double val = v[d] * G_TAB.inv_scale[d];
        S[i * N + j] = val;
        S[j * N + i] = val;
    }
}

inline double quad_form(const double* S, const double* u) {
    double sum = 0.0;
    for (int i = 0; i < N; ++i) {
        const double* row = S + i * N;
        double ui = u[i];
        double acc = 0.0;
        for (int j = 0; j < N; ++j) acc += row[j] * u[j];
        sum += ui * acc;
    }
    return sum;
}

inline double dot_n(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline void matvec_sym_D(const double* E, const double* d, double* out) {
    for (int i = 0; i < D; ++i) {
        const double* row = E + static_cast<size_t>(i) * D;
        double s = 0.0;
        for (int j = 0; j < D; ++j) s += row[j] * d[j];
        out[i] = s;
    }
}

// Compute exact delta F = ||E - (a d^T + d a^T + mu d d^T)||_F^2 - ||E||_F^2
inline double exact_delta_F(
    const double* E, const double* a, const double* Ea, double a2, double mu,
    const double* d, double* Ed_out
) {
    matvec_sym_D(E, d, Ed_out);
    double Ead = dot_n(Ea, d, D);
    double dEd = dot_n(d, Ed_out, D);
    double ad = dot_n(a, d, D);
    double dd = dot_n(d, d, D);
    return -4.0 * Ead - 2.0 * mu * dEd + 2.0 * a2 * dd + 2.0 * ad * ad
           + 4.0 * mu * ad * dd + mu * mu * dd * dd;
}

// Fast O(N^2) surrogate delta F (omitting only -2*mu*d^T E d)
inline double fast_surrogate_dF(
    const double* A_mat, const double* Ga_mat, double uAu, double uGau,
    double a2, double mu, const double* u0, const double* u1
) {
    double ov = dot_n(u0, u1, N);
    double dd = 2.0 * (1.0 - ov * ov);
    if (dd < 1e-18) return 0.0;
    double Ead = quad_form(Ga_mat, u1) - uGau;
    double ad = quad_form(A_mat, u1) - uAu;
    return -4.0 * Ead + 2.0 * a2 * dd + 2.0 * ad * ad
           + 4.0 * mu * ad * dd + mu * mu * dd * dd;
}

struct Cand {
    double score;
    int n_edits;
    uint8_t idx[3];
    uint8_t val[3];
};

// Apply Sherman-Morrison compensated d_tilde = (d - P_r^T v) / (1 + v[b]),
// where v = G_inv * (P_r * d). Returns false if denom <= 0.05.
bool compute_compensated_d(
    int B, int b, const double* P_r, const double* G_inv,
    const double* d, double* v_out, double& den_out, double* d_tilde
) {
    // pd[j] = P_r[j] . d
    double pd[128];
    for (int j = 0; j < B; ++j) {
        pd[j] = dot_n(P_r + static_cast<size_t>(j) * D, d, D);
    }
    for (int i = 0; i < B; ++i) {
        const double* gi = G_inv + i * B;
        double s = 0.0;
        for (int j = 0; j < B; ++j) s += gi[j] * pd[j];
        v_out[i] = s;
    }
    den_out = 1.0 + v_out[b];
    if (den_out <= 0.08) return false;
    double inv_den = 1.0 / den_out;
    std::memcpy(d_tilde, d, sizeof(double) * D);
    for (int j = 0; j < B; ++j) {
        double vj = v_out[j];
        if (std::abs(vj) < 1e-18) continue;
        const double* pj = P_r + static_cast<size_t>(j) * D;
        for (int k = 0; k < D; ++k) d_tilde[k] -= vj * pj[k];
    }
    for (int k = 0; k < D; ++k) d_tilde[k] *= inv_den;
    return true;
}

// Cholesky inversion of B x B symmetric positive definite matrix G + 1e-12 I
bool invert_gram(int B, const double* P_r, double* G_inv) {
    std::vector<double> L(B * B, 0.0);
    for (int i = 0; i < B; ++i) {
        const double* pi = P_r + static_cast<size_t>(i) * D;
        for (int j = 0; j <= i; ++j) {
            const double* pj = P_r + static_cast<size_t>(j) * D;
            double s = dot_n(pi, pj, D);
            if (i == j) s += 1e-12;
            for (int k = 0; k < j; ++k) s -= L[i * B + k] * L[j * B + k];
            if (i == j) {
                if (s <= 1e-15) return false;
                L[i * B + i] = std::sqrt(s);
            } else {
                L[i * B + j] = s / L[j * B + j];
            }
        }
    }
    // Invert lower triangular L into Linv
    std::vector<double> Linv(B * B, 0.0);
    for (int i = 0; i < B; ++i) {
        Linv[i * B + i] = 1.0 / L[i * B + i];
        for (int j = i + 1; j < B; ++j) {
            double s = 0.0;
            for (int k = i; k < j; ++k) s -= L[j * B + k] * Linv[k * B + i];
            Linv[j * B + i] = s / L[j * B + j];
        }
    }
    // G_inv = Linv^T * Linv
    for (int i = 0; i < B; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = 0.0;
            for (int k = i; k < B; ++k) s += Linv[k * B + i] * Linv[k * B + j];
            G_inv[i * B + j] = s;
            G_inv[j * B + i] = s;
        }
    }
    return true;
}

// Keep canonical zero-carrier range [-32, 31] mod 128 if canonical_only != 0
inline bool valid_word(int w, int canonical_only) {
    if (!canonical_only) return true;
    int s = (w < 64) ? w : (w - 128);
    return (s >= -32 && s <= 31);
}

}  // namespace

extern "C" {

// Single-row coupled 1-angle, 2-angle, and 3-angle exact sweep over given row indices.
// E is D x D symmetric residual M - Y^T Y (updated in place!).
// q is (R*B) x 75 uint8, W is R x B x C double, P is (R*B) x D double, Y is (R*C) x D double.
// Returns number of accepted moves; total delta_F written to out_delta_F.
__declspec(dllexport) int sweep_multiangle(
    int R, int B, int C,
    const int32_t* edges,
    uint8_t* q_all,
    double* W_all,
    double* P_all,
    double* Y_all,
    double* E,
    const int32_t* row_order,
    int n_rows_to_visit,
    int do_triples,
    int allow_comp,
    int canonical_only,
    double* out_delta_F
) {
    G_TAB.ensure();
    int accepted = 0;
    double tot_dF = 0.0;

    std::vector<double> a(D), Ea(D), d_vec(D), d_tilde(D), Ed(D), p_new(D);
    std::vector<double> A_mat(N * N), Ga_mat(N * N);
    std::vector<double> G_inv(B * B);
    std::vector<bool> G_inv_valid(R, false);
    std::vector<double> G_inv_cache(static_cast<size_t>(R) * B * B, 0.0);

    double u0[N], u1[N], amp[K];
    uint8_t q_tmp[K];

    for (int idx_o = 0; idx_o < n_rows_to_visit; ++idx_o) {
        int flat_row = row_order[idx_o];
        int r = flat_row / B;
        int b = flat_row % B;
        uint8_t* q_row = q_all + static_cast<size_t>(flat_row) * K;
        double* P_r = P_all + static_cast<size_t>(r * B) * D;
        double* P_rb = P_r + static_cast<size_t>(b) * D;
        double* Y_r = Y_all + static_cast<size_t>(r * C) * D;
        double* W_r = W_all + static_cast<size_t>(r * B * C);
        double* w_rb = W_r + static_cast<size_t>(b) * C;

        // Compute a = Y_r^T w_rb and mu = ||w_rb||^2
        std::memset(a.data(), 0, sizeof(double) * D);
        double mu = 0.0;
        for (int c = 0; c < C; ++c) {
            double wc = w_rb[c];
            mu += wc * wc;
            const double* yrc = Y_r + static_cast<size_t>(c) * D;
            for (int k = 0; k < D; ++k) a[k] += wc * yrc[k];
        }
        if (mu < 1e-18) continue;
        double a2 = dot_n(a.data(), a.data(), D);
        matvec_sym_D(E, a.data(), Ea.data());
        unpack_sym(a.data(), A_mat.data());
        unpack_sym(Ea.data(), Ga_mat.data());

        decode_row_amp(q_row, edges, u0, amp);
        double uAu = quad_form(A_mat.data(), u0);
        double uGau = quad_form(Ga_mat.data(), u0);

        std::vector<Cand> cands;
        cands.reserve(256);

        // Stage A: All 1-angle moves +/-1, +/-2, +/-3, +/-4
        double best1_by_edge[K];
        int best1_step_by_edge[K];
        for (int k = 0; k < K; ++k) {
            best1_by_edge[k] = 1e30;
            best1_step_by_edge[k] = 0;
        }
        std::memcpy(q_tmp, q_row, K);
        const int steps1[8] = {-1, 1, -2, 2, -3, 3, -4, 4};
        for (int k = 0; k < K; ++k) {
            if (amp[k] < 1e-6) continue;
            uint8_t orig = q_row[k];
            for (int si = 0; si < 8; ++si) {
                int nw = wrap7(static_cast<int>(orig) + steps1[si]);
                if (!valid_word(nw, canonical_only)) continue;
                q_tmp[k] = static_cast<uint8_t>(nw);
                decode_row(q_tmp, edges, u1);
                double sc = fast_surrogate_dF(A_mat.data(), Ga_mat.data(), uAu, uGau, a2, mu, u0, u1);
                if (sc < best1_by_edge[k]) {
                    best1_by_edge[k] = sc;
                    best1_step_by_edge[k] = steps1[si];
                }
                if (sc < 1e-6) {
                    Cand cd{sc, 1, {static_cast<uint8_t>(k), 0, 0}, {static_cast<uint8_t>(nw), 0, 0}};
                    cands.push_back(cd);
                }
            }
            q_tmp[k] = orig;
        }

        // Rank edges by combination of best 1-angle score and amplitude
        int edge_order[K];
        for (int k = 0; k < K; ++k) edge_order[k] = k;
        std::sort(edge_order, edge_order + K, [&](int i, int j) {
            // Prioritize edges with strong negative 1-angle score or high amplitude
            double si = best1_by_edge[i] - 1e-7 * amp[i];
            double sj = best1_by_edge[j] - 1e-7 * amp[j];
            return si < sj;
        });

        // Also build amplitude-sorted edges so zero-gradient cancellation pairs aren't missed!
        int amp_order[K];
        for (int k = 0; k < K; ++k) amp_order[k] = k;
        std::sort(amp_order, amp_order + K, [&](int i, int j) { return amp[i] > amp[j]; });

        // Union of top-18 score edges and top-14 amp edges (up to 28 edges)
        std::vector<int> pool;
        bool in_pool[K] = {};
        for (int i = 0; i < 18 && i < K; ++i) {
            int e = edge_order[i];
            if (amp[e] >= 1e-5 && !in_pool[e]) { in_pool[e] = true; pool.push_back(e); }
        }
        for (int i = 0; i < 14 && i < K; ++i) {
            int e = amp_order[i];
            if (amp[e] >= 1e-5 && !in_pool[e] && pool.size() < 28) { in_pool[e] = true; pool.push_back(e); }
        }

        // Stage B: Coupled 2-angle moves (+/-1, +/-1) on all pairs in pool, plus (+/-2, +/-1) on top 10
        std::vector<Cand> best_pairs;
        best_pairs.reserve(64);
        int np = static_cast<int>(pool.size());
        const int pm1[2] = {-1, 1};
        for (int ia = 0; ia < np; ++ia) {
            int ka = pool[ia];
            uint8_t oa = q_row[ka];
            for (int ib = ia + 1; ib < np; ++ib) {
                int kb = pool[ib];
                uint8_t ob = q_row[kb];
                for (int sa = 0; sa < 2; ++sa) {
                    int nwa = wrap7(static_cast<int>(oa) + pm1[sa]);
                    if (!valid_word(nwa, canonical_only)) continue;
                    q_tmp[ka] = static_cast<uint8_t>(nwa);
                    for (int sb = 0; sb < 2; ++sb) {
                        int nwb = wrap7(static_cast<int>(ob) + pm1[sb]);
                        if (!valid_word(nwb, canonical_only)) continue;
                        q_tmp[kb] = static_cast<uint8_t>(nwb);
                        decode_row(q_tmp, edges, u1);
                        double sc = fast_surrogate_dF(A_mat.data(), Ga_mat.data(), uAu, uGau, a2, mu, u0, u1);
                        if (sc < 1e-8) {
                            Cand cd{sc, 2, {static_cast<uint8_t>(ka), static_cast<uint8_t>(kb), 0},
                                    {static_cast<uint8_t>(nwa), static_cast<uint8_t>(nwb), 0}};
                            cands.push_back(cd);
                            if (best_pairs.size() < 24) {
                                best_pairs.push_back(cd);
                            } else {
                                auto worst = std::max_element(best_pairs.begin(), best_pairs.end(),
                                                              [](const Cand& x, const Cand& y) { return x.score < y.score; });
                                if (sc < worst->score) *worst = cd;
                            }
                        }
                    }
                    q_tmp[kb] = ob;
                }
                q_tmp[ka] = oa;
            }
        }
        // (+/-2, +/-1) on top 10 edges
        int np2 = std::min(np, 10);
        const int pm2[2] = {-2, 2};
        for (int ia = 0; ia < np2; ++ia) {
            int ka = pool[ia];
            uint8_t oa = q_row[ka];
            for (int ib = 0; ib < np2; ++ib) {
                if (ia == ib) continue;
                int kb = pool[ib];
                uint8_t ob = q_row[kb];
                for (int sa = 0; sa < 2; ++sa) {
                    int nwa = wrap7(static_cast<int>(oa) + pm2[sa]);
                    if (!valid_word(nwa, canonical_only)) continue;
                    q_tmp[ka] = static_cast<uint8_t>(nwa);
                    for (int sb = 0; sb < 2; ++sb) {
                        int nwb = wrap7(static_cast<int>(ob) + pm1[sb]);
                        if (!valid_word(nwb, canonical_only)) continue;
                        q_tmp[kb] = static_cast<uint8_t>(nwb);
                        decode_row(q_tmp, edges, u1);
                        double sc = fast_surrogate_dF(A_mat.data(), Ga_mat.data(), uAu, uGau, a2, mu, u0, u1);
                        if (sc < 0.0) {
                            Cand cd{sc, 2, {static_cast<uint8_t>(ka), static_cast<uint8_t>(kb), 0},
                                    {static_cast<uint8_t>(nwa), static_cast<uint8_t>(nwb), 0}};
                            cands.push_back(cd);
                        }
                    }
                    q_tmp[kb] = ob;
                }
                q_tmp[ka] = oa;
            }
        }

        // Stage C: Coupled 3-angle moves!
        // (1) Exhaustive (+/-1, +/-1, +/-1) over top-11 pool edges (165*8 = 1320 combos)
        // (2) Beam expansion: top-16 best pairs + any 3rd edge in pool (+/-1)
        if (do_triples) {
            int np3 = std::min(np, 11);
            for (int ia = 0; ia < np3; ++ia) {
                int ka = pool[ia]; uint8_t oa = q_row[ka];
                for (int ib = ia + 1; ib < np3; ++ib) {
                    int kb = pool[ib]; uint8_t ob = q_row[kb];
                    for (int ic = ib + 1; ic < np3; ++ic) {
                        int kc = pool[ic]; uint8_t oc = q_row[kc];
                        for (int sa = 0; sa < 2; ++sa) {
                            int nwa = wrap7(static_cast<int>(oa) + pm1[sa]);
                            if (!valid_word(nwa, canonical_only)) continue;
                            q_tmp[ka] = static_cast<uint8_t>(nwa);
                            for (int sb = 0; sb < 2; ++sb) {
                                int nwb = wrap7(static_cast<int>(ob) + pm1[sb]);
                                if (!valid_word(nwb, canonical_only)) continue;
                                q_tmp[kb] = static_cast<uint8_t>(nwb);
                                for (int sc_i = 0; sc_i < 2; ++sc_i) {
                                    int nwc = wrap7(static_cast<int>(oc) + pm1[sc_i]);
                                    if (!valid_word(nwc, canonical_only)) continue;
                                    q_tmp[kc] = static_cast<uint8_t>(nwc);
                                    decode_row(q_tmp, edges, u1);
                                    double sc = fast_surrogate_dF(A_mat.data(), Ga_mat.data(), uAu, uGau, a2, mu, u0, u1);
                                    if (sc < 0.0) {
                                        Cand cd{sc, 3,
                                                {static_cast<uint8_t>(ka), static_cast<uint8_t>(kb), static_cast<uint8_t>(kc)},
                                                {static_cast<uint8_t>(nwa), static_cast<uint8_t>(nwb), static_cast<uint8_t>(nwc)}};
                                        cands.push_back(cd);
                                    }
                                }
                                q_tmp[kc] = oc;
                            }
                            q_tmp[kb] = ob;
                        }
                        q_tmp[ka] = oa;
                    }
                }
            }
            // Beam expansion from best_pairs
            std::sort(best_pairs.begin(), best_pairs.end(), [](const Cand& x, const Cand& y) { return x.score < y.score; });
            int nb = std::min(static_cast<int>(best_pairs.size()), 12);
            for (int bi = 0; bi < nb; ++bi) {
                const Cand& bp = best_pairs[bi];
                int ka = bp.idx[0], kb = bp.idx[1];
                uint8_t oa = q_row[ka], ob = q_row[kb];
                q_tmp[ka] = bp.val[0];
                q_tmp[kb] = bp.val[1];
                for (int ic = 0; ic < np; ++ic) {
                    int kc = pool[ic];
                    if (kc == ka || kc == kb) continue;
                    uint8_t oc = q_row[kc];
                    for (int sc_i = 0; sc_i < 2; ++sc_i) {
                        int nwc = wrap7(static_cast<int>(oc) + pm1[sc_i]);
                        if (!valid_word(nwc, canonical_only)) continue;
                        q_tmp[kc] = static_cast<uint8_t>(nwc);
                        decode_row(q_tmp, edges, u1);
                        double sc = fast_surrogate_dF(A_mat.data(), Ga_mat.data(), uAu, uGau, a2, mu, u0, u1);
                        if (sc < bp.score) {
                            Cand cd{sc, 3,
                                    {static_cast<uint8_t>(ka), static_cast<uint8_t>(kb), static_cast<uint8_t>(kc)},
                                    {bp.val[0], bp.val[1], static_cast<uint8_t>(nwc)}};
                            cands.push_back(cd);
                        }
                    }
                    q_tmp[kc] = oc;
                }
                q_tmp[ka] = oa;
                q_tmp[kb] = ob;
            }
        }

        if (cands.empty()) continue;
        std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.score < y.score; });

        // Stage D: Exact FP64 verification on top-16 candidates (both uncompensated and Sherman-Morrison W-comp)
        if (allow_comp && !G_inv_valid[r]) {
            G_inv_valid[r] = invert_gram(B, P_r, G_inv_cache.data() + static_cast<size_t>(r) * B * B);
        }
        const double* Gr_inv = G_inv_cache.data() + static_cast<size_t>(r) * B * B;

        double best_exact = -1e-14;
        int best_ci = -1;
        bool best_is_comp = false;
        double best_v[128];
        double best_den = 1.0;
        std::vector<double> best_d_eff(D), best_p_new(D);

        int n_check = std::min(static_cast<int>(cands.size()), 16);
        for (int ci = 0; ci < n_check; ++ci) {
            const Cand& cd = cands[ci];
            std::memcpy(q_tmp, q_row, K);
            for (int t = 0; t < cd.n_edits; ++t) q_tmp[cd.idx[t]] = cd.val[t];
            decode_row(q_tmp, edges, u1);
            pack_u(u1, p_new.data());
            for (int k = 0; k < D; ++k) d_vec[k] = p_new[k] - P_rb[k];

            // Uncompensated exact dF
            double df_un = exact_delta_F(E, a.data(), Ea.data(), a2, mu, d_vec.data(), Ed.data());
            if (df_un < best_exact) {
                best_exact = df_un;
                best_ci = ci;
                best_is_comp = false;
                best_d_eff = d_vec;
                best_p_new = p_new;
            }
            // Compensated exact dF
            if (allow_comp && G_inv_valid[r]) {
                double v_loc[128];
                double den_loc = 1.0;
                if (compute_compensated_d(B, b, P_r, Gr_inv, d_vec.data(), v_loc, den_loc, d_tilde.data())) {
                    double df_co = exact_delta_F(E, a.data(), Ea.data(), a2, mu, d_tilde.data(), Ed.data());
                    if (df_co < best_exact) {
                        best_exact = df_co;
                        best_ci = ci;
                        best_is_comp = true;
                        std::memcpy(best_v, v_loc, sizeof(double) * B);
                        best_den = den_loc;
                        best_d_eff = d_tilde;
                        best_p_new = p_new;
                    }
                }
            }
        }

        if (best_ci >= 0) {
            // Apply move in-place!
            const Cand& cd = cands[best_ci];
            for (int t = 0; t < cd.n_edits; ++t) q_row[cd.idx[t]] = cd.val[t];
            std::memcpy(P_rb, best_p_new.data(), sizeof(double) * D);
            if (best_is_comp) {
                double inv_den = 1.0 / best_den;
                for (int j = 0; j < B; ++j) {
                    double f = best_v[j] * inv_den;
                    double* w_rj = W_r + static_cast<size_t>(j) * C;
                    for (int c = 0; c < C; ++c) w_rj[c] -= f * w_rb[c];
                }
            }
            G_inv_valid[r] = false;
            // Update Y_r += w_rb * best_d_eff^T  (using original w_rb before comp? Wait: check!)
            // Wait: in Sherman-Morrison derivation, Y_r' = Y_r + w_rb_OLD * d_tilde^T!
            // If comp ran, w_rb was multiplied by (1 - v_b / (1+v_b)) = 1/(1+v_b), so w_rb_OLD = w_rb * best_den!
            double scale_w = best_is_comp ? best_den : 1.0;
            for (int c = 0; c < C; ++c) {
                double wc = w_rb[c] * scale_w;
                double* yrc = Y_r + static_cast<size_t>(c) * D;
                for (int k = 0; k < D; ++k) yrc[k] += wc * best_d_eff[k];
            }
            // Update symmetric residual E -= a d^T + d a^T + mu d d^T
            for (int i = 0; i < D; ++i) {
                double ai = a[i];
                double di = best_d_eff[i];
                double* row = E + static_cast<size_t>(i) * D;
                double mdi = mu * di;
                for (int j = 0; j < D; ++j) {
                    row[j] -= (ai * best_d_eff[j] + di * a[j] + mdi * best_d_eff[j]);
                }
            }
            tot_dF += best_exact;
            ++accepted;
        }
    }

    *out_delta_F = tot_dF;
    return accepted;
}

// Exact simultaneous 2-row coordinated moves across pairs of rows (r1,b1) and (r2,b2).
// Evaluates top-16 candidate vectors for each row (including small-cost moves!) and tests
// ALL 16x16 = 256 joint combinations with exact FP64 cross-interaction!
__declspec(dllexport) int sweep_row_pairs(
    int R, int B, int C,
    const int32_t* edges,
    uint8_t* q_all,
    const double* W_all,
    double* P_all,
    double* Y_all,
    double* E,
    const int32_t* pair_rows,  // length 2 * n_pairs
    int n_pairs,
    int canonical_only,
    double* out_delta_F
) {
    G_TAB.ensure();
    int accepted = 0;
    double tot_dF = 0.0;

    std::vector<double> a1(D), Ea1(D), a2(D), Ea2(D);
    std::vector<double> A1_mat(N * N), Ga1_mat(N * N), A2_mat(N * N), Ga2_mat(N * N);
    double u1_0[N], u2_0[N], u_tmp[N], amp1[K], amp2[K];
    uint8_t q_tmp[K];

    struct RowCand {
        uint8_t q[K];
        std::vector<double> p;
        std::vector<double> d;
        std::vector<double> Ed;
        double df1;
        double ad;
        double dd;
    };

    auto build_cands = [&](int flat_row, const double* a, const double* Ea, double a2_val, double mu,
                           const double* A_m, const double* Ga_m, double* u0, double* amp,
                           std::vector<RowCand>& out) {
        out.clear();
        const uint8_t* qr = q_all + static_cast<size_t>(flat_row) * K;
        const double* Prb = P_all + static_cast<size_t>(flat_row) * D;
        decode_row_amp(qr, edges, u0, amp);
        double uAu = quad_form(A_m, u0);
        double uGau = quad_form(Ga_m, u0);
        std::vector<Cand> sc_list;
        std::memcpy(q_tmp, qr, K);
        // Gather top single +/-1, +/-2 moves (even slightly positive ones up to +5e-6 Ha^2!)
        const int steps[4] = {-1, 1, -2, 2};
        for (int k = 0; k < K; ++k) {
            if (amp[k] < 1e-5) continue;
            uint8_t orig = qr[k];
            for (int si = 0; si < 4; ++si) {
                int nw = wrap7(static_cast<int>(orig) + steps[si]);
                if (!valid_word(nw, canonical_only)) continue;
                q_tmp[k] = static_cast<uint8_t>(nw);
                decode_row(q_tmp, edges, u_tmp);
                double sc = fast_surrogate_dF(A_m, Ga_m, uAu, uGau, a2_val, mu, u0, u_tmp);
                sc_list.push_back(Cand{sc, 1, {static_cast<uint8_t>(k), 0, 0}, {static_cast<uint8_t>(nw), 0, 0}});
            }
            q_tmp[k] = orig;
        }
        std::sort(sc_list.begin(), sc_list.end(), [](const Cand& x, const Cand& y) { return x.score < y.score; });
        int m = std::min(static_cast<int>(sc_list.size()), 14);
        out.resize(m);
        for (int i = 0; i < m; ++i) {
            std::memcpy(out[i].q, qr, K);
            out[i].q[sc_list[i].idx[0]] = sc_list[i].val[0];
            decode_row(out[i].q, edges, u_tmp);
            out[i].p.resize(D);
            out[i].d.resize(D);
            out[i].Ed.resize(D);
            pack_u(u_tmp, out[i].p.data());
            for (int k = 0; k < D; ++k) out[i].d[k] = out[i].p[k] - Prb[k];
            out[i].df1 = exact_delta_F(E, a, Ea, a2_val, mu, out[i].d.data(), out[i].Ed.data());
            out[i].ad = dot_n(a, out[i].d.data(), D);
            out[i].dd = dot_n(out[i].d.data(), out[i].d.data(), D);
        }
    };

    for (int pi = 0; pi < n_pairs; ++pi) {
        int row1 = pair_rows[2 * pi];
        int row2 = pair_rows[2 * pi + 1];
        if (row1 == row2) continue;
        int r1 = row1 / B, b1 = row1 % B;
        int r2 = row2 / B, b2 = row2 % B;
        const double* w1 = W_all + static_cast<size_t>(row1) * C;
        const double* w2 = W_all + static_cast<size_t>(row2) * C;
        const double* Y1 = Y_all + static_cast<size_t>(r1 * C) * D;
        const double* Y2 = Y_all + static_cast<size_t>(r2 * C) * D;

        std::memset(a1.data(), 0, sizeof(double) * D);
        std::memset(a2.data(), 0, sizeof(double) * D);
        double mu1 = 0.0, mu2 = 0.0, w12 = 0.0;
        for (int c = 0; c < C; ++c) {
            mu1 += w1[c] * w1[c];
            mu2 += w2[c] * w2[c];
            if (r1 == r2) w12 += w1[c] * w2[c];
            const double* y1c = Y1 + static_cast<size_t>(c) * D;
            const double* y2c = Y2 + static_cast<size_t>(c) * D;
            for (int k = 0; k < D; ++k) {
                a1[k] += w1[c] * y1c[k];
                a2[k] += w2[c] * y2c[k];
            }
        }
        if (mu1 < 1e-18 || mu2 < 1e-18) continue;
        double a1_2 = dot_n(a1.data(), a1.data(), D);
        double a2_2 = dot_n(a2.data(), a2.data(), D);
        double a1_a2 = dot_n(a1.data(), a2.data(), D);
        matvec_sym_D(E, a1.data(), Ea1.data());
        matvec_sym_D(E, a2.data(), Ea2.data());
        unpack_sym(a1.data(), A1_mat.data());
        unpack_sym(Ea1.data(), Ga1_mat.data());
        unpack_sym(a2.data(), A2_mat.data());
        unpack_sym(Ea2.data(), Ga2_mat.data());

        std::vector<RowCand> c1, c2;
        build_cands(row1, a1.data(), Ea1.data(), a1_2, mu1, A1_mat.data(), Ga1_mat.data(), u1_0, amp1, c1);
        build_cands(row2, a2.data(), Ea2.data(), a2_2, mu2, A2_mat.data(), Ga2_mat.data(), u2_0, amp2, c2);

        double best_df = -1e-14;
        int best_i = -1, best_j = -1;
        // Exact joint change:
        // dM = dM1 + dM2 + dM12, where dM12 = w12 * (d1 d2^T + d2 d1^T) if r1 == r2 else 0
        // ||E - dM||^2 - ||E||^2 = df1 + df2 + 2 <dM1, dM2>
        //   + (if r1==r2: -2 <E, dM12> + 2 <dM1+dM2, dM12> + ||dM12||^2)
        for (int i = 0; i < static_cast<int>(c1.size()); ++i) {
            const auto& x = c1[i];
            double a2_d1 = dot_n(a2.data(), x.d.data(), D);
            for (int j = 0; j < static_cast<int>(c2.size()); ++j) {
                const auto& y = c2[j];
                double d1_d2 = dot_n(x.d.data(), y.d.data(), D);
                double a1_d2 = dot_n(a1.data(), y.d.data(), D);
                // <dM1, dM2> = <(a1 d1^T + d1 a1^T + mu1 d1 d1^T), (a2 d2^T + d2 a2^T + mu2 d2 d2^T)>
                // = 2 (a1.a2)(d1.d2) + 2 (a1.d2)(a2.d1)
                //   + 2 mu2 (a1.d2)(d1.d2) + 2 mu1 (a2.d1)(d1.d2) + mu1*mu2*(d1.d2)^2
                double cross12 = 2.0 * a1_a2 * d1_d2 + 2.0 * a1_d2 * a2_d1
                               + 2.0 * mu2 * a1_d2 * d1_d2 + 2.0 * mu1 * a2_d1 * d1_d2
                               + mu1 * mu2 * d1_d2 * d1_d2;
                double df = x.df1 + y.df1 + 2.0 * cross12;
                if (r1 == r2 && std::abs(w12) > 1e-18) {
                    double d1Ed2 = dot_n(x.Ed.data(), y.d.data(), D);
                    // -2 <E, w12(d1 d2^T + d2 d1^T)> = -4 w12 d1^T E d2
                    double t_e = -4.0 * w12 * d1Ed2;
                    // ||dM12||^2 = w12^2 * (2 ||d1||^2 ||d2||^2 + 2 (d1.d2)^2)
                    double t_sq = w12 * w12 * (2.0 * x.dd * y.dd + 2.0 * d1_d2 * d1_d2);
                    // 2 <dM1, dM12> = 2 w12 * (2 (a1.d1)(d1.d2) + 2 (a1.d2)(||d1||^2) + 2 mu1 (||d1||^2)(d1.d2))
                    double t_1 = 4.0 * w12 * (x.ad * d1_d2 + a1_d2 * x.dd + mu1 * x.dd * d1_d2);
                    double t_2 = 4.0 * w12 * (y.ad * d1_d2 + a2_d1 * y.dd + mu2 * y.dd * d1_d2);
                    df += t_e + t_sq + t_1 + t_2;
                }
                if (df < best_df) {
                    best_df = df;
                    best_i = i;
                    best_j = j;
                }
            }
        }

        if (best_i >= 0) {
            const auto& x = c1[best_i];
            const auto& y = c2[best_j];
            std::memcpy(q_all + static_cast<size_t>(row1) * K, x.q, K);
            std::memcpy(q_all + static_cast<size_t>(row2) * K, y.q, K);
            std::memcpy(P_all + static_cast<size_t>(row1) * D, x.p.data(), sizeof(double) * D);
            std::memcpy(P_all + static_cast<size_t>(row2) * D, y.p.data(), sizeof(double) * D);
            double* Y1_mut = Y_all + static_cast<size_t>(r1 * C) * D;
            double* Y2_mut = Y_all + static_cast<size_t>(r2 * C) * D;
            for (int c = 0; c < C; ++c) {
                double wc1 = w1[c], wc2 = w2[c];
                double* y1c = Y1_mut + static_cast<size_t>(c) * D;
                double* y2c = Y2_mut + static_cast<size_t>(c) * D;
                for (int k = 0; k < D; ++k) y1c[k] += wc1 * x.d[k];
                for (int k = 0; k < D; ++k) y2c[k] += wc2 * y.d[k];
            }
            // Update E -= dM1 + dM2 + dM12
            for (int i = 0; i < D; ++i) {
                double a1i = a1[i], d1i = x.d[i], md1i = mu1 * d1i;
                double a2i = a2[i], d2i = y.d[i], md2i = mu2 * d2i;
                double w12_d1i = w12 * d1i, w12_d2i = w12 * d2i;
                double* row = E + static_cast<size_t>(i) * D;
                for (int j = 0; j < D; ++j) {
                    double d1j = x.d[j], d2j = y.d[j];
                    double dm = a1i * d1j + d1i * a1[j] + md1i * d1j
                              + a2i * d2j + d2i * a2[j] + md2i * d2j;
                    if (r1 == r2) dm += w12_d1i * d2j + w12_d2i * d1j;
                    row[j] -= dm;
                }
            }
            tot_dF += best_df;
            ++accepted;
        }
    }
    *out_delta_F = tot_dF;
    return accepted;
}

}  // extern "C"
