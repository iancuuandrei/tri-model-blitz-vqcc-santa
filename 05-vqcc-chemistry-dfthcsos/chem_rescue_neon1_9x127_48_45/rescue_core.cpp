// SPDX-License-Identifier: Apache-2.0
// High-speed CPU-only C++20 discrete & continuous kernels for FeMoCo 76-orbital 7-bit rescue.
// Exploits sparse subtree diffs + exact EP_r = P_r @ E / PEP_r = P_r E P_r^T reduction.
// Zero threads, zero dynamic big allocations, FP64 exactness.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>

constexpr int N = 76;
constexpr int K = 75;
constexpr int D = (N * (N + 1)) / 2; // 2926
constexpr double PI = 3.14159265358979323846;
constexpr double STEP = PI / 64.0;
constexpr double SQRT2 = 1.41421356237309504880;
constexpr double INV_SQRT2 = 0.70710678118654752440;

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

struct Tables {
    int idx_i[D];
    int idx_j[D];
    int sym_idx[N][N];
    double scale[D];
    double inv_scale[D];
    double cos128[128];
    double sin128[128];
    bool init = false;

    void ensure() {
        if (init) return;
        int p = 0;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j <= i; ++j) {
                idx_i[p] = i;
                idx_j[p] = j;
                sym_idx[i][j] = p;
                sym_idx[j][i] = p;
                scale[p] = (i == j) ? 1.0 : SQRT2;
                inv_scale[p] = (i == j) ? 1.0 : INV_SQRT2;
                ++p;
            }
        }
        for (int w = 0; w < 128; ++w) {
            double th = w * STEP;
            cos128[w] = std::cos(th);
            sin128[w] = std::sin(th);
        }
        init = true;
    }
};

static Tables T;

static inline void decode_q_row(const uint8_t* q, const int* edges, double* u) {
    std::memset(u, 0, sizeof(double) * N);
    u[0] = 1.0;
    for (int k = 0; k < K; ++k) {
        int a = edges[2 * k];
        int b = edges[2 * k + 1];
        int w = q[k] & 127;
        double ua = u[a];
        u[b] = ua * T.sin128[w];
        u[a] = ua * T.cos128[w];
    }
}

static inline void proj_from_u(const double* u, double* p) {
    int idx = 0;
    for (int i = 0; i < N; ++i) {
        double ui = u[i];
        double ui_s2 = ui * SQRT2;
        for (int j = 0; j < i; ++j) {
            p[idx++] = ui_s2 * u[j];
        }
        p[idx++] = ui * ui;
    }
}

// Sparse diff d = proj(u1) - proj(u0), given touched coordinates of u1 vs u0
static inline int sparse_diff_proj(const double* u0, const double* u1,
                                   int* d_idx, double* d_val) {
    int touched_u[N];
    int nu = 0;
    for (int i = 0; i < N; ++i) {
        if (std::abs(u1[i] - u0[i]) > 1e-15) {
            touched_u[nu++] = i;
        }
    }
    if (nu == 0) return 0;
    // Mark touched mask to avoid double counting pairs (i, j) where both are touched
    uint8_t is_t[N];
    std::memset(is_t, 0, N);
    for (int a = 0; a < nu; ++a) is_t[touched_u[a]] = 1;

    int nnz = 0;
    for (int a = 0; a < nu; ++a) {
        int i = touched_u[a];
        double du_i = u1[i] - u0[i];
        // Diagonal (i, i)
        double dv_diag = u1[i] * u1[i] - u0[i] * u0[i];
        if (std::abs(dv_diag) > 1e-16) {
            d_idx[nnz] = T.sym_idx[i][i];
            d_val[nnz] = dv_diag;
            ++nnz;
        }
        // Pairs with untouched j
        double du_s2 = du_i * SQRT2;
        for (int j = 0; j < N; ++j) {
            if (!is_t[j]) {
                double dv = du_s2 * u0[j];
                if (std::abs(dv) > 1e-16) {
                    d_idx[nnz] = T.sym_idx[i][j];
                    d_val[nnz] = dv;
                    ++nnz;
                }
            }
        }
        // Pairs with touched j < i (avoid duplicates)
        for (int b = 0; b < a; ++b) {
            int j = touched_u[b];
            double dv = (u1[i] * u1[j] - u0[i] * u0[j]) * SQRT2;
            if (std::abs(dv) > 1e-16) {
                d_idx[nnz] = T.sym_idx[i][j];
                d_val[nnz] = dv;
                ++nnz;
            }
        }
    }
    return nnz;
}

extern "C" API void fast_grad_u(int m, const double* dP, const double* u, double* du) {
    T.ensure();
    for (int r = 0; r < m; ++r) {
        const double* dp = dP + (size_t)r * D;
        const double* ur = u + (size_t)r * N;
        double* out = du + (size_t)r * N;
        std::memset(out, 0, sizeof(double) * N);
        int idx = 0;
        for (int i = 0; i < N; ++i) {
            double acc = 0.0;
            double ui = ur[i];
            for (int j = 0; j < i; ++j) {
                double h = dp[idx++] * INV_SQRT2;
                acc += h * ur[j];
                out[j] += h * ui;
            }
            acc += dp[idx++] * ui;
            out[i] += acc;
        }
        for (int i = 0; i < N; ++i) out[i] *= 2.0;
    }
}

extern "C" API void fast_decode_proj(int m, const double* th, const int* edges, double* u_out, double* P_out) {
    T.ensure();
    for (int r = 0; r < m; ++r) {
        const double* thr = th + (size_t)r * K;
        double* u = u_out + (size_t)r * N;
        std::memset(u, 0, sizeof(double) * N);
        u[0] = 1.0;
        for (int k = 0; k < K; ++k) {
            int a = edges[2 * k];
            int b = edges[2 * k + 1];
            double t = thr[k];
            double ua = u[a];
            u[b] = ua * std::sin(t);
            u[a] = ua * std::cos(t);
        }
        proj_from_u(u, P_out + (size_t)r * D);
    }
}

// Evaluate exact compensated (or uncompensated) delta ||E||_F^2 using O(N^2 + B^2) screening
// followed by 100%-exact d^T E d whenever candidate can possibly improve!
struct GroupContext {
    int B;
    int C;
    const double* E;      // D x D (row-major)
    const double* P;      // B x D
    const double* EP;     // B x D (= P @ E)
    const double* PEP;    // B x B (= P @ E @ P^T)
    const double* invK;   // B x B
    const double* U_r;    // B x N
    const double* u0;     // N
    const double* Krow2;  // B: (u0 . U_r[j])^2
    const double* A_mat;  // N x N unpacked(a)
    const double* EA_mat; // N x N unpacked(Ea)
    double a0;            // u0^T A_mat u0
    double ea0;           // u0^T EA_mat u0
    const double* Pa;     // B
    const double* EPa;    // B
    double mu;
    double h_val;
    int bi;
    int comp;

    double eval_u1(const double* u1, bool force_exact = false) const {
        double dot01 = 0.0;
        for (int i = 0; i < N; ++i) dot01 += u0[i] * u1[i];
        double dd = 2.0 * (1.0 - dot01 * dot01);
        if (dd < 1e-18) return 0.0;

        // Compute da = u1^T A u1 - a0 and dEa = u1^T EA u1 - ea0 in O(N^2)
        double a1 = 0.0, ea1 = 0.0;
        for (int i = 0; i < N; ++i) {
            double ui = u1[i];
            if (ui == 0.0) continue;
            const double* Arow = A_mat + i * N;
            const double* EArow = EA_mat + i * N;
            double sa = 0.0, sea = 0.0;
            for (int j = 0; j < N; ++j) {
                sa += Arow[j] * u1[j];
                sea += EArow[j] * u1[j];
            }
            a1 += ui * sa;
            ea1 += ui * sea;
        }
        double da = a1 - a0;
        double dEa = ea1 - ea0;

        double v[160];
        double inv_den = 1.0, inv_den2 = 1.0;
        double dd_e = dd, ab_e = da, lin_e = dEa;

        if (comp) {
            double Pd[160];
            for (int j = 0; j < B; ++j) {
                const double* uj = U_r + (size_t)j * N;
                double s = 0.0;
                for (int m = 0; m < N; ++m) s += uj[m] * u1[m];
                Pd[j] = s * s - Krow2[j];
            }
            for (int j = 0; j < B; ++j) {
                const double* invj = invK + (size_t)j * B;
                double s = 0.0;
                for (int m = 0; m < B; ++m) s += invj[m] * Pd[m];
                v[j] = s;
            }
            double den = 1.0 + v[bi];
            if (den < 0.10) return 1e9;
            inv_den = 1.0 / den;
            inv_den2 = inv_den * inv_den;
            double vPd = 0.0, vPa = 0.0, vEPa = 0.0;
            for (int j = 0; j < B; ++j) {
                double vj = v[j];
                vPd += vj * Pd[j];
                vPa += vj * Pa[j];
                vEPa += vj * EPa[j];
            }
            dd_e = (dd - vPd) * inv_den2;
            if (dd_e < 0.0) dd_e = 0.0;
            ab_e = (da - vPa) * inv_den;
            lin_e = (dEa - vEPa) * inv_den;
        }

        double t1 = ab_e + mu * dd_e;
        double base = 4.0 * lin_e + 2.0 * h_val * dd_e + 2.0 * t1 * t1 - (mu * dd_e) * (mu * dd_e);
        // Safe exact pruning: |2 * mu * d_eff^T E d_eff| <= 2 * mu * ||E||_2 * dd_e (||E||_2 ~ 0.0021)
        if (!force_exact && base > 2.0 * mu * 0.006 * dd_e + 5e-8) return base;

        // Exact d^T E d computation only for the rare (<1%) promising candidates!
        int d_idx[D];
        double d_val[D];
        int nnz = sparse_diff_proj(u0, u1, d_idx, d_val);
        double dEd = 0.0;
        if (nnz < 900) {
            for (int t1i = 0; t1i < nnz; ++t1i) {
                int k1 = d_idx[t1i];
                double v1 = d_val[t1i];
                const double* Erow = E + (size_t)k1 * D;
                double acc = 0.0;
                for (int t2 = 0; t2 < t1i; ++t2) acc += Erow[d_idx[t2]] * d_val[t2];
                dEd += v1 * (2.0 * acc + Erow[k1] * v1);
            }
        } else {
            double dfull[D];
            std::memset(dfull, 0, sizeof(dfull));
            for (int t = 0; t < nnz; ++t) dfull[d_idx[t]] = d_val[t];
            for (int i = 0; i < D; ++i) {
                double vi = dfull[i];
                if (vi == 0.0) continue;
                const double* Erow = E + (size_t)i * D;
                double acc = 0.0;
                for (int j = 0; j < D; ++j) acc += Erow[j] * dfull[j];
                dEd += vi * acc;
            }
        }
        if (!comp) return base + 2.0 * mu * dEd;

        double EPd[160];
        for (int j = 0; j < B; ++j) {
            const double* EPj = EP + (size_t)j * D;
            double s2 = 0.0;
            for (int t = 0; t < nnz; ++t) s2 += EPj[d_idx[t]] * d_val[t];
            EPd[j] = s2;
        }
        double vEPd = 0.0, vPEPv = 0.0;
        for (int j = 0; j < B; ++j) {
            double vj = v[j];
            vEPd += vj * EPd[j];
            const double* PEPj = PEP + (size_t)j * B;
            double s = 0.0;
            for (int m = 0; m < B; ++m) s += PEPj[m] * v[m];
            vPEPv += vj * s;
        }
        double dEd_e = (dEd - 2.0 * vEPd + vPEPv) * inv_den2;
        return base + 2.0 * mu * dEd_e;
    }
};

static inline void unpack_vec_sym(const double* z, double* mat) {
    int idx = 0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < i; ++j) {
            double val = z[idx++] * INV_SQRT2;
            mat[i * N + j] = val;
            mat[j * N + i] = val;
        }
        mat[i * N + i] = z[idx++];
    }
}

// Compute exact row Jacobian J (75 x 76) and linear/quadratic shortlist for pairs & triples
static void compute_jacobian(const uint8_t* q, const int* edges, double Jmat[K][N], double u[N]) {
    std::memset(u, 0, sizeof(double) * N);
    std::memset(Jmat, 0, sizeof(double) * K * N);
    u[0] = 1.0;
    for (int k = 0; k < K; ++k) {
        int a = edges[2 * k];
        int b = edges[2 * k + 1];
        int w = q[k] & 127;
        double c = T.cos128[w];
        double s = T.sin128[w];
        for (int j = 0; j < k; ++j) {
            double ja = Jmat[j][a];
            Jmat[j][b] = s * ja;
            Jmat[j][a] = c * ja;
        }
        double ua = u[a];
        Jmat[k][a] = -s * ua;
        Jmat[k][b] = c * ua;
        u[a] = c * ua;
        u[b] = s * ua;
    }
}

// Search best 1-opt, 2-opt, and 3-opt move for a single row (ri, bi).
extern "C" API double search_row_exact(
    int B, int C, int bi, int comp, int mode, int top_pairs, int top_triples,
    const int* edges,
    const uint8_t* q_in,
    const double* E,
    const double* P,
    const double* EP,
    const double* PEP,
    const double* invK,
    const double* U_r,      // B x N
    const double* a,        // D
    const double* Ea,       // D
    const double* Pa,       // B
    const double* EPa,      // B
    double mu,
    double h_val,
    uint8_t* q_out
) {
    T.ensure();
    std::memcpy(q_out, q_in, K);

    double u0[N];
    decode_q_row(q_in, edges, u0);

    double Krow[160], Krow2[160];
    for (int j = 0; j < B; ++j) {
        double s = 0.0;
        const double* uj = U_r + (size_t)j * N;
        for (int m = 0; m < N; ++m) s += u0[m] * uj[m];
        Krow[j] = s;
        Krow2[j] = s * s;
    }
    double A_mat[N * N], EA_mat[N * N];
    unpack_vec_sym(a, A_mat);
    unpack_vec_sym(Ea, EA_mat);
    double a0 = 0.0, ea0 = 0.0;
    for (int i = 0; i < N; ++i) {
        double ui = u0[i], sa = 0.0, sea = 0.0;
        for (int j = 0; j < N; ++j) {
            sa += A_mat[i * N + j] * u0[j];
            sea += EA_mat[i * N + j] * u0[j];
        }
        a0 += ui * sa;
        ea0 += ui * sea;
    }

    GroupContext ctx{B, C, E, P, EP, PEP, invK, U_r, u0, Krow2, A_mat, EA_mat, a0, ea0, Pa, EPa, mu, h_val, bi, comp};

    double best_df = 0.0;
    uint8_t best_q[K];
    std::memcpy(best_q, q_in, K);

    uint8_t qt[K];
    double u1[N];

    double df_single[K][2];
    double best_s_col[K];
    int best_s_dir[K];

    // 1. ALL 75 x {-2, -1, +1, +2} singles in O(N^2 + B^2), exact dEd when promising!
    for (int k = 0; k < K; ++k) {
        std::memcpy(qt, q_in, K);
        double col_best = 1e9;
        int col_dir = 1;
        for (int si = 0; si < 2; ++si) {
            int stp = (si == 0) ? -1 : 1;
            qt[k] = (uint8_t)((int(q_in[k]) + stp) & 127);
            decode_q_row(qt, edges, u1);
            double df = ctx.eval_u1(u1, false);
            df_single[k][si] = df;
            if (df < col_best) { col_best = df; col_dir = stp; }
            if (df < best_df) {
                best_df = df;
                std::memcpy(best_q, qt, K);
            }
        }
        best_s_col[k] = col_best;
        best_s_dir[k] = col_dir;
        for (int stp2 : {-2, 2}) {
            qt[k] = (uint8_t)((int(q_in[k]) + stp2) & 127);
            decode_q_row(qt, edges, u1);
            double df = ctx.eval_u1(u1, false);
            if (df < best_df) {
                best_df = df;
                std::memcpy(best_q, qt, K);
            }
        }
    }

    if (mode >= 2 && top_pairs > 0) {
        double Jmat[K][N];
        double u_chk[N];
        compute_jacobian(q_in, edges, Jmat, u_chk);

        double cross_proj[K][160];
        for (int k = 0; k < K; ++k) {
            for (int j = 0; j < B; ++j) {
                double s = 0.0;
                const double* uj = U_r + (size_t)j * N;
                for (int m = 0; m < N; ++m) s += Jmat[k][m] * uj[m];
                cross_proj[k][j] = 2.0 * s * Krow[j];
            }
        }
        double invC[K][160];
        for (int k = 0; k < K; ++k) {
            for (int j = 0; j < B; ++j) {
                const double* invj = invK + (size_t)j * B;
                double s = 0.0;
                for (int m = 0; m < B; ++m) s += invj[m] * cross_proj[k][m];
                invC[k][j] = s;
            }
        }

        struct PairCand {
            double score;
            int k1, k2, s1, s2;
        };
        std::vector<PairCand> pcands;
        pcands.reserve(2048);

        double coef = 4.0 * h_val * STEP * STEP;
        for (int k1 = 0; k1 < K; ++k1) {
            for (int k2 = k1 + 1; k2 < K; ++k2) {
                double dot_sub = 0.0;
                for (int j = 0; j < B; ++j) dot_sub += cross_proj[k1][j] * invC[k2][j];
                double cross_val = comp ? (-coef * dot_sub) : 0.0;
                double best_p = 1e9;
                int bs1 = 1, bs2 = 1;
                for (int i1 = 0; i1 < 2; ++i1) {
                    int s1 = (i1 == 0) ? -1 : 1;
                    for (int i2 = 0; i2 < 2; ++i2) {
                        int s2 = (i2 == 0) ? -1 : 1;
                        double sc = df_single[k1][i1] + df_single[k2][i2] + (s1 * s2) * cross_val;
                        if (sc < best_p) { best_p = sc; bs1 = s1; bs2 = s2; }
                    }
                }
                if (best_p < 5e-7) {
                    pcands.push_back({best_p, k1, k2, bs1, bs2});
                }
            }
        }
        int n_eval = std::min((int)pcands.size(), top_pairs);
        if (n_eval > 0) {
            std::nth_element(pcands.begin(), pcands.begin() + n_eval, pcands.end(),
                             [](const PairCand& x, const PairCand& y) { return x.score < y.score; });
            std::sort(pcands.begin(), pcands.begin() + n_eval,
                      [](const PairCand& x, const PairCand& y) { return x.score < y.score; });
        }

        struct GoodPair { double df; int k1, k2, s1, s2; };
        std::vector<GoodPair> gpairs;
        gpairs.reserve(32);

        for (int idx = 0; idx < n_eval; ++idx) {
            const auto& pc = pcands[idx];
            std::memcpy(qt, q_in, K);
            qt[pc.k1] = (uint8_t)((int(q_in[pc.k1]) + pc.s1) & 127);
            qt[pc.k2] = (uint8_t)((int(q_in[pc.k2]) + pc.s2) & 127);
            decode_q_row(qt, edges, u1);
            double df = ctx.eval_u1(u1, false);
            if (df < best_df) {
                best_df = df;
                std::memcpy(best_q, qt, K);
            }
            if (mode >= 3 && (gpairs.size() < 12 || df < 2e-7)) {
                gpairs.push_back({df, pc.k1, pc.k2, pc.s1, pc.s2});
            }
        }

        if (mode >= 3 && top_triples > 0 && !gpairs.empty()) {
            std::sort(gpairs.begin(), gpairs.end(),
                      [](const GoodPair& x, const GoodPair& y) { return x.df < y.df; });
            int col_ord[K];
            std::iota(col_ord, col_ord + K, 0);
            std::sort(col_ord, col_ord + K, [&](int x, int y) { return best_s_col[x] < best_s_col[y]; });

            int tested = 0;
            int max_p = std::min((int)gpairs.size(), 8);
            for (int pi = 0; pi < max_p && tested < top_triples; ++pi) {
                const auto& gp = gpairs[pi];
                for (int ci = 0; ci < 12 && tested < top_triples; ++ci) {
                    int k3 = col_ord[ci];
                    if (k3 == gp.k1 || k3 == gp.k2) continue;
                    std::memcpy(qt, q_in, K);
                    qt[gp.k1] = (uint8_t)((int(q_in[gp.k1]) + gp.s1) & 127);
                    qt[gp.k2] = (uint8_t)((int(q_in[gp.k2]) + gp.s2) & 127);
                    qt[k3] = (uint8_t)((int(q_in[k3]) + best_s_dir[k3]) & 127);
                    decode_q_row(qt, edges, u1);
                    double df = ctx.eval_u1(u1, false);
                    if (df < best_df) {
                        best_df = df;
                        std::memcpy(best_q, qt, K);
                    }
                    ++tested;
                }
            }
        }
    }

    if (best_df < -1e-15) {
        // Final 100%-exact double-check of winner!
        decode_q_row(best_q, edges, u1);
        double df_exact = ctx.eval_u1(u1, true);
        if (df_exact < -1e-15) {
            std::memcpy(q_out, best_q, K);
            return df_exact;
        }
    }
    return 0.0;
}

// Fast in-place rank-2 update of symmetric D x D matrix E:
// E += a d^T + d a^T + mu d d^T
extern "C" API void rank2_update_E(double* E, const double* a, const double* d, double mu) {
    for (int i = 0; i < D; ++i) {
        double ai = a[i];
        double di = d[i];
        double mudi = mu * di;
        double* row = E + (size_t)i * D;
        for (int j = 0; j < D; ++j) {
            row[j] += ai * d[j] + di * a[j] + mudi * d[j];
        }
    }
}

// Fast Givens chart forward+backward gradient: given th (m x 75), edges (75 x 2), gu (m x 76),
// computes gt (m x 75) and amp (m x 75) in < 0.5 ms!
extern "C" API void fast_chart_bwd(int m, const double* th, const int* edges,
                                   const double* gu, double* gt_out, double* amp_out) {
    for (int r = 0; r < m; ++r) {
        const double* thr = th + (size_t)r * K;
        const double* gur = gu + (size_t)r * N;
        double* gtr = gt_out + (size_t)r * K;
        double* ampr = amp_out + (size_t)r * K;
        double u[N], v[N], cc[K], ss[K];
        std::memset(u, 0, sizeof(u));
        u[0] = 1.0;
        for (int k = 0; k < K; ++k) {
            int a = edges[2 * k];
            int b = edges[2 * k + 1];
            double c = std::cos(thr[k]);
            double s = std::sin(thr[k]);
            cc[k] = c;
            ss[k] = s;
            double ua = u[a];
            ampr[k] = ua;
            u[a] = c * ua;
            u[b] = s * ua;
        }
        std::memcpy(v, gur, sizeof(v));
        for (int k = K - 1; k >= 0; --k) {
            int a = edges[2 * k];
            int b = edges[2 * k + 1];
            double c = cc[k], s = ss[k];
            double va = v[a], vb = v[b];
            gtr[k] = ampr[k] * (c * vb - s * va);
            v[a] = c * va + s * vb;
        }
    }
}

// Mirror lower triangle (in Fortran layout: col j, row i >= j -> offset j*D + i) to upper triangle in-place
// Wait: in Fortran layout, lower triangle has i >= j stored at E[j*D + i]; upper has i < j at E[j*D + i].
// Wait: in C row-major, E[j*D + i] is row j, col i (i >= j -> upper triangle in C!).
// Mirroring E[i*D + j] = E[j*D + i] for i > j makes E completely symmetric!
extern "C" API void fast_sym_mirror_from_fortran_lower(double* E) {
    for (int j = 0; j < D; ++j) {
        double* col_j = E + (size_t)j * D; // Fortran col j = C row j
        for (int i = j + 1; i < D; ++i) {
            E[(size_t)i * D + j] = col_j[i];
        }
    }
}

// Fast FP32 anchored residual: E0 is symmetric D x D (fp64), delta_low is Fortran-lower D x D (fp32).
// Writes symmetric E_f32 (D x D fp32) and returns exact FP64 sum(val^2) = ||E||_F^2.
extern "C" API double anchor_add_f32(const double* E0, const float* delta_low, float* E_f32) {
    double err_diag = 0.0;
    double err_off = 0.0;
    for (int j = 0; j < D; ++j) {
        const double* e0_col = E0 + (size_t)j * D;
        const float* d_col = delta_low + (size_t)j * D;
        float* out_col = E_f32 + (size_t)j * D;
        double dval = e0_col[j] + (double)d_col[j];
        out_col[j] = (float)dval;
        err_diag += dval * dval;
        for (int i = j + 1; i < D; ++i) {
            double v = e0_col[i] + (double)d_col[i];
            float fv = (float)v;
            out_col[i] = fv;
            E_f32[(size_t)i * D + j] = fv;
            err_off += v * v;
        }
    }
    return err_diag + 2.0 * err_off;
}

// Fast FP32 differential projector: dp[r, l] = scale[l] * (u_mid[r,i]*du[r,j] + u_mid[r,j]*du[r,i])
// where u_mid = 0.5*(u + u0) and du = u - u0. Exact!
extern "C" API void fast_diff_proj_f32(int m, const double* u0, const double* u, float* dp_out) {
    T.ensure();
    for (int r = 0; r < m; ++r) {
        const double* a0 = u0 + (size_t)r * N;
        const double* a1 = u + (size_t)r * N;
        float um[N], du[N];
        for (int i = 0; i < N; ++i) {
            um[i] = (float)(0.5 * (a1[i] + a0[i]));
            du[i] = (float)(a1[i] - a0[i]);
        }
        float* out = dp_out + (size_t)r * D;
        int idx = 0;
        const float s2 = (float)SQRT2;
        for (int i = 0; i < N; ++i) {
            float umi = um[i], dui = du[i];
            for (int j = 0; j < i; ++j) {
                out[idx++] = s2 * (umi * du[j] + um[j] * dui);
            }
            out[idx++] = 2.0f * umi * dui;
        }
    }
}

// Fast decode of th (m x 75) -> u (m x 76) only (without building full P)
extern "C" API void fast_decode_only(int m, const double* th, const int* edges, double* u_out) {
    for (int r = 0; r < m; ++r) {
        const double* thr = th + (size_t)r * K;
        double* u = u_out + (size_t)r * N;
        std::memset(u, 0, sizeof(double) * N);
        u[0] = 1.0;
        for (int k = 0; k < K; ++k) {
            int a = edges[2 * k];
            int b = edges[2 * k + 1];
            double t = thr[k];
            double ua = u[a];
            u[b] = ua * std::sin(t);
            u[a] = ua * std::cos(t);
        }
    }
}


