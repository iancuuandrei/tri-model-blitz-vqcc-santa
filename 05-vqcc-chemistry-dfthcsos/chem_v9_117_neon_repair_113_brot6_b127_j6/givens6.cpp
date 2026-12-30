// SPDX-License-Identifier: Apache-2.0
// Clean-room Givens tree discrete optimizer & fast 6-bit tree-loss evaluator.
#include <algorithm>
#include <cmath>
#include <cstdint>

constexpr int N_ORB = 76;
constexpr double PI = 3.14159265358979323846;

struct Vec {
    double a[N_ORB];
};

static inline double dot(const Vec &x, const Vec &y) {
    double d = 0.0;
    for (int k = 0; k < N_ORB; ++k) d += x.a[k] * y.a[k];
    return d;
}

static inline void combine(Vec &v, const Vec &x, const Vec &y, double a, double b) {
    for (int k = 0; k < N_ORB; ++k) v.a[k] = x.a[k] * a + y.a[k] * b;
}

static inline void add_scaled(Vec &v, const Vec &x, const Vec &y, double a, double b) {
    for (int k = 0; k < N_ORB; ++k) v.a[k] += x.a[k] * a + y.a[k] * b;
}

// Exact coordinate-wise discrete optimization over all 2^bits angle words per Givens edge.
// Maximizes |v^T A v| (absolute != 0) or v^T A v + linear^T v (absolute == 0).
extern "C" __declspec(dllexport) int optimize(
    int bits,
    int sweeps,
    int absolute,
    const int *e,
    const Vec *A,
    const Vec *linear,
    const Vec *target,
    int *w,
    Vec *out) {
    double c[128], s[128], d[N_ORB];
    const int L = 1 << bits;
    int edits = 0;
    for (int j = 0; j < L; ++j) {
        c[j] = std::cos(2.0 * PI * j / L);
        s[j] = std::sin(2.0 * PI * j / L);
    }
    if (target) {
        std::copy(target->a, target->a + N_ORB, d);
        for (int i = N_ORB - 2; i >= 0; --i) {
            const int p = e[2 * i], q = e[2 * i + 1];
            const int t = static_cast<int>(std::llround(std::atan2(d[q], d[p]) * L / (2.0 * PI))) & (L / 2 - 1);
            w[i] = t;
            d[p] = d[p] * c[t] + d[q] * s[t];
        }
    }
    Vec V[2 * N_ORB], M[2 * N_ORB];
    int left[N_ORB], right[N_ORB], ix[N_ORB];
    for (int i = 0; i < N_ORB; ++i) {
        V[i] = Vec{};
        V[i].a[i] = 1.0;
        if (A) M[i] = A[i];
    }
    for (int sw = 0; sw <= sweeps; ++sw) {
        for (int k = 0; k < N_ORB; ++k) ix[k] = k;
        for (int i = N_ORB - 2; i >= 0; --i) {
            const int p = e[2 * i], q = e[2 * i + 1];
            const int x = left[i] = ix[p];
            const int y = right[i] = ix[q];
            const int t = w[i];
            ix[p] = N_ORB + i;
            combine(V[N_ORB + i], V[x], V[y], c[t], s[t]);
            if (A) combine(M[N_ORB + i], M[x], M[y], c[t], s[t]);
        }
        Vec &v = V[N_ORB];
        Vec &r = M[N_ORB];
        if (sw == sweeps) break;
        double f = dot(v, r) + (linear ? dot(v, *linear) : 0.0);
        int delta = 0;
        d[0] = 1.0;
        for (int i = 0; i < N_ORB - 1; ++i) {
            const int p = e[2 * i], q = e[2 * i + 1];
            const int x = left[i], y = right[i], t = w[i];
            int best = t;
            const double h = d[p];
            if (std::fabs(h) > 1e-14) {
                const double a = dot(V[x], M[x]);
                const double b = 2.0 * dot(V[x], M[y]);
                const double g = dot(V[y], M[y]);
                const double l = 2.0 * dot(V[x], r) + (linear ? dot(V[x], *linear) : 0.0);
                const double m = 2.0 * dot(V[y], r) + (linear ? dot(V[y], *linear) : 0.0);
                double val = f;
                for (int j = 0; j < L; ++j) {
                    const double dx = h * (c[j] - c[t]);
                    const double dy = h * (s[j] - s[t]);
                    const double z = f + dx * (l + a * dx + b * dy) + dy * (m + g * dy);
                    if ((absolute ? std::fabs(z) : z) > (absolute ? std::fabs(val) : val) + 1e-15 * std::fabs(f)) {
                        val = z;
                        best = j;
                    }
                }
                if (best != t) {
                    const double dx = h * (c[best] - c[t]);
                    const double dy = h * (s[best] - s[t]);
                    add_scaled(v, V[x], V[y], dx, dy);
                    add_scaled(r, M[x], M[y], dx, dy);
                    w[i] = best;
                    f = val;
                    ++delta;
                }
            }
            d[p] = h * c[best];
            d[q] = h * s[best];
        }
        edits += delta;
        if (!delta) break;
    }
    *out = V[N_ORB];
    return edits;
}

// Fast exact weighted projector quantization loss for a batch of M unit vectors on tree e.
// Computes sum_m weights[m] * (1 - (u_m . v_m)^2) where v_m is bottom-up quantized on (e, bits).
extern "C" __declspec(dllexport) double eval_tree_loss(
    int bits,
    int M,
    const int *e,
    const double *U,
    const double *weights) {
    double c[128], s[128];
    const int L = 1 << bits;
    const int half = L / 2;
    const double scale = static_cast<double>(L) / (2.0 * PI);
    for (int j = 0; j < L; ++j) {
        c[j] = std::cos(2.0 * PI * j / L);
        s[j] = std::sin(2.0 * PI * j / L);
    }
    double total = 0.0;
    double x[N_ORB], v[N_ORB];
    int q[N_ORB - 1];
    for (int m = 0; m < M; ++m) {
        const double wm = weights[m];
        if (wm <= 0.0) continue;
        const double *um = U + m * N_ORB;
        for (int k = 0; k < N_ORB; ++k) x[k] = um[k];
        for (int i = N_ORB - 2; i >= 0; --i) {
            const int p = e[2 * i], ch = e[2 * i + 1];
            const int t = static_cast<int>(std::llround(std::atan2(x[ch], x[p]) * scale)) & (half - 1);
            q[i] = t;
            x[p] = x[p] * c[t] + x[ch] * s[t];
        }
        for (int k = 0; k < N_ORB; ++k) v[k] = 0.0;
        v[0] = 1.0;
        for (int i = 0; i < N_ORB - 1; ++i) {
            const int p = e[2 * i], ch = e[2 * i + 1];
            const int t = q[i];
            const double vp = v[p];
            v[ch] = vp * s[t];
            v[p] = vp * c[t];
        }
        double ip = 0.0;
        for (int k = 0; k < N_ORB; ++k) ip += um[k] * v[k];
        double d = 1.0 - ip * ip;
        if (d < 0.0) d = 0.0;
        total += wm * d;
    }
    return total;
}

// Fast exact tree loss WITH 1-sweep coordinate refinement per vector (captures post-quantization freedom).
extern "C" __declspec(dllexport) double eval_tree_loss_refined(
    int bits,
    int M,
    int sweeps,
    const int *e,
    const double *U,
    const double *weights) {
    double c[128], s[128];
    const int L = 1 << bits;
    const int half = L / 2;
    const double scale = static_cast<double>(L) / (2.0 * PI);
    for (int j = 0; j < L; ++j) {
        c[j] = std::cos(2.0 * PI * j / L);
        s[j] = std::sin(2.0 * PI * j / L);
    }
    double total = 0.0;
    double x[N_ORB], d[N_ORB];
    int q[N_ORB - 1], left[N_ORB], right[N_ORB], ix[N_ORB];
    double dotV[2 * N_ORB];
    for (int m = 0; m < M; ++m) {
        const double wm = weights[m];
        if (wm <= 0.0) continue;
        const double *um = U + m * N_ORB;
        for (int k = 0; k < N_ORB; ++k) x[k] = um[k];
        for (int i = N_ORB - 2; i >= 0; --i) {
            const int p = e[2 * i], ch = e[2 * i + 1];
            const int t = static_cast<int>(std::llround(std::atan2(x[ch], x[p]) * scale)) & (half - 1);
            q[i] = t;
            x[p] = x[p] * c[t] + x[ch] * s[t];
        }
        // Maximize |u . v| = |sum_k u_k v_k| via subtree dot products! O(N * L) per sweep!
        for (int sw = 0; sw < sweeps; ++sw) {
            for (int k = 0; k < N_ORB; ++k) {
                ix[k] = k;
                dotV[k] = um[k];
            }
            for (int i = N_ORB - 2; i >= 0; --i) {
                const int p = e[2 * i], ch = e[2 * i + 1];
                const int lx = left[i] = ix[p];
                const int rx = right[i] = ix[ch];
                const int t = q[i];
                ix[p] = N_ORB + i;
                dotV[N_ORB + i] = dotV[lx] * c[t] + dotV[rx] * s[t];
            }
            double cur = dotV[N_ORB];
            int delta = 0;
            d[0] = 1.0;
            for (int i = 0; i < N_ORB - 1; ++i) {
                const int p = e[2 * i], ch = e[2 * i + 1];
                const int lx = left[i], rx = right[i], t = q[i];
                const double h = d[p];
                int best = t;
                if (std::fabs(h) > 1e-14) {
                    const double base = cur - h * (dotV[lx] * c[t] + dotV[rx] * s[t]);
                    double best_abs = std::fabs(cur);
                    double best_val = cur;
                    for (int j = 0; j < L; ++j) {
                        const double val = base + h * (dotV[lx] * c[j] + dotV[rx] * s[j]);
                        const double av = std::fabs(val);
                        if (av > best_abs + 1e-15) {
                            best_abs = av;
                            best_val = val;
                            best = j;
                        }
                    }
                    if (best != t) {
                        q[i] = best;
                        cur = best_val;
                        ++delta;
                    }
                }
                d[p] = h * c[best];
                d[ch] = h * s[best];
            }
            if (!delta) break;
        }
        // Final inner product
        for (int k = 0; k < N_ORB; ++k) {
            ix[k] = k;
            dotV[k] = um[k];
        }
        for (int i = N_ORB - 2; i >= 0; --i) {
            const int p = e[2 * i], ch = e[2 * i + 1];
            const int lx = ix[p], rx = ix[ch], t = q[i];
            ix[p] = N_ORB + i;
            dotV[N_ORB + i] = dotV[lx] * c[t] + dotV[rx] * s[t];
        }
        const double ip = dotV[N_ORB];
        double diff = 1.0 - ip * ip;
        if (diff < 0.0) diff = 0.0;
        total += wm * diff;
    }
    return total;
}

// Snap a batch of M vectors to (e, bits) with optimal |u . v| coordinate refinement (O(N*L) per vector!).
extern "C" __declspec(dllexport) void snap_refined(
    int bits,
    int M,
    int sweeps,
    const int *e,
    const double *U,
    int *Q_out,
    double *V_out) {
    double c[128], s[128];
    const int L = 1 << bits;
    const int half = L / 2;
    const double scale = static_cast<double>(L) / (2.0 * PI);
    for (int j = 0; j < L; ++j) {
        c[j] = std::cos(2.0 * PI * j / L);
        s[j] = std::sin(2.0 * PI * j / L);
    }
    double x[N_ORB], d[N_ORB];
    int left[N_ORB], right[N_ORB], ix[N_ORB];
    double dotV[2 * N_ORB];
    for (int m = 0; m < M; ++m) {
        const double *um = U + m * N_ORB;
        int *q = Q_out + m * (N_ORB - 1);
        for (int k = 0; k < N_ORB; ++k) x[k] = um[k];
        for (int i = N_ORB - 2; i >= 0; --i) {
            const int p = e[2 * i], ch = e[2 * i + 1];
            const int t = static_cast<int>(std::llround(std::atan2(x[ch], x[p]) * scale)) & (half - 1);
            q[i] = t;
            x[p] = x[p] * c[t] + x[ch] * s[t];
        }
        for (int sw = 0; sw < sweeps; ++sw) {
            for (int k = 0; k < N_ORB; ++k) {
                ix[k] = k;
                dotV[k] = um[k];
            }
            for (int i = N_ORB - 2; i >= 0; --i) {
                const int p = e[2 * i], ch = e[2 * i + 1];
                const int lx = left[i] = ix[p];
                const int rx = right[i] = ix[ch];
                const int t = q[i];
                ix[p] = N_ORB + i;
                dotV[N_ORB + i] = dotV[lx] * c[t] + dotV[rx] * s[t];
            }
            double cur = dotV[N_ORB];
            int delta = 0;
            d[0] = 1.0;
            for (int i = 0; i < N_ORB - 1; ++i) {
                const int p = e[2 * i], ch = e[2 * i + 1];
                const int lx = left[i], rx = right[i], t = q[i];
                const double h = d[p];
                int best = t;
                if (std::fabs(h) > 1e-14) {
                    const double base = cur - h * (dotV[lx] * c[t] + dotV[rx] * s[t]);
                    double best_abs = std::fabs(cur);
                    double best_val = cur;
                    for (int j = 0; j < L; ++j) {
                        const double val = base + h * (dotV[lx] * c[j] + dotV[rx] * s[j]);
                        const double av = std::fabs(val);
                        if (av > best_abs + 1e-15) {
                            best_abs = av;
                            best_val = val;
                            best = j;
                        }
                    }
                    if (best != t) {
                        q[i] = best;
                        cur = best_val;
                        ++delta;
                    }
                }
                d[p] = h * c[best];
                d[ch] = h * s[best];
            }
            if (!delta) break;
        }
        if (V_out) {
            double *vo = V_out + m * N_ORB;
            for (int k = 0; k < N_ORB; ++k) vo[k] = 0.0;
            vo[0] = 1.0;
            for (int i = 0; i < N_ORB - 1; ++i) {
                const int p = e[2 * i], ch = e[2 * i + 1];
                const int t = q[i];
                const double vp = vo[p];
                vo[ch] = vp * s[t];
                vo[p] = vp * c[t];
            }
        }
    }
}
