// SPDX-License-Identifier: Apache-2.0
// Exact pi-gauge & relation-preserving one-body simulated annealer for DFTHC76.
// Preserves every word's exact pi-gauge chart (p_gauge = bit6 ^ bit5, so bit6==bit5
// in signed chart or opposite in shifted chart) AND an arbitrary list of GF(2)
// linear relations on delta_k = w[k] ^ w[k-1] (bits 0..6 across the 5 words).
//
// Usage: pi_onebody_sa <dir> [--sweeps 4000] [--t0 5e-6] [--t1 1e-10] [--seed 1]
// Files in <dir>:
//   H.f64 (76*76), lam.f64 (76), vec.f64 (76*76), tree.i64 (75*2),
//   words_u8.bin (76*75 uint8, unsigned 0..127 words),
//   rels.i64 (1 + 2*R int64: R, then for each relation (slot k in 0..14, mask35 in 0..(1<<35)-1)
//             encoding the GF(2) parity of (delta_k bits 0..34) & mask35, which must stay constant
//             per row OR equal to rel_rhs[r * 76 + j]!).
//   rel_rhs.u8 (R * 76 uint8: required parity bit (0 or 1) for each relation r and row j).
//   fixed_p.u8 (76 * 75 uint8: required p_gauge = (w>>6) ^ ((w>>5)&1) for each (j, col)).
// Output:
//   words_best_u8.bin (76*75 uint8) + JSON summary on stdout.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int N = 76, M = 75, SLOTS = 15, J = 5;

template <class T> std::vector<T> load(const std::string &path, size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::vector<T> v(n);
    f.read(reinterpret_cast<char *>(v.data()), (std::streamsize)(n * sizeof(T)));
    if ((size_t)f.gcount() != n * sizeof(T)) throw std::runtime_error("short file " + path);
    return v;
}

template <class T> void save(const std::string &path, const std::vector<T> &v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(v.data()), (std::streamsize)(v.size() * sizeof(T)));
}

struct Tree {
    int p[M], c[M];
    double cs[128], sn[128];
    void init_tables() {
        for (int u = 0; u < 128; u++) {
            int s = (u >= 64) ? (u - 128) : u;
            double th = M_PI * (double)s / 64.0;
            cs[u] = std::cos(th);
            sn[u] = std::sin(th);
        }
    }
};

inline void decode(const Tree &t, const uint8_t *w, double *q) {
    for (int i = 0; i < N; i++) q[i] = 0.0;
    q[0] = 1.0;
    for (int i = 0; i < M; i++) {
        double co = t.cs[w[i]], si = t.sn[w[i]];
        double vp = q[t.p[i]], vc = q[t.c[i]];
        q[t.p[i]] = co * vp - si * vc;
        q[t.c[i]] = si * vp + co * vc;
    }
}

// Convert unsigned 7-bit word u in [0..127] with p_gauge = (u>>6)^((u>>5)&1)
// to linear chart:
//   if p==0: u in {0..31} -> 0..31, {96..127} -> -32..-1  (interval [-32, 31])
//   if p==1: u in {32..95} -> 32..95                      (interval [32, 95])
inline int to_lin(uint8_t u, uint8_t p) {
    if (p == 0) return (u >= 96) ? ((int)u - 128) : (int)u;
    return (int)u;
}
inline bool from_lin(int lin, uint8_t p, uint8_t &out_u) {
    if (p == 0) {
        if (lin < -32 || lin > 31) return false;
        out_u = (uint8_t)(lin & 127);
        return true;
    } else {
        if (lin < 32 || lin > 95) return false;
        out_u = (uint8_t)lin;
        return true;
    }
}

struct Rel {
    int slot;
    uint64_t mask35; // bits 7*s + b for s in 0..4, b in 0..6
};

inline uint64_t pack_delta(const uint8_t *w, int k) {
    uint64_t d = 0;
    for (int s = 0; s < J; s++) {
        uint8_t v = w[k * J + s] ^ (k > 0 ? w[(k - 1) * J + s] : 0);
        d |= (uint64_t)(v & 127) << (7 * s);
    }
    return d;
}

struct RelChecker {
    std::vector<Rel> rels;
    std::vector<uint8_t> rhs; // rels.size() * N
    std::vector<int> by_slot[SLOTS]; // relation indices touching slot k (via delta_k or delta_{k+1})

    void init(const std::vector<int64_t> &raw, const std::vector<uint8_t> &rhs_) {
        int R = (int)raw[0];
        rels.resize(R);
        rhs = rhs_;
        for (int r = 0; r < R; r++) {
            rels[r].slot = (int)raw[1 + 2 * r];
            rels[r].mask35 = (uint64_t)raw[1 + 2 * r + 1];
            int k = rels[r].slot;
            by_slot[k].push_back(r);
            if (k > 0) by_slot[k - 1].push_back(r);
        }
        for (int k = 0; k < SLOTS; k++) {
            std::sort(by_slot[k].begin(), by_slot[k].end());
            by_slot[k].erase(std::unique(by_slot[k].begin(), by_slot[k].end()), by_slot[k].end());
        }
    }

    inline bool check_slot(int j, const uint8_t *w, int k) const {
        for (int r : by_slot[k]) {
            uint64_t d = pack_delta(w, rels[r].slot);
            if ((__builtin_parityll(d & rels[r].mask35)) != rhs[r * N + j]) return false;
        }
        return true;
    }

    inline bool check_all(int j, const uint8_t *w) const {
        for (size_t r = 0; r < rels.size(); r++) {
            uint64_t d = pack_delta(w, rels[r].slot);
            if ((__builtin_parityll(d & rels[r].mask35)) != rhs[r * N + j]) return false;
        }
        return true;
    }
};

struct State {
    const Tree &t;
    std::vector<double> H, lam, V, E, Q;
    std::vector<uint8_t> w;
    double F = 0.0;

    State(const Tree &t_, std::vector<double> H_, std::vector<double> lam_,
          std::vector<double> V_, std::vector<uint8_t> w_)
        : t(t_), H(std::move(H_)), lam(std::move(lam_)), V(std::move(V_)),
          E(N * N), Q(N * N), w(std::move(w_)) { rebuild(); }

    void rebuild() {
        for (int j = 0; j < N; j++) decode(t, &w[j * M], &Q[j * N]);
        for (int a = 0; a < N; a++) {
            for (int b = 0; b < N; b++) {
                double s = -H[a * N + b];
                for (int j = 0; j < N; j++) s += lam[j] * Q[j * N + a] * Q[j * N + b];
                E[a * N + b] = s;
            }
        }
        F = 0.0;
        for (double x : E) F += x * x;
    }

    double margin(int j, const double *q) const {
        double own = 0.0, other = 0.0;
        for (int k = 0; k < N; k++) {
            double o = 0.0;
            const double *v = &V[k * N];
            for (int a = 0; a < N; a++) o += v[a] * q[a];
            o = std::fabs(o);
            if (k == j) own = o;
            else if (o > other) other = o;
        }
        return own - other;
    }

    double quad(const double *q) const {
        double s = 0.0;
        for (int a = 0; a < N; a++) {
            double r = 0.0;
            const double *Ea = &E[a * N];
            for (int b = 0; b < N; b++) r += Ea[b] * q[b];
            s += q[a] * r;
        }
        return s;
    }

    double gain(int j, const double *qn) const {
        const double *q = &Q[j * N];
        double dot = 0.0;
        for (int a = 0; a < N; a++) dot += q[a] * qn[a];
        return 2.0 * lam[j] * (quad(qn) - quad(q)) + lam[j] * lam[j] * (2.0 - 2.0 * dot * dot);
    }

    void take(int j, const double *qn, const uint8_t *wn, double g) {
        double *q = &Q[j * N];
        for (int a = 0; a < N; a++)
            for (int b = 0; b < N; b++) E[a * N + b] += lam[j] * (qn[a] * qn[b] - q[a] * q[b]);
        std::memcpy(q, qn, sizeof(double) * N);
        std::memcpy(&w[j * M], wn, M);
        F += g;
    }
};

// Precompute bit-0 chains (contiguous runs of slots linked by b0 delta relations).
struct Chain {
    int word_s; // 0..4
    std::vector<int> slots;
};

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 2) {
            fprintf(stderr, "usage: pi_onebody_sa <dir> [--sweeps 4000] [--t0 5e-6] [--t1 1e-10] [--seed 1]\n");
            return 2;
        }
        std::string dir = argv[1];
        long sweeps = 4000;
        double t0 = 5e-6, t1 = 1e-10;
        uint64_t seed = 1;
        for (int i = 2; i + 1 < argc; i += 2) {
            std::string k = argv[i];
            const char *v = argv[i + 1];
            if (k == "--sweeps") sweeps = atol(v);
            else if (k == "--t0") t0 = atof(v);
            else if (k == "--t1") t1 = atof(v);
            else if (k == "--seed") seed = strtoull(v, nullptr, 10);
            else throw std::runtime_error("unknown option " + k);
        }

        auto H = load<double>(dir + "/H.f64", N * N);
        auto lam = load<double>(dir + "/lam.f64", N);
        auto vec = load<double>(dir + "/vec.f64", N * N);
        auto tr = load<int64_t>(dir + "/tree.i64", M * 2);
        auto w = load<uint8_t>(dir + "/words_u8.bin", N * M);
        auto fixed_p = load<uint8_t>(dir + "/fixed_p.u8", N * M);

        // Load rels
        std::ifstream rf(dir + "/rels.i64", std::ios::binary | std::ios::ate);
        if (!rf) throw std::runtime_error("cannot read rels.i64");
        size_t rn = (size_t)rf.tellg() / sizeof(int64_t);
        auto rels_raw = load<int64_t>(dir + "/rels.i64", rn);
        int R = (int)rels_raw[0];
        auto rel_rhs = load<uint8_t>(dir + "/rel_rhs.u8", (size_t)R * N);

        RelChecker rc;
        rc.init(rels_raw, rel_rhs);

        // Check start state satisfies all relations and p_gauge
        int broken = 0;
        for (int j = 0; j < N; j++) {
            for (int c = 0; c < M; c++) {
                uint8_t u = w[j * M + c];
                uint8_t p = (uint8_t)((u >> 6) ^ ((u >> 5) & 1));
                if (p != fixed_p[j * M + c]) broken++;
            }
            if (!rc.check_all(j, &w[j * M])) broken++;
        }
        if (broken) {
            fprintf(stderr, "ERROR: start violates %d constraints!\n", broken);
            return 1;
        }

        // Build per-slot allowed single-word step sizes (1, 2, 4, 8) and b0 chains
        // Detect which slots have b0 relations (mask == 1<<(7*s))
        bool b0_linked[SLOTS][J]{};
        for (const auto &r : rc.rels) {
            for (int s = 0; s < J; s++) {
                if (r.mask35 == (1ULL << (7 * s))) b0_linked[r.slot][s] = true;
            }
        }
        std::vector<Chain> chains;
        for (int s = 0; s < J; s++) {
            int k = 0;
            while (k < SLOTS) {
                int end = k;
                while (end + 1 < SLOTS && b0_linked[end + 1][s]) end++;
                Chain ch;
                ch.word_s = s;
                for (int t = k; t <= end; t++) ch.slots.push_back(t);
                chains.push_back(std::move(ch));
                k = end + 1;
            }
        }

        // Also build single-word step_min[col]: minimum power-of-2 step (1, 2, 4, 8)
        // that cannot touch any bit constrained by rc.by_slot[k]
        int single_step[M];
        for (int k = 0; k < SLOTS; k++) {
            for (int s = 0; s < J; s++) {
                int max_bit = -1;
                for (int r : rc.by_slot[k]) {
                    uint64_t sub = (rc.rels[r].mask35 >> (7 * s)) & 127ULL;
                    if (sub) max_bit = std::max(max_bit, 31 - __builtin_clz((unsigned)sub));
                }
                single_step[k * J + s] = (max_bit < 0) ? 1 : (1 << (max_bit + 1));
            }
        }

        Tree tree;
        for (int i = 0; i < M; i++) tree.p[i] = (int)tr[2 * i], tree.c[i] = (int)tr[2 * i + 1];
        tree.init_tables();

        State st(tree, H, lam, vec, w);
        const double F0 = st.F;
        std::vector<uint8_t> best = st.w;
        double bestF = st.F;

        int bad_dom = 0;
        for (int j = 0; j < N; j++) bad_dom += (st.margin(j, &st.Q[j * N]) <= 1e-9);
        fprintf(stderr, "start e1=%.4f mHa, rels=%d, chains=%zu, non-dom=%d\n",
                1e3 * std::sqrt(std::max(0.0, F0)), R, chains.size(), bad_dom);

        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        uint8_t wn[M];
        double qn[N];
        long proposed = 0, accepted = 0;

        auto try_step = [&](int j, int col, int delta) -> bool {
            uint8_t p = fixed_p[j * M + col];
            int lin = to_lin(wn[col], p) + delta;
            uint8_t nu;
            if (!from_lin(lin, p, nu)) return false;
            wn[col] = nu;
            return true;
        };

        for (long sw = 0; sw < sweeps; sw++) {
            double T = t0 * std::pow(t1 / t0, (double)sw / (double)std::max(1L, sweeps - 1));
            for (int it = 0; it < N * M; it++) {
                int j = (int)(rng() % N);
                std::memcpy(wn, &st.w[j * M], M);
                double u_kind = U(rng);
                bool ok = true;

                if (u_kind < 0.35) {
                    // Move type 1: single-word safe step (±single_step or ±(single_step*2))
                    int c = (int)(rng() % M);
                    int step = single_step[c];
                    if (step > 32) continue;
                    int d = (rng() & 1) ? step : -step;
                    if (!try_step(j, c, d)) continue;
                    if (!rc.check_slot(j, wn, c / J)) continue;
                } else if (u_kind < 0.65) {
                    // Move type 2: same-slot pair move (±2, ±2) or (±4, ±4) on two words in slot k
                    int k = (int)(rng() % SLOTS);
                    int s1 = (int)(rng() % J);
                    int s2 = (s1 + 1 + (int)(rng() % (J - 1))) % J;
                    int mag = (rng() & 1) ? 2 : 4;
                    int d1 = (rng() & 1) ? mag : -mag;
                    int d2 = (rng() & 1) ? mag : -mag;
                    if (!try_step(j, k * J + s1, d1) || !try_step(j, k * J + s2, d2)) continue;
                    if (!rc.check_slot(j, wn, k)) continue;
                } else if (u_kind < 0.85) {
                    // Move type 3: two-word independent safe pair move anywhere in row j
                    int c1 = (int)(rng() % M);
                    int c2 = (int)(rng() % M);
                    if (c1 == c2) continue;
                    int st1 = single_step[c1], st2 = single_step[c2];
                    if (st1 > 32 || st2 > 32) continue;
                    int d1 = (rng() & 1) ? st1 : -st1;
                    int d2 = (rng() & 1) ? st2 : -st2;
                    if (!try_step(j, c1, d1) || !try_step(j, c2, d2)) continue;
                    if (!rc.check_slot(j, wn, c1 / J) || !rc.check_slot(j, wn, c2 / J)) continue;
                } else {
                    // Move type 4: b0-chain move (±1 on every slot in a chain, optionally on 2 chains to fix b1/b2!)
                    const auto &ch1 = chains[rng() % chains.size()];
                    int mag = 1;
                    for (int sl : ch1.slots) {
                        int d = (rng() & 1) ? mag : -mag;
                        if (!try_step(j, sl * J + ch1.word_s, d)) { ok = false; break; }
                    }
                    if (!ok) continue;
                    if (U(rng) < 0.5) {
                        // Optional compensating ±2 on another word in each touched slot if a b1/b2 broke
                        for (int sl : ch1.slots) {
                            if (!rc.check_slot(j, wn, sl)) {
                                // Try flipping one other word by ±2 or ±4
                                int s2 = (ch1.word_s + 1 + (int)(rng() % (J - 1))) % J;
                                int d2 = (rng() & 1) ? 2 : -2;
                                if (!try_step(j, sl * J + s2, d2)) { ok = false; break; }
                            }
                        }
                        if (!ok) continue;
                    }
                    if (!rc.check_all(j, wn)) continue;
                }

                proposed++;
                decode(tree, wn, qn);
                double mn = st.margin(j, qn);
                if (mn <= 1e-9 && mn <= st.margin(j, &st.Q[j * N])) continue;
                double g = st.gain(j, qn);
                if (g <= 0.0 || U(rng) < std::exp(-g / T)) {
                    st.take(j, qn, wn, g);
                    accepted++;
                    if (st.F < bestF) {
                        bestF = st.F;
                        best = st.w;
                    }
                }
            }
            if ((sw + 1) % 64 == 0) st.rebuild();
            if ((sw + 1) % std::max(1L, sweeps / 10) == 0) {
                fprintf(stderr, "  sweep %ld/%ld: T=%.2e e1=%.4f (best=%.4f mHa) acc=%ld/%ld\n",
                        sw + 1, sweeps, T, 1e3 * std::sqrt(std::max(0.0, st.F)),
                        1e3 * std::sqrt(std::max(0.0, bestF)), accepted, proposed);
            }
        }

        State fin(tree, H, lam, vec, best);
        // Final strict verification of all relations
        for (int j = 0; j < N; j++) {
            if (!rc.check_all(j, &best[j * M])) throw std::runtime_error("final relation violation!");
            for (int c = 0; c < M; c++) {
                uint8_t u = best[j * M + c];
                if (((u >> 6) ^ ((u >> 5) & 1)) != fixed_p[j * M + c])
                    throw std::runtime_error("final p_gauge violation!");
            }
        }
        save(dir + "/words_best_u8.bin", best);
        printf("{\"error_1_start\": %.9f, \"error_1_best\": %.9f, \"sweeps\": %ld, \"proposed\": %ld, \"accepted\": %ld}\n",
               std::sqrt(std::max(0.0, F0)), std::sqrt(std::max(0.0, fin.F)), sweeps, proposed, accepted);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "pi_onebody_sa: %s\n", e.what());
        return 1;
    }
}
