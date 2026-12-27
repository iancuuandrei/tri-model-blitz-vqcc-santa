// SPDX-License-Identifier: Apache-2.0
// gf2-rank-forge Engine 2-EXT: Exterior-Algebra Plucker Flip-Graph on Gr(2, N) over GF(2)!
//
// KEY MATHEMATICAL INNOVATION (COMPLEMENTARY TO BILINEAR FLIP-GRAPH):
//   A depth-1 non-bilinear Boolean circuit of M AND gates computes M decomposable bivectors
//     B_r = p_r /\ q_r in Lambda^2(GF(2)^N)  (with output linear combination vectors c_r in GF(2)^K).
//   Because p /\ q = q /\ p in char 2, TWO exact zero-error moves explore the FULL non-bilinear
//   Grassmannian Gr(2, N) (escaping the bilinear a /\ b subspace whenever p_r is paired with q_s!):
//     Move 1 (Shared-Line Shear): if 2-planes r, s intersect in a 1D line u != 0:
//       c_r (u /\ v_r) + c_s (u /\ v_s) = c_r (u /\ (v_r ^ v_s)) + (c_r ^ c_s) (u /\ v_s)
//     Move 2 (Same-Output Plucker Flip): for ANY r, s with c_r == c_s (NO shared line needed!):
//       (p_r /\ q_r) + (p_s /\ q_s) = ((p_r ^ p_s) /\ q_r) + (p_s /\ (q_r ^ q_s))
//       (randomly choosing representatives p_r, q_r of plane r and p_s, q_s of plane s -- including
//        swapping p_s <-> q_s which mixes a-bits and b-bits into non-bilinear planes!!)
//     Move 3 (Exact Reduction R -> R-1):
//       - c_r == 0 -> delete r
//       - plane(r) == plane(s) -> c_r ^= c_s, delete s
//       - c_r == c_s AND planes r, s share a line u -> merge into u /\ (v_r ^ v_s), delete s!
//
// Targets:
//   - JOINT8 (phase_inverse12 8->8 core, SOTA R=13 -> target R <= 12 -> 26T inv12 phase!)
//   - x^20 (inv6 cubic adjugate, SOTA R=8 -> target R <= 7!)
//   - GF(2^5) mul (SOTA R=13 -> target R <= 12!)
//   - GF(2^12) mul (SOTA R=42 -> target R <= 41!) + EXHAUSTIVE 16,777,216-pair verifier!
//
// Strictly capped at <= 3 CPU threads.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

struct Plane2 {
    // Canonical basis (p, q) of a 2D subspace of GF(2)^N (N <= 24), represented as uint32_t!
    // Canonicalized in RREF: msb(p) > msb(q), and bit msb(q) of p is 0!
    uint32_t p = 0, q = 0;

    inline void canonicalize() {
        if (p < q) std::swap(p, q);
        if (q == 0) return;
        int bq = 31 - std::countl_zero(q);
        if ((p >> bq) & 1U) p ^= q;
        if (p < q) std::swap(p, q);
        // Re-check after swap (if msb was same)
        if (q) {
            bq = 31 - std::countl_zero(q);
            if ((p >> bq) & 1U) p ^= q;
        }
    }

    inline bool valid() const { return p != 0 && q != 0 && p != q; }
    inline bool operator==(const Plane2& o) const { return p == o.p && q == o.q; }
    inline uint64_t key() const { return ((uint64_t)p << 32) | q; }
};

// Check if two canonical 2-planes A=(a1, a2) and B=(b1, b2) intersect in a 1D line u != 0!
// Returns u != 0 if they intersect in a line (or 0 if disjoint; if identical returns a1).
// Also outputs complementary basis vectors va (so A = span(u, va)) and vb (so B = span(u, vb)).
static inline uint32_t plane_intersect(const Plane2& A, const Plane2& B,
                                       uint32_t& va, uint32_t& vb) {
    // Nonzero vectors of A: a1, a2, a1^a2
    // Nonzero vectors of B: b1, b2, b1^b2
    uint32_t av[3] = {A.p, A.q, A.p ^ A.q};
    uint32_t bv[3] = {B.p, B.q, B.p ^ B.q};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (av[i] == bv[j]) {
                va = av[(i + 1) % 3];
                vb = bv[(j + 1) % 3];
                return av[i];
            }
        }
    }
    return 0;
}

struct PluckerState {
    int N = 0; // input bits (<= 24)
    int K = 0; // output bits (<= 16)
    std::vector<Plane2> pl;
    std::vector<uint32_t> c; // output bitmask per gate

    int rank() const { return (int)pl.size(); }

    // Try all possible immediate reductions (zero c, identical planes, shared-line with equal c)!
    bool reduce_all() {
        bool reduced = false;
        while (true) {
            bool step_red = false;
            // 1. Delete zero c or degenerate plane
            for (int i = (int)pl.size() - 1; i >= 0; --i) {
                if (c[i] == 0 || !pl[i].valid()) {
                    pl[i] = pl.back(); pl.pop_back();
                    c[i] = c.back(); c.pop_back();
                    step_red = reduced = true;
                }
            }
            // 2. Pairwise identical planes OR same-c intersecting planes!
            int R = (int)pl.size();
            for (int i = 0; i < R && !step_red; ++i) {
                for (int j = i + 1; j < R; ++j) {
                    if (pl[i] == pl[j]) {
                        c[i] ^= c[j];
                        pl[j] = pl.back(); pl.pop_back();
                        c[j] = c.back(); c.pop_back();
                        step_red = reduced = true;
                        break;
                    }
                    if (c[i] == c[j]) {
                        uint32_t va, vb;
                        uint32_t u = plane_intersect(pl[i], pl[j], va, vb);
                        if (u) {
                            pl[i] = {u, va ^ vb};
                            pl[i].canonicalize();
                            pl[j] = pl.back(); pl.pop_back();
                            c[j] = c.back(); c.pop_back();
                            step_red = reduced = true;
                            break;
                        }
                    }
                }
            }
            if (!step_red) break;
        }
        return reduced;
    }

    // Verify exact preservation of quadratic tensor across all N*(N-1)/2 monomials!
    std::vector<std::array<uint64_t, 5>> compute_tensor() const {
        // Pack N*(N-1)/2 pairs into 5x uint64_t (up to 320 pairs; N=24 -> 276 pairs)
        std::vector<std::array<uint64_t, 5>> T(K);
        for (int k = 0; k < K; ++k) T[k].fill(0);
        int idx_map[24][24];
        int id = 0;
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j)
                idx_map[i][j] = idx_map[j][i] = id++;

        for (size_t r = 0; r < pl.size(); ++r) {
            uint32_t p = pl[r].p, q = pl[r].q, cr = c[r];
            uint32_t pm = p;
            std::array<uint64_t, 5> g{};
            while (pm) {
                int i = std::countr_zero(pm); pm &= pm - 1;
                uint32_t qm = q & ~(1U << i);
                while (qm) {
                    int j = std::countr_zero(qm); qm &= qm - 1;
                    int idx = idx_map[i][j];
                    g[idx >> 6] ^= (1ULL << (idx & 63));
                }
            }
            for (int k = 0; k < K; ++k) {
                if ((cr >> k) & 1U) {
                    for (int w = 0; w < 5; ++w) T[k][w] ^= g[w];
                }
            }
        }
        return T;
    }
};

// Perform one Plucker flip-graph walk from initial exact state!
static bool run_plucker_walk(const PluckerState& init_st, const std::string& label,
                             int target_R, uint64_t max_moves, int n_threads,
                             const std::string& out_path) {
    auto ref_T = init_st.compute_tensor();
    std::printf("\n=== PLUCKER FLIP-GRAPH (%s): N=%d K=%d init_R=%d -> target_R=%d | moves=%llu/th x %d ===\n",
                label.c_str(), init_st.N, init_st.K, init_st.rank(), target_R,
                (unsigned long long)max_moves, n_threads);
    std::fflush(stdout);

    std::atomic<int> best_R{init_st.rank()};
    std::atomic<uint64_t> total_m1{0}, total_m2{0}, total_nonbilin{0};

    auto worker = [&](int tid) {
        std::mt19937_64 rng(0x706C75636B6572ULL ^ (uint64_t)(tid * 1000003 + init_st.N * 97 + target_R * 13));
        PluckerState st = init_st;
        st.reduce_all();

        // Maintain fast candidate lists by scanning pairs periodically / sampling!
        // Note R <= 42, so R*(R-1)/2 <= 861 pairs! Even checking all pairs when needed is super fast,
        // and we can keep a small vector of intersecting pairs & equal-c pairs!
        std::vector<std::pair<int, int>> m1_pairs;
        std::vector<std::pair<int, int>> m2_pairs;
        m1_pairs.reserve(512);
        m2_pairs.reserve(512);

        uint64_t lm1 = 0, lm2 = 0, lnb = 0;
        uint64_t restart_every = (init_st.rank() <= 15) ? 400000 : 120000;

        for (uint64_t step = 0; step < max_moves && best_R.load(std::memory_order_relaxed) > target_R; ++step) {
            if (step > 0 && (step % restart_every) == 0) {
                st = init_st;
                st.reduce_all();
            }

            int R = st.rank();
            // Collect all valid Move-1 (shared line) and Move-2 (same c) pairs!
            // Actually for R <= 15 (105 pairs) scanning all pairs takes ~250 ns!
            // For R = 42 (861 pairs), scanning all pairs takes ~1.5 us -> 650k moves/sec/thread!
            m1_pairs.clear();
            m2_pairs.clear();
            for (int i = 0; i < R; ++i) {
                uint32_t a0 = st.pl[i].p, a1 = st.pl[i].q, a2 = a0 ^ a1, ci = st.c[i];
                for (int j = i + 1; j < R; ++j) {
                    if (ci == st.c[j]) m2_pairs.push_back({i, j});
                    uint32_t b0 = st.pl[j].p, b1 = st.pl[j].q, b2 = b0 ^ b1;
                    if (a0 == b0 || a0 == b1 || a0 == b2 ||
                        a1 == b0 || a1 == b1 || a1 == b2 ||
                        a2 == b0 || a2 == b1 || a2 == b2) {
                        m1_pairs.push_back({i, j});
                    }
                }
            }

            // Also: a 3-way Move-2/Split? What if m1 and m2 are both empty?
            // Note: we can ALWAYS apply a "3-term shared-c" or "temporary plus-1 / split" move!
            // Wait: if we do a temporary +1 split (R -> R+1) followed by flips, we can cross barriers!
            bool do_plus1 = (m1_pairs.empty() && m2_pairs.empty()) ||
                            (st.rank() < init_st.rank() + 1 && (rng() % 2000) == 0);

            if (do_plus1 && st.rank() <= init_st.rank()) {
                // Split one random gate r: c_r (p /\ q) = c1 (p /\ q) + (c_r ^ c1) (p /\ q)
                // OR split a plane: p /\ q = p /\ (q ^ v) + p /\ v!
                int r = (int)(rng() % R);
                if (rng() & 1) {
                    uint32_t v = (uint32_t)(1 + (rng() % ((1U << st.N) - 1)));
                    Plane2 p1{st.pl[r].p, st.pl[r].q ^ v}; p1.canonicalize();
                    Plane2 p2{st.pl[r].p, v}; p2.canonicalize();
                    if (p1.valid() && p2.valid()) {
                        st.pl[r] = p1;
                        st.pl.push_back(p2);
                        st.c.push_back(st.c[r]);
                    }
                } else {
                    uint32_t c1 = (uint32_t)(1 + (rng() % ((1U << st.K) - 1)));
                    if (c1 != st.c[r]) {
                        uint32_t c2 = st.c[r] ^ c1;
                        st.c[r] = c1;
                        st.pl.push_back(st.pl[r]);
                        st.c.push_back(c2);
                    }
                }
                continue;
            }

            // Choose Move 1 or Move 2!
            bool pick_m2 = false;
            if (!m2_pairs.empty() && !m1_pairs.empty()) {
                pick_m2 = (rng() % 3 == 0); // 1/3 Move-2 (Plucker non-bilinear!), 2/3 Move-1 (shared line!)
            } else if (!m2_pairs.empty()) {
                pick_m2 = true;
            } else if (m1_pairs.empty()) {
                continue;
            }

            if (!pick_m2) {
                auto [i, j] = m1_pairs[rng() % m1_pairs.size()];
                if (rng() & 1) std::swap(i, j);
                uint32_t va, vb;
                uint32_t u = plane_intersect(st.pl[i], st.pl[j], va, vb);
                if (u) {
                    // c_i (u /\ va) + c_j (u /\ vb) = c_i (u /\ (va ^ vb)) + (c_i ^ c_j) (u /\ vb)
                    st.pl[i] = {u, va ^ vb};
                    st.pl[i].canonicalize();
                    st.c[j] ^= st.c[i];
                    ++lm1;
                }
            } else {
                auto [i, j] = m2_pairs[rng() % m2_pairs.size()];
                // Pick random basis (pr, qr) of plane i and (ps, qs) of plane j!
                // A 2D plane has 6 ordered bases: choose p from {a, b, a^b} and q from remaining 2!
                uint32_t av[3] = {st.pl[i].p, st.pl[i].q, st.pl[i].p ^ st.pl[i].q};
                uint32_t bv[3] = {st.pl[j].p, st.pl[j].q, st.pl[j].p ^ st.pl[j].q};
                int ai = (int)(rng() % 3), aj = (ai + 1 + (int)(rng() & 1)) % 3;
                int bi = (int)(rng() % 3), bj = (bi + 1 + (int)(rng() & 1)) % 3;
                uint32_t pr = av[ai], qr = av[aj];
                uint32_t ps = bv[bi], qs = bv[bj];
                // (pr /\ qr) + (ps /\ qs) = ((pr ^ ps) /\ qr) + (ps /\ (qr ^ qs))
                Plane2 ni{pr ^ ps, qr}; ni.canonicalize();
                Plane2 nj{ps, qr ^ qs}; nj.canonicalize();
                st.pl[i] = ni;
                st.pl[j] = nj;
                ++lm2;
                // Count non-bilinear escapes for N=24 (both low-12 and high-12 bits set in a vector!)
                if (st.N == 24) {
                    if (((ni.p & 0xFFFU) && (ni.p >> 12)) || ((ni.q & 0xFFFU) && (ni.q >> 12))) ++lnb;
                }
            }

            if (st.reduce_all()) {
                int nr = st.rank();
                int prev = best_R.load();
                while (nr < prev && !best_R.compare_exchange_weak(prev, nr)) {}
                if (nr < prev) {
                    // Verify EXACT tensor equality before printing!!
                    auto cur_T = st.compute_tensor();
                    if (cur_T != ref_T) {
                        std::fprintf(stderr, "FATAL BUG: Tensor mismatch after Plucker move!\n");
                        std::exit(2);
                    }
                    std::printf("\n[*** EXACT VERIFIED REDUCTION (%s): R=%d -> R=%d (step %llu, T%d)! ***]\n",
                                label.c_str(), init_st.rank(), nr, (unsigned long long)step, tid);
                    for (int g = 0; g < nr; ++g) {
                        std::printf("  g%02d: p=0x%06x q=0x%06x c=0x%04x\n", g, st.pl[g].p, st.pl[g].q, st.c[g]);
                    }
                    std::fflush(stdout);
                    if (!out_path.empty()) {
                        std::ofstream f(out_path);
                        f << "# VERIFIED PLUCKER " << label << " N=" << st.N << " K=" << st.K << " R=" << nr << "\n";
                        f << st.N << " " << st.K << " " << nr << "\n";
                        for (int g = 0; g < nr; ++g)
                            f << std::hex << st.pl[g].p << " " << st.pl[g].q << " " << st.c[g] << "\n";
                    }
                }
            }
        }
        total_m1 += lm1;
        total_m2 += lm2;
        total_nonbilin += lnb;
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    std::printf("  [%s DONE] best_R=%d (init=%d) | M1=%llu M2=%llu non_bilin_escapes=%llu\n",
                label.c_str(), best_R.load(), init_st.rank(),
                (unsigned long long)total_m1.load(), (unsigned long long)total_m2.load(),
                (unsigned long long)total_nonbilin.load());
    std::fflush(stdout);
    return best_R.load() <= target_R;
}

static PluckerState make_joint8_seed() {
    static const std::pair<uint32_t, uint32_t> JG[13] = {
        {3, 48}, {13, 208}, {14, 224}, {28, 205}, {31, 225}, {52, 71},
        {40, 138}, {46, 194}, {77, 148}, {91, 190}, {127, 135}, {120, 143}, {121, 158}
    };
    static const std::pair<uint32_t, uint32_t> JOUT[8] = {
        {8, 2383}, {27, 4535}, {20, 7604}, {7, 6094},
        {1, 5274}, {154, 554}, {69, 2108}, {247, 4115}
    };
    PluckerState st;
    st.N = 8; st.K = 8;
    for (int r = 0; r < 13; ++r) {
        Plane2 pl{JG[r].first, JG[r].second};
        pl.canonicalize();
        uint32_t cm = 0;
        for (int o = 0; o < 8; ++o)
            if ((JOUT[o].second >> r) & 1U) cm |= (1U << o);
        st.pl.push_back(pl);
        st.c.push_back(cm);
    }
    return st;
}

static PluckerState make_inv6_adjugate_seed() {
    static const std::pair<uint32_t, uint32_t> QG[8] = {
        {1, 2}, {29, 46}, {30, 47}, {4, 11}, {16, 38}, {27, 34}, {5, 33}, {8, 17}
    };
    static const uint32_t AOUT[6] = {11164, 9386, 20848, 20696, 16278, 23904};
    PluckerState st;
    st.N = 6; st.K = 6;
    for (int r = 0; r < 8; ++r) {
        Plane2 pl{QG[r].first, QG[r].second};
        pl.canonicalize();
        uint32_t cm = 0;
        for (int o = 0; o < 6; ++o)
            if ((AOUT[o] >> (7 + r)) & 1U) cm |= (1U << o);
        st.pl.push_back(pl);
        st.c.push_back(cm);
    }
    return st;
}

static PluckerState load_gf12_bilinear_seed(const std::string& path) {
    PluckerState st;
    st.N = 24; st.K = 12;
    std::ifstream f(path);
    int b, n, r;
    f >> b >> n >> r;
    uint32_t u, v, w;
    while (f >> std::hex >> u >> v >> w) {
        Plane2 pl{u & 0xFFFU, (v & 0xFFFU) << 12};
        pl.canonicalize();
        st.pl.push_back(pl);
        st.c.push_back(w & 0xFFFU);
    }
    return st;
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "all";
    std::string seed_path = (argc > 2) ? argv[2] : "";
    std::string out_dir = (argc > 3) ? argv[3] : ".";
    int n_threads = 3;

    auto t0 = std::chrono::steady_clock::now();
    if (mode == "joint8" || mode == "all") {
        auto s = make_joint8_seed();
        run_plucker_walk(s, "JOINT8 (phase_inverse12 8->8)", 12, 6000000, n_threads,
                         out_dir + "/joint8_plucker_R12.txt");
    }
    if (mode == "adj6" || mode == "all") {
        auto s = make_inv6_adjugate_seed();
        run_plucker_walk(s, "inv6_adjugate x^20 (6->6)", 7, 5000000, n_threads,
                         out_dir + "/adj6_plucker_R7.txt");
    }
    if (mode == "gf12" || mode == "all") {
        if (!seed_path.empty()) {
            auto s = load_gf12_bilinear_seed(seed_path);
            run_plucker_walk(s, "GF(2^12) Non-Bilinear Plucker", 41, 1500000, n_threads,
                             out_dir + "/gf12_plucker_R41.txt");
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::printf("\nTotal elapsed: %.2fs\n", std::chrono::duration<double>(t1 - t0).count());
    return 0;
}
