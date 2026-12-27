// SPDX-License-Identifier: Apache-2.0
// flip_forge_dqi.cpp — Ultra-Fast O(R) C++20 64-bit Exact Bilinear Flip-Graph Engine for DQI Kernels
// Supports arbitrary nu x nv -> nw binary bilinear tensors up to 64 bits per axis!
// Targets: (x*y, x*y^2) [R=62], aligned_native [R=166], J_B [R=173], J_A [R=186],
//          GF(2^24) (x*y, conj(x)*y) [R=168], GF(2^12) (u*a, u*b) [R=84], terminal_jet [R=153].
//
// Compile: g++ -O3 -std=c++20 -march=native -pthread flip_forge_dqi.cpp -o flip_forge_dqi
// Usage:   ./flip_forge_dqi <seed_txt> <out_txt> <threads<=3> <seconds> [max_plus=3] [seed_u64=1]

#include <bits/stdc++.h>
using namespace std;

struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        auto sm = [&](uint64_t& x) {
            x += 0x9e3779b97f4a7c15ULL;
            uint64_t z = x;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        for (int i = 0; i < 4; ++i) s[i] = sm(seed);
    }
    inline uint64_t next() {
        const uint64_t res = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return res;
    }
    inline uint32_t next_u32(uint32_t bound) {
        return (uint32_t)((__uint128_t)next() * bound >> 64);
    }
};

struct Term { uint64_t u, v, w; };

struct TensorSpec {
    string name;
    int nu = 0, nv = 0, nw = 0;
    vector<vector<uint64_t>> T; // nu x nv -> nw-bit mask

    void build_from_terms(const vector<Term>& terms) {
        T.assign(nu, vector<uint64_t>(nv, 0));
        for (const auto& t : terms) {
            uint64_t um = t.u;
            while (um) {
                int i = __builtin_ctzll(um);
                um &= um - 1;
                uint64_t vm = t.v;
                while (vm) {
                    int j = __builtin_ctzll(vm);
                    vm &= vm - 1;
                    T[i][j] ^= t.w;
                }
            }
        }
    }

    bool verify_terms(const vector<Term>& terms) const {
        vector<vector<uint64_t>> got(nu, vector<uint64_t>(nv, 0));
        for (const auto& t : terms) {
            uint64_t um = t.u;
            while (um) {
                int i = __builtin_ctzll(um);
                um &= um - 1;
                uint64_t vm = t.v;
                while (vm) {
                    int j = __builtin_ctzll(vm);
                    vm &= vm - 1;
                    got[i][j] ^= t.w;
                }
            }
        }
        return got == T;
    }
};

struct FastFlipEngine64 {
    const TensorSpec& sp;
    vector<Term> terms;
    vector<Term> best_terms;
    uint64_t total_flips = 0;
    uint64_t total_reductions = 0;

    FastFlipEngine64(const TensorSpec& sp_, vector<Term> init) : sp(sp_), terms(move(init)) {
        if (!sp.verify_terms(terms)) {
            cerr << "FATAL: Seed failed verification for " << sp.name << "!\n";
            exit(1);
        }
        full_reduce();
        best_terms = terms;
    }

    inline void reduce_around(int idx) {
        if (idx < 0 || idx >= (int)terms.size()) return;
        if (terms[idx].u == 0 || terms[idx].v == 0 || terms[idx].w == 0) {
            terms[idx] = terms.back();
            terms.pop_back();
            total_reductions++;
            return;
        }
        uint64_t u = terms[idx].u, v = terms[idx].v, w = terms[idx].w;
        int R = (int)terms.size();
        for (int k = 0; k < R; ++k) {
            if (k == idx) continue;
            if (terms[k].u == u && terms[k].v == v) {
                terms[k].w ^= w;
                terms[idx] = terms.back(); terms.pop_back();
                total_reductions++;
                int nk = (k == R - 1) ? idx : k;
                reduce_around(nk);
                return;
            }
            if (terms[k].u == u && terms[k].w == w) {
                terms[k].v ^= v;
                terms[idx] = terms.back(); terms.pop_back();
                total_reductions++;
                int nk = (k == R - 1) ? idx : k;
                reduce_around(nk);
                return;
            }
            if (terms[k].v == v && terms[k].w == w) {
                terms[k].u ^= u;
                terms[idx] = terms.back(); terms.pop_back();
                total_reductions++;
                int nk = (k == R - 1) ? idx : k;
                reduce_around(nk);
                return;
            }
        }
    }

    void full_reduce() {
        bool ch = true;
        while (ch) {
            ch = false;
            for (int i = (int)terms.size() - 1; i >= 0; --i) {
                if (terms[i].u == 0 || terms[i].v == 0 || terms[i].w == 0) {
                    terms[i] = terms.back(); terms.pop_back(); ch = true; total_reductions++;
                }
            }
            int R = (int)terms.size();
            for (int i = 0; i < R && !ch; ++i) {
                uint64_t ui = terms[i].u, vi = terms[i].v, wi = terms[i].w;
                for (int j = i + 1; j < R; ++j) {
                    if (ui == terms[j].u && vi == terms[j].v) {
                        terms[i].w ^= terms[j].w; terms[j] = terms.back(); terms.pop_back(); ch = true; total_reductions++; break;
                    }
                    if (ui == terms[j].u && wi == terms[j].w) {
                        terms[i].v ^= terms[j].v; terms[j] = terms.back(); terms.pop_back(); ch = true; total_reductions++; break;
                    }
                    if (vi == terms[j].v && wi == terms[j].w) {
                        terms[i].u ^= terms[j].u; terms[j] = terms.back(); terms.pop_back(); ch = true; total_reductions++; break;
                    }
                }
            }
        }
    }

    // O(R) fast flip with priority on immediate reduction if seen!
    inline bool fast_flip(Rng& rng) {
        int R = (int)terms.size();
        int cand_j[1024];
        int cand_ax[1024];
        for (int tries = 0; tries < 8; ++tries) {
            int i = rng.next_u32(R);
            uint64_t ui = terms[i].u, vi = terms[i].v, wi = terms[i].w;
            int cnt = 0;
            for (int j = 0; j < R; ++j) {
                if (j == i) continue;
                if (terms[j].u == ui) { cand_j[cnt] = j; cand_ax[cnt] = 0; cnt++; }
                if (terms[j].v == vi) { cand_j[cnt] = j; cand_ax[cnt] = 1; cnt++; }
                if (terms[j].w == wi) { cand_j[cnt] = j; cand_ax[cnt] = 2; cnt++; }
            }
            if (cnt > 0) {
                int p = rng.next_u32(cnt);
                int j = cand_j[p];
                int ax = cand_ax[p];
                bool orient = (rng.next() & 1);
                if (ax == 0) {
                    if (orient) { terms[i].v ^= terms[j].v; terms[j].w ^= terms[i].w; }
                    else        { terms[i].w ^= terms[j].w; terms[j].v ^= terms[i].v; }
                } else if (ax == 1) {
                    if (orient) { terms[i].u ^= terms[j].u; terms[j].w ^= terms[i].w; }
                    else        { terms[i].w ^= terms[j].w; terms[j].u ^= terms[i].u; }
                } else {
                    if (orient) { terms[i].u ^= terms[j].u; terms[j].v ^= terms[i].v; }
                    else        { terms[i].v ^= terms[j].v; terms[j].u ^= terms[i].u; }
                }
                total_flips++;
                int hi = max(i, j), lo = min(i, j);
                reduce_around(hi);
                if (lo < (int)terms.size()) reduce_around(lo);
                return true;
            }
        }
        return false;
    }

    // Smart cross-bridging Plus-1 split: match an existing factor along a random axis!
    inline void plus_one_split(Rng& rng) {
        int R = (int)terms.size();
        int i = rng.next_u32(R);
        int j = rng.next_u32(R - 1);
        if (j >= i) j++;
        int ax = rng.next_u32(3);
        Term ti = terms[i], tj = terms[j];
        if (ax == 0 && ti.u != tj.u) {
            terms[i].u = tj.u;
            terms.push_back({ti.u ^ tj.u, ti.v, ti.w});
        } else if (ax == 1 && ti.v != tj.v) {
            terms[i].v = tj.v;
            terms.push_back({ti.u, ti.v ^ tj.v, ti.w});
        } else if (ti.w != tj.w) {
            terms[i].w = tj.w;
            terms.push_back({ti.u, ti.v, ti.w ^ tj.w});
        } else {
            // Fallback: split u with another random term's u ^ random bit
            uint64_t mask = (sp.nu == 64) ? ~0ULL : ((1ULL << sp.nu) - 1);
            uint64_t r = (rng.next() & mask);
            if (r == 0 || r == ti.u) r = (ti.u ^ 1ULL) & mask;
            if (r == 0) r = 1ULL;
            terms[i].u = r;
            terms.push_back({ti.u ^ r, ti.v, ti.w});
        }
    }

    // Shared-best pool: if another thread finds a better R, adopt it on restart!
    void run(double max_sec, uint64_t seed, int tid, int max_plus,
             atomic<int>& global_best_R, vector<Term>& global_best_terms,
             mutex& out_mtx, const string& out_path) {
        Rng rng(seed);
        auto t0 = chrono::steady_clock::now();
        int best_R = (int)best_terms.size();
        uint64_t step = 0;
        uint64_t walk_len = 0;

        // Different schedules per thread (aggressive vs deep walk)
        uint64_t eq_split_period = (tid % 3 == 0) ? 250 : ((tid % 3 == 1) ? 800 : 2500);
        uint64_t hi_reset_period = (tid % 3 == 0) ? 1000 : ((tid % 3 == 1) ? 3500 : 12000);

        auto check_best = [&]() {
            int cur_R = (int)terms.size();
            if (cur_R < best_R) {
                best_R = cur_R;
                best_terms = terms;
                walk_len = 0;
                int prev = global_best_R.load(memory_order_relaxed);
                if (cur_R < prev) {
                    lock_guard<mutex> lk(out_mtx);
                    if (cur_R < global_best_R.load()) {
                        bool ok = sp.verify_terms(best_terms);
                        double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                        if (ok) {
                            global_best_R.store(cur_R);
                            global_best_terms = best_terms;
                            cout << "  [" << sp.name << " T" << tid << " t=" << fixed << setprecision(2) << dt
                                 << "s flips=" << total_flips << "] NEW BEST R = " << cur_R
                                 << " (verified=PASS)" << endl;
                            if (!out_path.empty()) {
                                ofstream fout(out_path);
                                fout << "# " << sp.name << " R=" << cur_R << "\n";
                                fout << sp.nu << " " << sp.nv << " " << sp.nw << "\n";
                                for (const auto& t : best_terms)
                                    fout << t.u << " " << t.v << " " << t.w << "\n";
                            }
                        } else {
                            cerr << "  FATAL: Verification FAILED on thread " << tid << "!\n";
                            exit(1);
                        }
                    }
                }
            }
        };

        // Initial registration
        {
            lock_guard<mutex> lk(out_mtx);
            if ((int)best_terms.size() < global_best_R.load()) {
                global_best_R.store((int)best_terms.size());
                global_best_terms = best_terms;
                if (!out_path.empty()) {
                    ofstream fout(out_path);
                    fout << "# " << sp.name << " R=" << best_terms.size() << "\n";
                    fout << sp.nu << " " << sp.nv << " " << sp.nw << "\n";
                    for (const auto& t : best_terms)
                        fout << t.u << " " << t.v << " " << t.w << "\n";
                }
            }
        }

        while (true) {
            step++;
            if ((step & 8191) == 0) {
                double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                if (dt >= max_sec) break;
                // Sync with global best if another thread beat us!
                int gb = global_best_R.load(memory_order_relaxed);
                if (gb < best_R) {
                    lock_guard<mutex> lk(out_mtx);
                    if ((int)global_best_terms.size() < best_R) {
                        best_terms = global_best_terms;
                        best_R = (int)best_terms.size();
                        terms = best_terms;
                        walk_len = 0;
                    }
                }
            }
            if (!fast_flip(rng)) {
                if ((int)terms.size() < best_R + max_plus) plus_one_split(rng);
                else { terms = best_terms; plus_one_split(rng); }
            }
            if ((int)terms.size() < best_R) {
                check_best();
            } else {
                walk_len++;
                if ((int)terms.size() == best_R && (walk_len % eq_split_period == 0)) {
                    plus_one_split(rng);
                } else if ((int)terms.size() > best_R && (walk_len % hi_reset_period == 0)) {
                    if ((int)terms.size() < best_R + max_plus && (rng.next_u32(3) == 0)) {
                        plus_one_split(rng);
                    } else {
                        terms = best_terms;
                        int nsplits = 1 + (rng.next_u32(4) == 0 ? 1 : 0);
                        for (int s = 0; s < nsplits; ++s) plus_one_split(rng);
                    }
                } else if (walk_len > 60000) {
                    terms = best_terms;
                    walk_len = 0;
                    plus_one_split(rng);
                }
            }
        }
        full_reduce();
        check_best();
    }
};

pair<TensorSpec, vector<Term>> load_seed(const string& path) {
    ifstream fin(path);
    if (!fin) { cerr << "Cannot open seed file: " << path << "\n"; exit(1); }
    TensorSpec sp;
    sp.name = filesystem::path(path).stem().string();
    vector<Term> terms;
    string line;
    bool got_dim = false;
    while (getline(fin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        stringstream ss(line);
        if (!got_dim) {
            ss >> sp.nu >> sp.nv >> sp.nw;
            got_dim = true;
            continue;
        }
        uint64_t u, v, w;
        if (ss >> u >> v >> w) terms.push_back({u, v, w});
    }
    assert(got_dim && !terms.empty());
    sp.build_from_terms(terms);
    return {sp, terms};
}

int main(int argc, char** argv) {
    if (argc < 5) {
        cerr << "Usage: " << argv[0] << " <seed_txt> <out_txt> <threads<=3> <seconds> [max_plus=3] [seed=1]\n";
        return 1;
    }
    string seed_path = argv[1];
    string out_path = argv[2];
    int nthreads = min(3, max(1, atoi(argv[3])));
    double sec = atof(argv[4]);
    int max_plus = (argc > 5) ? atoi(argv[5]) : 3;
    uint64_t base_seed = (argc > 6) ? strtoull(argv[6], nullptr, 10) : 1ULL;

    auto [sp, init_terms] = load_seed(seed_path);
    cout << "=== FLIP_FORGE_DQI: " << sp.name << " (" << sp.nu << "x" << sp.nv << "->" << sp.nw
         << ") | init_R=" << init_terms.size() << " | threads=" << nthreads
         << " | sec=" << sec << " | max_plus=" << max_plus << " ===" << endl;

    atomic<int> global_best_R((int)init_terms.size() + 1);
    vector<Term> global_best_terms;
    mutex out_mtx;
    vector<thread> ths;
    vector<uint64_t> flips(nthreads, 0);

    for (int t = 0; t < nthreads; ++t) {
        ths.emplace_back([&, t]() {
            FastFlipEngine64 eng(sp, init_terms);
            eng.run(sec, 0xA5A5F0F012345678ULL ^ (base_seed * 0x517cc1b727220a95ULL) ^ ((uint64_t)(t + 1) * 0x9E3779B97F4A7C15ULL),
                    t, max_plus, global_best_R, global_best_terms, out_mtx, out_path);
            flips[t] = eng.total_flips;
        });
    }
    for (auto& th : ths) th.join();

    uint64_t tot_flips = 0;
    for (auto f : flips) tot_flips += f;
    bool ok = sp.verify_terms(global_best_terms);
    cout << "  [" << sp.name << " FINAL] init_R=" << init_terms.size()
         << " -> best_R=" << global_best_terms.size()
         << " (saved=" << ((int)init_terms.size() - (int)global_best_terms.size()) << ")"
         << " | flips=" << tot_flips
         << " (" << fixed << setprecision(2) << (tot_flips / max(sec, 1e-6) / 1e6) << " M/s)"
         << " | verified=" << (ok ? "PASS" : "FAIL") << endl;
    return ok ? 0 : 2;
}
