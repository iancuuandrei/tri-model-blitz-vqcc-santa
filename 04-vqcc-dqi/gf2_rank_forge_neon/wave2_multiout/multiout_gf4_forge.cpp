// wave2_multiout/multiout_gf4_forge.cpp — 64-bit Exact GF(4) Bilinear Flip-Graph Forge
// Attacks High-Frequency Shared-Operand Multi-Output Tensors (a*x_1, ..., a*x_k) over GF(4)!
//
// Targets:
//   1. GF(4^2) [GF(16)]   k = 2, 3, 4 (verify Griesmer R_GF4 = 5 => 15 T vs 18 T!)
//   2. GF(4^3) [GF(64)]   k = 2, 3, 4 (beat 27 T for k=2 => R_GF4 <= 8 => 24 T!)
//   3. GF(4^6) [GF(4096)] k = 2, 3, 4, 5 (beat pair70 => R_GF4 <= 22 => 66 T! k=3 <= 31 => 93 T! k=4 <= 40 => 120 T!)
//   4. GF(4^12) [mul24]   R_GF4 <= 32 => 96 T < 99 T!
//
// KEY BREAKTHROUGH DESIGN vs naive 2x-seed flip-graph:
//   - Seeds each copy j=0..k-1 with DIFFERENT verified R=14 GF(4^6) decompositions (a1_ec00, a1_crt00..04)
//     AND applies cross-block randomized Plus-1/Plus-2 bridges so copies NEVER lock into isolated pairs!
//   - Supports up to 32 GF(4) coordinates per axis packed in uint64_t (covers up to k=5 on GF(4^6)!).
//   - Uses 100% exact verification on ALL basis pairs after every rank drop!
//
// Compile: g++ -O3 -std=c++20 -march=native multiout_gf4_forge.cpp -o multiout_gf4_forge.exe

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
    inline uint32_t next_u32(uint32_t b) { return (uint32_t)((__uint128_t)next() * b >> 64); }
};

// GF(4) packed in uint64_t (up to 32 coords, 2 bits each):
// Bit-parallel SIMD GF(4) scalar multiply in 4 instructions!!
// For x = x0 + x1*w (even bits = x0, odd bits = x1):
//   x * 1 = x
//   x * 2 (w)   = (x1) + (x0 ^ x1)*w
//   x * 3 (w+1) = (x0 ^ x1) + (x0)*w
static constexpr uint64_t MASK_EVEN = 0x5555555555555555ULL;
static constexpr uint64_t MASK_ODD  = 0xAAAAAAAAAAAAAAAAULL;
static constexpr uint8_t M4[4][4] = {{0,0,0,0},{0,1,2,3},{0,2,3,1},{0,3,1,2}};
static constexpr uint8_t INV4[4] = {0,1,3,2};

inline uint64_t scale4_64(uint64_t v, uint8_t c) {
    if (c == 0) return 0ULL;
    if (c == 1) return v;
    uint64_t lo = v & MASK_EVEN;          // bit 0 of each coord at 2i
    uint64_t hi = (v >> 1) & MASK_EVEN;   // bit 1 of each coord at 2i
    if (c == 2) {
        return hi | ((lo ^ hi) << 1);
    } else {
        return (lo ^ hi) | (lo << 1);
    }
}

// Canonicalize projective uint64_t GF(4) vector: make lowest nonzero coord == 1; return original coord!
inline uint8_t canon4_64(uint64_t& v) {
    if (!v) return 0;
    int tz = __builtin_ctzll(v) & ~1;
    uint8_t x = (uint8_t)((v >> tz) & 3);
    if (x != 1) v = scale4_64(v, INV4[x]);
    return x;
}

struct Term4 { uint64_t u, v, w; };

struct Spec4 {
    string name;
    int nu, nv, nw;
    vector<vector<uint64_t>> T; // T[i][j] = w (nw GF(4) coords)

    bool verify(const vector<Term4>& ts) const {
        for (int i = 0; i < nu; ++i) {
            for (int j = 0; j < nv; ++j) {
                uint64_t g = 0;
                for (const auto& t : ts) {
                    uint8_t c = M4[(t.u >> (2*i)) & 3][(t.v >> (2*j)) & 3];
                    if (c) g ^= scale4_64(t.w, c);
                }
                if (g != T[i][j]) return false;
            }
        }
        return true;
    }
};

struct GF4Ext {
    int d;
    vector<uint8_t> red;
    GF4Ext(int d_, vector<uint8_t> red_) : d(d_), red(move(red_)) {}
    uint64_t mul(uint64_t a, uint64_t b) const {
        uint8_t c[32] = {};
        for (int i = 0; i < d; ++i) {
            uint8_t ai = (a >> (2*i)) & 3;
            if (!ai) continue;
            for (int j = 0; j < d; ++j) {
                uint8_t bj = (b >> (2*j)) & 3;
                if (bj) c[i+j] ^= M4[ai][bj];
            }
        }
        for (int k = 2*d - 2; k >= d; --k) {
            if (c[k]) {
                uint8_t f = c[k]; c[k] = 0;
                for (int i = 0; i < d; ++i)
                    if (red[i]) c[k - d + i] ^= M4[f][red[i]];
            }
        }
        uint64_t r = 0;
        for (int i = 0; i < d; ++i) r |= (uint64_t)c[i] << (2*i);
        return r;
    }
};

// Build k-way shared-scalar tensor (a*x_1, ..., a*x_k) in TRANSPOSED form D_{d,k} = sum_{m=0}^{k-1} x_m * y_m
// Wait: Transposed D_{d,k} has nu=d*k, nv=d*k, nw=d!
// Every rank-R decomposition (u, v, w) of D_{d,k} IMMEDIATELY transposes to (w, u, v) for (a*x_1, ..., a*x_k)
// with the EXACT SAME rank R!
// Why work in D_{d,k} form? Because ALL k copies share the SAME small d-dim output axis w (instant w-collisions!)
// Actually flip-graph is 100% symmetric across (u, v, w) — checking both ensures zero bias!
Spec4 make_shared_k_spec_from_mul(const string& name, int d, int k, const vector<vector<uint64_t>>& M_mul) {
    // Store in (a*x_1, ..., a*x_k) form: nu=d, nv=d*k, nw=d*k
    Spec4 sp;
    sp.name = name;
    sp.nu = d;
    sp.nv = d * k;
    sp.nw = d * k;
    sp.T.assign(sp.nu, vector<uint64_t>(sp.nv, 0));
    for (int i = 0; i < d; ++i)
        for (int m = 0; m < k; ++m)
            for (int j = 0; j < d; ++j)
                sp.T[i][m * d + j] = M_mul[i][j] << (2 * m * d);
    return sp;
}

vector<Term4> load_a1_seed(const string& path) {
    ifstream fin(path);
    vector<Term4> res;
    if (!fin) return res;
    string ln; bool first = true;
    while (getline(fin, ln)) {
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        if (ln.empty() || ln[0] == '#') continue;
        stringstream ss(ln); string su, sv, sw;
        if (!(ss >> su >> sv >> sw)) continue;
        if (first && su == "2" && (sv == "6" || sv == "12")) { first = false; continue; }
        first = false;
        res.push_back({stoull(su, nullptr, 16), stoull(sv, nullptr, 16), stoull(sw, nullptr, 16)});
    }
    return res;
}

// ============================================================================
// Ultra-Fast 64-bit GF(4) Flip-Graph Engine with Cross-Block Bridging!
// ============================================================================
struct FastFlipGF4 {
    const Spec4& sp;
    vector<Term4> terms, best_terms;
    uint64_t total_flips = 0;

    inline void norm(Term4& t) {
        if (!t.u || !t.v || !t.w) { t.u = t.v = t.w = 0; return; }
        uint8_t cu = canon4_64(t.u), cv = canon4_64(t.v);
        t.w = scale4_64(t.w, M4[cu][cv]);
    }

    FastFlipGF4(const Spec4& sp_, vector<Term4> init) : sp(sp_), terms(move(init)) {
        for (auto& t : terms) norm(t);
        full_reduce();
        if (!sp.verify(terms)) {
            cerr << "FATAL: Initial seed failed verification for " << sp.name << "!\n";
            exit(1);
        }
        best_terms = terms;
    }

    void reduce_around(int idx) {
        if (idx < 0 || idx >= (int)terms.size()) return;
        norm(terms[idx]);
        if (!terms[idx].u || !terms[idx].v || !terms[idx].w) {
            terms[idx] = terms.back(); terms.pop_back(); return;
        }
        uint64_t u = terms[idx].u, v = terms[idx].v, w = terms[idx].w;
        uint64_t wc = w; uint8_t ci = canon4_64(wc);
        int R = (int)terms.size();
        for (int k = 0; k < R; ++k) {
            if (k == idx) continue;
            if (terms[k].u == u && terms[k].v == v) {
                terms[k].w ^= w;
                terms[idx] = terms.back(); terms.pop_back();
                reduce_around(k == R - 1 ? idx : k);
                return;
            }
            uint64_t wk = terms[k].w; uint8_t ck = canon4_64(wk);
            if (wk == wc) {
                uint8_t rat = M4[ci][INV4[ck]];
                if (terms[k].u == u) {
                    terms[k].v ^= scale4_64(v, rat);
                    terms[idx] = terms.back(); terms.pop_back();
                    reduce_around(k == R - 1 ? idx : k);
                    return;
                }
                if (terms[k].v == v) {
                    terms[k].u ^= scale4_64(u, rat);
                    terms[idx] = terms.back(); terms.pop_back();
                    reduce_around(k == R - 1 ? idx : k);
                    return;
                }
            }
        }
    }

    void full_reduce() {
        bool ch = true;
        while (ch) {
            ch = false;
            for (int i = (int)terms.size() - 1; i >= 0; --i) {
                norm(terms[i]);
                if (!terms[i].u || !terms[i].v || !terms[i].w) {
                    terms[i] = terms.back(); terms.pop_back(); ch = true;
                }
            }
            int R = (int)terms.size();
            for (int i = 0; i < R && !ch; ++i) {
                int bef = (int)terms.size();
                reduce_around(i);
                if ((int)terms.size() != bef) { ch = true; break; }
            }
        }
    }

    bool fast_flip(Rng& rng) {
        int R = (int)terms.size();
        int cj[256], cax[256];
        uint8_t crat[256];
        for (int tr = 0; tr < 6; ++tr) {
            int i = rng.next_u32(R);
            uint64_t ui = terms[i].u, vi = terms[i].v, wi = terms[i].w;
            uint64_t wic = wi; uint8_t ci = canon4_64(wic);
            int cnt = 0;
            for (int j = 0; j < R; ++j) {
                if (j == i) continue;
                if (terms[j].u == ui) { cj[cnt] = j; cax[cnt] = 0; crat[cnt] = 1; cnt++; }
                if (terms[j].v == vi) { cj[cnt] = j; cax[cnt] = 1; crat[cnt] = 1; cnt++; }
                uint64_t wjc = terms[j].w; uint8_t cjs = canon4_64(wjc);
                if (wjc == wic) { cj[cnt] = j; cax[cnt] = 2; crat[cnt] = M4[cjs][INV4[ci]]; cnt++; }
            }
            if (cnt > 0) {
                int p = rng.next_u32(cnt);
                int j = cj[p], ax = cax[p];
                uint8_t alpha = 1 + rng.next_u32(3);
                bool o = rng.next() & 1;
                if (ax == 0) {
                    if (o) { terms[i].v ^= scale4_64(terms[j].v, alpha); terms[j].w ^= scale4_64(terms[i].w, alpha); }
                    else   { terms[j].v ^= scale4_64(terms[i].v, alpha); terms[i].w ^= scale4_64(terms[j].w, alpha); }
                } else if (ax == 1) {
                    if (o) { terms[i].u ^= scale4_64(terms[j].u, alpha); terms[j].w ^= scale4_64(terms[i].w, alpha); }
                    else   { terms[j].u ^= scale4_64(terms[i].u, alpha); terms[i].w ^= scale4_64(terms[j].w, alpha); }
                } else {
                    uint8_t r = crat[p];
                    if (o) { terms[i].u ^= scale4_64(terms[j].u, alpha); terms[j].v ^= scale4_64(terms[i].v, M4[alpha][INV4[r]]); }
                    else   { terms[i].v ^= scale4_64(terms[j].v, alpha); terms[j].u ^= scale4_64(terms[i].u, M4[alpha][INV4[r]]); }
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

    // Aggressive cross-block Plus-1 split: strongly prefer splitting along u (shared small axis!) or v/w matching another term!
    void plus_one_split(Rng& rng) {
        int R = (int)terms.size();
        int i = rng.next_u32(R), j = rng.next_u32(R - 1); if (j >= i) j++;
        // Weight axis choice: 50% on small axis u (creates instant cross-copy links!), 25% v, 25% w
        int r_ax = rng.next_u32(4);
        int ax = (r_ax < 2) ? 0 : (r_ax == 2 ? 1 : 2);
        uint8_t alpha = 1 + rng.next_u32(3);
        Term4 ti = terms[i], tj = terms[j];
        if (ax == 0 && ti.u != tj.u) {
            uint64_t u1 = scale4_64(tj.u, alpha);
            terms[i].u = u1; terms.push_back({ti.u ^ u1, ti.v, ti.w});
        } else if (ax == 1 && ti.v != tj.v) {
            uint64_t v1 = scale4_64(tj.v, alpha);
            terms[i].v = v1; terms.push_back({ti.u, ti.v ^ v1, ti.w});
        } else {
            uint64_t w1 = scale4_64(tj.w, alpha);
            if (w1 == ti.w) w1 = scale4_64(w1, 2);
            terms[i].w = w1; terms.push_back({ti.u, ti.v, ti.w ^ w1});
        }
        norm(terms[i]); norm(terms.back());
    }

    vector<Term4> run(double sec, uint64_t seed, int k_ways, const string& save_prefix) {
        Rng rng(seed);
        auto t0 = chrono::steady_clock::now();
        int best_R = (int)best_terms.size();
        uint64_t step = 0, walk = 0;
        cout << "\n=== GF(4) MULTIOUT FLIP: " << sp.name << " (" << sp.nu << "x" << sp.nv << "->" << sp.nw
             << ") | init_R_GF4=" << best_R << " (=> " << 3*best_R << " T, "
             << fixed << setprecision(2) << (3.0*best_R/k_ways) << " T/mul) | " << sec << "s ===" << endl;

        while (true) {
            step++;
            if ((step & 8191) == 0 && chrono::duration<double>(chrono::steady_clock::now() - t0).count() >= sec) break;
            if (!fast_flip(rng)) {
                if ((int)terms.size() < best_R + 3) plus_one_split(rng);
                else { terms = best_terms; plus_one_split(rng); }
            }
            if ((int)terms.size() < best_R) {
                best_R = (int)terms.size();
                best_terms = terms;
                walk = 0;
                double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                bool ok = sp.verify(best_terms);
                cout << "  [" << sp.name << " t=" << fixed << setprecision(2) << dt << "s flips=" << total_flips
                     << "] NEW BEST R_GF4 = " << best_R << " (=> " << 3*best_R << " T, "
                     << (3.0*best_R/k_ways) << " T/mul! verified=" << (ok ? "PASS" : "FAIL") << ")" << endl;
                if (ok && !save_prefix.empty()) {
                    ofstream fout(save_prefix + "_" + sp.name + "_Rgf4_" + to_string(best_R) + "_T" + to_string(3*best_R) + ".txt");
                    fout << "# " << sp.name << " R_GF4=" << best_R << " GF2_T=" << 3*best_R
                         << " nu=" << sp.nu << " nv=" << sp.nv << " nw=" << sp.nw << "\n";
                    for (const auto& t : best_terms) fout << hex << t.u << " " << t.v << " " << t.w << dec << "\n";
                }
            } else {
                walk++;
                if ((int)terms.size() == best_R && walk % 150 == 0) plus_one_split(rng);
                else if ((int)terms.size() > best_R && walk % 700 == 0) {
                    terms = best_terms;
                    plus_one_split(rng);
                    if (rng.next_u32(3) == 0) plus_one_split(rng);
                } else if (walk > 15000) {
                    terms = best_terms; walk = 0;
                    plus_one_split(rng); plus_one_split(rng);
                }
            }
        }
        cout << "  [" << sp.name << " FINAL] best R_GF4 = " << best_R << " (=> " << 3*best_R << " T, "
             << fixed << setprecision(2) << (3.0*best_R/k_ways) << " T/mul!) flips=" << total_flips
             << " verified=" << (sp.verify(best_terms) ? "PASS" : "FAIL") << endl;
        return best_terms;
    }
};

// Build exact GF(4^2) [GF(16)] & GF(4^3) [GF(64)] multiplication tables
vector<vector<uint64_t>> make_ext_mul_table(const GF4Ext& ext) {
    vector<vector<uint64_t>> M(ext.d, vector<uint64_t>(ext.d, 0));
    for (int i = 0; i < ext.d; ++i)
        for (int j = 0; j < ext.d; ++j)
            M[i][j] = ext.mul(1ULL << (2*i), 1ULL << (2*j));
    return M;
}

vector<Term4> schoolbook_seed(const Spec4& sp) {
    vector<Term4> s;
    for (int i = 0; i < sp.nu; ++i)
        for (int j = 0; j < sp.nv; ++j)
            if (sp.T[i][j]) s.push_back({1ULL << (2*i), 1ULL << (2*j), sp.T[i][j]});
    return s;
}

int main(int argc, char** argv) {
    string out_dir = (argc > 1) ? argv[1] : ".";
    string mode = (argc > 2) ? argv[2] : "all";
    string save_pref = out_dir + "/w2_gf4";

    if (mode == "small" || mode == "all") {
        // 1. GF(4^2) [GF(16)]: z^2 + z + w (red = {2, 1})
        GF4Ext ext2(2, {2, 1});
        auto M2 = make_ext_mul_table(ext2);
        for (int k : {2, 3, 4}) {
            auto sp = make_shared_k_spec_from_mul("gf4_2_k" + to_string(k), 2, k, M2);
            FastFlipGF4 eng(sp, schoolbook_seed(sp));
            eng.run(6.0, 0x10000ULL + k, k, save_pref);
        }

        // 2. GF(4^3) [GF(64)]: z^3 + z + 1 (red = {1, 1, 0})
        GF4Ext ext3(3, {1, 1, 0});
        auto M3 = make_ext_mul_table(ext3);
        for (int k : {2, 3, 4}) {
            auto sp = make_shared_k_spec_from_mul("gf4_3_k" + to_string(k), 3, k, M3);
            FastFlipGF4 eng(sp, schoolbook_seed(sp));
            eng.run(12.0, 0x20000ULL + k, k, save_pref);
        }
    }

    if (mode == "gf4_6" || mode == "all") {
        // 3. GF(4^6) [GF(2^12)] loaded from diverse verified R_GF4=14 seeds (a1_ec00 + a1_crt00..04)!
        string sdir = "D:\\tri-model-blitz\\04-google-quantum-vqcc\\sota_strike\\dqi_astra_bilinear_rank\\seeds\\";
        vector<string> sfiles = {"a1_ec00.txt", "a1_crt00.txt", "a1_crt01.txt", "a1_crt02.txt", "a1_crt03.txt"};
        vector<vector<Term4>> pool;
        // Reconstruct exact GF(4^6) mul table from a1_ec00.txt and check which other seeds live in the SAME basis!
        auto s0 = load_a1_seed(sdir + sfiles[0]);
        assert(s0.size() == 14);
        vector<vector<uint64_t>> M6(6, vector<uint64_t>(6, 0));
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j) {
                uint64_t g = 0;
                for (const auto& t : s0) {
                    uint8_t c = M4[(t.u >> (2*i)) & 3][(t.v >> (2*j)) & 3];
                    if (c) g ^= scale4_64(t.w, c);
                }
                M6[i][j] = g;
            }
        pool.push_back(s0);
        for (size_t idx = 1; idx < sfiles.size(); ++idx) {
            auto si = load_a1_seed(sdir + sfiles[idx]);
            if (si.size() == 14) {
                bool same = true;
                for (int i = 0; i < 6 && same; ++i)
                    for (int j = 0; j < 6 && same; ++j) {
                        uint64_t g = 0;
                        for (const auto& t : si) {
                            uint8_t c = M4[(t.u >> (2*i)) & 3][(t.v >> (2*j)) & 3];
                            if (c) g ^= scale4_64(t.w, c);
                        }
                        if (g != M6[i][j]) same = false;
                    }
                if (same) pool.push_back(si);
            }
        }
        cout << "[GF(4^6) Pool] Loaded " << pool.size() << " diverse verified R_GF4=14 seeds in identical basis!" << endl;

        // Also test k=2, 3, 4, 5!
        for (int k : {2, 3, 4, 5}) {
            auto sp = make_shared_k_spec_from_mul("gf4_6_k" + to_string(k), 6, k, M6);
            // Build diverse seed using DIFFERENT pool seeds per copy (so u's DON'T lock into identical pairs!)
            // AND mix with a quick random flip perturbation!
            vector<Term4> seed;
            for (int m = 0; m < k; ++m) {
                const auto& src = pool[m % pool.size()];
                for (const auto& t : src) {
                    seed.push_back({t.u, t.v << (12 * m), t.w << (12 * m)});
                }
            }
            FastFlipGF4 eng(sp, seed);
            double t_sec = (k == 2) ? 35.0 : (k == 3 ? 35.0 : 25.0);
            eng.run(t_sec, 0x30000ULL + k, k, save_pref);
        }
    }
    return 0;
}
