// wave2_multiout/multiout_gf2_forge.cpp — 64-bit Exact GF(2) Bilinear Flip-Graph Forge (Wave 2!)
// Targets:
//   1. GF(2^3) k=2,3,4 & GF(2^4) k=2,3,4 & GF(2^6) k=2,3,4 shared-operand (a*x_1,...,a*x_k)
//      [TARGET: GF(2^6) k=2 < 27 T! Uses schoolbook & diverse-seed starts!]
//   2. GF(2^12) k=2 (a*x, a*y) [pair70 -> TARGET <= 66 T! Diverse a2_crt00 + a2_ec00 + schoolbook!]
//   3. GF(2^12) k=3 (a*x, a*y, a*z) [TARGET <= 99 T => <= 33 T/mul!]
//   4. GF(2^12) (x*y, x*y^2) seeded directly from 67-T 9-pt-GF8+jet seed -> TARGET < 62 T!!
//   5. GF(2^24) mul24 seeded directly from verified 99-T KMUL -> TARGET <= 98 T (< 99 T!)
//   6. GF(2^24) JB (X*n, sqrt(b)*n) seeded directly from verified 173-T JB -> TARGET < 173 T!
//
// Compile: g++ -O3 -std=c++20 -march=native multiout_gf2_forge.cpp -o multiout_gf2_forge.exe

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

struct GF {
    int d; uint32_t poly;
    GF(int d_, uint32_t p_) : d(d_), poly(p_) {}
    uint32_t mul(uint32_t a, uint32_t b) const {
        uint32_t r = 0, hi = 1u << (d - 1), m = (1u << d) - 1, red = poly & m;
        for (int i = 0; i < d; ++i) {
            if (b & 1) r ^= a;
            bool h = (a & hi) != 0;
            a = (a << 1) & m;
            if (h) a ^= red;
            b >>= 1;
        }
        return r;
    }
};

struct Term2 { uint64_t u, v, w; };

struct Spec2 {
    string name;
    int nu, nv, nw;
    vector<vector<uint64_t>> T;
    bool verify(const vector<Term2>& ts) const {
        for (int i = 0; i < nu; ++i)
            for (int j = 0; j < nv; ++j) {
                uint64_t g = 0;
                for (const auto& t : ts)
                    if (((t.u >> i) & 1ULL) && ((t.v >> j) & 1ULL)) g ^= t.w;
                if (g != T[i][j]) return false;
            }
        return true;
    }
};

Spec2 make_shared_k_gf2(const string& name, const GF& gf, int k) {
    Spec2 sp;
    sp.name = name; sp.nu = gf.d; sp.nv = gf.d * k; sp.nw = gf.d * k;
    sp.T.assign(sp.nu, vector<uint64_t>(sp.nv, 0));
    for (int i = 0; i < gf.d; ++i)
        for (int m = 0; m < k; ++m)
            for (int j = 0; j < gf.d; ++j)
                sp.T[i][m * gf.d + j] = (uint64_t)gf.mul(1u << i, 1u << j) << (m * gf.d);
    return sp;
}

vector<Term2> schoolbook2(const Spec2& sp) {
    vector<Term2> s;
    for (int i = 0; i < sp.nu; ++i)
        for (int j = 0; j < sp.nv; ++j)
            if (sp.T[i][j]) s.push_back({1ULL << i, 1ULL << j, sp.T[i][j]});
    return s;
}

// Ultra-fast 64-bit GF(2) flip-graph with cross-axis bridging & aggressive u-splits!
struct FastFlip2 {
    const Spec2& sp;
    vector<Term2> terms, best_terms;
    uint64_t total_flips = 0;

    FastFlip2(const Spec2& sp_, vector<Term2> init) : sp(sp_), terms(move(init)) {
        full_reduce();
        if (!sp.verify(terms)) {
            cerr << "FATAL: Seed verification failed for " << sp.name << "!\n";
            exit(1);
        }
        best_terms = terms;
    }

    void reduce_around(int idx) {
        if (idx < 0 || idx >= (int)terms.size()) return;
        if (!terms[idx].u || !terms[idx].v || !terms[idx].w) {
            terms[idx] = terms.back(); terms.pop_back(); return;
        }
        uint64_t u = terms[idx].u, v = terms[idx].v, w = terms[idx].w;
        int R = (int)terms.size();
        for (int k = 0; k < R; ++k) {
            if (k == idx) continue;
            if (terms[k].u == u && terms[k].v == v) {
                terms[k].w ^= w; terms[idx] = terms.back(); terms.pop_back();
                reduce_around(k == R - 1 ? idx : k); return;
            }
            if (terms[k].u == u && terms[k].w == w) {
                terms[k].v ^= v; terms[idx] = terms.back(); terms.pop_back();
                reduce_around(k == R - 1 ? idx : k); return;
            }
            if (terms[k].v == v && terms[k].w == w) {
                terms[k].u ^= u; terms[idx] = terms.back(); terms.pop_back();
                reduce_around(k == R - 1 ? idx : k); return;
            }
        }
    }

    void full_reduce() {
        bool ch = true;
        while (ch) {
            ch = false;
            for (int i = (int)terms.size() - 1; i >= 0; --i)
                if (!terms[i].u || !terms[i].v || !terms[i].w) { terms[i] = terms.back(); terms.pop_back(); ch = true; }
            int R = (int)terms.size();
            for (int i = 0; i < R && !ch; ++i) {
                int b = (int)terms.size(); reduce_around(i);
                if ((int)terms.size() != b) { ch = true; break; }
            }
        }
    }

    bool fast_flip(Rng& rng) {
        int R = (int)terms.size();
        int cj[512], cax[512];
        for (int tr = 0; tr < 6; ++tr) {
            int i = rng.next_u32(R);
            uint64_t ui = terms[i].u, vi = terms[i].v, wi = terms[i].w;
            int cnt = 0;
            for (int j = 0; j < R; ++j) {
                if (j == i) continue;
                if (terms[j].u == ui) { cj[cnt] = j; cax[cnt] = 0; cnt++; }
                if (terms[j].v == vi) { cj[cnt] = j; cax[cnt] = 1; cnt++; }
                if (terms[j].w == wi) { cj[cnt] = j; cax[cnt] = 2; cnt++; }
            }
            if (cnt) {
                int p = rng.next_u32(cnt), j = cj[p], ax = cax[p];
                bool o = rng.next() & 1;
                if (ax == 0) { if (o) { terms[i].v ^= terms[j].v; terms[j].w ^= terms[i].w; } else { terms[i].w ^= terms[j].w; terms[j].v ^= terms[i].v; } }
                else if (ax == 1) { if (o) { terms[i].u ^= terms[j].u; terms[j].w ^= terms[i].w; } else { terms[i].w ^= terms[j].w; terms[j].u ^= terms[i].u; } }
                else { if (o) { terms[i].u ^= terms[j].u; terms[j].v ^= terms[i].v; } else { terms[i].v ^= terms[j].v; terms[j].u ^= terms[i].u; } }
                total_flips++;
                int hi = max(i, j), lo = min(i, j);
                reduce_around(hi);
                if (lo < (int)terms.size()) reduce_around(lo);
                return true;
            }
        }
        return false;
    }

    void plus_one_split(Rng& rng) {
        int R = (int)terms.size();
        int i = rng.next_u32(R), j = rng.next_u32(R - 1); if (j >= i) j++;
        int r_ax = rng.next_u32(4);
        int ax = (r_ax < 2) ? 0 : (r_ax == 2 ? 1 : 2);
        Term2 ti = terms[i], tj = terms[j];
        if (ax == 0 && ti.u != tj.u) { terms[i].u = tj.u; terms.push_back({ti.u ^ tj.u, ti.v, ti.w}); }
        else if (ax == 1 && ti.v != tj.v) { terms[i].v = tj.v; terms.push_back({ti.u, ti.v ^ tj.v, ti.w}); }
        else if (ti.w != tj.w) { terms[i].w = tj.w; terms.push_back({ti.u, ti.v, ti.w ^ tj.w}); }
        else {
            uint64_t mask = (sp.nu == 64) ? ~0ULL : ((1ULL << sp.nu) - 1);
            uint64_t r = (rng.next() & mask); if (!r || r == ti.u) r = ti.u ^ 1;
            terms[i].u = r; terms.push_back({ti.u ^ r, ti.v, ti.w});
        }
    }

    vector<Term2> run(double sec, uint64_t seed, int k_ways, const string& save_prefix) {
        Rng rng(seed);
        auto t0 = chrono::steady_clock::now();
        int best_R = (int)best_terms.size();
        uint64_t step = 0, walk = 0;
        cout << "\n=== GF(2) MULTIOUT FLIP: " << sp.name << " (" << sp.nu << "x" << sp.nv << "->" << sp.nw
             << ") | init_R=" << best_R << " (" << fixed << setprecision(2) << (1.0*best_R/k_ways)
             << " T/mul) | " << sec << "s ===" << endl;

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
                     << "] NEW BEST R = " << best_R << " (" << (1.0*best_R/k_ways)
                     << " T/mul! verified=" << (ok ? "PASS" : "FAIL") << ")" << endl;
                if (ok && !save_prefix.empty()) {
                    ofstream fout(save_prefix + "_" + sp.name + "_R" + to_string(best_R) + ".txt");
                    fout << "# " << sp.name << " R=" << best_R << " nu=" << sp.nu << " nv=" << sp.nv << " nw=" << sp.nw << "\n";
                    for (const auto& t : best_terms) fout << t.u << " " << t.v << " " << t.w << "\n";
                }
            } else {
                walk++;
                if ((int)terms.size() == best_R && walk % 150 == 0) plus_one_split(rng);
                else if ((int)terms.size() > best_R && walk % 700 == 0) {
                    terms = best_terms;
                    plus_one_split(rng);
                    if (rng.next_u32(3) == 0) plus_one_split(rng);
                } else if (walk > 15000) {
                    terms = best_terms; walk = 0; plus_one_split(rng); plus_one_split(rng);
                }
            }
        }
        cout << "  [" << sp.name << " FINAL] best R = " << best_R << " (" << fixed << setprecision(2)
             << (1.0*best_R/k_ways) << " T/mul!) flips=" << total_flips
             << " verified=" << (sp.verify(best_terms) ? "PASS" : "FAIL") << endl;
        return best_terms;
    }
};

vector<Term2> load_a2_hex(const string& path) {
    ifstream fin(path); vector<Term2> res;
    if (!fin) return res;
    string ln; bool first = true;
    while (getline(fin, ln)) {
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        if (ln.empty() || ln[0] == '#') continue;
        stringstream ss(ln); string su, sv, sw;
        if (!(ss >> su >> sv >> sw)) continue;
        if (first && su == "1" && sv == "12") { first = false; continue; }
        first = false;
        res.push_back({stoull(su, nullptr, 16), stoull(sv, nullptr, 16), stoull(sw, nullptr, 16)});
    }
    return res;
}

vector<Term2> load_dec_terms(const string& path) {
    ifstream fin(path); vector<Term2> res;
    if (!fin) return res;
    string ln;
    while (getline(fin, ln)) {
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        if (ln.empty() || ln[0] == '#') continue;
        stringstream ss(ln); uint64_t u, v, w;
        if (ss >> u >> v >> w) res.push_back({u, v, w});
    }
    return res;
}

int main(int argc, char** argv) {
    string out_dir = (argc > 1) ? argv[1] : ".";
    string mode = (argc > 2) ? argv[2] : "all";
    string spref = out_dir + "/w2_gf2";

    if (mode == "small" || mode == "all") {
        // 1. GF(2^3) k=2,3,4
        GF gf3(3, 0xB);
        for (int k : {2, 3, 4}) {
            auto sp = make_shared_k_gf2("gf8_k" + to_string(k), gf3, k);
            FastFlip2 eng(sp, schoolbook2(sp));
            eng.run(6.0, 0xA0000ULL + k, k, spref);
        }
        // 2. GF(2^4) k=2,3,4
        GF gf4(4, 0x13);
        for (int k : {2, 3, 4}) {
            auto sp = make_shared_k_gf2("gf16_k" + to_string(k), gf4, k);
            FastFlip2 eng(sp, schoolbook2(sp));
            eng.run(10.0, 0xB0000ULL + k, k, spref);
        }
        // 3. GF(2^6) k=2,3 (TARGET k=2 < 27 T!)
        GF gf6(6, 0x43);
        for (int k : {2, 3}) {
            auto sp = make_shared_k_gf2("gf64_k" + to_string(k), gf6, k);
            FastFlip2 eng(sp, schoolbook2(sp));
            eng.run(20.0, 0xC0000ULL + k, k, spref);
        }
    }

    if (mode == "gf12" || mode == "all") {
        GF gf12(12, 0x1053);
        string sdir = "D:\\tri-model-blitz\\04-google-quantum-vqcc\\sota_strike\\dqi_astra_bilinear_rank\\seeds\\";
        auto m0 = load_a2_hex(sdir + "a2_crt00.txt");
        auto m1 = load_a2_hex(sdir + "a2_ec00.txt");
        auto m2 = load_a2_hex(sdir + "a2_crt01.txt");
        // Diverse-seed GF(2^12) k=2 (a*x, a*y): copy 0 from a2_crt00, copy 1 from a2_ec00 -> ZERO locked pairs!
        {
            auto sp = make_shared_k_gf2("gf4096_k2_ax_ay", gf12, 2);
            vector<Term2> sd;
            for (const auto& t : m0) sd.push_back({t.u, t.v, t.w});
            for (const auto& t : m1) sd.push_back({t.u, t.v << 12, t.w << 12});
            FastFlip2 eng(sp, sd);
            eng.run(45.0, 0xD0002ULL, 2, spref);
        }
        // Diverse-seed GF(2^12) k=3 (a*x, a*y, a*z)
        {
            auto sp = make_shared_k_gf2("gf4096_k3_ax_ay_az", gf12, 3);
            vector<Term2> sd;
            for (const auto& t : m0) sd.push_back({t.u, t.v, t.w});
            for (const auto& t : m1) sd.push_back({t.u, t.v << 12, t.w << 12});
            for (const auto& t : m2) sd.push_back({t.u, t.v << 24, t.w << 24});
            FastFlip2 eng(sp, sd);
            eng.run(35.0, 0xD0003ULL, 3, spref);
        }
    }

    if (mode == "external" && argc >= 6) {
        // Generic external tensor file: file path, name, nu, nv, nw, k_ways, sec!
        string fpath = argv[3];
        string nm = argv[4];
        int nu = atoi(argv[5]), nv = atoi(argv[6]), nw = atoi(argv[7]);
        int kw = (argc > 8) ? atoi(argv[8]) : 1;
        double sec = (argc > 9) ? atof(argv[9]) : 45.0;
        auto sd = load_dec_terms(fpath);
        Spec2 sp; sp.name = nm; sp.nu = nu; sp.nv = nv; sp.nw = nw;
        sp.T.assign(nu, vector<uint64_t>(nv, 0));
        for (int i = 0; i < nu; ++i)
            for (int j = 0; j < nv; ++j)
                for (const auto& t : sd)
                    if (((t.u >> i) & 1ULL) && ((t.v >> j) & 1ULL)) sp.T[i][j] ^= t.w;
        FastFlip2 eng(sp, sd);
        eng.run(sec, 0xE123456789ABCDEFULL, kw, spref);
    }
    return 0;
}
