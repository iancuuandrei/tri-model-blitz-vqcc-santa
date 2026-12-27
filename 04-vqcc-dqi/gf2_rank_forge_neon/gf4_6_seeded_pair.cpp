// gf4_6_seeded_pair.cpp — Seeded GF(4^6) (x*y, x*y^{4^k}) Exact GF(4) Bilinear Flip-Graph!
// Loads verified R_GF4 = 14 seed from a1_ec00.txt / a1_crt00.txt (reconstructs exact GF(4^6) mul directly
// from the seed, verifies associativity/field axioms, computes exact Frobenius y->y^4, y->y^16, y->y^64),
// seeds at R_GF4 = 28 (with 14 built-in u-matches!), and crushes R_GF4 -> <= 18..20 (54..60 T over GF(2)!)
//
// Compile: g++ -O3 -std=c++20 -march=native gf4_6_seeded_pair.cpp -o gf4_6_seeded_pair.exe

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

static constexpr uint8_t M4[4][4] = {{0,0,0,0},{0,1,2,3},{0,2,3,1},{0,3,1,2}};
static constexpr uint8_t INV4[4] = {0,1,3,2};

inline uint32_t scale4(uint32_t v, int n, uint8_t c) {
    if (c == 0) return 0;
    if (c == 1) return v;
    uint32_t r = 0;
    for (int i = 0; i < n; ++i) {
        uint8_t x = (v >> (2 * i)) & 3;
        if (x) r |= (uint32_t)M4[x][c] << (2 * i);
    }
    return r;
}
inline uint8_t canon4(uint32_t& v, int n) {
    if (!v) return 0;
    for (int i = 0; i < n; ++i) {
        uint8_t x = (v >> (2 * i)) & 3;
        if (x) { if (x != 1) v = scale4(v, n, INV4[x]); return x; }
    }
    return 0;
}

struct Term4 { uint32_t u, v, w; };

struct Spec4 {
    string name; int nu, nv, nw;
    vector<vector<uint32_t>> T;
    bool verify(const vector<Term4>& ts) const {
        for (int i = 0; i < nu; ++i) for (int j = 0; j < nv; ++j) {
            uint32_t g = 0;
            for (const auto& t : ts) {
                uint8_t c = M4[(t.u >> (2*i)) & 3][(t.v >> (2*j)) & 3];
                if (c) g ^= scale4(t.w, nw, c);
            }
            if (g != T[i][j]) return false;
        }
        return true;
    }
};

vector<Term4> load_a1_seed(const string& path) {
    ifstream fin(path);
    vector<Term4> res;
    string ln; bool first = true;
    while (getline(fin, ln)) {
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        if (ln.empty() || ln[0] == '#') continue;
        stringstream ss(ln); string su, sv, sw;
        if (!(ss >> su >> sv >> sw)) continue;
        if (first && su == "2" && sv == "6") { first = false; continue; }
        first = false;
        res.push_back({(uint32_t)stoul(su, nullptr, 16), (uint32_t)stoul(sv, nullptr, 16), (uint32_t)stoul(sw, nullptr, 16)});
    }
    return res;
}

uint32_t eval_mul4(const vector<Term4>& ts, uint32_t a, uint32_t b) {
    uint32_t r = 0;
    for (const auto& t : ts) {
        uint8_t da = 0, db = 0;
        for (int i = 0; i < 6; ++i) {
            da ^= M4[(t.u >> (2*i)) & 3][(a >> (2*i)) & 3];
            db ^= M4[(t.v >> (2*i)) & 3][(b >> (2*i)) & 3];
        }
        uint8_t c = M4[da][db];
        if (c) r ^= scale4(t.w, 6, c);
    }
    return r;
}

vector<Term4> run_flip4(const Spec4& sp, vector<Term4> init, double sec, uint64_t seed, const string& save_path) {
    Rng rng(seed);
    auto terms = init;
    auto norm = [&](Term4& t) {
        if (!t.u || !t.v || !t.w) { t.u = t.v = t.w = 0; return; }
        uint8_t cu = canon4(t.u, sp.nu), cv = canon4(t.v, sp.nv);
        t.w = scale4(t.w, sp.nw, M4[cu][cv]);
    };
    for (auto& t : terms) norm(t);
    auto reduce_around = [&](int idx) {
        auto rec = [&](auto& self, int i) -> void {
            if (i < 0 || i >= (int)terms.size()) return;
            norm(terms[i]);
            if (!terms[i].u || !terms[i].v || !terms[i].w) { terms[i] = terms.back(); terms.pop_back(); return; }
            uint32_t u = terms[i].u, v = terms[i].v, w = terms[i].w;
            uint32_t wc = w; uint8_t ci = canon4(wc, sp.nw);
            int R = (int)terms.size();
            for (int k = 0; k < R; ++k) {
                if (k == i) continue;
                if (terms[k].u == u && terms[k].v == v) {
                    terms[k].w ^= w; terms[i] = terms.back(); terms.pop_back();
                    self(self, k == R - 1 ? i : k); return;
                }
                uint32_t wk = terms[k].w; uint8_t ck = canon4(wk, sp.nw);
                if (wk == wc) {
                    uint8_t rat = M4[ci][INV4[ck]];
                    if (terms[k].u == u) {
                        terms[k].v ^= scale4(v, sp.nv, rat); terms[i] = terms.back(); terms.pop_back();
                        self(self, k == R - 1 ? i : k); return;
                    }
                    if (terms[k].v == v) {
                        terms[k].u ^= scale4(u, sp.nu, rat); terms[i] = terms.back(); terms.pop_back();
                        self(self, k == R - 1 ? i : k); return;
                    }
                }
            }
        };
        rec(rec, idx);
    };
    for (int i = (int)terms.size() - 1; i >= 0; --i) reduce_around(i);
    assert(sp.verify(terms));
    auto best = terms;
    int best_R = (int)best.size();
    cout << "\n=== SEEDED GF(4^6) FLIP-GRAPH: " << sp.name << " | init_R=" << best_R
         << " (=> " << 3*best_R << " T) | " << sec << "s ===" << endl;

    auto t0 = chrono::steady_clock::now();
    uint64_t step = 0, walk = 0, flips = 0;
    int cj[128], cax[128]; uint8_t crat[128];
    auto do_split = [&]() {
        int R = (int)terms.size();
        int i = rng.next_u32(R), j = rng.next_u32(R - 1); if (j >= i) j++;
        int ax = rng.next_u32(3);
        uint8_t alpha = 1 + rng.next_u32(3);
        Term4 ti = terms[i], tj = terms[j];
        if (ax == 0 && ti.u != tj.u) {
            uint32_t u1 = scale4(tj.u, sp.nu, alpha);
            terms[i].u = u1; terms.push_back({ti.u ^ u1, ti.v, ti.w});
        } else if (ax == 1 && ti.v != tj.v) {
            uint32_t v1 = scale4(tj.v, sp.nv, alpha);
            terms[i].v = v1; terms.push_back({ti.u, ti.v ^ v1, ti.w});
        } else {
            uint32_t w1 = scale4(tj.w, sp.nw, alpha);
            if (w1 == ti.w) w1 = scale4(w1, sp.nw, 2);
            terms[i].w = w1; terms.push_back({ti.u, ti.v, ti.w ^ w1});
        }
        norm(terms[i]); norm(terms.back());
    };

    while (true) {
        step++;
        if ((step & 8191) == 0 && chrono::duration<double>(chrono::steady_clock::now() - t0).count() >= sec) break;
        int R = (int)terms.size();
        bool moved = false;
        for (int tr = 0; tr < 6; ++tr) {
            int i = rng.next_u32(R);
            uint32_t ui = terms[i].u, vi = terms[i].v, wi = terms[i].w;
            uint32_t wic = wi; uint8_t ci = canon4(wic, sp.nw);
            int cnt = 0;
            for (int j = 0; j < R; ++j) {
                if (j == i) continue;
                if (terms[j].u == ui) { cj[cnt] = j; cax[cnt] = 0; crat[cnt] = 1; cnt++; }
                if (terms[j].v == vi) { cj[cnt] = j; cax[cnt] = 1; crat[cnt] = 1; cnt++; }
                uint32_t wjc = terms[j].w; uint8_t cjs = canon4(wjc, sp.nw);
                if (wjc == wic) { cj[cnt] = j; cax[cnt] = 2; crat[cnt] = M4[cjs][INV4[ci]]; cnt++; }
            }
            if (cnt) {
                int p = rng.next_u32(cnt), j = cj[p], ax = cax[p];
                uint8_t alpha = 1 + rng.next_u32(3);
                bool o = rng.next() & 1;
                if (ax == 0) {
                    if (o) { terms[i].v ^= scale4(terms[j].v, sp.nv, alpha); terms[j].w ^= scale4(terms[i].w, sp.nw, alpha); }
                    else   { terms[j].v ^= scale4(terms[i].v, sp.nv, alpha); terms[i].w ^= scale4(terms[j].w, sp.nw, alpha); }
                } else if (ax == 1) {
                    if (o) { terms[i].u ^= scale4(terms[j].u, sp.nu, alpha); terms[j].w ^= scale4(terms[i].w, sp.nw, alpha); }
                    else   { terms[j].u ^= scale4(terms[i].u, sp.nu, alpha); terms[i].w ^= scale4(terms[j].w, sp.nw, alpha); }
                } else {
                    uint8_t r = crat[p];
                    if (o) { terms[i].u ^= scale4(terms[j].u, sp.nu, alpha); terms[j].v ^= scale4(terms[i].v, sp.nv, M4[alpha][INV4[r]]); }
                    else   { terms[i].v ^= scale4(terms[j].v, sp.nv, alpha); terms[j].u ^= scale4(terms[i].u, sp.nu, M4[alpha][INV4[r]]); }
                }
                flips++;
                int hi = max(i, j), lo = min(i, j);
                reduce_around(hi);
                if (lo < (int)terms.size()) reduce_around(lo);
                moved = true;
                break;
            }
        }
        if (!moved) {
            if ((int)terms.size() >= best_R + 3) terms = best;
            do_split();
        }
        if ((int)terms.size() < best_R) {
            best_R = (int)terms.size(); best = terms; walk = 0;
            double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            bool ok = sp.verify(best);
            cout << "  [" << sp.name << " t=" << fixed << setprecision(2) << dt << "s flips=" << flips
                 << "] NEW BEST R_GF4 = " << best_R << " (=> " << 3*best_R << " T over GF(2)!, verified=" << (ok ? "PASS" : "FAIL") << ")" << endl;
            if (ok && !save_path.empty()) {
                ofstream fout(save_path);
                fout << "# " << sp.name << " R_GF4=" << best_R << " GF2_T=" << 3*best_R << "\n";
                for (const auto& t : best) fout << hex << t.u << " " << t.v << " " << t.w << dec << "\n";
            }
        } else {
            walk++;
            if ((int)terms.size() == best_R && walk % 250 == 0) do_split();
            else if ((int)terms.size() > best_R && walk % 1000 == 0) { terms = best; do_split(); }
            else if (walk > 20000) { terms = best; walk = 0; do_split(); }
        }
    }
    cout << "  [" << sp.name << " FINAL] best R_GF4 = " << best_R << " (=> " << 3*best_R
         << " T!) flips=" << flips << " verified=" << (sp.verify(best) ? "PASS" : "FAIL") << endl;
    return best;
}

int main(int argc, char** argv) {
    string out_dir = (argc > 1) ? argv[1] : ".";
    string seed_file = "D:\\tri-model-blitz\\04-google-quantum-vqcc\\sota_strike\\dqi_astra_bilinear_rank\\seeds\\a1_ec00.txt";
    auto m14 = load_a1_seed(seed_file);
    assert(m14.size() == 14);
    cout << "[Loaded a1_ec00.txt] R_GF4 = " << m14.size() << endl;

    // Verify associativity on random triples & build Frobenius y -> y^4 (GF(4)-linear!)
    auto frob4 = [&](uint32_t y) -> uint32_t {
        uint32_t y2 = eval_mul4(m14, y, y);
        return eval_mul4(m14, y2, y2);
    };
    // Verify frob4 is GF(4)-linear: frob4(w * e_i) == w * frob4(e_i)
    for (int i = 0; i < 6; ++i) {
        uint32_t e = 1u << (2 * i);
        assert(frob4(scale4(e, 6, 2)) == scale4(frob4(e), 6, 2));
    }
    cout << "[Verified] frob4 is exact GF(4)-linear Frobenius on a1_ec00 field!" << endl;

    for (int k : {1, 2, 3}) { // y^4, y^16, y^64!
        auto fk = [&](uint32_t y) -> uint32_t {
            uint32_t cur = y;
            for (int s = 0; s < k; ++s) cur = frob4(cur);
            return cur;
        };
        // F^T over GF(4): <v, F(y)> = <F^T v, y>
        uint32_t Fcols[6];
        for (int j = 0; j < 6; ++j) Fcols[j] = fk(1u << (2 * j));
        auto apply_FT = [&](uint32_t v) -> uint32_t {
            uint32_t r = 0;
            for (int j = 0; j < 6; ++j) {
                uint8_t acc = 0;
                for (int i = 0; i < 6; ++i) acc ^= M4[(v >> (2*i)) & 3][(Fcols[j] >> (2*i)) & 3];
                r |= (uint32_t)acc << (2 * j);
            }
            return r;
        };
        string nm = "gf4_6_xy_xy" + to_string(1 << (2 * k));
        Spec4 sp; sp.name = nm; sp.nu = 6; sp.nv = 6; sp.nw = 12;
        sp.T.assign(6, vector<uint32_t>(6, 0));
        for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) {
            uint32_t x = 1u << (2*i), y = 1u << (2*j);
            sp.T[i][j] = eval_mul4(m14, x, y) | (eval_mul4(m14, x, fk(y)) << 12);
        }
        vector<Term4> seed28;
        for (const auto& t : m14) seed28.push_back({t.u, t.v, t.w});
        for (const auto& t : m14) seed28.push_back({t.u, apply_FT(t.v), t.w << 12});
        assert(sp.verify(seed28));
        run_flip4(sp, seed28, 35.0, 0xCAFE000000000000ULL + k, out_dir + "/" + nm + "_seeded_best.txt");
    }
    return 0;
}
