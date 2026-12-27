// C++20 Exact GF(4) & GF(8) Frobenius-Pair Flip+Plus+LDR Crusher!
// Attacks:
//   1. GF(8^4) (x*y, x*y^8)  [4x4->8 over GF(8), lifts to GF(2^12) at 6*R_GF8 Toffolis! Target R<=9..10 => 54..60T!]
//   2. GF(8^4) (x*y, x*y^64) [4x4->8 over GF(8), lifts to GF(2^12) at 6*R_GF8 Toffolis! Check R<=9 => 54T!]
//   3. GF(4^6) (x*y, x*y^4)  [6x6->12 over GF(4), lifts to GF(2^12) at 3*R_GF4 Toffolis! Target R<=19..20 => 57..60T!]
//   4. GF(4^6) (x*y, x*y^16) [6x6->12 over GF(4), lifts to GF(2^12) at 3*R_GF4 Toffolis! Beat Wave-1 63T -> <=60T!]
//   5. GF(8^2) (x*y, x*y^8)  [2x2->4 over GF(8), sanity/check R=4 => 24T vs Wave-1 23T!]
#include <bits/stdc++.h>
using namespace std;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline uint32_t next_u32(uint32_t n) { return (uint32_t)(((uint64_t)(uint32_t)next() * n) >> 32); }
};

// Generic GF(q) (q = 4 or q = 8, bits_per_elem = 2 or 3, packed in uint64_t!)
template<int Q, int B>
struct GFQ {
    static constexpr uint64_t EMASK = (1ULL << B) - 1;
    uint8_t mul_t[Q][Q]{};
    uint8_t inv_t[Q]{};

    GFQ() {
        int mod = (Q == 4) ? 0x7 : 0xB; // x^2+x+1 or x^3+x+1
        for (int a = 0; a < Q; ++a) {
            for (int b = 0; b < Q; ++b) {
                int r = 0, aa = a, bb = b;
                while (bb) {
                    if (bb & 1) r ^= aa;
                    bb >>= 1; aa <<= 1;
                    if (aa >= Q) aa ^= mod;
                }
                mul_t[a][b] = (uint8_t)r;
            }
        }
        inv_t[0] = 0;
        for (int a = 1; a < Q; ++a)
            for (int b = 1; b < Q; ++b)
                if (mul_t[a][b] == 1) inv_t[a] = (uint8_t)b;
    }

    inline uint64_t scale_vec(uint64_t v, uint8_t s, int len) const {
        if (s == 0) return 0ULL;
        if (s == 1) return v;
        uint64_t out = 0ULL;
        for (int i = 0; i < len; ++i) {
            uint8_t c = (uint8_t)((v >> (B * i)) & EMASK);
            if (c) out |= ((uint64_t)mul_t[c][s] << (B * i));
        }
        return out;
    }

    // Projective canonicalization: make lowest nonzero coordinate equal to 1; return (canon_vec, lead_scalar)
    inline pair<uint64_t, uint8_t> canon(uint64_t v, int len) const {
        if (!v) return {0ULL, 0};
        for (int i = 0; i < len; ++i) {
            uint8_t c = (uint8_t)((v >> (B * i)) & EMASK);
            if (c) return {scale_vec(v, inv_t[c], len), c};
        }
        return {0ULL, 0};
    }

    struct Term { uint64_t u, v, w; uint8_t s; }; // s * u (x) v (x) w with u, v, w canon!

    struct Spec {
        string name;
        int nu, nv, nw;
        vector<uint64_t> ref; // ref[i * nv + j] = packed nw-elem GF(Q) vector
        bool verify(const GFQ& gf, const vector<Term>& ts) const {
            vector<uint64_t> got(nu * nv, 0ULL);
            for (const auto& t : ts) {
                if (!t.u || !t.v || !t.w || !t.s) return false;
                for (int i = 0; i < nu; ++i) {
                    uint8_t ui = (uint8_t)((t.u >> (B * i)) & EMASK);
                    if (!ui) continue;
                    uint8_t sui = gf.mul_t[t.s][ui];
                    for (int j = 0; j < nv; ++j) {
                        uint8_t vj = (uint8_t)((t.v >> (B * j)) & EMASK);
                        if (!vj) continue;
                        uint8_t sc = gf.mul_t[sui][vj];
                        got[i * nv + j] ^= gf.scale_vec(t.w, sc, nw);
                    }
                }
            }
            return got == ref;
        }
    };

    struct Solver {
        const GFQ& gf;
        Spec sp;
        vector<Term> terms, best_terms;
        vector<vector<Term>> elite;
        uint64_t total_flips = 0, total_plus = 0;

        Solver(const GFQ& g, Spec s) : gf(g), sp(std::move(s)) {}

        inline void normalize(Term& t) const {
            if (!t.u || !t.v || !t.w || !t.s) { t.s = 0; return; }
            auto [cu, su] = gf.canon(t.u, sp.nu);
            auto [cv, sv] = gf.canon(t.v, sp.nv);
            auto [cw, sw] = gf.canon(t.w, sp.nw);
            t.u = cu; t.v = cv; t.w = cw;
            t.s = gf.mul_t[gf.mul_t[t.s][su]][gf.mul_t[sv][sw]];
        }

        inline void erase_term(int idx) { terms[idx] = terms.back(); terms.pop_back(); }

        bool reduce_around(int idx) {
            bool ch = false;
            while (idx < (int)terms.size()) {
                normalize(terms[idx]);
                if (!terms[idx].s) { erase_term(idx); ch = true; continue; }
                int R = (int)terms.size(), hit = -1, mode = -1;
                const Term& t = terms[idx];
                for (int j = 0; j < R; ++j) {
                    if (j == idx) continue;
                    bool eu = (terms[j].u == t.u), ev = (terms[j].v == t.v), ew = (terms[j].w == t.w);
                    if ((int)eu + (int)ev + (int)ew >= 2) {
                        hit = j;
                        if (eu && ev && ew) mode = 3;
                        else if (eu && ev) mode = 2;
                        else if (eu && ew) mode = 1;
                        else mode = 0;
                        break;
                    }
                }
                if (hit < 0) break;
                uint8_t s_i = t.s, s_j = terms[hit].s;
                if (mode == 3) {
                    terms[hit].s ^= s_i;
                } else if (mode == 2) {
                    // s_j * w_j + s_i * w_i = 1 * (s_j*w_j ^ s_i*w_i)
                    terms[hit].w = gf.scale_vec(terms[hit].w, s_j, sp.nw) ^ gf.scale_vec(t.w, s_i, sp.nw);
                    terms[hit].s = 1;
                } else if (mode == 1) {
                    terms[hit].v = gf.scale_vec(terms[hit].v, s_j, sp.nv) ^ gf.scale_vec(t.v, s_i, sp.nv);
                    terms[hit].s = 1;
                } else {
                    terms[hit].u = gf.scale_vec(terms[hit].u, s_j, sp.nu) ^ gf.scale_vec(t.u, s_i, sp.nu);
                    terms[hit].s = 1;
                }
                erase_term(idx);
                ch = true;
                if (hit == R - 1) hit = idx;
                idx = hit;
            }
            return ch;
        }

        void reduce_all() {
            for (int i = (int)terms.size() - 1; i >= 0; --i)
                if (i < (int)terms.size()) reduce_around(i);
        }

        // Exact GF(Q) flip: s_i A B C + s_j A E F = s_i A (B + lam E) C + s_j A E (F + (s_i*lam/s_j) C)
        bool fast_flip(Rng& rng) {
            int R = (int)terms.size();
            if (R < 2) return false;
            int cj[256]; uint8_t cax[256];
            for (int tries = 0; tries < 20; ++tries) {
                int i = rng.next_u32(R);
                uint64_t ui = terms[i].u, vi = terms[i].v, wi = terms[i].w;
                int cnt = 0;
                for (int j = 0; j < R; ++j) {
                    if (j == i) continue;
                    if (terms[j].u == ui) { cj[cnt] = j; cax[cnt] = 0; cnt++; }
                    if (terms[j].v == vi) { cj[cnt] = j; cax[cnt] = 1; cnt++; }
                    if (terms[j].w == wi) { cj[cnt] = j; cax[cnt] = 2; cnt++; }
                }
                if (!cnt) continue;
                int p = rng.next_u32(cnt), j = cj[p], ax = cax[p];
                uint8_t lam = (uint8_t)(1 + rng.next_u32(Q - 1));
                uint8_t si = terms[i].s, sj = terms[j].s;
                uint8_t mu = gf.mul_t[gf.mul_t[si][lam]][gf.inv_t[sj]]; // s_i * lam / s_j
                bool o = rng.next() & 1;
                if (ax == 0) {
                    if (o) { terms[i].v ^= gf.scale_vec(terms[j].v, lam, sp.nv); terms[j].w ^= gf.scale_vec(terms[i].w, mu, sp.nw); }
                    else   { terms[i].w ^= gf.scale_vec(terms[j].w, lam, sp.nw); terms[j].v ^= gf.scale_vec(terms[i].v, mu, sp.nv); }
                } else if (ax == 1) {
                    if (o) { terms[i].u ^= gf.scale_vec(terms[j].u, lam, sp.nu); terms[j].w ^= gf.scale_vec(terms[i].w, mu, sp.nw); }
                    else   { terms[i].w ^= gf.scale_vec(terms[j].w, lam, sp.nw); terms[j].u ^= gf.scale_vec(terms[i].u, mu, sp.nu); }
                } else {
                    if (o) { terms[i].u ^= gf.scale_vec(terms[j].u, lam, sp.nu); terms[j].v ^= gf.scale_vec(terms[i].v, mu, sp.nv); }
                    else   { terms[i].v ^= gf.scale_vec(terms[j].v, lam, sp.nv); terms[j].u ^= gf.scale_vec(terms[i].u, mu, sp.nu); }
                }
                total_flips++;
                int hi = max(i, j), lo = min(i, j);
                reduce_around(hi);
                if (lo < (int)terms.size()) reduce_around(lo);
                return true;
            }
            return false;
        }

        // Exact GF(Q) Plus-1 transition (char 2!):
        //   si A B C + sj D E F = si A (B + lam E) C + sj D E (F + mu C) + (si*lam*A + sj*mu*D) E C
        void plus_transition(Rng& rng) {
            int R = (int)terms.size();
            if (R < 2) return;
            int i = rng.next_u32(R), j = rng.next_u32(R - 1); if (j >= i) j++;
            Term ti = terms[i], tj = terms[j];
            uint8_t lam = (uint8_t)(1 + rng.next_u32(Q - 1));
            uint8_t mu  = (uint8_t)(1 + rng.next_u32(Q - 1));
            int perm = rng.next_u32(3); // pick which axis gets the linear combination (si*lam*A + sj*mu*D)
            Term t1 = ti, t2 = tj, t3{};
            uint8_t sl = gf.mul_t[ti.s][lam], sm = gf.mul_t[tj.s][mu];
            if (perm == 0) {
                t1.v ^= gf.scale_vec(tj.v, lam, sp.nv);
                t2.w ^= gf.scale_vec(ti.w, mu, sp.nw);
                t3 = {gf.scale_vec(ti.u, sl, sp.nu) ^ gf.scale_vec(tj.u, sm, sp.nu), tj.v, ti.w, 1};
            } else if (perm == 1) {
                t1.u ^= gf.scale_vec(tj.u, lam, sp.nu);
                t2.w ^= gf.scale_vec(ti.w, mu, sp.nw);
                t3 = {tj.u, gf.scale_vec(ti.v, sl, sp.nv) ^ gf.scale_vec(tj.v, sm, sp.nv), ti.w, 1};
            } else {
                t1.u ^= gf.scale_vec(tj.u, lam, sp.nu);
                t2.v ^= gf.scale_vec(ti.v, mu, sp.nv); // wait: check identity carefully!
                // si A B C + sj D E F = si (A + lam D) B C + sj D (E + mu B) F + D B (si*lam*C + sj*mu*F)!
                t2.v = tj.v ^ gf.scale_vec(ti.v, mu, sp.nv);
                t3 = {tj.u, ti.v, gf.scale_vec(ti.w, sl, sp.nw) ^ gf.scale_vec(tj.w, sm, sp.nw), 1};
            }
            terms[i] = t1; terms[j] = t2; terms.push_back(t3);
            total_plus++;
            reduce_around((int)terms.size() - 1);
            if (j < (int)terms.size()) reduce_around(j);
            if (i < (int)terms.size()) reduce_around(i);
        }

        void run(double sec, uint64_t seed, int t_per_q, const string& out_dir) {
            Rng rng(seed);
            auto t0 = chrono::steady_clock::now();
            reduce_all();
            best_terms = terms;
            elite = {best_terms};
            int best_R = (int)best_terms.size();
            uint64_t step = 0, walk = 0;

            cout << "\n=== GF(" << Q << ") FROBENIUS-PAIR CRUSHER [" << sp.name << "] ("
                 << sp.nu << "x" << sp.nv << "->" << sp.nw << ") | init R=" << best_R
                 << " (=>" << best_R * t_per_q << " T!) | " << sec << "s ===" << endl;
            if (!sp.verify(gf, best_terms)) { cerr << "FATAL: init invalid!\n"; return; }

            uint64_t walk_len = max<uint64_t>(20000ULL, (uint64_t)best_R * 1200ULL);
            while (true) {
                step++;
                if ((step & 4095) == 0 && chrono::duration<double>(chrono::steady_clock::now() - t0).count() >= sec) break;
                if (!fast_flip(rng)) {
                    if ((int)terms.size() < best_R + 3) plus_transition(rng);
                    else { terms = elite[rng.next_u32((uint32_t)elite.size())]; plus_transition(rng); walk = 0; }
                }
                if ((int)terms.size() < best_R) {
                    reduce_all();
                    best_R = (int)terms.size();
                    best_terms = terms;
                    elite = {best_terms};
                    walk = 0;
                    double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                    bool ok = sp.verify(gf, best_terms);
                    cout << "  [" << sp.name << " t=" << fixed << setprecision(2) << dt << "s flips=" << total_flips
                         << "] *** NEW BEST R_GF" << Q << " = " << best_R << " (=> " << best_R * t_per_q
                         << " T!! verified=" << (ok ? "PASS" : "FAIL") << ") ***" << endl;
                    if (ok) {
                        ofstream fout(out_dir + "/frob_gf" + to_string(Q) + "_" + sp.name + "_R" + to_string(best_R) + "_T" + to_string(best_R * t_per_q) + ".txt");
                        fout << Q << " " << sp.nu << " " << sp.nv << " " << sp.nw << " " << best_R << "\n";
                        for (const auto& t : best_terms)
                            fout << (int)t.s << " " << hex << t.u << " " << t.v << " " << t.w << dec << "\n";
                    }
                } else {
                    walk++;
                    if ((int)terms.size() == best_R && walk % 1500 == 0) {
                        if (elite.size() < 48) elite.push_back(terms);
                        else elite[rng.next_u32(48)] = terms;
                    }
                    if ((int)terms.size() == best_R && walk % 2500 == 0) plus_transition(rng);
                    else if (walk >= walk_len) {
                        terms = elite[rng.next_u32((uint32_t)elite.size())];
                        walk = 0;
                        int kp = 1 + rng.next_u32(2);
                        for (int p = 0; p < kp; ++p) plus_transition(rng);
                    }
                }
            }
            cout << "  [" << sp.name << " FINAL] best R_GF" << Q << " = " << best_R
                 << " (=> " << best_R * t_per_q << " T!) flips=" << total_flips
                 << " plus=" << total_plus << " verified=" << (sp.verify(gf, best_terms) ? "PASS" : "FAIL") << endl;
        }
    };
};

// Build GF(Q^d) multiplication + Frobenius pair (x*y, x*y^{Q^fstep}) from an irreducible poly of deg d over GF(Q)!
template<int Q, int B>
pair<typename GFQ<Q, B>::Spec, vector<typename GFQ<Q, B>::Term>>
build_frob_pair(const GFQ<Q, B>& gf, const string& name, int d, const vector<uint8_t>& irr, int fstep) {
    // irr[0..d-1] represents x^d = sum_{i=0}^{d-1} irr[i] x^i
    auto pmul = [&](const vector<uint8_t>& a, const vector<uint8_t>& b) {
        vector<uint8_t> c(2 * d, 0);
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                c[i + j] ^= gf.mul_t[a[i]][b[j]];
        for (int k = 2 * d - 2; k >= d; --k) {
            uint8_t ck = c[k];
            if (!ck) continue;
            c[k] = 0;
            for (int i = 0; i < d; ++i) c[k - d + i] ^= gf.mul_t[ck][irr[i]];
        }
        c.resize(d);
        return c;
    };
    auto ppow = [&](vector<uint8_t> base, uint64_t e) {
        vector<uint8_t> res(d, 0); res[0] = 1;
        while (e) {
            if (e & 1) res = pmul(res, base);
            base = pmul(base, base); e >>= 1;
        }
        return res;
    };
    uint64_t exp_q = 1;
    for (int i = 0; i < fstep; ++i) exp_q *= Q;

    auto pack = [&](const vector<uint8_t>& v, int off) {
        uint64_t r = 0;
        for (int i = 0; i < d; ++i) r |= ((uint64_t)v[i] << (B * (off + i)));
        return r;
    };

    typename GFQ<Q, B>::Spec sp;
    sp.name = name; sp.nu = d; sp.nv = d; sp.nw = 2 * d;
    sp.ref.assign(d * d, 0ULL);
    vector<typename GFQ<Q, B>::Term> init;
    for (int i = 0; i < d; ++i) {
        vector<uint8_t> ei(d, 0); ei[i] = 1;
        for (int j = 0; j < d; ++j) {
            vector<uint8_t> ej(d, 0); ej[j] = 1;
            auto p1 = pmul(ei, ej);
            auto ej_f = ppow(ej, exp_q);
            auto p2 = pmul(ei, ej_f);
            uint64_t w = pack(p1, 0) | pack(p2, d);
            sp.ref[i * d + j] = w;
            init.push_back({1ULL << (B * i), 1ULL << (B * j), w, 1});
        }
    }
    return {sp, init};
}

int main(int argc, char** argv) {
    string out_dir = (argc >= 2) ? argv[1] : ".";
    GFQ<8, 3> gf8;
    GFQ<4, 2> gf4;

    // 1. GF(8^4): irreducible poly over GF(8) of deg 4: find one quickly!
    // Check x^4 + x + g (g in GF(8)*) is irreducible iff gcd(x^{8^k}-x, f) = 1 for k=1,2!
    // Known irreducible over GF(8) (mod 0xB, w=2): x^4 + x + 2? Verify by checking order of x!
    auto find_irr8 = [&]() -> vector<uint8_t> {
        for (uint8_t c0 = 1; c0 < 8; ++c0) {
            for (uint8_t c1 = 1; c1 < 8; ++c1) {
                vector<uint8_t> irr = {c0, c1, 0, 0}; // x^4 = c0 + c1*x
                auto pmul = [&](const vector<uint8_t>& a, const vector<uint8_t>& b) {
                    vector<uint8_t> c(8, 0);
                    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) c[i+j] ^= gf8.mul_t[a[i]][b[j]];
                    for (int k = 6; k >= 4; --k) if (c[k]) { uint8_t ck = c[k]; c[k] = 0; for (int i = 0; i < 4; ++i) c[k-4+i] ^= gf8.mul_t[ck][irr[i]]; }
                    c.resize(4); return c;
                };
                auto ppow = [&](vector<uint8_t> a, uint64_t e) {
                    vector<uint8_t> r = {1,0,0,0};
                    while (e) { if (e&1) r = pmul(r,a); a = pmul(a,a); e >>= 1; }
                    return r;
                };
                vector<uint8_t> x = {0,1,0,0};
                auto x8 = ppow(x, 8), x64 = ppow(x, 64), x4096 = ppow(x, 4096);
                if (x4096 == x && x64 != x && x8 != x) {
                    // Also check no linear roots in GF(8)
                    bool ok = true;
                    for (uint8_t r = 0; r < 8; ++r) {
                        uint8_t r2 = gf8.mul_t[r][r], r4 = gf8.mul_t[r2][r2];
                        if ((r4 ^ gf8.mul_t[c1][r] ^ c0) == 0) ok = false;
                    }
                    if (ok) return irr;
                }
            }
        }
        return {};
    };
    auto irr8 = find_irr8();
    cout << "GF(8^4) irr: x^4 + " << (int)irr8[1] << "*x + " << (int)irr8[0] << endl;

    // 1A: GF(8^4) (x*y, x*y^8) -> 6 * R_GF8 Toffolis!
    {
        auto [sp, init] = build_frob_pair<8, 3>(gf8, "gf8_4_xy_xy8", 4, irr8, 1);
        GFQ<8, 3>::Solver slv(gf8, sp); slv.terms = init;
        slv.run(45.0, 8001, 6, out_dir);
    }
    // 1B: GF(8^4) (x*y, x*y^64) -> 6 * R_GF8 Toffolis!
    {
        auto [sp, init] = build_frob_pair<8, 3>(gf8, "gf8_4_xy_xy64", 4, irr8, 2);
        GFQ<8, 3>::Solver slv(gf8, sp); slv.terms = init;
        slv.run(35.0, 8002, 6, out_dir);
    }

    // 2. GF(4^6): find irreducible degree-6 poly over GF(4)!
    auto find_irr4 = [&]() -> vector<uint8_t> {
        for (uint8_t c0 = 1; c0 < 4; ++c0)
            for (uint8_t c1 = 0; c1 < 4; ++c1)
                for (uint8_t c2 = 0; c2 < 4; ++c2) {
                    vector<uint8_t> irr = {c0, c1, c2, 0, 0, 0};
                    auto pmul = [&](const vector<uint8_t>& a, const vector<uint8_t>& b) {
                        vector<uint8_t> c(12, 0);
                        for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) c[i+j] ^= gf4.mul_t[a[i]][b[j]];
                        for (int k = 10; k >= 6; --k) if (c[k]) { uint8_t ck = c[k]; c[k] = 0; for (int i = 0; i < 6; ++i) c[k-6+i] ^= gf4.mul_t[ck][irr[i]]; }
                        c.resize(6); return c;
                    };
                    auto ppow = [&](vector<uint8_t> a, uint64_t e) {
                        vector<uint8_t> r = {1,0,0,0,0,0};
                        while (e) { if (e&1) r = pmul(r,a); a = pmul(a,a); e >>= 1; }
                        return r;
                    };
                    vector<uint8_t> x = {0,1,0,0,0,0};
                    auto x16 = ppow(x, 16), x64 = ppow(x, 64), x4096 = ppow(x, 4096);
                    if (x4096 == x && x64 != x && x16 != x) {
                        // Also check x^4095 order or verify every nonzero elem has inverse? Checking x^{4096}=x and not dividing x^64-x or x^16-x:
                        // Since factors of deg 6 over GF(4) have degs dividing 6, if no factor of deg 1,2,3 (all divide x^16-x or x^64-x),
                        // check gcd(x^64-x, f)=1 and gcd(x^16-x, f)=1 by checking x^{4^k} - x is invertible (i.e. (x^{4^k}-x)^4095 == 1)!
                        auto d1 = ppow(x, 64); d1[1] ^= 1;
                        auto d2 = ppow(x, 16); d2[1] ^= 1;
                        vector<uint8_t> one = {1,0,0,0,0,0};
                        if (ppow(d1, 4095) == one && ppow(d2, 4095) == one) return irr;
                    }
                }
        return {};
    };
    auto irr4 = find_irr4();
    cout << "GF(4^6) irr: x^6 + " << (int)irr4[2] << "*x^2 + " << (int)irr4[1] << "*x + " << (int)irr4[0] << endl;

    // 2A: GF(4^6) (x*y, x*y^4) -> 3 * R_GF4 Toffolis!
    {
        auto [sp, init] = build_frob_pair<4, 2>(gf4, "gf4_6_xy_xy4", 6, irr4, 1);
        GFQ<4, 2>::Solver slv(gf4, sp); slv.terms = init;
        slv.run(60.0, 4001, 3, out_dir);
    }
    // 2B: GF(4^6) (x*y, x*y^16) -> 3 * R_GF4 Toffolis! (Beat Wave-1 63T!)
    {
        auto [sp, init] = build_frob_pair<4, 2>(gf4, "gf4_6_xy_xy16", 6, irr4, 2);
        GFQ<4, 2>::Solver slv(gf4, sp); slv.terms = init;
        slv.run(60.0, 4002, 3, out_dir);
    }
    // 2C: GF(4^6) (x*y, x*y^64) -> 3 * R_GF4 Toffolis! (Check if R_GF4 <= 18 => 54T, beating our Wave-1 56T!)
    {
        auto [sp, init] = build_frob_pair<4, 2>(gf4, "gf4_6_xy_xy64", 6, irr4, 3);
        GFQ<4, 2>::Solver slv(gf4, sp); slv.terms = init;
        slv.run(45.0, 4003, 3, out_dir);
    }
    return 0;
}
