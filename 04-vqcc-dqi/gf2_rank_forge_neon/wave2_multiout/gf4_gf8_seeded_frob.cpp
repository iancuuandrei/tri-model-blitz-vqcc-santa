// C++20 Seeded GF(4) & GF(8) Frobenius-Pair Crusher with Exact Bucket LDR + Plus-1!
// Reads connected 2*R_1 seeds (e.g. R_GF8=14 for GF(8^4), R_GF4=28 for GF(4^6)) and crushes!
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

template<int Q, int B>
struct GFQ {
    static constexpr uint64_t EMASK = (1ULL << B) - 1;
    uint8_t mul_t[Q][Q]{}, inv_t[Q]{};
    GFQ() {
        int mod = (Q == 4) ? 0x7 : 0xB;
        for (int a = 0; a < Q; ++a)
            for (int b = 0; b < Q; ++b) {
                int r = 0, aa = a, bb = b;
                while (bb) { if (bb & 1) r ^= aa; bb >>= 1; aa <<= 1; if (aa >= Q) aa ^= mod; }
                mul_t[a][b] = (uint8_t)r;
            }
        for (int a = 1; a < Q; ++a)
            for (int b = 1; b < Q; ++b)
                if (mul_t[a][b] == 1) inv_t[a] = (uint8_t)b;
    }
    inline uint64_t scale_vec(uint64_t v, uint8_t s, int len) const {
        if (!s) return 0ULL;
        if (s == 1) return v;
        uint64_t out = 0ULL;
        for (int i = 0; i < len; ++i) {
            uint8_t c = (uint8_t)((v >> (B * i)) & EMASK);
            if (c) out |= ((uint64_t)mul_t[c][s] << (B * i));
        }
        return out;
    }
    inline pair<uint64_t, uint8_t> canon(uint64_t v, int len) const {
        if (!v) return {0ULL, 0};
        for (int i = 0; i < len; ++i) {
            uint8_t c = (uint8_t)((v >> (B * i)) & EMASK);
            if (c) return {scale_vec(v, inv_t[c], len), c};
        }
        return {0ULL, 0};
    }

    struct Term { uint64_t u, v, w; uint8_t s; };
    struct Solver {
        const GFQ& gf;
        int nu, nv, nw;
        vector<uint64_t> ref;
        vector<Term> terms, best_terms;
        vector<vector<Term>> elite;
        uint64_t total_flips = 0, total_plus = 0, total_ldr = 0;

        Solver(const GFQ& g, int _nu, int _nv, int _nw, const vector<Term>& init)
            : gf(g), nu(_nu), nv(_nv), nw(_nw), terms(init) {
            ref = eval_truth(init);
        }

        vector<uint64_t> eval_truth(const vector<Term>& ts) const {
            vector<uint64_t> got(nu * nv, 0ULL);
            for (const auto& t : ts) {
                for (int i = 0; i < nu; ++i) {
                    uint8_t ui = (uint8_t)((t.u >> (B * i)) & EMASK); if (!ui) continue;
                    uint8_t sui = gf.mul_t[t.s][ui];
                    for (int j = 0; j < nv; ++j) {
                        uint8_t vj = (uint8_t)((t.v >> (B * j)) & EMASK); if (!vj) continue;
                        got[i * nv + j] ^= gf.scale_vec(t.w, gf.mul_t[sui][vj], nw);
                    }
                }
            }
            return got;
        }
        bool verify(const vector<Term>& ts) const { return eval_truth(ts) == ref; }

        inline uint64_t get_ax(const Term& t, int ax) const { return ax == 0 ? t.u : (ax == 1 ? t.v : t.w); }
        inline int len_ax(int ax) const { return ax == 0 ? nu : (ax == 1 ? nv : nw); }
        inline void set_ax(Term& t, int ax, uint64_t val) const {
            if (ax == 0) t.u = val; else if (ax == 1) t.v = val; else t.w = val;
        }
        inline void normalize(Term& t) const {
            if (!t.u || !t.v || !t.w || !t.s) { t.s = 0; return; }
            auto [cu, su] = gf.canon(t.u, nu);
            auto [cv, sv] = gf.canon(t.v, nv);
            auto [cw, sw] = gf.canon(t.w, nw);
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
                        mode = (eu && ev && ew) ? 3 : ((eu && ev) ? 2 : ((eu && ew) ? 1 : 0));
                        break;
                    }
                }
                if (hit < 0) break;
                uint8_t si = t.s, sj = terms[hit].s;
                if (mode == 3) terms[hit].s ^= si;
                else if (mode == 2) { terms[hit].w = gf.scale_vec(terms[hit].w, sj, nw) ^ gf.scale_vec(t.w, si, nw); terms[hit].s = 1; }
                else if (mode == 1) { terms[hit].v = gf.scale_vec(terms[hit].v, sj, nv) ^ gf.scale_vec(t.v, si, nv); terms[hit].s = 1; }
                else { terms[hit].u = gf.scale_vec(terms[hit].u, sj, nu) ^ gf.scale_vec(t.u, si, nu); terms[hit].s = 1; }
                erase_term(idx); ch = true;
                if (hit == R - 1) hit = idx;
                idx = hit;
            }
            return ch;
        }

        // Exact GF(Q) Bucket Linear-Dependence Reduction (LDR) across all 3 axes!
        bool ldr_full() {
            bool any = false, prog = true;
            while (prog) {
                prog = false;
                for (int i = (int)terms.size() - 1; i >= 0; --i) {
                    normalize(terms[i]);
                    if (!terms[i].s) { erase_term(i); prog = true; any = true; }
                }
                for (int ax = 0; ax < 3 && !prog; ++ax) {
                    int R = (int)terms.size();
                    if (R < 2) break;
                    vector<pair<uint64_t, int>> ord(R);
                    for (int i = 0; i < R; ++i) ord[i] = {get_ax(terms[i], ax), i};
                    sort(ord.begin(), ord.end());
                    int b1 = (ax + 1) % 3, b2 = (ax + 2) % 3;
                    for (int s = 0; s < R && !prog; ) {
                        int e = s + 1;
                        while (e < R && ord[e].first == ord[s].first) e++;
                        int m = e - s;
                        if (m >= 2) {
                            for (int pass = 0; pass < 2 && !prog; ++pass) {
                                int sec = (pass == 0) ? b1 : b2, oth = (pass == 0) ? b2 : b1;
                                int slen = len_ax(sec), olen = len_ax(oth);
                                // GF(Q) Gaussian basis over slen coords!
                                int pcol[20]; uint64_t bvec[20]; uint8_t bcomb[20][64]; int bsz = 0;
                                int mc = min(m, 64);
                                for (int k = 0; k < mc; ++k) {
                                    int idx = ord[s + k].second;
                                    uint64_t vec = get_ax(terms[idx], sec);
                                    uint8_t comb[64]{};
                                    for (int p = 0; p < bsz; ++p) {
                                        uint8_t c = (uint8_t)((vec >> (B * pcol[p])) & EMASK);
                                        if (c) {
                                            vec ^= gf.scale_vec(bvec[p], c, slen);
                                            for (int q = 0; q < k; ++q)
                                                if (bcomb[p][q]) comb[q] ^= gf.mul_t[c][bcomb[p][q]];
                                        }
                                    }
                                    if (vec == 0ULL) {
                                        // EXACT GF(Q) LINEAR DEPENDENCE!
                                        // sec[k] = sum_{q<k} comb[q] * sec[q]
                                        // So s_k * sec[k] * oth[k] adds (s_k * comb[q]) * oth[k] to s_q * oth[q]!
                                        uint8_t sk = terms[idx].s;
                                        uint64_t ok = get_ax(terms[idx], oth);
                                        for (int q = 0; q < k; ++q) {
                                            if (comb[q]) {
                                                int qidx = ord[s + q].second;
                                                uint8_t add_s = gf.mul_t[sk][comb[q]];
                                                uint64_t new_o = gf.scale_vec(get_ax(terms[qidx], oth), terms[qidx].s, olen)
                                                               ^ gf.scale_vec(ok, add_s, olen);
                                                set_ax(terms[qidx], oth, new_o);
                                                terms[qidx].s = 1;
                                                normalize(terms[qidx]);
                                            }
                                        }
                                        erase_term(idx); total_ldr++; prog = true; any = true; break;
                                    } else {
                                        int lead = -1; uint8_t lc = 0;
                                        for (int c = 0; c < slen; ++c) {
                                            lc = (uint8_t)((vec >> (B * c)) & EMASK);
                                            if (lc) { lead = c; break; }
                                        }
                                        uint8_t inv_l = gf.inv_t[lc];
                                        pcol[bsz] = lead;
                                        bvec[bsz] = gf.scale_vec(vec, inv_l, slen);
                                        for (int q = 0; q < k; ++q) bcomb[bsz][q] = gf.mul_t[comb[q]][inv_l];
                                        bcomb[bsz][k] = inv_l;
                                        bsz++;
                                    }
                                }
                            }
                        }
                        s = e;
                    }
                }
            }
            return any;
        }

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
                uint8_t mu = gf.mul_t[gf.mul_t[terms[i].s][lam]][gf.inv_t[terms[j].s]];
                bool o = rng.next() & 1;
                if (ax == 0) {
                    if (o) { terms[i].v ^= gf.scale_vec(terms[j].v, lam, nv); terms[j].w ^= gf.scale_vec(terms[i].w, mu, nw); }
                    else   { terms[i].w ^= gf.scale_vec(terms[j].w, lam, nw); terms[j].v ^= gf.scale_vec(terms[i].v, mu, nv); }
                } else if (ax == 1) {
                    if (o) { terms[i].u ^= gf.scale_vec(terms[j].u, lam, nu); terms[j].w ^= gf.scale_vec(terms[i].w, mu, nw); }
                    else   { terms[i].w ^= gf.scale_vec(terms[j].w, lam, nw); terms[j].u ^= gf.scale_vec(terms[i].u, mu, nu); }
                } else {
                    if (o) { terms[i].u ^= gf.scale_vec(terms[j].u, lam, nu); terms[j].v ^= gf.scale_vec(terms[i].v, mu, nv); }
                    else   { terms[i].v ^= gf.scale_vec(terms[j].v, lam, nv); terms[j].u ^= gf.scale_vec(terms[i].u, mu, nu); }
                }
                total_flips++;
                int hi = max(i, j), lo = min(i, j);
                reduce_around(hi);
                if (lo < (int)terms.size()) reduce_around(lo);
                return true;
            }
            return false;
        }

        void plus_transition(Rng& rng) {
            int R = (int)terms.size();
            if (R < 2) return;
            int i = rng.next_u32(R), j = rng.next_u32(R - 1); if (j >= i) j++;
            Term ti = terms[i], tj = terms[j];
            uint8_t lam = (uint8_t)(1 + rng.next_u32(Q - 1));
            uint8_t mu  = (uint8_t)(1 + rng.next_u32(Q - 1));
            int perm = rng.next_u32(3);
            Term t1 = ti, t2 = tj, t3{};
            uint8_t sl = gf.mul_t[ti.s][lam], sm = gf.mul_t[tj.s][mu];
            if (perm == 0) {
                t1.v ^= gf.scale_vec(tj.v, lam, nv);
                t2.w ^= gf.scale_vec(ti.w, mu, nw);
                t3 = {gf.scale_vec(ti.u, sl, nu) ^ gf.scale_vec(tj.u, sm, nu), tj.v, ti.w, 1};
            } else if (perm == 1) {
                t1.u ^= gf.scale_vec(tj.u, lam, nu);
                t2.w ^= gf.scale_vec(ti.w, mu, nw);
                t3 = {tj.u, gf.scale_vec(ti.v, sl, nv) ^ gf.scale_vec(tj.v, sm, nv), ti.w, 1};
            } else {
                t1.u ^= gf.scale_vec(tj.u, lam, nu);
                t2.v ^= gf.scale_vec(ti.v, mu, nv);
                t3 = {tj.u, ti.v, gf.scale_vec(ti.w, sl, nw) ^ gf.scale_vec(tj.w, sm, nw), 1};
            }
            terms[i] = t1; terms[j] = t2; terms.push_back(t3);
            total_plus++;
            reduce_around((int)terms.size() - 1);
            if (j < (int)terms.size()) reduce_around(j);
            if (i < (int)terms.size()) reduce_around(i);
        }

        void run(const string& name, double sec, uint64_t seed, int t_per_q, const string& out_dir) {
            Rng rng(seed);
            auto t0 = chrono::steady_clock::now();
            ldr_full();
            best_terms = terms;
            elite = {best_terms};
            int best_R = (int)best_terms.size();
            uint64_t step = 0, walk = 0;
            cout << "\n=== SEEDED GF(" << Q << ") FROB+LDR [" << name << "] (" << nu << "x" << nv << "->" << nw
                 << ") | init R=" << best_R << " (=>" << best_R * t_per_q << " T!) | " << sec << "s ===" << endl;
            if (!verify(best_terms)) { cerr << "FATAL: init invalid!\n"; return; }
            uint64_t walk_len = max<uint64_t>(20000ULL, (uint64_t)best_R * 1200ULL);
            while (true) {
                step++;
                if ((step & 4095) == 0 && chrono::duration<double>(chrono::steady_clock::now() - t0).count() >= sec) break;
                if (!fast_flip(rng)) {
                    if ((int)terms.size() < best_R + 3) plus_transition(rng);
                    else { terms = elite[rng.next_u32((uint32_t)elite.size())]; plus_transition(rng); walk = 0; }
                }
                if ((step & 255) == 0) ldr_full();
                if ((int)terms.size() < best_R) {
                    ldr_full();
                    best_R = (int)terms.size();
                    best_terms = terms;
                    elite = {best_terms};
                    walk = 0;
                    double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                    bool ok = verify(best_terms);
                    cout << "  [" << name << " t=" << fixed << setprecision(2) << dt << "s flips=" << total_flips
                         << " ldr=" << total_ldr << "] *** NEW BEST R_GF" << Q << " = " << best_R
                         << " (=> " << best_R * t_per_q << " T!! verified=" << (ok ? "PASS" : "FAIL") << ") ***" << endl;
                    if (ok) {
                        ofstream fout(out_dir + "/best_gf" + to_string(Q) + "_" + name + "_R" + to_string(best_R) + "_T" + to_string(best_R * t_per_q) + ".txt");
                        fout << Q << " " << nu << " " << nv << " " << nw << " " << best_R << "\n";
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
                        terms = elite[rng.next_u32((uint32_t)elite.size())]; walk = 0;
                        int kp = 1 + rng.next_u32(2);
                        for (int p = 0; p < kp; ++p) plus_transition(rng);
                    }
                }
            }
            cout << "  [" << name << " FINAL] best R_GF" << Q << " = " << best_R
                 << " (=> " << best_R * t_per_q << " T!) flips=" << total_flips
                 << " ldr=" << total_ldr << " verified=" << (verify(best_terms) ? "PASS" : "FAIL") << endl;
        }
    };
};

int main(int argc, char** argv) {
    if (argc < 5) { cerr << "Usage: gf4_gf8_seeded_frob.exe <seed_file> <name> <sec> <out_dir> [rseed]\n"; return 1; }
    string path = argv[1], name = argv[2], out_dir = argv[4];
    double sec = stod(argv[3]);
    uint64_t rseed = (argc >= 6) ? stoull(argv[5]) : 77777ULL;
    ifstream fin(path);
    int Q, nu, nv, nw, R;
    if (!(fin >> Q >> nu >> nv >> nw >> R)) { cerr << "Bad seed\n"; return 1; }
    if (Q == 4) {
        GFQ<4, 2> gf4;
        vector<GFQ<4, 2>::Term> init;
        for (int i = 0; i < R; ++i) {
            int s; uint64_t u, v, w; fin >> dec >> s >> hex >> u >> v >> w;
            init.push_back({u, v, w, (uint8_t)s});
        }
        GFQ<4, 2>::Solver slv(gf4, nu, nv, nw, init);
        slv.run(name, sec, rseed, 3, out_dir);
    } else if (Q == 8) {
        GFQ<8, 3> gf8;
        vector<GFQ<8, 3>::Term> init;
        for (int i = 0; i < R; ++i) {
            int s; uint64_t u, v, w; fin >> dec >> s >> hex >> u >> v >> w;
            init.push_back({u, v, w, (uint8_t)s});
        }
        GFQ<8, 3>::Solver slv(gf8, nu, nv, nw, init);
        slv.run(name, sec, rseed, 6, out_dir);
    }
    return 0;
}
