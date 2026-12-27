// C++20 Upgraded Edge-Guided Annealed Flip+Plus+LDR Tensor Crusher (Wave 2 v2)
// Fixes v1's premature 1200-step reset bug:
//   - Deep 30,000-150,000 flip walks per restart
//   - Explicit Plus-1 (Arai-Ichikawa-Hukushima) + Explicit Split-Flip
//   - Edge-count guided simulated annealing (preserves shared-direction density!)
//   - Exact 3-Axis Bucket Linear-Dependence Reduction (LDR)
//   - Exact nu*nv basis-pair verification on EVERY record!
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

struct Term { uint64_t u, v, w; };

struct TensorTruth {
    int nu, nv, nw;
    vector<uint64_t> ref;
    void build(int _nu, int _nv, int _nw, const vector<Term>& init) {
        nu = _nu; nv = _nv; nw = _nw;
        ref.assign(nu * nv, 0ULL);
        for (const auto& t : init) {
            uint64_t uu = t.u;
            while (uu) {
                int i = __builtin_ctzll(uu); uu &= uu - 1;
                uint64_t vv = t.v;
                while (vv) {
                    int j = __builtin_ctzll(vv); vv &= vv - 1;
                    ref[i * nv + j] ^= t.w;
                }
            }
        }
    }
    bool verify(const vector<Term>& cur) const {
        vector<uint64_t> got(nu * nv, 0ULL);
        for (const auto& t : cur) {
            if (!t.u || !t.v || !t.w) return false;
            uint64_t uu = t.u;
            while (uu) {
                int i = __builtin_ctzll(uu); uu &= uu - 1;
                uint64_t vv = t.v;
                while (vv) {
                    int j = __builtin_ctzll(vv); vv &= vv - 1;
                    got[i * nv + j] ^= t.w;
                }
            }
        }
        return got == ref;
    }
};

struct AnnealCrusher {
    TensorTruth truth;
    vector<Term> terms, best_terms;
    vector<vector<Term>> elite;
    uint64_t total_flips = 0, total_ldr = 0, total_plus = 0;

    static inline uint64_t get_ax(const Term& t, int ax) { return ax == 0 ? t.u : (ax == 1 ? t.v : t.w); }
    static inline uint64_t& ref_ax(Term& t, int ax) { return ax == 0 ? t.u : (ax == 1 ? t.v : t.w); }
    inline void erase_term(int idx) { terms[idx] = terms.back(); terms.pop_back(); }

    // Count how many OTHER terms share value `val` on axis `ax`
    inline int count_eq(int skip1, int skip2, int ax, uint64_t val) const {
        int c = 0, R = (int)terms.size();
        for (int k = 0; k < R; ++k) {
            if (k == skip1 || k == skip2) continue;
            if (get_ax(terms[k], ax) == val) c++;
        }
        return c;
    }

    bool reduce_around(int idx) {
        bool changed = false;
        while (idx < (int)terms.size()) {
            const Term& t = terms[idx];
            if (!t.u || !t.v || !t.w) { erase_term(idx); changed = true; continue; }
            int R = (int)terms.size(), hit = -1, mode = -1;
            uint64_t tu = t.u, tv = t.v, tw = t.w;
            for (int j = 0; j < R; ++j) {
                if (j == idx) continue;
                bool eu = (terms[j].u == tu), ev = (terms[j].v == tv), ew = (terms[j].w == tw);
                if ((int)eu + (int)ev + (int)ew >= 2) {
                    hit = j; mode = (!ew) ? 2 : ((!ev) ? 1 : 0); break;
                }
            }
            if (hit < 0) break;
            if (mode == 2) terms[hit].w ^= tw;
            else if (mode == 1) terms[hit].v ^= tv;
            else terms[hit].u ^= tu;
            erase_term(idx);
            changed = true;
            if (hit == R - 1) hit = idx;
            idx = hit;
        }
        return changed;
    }

    bool ldr_full() {
        bool any = false, progress = true;
        while (progress) {
            progress = false;
            for (int i = (int)terms.size() - 1; i >= 0; --i) {
                if (!terms[i].u || !terms[i].v || !terms[i].w) { erase_term(i); progress = true; any = true; }
            }
            for (int ax = 0; ax < 3 && !progress; ++ax) {
                int R = (int)terms.size();
                if (R < 2) break;
                vector<pair<uint64_t, int>> ord(R);
                for (int i = 0; i < R; ++i) ord[i] = {get_ax(terms[i], ax), i};
                sort(ord.begin(), ord.end());
                int b1 = (ax + 1) % 3, b2 = (ax + 2) % 3;
                for (int s = 0; s < R && !progress; ) {
                    int e = s + 1;
                    while (e < R && ord[e].first == ord[s].first) e++;
                    int m = e - s;
                    if (m >= 2) {
                        for (int pass = 0; pass < 2 && !progress; ++pass) {
                            int sec = (pass == 0) ? b1 : b2, oth = (pass == 0) ? b2 : b1;
                            int mc = min(m, 64);
                            uint64_t bval[64], bcomb[64]; int bsz = 0;
                            for (int k = 0; k < mc; ++k) {
                                int idx = ord[s + k].second;
                                uint64_t v = get_ax(terms[idx], sec), comb = 0ULL;
                                for (int p = 0; p < bsz; ++p) {
                                    int lead = 63 - __builtin_clzll(bval[p]);
                                    if ((v >> lead) & 1ULL) { v ^= bval[p]; comb ^= bcomb[p]; }
                                }
                                if (v == 0ULL) {
                                    uint64_t w_add = get_ax(terms[idx], oth), cm = comb;
                                    while (cm) {
                                        int p = __builtin_ctzll(cm); cm &= cm - 1;
                                        ref_ax(terms[ord[s + p].second], oth) ^= w_add;
                                    }
                                    erase_term(idx); total_ldr++; progress = true; any = true; break;
                                } else {
                                    uint64_t nc = comb | (1ULL << k);
                                    int pos = bsz, lead = 63 - __builtin_clzll(v);
                                    while (pos > 0 && (63 - __builtin_clzll(bval[pos - 1])) < lead) {
                                        bval[pos] = bval[pos - 1]; bcomb[pos] = bcomb[pos - 1]; pos--;
                                    }
                                    bval[pos] = v; bcomb[pos] = nc; bsz++;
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

    // Edge-guided flip! Evaluates both orientations (o=0, o=1) and prefers non-edge-losing / reducing moves!
    bool guided_flip(Rng& rng, bool anneal) {
        int R = (int)terms.size();
        if (R < 2) return false;
        int cj[512]; uint8_t cax[512];
        // Build quick scan: try up to 24 random i's (or full scan if sparse)
        for (int tries = 0; tries < 24; ++tries) {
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
            int b1 = (ax + 1) % 3, b2 = (ax + 2) % 3;
            bool o = rng.next() & 1;
            if (anneal) {
                // Compute edge change for orientation `o`:
                // If o==true:  b1[i] ^= b1[j], b2[j] ^= b2[i]
                // If o==false: b2[i] ^= b2[j], b1[j] ^= b1[i]
                uint64_t bi = get_ax(terms[i], b1), bj = get_ax(terms[j], b1);
                uint64_t ci = get_ax(terms[i], b2), cj_v = get_ax(terms[j], b2);
                int dE0 = (count_eq(i, j, b1, bi ^ bj) + count_eq(i, j, b2, cj_v ^ ci))
                        - (count_eq(i, j, b1, bi)      + count_eq(i, j, b2, cj_v));
                int dE1 = (count_eq(i, j, b2, ci ^ cj_v) + count_eq(i, j, b1, bj ^ bi))
                        - (count_eq(i, j, b2, ci)        + count_eq(i, j, b1, bj));
                int dE = o ? dE0 : dE1;
                if (dE < 0 && (o ? dE1 : dE0) >= 0) { o = !o; dE = (o ? dE0 : dE1); }
                else if (dE < 0 && (rng.next_u32(100) < 65)) continue; // bias against edge loss!
            }
            if (ax == 0) { if (o) { terms[i].v ^= terms[j].v; terms[j].w ^= terms[i].w; } else { terms[i].w ^= terms[j].w; terms[j].v ^= terms[i].v; } }
            else if (ax == 1) { if (o) { terms[i].u ^= terms[j].u; terms[j].w ^= terms[i].w; } else { terms[i].w ^= terms[j].w; terms[j].u ^= terms[i].u; } }
            else { if (o) { terms[i].u ^= terms[j].u; terms[j].v ^= terms[i].v; } else { terms[i].v ^= terms[j].v; terms[j].u ^= terms[i].u; } }
            total_flips++;
            int hi = max(i, j), lo = min(i, j);
            reduce_around(hi);
            if (lo < (int)terms.size()) reduce_around(lo);
            return true;
        }
        return false;
    }

    // Arai-Ichikawa-Hukushima Plus-1 transition (creates 2 shared edges immediately!)
    void plus_transition(Rng& rng) {
        int R = (int)terms.size();
        if (R < 2) return;
        int i = rng.next_u32(R), j = rng.next_u32(R - 1); if (j >= i) j++;
        Term ti = terms[i], tj = terms[j];
        static const int P[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        int perm = rng.next_u32(6);
        int a = P[perm][0], b = P[perm][1], c = P[perm][2];
        uint64_t A = get_ax(ti, a), B = get_ax(ti, b), C = get_ax(ti, c);
        uint64_t D = get_ax(tj, a), E = get_ax(tj, b), F = get_ax(tj, c);
        if (A == D || B == E || C == F) {
            int k = rng.next_u32(R);
            uint64_t s = get_ax(terms[k], a);
            if (s != A && s != 0) {
                ref_ax(terms[i], a) = s;
                Term nt = ti; ref_ax(nt, a) = A ^ s;
                terms.push_back(nt); total_plus++;
            }
            return;
        }
        Term t1{}, t2{}, t3{};
        ref_ax(t1, a) = A;     ref_ax(t1, b) = B ^ E; ref_ax(t1, c) = C;
        ref_ax(t2, a) = D;     ref_ax(t2, b) = E;     ref_ax(t2, c) = F ^ C;
        ref_ax(t3, a) = A ^ D; ref_ax(t3, b) = E;     ref_ax(t3, c) = C;
        terms[i] = t1; terms[j] = t2; terms.push_back(t3);
        total_plus++;
        reduce_around((int)terms.size() - 1);
    }

    vector<Term> run(const string& name, double sec, uint64_t seed, const string& out_dir) {
        Rng rng(seed);
        auto t0 = chrono::steady_clock::now();
        ldr_full();
        best_terms = terms;
        elite = {best_terms};
        int best_R = (int)best_terms.size();
        uint64_t step = 0, walk = 0;

        cout << "\n=== ANNEAL-CRUSHER [" << name << "] (" << truth.nu << "x" << truth.nv << "->" << truth.nw
             << ") | init_R=" << best_R << " | budget=" << fixed << setprecision(1) << sec << "s ===" << endl;
        if (!truth.verify(best_terms)) { cerr << "FATAL: initial seed invalid!" << endl; return best_terms; }

        // Deep walk length scales with R!
        uint64_t walk_len = max<uint64_t>(25000ULL, (uint64_t)best_R * 400ULL);
        int max_excess = (best_R <= 45) ? 2 : ((best_R <= 100) ? 3 : 4);
        bool anneal_mode = true;

        while (true) {
            step++;
            if ((step & 4095) == 0 && chrono::duration<double>(chrono::steady_clock::now() - t0).count() >= sec) break;

            if (!guided_flip(rng, anneal_mode)) {
                if ((int)terms.size() < best_R + max_excess) plus_transition(rng);
                else {
                    terms = elite[rng.next_u32((uint32_t)elite.size())];
                    int kp = 1 + rng.next_u32(min(3, max_excess));
                    for (int p = 0; p < kp; ++p) plus_transition(rng);
                    walk = 0;
                    anneal_mode = (rng.next_u32(3) != 0); // 2/3 annealed, 1/3 free exploration
                }
            }
            if ((step & 511) == 0) ldr_full();

            if ((int)terms.size() < best_R) {
                ldr_full();
                best_R = (int)terms.size();
                best_terms = terms;
                elite = {best_terms};
                walk = 0;
                walk_len = max<uint64_t>(25000ULL, (uint64_t)best_R * 400ULL);
                double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                bool ok = truth.verify(best_terms);
                cout << "  [" << name << " t=" << fixed << setprecision(2) << dt << "s flips=" << total_flips
                     << " plus=" << total_plus << " ldr=" << total_ldr << "] *** NEW BEST R = " << best_R
                     << " (verified=" << (ok ? "PASS" : "FAIL") << ") ***" << endl;
                if (ok) {
                    ofstream fout(out_dir + "/best_" + name + "_R" + to_string(best_R) + ".txt");
                    fout << truth.nu << " " << truth.nv << " " << truth.nw << " " << best_R << "\n";
                    for (const auto& t : best_terms) fout << hex << t.u << " " << t.v << " " << t.w << dec << "\n";
                }
            } else {
                walk++;
                if ((int)terms.size() == best_R && walk % 2500 == 0) {
                    if (elite.size() < 48) elite.push_back(terms);
                    else elite[rng.next_u32(48)] = terms;
                }
                // Only kick up when stuck at best_R for 3000 steps; NEVER prematurely abort a Plus walk!
                if ((int)terms.size() == best_R && walk % 3000 == 0) {
                    plus_transition(rng);
                } else if (walk >= walk_len) {
                    terms = elite[rng.next_u32((uint32_t)elite.size())];
                    walk = 0;
                    int kp = 1 + rng.next_u32(min(3, max_excess));
                    for (int p = 0; p < kp; ++p) plus_transition(rng);
                    anneal_mode = (rng.next_u32(3) != 0);
                }
            }
        }
        bool ok = truth.verify(best_terms);
        cout << "  [" << name << " FINAL] best R = " << best_R << " | flips=" << total_flips
             << " plus=" << total_plus << " ldr=" << total_ldr
             << " | verified=" << (ok ? "PASS" : "FAIL") << endl;
        return best_terms;
    }
};

static bool load_seed(const string& path, int& nu, int& nv, int& nw, vector<Term>& out) {
    ifstream fin(path);
    if (!fin) return false;
    int R;
    if (!(fin >> nu >> nv >> nw >> R)) return false;
    out.clear(); out.reserve(R);
    uint64_t u, v, w;
    for (int i = 0; i < R; ++i) {
        if (!(fin >> hex >> u >> v >> w)) return false;
        out.push_back({u, v, w});
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        cerr << "Usage: dqi_anneal_crush.exe <seed_file> <name> <seconds> <out_dir> [rng_seed]\n";
        return 1;
    }
    string seed_file = argv[1], name = argv[2], out_dir = argv[4];
    double sec = stod(argv[3]);
    uint64_t rseed = (argc >= 6) ? stoull(argv[5]) : 20261225ULL;
    int nu, nv, nw; vector<Term> init;
    if (!load_seed(seed_file, nu, nv, nw, init)) { cerr << "Failed load: " << seed_file << "\n"; return 1; }
    AnnealCrusher cr;
    cr.truth.build(nu, nv, nw, init);
    cr.terms = init;
    cr.run(name, sec, rseed, out_dir);
    return 0;
}
