// gf4_pair_and_crt_forge.cpp — C++20 Exact Bilinear Flip-Graph over GF(4) & GF(2)[t] Q^m-CRT!
// Targets:
//   1. GF(4^3) (x*y, x*y^4) over GF(4) -> lifts to GF(2^6) (x*y, x*y^4) [target R_GF4 <= 7 => 21 T!]
//   2. GF(4^6) (x*y, x*y^4) over GF(4) -> lifts to GF(2^12) (x*y, x*y^4) [target R_GF4 <= 19 => 57 T < 62!]
//   3. Exact local Q^m-CRT pair blocks over GF(2)[t]: (x*y, x*y^2) mod t^m, (t^2+t+1)^2, and B=x*y^2 mod t^m
//   4. Full GF(2^12) (x*y, x*y^2) Q^m-CRT assembly + fast O(R) flip-graph compression [target < 62 T!]
//   5. Deep push on verified R=56 GF(2^12) (x*y, x*y^64) -> target <= 54 T!
//
// Compile: g++ -O3 -std=c++20 -march=native gf4_pair_and_crt_forge.cpp -o gf4_pair_and_crt_forge.exe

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

// ============================================================================
// GF(4) arithmetic: elements 0, 1, 2(w), 3(w+1), w^2 = w + 1
// Pack up to 12 GF(4) coords into uint32_t (2 bits per coord)
// ============================================================================
static constexpr uint8_t M4[4][4] = {
    {0, 0, 0, 0},
    {0, 1, 2, 3},
    {0, 2, 3, 1},
    {0, 3, 1, 2}
};
static constexpr uint8_t INV4[4] = {0, 1, 3, 2};

inline uint32_t scale_gf4_vec(uint32_t v, int n, uint8_t c) {
    if (c == 0) return 0;
    if (c == 1) return v;
    uint32_t r = 0;
    for (int i = 0; i < n; ++i) {
        uint8_t x = (v >> (2 * i)) & 3;
        if (x) r |= (uint32_t)M4[x][c] << (2 * i);
    }
    return r;
}

// Canonicalize projective GF(4) vector: make lowest nonzero coord == 1; returns scalar factor used!
inline uint8_t canon_gf4_vec(uint32_t& v, int n) {
    if (v == 0) return 0;
    for (int i = 0; i < n; ++i) {
        uint8_t x = (v >> (2 * i)) & 3;
        if (x) {
            if (x != 1) v = scale_gf4_vec(v, n, INV4[x]);
            return x; // original leading coeff
        }
    }
    return 0;
}

struct Term4 { uint32_t u, v, w; }; // packed 2-bit GF(4) coords!

struct Tensor4Spec {
    string name;
    int nu, nv, nw;
    vector<vector<uint32_t>> T; // T[i][j] = w (nw GF(4) coords) for e_i (x) e_j

    bool verify(const vector<Term4>& terms) const {
        for (int i = 0; i < nu; ++i) {
            for (int j = 0; j < nv; ++j) {
                uint32_t got = 0;
                for (const auto& t : terms) {
                    uint8_t ui = (t.u >> (2 * i)) & 3;
                    uint8_t vj = (t.v >> (2 * j)) & 3;
                    uint8_t c = M4[ui][vj];
                    if (c) got ^= scale_gf4_vec(t.w, nw, c);
                }
                if (got != T[i][j]) return false;
            }
        }
        return true;
    }
};

// Multiply in GF(4)[z] / P(z) where P is monic of degree d over GF(4)
struct GF4Ext {
    int d;
    vector<uint8_t> red; // z^d = sum_{i=0}^{d-1} red[i] z^i
    vector<uint32_t> frob4_cols; // z^{4i} mod P(z)

    GF4Ext(int d_, vector<uint8_t> red_) : d(d_), red(move(red_)) {
        frob4_cols.resize(d);
        for (int i = 0; i < d; ++i) {
            uint32_t base = 1u << (2 * i);
            uint32_t sq = mul(base, base);
            frob4_cols[i] = mul(sq, sq);
        }
    }
    uint32_t mul(uint32_t a, uint32_t b) const {
        uint8_t c[16] = {};
        for (int i = 0; i < d; ++i) {
            uint8_t ai = (a >> (2 * i)) & 3;
            if (!ai) continue;
            for (int j = 0; j < d; ++j) {
                uint8_t bj = (b >> (2 * j)) & 3;
                if (bj) c[i + j] ^= M4[ai][bj];
            }
        }
        for (int k = 2 * d - 2; k >= d; --k) {
            if (c[k]) {
                uint8_t f = c[k];
                c[k] = 0;
                for (int i = 0; i < d; ++i)
                    if (red[i]) c[k - d + i] ^= M4[f][red[i]];
            }
        }
        uint32_t res = 0;
        for (int i = 0; i < d; ++i) res |= (uint32_t)c[i] << (2 * i);
        return res;
    }
    uint32_t frob4(uint32_t a) const {
        uint32_t r = 0;
        for (int i = 0; i < d; ++i) {
            uint8_t ai = (a >> (2 * i)) & 3;
            if (ai) r ^= scale_gf4_vec(frob4_cols[i], d, ai);
        }
        return r;
    }
};

// Check irreducibility of degree-6 poly over GF(4) by verifying order of z divides 4095 and gcd(z^{4^k}-z, P)=1 for k=1,2,3!
bool is_irred_gf4(int d, const vector<uint8_t>& red) {
    GF4Ext ext(d, red);
    uint32_t z = 1u << 2; // z^1
    // Check z^{4^d} == z and z^{4^k} != z for proper divisors k | d
    uint32_t cur = z;
    for (int k = 1; k <= d; ++k) {
        // cur = cur^4
        uint32_t sq = ext.mul(cur, cur);
        cur = ext.mul(sq, sq);
        if (k < d && (d % k == 0)) {
            if (cur == z) return false;
            // Also check no common factor: compute gcd? Simpler: check all nonzero elements of deg < d don't have zero divisors, or test z^{4^k} - z is invertible!
            // Quick check: if P is irreducible, every nonzero poly of deg < d has a^4095 == 1! Wait, just test gcd(cur ^ z, P) == 1!
            // Check by verifying cur^z has no root? Even simpler: just verify (cur ^ z)^{4^d - 1} == 1!
            uint32_t diff = cur ^ z;
            uint32_t powv = 1, b = diff;
            uint32_t exp = (1u << (2 * d)) - 1;
            while (exp) { if (exp & 1) powv = ext.mul(powv, b); b = ext.mul(b, b); exp >>= 1; }
            if (powv != 1) return false;
        }
    }
    return cur == z;
}

// ============================================================================
// Fast O(R) GF(4) Flip-Graph Engine (exact over GF(4)!)
// ============================================================================
struct FlipGF4 {
    const Tensor4Spec& sp;
    vector<Term4> terms, best_terms;
    uint64_t total_flips = 0;

    FlipGF4(const Tensor4Spec& sp_, vector<Term4> init) : sp(sp_), terms(move(init)) {
        for (auto& t : terms) norm_term(t);
        full_reduce();
        assert(sp.verify(terms));
        best_terms = terms;
    }

    inline void norm_term(Term4& t) {
        if (t.u == 0 || t.v == 0 || t.w == 0) { t.u = t.v = t.w = 0; return; }
        uint8_t cu = canon_gf4_vec(t.u, sp.nu);
        uint8_t cv = canon_gf4_vec(t.v, sp.nv);
        t.w = scale_gf4_vec(t.w, sp.nw, M4[cu][cv]);
    }

    void reduce_around(int idx) {
        if (idx < 0 || idx >= (int)terms.size()) return;
        norm_term(terms[idx]);
        if (terms[idx].u == 0 || terms[idx].v == 0 || terms[idx].w == 0) {
            terms[idx] = terms.back(); terms.pop_back(); return;
        }
        uint32_t u = terms[idx].u, v = terms[idx].v, w = terms[idx].w;
        uint32_t wc = w; uint8_t c_idx = canon_gf4_vec(wc, sp.nw);
        int R = (int)terms.size();
        for (int k = 0; k < R; ++k) {
            if (k == idx) continue;
            if (terms[k].u == u && terms[k].v == v) {
                terms[k].w ^= w;
                terms[idx] = terms.back(); terms.pop_back();
                int nk = (k == R - 1) ? idx : k;
                reduce_around(nk);
                return;
            }
            // Check proportional w!
            uint32_t wk = terms[k].w; uint8_t ck = canon_gf4_vec(wk, sp.nw);
            if (wk == wc) {
                uint8_t ratio = M4[c_idx][INV4[ck]]; // w = ratio * terms[k].w
                if (terms[k].u == u) {
                    terms[k].v ^= scale_gf4_vec(v, sp.nv, ratio);
                    terms[idx] = terms.back(); terms.pop_back();
                    int nk = (k == R - 1) ? idx : k;
                    reduce_around(nk);
                    return;
                }
                if (terms[k].v == v) {
                    terms[k].u ^= scale_gf4_vec(u, sp.nu, ratio);
                    terms[idx] = terms.back(); terms.pop_back();
                    int nk = (k == R - 1) ? idx : k;
                    reduce_around(nk);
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
                norm_term(terms[i]);
                if (terms[i].u == 0 || terms[i].v == 0 || terms[i].w == 0) {
                    terms[i] = terms.back(); terms.pop_back(); ch = true;
                }
            }
            int R = (int)terms.size();
            for (int i = 0; i < R && !ch; ++i) {
                int before = (int)terms.size();
                reduce_around(i);
                if ((int)terms.size() != before) { ch = true; break; }
            }
        }
    }

    bool fast_flip(Rng& rng) {
        int R = (int)terms.size();
        int cj[128], cax[128];
        uint8_t crat[128];
        for (int tries = 0; tries < 6; ++tries) {
            int i = rng.next_u32(R);
            uint32_t ui = terms[i].u, vi = terms[i].v, wi = terms[i].w;
            uint32_t wic = wi; uint8_t ci = canon_gf4_vec(wic, sp.nw);
            int cnt = 0;
            for (int j = 0; j < R; ++j) {
                if (j == i) continue;
                if (terms[j].u == ui) { cj[cnt] = j; cax[cnt] = 0; crat[cnt] = 1; cnt++; }
                if (terms[j].v == vi) { cj[cnt] = j; cax[cnt] = 1; crat[cnt] = 1; cnt++; }
                uint32_t wjc = terms[j].w; uint8_t cj_s = canon_gf4_vec(wjc, sp.nw);
                if (wjc == wic) { cj[cnt] = j; cax[cnt] = 2; crat[cnt] = M4[cj_s][INV4[ci]]; cnt++; }
            }
            if (cnt > 0) {
                int p = rng.next_u32(cnt);
                int j = cj[p], ax = cax[p];
                uint8_t alpha = 1 + rng.next_u32(3); // random nonzero scalar in GF(4)!
                bool orient = (rng.next() & 1);
                if (ax == 0) {
                    // u_i == u_j: (v_i + alpha*v_j, w_i) + (v_j, w_j + alpha*w_i)
                    if (orient) {
                        terms[i].v ^= scale_gf4_vec(terms[j].v, sp.nv, alpha);
                        terms[j].w ^= scale_gf4_vec(terms[i].w, sp.nw, alpha);
                    } else {
                        terms[j].v ^= scale_gf4_vec(terms[i].v, sp.nv, alpha);
                        terms[i].w ^= scale_gf4_vec(terms[j].w, sp.nw, alpha);
                    }
                } else if (ax == 1) {
                    if (orient) {
                        terms[i].u ^= scale_gf4_vec(terms[j].u, sp.nu, alpha);
                        terms[j].w ^= scale_gf4_vec(terms[i].w, sp.nw, alpha);
                    } else {
                        terms[j].u ^= scale_gf4_vec(terms[i].u, sp.nu, alpha);
                        terms[i].w ^= scale_gf4_vec(terms[j].w, sp.nw, alpha);
                    }
                } else {
                    // w_j = r * w_i: (u_i, v_i, w_i) + (u_j, v_j, r*w_i)
                    // = (u_i + a*u_j, v_i, w_i) + (u_j, r*v_j + a*v_i, w_i) -> (u_j, v_j + (a/r)*v_i, r*w_i)
                    uint8_t r = crat[p];
                    if (orient) {
                        terms[i].u ^= scale_gf4_vec(terms[j].u, sp.nu, alpha);
                        terms[j].v ^= scale_gf4_vec(terms[i].v, sp.nv, M4[alpha][INV4[r]]);
                    } else {
                        terms[i].v ^= scale_gf4_vec(terms[j].v, sp.nv, alpha);
                        terms[j].u ^= scale_gf4_vec(terms[i].u, sp.nu, M4[alpha][INV4[r]]);
                    }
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

    void plus_one_split(Rng& rng) {
        int R = (int)terms.size();
        int i = rng.next_u32(R);
        int j = rng.next_u32(R - 1);
        if (j >= i) j++;
        int ax = rng.next_u32(3);
        uint8_t alpha = 1 + rng.next_u32(3);
        Term4 ti = terms[i], tj = terms[j];
        if (ax == 0 && ti.u != tj.u) {
            uint32_t u1 = scale_gf4_vec(tj.u, sp.nu, alpha);
            terms[i].u = u1;
            terms.push_back({ti.u ^ u1, ti.v, ti.w});
            norm_term(terms[i]); norm_term(terms.back());
        } else if (ax == 1 && ti.v != tj.v) {
            uint32_t v1 = scale_gf4_vec(tj.v, sp.nv, alpha);
            terms[i].v = v1;
            terms.push_back({ti.u, ti.v ^ v1, ti.w});
            norm_term(terms[i]); norm_term(terms.back());
        } else {
            uint32_t w1 = scale_gf4_vec(tj.w, sp.nw, alpha);
            if (w1 == ti.w) w1 = scale_gf4_vec(w1, sp.nw, 2);
            terms[i].w = w1;
            terms.push_back({ti.u, ti.v, ti.w ^ w1});
            norm_term(terms[i]); norm_term(terms.back());
        }
    }

    void run(double max_sec, uint64_t seed, const string& save_path) {
        Rng rng(seed);
        auto t0 = chrono::steady_clock::now();
        int best_R = (int)best_terms.size();
        uint64_t step = 0, walk = 0;
        cout << "\n=== GF(4) FLIP-GRAPH: " << sp.name << " (" << sp.nu << "x" << sp.nv << "->" << sp.nw
             << ") | init_R=" << best_R << " | " << max_sec << "s ===" << endl;
        while (true) {
            step++;
            if ((step & 16383) == 0) {
                if (chrono::duration<double>(chrono::steady_clock::now() - t0).count() >= max_sec) break;
            }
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
                cout << "  [" << sp.name << " t=" << fixed << setprecision(2) << dt
                     << "s flips=" << total_flips << "] NEW BEST R_GF4 = " << best_R
                     << " (=> " << 3 * best_R << " T over GF(2)!, verified=" << (ok ? "PASS" : "FAIL") << ")" << endl;
                if (ok && !save_path.empty()) {
                    ofstream fout(save_path);
                    fout << "# " << sp.name << " R_GF4=" << best_R << " (GF2_T=" << 3 * best_R << ")\n";
                    for (const auto& t : best_terms) fout << hex << t.u << " " << t.v << " " << t.w << dec << "\n";
                }
            } else {
                walk++;
                if ((int)terms.size() == best_R && (walk % 300 == 0)) plus_one_split(rng);
                else if ((int)terms.size() > best_R && (walk % 1200 == 0)) { terms = best_terms; plus_one_split(rng); }
                else if (walk > 25000) { terms = best_terms; walk = 0; plus_one_split(rng); }
            }
        }
        cout << "  [" << sp.name << " FINAL] best R_GF4 = " << best_R << " (=> " << 3 * best_R
             << " T over GF(2)!) flips=" << total_flips << " verified=" << (sp.verify(best_terms) ? "PASS" : "FAIL") << endl;
    }
};

// ============================================================================
// Also exact GF(2) flip-graph for local Q^m-CRT pair blocks & pushing R=56 gf4096_xy_xy64!
// ============================================================================
struct Term2 { uint32_t u, v, w; };
struct Spec2 {
    string name; int nu, nv, nw;
    vector<vector<uint32_t>> T;
    bool verify(const vector<Term2>& ts) const {
        for (int i = 0; i < nu; ++i) for (int j = 0; j < nv; ++j) {
            uint32_t g = 0;
            for (const auto& t : ts) if (((t.u >> i) & 1) && ((t.v >> j) & 1)) g ^= t.w;
            if (g != T[i][j]) return false;
        }
        return true;
    }
};

vector<Term2> quick_flip2(const Spec2& sp, vector<Term2> init, double sec, uint64_t seed) {
    Rng rng(seed);
    auto terms = init;
    auto reduce_around = [&](int idx) {
        auto rec = [&](auto& self, int i) -> void {
            if (i < 0 || i >= (int)terms.size()) return;
            if (!terms[i].u || !terms[i].v || !terms[i].w) { terms[i] = terms.back(); terms.pop_back(); return; }
            uint32_t u = terms[i].u, v = terms[i].v, w = terms[i].w;
            int R = (int)terms.size();
            for (int k = 0; k < R; ++k) {
                if (k == i) continue;
                if (terms[k].u == u && terms[k].v == v) { terms[k].w ^= w; terms[i] = terms.back(); terms.pop_back(); self(self, k == R - 1 ? i : k); return; }
                if (terms[k].u == u && terms[k].w == w) { terms[k].v ^= v; terms[i] = terms.back(); terms.pop_back(); self(self, k == R - 1 ? i : k); return; }
                if (terms[k].v == v && terms[k].w == w) { terms[k].u ^= u; terms[i] = terms.back(); terms.pop_back(); self(self, k == R - 1 ? i : k); return; }
            }
        };
        rec(rec, idx);
    };
    for (int i = (int)terms.size() - 1; i >= 0; --i) reduce_around(i);
    auto best = terms;
    int best_R = (int)best.size();
    auto t0 = chrono::steady_clock::now();
    uint64_t step = 0, walk = 0, flips = 0;
    int cj[256], cax[256];
    while (true) {
        step++;
        if ((step & 8191) == 0 && chrono::duration<double>(chrono::steady_clock::now() - t0).count() >= sec) break;
        int R = (int)terms.size();
        bool moved = false;
        for (int tr = 0; tr < 6; ++tr) {
            int i = rng.next_u32(R);
            uint32_t ui = terms[i].u, vi = terms[i].v, wi = terms[i].w;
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
            int R2 = (int)terms.size();
            int i = rng.next_u32(R2), j = rng.next_u32(R2 - 1); if (j >= i) j++;
            int ax = rng.next_u32(3);
            Term2 ti = terms[i], tj = terms[j];
            if (ax == 0 && ti.u != tj.u) { terms[i].u = tj.u; terms.push_back({ti.u ^ tj.u, ti.v, ti.w}); }
            else if (ax == 1 && ti.v != tj.v) { terms[i].v = tj.v; terms.push_back({ti.u, ti.v ^ tj.v, ti.w}); }
            else if (ti.w != tj.w) { terms[i].w = tj.w; terms.push_back({ti.u, ti.v, ti.w ^ tj.w}); }
        }
        if ((int)terms.size() < best_R) {
            best_R = (int)terms.size(); best = terms; walk = 0;
        } else {
            walk++;
            if ((int)terms.size() == best_R && walk % 300 == 0) {
                int R2 = (int)terms.size();
                int i = rng.next_u32(R2), j = rng.next_u32(R2 - 1); if (j >= i) j++;
                Term2 ti = terms[i], tj = terms[j];
                if (ti.u != tj.u) { terms[i].u = tj.u; terms.push_back({ti.u ^ tj.u, ti.v, ti.w}); }
            } else if ((int)terms.size() > best_R && walk % 1200 == 0) {
                terms = best;
            }
        }
    }
    assert(sp.verify(best));
    cout << "  [" << sp.name << "] best_R = " << best.size() << " (flips=" << flips << ", PASS)" << endl;
    return best;
}

int main(int argc, char** argv) {
    string out_dir = (argc > 1) ? argv[1] : ".";

    // 1. GF(4^3) (x*y, x*y^4) over GF(4) -> lifts to GF(2^6) (x*y, x*y^4)
    {
        // z^3 + z + 1 is irreducible over GF(4)!
        GF4Ext ext3(3, {1, 1, 0});
        assert(is_irred_gf4(3, {1, 1, 0}));
        Tensor4Spec sp;
        sp.name = "gf4_3_xy_xy4"; sp.nu = 3; sp.nv = 3; sp.nw = 6;
        sp.T.assign(3, vector<uint32_t>(3, 0));
        vector<Term4> seed;
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
            uint32_t x = 1u << (2 * i), y = 1u << (2 * j), y4 = ext3.frob4(y);
            sp.T[i][j] = ext3.mul(x, y) | (ext3.mul(x, y4) << 6);
            seed.push_back({x, y, sp.T[i][j]});
        }
        FlipGF4 eng(sp, seed);
        eng.run(8.0, 0x1111222233334444ULL, out_dir + "/gf4_3_xy_xy4_best.txt");
    }

    // 2. GF(4^6) (x*y, x*y^4) over GF(4) -> lifts to GF(2^12) (x*y, x*y^4)!
    {
        // Find an irreducible degree-6 polynomial over GF(4): z^6 + c1 z + c0
        vector<uint8_t> red6;
        for (int c2 = 0; c2 < 4 && red6.empty(); ++c2)
            for (int c1 = 0; c1 < 4 && red6.empty(); ++c1)
                for (int c0 = 1; c0 < 4 && red6.empty(); ++c0) {
                    vector<uint8_t> cand = {(uint8_t)c0, (uint8_t)c1, (uint8_t)c2, 0, 0, 0};
                    if (is_irred_gf4(6, cand)) red6 = cand;
                }
        assert(!red6.empty());
        cout << "[GF(4^6)] Found irred poly: z^6 + " << (int)red6[2] << "z^2 + " << (int)red6[1] << "z + " << (int)red6[0] << endl;
        GF4Ext ext6(6, red6);
        Tensor4Spec sp;
        sp.name = "gf4_6_xy_xy4"; sp.nu = 6; sp.nv = 6; sp.nw = 12;
        sp.T.assign(6, vector<uint32_t>(6, 0));
        vector<Term4> seed;
        for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) {
            uint32_t x = 1u << (2 * i), y = 1u << (2 * j), y4 = ext6.frob4(y);
            sp.T[i][j] = ext6.mul(x, y) | (ext6.mul(x, y4) << 12);
            seed.push_back({x, y, sp.T[i][j]});
        }
        FlipGF4 eng(sp, seed);
        eng.run(45.0, 0x5555666677778888ULL, out_dir + "/gf4_6_xy_xy4_best.txt");
    }

    // 3. Exact local Q^m-CRT block ranks for (x*y mod t^m, x*y^2 mod t^m) & (mod (t^2+t+1)^2)!
    cout << "\n=== Local Q^m-CRT Pair Block Ranks for (x(t)*y(t), x(t)*y(t)^2) ===" << endl;
    for (int m = 2; m <= 5; ++m) {
        Spec2 sp;
        sp.name = "mod_t" + to_string(m);
        sp.nu = m; sp.nv = m; sp.nw = 2 * m;
        sp.T.assign(m, vector<uint32_t>(m, 0));
        vector<Term2> sd;
        for (int i = 0; i < m; ++i) for (int j = 0; j < m; ++j) {
            uint32_t w = 0;
            if (i + j < m) w |= (1u << (i + j));         // coeff of t^{i+j} in x*y
            if (i + 2 * j < m) w |= (1u << (m + i + 2 * j)); // coeff of t^{i+2j} in x*y^2
            sp.T[i][j] = w;
            if (w) sd.push_back({1u << i, 1u << j, w});
        }
        quick_flip2(sp, sd, 4.0, 0x99990000ULL + m);
    }
    // mod (t^2+t+1)^2 = t^4 + t^2 + 1 (deg 4):
    {
        auto pmul_mod_q2 = [](uint32_t a, uint32_t b) -> uint32_t {
            uint32_t p = 0;
            for (int i = 0; i < 4; ++i) if ((a >> i) & 1) p ^= (b << i);
            // Reduce mod t^4 + t^2 + 1 (0x15)
            for (int k = 6; k >= 4; --k) if ((p >> k) & 1) p ^= (0x15u << (k - 4));
            return p & 15;
        };
        Spec2 sp;
        sp.name = "mod_Q2_sq"; sp.nu = 4; sp.nv = 4; sp.nw = 8;
        sp.T.assign(4, vector<uint32_t>(4, 0));
        vector<Term2> sd;
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) {
            uint32_t x = 1u << i, y = 1u << j, y2 = pmul_mod_q2(y, y);
            uint32_t w = pmul_mod_q2(x, y) | (pmul_mod_q2(x, y2) << 4);
            sp.T[i][j] = w;
            if (w) sd.push_back({x, y, w});
        }
        quick_flip2(sp, sd, 6.0, 0xAAAA1111ULL);
    }
    // Also push verified R=56 gf4096_xy_xy64 deeper for 30s!
    {
        ifstream fin(out_dir + "/fast_best_gf4096_xy_xy64_R56.txt");
        if (fin) {
            vector<Term2> s56;
            string ln;
            while (getline(fin, ln)) {
                if (ln.empty() || ln[0] == '#') continue;
                stringstream ss(ln); uint32_t u, v, w;
                if (ss >> u >> v >> w) s56.push_back({u, v, w});
            }
            if (s56.size() == 56) {
                cout << "\n=== Deep Push on Verified R=56 GF(2^12) (x*y, x*y^64) ===" << endl;
                // Reconstruct spec from s56
                Spec2 sp; sp.name = "gf4096_xy_xy64_deep"; sp.nu = 12; sp.nv = 12; sp.nw = 24;
                sp.T.assign(12, vector<uint32_t>(12, 0));
                for (int i = 0; i < 12; ++i) for (int j = 0; j < 12; ++j)
                    for (const auto& t : s56) if (((t.u >> i) & 1) && ((t.v >> j) & 1)) sp.T[i][j] ^= t.w;
                auto best = quick_flip2(sp, s56, 30.0, 0xBEEF565656565656ULL);
                if (best.size() < 56) {
                    ofstream fout(out_dir + "/fast_best_gf4096_xy_xy64_R" + to_string(best.size()) + ".txt");
                    fout << "# gf4096_xy_xy64 R=" << best.size() << " nu=12 nv=12 nw=24\n";
                    for (const auto& t : best) fout << t.u << " " << t.v << " " << t.w << "\n";
                }
            }
        }
    }
    return 0;
}
