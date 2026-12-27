// Council #5 Round 2 (Chair 1: Neon XHigh) — Clash #1 Part (b):
// Exact Exhaustive C++20 Quotient-Space Solver for 12-Wire & 13-Wire GF(64) Inversion (inv6 <= 18 T / <= 17 T).
// Fast early-stop on cov_p2 >= 1 (still 100% exhaustive whenever cov == 0!).
// Resource caps: CPU-only, single-threaded, peak RSS < 120 MB.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace std;
using U = uint64_t;

static inline unsigned mul8(unsigned a, unsigned b) {
    unsigned r = 0;
    for (; b; b >>= 1) { if (b & 1) r ^= a; a <<= 1; if (a & 8) a ^= 11; }
    return r;
}
static inline unsigned inv8(unsigned n) { n = mul8(n, n); return mul8(n, mul8(n, n)); }
static inline int parity(unsigned x) { return popcount(x) & 1; }

struct Bin {
    U r[64]{}, tag[64]{};
    int out_bits = 6;
    bool put(U a, U w = 0) {
        while (a) {
            int i = countr_zero(a);
            if (!r[i]) { r[i] = a; tag[i] = w; return true; }
            a ^= r[i]; w ^= tag[i];
        }
        return false;
    }
    U reduce(U a) const {
        U h = 0, o = 0;
        while (a) {
            int i = countr_zero(a);
            if (!r[i]) { o ^= U(1) << i; a &= a - 1; continue; }
            a ^= r[i]; h ^= tag[i];
        }
        U out = h;
        int t = out_bits;
        for (int i = 0; i < 64; i++) if (!r[i]) { if (t < 64) out |= ((o >> i) & 1) << t; t++; }
        return out;
    }
};

struct Basis6 {
    unsigned char c[6]{};
    int rank() const { int n = 0; for (auto u : c) n += !!u; return n; }
    void add(unsigned x) {
        while (x) { int i = countr_zero(x); if (!c[i]) { c[i] = x; return; } x ^= c[i]; }
    }
    void merge(const Basis6& d) { for (auto x : d.c) if (x) add(x); }
};

struct Group { U residue; unsigned start; Basis6 basis; unsigned char rk; };

struct SearchRes {
    int dim_signals, target_bits, zero_rank, max_dim_p1, max_dim_p2;
    uint64_t covers_p1, covers_p2;
    array<int, 7> hist;
};

SearchRes search_dimP2(const vector<U>& sigs, const vector<U>& targets, bool stop_on_first = true) {
    int m = (int)targets.size();
    Bin s; s.out_bits = m;
    vector<U> indep_sigs;
    for (U v : sigs) if (s.put(v)) indep_sigs.push_back(v);
    int eff_d = (int)indep_sigs.size();
    for (int j = 0; j < m; j++) assert(s.put(targets[j], U(1) << j));

    U tab[8][256];
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 256; j++)
            tab[i][j] = s.reduce(U(j) << (8 * i));

    U len = U(1) << eff_d;
    vector<U> vs(len, 0);
    for (U i = 1; i < len; i++) vs[i] = vs[i & (i - 1)] ^ indep_sigs[countr_zero(i)];

    size_t n_planes = (size_t)(len - 1) * (len - 2) / 6;
    vector<U> keys; keys.reserve(n_planes);
    for (U a = 1; a < len; a++)
        for (U b = a + 1; b < len; b++)
            if ((a ^ b) > b) {
                U v = vs[a] & vs[b], w = 0;
                for (int i = 0; i < 8; i++, v >>= 8) w ^= tab[i][v & 255];
                keys.push_back(w);
            }
    sort(keys.begin(), keys.end());
    keys.erase(unique(keys.begin(), keys.end()), keys.end());

    const unsigned omask = (1u << m) - 1u;
    vector<Group> groups;
    Basis6 base;
    array<int, 7> hist{};
    for (size_t i = 0; i < keys.size();) {
        U r = keys[i] >> m;
        unsigned o = (unsigned)(keys[i] & omask);
        Basis6 b;
        size_t j = i;
        while (j < keys.size() && (keys[j] >> m) == r) { b.add(o ^ (unsigned)(keys[j] & omask)); j++; }
        if (!r) { b.add(o); base = b; }
        else {
            Basis6 merged = base; merged.merge(b);
            int extra_rk = merged.rank() - base.rank();
            hist[extra_rk]++;
            groups.push_back({r, o, b, (unsigned char)extra_rk});
        }
        i = j;
    }

    int zrk = base.rank(), best_p1 = zrk;
    uint64_t cov_p1 = 0;
    for (auto& g : groups) {
        int r = zrk + g.rk;
        if (r > best_p1) best_p1 = r;
        if (r == m) cov_p1++;
    }
    if (stop_on_first && cov_p1 > 0) {
        return {eff_d, m, zrk, best_p1, m, cov_p1, cov_p1, hist};
    }

    size_t H = 1;
    while (H < groups.size() * 2 + 16) H <<= 1;
    vector<int> htab(H, -1);
    auto hlook = [&](U key) -> int {
        size_t idx = (key * 0x9E3779B97F4A7C15ULL) & (H - 1);
        while (htab[idx] >= 0 && groups[htab[idx]].residue != key) idx = (idx + 1) & (H - 1);
        return htab[idx];
    };
    vector<int> by_rk[7];
    int max_rk = 0;
    for (int i = 0; i < (int)groups.size(); i++) {
        size_t idx = (groups[i].residue * 0x9E3779B97F4A7C15ULL) & (H - 1);
        while (htab[idx] >= 0) idx = (idx + 1) & (H - 1);
        htab[idx] = i;
        by_rk[groups[i].rk].push_back(i);
        if (groups[i].rk > max_rk) max_rk = groups[i].rk;
    }

    int best_p2 = best_p1;
    uint64_t cov_p2 = 0;
    bool done = false;
    auto check_pair = [&](int i, int j) {
        Basis6 v = base;
        v.merge(groups[i].basis);
        v.merge(groups[j].basis);
        int k = hlook(groups[i].residue ^ groups[j].residue);
        if (k >= 0) {
            v.merge(groups[k].basis);
            v.add(groups[i].start ^ groups[j].start ^ groups[k].start);
        }
        int rk = v.rank();
        if (rk > best_p2) best_p2 = rk;
        if (rk == m) {
            cov_p2++;
            if (stop_on_first) done = true;
        }
    };

    for (int ri = max_rk; ri >= 0 && !done; ri--) {
        if (by_rk[ri].empty()) continue;
        for (int rj = ri; rj >= 0 && !done; rj--) {
            if (by_rk[rj].empty()) continue;
            if (zrk + ri + rj + rj + 1 < m) continue;
            if (ri == rj) {
                const auto& vec = by_rk[ri];
                for (size_t a = 0; a < vec.size() && !done; a++)
                    for (size_t b = a + 1; b < vec.size() && !done; b++)
                        check_pair(vec[a], vec[b]);
            } else {
                for (int i : by_rk[ri]) {
                    if (done) break;
                    for (int j : by_rk[rj]) {
                        check_pair(i, j);
                        if (done) break;
                    }
                }
            }
        }
    }
    return {eff_d, m, zrk, best_p1, best_p2, cov_p1, cov_p2, hist};
}

int main() {
    U x[6]{}, w[3]{}, cw[3]{}, bw[3]{}, out[6]{};
    int L17[6] = {6, 2, 7, 1, 4, 5}, R17[6] = {5, 4, 6, 3, 1, 2};
    U raw17[6]{};
    int LK[6] = {1, 2, 4, 3, 5, 6}, RK[6] = {1, 2, 4, 3, 5, 6};
    U rawK[6]{};

    for (unsigned a = 0; a < 8; a++) {
        for (unsigned b = 0; b < 8; b++) {
            unsigned u = a | (b << 3);
            U bit = U(1) << u;
            unsigned n = mul8(a, a) ^ mul8(a, b) ^ mul8(5, mul8(b, b));
            unsigned wi = inv8(n);
            unsigned c_out = mul8(a, wi);      // exact half_search.py c = a * w
            unsigned b_out = mul8(b, wi);      // exact half_search.py d = b * w
            unsigned oo = (c_out ^ b_out) | (b_out << 3);
            for (int j = 0; j < 6; j++) {
                if ((u >> j) & 1) x[j] |= bit;
                if ((oo >> j) & 1) out[j] |= bit;
                if (parity(L17[j] & a) & parity(R17[j] & b)) raw17[j] |= bit;
                if (parity(LK[j] & a) & parity(RK[j] & b)) rawK[j] |= bit;
            }
            for (int j = 0; j < 3; j++) {
                if ((wi >> j) & 1) w[j] |= bit;
                if ((c_out >> j) & 1) cw[j] |= bit;
                if ((b_out >> j) & 1) bw[j] |= bit;
            }
        }
    }

    auto wedge6 = [](int a, int b) {
        int val = 0, k = 0;
        for (int j = 0; j < 6; j++)
            for (int i = 0; i < j; i++) {
                if ((((a >> j) & (b >> i)) ^ ((b >> j) & (a >> i))) & 1) val |= 1 << k;
                k++;
            }
        return val;
    };
    int n19_raw_id[6] = {72, 6199, 3295, 7622, 38, 2049};
    U raw19[6]{};
    for (int i = 1; i < 64; i++)
        for (int j = i + 1; j < 64; j++)
            if ((i ^ j) > j) {
                int wd = wedge6(i, j);
                for (int r = 0; r < 6; r++)
                    if (wd == n19_raw_id[r]) {
                        U li = 0, lj = 0;
                        for (int bit = 0; bit < 6; bit++) {
                            if ((i >> bit) & 1) li ^= x[bit];
                            if ((j >> bit) & 1) lj ^= x[bit];
                        }
                        raw19[r] = li & lj;
                    }
            }
    int n19_proj_mask[3] = {6, 17, 40};
    U proj19[3]{};
    for (int p = 0; p < 3; p++)
        for (int r = 0; r < 6; r++)
            if ((n19_proj_mask[p] >> r) & 1) proj19[p] ^= raw19[r];

    U sig19[15];
    for (int i = 0; i < 6; i++) sig19[i] = x[i];
    for (int i = 0; i < 3; i++) sig19[6 + i] = w[i];
    for (int i = 0; i < 6; i++) sig19[9 + i] = raw19[i];
    int n19_pairs[4][2] = {{29189, 3346}, {20561, 11782}, {23558, 9169}, {32274, 5}};
    U p19[4]{};
    for (int k = 0; k < 4; k++) {
        U u = 0, v = 0;
        for (int i = 0; i < 15; i++) {
            if ((n19_pairs[k][0] >> i) & 1) u ^= sig19[i];
            if ((n19_pairs[k][1] >> i) & 1) v ^= sig19[i];
        }
        p19[k] = u & v;
    }

    vector<U> v_out(out, out + 6), v_cw(cw, cw + 3), v_bw(bw, bw + 3);

    auto show = [](const char* label, const SearchRes& r) {
        cout << "  " << label << " (d=" << r.dim_signals << ", m=" << r.target_bits
             << "): zrk=" << r.zero_rank << " maxP1=" << r.max_dim_p1 << "(cov=" << r.covers_p1
             << ") maxP2=" << r.max_dim_p2 << "(cov=" << r.covers_p2 << ") hist=[";
        for (int i = 0; i <= r.target_bits; i++) cout << (i ? "," : "") << r.hist[i];
        cout << "]" << endl;
    };

    cout << "=== A. EXACT narrow19 (c=a*w, b*w) 12-WIRE 18-T & 17-T CHECKS ===" << endl;
    vector<U> s_n19_c = {x[3], x[4], x[5], w[0], w[1], w[2], cw[0], cw[1], cw[2]};
    vector<U> s_n19_cp = {x[3], x[4], x[5], w[0], w[1], w[2], cw[0], cw[1], cw[2], proj19[0], proj19[1], proj19[2]};
    vector<U> s_n19_p4 = {x[2], x[3], x[4], x[5], w[0], w[1], w[2], p19[0], p19[1], p19[2], p19[3]};
    show("(b, w, c=a*w) d=9 -> b*w(5g)", search_dimP2(s_n19_c, v_bw));
    show("(a2, b, w, PAIRS[0..3]) d=11 -> b*w(5g)", search_dimP2(s_n19_p4, v_bw));
    show("(b, w, c=a*w, proj19) d=12 -> b*w(5g)", search_dimP2(s_n19_cp, v_bw));

    cout << "\n=== B. ALL 20 3-SUBSETS OF raw17 WITH FULL x (6x+3w+3raw = 12 WIRES!) -> out6(8g=17T) ===" << endl;
    int cov17_3raw = 0, max_p2_3raw = 0;
    for (int i = 0; i < 6; i++)
        for (int j = i + 1; j < 6; j++)
            for (int k = j + 1; k < 6; k++) {
                vector<U> s = {x[0], x[1], x[2], x[3], x[4], x[5], w[0], w[1], w[2], raw17[i], raw17[j], raw17[k]};
                auto r = search_dimP2(s, v_out);
                if (r.covers_p2) { cov17_3raw++; cout << "  >>> HIT 17T on raw17(" << i << "," << j << "," << k << ")!" << endl; }
                if (r.max_dim_p2 > max_p2_3raw) max_p2_3raw = r.max_dim_p2;
            }
    cout << "  Exhausted all 20 3-subsets of raw17 (6x+3w+3raw, d=12): cov17=" << cov17_3raw << ", max_dim_p2=" << max_p2_3raw << "/6" << endl;

    cout << "\n=== C. MID-NORM RETIREMENT (5x+3w+4raw = 12 WIRES!) -> out6(8g=17T) (ALL 15 4-SUBSETS OF rawK) ===" << endl;
    int cov17_4raw = 0, max_p2_4raw = 0;
    for (int d1 = 0; d1 < 6; d1++)
        for (int d2 = d1 + 1; d2 < 6; d2++) {
            vector<U> s = {x[1], x[2], x[3], x[4], x[5], w[0], w[1], w[2]};
            for (int r = 0; r < 6; r++) if (r != d1 && r != d2) s.push_back(rawK[r]);
            auto res = search_dimP2(s, v_out);
            if (res.covers_p2) { cov17_4raw++; cout << "  >>> HIT 17T on 5x+3w+4rawK drop(" << d1 << "," << d2 << ")!" << endl; }
            if (res.max_dim_p2 > max_p2_4raw) max_p2_4raw = res.max_dim_p2;
        }
    cout << "  Exhausted all 15 4-subsets of rawK (5x+3w+4raw, d=12): cov17=" << cov17_4raw << ", max_dim_p2=" << max_p2_4raw << "/6" << endl;

    cout << "\n=== D. 13-WIRE SITES (d=13: 14 sites in #47!) -> out6(8g=17T) & halves ===" << endl;
    vector<U> s13K = {x[2], x[3], x[4], x[5], w[0], w[1], w[2], rawK[0], rawK[1], rawK[2], rawK[3], rawK[4], rawK[5]};
    vector<U> s13_17 = {x[2], x[3], x[4], x[5], w[0], w[1], w[2], raw17[0], raw17[1], raw17[2], raw17[3], raw17[4], raw17[5]};
    vector<U> s13_6x4r = {x[0], x[1], x[2], x[3], x[4], x[5], w[0], w[1], w[2], raw17[0], raw17[1], raw17[2], raw17[3]};
    show("4x+3w+6rawK (d=13) -> out6(8g=17T)", search_dimP2(s13K, v_out));
    show("4x+3w+6raw17 (d=13) -> out6(8g=17T)", search_dimP2(s13_17, v_out));
    show("6x+3w+4raw17[0..3] (d=13) -> out6(8g=17T)", search_dimP2(s13_6x4r, v_out));
    show("4x+3w+6rawK (d=13) -> b*w(4g/5g)", search_dimP2(s13K, v_bw));
    show("4x+3w+6rawK (d=13) -> a*w(4g/5g)", search_dimP2(s13K, v_cw));
    show("6x+3w+4raw17[0..3] (d=13) -> b*w(4g/5g)", search_dimP2(s13_6x4r, v_bw));
    show("6x+3w+4raw17[0..3] (d=13) -> a*w(4g/5g)", search_dimP2(s13_6x4r, v_cw));
    return 0;
}
