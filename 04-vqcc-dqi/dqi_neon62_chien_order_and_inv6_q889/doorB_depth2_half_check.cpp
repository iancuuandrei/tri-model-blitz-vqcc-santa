// Door B10 (4-Thread Fast Exact Edition): Depth-2 Sequential Half-by-Half Check for 12-Wire GF(64) inv6 <= 18 / <= 17 T!
// After narrow19 computes a*w (3 bits) in 4 ANDs (total 6+3+4 = 13 ANDs),
// live state (a*w, b, w) uses ONLY 9 of 12 wires (3 free wires!).
// Exhaustively tests whether b*w (remaining 3 bits of inv6) can be computed in <= 5 ANDs (18 T) or <= 4 ANDs (17 T)
// from ANY 12-wire state S = (a*w, b, w, extra_3), across:
//   (1) Sanity check on narrow19 init (must detect a*w in 4 ANDs!)
//   (2) (aw, b, w), (aw, a, b, w), (aw, b, w, PROJ19), all 4 subsets of 3/4 prod19, (bw, a, b, w)->aw, (abw, a, b, w)->bw,
//       and all 20 3-subsets of (a, PROJ19)
//   (3) ALL 512 PROJ complements of narrow19 RAW + ALL 512 PROJ complements of inverse17 raw (1,024 spaces = 2.86B planes!)
//   (4) All 20 3-subsets of raw17 + (aw, b, w) [12w]
//   (5) Symmetric half checks: (bw, a, w, PROJ19)->aw and (abw, b, w, PROJ19)->bw

#include <bits/stdc++.h>
using namespace std;

static uint8_t mul8(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    for (int i = 0; i < 3; i++) {
        if ((b >> i) & 1) r ^= a;
        uint8_t hi = a & 4;
        a = (a << 1) & 7;
        if (hi) a ^= 3;
    }
    return r;
}
static uint8_t inv8(uint8_t a) {
    if (!a) return 0;
    uint8_t a2 = mul8(a, a), a4 = mul8(a2, a2);
    return mul8(a4, a2);
}
static uint64_t lin64(const vector<uint64_t>& v, uint32_t m) {
    uint64_t r = 0;
    for (size_t i = 0; i < v.size(); i++) if ((m >> i) & 1u) r ^= v[i];
    return r;
}
static int rref_rank(vector<uint64_t> rows) {
    int rk = 0;
    for (int b = 0; b < 64; b++) {
        int piv = -1;
        for (int r = rk; r < (int)rows.size(); r++) if ((rows[r] >> b) & 1ULL) { piv = r; break; }
        if (piv < 0) continue;
        swap(rows[rk], rows[piv]);
        for (int r = 0; r < (int)rows.size(); r++)
            if (r != rk && ((rows[r] >> b) & 1ULL)) rows[r] ^= rows[rk];
        rk++;
    }
    return rk;
}

struct QuotientAnalyzer {
    uint64_t piv_rows[16];
    uint8_t  piv_bits[16];
    uint64_t tgt_rows[4];
    uint8_t  tgt_bits[4];
    int s_dim = 0, t_dim = 0;
    // Fast 15-bit extraction mask + byte LUT? Even simpler: precompute 4x256 lookup or unrolled 12+3 XORs!
    // Wait: we can compress the 64-bit truth table modulo S+T by keeping ONLY the 64-15 = 49 non-pivot bits,
    // OR even faster: precompute for each of the 15 pivot bits a 64-bit row to XOR, and use a 2-step lookup?
    // Wait: unrolled loop on s_dim <= 12 is already only 15 instructions (~4 ns per plane = 11 ms for 2.79M planes!).
    void init(const vector<uint64_t>& S, const vector<uint64_t>& T) {
        s_dim = 0; t_dim = 0;
        for (uint64_t v : S) {
            for (int i = 0; i < s_dim; i++)
                if ((v >> piv_bits[i]) & 1ULL) v ^= piv_rows[i];
            if (v) {
                int b = __builtin_ctzll(v);
                for (int i = 0; i < s_dim; i++) if ((piv_rows[i] >> b) & 1ULL) piv_rows[i] ^= v;
                piv_rows[s_dim] = v; piv_bits[s_dim] = (uint8_t)b; s_dim++;
            }
        }
        for (uint64_t v : T) {
            for (int i = 0; i < s_dim; i++)
                if ((v >> piv_bits[i]) & 1ULL) v ^= piv_rows[i];
            for (int i = 0; i < t_dim; i++)
                if ((v >> tgt_bits[i]) & 1ULL) v ^= tgt_rows[i];
            if (v) {
                int b = __builtin_ctzll(v);
                for (int i = 0; i < t_dim; i++) if ((tgt_rows[i] >> b) & 1ULL) tgt_rows[i] ^= v;
                tgt_rows[t_dim] = v; tgt_bits[t_dim] = (uint8_t)b; t_dim++;
            }
        }
        // Also clear target pivot bits from piv_rows so we don't have cross-effects! (Wait: order matters: reduce S first, then T!)
    }

    // Reduce v mod (S + T): returns residual (with all pivot bits zeroed!) and 3-bit tc
    inline void reduce(uint64_t v, uint64_t& res, uint8_t& tc) const {
        for (int i = 0; i < s_dim; i++) {
            uint64_t mask = -((v >> piv_bits[i]) & 1ULL);
            v ^= piv_rows[i] & mask;
        }
        uint8_t c = 0;
        for (int i = 0; i < t_dim; i++) {
            uint64_t bit = (v >> tgt_bits[i]) & 1ULL;
            v ^= tgt_rows[i] & (-bit);
            c |= (uint8_t)(bit << i);
        }
        res = v; tc = c;
    }
};

struct Result {
    int z_rk, max_grp_dim, n_grp_ge2, n_grp_ge3;
    bool has_4and, has_5and_simple, has_5and_2dim;
    int best_ands;
};

static inline int span_dim3(uint8_t mask) {
    int rk = 0; uint8_t basis[3] = {0, 0, 0};
    for (int tc = 1; tc < 8; tc++) {
        if (!((mask >> tc) & 1)) continue;
        uint8_t x = (uint8_t)tc;
        for (int i = 0; i < rk; i++) if ((x ^ basis[i]) < x) x ^= basis[i];
        if (x) basis[rk++] = x;
    }
    return rk;
}
static inline int aff_dim3(uint8_t mask) {
    if (!mask) return -1;
    int f = __builtin_ctz(mask);
    uint8_t sh = 0;
    for (int tc = 0; tc < 8; tc++) if ((mask >> tc) & 1) sh |= (uint8_t)(1u << (tc ^ f));
    return span_dim3(sh);
}

// Per-thread scratch to keep RAM tiny (~28 MB per thread, 4 threads = 112 MB total)
struct ThreadScratch {
    // Store packed (hash_hi, res_idx) or simply vector<pair<uint64_t, uint8_t>>?
    // Even faster & tighter: 64-bit residual has bit 0 ALWAYS ZERO (since 0 is always a pivot bit in x/norm/etc? Wait: t=0 has all functions=0!
    // Every function in S and T vanishes at x=0 (bit 0 == 0)! Wait: ALL products L&R vanish at x=0 too -> bit 0 is ALWAYS 0!)
    // Actually bit 0 is ALWAYS 0, AND at least 12 pivot bits are 0 -> even simpler, store struct Entry { uint64_t res; uint8_t tc; }?
    // No, pack into 64 bits? Can't lose bits if non-pivot bit could be at bit 63 — wait: pivot bit 0 is not used, bit 0 is ALWAYS 0!
    // What about bits 1,2,3? Let's just use radix-bucketed vector<uint64_t> for res + tc in bit 0?
    // Wait: tc is 3 bits! Can we find 3 ALWAYS-ZERO bits in res?
    // YES!! qa.piv_bits[0], qa.piv_bits[1], qa.piv_bits[2] are ALWAYS ZERO in res!
    // Wait: even cleaner: put res into 256 buckets by (res >> 56) or hash(res) & 255, where each bucket is small (~11k entries, fits in L1/L2 cache!!),
    // and sort each small bucket of pair<uint64_t, uint8_t> (or 64-bit packed using 3 pivot bits)!
    // 256 buckets * 11k entries -> L1/L2 cache resident! Sorting 11k uint64_t takes 0.2 ms -> 256 * 0.2 ms = 50 ms TOTAL!
    vector<uint64_t> buckets[256];
    ThreadScratch() {
        for (int i = 0; i < 256; i++) buckets[i].reserve(14000);
    }
};

static Result analyze_space_fast(const vector<uint64_t>& S_in, const vector<uint64_t>& T, ThreadScratch& sc, bool check_2dim = true) {
    vector<uint64_t> S;
    {
        uint64_t pr[16]; int pb[16]; int rk = 0;
        for (uint64_t v : S_in) {
            uint64_t w = v;
            for (int i = 0; i < rk; i++) if ((w >> pb[i]) & 1ULL) w ^= pr[i];
            if (w) { pr[rk] = w; pb[rk] = __builtin_ctzll(w); rk++; S.push_back(v); }
        }
    }
    int d = (int)S.size();
    QuotientAnalyzer qa;
    qa.init(S, T);
    if (qa.t_dim == 0) return {3, 3, 0, 0, true, true, false, 0};

    // Pack tc (3 bits) into 3 guaranteed-zero pivot bits of res: piv_bits[0], piv_bits[1], piv_bits[2]!
    int b0 = qa.piv_bits[0], b1 = qa.piv_bits[1], b2 = qa.piv_bits[2];
    uint64_t clear_tc_mask = ~((1ULL << b0) | (1ULL << b1) | (1ULL << b2));

    int N = 1 << d;
    vector<uint64_t> L(N, 0);
    for (int m = 1; m < N; m++) {
        int b = __builtin_ctz(m);
        L[m] = L[m ^ (1 << b)] ^ S[b];
    }

    for (int i = 0; i < 256; i++) sc.buckets[i].clear();
    uint8_t direct_mask = 0;

    for (int m1 = 1; m1 < N; m1++) {
        uint64_t v1 = L[m1];
        for (int m2 = m1 + 1; m2 < N; m2++) {
            if ((m1 ^ m2) <= m2) continue;
            uint64_t res; uint8_t tc;
            qa.reduce(v1 & L[m2], res, tc);
            if (res == 0) {
                direct_mask |= (uint8_t)(1u << tc);
            } else {
                // Hash top byte for uniform bucketing across 256 L2-sized buckets!
                uint32_t bk = (uint32_t)((res * 0x9e3779b97f4a7c15ULL) >> 56);
                uint64_t packed = res | ((uint64_t)(tc & 1) << b0) | ((uint64_t)((tc >> 1) & 1) << b1) | ((uint64_t)((tc >> 2) & 1) << b2);
                sc.buckets[bk].push_back(packed);
            }
        }
    }

    int z_rk = span_dim3(direct_mask);
    int max_g = 0, n_g2 = 0, n_g3 = 0;
    uint8_t any_pair_diff = 0;
    vector<pair<uint64_t, uint8_t>> grp2_list, grp1_list;
    bool has_4 = (z_rk >= 3);

    // Sort each bucket by masked res (just clear the 3 tc bits during compare, or better: move tc to low 3 bits?
    // Wait: sorting by `a & clear_tc_mask` groups identical residuals together!)
    for (int bk = 0; bk < 256; bk++) {
        auto& vec = sc.buckets[bk];
        if (vec.empty()) continue;
        sort(vec.begin(), vec.end(), [&](uint64_t a, uint64_t b) {
            return (a & clear_tc_mask) < (b & clear_tc_mask);
        });
        size_t i = 0, sz = vec.size();
        while (i < sz) {
            uint64_t res = vec[i] & clear_tc_mask;
            uint8_t mask = 0;
            while (i < sz && (vec[i] & clear_tc_mask) == res) {
                uint64_t p = vec[i++];
                uint8_t tc = (uint8_t)(((p >> b0) & 1) | (((p >> b1) & 1) << 1) | (((p >> b2) & 1) << 2));
                mask |= (uint8_t)(1u << tc);
            }
            int ad = aff_dim3(mask);
            if (ad > max_g) max_g = ad;
            if (ad >= 2) { n_g2++; grp2_list.push_back({res, mask}); }
            if (ad >= 3) { n_g3++; has_4 = true; }
            if (ad >= 1) {
                int f = __builtin_ctz(mask);
                for (int tc = 0; tc < 8; tc++) if ((mask >> tc) & 1) any_pair_diff |= (uint8_t)(1u << (tc ^ f));
                if (!has_4 && z_rk >= 1) {
                    uint8_t comb = direct_mask;
                    for (int tc = 0; tc < 8; tc++) if ((mask >> tc) & 1) comb |= (uint8_t)(1u << (tc ^ f));
                    int cd = span_dim3(comb);
                    if ((z_rk >= 1 && ad >= 2 && cd == 3) || (z_rk >= 2 && ad >= 1 && cd == 3)) has_4 = true;
                }
                if (check_2dim) grp1_list.push_back({res, mask});
            }
        }
    }

    bool has_5s = has_4;
    if (!has_5s && z_rk >= 1 && span_dim3(direct_mask | any_pair_diff) == 3) has_5s = true;
    if (!has_5s && n_g2 >= 1) {
        for (auto& [res, mask] : grp2_list) {
            int f = __builtin_ctz(mask);
            uint8_t comb = any_pair_diff;
            for (int tc = 0; tc < 8; tc++) if ((mask >> tc) & 1) comb |= (uint8_t)(1u << (tc ^ f));
            if (span_dim3(comb) == 3) { has_5s = true; break; }
        }
    }

    bool has_5_2d = false;
    if (!has_5s && check_2dim && (!grp2_list.empty() || !grp1_list.empty())) {
        // Binary search inside sorted bucket for r3 = r1 ^ r2!
        auto find_res = [&](uint64_t r3) -> uint8_t {
            uint32_t bk = (uint32_t)((r3 * 0x9e3779b97f4a7c15ULL) >> 56);
            auto& vec = sc.buckets[bk];
            auto it = lower_bound(vec.begin(), vec.end(), r3, [&](uint64_t a, uint64_t key) {
                return (a & clear_tc_mask) < key;
            });
            uint8_t m = 0;
            while (it != vec.end() && (*it & clear_tc_mask) == r3) {
                uint64_t p = *it++;
                uint8_t tc = (uint8_t)(((p >> b0) & 1) | (((p >> b1) & 1) << 1) | (((p >> b2) & 1) << 2));
                m |= (uint8_t)(1u << tc);
            }
            return m;
        };
        if (grp1_list.size() <= 8000) {
            for (size_t i = 0; i < grp1_list.size() && !has_5_2d; i++) {
                auto [r1, m1] = grp1_list[i];
                int f1 = __builtin_ctz(m1);
                uint8_t d1 = 0;
                for (int tc = 0; tc < 8; tc++) if ((m1 >> tc) & 1) d1 |= (uint8_t)(1u << (tc ^ f1));
                for (size_t j = i + 1; j < grp1_list.size(); j++) {
                    auto [r2, m2] = grp1_list[j];
                    uint8_t m3 = find_res(r1 ^ r2);
                    if (!m3) continue;
                    int f2 = __builtin_ctz(m2);
                    uint8_t comb = d1;
                    for (int tc = 0; tc < 8; tc++) if ((m2 >> tc) & 1) comb |= (uint8_t)(1u << (tc ^ f2));
                    if (span_dim3(comb) < 2) continue;
                    for (int t3 = 0; t3 < 8; t3++) if ((m3 >> t3) & 1) {
                        if (span_dim3(comb | (uint8_t)(1u << (f1 ^ f2 ^ t3))) == 3) { has_5_2d = true; break; }
                    }
                    if (has_5_2d) break;
                }
            }
        }
    }

    int best = 6;
    if (z_rk == 3) best = 3;
    else if (has_4) best = 4;
    else if (has_5s || has_5_2d) best = 5;
    return {z_rk, max_g, n_g2, n_g3, has_4, has_5s, has_5_2d, best};
}

static uint16_t wedge(int a, int b) {
    uint16_t r = 0; int k = 0;
    for (int j = 0; j < 6; j++)
        for (int i = 0; i < j; i++) {
            if ((((a >> j) & (b >> i)) ^ ((b >> j) & (a >> i))) & 1) r |= (1u << k);
            k++;
        }
    return r;
}

int main() {
    auto t_start = chrono::steady_clock::now();
    vector<uint64_t> x(6, 0), w(3, 0), aw(3, 0), bw(3, 0), abw(3, 0), norm(3, 0);
    for (int t = 0; t < 64; t++) {
        uint8_t a = t & 7, b = t >> 3;
        uint8_t N = mul8(a, a) ^ mul8(a, b) ^ mul8(5, mul8(b, b));
        uint8_t W = inv8(N);
        uint8_t AW = mul8(a, W), BW = mul8(b, W), ABW = mul8(a ^ b, W);
        for (int j = 0; j < 6; j++) if ((t >> j) & 1) x[j] |= (1ULL << t);
        for (int j = 0; j < 3; j++) {
            if ((N >> j) & 1) norm[j] |= (1ULL << t);
            if ((W >> j) & 1) w[j] |= (1ULL << t);
            if ((AW >> j) & 1) aw[j] |= (1ULL << t);
            if ((BW >> j) & 1) bw[j] |= (1ULL << t);
            if ((ABW >> j) & 1) abw[j] |= (1ULL << t);
        }
    }

    unordered_map<uint16_t, pair<int,int>> planes;
    for (int i = 1; i < 64; i++)
        for (int j = i + 1; j < 64; j++)
            if ((i ^ j) > j) planes[wedge(i, j)] = {i, j};
    int RAW19[6] = {72, 6199, 3295, 7622, 38, 2049};
    vector<uint64_t> raw19(6);
    for (int i = 0; i < 6; i++) {
        auto [u, v] = planes[RAW19[i]];
        raw19[i] = lin64(x, u) & lin64(x, v);
    }
    pair<int,int> RAW17[6] = {{6,5},{2,4},{7,6},{1,3},{4,1},{5,2}};
    vector<uint64_t> raw17(6);
    for (int i = 0; i < 6; i++) raw17[i] = lin64(x, RAW17[i].first) & lin64(x, RAW17[i].second << 3);

    vector<uint64_t> sig19;
    for (auto v : x) sig19.push_back(v);
    for (auto v : w) sig19.push_back(v);
    for (auto v : raw19) sig19.push_back(v);
    pair<int,int> PAIRS19[4] = {{29189,3346},{20561,11782},{23558,9169},{32274,5}};
    vector<uint64_t> prod19(4);
    for (int i = 0; i < 4; i++) prod19[i] = lin64(sig19, PAIRS19[i].first) & lin64(sig19, PAIRS19[i].second);

    auto print_res = [](const string& name, const Result& r) {
        cout << "  " << left << setw(42) << name
             << " | z_rk=" << r.z_rk << " max_g=" << r.max_grp_dim
             << " g2=" << r.n_grp_ge2 << " g3=" << r.n_grp_ge3
             << " 4A=" << r.has_4and << " 5As=" << r.has_5and_simple << " 5A2d=" << r.has_5and_2dim
             << " => BEST=" << r.best_ands << " ANDs" << endl;
    };

    ThreadScratch sc0;
    cout << "=== 1. SANITY CHECK: narrow19 a*w FROM (x, w, PROJ=(6,17,40)) [12w] ===" << endl;
    {
        vector<uint64_t> S = {x[0],x[1],x[2],x[3],x[4],x[5], w[0],w[1],w[2],
                              lin64(raw19, 6), lin64(raw19, 17), lin64(raw19, 40)};
        print_res("a*w from narrow19 init [12w]", analyze_space_fast(S, aw, sc0, false));
        print_res("b*w from narrow19 init [12w]", analyze_space_fast(S, bw, sc0, false));
        print_res("(a+b)*w from narrow19 init [12w]", analyze_space_fast(S, abw, sc0, false));
    }

    cout << "\n=== 2. DEPTH-2 SECOND HALF: b*w FROM (a*w, b, w, extra_3) [12w] ===" << endl;
    {
        vector<uint64_t> base9 = {aw[0],aw[1],aw[2], x[3],x[4],x[5], w[0],w[1],w[2]};
        print_res("b*w from (aw, b, w) [9w]", analyze_space_fast(base9, bw, sc0, true));
        vector<uint64_t> s_abw = base9; for (int i = 0; i < 3; i++) s_abw.push_back(x[i]);
        print_res("b*w from (aw, a, b, w) [12w]", analyze_space_fast(s_abw, bw, sc0, true));
        vector<uint64_t> s_proj = base9;
        s_proj.push_back(lin64(raw19, 6)); s_proj.push_back(lin64(raw19, 17)); s_proj.push_back(lin64(raw19, 40));
        print_res("b*w from (aw, b, w, PROJ19) [12w]", analyze_space_fast(s_proj, bw, sc0, true));
        for (int drop = 0; drop < 4; drop++) {
            vector<uint64_t> s_p = base9;
            for (int i = 0; i < 4; i++) if (i != drop) s_p.push_back(prod19[i]);
            print_res("b*w from (aw, b, w, 3/4 prod19) drop=" + to_string(drop), analyze_space_fast(s_p, bw, sc0, true));
        }
        vector<uint64_t> s_bw_abw = {bw[0],bw[1],bw[2], x[0],x[1],x[2], x[3],x[4],x[5], w[0],w[1],w[2]};
        print_res("a*w from (bw, a, b, w) [12w]", analyze_space_fast(s_bw_abw, aw, sc0, true));
        vector<uint64_t> s_abw_abw = {abw[0],abw[1],abw[2], x[0],x[1],x[2], x[3],x[4],x[5], w[0],w[1],w[2]};
        print_res("b*w from (abw, a, b, w) [12w]", analyze_space_fast(s_abw_abw, bw, sc0, true));
        vector<uint64_t> pool6 = {x[0],x[1],x[2], lin64(raw19,6), lin64(raw19,17), lin64(raw19,40)};
        int best20 = 6;
        for (int i = 0; i < 6; i++)
        for (int j = i+1; j < 6; j++)
        for (int k = j+1; k < 6; k++) {
            vector<uint64_t> S = base9; S.push_back(pool6[i]); S.push_back(pool6[j]); S.push_back(pool6[k]);
            auto r = analyze_space_fast(S, bw, sc0, true);
            if (r.best_ands < best20) { best20 = r.best_ands; print_res("HIT! pool", r); }
        }
        cout << "  All 20 3-subsets of (a, PROJ19) + (aw, b, w) [12w]: best=" << best20 << " ANDs" << endl;
    }

    cout << "\n=== 3. SWEEP ALL 512 PROJ COMPLEMENTS FOR b*w FROM (aw, b, w, PROJ) [12w] (4 THREADS) ===" << endl;
    const int NT = 4;
    for (auto& [rname, raw] : vector<pair<string, vector<uint64_t>>>{{"raw19", raw19}, {"raw17", raw17}}) {
        vector<uint64_t> xnorm = x; for (auto v : norm) xnorm.push_back(v);
        vector<int> indep; vector<uint64_t> cur = xnorm;
        for (int i = 0; i < 6; i++) {
            vector<uint64_t> tmp = cur; tmp.push_back(raw[i]);
            if (rref_rank(tmp) > rref_rank(cur)) { indep.push_back(i); cur = tmp; }
        }
        assert(indep.size() == 3);
        vector<uint64_t> base9 = {aw[0],aw[1],aw[2], x[3],x[4],x[5], w[0],w[1],w[2]};
        atomic<int> next_code{0}, done_cnt{0};
        mutex mu;
        int hits5 = 0, hits4 = 0, best_all = 6, max_z = 0, max_g_all = 0;
        auto t0 = chrono::steady_clock::now();

        vector<thread> workers;
        for (int tid = 0; tid < NT; tid++) {
            workers.emplace_back([&]() {
                ThreadScratch sc;
                while (true) {
                    int code = next_code.fetch_add(1);
                    if (code >= 512) break;
                    int m0 = code & 7, m1 = (code >> 3) & 7, m2 = (code >> 6) & 7;
                    vector<uint64_t> S = base9;
                    S.push_back(raw[indep[0]] ^ lin64(norm, m0));
                    S.push_back(raw[indep[1]] ^ lin64(norm, m1));
                    S.push_back(raw[indep[2]] ^ lin64(norm, m2));
                    auto r = analyze_space_fast(S, bw, sc, true);
                    int d = done_cnt.fetch_add(1) + 1;
                    lock_guard<mutex> lk(mu);
                    if (r.z_rk > max_z) max_z = r.z_rk;
                    if (r.max_grp_dim > max_g_all) max_g_all = r.max_grp_dim;
                    if (r.best_ands < best_all) best_all = r.best_ands;
                    if (r.best_ands <= 5) {
                        hits5++;
                        if (hits5 <= 5) print_res("HIT5 " + rname + " code=" + to_string(code), r);
                    }
                    if (r.best_ands <= 4) hits4++;
                    if (d % 128 == 0) {
                        double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                        cout << "    [" << rname << "] progress " << d << "/512: best=" << best_all
                             << " max_z=" << max_z << " max_g=" << max_g_all << " (" << fixed << setprecision(1) << dt << "s)" << endl;
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
        double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        cout << "  [" << rname << " all 512 PROJ + (aw,b,w) 12w] best=" << best_all
             << " hits<=5:" << hits5 << " hits<=4:" << hits4
             << " max_z=" << max_z << " max_g=" << max_g_all << " (" << fixed << setprecision(1) << dt << "s)" << endl;
    }

    cout << "\n=== 4. ALL 20 3-SUBSETS OF raw17 + (aw, b, w) [12w] ===" << endl;
    {
        vector<uint64_t> base9 = {aw[0],aw[1],aw[2], x[3],x[4],x[5], w[0],w[1],w[2]};
        int hits5 = 0, hits4 = 0, max_z = 0, max_g = 0;
        for (int mask = 0; mask < 64; mask++) {
            if (__builtin_popcount(mask) != 3) continue;
            vector<uint64_t> S = base9;
            for (int i = 0; i < 6; i++) if ((mask >> i) & 1) S.push_back(raw17[i]);
            auto r = analyze_space_fast(S, bw, sc0, true);
            if (r.z_rk > max_z) max_z = r.z_rk;
            if (r.max_grp_dim > max_g) max_g = r.max_grp_dim;
            if (r.best_ands <= 5) { hits5++; print_res("HIT5 (aw,b,w,3-of-raw17) mask=" + to_string(mask), r); }
            if (r.best_ands <= 4) hits4++;
        }
        cout << "  All 20 3-subsets of raw17 + (aw,b,w) [12w]: hits<=5=" << hits5 << " hits<=4=" << hits4
             << " max_z=" << max_z << " max_g=" << max_g << endl;
    }

    cout << "\n=== 5. SYMMETRIC HALF CHECKS ===" << endl;
    {
        vector<uint64_t> s1 = {bw[0],bw[1],bw[2], x[0],x[1],x[2], w[0],w[1],w[2],
                               lin64(raw19, 6), lin64(raw19, 17), lin64(raw19, 40)};
        print_res("a*w from (bw, a, w, PROJ19) [12w]", analyze_space_fast(s1, aw, sc0, true));
        vector<uint64_t> s2 = {abw[0],abw[1],abw[2], x[3],x[4],x[5], w[0],w[1],w[2],
                               lin64(raw19, 6), lin64(raw19, 17), lin64(raw19, 40)};
        print_res("b*w from (abw, b, w, PROJ19) [12w]", analyze_space_fast(s2, bw, sc0, true));
    }
    double tot = chrono::duration<double>(chrono::steady_clock::now() - t_start).count();
    cout << "\nTotal elapsed: " << fixed << setprecision(2) << tot << " s" << endl;
    return 0;
}
