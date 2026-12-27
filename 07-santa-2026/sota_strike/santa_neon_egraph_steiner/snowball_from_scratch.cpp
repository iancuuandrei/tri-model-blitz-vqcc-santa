#include "scheduler.hpp"
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <unordered_set>
#include <cmath>

using Clock = std::chrono::steady_clock;

// ============================================================================
// FastPool: Incremental 64KB L1 Bloom + Bucketed Sorted S1(P)
// ============================================================================
struct FastPool {
    static constexpr size_t L1_WORDS = 8192;
    static constexpr u32 L1_MASK = (u32)(L1_WORDS * 64 - 1);
    u64 l1[L1_WORDS];

    u64 L = 0;
    std::vector<u64> P;
    std::vector<DivMagic> Pmag;
    std::vector<u64> Plim;
    std::vector<double> Pinv;
    FlatSet inP;

    std::vector<u64> S1;
    FlatSet inV1;
    bool dirty = true;

    static constexpr int MB = 8;
    std::vector<u32> bkt;
    static inline int bkt_key(u64 x) {
        double d = (double)x; u64 bits; std::memcpy(&bits, &d, 8);
        return (int)((bits >> (52 - MB)) - (1023ULL << MB));
    }

    inline void l1_add(u64 v) {
        u64 h = v * 0x9E3779B97F4A7C15ULL;
        u32 p1 = (u32)((h >> 24) & L1_MASK), p2 = (u32)((h >> 45) & L1_MASK);
        l1[p1 >> 6] |= 1ULL << (p1 & 63);
        l1[p2 >> 6] |= 1ULL << (p2 & 63);
    }
    inline bool l1_may(u64 v) const {
        u64 h = v * 0x9E3779B97F4A7C15ULL;
        u32 p1 = (u32)((h >> 24) & L1_MASK), p2 = (u32)((h >> 45) & L1_MASK);
        return (((l1[p1 >> 6] >> (p1 & 63)) & (l1[p2 >> 6] >> (p2 & 63))) & 1ULL) != 0;
    }

    inline bool has_P(u64 v) const { return inP.has(v); }
    inline bool has_V1(u64 v) const { return l1_may(v) && inV1.has(v); }
    inline bool has_P_or_V1(u64 v) const { return inP.has(v) || (l1_may(v) && inV1.has(v)); }

    void init(const std::vector<u64>& init_vals, u64 limit) {
        L = limit;
        P.clear(); Pmag.clear(); Plim.clear(); Pinv.clear();
        inP.init(512);
        inV1.init(131072);
        std::memset(l1, 0, sizeof(l1));
        S1.clear();
        S1.reserve(131072);
        dirty = true;
        for (u64 v : init_vals) add_value(v);
        if (!inP.has(1) && !P.empty() && inV1.insert(1)) { l1_add(1); S1.push_back(1); }
        rebuild_index();
    }

    void add_value(u64 v) {
        if (v == 0 || v > L) return;
        if (!inP.insert(v)) return;
        int idx = (int)P.size();
        DivMagic dm = make_magic(v);
        u64 lv = L / v;
        P.push_back(v); Pmag.push_back(dm); Plim.push_back(lv); Pinv.push_back(1.0 / (double)v);
        if (!inV1.has(v)) S1.push_back(v);
        for (int j = 0; j <= idx; ++j) {
            inv_ops_fast(v, P[j], L, dm, Pmag[j], Plim[j], [&](u64 r) {
                if (!inP.has(r) && inV1.insert(r)) { l1_add(r); S1.push_back(r); }
            });
        }
        dirty = true;
    }

    void rebuild_index() {
        if (!dirty && !bkt.empty()) return;
        const size_t ns = S1.size();
        bkt.assign((64 << MB) + 2, 0);
        std::vector<u16> keys(ns);
        for (size_t i = 0; i < ns; ++i) { int k = bkt_key(S1[i]); keys[i] = (u16)k; bkt[k + 1]++; }
        for (size_t i = 1; i < bkt.size(); ++i) bkt[i] += bkt[i - 1];
        std::vector<u32> pos = bkt;
        std::vector<u64> tmp(ns);
        for (size_t i = 0; i < ns; ++i) tmp[pos[keys[i]]++] = S1[i];
        for (size_t b = 0; b + 1 < bkt.size(); ++b) {
            size_t lo = bkt[b], hi = bkt[b + 1];
            if (hi - lo < 2) continue;
            if (hi - lo <= 24) {
                for (size_t i = lo + 1; i < hi; ++i) {
                    u64 x = tmp[i]; size_t j = i;
                    while (j > lo && tmp[j - 1] > x) { tmp[j] = tmp[j - 1]; --j; }
                    tmp[j] = x;
                }
            } else std::sort(tmp.begin() + lo, tmp.begin() + hi);
        }
        auto it = std::unique(tmp.begin(), tmp.end());
        if (it != tmp.end()) {
            tmp.erase(it, tmp.end());
            std::fill(bkt.begin(), bkt.end(), 0);
            for (u64 x : tmp) bkt[bkt_key(x) + 1]++;
            for (size_t i = 1; i < bkt.size(); ++i) bkt[i] += bkt[i - 1];
        }
        S1.swap(tmp);
        dirty = false;
    }

    inline size_t lb(u64 y) const {
        if (y == 0) return 0;
        int k = bkt_key(y); size_t i = bkt[k], e = bkt[k + 1];
        while (i < e && S1[i] < y) ++i;
        return i;
    }

    inline u64 find_v2_wit(u64 v) const {
        if (v == 0 || v > L) return 0;
        DivMagic dmv = make_magic(v);
        u64 hit = 0;
        for (size_t i = 0; i < P.size() && !hit; ++i) {
            inv_ops_fast(v, P[i], L, dmv, Pmag[i], Plim[i], [&](u64 w) {
                if (!hit && w != v && has_V1(w)) hit = w;
            });
        }
        return hit;
    }
};

// ============================================================================
// Exact Minimal Closure Pruning
// ============================================================================
static bool prune_minimal(const Puzzle& P, const std::vector<u64>& cand_nonstarts,
                          std::vector<u64>& minimal_out, Rng& rng, int prune_trials = 8) {
    std::vector<u64> V;
    FlatMap<int> v2i;
    v2i.init(P.starts.size() + cand_nonstarts.size() + 32);
    for (u64 s : P.starts) {
        bool cr = false; int id = (int)V.size();
        v2i.get_or_create(s, id, cr);
        if (cr) V.push_back(s);
    }
    int k = (int)V.size();
    for (u64 v : cand_nonstarts) {
        if (v == 0 || v > P.limit) continue;
        bool cr = false; int id = (int)V.size();
        v2i.get_or_create(v, id, cr);
        if (cr) V.push_back(v);
    }
    int N = (int)V.size();
    std::vector<u8> isT(N, 0);
    std::vector<int> target_ids;
    for (u64 t : P.targets) {
        int* idp = v2i.find(t);
        if (!idp) return false;
        isT[*idp] = 1;
        if (*idp >= k) target_ids.push_back(*idp);
    }

    struct Tri { int a, b, c; };
    std::vector<Tri> tris;
    std::vector<std::vector<int>> inc(N);
    u64 L = P.limit;
    int* one_p = v2i.find(1);
    int one_id = (one_p && *one_p >= k) ? *one_p : -1;

    for (int i = 0; i < N; ++i) {
        u64 a = V[i];
        for (int j = i; j < N; ++j) {
            u64 b = V[j];
            if (a <= L - b) {
                if (int* sp = v2i.find(a + b)) {
                    int tid = (int)tris.size();
                    tris.push_back({i, j, *sp});
                    inc[i].push_back(tid);
                    if (j != i) inc[j].push_back(tid);
                    inc[*sp].push_back(tid);
                }
            }
            if (a > 1 && b > 1 && (u128)a * b <= L) {
                if (int* pp = v2i.find(a * b)) {
                    int tid = (int)tris.size();
                    tris.push_back({i, j, *pp});
                    inc[i].push_back(tid);
                    if (j != i) inc[j].push_back(tid);
                    inc[*pp].push_back(tid);
                }
            }
        }
    }

    int T = (int)tris.size();
    std::vector<int> tx(T);
    for (int t = 0; t < T; ++t) tx[t] = tris[t].a ^ tris[t].b ^ tris[t].c;
    std::vector<int> rem(T), que(N);
    std::vector<u8> tk(T), vis(N);

    auto closure_ok = [&](const std::vector<u8>& active, std::vector<u8>& reached_out) -> bool {
        std::copy(tx.begin(), tx.end(), rem.begin());
        std::fill(tk.begin(), tk.end(), 0);
        std::fill(vis.begin(), vis.end(), 0);
        int qh = 0, qt = 0;
        for (int i = 0; i < k; ++i) { vis[i] = 1; que[qt++] = i; }
        if (one_id >= 0 && active[one_id] && !vis[one_id]) { vis[one_id] = 1; que[qt++] = one_id; }
        while (qh < qt) {
            int v = que[qh++];
            for (int t : inc[v]) {
                u8 cnt = ++tk[t];
                rem[t] ^= v;
                if (cnt == 2) {
                    int w = rem[t];
                    if (active[w] && !vis[w]) { vis[w] = 1; que[qt++] = w; }
                } else if (cnt == 1 && tris[t].a == tris[t].b && v == tris[t].a) {
                    int w = tris[t].c;
                    if (active[w] && !vis[w]) { vis[w] = 1; que[qt++] = w; }
                }
            }
        }
        for (int tid : target_ids) if (!vis[tid]) return false;
        reached_out = vis;
        return true;
    };

    std::vector<u8> base_active(N, 1), base_reach;
    if (!closure_ok(base_active, base_reach)) return false;

    int best_sz = 1e9;
    std::vector<u8> best_set;
    for (int tr = 0; tr < prune_trials; ++tr) {
        std::vector<u8> active = base_reach;
        std::vector<int> order;
        for (int i = k; i < N; ++i) if (active[i] && !isT[i]) order.push_back(i);
        if (tr == 0) {
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                if (inc[a].size() != inc[b].size()) return inc[a].size() < inc[b].size();
                return V[a] > V[b];
            });
        } else {
            for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[rng(i)]);
        }
        std::vector<u8> r_tmp;
        for (int u : order) {
            if (!active[u]) continue;
            active[u] = 0;
            if (closure_ok(active, r_tmp)) active = r_tmp;
            else active[u] = 1;
        }
        int sz = 0;
        for (int i = k; i < N; ++i) if (active[i]) ++sz;
        if (sz < best_sz) { best_sz = sz; best_set = active; }
    }
    minimal_out.clear();
    minimal_out.reserve(best_sz);
    for (int i = k; i < N; ++i) if (best_set[i]) minimal_out.push_back(V[i]);
    return true;
}

// ============================================================================
// Deep Recursive Meet-in-the-Middle Target Synthesizer (Guaranteed to Finish!)
// Finds cheapest derivation of T from FastPool P (1..9 ops, with mid-bit tie-break!)
// ============================================================================
struct SynthOut {
    int cost = 999; // number of NEW non-P values added INCLUDING T
    double tie_score = -1e18; // prefer adding mid-bit values useful for future targets!
    std::vector<u64> added;
};

static SynthOut synth_one_target(const FastPool& pool, u64 T, int max_cost, int ideal_mid_bits,
                                 Rng& rng, int depth = 0, int v2_cap = 350) {
    SynthOut best;
    best.cost = max_cost + 1;
    if (T == 0 || T > pool.L) return best;
    if (pool.has_P(T)) { best.cost = 0; return best; }
    if (pool.has_V1(T)) { best.cost = 1; best.added = {T}; return best; }
    if (max_cost <= 1) return best;

    const u64 L = pool.L;
    const size_t np = pool.P.size();
    const auto& S = pool.S1;
    const size_t ns = S.size();

    auto score_mid = [&](const u64* buf, int cnt) -> double {
        double sc = 0.0;
        for (int i = 0; i < cnt; ++i) {
            int b = 64 - __builtin_clzll(buf[i]);
            int dist = std::abs(b - ideal_mid_bits);
            if (dist <= 6) sc += (7 - dist) * 0.5;
        }
        return sc + rng.u01() * 0.3;
    };

    auto offer = [&](const u64* vals, int nvals) {
        u64 buf[12];
        int cnt = 0;
        for (int i = 0; i < nvals; ++i) {
            u64 x = vals[i];
            if (x == 0 || x > L || x == T || pool.has_P(x)) continue;
            bool dup = false;
            for (int j = 0; j < cnt; ++j) if (buf[j] == x) { dup = true; break; }
            if (!dup && cnt < 11) buf[cnt++] = x;
        }
        int total = cnt + 1;
        if (total > max_cost || total > best.cost) return;
        double ts = score_mid(buf, cnt);
        if (total < best.cost || ts > best.tie_score) {
            best.cost = total;
            best.tie_score = ts;
            best.added.assign(buf, buf + cnt);
            best.added.push_back(T);
        }
    };
    auto offer_il = [&](std::initializer_list<u64> il) {
        u64 tmp[12]; int k = 0;
        for (u64 x : il) if (k < 12) tmp[k++] = x;
        offer(tmp, k);
    };

    DivMagic dmT = make_magic(T);

    // 1. Cost 2: V2(P) (R1(T) cap V1(P))
    std::vector<u64> r1;
    r1.reserve(np * 3);
    for (size_t i = 0; i < np; ++i) {
        inv_ops_fast(T, pool.P[i], L, dmT, pool.Pmag[i], pool.Plim[i], [&](u64 y) {
            if (y == T || pool.has_P(y)) return;
            if (pool.has_V1(y)) offer_il({y});
            r1.push_back(y);
        });
    }
    if (best.cost <= 2 || max_cost <= 2) return best;

    // 2. Cost 3: Near-T SPLIT(1,1) + Exhaustive Horner3 (only if depth==0)
    {
        size_t pos = pool.lb(T);
        for (size_t j = (pos > 24 ? pos - 24 : 0); j < std::min(ns, pos + 24); ++j) {
            u64 u = S[j]; if (u == T) continue;
            u64 r = (u > T) ? (u - T) : (T - u);
            if (pool.has_P_or_V1(r)) offer_il({u, r});
        }
    }
    if (depth == 0 && best.cost > 3) {
        std::sort(r1.begin(), r1.end());
        r1.erase(std::unique(r1.begin(), r1.end()), r1.end());
        for (u64 y : r1) {
            if (best.cost <= 3) break;
            DivMagic dmY = make_magic(y);
            for (size_t j = 0; j < np; ++j) {
                inv_ops_fast(y, pool.P[j], L, dmY, pool.Pmag[j], pool.Plim[j], [&](u64 s) {
                    if (s != y && s != T && pool.has_V1(s)) offer_il({s, y});
                });
            }
        }
    }
    if (best.cost <= 3 || max_cost <= 3) return best;

    // 3. Cost 3..6: Near-Product Scan (A in P, B in S1) AND (A in S1, B in S1)!
    struct NC { u64 R, prod, A, B; u8 base; };
    std::vector<NC> q_v2;
    q_v2.reserve(4096);

    // 3a. A in P, B in S1 (8 neighbors around T / A!)
    for (size_t i = 0; i < np; ++i) {
        u64 A = pool.P[i]; if (A < 2) continue;
        u64 q = T / A; if (q < 2) continue;
        u64 limA = pool.Plim[i];
        size_t j = pool.lb(q);
        for (size_t k = (j > 4 ? j - 4 : 0); k < std::min(ns, j + 5); ++k) {
            u64 B = S[k]; if (B < 2 || B > limA) continue;
            u64 prod = A * B;
            u8 cb = pool.has_P(B) ? 0 : 1;
            if (prod == T) { offer_il({B}); continue; }
            u64 R = (prod > T) ? (prod - T) : (T - prod);
            u8 base = cb + (pool.has_P(prod) ? 0 : 1);
            if (pool.has_P(R) || R == B) {
                offer_il({B, prod});
            } else if (base + 2 <= std::min(max_cost, best.cost) && pool.has_V1(R)) {
                offer_il({B, prod, R});
            } else if (base + 3 <= std::min(max_cost, best.cost)) {
                q_v2.push_back({R, prod, A, B, base});
            }
        }
    }

    // 3b. Two-pointer O(|S1|) scan: A in S1, B in S1 (A <= sqrt(T)), 4 neighbors around T / A!
    if (best.cost > 4 && max_cost >= 4 && ns >= 32) {
        u64 sqT = (u64)std::sqrt((long double)T) + 2;
        size_t i_lo = pool.lb(2);
        size_t i_hi = std::min(pool.lb(sqT), ns);
        if (i_lo < i_hi) {
            size_t j = std::min(pool.lb(T / S[i_lo] + 1), ns - 1);
            u64 r_thr = (T >> 11) + 1000000ULL;
            if (i_hi - i_lo > 2000) {
                double est = 120.0 * (double)T / ((double)(i_hi - i_lo) * (double)ns / 20.0);
                if (est < (double)r_thr) r_thr = (u64)std::max(1e6, est * 10.0);
            }
            for (size_t i = i_lo; i < i_hi; ++i) {
                u64 A = S[i];
                u64 q = T / A;
                while (j > 0 && S[j] > q) --j;
                u64 limA = L / A;
                int eff_c = std::min(max_cost, best.cost);
                auto chk = [&](u64 B) {
                    if (B < 2 || B > limA) return;
                    u64 prod = A * B;
                    u8 ca = pool.has_P(A) ? 0 : 1;
                    u8 cb = (B == A || pool.has_P(B)) ? 0 : 1;
                    if (prod == T) { offer_il({A, B}); return; }
                    u64 R = (prod > T) ? (prod - T) : (T - prod);
                    u8 base = ca + cb + 1;
                    if (base + 1 > eff_c) return;
                    if (pool.has_P(R) || R == A || R == B) {
                        offer_il({A, B, prod});
                    } else if (base + 2 <= eff_c && pool.has_V1(R)) {
                        offer_il({A, B, prod, R});
                    } else if (R < r_thr && base + 3 <= eff_c) {
                        q_v2.push_back({R, prod, A, B, base});
                    }
                };
                if (S[j] <= q) chk(S[j]);
                if (j + 1 < ns) chk(S[j + 1]);
                if (j > 0) chk(S[j - 1]);
                if (j + 2 < ns) chk(S[j + 2]);
            }
        }
    }

    // 3c. Check top-v2_cap smallest R's for R in V2(P)!
    if (!q_v2.empty() && best.cost > 4) {
        size_t keep = std::min<size_t>(q_v2.size(), (size_t)v2_cap);
        if (q_v2.size() > keep) {
            std::nth_element(q_v2.begin(), q_v2.begin() + keep, q_v2.end(),
                             [](const NC& x, const NC& y) { return x.R < y.R; });
            q_v2.resize(keep);
        }
        std::sort(q_v2.begin(), q_v2.end(), [](const NC& x, const NC& y) { return x.R < y.R; });
        for (const auto& nc : q_v2) {
            if (nc.base + 3 > std::min(max_cost, best.cost)) continue;
            if (u64 wit = pool.find_v2_wit(nc.R)) {
                offer_il({nc.A, nc.B, nc.prod, wit, nc.R});
                if (best.cost <= 5) break;
            }
        }
    }

    // 3d. Fast anchor shift ONLY if depth==0 and best.cost > 6 (top 6 closest X, no deep recursion!)
    if (depth == 0 && best.cost > 6 && max_cost >= 6) {
        std::vector<std::pair<u64, u64>> nearX;
        for (u64 X : pool.P) if (X != T) nearX.push_back({X > T ? X - T : T - X, X});
        std::sort(nearX.begin(), nearX.end());
        for (size_t xi = 0; xi < std::min<size_t>(nearX.size(), 6); ++xi) {
            u64 D = nearX[xi].first;
            SynthOut sub = synth_one_target(pool, D, std::min(max_cost, best.cost) - 1, ideal_mid_bits, rng, 1, 50);
            if (sub.cost + 1 <= std::min(max_cost, best.cost)) offer(sub.added.data(), (int)sub.added.size());
        }
    }

    // 4. Recursive 2-stage fallback (top 6 smallest R's!)
    if (depth == 0 && best.cost > 6 && !q_v2.empty()) {
        for (size_t qi = 0; qi < std::min<size_t>(q_v2.size(), 6); ++qi) {
            const auto& nc = q_v2[qi];
            int rem_c = std::min(max_cost, best.cost) - (int)nc.base - 1;
            if (rem_c < 2) continue;
            SynthOut sub = synth_one_target(pool, nc.R, rem_c, ideal_mid_bits, rng, 1, 60);
            if (sub.cost <= rem_c) {
                std::vector<u64> comb = {nc.A, nc.B, nc.prod};
                comb.insert(comb.end(), sub.added.begin(), sub.added.end());
                offer(comb.data(), (int)comb.size());
            }
        }
    }

    // 5. Emergency binary/radix fallback if still unfound (only for tiny pools!)
    if (depth == 0 && best.cost > max_cost && !q_v2.empty()) {
        // Take absolute smallest R and recurse with deeper budget!
        const auto& nc = q_v2[0];
        SynthOut sub = synth_one_target(pool, nc.R, 8, ideal_mid_bits, rng, 1, 120);
        if (sub.cost <= 8) {
            std::vector<u64> comb = {nc.A, nc.B, nc.prod};
            comb.insert(comb.end(), sub.added.begin(), sub.added.end());
            best.added.clear();
            for (u64 x : comb) if (x > 0 && x <= L && x != T && !pool.has_P(x)) {
                if (std::find(best.added.begin(), best.added.end(), x) == best.added.end()) best.added.push_back(x);
            }
            best.added.push_back(T);
            best.cost = (int)best.added.size();
        }
    }
    return best;
}

// ============================================================================
// Build a Compact Clean-Room Multi-Scale Seed Pool (Purely from P.starts!)
// ============================================================================
static std::vector<u64> build_clean_seed_pool(const Puzzle& P, int n_small, int n_mid, int ideal_mid_bits, Rng& rng) {
    FastPool fp;
    fp.init(P.starts, P.limit);
    u64 L = P.limit;

    // 1. Bootstrap 1, 2, 4, 8, 16, ... if useful
    if (!fp.has_P(1)) fp.add_value(1);
    u64 p2 = 2;
    for (int b = 1; b <= 8 && p2 <= L; ++b, p2 <<= 1) {
        if (!fp.has_P(p2) && fp.has_V1(p2)) fp.add_value(p2);
    }

    // 2. Grow ~n_small diverse values in bits 4..(ideal_mid_bits/2 + 3)
    int lo_bits = std::max(4, ideal_mid_bits / 2 - 2);
    int hi_bits = std::min(ideal_mid_bits - 4, ideal_mid_bits / 2 + 4);
    if (hi_bits < lo_bits + 2) hi_bits = lo_bits + 2;

    for (int step = 0; step < n_small; ++step) {
        fp.rebuild_index();
        // Pick a value in V1(P) inside target bit range, maximizing spread!
        u64 lo_v = 1ULL << lo_bits;
        u64 hi_v = std::min(L, 1ULL << hi_bits);
        size_t ilo = fp.lb(lo_v);
        size_t ihi = fp.lb(hi_v);
        if (ilo >= ihi) {
            // Grow largest value in V1 up toward lo_v
            u64 pick = 0;
            for (auto it = fp.S1.rbegin(); it != fp.S1.rend(); ++it) {
                if (!fp.has_P(*it) && *it <= hi_v) { pick = *it; break; }
            }
            if (pick) fp.add_value(pick);
            else break;
        } else {
            // Sample 16 candidates in [ilo, ihi), pick one farthest from existing P in log-space!
            u64 best_v = 0;
            double best_d = -1.0;
            for (int t = 0; t < 16; ++t) {
                u64 cand = fp.S1[ilo + rng(ihi - ilo)];
                if (fp.has_P(cand)) continue;
                double lc = std::log((double)cand);
                double md = 1e9;
                for (u64 pv : fp.P) md = std::min(md, std::abs(lc - std::log((double)pv)));
                if (md > best_d) { best_d = md; best_v = cand; }
            }
            if (best_v) fp.add_value(best_v);
        }
    }

    // 3. Grow ~n_mid diverse values right around ideal_mid_bits!
    int m_lo = std::max(lo_bits + 2, ideal_mid_bits - 4);
    int m_hi = std::min(60, ideal_mid_bits + 2);
    for (int step = 0; step < n_mid; ++step) {
        fp.rebuild_index();
        u64 lo_v = 1ULL << m_lo;
        u64 hi_v = std::min(L, 1ULL << m_hi);
        size_t ilo = fp.lb(lo_v);
        size_t ihi = fp.lb(hi_v);
        if (ilo >= ihi) {
            u64 pick = 0;
            for (auto it = fp.S1.rbegin(); it != fp.S1.rend(); ++it) {
                if (!fp.has_P(*it) && *it <= hi_v) { pick = *it; break; }
            }
            if (pick) fp.add_value(pick);
            else break;
        } else {
            u64 best_v = 0;
            double best_d = -1.0;
            for (int t = 0; t < 24; ++t) {
                u64 cand = fp.S1[ilo + rng(ihi - ilo)];
                if (fp.has_P(cand)) continue;
                double lc = std::log((double)cand);
                double md = 1e9;
                for (u64 pv : fp.P) md = std::min(md, std::abs(lc - std::log((double)pv)));
                if (md > best_d) { best_d = md; best_v = cand; }
            }
            if (best_v) fp.add_value(best_v);
        }
    }
    return fp.P;
}

// ============================================================================
// Full From-Scratch Snowball Synthesis for One Puzzle!
// ============================================================================
static bool run_from_scratch_snowball(const Puzzle& P, int n_small, int n_mid,
                                      std::vector<u64>& out_minimal, Rng& rng, int target_beat) {
    int max_t_bits = 0;
    for (u64 t : P.targets) max_t_bits = std::max(max_t_bits, 64 - __builtin_clzll(t));
    int ideal_mid = std::max(10, max_t_bits / 2);

    auto seed = build_clean_seed_pool(P, n_small, n_mid, ideal_mid, rng);
    FastPool pool;
    pool.init(seed, P.limit);

    // Remaining missing targets
    std::vector<u64> rem_T;
    for (u64 t : P.targets) if (!pool.has_P(t)) rem_T.push_back(t);

    // Also detect any strong pairwise GCD / hidden base to optionally seed if tiny!
    int step_no = 0;
    while (!rem_T.empty()) {
        pool.rebuild_index();
        if ((int)pool.P.size() - (int)P.starts.size() + (int)rem_T.size() > target_beat + 80) return false;

        int best_ti = -1;
        SynthOut best_sr;
        best_sr.cost = 999;

        for (size_t ti = 0; ti < rem_T.size(); ++ti) {
            u64 T = rem_T[ti];
            int cap = std::min(9, best_sr.cost);
            SynthOut sr = synth_one_target(pool, T, cap, ideal_mid, rng, 0, 260);
            bool better = false;
            if (sr.cost < best_sr.cost) better = true;
            else if (sr.cost == best_sr.cost) {
                int b_new = 64 - __builtin_clzll(T);
                int b_old = (best_ti >= 0) ? (64 - __builtin_clzll(rem_T[best_ti])) : 64;
                if (b_new + 3 < b_old) better = true;
                else if (b_old + 3 >= b_new && sr.tie_score > best_sr.tie_score) better = true;
            }
            if (better) {
                best_sr = std::move(sr);
                best_ti = (int)ti;
                if (best_sr.cost <= 1) break;
            }
        }
        if (best_ti < 0 || best_sr.cost > 14) {
            // std::cerr << "  [ABORT] step=" << step_no << " |P|=" << pool.P.size() << " |S1|=" << pool.S1.size() << " rem=" << rem_T.size() << "\n";
            return false;
        }
        for (u64 v : best_sr.added) pool.add_value(v);
        step_no++;
        rem_T[best_ti] = rem_T.back();
        rem_T.pop_back();
    }

    // Prune all unused seed/intermediate nodes to exact minimal closed value set!
    std::vector<u64> nonstarts;
    for (u64 v : pool.P) {
        bool is_s = false; for (u64 s : P.starts) if (s == v) { is_s = true; break; }
        if (!is_s) nonstarts.push_back(v);
    }
    return prune_minimal(P, nonstarts, out_minimal, rng, 10);
}

int main(int argc, char** argv) {
    std::string puzzles_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv";
    std::string v8_path      = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\official_arena\\sub_official_superfusion_v8.csv";
    std::string pub_bench    = "D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\zikuanqi-santa\\submission.csv";
    std::string out_path     = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_egraph_steiner\\submission_snowball_clean.csv";

    int num_threads = 3;
    int trials = 6;
    std::vector<std::string> filter_ids;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) num_threads = std::min(3, std::stoi(argv[++i]));
        else if (a == "--trials" && i + 1 < argc) trials = std::stoi(argv[++i]);
        else if (a == "--in" && i + 1 < argc) v8_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) {
            std::stringstream ss(argv[++i]); std::string tok;
            while (std::getline(ss, tok, ',')) filter_ids.push_back(tok);
        }
    }

    auto t0 = Clock::now();
    auto puzzles = load_puzzles_csv(puzzles_path);
    auto subs = load_submission_csv(v8_path);
    std::unordered_map<std::string, int> pub_len;
    { auto tmp = load_submission_csv(pub_bench); for (auto& [k, v] : tmp) pub_len[k] = (int)v.size(); }

    std::vector<int> work;
    if (filter_ids.empty()) {
        for (int i = 0; i < (int)puzzles.size(); ++i) work.push_back(i);
    } else {
        std::unordered_set<std::string> fs(filter_ids.begin(), filter_ids.end());
        for (int i = 0; i < (int)puzzles.size(); ++i) if (fs.count(puzzles[i].id)) work.push_back(i);
    }

    std::cout << "=== 100% CLEAN-ROOM FROM-SCRATCH 30-BIT PRODUCT-POOL SNOWBALL SYNTHESIZER ===\n"
              << "Work=" << work.size() << " puzzles, trials=" << trials << ", threads=" << num_threads << "\n" << std::flush;

    std::atomic<int> next_i{0}, done{0}, tot_saved{0}, tot_vset_wins{0}, tot_sched_fails{0};
    std::mutex io_mtx;

    auto worker = [&](int tid) {
        Rng rng(0xfeedfacecafebeefULL ^ ((u64)(tid + 1) * 0x9e3779b97f4a7c15ULL));
        // Diverse seed pyramid configs (n_small, n_mid)
        const std::pair<int, int> cfgs[] = {
            {18, 22}, {22, 30}, {14, 16}, {25, 38}, {12, 26}, {20, 15}, {16, 35}, {28, 28}
        };
        while (true) {
            int wi = next_i.fetch_add(1);
            if (wi >= (int)work.size()) break;
            const Puzzle& P = puzzles[work[wi]];
            Program cur = subs.at(P.id);
            int orig_len = (int)cur.size();
            int best_vset_len = 9999;
            int sched_f = 0;

            for (int tr = 0; tr < trials; ++tr) {
                auto [nsm, nmd] = cfgs[tr % 8];
                std::vector<u64> minimal;
                if (run_from_scratch_snowball(P, nsm, nmd, minimal, rng, (int)cur.size())) {
                    if ((int)minimal.size() < best_vset_len) best_vset_len = (int)minimal.size();
                    if (minimal.size() < cur.size()) {
                        tot_vset_wins++;
                        DagScheduler sched(P);
                        Program out;
                        if (sched.build_from_values(minimal) && sched.schedule(out, rng, 10, 40000)) {
                            if (out.size() < cur.size() && verify_program(P, out)) {
                                cur = std::move(out);
                            }
                        } else {
                            sched_f++;
                            tot_sched_fails++;
                        }
                    }
                }
            }

            int gain = orig_len - (int)cur.size();
            tot_saved += gain;
            int d = ++done;
            std::lock_guard<std::mutex> lk(io_mtx);
            if (gain > 0) subs[P.id] = cur;
            double el = std::chrono::duration<double>(Clock::now() - t0).count();
            if (work.size() <= 40 || gain > 0 || d % 25 == 0 || d == (int)work.size()) {
                std::cout << "[" << d << "/" << work.size() << " " << std::fixed << std::setprecision(1) << el << "s] "
                          << P.id << ": v8=" << orig_len << " -> new=" << cur.size()
                          << " (save=" << gain << ", best_vset=" << best_vset_len
                          << ", sf=" << sched_f << ", pub_bench=" << pub_len[P.id]
                          << ") | tot_saved=" << tot_saved.load() << "\n" << std::flush;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < num_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    int final_score = 0;
    for (const auto& p : puzzles) final_score += (int)subs[p.id].size();
    std::cout << "\n=== SNOWBALL FROM-SCRATCH DONE: final_score=" << final_score
              << ", total_saved=" << tot_saved.load()
              << ", vset_wins=" << tot_vset_wins.load()
              << ", sched_fails=" << tot_sched_fails.load() << " ===\n";
    write_submission_csv(out_path, puzzles, subs);
    return 0;
}
