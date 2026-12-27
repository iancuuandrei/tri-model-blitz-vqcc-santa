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
// Fast L1-Cache 2-Bit Bloom Filter (64 KB) + Exact FlatSet for V1(P)
// ============================================================================
struct FastPool {
    static constexpr size_t L1_WORDS = 8192; // 64 KB = 524,288 bits (19-bit index)
    static constexpr u32 L1_MASK = (u32)(L1_WORDS * 64 - 1);
    u64 l1[L1_WORDS];

    u64 L = 0;
    std::vector<u64> P;        // current pool values (starts + computed)
    std::vector<DivMagic> Pmag;
    std::vector<u64> Plim;
    FlatSet inP;

    std::vector<u64> S1;       // sorted unique values in P U V1(P)
    FlatSet inV1;              // exact membership for V1(P) \ P
    bool s1_dirty = true;

    // Radix bucket index for O(1) lower_bound on S1 (exponent + 8 mantissa bits)
    static constexpr int MB = 8;
    std::vector<u32> bkt;
    static inline int bkt_key(u64 x) {
        double d = (double)x;
        u64 bits;
        std::memcpy(&bits, &d, 8);
        return (int)((bits >> (52 - MB)) - (1023ULL << MB));
    }

    inline void l1_clear() { std::memset(l1, 0, sizeof(l1)); }
    inline void l1_add(u64 v) {
        u64 h = v * 0x9E3779B97F4A7C15ULL;
        u32 p1 = (u32)((h >> 24) & L1_MASK);
        u32 p2 = (u32)((h >> 45) & L1_MASK);
        l1[p1 >> 6] |= 1ULL << (p1 & 63);
        l1[p2 >> 6] |= 1ULL << (p2 & 63);
    }
    inline bool l1_may(u64 v) const {
        u64 h = v * 0x9E3779B97F4A7C15ULL;
        u32 p1 = (u32)((h >> 24) & L1_MASK);
        u32 p2 = (u32)((h >> 45) & L1_MASK);
        return (((l1[p1 >> 6] >> (p1 & 63)) & (l1[p2 >> 6] >> (p2 & 63))) & 1ULL) != 0;
    }

    inline bool has_P(u64 v) const { return inP.has(v); }
    inline bool has_V1(u64 v) const { return l1_may(v) && inV1.has(v); }
    inline bool has_P_or_V1(u64 v) const { return inP.has(v) || (l1_may(v) && inV1.has(v)); }

    void init(const std::vector<u64>& init_vals, u64 limit) {
        L = limit;
        P.clear(); Pmag.clear(); Plim.clear();
        inP.init(init_vals.size() + 128);
        inV1.init((size_t)init_vals.size() * init_vals.size() * 2 + 1024);
        l1_clear();
        S1.clear();
        S1.reserve((size_t)init_vals.size() * init_vals.size() * 2 + 1024);

        for (u64 v : init_vals) {
            if (v == 0 || v > L) continue;
            if (inP.insert(v)) {
                P.push_back(v);
                Pmag.push_back(make_magic(v));
                Plim.push_back(L / v);
                S1.push_back(v);
            }
        }
        int n = (int)P.size();
        for (int i = 0; i < n; ++i) {
            u64 a = P[i];
            for (int j = 0; j <= i; ++j) {
                inv_ops_fast(a, P[j], L, Pmag[i], Pmag[j], Plim[j], [&](u64 r) {
                    if (!inP.has(r) && inV1.insert(r)) {
                        l1_add(r);
                        S1.push_back(r);
                    }
                });
            }
        }
        // Also 1 = a/a if not in P
        if (!inP.has(1) && !P.empty() && inV1.insert(1)) {
            l1_add(1);
            S1.push_back(1);
        }
        rebuild_s1_index();
    }

    // Incrementally add a new value into P (updates V1 & S1 in O(|P|)!)
    void add_value(u64 v) {
        if (v == 0 || v > L) return;
        if (!inP.insert(v)) return;
        int idx = (int)P.size();
        DivMagic dm = make_magic(v);
        u64 lv = L / v;
        P.push_back(v);
        Pmag.push_back(dm);
        Plim.push_back(lv);
        if (!inV1.has(v)) S1.push_back(v);
        for (int j = 0; j <= idx; ++j) {
            inv_ops_fast(v, P[j], L, dm, Pmag[j], Plim[j], [&](u64 r) {
                if (!inP.has(r) && inV1.insert(r)) {
                    l1_add(r);
                    S1.push_back(r);
                }
            });
        }
        s1_dirty = true;
    }

    void rebuild_s1_index() {
        if (!s1_dirty && !bkt.empty()) return;
        // Sort S1 using radix bucket sort on bkt_key (much faster than std::sort on 100k u64!)
        const size_t n = S1.size();
        bkt.assign((64 << MB) + 2, 0);
        std::vector<u16> keys(n);
        for (size_t i = 0; i < n; ++i) {
            int k = bkt_key(S1[i]);
            keys[i] = (u16)k;
            bkt[k + 1]++;
        }
        for (size_t i = 1; i < bkt.size(); ++i) bkt[i] += bkt[i - 1];
        std::vector<u32> pos = bkt;
        std::vector<u64> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[pos[keys[i]]++] = S1[i];
        for (size_t b = 0; b + 1 < bkt.size(); ++b) {
            size_t lo = bkt[b], hi = bkt[b + 1];
            if (hi - lo < 2) continue;
            if (hi - lo <= 24) {
                for (size_t i = lo + 1; i < hi; ++i) {
                    u64 x = tmp[i];
                    size_t j = i;
                    while (j > lo && tmp[j - 1] > x) { tmp[j] = tmp[j - 1]; --j; }
                    tmp[j] = x;
                }
            } else {
                std::sort(tmp.begin() + lo, tmp.begin() + hi);
            }
        }
        // Deduplicate just in case
        auto it = std::unique(tmp.begin(), tmp.end());
        if (it != tmp.end()) {
            tmp.erase(it, tmp.end());
            std::fill(bkt.begin(), bkt.end(), 0);
            for (u64 x : tmp) bkt[bkt_key(x) + 1]++;
            for (size_t i = 1; i < bkt.size(); ++i) bkt[i] += bkt[i - 1];
        }
        S1.swap(tmp);
        s1_dirty = false;
    }

    inline size_t lb(u64 y) const {
        if (y == 0) return 0;
        int k = bkt_key(y);
        size_t i = bkt[k], e = bkt[k + 1];
        while (i < e && S1[i] < y) ++i;
        return i;
    }

    // Check if v is in V2(P) (i.e. v = w op p for some w in V1(P) and p in P).
    // Returns w if found, else 0.
    inline u64 find_v2_wit(u64 v) const {
        DivMagic dmv = make_magic(v);
        u64 hit = 0;
        const size_t np = P.size();
        for (size_t i = 0; i < np && !hit; ++i) {
            inv_ops_fast(v, P[i], L, dmv, Pmag[i], Plim[i], [&](u64 w) {
                if (!hit && w != v && has_V1(w)) hit = w;
            });
        }
        return hit;
    }

    // Check if v is 1 step from P U {a, b} (excluding v itself)
    inline bool is_1step_with_extra(u64 v, u64 ex1, u64 ex2) const {
        if (has_P(v) || v == ex1 || v == ex2) return true;
        if (has_V1(v)) return true;
        DivMagic dmv = make_magic(v);
        for (u64 e : {ex1, ex2}) {
            if (!e) continue;
            DivMagic dme = make_magic(e);
            bool ok = false;
            inv_ops_w(v, e, L, dmv, dme, [&](u64 w) {
                if (ok) return;
                if (has_P(w) || w == ex1 || w == ex2) ok = true;
            });
            if (ok) return true;
        }
        return false;
    }
};

// ============================================================================
// Exact Meet-in-the-Middle Target Synthesizer (0..6 new intermediates!)
// Finds the cheapest sequence of new intermediates to synthesize target T
// from current FastPool, covering:
//   - Cost 0: T in P or V1(P)
//   - Cost 1: R1(T) cap V1(P)
//   - Cost 2: SPLIT(1,1), Horner3, A*B +- r (A in P, B in S1, r in P)
//   - Cost 3: A*B +- r (A,B in S1, r in P; or A in P, B in S1, r in S1; or A,B in P, r in V2), (A*B)/c
//   - Cost 4: A*B +- r (A,B in S1, r in S1; or A in P, B in S1, r in V2; or R1(T) exact-div -> V2)
//   - Cost 5: A*B +- r (A,B in S1, r in V2 — covers 60-bit targets in 6 ops total!)
// ============================================================================
struct SynthResult {
    int cost = 999; // number of NEW non-P values added INCLUDING T (so 1 = T in V1, 2 = 1 helper + T, etc.)
    std::vector<u64> added; // includes T (all not in P)
};

static SynthResult synthesize_target(const FastPool& pool, u64 T, int max_cost, Rng& rng, int v2_check_budget = 180) {
    SynthResult best;
    best.cost = max_cost + 1;
    int ties = 0;

    if (pool.has_P(T)) { best.cost = 0; return best; }
    if (pool.has_V1(T)) { best.cost = 1; best.added = {T}; return best; }
    if (max_cost <= 1) return best;

    auto offer = [&](std::initializer_list<u64> helpers) {
        // Count distinct non-P values + T
        u64 buf[8];
        int cnt = 0;
        for (u64 x : helpers) {
            if (x == 0 || x > pool.L || x == T || pool.has_P(x)) continue;
            bool dup = false;
            for (int i = 0; i < cnt; ++i) if (buf[i] == x) { dup = true; break; }
            if (!dup) buf[cnt++] = x;
        }
        int total = cnt + 1; // +1 for T itself
        if (total > best.cost) return;
        if (total < best.cost) {
            best.cost = total;
            ties = 1;
            best.added.assign(buf, buf + cnt);
            best.added.push_back(T);
        } else {
            if (rng(++ties) == 0) {
                best.added.assign(buf, buf + cnt);
                best.added.push_back(T);
            }
        }
    };

    const u64 L = pool.L;
    const size_t np = pool.P.size();
    const auto& S = pool.S1;
    const size_t ns = S.size();
    DivMagic dmT = make_magic(T);

    // 1. Cost 2: R1(T) cap V1(P) (1 helper y + T)
    std::vector<u64> r1;
    r1.reserve(np * 3);
    for (size_t i = 0; i < np; ++i) {
        inv_ops_fast(T, pool.P[i], L, dmT, pool.Pmag[i], pool.Plim[i], [&](u64 y) {
            if (y == T || pool.has_P(y)) return;
            if (pool.has_V1(y)) {
                offer({y});
            }
            r1.push_back(y);
        });
    }
    if (best.cost <= 2 || max_cost <= 2) return best;

    // Deduplicate r1
    std::sort(r1.begin(), r1.end());
    r1.erase(std::unique(r1.begin(), r1.end()), r1.end());

    // 2. Cost 3: Horner3 (R2(T) cap V1(P)) — EXHAUSTIVE across ALL r1 x P!
    for (u64 y : r1) {
        if (best.cost <= 3 && ties >= 6) break;
        DivMagic dmY = make_magic(y);
        for (size_t j = 0; j < np; ++j) {
            inv_ops_fast(y, pool.P[j], L, dmY, pool.Pmag[j], pool.Plim[j], [&](u64 s) {
                if (s != y && s != T && pool.has_V1(s)) {
                    offer({s, y});
                }
            });
        }
    }
    if (best.cost <= 3 && ties >= 6) return best;

    // 3. Cost 3: SPLIT(1,1) near T — check T = u +- v for u in S1 near T/2 or T, AND exact P*S1 +- P
    {
        size_t pos = pool.lb(T);
        for (size_t j = (pos > 24 ? pos - 24 : 0); j < std::min(ns, pos + 24); ++j) {
            u64 u = S[j];
            if (u == T) continue;
            u64 r = (u > T) ? (u - T) : (T - u);
            if (pool.has_P_or_V1(r)) offer({u, r});
        }
    }
    if (best.cost <= 3 || max_cost <= 3) return best;

    // 4. Cost 3..6: Near-Product Scan: T = A * B +- R  (A in P, B in S1) AND (A in S1, B in S1)!
    struct NearCand {
        u64 R, prod, A, B;
        u8 base_cost; // number of non-P among {A, B, prod} (excluding T)
    };
    std::vector<NearCand> v2_q;
    v2_q.reserve(2048);

    auto test_prod = [&](u64 A, u64 B, u64 prod) {
        if (prod == 0 || prod > L) return;
        u8 ca = pool.has_P(A) ? 0 : 1;
        u8 cb = (B == A || pool.has_P(B)) ? 0 : 1;
        if (prod == T) {
            offer({A, B});
            return;
        }
        u64 R = (prod > T) ? (prod - T) : (T - prod);
        u8 base_c = ca + cb + (pool.has_P(prod) ? 0 : 1);
        if (base_c + 1 >= best.cost) return;
        if (pool.has_P(R) || R == A || R == B) {
            offer({A, B, prod});
            return;
        }
        if (base_c + 2 <= max_cost && base_c + 2 <= best.cost) {
            if (pool.has_V1(R)) {
                offer({A, B, prod, R});
                return;
            }
        }
        if (base_c + 3 <= max_cost && base_c + 3 <= best.cost) {
            v2_q.push_back({R, prod, A, B, base_c});
        }
    };

    // 4a. A in P (only ~200 values!), B in S1 (check 8 neighbors around T / A!)
    for (size_t i = 0; i < np; ++i) {
        u64 A = pool.P[i];
        if (A < 2) continue;
        u64 q = T / A;
        if (q < 2) continue;
        u64 limA = pool.Plim[i];
        size_t j = pool.lb(q);
        size_t lo = (j > 4 ? j - 4 : 0);
        size_t hi = std::min(ns, j + 5);
        for (size_t k = lo; k < hi; ++k) {
            u64 B = S[k];
            if (B < 2 || B > limA) continue;
            test_prod(A, B, A * B);
        }
    }

    // 4b. Two-pointer O(|S1|) scan: A in S1, B in S1 (A <= sqrt(T)), check 4 neighbors around T / A!
    if (best.cost > 4 && max_cost >= 4 && ns >= 32) {
        u64 sqT = (u64)std::sqrt((long double)T) + 2;
        size_t i_lo = pool.lb(2);
        size_t i_hi = std::min(pool.lb(sqT), ns);
        if (i_lo < i_hi) {
            size_t j = std::min(pool.lb(T / S[i_lo] + 1), ns - 1);
            // Adaptive threshold so v2_q doesn't explode
            u64 r_thr = (T >> 14) + 1000000ULL;
            if (i_hi - i_lo > 2000) {
                double est = 40.0 * (double)T / ((double)(i_hi - i_lo) * (double)ns / 20.0);
                if (est < (double)r_thr) r_thr = (u64)std::max(1e6, est * 8.0);
            }
            for (size_t i = i_lo; i < i_hi; ++i) {
                u64 A = S[i];
                u64 q = T / A;
                while (j > 0 && S[j] > q) --j;
                u64 limA = L / A;
                auto check_b = [&](u64 B) {
                    if (B < 2 || B > limA) return;
                    u64 prod = A * B;
                    if (prod == T) { offer({A, B}); return; }
                    u64 R = (prod > T) ? (prod - T) : (T - prod);
                    u8 ca = pool.has_P(A) ? 0 : 1;
                    u8 cb = (B == A || pool.has_P(B)) ? 0 : 1;
                    u8 base_c = ca + cb + 1;
                    if (base_c + 1 >= best.cost) return;
                    if (pool.has_P(R) || R == A || R == B) {
                        offer({A, B, prod});
                        return;
                    }
                    if (base_c + 2 <= max_cost && base_c + 2 <= best.cost && pool.has_V1(R)) {
                        offer({A, B, prod, R});
                        return;
                    }
                    if (R < r_thr && base_c + 3 <= max_cost && base_c + 3 <= best.cost) {
                        v2_q.push_back({R, prod, A, B, base_c});
                    }
                };
                if (S[j] <= q) check_b(S[j]);
                if (j + 1 < ns) check_b(S[j + 1]);
                if (j > 0) check_b(S[j - 1]);
                if (j + 2 < ns) check_b(S[j + 2]);
            }
        }
    }

    // 4c. Exact-division / quotient-scaled: T = (A * B) / c or T = (A +- B) / c (when T*c <= L)!
    if (best.cost > 4 && max_cost >= 4) {
        for (size_t i = 0; i < np; ++i) {
            u64 c = pool.P[i];
            if (c < 2 || T > pool.Plim[i]) continue;
            u64 Tc = T * c;
            // Check Tc = A * B for A in P, B in S1 (exact div!)
            DivMagic dmTc = make_magic(Tc);
            for (size_t j = 0; j < np; ++j) {
                u64 A = pool.P[j];
                if (A < 2 || A == c) continue;
                u64 B;
                if (exact_div(Tc, A, pool.Pmag[j], B) && B > 1 && pool.has_V1(B)) {
                    offer({B, Tc});
                }
            }
            // Check Tc near S1 (Tc = u +- v with u in S1, v in S1)
            size_t pos = pool.lb(Tc);
            for (size_t j = (pos > 4 ? pos - 4 : 0); j < std::min(ns, pos + 4); ++j) {
                u64 u = S[j];
                if (u == Tc) continue;
                u64 r = (u > Tc) ? (u - Tc) : (Tc - u);
                if (pool.has_P_or_V1(r)) offer({u, r, Tc});
            }
        }
    }

    // 4d. Check top smallest-R candidates for R in V2(P) (or R 1-step from {A, B} + P!)
    if (!v2_q.empty() && max_cost >= 4) {
        // Prioritize lowest base_cost first, then smallest R!
        size_t keep = std::min<size_t>(v2_q.size(), (size_t)v2_check_budget);
        if (v2_q.size() > keep) {
            std::nth_element(v2_q.begin(), v2_q.begin() + keep, v2_q.end(), [](const NearCand& x, const NearCand& y) {
                // Compare R scaled by 2^(4*base_cost) to strongly prefer smaller base_cost!
                if (x.base_cost != y.base_cost) {
                    if (x.base_cost < y.base_cost) return (x.R >> 4) <= y.R;
                    else return x.R < (y.R >> 4);
                }
                return x.R < y.R;
            });
            v2_q.resize(keep);
        }
        std::sort(v2_q.begin(), v2_q.end(), [](const NearCand& x, const NearCand& y) {
            if (x.base_cost != y.base_cost) return x.base_cost < y.base_cost;
            return x.R < y.R;
        });

        for (const auto& nc : v2_q) {
            if (nc.base_cost + 2 >= best.cost) continue;
            // First check if R is 1 step using {A, B} + P (costs only +1 instead of +2!)
            if (pool.is_1step_with_extra(nc.R, nc.A, nc.B)) {
                offer({nc.A, nc.B, nc.prod, nc.R});
                continue;
            }
            if (nc.base_cost + 3 > max_cost || nc.base_cost + 3 >= best.cost) continue;
            u64 wit = pool.find_v2_wit(nc.R);
            if (wit) {
                offer({nc.A, nc.B, nc.prod, wit, nc.R});
            }
        }
    }

    // 5. Fallback for hard targets (if max_cost >= 6 and nothing found yet):
    //    2-stage near-product: T = A*B +- R where R itself is synthesized as C*D +- r (2 steps!)
    if (best.cost > max_cost && max_cost >= 7 && !v2_q.empty()) {
        // Pick smallest R with smallest base_cost and check if R = C*D +- r with C,D in P, r in P U V1
        std::sort(v2_q.begin(), v2_q.end(), [](const NearCand& x, const NearCand& y) { return x.R < y.R; });
        for (size_t qi = 0; qi < std::min<size_t>(v2_q.size(), 24); ++qi) {
            const auto& nc = v2_q[qi];
            if (nc.base_cost + 4 > max_cost || nc.base_cost + 4 >= best.cost) continue;
            // Quick check: R = y op p where y in V2? Or R = C * D +- r with C in P, D in S1, r in P!
            u64 R = nc.R;
            for (size_t i = 0; i < np; ++i) {
                u64 C = pool.P[i];
                if (C < 2) continue;
                u64 q = R / C;
                if (q < 2) continue;
                u64 limC = pool.Plim[i];
                size_t j = pool.lb(q);
                for (size_t k = (j > 1 ? j - 1 : 0); k < std::min(ns, j + 2); ++k) {
                    u64 D = S[k];
                    if (D < 2 || D > limC) continue;
                    u64 p2 = C * D;
                    if (p2 == R) { offer({nc.A, nc.B, nc.prod, D, R}); break; }
                    u64 r2 = (p2 > R) ? (p2 - R) : (R - p2);
                    if (pool.has_P(r2)) {
                        offer({nc.A, nc.B, nc.prod, D, p2, R});
                    }
                }
            }
        }
    }

    return best;
}

// ============================================================================
// Exact Minimal Closure Pruning (same fast algorithm as Phase 1)
// ============================================================================
static bool prune_minimal(const Puzzle& P, const std::vector<u64>& cand_nonstarts,
                          std::vector<u64>& minimal_out, Rng& rng, int prune_trials = 6) {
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
// Cluster-Destroy + Snowballing Meet-in-the-Middle + E-Graph Fusion Engine!
// ============================================================================
struct DagInfo {
    std::vector<u64> vals;
    int k = 0, N = 0;
    FlatMap<int> v2i;
    std::vector<u8> isT;
    std::vector<int> da, db;
    std::vector<int> topo;
    std::vector<std::vector<int>> users;
    std::vector<u64> reach_tmask; // bitmask of targets (up to 64 targets!) reachable from node x
    std::vector<int> target_nodes;

    void build(const Puzzle& P, const Program& prog) {
        vals.clear();
        v2i.init(P.starts.size() + prog.size() + 32);
        for (u64 s : P.starts) {
            bool cr = false; int id = (int)vals.size();
            v2i.get_or_create(s, id, cr);
            if (cr) vals.push_back(s);
        }
        k = (int)vals.size();
        da.assign(k, -1); db.assign(k, -1); topo.clear();
        u64 reg[48] = {};
        for (size_t i = 0; i < P.starts.size(); ++i) reg[i] = P.starts[i];
        for (const auto& ins : prog) {
            u64 x = reg[ins.a], y = reg[ins.b];
            u64 v = (ins.op == '+') ? x + y : (ins.op == '-') ? x - y : (ins.op == '*') ? x * y : x / y;
            reg[ins.d] = v;
            bool cr = false; int id = (int)vals.size();
            v2i.get_or_create(v, id, cr);
            if (cr) {
                vals.push_back(v);
                da.push_back(*v2i.find(x));
                db.push_back(*v2i.find(y));
                topo.push_back(id);
            }
        }
        N = (int)vals.size();
        isT.assign(N, 0);
        target_nodes.clear();
        reach_tmask.assign(N, 0);
        for (size_t ti = 0; ti < P.targets.size(); ++ti) {
            int* idp = v2i.find(P.targets[ti]);
            if (idp) {
                isT[*idp] = 1;
                if (*idp >= k) {
                    int tidx = (int)target_nodes.size();
                    target_nodes.push_back(*idp);
                    reach_tmask[*idp] |= (1ULL << tidx);
                }
            }
        }
        users.assign(N, {});
        for (int x : topo) {
            users[da[x]].push_back(x);
            if (db[x] != da[x]) users[db[x]].push_back(x);
        }
        // Reverse topological propagation of reachable target bitmask!
        for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
            int x = *it;
            u64 m = reach_tmask[x];
            if (da[x] >= k) reach_tmask[da[x]] |= m;
            if (db[x] >= k) reach_tmask[db[x]] |= m;
        }
    }

    // Given a target-cluster bitmask Cmask, compute ALL non-start nodes exclusively
    // serving Cmask (i.e., reach_tmask[x] != 0 && (reach_tmask[x] & ~Cmask) == 0)!
    // NOTE: Any target in Cmask that is ALSO used to derive a target OUTSIDE Cmask
    // has (reach_tmask[x] & ~Cmask) != 0, so it is safely KEPT in the base pool!
    void exclusive_cut(u64 cmask, std::vector<u64>& kept_base, std::vector<u64>& destroyed_targets, int& freed_ops) const {
        kept_base.clear();
        destroyed_targets.clear();
        freed_ops = 0;
        for (int i = 0; i < k; ++i) kept_base.push_back(vals[i]);
        for (int i = k; i < N; ++i) {
            u64 m = reach_tmask[i];
            if (m != 0 && (m & ~cmask) == 0) {
                freed_ops++;
                if (isT[i]) destroyed_targets.push_back(vals[i]);
            } else {
                kept_base.push_back(vals[i]);
            }
        }
    }
};

struct PuzzleReport {
    int old_len = 0, new_len = 0;
    int vset_hits = 0, sched_fails = 0, clusters_tried = 0;
};

static PuzzleReport optimize_puzzle_snowball(const Puzzle& P, Program& best_prog, Rng& rng, int max_clusters = 35, double max_secs = 4.0) {
    PuzzleReport rep;
    rep.old_len = (int)best_prog.size();
    auto t_start = Clock::now();

    for (int outer = 0; outer < 12; ++outer) {
        if (std::chrono::duration<double>(Clock::now() - t_start).count() > max_secs) break;
        DagInfo dag;
        dag.build(P, best_prog);
        int nt = (int)dag.target_nodes.size();
        if (nt < 2) break;

        // Generate diverse high-leverage target clusters (bitmasks Cmask)!
        // 1. Hub-induced clusters: for EVERY mid-level node x whose reach_tmask hits 2..min(14, nt-1) targets!
        //    Deleting hub x's target cluster IMMEDIATELY frees hub x AND all nodes exclusive to those targets!
        // 2. Pairwise / K-way high-cost clusters (targets with largest private cones + overlapping mid-level hubs!)
        std::vector<std::pair<double, u64>> clusters;
        FlatSet seen_mask;
        seen_mask.init(512);

        auto add_cluster = [&](u64 cmask) {
            int cnt = __builtin_popcountll(cmask);
            if (cnt < 2 || cnt > std::min(16, nt - 1)) return;
            if (!seen_mask.insert(cmask)) return;
            int freed = 0, n_dt = 0;
            for (int i = dag.k; i < dag.N; ++i) {
                u64 m = dag.reach_tmask[i];
                if (m != 0 && (m & ~cmask) == 0) {
                    freed++;
                    if (dag.isT[i]) n_dt++;
                }
            }
            if (n_dt < 2 || freed <= n_dt) return;
            // Leverage score: freed ops per destroyed target (higher = fatter cluster!) + bonus for moderate size!
            double ratio = (double)freed / (double)n_dt;
            double score = ratio + 0.08 * std::min(n_dt, 8);
            clusters.push_back({score, cmask});
        };

        // Source 1: Every shared internal node's exact target mask!
        for (int i = dag.k; i < dag.N; ++i) {
            u64 m = dag.reach_tmask[i];
            if (__builtin_popcountll(m) >= 2) add_cluster(m);
        }
        // Source 2: Unions of 2 overlapping/small hub masks!
        std::vector<u64> small_masks;
        for (int i = dag.k; i < dag.N; ++i) {
            u64 m = dag.reach_tmask[i];
            int pc = __builtin_popcountll(m);
            if (pc >= 2 && pc <= 6) small_masks.push_back(m);
        }
        for (size_t i = 0; i < small_masks.size() && clusters.size() < 400; ++i) {
            for (size_t j = i + 1; j < small_masks.size() && clusters.size() < 400; ++j) {
                add_cluster(small_masks[i] | small_masks[j]);
            }
        }
        // Source 3: Top-K fattest individual targets combined (K = 3, 5, 7, 10)
        std::vector<std::pair<int, int>> t_fat;
        for (int ti = 0; ti < nt; ++ti) {
            u64 m = 1ULL << ti;
            int f = 0;
            for (int i = dag.k; i < dag.N; ++i) if (dag.reach_tmask[i] == m) ++f;
            t_fat.push_back({f, ti});
        }
        std::sort(t_fat.rbegin(), t_fat.rend());
        for (int K : {3, 5, 7, 10, 12}) {
            if (K >= nt) continue;
            u64 cm = 0;
            for (int i = 0; i < K; ++i) cm |= (1ULL << t_fat[i].second);
            add_cluster(cm);
            // Also random subset of top 2*K fat targets!
            for (int r = 0; r < 4; ++r) {
                int span = std::min(nt, K * 2);
                std::vector<int> idxs(span);
                for (int i = 0; i < span; ++i) idxs[i] = t_fat[i].second;
                for (int i = span; i > 1; --i) std::swap(idxs[i - 1], idxs[rng(i)]);
                u64 cm2 = 0;
                for (int i = 0; i < K; ++i) cm2 |= (1ULL << idxs[i]);
                add_cluster(cm2);
            }
        }

        std::sort(clusters.rbegin(), clusters.rend());
        bool improved_outer = false;

        int lim_c = std::min<int>((int)clusters.size(), max_clusters);
        FastPool pool;

        for (int ci = 0; ci < lim_c; ++ci) {
            if (std::chrono::duration<double>(Clock::now() - t_start).count() > max_secs) break;
            u64 cmask = clusters[ci].second;
            std::vector<u64> kept_base, missing_T;
            int freed_ops = 0;
            dag.exclusive_cut(cmask, kept_base, missing_T, freed_ops);
            if (missing_T.empty() || freed_ops <= (int)missing_T.size()) continue;

            rep.clusters_tried++;
            pool.init(kept_base, P.limit);

            // Snowball-synthesize all missing_T from kept_base!
            // At each step, pick the target with the LOWEST synthesis cost, add its values to pool!
            // Early abort if spent_ops + remaining_targets >= freed_ops + 3 (small slack for E-graph fusion!)
            std::vector<u64> rem_T = missing_T;
            std::vector<u64> added_all;
            int spent = 0;
            bool aborted = false;

            while (!rem_T.empty()) {
                pool.rebuild_s1_index();
                int budget_left = (freed_ops + 2) - spent - ((int)rem_T.size() - 1);
                if (budget_left <= 0) { aborted = true; break; }
                int max_c = std::min(7, budget_left);

                int best_ti = -1;
                SynthResult best_sr;
                best_sr.cost = max_c + 1;

                // Evaluate all remaining targets (or fast early exit if any costs <= 2!)
                for (size_t ti = 0; ti < rem_T.size(); ++ti) {
                    SynthResult sr = synthesize_target(pool, rem_T[ti], std::min(max_c, best_sr.cost), rng, 150);
                    if (sr.cost < best_sr.cost || (sr.cost == best_sr.cost && rng(2) == 0)) {
                        best_sr = std::move(sr);
                        best_ti = (int)ti;
                        if (best_sr.cost <= 2) break;
                    }
                }
                if (best_ti < 0 || best_sr.cost > max_c) { aborted = true; break; }

                // Commit best_ti into pool!
                for (u64 v : best_sr.added) {
                    pool.add_value(v);
                    added_all.push_back(v);
                }
                spent += best_sr.cost;
                rem_T[best_ti] = rem_T.back();
                rem_T.pop_back();
            }

            if (aborted) continue;

            // Check 1: Direct Snowball replacement (kept_base \ starts + added_all)
            // Check 2: E-GRAPH FUSION of old DAG + added_all (can splice best of both worlds!)
            auto try_candidate = [&](const std::vector<u64>& raw_vals) -> bool {
                std::vector<u64> nonstarts;
                nonstarts.reserve(raw_vals.size());
                for (u64 v : raw_vals) {
                    bool is_s = false;
                    for (u64 s : P.starts) if (s == v) { is_s = true; break; }
                    if (!is_s) nonstarts.push_back(v);
                }
                std::vector<u64> minimal;
                if (!prune_minimal(P, nonstarts, minimal, rng, 8)) return false;
                if (minimal.size() >= best_prog.size()) return false;
                rep.vset_hits++;
                DagScheduler sched(P);
                if (!sched.build_from_values(minimal)) return false;
                Program out;
                if (sched.schedule(out, rng, 16, 120000)) {
                    if (out.size() < best_prog.size() && verify_program(P, out)) {
                        best_prog = std::move(out);
                        return true;
                    }
                }
                rep.sched_fails++;
                return false;
            };

            if (spent < freed_ops) {
                std::vector<u64> direct = kept_base;
                direct.insert(direct.end(), added_all.begin(), added_all.end());
                if (try_candidate(direct)) {
                    improved_outer = true;
                    break;
                }
            }
            // E-Graph Fusion: union of old DAG + newly synthesized cluster!
            if (spent <= freed_ops + 2) {
                std::vector<u64> fused = dag.vals;
                fused.insert(fused.end(), added_all.begin(), added_all.end());
                if (try_candidate(fused)) {
                    improved_outer = true;
                    break;
                }
            }
        }
        if (!improved_outer) break;
    }

    rep.new_len = (int)best_prog.size();
    return rep;
}

int main(int argc, char** argv) {
    std::string puzzles_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv";
    std::string in_path      = "D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\zikuanqi-santa\\submission.csv";
    std::string out_path     = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_egraph_steiner\\submission_snowball_test.csv";

    int num_threads = 3;
    double secs_per_puzzle = 4.0;
    int max_clusters = 35;
    std::vector<std::string> filter_ids;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) num_threads = std::min(3, std::stoi(argv[++i]));
        else if (a == "--secs" && i + 1 < argc) secs_per_puzzle = std::stod(argv[++i]);
        else if (a == "--clusters" && i + 1 < argc) max_clusters = std::stoi(argv[++i]);
        else if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) filter_ids.push_back(tok);
        }
    }

    auto t0 = Clock::now();
    auto puzzles = load_puzzles_csv(puzzles_path);
    auto subs = load_submission_csv(in_path);

    std::vector<int> work_idxs;
    if (filter_ids.empty()) {
        for (int i = 0; i < (int)puzzles.size(); ++i) work_idxs.push_back(i);
    } else {
        std::unordered_set<std::string> fset(filter_ids.begin(), filter_ids.end());
        for (int i = 0; i < (int)puzzles.size(); ++i) if (fset.count(puzzles[i].id)) work_idxs.push_back(i);
    }

    std::cout << "Snowball Cluster-Destroy + E-Graph Fusion: " << work_idxs.size()
              << " puzzles, threads=" << num_threads << ", secs=" << secs_per_puzzle << "\n" << std::flush;

    std::atomic<int> next_i{0}, done_cnt{0}, tot_saved{0}, tot_vset_hits{0}, tot_sched_fails{0};
    std::mutex io_mtx;

    auto worker = [&](int tid) {
        Rng rng(0x55aa33cc77119923ULL ^ ((u64)(tid + 1) * 0x9e3779b97f4a7c15ULL));
        while (true) {
            int wi = next_i.fetch_add(1);
            if (wi >= (int)work_idxs.size()) break;
            const Puzzle& P = puzzles[work_idxs[wi]];
            Program cur = subs.at(P.id);
            auto rep = optimize_puzzle_snowball(P, cur, rng, max_clusters, secs_per_puzzle);
            int gain = rep.old_len - rep.new_len;
            tot_saved += gain;
            tot_vset_hits += rep.vset_hits;
            tot_sched_fails += rep.sched_fails;
            int d = ++done_cnt;

            std::lock_guard<std::mutex> lk(io_mtx);
            if (gain > 0) subs[P.id] = std::move(cur);
            if (gain > 0 || work_idxs.size() <= 40 || d % 50 == 0 || d == (int)work_idxs.size()) {
                double el = std::chrono::duration<double>(Clock::now() - t0).count();
                std::cout << "[" << d << "/" << work_idxs.size() << " " << std::fixed << std::setprecision(1) << el << "s] "
                          << P.id << ": " << rep.old_len << " -> " << rep.new_len
                          << " (save=" << gain << ", clusters=" << rep.clusters_tried
                          << ", vset_hits=" << rep.vset_hits << ", sched_fails=" << rep.sched_fails
                          << ") | total_saved=" << tot_saved.load() << "\n" << std::flush;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < num_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    int total_score = 0;
    for (const auto& p : puzzles) total_score += (int)subs[p.id].size();
    std::cout << "\n=== DONE: total_score=" << total_score
              << ", total_saved=" << tot_saved.load()
              << ", vset_hits=" << tot_vset_hits.load()
              << ", sched_fails=" << tot_sched_fails.load() << " ===\n";
    write_submission_csv(out_path, puzzles, subs);
    return 0;
}
