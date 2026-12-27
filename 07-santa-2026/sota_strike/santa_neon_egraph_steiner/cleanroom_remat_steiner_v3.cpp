#include "scheduler_v2.hpp"
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <unordered_set>
#include <cmath>

using Clock = std::chrono::steady_clock;

static void build_hints(const Puzzle& P, const Program& prog,
                        FlatMap<int>& hpos, FlatMap<std::pair<u64, u64>>& hder) {
    hpos.init(prog.size() + 32);
    hder.init(prog.size() + 32);
    u64 reg[48] = {};
    for (size_t i = 0; i < P.starts.size(); ++i) reg[i] = P.starts[i];
    for (size_t pc = 0; pc < prog.size(); ++pc) {
        const auto& ins = prog[pc];
        u64 a = reg[ins.a], b = reg[ins.b];
        u64 v = (ins.op == '+') ? a + b : (ins.op == '-') ? a - b : (ins.op == '*') ? a * b : a / b;
        reg[ins.d] = v;
        bool cr = false;
        hpos.get_or_create(v, (int)pc, cr);
        if (cr) { bool cr2 = false; hder.get_or_create(v, {a, b}, cr2); }
    }
}

static bool prune_minimal_ex(const Puzzle& P, const std::vector<u64>& cand_nonstarts,
                             std::vector<u64>& minimal_out, Rng& rng, int prune_trials = 8,
                             const std::vector<u64>* prefer_keep = nullptr) {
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
    std::vector<u8> isT(N, 0), isPref(N, 0);
    std::vector<int> target_ids;
    for (u64 t : P.targets) {
        int* idp = v2i.find(t);
        if (!idp) return false;
        isT[*idp] = 1;
        if (*idp >= k) target_ids.push_back(*idp);
    }
    if (prefer_keep) {
        for (u64 x : *prefer_keep) if (int* idp = v2i.find(x)) isPref[*idp] = 1;
    }

    struct Tri { int a, b, c; };
    std::vector<Tri> tris; tris.reserve(N * 5);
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
        } else if (tr == 1 && prefer_keep) {
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                if (isPref[a] != isPref[b]) return isPref[a] < isPref[b];
                if (inc[a].size() != inc[b].size()) return inc[a].size() < inc[b].size();
                return V[a] > V[b];
            });
        } else if (tr == 2) {
            std::sort(order.begin(), order.end(), [&](int a, int b) { return V[a] > V[b]; });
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
// Fast Incremental Pool (No blocking needed for forward synthesis!)
// ============================================================================
struct SynthPool {
    static constexpr size_t L1_WORDS = 8192;
    static constexpr u32 L1_MASK = (u32)(L1_WORDS * 64 - 1);
    u64 l1[L1_WORDS];
    u64 L = 0;
    std::vector<u64> P;
    std::vector<DivMagic> Pmag;
    std::vector<u64> Plim;
    FlatSet inP;
    FlatSet inV1;
    std::vector<u64> V1;
    std::vector<u64> S1;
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

    void build(const std::vector<u64>& vals, u64 limit) {
        L = limit; P.clear();
        inP.init(vals.size() + 32);
        for (u64 v : vals) if (v >= 1 && v <= L && inP.insert(v)) P.push_back(v);
        int n = (int)P.size();
        Pmag.resize(n); Plim.resize(n);
        for (int i = 0; i < n; ++i) { Pmag[i] = make_magic(P[i]); Plim[i] = L / P[i]; }
        V1.clear(); V1.reserve((size_t)n * n * 2 + 64);
        inV1.init((size_t)n * n * 2 + 512);
        std::memset(l1, 0, sizeof(l1));
        auto add_v = [&](u64 v) {
            if (inP.has(v)) return;
            if (inV1.insert(v)) { V1.push_back(v); l1_add(v); }
        };
        for (int i = 0; i < n; ++i) {
            u64 a = P[i];
            for (int j = 0; j <= i; ++j)
                inv_ops_fast(a, P[j], L, Pmag[i], Pmag[j], Plim[j], add_v);
        }
        if (!inP.has(1) && n > 0) add_v(1);

        size_t tot = P.size() + V1.size();
        std::vector<u64> raw; raw.reserve(tot);
        for (u64 v : P) raw.push_back(v);
        for (u64 v : V1) raw.push_back(v);
        bkt.assign((64 << MB) + 2, 0);
        std::vector<u16> keys(tot);
        for (size_t i = 0; i < tot; ++i) { int k = bkt_key(raw[i]); keys[i] = (u16)k; bkt[k + 1]++; }
        for (size_t i = 1; i < bkt.size(); ++i) bkt[i] += bkt[i - 1];
        std::vector<u32> pos = bkt;
        S1.resize(tot);
        for (size_t i = 0; i < tot; ++i) S1[pos[keys[i]]++] = raw[i];
        for (size_t b = 0; b + 1 < bkt.size(); ++b) {
            size_t lo = bkt[b], hi = bkt[b + 1];
            if (hi - lo >= 2) std::sort(S1.begin() + lo, S1.begin() + hi);
        }
    }
    inline size_t lb(u64 y) const {
        if (y == 0) return 0;
        int k = bkt_key(y); size_t i = bkt[k], e = bkt[k + 1];
        while (i < e && S1[i] < y) ++i;
        return i;
    }
    inline u64 find_v2_wit(u64 v) const {
        if (v == 0 || v > L) return 0;
        DivMagic dmv = make_magic(v); u64 hit = 0;
        for (size_t i = 0; i < P.size() && !hit; ++i) {
            inv_ops_fast(v, P[i], L, dmv, Pmag[i], Plim[i], [&](u64 w) {
                if (!hit && w != v && has_V1(w)) hit = w;
            });
        }
        return hit;
    }
};

// Solve subtarget Q in <= max_h helpers (INCLUDING Q if not in P)
static bool synth_subtarget(const SynthPool& sp, u64 Q, int max_h, std::vector<u64>& out_vals, int& out_cost) {
    out_cost = 99; out_vals.clear();
    if (Q == 0 || Q > sp.L) return false;
    if (sp.has_P(Q)) { out_cost = 0; return true; }
    if (max_h <= 0) return false;
    if (sp.has_V1(Q)) { out_cost = 1; out_vals = {Q}; return true; }
    if (max_h <= 1) return false;
    if (u64 w = sp.find_v2_wit(Q)) { out_cost = 2; out_vals = {w, Q}; return true; }

    const u64 L = sp.L;
    const auto& S = sp.S1;
    const size_t ns = S.size();
    {
        size_t pos = sp.lb(Q);
        for (size_t j = (pos > 8 ? pos - 8 : 0); j < std::min(ns, pos + 8); ++j) {
            u64 u = S[j]; if (u == Q) continue;
            u64 r = (u > Q) ? (u - Q) : (Q - u);
            bool uP = sp.has_P(u), rP = sp.has_P(r), rV1 = !rP && sp.has_V1(r);
            if (!rP && !rV1) continue;
            int c = 1 + (uP ? 0 : 1) + (rP ? 0 : 1);
            if (c <= max_h && c < out_cost) {
                out_cost = c; out_vals.clear();
                if (!uP) out_vals.push_back(u);
                if (!rP && r != u) out_vals.push_back(r);
                out_vals.push_back(Q);
                if (c <= 2) return true;
            }
        }
    }
    if (Q <= (1ULL << 44) && out_cost > 2) {
        std::vector<u64> divs;
        get_divisors(Q, divs, (u64)std::sqrt((long double)Q) + 1, 256);
        for (u64 A : divs) {
            if (A < 2) continue;
            u64 B = Q / A;
            bool aP = sp.has_P(A), aV1 = !aP && sp.has_V1(A);
            if (!aP && !aV1) continue;
            bool bP = sp.has_P(B), bV1 = !bP && sp.has_V1(B);
            if (!bP && !bV1) continue;
            int c = 1 + (aV1 ? 1 : 0) + ((bV1 && B != A) ? 1 : 0);
            if (c <= max_h && c < out_cost) {
                out_cost = c; out_vals.clear();
                if (aV1) out_vals.push_back(A);
                if (bV1 && B != A) out_vals.push_back(B);
                out_vals.push_back(Q);
                if (c <= 2) return true;
            }
        }
    }
    if (max_h <= 2 || out_cost <= 2) return out_cost <= max_h;
    for (size_t i = 0; i < sp.P.size(); ++i) {
        u64 A = sp.P[i]; if (A < 2) continue;
        u64 q = Q / A; if (q < 2) continue;
        u64 limA = sp.Plim[i]; size_t j = sp.lb(q);
        for (size_t k = (j > 2 ? j - 2 : 0); k < std::min(ns, j + 3); ++k) {
            u64 B = S[k]; if (B < 2 || B > limA) continue;
            u64 prod = A * B; bool bP = sp.has_P(B);
            if (prod == Q) {
                int c = 1 + (bP ? 0 : 1);
                if (c <= max_h && c < out_cost) { out_cost = c; out_vals = bP ? std::vector<u64>{Q} : std::vector<u64>{B, Q}; }
                continue;
            }
            u64 R = (prod > Q) ? (prod - Q) : (Q - prod);
            bool pP = sp.has_P(prod), rP = sp.has_P(R) || R == B, rV1 = !rP && sp.has_V1(R);
            if (!rP && !rV1) continue;
            int c = 1 + (bP ? 0 : 1) + (pP ? 0 : 1) + (rP ? 0 : 1);
            if (c <= max_h && c < out_cost) {
                out_cost = c; out_vals.clear();
                if (!bP) out_vals.push_back(B);
                if (!pP) out_vals.push_back(prod);
                if (!rP && R != B) out_vals.push_back(R);
                out_vals.push_back(Q);
                if (c <= 3) return true;
            }
        }
    }
    return out_cost <= max_h;
}

// Find cheapest decomposition of target T from SynthPool (returns helper count, fills helpers NOT incl T)
static int synth_target_best(const SynthPool& sp, u64 T, int max_h, std::vector<u64>& best_h,
                             int v2_cap = 1600, bool fast_screen = false,
                             const std::vector<u64>* cached_divs = nullptr) {
    best_h.clear();
    if (sp.has_P(T)) return 0;
    if (sp.has_V1(T)) return 0;
    if (max_h <= 0) return 99;

    const u64 L = sp.L;
    const size_t np = sp.P.size();
    const auto& S = sp.S1;
    const size_t ns = S.size();

    int best_c = max_h + 1;
    auto consider = [&](const std::vector<u64>& raw) {
        std::vector<u64> h; h.reserve(raw.size());
        for (u64 v : raw) {
            if (v == 0 || v > L || v == T || sp.has_P(v)) continue;
            if (std::find(h.begin(), h.end(), v) == h.end()) h.push_back(v);
        }
        if ((int)h.size() < best_c) { best_c = (int)h.size(); best_h = std::move(h); }
    };

    DivMagic dmT = make_magic(T);
    // Cost 1: R1 cap V1
    std::vector<u64> r1; r1.reserve(np * 3);
    for (size_t i = 0; i < np; ++i) {
        inv_ops_fast(T, sp.P[i], L, dmT, sp.Pmag[i], sp.Plim[i], [&](u64 y) {
            if (y == T || sp.has_P(y)) return;
            if (sp.has_V1(y)) consider({y});
            r1.push_back(y);
        });
    }
    if (best_c <= 1 || max_h <= 1) return best_c <= max_h ? best_c : 99;

    // Cost 2: SPLIT(1,1) + Horner3
    {
        size_t pos = sp.lb(T);
        for (size_t j = (pos > 12 ? pos - 12 : 0); j < std::min(ns, pos + 12); ++j) {
            u64 u = S[j]; if (u == T) continue;
            u64 r = (u > T) ? (u - T) : (T - u);
            if (sp.has_P(r) || sp.has_V1(r)) consider({u, r});
        }
    }
    if (best_c > 2) {
        std::sort(r1.begin(), r1.end());
        r1.erase(std::unique(r1.begin(), r1.end()), r1.end());
        for (u64 y : r1) {
            if (best_c <= 2) break;
            DivMagic dmY = make_magic(y);
            for (size_t j = 0; j < np && best_c > 2; ++j) {
                inv_ops_fast(y, sp.P[j], L, dmY, sp.Pmag[j], sp.Plim[j], [&](u64 s) {
                    if (s != y && s != T && sp.has_V1(s)) consider({s, y});
                });
            }
        }
    }
    if (best_c <= 2 || max_h <= 2) return best_c <= max_h ? best_c : 99;

    // W1: Exact divisors of T + exact_div(T +- E, D) for E, D in P + mid-bit D in S1!
    {
        struct MQ { u64 q, D, E, qD; u8 c_pre; };
        std::vector<MQ> mq; mq.reserve(256);
        std::vector<u64> divs_local;
        const std::vector<u64>* dp = cached_divs;
        if (!dp) { get_divisors(T, divs_local, T / 2, 512); dp = &divs_local; }
        for (u64 D : *dp) {
            if (D < 2 || D >= T) continue;
            bool dP = sp.has_P(D), dV1 = !dP && sp.has_V1(D);
            if (!dP && !dV1) continue;
            u64 q = T / D; u8 cp = dV1 ? 1 : 0;
            if (sp.has_P(q) || sp.has_V1(q)) consider({D, q});
            else if (cp < best_c - 1) mq.push_back({q, D, 0, 0, cp});
        }
        for (size_t ei = 0; !fast_screen && ei < np && best_c > 3; ++ei) {
            u64 E = sp.P[ei]; if (E == T) continue;
            u64 u1 = (T <= L - E) ? (T + E) : 0;
            u64 u2 = (T > E) ? (T - E) : (E - T);
            for (size_t di = 0; di < np; ++di) {
                u64 D = sp.P[di]; if (D < 2) continue;
                u64 q;
                if (u1 >= 2 * D && exact_div(u1, D, sp.Pmag[di], q) && q >= 2 && q < T) {
                    if (sp.has_P(q) || sp.has_V1(q)) consider({q, u1});
                    else if (1 < best_c - 1) mq.push_back({q, D, E, u1, 1});
                }
                if (u2 >= 2 * D && exact_div(u2, D, sp.Pmag[di], q) && q >= 2 && q < T) {
                    if (sp.has_P(q) || sp.has_V1(q)) consider({q, u2});
                    else if (1 < best_c - 1) mq.push_back({q, D, E, u2, 1});
                }
            }
        }
        // Scan up to 8000 mid-bit D in S1
        {
            size_t lo = sp.lb(6), hi = std::min(ns, sp.lb(std::min<u64>(T / 2, 1ULL << 34)));
            size_t max_d = fast_screen ? 400 : 8000;
            size_t step = (hi > lo && hi - lo > max_d) ? ((hi - lo) / max_d) : 1;
            for (size_t si = lo; !fast_screen && si < hi && best_c > 3; si += step) {
                u64 D = S[si]; u8 cD = sp.has_P(D) ? 0 : 1;
                u64 r = T % D;
                if (r == 0) {
                    u64 q = T / D;
                    if (sp.has_P(q) || sp.has_V1(q)) consider({D, q});
                    else if (cD < best_c - 1) mq.push_back({q, D, 0, 0, cD});
                } else {
                    if (sp.has_P(r) || sp.has_V1(r)) {
                        u64 qD = T - r, q = qD / D;
                        u8 cp = cD + (sp.has_P(r) ? 0 : 1) + (sp.has_P(qD) ? 0 : 1);
                        if (sp.has_P(q) || sp.has_V1(q)) consider({D, r, q, qD});
                        else if (cp < best_c - 1 && q >= 2) mq.push_back({q, D, r, qD, cp});
                    }
                    u64 r2 = D - r;
                    if (T <= L - r2 && (sp.has_P(r2) || sp.has_V1(r2))) {
                        u64 qD = T + r2, q = qD / D;
                        u8 cp = cD + (sp.has_P(r2) ? 0 : 1) + (sp.has_P(qD) ? 0 : 1);
                        if (sp.has_P(q) || sp.has_V1(q)) consider({D, r2, q, qD});
                        else if (cp < best_c - 1 && q >= 2) mq.push_back({q, D, r2, qD, cp});
                    }
                }
            }
        }
        if (!mq.empty()) {
            auto sc = [](const MQ& m) { return (double)m.c_pre * 12.0 + std::log2((double)m.q + 1.0); };
            size_t kp = std::min<size_t>(mq.size(), fast_screen ? 6 : 40);
            if (mq.size() > kp) {
                std::nth_element(mq.begin(), mq.begin() + kp, mq.end(), [&](const MQ& a, const MQ& b) { return sc(a) < sc(b); });
                mq.resize(kp);
            }
            std::sort(mq.begin(), mq.end(), [&](const MQ& a, const MQ& b) { return sc(a) < sc(b); });
            std::vector<u64> sv; int scost;
            for (const auto& m : mq) {
                int rem = std::min(4, best_c - 1 - (int)m.c_pre);
                if (rem <= 0) continue;
                if (synth_subtarget(sp, m.q, rem, sv, scost)) {
                    if (m.D) sv.push_back(m.D);
                    if (m.E) sv.push_back(m.E);
                    if (m.qD) sv.push_back(m.qD);
                    consider(sv);
                }
            }
        }
    }
    if (best_c <= 3) return best_c;

    // W2: Exact-Division Lift (catches b*T = a*Tj +- R!)
    for (size_t di = 0; !fast_screen && di < np && best_c > 3; ++di) {
        u64 D = sp.P[di]; if (D < 2 || T > sp.Plim[di]) continue;
        u64 TD = T * D;
        if (sp.has_V1(TD)) { consider({TD}); break; }
        if (u64 w = sp.find_v2_wit(TD)) { consider({w, TD}); continue; }
        if (best_c > 4) {
            for (size_t ai = 0; ai < np; ++ai) {
                u64 A = sp.P[ai]; if (A < 2 || A == D) continue;
                u64 q0 = TD / A; if (q0 == 0) continue;
                for (int dq = 0; dq <= 1; ++dq) {
                    u64 q = q0 + dq; if (q < 1 || q > sp.Plim[ai]) continue;
                    bool qP = sp.has_P(q), qV1 = !qP && sp.has_V1(q);
                    if (!qP && !qV1) continue;
                    u64 prod = A * q;
                    if (prod == TD) { consider({q, TD}); continue; }
                    u64 R = (prod > TD) ? (prod - TD) : (TD - prod);
                    if (sp.has_P(R) || sp.has_V1(R)) consider({q, prod, R, TD});
                }
            }
        }
    }

    // W3: Product-Residual (P x S1 and S1 x S1) with 1600-residual V2 + exact C*D + R-recursion!
    struct NC { u64 R, prod, A, B; u8 base; };
    std::vector<NC> qv; qv.reserve(4096);

    for (size_t i = 0; i < np; ++i) {
        u64 A = sp.P[i]; if (A < 2) continue;
        u64 q = T / A; if (q < 2) continue;
        u64 limA = sp.Plim[i]; size_t j = sp.lb(q);
        for (size_t k = (j > 4 ? j - 4 : 0); k < std::min(ns, j + 5); ++k) {
            u64 B = S[k]; if (B < 2 || B > limA) continue;
            u64 prod = A * B; u8 cb = sp.has_P(B) ? 0 : 1;
            if (prod == T) { consider({B}); continue; }
            u64 R = (prod > T) ? (prod - T) : (T - prod);
            u8 base = cb + (sp.has_P(prod) ? 0 : 1);
            if (base >= best_c) continue;
            if (sp.has_P(R) || R == B) consider({B, prod});
            else if (base + 1 < best_c && sp.has_V1(R)) consider({B, prod, R});
            else if (base + 2 < best_c) qv.push_back({R, prod, A, B, base});
        }
    }
    if (best_c > 3 && ns >= 24) {
        u64 sqT = (u64)std::sqrt((long double)T) + 2;
        size_t i_lo = sp.lb(2), i_hi = std::min(sp.lb(sqT), ns);
        if (i_lo < i_hi) {
            size_t j = std::min(sp.lb(T / S[i_lo] + 1), ns - 1);
            u64 r_thr = (T >> 7) + 10000000ULL;
            if (i_hi - i_lo > 2000) {
                double est = 200.0 * (double)T / ((double)(i_hi - i_lo) * (double)ns / 20.0);
                if (est < (double)r_thr) r_thr = (u64)std::max(1e7, est * 35.0);
            }
            for (size_t i = i_lo; i < i_hi; ++i) {
                u64 A = S[i], q = T / A;
                while (j > 0 && S[j] > q) --j;
                u64 limA = L / A; u8 ca = sp.has_P(A) ? 0 : 1;
                auto chk = [&](size_t bi) {
                    u64 B = S[bi]; if (B < 2 || B > limA) return;
                    u64 prod = A * B; u8 cb = (B == A || sp.has_P(B)) ? 0 : 1;
                    if (prod == T) { consider({A, B}); return; }
                    u64 R = (prod > T) ? (prod - T) : (T - prod);
                    u8 base = ca + cb + 1;
                    if (base >= best_c) return;
                    if (sp.has_P(R) || R == A || R == B) consider({A, B, prod});
                    else if (base + 1 < best_c && sp.has_V1(R)) consider({A, B, prod, R});
                    else if (R < r_thr && base + 2 < best_c) qv.push_back({R, prod, A, B, base});
                };
                if (S[j] <= q) chk(j);
                if (j + 1 < ns) chk(j + 1);
                if (j > 0) chk(j - 1);
                if (j + 2 < ns) chk(j + 2);
            }
        }
    }
    if (!qv.empty() && best_c > 3) {
        size_t keep = std::min<size_t>(qv.size(), (size_t)v2_cap);
        if (qv.size() > keep) {
            std::nth_element(qv.begin(), qv.begin() + keep, qv.end(), [](const NC& x, const NC& y) { return x.R < y.R; });
            qv.resize(keep);
        }
        std::sort(qv.begin(), qv.end(), [](const NC& x, const NC& y) { return x.R < y.R; });
        std::vector<u64> divs, sv; int scost;
        int cd_cnt = 0, sub_cnt = 0;
        for (const auto& nc : qv) {
            if (nc.base + 2 >= best_c) continue;
            if (u64 wit = sp.find_v2_wit(nc.R)) {
                consider({nc.A, nc.B, nc.prod, wit, nc.R});
                if (best_c <= 4) break;
                continue;
            }
            if (!fast_screen && nc.base + 3 < best_c && nc.R <= (1ULL << 44) && cd_cnt < 200) {
                cd_cnt++;
                get_divisors(nc.R, divs, (u64)std::sqrt((long double)nc.R) + 1, 192);
                for (u64 C : divs) {
                    if (C < 2) continue;
                    u64 D = nc.R / C;
                    bool cP = sp.has_P(C), cV1 = !cP && sp.has_V1(C);
                    if (!cP && !cV1) continue;
                    bool dP = sp.has_P(D), dV1 = !dP && sp.has_V1(D);
                    if (!dP && !dV1) continue;
                    consider({nc.A, nc.B, nc.prod, C, D, nc.R});
                    break;
                }
            }
            if (!fast_screen && nc.base + 3 < best_c && sub_cnt < 28) {
                sub_cnt++;
                int rem = std::min(4, best_c - 1 - (int)nc.base);
                if (rem > 0 && synth_subtarget(sp, nc.R, rem, sv, scost)) {
                    sv.push_back(nc.A); sv.push_back(nc.B); sv.push_back(nc.prod);
                    consider(sv);
                }
            }
        }
    }

    // Fallback: recursive multi-step divide-and-conquer if T wasn't solved in <= max_h!
    if (!fast_screen && best_c > max_h && max_h >= 5) {
        // Try top 3 smallest residuals R with recursive synth_target_best!
        int tried_fb = 0;
        for (const auto& nc : qv) {
            if (tried_fb >= 3) break;
            if (nc.R >= (T >> 3)) continue;
            int rem_b = max_h - (int)nc.base - 1;
            if (rem_b < 2) continue;
            tried_fb++;
            std::vector<u64> rh;
            int rc = synth_target_best(sp, nc.R, rem_b, rh, 300, false);
            if (rc <= rem_b) {
                rh.push_back(nc.A); rh.push_back(nc.B); rh.push_back(nc.prod); rh.push_back(nc.R);
                consider(rh);
                if (best_c <= max_h) break;
            }
        }
    }
    return best_c <= max_h ? best_c : 99;
}

// ============================================================================
// Stage 0: Algebraic Target Forensics (Shared Factors, GCDs, Target Multipliers)
// ============================================================================
struct TargetForensics {
    std::unordered_map<u64, int> hint_weight;
    std::unordered_map<u64, int> unlock_bonus;
    std::unordered_map<u64, std::vector<u64>> target_divs;
};

static TargetForensics analyze_targets(const Puzzle& P) {
    TargetForensics tf;
    std::vector<u64> T = P.targets;
    std::sort(T.begin(), T.end());
    T.erase(std::unique(T.begin(), T.end()), T.end());
    int M = (int)T.size();

    // 1. Shared prime powers / factors across >= 2 targets
    std::unordered_map<u64, int> fac_cnt;
    std::vector<std::pair<u64, int>> pf;
    for (u64 t : T) {
        std::vector<u64> dv;
        get_divisors(t, dv, t / 2, 512);
        tf.target_divs[t] = std::move(dv);
        factorize(t, pf);
        for (auto [pr, e] : pf) {
            u64 pw = pr;
            for (int k = 1; k <= e && pw <= 100000000ULL; ++k) {
                if (pw >= 5) fac_cnt[pw]++;
                if (pw > 100000000ULL / pr) break;
                pw *= pr;
            }
        }
    }
    for (auto [f, c] : fac_cnt) if (c >= 2) tf.hint_weight[f] += c * 3;

    // 2. Pairwise GCDs and Target-to-Target near-multipliers!
    for (int i = 0; i < M; ++i) {
        for (int j = i + 1; j < M; ++j) {
            u64 g = gcd_u64(T[i], T[j]);
            if (g >= 5 && g <= 100000000ULL) tf.hint_weight[g] += 4;
            u64 q = T[j] / T[i];
            u64 r = T[j] % T[i];
            if (r > T[i] / 2) { q++; r = T[i] - r; }
            int tb = 64 - __builtin_clzll(T[j]);
            int rb = r ? (64 - __builtin_clzll(r)) : 0;
            if (q >= 1 && q <= 100000 && rb <= tb - 14) {
                tf.unlock_bonus[T[i]] += 2;
                if (q >= 3) tf.hint_weight[q] += 5;
                if (r >= 5 && r <= 100000000ULL) tf.hint_weight[r] += 2;
            }
        }
    }
    return tf;
}

// ============================================================================
// Stage 1: Lean Seed Pool Builder (Steiner R1/R2 for <=28b, Bit-Ladder for >28b)
// ============================================================================
static std::vector<u64> build_seed_pool(const Puzzle& P, const TargetForensics& tf,
                                        int seed_ops, int style, Rng& rng) {
    std::vector<u64> pool;
    FlatSet seen; seen.init(128);
    for (u64 s : P.starts) if (seen.insert(s)) pool.push_back(s);
    int Lbits = 64 - __builtin_clzll(P.limit);

    // Target mid-bit band (aim for Lbits/2!)
    int mid_lo = std::max(6, Lbits / 2 - 4);
    int mid_hi = std::min(Lbits - 2, Lbits / 2 + 3);
    int qtr_lo = std::max(4, Lbits / 4 - 2);
    int qtr_hi = std::min(mid_lo, Lbits / 4 + 4);

    // Ensure 1 is present if helpful (style != 2)
    if (style != 2 && !seen.has(1) && !pool.empty() && seed_ops > 0) {
        seen.insert(1); pool.push_back(1); seed_ops--;
    }

    for (int step = 0; step < seed_ops; ++step) {
        SynthPool sp; sp.build(pool, P.limit);
        if (sp.V1.empty()) break;

        // If any target is ALREADY in V1, take it immediately!
        u64 hitT = 0;
        for (u64 t : P.targets) if (!seen.has(t) && sp.has_V1(t)) { hitT = t; break; }
        if (hitT) { seen.insert(hitT); pool.push_back(hitT); continue; }

        if (Lbits <= 28) {
            // Exact 2-hop Steiner Hub Scorer across ALL remaining targets!
            std::unordered_map<u64, double> score;
            for (u64 t : P.targets) {
                if (seen.has(t)) continue;
                DivMagic dmT = make_magic(t);
                for (size_t i = 0; i < sp.P.size(); ++i) {
                    inv_ops_fast(t, sp.P[i], P.limit, dmT, sp.Pmag[i], sp.Plim[i], [&](u64 y) {
                        if (sp.has_V1(y)) score[y] += 20.0;
                        // 2-hop R2
                        DivMagic dmY = make_magic(y);
                        for (size_t j = 0; j < sp.P.size(); ++j) {
                            inv_ops_fast(y, sp.P[j], P.limit, dmY, sp.Pmag[j], sp.Plim[j], [&](u64 z) {
                                if (sp.has_V1(z)) score[z] += 1.0;
                            });
                        }
                    });
                }
            }
            u64 best_v = 0; double best_s = -1.0;
            for (const auto& [v, sc] : score) {
                double s = sc + 0.3 * rng.u01();
                if (s > best_s) { best_s = s; best_v = v; }
            }
            if (best_v) { seen.insert(best_v); pool.push_back(best_v); continue; }
        }

        // General Geometric Bit-Ladder + Algebraic Hint Scorer
        int cur_max_b = 0;
        int n_qtr = 0, n_mid = 0;
        for (u64 v : pool) {
            int b = 64 - __builtin_clzll(v);
            if (b > cur_max_b) cur_max_b = b;
            if (b >= qtr_lo && b <= qtr_hi) n_qtr++;
            if (b >= mid_lo && b <= mid_hi) n_mid++;
        }

        // Decide desired bit target for this step
        int want_lo, want_hi;
        if (cur_max_b < qtr_lo) { want_lo = cur_max_b + 1; want_hi = qtr_hi; }
        else if (n_qtr < (style == 0 ? 7 : 5)) { want_lo = qtr_lo; want_hi = qtr_hi; }
        else if (cur_max_b < mid_lo) { want_lo = cur_max_b + 1; want_hi = mid_hi; }
        else { want_lo = mid_lo; want_hi = mid_hi; }

        u64 best_v = 0; double best_s = -1e9;
        // Sample up to 600 candidates from V1 + all algebraic hints in V1!
        for (const auto& [hv, hw] : tf.hint_weight) {
            if (sp.has_V1(hv)) {
                double sc = 100.0 + hw * 10.0 + rng.u01();
                if (sc > best_s) { best_s = sc; best_v = hv; }
            }
        }
        if (!best_v) {
            size_t nv = sp.V1.size();
            size_t stride = nv > 800 ? nv / 800 : 1;
            for (size_t i = (size_t)rng(stride); i < nv; i += stride) {
                u64 v = sp.V1[i];
                int b = 64 - __builtin_clzll(v);
                double sc = 0.0;
                if (b >= want_lo && b <= want_hi) sc += 20.0;
                else sc -= std::abs(b - (want_lo + want_hi) * 0.5) * 1.5;
                // Prefer odd / non-multiple-of-small-power values for richer products & residues!
                if (v & 1) sc += 1.5;
                if (v % 3 != 0) sc += 0.5;
                sc += rng.u01() * 4.0;
                if (sc > best_s) { best_s = sc; best_v = v; }
            }
        }
        if (!best_v) break;
        seen.insert(best_v); pool.push_back(best_v);
    }
    return pool;
}

// ============================================================================
// Stage 2: Full Snowball Synthesis from Seed Pool
// ============================================================================
static bool snowball_all_targets(const Puzzle& P, const TargetForensics& tf,
                                 std::vector<u64> pool, std::vector<u64>& full_nonstarts_out,
                                 Rng& rng, int max_total_ops = 500) {
    FlatSet in_pool; in_pool.init(512);
    for (u64 v : pool) in_pool.insert(v);

    std::vector<u64> rem_T;
    for (u64 t : P.targets) if (!in_pool.has(t)) rem_T.push_back(t);
    std::sort(rem_T.begin(), rem_T.end());
    rem_T.erase(std::unique(rem_T.begin(), rem_T.end()), rem_T.end());

    int k_starts = 0;
    { FlatSet st; st.init(32); for (u64 s : P.starts) if (st.insert(s)) k_starts++; }
    int Lbits = 64 - __builtin_clzll(P.limit);

    while (!rem_T.empty()) {
        if ((int)pool.size() - k_starts > max_total_ops) return false;
        SynthPool sp; sp.build(pool, P.limit);

        // Immediately grab ALL free (0-helper) targets in V1!
        bool grabbed_free = false;
        for (size_t i = 0; i < rem_T.size(); ) {
            if (sp.has_V1(rem_T[i])) {
                if (in_pool.insert(rem_T[i])) pool.push_back(rem_T[i]);
                rem_T.erase(rem_T.begin() + i);
                grabbed_free = true;
            } else ++i;
        }
        if (grabbed_free) continue;

        // TIER 1: Ultra-fast screening of ALL remaining targets (0.2ms each!)
        struct CandT { int ti; int c; double sc; std::vector<u64> hh; };
        std::vector<CandT> cands; cands.reserve(rem_T.size());
        int fast_best = 99;
        for (size_t ti = 0; ti < rem_T.size(); ++ti) {
            u64 T = rem_T[ti];
            std::vector<u64> hh;
            int cap_h = (fast_best <= 2) ? fast_best : std::min(7, fast_best + 2);
            auto it_d = tf.target_divs.find(T); const std::vector<u64>* dp = (it_d != tf.target_divs.end()) ? &it_d->second : nullptr;
            int c = synth_target_best(sp, T, cap_h, hh, 30, true, dp);
            auto it_u = tf.unlock_bonus.find(T);
            double bonus = (it_u != tf.unlock_bonus.end()) ? std::min(1.5, 0.35 * it_u->second) : 0.0;
            int tb = 64 - __builtin_clzll(T);
            double sc = (double)c - bonus + 0.015 * tb + 0.05 * rng.u01();
            if (c < fast_best) fast_best = c;
            cands.push_back({(int)ti, c, sc, std::move(hh)});
            if (c <= 1 && bonus > 0) break;
        }
        std::sort(cands.begin(), cands.end(), [](const CandT& a, const CandT& b) { return a.sc < b.sc; });

        // TIER 2: Deep multi-weapon search ONLY on top-5 best candidates (when fast_best >= 3)!
        int best_ti = -1; double best_score = 1e18;
        std::vector<u64> best_helpers;
        int best_raw_c = 99;
        if (!cands.empty() && cands[0].c <= 2) {
            best_ti = cands[0].ti; best_raw_c = cands[0].c; best_helpers = std::move(cands[0].hh);
        } else {
            int n_deep = std::min<int>((int)cands.size(), 5);
            for (int ci = 0; ci < n_deep; ++ci) {
                int ti = cands[ci].ti;
                u64 T = rem_T[ti];
                std::vector<u64> hh;
                int cap_h = (best_raw_c <= 3) ? best_raw_c : std::min(9, std::max(7, best_raw_c + 1));
                auto it_d = tf.target_divs.find(T); const std::vector<u64>* dp = (it_d != tf.target_divs.end()) ? &it_d->second : nullptr;
                int c = synth_target_best(sp, T, cap_h, hh, 2000, false, dp);
                if (c > 12 && cands[ci].c <= 12) { c = cands[ci].c; hh = cands[ci].hh; }
                if (c > 12) continue;
                auto it_u = tf.unlock_bonus.find(T);
                double bonus = (it_u != tf.unlock_bonus.end()) ? std::min(1.5, 0.35 * it_u->second) : 0.0;
                int tb = 64 - __builtin_clzll(T);
                double sc = (double)c - bonus + 0.015 * tb + 0.05 * rng.u01();
                if (sc < best_score) { best_score = sc; best_ti = ti; best_helpers = std::move(hh); best_raw_c = c; }
            }
        }

        // For <=28b puzzles: if best target costs >= 2, check if a 1-op Steiner hub hits >=2 targets in R1!
        if (Lbits <= 28 && best_raw_c >= 2 && rem_T.size() >= 2) {
            std::unordered_map<u64, int> r1_cnt;
            for (u64 T : rem_T) {
                DivMagic dmT = make_magic(T);
                std::unordered_set<u64> seen_t;
                for (size_t i = 0; i < sp.P.size(); ++i) {
                    inv_ops_fast(T, sp.P[i], P.limit, dmT, sp.Pmag[i], sp.Plim[i], [&](u64 y) {
                        if (sp.has_V1(y) && seen_t.insert(y).second) r1_cnt[y]++;
                    });
                }
            }
            u64 best_hub = 0; int best_hc = 1;
            for (auto [hv, hc] : r1_cnt) if (hc > best_hc) { best_hc = hc; best_hub = hv; }
            if (best_hub && best_hc >= 2) {
                if (in_pool.insert(best_hub)) pool.push_back(best_hub);
                continue;
            }
        }

        if (best_ti < 0) {
            // Emergency: couldn't hit in <= 8 helpers; inject 1 mid-bit ladder value to enrich V1!
            u64 addv = 0;
            for (u64 v : sp.V1) {
                int b = 64 - __builtin_clzll(v);
                if (b >= Lbits / 2 - 4 && b <= Lbits / 2 + 4) { addv = v; break; }
            }
            if (!addv && !sp.V1.empty()) addv = sp.V1[rng(sp.V1.size())];
            if (!addv) return false;
            if (in_pool.insert(addv)) pool.push_back(addv);
            continue;
        }

        for (u64 hv : best_helpers) if (in_pool.insert(hv)) pool.push_back(hv);
        u64 chosenT = rem_T[best_ti];
        if (in_pool.insert(chosenT)) pool.push_back(chosenT);
        rem_T.erase(rem_T.begin() + best_ti);
    }

    // Extract non-starts
    FlatSet st; st.init(32); for (u64 s : P.starts) st.insert(s);
    full_nonstarts_out.clear();
    for (u64 v : pool) if (!st.has(v)) full_nonstarts_out.push_back(v);
    return true;
}

// Extract high-utility shared core from a minimal closed value set (for EM Core-Restart!)
static std::vector<u64> extract_shared_core(const Puzzle& P, const std::vector<u64>& minimal, int keep_top) {
    // Build a valid DAG derivation ordering and count downstream uses of each node!
    DagScheduler ds(P);
    if (!ds.build_from_values(minimal)) return P.starts;
    // Simple greedy topological closure to assign 1 derivation per node
    std::vector<u8> done(ds.N, 0);
    for (int i = 0; i < ds.k; ++i) done[i] = 1;
    std::vector<int> pa(ds.N, -1), pb(ds.N, -1), topo;
    bool prog = true;
    while (prog) {
        prog = false;
        for (int x = ds.k; x < ds.N; ++x) {
            if (done[x]) continue;
            for (const auto& e : ds.opts[x]) {
                if (done[e.a] && done[e.b]) {
                    done[x] = 1; pa[x] = e.a; pb[x] = e.b; topo.push_back(x); prog = true; break;
                }
            }
        }
    }
    std::vector<int> uses(ds.N, 0);
    for (int x : topo) { uses[pa[x]]++; if (pb[x] != pa[x]) uses[pb[x]]++; }

    // Rank non-start non-target nodes by uses descending
    std::vector<int> cands;
    for (int x : topo) if (!ds.is_target[x] && uses[x] >= 2) cands.push_back(x);
    std::sort(cands.begin(), cands.end(), [&](int a, int b) {
        if (uses[a] != uses[b]) return uses[a] > uses[b];
        return ds.val[a] < ds.val[b];
    });
    if ((int)cands.size() > keep_top) cands.resize(keep_top);

    // Take ancestor closure of selected core nodes so core is 100% closed from starts!
    std::vector<u8> keep(ds.N, 0);
    for (int i = 0; i < ds.k; ++i) keep[i] = 1;
    std::vector<int> stk = cands;
    for (int x : cands) keep[x] = 1;
    while (!stk.empty()) {
        int u = stk.back(); stk.pop_back();
        if (u < ds.k) continue;
        if (!keep[pa[u]]) { keep[pa[u]] = 1; stk.push_back(pa[u]); }
        if (!keep[pb[u]]) { keep[pb[u]] = 1; stk.push_back(pb[u]); }
    }
    std::vector<u64> core;
    for (int i = 0; i < ds.N; ++i) if (keep[i]) core.push_back(ds.val[i]);
    return core;
}

// Extract clean shared backbone directly from an existing Program (strips private cones + weak hubs!)
static std::vector<u64> extract_prog_backbone(const Puzzle& P, const Program& prog, int min_uses, int keep_frac_pct) {
    std::vector<u64> vals;
    FlatMap<int> v2i; v2i.init(P.starts.size() + prog.size() + 32);
    for (u64 s : P.starts) { bool cr = false; int id = (int)vals.size(); v2i.get_or_create(s, id, cr); if (cr) vals.push_back(s); }
    int k = (int)vals.size();
    std::vector<int> pa(k, -1), pb(k, -1), topo;
    u64 reg[48] = {};
    for (size_t i = 0; i < P.starts.size(); ++i) reg[i] = P.starts[i];
    for (const auto& ins : prog) {
        u64 x = reg[ins.a], y = reg[ins.b];
        u64 v = (ins.op == '+') ? x + y : (ins.op == '-') ? x - y : (ins.op == '*') ? x * y : x / y;
        reg[ins.d] = v;
        bool cr = false; int id = (int)vals.size();
        v2i.get_or_create(v, id, cr);
        if (cr) { vals.push_back(v); pa.push_back(*v2i.find(x)); pb.push_back(*v2i.find(y)); topo.push_back(id); }
    }
    int N = (int)vals.size();
    std::vector<u8> isT(N, 0);
    for (u64 t : P.targets) if (int* p = v2i.find(t)) isT[*p] = 1;
    std::vector<int> uses(N, 0);
    for (int x : topo) { uses[pa[x]]++; if (pb[x] != pa[x]) uses[pb[x]]++; }

    std::vector<int> shared;
    for (int x : topo) if (!isT[x] && uses[x] >= min_uses) shared.push_back(x);
    std::sort(shared.begin(), shared.end(), [&](int a, int b) {
        if (uses[a] != uses[b]) return uses[a] > uses[b];
        return vals[a] < vals[b];
    });
    int keep_n = std::max(4, (int)shared.size() * keep_frac_pct / 100);
    if ((int)shared.size() > keep_n) shared.resize(keep_n);

    std::vector<u8> keep(N, 0);
    for (int i = 0; i < k; ++i) keep[i] = 1;
    std::vector<int> stk = shared;
    for (int x : shared) keep[x] = 1;
    while (!stk.empty()) {
        int u = stk.back(); stk.pop_back();
        if (u < k) continue;
        if (!keep[pa[u]]) { keep[pa[u]] = 1; stk.push_back(pa[u]); }
        if (!keep[pb[u]]) { keep[pb[u]] = 1; stk.push_back(pb[u]); }
    }
    std::vector<u64> out;
    for (int i = 0; i < N; ++i) if (keep[i]) out.push_back(vals[i]);
    return out;
}

static bool commit_vals(const Puzzle& P, const std::vector<u64>& minimal, Program& cur,
                        Rng& rng, int& vh, int& sf, bool use_hint,
                        const std::vector<u64>* synth_order = nullptr) {
    if (minimal.size() >= cur.size()) return false;
    vh++;
    FlatMap<int> hpos;
    FlatMap<std::pair<u64, u64>> hder;
    bool has_hpos = false, has_hder = false;
    if (use_hint) { build_hints(P, cur, hpos, hder); has_hpos = true; has_hder = true; }
    else if (synth_order && !synth_order->empty()) {
        hpos.init(synth_order->size() + 32);
        for (size_t i = 0; i < synth_order->size(); ++i) {
            bool cr = false; hpos.get_or_create((*synth_order)[i], (int)i, cr);
        }
        has_hpos = true;
    }
    DagScheduler sched(P);
    if (!sched.build_from_values(minimal)) { sf++; return false; }
    Program out;
    int remat_bud = (int)cur.size() - 1 - (int)minimal.size();
    if (sched.schedule(out, rng, 14, 52000, has_hpos ? &hpos : nullptr, has_hder ? &hder : nullptr, remat_bud)) {
        if (out.size() < cur.size() && verify_program(P, out)) { cur = std::move(out); return true; }
    }
    sf++;
    return false;
}

int main(int argc, char** argv) {
    int threads = 3;
    int trials = 4;
    std::string in_csv = "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/cleanroom_stage1_union.csv";
    std::string out_csv = "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/submission_steiner_test.csv";
    std::string filter_ids = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = std::min(3, std::stoi(argv[++i]));
        else if (a == "--trials" && i + 1 < argc) trials = std::stoi(argv[++i]);
        else if (a == "--in" && i + 1 < argc) in_csv = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_csv = argv[++i];
        else if (a == "--ids" && i + 1 < argc) filter_ids = argv[++i];
        else if (a == "--idfile" && i + 1 < argc) {
            std::ifstream ifs(argv[++i]); std::string tok;
            while (ifs >> tok) { if (!filter_ids.empty()) filter_ids += ","; filter_ids += tok; }
        }
    }

    auto puzzles = load_puzzles_csv("D:/tri-model-blitz/03-santa-2026-elf-calc/data/official/puzzles.csv");
    auto sub = load_submission_csv(in_csv);
    int NP = (int)puzzles.size();
    std::vector<Program> progs(NP);
    int start_tot = 0;
    for (int i = 0; i < NP; ++i) { progs[i] = sub[puzzles[i].id]; start_tot += (int)progs[i].size(); }

    std::vector<int> work;
    if (!filter_ids.empty()) {
        std::unordered_set<std::string> keep;
        size_t pos = 0;
        while (pos < filter_ids.size()) {
            size_t c = filter_ids.find(',', pos);
            if (c == std::string::npos) c = filter_ids.size();
            keep.insert(filter_ids.substr(pos, c - pos));
            pos = c + 1;
        }
        for (int i = 0; i < NP; ++i) if (keep.count(puzzles[i].id)) work.push_back(i);
    } else {
        for (int i = 0; i < NP; ++i) work.push_back(i);
    }

    std::cout << "=== 100% FROM-SCRATCH ALGEBRAIC STEINER SYNTHESIZER + CORE-RESTART + UNION FUSION ===\n"
              << "Input: " << in_csv << " (total=" << start_tot << "), work=" << work.size()
              << ", trials=" << trials << ", threads=" << threads << "\n" << std::flush;

    std::atomic<int> next_w{0}, done_w{0}, saved_scratch{0}, saved_fuse{0}, vh_tot{0}, sf_tot{0};
    std::mutex io_mtx;
    auto t0 = Clock::now();

    auto worker = [&](int tid) {
        Rng rng(7772026ULL + tid * 1000033ULL);
        while (true) {
            int wi = next_w.fetch_add(1);
            if (wi >= (int)work.size()) break;
            int idx = work[wi];
            const auto& P = puzzles[idx];
            Program cur = progs[idx];
            int orig = (int)cur.size();
            int Lbits = 64 - __builtin_clzll(P.limit);
            auto tf = analyze_targets(P);
            int vh = 0, sf = 0;

            int best_fresh_sz = 1e9;
            std::vector<u64> best_fresh_min;

            // MODE A: INCUMBENT BACKBONE RE-MATERIALIZATION (3 lean backbone cuts!)
            const std::pair<int, int> cuts[] = {{3, 65}, {2, 50}, {2, 80}, {4, 100}};
            for (int ci = 0; ci < 4; ++ci) {
                auto bb = extract_prog_backbone(P, cur, cuts[ci].first, cuts[ci].second);
                std::vector<u64> raw_ns, min_ns;
                if (!snowball_all_targets(P, tf, bb, raw_ns, rng, orig + 50)) continue;
                if (!prune_minimal_ex(P, raw_ns, min_ns, rng, 8)) continue;
                if ((int)min_ns.size() < best_fresh_sz) { best_fresh_sz = (int)min_ns.size(); best_fresh_min = min_ns; }
                if (min_ns.size() < cur.size()) {
                    int bef = (int)cur.size();
                    if (commit_vals(P, min_ns, cur, rng, vh, sf, false, &raw_ns)) saved_scratch += (bef - (int)cur.size());
                }
                if ((int)min_ns.size() <= (int)cur.size() + 30) {
                    auto inc_v = program_values(P, cur);
                    std::vector<u64> uni = inc_v;
                    uni.insert(uni.end(), min_ns.begin(), min_ns.end());
                    std::vector<u64> umin;
                    if (prune_minimal_ex(P, uni, umin, rng, 10, &min_ns) && umin.size() < cur.size()) {
                        int bef = (int)cur.size();
                        if (commit_vals(P, umin, cur, rng, vh, sf, true)) saved_fuse += (bef - (int)cur.size());
                    }
                }
            }

            int min_t_bits = 64;
            for (u64 t : P.targets) min_t_bits = std::min(min_t_bits, 64 - __builtin_clzll(t));
            int seed_sizes[4];
            if (Lbits <= 28) { seed_sizes[0]=3; seed_sizes[1]=6; seed_sizes[2]=10; seed_sizes[3]=2; }
            else if (min_t_bits >= 50) { seed_sizes[0]=32; seed_sizes[1]=42; seed_sizes[2]=26; seed_sizes[3]=50; }
            else { seed_sizes[0]=18; seed_sizes[1]=28; seed_sizes[2]=36; seed_sizes[3]=22; }
            for (int tr = 0; tr < trials; ++tr) {
                int ssz = seed_sizes[tr % 4];
                auto seed = build_seed_pool(P, tf, ssz, tr % 3, rng);
                std::vector<u64> raw_ns, min_ns, best_raw_order;
                if (!snowball_all_targets(P, tf, seed, raw_ns, rng, orig + 80)) continue;
                if (!prune_minimal_ex(P, raw_ns, min_ns, rng, 8)) continue;
                best_raw_order = raw_ns;

                // Iterated Steiner Core-Restart (2 rounds!)
                for (int cr = 0; cr < 2; ++cr) {
                    int keep_k = (Lbits <= 28) ? (8 + cr * 4) : (min_t_bits >= 50 ? (32 + cr * 12) : (20 + cr * 10));
                    auto core = extract_shared_core(P, min_ns, keep_k);
                    std::vector<u64> raw2, min2;
                    if (snowball_all_targets(P, tf, core, raw2, rng, (int)min_ns.size() + 35)) {
                        if (prune_minimal_ex(P, raw2, min2, rng, 8) && min2.size() < min_ns.size()) {
                            min_ns = std::move(min2);
                            best_raw_order = std::move(raw2);
                        }
                    }
                }

                if ((int)min_ns.size() < best_fresh_sz) {
                    best_fresh_sz = (int)min_ns.size();
                    best_fresh_min = min_ns;
                }
                // Try direct replacement using synthesis-order JIT scheduling!
                if (min_ns.size() < cur.size()) {
                    int bef = (int)cur.size();
                    if (commit_vals(P, min_ns, cur, rng, vh, sf, false, &best_raw_order)) saved_scratch += (bef - (int)cur.size());
                }
                // Try Union E-Graph Fusion (Incumbent U Fresh_DAG)!
                if ((int)min_ns.size() <= (int)cur.size() + 35) {
                    auto inc_v = program_values(P, cur);
                    std::vector<u64> uni = inc_v;
                    uni.insert(uni.end(), min_ns.begin(), min_ns.end());
                    std::vector<u64> umin;
                    if (prune_minimal_ex(P, uni, umin, rng, 10, &min_ns) && umin.size() < cur.size()) {
                        int bef = (int)cur.size();
                        if (commit_vals(P, umin, cur, rng, vh, sf, true)) saved_fuse += (bef - (int)cur.size());
                    }
                }
            }

            progs[idx] = std::move(cur);
            vh_tot += vh; sf_tot += sf;
            int dc = done_w.fetch_add(1) + 1;
            {
                std::lock_guard<std::mutex> lk(io_mtx);
                std::cout << "  [" << P.id << "] inc=" << orig << " -> final=" << progs[idx].size()
                          << " (best_fresh_dag=" << best_fresh_sz << ", save=" << (orig - (int)progs[idx].size())
                          << ", hints=" << tf.hint_weight.size() << ")\n" << std::flush;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    int fin_tot = 0;
    std::unordered_map<std::string, Program> out_map;
    for (int i = 0; i < NP; ++i) { fin_tot += (int)progs[i].size(); out_map[puzzles[i].id] = progs[i]; }
    double el = std::chrono::duration<double>(Clock::now() - t0).count();
    std::cout << "\n=== FROM-SCRATCH STEINER DONE in " << std::fixed << std::setprecision(1) << el << "s ===\n"
              << "Start: " << start_tot << " -> Final: " << fin_tot << " (saved=" << (start_tot - fin_tot)
              << ", scratch=" << saved_scratch << ", fuse=" << saved_fuse
              << " | vh=" << vh_tot << ", sf=" << sf_tot << ")\n" << std::flush;
    write_submission_csv(out_csv, puzzles, out_map);
    return 0;
}

