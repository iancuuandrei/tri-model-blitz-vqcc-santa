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
// FastPool with L1 Bloom + Bucketed Sorted S1(B) + Zero-Cost E-Graph Swaps W_free
// ============================================================================
struct FastPool {
    static constexpr size_t L1_WORDS = 8192; // 64 KB = 524,288 bits
    static constexpr u32 L1_MASK = (u32)(L1_WORDS * 64 - 1);
    u64 l1[L1_WORDS];

    u64 L = 0;
    std::vector<u64> P;        // surviving base values B
    std::vector<DivMagic> Pmag;
    std::vector<u64> Plim;
    FlatSet inP;

    std::vector<u64> S1;       // sorted unique values in P U V1(P)
    FlatSet inV1;              // exact membership for V1(P) \ P

    // Zero-cost E-graph plateau swaps W_free:
    // Each entry w in W_free replaces some deg=1 node drop_val (at 0 net ops!)
    // and can be used directly (cost 0!) or 1-step combined with P (cost 1!)
    struct FreeSwap { u64 w_val; u64 drop_val; };
    std::vector<FreeSwap> free_swaps;
    FlatMap<u64> free_to_drop; // w_val -> drop_val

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

    void build(const std::vector<u64>& base_vals, u64 limit) {
        L = limit;
        P.clear(); Pmag.clear(); Plim.clear();
        inP.init(base_vals.size() + 64);
        inV1.init((size_t)base_vals.size() * base_vals.size() * 2 + 1024);
        l1_clear();
        S1.clear();
        S1.reserve((size_t)base_vals.size() * base_vals.size() * 2 + 1024);

        for (u64 v : base_vals) {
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
        if (!inP.has(1) && !P.empty() && inV1.insert(1)) {
            l1_add(1);
            S1.push_back(1);
        }

        // Radix bucket sort S1
        const size_t ns = S1.size();
        bkt.assign((64 << MB) + 2, 0);
        std::vector<u16> keys(ns);
        for (size_t i = 0; i < ns; ++i) {
            int k = bkt_key(S1[i]);
            keys[i] = (u16)k;
            bkt[k + 1]++;
        }
        for (size_t i = 1; i < bkt.size(); ++i) bkt[i] += bkt[i - 1];
        std::vector<u32> pos = bkt;
        std::vector<u64> tmp(ns);
        for (size_t i = 0; i < ns; ++i) tmp[pos[keys[i]]++] = S1[i];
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
        auto it = std::unique(tmp.begin(), tmp.end());
        if (it != tmp.end()) {
            tmp.erase(it, tmp.end());
            std::fill(bkt.begin(), bkt.end(), 0);
            for (u64 x : tmp) bkt[bkt_key(x) + 1]++;
            for (size_t i = 1; i < bkt.size(); ++i) bkt[i] += bkt[i - 1];
        }
        S1.swap(tmp);
    }

    inline size_t lb(u64 y) const {
        if (y == 0) return 0;
        int k = bkt_key(y);
        size_t i = bkt[k], e = bkt[k + 1];
        while (i < e && S1[i] < y) ++i;
        return i;
    }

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
};

// ============================================================================
// Exact Minimal Closure Pruning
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
// DAG Analysis: Private Cones + Zero-Cost AC/Plateau Swaps W_free
// ============================================================================
struct DagModel {
    std::vector<u64> vals;
    int k = 0, N = 0;
    FlatMap<int> v2i;
    std::vector<u8> isT;
    std::vector<int> da, db;
    std::vector<char> dop;
    std::vector<int> topo;
    std::vector<std::vector<int>> users;
    std::vector<std::vector<int>> priv_cone; // removable private intermediates of x

    void build(const Puzzle& P, const Program& prog) {
        vals.clear();
        v2i.init(P.starts.size() + prog.size() + 32);
        for (u64 s : P.starts) {
            bool cr = false; int id = (int)vals.size();
            v2i.get_or_create(s, id, cr);
            if (cr) vals.push_back(s);
        }
        k = (int)vals.size();
        da.assign(k, -1); db.assign(k, -1); dop.assign(k, 0); topo.clear();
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
                dop.push_back(ins.op);
                topo.push_back(id);
            }
        }
        N = (int)vals.size();
        isT.assign(N, 0);
        for (u64 t : P.targets) {
            if (int* idp = v2i.find(t)) isT[*idp] = 1;
        }
        users.assign(N, {});
        for (int x : topo) {
            users[da[x]].push_back(x);
            if (db[x] != da[x]) users[db[x]].push_back(x);
        }
        priv_cone.assign(N, {});
        for (int x : topo) {
            auto& cone = priv_cone[x];
            cone.clear();
            std::vector<int> rem(N, 0);
            for (int i = 0; i < N; ++i) rem[i] = (int)users[i].size();
            std::vector<int> q;
            auto dec = [&](int u) {
                if (u < k || isT[u]) return;
                if (--rem[u] == 0) { cone.push_back(u); q.push_back(u); }
            };
            dec(da[x]); if (db[x] != da[x]) dec(db[x]);
            for (size_t qi = 0; qi < q.size(); ++qi) {
                dec(da[q[qi]]);
                if (db[q[qi]] != da[q[qi]]) dec(db[q[qi]]);
            }
        }
    }

    // Collect all zero-cost AC / 1-for-1 plateau swaps (w_free, drop_u) inside surviving base B!
    // If u is non-target, non-start, users[u].size() == 1 (sole consumer z in B, both u,z in B),
    // any AC-reassociated alternative w != u for z = (a op1 b) op2 c is a FREE swap!
    void collect_free_swaps(const std::vector<u8>& blocked, u64 L,
                            std::vector<FastPool::FreeSwap>& out) const {
        out.clear();
        FlatSet seen;
        seen.init(512);
        for (int z : topo) {
            if (blocked[z]) continue;
            for (int side = 0; side < 2; ++side) {
                int u = (side == 0) ? da[z] : db[z];
                int c = (side == 0) ? db[z] : da[z];
                if (u < k || isT[u] || blocked[u] || users[u].size() != 1) continue;
                int a = da[u], b = db[u];
                if (blocked[a] || blocked[b] || blocked[c]) continue;
                u64 va = vals[a], vb = vals[b], vc = vals[c], vz = vals[z], vu = vals[u];
                char op1 = dop[u], op2 = dop[z];
                auto try_w = [&](u64 w) {
                    if (w == 0 || w > L || w == vu || v2i.find(w)) return;
                    // Verify z can be formed from w and one of {va, vb} in 1 op!
                    bool ok = false;
                    for (u64 partner : {va, vb}) {
                        if (w + partner == vz || (w > partner && w - partner == vz) || (partner > w && partner - w == vz)) ok = true;
                        if ((u128)w * partner == vz || (partner > 0 && w % partner == 0 && w / partner == vz) || (w > 0 && partner % w == 0 && partner / w == vz)) ok = true;
                    }
                    if (ok && seen.insert(w)) {
                        out.push_back({w, vu});
                    }
                };
                if ((op1 == '+' || op1 == '-') && (op2 == '+' || op2 == '-')) {
                    if (va <= L - vc) try_w(va + vc);
                    if (va != vc) try_w(va > vc ? va - vc : vc - va);
                    if (vb <= L - vc) try_w(vb + vc);
                    if (vb != vc) try_w(vb > vc ? vb - vc : vc - vb);
                }
                if ((op1 == '*' || op1 == '/') && (op2 == '*' || op2 == '/')) {
                    if ((u128)va * vc <= L) try_w(va * vc);
                    if (vc > 1 && va % vc == 0) try_w(va / vc);
                    if (va > 1 && vc % va == 0) try_w(vc / va);
                    if ((u128)vb * vc <= L) try_w(vb * vc);
                    if (vc > 1 && vb % vc == 0) try_w(vb / vc);
                    if (vb > 1 && vc % vb == 0) try_w(vc / vb);
                }
            }
        }
    }
};

// ============================================================================
// Multi-Stage Residual-Reduction Beam Engine!
// Solves: Given target T and budget max_new (= c_priv - 1) new intermediates:
//   Can we build T using:
//     - Direct 1-product: T = A*B +- R (A, B in P U S1, R in P U V1 U V2)
//     - Anchor-Shift + Product: T = X +- (A*B) +- R  (X in large P, or X = X1 +- X2 in V1!)
//     - 2-Product Residual Compression: T = (A*B) +- (C*D) +- R  (beam depth 2!)
//     - Exact-Division + Product: T = (A*B +- R) / d  (for d in P with T*d <= L!)
//     - Zero-Cost AC-Swap Augmentation: any intermediate can use w_free in W_free (cost 0!)
// ============================================================================
struct ResidualSolution {
    std::vector<u64> add_vals; // new intermediates to add (NOT including T)
    u64 drop_free = 0;         // optional deg=1 value dropped for zero-cost AC swap!
};

// Fast check if value R can be finished in <= rem_budget new intermediates (NOT counting R itself as already paid unless R != root)
// Wait: here we ask: can we synthesize R using <= rem_budget NEW intermediates (INCLUDING R itself if R not in P)?
// Returns true and appends new helpers (including R if R not in P) into out_add!
static bool finish_residual_fast(const FastPool& pool, u64 R, int rem_budget,
                                 std::vector<u64>& out_add, u64& out_drop_free,
                                 int v2_cap = 96) {
    if (R == 0 || R > pool.L) return false;
    if (pool.has_P(R)) return true; // 0 ops!
    if (const u64* dp = pool.free_to_drop.find(R)) {
        out_add.push_back(R);
        out_drop_free = *dp;
        return true; // 0 net ops!
    }
    if (rem_budget <= 0) return false;
    if (pool.has_V1(R)) { out_add.push_back(R); return true; } // 1 op!
    if (rem_budget <= 1) return false;

    // Cost 2: R in V2(P) (i.e. R = w op p with w in V1(P), p in P)
    if (u64 wit = pool.find_v2_wit(R)) {
        out_add.push_back(wit);
        out_add.push_back(R);
        return true;
    }
    // Cost 2: R = w_free op p (1 op net because w_free drops drop_val!)
    if (out_drop_free == 0 && !pool.free_swaps.empty()) {
        DivMagic dmR = make_magic(R);
        for (const auto& fs : pool.free_swaps) {
            DivMagic dmW = make_magic(fs.w_val);
            bool hit = false;
            inv_ops_w(R, fs.w_val, pool.L, dmR, dmW, [&](u64 p) {
                if (!hit && pool.has_P(p)) hit = true;
            });
            if (hit) {
                out_add.push_back(fs.w_val);
                out_add.push_back(R);
                out_drop_free = fs.drop_val;
                return true;
            }
        }
    }
    if (rem_budget <= 2) return false;

    const u64 L = pool.L;
    const size_t np = pool.P.size();
    const auto& S = pool.S1;
    const size_t ns = S.size();

    // Cost 3: R = A * B +- r (A in P, B in S1, r in P) OR SPLIT(1,1) near R!
    {
        size_t pos = pool.lb(R);
        for (size_t j = (pos > 16 ? pos - 16 : 0); j < std::min(ns, pos + 16); ++j) {
            u64 u = S[j];
            if (u == R) continue;
            u64 r = (u > R) ? (u - R) : (R - u);
            if (pool.has_P_or_V1(r)) {
                int need = 1 + (!pool.has_P(u)) + (!pool.has_P(r));
                if (need <= rem_budget) {
                    if (!pool.has_P(u)) out_add.push_back(u);
                    if (!pool.has_P(r) && r != u) out_add.push_back(r);
                    out_add.push_back(R);
                    return true;
                }
            }
        }
    }

    // Cost 3..4: Near-product R = A * B +- r2 (A in P, B in S1)
    struct NC { u64 r2, prod, A, B; u8 base; };
    std::vector<NC> q_v2;
    q_v2.reserve(512);

    for (size_t i = 0; i < np; ++i) {
        u64 A = pool.P[i];
        if (A < 2) continue;
        u64 q = R / A;
        if (q < 2) continue;
        u64 limA = pool.Plim[i];
        size_t j = pool.lb(q);
        for (size_t k = (j > 4 ? j - 4 : 0); k < std::min(ns, j + 5); ++k) {
            u64 B = S[k];
            if (B < 2 || B > limA) continue;
            u64 prod = A * B;
            u8 cb = pool.has_P(B) ? 0 : 1;
            if (prod == R) {
                if (cb + 1 <= rem_budget) {
                    if (cb) out_add.push_back(B);
                    out_add.push_back(R);
                    return true;
                }
                continue;
            }
            u64 r2 = (prod > R) ? (prod - R) : (R - prod);
            u8 base = cb + (pool.has_P(prod) ? 0 : 1);
            if (pool.has_P(r2) || r2 == B) {
                if (base + 1 <= rem_budget) {
                    if (cb) out_add.push_back(B);
                    if (!pool.has_P(prod)) out_add.push_back(prod);
                    out_add.push_back(R);
                    return true;
                }
            } else if (base + 2 <= rem_budget && pool.has_V1(r2)) {
                if (cb) out_add.push_back(B);
                if (!pool.has_P(prod)) out_add.push_back(prod);
                out_add.push_back(r2);
                out_add.push_back(R);
                return true;
            } else if (base + 3 <= rem_budget) {
                q_v2.push_back({r2, prod, A, B, base});
            }
        }
    }

    // Cost 4..5: Two-pointer S1 x S1 scan R = A * B +- r2!
    if (rem_budget >= 4 && ns >= 32) {
        u64 sqR = (u64)std::sqrt((long double)R) + 2;
        size_t i_lo = pool.lb(2);
        size_t i_hi = std::min(pool.lb(sqR), ns);
        if (i_lo < i_hi) {
            size_t j = std::min(pool.lb(R / S[i_lo] + 1), ns - 1);
            u64 r_thr = (R >> 13) + 1000000ULL;
            if (i_hi - i_lo > 2000) {
                double est = 40.0 * (double)R / ((double)(i_hi - i_lo) * (double)ns / 20.0);
                if (est < (double)r_thr) r_thr = (u64)std::max(1e6, est * 8.0);
            }
            for (size_t i = i_lo; i < i_hi; ++i) {
                u64 A = S[i];
                u64 q = R / A;
                while (j > 0 && S[j] > q) --j;
                u64 limA = L / A;
                auto chk = [&](u64 B) -> bool {
                    if (B < 2 || B > limA) return false;
                    u64 prod = A * B;
                    u8 ca = pool.has_P(A) ? 0 : 1;
                    u8 cb = (B == A || pool.has_P(B)) ? 0 : 1;
                    if (prod == R) {
                        if (ca + cb + 1 <= rem_budget) {
                            if (ca) out_add.push_back(A);
                            if (cb) out_add.push_back(B);
                            out_add.push_back(R);
                            return true;
                        }
                        return false;
                    }
                    u64 r2 = (prod > R) ? (prod - R) : (R - prod);
                    u8 base = ca + cb + 1;
                    if (pool.has_P(r2) || r2 == A || r2 == B) {
                        if (base + 1 <= rem_budget) {
                            if (ca) out_add.push_back(A);
                            if (cb) out_add.push_back(B);
                            out_add.push_back(prod);
                            out_add.push_back(R);
                            return true;
                        }
                    } else if (base + 2 <= rem_budget && pool.has_V1(r2)) {
                        if (ca) out_add.push_back(A);
                        if (cb) out_add.push_back(B);
                        out_add.push_back(prod);
                        out_add.push_back(r2);
                        out_add.push_back(R);
                        return true;
                    } else if (r2 < r_thr && base + 3 <= rem_budget) {
                        q_v2.push_back({r2, prod, A, B, base});
                    }
                    return false;
                };
                if (S[j] <= q && chk(S[j])) return true;
                if (j + 1 < ns && chk(S[j + 1])) return true;
                if (j > 0 && chk(S[j - 1])) return true;
                if (j + 2 < ns && chk(S[j + 2])) return true;
            }
        }
    }

    if (!q_v2.empty()) {
        size_t keep = std::min<size_t>(q_v2.size(), (size_t)v2_cap);
        if (q_v2.size() > keep) {
            std::nth_element(q_v2.begin(), q_v2.begin() + keep, q_v2.end(),
                             [](const NC& x, const NC& y) { return x.r2 < y.r2; });
            q_v2.resize(keep);
        }
        std::sort(q_v2.begin(), q_v2.end(), [](const NC& x, const NC& y) { return x.r2 < y.r2; });
        for (const auto& nc : q_v2) {
            if (nc.base + 3 > rem_budget) continue;
            if (u64 wit = pool.find_v2_wit(nc.r2)) {
                if (!pool.has_P(nc.A)) out_add.push_back(nc.A);
                if (!pool.has_P(nc.B) && nc.B != nc.A) out_add.push_back(nc.B);
                if (!pool.has_P(nc.prod)) out_add.push_back(nc.prod);
                out_add.push_back(wit);
                out_add.push_back(nc.r2);
                out_add.push_back(R);
                return true;
            }
        }
    }
    return false;
}

// ============================================================================
// Master Single-Root Multi-Stage Residual Compressor (with Anchor Shifts & W_free!)
// Beats c_priv by finding a derivation of T using <= c_priv - 1 new intermediates!
// ============================================================================
static bool compress_root_residual(const FastPool& pool, u64 T, int c_priv, ResidualSolution& sol_out,
                                   int& hit_kind) {
    // We want strictly fewer than c_priv NEW intermediates (T itself is already required!).
    int max_new = c_priv - 1;
    if (max_new < 1) return false;
    const u64 L = pool.L;
    const size_t np = pool.P.size();
    const auto& S = pool.S1;
    const size_t ns = S.size();

    // --- STAGE 1: Direct finish on T (0 anchor shift, includes S1*S1 +- V2 up to max_new!) ---
    // Note: finish_residual_fast counts T itself (+1), so budget = max_new + 1!
    {
        std::vector<u64> add;
        u64 drop = 0;
        if (finish_residual_fast(pool, T, max_new + 1, add, drop, 220)) {
            sol_out.add_vals = std::move(add);
            sol_out.drop_free = drop;
            hit_kind = 1; // Direct near-product / S1*S1 +- V2
            return true;
        }
    }

    // --- STAGE 2: Anchor-Shift T = X +- R  (X in P, especially large X close to T!) ---
    // Cost of X is 0! And R becomes the residual we finish in <= max_new ops (including R)!
    if (max_new >= 2) {
        // Collect all candidates R = |T - X| and R = T + X <= L, sorted by SMALLEST R first!
        // Smaller R = dramatically fewer bits = dramatically cheaper finish!
        std::vector<u64> shifted;
        shifted.reserve(np * 2);
        for (u64 X : pool.P) {
            if (X != T) shifted.push_back(X > T ? X - T : T - X);
            if (T <= L - X) shifted.push_back(T + X);
        }
        std::sort(shifted.begin(), shifted.end());
        shifted.erase(std::unique(shifted.begin(), shifted.end()), shifted.end());
        // Try the top 28 SMALLEST residuals R = |T +- X|!
        size_t lim_sh = std::min<size_t>(shifted.size(), 28);
        for (size_t i = 0; i < lim_sh; ++i) {
            u64 R = shifted[i];
            std::vector<u64> add;
            u64 drop = 0;
            if (finish_residual_fast(pool, R, max_new, add, drop, 80)) {
                sol_out.add_vals = std::move(add);
                sol_out.drop_free = drop;
                hit_kind = 2; // Anchor-Shift X +- (A*B +- r)
                return true;
            }
        }
    }

    // --- STAGE 3: Double-Anchor / S1-Shift T = U +- R  (U in S1 = X +- Y or A * B!) ---
    // U costs 1 op (if U in V1(P)), and R is finished in <= max_new - 1 ops (including R)!
    // Look at scored_0258: U = X - Y (1 op!), R = |T - (X - Y)| is much smaller, finished in 4-5 ops!
    if (max_new >= 3 && ns >= 16) {
        // Pick the 48 closest U in S1 to T (both below and above T)!
        size_t pos = pool.lb(T);
        std::vector<std::pair<u64, u64>> near_u; // (R, U)
        size_t lo = (pos > 32 ? pos - 32 : 0);
        size_t hi = std::min(ns, pos + 32);
        for (size_t j = lo; j < hi; ++j) {
            u64 U = S[j];
            if (U == T || pool.has_P(U)) continue;
            u64 R = (U > T) ? (U - T) : (T - U);
            near_u.push_back({R, U});
        }
        // ALSO add top closest X +- Y specifically among the largest 40 elements of P!
        std::vector<u64> bigP = pool.P;
        std::sort(bigP.rbegin(), bigP.rend());
        if (bigP.size() > 45) bigP.resize(45);
        for (size_t i = 0; i < bigP.size(); ++i) {
            for (size_t j = i + 1; j < bigP.size(); ++j) {
                u64 a = bigP[i], b = bigP[j];
                u64 d = a - b;
                if (d != T && !pool.has_P(d)) near_u.push_back({d > T ? d - T : T - d, d});
                if (a <= L - b) {
                    u64 s = a + b;
                    if (s != T && !pool.has_P(s)) near_u.push_back({s > T ? s - T : T - s, s});
                }
            }
        }
        std::sort(near_u.begin(), near_u.end());
        near_u.erase(std::unique(near_u.begin(), near_u.end(), [](auto& x, auto& y){ return x.second == y.second; }), near_u.end());

        size_t lim_u = std::min<size_t>(near_u.size(), 36);
        for (size_t i = 0; i < lim_u; ++i) {
            u64 R = near_u[i].first;
            u64 U = near_u[i].second;
            std::vector<u64> add;
            u64 drop = 0;
            if (finish_residual_fast(pool, R, max_new - 1, add, drop, 64)) {
                add.push_back(U);
                sol_out.add_vals = std::move(add);
                sol_out.drop_free = drop;
                hit_kind = 3; // Double-Anchor / 2-Product Beam (U +- (A*B +- r))!
                return true;
            }
        }
    }

    // --- STAGE 4: Exact-Division Scaling T = R / d  (R = T * d <= L for d in P!) ---
    if (max_new >= 2) {
        for (size_t i = 0; i < np; ++i) {
            u64 d = pool.P[i];
            if (d < 2 || T > pool.Plim[i]) continue;
            u64 Td = T * d;
            std::vector<u64> add;
            u64 drop = 0;
            if (finish_residual_fast(pool, Td, max_new, add, drop, 48)) {
                sol_out.add_vals = std::move(add);
                sol_out.drop_free = drop;
                hit_kind = 4; // Exact-Division Scaled!
                return true;
            }
        }
    }

    // --- STAGE 5: Zero-Cost AC-Swap Pool Expansion! ---
    // If max_new >= 3 and we have free swaps W_free, test top-20 free swaps added DIRECTLY to P
    // (dropping their owner u, so net cost = 0!), checking if T now finishes in <= max_new!
    if (max_new >= 3 && !pool.free_swaps.empty()) {
        // Quick scan: check if any w_free combines with A in P to make B = w_free op A where A2 * B is near T!
        // Even better: check top 12 free swaps by bit-length (15-35 bits are most useful for products!)
        std::vector<FastPool::FreeSwap> cands = pool.free_swaps;
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
            int ba = 64 - __builtin_clzll(a.w_val);
            int bb = 64 - __builtin_clzll(b.w_val);
            return std::abs(ba - 24) < std::abs(bb - 24);
        });
        size_t lim_f = std::min<size_t>(cands.size(), 10);
        for (size_t fi = 0; fi < lim_f; ++fi) {
            u64 wf = cands[fi].w_val;
            u64 drop_u = cands[fi].drop_val;
            // Generate new V1 values involving wf: nw = wf op p (p in P \ {drop_u})
            DivMagic dmW = make_magic(wf);
            std::vector<u64> nw_list;
            nw_list.reserve(np * 3);
            for (size_t i = 0; i < np; ++i) {
                u64 p = pool.P[i];
                if (p == drop_u) continue;
                inv_ops_fast(wf, p, L, dmW, pool.Pmag[i], pool.Plim[i], [&](u64 nw) {
                    if (nw > 1 && !pool.has_P(nw)) nw_list.push_back(nw);
                });
            }
            // Check if any nw * A (A in P) is within P U V1 of T (or T +- X)!
            for (u64 nw : nw_list) {
                u64 lim_nw = L / nw;
                for (size_t i = 0; i < np; ++i) {
                    u64 A = pool.P[i];
                    if (A < 2 || A > lim_nw || A == drop_u) continue;
                    u64 prod = A * nw;
                    if (prod == T && max_new >= 2) {
                        sol_out.add_vals = {wf, nw};
                        sol_out.drop_free = drop_u;
                        hit_kind = 5;
                        return true;
                    }
                    u64 R = (prod > T) ? (prod - T) : (T - prod);
                    if (pool.has_P(R) && max_new >= 2) {
                        sol_out.add_vals = {wf, nw, prod};
                        sol_out.drop_free = drop_u;
                        hit_kind = 5;
                        return true;
                    }
                    if (max_new >= 3 && pool.has_V1(R)) {
                        sol_out.add_vals = {wf, nw, prod, R};
                        sol_out.drop_free = drop_u;
                        hit_kind = 5;
                        return true;
                    }
                }
            }
        }
    }

    return false;
}

int main(int argc, char** argv) {
    std::string puzzles_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv";
    std::string in_path      = "D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\zikuanqi-santa\\submission.csv";
    std::string out_path     = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_egraph_steiner\\submission_beam_test.csv";

    int num_threads = 3;
    int max_puzzles = 100;
    std::vector<std::string> filter_ids;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) num_threads = std::min(3, std::stoi(argv[++i]));
        else if (a == "--max" && i + 1 < argc) max_puzzles = std::stoi(argv[++i]);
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

    std::vector<int> work;
    if (filter_ids.empty()) {
        for (int i = 0; i < std::min<int>((int)puzzles.size(), max_puzzles); ++i) work.push_back(i);
    } else {
        std::unordered_set<std::string> fs(filter_ids.begin(), filter_ids.end());
        for (int i = 0; i < (int)puzzles.size(); ++i) if (fs.count(puzzles[i].id)) work.push_back(i);
    }

    std::cout << "E-Graph Residual-Beam + Anchor-Shift + W_free: " << work.size()
              << " puzzles, threads=" << num_threads << "\n" << std::flush;

    std::atomic<int> next_i{0}, done{0}, tot_saved{0}, vset_hits{0}, sched_fails{0};
    std::atomic<int> by_kind[6] = {};
    std::mutex io_mtx;

    auto worker = [&](int tid) {
        Rng rng(0x77119922aa33cc55ULL ^ ((u64)(tid + 1) * 0x9e3779b97f4a7c15ULL));
        while (true) {
            int wi = next_i.fetch_add(1);
            if (wi >= (int)work.size()) break;
            const Puzzle& P = puzzles[work[wi]];
            Program cur = subs.at(P.id);
            int orig_len = (int)cur.size();

            for (int rnd = 0; rnd < 8; ++rnd) {
                DagModel dag;
                dag.build(P, cur);
                // Collect roots with priv_cone >= 2, sorted largest first!
                std::vector<int> roots;
                for (int x : dag.topo) if (dag.priv_cone[x].size() >= 2) roots.push_back(x);
                std::sort(roots.begin(), roots.end(), [&](int a, int b) {
                    return dag.priv_cone[a].size() > dag.priv_cone[b].size();
                });

                bool improved = false;
                FastPool pool;
                for (int r : roots) {
                    int c_priv = (int)dag.priv_cone[r].size();
                    std::vector<u8> blocked(dag.N, 0);
                    blocked[r] = 1;
                    for (int u : dag.priv_cone[r]) blocked[u] = 1;
                    for (int x : dag.topo) if (blocked[dag.da[x]] || blocked[dag.db[x]]) blocked[x] = 1;

                    std::vector<u64> base_vals;
                    for (int i = 0; i < dag.N; ++i) if (!blocked[i]) base_vals.push_back(dag.vals[i]);
                    pool.build(base_vals, P.limit);
                    dag.collect_free_swaps(blocked, P.limit, pool.free_swaps);
                    pool.free_to_drop.init(pool.free_swaps.size() + 16);
                    for (const auto& fs : pool.free_swaps) {
                        bool cr = false;
                        pool.free_to_drop.get_or_create(fs.w_val, fs.drop_val, cr);
                    }

                    ResidualSolution sol;
                    int kind = 0;
                    if (compress_root_residual(pool, dag.vals[r], c_priv, sol, kind)) {
                        // Build candidate value set: drop priv_cone[r] (and drop_free if set), add sol.add_vals!
                        std::vector<u8> skip(dag.N, 0);
                        for (int u : dag.priv_cone[r]) skip[u] = 1;
                        if (sol.drop_free) {
                            if (int* dp = dag.v2i.find(sol.drop_free)) skip[*dp] = 1;
                        }
                        std::vector<u64> cand;
                        for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) cand.push_back(dag.vals[i]);
                        for (u64 v : sol.add_vals) {
                            bool is_s = false;
                            for (u64 s : P.starts) if (s == v) { is_s = true; break; }
                            if (!is_s) cand.push_back(v);
                        }
                        std::vector<u64> minimal;
                        if (prune_minimal(P, cand, minimal, rng, 6) && minimal.size() < cur.size()) {
                            vset_hits++;
                            DagScheduler sched(P);
                            Program out;
                            if (sched.build_from_values(minimal) && sched.schedule(out, rng, 18, 120000)) {
                                if (out.size() < cur.size() && verify_program(P, out)) {
                                    int g = (int)cur.size() - (int)out.size();
                                    cur = std::move(out);
                                    by_kind[kind] += g;
                                    tot_saved += g;
                                    improved = true;
                                    break;
                                }
                            } else {
                                sched_fails++;
                            }
                        }
                    }
                }
                if (!improved) break;
            }

            int d = ++done;
            int gain = orig_len - (int)cur.size();
            std::lock_guard<std::mutex> lk(io_mtx);
            if (gain > 0) {
                subs[P.id] = cur;
                std::cout << "  [HIT!] " << P.id << ": " << orig_len << " -> " << cur.size()
                          << " (save=" << gain << ") | tot_saved=" << tot_saved.load()
                          << " vset_hits=" << vset_hits.load() << " sched_fails=" << sched_fails.load() << "\n" << std::flush;
            }
            if (d % 25 == 0 || d == (int)work.size()) {
                double el = std::chrono::duration<double>(Clock::now() - t0).count();
                std::cout << "[" << d << "/" << work.size() << " " << std::fixed << std::setprecision(1) << el << "s]"
                          << " saved=" << tot_saved.load() << " vset_hits=" << vset_hits.load()
                          << " sched_fails=" << sched_fails.load()
                          << " kinds(1..5)=[" << by_kind[1] << "," << by_kind[2] << "," << by_kind[3]
                          << "," << by_kind[4] << "," << by_kind[5] << "]\n" << std::flush;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < num_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    int final_score = 0;
    for (const auto& p : puzzles) final_score += (int)subs[p.id].size();
    std::cout << "\n=== DONE: score=" << final_score << " saved=" << tot_saved.load()
              << " vset_hits=" << vset_hits.load() << " sched_fails=" << sched_fails.load() << " ===\n";
    write_submission_csv(out_path, puzzles, subs);
    return 0;
}
