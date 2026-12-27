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
// FastPool with L1 Bloom + Bucketed Sorted S1(P) + Zero-Cost E-Graph Swaps W_free
// ============================================================================
struct FastPool {
    static constexpr size_t L1_WORDS = 8192; // 64 KB = 524,288 bits
    static constexpr u32 L1_MASK = (u32)(L1_WORDS * 64 - 1);
    u64 l1[L1_WORDS];

    u64 L = 0;
    std::vector<u64> P;        // surviving base values B
    std::vector<DivMagic> Pmag;
    std::vector<u64> Plim;
    std::vector<double> Pinv;  // 1.0 / (double)P[i] for fast approximate division!
    FlatSet inP;

    std::vector<u64> S1;       // sorted unique values in P U V1(P)
    FlatSet inV1;              // exact membership for V1(P) \ P

    struct FreeSwap { u64 w_val; u64 drop_val; };
    std::vector<FreeSwap> free_swaps;
    FlatMap<u64> free_to_drop; // w_val -> drop_val (cost 0!)

    // Optional V1 entries built using 1 free swap w_free op p: maps val -> (w_free, drop_val)
    FlatMap<FreeSwap> v1_free;
    u64 l1_free[L1_WORDS];

    static constexpr int MB = 8;
    std::vector<u32> bkt;
    static inline int bkt_key(u64 x) {
        double d = (double)x;
        u64 bits;
        std::memcpy(&bits, &d, 8);
        return (int)((bits >> (52 - MB)) - (1023ULL << MB));
    }

    inline void l1_add_arr(u64* arr, u64 v) {
        u64 h = v * 0x9E3779B97F4A7C15ULL;
        u32 p1 = (u32)((h >> 24) & L1_MASK);
        u32 p2 = (u32)((h >> 45) & L1_MASK);
        arr[p1 >> 6] |= 1ULL << (p1 & 63);
        arr[p2 >> 6] |= 1ULL << (p2 & 63);
    }
    inline bool l1_may_arr(const u64* arr, u64 v) const {
        u64 h = v * 0x9E3779B97F4A7C15ULL;
        u32 p1 = (u32)((h >> 24) & L1_MASK);
        u32 p2 = (u32)((h >> 45) & L1_MASK);
        return (((arr[p1 >> 6] >> (p1 & 63)) & (arr[p2 >> 6] >> (p2 & 63))) & 1ULL) != 0;
    }

    inline bool has_P(u64 v) const { return inP.has(v); }
    inline bool has_V1(u64 v) const { return l1_may_arr(l1, v) && inV1.has(v); }
    inline bool has_P_or_V1(u64 v) const { return inP.has(v) || (l1_may_arr(l1, v) && inV1.has(v)); }
    inline const FreeSwap* find_V1_free(u64 v) const {
        if (!l1_may_arr(l1_free, v)) return nullptr;
        return v1_free.find(v);
    }

    void build(const std::vector<u64>& base_vals, u64 limit) {
        L = limit;
        P.clear(); Pmag.clear(); Plim.clear(); Pinv.clear();
        inP.init(base_vals.size() + 64);
        inV1.init((size_t)base_vals.size() * base_vals.size() * 2 + 1024);
        std::memset(l1, 0, sizeof(l1));
        std::memset(l1_free, 0, sizeof(l1_free));
        S1.clear();
        S1.reserve((size_t)base_vals.size() * base_vals.size() * 2 + 1024);

        for (u64 v : base_vals) {
            if (v == 0 || v > L) continue;
            if (inP.insert(v)) {
                P.push_back(v);
                Pmag.push_back(make_magic(v));
                Plim.push_back(L / v);
                Pinv.push_back(1.0 / (double)v);
                S1.push_back(v);
            }
        }
        int n = (int)P.size();
        for (int i = 0; i < n; ++i) {
            u64 a = P[i];
            for (int j = 0; j <= i; ++j) {
                inv_ops_fast(a, P[j], L, Pmag[i], Pmag[j], Plim[j], [&](u64 r) {
                    if (!inP.has(r) && inV1.insert(r)) {
                        l1_add_arr(l1, r);
                        S1.push_back(r);
                    }
                });
            }
        }
        if (!inP.has(1) && !P.empty() && inV1.insert(1)) {
            l1_add_arr(l1, 1);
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

    // Build zero-cost AC-swap extended 1-step map: v1_free = {w_free op p : w_free in W_free, p in P \ {drop_u}}
    void build_free_ext(const std::vector<FreeSwap>& swaps) {
        free_swaps = swaps;
        free_to_drop.init(swaps.size() + 16);
        for (const auto& fs : swaps) {
            bool cr = false;
            free_to_drop.get_or_create(fs.w_val, fs.drop_val, cr);
        }
        std::memset(l1_free, 0, sizeof(l1_free));
        // Cap swaps to at most 80 diverse swaps to keep build < 1ms
        size_t lim = std::min<size_t>(swaps.size(), 80);
        v1_free.init(lim * P.size() * 2 + 256);
        for (size_t si = 0; si < lim; ++si) {
            u64 wf = swaps[si].w_val;
            u64 du = swaps[si].drop_val;
            DivMagic dmW = make_magic(wf);
            for (size_t i = 0; i < P.size(); ++i) {
                u64 p = P[i];
                if (p == du) continue;
                inv_ops_fast(wf, p, L, dmW, Pmag[i], Plim[i], [&](u64 r) {
                    if (has_P_or_V1(r)) return;
                    bool cr = false;
                    v1_free.get_or_create(r, {wf, du}, cr);
                    if (cr) l1_add_arr(l1_free, r);
                });
            }
        }
    }

    inline size_t lb(u64 y) const {
        if (y == 0) return 0;
        int k = bkt_key(y);
        size_t i = bkt[k], e = bkt[k + 1];
        while (i < e && S1[i] < y) ++i;
        return i;
    }

    // Fast exact V2(P) check: returns witness w in V1(P) if v = w op p (p in P), else 0
    inline u64 find_v2_wit(u64 v) const {
        if (v == 0 || v > L) return 0;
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
// DAG Model: Private Cones + Zero-Cost E-Graph AC Swaps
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
    std::vector<std::vector<int>> priv_cone;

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
        for (u64 t : P.targets) if (int* idp = v2i.find(t)) isT[*idp] = 1;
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
                    bool ok = false;
                    for (u64 partner : {va, vb}) {
                        if (w + partner == vz || (w > partner && w - partner == vz) || (partner > w && partner - w == vz)) ok = true;
                        if ((u128)w * partner == vz || (partner > 0 && w % partner == 0 && w / partner == vz) || (w > 0 && partner % w == 0 && partner / w == vz)) ok = true;
                    }
                    if (ok && seen.insert(w)) out.push_back({w, vu});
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
// WEAPONS 1..5: Exact Quotient-Remainder + 2-Product + S1*S1 +- V2 + AC-Swap Sniper!
// ============================================================================
struct CandidateMove {
    std::vector<u64> add_vals; // new intermediates (NOT including T)
    u64 drop_free = 0;         // optional deg=1 value dropped at 0 cost
    int weapon = 0;
};

// Fast approximate division q = D / A (100% exact for all 60-bit D, A via 1-step correction!)
static inline u64 fast_div(u64 D, u64 A, double invA) {
    u64 q = (u64)((double)D * invA);
    u128 prod = (u128)q * A;
    if (prod > D) {
        u64 diff = (u64)(prod - D);
        q -= (diff + A - 1) / A;
    } else {
        u64 rem = (u64)(D - prod);
        if (rem >= A) q += rem / A;
    }
    return q;
}

static bool search_root_weapons(const FastPool& pool, u64 T, int c_priv,
                                std::vector<CandidateMove>& out_moves, int max_moves = 8) {
    int max_new = c_priv - 1; // strictly fewer new intermediates than c_priv!
    if (max_new < 1) return false;
    out_moves.clear();

    const u64 L = pool.L;
    const size_t np = pool.P.size();
    const auto& S = pool.S1;
    const size_t ns = S.size();

    auto emit = [&](std::initializer_list<u64> vals, u64 drop_free, int weapon) {
        if ((int)out_moves.size() >= max_moves) return;
        std::vector<u64> clean;
        clean.reserve(8);
        for (u64 v : vals) {
            if (v == 0 || v > L || v == T || pool.has_P(v)) continue;
            if (std::find(clean.begin(), clean.end(), v) == clean.end()) clean.push_back(v);
        }
        int net_cost = (int)clean.size() - (drop_free ? 1 : 0);
        if (net_cost <= max_new) {
            out_moves.push_back({std::move(clean), drop_free, weapon});
        }
    };

    // ========================================================================
    // WEAPON 1: EXHAUSTIVE T = X +- (A * B) +- R  for ALL X in P, ALL A in P!
    //   Exact quotient-remainder B in {q-1, q, q+1, q+2} where q = |T +- X| / A!
    //   Covers scored_0179 (186->185) in < 1 ms! Also checks W_free on B & R!
    // ========================================================================
    if (max_new >= 2) {
        // Also test X = 0 (direct T = A * B +- R, saves 1 op since no X+-R needed!)
        // First loop: X = 0 (no shift) + ALL X in P!
        for (int xi = -1; xi < (int)np && (int)out_moves.size() < max_moves; ++xi) {
            u64 X = (xi < 0) ? 0ULL : pool.P[xi];
            u64 Ds[2];
            int nD = 0;
            if (xi < 0) {
                Ds[nD++] = T;
            } else {
                if (X != T) Ds[nD++] = (T > X) ? (T - X) : (X - T);
                if (T <= L - X) Ds[nD++] = T + X;
            }
            int x_extra = (xi < 0) ? 0 : 1; // if X != 0 and R != 0, we need 1 intermediate (X+-R or prod+-X)!

            for (int di = 0; di < nD && (int)out_moves.size() < max_moves; ++di) {
                u64 D = Ds[di];
                if (D < 4) continue;
                double dD = (double)D;

                for (size_t ai = 0; ai < np; ++ai) {
                    u64 A = pool.P[ai];
                    if (A < 2 || A > D) continue;
                    // Fast q = D / A
                    u64 q = (u64)(dD * pool.Pinv[ai]);
                    // Exact fixup (almost always 0 or 1 iteration since A < 2^60 and double has 53b precision)
                    while ((u128)q * A > D) --q;
                    while ((u128)(q + 1) * A <= D) ++q;

                    u64 limA = pool.Plim[ai];
                    // Check B = q (R = D - A*q) and B = q + 1 (R = A*(q+1) - D)!
                    for (int dq = 0; dq <= 1; ++dq) {
                        u64 B = q + dq;
                        if (B < 2 || B > limA) continue;
                        u64 prod = A * B;
                        u64 R = (dq == 0) ? (D - prod) : (prod - D);

                        // Fast filter: check if B in P, B in V1, or B in W_free/V1_free
                        bool b_in_P = pool.has_P(B);
                        bool b_in_V1 = !b_in_P && pool.has_V1(B);
                        const FastPool::FreeSwap* b_fs = (!b_in_P && !b_in_V1) ? pool.find_V1_free(B) : nullptr;
                        u64 b_wf = 0, b_du = 0;
                        if (!b_in_P && !b_in_V1 && !b_fs) {
                            if (const u64* dp = pool.free_to_drop.find(B)) { b_wf = B; b_du = *dp; }
                        } else if (b_fs) {
                            b_wf = b_fs->w_val; b_du = b_fs->drop_val;
                        }
                        bool b_ok = b_in_P || b_in_V1 || (b_du != 0);

                        if (R == 0) {
                            if (b_in_P) { emit({prod}, 0, 1); }
                            else if (b_in_V1) { emit({B, prod}, 0, 1); }
                            else if (b_du) { emit({b_wf, B, prod}, b_du, 5); }
                            else if (max_new >= 2 + x_extra) {
                                // Check B in V2!
                                if (u64 wit = pool.find_v2_wit(B)) emit({wit, B, prod}, 0, 1);
                            }
                            continue;
                        }

                        // Compute intermediate S_link (connecting X and R or X and prod)
                        // Note: T = +-X +- prod +- R -> we need 1 intermediate linking two of them (if xi >= 0)!
                        u64 link = 0;
                        if (xi >= 0) {
                            // Try X +- R first (smaller & always <= L if X-R or X+R<=L), else prod +- R or prod +- X!
                            // Verify exact relation:
                            // Case di==0 (D = |T - X|):
                            //   if T > X: T = X + D = X + prod + R (if dq==0) or X + prod - R (if dq==1)
                            //   if X > T: T = X - D = X - prod - R (if dq==0) or X - prod + R (if dq==1)
                            // Case di==1 (D = T + X):
                            //   T = D - X = prod + R - X (if dq==0) or prod - R - X (if dq==1)
                            if (di == 0 && T > X) {
                                if (dq == 0) link = (X <= L - R) ? (X + R) : ((prod <= L - R) ? (prod + R) : (X + prod));
                                else link = (X > R) ? (X - R) : ((prod > R) ? (prod - R) : (X + prod));
                            } else if (di == 0 && X > T) {
                                if (dq == 0) link = (X > R) ? (X - R) : (prod + R);
                                else link = (X <= L - R) ? (X + R) : (prod > R ? prod - R : 0);
                            } else { // D = T + X
                                if (dq == 0) link = (R > X) ? (R - X) : ((X > R) ? (X - R) : (prod + R));
                                else link = (X <= L - R) ? (X + R) : (prod > R ? prod - R : 0);
                            }
                            if (link == 0 || link > L) continue;
                        }

                        if (b_ok) {
                            int b_cost = b_in_P ? 0 : (b_fs ? 1 : (b_du ? 0 : 1));
                            int base_c = b_cost + (!pool.has_P(prod)) + (xi >= 0 && !pool.has_P(link) ? 1 : 0);
                            if (base_c > max_new) continue;

                            if (pool.has_P(R) || R == B) {
                                emit({b_wf, B, prod, link}, b_du, b_du ? 5 : 1);
                            } else if (base_c + 1 <= max_new && pool.has_V1(R)) {
                                // Check if X +- R can be done as (X +- r1) +- r2 OR X +- R (same cost: 2 ops!)
                                emit({b_wf, B, prod, R, link}, b_du, b_du ? 5 : 1);
                            } else if (b_du == 0 && base_c + 1 <= max_new) {
                                if (const u64* rdp = pool.free_to_drop.find(R)) {
                                    emit({B, prod, R, link}, *rdp, 5);
                                } else if (const auto* rfs = pool.find_V1_free(R)) {
                                    if (base_c + 1 <= max_new) emit({B, prod, rfs->w_val, R, link}, rfs->drop_val, 5);
                                } else if (base_c + 2 <= max_new) {
                                    // B hit in P/V1 (VERY RARE: ~10 times per root!) -> check R in V2!
                                    if (u64 wit = pool.find_v2_wit(R)) {
                                        emit({B, prod, wit, R, link}, 0, 1);
                                    }
                                }
                            }
                        } else {
                            // B did NOT hit V1; only check B in V2 if R ALREADY hit P or V1 (very rare!)
                            int need_if_v2 = 2 + (!pool.has_P(prod)) + (xi >= 0 ? 1 : 0);
                            if (need_if_v2 <= max_new && pool.has_P(R)) {
                                if (u64 wit = pool.find_v2_wit(B)) {
                                    emit({wit, B, prod, link}, 0, 1);
                                }
                            } else if (need_if_v2 + 1 <= max_new && pool.has_V1(R)) {
                                if (u64 wit = pool.find_v2_wit(B)) {
                                    emit({wit, B, prod, R, link}, 0, 1);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!out_moves.empty()) return true;
    }

    // ========================================================================
    // WEAPON 2: EXHAUSTIVE EXACT-DIVISION QUOTIENT-REMAINDER: T = (A * B +- R) / d
    //           for ALL d in P with T * d <= L, ALL A in P!
    // ========================================================================
    if (max_new >= 3) {
        for (size_t di = 0; di < np && (int)out_moves.size() < max_moves; ++di) {
            u64 d = pool.P[di];
            if (d < 2 || T > pool.Plim[di]) continue;
            u64 Td = T * d;
            double dTd = (double)Td;
            for (size_t ai = 0; ai < np; ++ai) {
                u64 A = pool.P[ai];
                if (A < 2 || A == d || A > Td) continue;
                u64 q = (u64)(dTd * pool.Pinv[ai]);
                while ((u128)q * A > Td) --q;
                while ((u128)(q + 1) * A <= Td) ++q;
                u64 limA = pool.Plim[ai];
                for (int dq = 0; dq <= 1; ++dq) {
                    u64 B = q + dq;
                    if (B < 2 || B > limA) continue;
                    u64 prod = A * B;
                    u64 R = (dq == 0) ? (Td - prod) : (prod - Td);
                    bool bP = pool.has_P(B);
                    bool bV1 = !bP && pool.has_V1(B);
                    if (!bP && !bV1) continue;
                    if (R == 0) {
                        emit({B, Td}, 0, 2);
                    } else if (pool.has_P(R)) {
                        emit({B, prod, Td}, 0, 2);
                    } else if (max_new >= (bP ? 3 : 4) && pool.has_V1(R)) {
                        emit({B, prod, R, Td}, 0, 2);
                    }
                }
            }
        }
        if (!out_moves.empty()) return true;
    }

    // ========================================================================
    // WEAPON 3: 3-SUM / 2-PRODUCT OVER S1: T = u1 +- u2 +- u3 (u1, u2, u3 in S1)
    //           AND T = (A * B) +- u2 +- u3 (A in P, B in S1, u2, u3 in S1)!
    // ========================================================================
    if (max_new >= 4 && ns >= 32) {
        // 3a. T = u1 +- u2 +- u3 (4 helpers: u1, u2, S, u3! Beats c_priv >= 5!)
        // Scan up to 1200 values u1 in S1 around T (and below T), find closest u2 in S1 to |T - u1|, probe u3 in S1!
        size_t posT = pool.lb(T);
        size_t lo1 = (posT > 900 ? posT - 900 : 0);
        size_t hi1 = std::min(ns, posT + 300);
        for (size_t i = lo1; i < hi1 && (int)out_moves.size() < max_moves; ++i) {
            u64 u1 = S[i];
            if (u1 == T) continue;
            u64 D = (u1 > T) ? (u1 - T) : (T - u1);
            int c1 = pool.has_P(u1) ? 0 : 1;
            if (pool.has_P_or_V1(D)) { emit({u1, D}, 0, 3); continue; }
            size_t posD = pool.lb(D);
            size_t lo2 = (posD > 8 ? posD - 8 : 0);
            size_t hi2 = std::min(ns, posD + 8);
            for (size_t j = lo2; j < hi2; ++j) {
                u64 u2 = S[j];
                if (u2 == D || u2 == u1) continue;
                u64 u3 = (u2 > D) ? (u2 - D) : (D - u2);
                int need = c1 + (!pool.has_P(u2)) + 1 + (!pool.has_P(u3));
                if (need <= max_new && pool.has_P_or_V1(u3)) {
                    // Build valid link <= L
                    u64 link = (u1 > T) ? (u2 > D ? u1 - u2 : (u1 <= L - u2 ? u1 + u2 : 0))
                                        : (u2 > D ? (u1 <= L - u2 ? u1 + u2 : 0) : (u1 > u2 ? u1 - u2 : 0));
                    if (link == 0) link = D;
                    if (link <= L) emit({u1, u2, u3, link}, 0, 3);
                }
            }
        }
        if (!out_moves.empty()) return true;

        // 3b. T = (A * B) +- u2 +- u3 (A in P, B in S1, u2, u3 in S1 — 5 helpers, beats c_priv >= 6!)
        if (max_new >= 5) {
            for (size_t ai = 0; ai < np && (int)out_moves.size() < max_moves; ++ai) {
                u64 A = pool.P[ai];
                if (A < 2) continue;
                u64 q = T / A;
                if (q < 2) continue;
                u64 limA = pool.Plim[ai];
                size_t posQ = pool.lb(q);
                size_t loB = (posQ > 4 ? posQ - 4 : 0);
                size_t hiB = std::min(ns, posQ + 5);
                for (size_t bi = loB; bi < hiB; ++bi) {
                    u64 B = S[bi];
                    if (B < 2 || B > limA) continue;
                    u64 prod = A * B;
                    if (prod == T) continue;
                    u64 D = (prod > T) ? (prod - T) : (T - prod);
                    int base = (!pool.has_P(B)) + 1; // B, prod
                    size_t posD = pool.lb(D);
                    size_t lo2 = (posD > 12 ? posD - 12 : 0);
                    size_t hi2 = std::min(ns, posD + 12);
                    for (size_t j = lo2; j < hi2; ++j) {
                        u64 u2 = S[j];
                        if (u2 == D) continue;
                        u64 u3 = (u2 > D) ? (u2 - D) : (D - u2);
                        int need = base + (!pool.has_P(u2)) + 1 + (!pool.has_P(u3));
                        if (need <= max_new && pool.has_P_or_V1(u3)) {
                            emit({B, prod, u2, u3, D}, 0, 3);
                            if ((int)out_moves.size() >= max_moves) break;
                        }
                    }
                }
            }
        }
        if (!out_moves.empty()) return true;
    }

    // ========================================================================
    // WEAPON 4: DEEP S1 x S1 NEAR-PRODUCT WITH LARGE V2 BUDGET (top 2500 R's!)
    //           T = (u1 * u2) +- R (u1, u2 in S1, R in P U V1 U V2)
    // ========================================================================
    if (max_new >= 4 && ns >= 32) {
        struct NC { u64 R, prod, A, B; u8 base; };
        std::vector<NC> q_v2;
        q_v2.reserve(4096);
        u64 sqT = (u64)std::sqrt((long double)T) + 2;
        size_t i_lo = pool.lb(2);
        size_t i_hi = std::min(pool.lb(sqT), ns);
        if (i_lo < i_hi) {
            size_t j = std::min(pool.lb(T / S[i_lo] + 1), ns - 1);
            u64 r_thr = (T >> 11) + 1000000ULL;
            if (i_hi - i_lo > 2000) {
                double est = 200.0 * (double)T / ((double)(i_hi - i_lo) * (double)ns / 20.0);
                if (est < (double)r_thr) r_thr = (u64)std::max(1e6, est * 12.0);
            }
            for (size_t i = i_lo; i < i_hi && (int)out_moves.size() < max_moves; ++i) {
                u64 A = S[i];
                u64 q = T / A;
                while (j > 0 && S[j] > q) --j;
                u64 limA = L / A;
                auto chk = [&](u64 B) {
                    if (B < 2 || B > limA) return;
                    u64 prod = A * B;
                    u8 ca = pool.has_P(A) ? 0 : 1;
                    u8 cb = (B == A || pool.has_P(B)) ? 0 : 1;
                    if (prod == T) { emit({A, B}, 0, 4); return; }
                    u64 R = (prod > T) ? (prod - T) : (T - prod);
                    u8 base = ca + cb + 1;
                    if (pool.has_P(R) || R == A || R == B) {
                        if (base <= max_new) emit({A, B, prod}, 0, 4);
                    } else if (base + 1 <= max_new && pool.has_V1(R)) {
                        emit({A, B, prod, R}, 0, 4);
                    } else if (R < r_thr && base + 2 <= max_new) {
                        q_v2.push_back({R, prod, A, B, base});
                    }
                };
                if (S[j] <= q) chk(S[j]);
                if (j + 1 < ns) chk(S[j + 1]);
                if (j > 0) chk(S[j - 1]);
                if (j + 2 < ns) chk(S[j + 2]);
            }
        }
        if (out_moves.empty() && !q_v2.empty()) {
            size_t keep = std::min<size_t>(q_v2.size(), 2500);
            if (q_v2.size() > keep) {
                std::nth_element(q_v2.begin(), q_v2.begin() + keep, q_v2.end(),
                                 [](const NC& x, const NC& y) { return x.R < y.R; });
                q_v2.resize(keep);
            }
            std::sort(q_v2.begin(), q_v2.end(), [](const NC& x, const NC& y) { return x.R < y.R; });
            for (const auto& nc : q_v2) {
                if ((int)out_moves.size() >= max_moves) break;
                if (nc.base + 2 > max_new) continue;
                if (u64 wit = pool.find_v2_wit(nc.R)) {
                    emit({nc.A, nc.B, nc.prod, wit, nc.R}, 0, 4);
                }
            }
        }
    }

    return !out_moves.empty();
}

int main(int argc, char** argv) {
    std::string puzzles_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv";
    std::string in_path      = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_astra_gpu_sniper\\submission_gpu_sniper.csv";
    std::string zikuan_path  = "D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\zikuanqi-santa\\submission.csv";
    std::string yeshen_path  = "D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\yeshenyue-santa\\data\\best_verified.csv";
    std::string out_path     = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_egraph_steiner\\submission_egraph_v2.csv";

    int num_threads = 3;
    int max_puzzles = 1000;
    int min_cpriv = 2;
    bool use_in_only = false;
    std::vector<std::string> filter_ids;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) num_threads = std::min(3, std::stoi(argv[++i]));
        else if (a == "--max" && i + 1 < argc) max_puzzles = std::stoi(argv[++i]);
        else if (a == "--minc" && i + 1 < argc) min_cpriv = std::stoi(argv[++i]);
        else if (a == "--in" && i + 1 < argc) { in_path = argv[++i]; use_in_only = true; }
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
    if (!use_in_only) {
        auto sub_z = load_submission_csv(zikuan_path);
        auto sub_y = load_submission_csv(yeshen_path);
        for (const auto& p : puzzles) {
            if (sub_z[p.id].size() < subs[p.id].size() && verify_program(p, sub_z[p.id])) subs[p.id] = sub_z[p.id];
            if (sub_y[p.id].size() < subs[p.id].size() && verify_program(p, sub_y[p.id])) subs[p.id] = sub_y[p.id];
        }
    }

    int start_score = 0;
    for (const auto& p : puzzles) start_score += (int)subs[p.id].size();

    std::vector<int> work;
    if (filter_ids.empty()) {
        for (int i = 0; i < std::min<int>((int)puzzles.size(), max_puzzles); ++i) work.push_back(i);
    } else {
        std::unordered_set<std::string> fs(filter_ids.begin(), filter_ids.end());
        for (int i = 0; i < (int)puzzles.size(); ++i) if (fs.count(puzzles[i].id)) work.push_back(i);
    }

    std::cout << "E-Graph Quotient-Remainder + 2-Product + W_free Sniper v2\n"
              << "Start score=" << start_score << ", work=" << work.size()
              << " puzzles, threads=" << num_threads << ", min_cpriv=" << min_cpriv << "\n" << std::flush;

    std::atomic<int> next_i{0}, done{0}, tot_saved{0}, vset_hits{0}, sched_fails{0};
    std::atomic<int> by_w[6] = {};
    std::mutex io_mtx;

    auto worker = [&](int tid) {
        Rng rng(0x13579bdf2468ace1ULL ^ ((u64)(tid + 1) * 0x9e3779b97f4a7c15ULL));
        while (true) {
            int wi = next_i.fetch_add(1);
            if (wi >= (int)work.size()) break;
            const Puzzle& P = puzzles[work[wi]];
            Program cur = subs.at(P.id);
            int orig_len = (int)cur.size();

            for (int rnd = 0; rnd < 10; ++rnd) {
                DagModel dag;
                dag.build(P, cur);
                std::vector<int> roots;
                for (int x : dag.topo) if ((int)dag.priv_cone[x].size() >= min_cpriv) roots.push_back(x);
                std::sort(roots.begin(), roots.end(), [&](int a, int b) {
                    return dag.priv_cone[a].size() > dag.priv_cone[b].size();
                });

                bool improved = false;
                FastPool pool;
                std::vector<CandidateMove> moves;

                for (int r : roots) {
                    int c_priv = (int)dag.priv_cone[r].size();
                    std::vector<u8> blocked(dag.N, 0);
                    blocked[r] = 1;
                    for (int u : dag.priv_cone[r]) blocked[u] = 1;
                    for (int x : dag.topo) if (blocked[dag.da[x]] || blocked[dag.db[x]]) blocked[x] = 1;

                    std::vector<u64> base_vals;
                    for (int i = 0; i < dag.N; ++i) if (!blocked[i]) base_vals.push_back(dag.vals[i]);
                    pool.build(base_vals, P.limit);
                    std::vector<FastPool::FreeSwap> swaps;
                    dag.collect_free_swaps(blocked, P.limit, swaps);
                    pool.build_free_ext(swaps);

                    if (search_root_weapons(pool, dag.vals[r], c_priv, moves, 8)) {
                        for (const auto& mv : moves) {
                            std::vector<u8> skip(dag.N, 0);
                            for (int u : dag.priv_cone[r]) skip[u] = 1;
                            if (mv.drop_free) {
                                if (int* dp = dag.v2i.find(mv.drop_free)) skip[*dp] = 1;
                            }
                            std::vector<u64> cand;
                            for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) cand.push_back(dag.vals[i]);
                            for (u64 v : mv.add_vals) {
                                bool is_s = false;
                                for (u64 s : P.starts) if (s == v) { is_s = true; break; }
                                if (!is_s) cand.push_back(v);
                            }
                            std::vector<u64> minimal;
                            if (prune_minimal(P, cand, minimal, rng, 8) && minimal.size() < cur.size()) {
                                vset_hits++;
                                DagScheduler sched(P);
                                Program out;
                                if (sched.build_from_values(minimal) && sched.schedule(out, rng, 20, 140000)) {
                                    if (out.size() < cur.size() && verify_program(P, out)) {
                                        int g = (int)cur.size() - (int)out.size();
                                        cur = std::move(out);
                                        by_w[mv.weapon] += g;
                                        tot_saved += g;
                                        improved = true;
                                        break;
                                    }
                                } else {
                                    sched_fails++;
                                }
                            }
                        }
                        if (improved) break;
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
                          << " vset_hits=" << vset_hits.load() << " sched_fails=" << sched_fails.load()
                          << " W=[" << by_w[1] << "," << by_w[2] << "," << by_w[3] << "," << by_w[4] << "," << by_w[5] << "]\n" << std::flush;
            }
            if (d % 50 == 0 || d == (int)work.size()) {
                double el = std::chrono::duration<double>(Clock::now() - t0).count();
                std::cout << "[" << d << "/" << work.size() << " " << std::fixed << std::setprecision(1) << el << "s]"
                          << " saved=" << tot_saved.load() << " vset_hits=" << vset_hits.load()
                          << " sched_fails=" << sched_fails.load()
                          << " W=[" << by_w[1] << "," << by_w[2] << "," << by_w[3] << "," << by_w[4] << "," << by_w[5] << "]\n" << std::flush;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < num_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    int final_score = 0;
    for (const auto& p : puzzles) final_score += (int)subs[p.id].size();
    std::cout << "\n=== DONE: start=" << start_score << " -> final=" << final_score
              << " (saved=" << tot_saved.load() << ", vset_hits=" << vset_hits.load()
              << ", sched_fails=" << sched_fails.load() << ") ===\n";
    write_submission_csv(out_path, puzzles, subs);
    return 0;
}
