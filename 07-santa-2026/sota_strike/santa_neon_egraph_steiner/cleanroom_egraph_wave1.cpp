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
// Helper: Build Warm-Start Schedule Hints from Incumbent Program
// ============================================================================
static void build_schedule_hints(const Puzzle& P, const Program& prog,
                                 FlatMap<int>& hint_pos,
                                 FlatMap<std::pair<u64, u64>>& hint_der) {
    hint_pos.init(prog.size() + 32);
    hint_der.init(prog.size() + 32);
    u64 reg[48] = {};
    for (size_t i = 0; i < P.starts.size(); ++i) reg[i] = P.starts[i];
    for (size_t pc = 0; pc < prog.size(); ++pc) {
        const auto& ins = prog[pc];
        u64 a = reg[ins.a], b = reg[ins.b];
        u64 v = (ins.op == '+') ? a + b : (ins.op == '-') ? a - b : (ins.op == '*') ? a * b : a / b;
        reg[ins.d] = v;
        bool cr = false;
        hint_pos.get_or_create(v, (int)pc, cr);
        if (cr) {
            bool cr2 = false;
            hint_der.get_or_create(v, {a, b}, cr2);
        }
    }
}

// ============================================================================
// Exact Minimal Closure Pruning (E-Graph Steiner-DAG Core!)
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
        } else if (tr == 1) {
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

// Shared-Aware E-Graph Minimum-Steiner-DAG Extractor (Multi-Lineage & Algebraic Saturation)
static bool extract_egraph_steiner(const Puzzle& P, const std::vector<u64>& egraph_vals,
                                   int beat_len, std::vector<u64>& best_out, Rng& rng, int trials = 24) {
    std::vector<u64> V;
    FlatMap<int> v2i;
    v2i.init(P.starts.size() + egraph_vals.size() + 64);
    for (u64 s : P.starts) {
        bool cr = false; int id = (int)V.size();
        v2i.get_or_create(s, id, cr);
        if (cr) V.push_back(s);
    }
    int k = (int)V.size();
    for (u64 v : egraph_vals) {
        if (v == 0 || v > P.limit) continue;
        bool cr = false; int id = (int)V.size();
        v2i.get_or_create(v, id, cr);
        if (cr) V.push_back(v);
    }
    int N = (int)V.size();
    std::vector<int> target_ids;
    for (u64 t : P.targets) {
        int* idp = v2i.find(t);
        if (!idp) return false;
        if (*idp >= k) target_ids.push_back(*idp);
    }

    bool found = false;
    int best_sz = beat_len;

    // Strategy A: Direct global randomized minimal closure pruning (fast & exact up to |U| <= 1100!)
    if (N <= 1100) {
        std::vector<u64> pr;
        if (prune_minimal(P, egraph_vals, pr, rng, std::min(trials, 20))) {
            if ((int)pr.size() < best_sz) {
                best_sz = (int)pr.size();
                best_out = std::move(pr);
                found = true;
            }
        }
    }

    // Strategy B: Shared-aware greedy marginal-cost cone extraction
    std::vector<std::vector<std::pair<int, int>>> enodes(N);
    u64 L = P.limit;
    int* one_p = v2i.find(1);
    if (one_p && *one_p >= k) enodes[*one_p].push_back({0, 0});
    for (int i = 0; i < N; ++i) {
        u64 a = V[i];
        for (int j = i; j < N; ++j) {
            u64 b = V[j];
            if (a <= L - b) {
                if (int* sp = v2i.find(a + b)) {
                    int c = *sp;
                    if (c >= k && i != c && j != c) enodes[c].push_back({i, j});
                    if (i >= k && c != i && j != i) enodes[i].push_back({c, j});
                    if (j >= k && c != j && i != j) enodes[j].push_back({c, i});
                }
            }
            if (a > 1 && b > 1 && (u128)a * b <= L) {
                if (int* pp = v2i.find(a * b)) {
                    int c = *pp;
                    if (c >= k && i != c && j != c) enodes[c].push_back({i, j});
                    if (i >= k && c != i && j != i) enodes[i].push_back({c, j});
                    if (j >= k && c != j && i != j) enodes[j].push_back({c, i});
                }
            }
        }
    }

    std::vector<double> cost(N);
    std::vector<int> best_ea(N), best_eb(N);
    std::vector<u8> selected(N);

    for (int tr = 0; tr < std::min(trials, 16); ++tr) {
        std::fill(selected.begin(), selected.end(), 0);
        for (int i = 0; i < k; ++i) selected[i] = 1;
        std::vector<int> rem_t = target_ids;
        double noise = (tr == 0) ? 0.0 : (0.04 + 0.30 * rng.u01());
        bool ok = true;
        while (!rem_t.empty()) {
            for (int i = 0; i < N; ++i) { cost[i] = selected[i] ? 0.0 : 1e9; best_ea[i] = best_eb[i] = -1; }
            for (int pass = 0; pass < 32; ++pass) {
                bool chg = false;
                for (int c = k; c < N; ++c) {
                    if (selected[c]) continue;
                    double cur_c = cost[c];
                    for (auto [a, b] : enodes[c]) {
                        double ca = cost[a], cb = cost[b];
                        if (ca >= 1e8 || cb >= 1e8) continue;
                        double nc = 1.0 + ca + (a == b ? 0.0 : cb) + (noise > 0 ? noise * rng.u01() : 0.0);
                        if (nc + 1e-9 < cur_c) { cur_c = nc; best_ea[c] = a; best_eb[c] = b; chg = true; }
                    }
                    cost[c] = cur_c;
                }
                if (!chg) break;
            }
            int pick_idx = -1; double best_tc = 1e18;
            for (size_t i = 0; i < rem_t.size(); ++i) {
                int t = rem_t[i];
                if (selected[t]) { rem_t[i] = rem_t.back(); rem_t.pop_back(); --i; continue; }
                double sc = cost[t] + (tr > 0 ? rng.u01() * 0.6 : 0.0);
                if (sc < best_tc) { best_tc = sc; pick_idx = (int)i; }
            }
            if (pick_idx < 0 || best_tc >= 1e8) { ok = false; break; }
            int t = rem_t[pick_idx];
            rem_t[pick_idx] = rem_t.back(); rem_t.pop_back();
            std::vector<int> stk = {t};
            std::vector<u8> in_c(N, 0);
            in_c[t] = 1;
            while (!stk.empty()) {
                int u = stk.back(); stk.pop_back();
                if (selected[u]) continue;
                int a = best_ea[u], b = best_eb[u];
                if (a < 0 || b < 0) { ok = false; break; }
                selected[u] = 1;
                if (!selected[a] && !in_c[a]) { in_c[a] = 1; stk.push_back(a); }
                if (!selected[b] && !in_c[b]) { in_c[b] = 1; stk.push_back(b); }
            }
            if (!ok) break;
        }
        if (!ok) continue;
        std::vector<u64> cand;
        for (int i = k; i < N; ++i) if (selected[i]) cand.push_back(V[i]);
        std::vector<u64> pr;
        if (prune_minimal(P, cand, pr, rng, 4) && (int)pr.size() < best_sz) {
            best_sz = (int)pr.size();
            best_out = std::move(pr);
            found = true;
        }
    }
    return found;
}

// Commit value set via Minimal Closure Pruning + Warm-Start Belady 48-Reg Scheduler + Verifier
static bool try_commit_warm(const Puzzle& P, const std::vector<u64>& cand_nonstarts,
                            Program& best_prog, Rng& rng, int& vset_hits, int& sched_fails,
                            int prune_trials = 6, int sched_restarts = 14) {
    std::vector<u64> minimal;
    if (!prune_minimal(P, cand_nonstarts, minimal, rng, prune_trials)) return false;
    if (minimal.size() >= best_prog.size()) return false;
    vset_hits++;

    FlatMap<int> hpos;
    FlatMap<std::pair<u64, u64>> hder;
    build_schedule_hints(P, best_prog, hpos, hder);

    DagScheduler sched(P);
    if (!sched.build_from_values(minimal)) { sched_fails++; return false; }
    Program out;
    if (sched.schedule(out, rng, sched_restarts, 22000, &hpos, &hder)) {
        if (out.size() < best_prog.size() && verify_program(P, out)) {
            best_prog = std::move(out);
            return true;
        }
    }
    sched_fails++;
    return false;
}

// ============================================================================
// FastPool + Zero-Cost AC Swaps W_free
// ============================================================================
struct FastPool {
    static constexpr size_t L1_WORDS = 8192;
    static constexpr u32 L1_MASK = (u32)(L1_WORDS * 64 - 1);
    u64 l1[L1_WORDS];
    u64 l1_free[L1_WORDS];

    u64 L = 0;
    std::vector<u64> P;
    std::vector<DivMagic> Pmag;
    std::vector<u64> Plim;
    std::vector<double> Pinv;
    FlatSet inP;

    std::vector<u64> S1;
    FlatSet inV1;

    struct FreeSwap { u64 w_val; u64 drop_val; };
    std::vector<FreeSwap> free_swaps;
    FlatMap<u64> free_to_drop;
    FlatMap<FreeSwap> v1_free;

    static constexpr int MB = 8;
    std::vector<u32> bkt;
    static inline int bkt_key(u64 x) {
        double d = (double)x; u64 bits; std::memcpy(&bits, &d, 8);
        return (int)((bits >> (52 - MB)) - (1023ULL << MB));
    }
    inline void l1_add_arr(u64* arr, u64 v) {
        u64 h = v * 0x9E3779B97F4A7C15ULL;
        u32 p1 = (u32)((h >> 24) & L1_MASK), p2 = (u32)((h >> 45) & L1_MASK);
        arr[p1 >> 6] |= 1ULL << (p1 & 63);
        arr[p2 >> 6] |= 1ULL << (p2 & 63);
    }
    inline bool l1_may_arr(const u64* arr, u64 v) const {
        u64 h = v * 0x9E3779B97F4A7C15ULL;
        u32 p1 = (u32)((h >> 24) & L1_MASK), p2 = (u32)((h >> 45) & L1_MASK);
        return (((arr[p1 >> 6] >> (p1 & 63)) & (arr[p2 >> 6] >> (p2 & 63))) & 1ULL) != 0;
    }

    inline bool has_P(u64 v) const { return inP.has(v); }
    inline bool has_V1(u64 v) const { return l1_may_arr(l1, v) && inV1.has(v); }
    inline bool has_P_or_V1(u64 v) const { return inP.has(v) || (l1_may_arr(l1, v) && inV1.has(v)); }
    inline const FreeSwap* find_V1_free(u64 v) const { return l1_may_arr(l1_free, v) ? v1_free.find(v) : nullptr; }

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
                P.push_back(v); Pmag.push_back(make_magic(v));
                Plim.push_back(L / v); Pinv.push_back(1.0 / (double)v);
                S1.push_back(v);
            }
        }
        int n = (int)P.size();
        for (int i = 0; i < n; ++i) {
            u64 a = P[i];
            for (int j = 0; j <= i; ++j) {
                inv_ops_fast(a, P[j], L, Pmag[i], Pmag[j], Plim[j], [&](u64 r) {
                    if (!inP.has(r) && inV1.insert(r)) { l1_add_arr(l1, r); S1.push_back(r); }
                });
            }
        }
        if (!inP.has(1) && !P.empty() && inV1.insert(1)) { l1_add_arr(l1, 1); S1.push_back(1); }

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
    }

    void build_free_ext(const std::vector<FreeSwap>& swaps) {
        free_swaps = swaps;
        free_to_drop.init(swaps.size() + 16);
        for (const auto& fs : swaps) { bool cr = false; free_to_drop.get_or_create(fs.w_val, fs.drop_val, cr); }
        std::memset(l1_free, 0, sizeof(l1_free));
        size_t lim = std::min<size_t>(swaps.size(), 64);
        v1_free.init(lim * P.size() * 2 + 256);
        for (size_t si = 0; si < lim; ++si) {
            u64 wf = swaps[si].w_val, du = swaps[si].drop_val;
            DivMagic dmW = make_magic(wf);
            for (size_t i = 0; i < P.size(); ++i) {
                u64 p = P[i]; if (p == du) continue;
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
// DAG Model (Private Cones + Zero-Cost AC Swaps)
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
// PASS 2: Algebraic E-Graph Saturation (AC + Distributive + DiffSq + Div + GCD)
// ============================================================================
static bool pass_algebraic_egraph(const Puzzle& P, Program& best_prog, Rng& rng, int& vset_hits, int& sched_fails) {
    DagModel dag;
    dag.build(P, best_prog);
    u64 L = P.limit;
    FlatSet in_eg;
    in_eg.init(4096);
    std::vector<u64> eg;
    auto add_eg = [&](u64 v) { if (v > 0 && v <= L && in_eg.insert(v)) eg.push_back(v); };
    for (u64 v : dag.vals) add_eg(v);
    int n_orig = (int)eg.size();

    auto add_ops = [&](u64 a, u64 b) {
        if (a <= L - b) add_eg(a + b);
        if (a != b) add_eg(a > b ? a - b : b - a);
        if (a > 1 && b > 1 && (u128)a * b <= L) add_eg(a * b);
        if (a > b && b > 1 && a % b == 0) add_eg(a / b);
        if (b > a && a > 1 && b % a == 0) add_eg(b / a);
    };

    for (int x : dag.topo) {
        int a = dag.da[x], b = dag.db[x];
        char op1 = dag.dop[x];
        for (int ch : {a, b}) {
            if (ch < dag.k) continue;
            int oth = (ch == a) ? b : a;
            char op2 = dag.dop[ch];
            u64 vo = dag.vals[oth], vca = dag.vals[dag.da[ch]], vcb = dag.vals[dag.db[ch]];
            if ((op1 == '+' || op1 == '-') && (op2 == '+' || op2 == '-')) { add_ops(vca, vo); add_ops(vcb, vo); }
            if ((op1 == '*' || op1 == '/') && (op2 == '*' || op2 == '/')) { add_ops(vca, vo); add_ops(vcb, vo); }
            if (op1 == '*' && (op2 == '+' || op2 == '-')) {
                if ((u128)vca * vo <= L) add_eg(vca * vo);
                if ((u128)vcb * vo <= L) add_eg(vcb * vo);
            }
            if ((op1 == '+' || op1 == '-') && op2 == '*') {
                if (vo > 1 && vca % vo == 0) add_eg(vca / vo);
                if (vo > 1 && vcb % vo == 0) add_eg(vcb / vo);
                if (oth >= dag.k && dag.dop[oth] == '*') {
                    u64 oa = dag.vals[dag.da[oth]], ob = dag.vals[dag.db[oth]];
                    if (vca == oa) add_ops(vcb, ob);
                    if (vca == ob) add_ops(vcb, oa);
                    if (vcb == oa) add_ops(vca, ob);
                    if (vcb == ob) add_ops(vca, oa);
                }
            }
            if (op1 == '/' && ch == a && op2 == '*') {
                if (vo > 1 && vca % vo == 0) add_eg(vca / vo);
                if (vo > 1 && vcb % vo == 0) add_eg(vcb / vo);
            }
        }
        // Difference of squares
        if (op1 == '-' && a >= dag.k && b >= dag.k &&
            dag.dop[a] == '*' && dag.da[a] == dag.db[a] &&
            dag.dop[b] == '*' && dag.da[b] == dag.db[b]) {
            u64 sa = dag.vals[dag.da[a]], sb = dag.vals[dag.da[b]];
            if (sa > sb) { add_eg(sa - sb); if (sa <= L - sb) add_eg(sa + sb); }
        }
    }
    // Pairwise target GCDs & diffs
    for (size_t i = 0; i < P.targets.size(); ++i) {
        for (size_t j = i + 1; j < P.targets.size(); ++j) {
            u64 a = P.targets[i], b = P.targets[j];
            u64 g = gcd_u64(a, b);
            if (g > 1 && g < a) { add_eg(g); add_eg(a / g); add_eg(b / g); }
            if (b - a <= L) add_eg(b - a);
            if (b % a == 0) add_eg(b / a);
        }
    }
    if ((int)eg.size() <= n_orig) return false;
    if (eg.size() > 750) {
        std::vector<std::pair<int, u64>> sc;
        for (size_t i = n_orig; i < eg.size(); ++i) {
            u64 w = eg[i]; int deg = 0;
            for (int j = 0; j < dag.N; ++j) {
                u64 a = dag.vals[j];
                if (w <= L - a && dag.v2i.find(w + a)) ++deg;
                if (w != a && dag.v2i.find(w > a ? w - a : a - w)) ++deg;
                if (a > 1 && w > 1 && (u128)w * a <= L && dag.v2i.find(w * a)) ++deg;
                if (w > a && a > 1 && w % a == 0 && dag.v2i.find(w / a)) ++deg;
            }
            if (deg >= 2) sc.push_back({deg, w});
        }
        std::sort(sc.rbegin(), sc.rend());
        eg.resize(n_orig);
        for (size_t i = 0; i < std::min<size_t>(sc.size(), 420); ++i) eg.push_back(sc[i].second);
    }
    std::vector<u64> nonstarts;
    for (u64 v : eg) {
        bool is_s = false; for (u64 s : P.starts) if (s == v) { is_s = true; break; }
        if (!is_s) nonstarts.push_back(v);
    }
    std::vector<u64> ext;
    if (extract_egraph_steiner(P, nonstarts, (int)best_prog.size(), ext, rng, 14)) {
        return try_commit_warm(P, ext, best_prog, rng, vset_hits, sched_fails, 6, 12);
    }
    return false;
}

// ============================================================================
// PASS 3: ALL-WEAPONS E-Graph Quotient-Remainder + 2-Product + Exact-Div +
//         S1*S1 +- V2 + W_free AC-Swap + Exhaustive Horner3/SPLIT(1,1)!
// ============================================================================
struct CandidateMove {
    std::vector<u64> add_vals;
    u64 drop_free = 0;
    int net_cost = 999;
    int weapon = 0;
};

static bool search_root_all_weapons(const FastPool& pool, u64 T, int c_priv,
                                    std::vector<CandidateMove>& out_moves, int max_moves = 6) {
    int max_new = c_priv - 1;
    if (max_new < 1) return false;
    out_moves.clear();

    const u64 L = pool.L;
    const size_t np = pool.P.size();
    const auto& S = pool.S1;
    const size_t ns = S.size();

    // Always try to find the SHORTEST possible replacement (keep shrinking max_new!)
    int best_net = max_new + 1;

    auto emit = [&](std::initializer_list<u64> vals, u64 drop_free, int weapon) {
        std::vector<u64> clean;
        clean.reserve(8);
        for (u64 v : vals) {
            if (v == 0 || v > L || v == T || pool.has_P(v)) continue;
            if (std::find(clean.begin(), clean.end(), v) == clean.end()) clean.push_back(v);
        }
        int net = (int)clean.size() - (drop_free ? 1 : 0);
        if (net > max_new) return;
        if (net < best_net) {
            best_net = net;
            out_moves.clear();
            out_moves.push_back({std::move(clean), drop_free, net, weapon});
        } else if (net == best_net && (int)out_moves.size() < max_moves) {
            out_moves.push_back({std::move(clean), drop_free, net, weapon});
        }
    };

    DivMagic dmT = make_magic(T);

    // --- WEAPON 0: Cost 0, 1, 2 (V1, V2, Exhaustive Horner3, Near-T SPLIT(1,1)) ---
    if (pool.has_V1(T)) { emit({}, 0, 0); return true; }
    if (u64 w2 = pool.find_v2_wit(T)) { emit({w2}, 0, 0); if (best_net <= 1) return true; }
    if (max_new >= 2 && best_net > 2) {
        // Exhaustive Horner3 (all leaves x all leaves -> V1)!
        std::vector<u64> r1;
        r1.reserve(np * 3);
        for (size_t i = 0; i < np; ++i) {
            inv_ops_fast(T, pool.P[i], L, dmT, pool.Pmag[i], pool.Plim[i], [&](u64 y) {
                if (y != T && !pool.has_P(y)) r1.push_back(y);
            });
        }
        std::sort(r1.begin(), r1.end());
        r1.erase(std::unique(r1.begin(), r1.end()), r1.end());
        for (u64 y : r1) {
            if (best_net <= 2 && (int)out_moves.size() >= 3) break;
            DivMagic dmY = make_magic(y);
            for (size_t j = 0; j < np; ++j) {
                inv_ops_fast(y, pool.P[j], L, dmY, pool.Pmag[j], pool.Plim[j], [&](u64 s) {
                    if (s != y && s != T && pool.has_V1(s)) emit({s, y}, 0, 0);
                });
            }
        }
        // SPLIT(1,1) near T
        size_t pos = pool.lb(T);
        for (size_t j = (pos > 24 ? pos - 24 : 0); j < std::min(ns, pos + 24); ++j) {
            u64 u = S[j]; if (u == T) continue;
            u64 r = (u > T) ? (u - T) : (T - u);
            if (pool.has_P_or_V1(r)) emit({u, r}, 0, 0);
        }
    }
    if (best_net <= 2) return true;

    // --- WEAPON 1: EXHAUSTIVE T = X +- (A * B) +- R  (X in {0} U P, A in P, B in {q, q+1}) ---
    // Note: if c_priv >= 5 and we find a 3-helper or 4-helper move, keep searching briefly for even shorter!
    if (max_new >= 2) {
        for (int xi = -1; xi < (int)np; ++xi) {
            if (best_net <= 2) break;
            if (xi >= 0 && best_net <= 3 && (int)out_moves.size() >= 3) break;
            u64 X = (xi < 0) ? 0ULL : pool.P[xi];
            u64 Ds[2]; int nD = 0;
            if (xi < 0) Ds[nD++] = T;
            else {
                if (X != T) Ds[nD++] = (T > X) ? (T - X) : (X - T);
                if (T <= L - X) Ds[nD++] = T + X;
            }
            int x_extra = (xi < 0) ? 0 : 1;
            int eff_max = std::min(max_new, best_net);

            for (int di = 0; di < nD; ++di) {
                u64 D = Ds[di]; if (D < 4) continue;
                double dD = (double)D;
                for (size_t ai = 0; ai < np; ++ai) {
                    u64 A = pool.P[ai];
                    if (A < 2 || A > D) continue;
                    u64 q = (u64)(dD * pool.Pinv[ai]);
                    while ((u128)q * A > D) --q;
                    while ((u128)(q + 1) * A <= D) ++q;
                    u64 limA = pool.Plim[ai];
                    for (int dq = 0; dq <= 1; ++dq) {
                        u64 B = q + dq;
                        if (B < 2 || B > limA) continue;
                        u64 prod = A * B;
                        u64 R = (dq == 0) ? (D - prod) : (prod - D);

                        bool bP = pool.has_P(B);
                        bool bV1 = !bP && pool.has_V1(B);
                        const FastPool::FreeSwap* b_fs = (!bP && !bV1) ? pool.find_V1_free(B) : nullptr;
                        u64 b_wf = 0, b_du = 0;
                        if (!bP && !bV1 && !b_fs) {
                            if (const u64* dp = pool.free_to_drop.find(B)) { b_wf = B; b_du = *dp; }
                        } else if (b_fs) { b_wf = b_fs->w_val; b_du = b_fs->drop_val; }
                        bool b_ok = bP || bV1 || (b_du != 0);

                        if (R == 0) {
                            if (bP) emit({prod}, 0, 1);
                            else if (bV1) emit({B, prod}, 0, 1);
                            else if (b_du) emit({b_wf, B, prod}, b_du, 5);
                            else if (eff_max >= 2 + x_extra) {
                                if (u64 wit = pool.find_v2_wit(B)) emit({wit, B, prod}, 0, 1);
                            }
                            continue;
                        }

                        u64 link = 0;
                        if (xi >= 0) {
                            if (di == 0 && T > X) {
                                if (dq == 0) link = (X <= L - R) ? (X + R) : ((prod <= L - R) ? (prod + R) : (X + prod));
                                else link = (X > R) ? (X - R) : ((prod > R) ? (prod - R) : (X + prod));
                            } else if (di == 0 && X > T) {
                                if (dq == 0) link = (X > R) ? (X - R) : (prod + R);
                                else link = (X <= L - R) ? (X + R) : (prod > R ? prod - R : 0);
                            } else {
                                if (dq == 0) link = (R > X) ? (R - X) : ((X > R) ? (X - R) : (prod + R));
                                else link = (X <= L - R) ? (X + R) : (prod > R ? prod - R : 0);
                            }
                            if (link == 0 || link > L) continue;
                        }

                        if (b_ok) {
                            int b_cost = bP ? 0 : (b_fs ? 1 : (b_du ? 0 : 1));
                            int base_c = b_cost + (!pool.has_P(prod)) + (xi >= 0 && !pool.has_P(link) ? 1 : 0);
                            if (base_c > eff_max) continue;

                            if (pool.has_P(R) || R == B) {
                                emit({b_wf, B, prod, link}, b_du, b_du ? 5 : 1);
                                eff_max = std::min(max_new, best_net);
                            } else if (base_c + 1 <= eff_max && pool.has_V1(R)) {
                                emit({b_wf, B, prod, R, link}, b_du, b_du ? 5 : 1);
                                eff_max = std::min(max_new, best_net);
                            } else if (b_du == 0 && base_c + 1 <= eff_max) {
                                if (const u64* rdp = pool.free_to_drop.find(R)) {
                                    emit({B, prod, R, link}, *rdp, 5);
                                } else if (const auto* rfs = pool.find_V1_free(R)) {
                                    emit({B, prod, rfs->w_val, R, link}, rfs->drop_val, 5);
                                } else if (base_c + 2 <= eff_max) {
                                    if (u64 wit = pool.find_v2_wit(R)) {
                                        emit({B, prod, wit, R, link}, 0, 1);
                                        eff_max = std::min(max_new, best_net);
                                    }
                                }
                            }
                        } else {
                            int need_v2 = 2 + (!pool.has_P(prod)) + (xi >= 0 ? 1 : 0);
                            if (need_v2 <= eff_max && pool.has_P(R)) {
                                if (u64 wit = pool.find_v2_wit(B)) emit({wit, B, prod, link}, 0, 1);
                            } else if (need_v2 + 1 <= eff_max && pool.has_V1(R)) {
                                if (u64 wit = pool.find_v2_wit(B)) emit({wit, B, prod, R, link}, 0, 1);
                            }
                        }
                    }
                }
            }
        }
    }

    // --- WEAPON 2: Exact-Division Quotient-Remainder T = (A * B +- R) / d ---
    if (best_net > 3 && max_new >= 3) {
        int eff_max = std::min(max_new, best_net);
        for (size_t di = 0; di < np && best_net > 3; ++di) {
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
                    if (R == 0) emit({B, Td}, 0, 2);
                    else if (pool.has_P(R)) emit({B, prod, Td}, 0, 2);
                    else if (eff_max >= (bP ? 3 : 4) && pool.has_V1(R)) emit({B, prod, R, Td}, 0, 2);
                }
            }
        }
    }

    // --- WEAPON 3: 3-Sum / 2-Product over S1: T = u1 +- u2 +- u3 AND (A*B) +- u2 +- u3 ---
    if (best_net > 4 && max_new >= 4 && ns >= 32) {
        size_t posT = pool.lb(T);
        size_t lo1 = (posT > 700 ? posT - 700 : 0), hi1 = std::min(ns, posT + 250);
        for (size_t i = lo1; i < hi1 && best_net > 4; ++i) {
            u64 u1 = S[i]; if (u1 == T) continue;
            u64 D = (u1 > T) ? (u1 - T) : (T - u1);
            int c1 = pool.has_P(u1) ? 0 : 1;
            if (pool.has_P_or_V1(D)) { emit({u1, D}, 0, 3); continue; }
            size_t posD = pool.lb(D);
            size_t lo2 = (posD > 8 ? posD - 8 : 0), hi2 = std::min(ns, posD + 8);
            for (size_t j = lo2; j < hi2; ++j) {
                u64 u2 = S[j]; if (u2 == D || u2 == u1) continue;
                u64 u3 = (u2 > D) ? (u2 - D) : (D - u2);
                int need = c1 + (!pool.has_P(u2)) + 1 + (!pool.has_P(u3));
                if (need <= std::min(max_new, best_net) && pool.has_P_or_V1(u3)) {
                    emit({u1, u2, u3, D}, 0, 3);
                }
            }
        }
        if (best_net > 5 && max_new >= 5) {
            for (size_t ai = 0; ai < np && best_net > 5; ++ai) {
                u64 A = pool.P[ai]; if (A < 2) continue;
                u64 q = T / A; if (q < 2) continue;
                u64 limA = pool.Plim[ai];
                size_t posQ = pool.lb(q);
                for (size_t bi = (posQ > 3 ? posQ - 3 : 0); bi < std::min(ns, posQ + 4); ++bi) {
                    u64 B = S[bi]; if (B < 2 || B > limA) continue;
                    u64 prod = A * B; if (prod == T) continue;
                    u64 D = (prod > T) ? (prod - T) : (T - prod);
                    int base = (!pool.has_P(B)) + 1;
                    size_t posD = pool.lb(D);
                    for (size_t j = (posD > 10 ? posD - 10 : 0); j < std::min(ns, posD + 10); ++j) {
                        u64 u2 = S[j]; if (u2 == D) continue;
                        u64 u3 = (u2 > D) ? (u2 - D) : (D - u2);
                        int need = base + (!pool.has_P(u2)) + 1 + (!pool.has_P(u3));
                        if (need <= std::min(max_new, best_net) && pool.has_P_or_V1(u3)) {
                            emit({B, prod, u2, u3, D}, 0, 3);
                        }
                    }
                }
            }
        }
    }

    // --- WEAPON 4: DEEP S1 x S1 NEAR-PRODUCT WITH HIGH V2 BUDGET (top 2000 R's!) ---
    if (best_net > 3 && max_new >= 3 && ns >= 32) {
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
                double est = 180.0 * (double)T / ((double)(i_hi - i_lo) * (double)ns / 20.0);
                if (est < (double)r_thr) r_thr = (u64)std::max(1e6, est * 12.0);
            }
            for (size_t i = i_lo; i < i_hi; ++i) {
                u64 A = S[i];
                u64 q = T / A;
                while (j > 0 && S[j] > q) --j;
                u64 limA = L / A;
                int eff_max = std::min(max_new, best_net);
                auto chk = [&](u64 B) {
                    if (B < 2 || B > limA) return;
                    u64 prod = A * B;
                    u8 ca = pool.has_P(A) ? 0 : 1;
                    u8 cb = (B == A || pool.has_P(B)) ? 0 : 1;
                    if (prod == T) { emit({A, B}, 0, 4); return; }
                    u64 R = (prod > T) ? (prod - T) : (T - prod);
                    u8 base = ca + cb + 1;
                    if (pool.has_P(R) || R == A || R == B) {
                        if (base <= eff_max) emit({A, B, prod}, 0, 4);
                    } else if (base + 1 <= eff_max && pool.has_V1(R)) {
                        emit({A, B, prod, R}, 0, 4);
                    } else if (R < r_thr && base + 2 <= eff_max) {
                        q_v2.push_back({R, prod, A, B, base});
                    }
                };
                if (S[j] <= q) chk(S[j]);
                if (j + 1 < ns) chk(S[j + 1]);
                if (j > 0) chk(S[j - 1]);
                if (j + 2 < ns) chk(S[j + 2]);
            }
        }
        if (best_net > 4 && !q_v2.empty()) {
            size_t keep = std::min<size_t>(q_v2.size(), 2000);
            if (q_v2.size() > keep) {
                std::nth_element(q_v2.begin(), q_v2.begin() + keep, q_v2.end(),
                                 [](const NC& x, const NC& y) { return x.R < y.R; });
                q_v2.resize(keep);
            }
            std::sort(q_v2.begin(), q_v2.end(), [](const NC& x, const NC& y) { return x.R < y.R; });
            for (const auto& nc : q_v2) {
                if (nc.base + 2 > std::min(max_new, best_net)) continue;
                if (u64 wit = pool.find_v2_wit(nc.R)) {
                    emit({nc.A, nc.B, nc.prod, wit, nc.R}, 0, 4);
                    if (best_net <= 4 && (int)out_moves.size() >= 3) break;
                }
            }
        }
    }

    return !out_moves.empty();
}

// ============================================================================
// PASS 4: Global Multi-Target R1/R2 Steiner Hub Contraction!
// ============================================================================
static bool pass_multi_target_steiner(const Puzzle& P, Program& best_prog, Rng& rng,
                                      int& vset_hits, int& sched_fails) {
    DagModel dag;
    dag.build(P, best_prog);
    std::vector<int> roots;
    for (int x : dag.topo) if (!dag.priv_cone[x].empty()) roots.push_back(x);
    if (roots.size() < 2) return false;

    // Build shared FastPool on full dag.vals for fast V1 lookup
    FastPool full_pool;
    full_pool.build(dag.vals, P.limit);

    // Map R1(r) across all roots -> find hubs h helping >= 2 roots via R1 or R2!
    FlatMap<int> r1_map;
    r1_map.init(roots.size() * dag.N * 3 + 256);
    std::vector<u64> r1_vals;
    std::vector<std::vector<int>> r1_roots;
    struct R2Help { int root_id; u64 y_mid; };
    std::vector<std::vector<R2Help>> r2_helps;

    std::vector<u8> blocked;
    std::vector<u64> r1_cur;

    auto compute_blk = [&](int r) {
        blocked.assign(dag.N, 0);
        blocked[r] = 1;
        for (int u : dag.priv_cone[r]) blocked[u] = 1;
        for (int x : dag.topo) if (blocked[dag.da[x]] || blocked[dag.db[x]]) blocked[x] = 1;
    };

    for (int r : roots) {
        compute_blk(r);
        u64 T = dag.vals[r];
        DivMagic dmT = make_magic(T);
        r1_cur.clear();
        for (int i = 0; i < dag.N; ++i) {
            if (blocked[i]) continue;
            inv_ops_fast(T, full_pool.P[i], P.limit, dmT, full_pool.Pmag[i], full_pool.Plim[i], [&](u64 y) {
                if (!full_pool.has_P(y)) r1_cur.push_back(y);
            });
        }
        std::sort(r1_cur.begin(), r1_cur.end());
        r1_cur.erase(std::unique(r1_cur.begin(), r1_cur.end()), r1_cur.end());
        for (u64 y : r1_cur) {
            bool cr = false;
            int id = (int)r1_vals.size();
            int& slot = r1_map.get_or_create(y, id, cr);
            if (cr) { r1_vals.push_back(y); r1_roots.push_back({r}); }
            else if (r1_roots[slot].back() != r) r1_roots[slot].push_back(r);
        }
    }
    r2_helps.resize(r1_vals.size());

    // Probe R2(r) against r1_map!
    for (int r : roots) {
        if (dag.priv_cone[r].size() < 2) continue;
        compute_blk(r);
        u64 T = dag.vals[r];
        DivMagic dmT = make_magic(T);
        r1_cur.clear();
        for (int i = 0; i < dag.N; ++i) {
            if (blocked[i]) continue;
            inv_ops_fast(T, full_pool.P[i], P.limit, dmT, full_pool.Pmag[i], full_pool.Plim[i], [&](u64 y) {
                if (!full_pool.has_P(y)) r1_cur.push_back(y);
            });
        }
        std::sort(r1_cur.begin(), r1_cur.end());
        r1_cur.erase(std::unique(r1_cur.begin(), r1_cur.end()), r1_cur.end());
        for (u64 y : r1_cur) {
            DivMagic dmY = make_magic(y);
            for (int j = 0; j < dag.N; ++j) {
                if (blocked[j]) continue;
                inv_ops_fast(y, full_pool.P[j], P.limit, dmY, full_pool.Pmag[j], full_pool.Plim[j], [&](u64 h) {
                    if (h == y) return;
                    int* slot = r1_map.find(h);
                    if (!slot) return;
                    auto& rl = r1_roots[*slot];
                    if (std::find(rl.begin(), rl.end(), r) != rl.end()) return;
                    auto& el = r2_helps[*slot];
                    if (!el.empty() && el.back().root_id == r) return;
                    el.push_back({r, y});
                });
            }
        }
    }

    // Rank multi-root Steiner hubs by potential saving!
    std::vector<std::pair<int, int>> cands;
    for (size_t idx = 0; idx < r1_vals.size(); ++idx) {
        if (r1_roots[idx].size() + r2_helps[idx].size() < 2) continue;
        int pot = 0;
        for (int r : r1_roots[idx]) pot += (int)dag.priv_cone[r].size();
        for (const auto& e : r2_helps[idx]) pot += (int)dag.priv_cone[e.root_id].size() - 1;
        if (pot >= 2) cands.push_back({pot, (int)idx});
    }
    std::sort(cands.rbegin(), cands.rend());

    for (size_t ci = 0; ci < std::min<size_t>(cands.size(), 60); ++ci) {
        int pot = cands[ci].first;
        int idx = cands[ci].second;
        u64 hub = r1_vals[idx];

        std::vector<u64> hub_chain;
        if (full_pool.has_V1(hub)) {
            hub_chain = {hub};
        } else if (pot >= 3) {
            if (u64 wit = full_pool.find_v2_wit(hub)) hub_chain = {wit, hub};
        }
        if (hub_chain.empty() || (int)hub_chain.size() >= pot) continue;

        std::vector<u8> skip(dag.N, 0);
        for (int r : r1_roots[idx]) for (int u : dag.priv_cone[r]) skip[u] = 1;
        for (const auto& e : r2_helps[idx]) for (int u : dag.priv_cone[e.root_id]) skip[u] = 1;
        std::vector<u64> next_vals;
        for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) next_vals.push_back(dag.vals[i]);
        for (u64 hv : hub_chain) next_vals.push_back(hv);
        for (const auto& e : r2_helps[idx]) next_vals.push_back(e.y_mid);

        if (try_commit_warm(P, next_vals, best_prog, rng, vset_hits, sched_fails, 6, 12)) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// Main Driver: 100% CLEAN-ROOM MULTI-DONOR E-GRAPH + STEINER-DAG COMPILER!
// ============================================================================
int main(int argc, char** argv) {
    std::string puzzles_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv";
    std::string arena_dir    = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\official_arena\\";
    std::string out_path     = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_egraph_steiner\\submission_cleanroom_wave1.csv";
    std::string pub_bench    = "D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\zikuanqi-santa\\submission.csv";

    // STRICTLY 100% OUR OWN CLEAN-ROOM FROM-SCRATCH DONORS ONLY!
    std::vector<std::string> clean_donors = {
        arena_dir + "sub_official_superfusion_v8.csv",
        arena_dir + "astra_grand_hybrid_v4_sub125k\\pressure3.csv",
        arena_dir + "neon_bank_mitm\\submission_neon_bank_mitm.csv",
        arena_dir + "astra_theorem_b_rust_sub118k\\finish.csv",
        arena_dir + "claude_opus55_compiler_sub118k\\submission_opus55_compiler.csv",
        arena_dir + "astra_newcodex_championship_v3\\checked_exchange.csv",
        arena_dir + "astra_newcodex_acd_lattice_v3\\submission_acd_lattice_v3.csv",
        arena_dir + "astra_max_official_b\\submission_official_astra_b.csv",
        arena_dir + "astra_max_official\\submission_official_astra.csv",
        arena_dir + "astra_alien_neural_beam_hij\\submission_alien_neural_hij.csv",
        arena_dir + "neon_radix_cpsat\\submission_neon_radix.csv",
        arena_dir + "moonshot_lattice_div\\submission_moonshot_lattice_div.csv",
        arena_dir + "sub_official_superfusion_v7.csv",
        arena_dir + "sub_official_superfusion_v6.csv",
    };

    int num_threads = 3;
    int max_puzzles = 1000;
    int max_rounds = 12;
    std::string override_in = "";
    std::vector<std::string> filter_ids;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) num_threads = std::min(3, std::stoi(argv[++i]));
        else if (a == "--max" && i + 1 < argc) max_puzzles = std::stoi(argv[++i]);
        else if (a == "--rounds" && i + 1 < argc) max_rounds = std::stoi(argv[++i]);
        else if (a == "--in" && i + 1 < argc) override_in = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) {
            std::stringstream ss(argv[++i]); std::string tok;
            while (std::getline(ss, tok, ',')) filter_ids.push_back(tok);
        }
    }

    auto t0 = Clock::now();
    auto puzzles = load_puzzles_csv(puzzles_path);

    // Load read-only numerical public lengths ONLY for telemetry comparison (NEVER programs!)
    std::unordered_map<std::string, int> pub_len_bench;
    {
        auto tmp_pub = load_submission_csv(pub_bench);
        for (const auto& [id, pr] : tmp_pub) pub_len_bench[id] = (int)pr.size();
    }

    // Load all 100% clean-room donors!
    std::vector<std::unordered_map<std::string, Program>> donors;
    if (!override_in.empty()) {
        donors.push_back(load_submission_csv(override_in));
    }
    for (const auto& dp : clean_donors) {
        std::ifstream chk(dp);
        if (chk.good()) {
            donors.push_back(load_submission_csv(dp));
        }
    }

    int v8_score = 0;
    auto& v8_ref = donors[override_in.empty() ? 0 : 1];
    for (const auto& p : puzzles) v8_score += (int)v8_ref[p.id].size();

    std::unordered_map<std::string, Program> best_subs = donors[0];
    int donor_min_score = 0;
    for (const auto& p : puzzles) {
        Program bp = donors[0][p.id];
        for (size_t d = 1; d < donors.size(); ++d) {
            auto it = donors[d].find(p.id);
            if (it != donors[d].end() && it->second.size() < bp.size() && verify_program(p, it->second)) {
                bp = it->second;
            }
        }
        best_subs[p.id] = std::move(bp);
        donor_min_score += (int)best_subs[p.id].size();
    }

    std::vector<int> work;
    if (filter_ids.empty()) {
        for (int i = 0; i < std::min<int>((int)puzzles.size(), max_puzzles); ++i) work.push_back(i);
    } else {
        std::unordered_set<std::string> fs(filter_ids.begin(), filter_ids.end());
        for (int i = 0; i < (int)puzzles.size(); ++i) if (fs.count(puzzles[i].id)) work.push_back(i);
    }

    std::cout << "=== 100% CLEAN-ROOM E-GRAPH + STEINER-DAG COMPILER (WAVE 1) ===\n"
              << "Clean-room donors loaded: " << donors.size() << "\n"
              << "Baseline superfusion_v8:  " << v8_score << "\n"
              << "Clean-room donor min:     " << donor_min_score << " (delta=" << (donor_min_score - v8_score) << ")\n"
              << "Work puzzles: " << work.size() << ", threads=" << num_threads << "\n" << std::flush;

    std::atomic<int> next_i{0}, done{0};
    std::atomic<int> s_dedup{0}, s_union{0}, s_alg{0}, s_w0{0}, s_w1{0}, s_w2{0}, s_w3{0}, s_w4{0}, s_w5{0}, s_steiner{0};
    std::atomic<int> tot_vset_hits{0}, tot_sched_fails{0}, tot_novel_saved{0};
    std::mutex io_mtx;

    auto worker = [&](int tid) {
        Rng rng(0xabcdef0123456789ULL ^ ((u64)(tid + 1) * 0x9e3779b97f4a7c15ULL));
        while (true) {
            int wi = next_i.fetch_add(1);
            if (wi >= (int)work.size()) break;
            const Puzzle& P = puzzles[work[wi]];
            Program cur = best_subs.at(P.id);
            int start_len = (int)cur.size();
            int vh = 0, sf = 0;

            // --- PASS 0: Exact Deduplication via Warm-Start Belady 48-Reg Scheduler ---
            {
                auto uvals = program_values(P, cur);
                if (uvals.size() < cur.size()) {
                    int bef = (int)cur.size();
                    if (try_commit_warm(P, uvals, cur, rng, vh, sf, 6, 24)) {
                        s_dedup += (bef - (int)cur.size());
                    }
                }
            }

            // --- PASS 1: Multi-Lineage Clean-Room Union E-Graph Extraction ---
            {
                std::unordered_set<u64> u_all;
                std::vector<std::unordered_set<u64>> vsets;
                for (size_t d = 0; d < donors.size(); ++d) {
                    auto it = donors[d].find(P.id);
                    if (it == donors[d].end()) continue;
                    if ((int)it->second.size() > start_len + 20) continue;
                    auto vs = program_values(P, it->second);
                    std::unordered_set<u64> st(vs.begin(), vs.end());
                    bool dup = false;
                    for (const auto& prev : vsets) if (prev == st) { dup = true; break; }
                    if (!dup) {
                        vsets.push_back(std::move(st));
                        for (u64 v : vs) u_all.insert(v);
                        if (vsets.size() >= 4 || u_all.size() >= 650) break;
                    }
                }
                if (vsets.size() >= 2 && u_all.size() <= 750) {
                    std::vector<u64> u_vec(u_all.begin(), u_all.end());
                    std::vector<u64> ext;
                    if (extract_egraph_steiner(P, u_vec, (int)cur.size(), ext, rng, 10)) {
                        int bef = (int)cur.size();
                        if (try_commit_warm(P, ext, cur, rng, vh, sf, 4, 6)) {
                            s_union += (bef - (int)cur.size());
                        }
                    }
                }
            }

            // --- PASS 2, 3, 4: Iterated Algebraic E-Graph + All-Weapons Sniper + Multi-Target Steiner Hubs! ---
            for (int rnd = 0; rnd < max_rounds; ++rnd) {
                bool improved_rnd = false;

                // PASS 2: Algebraic E-Graph Saturation (on round 0 and whenever something improved)
                if (rnd == 0 || rnd == 3) {
                    int bef = (int)cur.size();
                    if (pass_algebraic_egraph(P, cur, rng, vh, sf)) {
                        s_alg += (bef - (int)cur.size());
                        improved_rnd = true;
                    }
                }

                // PASS 3: All-Weapons Quotient-Remainder + 2-Product + Exact-Div + S1*S1 +- V2 + W_free Sniper
                {
                    DagModel dag;
                    dag.build(P, cur);
                    std::vector<int> roots;
                    for (int x : dag.topo) if (dag.priv_cone[x].size() >= 2) roots.push_back(x);
                    std::sort(roots.begin(), roots.end(), [&](int a, int b) {
                        return dag.priv_cone[a].size() > dag.priv_cone[b].size();
                    });

                    FastPool pool;
                    std::vector<CandidateMove> moves;
                    int roots_tried = 0;
                    for (int r : roots) {
                        if (++roots_tried > 32) break;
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

                        if (search_root_all_weapons(pool, dag.vals[r], c_priv, moves, 3)) {
                            bool hit = false;
                            for (const auto& mv : moves) {
                                std::vector<u8> skip(dag.N, 0);
                                for (int u : dag.priv_cone[r]) skip[u] = 1;
                                if (mv.drop_free) {
                                    if (int* dp = dag.v2i.find(mv.drop_free)) skip[*dp] = 1;
                                }
                                std::vector<u64> cand;
                                for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) cand.push_back(dag.vals[i]);
                                for (u64 v : mv.add_vals) {
                                    bool is_s = false; for (u64 s : P.starts) if (s == v) { is_s = true; break; }
                                    if (!is_s) cand.push_back(v);
                                }
                                int bef = (int)cur.size();
                                if (try_commit_warm(P, cand, cur, rng, vh, sf, 4, 5)) {
                                    int g = bef - (int)cur.size();
                                    if (mv.weapon == 0) s_w0 += g;
                                    else if (mv.weapon == 1) s_w1 += g;
                                    else if (mv.weapon == 2) s_w2 += g;
                                    else if (mv.weapon == 3) s_w3 += g;
                                    else if (mv.weapon == 4) s_w4 += g;
                                    else s_w5 += g;
                                    hit = true;
                                    improved_rnd = true;
                                    break;
                                }
                            }
                            if (hit) break; // rebuild DAG and re-cascade!
                        }
                    }
                }

                // PASS 4: Multi-Target Steiner Hub Contraction (when Pass 3 plateaus!)
                if (!improved_rnd) {
                    int bef = (int)cur.size();
                    if (pass_multi_target_steiner(P, cur, rng, vh, sf)) {
                        s_steiner += (bef - (int)cur.size());
                        improved_rnd = true;
                    }
                }

                if (!improved_rnd) break;
            }

            tot_vset_hits += vh;
            tot_sched_fails += sf;
            int gain = start_len - (int)cur.size();
            tot_novel_saved += gain;
            int d = ++done;

            std::lock_guard<std::mutex> lk(io_mtx);
            if (gain > 0) best_subs[P.id] = std::move(cur);
            if (work.size() <= 40 || gain >= 3 || d % 50 == 0 || d == (int)work.size()) {
                double el = std::chrono::duration<double>(Clock::now() - t0).count();
                if (work.size() <= 40 || gain >= 3) {
                    int pl = pub_len_bench[P.id];
                    std::cout << "  [" << P.id << "] " << start_len << " -> " << best_subs[P.id].size()
                              << " (save=" << gain << ", pub_bench=" << pl
                              << ", gap=" << ((int)best_subs[P.id].size() - pl) << ")\n" << std::flush;
                }
                if (d % 50 == 0 || d == (int)work.size()) {
                    std::cout << "[Prog " << d << "/" << work.size() << " " << std::fixed << std::setprecision(1) << el << "s]"
                              << " novel_saved=" << tot_novel_saved.load()
                              << " | dedup=" << s_dedup << " union=" << s_union << " alg=" << s_alg
                              << " W0=" << s_w0 << " W1=" << s_w1 << " W2=" << s_w2
                              << " W3=" << s_w3 << " W4=" << s_w4 << " W5=" << s_w5
                              << " steiner=" << s_steiner
                              << " (vset=" << tot_vset_hits << ", sf=" << tot_sched_fails << ")\n" << std::flush;
                }
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < num_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    int final_score = 0, beats_pub = 0, ties_pub = 0;
    for (const auto& p : puzzles) {
        int l = (int)best_subs[p.id].size();
        final_score += l;
        if (l < pub_len_bench[p.id]) beats_pub++;
        else if (l == pub_len_bench[p.id]) ties_pub++;
    }
    double el = std::chrono::duration<double>(Clock::now() - t0).count();
    std::cout << "\n=== CLEAN-ROOM WAVE 1 COMPLETE in " << std::fixed << std::setprecision(1) << el << "s ===\n"
              << "Baseline superfusion_v8: " << v8_score << "\n"
              << "Clean-room donor min:    " << donor_min_score << "\n"
              << "FINAL 100% CLEAN-ROOM:   " << final_score << " (saved " << (v8_score - final_score)
              << " vs v8, " << (donor_min_score - final_score) << " novel!)\n"
              << "vs public benchmark (123788): beats=" << beats_pub << ", ties=" << ties_pub << "\n"
              << "Pass breakdown: dedup=" << s_dedup << " union=" << s_union << " alg=" << s_alg
              << " W0=" << s_w0 << " W1=" << s_w1 << " W2=" << s_w2
              << " W3=" << s_w3 << " W4=" << s_w4 << " W5=" << s_w5
              << " steiner=" << s_steiner << "\n";

    write_submission_csv(out_path, puzzles, best_subs);
    std::cout << "Wrote " << out_path << "\n";
    return 0;
}
