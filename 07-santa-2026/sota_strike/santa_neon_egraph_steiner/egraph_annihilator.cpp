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
// Warm-Start Schedule Hints
// ============================================================================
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

// ============================================================================
// Exact Minimal Closure Pruning
// ============================================================================
static bool prune_minimal(const Puzzle& P, const std::vector<u64>& cand_nonstarts,
                          std::vector<u64>& minimal_out, Rng& rng, int prune_trials = 5) {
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

static bool try_commit(const Puzzle& P, const std::vector<u64>& cand_nonstarts,
                       Program& best_prog, Rng& rng, int& vh, int& sf,
                       int prune_trials = 5, int sched_restarts = 6) {
    std::vector<u64> minimal;
    if (!prune_minimal(P, cand_nonstarts, minimal, rng, prune_trials)) return false;
    if (minimal.size() >= best_prog.size()) return false;
    vh++;
    FlatMap<int> hpos;
    FlatMap<std::pair<u64, u64>> hder;
    build_hints(P, best_prog, hpos, hder);

    DagScheduler sched(P);
    if (!sched.build_from_values(minimal)) { sf++; return false; }
    Program out;
    if (sched.schedule(out, rng, sched_restarts, 25000, &hpos, &hder)) {
        if (out.size() < best_prog.size() && verify_program(P, out)) {
            best_prog = std::move(out);
            return true;
        }
    }
    sf++;
    return false;
}

// ============================================================================
// SharedBasePool: Build V1(V) ONCE per DAG with source tracking -> O(1) blocking!
// ============================================================================
struct SharedPool {
    struct Entry {
        u64 val;
        u16 s1a, s1b, s2a, s2b;
        u8 nsrc, overflow;
    };
    static constexpr size_t L1_WORDS = 8192;
    static constexpr u32 L1_MASK = (u32)(L1_WORDS * 64 - 1);
    u64 l1[L1_WORDS];

    u64 L = 0;
    std::vector<u64> P;
    std::vector<DivMagic> Pmag;
    std::vector<u64> Plim;
    std::vector<double> Pinv;
    FlatMap<int> inP;

    std::vector<Entry> entries;
    FlatMap<int> v2idx;

    // Sorted S1 (contains ALL of P U V1(P) — filtered dynamically by blocked[]!)
    std::vector<u64> S1;
    std::vector<int> S1_eid; // -1 - p_idx if in P, else entry index in entries[]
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

    void build(const std::vector<u64>& dag_vals, u64 limit) {
        L = limit;
        P = dag_vals;
        int n = (int)P.size();
        Pmag.resize(n); Plim.resize(n); Pinv.resize(n);
        inP.init(n + 32);
        for (int i = 0; i < n; ++i) {
            Pmag[i] = make_magic(P[i]);
            Plim[i] = L / P[i];
            Pinv[i] = 1.0 / (double)P[i];
            bool cr = false; inP.get_or_create(P[i], i, cr);
        }
        entries.clear();
        entries.reserve((size_t)n * n * 2);
        v2idx.init((size_t)n * n * 2 + 512);
        std::memset(l1, 0, sizeof(l1));

        auto add_e = [&](u64 v, int i, int j) {
            if (inP.find(v)) return;
            bool cr = false;
            int idx = (int)entries.size();
            int& slot = v2idx.get_or_create(v, idx, cr);
            if (cr) {
                entries.push_back({v, (u16)i, (u16)j, 0, 0, 1, 0});
                l1_add(v);
            } else {
                Entry& e = entries[slot];
                if ((e.s1a == i && e.s1b == j) || (e.nsrc > 1 && e.s2a == i && e.s2b == j)) return;
                if (e.nsrc == 1) { e.s2a = (u16)i; e.s2b = (u16)j; e.nsrc = 2; }
                else e.overflow = 1;
            }
        };

        for (int i = 0; i < n; ++i) {
            u64 a = P[i];
            for (int j = 0; j <= i; ++j) {
                inv_ops_fast(a, P[j], L, Pmag[i], Pmag[j], Plim[j], [&](u64 v) { add_e(v, i, j); });
            }
        }
        if (!inP.find(1) && n > 0) add_e(1, 0, 0);

        // Build sorted S1 + S1_eid via radix bucket sort!
        size_t tot = (size_t)n + entries.size();
        std::vector<std::pair<u64, int>> raw;
        raw.reserve(tot);
        for (int i = 0; i < n; ++i) raw.push_back({P[i], -1 - i});
        for (int i = 0; i < (int)entries.size(); ++i) raw.push_back({entries[i].val, i});

        bkt.assign((64 << MB) + 2, 0);
        std::vector<u16> keys(tot);
        for (size_t i = 0; i < tot; ++i) { int k = bkt_key(raw[i].first); keys[i] = (u16)k; bkt[k + 1]++; }
        for (size_t i = 1; i < bkt.size(); ++i) bkt[i] += bkt[i - 1];
        std::vector<u32> pos = bkt;
        std::vector<std::pair<u64, int>> sorted(tot);
        for (size_t i = 0; i < tot; ++i) sorted[pos[keys[i]]++] = raw[i];
        for (size_t b = 0; b + 1 < bkt.size(); ++b) {
            size_t lo = bkt[b], hi = bkt[b + 1];
            if (hi - lo < 2) continue;
            std::sort(sorted.begin() + lo, sorted.begin() + hi,
                      [](const auto& x, const auto& y) { return x.first < y.first; });
        }
        S1.resize(tot); S1_eid.resize(tot);
        for (size_t i = 0; i < tot; ++i) { S1[i] = sorted[i].first; S1_eid[i] = sorted[i].second; }
    }

    inline bool valid_P(int pidx, const std::vector<u8>& blk) const { return !blk[pidx]; }
    inline bool valid_entry(int eid, const std::vector<u8>& blk) const {
        const Entry& e = entries[eid];
        if (!blk[e.s1a] && !blk[e.s1b]) return true;
        if (e.nsrc > 1 && !blk[e.s2a] && !blk[e.s2b]) return true;
        if (e.overflow) {
            DivMagic dmv = make_magic(e.val);
            for (size_t i = 0; i < P.size(); ++i) {
                if (blk[i]) continue;
                bool ok = false;
                inv_ops_fast(e.val, P[i], L, dmv, Pmag[i], Plim[i], [&](u64 other) {
                    if (ok) return;
                    const int* jp = inP.find(other);
                    if (jp && !blk[*jp]) ok = true;
                });
                if (ok) return true;
            }
        }
        return false;
    }
    inline bool valid_s1_idx(size_t si, const std::vector<u8>& blk) const {
        int id = S1_eid[si];
        return id < 0 ? !blk[-1 - id] : valid_entry(id, blk);
    }
    inline bool has_P(u64 v, const std::vector<u8>& blk) const {
        const int* ip = inP.find(v);
        return ip && !blk[*ip];
    }
    inline bool has_V1(u64 v, const std::vector<u8>& blk) const {
        if (!l1_may(v)) return false;
        const int* ip = v2idx.find(v);
        return ip && valid_entry(*ip, blk);
    }
    inline bool has_P_or_V1(u64 v, const std::vector<u8>& blk) const {
        return has_P(v, blk) || has_V1(v, blk);
    }
    inline size_t lb(u64 y) const {
        if (y == 0) return 0;
        int k = bkt_key(y); size_t i = bkt[k], e = bkt[k + 1];
        while (i < e && S1[i] < y) ++i;
        return i;
    }
    inline u64 find_v2_wit(u64 v, const std::vector<u8>& blk) const {
        if (v == 0 || v > L) return 0;
        DivMagic dmv = make_magic(v);
        u64 hit = 0;
        for (size_t i = 0; i < P.size() && !hit; ++i) {
            if (blk[i]) continue;
            inv_ops_fast(v, P[i], L, dmv, Pmag[i], Plim[i], [&](u64 w) {
                if (!hit && w != v && has_V1(w, blk)) hit = w;
            });
        }
        return hit;
    }
};

// ============================================================================
// DAG Structure with Exact Private Cones & Consumer Lists
// ============================================================================
struct DagModel {
    std::vector<u64> vals;
    int k = 0, N = 0;
    FlatMap<int> v2i;
    std::vector<u8> isT;
    std::vector<int> da, db;
    std::vector<int> topo;
    std::vector<std::vector<int>> users;
    std::vector<std::vector<int>> priv_cone; // removable non-target private intermediates of x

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
        for (u64 t : P.targets) if (int* idp = v2i.find(t)) isT[*idp] = 1;
        users.assign(N, {});
        for (int x : topo) {
            users[da[x]].push_back(x);
            if (db[x] != da[x]) users[db[x]].push_back(x);
        }
        priv_cone.assign(N, {});
        for (int x : topo) {
            auto& cone = priv_cone[x];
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

    // Compute ALL removable nodes when a set of roots Rset are temporarily un-derived
    // (i.e. every non-start, non-target node whose ONLY transitive consumers are inside Rset!)
    void multi_root_freed(const std::vector<int>& Rset, std::vector<int>& freed_out) const {
        freed_out.clear();
        std::vector<int> rem(N, 0);
        for (int i = 0; i < N; ++i) rem[i] = (int)users[i].size();
        std::vector<u8> inR(N, 0);
        for (int r : Rset) inR[r] = 1;
        std::vector<int> q;
        auto dec = [&](int u) {
            if (u < k || isT[u] || inR[u]) return;
            if (--rem[u] == 0) { freed_out.push_back(u); q.push_back(u); }
        };
        for (int r : Rset) {
            dec(da[r]); if (db[r] != da[r]) dec(db[r]);
        }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            dec(da[q[qi]]);
            if (db[q[qi]] != da[q[qi]]) dec(db[q[qi]]);
        }
    }
};

// ============================================================================
// Multi-Decomposition Collector: Collects BOTH strictly-shorter (< max_new)
// AND equal-cost (== max_new) alternative decompositions of target T!
// Super fast because SharedPool is built ONCE per DAG!
// ============================================================================
struct Decomp {
    std::vector<u64> helpers; // new non-P intermediates (NOT including T)
};

static void collect_decomps(const SharedPool& sp, const std::vector<u8>& blk,
                            u64 T, int max_helpers, std::vector<Decomp>& out,
                            int max_keep = 24, int v2_cap = 160, bool allow_extra_base = false,
                            const std::vector<u64>* extra_P = nullptr) {
    out.clear();
    if (max_helpers < 0) return;
    const u64 L = sp.L;
    const size_t np = sp.P.size();
    const auto& S = sp.S1;
    const size_t ns = S.size();

    auto is_avail_P = [&](u64 v) -> bool {
        if (sp.has_P(v, blk)) return true;
        if (extra_P) for (u64 e : *extra_P) if (e == v) return true;
        return false;
    };
    auto is_avail_V1 = [&](u64 v) -> bool {
        if (sp.has_V1(v, blk)) return true;
        if (extra_P && !extra_P->empty()) {
            DivMagic dmv = make_magic(v);
            for (u64 e : *extra_P) {
                if (e == v) return false;
                DivMagic dme = make_magic(e);
                bool ok = false;
                inv_ops_w(v, e, L, dmv, dme, [&](u64 o) { if (!ok && is_avail_P(o)) ok = true; });
                if (ok) return true;
            }
        }
        return false;
    };

    int best_sz = max_helpers + 1;
    auto add_decomp = [&](std::initializer_list<u64> vals) {
        std::vector<u64> h;
        h.reserve(6);
        for (u64 v : vals) {
            if (v == 0 || v > L || v == T || is_avail_P(v)) continue;
            if (std::find(h.begin(), h.end(), v) == h.end()) h.push_back(v);
        }
        int sz = (int)h.size();
        if (sz > max_helpers) return;
        if (sz < best_sz) {
            best_sz = sz;
            // If we found strictly better than max_helpers, keep it first!
            out.insert(out.begin(), {std::move(h)});
            if ((int)out.size() > max_keep) out.resize(max_keep);
            return;
        }
        if ((int)out.size() >= max_keep) return;
        std::sort(h.begin(), h.end());
        for (const auto& prev : out) if (prev.helpers == h) return;
        out.push_back({std::move(h)});
    };

    // Cost 0: T in V1!
    if (is_avail_V1(T)) { add_decomp({}); return; }
    if (max_helpers == 0) return;

    DivMagic dmT = make_magic(T);

    // Cost 1: R1(T) cap V1
    std::vector<u64> r1;
    r1.reserve(np * 3);
    for (size_t i = 0; i < np; ++i) {
        if (blk[i]) continue;
        inv_ops_fast(T, sp.P[i], L, dmT, sp.Pmag[i], sp.Plim[i], [&](u64 y) {
            if (y == T || is_avail_P(y)) return;
            if (is_avail_V1(y)) add_decomp({y});
            r1.push_back(y);
        });
    }
    if (extra_P) {
        for (u64 e : *extra_P) {
            if (e == T) continue;
            DivMagic dme = make_magic(e);
            inv_ops_w(T, e, L, dmT, dme, [&](u64 y) {
                if (y == T || is_avail_P(y)) return;
                if (is_avail_V1(y)) add_decomp({y});
                r1.push_back(y);
            });
        }
    }
    if (best_sz <= 1 || max_helpers <= 1) return;

    // Cost 2: Exhaustive Horner3 + Near-T SPLIT(1,1)
    {
        size_t pos = sp.lb(T);
        for (size_t j = (pos > 20 ? pos - 20 : 0); j < std::min(ns, pos + 20) && (int)out.size() < max_keep; ++j) {
            if (!sp.valid_s1_idx(j, blk)) continue;
            u64 u = S[j]; if (u == T) continue;
            u64 r = (u > T) ? (u - T) : (T - u);
            if (is_avail_P(r) || is_avail_V1(r)) add_decomp({u, r});
        }
    }
    if (best_sz > 2) {
        std::sort(r1.begin(), r1.end());
        r1.erase(std::unique(r1.begin(), r1.end()), r1.end());
        for (u64 y : r1) {
            if (best_sz <= 2 && (int)out.size() >= max_keep) break;
            DivMagic dmY = make_magic(y);
            for (size_t j = 0; j < np; ++j) {
                if (blk[j]) continue;
                inv_ops_fast(y, sp.P[j], L, dmY, sp.Pmag[j], sp.Plim[j], [&](u64 s) {
                    if (s != y && s != T && is_avail_V1(s)) add_decomp({s, y});
                });
            }
        }
    }
    if (best_sz <= 2 || max_helpers <= 2) return;

    // Cost 2..5: Near-Product Scan (A in P, B in S1) AND (A in S1, B in S1)
    struct NC { u64 R, prod, A, B; u8 base; };
    std::vector<NC> q_v2;
    q_v2.reserve(2048);

    // 1. A in P, B in S1 (6 valid neighbors around T / A!)
    for (size_t i = 0; i < np; ++i) {
        if (blk[i]) continue;
        u64 A = sp.P[i]; if (A < 2) continue;
        u64 q = T / A; if (q < 2) continue;
        u64 limA = sp.Plim[i];
        size_t j = sp.lb(q);
        // Step up and down finding valid neighbors
        auto try_b = [&](u64 B) {
            if (B < 2 || B > limA) return;
            u64 prod = A * B;
            u8 cb = is_avail_P(B) ? 0 : 1;
            if (prod == T) { add_decomp({B}); return; }
            u64 R = (prod > T) ? (prod - T) : (T - prod);
            u8 base = cb + (is_avail_P(prod) ? 0 : 1);
            if (base > max_helpers) return;
            if (is_avail_P(R) || R == B) add_decomp({B, prod});
            else if (base + 1 <= max_helpers && is_avail_V1(R)) add_decomp({B, prod, R});
            else if (base + 2 <= max_helpers) q_v2.push_back({R, prod, A, B, base});
        };
        int got = 0;
        for (size_t k = j; k < ns && got < 4; ++k) if (sp.valid_s1_idx(k, blk)) { try_b(S[k]); ++got; }
        got = 0;
        for (size_t k = j; k-- > 0 && got < 4; ) if (sp.valid_s1_idx(k, blk)) { try_b(S[k]); ++got; }
    }

    // 2. Two-pointer S1 x S1 scan!
    if (max_helpers >= 3 && ns >= 32) {
        u64 sqT = (u64)std::sqrt((long double)T) + 2;
        size_t i_lo = sp.lb(2);
        size_t i_hi = std::min(sp.lb(sqT), ns);
        if (i_lo < i_hi) {
            size_t j = std::min(sp.lb(T / S[i_lo] + 1), ns - 1);
            u64 r_thr = (T >> 11) + 1000000ULL;
            if (i_hi - i_lo > 2000) {
                double est = 120.0 * (double)T / ((double)(i_hi - i_lo) * (double)ns / 20.0);
                if (est < (double)r_thr) r_thr = (u64)std::max(1e6, est * 10.0);
            }
            for (size_t i = i_lo; i < i_hi; ++i) {
                if (!sp.valid_s1_idx(i, blk)) continue;
                u64 A = S[i];
                u64 q = T / A;
                while (j > 0 && S[j] > q) --j;
                u64 limA = L / A;
                u8 ca = (sp.S1_eid[i] < 0) ? 0 : 1;
                auto chk = [&](size_t bi) {
                    if (!sp.valid_s1_idx(bi, blk)) return;
                    u64 B = S[bi]; if (B < 2 || B > limA) return;
                    u64 prod = A * B;
                    u8 cb = (B == A || sp.S1_eid[bi] < 0) ? 0 : 1;
                    if (prod == T) { add_decomp({A, B}); return; }
                    u64 R = (prod > T) ? (prod - T) : (T - prod);
                    u8 base = ca + cb + 1;
                    if (base > max_helpers) return;
                    if (is_avail_P(R) || R == A || R == B) add_decomp({A, B, prod});
                    else if (base + 1 <= max_helpers && is_avail_V1(R)) add_decomp({A, B, prod, R});
                    else if (R < r_thr && base + 2 <= max_helpers) q_v2.push_back({R, prod, A, B, base});
                };
                if (S[j] <= q) chk(j);
                if (j + 1 < ns) chk(j + 1);
                if (j > 0) chk(j - 1);
                if (j + 2 < ns) chk(j + 2);
            }
        }
    }

    // 3. Top smallest R's for R in V2!
    if (!q_v2.empty() && max_helpers >= 3) {
        size_t keep = std::min<size_t>(q_v2.size(), (size_t)v2_cap);
        if (q_v2.size() > keep) {
            std::nth_element(q_v2.begin(), q_v2.begin() + keep, q_v2.end(),
                             [](const NC& x, const NC& y) { return x.R < y.R; });
            q_v2.resize(keep);
        }
        std::sort(q_v2.begin(), q_v2.end(), [](const NC& x, const NC& y) { return x.R < y.R; });
        for (const auto& nc : q_v2) {
            if ((int)out.size() >= max_keep && best_sz < max_helpers) break;
            if (nc.base + 2 > max_helpers) continue;
            if (u64 wit = sp.find_v2_wit(nc.R, blk)) {
                add_decomp({nc.A, nc.B, nc.prod, wit, nc.R});
            }
        }
    }

    // 4. Exhaustive Quotient-Remainder T = X +- (A*B) +- R (fast!)
    if (allow_extra_base && max_helpers >= 3 && best_sz >= max_helpers) {
        for (size_t xi = 0; xi < np && best_sz >= max_helpers; ++xi) {
            if (blk[xi]) continue;
            u64 X = sp.P[xi]; if (X == T) continue;
            u64 D = (T > X) ? (T - X) : (X - T); if (D < 4) continue;
            double dD = (double)D;
            for (size_t ai = 0; ai < np; ++ai) {
                if (blk[ai]) continue;
                u64 A = sp.P[ai]; if (A < 2 || A > D) continue;
                u64 q = (u64)(dD * sp.Pinv[ai]);
                while ((u128)q * A > D) --q;
                while ((u128)(q + 1) * A <= D) ++q;
                u64 limA = sp.Plim[ai];
                for (int dq = 0; dq <= 1; ++dq) {
                    u64 B = q + dq; if (B < 2 || B > limA) continue;
                    bool bP = is_avail_P(B), bV1 = !bP && is_avail_V1(B);
                    if (!bP && !bV1) continue;
                    u64 prod = A * B;
                    u64 R = (dq == 0) ? (D - prod) : (prod - D);
                    if (R == 0) { add_decomp({B, prod}); continue; }
                    u64 link = (T > X) ? (dq == 0 ? (X <= L - R ? X + R : prod + R) : (X > R ? X - R : prod - R))
                                       : (dq == 0 ? (X > R ? X - R : prod + R) : (X <= L - R ? X + R : prod - R));
                    if (link == 0 || link > L) continue;
                    if (is_avail_P(R)) add_decomp({B, prod, link});
                    else if (max_helpers >= 4 && is_avail_V1(R)) add_decomp({B, prod, R, link});
                }
            }
        }
    }
}

// ============================================================================
// Main Optimization Loop per Puzzle:
//   ENGINE A: Fast Single-Root Direct Sniper (< c_priv)
//   ENGINE B: SHARED-NODE ANNIHILATION (targets u=2,3 shared hubs m!)
//   ENGINE C: E-GRAPH EQUAL-COST COLLISION CONTRACTION (cross-root shared h!)
// ============================================================================
struct Stats {
    std::atomic<int> s_single{0}, s_annihil{0}, s_collision{0}, vh{0}, sf{0};
};

static int optimize_puzzle_annihilator(const Puzzle& P, Program& cur, Rng& rng, Stats& st,
                                       double max_secs = 4.0) {
    auto t0 = Clock::now();
    int start_len = (int)cur.size();
    int vh = 0, sf = 0;

    for (int round = 0; round < 40; ++round) {
        if (std::chrono::duration<double>(Clock::now() - t0).count() > max_secs) break;
        DagModel dag;
        dag.build(P, cur);
        SharedPool sp;
        sp.build(dag.vals, P.limit);

        bool improved = false;

        // ====================================================================
        // ENGINE A + C COMBINED: Scan ALL roots (priv_cone >= 1), collect
        // strictly-shorter AND equal-cost decompositions in ONE SINGLE PASS!
        // ====================================================================
        std::vector<int> roots;
        for (int x : dag.topo) if (!dag.priv_cone[x].empty()) roots.push_back(x);
        std::sort(roots.begin(), roots.end(), [&](int a, int b) {
            return dag.priv_cone[a].size() > dag.priv_cone[b].size();
        });

        struct EqualRef { int root_idx; int dec_idx; };
        std::vector<std::vector<Decomp>> all_decomps(roots.size());
        std::unordered_map<u64, std::vector<EqualRef>> helper_collisions;
        std::vector<u8> blk(dag.N, 0);

        int lim_r = std::min<int>((int)roots.size(), 45);
        for (int ri = 0; ri < lim_r; ++ri) {
            if (std::chrono::duration<double>(Clock::now() - t0).count() > max_secs) break;
            int r = roots[ri];
            int c_priv = (int)dag.priv_cone[r].size();
            std::fill(blk.begin(), blk.end(), 0);
            blk[r] = 1;
            for (int u : dag.priv_cone[r]) blk[u] = 1;
            for (int x : dag.topo) if (blk[dag.da[x]] || blk[dag.db[x]]) blk[x] = 1;

            collect_decomps(sp, blk, dag.vals[r], c_priv, all_decomps[ri], 20, 140, c_priv >= 3);

            // ENGINE A: Immediate strictly shorter single-root hit!
            for (const auto& d : all_decomps[ri]) {
                if ((int)d.helpers.size() < c_priv) {
                    std::vector<u8> skip(dag.N, 0);
                    for (int u : dag.priv_cone[r]) skip[u] = 1;
                    std::vector<u64> cand;
                    for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) cand.push_back(dag.vals[i]);
                    for (u64 hv : d.helpers) cand.push_back(hv);
                    int bef = (int)cur.size();
                    if (try_commit(P, cand, cur, rng, vh, sf, 5, 6)) {
                        st.s_single += (bef - (int)cur.size());
                        improved = true;
                        break;
                    }
                }
            }
            if (improved) break;

            // Index equal-cost decompositions for ENGINE C (cross-root E-Graph collision!)
            for (int di = 0; di < (int)all_decomps[ri].size(); ++di) {
                if ((int)all_decomps[ri][di].helpers.size() != c_priv) continue;
                for (u64 hv : all_decomps[ri][di].helpers) {
                    auto& vec = helper_collisions[hv];
                    if (vec.empty() || vec.back().root_idx != ri) vec.push_back({ri, di});
                }
            }
        }
        if (improved) continue;

        // ENGINE C: Check ALL E-Graph Helper Collisions across >= 2 DIFFERENT roots!
        if (!helper_collisions.empty()) {
            std::vector<std::pair<int, u64>> hits;
            for (const auto& [hv, refs] : helper_collisions) {
                if (refs.size() >= 2) hits.push_back({(int)refs.size(), hv});
            }
            std::sort(hits.rbegin(), hits.rend());
            for (size_t hi = 0; hi < std::min<size_t>(hits.size(), 40); ++hi) {
                u64 hv = hits[hi].second;
                const auto& refs = helper_collisions[hv];
                // Check pair/group of non-overlapping roots
                std::vector<u8> skip(dag.N, 0);
                std::vector<u64> add_h;
                int applied = 0;
                for (const auto& ref : refs) {
                    int r = roots[ref.root_idx];
                    // Skip if r itself is inside an already-skipped cone!
                    if (skip[r]) continue;
                    bool overlap = false;
                    for (int u : dag.priv_cone[r]) if (skip[u]) { overlap = true; break; }
                    if (overlap) continue;
                    for (int u : dag.priv_cone[r]) skip[u] = 1;
                    for (u64 x : all_decomps[ref.root_idx][ref.dec_idx].helpers) add_h.push_back(x);
                    applied++;
                }
                if (applied < 2) continue;
                std::vector<u64> cand;
                for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) cand.push_back(dag.vals[i]);
                for (u64 x : add_h) cand.push_back(x);
                int bef = (int)cur.size();
                if (try_commit(P, cand, cur, rng, vh, sf, 6, 8)) {
                    st.s_collision += (bef - (int)cur.size());
                    improved = true;
                    break;
                }
            }
        }
        if (improved) continue;

        // ====================================================================
        // ENGINE B: SHARED-NODE ANNIHILATION!
        // Pick shared non-target hubs m with 2 <= |users[m]| <= 3!
        // Replace m's 2-3 direct consumers simultaneously WITHOUT m -> ANNIHILATES m + anc(m)!
        // ====================================================================
        std::vector<std::pair<int, int>> shared_hubs; // (freed_size, m)
        for (int m : dag.topo) {
            if (dag.isT[m]) continue;
            size_t nu = dag.users[m].size();
            if (nu < 2 || nu > 3) continue;
            // Quick estimate of freed nodes: 1 + priv_cone[m] + sum priv_cone[z]
            std::vector<int> freed;
            dag.multi_root_freed(dag.users[m], freed);
            if (!freed.empty()) shared_hubs.push_back({(int)freed.size(), m});
        }
        // Sort by largest freed count (highest leverage!) with mild shuffle in ties
        std::sort(shared_hubs.rbegin(), shared_hubs.rend());

        int lim_h = std::min<int>((int)shared_hubs.size(), 50);
        for (int hi = 0; hi < lim_h; ++hi) {
            if (std::chrono::duration<double>(Clock::now() - t0).count() > max_secs) break;
            int m = shared_hubs[hi].second;
            const auto& consumers = dag.users[m];
            std::vector<int> freed;
            dag.multi_root_freed(consumers, freed);
            int total_freed = (int)freed.size();
            if (total_freed < 1) continue;

            // Compute blocked mask: consumers + freed + transitive dependents of consumers!
            std::fill(blk.begin(), blk.end(), 0);
            for (int u : freed) blk[u] = 1;
            for (int z : consumers) blk[z] = 1;
            for (int x : dag.topo) if (blk[dag.da[x]] || blk[dag.db[x]]) blk[x] = 1;

            // Sequential snowball re-synthesis of consumers with TOTAL budget <= total_freed - 1!
            int budget = total_freed - 1;
            std::vector<u64> added_so_far;
            bool ok = true;
            // Order consumers by smallest priv_cone first (easy ones first, or largest first)
            std::vector<int> ord = consumers;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                return dag.priv_cone[a].size() < dag.priv_cone[b].size();
            });

            for (size_t ci = 0; ci < ord.size(); ++ci) {
                int z = ord[ci];
                if (budget < 0) { ok = false; break; }
                int c_cap = std::min(budget, (int)dag.priv_cone[z].size() + 1);
                std::vector<Decomp> decs;
                collect_decomps(sp, blk, dag.vals[z], c_cap, decs, 4, 80, false, &added_so_far);
                if (decs.empty()) { ok = false; break; }
                // Pick shortest decomposition (decs[0] is shortest!)
                const auto& best_d = decs[0];
                if ((int)best_d.helpers.size() > budget) { ok = false; break; }
                budget -= (int)best_d.helpers.size();
                for (u64 hv : best_d.helpers) added_so_far.push_back(hv);
                added_so_far.push_back(dag.vals[z]); // z itself is now available for subsequent consumers!
            }

            if (ok) {
                std::vector<u8> skip(dag.N, 0);
                for (int u : freed) skip[u] = 1;
                std::vector<u64> cand;
                for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) cand.push_back(dag.vals[i]);
                for (u64 hv : added_so_far) {
                    bool is_s = false; for (u64 s : P.starts) if (s == hv) { is_s = true; break; }
                    if (!is_s) cand.push_back(hv);
                }
                int bef = (int)cur.size();
                if (try_commit(P, cand, cur, rng, vh, sf, 6, 8)) {
                    st.s_annihil += (bef - (int)cur.size());
                    improved = true;
                    break;
                }
            }
        }

        if (!improved) break;
    }

    st.vh += vh;
    st.sf += sf;
    return start_len - (int)cur.size();
}

int main(int argc, char** argv) {
    std::string puzzles_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv";
    std::string arena_dir    = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\official_arena\\";
    std::string pub_bench    = "D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\zikuanqi-santa\\submission.csv";
    std::string out_path     = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_egraph_steiner\\submission_cleanroom_annihil.csv";

    std::vector<std::string> clean_donors = {
        arena_dir + "sub_official_superfusion_v8.csv",
        arena_dir + "astra_grand_hybrid_v4_sub125k\\pressure3.csv",
        arena_dir + "neon_bank_mitm\\submission_neon_bank_mitm.csv",
        arena_dir + "astra_theorem_b_rust_sub118k\\finish.csv",
        arena_dir + "claude_opus55_compiler_sub118k\\submission_opus55_compiler.csv",
        arena_dir + "astra_newcodex_championship_v3\\checked_exchange.csv",
    };

    int num_threads = 3;
    double secs = 3.0;
    std::string in_override = "";
    std::vector<std::string> filter_ids;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) num_threads = std::min(3, std::stoi(argv[++i]));
        else if (a == "--secs" && i + 1 < argc) secs = std::stod(argv[++i]);
        else if (a == "--in" && i + 1 < argc) in_override = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) {
            std::stringstream ss(argv[++i]); std::string tok;
            while (std::getline(ss, tok, ',')) filter_ids.push_back(tok);
        }
    }

    auto t0 = Clock::now();
    auto puzzles = load_puzzles_csv(puzzles_path);
    std::unordered_map<std::string, int> pub_len;
    { auto tmp = load_submission_csv(pub_bench); for (auto& [k, v] : tmp) pub_len[k] = (int)v.size(); }

    std::unordered_map<std::string, Program> subs;
    if (!in_override.empty()) {
        subs = load_submission_csv(in_override);
    } else {
        subs = load_submission_csv(clean_donors[0]);
        for (size_t d = 1; d < clean_donors.size(); ++d) {
            std::ifstream chk(clean_donors[d]);
            if (!chk.good()) continue;
            auto sd = load_submission_csv(clean_donors[d]);
            for (const auto& p : puzzles) {
                if (sd[p.id].size() < subs[p.id].size() && verify_program(p, sd[p.id])) subs[p.id] = sd[p.id];
            }
        }
    }

    int start_tot = 0;
    for (const auto& p : puzzles) start_tot += (int)subs[p.id].size();

    std::vector<int> work;
    if (filter_ids.empty()) {
        for (int i = 0; i < (int)puzzles.size(); ++i) work.push_back(i);
    } else {
        std::unordered_set<std::string> fs(filter_ids.begin(), filter_ids.end());
        for (int i = 0; i < (int)puzzles.size(); ++i) if (fs.count(puzzles[i].id)) work.push_back(i);
    }

    std::cout << "=== 100% CLEAN-ROOM E-GRAPH ANNIHILATOR + COLLISION STEINER ===\n"
              << "Start=" << start_tot << ", work=" << work.size() << " puzzles, secs=" << secs
              << ", threads=" << num_threads << "\n" << std::flush;

    Stats st;
    std::atomic<int> next_i{0}, done{0}, tot_saved{0};
    std::mutex io_mtx;

    auto worker = [&](int tid) {
        Rng rng(0x2468ace013579bdfULL ^ ((u64)(tid + 1) * 0x9e3779b97f4a7c15ULL));
        while (true) {
            int wi = next_i.fetch_add(1);
            if (wi >= (int)work.size()) break;
            const Puzzle& P = puzzles[work[wi]];
            Program cur = subs.at(P.id);
            int orig = (int)cur.size();
            int gain = optimize_puzzle_annihilator(P, cur, rng, st, secs);
            tot_saved += gain;
            int d = ++done;
            std::lock_guard<std::mutex> lk(io_mtx);
            if (gain > 0) subs[P.id] = std::move(cur);
            if (work.size() <= 40 || gain >= 2 || d % 50 == 0 || d == (int)work.size()) {
                double el = std::chrono::duration<double>(Clock::now() - t0).count();
                if (work.size() <= 40 || gain >= 2) {
                    std::cout << "  [" << P.id << "] " << orig << " -> " << subs[P.id].size()
                              << " (save=" << gain << ", pub_bench=" << pub_len[P.id] << ")\n" << std::flush;
                }
                if (d % 50 == 0 || d == (int)work.size()) {
                    std::cout << "[Prog " << d << "/" << work.size() << " " << std::fixed << std::setprecision(1) << el << "s]"
                              << " saved=" << tot_saved.load()
                              << " (single=" << st.s_single << ", annihil=" << st.s_annihil
                              << ", collision=" << st.s_collision
                              << " | vh=" << st.vh << ", sf=" << st.sf << ")\n" << std::flush;
                }
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < num_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    int final_tot = 0, beats_pub = 0, ties_pub = 0;
    for (const auto& p : puzzles) {
        int l = (int)subs[p.id].size();
        final_tot += l;
        if (l < pub_len[p.id]) beats_pub++;
        else if (l == pub_len[p.id]) ties_pub++;
    }
    double el = std::chrono::duration<double>(Clock::now() - t0).count();
    std::cout << "\n=== ANNIHILATOR COMPLETE in " << std::fixed << std::setprecision(1) << el << "s ===\n"
              << "Start: " << start_tot << " -> Final: " << final_tot << " (saved=" << (start_tot - final_tot) << ")\n"
              << "Breakdown: single=" << st.s_single << ", annihil=" << st.s_annihil
              << ", collision=" << st.s_collision << " (vh=" << st.vh << ", sf=" << st.sf << ")\n"
              << "vs public benchmark (123788): beats=" << beats_pub << ", ties=" << ties_pub << "\n";
    write_submission_csv(out_path, puzzles, subs);
    return 0;
}
