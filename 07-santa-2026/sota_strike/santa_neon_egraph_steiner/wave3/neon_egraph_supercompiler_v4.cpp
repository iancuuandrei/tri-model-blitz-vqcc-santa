#include <numeric>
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
    tris.reserve(N * 5);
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

static FILE* g_rawout = nullptr;
static std::mutex g_raw_mtx;

static bool try_commit(const Puzzle& P, const std::vector<u64>& cand_nonstarts,
                       Program& best_prog, Rng& rng, int& vh, int& sf,
                       int prune_trials = 6, int sched_restarts = 8, bool allow_equal = false) {
    std::vector<u64> minimal;
    if (!prune_minimal(P, cand_nonstarts, minimal, rng, prune_trials)) return false;
    if (allow_equal ? (minimal.size() > best_prog.size()) : (minimal.size() >= best_prog.size())) return false;
    if (!allow_equal) vh++;
    FlatMap<int> hpos;
    FlatMap<std::pair<u64, u64>> hder;
    build_hints(P, best_prog, hpos, hder);

    DagScheduler sched(P);
    if (!sched.build_from_values(minimal)) { if (!allow_equal) {
        sf++;
        if (g_rawout && (int)minimal.size() < (int)best_prog.size()) {
            std::lock_guard<std::mutex> lk(g_raw_mtx);
            fprintf(g_rawout, "U %s %d %d", P.id.c_str(), (int)best_prog.size(), (int)minimal.size());
            for (u64 v : minimal) fprintf(g_rawout, " %llu", (unsigned long long)v);
            fprintf(g_rawout, "\n");
            fflush(g_rawout);
        }
    } return false; }
    Program out;
    int remat_bud = allow_equal ? 0 : std::max(0, (int)best_prog.size() - 1 - (int)minimal.size());
    if (sched.schedule(out, rng, allow_equal ? 6 : std::max(sched_restarts, 14), allow_equal ? 22000 : 55000, &hpos, &hder, remat_bud)) {
        bool ok_sz = allow_equal ? (out.size() <= best_prog.size()) : (out.size() < best_prog.size());
        if (ok_sz && verify_program(P, out)) {
            best_prog = std::move(out);
            return true;
        }
    }
    if (!allow_equal) sf++;
    return false;
}

struct SharedPool {
    struct Entry { u64 val; u16 s1a, s1b, s2a, s2b; u8 nsrc, overflow; };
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
    std::vector<u64> S1;
    std::vector<int> S1_eid;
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
        L = limit; P = dag_vals;
        int n = (int)P.size();
        Pmag.resize(n); Plim.resize(n); Pinv.resize(n);
        inP.init(n + 32);
        for (int i = 0; i < n; ++i) {
            Pmag[i] = make_magic(P[i]); Plim[i] = L / P[i]; Pinv[i] = 1.0 / (double)P[i];
            bool cr = false; inP.get_or_create(P[i], i, cr);
        }
        entries.clear(); entries.reserve((size_t)n * n * 2);
        v2idx.init((size_t)n * n * 2 + 512);
        std::memset(l1, 0, sizeof(l1));
        auto add_e = [&](u64 v, int i, int j) {
            if (inP.find(v)) return;
            bool cr = false; int idx = (int)entries.size();
            int& slot = v2idx.get_or_create(v, idx, cr);
            if (cr) { entries.push_back({v, (u16)i, (u16)j, 0, 0, 1, 0}); l1_add(v); }
            else {
                Entry& e = entries[slot];
                if ((e.s1a == i && e.s1b == j) || (e.nsrc > 1 && e.s2a == i && e.s2b == j)) return;
                if (e.nsrc == 1) { e.s2a = (u16)i; e.s2b = (u16)j; e.nsrc = 2; }
                else e.overflow = 1;
            }
        };
        for (int i = 0; i < n; ++i) {
            u64 a = P[i];
            for (int j = 0; j <= i; ++j)
                inv_ops_fast(a, P[j], L, Pmag[i], Pmag[j], Plim[j], [&](u64 v) { add_e(v, i, j); });
        }
        if (!inP.find(1) && n > 0) add_e(1, 0, 0);
        size_t tot = (size_t)n + entries.size();
        std::vector<std::pair<u64, int>> raw; raw.reserve(tot);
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
        int id = S1_eid[si]; return id < 0 ? !blk[-1 - id] : valid_entry(id, blk);
    }
    inline bool has_P(u64 v, const std::vector<u8>& blk) const {
        const int* ip = inP.find(v); return ip && !blk[*ip];
    }
    inline bool has_V1(u64 v, const std::vector<u8>& blk) const {
        if (!l1_may(v)) return false;
        const int* ip = v2idx.find(v); return ip && valid_entry(*ip, blk);
    }
    inline size_t lb(u64 y) const {
        if (y == 0) return 0;
        int k = bkt_key(y); size_t i = bkt[k], e = bkt[k + 1];
        while (i < e && S1[i] < y) ++i;
        return i;
    }
    inline u64 find_v2_wit(u64 v, const std::vector<u8>& blk) const {
        if (v == 0 || v > L) return 0;
        DivMagic dmv = make_magic(v); u64 hit = 0;
        for (size_t i = 0; i < P.size() && !hit; ++i) {
            if (blk[i]) continue;
            inv_ops_fast(v, P[i], L, dmv, Pmag[i], Plim[i], [&](u64 w) {
                if (!hit && w != v && has_V1(w, blk)) hit = w;
            });
        }
        return hit;
    }
};

struct DagModel {
    std::vector<u64> vals;
    int k = 0, N = 0;
    FlatMap<int> v2i;
    std::vector<u8> isT;
    std::vector<int> da, db, topo;
    std::vector<char> dop;
    std::vector<std::vector<int>> users, priv_cone;

    void build(const Puzzle& P, const Program& prog) {
        vals.clear(); v2i.init(P.starts.size() + prog.size() + 32);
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
                vals.push_back(v); da.push_back(*v2i.find(x)); db.push_back(*v2i.find(y));
                dop.push_back(ins.op); topo.push_back(id);
            }
        }
        N = (int)vals.size(); isT.assign(N, 0);
        for (u64 t : P.targets) if (int* idp = v2i.find(t)) isT[*idp] = 1;
        users.assign(N, {});
        for (int x : topo) { users[da[x]].push_back(x); if (db[x] != da[x]) users[db[x]].push_back(x); }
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
                dec(da[q[qi]]); if (db[q[qi]] != da[q[qi]]) dec(db[q[qi]]);
            }
        }
    }

    void collect_ac_free(u64 L, const std::vector<u8>& blk,
                         std::vector<std::pair<u64, int>>& ac_out) const {
        ac_out.clear();
        for (int p : topo) {
            if (blk[p] || isT[p] || users[p].size() != 1) continue;
            int w = users[p][0]; if (blk[w]) continue;
            int a = da[p], b = db[p]; if (blk[a] || blk[b]) continue;
            int c = (da[w] == p) ? db[w] : da[w]; if (c == p || blk[c]) continue;
            u64 va = vals[a], vb = vals[b], vc = vals[c];
            char op1 = dop[p], op2 = dop[w];
            bool pl = (da[w] == p);
            auto emit = [&](u64 cand) {
                if (cand >= 1 && cand <= L && cand != vals[p] && !v2i.find(cand)) ac_out.push_back({cand, p});
            };
            if ((op1 == '+' || op1 == '-') && (op2 == '+' || op2 == '-')) {
                if (op1 == '+' && op2 == '+') { if (va <= L - vc) emit(va + vc); if (vb <= L - vc) emit(vb + vc); }
                else if (op1 == '+' && op2 == '-' && pl) {
                    if (va > vc) emit(va - vc); else if (vc > va) emit(vc - va);
                    if (vb > vc) emit(vb - vc); else if (vc > vb) emit(vc - vb);
                } else if (op1 == '+' && op2 == '-' && !pl) {
                    if (vc > va) emit(vc - va); if (vc > vb) emit(vc - vb);
                } else if (op1 == '-' && op2 == '+') {
                    if (va <= L - vc) emit(va + vc);
                    if (vb > vc) emit(vb - vc); else if (vc > vb) emit(vc - vb);
                } else if (op1 == '-' && op2 == '-' && pl) {
                    if (va > vc) emit(va - vc); if (vb <= L - vc) emit(vb + vc);
                } else if (op1 == '-' && op2 == '-' && !pl) {
                    if (vc <= L - vb) emit(vc + vb);
                    if (vc > va) emit(vc - va); else if (va > vc) emit(va - vc);
                }
            }
            if (op1 == '*' && op2 == '*') {
                if ((u128)va * vc <= L) emit(va * vc); if ((u128)vb * vc <= L) emit(vb * vc);
            } else if (op1 == '*' && op2 == '/' && pl) {
                if (va % vc == 0) emit(va / vc); if (vb % vc == 0) emit(vb / vc);
            } else if (op1 == '/' && op2 == '*') {
                if ((u128)va * vc <= L) emit(va * vc); if (vc % vb == 0) emit(vc / vb);
            } else if (op1 == '/' && op2 == '/' && pl) {
                if ((u128)vb * vc <= L) emit(vb * vc); if (va % vc == 0) emit(va / vc);
            }
        }
    }
};

struct SubSol {
    int cost = 99;
    std::vector<u64> vals;
};

static bool solve_subtarget(const SharedPool& sp, const std::vector<u8>& blk,
                            u64 Q, int max_h, SubSol& out) {
    out.cost = 99; out.vals.clear();
    if (Q == 0 || Q > sp.L) return false;
    if (sp.has_P(Q, blk)) { out.cost = 0; return true; }
    if (max_h <= 0) return false;
    if (sp.has_V1(Q, blk)) { out.cost = 1; out.vals = {Q}; return true; }
    if (max_h <= 1) return false;

    const u64 L = sp.L;
    const size_t np = sp.P.size();
    const auto& S = sp.S1;
    const size_t ns = S.size();

    if (u64 w = sp.find_v2_wit(Q, blk)) { out.cost = 2; out.vals = {w, Q}; return true; }

    {
        size_t pos = sp.lb(Q);
        for (size_t j = (pos > 10 ? pos - 10 : 0); j < std::min(ns, pos + 10); ++j) {
            if (!sp.valid_s1_idx(j, blk)) continue;
            u64 u = S[j]; if (u == Q) continue;
            u64 r = (u > Q) ? (u - Q) : (Q - u);
            bool uP = (sp.S1_eid[j] < 0);
            bool rP = sp.has_P(r, blk), rV1 = !rP && sp.has_V1(r, blk);
            if (!rP && !rV1) continue;
            int c = 1 + (uP ? 0 : 1) + (rP ? 0 : 1);
            if (c <= max_h && c < out.cost) {
                out.cost = c; out.vals.clear();
                if (!uP) out.vals.push_back(u);
                if (!rP && r != u) out.vals.push_back(r);
                out.vals.push_back(Q);
                if (c <= 2) return true;
            }
        }
    }

    if (Q <= (1ULL << 44) && out.cost > 2) {
        std::vector<u64> divs;
        u64 sq = (u64)std::sqrt((long double)Q) + 1;
        get_divisors(Q, divs, sq, 512);
        for (u64 A : divs) {
            if (A < 2) continue;
            u64 B = Q / A;
            bool aP = sp.has_P(A, blk), aV1 = !aP && sp.has_V1(A, blk);
            if (!aP && !aV1) continue;
            bool bP = sp.has_P(B, blk), bV1 = !bP && sp.has_V1(B, blk);
            if (!bP && !bV1) continue;
            int c = 1 + (aV1 ? 1 : 0) + ((bV1 && B != A) ? 1 : 0);
            if (c <= max_h && c < out.cost) {
                out.cost = c; out.vals.clear();
                if (aV1) out.vals.push_back(A);
                if (bV1 && B != A) out.vals.push_back(B);
                out.vals.push_back(Q);
                if (c <= 2) return true;
            }
        }
    }
    if (max_h <= 2 || out.cost <= 2) return out.cost <= max_h;

    for (size_t i = 0; i < np; ++i) {
        if (blk[i]) continue;
        u64 A = sp.P[i]; if (A < 2) continue;
        u64 q = Q / A; if (q < 2) continue;
        u64 limA = sp.Plim[i];
        size_t j = sp.lb(q);
        auto try_b = [&](u64 B, bool bP) {
            if (B < 2 || B > limA) return;
            u64 prod = A * B;
            if (prod == Q) {
                int c = 1 + (bP ? 0 : 1);
                if (c <= max_h && c < out.cost) {
                    out.cost = c; out.vals.clear();
                    if (!bP) out.vals.push_back(B);
                    out.vals.push_back(Q);
                }
                return;
            }
            u64 R = (prod > Q) ? (prod - Q) : (Q - prod);
            bool pP = sp.has_P(prod, blk);
            bool rP = sp.has_P(R, blk) || R == B;
            bool rV1 = !rP && sp.has_V1(R, blk);
            if (!rP && !rV1) return;
            int c = 1 + (bP ? 0 : 1) + (pP ? 0 : 1) + (rP ? 0 : 1);
            if (c <= max_h && c < out.cost) {
                out.cost = c; out.vals.clear();
                if (!bP) out.vals.push_back(B);
                if (!pP) out.vals.push_back(prod);
                if (!rP && R != B) out.vals.push_back(R);
                out.vals.push_back(Q);
            }
        };
        int got = 0;
        for (size_t k = j; k < ns && got < 3; ++k) if (sp.valid_s1_idx(k, blk)) { try_b(S[k], sp.S1_eid[k] < 0); ++got; }
        got = 0;
        for (size_t k = j; k-- > 0 && got < 3; ) if (sp.valid_s1_idx(k, blk)) { try_b(S[k], sp.S1_eid[k] < 0); ++got; }
        if (out.cost <= 3) return true;
    }

    if (out.cost > 3 && max_h >= 3) {
        DivMagic dmQ = make_magic(Q);
        for (size_t i = 0; i < np && out.cost > 3; ++i) {
            if (blk[i]) continue;
            inv_ops_fast(Q, sp.P[i], L, dmQ, sp.Pmag[i], sp.Plim[i], [&](u64 y) {
                if (out.cost <= 3 || y == Q || sp.has_P(y, blk)) return;
                if (u64 s = sp.find_v2_wit(y, blk)) { out.cost = 3; out.vals = {s, y, Q}; }
            });
        }
    }
    return out.cost <= max_h;
}

enum Weapon : u8 { W_BASE = 0, W_MOD = 1, W_DIVLIFT = 2, W_PROD2 = 3, W_AC = 4, W_SQ = 5, W_FORQ = 6, W_HUB = 7, W_BILIN = 8 };

struct Decomp {
    std::vector<u64> helpers;
    int ac_drop_idx = -1;
    Weapon weapon = W_BASE;
};

static void collect_decomps_v2(const SharedPool& sp, const std::vector<u8>& blk,
                               u64 T, int max_helpers, std::vector<Decomp>& out,
                               int max_keep = 20, bool deep_weapons = true,
                               const std::vector<std::pair<u64, int>>* ac_free = nullptr) {
    out.clear();
    if (max_helpers < 0) return;
    const u64 L = sp.L;
    const size_t np = sp.P.size();
    const auto& S = sp.S1;
    const size_t ns = S.size();

    int best_sz = max_helpers + 1;
    auto add_decomp_vec = [&](const std::vector<u64>& raw, Weapon w, int ac_drop = -1) {
        std::vector<u64> h; h.reserve(raw.size());
        for (u64 v : raw) {
            if (v == 0 || v > L || v == T || sp.has_P(v, blk)) continue;
            if (std::find(h.begin(), h.end(), v) == h.end()) h.push_back(v);
        }
        int eff = (int)h.size() - (ac_drop >= 0 ? 1 : 0);
        if (eff > max_helpers) return;
        std::sort(h.begin(), h.end());
        if (eff < best_sz) {
            best_sz = eff;
            out.insert(out.begin(), {std::move(h), ac_drop, w});
            if ((int)out.size() > max_keep) out.resize(max_keep);
            return;
        }
        if ((int)out.size() >= max_keep) return;
        for (const auto& prev : out) if (prev.helpers == h && prev.ac_drop_idx == ac_drop) return;
        out.push_back({std::move(h), ac_drop, w});
    };
    auto add_decomp = [&](std::initializer_list<u64> il, Weapon w, int ac_drop = -1) {
        std::vector<u64> v(il); add_decomp_vec(v, w, ac_drop);
    };

    if (sp.has_V1(T, blk)) { add_decomp({}, W_BASE); return; }
    DivMagic dmT = make_magic(T);

    if (ac_free && !ac_free->empty()) {
        for (const auto& [pa, drop_idx] : *ac_free) {
            if (pa == T) continue;
            DivMagic dmpa = make_magic(pa);
            inv_ops_w(T, pa, L, dmT, dmpa, [&](u64 o) {
                if (sp.has_P(o, blk)) add_decomp({pa}, W_AC, drop_idx);
                else if (max_helpers >= 1 && sp.has_V1(o, blk)) add_decomp({pa, o}, W_AC, drop_idx);
            });
        }
    }
    if (max_helpers == 0 || best_sz == 0) return;

    std::vector<u64> r1; r1.reserve(np * 3);
    for (size_t i = 0; i < np; ++i) {
        if (blk[i]) continue;
        inv_ops_fast(T, sp.P[i], L, dmT, sp.Pmag[i], sp.Plim[i], [&](u64 y) {
            if (y == T || sp.has_P(y, blk)) return;
            if (sp.has_V1(y, blk)) add_decomp({y}, W_BASE);
            r1.push_back(y);
        });
    }
    if (best_sz <= 1 || max_helpers <= 1) return;

    {
        size_t pos = sp.lb(T);
        for (size_t j = (pos > 16 ? pos - 16 : 0); j < std::min(ns, pos + 16); ++j) {
            if (!sp.valid_s1_idx(j, blk)) continue;
            u64 u = S[j]; if (u == T) continue;
            u64 r = (u > T) ? (u - T) : (T - u);
            if (sp.has_P(r, blk) || sp.has_V1(r, blk)) add_decomp({u, r}, W_BASE);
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
                    if (s != y && s != T && sp.has_V1(s, blk)) add_decomp({s, y}, W_BASE);
                });
            }
        }
    }
    if (best_sz <= 2 || max_helpers <= 2) return;

    // WEAPON W1: 60-BIT MODULAR-DIVISOR FACTOR-PEEL (T = q * D +- E)
    if (deep_weapons) {
        struct ModCand { u64 q, D, E, qD; u8 c_pre; };
        std::vector<ModCand> mod_q; mod_q.reserve(512);
        {
            std::vector<u64> divs;
            get_divisors(T, divs, T / 2, 1024);
            for (u64 D : divs) {
                if (D < 2 || D >= T) continue;
                bool dP = sp.has_P(D, blk), dV1 = !dP && sp.has_V1(D, blk);
                if (!dP && !dV1) continue;
                u64 q = T / D; u8 c_pre = dV1 ? 1 : 0;
                if (sp.has_P(q, blk) || sp.has_V1(q, blk)) add_decomp({D, q}, W_MOD);
                else if (c_pre < max_helpers) mod_q.push_back({q, D, 0, 0, c_pre});
            }
        }
        for (size_t ei = 0; ei < np; ++ei) {
            if (blk[ei]) continue;
            u64 E = sp.P[ei]; if (E == T) continue;
            u64 u1 = (T <= L - E) ? (T + E) : 0;
            u64 u2 = (T > E) ? (T - E) : (E - T);
            for (size_t di = 0; di < np; ++di) {
                if (blk[di]) continue;
                u64 D = sp.P[di]; if (D < 2) continue;
                u64 q;
                if (u1 >= 2 * D && exact_div(u1, D, sp.Pmag[di], q) && q >= 2 && q < T) {
                    if (sp.has_P(q, blk) || sp.has_V1(q, blk)) add_decomp({q, u1}, W_MOD);
                    else if (1 < max_helpers) mod_q.push_back({q, D, E, u1, 1});
                }
                if (u2 >= 2 * D && exact_div(u2, D, sp.Pmag[di], q) && q >= 2 && q < T) {
                    if (sp.has_P(q, blk) || sp.has_V1(q, blk)) add_decomp({q, u2}, W_MOD);
                    else if (1 < max_helpers) mod_q.push_back({q, D, E, u2, 1});
                }
            }
        }
        {
            size_t lo = sp.lb(6);
            size_t hi = std::min(ns, sp.lb(std::min<u64>(T / 2, 1ULL << 35)));
            size_t span = (hi > lo) ? (hi - lo) : 0;
            size_t step = (span > 28000) ? (span / 28000) : 1;
            for (size_t si = lo; si < hi; si += step) {
                if (!sp.valid_s1_idx(si, blk)) continue;
                u64 D = S[si]; u8 cD = (sp.S1_eid[si] < 0) ? 0 : 1;
                u64 r = T % D;
                if (r == 0) {
                    u64 q = T / D;
                    if (sp.has_P(q, blk) || sp.has_V1(q, blk)) add_decomp({D, q}, W_MOD);
                    else if (cD < max_helpers) mod_q.push_back({q, D, 0, 0, cD});
                } else {
                    bool rP = sp.has_P(r, blk), rV1 = !rP && sp.has_V1(r, blk);
                    if (rP || rV1) {
                        u64 qD = T - r, q = qD / D;
                        u8 c_pre = cD + (rV1 ? 1 : 0) + (sp.has_P(qD, blk) ? 0 : 1);
                        if (sp.has_P(q, blk) || sp.has_V1(q, blk)) add_decomp({D, r, q, qD}, W_MOD);
                        else if (c_pre < max_helpers && q >= 2) mod_q.push_back({q, D, r, qD, c_pre});
                    }
                    u64 r2 = D - r;
                    if (T <= L - r2) {
                        bool r2P = sp.has_P(r2, blk), r2V1 = !r2P && sp.has_V1(r2, blk);
                        if (r2P || r2V1) {
                            u64 qD = T + r2, q = qD / D;
                            u8 c_pre = cD + (r2V1 ? 1 : 0) + (sp.has_P(qD, blk) ? 0 : 1);
                            if (sp.has_P(q, blk) || sp.has_V1(q, blk)) add_decomp({D, r2, q, qD}, W_MOD);
                            else if (c_pre < max_helpers && q >= 2) mod_q.push_back({q, D, r2, qD, c_pre});
                        }
                    }
                }
            }
        }
        if (max_helpers >= 4 && best_sz >= max_helpers) {
            std::vector<u64> smallE;
            for (size_t i = 0; i < np; ++i) if (!blk[i] && sp.P[i] != T) smallE.push_back(sp.P[i]);
            std::sort(smallE.begin(), smallE.end());
            if (smallE.size() > 40) { std::vector<u64> mixE(smallE.begin(), smallE.begin()+24); size_t st = smallE.size()/16; for (size_t k=24; k<smallE.size() && mixE.size()<40; k+=std::max<size_t>(1,st)) mixE.push_back(smallE[k]); smallE = std::move(mixE); }
            std::vector<u64> divs;
            for (u64 E : smallE) {
                for (int sgn = 0; sgn < 2; ++sgn) {
                    u64 U = (sgn == 0) ? (T <= L - E ? T + E : 0) : (T > E ? T - E : E - T);
                    if (U < 12) continue;
                    get_divisors(U, divs, U / 2, 256);
                    for (u64 D : divs) {
                        if (D < 4 || D >= U || !sp.has_V1(D, blk)) continue;
                        u64 q = U / D;
                        if (sp.has_P(q, blk) || sp.has_V1(q, blk)) add_decomp({D, q, U}, W_MOD);
                        else if (2 < max_helpers) mod_q.push_back({q, D, E, U, 2});
                    }
                }
            }
        }
        if (!mod_q.empty()) {
            auto score_mq = [](const ModCand& m) -> double {
                return (double)m.c_pre * 12.0 + std::log2((double)m.q + 1.0);
            };
            size_t keep = std::min<size_t>(mod_q.size(), 120);
            if (mod_q.size() > keep) {
                std::nth_element(mod_q.begin(), mod_q.begin() + keep, mod_q.end(),
                                 [&](const ModCand& a, const ModCand& b) { return score_mq(a) < score_mq(b); });
                mod_q.resize(keep);
            }
            std::sort(mod_q.begin(), mod_q.end(),
                      [&](const ModCand& a, const ModCand& b) { return score_mq(a) < score_mq(b); });
            SubSol ss;
            for (const auto& m : mod_q) {
                int rem = std::min(4, max_helpers - (int)m.c_pre);
                if (rem <= 0) continue;
                if (solve_subtarget(sp, blk, m.q, rem, ss)) {
                    std::vector<u64> hv = ss.vals;
                    if (m.D) hv.push_back(m.D);
                    if (m.E) hv.push_back(m.E);
                    if (m.qD) hv.push_back(m.qD);
                    add_decomp_vec(hv, W_MOD);
                }
            }
        }
    }

    // WEAPON W2: EXACT-DIVISION LIFT (T = TD / D)
    if (deep_weapons && max_helpers >= 2) {
        std::vector<std::pair<u64, u8>> lift_divs;
        for (size_t i = 0; i < np; ++i)
            if (!blk[i] && sp.P[i] >= 2 && T <= sp.Plim[i]) lift_divs.push_back({sp.P[i], 0});
        size_t hi_d = std::min(ns, sp.lb(129));
        for (size_t si = sp.lb(2); si < hi_d && lift_divs.size() < 96; ++si)
            if (sp.S1_eid[si] >= 0 && sp.valid_s1_idx(si, blk) && T <= L / S[si]) lift_divs.push_back({S[si], 1});
        for (const auto& [D, cD] : lift_divs) {
            u64 TD = T * D; int c_pre = 1 + cD;
            if (c_pre > max_helpers) continue;
            if (sp.has_V1(TD, blk)) { add_decomp({D, TD}, W_DIVLIFT); continue; }
            if (c_pre + 1 <= max_helpers) {
                if (u64 w = sp.find_v2_wit(TD, blk)) add_decomp({D, w, TD}, W_DIVLIFT);
            }
            if (c_pre + 2 <= max_helpers) {
                for (size_t ai = 0; ai < np; ++ai) {
                    if (blk[ai]) continue;
                    u64 A = sp.P[ai]; if (A < 2 || A == D) continue;
                    u64 q0 = TD / A; if (q0 == 0) continue;
                    for (int dq = 0; dq <= 1; ++dq) {
                        u64 q = q0 + dq; if (q < 1 || q > sp.Plim[ai]) continue;
                        bool qP = sp.has_P(q, blk), qV1 = !qP && sp.has_V1(q, blk);
                        if (!qP && !qV1) continue;
                        u64 prod = A * q;
                        if (prod == TD) { add_decomp({D, q, TD}, W_DIVLIFT); continue; }
                        u64 R = (prod > TD) ? (prod - TD) : (TD - prod);
                        if (sp.has_P(R, blk) || sp.has_V1(R, blk)) add_decomp({D, q, prod, R, TD}, W_DIVLIFT);
                        else if (R < (TD >> 12) && c_pre + 3 + (qV1 ? 1 : 0) <= max_helpers) {
                            if (u64 w = sp.find_v2_wit(R, blk)) add_decomp({D, q, prod, w, R, TD}, W_DIVLIFT);
                        }
                    }
                }
            }
        }
    }

    // WEAPON W3: DEEP PRODUCT-RESIDUAL (T = A*B +- R, T = A*B +- C*D, R-Recursion)
    struct NC { u64 R, prod, A, B; u8 base; };
    std::vector<NC> q_v2; q_v2.reserve(4096);

    for (size_t i = 0; i < np; ++i) {
        if (blk[i]) continue;
        u64 A = sp.P[i]; if (A < 2) continue;
        u64 q = T / A; if (q < 2) continue;
        u64 limA = sp.Plim[i]; size_t j = sp.lb(q);
        auto try_b = [&](u64 B, bool bP) {
            if (B < 2 || B > limA) return;
            u64 prod = A * B; u8 cb = bP ? 0 : 1;
            if (prod == T) { add_decomp({B}, W_BASE); return; }
            u64 R = (prod > T) ? (prod - T) : (T - prod);
            u8 base = cb + (sp.has_P(prod, blk) ? 0 : 1);
            if (base > max_helpers) return;
            if (sp.has_P(R, blk) || R == B) add_decomp({B, prod}, W_BASE);
            else if (base + 1 <= max_helpers && sp.has_V1(R, blk)) add_decomp({B, prod, R}, W_BASE);
            else if (base + 2 <= max_helpers) q_v2.push_back({R, prod, A, B, base});
        };
        int got = 0;
        for (size_t k = j; k < ns && got < 5; ++k) if (sp.valid_s1_idx(k, blk)) { try_b(S[k], sp.S1_eid[k] < 0); ++got; }
        got = 0;
        for (size_t k = j; k-- > 0 && got < 5; ) if (sp.valid_s1_idx(k, blk)) { try_b(S[k], sp.S1_eid[k] < 0); ++got; }
    }

    if (max_helpers >= 3 && ns >= 32) {
        u64 sqT = (u64)std::sqrt((long double)T) + 2;
        size_t i_lo = sp.lb(2), i_hi = std::min(sp.lb(sqT), ns);
        if (i_lo < i_hi) {
            size_t j = std::min(sp.lb(T / S[i_lo] + 1), ns - 1);
            u64 r_thr = (T >> 7) + 10000000ULL;
            if (i_hi - i_lo > 2000) {
                double est = 200.0 * (double)T / ((double)(i_hi - i_lo) * (double)ns / 20.0);
                if (est < (double)r_thr) r_thr = (u64)std::max(1e7, est * 40.0);
            }
            for (size_t i = i_lo; i < i_hi; ++i) {
                if (!sp.valid_s1_idx(i, blk)) continue;
                u64 A = S[i], q = T / A;
                while (j > 0 && S[j] > q) --j;
                u64 limA = L / A; u8 ca = (sp.S1_eid[i] < 0) ? 0 : 1;
                auto chk = [&](size_t bi) {
                    if (!sp.valid_s1_idx(bi, blk)) return;
                    u64 B = S[bi]; if (B < 2 || B > limA) return;
                    u64 prod = A * B; u8 cb = (B == A || sp.S1_eid[bi] < 0) ? 0 : 1;
                    if (prod == T) { add_decomp({A, B}, W_BASE); return; }
                    u64 R = (prod > T) ? (prod - T) : (T - prod);
                    u8 base = ca + cb + 1;
                    if (base > max_helpers) return;
                    if (sp.has_P(R, blk) || R == A || R == B) add_decomp({A, B, prod}, W_BASE);
                    else if (base + 1 <= max_helpers && sp.has_V1(R, blk)) add_decomp({A, B, prod, R}, W_BASE);
                    else if (R < r_thr && base + 2 <= max_helpers) q_v2.push_back({R, prod, A, B, base});
                };
                if (S[j] <= q) chk(j);
                if (j + 1 < ns) chk(j + 1);
                if (j > 0) chk(j - 1);
                if (j + 2 < ns) chk(j + 2);
            }
        }
    }

    if (!q_v2.empty() && max_helpers >= 3) {
        size_t keep = std::min<size_t>(q_v2.size(), deep_weapons ? 5200 : 350);
        if (q_v2.size() > keep) {
            std::nth_element(q_v2.begin(), q_v2.begin() + keep, q_v2.end(),
                             [](const NC& x, const NC& y) { return x.R < y.R; });
            q_v2.resize(keep);
        }
        std::sort(q_v2.begin(), q_v2.end(), [](const NC& x, const NC& y) { return x.R < y.R; });
        std::vector<u64> divs;
        int deep_r_tried = 0, prod_cd_tried = 0;
        for (const auto& nc : q_v2) {
            if (best_sz < max_helpers && (int)out.size() >= 4) break;
            if (nc.base + 2 <= max_helpers) {
                if (u64 wit = sp.find_v2_wit(nc.R, blk)) {
                    add_decomp({nc.A, nc.B, nc.prod, wit, nc.R}, W_BASE);
                    if (best_sz < max_helpers) break;
                    continue;
                }
            }
            if (deep_weapons && nc.base + 3 <= max_helpers && nc.R <= (1ULL << 44) && prod_cd_tried < 520) {
                prod_cd_tried++;
                u64 sq = (u64)std::sqrt((long double)nc.R) + 1;
                get_divisors(nc.R, divs, sq, 256);
                bool hit_cd = false;
                for (u64 C : divs) {
                    if (C < 2) continue;
                    u64 D = nc.R / C;
                    bool cP = sp.has_P(C, blk), cV1 = !cP && sp.has_V1(C, blk);
                    if (!cP && !cV1) continue;
                    bool dP = sp.has_P(D, blk), dV1 = !dP && sp.has_V1(D, blk);
                    if (!dP && !dV1) continue;
                    int tot = nc.base + 1 + (cV1 ? 1 : 0) + ((dV1 && D != C) ? 1 : 0);
                    if (tot <= max_helpers) {
                        add_decomp({nc.A, nc.B, nc.prod, C, D, nc.R}, W_PROD2);
                        hit_cd = true; break;
                    }
                }
                if (hit_cd) continue;
            }
            if (deep_weapons && nc.base + 3 <= max_helpers && deep_r_tried < 72) {
                deep_r_tried++;
                SubSol ss;
                int rem = std::min(4, max_helpers - (int)nc.base);
                if (solve_subtarget(sp, blk, nc.R, rem, ss)) {
                    std::vector<u64> hv = {nc.A, nc.B, nc.prod};
                    hv.insert(hv.end(), ss.vals.begin(), ss.vals.end());
                    add_decomp_vec(hv, W_PROD2);
                }
            }
        }
    }

    // WEAPON W_SQ: Near-Square & Shifted-Square Factorization: T = a*a +- r, T = a*(a+-k) +- r
    if (deep_weapons && max_helpers >= 2 && T >= 16) {
        u64 sqT = (u64)std::sqrt((long double)T);
        while ((u128)(sqT + 1) * (sqT + 1) <= T) ++sqT;
        while ((u128)sqT * sqT > T) --sqT;
        for (int delta = -32; delta <= 32; ++delta) {
            if (delta < 0 && sqT <= (u64)(-delta) + 1) continue;
            u64 a = (delta >= 0) ? (sqT + (u64)delta) : (sqT - (u64)(-delta));
            if (a < 2 || (u128)a * a > L) continue;
            bool aP = sp.has_P(a, blk), aV1 = !aP && sp.has_V1(a, blk);
            if (!aP && !aV1) continue;
            u64 a2 = a * a;
            u64 r = (T >= a2) ? (T - a2) : (a2 - T);
            if (r == 0) {
                add_decomp({a}, W_SQ);
            } else if (sp.has_P(r, blk)) {
                add_decomp({a, a2}, W_SQ);
            } else if (max_helpers >= 3 && sp.has_V1(r, blk)) {
                add_decomp({a, a2, r}, W_SQ);
            } else if (max_helpers >= 4) {
                if (u64 wit = sp.find_v2_wit(r, blk)) add_decomp({a, a2, wit, r}, W_SQ);
            }
            if (max_helpers >= 3 && std::abs(delta) <= 8) {
                for (size_t ki = 0; ki < np; ++ki) {
                    if (blk[ki]) continue;
                    u64 k = sp.P[ki];
                    if (k == 0 || k > 65536) continue;
                    for (int sgn = 0; sgn < 2; ++sgn) {
                        u64 b = (sgn == 0) ? (a + k) : (a > k ? a - k : 0);
                        if (b < 2 || b == a || (u128)a * b > L) continue;
                        u64 pr = a * b;
                        u64 rem = (T >= pr) ? (T - pr) : (pr - T);
                        if (rem == 0) add_decomp({a, b}, W_SQ);
                        else if (sp.has_P(rem, blk)) add_decomp({a, b, pr}, W_SQ);
                        else if (max_helpers >= 4 && sp.has_V1(rem, blk)) add_decomp({a, b, pr, rem}, W_SQ);
                    }
                }
            }
        }
    }

    // WEAPON W_FORQ: Forensic Target-Pair Shifted Quotient T = q * (X +- s) +- r (44.2% Santa target law!)
    if (deep_weapons && max_helpers >= 3 && T >= (1ULL << 20)) {
        std::vector<u64> bigP, smallP;
        bigP.reserve(64); smallP.reserve(64);
        for (size_t i = 0; i < np; ++i) {
            if (blk[i]) continue;
            u64 v = sp.P[i];
            if (v >= (1ULL << 14) && v < T) bigP.push_back(v);
            if (v >= 1 && v <= (1ULL << 19)) smallP.push_back(v);
        }
        std::sort(bigP.rbegin(), bigP.rend());
        if (bigP.size() > 42) bigP.resize(42);
        std::sort(smallP.begin(), smallP.end());
        if (smallP.size() > 48) smallP.resize(48);

        for (u64 X : bigP) {
            if (best_sz < max_helpers && (int)out.size() >= 6) break;
            for (u64 s : smallP) {
                if (s >= X) continue;
                for (int sgn = 0; sgn < 2; ++sgn) {
                    u64 D = (sgn == 0) ? (X + s) : (X - s);
                    if (D < 4 || D >= T || D > L) continue;
                    u64 q0 = T / D;
                    for (int dq = 0; dq <= 1; ++dq) {
                        u64 q = q0 + dq;
                        if (q < 2 || (u128)q * D > L) continue;
                        bool qP = sp.has_P(q, blk), qV1 = !qP && max_helpers >= 4 && sp.has_V1(q, blk);
                        if (!qP && !qV1) continue;
                        u64 pr = q * D;
                        u64 r = (T >= pr) ? (T - pr) : (pr - T);
                        if (r == 0) add_decomp({D, q}, W_FORQ);
                        else if (sp.has_P(r, blk)) add_decomp({D, q, pr}, W_FORQ);
                        else if (max_helpers >= 4 && sp.has_V1(r, blk)) add_decomp({D, q, pr, r}, W_FORQ);
                    }
                }
            }
        }
    }

    // WEAPON W5: Exhaustive Quotient-Remainder T = X +- (A*B) +- R for ALL (X, A) in P x P!
    if (deep_weapons && max_helpers >= 3 && best_sz >= max_helpers) {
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
                    bool bP = sp.has_P(B, blk), bV1 = !bP && sp.has_V1(B, blk);
                    if (!bP && !bV1) continue;
                    u64 prod = A * B;
                    u64 R = (dq == 0) ? (D - prod) : (prod - D);
                    if (R == 0) { add_decomp({B, prod}, W_PROD2); continue; }
                    u64 link = (T > X) ? (dq == 0 ? (X <= L - R ? X + R : prod + R) : (X > R ? X - R : prod - R))
                                       : (dq == 0 ? (X > R ? X - R : prod + R) : (X <= L - R ? X + R : prod - R));
                    if (link == 0 || link > L) continue;
                    if (sp.has_P(R, blk)) add_decomp({B, prod, link}, W_PROD2);
                    else if (max_helpers >= 4 && sp.has_V1(R, blk)) add_decomp({B, prod, R, link}, W_PROD2);
                }
            }
        }
    }
}

struct RipCandidate {
    std::vector<int> r_targets;
    std::vector<int> freed_all;
    int shared_gain = 0;
};

static void enumerate_target_cuts(const DagModel& dag, std::vector<RipCandidate>& out) {
    out.clear();
    std::unordered_set<u64> seen_rset;
    auto register_rset = [&](std::vector<int> rset) {
        if (rset.size() < 2 || rset.size() > 6) return;
        std::sort(rset.begin(), rset.end());
        rset.erase(std::unique(rset.begin(), rset.end()), rset.end());
        if (rset.size() < 2 || rset.size() > 6) return;
        u64 h = 14695981039346656037ULL;
        for (int r : rset) { h ^= mix64((u64)r); h *= 1099511628211ULL; }
        if (!seen_rset.insert(h).second) return;

        std::vector<int> rem(dag.N, 0);
        for (int i = 0; i < dag.N; ++i) rem[i] = (int)dag.users[i].size();
        std::vector<u8> inR(dag.N, 0);
        for (int r : rset) inR[r] = 1;
        std::vector<int> freed, q;
        auto dec = [&](int u) {
            if (u < dag.k || dag.isT[u] || inR[u]) return;
            if (--rem[u] == 0) { freed.push_back(u); q.push_back(u); }
        };
        for (int r : rset) { dec(dag.da[r]); if (dag.db[r] != dag.da[r]) dec(dag.db[r]); }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            dec(dag.da[q[qi]]);
            if (dag.db[q[qi]] != dag.da[q[qi]]) dec(dag.db[q[qi]]);
        }
        int sum_priv = 0;
        for (int r : rset) sum_priv += (int)dag.priv_cone[r].size();
        int sgain = (int)freed.size() - sum_priv;
        if (sgain >= 1 && !freed.empty()) out.push_back({std::move(rset), std::move(freed), sgain});
    };

    std::vector<u8> dead(dag.N, 0);
    for (int m : dag.topo) {
        if (dag.isT[m] || dag.users[m].size() < 2) continue;
        std::fill(dead.begin(), dead.end(), 0);
        dead[m] = 1;
        std::vector<int> rt;
        for (int x : dag.topo) {
            if (x <= m) continue;
            if (dead[dag.da[x]] || dead[dag.db[x]]) {
                if (dag.isT[x]) rt.push_back(x);
                else dead[x] = 1;
            }
        }
        if (rt.size() >= 2 && rt.size() <= 6) register_rset(std::move(rt));
    }
    for (int m : dag.topo) {
        if (dag.isT[m] || dag.users[m].size() != 2) continue;
        int u1 = dag.users[m][0], u2 = dag.users[m][1];
        if (dag.isT[u1] && dag.isT[u2]) register_rset({u1, u2});
    }
    // 3. High-Cone Target-Cluster Rip-Ups: top 2, 3, 4, 5 worst private-cone targets jointly!
    {
        std::vector<int> t_by_cone;
        for (int x : dag.topo) if (dag.isT[x] && !dag.priv_cone[x].empty()) t_by_cone.push_back(x);
        std::sort(t_by_cone.begin(), t_by_cone.end(), [&](int a, int b) {
            return dag.priv_cone[a].size() > dag.priv_cone[b].size();
        });
        for (int sz : {2, 3, 4, 5, 6}) {
            if ((int)t_by_cone.size() >= sz) {
                std::vector<int> cl(t_by_cone.begin(), t_by_cone.begin() + sz);
                std::sort(cl.begin(), cl.end());
                u64 h = 14695981039346656037ULL;
                for (int r : cl) { h ^= mix64((u64)r); h *= 1099511628211ULL; }
                if (seen_rset.insert(h).second) {
                    std::vector<int> rem(dag.N, 0);
                    for (int i = 0; i < dag.N; ++i) rem[i] = (int)dag.users[i].size();
                    std::vector<u8> inR(dag.N, 0);
                    for (int r : cl) inR[r] = 1;
                    std::vector<int> freed, q;
                    auto dec = [&](int u) {
                        if (u < dag.k || dag.isT[u] || inR[u]) return;
                        if (--rem[u] == 0) { freed.push_back(u); q.push_back(u); }
                    };
                    for (int r : cl) { dec(dag.da[r]); if (dag.db[r] != dag.da[r]) dec(dag.db[r]); }
                    for (size_t qi = 0; qi < q.size(); ++qi) {
                        dec(dag.da[q[qi]]);
                        if (dag.db[q[qi]] != dag.da[q[qi]]) dec(dag.db[q[qi]]);
                    }
                    int sum_priv = 0;
                    for (int r : cl) sum_priv += (int)dag.priv_cone[r].size();
                    int sgain = (int)freed.size() - sum_priv;
                    if ((int)freed.size() >= sz * 2) out.push_back({std::move(cl), std::move(freed), sgain + 1});
                }
            }
        }
    }

    std::sort(out.begin(), out.end(), [](const RipCandidate& a, const RipCandidate& b) {
        double sa = (double)a.shared_gain / (double)a.r_targets.size();
        double sb = (double)b.shared_gain / (double)b.r_targets.size();
        if (std::abs(sa - sb) > 1e-6) return sa > sb;
        if (a.shared_gain != b.shared_gain) return a.shared_gain > b.shared_gain;
        return a.freed_all.size() > b.freed_all.size();
    });
}

static bool try_target_cut_ripup(const Puzzle& P, const DagModel& dag, const RipCandidate& rc,
                                 Program& cur, Rng& rng, int& vh, int& sf,
                                 const Clock::time_point& deadline) {
    if (Clock::now() > deadline) return false;
    int budget = (int)rc.freed_all.size() - 1;
    if (budget < 0) return false;

    std::vector<u8> is_freed(dag.N, 0), is_desc(dag.N, 0);
    for (int u : rc.freed_all) { is_freed[u] = 1; is_desc[u] = 1; }
    for (int r : rc.r_targets) is_desc[r] = 1;
    for (int x : dag.topo) if (is_desc[dag.da[x]] || is_desc[dag.db[x]]) is_desc[x] = 1;

    std::vector<u64> P_keep; P_keep.reserve(dag.N);
    for (int i = 0; i < dag.N; ++i) if (!is_desc[i]) P_keep.push_back(dag.vals[i]);

    std::vector<u64> R_vals;
    for (int r : rc.r_targets) R_vals.push_back(dag.vals[r]);
    int K = (int)R_vals.size();

    struct BState {
        std::vector<u64> pool;
        std::vector<u64> added_helpers;
        u8 done_mask;
        int used;
    };

    SharedPool sp0;
    sp0.build(P_keep, P.limit);
    std::vector<u8> empty_blk0(P_keep.size(), 0);

    std::vector<BState> beam;
    beam.push_back({P_keep, {}, 0, 0});

    if (budget >= 1) {
        std::unordered_map<u64, int> hub_cnt;
        for (int ri = 0; ri < K; ++ri) {
            u64 T = R_vals[ri]; DivMagic dmT = make_magic(T);
            for (size_t i = 0; i < sp0.P.size(); ++i) {
                inv_ops_fast(T, sp0.P[i], P.limit, dmT, sp0.Pmag[i], sp0.Plim[i], [&](u64 y) {
                    if (sp0.has_V1(y, empty_blk0)) hub_cnt[y] |= (1 << ri);
                });
            }
        }
        std::vector<std::pair<int, u64>> hubs;
        for (const auto& [hv, msk] : hub_cnt) {
            int pc = __builtin_popcount(msk);
            if (pc >= 2) hubs.push_back({pc, hv});
        }
        for (int i = 0; i < K; ++i) {
            for (int j = i + 1; j < K; ++j) {
                u64 diff = R_vals[i] > R_vals[j] ? R_vals[i] - R_vals[j] : R_vals[j] - R_vals[i];
                if (sp0.has_V1(diff, empty_blk0)) hubs.push_back({2, diff});
                u64 g = gcd_u64(R_vals[i], R_vals[j]);
                if (g > 1 && sp0.has_V1(g, empty_blk0)) hubs.push_back({2, g});
            }
        }
        std::sort(hubs.rbegin(), hubs.rend());
        for (size_t hi = 0; hi < std::min<size_t>(hubs.size(), 2); ++hi) {
            std::vector<u64> p1 = P_keep; p1.push_back(hubs[hi].second);
            beam.push_back({std::move(p1), {hubs[hi].second}, 0, 1});
        }
    }

    for (int step = 0; step < K; ++step) {
        if (Clock::now() > deadline || beam.empty()) return false;
        std::vector<BState> next_beam;
        for (size_t bi = 0; bi < beam.size(); ++bi) {
            const auto& st = beam[bi];
            int rem_budget = budget - st.used;
            if (rem_budget < 0) continue;

            SharedPool sp_local;
            const SharedPool* spp = &sp0;
            std::vector<u8> eblk;
            if (step == 0 && bi == 0) eblk = empty_blk0;
            else { sp_local.build(st.pool, P.limit); spp = &sp_local; eblk.assign(st.pool.size(), 0); }

            struct Move { int ri; int cost; std::vector<u64> helpers; };
            std::vector<Move> moves;
            int max_one = std::min(6, rem_budget);
            for (int ri = 0; ri < K; ++ri) {
                if (st.done_mask & (1 << ri)) continue;
                std::vector<Decomp> decs;
                collect_decomps_v2(*spp, eblk, R_vals[ri], max_one, decs, 4, true, nullptr);
                for (size_t di = 0; di < std::min<size_t>(decs.size(), 2); ++di)
                    moves.push_back({ri, (int)decs[di].helpers.size(), std::move(decs[di].helpers)});
            }
            if (moves.empty()) continue;
            std::sort(moves.begin(), moves.end(), [&](const Move& a, const Move& b) {
                if (a.cost != b.cost) return a.cost < b.cost;
                return R_vals[a.ri] < R_vals[b.ri];
            });

            int branch = (K <= 3) ? 3 : 2, pushed = 0;
            u8 used_ri = 0;
            for (const auto& mv : moves) {
                if (st.used + mv.cost > budget) continue;
                if (pushed >= branch) break;
                if (pushed >= 2 && (used_ri & (1 << mv.ri))) continue;
                used_ri |= (1 << mv.ri);
                BState ns = st;
                ns.done_mask |= (1 << mv.ri);
                ns.used += mv.cost;
                for (u64 hv : mv.helpers) { ns.pool.push_back(hv); ns.added_helpers.push_back(hv); }
                ns.pool.push_back(R_vals[mv.ri]);
                next_beam.push_back(std::move(ns));
                pushed++;
            }
        }
        std::sort(next_beam.begin(), next_beam.end(), [](const BState& a, const BState& b) { return a.used < b.used; });
        if (next_beam.size() > 3) next_beam.resize(3);
        beam = std::move(next_beam);
    }

    for (const auto& st : beam) {
        if (st.done_mask != (u8)((1 << K) - 1) || st.used > budget) continue;
        std::vector<u64> cand;
        cand.reserve(dag.N + st.added_helpers.size());
        for (int i = dag.k; i < dag.N; ++i) if (!is_freed[i]) cand.push_back(dag.vals[i]);
        for (u64 hv : st.added_helpers) cand.push_back(hv);
        if (try_commit(P, cand, cur, rng, vh, sf, 6, 8)) return true;
    }
    return false;
}

struct Stats {
    std::atomic<int> s_wbase{0}, s_wmod{0}, s_wdiv{0}, s_wprod2{0}, s_wac{0}, s_wsq{0}, s_wforq{0}, s_whub{0}, s_wbilin{0};
    std::atomic<int> s_coll{0}, s_ripup{0}, s_mig{0}, vh{0}, sf{0};
};

static double midbit_score(const std::vector<u64>& helpers, int Lbits) {
    int lo = std::max(12, Lbits / 2 - 6);
    int hi = std::min(Lbits - 2, Lbits / 2 + 8);
    double sc = 0.0;
    for (u64 v : helpers) {
        int b = 64 - __builtin_clzll(v);
        if (b >= lo && b <= hi) sc += 2.0;
        else if (b >= lo - 5) sc += 0.5;
    }
    return sc;
}


static bool algebraic_egraph_rewrite_pass(const Puzzle& P, const DagModel& dag,
                                          Program& cur, Rng& rng, int& vh, int& sf) {
    u64 L = P.limit;
    std::vector<u64> injected;
    injected.reserve(256);
    auto add_inj = [&](u64 v) {
        if (v >= 1 && v <= L && !dag.v2i.find(v)) injected.push_back(v);
    };
    for (int w : dag.topo) {
        char op = dag.dop[w];
        int x = dag.da[w], y = dag.db[w];
        if (op == '+' || op == '-') {
            if (x >= dag.k && y >= dag.k && dag.dop[x] == '*' && dag.dop[y] == '*') {
                int xa = dag.da[x], xb = dag.db[x], ya = dag.da[y], yb = dag.db[y];
                auto try_dist = [&](int b, int c) {
                    u64 vb = dag.vals[b], vc = dag.vals[c];
                    if (op == '+') { if (vb <= L - vc) add_inj(vb + vc); }
                    else { if (vb > vc) add_inj(vb - vc); else if (vc > vb) add_inj(vc - vb); }
                };
                if (xa == ya) try_dist(xb, yb);
                if (xa == yb) try_dist(xb, ya);
                if (xb == ya) try_dist(xa, yb);
                if (xb == yb) try_dist(xa, ya);
                if (op == '-' && xa == xb && ya == yb && xa != ya) {
                    u64 va = dag.vals[xa], vb = dag.vals[ya];
                    if (va > vb) add_inj(va - vb);
                    if (va <= L - vb) add_inj(va + vb);
                }
            }
            if (x >= dag.k && dag.dop[x] == '*' && (dag.da[x] == y || dag.db[x] == y)) {
                int other = (dag.da[x] == y) ? dag.db[x] : dag.da[x];
                u64 vo = dag.vals[other];
                if (op == '+' && vo < L) add_inj(vo + 1);
                if (op == '-' && vo > 1) add_inj(vo - 1);
            }
            if (y >= dag.k && dag.dop[y] == '*' && (dag.da[y] == x || dag.db[y] == x)) {
                int other = (dag.da[y] == x) ? dag.db[y] : dag.da[y];
                u64 vo = dag.vals[other];
                if (op == '+' && vo < L) add_inj(vo + 1);
                if (op == '-' && vo > 1) add_inj(vo - 1);
            }
            u64 vx = dag.vals[x], vy = dag.vals[y];
            u64 g = gcd_u64(vx, vy);
            if (g >= 3 && g < vx && g < vy) { add_inj(g); add_inj(vx / g); add_inj(vy / g); }
        } else if (op == '/') {
            if (x >= dag.k && dag.dop[x] == '*') {
                u64 va = dag.vals[dag.da[x]], vb = dag.vals[dag.db[x]], vc = dag.vals[y];
                if (vc > 1 && va % vc == 0) add_inj(va / vc);
                if (vc > 1 && vb % vc == 0) add_inj(vb / vc);
            }
        }
    }
    if (injected.empty()) return false;
    std::sort(injected.begin(), injected.end());
    injected.erase(std::unique(injected.begin(), injected.end()), injected.end());
    if (injected.size() > 160) injected.resize(160);
    std::vector<u64> cand;
    cand.reserve(dag.N + injected.size());
    for (int i = dag.k; i < dag.N; ++i) cand.push_back(dag.vals[i]);
    for (u64 v : injected) cand.push_back(v);
    return try_commit(P, cand, cur, rng, vh, sf, 8, 12);
}

static int optimize_puzzle_super(const Puzzle& P, Program& cur, Rng& rng, Stats& st, double max_secs = 4.0) {
    auto t0 = Clock::now();
    auto deadline = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(max_secs));
    int start_len = (int)cur.size();
    int Lbits = 64 - __builtin_clzll(P.limit);
    int vh = 0, sf = 0, mig_used = 0;

    for (int round = 0; round < 50; ++round) {
        if (Clock::now() > deadline) break;
        DagModel dag; dag.build(P, cur);
        SharedPool sp; sp.build(dag.vals, P.limit);
        bool improved = false;
        if (round == 0 || round % 3 == 0) {
            int bef = (int)cur.size();
            if (algebraic_egraph_rewrite_pass(P, dag, cur, rng, vh, sf)) {
                st.s_wac += (bef - (int)cur.size());
                continue;
            }
        }

        std::vector<int> roots;
        for (int x : dag.topo) if (!dag.priv_cone[x].empty()) roots.push_back(x);
        std::sort(roots.begin(), roots.end(), [&](int a, int b) {
            if (dag.priv_cone[a].size() != dag.priv_cone[b].size())
                return dag.priv_cone[a].size() > dag.priv_cone[b].size();
            return dag.isT[a] > dag.isT[b];
        });

        struct EqualRef { int root_idx; int dec_idx; };
        std::vector<std::vector<Decomp>> all_decomps(roots.size());
        std::unordered_map<u64, std::vector<EqualRef>> helper_collisions;
        std::vector<u8> blk(dag.N, 0);
        std::vector<std::pair<u64, int>> ac_free;

        int lim_r = std::min<int>((int)roots.size(), 40);
        for (int ri = 0; ri < lim_r; ++ri) {
            if (Clock::now() > deadline) break;
            int r = roots[ri];
            int c_priv = (int)dag.priv_cone[r].size();
            std::fill(blk.begin(), blk.end(), 0);
            blk[r] = 1;
            for (int u : dag.priv_cone[r]) blk[u] = 1;
            for (int x : dag.topo) if (blk[dag.da[x]] || blk[dag.db[x]]) blk[x] = 1;

            dag.collect_ac_free(P.limit, blk, ac_free);
            collect_decomps_v2(sp, blk, dag.vals[r], c_priv, all_decomps[ri], 18, true, &ac_free);

            for (const auto& d : all_decomps[ri]) {
                int eff = (int)d.helpers.size() - (d.ac_drop_idx >= 0 ? 1 : 0);
                if (eff < c_priv) {
                    std::vector<u8> skip(dag.N, 0);
                    for (int u : dag.priv_cone[r]) skip[u] = 1;
                    if (d.ac_drop_idx >= 0) skip[d.ac_drop_idx] = 1;
                    std::vector<u64> cand;
                    for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) cand.push_back(dag.vals[i]);
                    for (u64 hv : d.helpers) cand.push_back(hv);
                    int bef = (int)cur.size();
                    if (try_commit(P, cand, cur, rng, vh, sf, 6, 8)) {
                        int sv = bef - (int)cur.size();
                        if (d.weapon == W_BASE) st.s_wbase += sv;
                        else if (d.weapon == W_MOD) st.s_wmod += sv;
                        else if (d.weapon == W_DIVLIFT) st.s_wdiv += sv;
                        else if (d.weapon == W_PROD2) st.s_wprod2 += sv;
                        else if (d.weapon == W_AC) st.s_wac += sv;
                        else if (d.weapon == W_SQ) st.s_wsq += sv;
                        else if (d.weapon == W_FORQ) st.s_wforq += sv;
                        improved = true; break;
                    }
                }
            }
            if (improved) break;

            for (int di = 0; di < (int)all_decomps[ri].size(); ++di) {
                const auto& d = all_decomps[ri][di];
                if (d.ac_drop_idx >= 0 || (int)d.helpers.size() != c_priv) continue;
                for (u64 hv : d.helpers) {
                    auto& vec = helper_collisions[hv];
                    if (vec.empty() || vec.back().root_idx != ri) vec.push_back({ri, di});
                }
            }
        }
        if (improved) continue;

        if (!helper_collisions.empty() && Clock::now() < deadline) {
            std::vector<std::pair<int, u64>> hits;
            for (const auto& [hv, refs] : helper_collisions) if (refs.size() >= 2) hits.push_back({(int)refs.size(), hv});
            std::sort(hits.rbegin(), hits.rend());
            for (size_t hi = 0; hi < std::min<size_t>(hits.size(), 40); ++hi) {
                if (Clock::now() > deadline) break;
                const auto& refs = helper_collisions[hits[hi].second];
                std::vector<u8> skip(dag.N, 0);
                std::vector<u64> add_h; int applied = 0;
                for (const auto& ref : refs) {
                    int r = roots[ref.root_idx];
                    if (skip[r]) continue;
                    bool ov = false;
                    for (int u : dag.priv_cone[r]) if (skip[u]) { ov = true; break; }
                    if (ov) continue;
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
                    st.s_coll += (bef - (int)cur.size());
                    improved = true; break;
                }
            }
        }
        if (improved) continue;

        // WEAPON W_HUB + W_BILIN: Cross-Cone 2/3-Target Shared-Hub (GCD / Diff-Chain) & (2,2) Bilinear Factor Peel
        if (Clock::now() < deadline && roots.size() >= 2) {
            int nr_hb = std::min<int>((int)roots.size(), 24);
            std::vector<u64> smallP_all;
            for (int i = 0; i < dag.N; ++i) if (dag.vals[i] >= 1 && dag.vals[i] <= 4096) smallP_all.push_back(dag.vals[i]);
            std::sort(smallP_all.begin(), smallP_all.end());
            smallP_all.erase(std::unique(smallP_all.begin(), smallP_all.end()), smallP_all.end());
            if (smallP_all.size() > 24) smallP_all.resize(24);

            for (int a = 0; a < nr_hb && !improved && Clock::now() < deadline; ++a) {
                int r1 = roots[a], c1 = (int)dag.priv_cone[r1].size();
                if (c1 < 2) continue;
                u64 V1 = dag.vals[r1];
                for (int b = a + 1; b < nr_hb && !improved && Clock::now() < deadline; ++b) {
                    int r2 = roots[b], c2 = (int)dag.priv_cone[r2].size();
                    if (c2 < 2 || c1 + c2 < 4) continue;
                    u64 V2 = dag.vals[r2];
                    std::vector<u8> blk2(dag.N, 0);
                    blk2[r1] = blk2[r2] = 1;
                    bool ov = false;
                    for (int u : dag.priv_cone[r1]) blk2[u] = 1;
                    for (int u : dag.priv_cone[r2]) { if (blk2[u]) ov = true; blk2[u] = 1; }
                    if (ov) continue;
                    for (int x : dag.topo) if (blk2[dag.da[x]] || blk2[dag.db[x]]) blk2[x] = 1;

                    auto try_pair_inject = [&](const std::vector<u64>& add_h, bool is_bilin) -> bool {
                        std::vector<u64> uniq;
                        for (u64 hv : add_h) {
                            if (hv == 0 || hv > P.limit || hv == V1 || hv == V2 || sp.has_P(hv, blk2)) continue;
                            if (std::find(uniq.begin(), uniq.end(), hv) == uniq.end()) uniq.push_back(hv);
                        }
                        if ((int)uniq.size() >= c1 + c2) return false;
                        std::vector<u8> skip(dag.N, 0);
                        for (int u : dag.priv_cone[r1]) skip[u] = 1;
                        for (int u : dag.priv_cone[r2]) skip[u] = 1;
                        std::vector<u64> cand;
                        for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) cand.push_back(dag.vals[i]);
                        for (u64 hv : uniq) cand.push_back(hv);
                        int bef = (int)cur.size();
                        if (try_commit(P, cand, cur, rng, vh, sf, 8, 12)) {
                            if (is_bilin) st.s_wbilin += (bef - (int)cur.size());
                            else st.s_whub += (bef - (int)cur.size());
                            return true;
                        }
                        return false;
                    };

                    // (A) Exact & Shifted GCD Hub: g = gcd(V1 +- s1, V2 +- s2)
                    auto check_gcd_hub = [&](u64 A1, u64 s1, u64 A2, u64 s2) -> bool {
                        u64 g = std::gcd(A1, A2);
                        if (g < 4 || g == A1 || g == A2) return false;
                        u64 q1 = A1 / g, q2 = A2 / g;
                        bool gP = sp.has_P(g, blk2), gV1 = !gP && sp.has_V1(g, blk2);
                        u64 gWit = (!gP && !gV1) ? sp.find_v2_wit(g, blk2) : 0;
                        if (!gP && !gV1 && !gWit) return false;
                        bool q1ok = sp.has_P(q1, blk2) || sp.has_V1(q1, blk2);
                        bool q2ok = sp.has_P(q2, blk2) || sp.has_V1(q2, blk2);
                        if (!q1ok || !q2ok) return false;
                        std::vector<u64> hs;
                        if (gWit) hs.push_back(gWit);
                        hs.push_back(g);
                        hs.push_back(q1); hs.push_back(q2);
                        if (s1) hs.push_back(A1);
                        if (s2) hs.push_back(A2);
                        return try_pair_inject(hs, false);
                    };
                    if (check_gcd_hub(V1, 0, V2, 0)) { improved = true; break; }
                    for (u64 s1 : smallP_all) {
                        if (V1 > s1 && check_gcd_hub(V1 - s1, s1, V2, 0)) { improved = true; break; }
                        if (V1 <= P.limit - s1 && check_gcd_hub(V1 + s1, s1, V2, 0)) { improved = true; break; }
                        if (V2 > s1 && check_gcd_hub(V1, 0, V2 - s1, s1)) { improved = true; break; }
                        if (V2 <= P.limit - s1 && check_gcd_hub(V1, 0, V2 + s1, s1)) { improved = true; break; }
                    }
                    if (improved) break;

                    // (B) Diff-Chain Hub: V2 = V1 +- d
                    u64 diff = (V1 > V2) ? (V1 - V2) : (V2 - V1);
                    if (diff > 0 && (sp.has_P(diff, blk2) || sp.has_V1(diff, blk2))) {
                        for (int keep = 0; keep < 2 && !improved; ++keep) {
                            int r_drop = (keep == 0) ? r2 : r1;
                            if ((int)dag.priv_cone[r_drop].size() >= 2) {
                                std::vector<u8> skip(dag.N, 0);
                                for (int u : dag.priv_cone[r_drop]) skip[u] = 1;
                                std::vector<u64> cand;
                                for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) cand.push_back(dag.vals[i]);
                                if (!sp.has_P(diff, blk2)) cand.push_back(diff);
                                int bef = (int)cur.size();
                                if ((int)cand.size() < bef && try_commit(P, cand, cur, rng, vh, sf, 8, 12)) {
                                    st.s_whub += (bef - (int)cur.size());
                                    improved = true; break;
                                }
                            }
                        }
                        if (improved) break;
                    }

                    // (C) Cross-Cone (2,2) Shared Bilinear Factor Peel: V1 = g*q1 +- e1 AND V2 = g*q2 +- e2
                    if (c1 + c2 >= 5 && V1 >= (1ULL << 26) && V2 >= (1ULL << 26)) {
                        int tried_g = 0;
                        for (size_t gi = 0; gi < sp.P.size() && tried_g < 90 && !improved; ++gi) {
                            if (blk2[gi]) continue;
                            u64 g = sp.P[gi];
                            if (g < (1ULL << 13) || g > (1ULL << 34) || g >= V1 || g >= V2) continue;
                            tried_g++;
                            auto peel_one = [&](u64 V, u64& out_q, u64& out_pr, u64& out_e) -> int {
                                u64 q0 = V / g;
                                for (int dq = 0; dq <= 1; ++dq) {
                                    u64 q = q0 + dq;
                                    if (q < 2 || (u128)q * g > P.limit) continue;
                                    bool qP = sp.has_P(q, blk2), qV1 = !qP && sp.has_V1(q, blk2);
                                    if (!qP && !qV1) continue;
                                    u64 pr = q * g;
                                    u64 e = (V >= pr) ? (V - pr) : (pr - V);
                                    if (e == 0) { out_q = q; out_pr = 0; out_e = 0; return qV1 ? 1 : 0; }
                                    bool eP = sp.has_P(e, blk2), eV1 = !eP && sp.has_V1(e, blk2);
                                    if (!eP && !eV1) continue;
                                    out_q = q; out_pr = pr; out_e = e;
                                    return 1 + (qV1 ? 1 : 0) + (eV1 ? 1 : 0);
                                }
                                return 99;
                            };
                            u64 q1=0, pr1=0, e1=0, q2=0, pr2=0, e2=0;
                            int k1 = peel_one(V1, q1, pr1, e1);
                            if (k1 > c1 + 1) continue;
                            int k2 = peel_one(V2, q2, pr2, e2);
                            if (k1 + k2 < c1 + c2) {
                                std::vector<u64> hs = {q1, pr1, e1, q2, pr2, e2};
                                if (try_pair_inject(hs, true)) { improved = true; break; }
                            }
                        }
                    }
                }
            }
        }
        if (improved) continue;

        if (Clock::now() < deadline) {
            std::vector<RipCandidate> cuts;
            enumerate_target_cuts(dag, cuts);
            int max_cuts = std::min<int>((int)cuts.size(), 45);
            for (int ci = 0; ci < max_cuts; ++ci) {
                if (Clock::now() > deadline) break;
                int bef = (int)cur.size();
                if (try_target_cut_ripup(P, dag, cuts[ci], cur, rng, vh, sf, deadline)) {
                    st.s_ripup += (bef - (int)cur.size());
                    improved = true; break;
                }
            }
        }
        if (improved) continue;

        if (mig_used < 5 && Clock::now() < deadline) {
            double best_gain = 0.5; int best_ri = -1, best_di = -1;
            for (int ri = 0; ri < lim_r; ++ri) {
                int r = roots[ri], c_priv = (int)dag.priv_cone[r].size();
                std::vector<u64> old_h;
                for (int u : dag.priv_cone[r]) old_h.push_back(dag.vals[u]);
                double old_sc = midbit_score(old_h, Lbits);
                for (int di = 0; di < (int)all_decomps[ri].size(); ++di) {
                    const auto& d = all_decomps[ri][di];
                    if (d.ac_drop_idx >= 0 || (int)d.helpers.size() != c_priv) continue;
                    double nsc = midbit_score(d.helpers, Lbits);
                    if (nsc - old_sc > best_gain) { best_gain = nsc - old_sc; best_ri = ri; best_di = di; }
                }
            }
            if (best_ri >= 0) {
                int r = roots[best_ri];
                std::vector<u8> skip(dag.N, 0);
                for (int u : dag.priv_cone[r]) skip[u] = 1;
                std::vector<u64> cand;
                for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) cand.push_back(dag.vals[i]);
                for (u64 hv : all_decomps[best_ri][best_di].helpers) cand.push_back(hv);
                int bef = (int)cur.size();
                if (try_commit(P, cand, cur, rng, vh, sf, 4, 6, true)) {
                    mig_used++; st.s_mig++;
                    if ((int)cur.size() < bef) st.s_wbase += (bef - (int)cur.size());
                    continue;
                }
            }
        }
        break;
    }
    st.vh += vh; st.sf += sf;
    return start_len - (int)cur.size();
}

int main(int argc, char** argv) {
    int threads = 3;
    double secs = 4.0;
    std::string in_csv = "D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/sub_official_superfusion_v8.csv";
    std::string out_csv = "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/submission_super_test.csv";
    std::string filter_ids = "";
    int start_idx = 0, end_idx = 1000;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = std::min(3, std::stoi(argv[++i]));
        else if (a == "--secs" && i + 1 < argc) secs = std::stod(argv[++i]);
        else if (a == "--in" && i + 1 < argc) in_csv = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_csv = argv[++i];
        else if (a == "--rawout" && i + 1 < argc) { g_rawout = fopen(argv[++i], "w"); }
        else if (a == "--ids" && i + 1 < argc) filter_ids = argv[++i];
        else if (a == "--idfile" && i + 1 < argc) {
            std::ifstream ifs(argv[++i]); std::string tok;
            while (ifs >> tok) { if (!filter_ids.empty()) filter_ids += ","; filter_ids += tok; }
        }
        else if (a == "--start" && i + 1 < argc) start_idx = std::stoi(argv[++i]);
        else if (a == "--end" && i + 1 < argc) end_idx = std::stoi(argv[++i]);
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
        for (int i = std::max(0, start_idx); i < std::min(NP, end_idx); ++i) work.push_back(i);
    }

    std::cout << "=== NEON WAVE3 E-GRAPH SUPERCOMPILER V4 (W0..W5 + W_SQ + W_FORQ + W_HUB + W_BILIN) ===\n"
              << "Input: " << in_csv << " (total=" << start_tot << ")\n"
              << "Work: " << work.size() << " puzzles, secs=" << secs << ", threads=" << threads << "\n" << std::flush;

    Stats st;
    std::atomic<int> next_w{0}, done_w{0}, tot_saved{0};
    std::mutex io_mtx;
    auto t0 = Clock::now();

    auto worker = [&](int tid) {
        Rng rng(2026122501ULL + tid * 1000003ULL);
        while (true) {
            int wi = next_w.fetch_add(1);
            if (wi >= (int)work.size()) break;
            int idx = work[wi];
            int orig = (int)progs[idx].size();
            int sv = optimize_puzzle_super(puzzles[idx], progs[idx], rng, st, secs);
            tot_saved += sv;
            int dc = done_w.fetch_add(1) + 1;
            if (sv > 0 || work.size() <= 30 || dc % 25 == 0 || dc == (int)work.size()) {
                std::lock_guard<std::mutex> lk(io_mtx);
                if (sv > 0 || work.size() <= 30) {
                    std::cout << "  [" << puzzles[idx].id << "] " << orig << " -> " << progs[idx].size()
                              << " (save=" << sv << ")\n" << std::flush;
                }
                if (dc % 100 == 0 && dc < (int)work.size()) {
                    std::unordered_map<std::string, Program> ck_map;
                    for (int qi = 0; qi < NP; ++qi) ck_map[puzzles[qi].id] = progs[qi];
                    write_submission_csv(out_csv + ".ckpt.csv", puzzles, ck_map);
                }
                if (dc % 25 == 0 || dc == (int)work.size()) {
                    double el = std::chrono::duration<double>(Clock::now() - t0).count();
                    std::cout << "[Prog " << dc << "/" << work.size() << " " << std::fixed << std::setprecision(1) << el
                              << "s] saved=" << tot_saved
                              << " (base=" << st.s_wbase << " mod=" << st.s_wmod << " div=" << st.s_wdiv
                              << " prod2=" << st.s_wprod2 << " ac=" << st.s_wac << " sq=" << st.s_wsq << " forq=" << st.s_wforq << " hub=" << st.s_whub << " bilin=" << st.s_wbilin
                              << " coll=" << st.s_coll << " ripup=" << st.s_ripup
                              << " | mig=" << st.s_mig << " vh=" << st.vh << " sf=" << st.sf << ")\n" << std::flush;
                }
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
    std::cout << "\n=== SUPERCOMPILER COMPLETE in " << std::fixed << std::setprecision(1) << el << "s ===\n"
              << "Start: " << start_tot << " -> Final: " << fin_tot << " (saved=" << (start_tot - fin_tot) << ")\n"
              << "Breakdown: base=" << st.s_wbase << " mod=" << st.s_wmod << " div=" << st.s_wdiv
              << " prod2=" << st.s_wprod2 << " ac=" << st.s_wac << " sq=" << st.s_wsq << " forq=" << st.s_wforq << " hub=" << st.s_whub << " bilin=" << st.s_wbilin
              << " coll=" << st.s_coll << " ripup=" << st.s_ripup
              << " | mig=" << st.s_mig << " vh=" << st.vh << " sf=" << st.sf << "\n" << std::flush;

    write_submission_csv(out_csv, puzzles, out_map);
    return 0;
}
