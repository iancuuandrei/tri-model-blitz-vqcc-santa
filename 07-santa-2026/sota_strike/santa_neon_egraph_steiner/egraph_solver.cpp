#include "scheduler.hpp"
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <unordered_set>
#include <queue>

using Clock = std::chrono::steady_clock;

// ============================================================================
// Core DAG & Value-Set Analysis Helpers
// ============================================================================
struct DagState {
    const Puzzle& P;
    std::vector<u64> vals;   // starts[0..k-1] followed by non-start computed values[k..N-1]
    int k = 0;               // number of unique starts
    int N = 0;
    FlatMap<int> v2id;
    std::vector<u8> is_target;
    std::vector<int> da, db; // chosen acyclic derivation parents (in 0..N-1, -1 for starts)
    std::vector<char> dop;
    std::vector<int> topo;   // topological order of non-start nodes (k..N-1)
    std::vector<std::vector<int>> users;
    std::vector<std::vector<int>> priv_cone; // priv_cone[x] = removable private intermediates exclusively used by x (NOT including x)

    explicit DagState(const Puzzle& p) : P(p) {}

    bool load_from_program(const Program& prog) {
        vals.clear();
        v2id.init(P.starts.size() + prog.size() + 32);
        for (u64 s : P.starts) {
            bool cr = false;
            int id = (int)vals.size();
            v2id.get_or_create(s, id, cr);
            if (cr) vals.push_back(s);
        }
        k = (int)vals.size();
        da.assign(k, -1); db.assign(k, -1); dop.assign(k, 0);
        topo.clear();

        u64 reg[48] = {};
        for (size_t i = 0; i < P.starts.size(); ++i) reg[i] = P.starts[i];
        for (const auto& ins : prog) {
            u64 x = reg[ins.a], y = reg[ins.b];
            u64 v = 0;
            if (ins.op == '+') v = x + y;
            else if (ins.op == '-') v = x - y;
            else if (ins.op == '*') v = x * y;
            else if (ins.op == '/') v = x / y;
            reg[ins.d] = v;
            bool cr = false;
            int id = (int)vals.size();
            v2id.get_or_create(v, id, cr);
            if (cr) {
                vals.push_back(v);
                int ia = *v2id.find(x);
                int ib = *v2id.find(y);
                da.push_back(ia);
                db.push_back(ib);
                dop.push_back(ins.op);
                topo.push_back(id);
            }
        }
        N = (int)vals.size();
        is_target.assign(N, 0);
        for (u64 t : P.targets) {
            int* idp = v2id.find(t);
            if (!idp) return false;
            is_target[*idp] = 1;
        }
        compute_cones();
        return true;
    }

    void compute_cones() {
        users.assign(N, {});
        for (int x : topo) {
            users[da[x]].push_back(x);
            if (db[x] != da[x]) users[db[x]].push_back(x);
        }
        priv_cone.assign(N, {});
        // Compute exact dominator/private cone of each node x:
        // A node w < x (non-start, non-target) is exclusively owned by x iff ALL paths from w to targets/outputs go through x!
        // Simple & exact: recursive single-user tree + multi-user internal diamonds dominated by x!
        // Compute in topological order: first standard single-user tree, THEN exact reachability dominator check for diamonds!
        std::vector<int> dom_cnt(N, 0);
        for (int x : topo) {
            auto& cone = priv_cone[x];
            cone.clear();
            // BFS/stack backwards from x removing x's outgoing demand
            std::vector<int> rem_use(N, 0);
            for (int i = 0; i < N; ++i) rem_use[i] = (int)users[i].size();
            std::vector<int> q;
            auto dec = [&](int u) {
                if (u < k || is_target[u]) return;
                if (--rem_use[u] == 0) {
                    cone.push_back(u);
                    q.push_back(u);
                }
            };
            dec(da[x]);
            if (db[x] != da[x]) dec(db[x]);
            for (size_t qi = 0; qi < q.size(); ++qi) {
                int u = q[qi];
                dec(da[u]);
                if (db[u] != da[u]) dec(db[u]);
            }
        }
    }

    std::vector<u64> nonstart_vals() const {
        return std::vector<u64>(vals.begin() + k, vals.end());
    }
};

// ============================================================================
// Exact Value-Set Closure & Redundancy Pruning (E-Graph Steiner-DAG Core!)
// ============================================================================
// Given a candidate set of values U (non-starts) + P.starts, checks if all targets
// are derivable by closure, and iteratively prunes ALL redundant non-target values
// to return a minimal closed value set!
static bool prune_to_minimal_closed(const Puzzle& P, const std::vector<u64>& cand_nonstarts,
                                    std::vector<u64>& minimal_out, Rng& rng, int prune_trials = 6) {
    // Build full value list and triples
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

    // Build all triples (a, b, c) where a+b=c or a*b=c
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

    auto closure_covers_targets = [&](const std::vector<u8>& active, std::vector<u8>& reached_out) -> bool {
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
                    if (active[w] && !vis[w]) {
                        vis[w] = 1;
                        que[qt++] = w;
                    }
                } else if (cnt == 1 && tris[t].a == tris[t].b && v == tris[t].a) {
                    int w = tris[t].c;
                    if (active[w] && !vis[w]) {
                        vis[w] = 1;
                        que[qt++] = w;
                    }
                }
            }
        }
        for (int tid : target_ids) if (!vis[tid]) return false;
        reached_out = vis;
        return true;
    };

    std::vector<u8> base_active(N, 1), base_reach;
    if (!closure_covers_targets(base_active, base_reach)) return false;

    int best_sz = 1e9;
    std::vector<u8> best_set;

    for (int tr = 0; tr < prune_trials; ++tr) {
        std::vector<u8> active = base_reach;
        std::vector<int> order;
        for (int i = k; i < N; ++i) if (active[i] && !isT[i]) order.push_back(i);
        if (tr == 0) {
            // Try removing lowest-degree / largest-value nodes first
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
            if (closure_covers_targets(active, r_tmp)) {
                active = r_tmp; // automatically drops any nodes that became unreachable too!
            } else {
                active[u] = 1;
            }
        }
        int sz = 0;
        for (int i = k; i < N; ++i) if (active[i]) ++sz;
        if (sz < best_sz) {
            best_sz = sz;
            best_set = active;
        }
    }

    minimal_out.clear();
    minimal_out.reserve(best_sz);
    for (int i = k; i < N; ++i) if (best_set[i]) minimal_out.push_back(V[i]);
    return true;
}

// ============================================================================
// Shared-Aware E-Graph Minimum-Steiner-DAG Extractor (for large E-Graphs!)
// Given a large saturated E-Graph U (e.g. union of lineages + algebraic rewrites),
// extracts compact acyclic Steiner DAGs via cost-guided cone selection + exact pruning!
// ============================================================================
static bool extract_from_egraph(const Puzzle& P, const std::vector<u64>& egraph_vals,
                                int target_beat, std::vector<u64>& best_out, Rng& rng, int trials = 24) {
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
    std::vector<u8> isT(N, 0);
    for (u64 t : P.targets) {
        int* idp = v2i.find(t);
        if (!idp) return false;
        isT[*idp] = 1;
        if (*idp >= k) target_ids.push_back(*idp);
    }

    // Build directed e-nodes: enodes[c] = list of (a, b)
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

    // Strategy A: Direct global randomized pruning on the ENTIRE E-graph (works wonders when |U| <= 800!)
    bool found = false;
    int best_sz = target_beat; // strictly beat target_beat -> want <= target_beat - 1
    if (N <= 900) {
        std::vector<u64> pr;
        if (prune_to_minimal_closed(P, egraph_vals, pr, rng, std::min(trials, 16))) {
            if ((int)pr.size() < best_sz) {
                best_sz = (int)pr.size();
                best_out = std::move(pr);
                found = true;
            }
        }
    }

    // Strategy B: Shared-aware greedy cone extraction (handles arbitrarily large E-graphs!)
    std::vector<double> cost(N);
    std::vector<int> best_ea(N), best_eb(N);
    std::vector<u8> selected(N);

    for (int tr = 0; tr < trials; ++tr) {
        std::fill(selected.begin(), selected.end(), 0);
        for (int i = 0; i < k; ++i) selected[i] = 1;
        std::vector<int> rem_t = target_ids;
        double noise_scale = (tr == 0) ? 0.0 : (0.05 + 0.35 * rng.u01());

        // Add targets one by one in cheapest-marginal-cone order!
        bool ok = true;
        while (!rem_t.empty()) {
            // Relax marginal tree-cost from current selected set (0 cost for selected!)
            for (int i = 0; i < N; ++i) {
                cost[i] = selected[i] ? 0.0 : 1e9;
                best_ea[i] = best_eb[i] = -1;
            }
            for (int pass = 0; pass < 30; ++pass) {
                bool chg = false;
                for (int c = k; c < N; ++c) {
                    if (selected[c]) continue;
                    double cur_c = cost[c];
                    for (auto [a, b] : enodes[c]) {
                        double ca = cost[a], cb = cost[b];
                        if (ca >= 1e8 || cb >= 1e8) continue;
                        double nc = 1.0 + ca + (a == b ? 0.0 : cb) + (noise_scale > 0 ? noise_scale * rng.u01() : 0.0);
                        // Bonus for high-degree / shared nodes
                        if (nc + 1e-9 < cur_c) {
                            cur_c = nc;
                            best_ea[c] = a;
                            best_eb[c] = b;
                            chg = true;
                        }
                    }
                    cost[c] = cur_c;
                }
                if (!chg) break;
            }
            // Pick uncovered target with minimum marginal cost (or random among top 3)
            int pick_idx = -1;
            double best_tc = 1e18;
            for (size_t i = 0; i < rem_t.size(); ++i) {
                int t = rem_t[i];
                if (selected[t]) { rem_t[i] = rem_t.back(); rem_t.pop_back(); --i; continue; }
                double sc = cost[t] + (tr > 0 ? rng.u01() * 0.8 : 0.0);
                if (sc < best_tc) { best_tc = sc; pick_idx = (int)i; }
            }
            if (pick_idx < 0 || best_tc >= 1e8) { ok = false; break; }
            int t = rem_t[pick_idx];
            rem_t[pick_idx] = rem_t.back(); rem_t.pop_back();
            // Mark t's selected cone (guarded against rare cycles from noise)
            std::vector<int> stk = {t};
            std::vector<u8> in_cone(N, 0);
            in_cone[t] = 1;
            while (!stk.empty()) {
                int u = stk.back(); stk.pop_back();
                if (selected[u]) continue;
                int a = best_ea[u], b = best_eb[u];
                if (a < 0 || b < 0) { ok = false; break; }
                selected[u] = 1;
                if (!selected[a] && !in_cone[a]) { in_cone[a] = 1; stk.push_back(a); }
                if (!selected[b] && !in_cone[b]) { in_cone[b] = 1; stk.push_back(b); }
            }
            if (!ok) break;
        }
        if (!ok) continue;

        std::vector<u64> cand;
        for (int i = k; i < N; ++i) if (selected[i]) cand.push_back(V[i]);
        // Prune extracted subset to minimal closed!
        std::vector<u64> pr;
        if (prune_to_minimal_closed(P, cand, pr, rng, 4)) {
            if ((int)pr.size() < best_sz) {
                best_sz = (int)pr.size();
                best_out = std::move(pr);
                found = true;
            }
        }
    }
    return found;
}

// ============================================================================
// BaseDict: Exact 1-step Dictionary V1(V) with Source Tracking for O(1) Blocking
// ============================================================================
struct BaseDict {
    struct Entry {
        u64 val;
        u16 s1a, s1b, s2a, s2b;
        u8 nsrc;
        u8 overflow;
    };
    u64 L = 0;
    std::vector<u64> bvals;
    std::vector<DivMagic> bmag;
    std::vector<u64> blim;
    FlatMap<int> in_b;
    std::vector<Entry> entries;
    FlatMap<int> v2idx;

    void build(const std::vector<u64>& vals, u64 limit) {
        L = limit;
        bvals = vals;
        int n = (int)bvals.size();
        bmag.resize(n);
        blim.resize(n);
        in_b.init(n + 16);
        for (int i = 0; i < n; ++i) {
            bmag[i] = make_magic(bvals[i]);
            blim[i] = L / bvals[i];
            bool cr = false;
            in_b.get_or_create(bvals[i], i, cr);
        }
        entries.clear();
        entries.reserve((size_t)n * n * 2);
        v2idx.init((size_t)n * n * 2 + 256);

        auto add_v = [&](u64 v, int i, int j) {
            if (in_b.find(v)) return;
            bool cr = false;
            int idx = (int)entries.size();
            int& slot = v2idx.get_or_create(v, idx, cr);
            if (cr) {
                entries.push_back({v, (u16)i, (u16)j, 0, 0, 1, 0});
            } else {
                Entry& e = entries[slot];
                if ((e.s1a == i && e.s1b == j) || (e.nsrc > 1 && e.s2a == i && e.s2b == j)) return;
                if (e.nsrc == 1) { e.s2a = (u16)i; e.s2b = (u16)j; e.nsrc = 2; }
                else e.overflow = 1;
            }
        };

        for (int i = 0; i < n; ++i) {
            u64 a = bvals[i];
            for (int j = 0; j <= i; ++j) {
                u64 b = bvals[j];
                inv_ops_fast(a, b, L, bmag[i], bmag[j], blim[j], [&](u64 v) {
                    add_v(v, i, j);
                });
            }
        }
    }

    inline bool valid_entry(const Entry& e, const std::vector<u8>& blocked) const {
        if (!blocked[e.s1a] && !blocked[e.s1b]) return true;
        if (e.nsrc > 1 && !blocked[e.s2a] && !blocked[e.s2b]) return true;
        if (e.overflow) {
            DivMagic dmv = make_magic(e.val);
            for (size_t i = 0; i < bvals.size(); ++i) {
                if (blocked[i]) continue;
                bool ok = false;
                inv_ops_fast(e.val, bvals[i], L, dmv, bmag[i], blim[i], [&](u64 other) {
                    if (ok) return;
                    const int* jp = in_b.find(other);
                    if (jp && !blocked[*jp]) ok = true;
                });
                if (ok) return true;
            }
        }
        return false;
    }

    // Returns entry index in entries[] if v is in V1(unblocked), else -1
    inline int lookup_valid(u64 v, const std::vector<u8>& blocked) const {
        const int* ip = v2idx.find(v);
        if (!ip) return -1;
        return valid_entry(entries[*ip], blocked) ? *ip : -1;
    }

    // Checks if v is derivable in <= 2 steps from unblocked B (returns helper w in V1 if dist==2, 0 if none)
    inline u64 find_v2_witness(u64 v, const std::vector<u8>& blocked) const {
        DivMagic dmv = make_magic(v);
        u64 hit = 0;
        for (size_t i = 0; i < bvals.size() && !hit; ++i) {
            if (blocked[i]) continue;
            inv_ops_fast(v, bvals[i], L, dmv, bmag[i], blim[i], [&](u64 w) {
                if (hit || w == v) return;
                if (lookup_valid(w, blocked) >= 0) hit = w;
            });
        }
        return hit;
    }
};

// ============================================================================
// Try committing a candidate value set (pruning -> scheduling <= 48 regs -> verify)
// ============================================================================
static bool try_accept_values(const Puzzle& P, const std::vector<u64>& cand_nonstarts,
                              Program& best_prog, Rng& rng, int sched_restarts = 10) {
    std::vector<u64> minimal;
    if (!prune_to_minimal_closed(P, cand_nonstarts, minimal, rng, 6)) return false;
    if (minimal.size() >= best_prog.size()) return false;

    DagScheduler sched(P);
    if (!sched.build_from_values(minimal)) return false;
    Program out;
    if (sched.schedule(out, rng, sched_restarts, 80000)) {
        if (out.size() < best_prog.size() && verify_program(P, out)) {
            best_prog = std::move(out);
            return true;
        }
    }
    return false;
}

// Helper: compute blocked mask for a set of removed nodes (including all transitive dependents!)
static void compute_blocked(const DagState& dag, const std::vector<int>& removed_roots_and_cones,
                            std::vector<u8>& blocked) {
    blocked.assign(dag.N, 0);
    for (int u : removed_roots_and_cones) blocked[u] = 1;
    for (int x : dag.topo) {
        if (blocked[dag.da[x]] || blocked[dag.db[x]]) blocked[x] = 1;
    }
}

// ============================================================================
// PASS 2 + PASS 3: Exhaustive SPLIT(1,1) + Exhaustive Horner3 + Pollard-Rho
//                  Divisor E-Graph (Single-Root AND Multi-Root Shared Divisor Hubs!)
// ============================================================================
struct PassStats {
    std::atomic<int> p0_dedup{0};
    std::atomic<int> p1_union{0};
    std::atomic<int> p2_split11{0};
    std::atomic<int> p2_horner3{0};
    std::atomic<int> p3_rho_single{0};
    std::atomic<int> p3_rho_multi{0};
    std::atomic<int> p4_steiner_v1{0};
    std::atomic<int> p4_steiner_r1r2{0};
    std::atomic<int> p5_algebraic{0};
};

static bool run_pass2_and_3(const Puzzle& P, Program& best_prog, Rng& rng, PassStats& stats, bool do_rho) {
    bool improved_any = false;
    for (int round = 0; round < 8; ++round) {
        DagState dag(P);
        if (!dag.load_from_program(best_prog)) break;
        BaseDict bd;
        bd.build(dag.vals, P.limit);

        bool improved_round = false;

        // Collect all candidate roots with priv_cone.size() >= 2 (can save >= 1 op by rebuilding in fewer ops!)
        std::vector<int> roots;
        for (int x : dag.topo) {
            if (!dag.priv_cone[x].empty()) roots.push_back(x);
        }
        // Sort by largest private cone first!
        std::sort(roots.begin(), roots.end(), [&](int a, int b) {
            return dag.priv_cone[a].size() > dag.priv_cone[b].size();
        });

        // For multi-target shared divisor Steiner hubs across all roots
        struct DivHit {
            int root_id;
            u8 extra_ops; // ops needed AFTER u is provided (1 for w=u*v if r=w, 2 if r=w+-a with v in B, 3 if v in V1)
            u64 v_cof;    // cofactor (may be in B or V1)
            u64 w_prod;   // u * v_cof (may == r)
        };
        std::unordered_map<u64, std::vector<DivHit>> shared_div_hits;

        std::vector<u8> blocked;
        std::vector<u64> valid_v1;
        valid_v1.reserve(bd.entries.size());
        std::vector<u64> divs;
        divs.reserve(512);

        for (int r : roots) {
            int c_priv = (int)dag.priv_cone[r].size();
            if (c_priv < 2) continue; // need at least 2 private intermediates to beat with >=1 new intermediate

            std::vector<int> rm = dag.priv_cone[r];
            rm.push_back(r);
            compute_blocked(dag, rm, blocked);

            // Build candidate replacement helper lambda
            auto try_replace_root = [&](const std::vector<u64>& new_helpers, std::atomic<int>& counter) -> bool {
                std::vector<u64> next_vals;
                next_vals.reserve(dag.N);
                std::vector<u8> skip(dag.N, 0);
                for (int u : dag.priv_cone[r]) skip[u] = 1;
                for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) next_vals.push_back(dag.vals[i]);
                for (u64 hv : new_helpers) next_vals.push_back(hv);
                int before = (int)best_prog.size();
                if (try_accept_values(P, next_vals, best_prog, rng, 10)) {
                    counter += (before - (int)best_prog.size());
                    return true;
                }
                return false;
            };

            u64 target = dag.vals[r];
            DivMagic dmT = make_magic(target);

            // --- PASS 2A: Exhaustive SPLIT(1,1): target = u op v with u, v in V1(B) -> 2 new helpers! Beats c_priv >= 3! ---
            if (c_priv >= 3) {
                valid_v1.clear();
                for (const auto& e : bd.entries) {
                    if (bd.valid_entry(e, blocked)) valid_v1.push_back(e.val);
                }
                bool hit2a = false;
                for (u64 u : valid_v1) {
                    DivMagic dmU = make_magic(u);
                    inv_ops_w(target, u, P.limit, dmT, dmU, [&](u64 v) {
                        if (hit2a || v == u || v == target) return;
                        if (bd.lookup_valid(v, blocked) >= 0) {
                            if (try_replace_root({u, v}, stats.p2_split11)) {
                                hit2a = true;
                            }
                        }
                    });
                    if (hit2a) break;
                }
                if (hit2a) { improved_round = improved_any = true; break; }
            }

            // --- PASS 2B: Exhaustive Horner3 (ALL leaves a x ALL leaves b -> s in V1(B)): 2 new helpers! Beats c_priv >= 3! ---
            if (c_priv >= 3) {
                bool hit2b = false;
                for (int i = 0; i < dag.N && !hit2b; ++i) {
                    if (blocked[i]) continue;
                    inv_ops_fast(target, bd.bvals[i], P.limit, dmT, bd.bmag[i], bd.blim[i], [&](u64 y) {
                        if (hit2b || bd.in_b.find(y)) return;
                        DivMagic dmY = make_magic(y);
                        for (int j = 0; j < dag.N && !hit2b; ++j) {
                            if (blocked[j]) continue;
                            inv_ops_fast(y, bd.bvals[j], P.limit, dmY, bd.bmag[j], bd.blim[j], [&](u64 s) {
                                if (hit2b || s == y) return;
                                if (bd.lookup_valid(s, blocked) >= 0) {
                                    if (try_replace_root({s, y}, stats.p2_horner3)) {
                                        hit2b = true;
                                    }
                                }
                            });
                        }
                    });
                }
                if (hit2b) { improved_round = improved_any = true; break; }
            }

            // --- PASS 3: Pollard-Rho Exact Divisor Factorization of w in {target, target+-a, target*a} ---
            if (do_rho && c_priv >= 2) {
                // Collect W(r) = {target} U {target +- a, target * a <= L : a in unblocked B}
                // Deduplicate and cap if huge
                std::vector<std::pair<u64, u8>> W; // (w, is_direct: 1 if w==target else 0)
                W.reserve(dag.N * 3);
                W.push_back({target, 1});
                for (int i = 0; i < dag.N; ++i) {
                    if (blocked[i]) continue;
                    u64 a = bd.bvals[i];
                    if (target <= P.limit - a) W.push_back({target + a, 0});
                    if (target != a) W.push_back({target > a ? target - a : a - target, 0});
                    if (a > 1 && target <= bd.blim[i]) W.push_back({target * a, 0});
                }
                std::sort(W.begin(), W.end());
                W.erase(std::unique(W.begin(), W.end(), [](auto& x, auto& y){ return x.first == y.first; }), W.end());

                bool hit3 = false;
                for (auto [w, is_direct] : W) {
                    if (w < 4) continue;
                    u64 root_w = (u64)std::sqrt((long double)w);
                    while ((u128)(root_w + 1) * (root_w + 1) <= w) ++root_w;
                    get_divisors(w, divs, root_w, 512);
                    int base_extra = is_direct ? 0 : 1; // w itself is a new helper if w != target

                    for (u64 u : divs) {
                        if (u <= 1) continue;
                        u64 v = w / u;
                        if (v <= 1) continue;

                        const int* iu = bd.in_b.find(u);
                        bool u_in_B = (iu && !blocked[*iu]);
                        const int* iv = bd.in_b.find(v);
                        bool v_in_B = (iv && !blocked[*iv]);

                        int u_v1 = u_in_B ? -2 : bd.lookup_valid(u, blocked);
                        int v_v1 = v_in_B ? -2 : bd.lookup_valid(v, blocked);
                        bool u_is_v1 = (u_v1 >= 0);
                        bool v_is_v1 = (v_v1 >= 0);

                        // Case 1: u in B, v in B -> cost = base_extra (0 or 1)!
                        if (u_in_B && v_in_B) {
                            if (base_extra < c_priv) {
                                std::vector<u64> nh;
                                if (!is_direct) nh.push_back(w);
                                if (try_replace_root(nh, stats.p3_rho_single)) { hit3 = true; break; }
                            }
                        }
                        // Case 2: one in B, one in V1 -> cost = base_extra + 1 (1 or 2)!
                        else if ((u_in_B && v_is_v1) || (v_in_B && u_is_v1)) {
                            if (base_extra + 1 < c_priv) {
                                std::vector<u64> nh;
                                nh.push_back(u_is_v1 ? u : v);
                                if (!is_direct) nh.push_back(w);
                                if (try_replace_root(nh, stats.p3_rho_single)) { hit3 = true; break; }
                            }
                        }
                        // Case 3: BOTH in V1 -> cost = base_extra + 2 (2 or 3)! T = (a1 op b1)*(a2 op b2) +- a or / a!
                        else if (u_is_v1 && v_is_v1) {
                            int need = base_extra + 1 + (u != v ? 1 : 0);
                            if (need < c_priv) {
                                std::vector<u64> nh = {u};
                                if (v != u) nh.push_back(v);
                                if (!is_direct) nh.push_back(w);
                                if (try_replace_root(nh, stats.p3_rho_single)) { hit3 = true; break; }
                            }
                        }
                        // Case 4: one in B, other in V2 -> cost = base_extra + 2 (2 or 3)!
                        else if (c_priv >= base_extra + 3 && (u_in_B || v_in_B)) {
                            u64 need_v = u_in_B ? v : u;
                            u64 wit = bd.find_v2_witness(need_v, blocked);
                            if (wit) {
                                std::vector<u64> nh = {wit, need_v};
                                if (!is_direct) nh.push_back(w);
                                if (try_replace_root(nh, stats.p3_rho_single)) { hit3 = true; break; }
                            }
                        }
                        // Case 5: one in V1, other in V2 -> cost = base_extra + 3 (3 or 4), beats c_priv >= 5!
                        else if (c_priv >= base_extra + 4 && (u_is_v1 || v_is_v1)) {
                            u64 known_v1 = u_is_v1 ? u : v;
                            u64 need_v2  = u_is_v1 ? v : u;
                            u64 wit = bd.find_v2_witness(need_v2, blocked);
                            if (wit) {
                                std::vector<u64> nh = {known_v1, wit, need_v2};
                                if (!is_direct) nh.push_back(w);
                                if (try_replace_root(nh, stats.p3_rho_single)) { hit3 = true; break; }
                            }
                        }

                        // Record for Multi-Target Shared Divisor Steiner Hubs!
                        // If one factor (say v) is in B (or V1 when c_priv>=3) and the other (u) is NOT in B:
                        if (!u_in_B && v_in_B && c_priv >= base_extra + 1) {
                            auto& vec = shared_div_hits[u];
                            if (vec.empty() || vec.back().root_id != r)
                                vec.push_back({r, (u8)base_extra, v, is_direct ? 0ULL : w});
                        }
                        if (!v_in_B && u_in_B && u != v && c_priv >= base_extra + 1) {
                            auto& vec = shared_div_hits[v];
                            if (vec.empty() || vec.back().root_id != r)
                                vec.push_back({r, (u8)base_extra, u, is_direct ? 0ULL : w});
                        }
                    }
                    if (hit3) break;
                }
                if (hit3) { improved_round = improved_any = true; break; }
            }
        }

        // --- PASS 3B: Multi-Target Shared Divisor Steiner Hub Contraction! ---
        if (!improved_round && do_rho && !shared_div_hits.empty()) {
            // Find any divisor h that helps >= 2 disjoint roots with net saving > cost(h)!
            for (const auto& [hub, hits] : shared_div_hits) {
                if (hits.size() < 2) continue;
                int pot_save = 0;
                for (const auto& ht : hits) pot_save += std::max(0, (int)dag.priv_cone[ht.root_id].size() - (int)ht.extra_ops);
                if (pot_save < 2) continue;

                // Compute union blocked mask of all helped roots
                std::vector<int> rm_all;
                for (const auto& ht : hits) {
                    rm_all.push_back(ht.root_id);
                    for (int u : dag.priv_cone[ht.root_id]) rm_all.push_back(u);
                }
                compute_blocked(dag, rm_all, blocked);

                std::vector<u64> hub_chain;
                if (bd.lookup_valid(hub, blocked) >= 0) {
                    hub_chain = {hub};
                } else if (pot_save >= 3) {
                    u64 w1 = bd.find_v2_witness(hub, blocked);
                    if (w1) hub_chain = {w1, hub};
                }
                if (!hub_chain.empty() && (int)hub_chain.size() < pot_save) {
                    std::vector<u8> skip(dag.N, 0);
                    for (const auto& ht : hits) for (int u : dag.priv_cone[ht.root_id]) skip[u] = 1;
                    std::vector<u64> next_vals;
                    for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) next_vals.push_back(dag.vals[i]);
                    for (u64 hv : hub_chain) next_vals.push_back(hv);
                    for (const auto& ht : hits) if (ht.w_prod) next_vals.push_back(ht.w_prod);
                    int before = (int)best_prog.size();
                    if (try_accept_values(P, next_vals, best_prog, rng, 10)) {
                        stats.p3_rho_multi += (before - (int)best_prog.size());
                        improved_round = improved_any = true;
                        break;
                    }
                }
            }
        }

        if (!improved_round) break;
    }
    return improved_any;
}

// ============================================================================
// PASS 4: Global Multi-Target R1/R2 Backward-Frontier Steiner Hub Contraction!
// Finds 1-step (V1) and 2-step (V2) Steiner hubs h that simultaneously collapse
// >= 2 roots' private cones via R1 or R2 tails!
// ============================================================================
static bool run_pass4_steiner_hubs(const Puzzle& P, Program& best_prog, Rng& rng, PassStats& stats) {
    bool improved_any = false;
    for (int round = 0; round < 6; ++round) {
        DagState dag(P);
        if (!dag.load_from_program(best_prog)) break;
        BaseDict bd;
        bd.build(dag.vals, P.limit);

        std::vector<int> roots;
        for (int x : dag.topo) if (!dag.priv_cone[x].empty()) roots.push_back(x);
        if (roots.size() < 2) break;

        // Part A: Index EVERY entry in V1(V) and accumulate total savings across all roots via R1 and R2!
        size_t n_v1 = bd.entries.size();
        std::vector<int> v1_gain(n_v1, 0);
        struct TailInfo { int root_id; u64 y_mid; u8 extra; }; // y_mid == 0 if R1, else R2 intermediate
        std::vector<std::vector<TailInfo>> v1_helps(n_v1);

        // Part B: Hash table of ALL R1(r_i) values across all roots (only ~15,000 entries!)
        // so we can intersect R1 x R1 AND R1 x R2 in L2 cache with zero RAM blowup!
        struct R1Ref { int root_id; };
        FlatMap<int> r1_map;
        r1_map.init(roots.size() * dag.N * 3 + 256);
        std::vector<u64> r1_vals;
        std::vector<std::vector<int>> r1_roots; // r1_roots[idx] = list of roots reachable in 1 op from r1_vals[idx]

        std::vector<u8> blocked;
        std::vector<u64> r1_cur;
        std::vector<u32> v1_seen_root(n_v1, 0);
        u32 cur_mark = 0;

        for (int r : roots) {
            int c_priv = (int)dag.priv_cone[r].size();
            std::vector<int> rm = dag.priv_cone[r];
            rm.push_back(r);
            compute_blocked(dag, rm, blocked);

            u64 target = dag.vals[r];
            DivMagic dmT = make_magic(target);
            r1_cur.clear();
            ++cur_mark;

            // Compute R1(r)
            for (int i = 0; i < dag.N; ++i) {
                if (blocked[i]) continue;
                inv_ops_fast(target, bd.bvals[i], P.limit, dmT, bd.bmag[i], bd.blim[i], [&](u64 y) {
                    if (bd.in_b.find(y)) return;
                    r1_cur.push_back(y);
                });
            }
            std::sort(r1_cur.begin(), r1_cur.end());
            r1_cur.erase(std::unique(r1_cur.begin(), r1_cur.end()), r1_cur.end());

            for (u64 y : r1_cur) {
                // Check if y in V1
                int idx_v1 = bd.lookup_valid(y, blocked);
                if (idx_v1 >= 0 && v1_seen_root[idx_v1] != cur_mark) {
                    v1_seen_root[idx_v1] = cur_mark;
                    v1_gain[idx_v1] += c_priv; // 0 extra intermediates after y!
                    v1_helps[idx_v1].push_back({r, 0ULL, 0});
                }
                // Record y in global R1 map
                bool cr = false;
                int rid = (int)r1_vals.size();
                int& slot = r1_map.get_or_create(y, rid, cr);
                if (cr) {
                    r1_vals.push_back(y);
                    r1_roots.push_back({r});
                } else {
                    if (r1_roots[slot].back() != r) r1_roots[slot].push_back(r);
                }
            }

            // Compute R2(r) for c_priv >= 2 (saves c_priv - 1 >= 1 intermediate!)
            if (c_priv >= 2) {
                for (u64 y : r1_cur) {
                    DivMagic dmY = make_magic(y);
                    for (int j = 0; j < dag.N; ++j) {
                        if (blocked[j]) continue;
                        inv_ops_fast(y, bd.bvals[j], P.limit, dmY, bd.bmag[j], bd.blim[j], [&](u64 h) {
                            if (h == y || bd.in_b.find(h)) return;
                            int idx_v1 = bd.lookup_valid(h, blocked);
                            if (idx_v1 >= 0 && v1_seen_root[idx_v1] != cur_mark) {
                                v1_seen_root[idx_v1] = cur_mark;
                                v1_gain[idx_v1] += (c_priv - 1);
                                v1_helps[idx_v1].push_back({r, y, 1});
                            }
                        });
                    }
                }
            }
        }

        bool improved_round = false;

        // Check Part A: Any V1 hub h with total gain >= 2 (adding h costs 1, saves >= 2 -> net gain >= 1!)
        std::vector<std::pair<int, int>> top_v1;
        for (size_t i = 0; i < n_v1; ++i) {
            if (v1_gain[i] >= 2 && v1_helps[i].size() >= 2) {
                top_v1.push_back({v1_gain[i], (int)i});
            }
        }
        std::sort(top_v1.rbegin(), top_v1.rend());
        for (size_t ti = 0; ti < std::min<size_t>(top_v1.size(), 40); ++ti) {
            int idx = top_v1[ti].second;
            u64 hub = bd.entries[idx].val;
            const auto& helps = v1_helps[idx];

            // Build candidate set: delete private cones of all helped roots, add hub + y_mids!
            std::vector<u8> skip(dag.N, 0);
            for (const auto& h : helps) for (int u : dag.priv_cone[h.root_id]) skip[u] = 1;
            std::vector<u64> next_vals;
            for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) next_vals.push_back(dag.vals[i]);
            next_vals.push_back(hub);
            for (const auto& h : helps) if (h.y_mid) next_vals.push_back(h.y_mid);

            int before = (int)best_prog.size();
            if (try_accept_values(P, next_vals, best_prog, rng, 10)) {
                stats.p4_steiner_v1 += (before - (int)best_prog.size());
                improved_round = improved_any = true;
                break;
            }
        }
        if (improved_round) continue;

        // Check Part B: R1 x R1 and R1 x R2 multi-root Steiner hubs (2-step hubs h in V2!)
        // Accumulate R2 hits against r1_map
        std::vector<std::vector<TailInfo>> r1_extra_helps(r1_vals.size());
        for (int r : roots) {
            int c_priv = (int)dag.priv_cone[r].size();
            if (c_priv < 2) continue;
            std::vector<int> rm = dag.priv_cone[r];
            rm.push_back(r);
            compute_blocked(dag, rm, blocked);

            u64 target = dag.vals[r];
            DivMagic dmT = make_magic(target);
            r1_cur.clear();
            for (int i = 0; i < dag.N; ++i) {
                if (blocked[i]) continue;
                inv_ops_fast(target, bd.bvals[i], P.limit, dmT, bd.bmag[i], bd.blim[i], [&](u64 y) {
                    if (!bd.in_b.find(y)) r1_cur.push_back(y);
                });
            }
            std::sort(r1_cur.begin(), r1_cur.end());
            r1_cur.erase(std::unique(r1_cur.begin(), r1_cur.end()), r1_cur.end());

            for (u64 y : r1_cur) {
                DivMagic dmY = make_magic(y);
                for (int j = 0; j < dag.N; ++j) {
                    if (blocked[j]) continue;
                    inv_ops_fast(y, bd.bvals[j], P.limit, dmY, bd.bmag[j], bd.blim[j], [&](u64 h) {
                        if (h == y) return;
                        int* slot = r1_map.find(h);
                        if (!slot) return;
                        // Check r is not already in r1_roots[*slot] or r1_extra_helps[*slot]
                        auto& rlist = r1_roots[*slot];
                        if (std::find(rlist.begin(), rlist.end(), r) != rlist.end()) return;
                        auto& elist = r1_extra_helps[*slot];
                        if (!elist.empty() && elist.back().root_id == r) return;
                        elist.push_back({r, y, 1});
                    });
                }
            }
        }

        // Score every r1_vals[idx] that helps >= 2 roots (via R1 or R2) with potential saving >= 3!
        std::vector<std::pair<int, int>> top_hubs;
        for (size_t idx = 0; idx < r1_vals.size(); ++idx) {
            size_t cnt = r1_roots[idx].size() + r1_extra_helps[idx].size();
            if (cnt < 2) continue;
            int pot = 0;
            for (int r : r1_roots[idx]) pot += (int)dag.priv_cone[r].size();
            for (const auto& e : r1_extra_helps[idx]) pot += (int)dag.priv_cone[e.root_id].size() - 1;
            if (pot >= 3) top_hubs.push_back({pot, (int)idx});
        }
        std::sort(top_hubs.rbegin(), top_hubs.rend());

        for (size_t ti = 0; ti < std::min<size_t>(top_hubs.size(), 80); ++ti) {
            int pot = top_hubs[ti].first;
            int idx = top_hubs[ti].second;
            u64 hub = r1_vals[idx];

            std::vector<int> rm_all;
            for (int r : r1_roots[idx]) {
                rm_all.push_back(r);
                for (int u : dag.priv_cone[r]) rm_all.push_back(u);
            }
            for (const auto& e : r1_extra_helps[idx]) {
                rm_all.push_back(e.root_id);
                for (int u : dag.priv_cone[e.root_id]) rm_all.push_back(u);
            }
            compute_blocked(dag, rm_all, blocked);

            // Check cost(hub) <= 2 (in V1 or V2)!
            std::vector<u64> hub_chain;
            if (bd.lookup_valid(hub, blocked) >= 0) {
                hub_chain = {hub};
            } else {
                u64 w1 = bd.find_v2_witness(hub, blocked);
                if (w1) hub_chain = {w1, hub};
            }
            if (!hub_chain.empty() && (int)hub_chain.size() < pot) {
                std::vector<u8> skip(dag.N, 0);
                for (int r : r1_roots[idx]) for (int u : dag.priv_cone[r]) skip[u] = 1;
                for (const auto& e : r1_extra_helps[idx]) for (int u : dag.priv_cone[e.root_id]) skip[u] = 1;
                std::vector<u64> next_vals;
                for (int i = dag.k; i < dag.N; ++i) if (!skip[i]) next_vals.push_back(dag.vals[i]);
                for (u64 hv : hub_chain) next_vals.push_back(hv);
                for (const auto& e : r1_extra_helps[idx]) next_vals.push_back(e.y_mid);

                int before = (int)best_prog.size();
                if (try_accept_values(P, next_vals, best_prog, rng, 10)) {
                    stats.p4_steiner_r1r2 += (before - (int)best_prog.size());
                    improved_round = improved_any = true;
                    break;
                }
            }
        }

        if (!improved_round) break;
    }
    return improved_any;
}

// ============================================================================
// PASS 5: Algebraic E-Graph Equality Saturation + Minimum-Steiner-DAG Extraction
// Saturates AC re-associations, distributive factoring, bilinear/Karatsuba,
// difference of squares, exact-division rewrites, and pairwise target GCDs!
// ============================================================================
static bool run_pass5_algebraic_egraph(const Puzzle& P, Program& best_prog, Rng& rng, PassStats& stats) {
    DagState dag(P);
    if (!dag.load_from_program(best_prog)) return false;

    u64 L = P.limit;
    FlatSet in_eg;
    in_eg.init(4096);
    std::vector<u64> eg_vals;
    auto add_eg = [&](u64 v) {
        if (v == 0 || v > L) return;
        if (in_eg.insert(v)) eg_vals.push_back(v);
    };

    for (u64 v : dag.vals) add_eg(v);
    int n_orig = (int)eg_vals.size();

    // Helper: add all valid +-*/ between two values
    auto add_ops = [&](u64 a, u64 b) {
        if (a <= L - b) add_eg(a + b);
        if (a > b) add_eg(a - b); else if (b > a) add_eg(b - a);
        if (a > 1 && b > 1 && (u128)a * b <= L) add_eg(a * b);
        if (a > b && b > 1 && a % b == 0) add_eg(a / b);
        if (b > a && a > 1 && b % a == 0) add_eg(b / a);
    };

    // 1. AC Re-association of Additive & Multiplicative Chains (depth 2 & 3!)
    for (int x : dag.topo) {
        int a = dag.da[x], b = dag.db[x];
        char op1 = dag.dop[x];
        for (int child : {a, b}) {
            if (child < dag.k) continue;
            int other = (child == a) ? b : a;
            char op2 = dag.dop[child];
            int ca = dag.da[child], cb = dag.db[child];
            u64 vo = dag.vals[other], vca = dag.vals[ca], vcb = dag.vals[cb];
            // Additive AC: (ca +- cb) +- other -> regroup (ca +- other), (cb +- other)
            if ((op1 == '+' || op1 == '-') && (op2 == '+' || op2 == '-')) {
                add_ops(vca, vo);
                add_ops(vcb, vo);
            }
            // Multiplicative/Divisive AC: (ca * cb) * other, (ca * cb) / other -> regroup
            if ((op1 == '*' || op1 == '/') && (op2 == '*' || op2 == '/')) {
                add_ops(vca, vo);
                add_ops(vcb, vo);
            }
            // Distributive Expansion & Contraction:
            // (ca +- cb) * other -> ca*other, cb*other
            if (op1 == '*' && (op2 == '+' || op2 == '-')) {
                if ((u128)vca * vo <= L) add_eg(vca * vo);
                if ((u128)vcb * vo <= L) add_eg(vcb * vo);
            }
            // (ca * cb) +- other: if other divides ca or cb -> exact factoring!
            if ((op1 == '+' || op1 == '-') && op2 == '*') {
                if (vo > 1 && vca % vo == 0) {
                    u64 q = vca / vo;
                    add_eg(q);
                    if ((u128)q * vcb <= L) add_eg(q * vcb);
                }
                if (vo > 1 && vcb % vo == 0) {
                    u64 q = vcb / vo;
                    add_eg(q);
                    if ((u128)q * vca <= L) add_eg(q * vca);
                }
                // If other is itself a product (da2 * db2): distributive & bilinear identities!
                if (other >= dag.k && dag.dop[other] == '*') {
                    u64 oa = dag.vals[dag.da[other]], ob = dag.vals[dag.db[other]];
                    // Shared factor factoring: a*b +- a*c -> a*(b +- c)
                    if (vca == oa) { add_ops(vcb, ob); }
                    if (vca == ob) { add_ops(vcb, oa); }
                    if (vcb == oa) { add_ops(vca, ob); }
                    if (vcb == ob) { add_ops(vca, oa); }
                    // Generalized bilinear: a*b +- c*d -> a*(b+d) - (a-c)*d
                    u64 g1 = gcd_u64(vca, oa); if (g1 > 1) { add_eg(g1); add_eg(vca / g1); add_eg(oa / g1); }
                    u64 g2 = gcd_u64(vcb, ob); if (g2 > 1) { add_eg(g2); add_eg(vcb / g2); add_eg(ob / g2); }
                    if (vca != oa && vcb != ob) {
                        u64 dc = vca > oa ? vca - oa : oa - vca;
                        add_eg(dc);
                        if (vcb <= L - ob) {
                            u64 sb = vcb + ob;
                            add_eg(sb);
                            if ((u128)vca * sb <= L) add_eg(vca * sb);
                            if ((u128)dc * ob <= L) add_eg(dc * ob);
                        }
                    }
                }
            }
            // Exact division rewrites: (a*b +- a)/a -> b +- 1; (a*b)/c -> (a/c)*b
            if (op1 == '/' && child == a && op2 == '*') {
                if (vo > 1 && vca % vo == 0) { u64 q = vca / vo; add_eg(q); }
                if (vo > 1 && vcb % vo == 0) { u64 q = vcb / vo; add_eg(q); }
            }
        }
        // Difference of squares: a*a - b*b <-> (a-b)*(a+b)
        if (op1 == '-' && a >= dag.k && b >= dag.k &&
            dag.dop[a] == '*' && dag.da[a] == dag.db[a] &&
            dag.dop[b] == '*' && dag.da[b] == dag.db[b]) {
            u64 sa = dag.vals[dag.da[a]], sb = dag.vals[dag.da[b]];
            if (sa > sb) { add_eg(sa - sb); if (sa <= L - sb) add_eg(sa + sb); }
        }
        // Product -> difference of squares: u * v = ((u+v)/2)^2 - ((u-v)/2)^2 when u === v (mod 2)
        if (op1 == '*') {
            u64 va = dag.vals[a], vb = dag.vals[b];
            if ((va & 1) == (vb & 1) && va != vb && va <= L - vb) {
                u64 mid = (va + vb) >> 1;
                u64 dif = (va > vb ? va - vb : vb - va) >> 1;
                if ((u128)mid * mid <= L) {
                    add_eg(mid); add_eg(dif);
                    add_eg(mid * mid); add_eg(dif * dif);
                }
            }
        }
    }

    // 2. Cross-cone shared-factor products (all products sharing a factor!)
    std::unordered_map<u64, std::vector<u64>> mul_partners;
    for (int x : dag.topo) {
        if (dag.dop[x] == '*') {
            u64 va = dag.vals[dag.da[x]], vb = dag.vals[dag.db[x]];
            mul_partners[va].push_back(vb);
            if (vb != va) mul_partners[vb].push_back(va);
        }
    }
    for (const auto& [fac, partners] : mul_partners) {
        if (partners.size() < 2 || partners.size() > 24) continue;
        for (size_t i = 0; i < partners.size(); ++i) {
            for (size_t j = i + 1; j < partners.size(); ++j) {
                u64 b = partners[i], c = partners[j];
                if (b <= L - c) add_eg(b + c);
                if (b != c) add_eg(b > c ? b - c : c - b);
            }
        }
    }

    // 3. Pairwise Target GCDs & Exact Differences & Exact Quotients
    for (size_t i = 0; i < P.targets.size(); ++i) {
        for (size_t j = i + 1; j < P.targets.size(); ++j) {
            u64 a = P.targets[i], b = P.targets[j];
            u64 g = gcd_u64(a, b);
            if (g > 1 && g < a) {
                add_eg(g);
                add_eg(a / g);
                add_eg(b / g);
            }
            if (b - a <= L) add_eg(b - a);
            if (b % a == 0) add_eg(b / a);
        }
    }

    if ((int)eg_vals.size() <= n_orig) return false;
    // Cap E-graph size if huge so extraction stays super fast (keep original + highest-connectivity new values!)
    if (eg_vals.size() > 750) {
        // Keep all originals, score extras by how many triples they form with originals
        std::vector<std::pair<int, u64>> scored;
        scored.reserve(eg_vals.size() - n_orig);
        for (size_t idx = n_orig; idx < eg_vals.size(); ++idx) {
            u64 w = eg_vals[idx];
            int deg = 0;
            DivMagic dmw = make_magic(w);
            for (int i = 0; i < dag.N; ++i) {
                u64 a = dag.vals[i];
                if (w <= L - a && dag.v2id.find(w + a)) ++deg;
                if (w != a && dag.v2id.find(w > a ? w - a : a - w)) ++deg;
                if (a > 1 && w > 1 && (u128)w * a <= L && dag.v2id.find(w * a)) ++deg;
                if (w > a && a > 1 && w % a == 0 && dag.v2id.find(w / a)) ++deg;
            }
            if (deg >= 2) scored.push_back({deg, w});
        }
        std::sort(scored.rbegin(), scored.rend());
        eg_vals.resize(n_orig);
        for (size_t i = 0; i < std::min<size_t>(scored.size(), 450); ++i) eg_vals.push_back(scored[i].second);
    }

    std::vector<u64> nonstarts;
    for (u64 v : eg_vals) {
        bool is_s = false;
        for (u64 s : P.starts) if (s == v) { is_s = true; break; }
        if (!is_s) nonstarts.push_back(v);
    }

    std::vector<u64> extracted;
    if (extract_from_egraph(P, nonstarts, (int)best_prog.size(), extracted, rng, 20)) {
        int before = (int)best_prog.size();
        if (try_accept_values(P, extracted, best_prog, rng, 12)) {
            stats.p5_algebraic += (before - (int)best_prog.size());
            return true;
        }
    }
    return false;
}

// ============================================================================
// Main Driver (<= 3 threads!)
// ============================================================================
int main(int argc, char** argv) {
    std::string puzzles_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv";
    std::string zikuan_path  = "D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\zikuanqi-santa\\submission.csv";
    std::string yeshen_path  = "D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\yeshenyue-santa\\data\\best_verified.csv";
    std::string merged_path  = "D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\yeshenyue-santa\\data\\merged_best_v1.csv";
    std::string starts_path  = "D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\zikuanqi-santa\\vendor\\slow_cooling\\starts.csv";
    std::string out_path     = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_egraph_steiner\\submission_phase1.csv";

    int num_threads = 3;
    int max_puzzles = 1000;
    bool do_rho = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) num_threads = std::min(3, std::stoi(argv[++i]));
        else if (a == "--max" && i + 1 < argc) max_puzzles = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--in" && i + 1 < argc) zikuan_path = argv[++i];
        else if (a == "--norho") do_rho = false;
    }

    auto t0 = Clock::now();
    auto puzzles = load_puzzles_csv(puzzles_path);
    auto sub_z = load_submission_csv(zikuan_path);
    auto sub_y = load_submission_csv(yeshen_path);
    auto sub_m = load_submission_csv(merged_path);
    auto sub_s = load_starts_csv(starts_path);

    int total_z = 0;
    for (const auto& p : puzzles) total_z += (int)sub_z[p.id].size();
    std::cout << "Loaded " << puzzles.size() << " puzzles. Baseline Zikuan score = " << total_z
              << ", threads = " << num_threads << ", do_rho = " << do_rho << "\n" << std::flush;

    std::unordered_map<std::string, Program> best_subs = sub_z;
    PassStats stats;
    std::atomic<int> next_idx{0};
    std::atomic<int> done_cnt{0};
    std::atomic<int> total_min_lineage{0};
    std::mutex io_mtx;

    int Np = std::min<int>((int)puzzles.size(), max_puzzles);

    auto worker = [&](int tid) {
        Rng rng(0x9e3779b97f4a7c15ULL ^ ((u64)(tid + 1) * 0xbf58476d1ce4e5b9ULL));
        while (true) {
            int idx = next_idx.fetch_add(1);
            if (idx >= Np) break;
            const Puzzle& P = puzzles[idx];

            // Collect all lineages for this puzzle
            std::vector<Program> lineages;
            lineages.push_back(sub_z.at(P.id));
            if (sub_y.count(P.id)) lineages.push_back(sub_y.at(P.id));
            if (sub_m.count(P.id)) lineages.push_back(sub_m.at(P.id));
            if (sub_s.count(P.id)) {
                for (const auto& sp : sub_s.at(P.id)) lineages.push_back(sp);
            }

            Program cur_best = lineages[0];
            for (const auto& pr : lineages) {
                if (pr.size() < cur_best.size() && verify_program(P, pr)) cur_best = pr;
            }
            int z_len = (int)lineages[0].size();
            int lin_min = (int)cur_best.size();
            total_min_lineage += lin_min;

            // --- PASS 0: Deduplicate any program with recomputed values (e.g. scored_0051!) ---
            {
                auto uvals = program_values(P, cur_best);
                if (uvals.size() < cur_best.size()) {
                    int bef = (int)cur_best.size();
                    if (try_accept_values(P, uvals, cur_best, rng, 32)) {
                        stats.p0_dedup += (bef - (int)cur_best.size());
                    }
                }
            }

            // --- PASS 1: Multi-Lineage Union E-Graph + Bridge Saturation + Steiner Extraction ---
            {
                std::unordered_set<u64> u_all;
                std::vector<std::unordered_set<u64>> vsets;
                for (const auto& pr : lineages) {
                    auto vs = program_values(P, pr);
                    std::unordered_set<u64> st(vs.begin(), vs.end());
                    bool dup = false;
                    for (const auto& prev : vsets) if (prev == st) { dup = true; break; }
                    if (!dup) {
                        vsets.push_back(std::move(st));
                        for (u64 v : vs) u_all.insert(v);
                    }
                }
                if (vsets.size() >= 2) {
                    std::vector<u64> u_vec(u_all.begin(), u_all.end());
                    std::vector<u64> ext;
                    if (extract_from_egraph(P, u_vec, (int)cur_best.size(), ext, rng, 28)) {
                        int bef = (int)cur_best.size();
                        if (try_accept_values(P, ext, cur_best, rng, 14)) {
                            stats.p1_union += (bef - (int)cur_best.size());
                        }
                    }
                }
            }

            // --- PASS 2 & 3: Exhaustive SPLIT(1,1) + Exhaustive Horner3 + Pollard-Rho Divisor E-Graph ---
            run_pass2_and_3(P, cur_best, rng, stats, do_rho);

            // --- PASS 4: Global Multi-Target R1/R2 Steiner Hub Contraction ---
            run_pass4_steiner_hubs(P, cur_best, rng, stats);

            // --- PASS 5: Algebraic E-Graph Saturation + Steiner Extraction ---
            run_pass5_algebraic_egraph(P, cur_best, rng, stats);

            // If improved, iterate Pass 2/3/4 once more to cascade gains!
            if ((int)cur_best.size() < lin_min) {
                run_pass2_and_3(P, cur_best, rng, stats, do_rho);
                run_pass4_steiner_hubs(P, cur_best, rng, stats);
            }

            int d = ++done_cnt;
            if ((int)cur_best.size() < z_len) {
                std::lock_guard<std::mutex> lk(io_mtx);
                best_subs[P.id] = cur_best;
                std::cout << "  [IMPROVED] " << P.id << ": zikuan=" << z_len
                          << " lin_min=" << lin_min << " -> new=" << cur_best.size()
                          << " (save " << (z_len - (int)cur_best.size())
                          << ", novel=" << (lin_min - (int)cur_best.size()) << ")\n" << std::flush;
            }
            if (d % 100 == 0 || d == Np) {
                double el = std::chrono::duration<double>(Clock::now() - t0).count();
                std::lock_guard<std::mutex> lk(io_mtx);
                std::cout << "[Progress " << d << "/" << Np << " in " << std::fixed << std::setprecision(1) << el << "s]"
                          << " p0_dedup=" << stats.p0_dedup
                          << " p1_union=" << stats.p1_union
                          << " p2_sp11=" << stats.p2_split11
                          << " p2_h3=" << stats.p2_horner3
                          << " p3_rho1=" << stats.p3_rho_single
                          << " p3_rhoM=" << stats.p3_rho_multi
                          << " p4_v1=" << stats.p4_steiner_v1
                          << " p4_r12=" << stats.p4_steiner_r1r2
                          << " p5_alg=" << stats.p5_algebraic << "\n" << std::flush;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < num_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    int final_score = 0;
    for (const auto& p : puzzles) final_score += (int)best_subs[p.id].size();
    double el = std::chrono::duration<double>(Clock::now() - t0).count();
    std::cout << "\n=== PHASE 1 COMPLETE in " << std::fixed << std::setprecision(1) << el << "s ===\n";
    std::cout << "Baseline Zikuan: " << total_z << "\n";
    std::cout << "Lineage min:     " << total_min_lineage.load() << " (for first " << Np << " puzzles)\n";
    std::cout << "Final score:     " << final_score << " (delta vs Zikuan = " << (final_score - total_z) << ")\n";
    std::cout << "Breakdown: p0_dedup=" << stats.p0_dedup
              << " p1_union=" << stats.p1_union
              << " p2_sp11=" << stats.p2_split11
              << " p2_h3=" << stats.p2_horner3
              << " p3_rho1=" << stats.p3_rho_single
              << " p3_rhoM=" << stats.p3_rho_multi
              << " p4_v1=" << stats.p4_steiner_v1
              << " p4_r12=" << stats.p4_steiner_r1r2
              << " p5_alg=" << stats.p5_algebraic << "\n";

    write_submission_csv(out_path, puzzles, best_subs);
    std::cout << "Wrote " << out_path << "\n";
    return 0;
}
