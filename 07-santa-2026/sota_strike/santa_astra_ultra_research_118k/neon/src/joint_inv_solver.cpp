#include "elf_core.hpp"
#include <chrono>
#include <iomanip>

using Clock = std::chrono::steady_clock;

// ============================================================================
// Common exact 1-op extension table V1 over an active pool W
// ============================================================================
struct V1Entry {
    u64 val;
    char op;
    int p1; // dag index
    int p2; // dag index
};

struct ClosurePlan {
    int cost = 999; // number of NEW instructions needed
    // Each op in steps refers either to existing dag index (>=0) or negative (-1 - step_idx)
    struct Step {
        char op;
        int a; // >=0: dag idx; <0: -1 - prev_step_idx
        int b;
        u64 val;
    };
    std::vector<Step> steps;
    int shared_bonus = 0;
};

// ============================================================================
// Fast flat open-addressing hash table for u64 -> int (15x faster, tiny RAM)
// ============================================================================
struct FastU64Map {
    std::vector<u64> keys;
    std::vector<int> vals;
    size_t mask = 0;

    static inline size_t hash64(u64 x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return (size_t)(x ^ (x >> 31));
    }

    void reset(size_t expected) {
        size_t cap = 64;
        while (cap < expected * 2 + 16) cap <<= 1;
        keys.assign(cap, 0ULL);
        vals.assign(cap, -1);
        mask = cap - 1;
    }

    inline bool insert_if_absent(u64 k, int v) {
        size_t i = hash64(k) & mask;
        while (true) {
            u64 ck = keys[i];
            if (ck == 0ULL) {
                keys[i] = k;
                vals[i] = v;
                return true;
            }
            if (ck == k) return false;
            i = (i + 1) & mask;
        }
    }

    inline int find_idx(u64 k) const {
        if (mask == 0 || k == 0ULL) return -1;
        size_t i = hash64(k) & mask;
        while (true) {
            u64 ck = keys[i];
            if (ck == k) return vals[i];
            if (ck == 0ULL) return -1;
            i = (i + 1) & mask;
        }
    }

    inline bool contains(u64 k) const { return find_idx(k) >= 0; }
};

struct V1Table {
    std::vector<V1Entry> items; // sorted by val
    FastU64Map val_to_idx;      // val -> index in items
    FastU64Map w_val_to_dag;    // val in W -> dag idx
    std::vector<std::pair<u64, int>> w_sorted; // (val, dag_idx) sorted by val

    void build(const std::vector<DagNode> &dag, const std::vector<int> &W, u64 limit) {
        items.clear();
        w_val_to_dag.reset(W.size() + 8);
        w_sorted.clear();
        w_sorted.reserve(W.size());
        for (int idx : W) {
            u64 v = dag[idx].val;
            if (w_val_to_dag.insert_if_absent(v, idx)) {
                w_sorted.push_back({v, idx});
            }
        }
        std::sort(w_sorted.begin(), w_sorted.end());
        int n = (int)w_sorted.size();
        items.reserve(n * n * 2 + 16);
        FastU64Map seen;
        seen.reset((size_t)n * n * 2 + 32);

        auto add_cand = [&](u64 v, char op, int p1, int p2) {
            if (v == 0 || v > limit) return;
            if (w_val_to_dag.contains(v)) return;
            if (!seen.insert_if_absent(v, 1)) return;
            items.push_back({v, op, p1, p2});
        };

        for (int i = 0; i < n; ++i) {
            u64 a = w_sorted[i].first;
            int ia = w_sorted[i].second;
            u64 out;
            if (safe_add(a, a, limit, out)) add_cand(out, '+', ia, ia);
            if (safe_mul(a, a, limit, out)) add_cand(out, '*', ia, ia);
            add_cand(1, '/', ia, ia);
            for (int j = i + 1; j < n; ++j) {
                u64 b = w_sorted[j].first; // b > a
                int ib = w_sorted[j].second;
                if (safe_add(a, b, limit, out)) add_cand(out, '+', ia, ib);
                add_cand(b - a, '-', ib, ia);
                if (safe_mul(a, b, limit, out)) add_cand(out, '*', ia, ib);
                if (b % a == 0) add_cand(b / a, '/', ib, ia);
            }
        }
        std::sort(items.begin(), items.end(), [](const V1Entry &x, const V1Entry &y) {
            return x.val < y.val;
        });
        val_to_idx.reset(items.size() + 16);
        for (int i = 0; i < (int)items.size(); ++i) {
            val_to_idx.insert_if_absent(items[i].val, i);
        }
    }

    // Binary search index of first element >= target
    int lower_bound_v1(u64 x) const {
        int lo = 0, hi = (int)items.size();
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (items[mid].val < x) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    int lower_bound_w(u64 x) const {
        int lo = 0, hi = (int)w_sorted.size();
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (w_sorted[mid].first < x) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    u64 nearest_w_dist(u64 x) const {
        if (w_sorted.empty()) return x;
        int pos = lower_bound_w(x);
        u64 best = x;
        if (pos < (int)w_sorted.size()) best = std::min(best, w_sorted[pos].first - x);
        if (pos > 0) best = std::min(best, x - w_sorted[pos - 1].first);
        return best;
    }
};

inline double log2p1(u64 x) {
    return std::log2((double)x + 1.0);
}

// ============================================================================
// Exact closure finder up to cost 4 (plus bilinear cost 5) over W and V1
// ============================================================================
inline ClosurePlan find_exact_closure(
    const Puzzle &puz,
    const std::vector<DagNode> & /*dag*/,
    const V1Table &vt,
    u64 T,
    int max_cost = 5
) {
    ClosurePlan best;
    if (vt.w_val_to_dag.contains(T)) {
        best.cost = 0;
        return best;
    }
    // Cost 1: T in V1
    int idx1 = vt.val_to_idx.find_idx(T);
    if (idx1 >= 0) {
        const auto &e = vt.items[idx1];
        best.cost = 1;
        best.steps = {{e.op, e.p1, e.p2, e.val}};
        return best;
    }
    if (max_cost < 2) return best;

    // Cost 2: T = x op y with x in V1, y in W
    for (const auto &wy : vt.w_sorted) {
        u64 y = wy.first;
        int iy = wy.second;
        if (T > y) {
            int k = vt.val_to_idx.find_idx(T - y);
            if (k >= 0) {
                const auto &e = vt.items[k];
                best.cost = 2;
                best.steps = {{e.op, e.p1, e.p2, e.val}, {'+', -1, iy, T}};
                return best;
            }
        }
        u64 ty;
        if (safe_add(T, y, puz.limit, ty)) {
            int k = vt.val_to_idx.find_idx(ty);
            if (k >= 0) {
                const auto &e = vt.items[k];
                best.cost = 2;
                best.steps = {{e.op, e.p1, e.p2, e.val}, {'-', -1, iy, T}};
                return best;
            }
        }
        if (y > T) {
            int k = vt.val_to_idx.find_idx(y - T);
            if (k >= 0) {
                const auto &e = vt.items[k];
                best.cost = 2;
                best.steps = {{e.op, e.p1, e.p2, e.val}, {'-', iy, -1, T}};
                return best;
            }
        }
        if (y > 1 && T % y == 0) {
            int k = vt.val_to_idx.find_idx(T / y);
            if (k >= 0) {
                const auto &e = vt.items[k];
                best.cost = 2;
                best.steps = {{e.op, e.p1, e.p2, e.val}, {'*', -1, iy, T}};
                return best;
            }
        }
        if (y > 1 && safe_mul(T, y, puz.limit, ty)) {
            int k = vt.val_to_idx.find_idx(ty);
            if (k >= 0) {
                const auto &e = vt.items[k];
                best.cost = 2;
                best.steps = {{e.op, e.p1, e.p2, e.val}, {'/', -1, iy, T}};
                return best;
            }
        }
        if (y > T && y % T == 0) {
            int k = vt.val_to_idx.find_idx(y / T);
            if (k >= 0) {
                const auto &e = vt.items[k];
                best.cost = 2;
                best.steps = {{e.op, e.p1, e.p2, e.val}, {'/', iy, -1, T}};
                return best;
            }
        }
    }
    if (max_cost < 3) return best;

    // Cost 3a: T = x op y with BOTH x, y in V1
    int nV1 = (int)vt.items.size();
    for (int i = 0; i < nV1; ++i) {
        const auto &e1 = vt.items[i];
        u64 x = e1.val;
        if (T > x) {
            int k = vt.val_to_idx.find_idx(T - x);
            if (k >= 0) {
                const auto &e2 = vt.items[k];
                if (k == i) {
                    best.cost = 2;
                    best.steps = {{e1.op, e1.p1, e1.p2, e1.val}, {'+', -1, -1, T}};
                    return best;
                }
                best.cost = 3;
                best.steps = {{e1.op, e1.p1, e1.p2, e1.val}, {e2.op, e2.p1, e2.p2, e2.val}, {'+', -1, -2, T}};
                return best;
            }
        }
        if (x > T) {
            int k = vt.val_to_idx.find_idx(x - T);
            if (k >= 0) {
                const auto &e2 = vt.items[k];
                best.cost = 3;
                best.steps = {{e1.op, e1.p1, e1.p2, e1.val}, {e2.op, e2.p1, e2.p2, e2.val}, {'-', -1, -2, T}};
                return best;
            }
        }
        if (x > 1 && T % x == 0) {
            u64 y = T / x;
            if (y >= x) {
                int k = vt.val_to_idx.find_idx(y);
                if (k >= 0) {
                    const auto &e2 = vt.items[k];
                    if (k == i) {
                        best.cost = 2;
                        best.steps = {{e1.op, e1.p1, e1.p2, e1.val}, {'*', -1, -1, T}};
                        return best;
                    }
                    best.cost = 3;
                    best.steps = {{e1.op, e1.p1, e1.p2, e1.val}, {e2.op, e2.p1, e2.p2, e2.val}, {'*', -1, -2, T}};
                    return best;
                }
            }
        }
    }

    // Cost 3b: T = (a * b) ± c with a, c in W and b in V1
    int nw = (int)vt.w_sorted.size();
    for (int i = 0; i < nw; ++i) {
        u64 a = vt.w_sorted[i].first;
        int ia = vt.w_sorted[i].second;
        if (a <= 1) continue;
        for (int j = 0; j < nw; ++j) {
            u64 c = vt.w_sorted[j].first;
            int ic = vt.w_sorted[j].second;
            if (T > c && (T - c) % a == 0) {
                int k = vt.val_to_idx.find_idx((T - c) / a);
                if (k >= 0) {
                    const auto &eb = vt.items[k];
                    best.cost = 3;
                    best.steps = {{eb.op, eb.p1, eb.p2, eb.val}, {'*', ia, -1, T - c}, {'+', -2, ic, T}};
                    return best;
                }
            }
            u64 tc;
            if (safe_add(T, c, puz.limit, tc) && (tc % a == 0)) {
                int k = vt.val_to_idx.find_idx(tc / a);
                if (k >= 0) {
                    const auto &eb = vt.items[k];
                    best.cost = 3;
                    best.steps = {{eb.op, eb.p1, eb.p2, eb.val}, {'*', ia, -1, tc}, {'-', -2, ic, T}};
                    return best;
                }
            }
            if (c > T && (c - T) % a == 0) {
                int k = vt.val_to_idx.find_idx((c - T) / a);
                if (k >= 0) {
                    const auto &eb = vt.items[k];
                    best.cost = 3;
                    best.steps = {{eb.op, eb.p1, eb.p2, eb.val}, {'*', ia, -1, c - T}, {'-', ic, -2, T}};
                    return best;
                }
            }
        }
    }
    if (max_cost < 4) return best;

    // Cost 4a: T = a * b ± c with a in W, b in V1, c in V1
    for (int i = 0; i < nw; ++i) {
        u64 a = vt.w_sorted[i].first;
        int ia = vt.w_sorted[i].second;
        if (a <= 1) continue;
        u64 q = T / a;
        int pos = vt.lower_bound_v1(q);
        int lo = std::max(0, pos - 12);
        int hi = std::min(nV1, pos + 12);
        for (int bi = lo; bi < hi; ++bi) {
            const auto &eb = vt.items[bi];
            u64 p;
            if (!safe_mul(a, eb.val, puz.limit, p) || p == T) continue;
            u64 r = (p > T) ? (p - T) : (T - p);
            int k = vt.val_to_idx.find_idx(r);
            if (k >= 0) {
                const auto &ec = vt.items[k];
                char sop = (p > T) ? '-' : '+';
                if (k == bi) {
                    best.cost = 3;
                    best.steps = {{eb.op, eb.p1, eb.p2, eb.val}, {'*', ia, -1, p}, {sop, -2, -1, T}};
                    return best;
                }
                best.cost = 4;
                best.steps = {
                    {eb.op, eb.p1, eb.p2, eb.val},
                    {ec.op, ec.p1, ec.p2, ec.val},
                    {'*', ia, -1, p},
                    {sop, -3, -2, T}
                };
                return best;
            }
        }
    }

    // Cost 4b: T = a * b ± c with a, b in V1, c in W
    for (int ai = 0; ai < nV1; ++ai) {
        const auto &ea = vt.items[ai];
        u64 a = ea.val;
        if (a <= 1) continue;
        if ((u128)a * a > (u128)puz.limit * 2) break;
        u64 q = T / a;
        if (q < a / 2) continue;
        int pos = vt.lower_bound_v1(q);
        int lo = std::max(ai, pos - 5);
        int hi = std::min(nV1, pos + 5);
        for (int bi = lo; bi < hi; ++bi) {
            const auto &eb = vt.items[bi];
            u64 p;
            if (!safe_mul(a, eb.val, puz.limit, p) || p == T) continue;
            u64 r = (p > T) ? (p - T) : (T - p);
            int iw = vt.w_val_to_dag.find_idx(r);
            if (iw >= 0) {
                char sop = (p > T) ? '-' : '+';
                if (ai == bi) {
                    best.cost = 3;
                    best.steps = {{ea.op, ea.p1, ea.p2, ea.val}, {'*', -1, -1, p}, {sop, -2, iw, T}};
                    return best;
                }
                best.cost = 4;
                best.steps = {
                    {ea.op, ea.p1, ea.p2, ea.val},
                    {eb.op, eb.p1, eb.p2, eb.val},
                    {'*', -1, -2, p},
                    {sop, -3, iw, T}
                };
                return best;
            }
        }
    }

    // Cost 4c: T = h ± x ± y with h among the 4 closest high anchors in W, x, y in V1
    {
        int posw = vt.lower_bound_w(T);
        int hlo = std::max(0, posw - 2), hhi = std::min(nw, posw + 2);
        for (int i = hlo; i < hhi; ++i) {
            u64 h = vt.w_sorted[i].first;
            int ih = vt.w_sorted[i].second;
            if (h * 4 < T) continue;
            u64 diff = (h > T) ? (h - T) : (T - h);
            if (diff == 0) continue;
            for (int xi = 0; xi < nV1; ++xi) {
                u64 x = vt.items[xi].val;
                if (diff > x) {
                    int k = vt.val_to_idx.find_idx(diff - x);
                    if (k >= 0) {
                        const auto &ex = vt.items[xi];
                        const auto &ey = vt.items[k];
                        char op1 = (h > T) ? '-' : '+';
                        u64 mid = (h > T) ? (h - x) : (h + x);
                        if (mid > 0 && mid <= puz.limit) {
                            best.cost = 4;
                            best.steps = {
                                {ex.op, ex.p1, ex.p2, ex.val},
                                {ey.op, ey.p1, ey.p2, ey.val},
                                {op1, ih, -1, mid},
                                {op1, -3, -2, T}
                            };
                            return best;
                        }
                    }
                } else if (x > diff) {
                    int k = vt.val_to_idx.find_idx(x - diff);
                    if (k >= 0) {
                        const auto &ex = vt.items[xi];
                        const auto &ey = vt.items[k];
                        if (h > T) {
                            if (h > x) {
                                best.cost = 4;
                                best.steps = {
                                    {ex.op, ex.p1, ex.p2, ex.val},
                                    {ey.op, ey.p1, ey.p2, ey.val},
                                    {'-', ih, -1, h - x},
                                    {'+', -3, -2, T}
                                };
                                return best;
                            }
                        } else {
                            u64 mid;
                            if (safe_add(h, x, puz.limit, mid)) {
                                best.cost = 4;
                                best.steps = {
                                    {ex.op, ex.p1, ex.p2, ex.val},
                                    {ey.op, ey.p1, ey.p2, ey.val},
                                    {'+', ih, -1, mid},
                                    {'-', -3, -2, T}
                                };
                                return best;
                            }
                        }
                    }
                }
            }
        }
    }

    if (max_cost < 5) return best;

    // Cost 5: T = a * b ± c with a, b, c ALL in V1!
    for (int ai = 0; ai < nV1; ++ai) {
        const auto &ea = vt.items[ai];
        u64 a = ea.val;
        if (a <= 1) continue;
        if ((u128)a * a > (u128)puz.limit * 2) break;
        u64 q = T / a;
        int pos = vt.lower_bound_v1(q);
        int lo = std::max(ai, pos - 3);
        int hi = std::min(nV1, pos + 3);
        for (int bi = lo; bi < hi; ++bi) {
            const auto &eb = vt.items[bi];
            u64 p;
            if (!safe_mul(a, eb.val, puz.limit, p) || p == T) continue;
            u64 r = (p > T) ? (p - T) : (T - p);
            int k = vt.val_to_idx.find_idx(r);
            if (k >= 0) {
                const auto &ec = vt.items[k];
                char sop = (p > T) ? '-' : '+';
                best.cost = 5;
                best.steps = {
                    {ea.op, ea.p1, ea.p2, ea.val},
                    {eb.op, eb.p1, eb.p2, eb.val},
                    {ec.op, ec.p1, ec.p2, ec.val},
                    {'*', -1, -2, p},
                    {sop, -4, -3, T}
                };
                return best;
            }
        }
    }
    return best;
}

// Helper to emit a ClosurePlan into dag and return newly created dag indices
inline std::vector<int> apply_closure(std::vector<DagNode> &dag, const ClosurePlan &plan) {
    std::vector<int> created;
    created.reserve(plan.steps.size());
    for (const auto &st : plan.steps) {
        int p1 = (st.a >= 0) ? st.a : created[-1 - st.a];
        int p2 = (st.b >= 0) ? st.b : created[-1 - st.b];
        int nid = (int)dag.size();
        dag.push_back({st.val, st.op, p1, p2});
        created.push_back(nid);
    }
    return created;
}

// Helper: add value via op if not already present, return dag index
inline int dag_add_node(std::vector<DagNode> &dag, std::unordered_map<u64, int> &val2idx, char op, int p1, int p2, u64 limit) {
    u64 a = dag[p1].val, b = dag[p2].val, v = 0;
    bool ok = false;
    if (op == '+') ok = safe_add(a, b, limit, v);
    else if (op == '-') ok = safe_sub_ordered(a, b, v);
    else if (op == '*') ok = safe_mul(a, b, limit, v);
    else if (op == '/') ok = safe_div_ordered(a, b, v);
    assert(ok && v > 0 && v <= limit);
    auto it = val2idx.find(v);
    if (it != val2idx.end()) return it->second;
    int nid = (int)dag.size();
    dag.push_back({v, op, p1, p2});
    val2idx[v] = nid;
    return nid;
}

// Exact binary/NAF builder for any positive integer x given 1 and 2 already in dag (fallback for small/residuals)
inline int emit_via_binary(
    std::vector<DagNode> &dag,
    std::unordered_map<u64, int> &val2idx,
    u64 x,
    u64 limit
) {
    auto it = val2idx.find(x);
    if (it != val2idx.end()) return it->second;
    // Check if x is 1 op from any existing small values
    // Build powers of 2 as needed? Better: recursive halving / closest existing value!
    // First check if x = a + b or a - b or a * b for existing values in small set
    // Simple signed-digit (NAF) / halving recursion:
    if (x == 1) {
        return val2idx[1];
    }
    // Check if x/2 or (x+1)/2 or (x-1)/2 exists
    if (x % 2 == 0) {
        int h = emit_via_binary(dag, val2idx, x / 2, limit);
        return dag_add_node(dag, val2idx, '+', h, h, limit);
    } else {
        // NAF: if (x % 4 == 3) and x > 3, x = 2*((x+1)/2) - 1
        int one = val2idx[1];
        if ((x & 3ULL) == 3ULL && x > 3 && x + 1 <= limit) {
            int h = emit_via_binary(dag, val2idx, (x + 1) / 2, limit);
            int d = dag_add_node(dag, val2idx, '+', h, h, limit);
            return dag_add_node(dag, val2idx, '-', d, one, limit);
        } else {
            int h = emit_via_binary(dag, val2idx, (x - 1) / 2, limit);
            int d = dag_add_node(dag, val2idx, '+', h, h, limit);
            return dag_add_node(dag, val2idx, '+', d, one, limit);
        }
    }
}

// Initialize dag with starts and ensure 1 and 2 exist
inline void init_dag_with_12(const Puzzle &puz, std::vector<DagNode> &dag, std::unordered_map<u64, int> &val2idx) {
    dag.clear();
    val2idx.clear();
    for (u64 v : puz.starts) {
        int id = (int)dag.size();
        dag.push_back({v, 'S', -1, -1});
        if (!val2idx.count(v)) val2idx[v] = id;
    }
    if (!val2idx.count(1)) {
        dag_add_node(dag, val2idx, '/', 0, 0, puz.limit);
    }
    if (!val2idx.count(2)) {
        int i1 = val2idx[1];
        dag_add_node(dag, val2idx, '+', i1, i1, puz.limit);
    }
}

// ============================================================================
// CONTROL C1: Smooth-Residual + Register Continuation (strict persistent core)
// ============================================================================
struct SmoothCore {
    std::vector<int> core_nodes; // persistent registers (size <= K0)
    std::vector<u64> smooth_vals; // pre-generated smooth values reachable from core with cost
    struct SmoothEntry {
        u64 val;
        int cost; // number of muls from core
        std::vector<int> factors; // indices in core_nodes (product = val)
    };
    std::vector<SmoothEntry> table;
};

inline ScheduleResult run_C1_smooth_cont(const Puzzle &puz, int K0 = 24, uint64_t seed = 1) {
    std::vector<DagNode> dag;
    std::unordered_map<u64, int> val2idx;
    init_dag_with_12(puz, dag, val2idx);

    // Build a compact smooth prime + power core of size <= K0!
    // Primes & powers to build cheaply:
    int i1 = val2idx[1], i2 = val2idx[2];
    int i3 = dag_add_node(dag, val2idx, '+', i2, i1, puz.limit);
    int i4 = dag_add_node(dag, val2idx, '+', i2, i2, puz.limit);
    int i5 = dag_add_node(dag, val2idx, '+', i4, i1, puz.limit);
    int i7 = dag_add_node(dag, val2idx, '+', i4, i3, puz.limit);
    int i8 = dag_add_node(dag, val2idx, '+', i4, i4, puz.limit);
    int i11 = dag_add_node(dag, val2idx, '+', i8, i3, puz.limit);
    int i13 = dag_add_node(dag, val2idx, '+', i8, i5, puz.limit);
    int i16 = dag_add_node(dag, val2idx, '*', i4, i4, puz.limit);
    int i17 = dag_add_node(dag, val2idx, '+', i16, i1, puz.limit);
    int i19 = dag_add_node(dag, val2idx, '+', i16, i3, puz.limit);
    int i23 = dag_add_node(dag, val2idx, '+', i16, i7, puz.limit);
    int i29 = dag_add_node(dag, val2idx, '+', i16, i13, puz.limit);
    int i31 = dag_add_node(dag, val2idx, '+', i23, i8, puz.limit);
    // Powers for fast large smooth generation!
    int i64 = dag_add_node(dag, val2idx, '*', i8, i8, puz.limit);
    int i256 = dag_add_node(dag, val2idx, '*', i16, i16, puz.limit);
    int i9 = dag_add_node(dag, val2idx, '*', i3, i3, puz.limit);
    int i25 = dag_add_node(dag, val2idx, '*', i5, i5, puz.limit);
    int i49 = dag_add_node(dag, val2idx, '*', i7, i7, puz.limit);
    int i125 = dag_add_node(dag, val2idx, '*', i25, i5, puz.limit);
    int i65536 = dag_add_node(dag, val2idx, '*', i256, i256, puz.limit);
    int i4096 = dag_add_node(dag, val2idx, '*', i64, i64, puz.limit);
    std::vector<int> core = {i1, i2, i3, i4, i5, i7, i8, i9, i11, i13, i16, i17, i19, i23, i25, i29, i31, i49, i64, i125, i256, i4096, i65536};
    if (K0 >= 30) {
        int i32 = dag_add_node(dag, val2idx, '+', i16, i16, puz.limit);
        int i37 = dag_add_node(dag, val2idx, '+', i32, i5, puz.limit);
        int i41 = dag_add_node(dag, val2idx, '+', i32, i9, puz.limit);
        int i43 = dag_add_node(dag, val2idx, '+', i32, i11, puz.limit);
        int i47 = dag_add_node(dag, val2idx, '+', i31, i16, puz.limit);
        int i53 = dag_add_node(dag, val2idx, '+', i49, i4, puz.limit);
        int i1024 = dag_add_node(dag, val2idx, '*', i32, i32, puz.limit);
        core.insert(core.end(), {i32, i37, i41, i43, i47, i53, i1024});
    }
    // Also add 2^32 if within limit
    u64 v2_32;
    if (safe_mul(65536ULL, 65536ULL, puz.limit, v2_32)) {
        core.push_back(dag_add_node(dag, val2idx, '*', i65536, i65536, puz.limit));
    }
    // Truncate core to K0
    if ((int)core.size() > K0) core.resize(K0);

    // Build sorted list of smooth core values (and 1-op / 2-op / 3-op products from core)
    // For strict register-continuation, each target is built purely from core + ephemeral private scratch!
    struct Prod {
        u64 val;
        int op_cnt; // ops to build from core
        int a, b; // indices into prods (if op_cnt == 0: a = core dag_idx, b = -1)
        char op;
    };
    std::vector<Prod> prods;
    std::unordered_map<u64, int> pmap;
    for (int ci : core) {
        u64 v = dag[ci].val;
        if (!pmap.count(v)) {
            pmap[v] = (int)prods.size();
            prods.push_back({v, 0, ci, -1, 'C'});
        }
    }
    // Depth-1 from core (+, -, *)
    int n0 = (int)prods.size();
    for (int i = 0; i < n0; ++i) {
        for (int j = i; j < n0; ++j) {
            u64 a = prods[i].val, b = prods[j].val, out;
            if (safe_mul(a, b, puz.limit, out) && !pmap.count(out)) {
                pmap[out] = (int)prods.size();
                prods.push_back({out, 1, i, j, '*'});
            }
            if (safe_add(a, b, puz.limit, out) && !pmap.count(out)) {
                pmap[out] = (int)prods.size();
                prods.push_back({out, 1, i, j, '+'});
            }
            if (b > a && !pmap.count(b - a)) {
                pmap[b - a] = (int)prods.size();
                prods.push_back({b - a, 1, j, i, '-'});
            }
        }
    }
    int n1 = (int)prods.size();
    // Depth-2 smooth products (prods[0..n1-1] * core[0..n0-1]) capped to keep RAM small
    for (int i = n0; i < n1 && (int)prods.size() < 25000; ++i) {
        for (int j = 0; j < n0; ++j) {
            u64 out;
            if (prods[i].val > 1 && prods[j].val > 1 && safe_mul(prods[i].val, prods[j].val, puz.limit, out)) {
                if (!pmap.count(out)) {
                    pmap[out] = (int)prods.size();
                    prods.push_back({out, 2, i, j, '*'});
                }
            }
        }
    }
    // Sort index of prods by val for fast nearest-smooth lookup!
    std::vector<int> porder(prods.size());
    std::iota(porder.begin(), porder.end(), 0);
    std::sort(porder.begin(), porder.end(), [&](int a, int b) { return prods[a].val < prods[b].val; });

    auto find_nearest_smooth = [&](u64 x) -> int {
        int lo = 0, hi = (int)porder.size();
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (prods[porder[mid]].val < x) lo = mid + 1;
            else hi = mid;
        }
        int best_pi = porder[0];
        double best_sc = 1e18;
        int L = std::max(0, lo - 40), R = std::min((int)porder.size(), lo + 40);
        for (int k = L; k < R; ++k) {
            int pi = porder[k];
            u64 v = prods[pi].val;
            u64 d = (v > x) ? (v - x) : (x - v);
            double sc = prods[pi].op_cnt + (d == 0 ? 0.0 : 1.0 + log2p1(d) / 6.5);
            if (sc < best_sc) { best_sc = sc; best_pi = pi; }
        }
        return best_pi;
    };

    // Emit a prod privately (strictly reading from core + local scratch, NO cross-target reuse!)
    auto emit_prod_private = [&](auto &self, int pi, std::unordered_map<u64, int> &local_map) -> int {
        u64 v = prods[pi].val;
        auto it = local_map.find(v);
        if (it != local_map.end()) return it->second;
        if (prods[pi].op_cnt == 0) {
            local_map[v] = prods[pi].a;
            return prods[pi].a;
        }
        int pa = self(self, prods[pi].a, local_map);
        int pb = self(self, prods[pi].b, local_map);
        int nid = (int)dag.size();
        dag.push_back({v, prods[pi].op, pa, pb});
        local_map[v] = nid;
        return nid;
    };

    // Recursive smooth-residual continuation for ONE target value x (private scratch only!)
    auto solve_one_smooth = [&](auto &self, u64 x, std::unordered_map<u64, int> &local_map, int depth) -> int {
        auto it = local_map.find(x);
        if (it != local_map.end()) return it->second;
        // Exact hit in prods?
        auto itp = pmap.find(x);
        if (itp != pmap.end()) {
            return emit_prod_private(emit_prod_private, itp->second, local_map);
        }
        // Check 1-op from prods * prods or prods +/- prods?
        // Find best smooth anchor S = a (from prods) or S = a * b (from prods * prods) near x!
        // Best smooth product S = p1 * p2 (cost <= 4) or single prod p1 (cost <= 2)
        int best_mode = 0; // 0: single prod, 1: prod*prod
        int best_p1 = find_nearest_smooth(x);
        int best_p2 = -1;
        u64 v0 = prods[best_p1].val;
        u64 d0 = (v0 > x) ? (v0 - x) : (x - v0);
        double best_sc = prods[best_p1].op_cnt + (d0 == 0 ? 0.0 : 1.0 + log2p1(d0) / 6.5);

        // Also try smooth factor split: x = S_a * q + r with S_a in prods[0..n1-1] near sqrt(x)!
        if (x > 10000 && depth < 6) {
            u64 sq = (u64)std::sqrt((double)x);
            // Binary search porder around sq/4 .. sq*4
            int lo = 0, hi = (int)porder.size();
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (prods[porder[mid]].val < std::max<u64>(2, sq / 8)) lo = mid + 1;
                else hi = mid;
            }
            int checked = 0;
            for (int k = lo; k < (int)porder.size() && checked < 600; ++k) {
                int pa = porder[k];
                u64 a = prods[pa].val;
                if (a > sq * 8 + 16) break;
                if (prods[pa].op_cnt > 2) continue;
                ++checked;
                u64 q = (x + a / 2) / a;
                if (q < 2) continue;
                // Find nearest smooth prod to q!
                int pb = find_nearest_smooth(q);
                u64 b = prods[pb].val;
                u64 prod_v;
                if (!safe_mul(a, b, puz.limit, prod_v)) continue;
                u64 rem = (prod_v > x) ? (prod_v - x) : (x - prod_v);
                // If rem is already in pmap, huge win!
                double rem_est = (rem == 0) ? 0.0 : (pmap.count(rem) ? (1.0 + prods[pmap[rem]].op_cnt) : (1.0 + log2p1(rem) / 6.5));
                double sc = prods[pa].op_cnt + prods[pb].op_cnt + 1.0 + rem_est;
                if (sc < best_sc) {
                    best_sc = sc;
                    best_mode = 1;
                    best_p1 = pa;
                    best_p2 = pb;
                }
            }
        }

        // Also check direct quotient x = a * b + r where a is a large smooth value (near sqrt(x))
        // and we recurse on BOTH b and r (true smooth-quotient continuation!)
        if (best_mode == 1) {
            int na = emit_prod_private(emit_prod_private, best_p1, local_map);
            int nb = emit_prod_private(emit_prod_private, best_p2, local_map);
            u64 pv = prods[best_p1].val * prods[best_p2].val;
            int np = (int)dag.size();
            dag.push_back({pv, '*', na, nb});
            local_map[pv] = np;
            if (pv == x) return np;
            u64 rem = (pv > x) ? (pv - x) : (x - pv);
            if (rem < x) {
                int nr = self(self, rem, local_map, depth + 1);
                int nid = (int)dag.size();
                if (pv > x) dag.push_back({x, '-', np, nr});
                else dag.push_back({x, '+', np, nr});
                local_map[x] = nid;
                return nid;
            }
        } else if (d0 < x) {
            int na = emit_prod_private(emit_prod_private, best_p1, local_map);
            if (v0 == x) return na;
            int nr = self(self, d0, local_map, depth + 1);
            int nid = (int)dag.size();
            if (v0 > x) dag.push_back({x, '-', na, nr});
            else dag.push_back({x, '+', na, nr});
            local_map[x] = nid;
            return nid;
        }
        // Fallback: divide by 2^16 or 256 or 16 from core (radix/smooth continuation)
        int div_idx = (x >= (1ULL << 20)) ? i65536 : ((x >= 1024) ? i256 : i16);
        u64 base = dag[div_idx].val;
        u64 q = (x + base / 2) / base;
        u64 prod_v;
        if (q >= 1 && safe_mul(q, base, puz.limit, prod_v)) {
            int nq = self(self, q, local_map, depth + 1);
            int np = (int)dag.size();
            dag.push_back({prod_v, '*', nq, div_idx});
            local_map[prod_v] = np;
            if (prod_v == x) return np;
            u64 rem = (prod_v > x) ? (prod_v - x) : (x - prod_v);
            int nr = self(self, rem, local_map, depth + 1);
            int nid = (int)dag.size();
            if (prod_v > x) dag.push_back({x, '-', np, nr});
            else dag.push_back({x, '+', np, nr});
            local_map[x] = nid;
            return nid;
        }
        // Ultimate fallback: binary halving using local_map
        int one = i1;
        if (x % 2 == 0) {
            int h = self(self, x / 2, local_map, depth + 1);
            int nid = (int)dag.size();
            dag.push_back({x, '+', h, h});
            local_map[x] = nid;
            return nid;
        } else {
            int h = self(self, x / 2, local_map, depth + 1);
            int d = (int)dag.size();
            dag.push_back({x - 1, '+', h, h});
            local_map[x - 1] = d;
            int nid = (int)dag.size();
            dag.push_back({x, '+', d, one});
            local_map[x] = nid;
            return nid;
        }
    };

    // Process each target sequentially in continuation style (retiring local_map between targets!)
    std::vector<u64> sorted_t = puz.targets;
    std::sort(sorted_t.begin(), sorted_t.end());
    for (u64 t : sorted_t) {
        std::unordered_map<u64, int> local_map;
        for (int ci : core) local_map[dag[ci].val] = ci;
        solve_one_smooth(solve_one_smooth, t, local_map, 0);
    }

    // Prune unused core nodes ONLY (keep strict continuation semantics — wait: prune_and_dedup
    // would merge cross-target duplicates if we dedup globally! For strict register-continuation,
    // only prune unused core nodes without cross-target dedup, OR compare both!)
    // Actually: let's keep exact DAG as emitted, just removing unused core nodes!
    std::vector<bool> keep(dag.size(), false);
    int s = (int)puz.starts.size();
    for (int i = 0; i < s; ++i) keep[i] = true;
    std::unordered_set<u64> tset(puz.targets.begin(), puz.targets.end());
    std::vector<int> st;
    std::unordered_set<u64> hit;
    for (int i = 0; i < (int)dag.size(); ++i) {
        if (tset.count(dag[i].val) && !hit.count(dag[i].val)) {
            hit.insert(dag[i].val);
            if (!keep[i]) { keep[i] = true; st.push_back(i); }
        }
    }
    while (!st.empty()) {
        int u = st.back(); st.pop_back();
        if (dag[u].op != 'S') {
            if (!keep[dag[u].p1]) { keep[dag[u].p1] = true; st.push_back(dag[u].p1); }
            if (!keep[dag[u].p2]) { keep[dag[u].p2] = true; st.push_back(dag[u].p2); }
        }
    }
    std::vector<DagNode> clean;
    std::vector<int> remap(dag.size(), -1);
    for (int i = 0; i < (int)dag.size(); ++i) {
        if (!keep[i]) continue;
        DagNode nd = dag[i];
        if (nd.op != 'S') { nd.p1 = remap[nd.p1]; nd.p2 = remap[nd.p2]; }
        remap[i] = (int)clean.size();
        clean.push_back(nd);
    }
    return schedule_dag(puz, clean, seed, true);
}

// ============================================================================
// CONTROL C2: Independent Per-Target Bilinear-Additive Greedy (NO joint pooling)
// ============================================================================
inline ScheduleResult run_C2_per_target(const Puzzle &puz, int W_cap = 44, uint64_t seed = 1) {
    std::vector<DagNode> dag;
    std::unordered_map<u64, int> val2idx;
    init_dag_with_12(puz, dag, val2idx);

    std::vector<int> W;
    for (int i = 0; i < (int)dag.size(); ++i) W.push_back(i);

    auto add_to_W = [&](int idx) {
        for (int x : W) if (x == idx) return;
        W.push_back(idx);
        if ((int)W.size() > W_cap) {
            // Simple LRU-like eviction keeping starts and 1,2
            int ev = -1;
            for (int i = 0; i < (int)W.size(); ++i) {
                if (dag[W[i]].val <= 2) continue;
                ev = i;
                break;
            }
            if (ev >= 0) W.erase(W.begin() + ev);
        }
    };

    V1Table vt;
    // Solve targets strictly one-by-one in ascending order!
    std::vector<u64> sorted_t = puz.targets;
    std::sort(sorted_t.begin(), sorted_t.end());

    auto solve_single = [&](auto &self, u64 T, int depth) -> int {
        auto it_all = val2idx.find(T);
        if (it_all != val2idx.end()) {
            add_to_W(it_all->second);
            return it_all->second;
        }
        vt.build(dag, W, puz.limit);
        ClosurePlan cl = find_exact_closure(puz, dag, vt, T, 5);
        if (cl.cost <= 5) {
            auto created = apply_closure(dag, cl);
            for (int id : created) {
                val2idx[dag[id].val] = id;
                add_to_W(id);
            }
            return created.back();
        }
        // Per-target myopic bilinear split: pick single factor a in W U V1 near sqrt(T)
        // minimizing log2(nearest_w_dist(q)) + log2(nearest_w_dist(r)) for THIS target only!
        u64 sq = (u64)std::sqrt((double)T);
        // Ensure W has something near sqrt(T) if max(W) < sq/4
        if (vt.w_sorted.back().first < std::max<u64>(4, sq / 4) && depth < 8) {
            // Grow one scale step toward sq by squaring or multiplying two largest in W
            int best_i = vt.w_sorted.back().second;
            u64 vbest = vt.w_sorted.back().first;
            u64 prod;
            if (safe_mul(vbest, vbest, puz.limit, prod) && prod <= sq * 2 + 16) {
                int nid = dag_add_node(dag, val2idx, '*', best_i, best_i, puz.limit);
                add_to_W(nid);
                return self(self, T, depth + 1);
            }
            // Pick pair in W whose product is closest to sq
            int ba = -1, bb = -1;
            double berr = 1e18;
            for (int i = 0; i < (int)vt.w_sorted.size(); ++i) {
                for (int j = i; j < (int)vt.w_sorted.size(); ++j) {
                    u64 p;
                    if (!safe_mul(vt.w_sorted[i].first, vt.w_sorted[j].first, puz.limit, p)) continue;
                    if (val2idx.count(p)) continue;
                    double err = std::abs(std::log2((double)p) - std::log2((double)std::max<u64>(2, sq)));
                    if (err < berr) { berr = err; ba = vt.w_sorted[i].second; bb = vt.w_sorted[j].second; }
                }
            }
            if (ba >= 0) {
                int nid = dag_add_node(dag, val2idx, '*', ba, bb, puz.limit);
                add_to_W(nid);
                return self(self, T, depth + 1);
            }
        }

        // Choose best single factor a in W (or V1) for THIS target alone
        double best_sc = 1e18;
        int best_is_v1 = -1;
        int best_a_idx = -1;
        u64 best_q = 0, best_r = 0;
        bool best_sub = false;

        auto eval_factor = [&](u64 a, int idx, int is_v1) {
            if (a < 2 || a > T) return;
            u64 q = (T + a / 2) / a;
            if (q < 1) return;
            u64 p;
            if (!safe_mul(a, q, puz.limit, p)) {
                q = T / a;
                if (q < 1 || !safe_mul(a, q, puz.limit, p)) return;
            }
            u64 r = (p > T) ? (p - T) : (T - p);
            if (q >= T || r >= T) return;
            double q_cost = vt.w_val_to_dag.contains(q) ? 0.0 : (vt.val_to_idx.contains(q) ? 1.0 : 1.0 + log2p1(vt.nearest_w_dist(q)) / 7.5);
            double r_cost = (r == 0) ? 0.0 : (vt.w_val_to_dag.contains(r) ? 0.0 : (vt.val_to_idx.contains(r) ? 1.0 : 1.0 + log2p1(vt.nearest_w_dist(r)) / 7.5));
            double sc = is_v1 + q_cost + r_cost;
            if (sc < best_sc) {
                best_sc = sc;
                best_is_v1 = is_v1;
                best_a_idx = idx;
                best_q = q;
                best_r = r;
                best_sub = (p > T);
            }
        };

        for (const auto &wy : vt.w_sorted) eval_factor(wy.first, wy.second, 0);
        // Check V1 factors near sqrt(T)
        int pos = vt.lower_bound_v1(std::max<u64>(2, sq / 4));
        for (int i = pos; i < (int)vt.items.size() && i < pos + 400; ++i) {
            if (vt.items[i].val > sq * 8 + 16) break;
            eval_factor(vt.items[i].val, i, 1);
        }

        // Also check direct additive reduction T = h ± r from W
        u64 best_h_dist = T;
        int best_h_idx = -1;
        bool best_h_sub = false;
        for (const auto &wy : vt.w_sorted) {
            u64 d = (wy.first > T) ? (wy.first - T) : (T - wy.first);
            if (d < best_h_dist) {
                best_h_dist = d;
                best_h_idx = wy.second;
                best_h_sub = (wy.first > T);
            }
        }
        double h_sc = (best_h_dist < T) ? (1.0 + log2p1(vt.nearest_w_dist(best_h_dist)) / 7.5) : 1e18;
        if (best_h_idx >= 0 && h_sc < best_sc && best_h_dist < T / 2) {
            int nr = self(self, best_h_dist, depth + 1);
            int nid = dag_add_node(dag, val2idx, best_h_sub ? '-' : '+', best_h_sub ? best_h_idx : best_h_idx, nr, puz.limit);
            add_to_W(nid);
            return nid;
        }

        if (best_a_idx >= 0 && depth < 12) {
            int na = best_a_idx;
            if (best_is_v1 == 1) {
                const auto &e = vt.items[best_a_idx];
                na = dag_add_node(dag, val2idx, e.op, e.p1, e.p2, puz.limit);
                add_to_W(na);
            }
            int nq = self(self, best_q, depth + 1);
            int np = dag_add_node(dag, val2idx, '*', na, nq, puz.limit);
            add_to_W(np);
            if (best_r == 0) return np;
            int nr = self(self, best_r, depth + 1);
            int nid = dag_add_node(dag, val2idx, best_sub ? '-' : '+', np, nr, puz.limit);
            add_to_W(nid);
            return nid;
        }
        int nid = emit_via_binary(dag, val2idx, T, puz.limit);
        add_to_W(nid);
        return nid;
    };

    for (u64 t : sorted_t) {
        solve_single(solve_single, t, 0);
    }
    auto clean = prune_and_dedup_dag(puz, dag);
    return schedule_dag(puz, clean, seed, true);
}

// ============================================================================
// JOINT HELPER: Exact Target-Difference & Small-Ratio Arborescence
// ============================================================================
struct TargetEdge {
    int parent = -1; // index into targets
    int child = -1;
    char kind = 'D'; // 'D': T_child = T_parent ± delta; 'M': T_child = q * T_parent ± r
    u64 delta = 0;
    u64 q = 1;
    bool sub = false; // if true: T_child = base - delta; else base + delta
    double bits_saved = 0.0;
};

inline std::vector<TargetEdge> build_target_relation_forest(const Puzzle &puz, double diff_thresh = 8.5) {
    int m = (int)puz.targets.size();
    std::vector<TargetEdge> cands;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            if (i == j) continue;
            u64 ti = puz.targets[i], tj = puz.targets[j];
            // Direct difference: T_j = T_i ± delta (costs 1 op)
            u64 d = (ti > tj) ? (ti - tj) : (tj - ti);
            double save = log2p1(tj) - log2p1(d);
            // Break ties by preferring smaller parent -> larger child or index order
            if (save >= diff_thresh && (ti < tj || save >= diff_thresh + 0.5)) {
                cands.push_back({i, j, 'D', d, 1, ti > tj, save});
            }
            // Small exact/near multiple: T_j = q * T_i ± r (for q >= 2, especially mixed puzzles!)
            if (ti < tj / 2) {
                u64 q = (tj + ti / 2) / ti;
                u64 p;
                if (q >= 2 && safe_mul(q, ti, puz.limit, p)) {
                    u64 r = (p > tj) ? (p - tj) : (tj - p);
                    // Costs building q + building r + 1 mul + (r>0 ? 1 add : 0)
                    // Pays off if log2(q) + log2(r) <= log2(tj) - 12 (or r == 0!)
                    double eff_bits = log2p1(q) + (r == 0 ? 0.0 : log2p1(r) + 7.5);
                    double msave = log2p1(tj) - (eff_bits + 7.5);
                    if (r == 0 && q <= 100000) msave = std::max(msave, 12.0);
                    if (msave >= 4.0) {
                        cands.push_back({i, j, 'M', r, q, p > tj, msave + 8.0});
                    }
                }
            }
        }
    }
    // Greedy acyclic branching (max bits saved, in-degree <= 1, no cycles!)
    std::sort(cands.begin(), cands.end(), [](const TargetEdge &a, const TargetEdge &b) {
        return a.bits_saved > b.bits_saved;
    });
    std::vector<int> par(m, -1);
    std::vector<TargetEdge> chosen;
    auto creates_cycle = [&](int u, int v) {
        int cur = u;
        while (cur != -1) {
            if (cur == v) return true;
            cur = par[cur];
        }
        return false;
    };
    for (const auto &e : cands) {
        if (par[e.child] != -1) continue;
        if (creates_cycle(e.parent, e.child)) continue;
        par[e.child] = e.parent;
        chosen.push_back(e);
    }
    return chosen;
}

// ============================================================================
// JOINT METHOD J1 (and J3 core): Exact Joint Multi-Target Inverse Bilinear Pool Growth
// ============================================================================
struct JointConfig {
    int W_cap = 44;
    double synergy_weight = 0.65;      // extra weight per additional distinct target helped
    double scale_bonus = 1.0;          // log-scale bootstrap weight
    bool use_diff_forest = false;      // enable target-difference & ratio arborescence
    bool use_quotient_collision = true;// enable multi-target quotient-difference collision voting
    bool use_high_hub_vote = true;     // enable multi-target high-product hub voting
    int max_stall_steps = 12;          // steps without closing a target before sub-target injection
    int emit_cost_thresh = 3;          // always emit target if closure cost <= this
    double diff_thresh = 8.5;
    uint64_t seed = 1;
};

struct JointStats {
    int total_steps = 0;
    int closures_by_cost[7] = {0};
    int pool_votes = 0;
    int multi_target_pool_votes = 0;
    int diff_edges_used = 0;
    int sub_injections = 0;
    double mean_targets_helped_per_vote = 0.0;
};

// Core joint inverse synthesizer that can run from scratch OR from any pre-populated DAG/window!
inline ScheduleResult run_joint_inverse_engine(
    const Puzzle &puz,
    const JointConfig &cfg,
    JointStats *stats_out = nullptr,
    const std::vector<DagNode> *prefix_dag = nullptr,
    const std::vector<int> *prefix_W = nullptr
) {
    JointStats st;
    std::vector<DagNode> dag;
    std::unordered_map<u64, int> val2idx;
    std::vector<int> W;

    if (prefix_dag != nullptr) {
        dag = *prefix_dag;
        for (int i = 0; i < (int)dag.size(); ++i) {
            if (!val2idx.count(dag[i].val)) val2idx[dag[i].val] = i;
        }
        if (prefix_W != nullptr) {
            W = *prefix_W;
        } else {
            for (int i = 0; i < (int)dag.size(); ++i) W.push_back(i);
        }
    } else {
        init_dag_with_12(puz, dag, val2idx);
        for (int i = 0; i < (int)dag.size(); ++i) W.push_back(i);
    }

    // Active target list (original targets + optional coupled target-difference reductions)
    std::vector<TargetEdge> edges;
    if (cfg.use_diff_forest) {
        edges = build_target_relation_forest(puz, cfg.diff_thresh);
        st.diff_edges_used = (int)edges.size();
    }
    std::unordered_map<int, TargetEdge> child_edge;
    for (const auto &e : edges) child_edge[e.child] = e;

    // Goals to produce:
    // - Original targets NOT coupled as children (roots)
    // - For each coupled edge parent -> child:
    //   - Kind 'D': residual delta (once parent & delta exist, child = parent ± delta in 1 op!)
    //   - Kind 'M': q and r (once parent, q, r exist, child = q*parent ± r in 1-2 ops!)
    struct PendingEdge {
        u64 parent_val;
        u64 child_val;
        char kind;
        u64 q;
        u64 delta;
        bool sub;
        bool done = false;
    };
    std::vector<PendingEdge> pending_edges;
    std::unordered_set<u64> goal_set;
    for (int i = 0; i < (int)puz.targets.size(); ++i) {
        u64 tv = puz.targets[i];
        if (val2idx.count(tv)) continue;
        auto it = child_edge.find(i);
        if (it != child_edge.end()) {
            const auto &e = it->second;
            pending_edges.push_back({puz.targets[e.parent], tv, e.kind, e.q, e.delta, e.sub, false});
            if (e.kind == 'D') {
                if (e.delta > 0 && !val2idx.count(e.delta)) goal_set.insert(e.delta);
            } else {
                if (e.q > 1 && !val2idx.count(e.q)) goal_set.insert(e.q);
                if (e.delta > 0 && !val2idx.count(e.delta)) goal_set.insert(e.delta);
            }
        } else {
            goal_set.insert(tv);
        }
    }
    // Also track injected sub-goals that assemble a parent goal!
    struct SubAssembly {
        u64 goal_val;
        u64 a_val;
        u64 b_val;
        u64 r_val; // 0 if exact product
        bool sub;  // true if goal = a*b - r
        bool is_add_only; // true if goal = a ± r (ignore b)
        bool done = false;
    };
    std::vector<SubAssembly> sub_assemblies;

    auto get_unsolved_goals = [&]() {
        std::vector<u64> out;
        out.reserve(goal_set.size());
        for (u64 g : goal_set) {
            if (!val2idx.count(g)) out.push_back(g);
        }
        std::sort(out.begin(), out.end());
        return out;
    };

    // Helper: fire any ready pending_edges or sub_assemblies!
    auto fire_ready_assemblies = [&](auto &add_w_fn) {
        bool progress = true;
        while (progress) {
            progress = false;
            for (auto &pe : pending_edges) {
                if (pe.done) continue;
                if (val2idx.count(pe.child_val)) { pe.done = true; continue; }
                auto itp = val2idx.find(pe.parent_val);
                if (itp == val2idx.end()) continue;
                if (pe.kind == 'D') {
                    auto itd = val2idx.find(pe.delta);
                    if (itd == val2idx.end()) continue;
                    int nid = dag_add_node(dag, val2idx, pe.sub ? '-' : '+', itp->second, itd->second, puz.limit);
                    add_w_fn(nid);
                    pe.done = true;
                    progress = true;
                } else {
                    auto itq = val2idx.find(pe.q);
                    if (itq == val2idx.end()) continue;
                    if (pe.delta > 0 && !val2idx.count(pe.delta)) continue;
                    int np = dag_add_node(dag, val2idx, '*', itp->second, itq->second, puz.limit);
                    add_w_fn(np);
                    if (pe.delta == 0) {
                        pe.done = true;
                        progress = true;
                    } else {
                        int nid = dag_add_node(dag, val2idx, pe.sub ? '-' : '+', np, val2idx[pe.delta], puz.limit);
                        add_w_fn(nid);
                        pe.done = true;
                        progress = true;
                    }
                }
            }
            for (auto &sa : sub_assemblies) {
                if (sa.done) continue;
                if (val2idx.count(sa.goal_val)) { sa.done = true; continue; }
                auto ita = val2idx.find(sa.a_val);
                if (ita == val2idx.end()) continue;
                if (sa.is_add_only) {
                    auto itr = val2idx.find(sa.r_val);
                    if (itr == val2idx.end()) continue;
                    int nid = dag_add_node(dag, val2idx, sa.sub ? '-' : '+', ita->second, itr->second, puz.limit);
                    add_w_fn(nid);
                    sa.done = true;
                    progress = true;
                } else {
                    auto itb = val2idx.find(sa.b_val);
                    if (itb == val2idx.end()) continue;
                    if (sa.r_val > 0 && !val2idx.count(sa.r_val)) continue;
                    int np = dag_add_node(dag, val2idx, '*', ita->second, itb->second, puz.limit);
                    add_w_fn(np);
                    if (sa.r_val == 0) {
                        sa.done = true;
                        progress = true;
                    } else {
                        int nid = dag_add_node(dag, val2idx, sa.sub ? '-' : '+', np, val2idx[sa.r_val], puz.limit);
                        add_w_fn(nid);
                        sa.done = true;
                        progress = true;
                    }
                }
            }
        }
    };

    // Track last step each node in W was useful (for smart register-aware eviction!)
    std::unordered_map<int, int> node_birth_step;
    for (int id : W) node_birth_step[id] = 0;
    int step_num = 0;

    // Protected set: values needed by not-yet-fired pending edges or sub_assemblies!
    auto is_protected = [&](int id) {
        u64 v = dag[id].val;
        if (v <= 2) return true;
        for (const auto &pe : pending_edges) {
            if (!pe.done && (pe.parent_val == v || pe.delta == v || pe.q == v)) return true;
        }
        for (const auto &sa : sub_assemblies) {
            if (!sa.done && (sa.a_val == v || sa.b_val == v || sa.r_val == v)) return true;
        }
        return false;
    };

    std::unordered_set<u64> target_set(puz.targets.begin(), puz.targets.end());
    double Lbits = std::log2((double)puz.limit);

    auto add_to_W_smart = [&](int nid, const std::vector<u64> &goals) {
        for (int x : W) if (x == nid) return;
        W.push_back(nid);
        node_birth_step[nid] = step_num;
        while ((int)W.size() > cfg.W_cap) {
            // Evict element with lowest utility for remaining goals:
            // Prefer evicting completed targets (unless protected) or dead high-tier values
            // or redundant values in crowded bit-bands!
            int best_ev = -1;
            double worst_util = 1e18;
            for (int i = 0; i < (int)W.size(); ++i) {
                int id = W[i];
                if (id == nid) continue;
                if (is_protected(id)) continue;
                u64 v = dag[id].val;
                double vb = log2p1(v);
                double util = 0.0;
                // Keep small utility constants & mid-tier factors; evict solved targets first!
                if (target_set.count(v)) {
                    // Check if any unsolved goal is close to this solved target!
                    double best_diff = 100.0;
                    for (u64 g : goals) {
                        u64 d = (v > g) ? (v - g) : (g - v);
                        best_diff = std::min(best_diff, log2p1(d));
                    }
                    util = (best_diff < Lbits - 6.0) ? (5.0 + (Lbits - best_diff)) : -10.0;
                } else {
                    // Score by proximity to useful factor scales (B/2, B/3, small) and recency
                    double half_dist = std::abs(vb - Lbits * 0.5);
                    double small_bonus = (vb < Lbits * 0.35) ? 4.0 : 0.0;
                    double recency = 0.05 * (double)node_birth_step[id];
                    util = 10.0 - 0.3 * half_dist + small_bonus + recency;
                }
                if (util < worst_util) {
                    worst_util = util;
                    best_ev = i;
                }
            }
            if (best_ev < 0) break;
            W.erase(W.begin() + best_ev);
        }
    };

    V1Table vt;
    int stall_steps = 0;
    int total_helped_sum = 0;
    const int MAX_ITERS = 650;

    for (int iter = 0; iter < MAX_ITERS; ++iter) {
        step_num = iter + 1;
        auto cur_goals = get_unsolved_goals();
        auto add_w_simple = [&](int nid) { add_to_W_smart(nid, cur_goals); };
        fire_ready_assemblies(add_w_simple);
        cur_goals = get_unsolved_goals();
        if (cur_goals.empty()) {
            // Verify all original targets covered!
            bool all_ok = true;
            for (u64 t : puz.targets) {
                if (!val2idx.count(t)) {
                    goal_set.insert(t);
                    all_ok = false;
                }
            }
            if (all_ok) break;
            cur_goals = get_unsolved_goals();
        }

        vt.build(dag, W, puz.limit);

        // ------------------------------------------------------------------
        // Step 1: Exact Global Multi-Target Closure Scan (ALL goals at once!)
        // ------------------------------------------------------------------
        int best_g_idx = -1;
        ClosurePlan best_cl;
        double best_cl_score = 1e18;
        int max_search_cost = (stall_steps >= 4 || cur_goals.size() <= 8 || Lbits >= 48.0) ? 5 : 4;
        for (int gi = 0; gi < (int)cur_goals.size(); ++gi) {
            ClosurePlan cl = find_exact_closure(puz, dag, vt, cur_goals[gi], max_search_cost);
            if (cl.cost <= max_search_cost) {
                // Score: smaller cost is better; tie-break by preferring targets (higher bit value)
                double sc = cl.cost * 100.0 - log2p1(cur_goals[gi]) * 0.1;
                if (sc < best_cl_score) {
                    best_cl_score = sc;
                    best_cl = std::move(cl);
                    best_g_idx = gi;
                }
            }
        }

        int emit_thresh = cfg.emit_cost_thresh;
        if (cur_goals.size() <= 6) emit_thresh = 5;
        else if (stall_steps >= 4) emit_thresh = 4;
        if (stall_steps >= 7 || (Lbits >= 54.0 && stall_steps >= 3)) emit_thresh = 5;

        if (best_g_idx >= 0 && best_cl.cost <= emit_thresh) {
            auto created = apply_closure(dag, best_cl);
            for (int id : created) {
                val2idx[dag[id].val] = id;
                add_to_W_smart(id, cur_goals);
            }
            if (best_cl.cost >= 0 && best_cl.cost <= 6) st.closures_by_cost[best_cl.cost]++;
            stall_steps = 0;
            continue;
        }

        // ------------------------------------------------------------------
        // Step 2: GENUINELY JOINT MULTI-TARGET INVERSE POOL PROJECTION!
        // Score EVERY candidate w in V1 by its exact joint collapse of ALL goals!
        // ------------------------------------------------------------------
        int nV1 = (int)vt.items.size();
        int nW = (int)vt.w_sorted.size();
        int nG = (int)cur_goals.size();

        std::vector<double> joint_gain(nV1, 0.0);
        std::vector<int> targets_helped(nV1, 0);
        std::vector<int> exact_closures_unlocked(nV1, 0);

        // Precompute current best baseline residual bits for each goal over W
        std::vector<double> cur_best_bits(nG, 0.0);
        // Also store top closest products p = a*b (a,b in W) per goal for remainder voting!
        std::vector<std::vector<u64>> goal_top_rems(nG);

        // Precompute all valid products a*b (a,b in W) sorted by value!
        struct WProd { u64 val; int i, j; };
        std::vector<WProd> wprods;
        wprods.reserve(nW * (nW + 1) / 2);
        for (int i = 0; i < nW; ++i) {
            for (int j = i; j < nW; ++j) {
                u64 p;
                if (safe_mul(vt.w_sorted[i].first, vt.w_sorted[j].first, puz.limit, p)) {
                    wprods.push_back({p, i, j});
                }
            }
        }
        std::sort(wprods.begin(), wprods.end(), [](const WProd &a, const WProd &b) { return a.val < b.val; });

        u64 maxW = vt.w_sorted.back().first;
        for (int gi = 0; gi < nG; ++gi) {
            u64 T = cur_goals[gi];
            double tb = log2p1(T);
            double best_b = tb;
            // Nearest high value in W
            u64 dw = vt.nearest_w_dist(T);
            best_b = std::min(best_b, log2p1(dw));
            // Nearest product in wprods
            int pos = (int)(std::lower_bound(wprods.begin(), wprods.end(), T,
                [](const WProd &x, u64 val) { return x.val < val; }) - wprods.begin());
            int lo = std::max(0, pos - 6), hi = std::min((int)wprods.size(), pos + 6);
            for (int k = lo; k < hi; ++k) {
                u64 r = (wprods[k].val > T) ? (wprods[k].val - T) : (T - wprods[k].val);
                double rb = log2p1(r);
                if (rb < best_b) best_b = rb;
                goal_top_rems[gi].push_back(r);
            }
            cur_best_bits[gi] = best_b;
        }

        // Sparse per-goal best gain map (avoids O(nG * nV1) clearing!)
        std::vector<double> g_best(nV1, 0.0);
        std::vector<int> g_touched;
        g_touched.reserve(512);
        auto record_gain = [&](int v1_idx, double gain, bool unlocks_exact = false) {
            if (gain <= 0.15) return;
            if (g_best[v1_idx] == 0.0) g_touched.push_back(v1_idx);
            if (gain > g_best[v1_idx]) g_best[v1_idx] = gain;
            if (unlocks_exact) exact_closures_unlocked[v1_idx]++;
        };

        // Also collect desired quotients q_k(a) across ALL goals for multi-target collision voting!
        struct DesiredQ { u64 q; int gi; u64 a; };
        std::vector<DesiredQ> all_desired_q;
        if (cfg.use_quotient_collision) all_desired_q.reserve(nG * nW);

        for (int gi = 0; gi < nG; ++gi) {
            u64 T = cur_goals[gi];
            double tb = log2p1(T);
            double base_b = cur_best_bits[gi];
            u64 sqT = (u64)std::sqrt((double)T);
            g_touched.clear();

            // (A) Direct scale bootstrap if maxW^2 < T/2: vote for V1 values moving toward sqrt(T)
            if ((u128)maxW * maxW < (u128)T / 2) {
                double max_prod_b = 2.0 * log2p1(maxW);
                for (int vi = 0; vi < nV1; ++vi) {
                    u64 w = vt.items[vi].val;
                    if (w <= maxW) continue;
                    // Reward progress toward sqrt(T) (don't overshoot T!)
                    if (w > T) break;
                    double wb = log2p1(w);
                    double target_half = tb * 0.5;
                    double new_prod_b = std::min(tb, wb + log2p1(maxW));
                    if (wb <= target_half + 3.0) {
                        double gain = cfg.scale_bonus * std::max(0.0, new_prod_b - max_prod_b) * 0.5;
                        // Bonus if w is close to T / a for some a in W or close to sqrt(T)
                        if (w >= sqT / 4 && w <= sqT * 4) gain += 2.0;
                        record_gain(vi, gain);
                    }
                }
            }

            // (B) Direct Remainder Inversion: V1 values near R = |T - a*b| (for closest products) or |T - h|
            for (u64 R : goal_top_rems[gi]) {
                if (R == 0) continue;
                int pos = vt.lower_bound_v1(R);
                int lo = std::max(0, pos - 3), hi = std::min(nV1, pos + 3);
                for (int vi = lo; vi < hi; ++vi) {
                    u64 w = vt.items[vi].val;
                    u64 nr = (w > R) ? (w - R) : (R - w);
                    if (nr == 0) {
                        // Adding w gives EXACT 2-op closure T = a*b ± w!
                        record_gain(vi, base_b + 12.0, true);
                    } else {
                        double nb = log2p1(nr);
                        bool exact3 = vt.w_val_to_dag.contains(nr);
                        double gain = std::max(0.0, base_b - nb) + (exact3 ? 8.0 : 0.0);
                        record_gain(vi, gain, exact3);
                    }
                }
            }
            // High anchor differences |T - h| for h in W near T
            {
                int posw = vt.lower_bound_w(T);
                for (int wi = std::max(0, posw - 2); wi < std::min(nW, posw + 2); ++wi) {
                    u64 h = vt.w_sorted[wi].first;
                    u64 R = (h > T) ? (h - T) : (T - h);
                    if (R == 0) continue;
                    int pos = vt.lower_bound_v1(R);
                    for (int vi = std::max(0, pos - 2); vi < std::min(nV1, pos + 2); ++vi) {
                        u64 w = vt.items[vi].val;
                        u64 nr = (w > R) ? (w - R) : (R - w);
                        if (nr == 0) record_gain(vi, base_b + 14.0, true);
                        else {
                            double nb = log2p1(nr);
                            bool exact3 = vt.w_val_to_dag.contains(nr);
                            record_gain(vi, std::max(0.0, base_b - nb) + (exact3 ? 8.0 : 0.0), exact3);
                        }
                    }
                }
            }

            // (C) Exact Bilinear Quotient Inversion: for every a in W, q = round(T/a)
            for (int wi = 0; wi < nW; ++wi) {
                u64 a = vt.w_sorted[wi].first;
                if (a < 2 || a > T) continue;
                u64 q = (T + a / 2) / a;
                if (q < 2) continue;
                if (cfg.use_quotient_collision && a >= std::max<u64>(4, sqT / 128) && a <= sqT * 128 + 16) {
                    all_desired_q.push_back({q, gi, a});
                }
                // (C1) Direct V1 values near q: product a * w approximates T!
                int pos = vt.lower_bound_v1(q);
                int lo = std::max(0, pos - 4), hi = std::min(nV1, pos + 4);
                for (int vi = lo; vi < hi; ++vi) {
                    u64 w = vt.items[vi].val;
                    u64 p;
                    if (!safe_mul(a, w, puz.limit, p)) continue;
                    u64 r = (p > T) ? (p - T) : (T - p);
                    if (r == 0) {
                        record_gain(vi, base_b + 14.0, true);
                    } else if (vt.w_val_to_dag.contains(r)) {
                        // Adding w makes T = a*w ± r a 2-op closure!
                        record_gain(vi, base_b + 11.0, true);
                    } else if (vt.val_to_idx.contains(r)) {
                        // Adding w makes T = a*w ± r a 3-op closure!
                        record_gain(vi, base_b + 6.5, true);
                    } else {
                        // Also check nearest W to r!
                        u64 r_adj = vt.nearest_w_dist(r);
                        double nb = std::min(log2p1(r), log2p1(r_adj) + 2.0);
                        record_gain(vi, std::max(0.0, base_b - nb));
                    }
                }
                // (C2) Coupled Quotient-Shift Inversion: w near |q - b0| for nearest b0 in W!
                int posb = vt.lower_bound_w(q);
                for (int bi = std::max(0, posb - 2); bi < std::min(nW, posb + 2); ++bi) {
                    u64 b0 = vt.w_sorted[bi].first;
                    u64 delta = (q > b0) ? (q - b0) : (b0 - q);
                    if (delta == 0) continue;
                    int posd = vt.lower_bound_v1(delta);
                    for (int vi = std::max(0, posd - 2); vi < std::min(nV1, posd + 2); ++vi) {
                        u64 w = vt.items[vi].val;
                        u64 d_err = (w > delta) ? (w - delta) : (delta - w);
                        u128 eff = (u128)a * d_err + (u128)(a / 2);
                        double nb = std::log2((double)eff + 1.0) + 2.5;
                        if (d_err == 0) {
                            u64 p_exact;
                            if (safe_mul(a, q, puz.limit, p_exact)) {
                                u64 r_ex = (p_exact > T) ? (p_exact - T) : (T - p_exact);
                                nb = log2p1(r_ex) + 1.5;
                                if (vt.w_val_to_dag.contains(r_ex)) nb = 0.0;
                            }
                        }
                        if (nb < base_b) {
                            record_gain(vi, (base_b - nb) * 0.75);
                        }
                    }
                }
            }

            // Flush sparse per-goal gains into global joint accumulators!
            for (int vi : g_touched) {
                joint_gain[vi] += g_best[vi];
                targets_helped[vi] += 1;
                g_best[vi] = 0.0;
            }
        }

        // (D) Multi-Target Quotient-Difference Collision Voting!
        if (cfg.use_quotient_collision && all_desired_q.size() >= 2) {
            std::sort(all_desired_q.begin(), all_desired_q.end(),
                      [](const DesiredQ &x, const DesiredQ &y) { return x.q < y.q; });
            int nQ = (int)all_desired_q.size();
            for (int i = 0; i < nQ; ++i) {
                for (int j = i + 1; j < std::min(nQ, i + 5); ++j) {
                    if (all_desired_q[i].gi == all_desired_q[j].gi) continue;
                    u64 diff = all_desired_q[j].q - all_desired_q[i].q;
                    if (diff == 0) {
                        int pos = vt.lower_bound_v1(all_desired_q[i].q);
                        if (pos < nV1 && vt.items[pos].val == all_desired_q[i].q) {
                            joint_gain[pos] += 14.0;
                            targets_helped[pos] += 2;
                        }
                    } else {
                        int k = vt.val_to_idx.find_idx(diff);
                        if (k >= 0) {
                            joint_gain[k] += 4.5;
                            targets_helped[k] += 1;
                        }
                    }
                }
            }
        }

        // (E) Multi-Target High-Product Hub Voting:
        // Check if any V1 product w = a * b (already in V1!) sits close to >= 2 targets (or target differences)!
        if (cfg.use_high_hub_vote && nG >= 2) {
            for (int vi = 0; vi < nV1; ++vi) {
                if (vt.items[vi].op != '*') continue;
                u64 w = vt.items[vi].val;
                if (log2p1(w) < Lbits * 0.65) continue;
                int close_cnt = 0;
                double hub_bonus = 0.0;
                for (int gi = 0; gi < nG; ++gi) {
                    u64 T = cur_goals[gi];
                    u64 r = (w > T) ? (w - T) : (T - w);
                    double rb = log2p1(r);
                    if (rb + 1.0 < cur_best_bits[gi]) {
                        close_cnt++;
                        hub_bonus += (cur_best_bits[gi] - rb);
                    }
                }
                if (close_cnt >= 2) {
                    joint_gain[vi] += hub_bonus * 0.5 + 3.0 * close_cnt;
                    targets_helped[vi] += close_cnt;
                }
            }
        }

        // Select globally best shared pool candidate w* in V1!
        int best_vi = -1;
        double best_total = -1.0;
        for (int vi = 0; vi < nV1; ++vi) {
            if (joint_gain[vi] <= 0.0 && exact_closures_unlocked[vi] == 0) continue;
            double syn = 1.0 + cfg.synergy_weight * std::max(0, targets_helped[vi] - 1);
            double sc = joint_gain[vi] * syn + 12.0 * exact_closures_unlocked[vi];
            if (sc > best_total) {
                best_total = sc;
                best_vi = vi;
            }
        }

        // Check if we should emit a cost-4/5 closure OR inject a joint sub-target instead of stalling!
        if (stall_steps >= cfg.max_stall_steps || best_vi < 0) {
            if (best_g_idx >= 0) {
                // Emit best available <= 5 closure!
                auto created = apply_closure(dag, best_cl);
                for (int id : created) {
                    val2idx[dag[id].val] = id;
                    add_to_W_smart(id, cur_goals);
                }
                if (best_cl.cost >= 0 && best_cl.cost <= 6) st.closures_by_cost[best_cl.cost]++;
                stall_steps = 0;
                continue;
            }
            // Joint Sub-Target Injection: pick the goal & bilinear/additive split with SMALLEST
            // induced sub-target entropy (preferring sub-targets near other goals or W!)
            // and push its sub-target(s) into the JOINT goal_set!
            double best_inj_sc = 1e18;
            SubAssembly best_sa;
            bool found_sa = false;

            for (int gi = 0; gi < nG; ++gi) {
                u64 T = cur_goals[gi];
                if (T <= 100) continue;
                // Option 1: Additive split T = h ± r from W (if r < T/2)
                int posw = vt.lower_bound_w(T);
                for (int wi = std::max(0, posw - 2); wi < std::min(nW, posw + 2); ++wi) {
                    u64 h = vt.w_sorted[wi].first;
                    u64 r = (h > T) ? (h - T) : (T - h);
                    if (r == 0 || r >= T / 2) continue;
                    double sc = log2p1(vt.nearest_w_dist(r)) + 4.0;
                    if (sc < best_inj_sc) {
                        best_inj_sc = sc;
                        best_sa = {T, h, 0, r, h > T, true, false};
                        found_sa = true;
                    }
                }
                // Option 2: Bilinear split T = a * b ± r with a in W, b in W (product already cheap!)
                int posp = (int)(std::lower_bound(wprods.begin(), wprods.end(), T,
                    [](const WProd &x, u64 val) { return x.val < val; }) - wprods.begin());
                for (int k = std::max(0, posp - 4); k < std::min((int)wprods.size(), posp + 4); ++k) {
                    u64 pv = wprods[k].val;
                    u64 r = (pv > T) ? (pv - T) : (T - pv);
                    if (r == 0 || r >= T / 2) continue;
                    u64 av = vt.w_sorted[wprods[k].i].first;
                    u64 bv = vt.w_sorted[wprods[k].j].first;
                    double sc = log2p1(vt.nearest_w_dist(r)) + 5.5;
                    if (sc < best_inj_sc) {
                        best_inj_sc = sc;
                        best_sa = {T, av, bv, r, pv > T, false, false};
                        found_sa = true;
                    }
                }
                // Option 3: Bilinear split T = a * q ± r with a in W (best mid-factor in W)
                for (int wi = 0; wi < nW; ++wi) {
                    u64 a = vt.w_sorted[wi].first;
                    if (a < 2 || a >= T / 2) continue;
                    u64 q = (T + a / 2) / a;
                    if (q < 2 || q >= T / 2) continue;
                    u64 p;
                    if (!safe_mul(a, q, puz.limit, p)) continue;
                    u64 r = (p > T) ? (p - T) : (T - p);
                    if (r >= T / 2) continue;
                    double q_b = vt.w_val_to_dag.contains(q) ? 0.0 : log2p1(vt.nearest_w_dist(q));
                    double r_b = (r == 0 || vt.w_val_to_dag.contains(r)) ? 0.0 : log2p1(vt.nearest_w_dist(r));
                    double sc = q_b + r_b + 7.5;
                    if (sc < best_inj_sc) {
                        best_inj_sc = sc;
                        best_sa = {T, a, q, r, p > T, false, false};
                        found_sa = true;
                    }
                }
            }

            if (found_sa) {
                goal_set.erase(best_sa.goal_val);
                if (!best_sa.is_add_only && !val2idx.count(best_sa.b_val)) goal_set.insert(best_sa.b_val);
                if (best_sa.r_val > 0 && !val2idx.count(best_sa.r_val)) goal_set.insert(best_sa.r_val);
                sub_assemblies.push_back(best_sa);
                st.sub_injections++;
                stall_steps = 0;
                continue;
            }
            // Ultimate fallback if a tiny goal remains: binary emit smallest goal!
            int nid = emit_via_binary(dag, val2idx, cur_goals[0], puz.limit);
            add_to_W_smart(nid, cur_goals);
            stall_steps = 0;
            continue;
        }

        // Emit the jointly voted shared pool value w* in V1!
        const auto &ew = vt.items[best_vi];
        int nid = dag_add_node(dag, val2idx, ew.op, ew.p1, ew.p2, puz.limit);
        add_to_W_smart(nid, cur_goals);
        st.pool_votes++;
        if (targets_helped[best_vi] >= 2) st.multi_target_pool_votes++;
        total_helped_sum += targets_helped[best_vi];
        stall_steps++;
    }

    // Final safety sweep: fire any ready assemblies and ensure 100% target coverage
    auto dummy_w = [&](int) {};
    fire_ready_assemblies(dummy_w);
    for (u64 t : puz.targets) {
        if (!val2idx.count(t)) {
            emit_via_binary(dag, val2idx, t, puz.limit);
        }
    }

    st.mean_targets_helped_per_vote = (st.pool_votes > 0) ? ((double)total_helped_sum / st.pool_votes) : 0.0;
    auto clean = prune_and_dedup_dag(puz, dag);
    st.total_steps = (int)clean.size() - (int)puz.starts.size();
    if (stats_out) *stats_out = st;
    return schedule_dag(puz, clean, cfg.seed, true);
}

// ============================================================================
// JOINT METHOD J2: Top-Down Coupled-Layer Bilinear-Difference Synthesis
// ============================================================================
inline ScheduleResult run_J2_coupled_layers(const Puzzle &puz, uint64_t seed = 1) {
    std::vector<DagNode> dag;
    std::unordered_map<u64, int> val2idx;
    init_dag_with_12(puz, dag, val2idx);
    double Lbits = std::log2((double)puz.limit);

    // Step 1: Exact Target-Difference & Ratio Arborescence
    auto edges = build_target_relation_forest(puz, 8.5);
    std::unordered_map<int, TargetEdge> child_edge;
    for (const auto &e : edges) child_edge[e.child] = e;

    std::vector<u64> high_targets;
    std::vector<u64> low_subtargets;
    double split_thresh = Lbits * 0.65;
    for (int i = 0; i < (int)puz.targets.size(); ++i) {
        u64 tv = puz.targets[i];
        if (val2idx.count(tv)) continue;
        auto it = child_edge.find(i);
        if (it != child_edge.end()) {
            const auto &e = it->second;
            if (e.kind == 'D') {
                if (log2p1(e.delta) > split_thresh) high_targets.push_back(e.delta);
                else if (e.delta > 0) low_subtargets.push_back(e.delta);
            } else {
                if (e.q > 1) {
                    if (log2p1(e.q) > split_thresh) high_targets.push_back(e.q);
                    else low_subtargets.push_back(e.q);
                }
                if (e.delta > 0) {
                    if (log2p1(e.delta) > split_thresh) high_targets.push_back(e.delta);
                    else low_subtargets.push_back(e.delta);
                }
            }
        } else {
            if (log2p1(tv) > split_thresh) high_targets.push_back(tv);
            else low_subtargets.push_back(tv);
        }
    }

    // Step 2: Build compact small pool S (~12 values) + g=6 coupled mid-anchors A near 2^(B/2)!
    int i1 = val2idx[1], i2 = val2idx[2];
    int i3 = dag_add_node(dag, val2idx, '+', i2, i1, puz.limit);
    int i4 = dag_add_node(dag, val2idx, '+', i2, i2, puz.limit);
    int i7 = dag_add_node(dag, val2idx, '+', i4, i3, puz.limit);
    int i8 = dag_add_node(dag, val2idx, '+', i4, i4, puz.limit);
    int i16 = dag_add_node(dag, val2idx, '*', i4, i4, puz.limit);
    int i19 = dag_add_node(dag, val2idx, '+', i16, i3, puz.limit);
    int i23 = dag_add_node(dag, val2idx, '+', i16, i7, puz.limit);
    std::vector<int> S_pool;
    for (int i = 0; i < (int)dag.size(); ++i) S_pool.push_back(i);

    // Build mid-anchors near target_alpha = Lbits * 0.48 (at 40b: ~19b; 50b: ~24b; 60b: ~28b)
    double alpha = (Lbits > 55.0) ? 27.5 : ((Lbits > 45.0) ? 24.0 : 19.5);
    u64 target_A = (u64)std::pow(2.0, alpha);
    std::vector<int> cur_nodes = S_pool;
    // Grow ~5-6 anchors reaching target_A via 2-3 muls!
    for (int step = 0; step < 8; ++step) {
        u64 best_p = 0;
        int ba = -1, bb = -1;
        double best_err = 1e18;
        u64 cur_max = 0;
        for (int id : cur_nodes) cur_max = std::max(cur_max, dag[id].val);
        double goal_b = (log2p1(cur_max) * 2.0 < alpha) ? (log2p1(cur_max) * 2.0) : alpha;
        for (int i = 0; i < (int)cur_nodes.size(); ++i) {
            for (int j = i; j < (int)cur_nodes.size(); ++j) {
                u64 p;
                if (!safe_mul(dag[cur_nodes[i]].val, dag[cur_nodes[j]].val, puz.limit, p)) continue;
                if (val2idx.count(p)) continue;
                double err = std::abs(log2p1(p) - goal_b);
                if (err < best_err) { best_err = err; best_p = p; ba = cur_nodes[i]; bb = cur_nodes[j]; }
            }
        }
        if (ba < 0) break;
        int nid = dag_add_node(dag, val2idx, '*', ba, bb, puz.limit);
        cur_nodes.push_back(nid);
        if (log2p1(best_p) >= alpha - 1.5 && step >= 4) break;
    }
    // Collect anchors near [target_A/4, target_A*4]
    std::vector<int> anchors;
    for (int id : cur_nodes) {
        u64 v = dag[id].val;
        if (v >= target_A / 8 && v <= target_A * 8) anchors.push_back(id);
    }
    if (anchors.empty()) anchors.push_back(cur_nodes.back());
    // Add a couple of anchor sum/diffs to diversify the cluster!
    int base_na = (int)anchors.size();
    for (int i = 0; i < std::min(base_na, 3); ++i) {
        for (int j = i + 1; j < std::min(base_na, 4); ++j) {
            u64 v1 = dag[anchors[i]].val, v2 = dag[anchors[j]].val, out;
            if (safe_add(v1, v2, puz.limit, out) && !val2idx.count(out)) {
                anchors.push_back(dag_add_node(dag, val2idx, '+', anchors[i], anchors[j], puz.limit));
            }
        }
    }

    // Build coupled 1-op factor family F = {A_j} U {A_j ± s : s in cur_nodes}
    struct FacCand {
        u64 val;
        int cost; // 0 if already in dag, 1 if A_j ± s
        char op;
        int p1, p2;
    };
    std::vector<FacCand> F;
    std::unordered_set<u64> F_seen;
    for (int aid : anchors) {
        if (F_seen.insert(dag[aid].val).second) {
            F.push_back({dag[aid].val, 0, 'E', aid, -1});
        }
    }
    for (int aid : anchors) {
        u64 av = dag[aid].val;
        for (int sid : cur_nodes) {
            u64 sv = dag[sid].val;
            if (sv == av) continue;
            u64 out;
            if (safe_add(av, sv, puz.limit, out) && out >= target_A / 8 && out <= target_A * 8 && F_seen.insert(out).second) {
                F.push_back({out, 1, '+', aid, sid});
            }
            if (av > sv && (av - sv) >= target_A / 8 && F_seen.insert(av - sv).second) {
                F.push_back({av - sv, 1, '-', aid, sid});
            }
        }
    }

    // Step 3: JOINTLY INVERT ALL high_targets OVER F!
    struct TripleCand {
        int fi; // index in F
        u64 a, b, c;
        bool sub; // T = a*b - c if true else a*b + c
    };
    int nH = (int)high_targets.size();
    std::vector<std::vector<TripleCand>> target_cands(nH);
    // Count how often each b or c appears across DIFFERENT targets (exact collision map!)
    std::unordered_map<u64, int> cross_freq;
    cross_freq.reserve(nH * F.size() * 2 + 64);

    for (int hi = 0; hi < nH; ++hi) {
        u64 T = high_targets[hi];
        std::vector<TripleCand> raw;
        raw.reserve(F.size() * 2);
        std::unordered_set<u64> seen_for_hi;
        for (int fi = 0; fi < (int)F.size(); ++fi) {
            u64 a = F[fi].val;
            if (a < 2 || a >= T) continue;
            u64 q0 = (T + a / 2) / a;
            for (int dq = -1; dq <= 1; ++dq) {
                if ((i64)q0 + dq < 2) continue;
                u64 b = (u64)((i64)q0 + dq);
                u64 p;
                if (!safe_mul(a, b, puz.limit, p)) continue;
                u64 c = (p > T) ? (p - T) : (T - p);
                if (c >= T / 2) continue;
                raw.push_back({fi, a, b, c, p > T});
                if (seen_for_hi.insert(b).second) cross_freq[b]++;
                if (c > 0 && seen_for_hi.insert(c).second) cross_freq[c]++;
            }
        }
        // Keep top 48 candidates per target: best small c + best cross-target frequency + 0-cost factors!
        std::sort(raw.begin(), raw.end(), [&](const TripleCand &x, const TripleCand &y) {
            auto score = [&](const TripleCand &tc) {
                double sc = F[tc.fi].cost * 4.0 + log2p1(tc.c) * 0.7;
                if (val2idx.count(tc.c)) sc -= 12.0;
                if (val2idx.count(tc.b)) sc -= 12.0;
                if (cross_freq[tc.b] >= 2) sc -= 8.0 * (cross_freq[tc.b] - 1);
                if (tc.c > 0 && cross_freq[tc.c] >= 2) sc -= 8.0 * (cross_freq[tc.c] - 1);
                return sc;
            };
            return score(x) < score(y);
        });
        if (raw.size() > 48) raw.resize(48);
        target_cands[hi] = std::move(raw);
    }

    // Joint selection across ALL nH targets using deterministic coordinate descent on
    // EXACT induced mid-pool additive-spanning cost!
    std::vector<int> sel(nH, 0);
    // Build fast evaluator for the marginal cost of (a, b, c) given current multiset of chosen mid-values
    std::map<u64, int> mid_pool;
    for (int id : cur_nodes) mid_pool[dag[id].val] += 100; // already built!
    for (int hi = 0; hi < nH; ++hi) {
        if (target_cands[hi].empty()) continue;
        const auto &tc = target_cands[hi][0];
        mid_pool[tc.a]++;
        mid_pool[tc.b]++;
        if (tc.c > 0) mid_pool[tc.c]++;
    }

    auto val_marginal_cost = [&](u64 v) -> double {
        if (v == 0) return 0.0;
        auto it = mid_pool.find(v);
        if (it != mid_pool.end() && it->second > 0) return 0.0; // EXACT reuse!
        // Nearest neighbor in sorted map mid_pool (measures exact difference-tree edge cost!)
        auto ub = mid_pool.lower_bound(v);
        u64 best_d = v;
        if (ub != mid_pool.end()) best_d = std::min(best_d, ub->first - v);
        if (ub != mid_pool.begin()) {
            auto lb = std::prev(ub);
            best_d = std::min(best_d, v - lb->first);
        }
        // Extra reward if best_d is ALREADY in mid_pool (1-op link!)
        if (mid_pool.count(best_d) && mid_pool[best_d] > 0) return 1.0;
        return 1.0 + log2p1(best_d) / 7.5;
    };

    // 4 deterministic coordinate sweeps optimizing ALL nH targets jointly!
    for (int sweep = 0; sweep < 4; ++sweep) {
        bool changed = false;
        for (int hi = 0; hi < nH; ++hi) {
            if (target_cands[hi].empty()) continue;
            // Remove current choice of hi from mid_pool
            const auto &old = target_cands[hi][sel[hi]];
            if (--mid_pool[old.a] == 0) mid_pool.erase(old.a);
            if (--mid_pool[old.b] == 0) mid_pool.erase(old.b);
            if (old.c > 0 && --mid_pool[old.c] == 0) mid_pool.erase(old.c);

            int best_ci = sel[hi];
            double best_sc = 1e18;
            for (int ci = 0; ci < (int)target_cands[hi].size(); ++ci) {
                const auto &tc = target_cands[hi][ci];
                double ca = (mid_pool.count(tc.a) ? 0.0 : (double)F[tc.fi].cost);
                double cb = val_marginal_cost(tc.b);
                double cc = (tc.c == tc.b) ? 0.0 : val_marginal_cost(tc.c);
                double sc = ca + cb + cc;
                if (sc < best_sc) { best_sc = sc; best_ci = ci; }
            }
            if (best_ci != sel[hi]) { sel[hi] = best_ci; changed = true; }
            const auto &nw_tc = target_cands[hi][sel[hi]];
            mid_pool[nw_tc.a]++;
            mid_pool[nw_tc.b]++;
            if (nw_tc.c > 0) mid_pool[nw_tc.c]++;
        }
        if (!changed) break;
    }

    // Step 4: Emit used factors a in F, then build the ENTIRE coupled sub-target pool
    // {b_k, c_k} U low_subtargets JOINTLY using our Joint Inverse Engine (with exact difference-tree)!
    Puzzle sub_puz = puz;
    std::unordered_set<u64> sub_tset;
    for (u64 v : low_subtargets) if (!val2idx.count(v)) sub_tset.insert(v);
    for (int hi = 0; hi < nH; ++hi) {
        if (target_cands[hi].empty()) {
            sub_tset.insert(high_targets[hi]);
            continue;
        }
        const auto &tc = target_cands[hi][sel[hi]];
        const auto &fc = F[tc.fi];
        if (fc.cost == 1 && !val2idx.count(fc.val)) {
            dag_add_node(dag, val2idx, fc.op, fc.p1, fc.p2, puz.limit);
        }
        if (!val2idx.count(tc.b)) sub_tset.insert(tc.b);
        if (tc.c > 0 && !val2idx.count(tc.c)) sub_tset.insert(tc.c);
    }

    // Build ALL induced mid-layer sub-targets JOINTLY with our joint inverse engine!
    sub_puz.targets.assign(sub_tset.begin(), sub_tset.end());
    std::sort(sub_puz.targets.begin(), sub_puz.targets.end());

    // Extract initial live window W (compact subset of dag <= 40!)
    std::vector<int> init_W;
    for (int i = 0; i < (int)dag.size(); ++i) init_W.push_back(i);
    if ((int)init_W.size() > 42) {
        // Keep starts, small pool, and the used factors!
        std::unordered_set<u64> keep_vals;
        for (int id : cur_nodes) keep_vals.insert(dag[id].val);
        std::vector<int> trimmed;
        for (int id : init_W) {
            if (keep_vals.count(dag[id].val) && (int)trimmed.size() < 42) trimmed.push_back(id);
        }
        init_W = trimmed;
    }

    // Run Joint Inverse Pool Engine on the coupled sub-target layer!
    // Wait: we want the DAG nodes back so we can append the top layer T_k = a_k * b_k ± c_k!
    // Let's invoke an internal helper or directly assemble sub_puz inside dag!
    // Even cleaner: run a mini joint-inverse synthesis on sub_puz right into dag!
    {
        JointConfig sub_cfg;
        sub_cfg.W_cap = 44;
        sub_cfg.synergy_weight = 0.7;
        sub_cfg.use_diff_forest = true;
        sub_cfg.diff_thresh = 6.5; // sub-targets are denser in B/2 -> differences save more!
        sub_cfg.max_stall_steps = 10;
        sub_cfg.seed = seed + 77;
        // Run sub-layer synthesis by replaying its schedule back into dag? Better: we only need the DAG!
        // Let's use a direct DAG-returning version by copying the sub-puz starts = current dag? No, pass prefix_dag!
        // Wait: run_joint_inverse_engine returns ScheduleResult, so let's replay its program onto puz to recover dag,
        // OR simply factor out the DAG builder! Let's replay prog -> dag in 10 lines (clean & exact!).
        ScheduleResult sub_res = run_joint_inverse_engine(sub_puz, sub_cfg, nullptr, &dag, &init_W);
        if (sub_res.ok) {
            // Reconstruct dag from sub_res.prog!
            std::vector<DagNode> ndag;
            std::unordered_map<u64, int> nval2idx;
            std::vector<int> reg_node(puz.K, -1);
            for (int i = 0; i < (int)puz.starts.size(); ++i) {
                ndag.push_back({puz.starts[i], 'S', -1, -1});
                nval2idx[puz.starts[i]] = i;
                reg_node[i] = i;
            }
            for (const auto &ins : sub_res.prog) {
                int p1 = reg_node[ins.r1], p2 = reg_node[ins.r2];
                u64 a = ndag[p1].val, b = ndag[p2].val;
                u64 v = (ins.op == '+') ? (a + b) : (ins.op == '-') ? (a - b) : (ins.op == '*') ? (a * b) : (a / b);
                int nid = (int)ndag.size();
                ndag.push_back({v, ins.op, p1, p2});
                if (!nval2idx.count(v)) nval2idx[v] = nid;
                reg_node[ins.rd] = nid;
            }
            // Merge any missing factor nodes from original dag (in case sub_puz pruned unused factors a_k)
            std::vector<int> old_to_new(dag.size(), -1);
            for (int i = 0; i < (int)dag.size(); ++i) {
                auto it = nval2idx.find(dag[i].val);
                if (it != nval2idx.end()) {
                    old_to_new[i] = it->second;
                } else {
                    int p1 = old_to_new[dag[i].p1], p2 = old_to_new[dag[i].p2];
                    int nid = (int)ndag.size();
                    ndag.push_back({dag[i].val, dag[i].op, p1, p2});
                    nval2idx[dag[i].val] = nid;
                    old_to_new[i] = nid;
                }
            }
            dag = std::move(ndag);
            val2idx = std::move(nval2idx);
        } else {
            // Fallback: emit any missing sub-targets via binary
            for (u64 sv : sub_puz.targets) emit_via_binary(dag, val2idx, sv, puz.limit);
        }
    }

    // Step 5: Assemble ALL high targets T_k = a_k * b_k ± c_k!
    for (int hi = 0; hi < nH; ++hi) {
        u64 T = high_targets[hi];
        if (val2idx.count(T)) continue;
        if (target_cands[hi].empty()) {
            emit_via_binary(dag, val2idx, T, puz.limit);
            continue;
        }
        const auto &tc = target_cands[hi][sel[hi]];
        int ia = val2idx[tc.a];
        int ib = val2idx[tc.b];
        int ip = dag_add_node(dag, val2idx, '*', ia, ib, puz.limit);
        if (tc.c > 0) {
            int ic = val2idx[tc.c];
            dag_add_node(dag, val2idx, tc.sub ? '-' : '+', ip, ic, puz.limit);
        }
    }
    // Assemble all target-difference / ratio edges in topological order!
    for (int pass = 0; pass <= (int)edges.size(); ++pass) {
        for (const auto &e : edges) {
            u64 tv = puz.targets[e.child];
            if (val2idx.count(tv)) continue;
            u64 pv = puz.targets[e.parent];
            if (!val2idx.count(pv)) continue;
            if (e.kind == 'D') {
                if (val2idx.count(e.delta)) {
                    dag_add_node(dag, val2idx, e.sub ? '-' : '+', val2idx[pv], val2idx[e.delta], puz.limit);
                }
            } else {
                if (val2idx.count(e.q) && (e.delta == 0 || val2idx.count(e.delta))) {
                    int np = dag_add_node(dag, val2idx, '*', val2idx[pv], val2idx[e.q], puz.limit);
                    if (e.delta > 0) dag_add_node(dag, val2idx, e.sub ? '-' : '+', np, val2idx[e.delta], puz.limit);
                }
            }
        }
    }
    for (u64 t : puz.targets) {
        if (!val2idx.count(t)) emit_via_binary(dag, val2idx, t, puz.limit);
    }

    auto clean = prune_and_dedup_dag(puz, dag);
    return schedule_dag(puz, clean, seed, true);
}

// ============================================================================
// JOINT METHOD J3: Unified Coupled-Layer Hybrid Portfolio (Deterministic!)
// ============================================================================
inline ScheduleResult run_J3_hybrid(const Puzzle &puz, JointStats *best_stats = nullptr, uint64_t seed = 1) {
    // Test 4 clean deterministic configurations of our joint inverse coupled engine
    // (varying target-difference coupling, synergy weight, and window cap)
    std::vector<JointConfig> configs;
    {
        JointConfig c;
        c.W_cap = 44; c.synergy_weight = 0.65; c.use_diff_forest = true;
        c.use_quotient_collision = true; c.use_high_hub_vote = true;
        c.max_stall_steps = 12; c.emit_cost_thresh = 3; c.diff_thresh = 8.5; c.seed = seed + 1;
        configs.push_back(c);
    }
    {
        JointConfig c;
        c.W_cap = 46; c.synergy_weight = 1.1; c.use_diff_forest = true;
        c.use_quotient_collision = true; c.use_high_hub_vote = true;
        c.max_stall_steps = 15; c.emit_cost_thresh = 3; c.diff_thresh = 7.5; c.seed = seed + 2;
        configs.push_back(c);
    }
    {
        JointConfig c;
        c.W_cap = 42; c.synergy_weight = 0.45; c.use_diff_forest = false;
        c.use_quotient_collision = true; c.use_high_hub_vote = true;
        c.max_stall_steps = 10; c.emit_cost_thresh = 4; c.seed = seed + 3;
        configs.push_back(c);
    }
    {
        JointConfig c;
        c.W_cap = 45; c.synergy_weight = 0.85; c.use_diff_forest = true;
        c.use_quotient_collision = true; c.use_high_hub_vote = true;
        c.max_stall_steps = 8; c.emit_cost_thresh = 4; c.diff_thresh = 8.0; c.seed = seed + 4;
        configs.push_back(c);
    }

    ScheduleResult best;
    JointStats bstat;
    for (const auto &cfg : configs) {
        JointStats st;
        ScheduleResult r = run_joint_inverse_engine(puz, cfg, &st);
        if (r.ok && (!best.ok || r.prog.size() < best.prog.size())) {
            best = std::move(r);
            bstat = st;
        }
    }
    if (best_stats) *best_stats = bstat;
    return best;
}

// ============================================================================
// TRACK 2: Frontier Reference Joint Inverse Re-Synthesis (Prefix Strip + Joint Rebuild)
// ============================================================================
inline std::unordered_map<std::string, std::vector<Instr>> load_submission_csv(const std::string &path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "Failed to open submission " << path << "\n";
        std::exit(1);
    }
    std::string line;
    std::getline(in, line);
    std::unordered_map<std::string, std::vector<Instr>> mp;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_line(line);
        if (cols.size() < 2) continue;
        std::vector<Instr> prog;
        const std::string &s = cols[1];
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '"' && i + 2 < s.size() && s[i + 2] == '"') {
                char op = s[i + 1];
                if (op == '+' || op == '-' || op == '*' || op == '/') {
                    // parse three ints after op
                    int nums[3] = {0, 0, 0}, cnt = 0;
                    size_t j = i + 3;
                    while (j < s.size() && cnt < 3) {
                        while (j < s.size() && !(s[j] >= '0' && s[j] <= '9')) ++j;
                        int val = 0;
                        while (j < s.size() && s[j] >= '0' && s[j] <= '9') { val = val * 10 + (s[j] - '0'); ++j; }
                        nums[cnt++] = val;
                    }
                    prog.push_back({op, nums[0], nums[1], nums[2]});
                    i = j;
                }
            }
        }
        mp[cols[0]] = std::move(prog);
    }
    return mp;
}

inline ScheduleResult run_F1_frontier_resynth(
    const Puzzle &puz,
    const std::vector<Instr> &ref_prog,
    double keep_frac,
    uint64_t seed = 1
) {
    int cut = (int)std::round(ref_prog.size() * keep_frac);
    cut = std::max(0, std::min((int)ref_prog.size() - 1, cut));
    std::vector<DagNode> prefix_dag;
    std::vector<int> reg_node(puz.K, -1);
    for (int i = 0; i < (int)puz.starts.size(); ++i) {
        prefix_dag.push_back({puz.starts[i], 'S', -1, -1});
        reg_node[i] = i;
    }
    for (int st = 0; st < cut; ++st) {
        const auto &ins = ref_prog[st];
        int p1 = reg_node[ins.r1], p2 = reg_node[ins.r2];
        u64 a = prefix_dag[p1].val, b = prefix_dag[p2].val;
        u64 v = (ins.op == '+') ? (a + b) : (ins.op == '-') ? (a - b) : (ins.op == '*') ? (a * b) : (a / b);
        int nid = (int)prefix_dag.size();
        prefix_dag.push_back({v, ins.op, p1, p2});
        reg_node[ins.rd] = nid;
    }
    std::vector<int> live_W;
    std::unordered_set<int> seen_w;
    for (int r = 0; r < puz.K; ++r) {
        if (reg_node[r] >= 0 && seen_w.insert(reg_node[r]).second) {
            live_W.push_back(reg_node[r]);
        }
    }
    // Cap live_W to 44 so we have room to grow cleanly
    if ((int)live_W.size() > 44) live_W.resize(44);

    JointConfig cfg;
    cfg.W_cap = 45;
    cfg.synergy_weight = 0.75;
    cfg.use_diff_forest = false;
    cfg.use_quotient_collision = true;
    cfg.use_high_hub_vote = true;
    cfg.max_stall_steps = 10;
    cfg.emit_cost_thresh = 4;
    cfg.seed = seed;
    return run_joint_inverse_engine(puz, cfg, nullptr, &prefix_dag, &live_W);
}

// ============================================================================
// MAIN DRIVER: Runs controlled benchmark on cohort (or subset) and writes telemetry
// ============================================================================
int main(int argc, char **argv) {
    std::string mode = (argc > 1) ? argv[1] : "pilot";
    std::string ROOT = "D:\\tri-model-blitz\\03-santa-2026-elf-calc";
    std::string PARENT = ROOT + "\\sota_strike\\santa_astra_ultra_research_118k";
    std::string NEON = PARENT + "\\neon";

    auto puzzles = load_puzzles_csv(ROOT + "\\data\\official\\puzzles.csv");
    auto cohort = load_cohort_txt(PARENT + "\\cohort.txt");
    auto frontier = load_submission_csv(ROOT + "\\sota_strike\\santa_astra73_shared_dag_sub122k\\submission_best_frontier.csv");
    auto scratch = load_submission_csv(ROOT + "\\sota_strike\\santa_astra73_shared_dag_sub122k\\submission_from_scratch.csv");

    std::vector<std::string> run_ids = cohort;
    if (mode == "pilot") {
        run_ids = {"scored_0098", "scored_1000", "scored_0031", "scored_0140"};
    }

    std::cout << std::left
              << std::setw(12) << "id"
              << std::setw(6) << "F_ref"
              << std::setw(6) << "S_ref"
              << std::setw(8) << "C1_24"
              << std::setw(8) << "C1_30"
              << std::setw(8) << "C2_pt"
              << std::setw(8) << "J1_inv"
              << std::setw(8) << "J2_cpl"
              << std::setw(8) << "J3_hyb"
              << std::setw(8) << "F1_50%"
              << std::setw(8) << "F1_70%"
              << " sec\n";

    std::ofstream json_out(NEON + "\\exp_" + mode + ".jsonl");
    for (const auto &pid : run_ids) {
        const auto &puz = puzzles.at(pid);
        const auto &fprog = frontier.at(pid);
        const auto &sprog = scratch.at(pid);
        auto t0 = Clock::now();

        auto r_c1_24 = run_C1_smooth_cont(puz, 24, 101);
        auto r_c1_30 = run_C1_smooth_cont(puz, 30, 102);
        auto r_c2    = run_C2_per_target(puz, 44, 201);

        JointConfig j1_cfg;
        j1_cfg.W_cap = 44; j1_cfg.synergy_weight = 0.65; j1_cfg.use_diff_forest = false;
        j1_cfg.use_quotient_collision = true; j1_cfg.use_high_hub_vote = true;
        j1_cfg.max_stall_steps = 12; j1_cfg.emit_cost_thresh = 3; j1_cfg.seed = 301;
        JointStats st_j1;
        auto r_j1 = run_joint_inverse_engine(puz, j1_cfg, &st_j1);

        auto r_j2 = run_J2_coupled_layers(puz, 401);

        JointStats st_j3;
        auto r_j3 = run_J3_hybrid(puz, &st_j3, 501);

        auto r_f50 = run_F1_frontier_resynth(puz, fprog, 0.50, 601);
        auto r_f70 = run_F1_frontier_resynth(puz, fprog, 0.70, 602);

        double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();

        auto fmt = [](const ScheduleResult &r) -> std::string {
            if (!r.ok) return "FAIL";
            return std::to_string(r.prog.size());
        };
        std::cout << std::left
                  << std::setw(12) << pid
                  << std::setw(6) << fprog.size()
                  << std::setw(6) << sprog.size()
                  << std::setw(8) << fmt(r_c1_24)
                  << std::setw(8) << fmt(r_c1_30)
                  << std::setw(8) << fmt(r_c2)
                  << std::setw(8) << fmt(r_j1)
                  << std::setw(8) << fmt(r_j2)
                  << std::setw(8) << fmt(r_j3)
                  << std::setw(8) << fmt(r_f50)
                  << std::setw(8) << fmt(r_f70)
                  << std::fixed << std::setprecision(2) << elapsed << "s\n" << std::flush;

        // Save full programs & telemetry in JSONL
        auto emit_res = [&](const std::string &name, const ScheduleResult &r) {
            json_out << "{\"id\":\"" << pid << "\",\"method\":\"" << name << "\",\"ok\":"
                     << (r.ok ? "true" : "false") << ",\"len\":" << (r.ok ? (int)r.prog.size() : -1)
                     << ",\"peak_live\":" << r.peak_live << ",\"remat\":" << r.remat_added
                     << ",\"err\":\"" << r.err << "\",\"prog\":" << (r.ok ? format_program_json(r.prog) : "[]")
                     << "}\n";
        };
        emit_res("C1_smooth_cont_24", r_c1_24);
        emit_res("C1_smooth_cont_30", r_c1_30);
        emit_res("C2_per_target", r_c2);
        emit_res("J1_joint_inv_pool", r_j1);
        emit_res("J2_coupled_layers", r_j2);
        emit_res("J3_joint_hybrid", r_j3);
        emit_res("F1_frontier_resynth_50", r_f50);
        emit_res("F1_frontier_resynth_70", r_f70);
        json_out.flush();
    }
    return 0;
}
