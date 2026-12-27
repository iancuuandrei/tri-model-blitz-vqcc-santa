#include "elf_core.hpp"
#include <chrono>
#include <iomanip>

using Clock = std::chrono::steady_clock;

inline double log2p1(u64 x) {
    return std::log2((double)x + 1.0);
}

// ============================================================================
// Fast flat open-addressing hash map (u64 -> int)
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

// ============================================================================
// V1 table over active live pool W
// ============================================================================
struct V1Entry {
    u64 val;
    char op;
    int p1; // dag idx
    int p2; // dag idx
};

struct V1Table {
    std::vector<V1Entry> items; // sorted by val
    FastU64Map val_to_idx;      // val -> idx in items
    FastU64Map w_val_to_dag;    // val -> dag idx
    std::vector<std::pair<u64, int>> w_sorted; // (val, dag_idx) sorted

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
        items.reserve((size_t)n * n * 2 + 16);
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
                u64 b = w_sorted[j].first;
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

    inline int lower_bound_v1(u64 x) const {
        int lo = 0, hi = (int)items.size();
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (items[mid].val < x) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    inline int lower_bound_w(u64 x) const {
        int lo = 0, hi = (int)w_sorted.size();
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (w_sorted[mid].first < x) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    inline u64 nearest_w_dist(u64 x) const {
        if (w_sorted.empty()) return x;
        int pos = lower_bound_w(x);
        u64 best = x;
        if (pos < (int)w_sorted.size()) best = std::min(best, w_sorted[pos].first - x);
        if (pos > 0) best = std::min(best, x - w_sorted[pos - 1].first);
        return best;
    }

    inline std::pair<u64, int> nearest_v1(u64 x) const {
        if (items.empty()) return {x, -1};
        int pos = lower_bound_v1(x);
        u64 best = x;
        int bi = -1;
        if (pos < (int)items.size()) {
            u64 d = items[pos].val - x;
            if (d < best) { best = d; bi = pos; }
        }
        if (pos > 0) {
            u64 d = x - items[pos - 1].val;
            if (d < best) { best = d; bi = pos - 1; }
        }
        return {best, bi};
    }
};

// ============================================================================
// Closure plan & Meet-in-the-Middle exact + near-exact decomposition oracle
// ============================================================================
struct PlanStep {
    char op;
    int a; // >=0: dag idx; <0: -1 - prev_step_idx
    int b;
    u64 val;
};

struct MitmDecomp {
    bool is_exact = false;
    int exact_ops = 99;
    double est_ops = 999.0;
    std::vector<PlanStep> steps; // if is_exact == true, emits T!
    std::array<int, 4> v1_used = {-1, -1, -1, -1}; // V1 indices used by this decomposition
    int n_v1_used = 0;
    // For partial decompositions (50b/60b): T = prod ± c ± rem (or T = prod ± rem)
    u64 partial_a = 0, partial_b = 0, partial_rem = 0;
    bool partial_sub = false;
    bool has_partial = false;

    inline void add_v1(int idx) {
        if (idx < 0) return;
        for (int i = 0; i < n_v1_used; ++i) if (v1_used[i] == idx) return;
        if (n_v1_used < 4) v1_used[n_v1_used++] = idx;
    }
};

// Build exact PlanStep sequence from a high-level bilinear/additive recipe with deduplication
// of V1 indices!
inline MitmDecomp make_exact_1(const V1Table &vt, int v1_idx) {
    MitmDecomp d;
    const auto &e = vt.items[v1_idx];
    d.is_exact = true;
    d.exact_ops = 1;
    d.est_ops = 1.0;
    d.steps = {{e.op, e.p1, e.p2, e.val}};
    d.add_v1(v1_idx);
    return d;
}

// Helper to emit a list of V1 nodes (deduplicated) inside a PlanStep vector
struct StepBuilder {
    std::vector<PlanStep> steps;
    std::array<int, 4> v1_idx_arr = {-1, -1, -1, -1};
    std::array<int, 4> v1_ref_arr = {0, 0, 0, 0};
    int n_v1 = 0;

    int emit_v1(const V1Table &vt, int v1i) {
        for (int i = 0; i < n_v1; ++i) if (v1_idx_arr[i] == v1i) return v1_ref_arr[i];
        const auto &e = vt.items[v1i];
        int ref = -1 - (int)steps.size();
        steps.push_back({e.op, e.p1, e.p2, e.val});
        if (n_v1 < 4) {
            v1_idx_arr[n_v1] = v1i;
            v1_ref_arr[n_v1] = ref;
            n_v1++;
        }
        return ref;
    }

    int emit_op(char op, int a, int b, u64 val) {
        int ref = -1 - (int)steps.size();
        steps.push_back({op, a, b, val});
        return ref;
    }

    MitmDecomp finish() const {
        MitmDecomp d;
        d.is_exact = true;
        d.exact_ops = (int)steps.size();
        d.est_ops = (double)steps.size();
        d.steps = steps;
        for (int i = 0; i < n_v1; ++i) d.add_v1(v1_idx_arr[i]);
        return d;
    }
};

// Find BOTH exact closures (costs 1..6, including V2=(x±y) meet-in-the-middle!)
// AND top-K lowest-est-ops decompositions for joint multi-target voting!
inline std::vector<MitmDecomp> find_mitm_decomps(
    const Puzzle &puz,
    const V1Table &vt,
    u64 T,
    int max_v1_mid_scan = 260,
    int keep_top = 12,
    bool collect_multi = true
) {
    std::vector<MitmDecomp> out;
    if (vt.w_val_to_dag.contains(T)) {
        MitmDecomp d;
        d.is_exact = true; d.exact_ops = 0; d.est_ops = 0.0;
        out.push_back(d);
        return out;
    }

    int nw = (int)vt.w_sorted.size();
    int nV1 = (int)vt.items.size();
    int best_exact = 99;
    auto push_cand = [&](MitmDecomp &&d) {
        if (d.is_exact && d.exact_ops < best_exact) best_exact = d.exact_ops;
        out.push_back(std::move(d));
    };

    // --- Cost 1: T in V1 ---
    {
        int k = vt.val_to_idx.find_idx(T);
        if (k >= 0) {
            push_cand(make_exact_1(vt, k));
            return out;
        }
    }

    // --- Cost 2: T = x op y (x in V1, y in W) ---
    for (int i = 0; i < nw; ++i) {
        u64 y = vt.w_sorted[i].first;
        int iy = vt.w_sorted[i].second;
        u64 ty;
        if (T > y) {
            int k = vt.val_to_idx.find_idx(T - y);
            if (k >= 0) {
                StepBuilder sb;
                int rx = sb.emit_v1(vt, k);
                sb.emit_op('+', rx, iy, T);
                push_cand(sb.finish());
                if (!collect_multi) return out;
            }
        }
        if (safe_add(T, y, puz.limit, ty)) {
            int k = vt.val_to_idx.find_idx(ty);
            if (k >= 0) {
                StepBuilder sb;
                int rx = sb.emit_v1(vt, k);
                sb.emit_op('-', rx, iy, T);
                push_cand(sb.finish());
                if (!collect_multi) return out;
            }
        }
        if (y > T) {
            int k = vt.val_to_idx.find_idx(y - T);
            if (k >= 0) {
                StepBuilder sb;
                int rx = sb.emit_v1(vt, k);
                sb.emit_op('-', iy, rx, T);
                push_cand(sb.finish());
                if (!collect_multi) return out;
            }
        }
        if (y > 1 && T % y == 0) {
            int k = vt.val_to_idx.find_idx(T / y);
            if (k >= 0) {
                StepBuilder sb;
                int rx = sb.emit_v1(vt, k);
                sb.emit_op('*', rx, iy, T);
                push_cand(sb.finish());
                if (!collect_multi) return out;
            }
        }
        if (y > 1 && safe_mul(T, y, puz.limit, ty)) {
            int k = vt.val_to_idx.find_idx(ty);
            if (k >= 0) {
                StepBuilder sb;
                int rx = sb.emit_v1(vt, k);
                sb.emit_op('/', rx, iy, T);
                push_cand(sb.finish());
                if (!collect_multi) return out;
            }
        }
    }
    if (best_exact <= 2) return out;

    // --- Cost 3a: T = x op y (x, y in V1) ---
    for (int i = 0; i < nV1; ++i) {
        u64 x = vt.items[i].val;
        if (T > x) {
            int k = vt.val_to_idx.find_idx(T - x);
            if (k >= i) {
                StepBuilder sb;
                int r1 = sb.emit_v1(vt, i);
                int r2 = sb.emit_v1(vt, k);
                sb.emit_op('+', r1, r2, T);
                push_cand(sb.finish());
                if (!collect_multi && best_exact <= 3) return out;
            }
        }
        if (x > T) {
            int k = vt.val_to_idx.find_idx(x - T);
            if (k >= 0) {
                StepBuilder sb;
                int r1 = sb.emit_v1(vt, i);
                int r2 = sb.emit_v1(vt, k);
                sb.emit_op('-', r1, r2, T);
                push_cand(sb.finish());
                if (!collect_multi && best_exact <= 3) return out;
            }
        }
        if (x > 1 && T % x == 0) {
            u64 y = T / x;
            if (y >= x) {
                int k = vt.val_to_idx.find_idx(y);
                if (k >= 0) {
                    StepBuilder sb;
                    int r1 = sb.emit_v1(vt, i);
                    int r2 = sb.emit_v1(vt, k);
                    sb.emit_op('*', r1, r2, T);
                    push_cand(sb.finish());
                    if (!collect_multi && best_exact <= 3) return out;
                }
            }
        }
    }

    // --- Cost 3b: T = a * b ± c with a, c in W, b in V1 ---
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
                    StepBuilder sb;
                    int rb = sb.emit_v1(vt, k);
                    int rp = sb.emit_op('*', ia, rb, T - c);
                    sb.emit_op('+', rp, ic, T);
                    push_cand(sb.finish());
                }
            }
            u64 tc;
            if (safe_add(T, c, puz.limit, tc) && tc % a == 0) {
                int k = vt.val_to_idx.find_idx(tc / a);
                if (k >= 0) {
                    StepBuilder sb;
                    int rb = sb.emit_v1(vt, k);
                    int rp = sb.emit_op('*', ia, rb, tc);
                    sb.emit_op('-', rp, ic, T);
                    push_cand(sb.finish());
                }
            }
            if (c > T && (c - T) % a == 0) {
                int k = vt.val_to_idx.find_idx((c - T) / a);
                if (k >= 0) {
                    StepBuilder sb;
                    int rb = sb.emit_v1(vt, k);
                    int rp = sb.emit_op('*', ia, rb, c - T);
                    sb.emit_op('-', ic, rp, T);
                    push_cand(sb.finish());
                }
            }
        }
    }
    if (best_exact <= 3 && (!collect_multi || (int)out.size() >= 6)) return out;

    // --- Meet-in-the-Middle Bilinear Engine: T = a * b ± c (± d) ---
    // Helper to evaluate a candidate product p = a * b (with a_cost, b_cost already computed)
    // and check exact closure (r in W, r in V1, or r = c ± d with c in V1, d in W!)
    // plus record strong partial decompositions!
    double best_partial_est = (best_exact < 99) ? (best_exact + 0.5) : 999.0;
    u64 max_v1_val = vt.items.empty() ? 0 : vt.items.back().val;
    // Cap for remainder in Scan 2 (only check V2 exact/near hits where r is meaningfully small!)
    u64 rem_cap_near = std::max<u64>(T >> 10, std::min<u64>(T / 4, max_v1_val));

    auto eval_product = [&](
        u64 a, int a_is_v1, int a_ref_id,
        u64 b, int b_mode, // 0: W (dag idx in b_x), 1: V1 (v1 idx in b_x), 2: V2 (x in V1=b_x, y in W=b_y, op=b_op)
        int b_x, int b_y, char b_op,
        int base_ab_ops,
        bool allow_near
    ) {
        u64 p;
        if (!safe_mul(a, b, puz.limit, p)) return;
        if (p == T) {
            if (base_ab_ops + 1 <= best_exact + 1) {
                StepBuilder sb;
                int ra = a_is_v1 ? sb.emit_v1(vt, a_ref_id) : a_ref_id;
                int rb;
                if (b_mode == 0) rb = b_x;
                else if (b_mode == 1) rb = sb.emit_v1(vt, b_x);
                else {
                    int rx = sb.emit_v1(vt, b_x);
                    rb = (b_op == 'R') ? sb.emit_op('-', b_y, rx, b) : sb.emit_op(b_op, rx, b_y, b);
                }
                sb.emit_op('*', ra, rb, p);
                push_cand(sb.finish());
            }
            return;
        }
        u64 r = (p > T) ? (p - T) : (T - p);
        if (r > max_v1_val && !allow_near) return;
        char sop = (p > T) ? '-' : '+';

        // Check r in W! (exact closure: base_ab_ops + 2 ops)
        if (r <= vt.w_sorted.back().first) {
            int rw = vt.w_val_to_dag.find_idx(r);
            if (rw >= 0) {
                if (base_ab_ops + 2 <= best_exact + 1) {
                    StepBuilder sb;
                    int ra = a_is_v1 ? sb.emit_v1(vt, a_ref_id) : a_ref_id;
                    int rb;
                    if (b_mode == 0) rb = b_x;
                    else if (b_mode == 1) rb = sb.emit_v1(vt, b_x);
                    else {
                        int rx = sb.emit_v1(vt, b_x);
                        rb = (b_op == 'R') ? sb.emit_op('-', b_y, rx, b) : sb.emit_op(b_op, rx, b_y, b);
                    }
                    int rp = sb.emit_op('*', ra, rb, p);
                    sb.emit_op(sop, rp, rw, T);
                    push_cand(sb.finish());
                }
                return;
            }
        }

        // Check r in V1! (exact closure: base_ab_ops + 3 ops)
        if (r <= max_v1_val) {
            int rv1 = vt.val_to_idx.find_idx(r);
            if (rv1 >= 0) {
                if (base_ab_ops + 3 <= best_exact + 1) {
                    StepBuilder sb;
                    int ra = a_is_v1 ? sb.emit_v1(vt, a_ref_id) : a_ref_id;
                    int rb;
                    if (b_mode == 0) rb = b_x;
                    else if (b_mode == 1) rb = sb.emit_v1(vt, b_x);
                    else {
                        int rx = sb.emit_v1(vt, b_x);
                        rb = (b_op == 'R') ? sb.emit_op('-', b_y, rx, b) : sb.emit_op(b_op, rx, b_y, b);
                    }
                    int rc = sb.emit_v1(vt, rv1);
                    int rp = sb.emit_op('*', ra, rb, p);
                    sb.emit_op(sop, rp, rc, T);
                    push_cand(sb.finish());
                }
                return;
            }
        }

        if (!allow_near) return;
        if (best_exact <= 4 && !collect_multi) return;
        if (r > rem_cap_near) return;

        // Check 1-op-removed remainder: c = nearest V1 to r!
        auto [d1, c_v1] = vt.nearest_v1(r);
        u64 d0 = vt.nearest_w_dist(r);
        if (c_v1 >= 0 && d1 > 0 && base_ab_ops + 4 <= std::min(7, best_exact + 1)) {
            int dw = vt.w_val_to_dag.find_idx(d1);
            if (dw >= 0) {
                u64 cv = vt.items[c_v1].val;
                u64 mid = 0;
                char op1 = sop, op2 = '+';
                bool ok_mid = false;
                if (p > T) {
                    if (p > cv) {
                        mid = p - cv; op1 = '-'; op2 = (r > cv) ? '-' : '+';
                        ok_mid = (mid > 0 && mid <= puz.limit && (op2 == '+' ? (mid + d1 == T) : (mid > d1 && mid - d1 == T)));
                    }
                } else {
                    if (safe_add(p, cv, puz.limit, mid)) {
                        op1 = '+'; op2 = (r > cv) ? '+' : '-';
                        ok_mid = (mid > 0 && mid <= puz.limit && (op2 == '+' ? (mid + d1 == T) : (mid > d1 && mid - d1 == T)));
                    }
                }
                if (ok_mid) {
                    StepBuilder sb;
                    int ra = a_is_v1 ? sb.emit_v1(vt, a_ref_id) : a_ref_id;
                    int rb;
                    if (b_mode == 0) rb = b_x;
                    else if (b_mode == 1) rb = sb.emit_v1(vt, b_x);
                    else {
                        int rx = sb.emit_v1(vt, b_x);
                        rb = (b_op == 'R') ? sb.emit_op('-', b_y, rx, b) : sb.emit_op(b_op, rx, b_y, b);
                    }
                    int rc = sb.emit_v1(vt, c_v1);
                    int rp = sb.emit_op('*', ra, rb, p);
                    int rm = sb.emit_op(op1, rp, rc, mid);
                    sb.emit_op(op2, rm, dw, T);
                    push_cand(sb.finish());
                    return;
                }
            }
        }

        if (best_exact > 5 && collect_multi) {
            double rem_est = std::min(
                2.0 + log2p1(d0) / 7.2,
                (c_v1 >= 0) ? (3.0 + log2p1(d1) / 7.2) : 999.0
            );
            double tot = base_ab_ops + 1.0 + rem_est;
            if (tot < best_partial_est + 1.2) {
                if (tot < best_partial_est) best_partial_est = tot;
                MitmDecomp md;
                md.is_exact = false;
                md.est_ops = tot;
                if (a_is_v1) md.add_v1(a_ref_id);
                if (b_mode == 1 || b_mode == 2) md.add_v1(b_x);
                if (c_v1 >= 0 && 3.0 + log2p1(d1) / 7.2 < 2.0 + log2p1(d0) / 7.2) md.add_v1(c_v1);
                md.partial_a = a;
                md.partial_b = b;
                md.partial_rem = r;
                md.partial_sub = (p > T);
                md.has_partial = (b_mode <= 1);
                out.push_back(std::move(md));
            }
        }
    };

    // --- Scan 1: a in W, b in V1 (cost 3-4) AND b = x ± y in V2 (cost 4-5) ---
    for (int i = 0; i < nw; ++i) {
        u64 a = vt.w_sorted[i].first;
        int ia = vt.w_sorted[i].second;
        if (a <= 1 || a > T) continue;
        u64 q = (T + a / 2) / a;
        if (q < 2) continue;
        u64 max_b_err = rem_cap_near / a + 2;

        // (1a) b in V1 around q
        {
            int pos = vt.lower_bound_v1(q);
            int lo = std::max(0, pos - 4), hi = std::min(nV1, pos + 4);
            for (int bi = lo; bi < hi; ++bi) {
                eval_product(a, 0, ia, vt.items[bi].val, 1, bi, -1, 0, 1, true);
            }
        }

        // (1b) b = x ± y in V2 around q (for ALL y in W!)
        if (best_exact >= 4) {
            for (int j = 0; j < nw; ++j) {
                u64 y = vt.w_sorted[j].first;
                int iy = vt.w_sorted[j].second;
                if (q > y) {
                    u64 target_x = q - y;
                    int pos = vt.lower_bound_v1(target_x);
                    for (int xi = std::max(0, pos - 1); xi < std::min(nV1, pos + 1); ++xi) {
                        u64 xv = vt.items[xi].val;
                        u64 b;
                        if (safe_add(xv, y, puz.limit, b)) {
                            u64 berr = (b > q) ? (b - q) : (q - b);
                            if (berr <= max_b_err)
                                eval_product(a, 0, ia, b, 2, xi, iy, '+', 2, berr <= 2);
                        }
                    }
                }
                u64 qpy;
                if (safe_add(q, y, puz.limit, qpy)) {
                    int pos = vt.lower_bound_v1(qpy);
                    for (int xi = std::max(0, pos - 1); xi < std::min(nV1, pos + 1); ++xi) {
                        u64 xv = vt.items[xi].val;
                        if (xv > y) {
                            u64 b = xv - y;
                            u64 berr = (b > q) ? (b - q) : (q - b);
                            if (berr <= max_b_err)
                                eval_product(a, 0, ia, b, 2, xi, iy, '-', 2, berr <= 2);
                        }
                    }
                }
                if (y > q) {
                    u64 target_x = y - q;
                    int pos = vt.lower_bound_v1(target_x);
                    for (int xi = std::max(0, pos - 1); xi < std::min(nV1, pos + 1); ++xi) {
                        u64 xv = vt.items[xi].val;
                        if (y > xv) {
                            u64 b = y - xv;
                            u64 berr = (b > q) ? (b - q) : (q - b);
                            if (berr <= max_b_err)
                                eval_product(a, 0, ia, b, 2, xi, iy, 'R', 2, berr <= 2);
                        }
                    }
                }
            }
        }
    }

    if (best_exact <= 4 && (!collect_multi || (int)out.size() >= keep_top)) {
        // Already have cheap <= 4 exact closures!
    } else {
        // --- Scan 2: a in V1_mid, b in V1 (cost 4-5) AND capped b = x ± y in V2 (cost 5-6) ---
        double tb = log2p1(T);
        u64 lo_a = (u64)std::pow(2.0, std::max(1.0, tb * 0.34));
        u64 hi_a = (u64)std::pow(2.0, std::min(tb - 1.0, tb * 0.56));
        int ia_lo = vt.lower_bound_v1(lo_a);
        int ia_hi = vt.lower_bound_v1(hi_a);
        int span = ia_hi - ia_lo;
        int stride = (span > max_v1_mid_scan) ? ((span + max_v1_mid_scan - 1) / max_v1_mid_scan) : 1;
        // For Scan 2b (V2 inner loop), sample at most 56 a-values so each call takes <0.3 ms!
        int v2_cap = std::min(max_v1_mid_scan, 56);
        int v2_every = std::max(1, (max_v1_mid_scan + v2_cap - 1) / v2_cap);
        int scan_step = 0;

        for (int ai = ia_lo; ai < ia_hi; ai += stride, ++scan_step) {
            u64 a = vt.items[ai].val;
            if (a <= 1 || a >= T) continue;
            u64 q = (T + a / 2) / a;
            if (q < 2) continue;
            u64 max_b_err_exact = max_v1_val / a + 1;

            // (2a) b in V1 around q (fast: O(log |V1|) per a!)
            {
                int pos = vt.lower_bound_v1(q);
                int lo = std::max(0, pos - 2), hi = std::min(nV1, pos + 2);
                for (int bi = lo; bi < hi; ++bi) {
                    eval_product(a, 1, ai, vt.items[bi].val, 1, bi, -1, 0, (ai == bi) ? 1 : 2, true);
                }
            }
            // (2b) b = x ± y in V2 around q — STRICTLY exact r in W U V1 only, capped at 56 a's!
            if (best_exact >= 5 && (scan_step % v2_every == 0)) {
                for (int j = 0; j < nw; ++j) {
                    u64 y = vt.w_sorted[j].first;
                    int iy = vt.w_sorted[j].second;
                    if (q > y) {
                        int pos = vt.lower_bound_v1(q - y);
                        if (pos < nV1) {
                            u64 b;
                            if (safe_add(vt.items[pos].val, y, puz.limit, b)) {
                                u64 berr = (b > q) ? (b - q) : (q - b);
                                if (berr <= max_b_err_exact)
                                    eval_product(a, 1, ai, b, 2, pos, iy, '+', (pos == ai) ? 2 : 3, false);
                            }
                        }
                        if (pos > 0) {
                            u64 b;
                            if (safe_add(vt.items[pos - 1].val, y, puz.limit, b)) {
                                u64 berr = (b > q) ? (b - q) : (q - b);
                                if (berr <= max_b_err_exact)
                                    eval_product(a, 1, ai, b, 2, pos - 1, iy, '+', (pos - 1 == ai) ? 2 : 3, false);
                            }
                        }
                    }
                    u64 qpy;
                    if (safe_add(q, y, puz.limit, qpy)) {
                        int pos = vt.lower_bound_v1(qpy);
                        if (pos < nV1 && vt.items[pos].val > y) {
                            u64 b = vt.items[pos].val - y;
                            u64 berr = (b > q) ? (b - q) : (q - b);
                            if (berr <= max_b_err_exact)
                                eval_product(a, 1, ai, b, 2, pos, iy, '-', (pos == ai) ? 2 : 3, false);
                        }
                        if (pos > 0 && vt.items[pos - 1].val > y) {
                            u64 b = vt.items[pos - 1].val - y;
                            u64 berr = (b > q) ? (b - q) : (q - b);
                            if (berr <= max_b_err_exact)
                                eval_product(a, 1, ai, b, 2, pos - 1, iy, '-', (pos - 1 == ai) ? 2 : 3, false);
                        }
                    }
                }
            }
        }
    }

    // Sort and keep top candidates (exact first by ops, then lowest est_ops)
    std::sort(out.begin(), out.end(), [](const MitmDecomp &x, const MitmDecomp &y) {
        if (x.is_exact != y.is_exact) return x.is_exact > y.is_exact;
        if (x.is_exact) return x.exact_ops < y.exact_ops;
        return x.est_ops < y.est_ops;
    });
    if ((int)out.size() > keep_top) out.resize(keep_top);
    return out;
}

// ============================================================================
// Common DAG helpers
// ============================================================================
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

inline std::vector<int> apply_plan(std::vector<DagNode> &dag, std::unordered_map<u64, int> &val2idx, const std::vector<PlanStep> &steps, u64 limit) {
    std::vector<int> created;
    created.reserve(steps.size());
    for (const auto &st : steps) {
        int p1 = (st.a >= 0) ? st.a : created[-1 - st.a];
        int p2 = (st.b >= 0) ? st.b : created[-1 - st.b];
        int nid = dag_add_node(dag, val2idx, st.op, p1, p2, limit);
        created.push_back(nid);
    }
    return created;
}

inline int emit_via_binary(std::vector<DagNode> &dag, std::unordered_map<u64, int> &val2idx, u64 x, u64 limit) {
    auto it = val2idx.find(x);
    if (it != val2idx.end()) return it->second;
    if (x == 1) return val2idx[1];
    if (x % 2 == 0) {
        int h = emit_via_binary(dag, val2idx, x / 2, limit);
        return dag_add_node(dag, val2idx, '+', h, h, limit);
    } else {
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

inline void init_dag_with_12(const Puzzle &puz, std::vector<DagNode> &dag, std::unordered_map<u64, int> &val2idx) {
    dag.clear();
    val2idx.clear();
    for (u64 v : puz.starts) {
        int id = (int)dag.size();
        dag.push_back({v, 'S', -1, -1});
        if (!val2idx.count(v)) val2idx[v] = id;
    }
    if (!val2idx.count(1)) dag_add_node(dag, val2idx, '/', 0, 0, puz.limit);
    if (!val2idx.count(2)) dag_add_node(dag, val2idx, '+', val2idx[1], val2idx[1], puz.limit);
}

// Target-guided scale bootstrap (identical for C2 matched control and J1/J3!)
// Builds a clean ~12-20 op multi-scale seed pool spanning small + B/2 (and B/3, B/2 at 60b)
// with ZERO linear walks!
inline void bootstrap_multiscale_pool(
    const Puzzle &puz,
    std::vector<DagNode> &dag,
    std::unordered_map<u64, int> &val2idx,
    std::vector<int> &W
) {
    double Lbits = std::log2((double)puz.limit);
    // Step A: Small building blocks (4-6 ops)
    int i1 = val2idx[1], i2 = val2idx[2];
    int i3 = dag_add_node(dag, val2idx, '+', i2, i1, puz.limit);
    int i4 = dag_add_node(dag, val2idx, '+', i2, i2, puz.limit);
    int i7 = dag_add_node(dag, val2idx, '+', i4, i3, puz.limit);
    int i16 = dag_add_node(dag, val2idx, '*', i4, i4, puz.limit);
    int i23 = dag_add_node(dag, val2idx, '+', i16, i7, puz.limit);
    (void)i23;
    W.clear();
    for (int i = 0; i < (int)dag.size(); ++i) W.push_back(i);

    // Target mid-bands to populate:
    // 40b: ~16-21b (6 seeds)
    // 50b: ~16-18b (3 seeds) + ~23-27b (5 seeds)
    // 60b: ~16-20b (3 seeds) + ~25-28b (4 seeds) + ~30-34b (4 seeds)
    std::vector<double> desired_bits;
    if (Lbits < 45.0) {
        desired_bits = {13.0, 17.5, 19.0, 19.5, 20.0, 20.5, 18.5, 19.8};
    } else if (Lbits < 55.0) {
        desired_bits = {15.0, 18.0, 22.0, 24.5, 25.0, 25.5, 26.0, 23.5, 24.8, 26.5};
    } else {
        desired_bits = {15.0, 19.5, 24.0, 26.5, 27.5, 29.5, 31.0, 32.0, 32.8, 25.8, 30.5, 33.2};
    }

    V1Table vt;
    for (double goal_b : desired_bits) {
        vt.build(dag, W, puz.limit);
        // Pick V1 value closest to goal_b (and well-separated from existing W values!)
        int best_vi = -1;
        double best_sc = 1e18;
        for (int vi = 0; vi < (int)vt.items.size(); ++vi) {
            u64 v = vt.items[vi].val;
            double vb = log2p1(v);
            double err = std::abs(vb - goal_b);
            // Penalize if too close (within 0.1%) to an existing W value
            u64 nd = vt.nearest_w_dist(v);
            double sep_pen = (nd * 1000ULL < v) ? 5.0 : 0.0;
            // Slight bonus for exact target quotient proximity
            double q_bon = 0.0;
            if (std::abs(vb - Lbits * 0.5) < 3.0) {
                for (u64 t : puz.targets) {
                    u64 rem = t % v;
                    rem = std::min(rem, v - rem);
                    if (log2p1(rem) < vb - 5.0) q_bon += 0.15;
                }
            }
            double sc = err + sep_pen - q_bon;
            if (sc < best_sc) { best_sc = sc; best_vi = vi; }
        }
        if (best_vi >= 0 && best_sc < 12.0) {
            const auto &e = vt.items[best_vi];
            int nid = dag_add_node(dag, val2idx, e.op, e.p1, e.p2, puz.limit);
            W.push_back(nid);
        }
    }
}

// ============================================================================
// CONTROL C1: Smooth-Residual + Register Continuation (unchanged, verified clean!)
// ============================================================================
inline ScheduleResult run_C1_smooth_cont(const Puzzle &puz, int K0 = 24, uint64_t seed = 1) {
    std::vector<DagNode> dag;
    std::unordered_map<u64, int> val2idx;
    init_dag_with_12(puz, dag, val2idx);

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
    int i64 = dag_add_node(dag, val2idx, '*', i8, i8, puz.limit);
    int i256 = dag_add_node(dag, val2idx, '*', i16, i16, puz.limit);
    int i9 = dag_add_node(dag, val2idx, '*', i3, i3, puz.limit);
    int i25 = dag_add_node(dag, val2idx, '*', i5, i5, puz.limit);
    int i49 = dag_add_node(dag, val2idx, '*', i7, i7, puz.limit);
    int i125 = dag_add_node(dag, val2idx, '*', i25, i5, puz.limit);
    int i65536 = dag_add_node(dag, val2idx, '*', i256, i256, puz.limit);
    int i4096 = dag_add_node(dag, val2idx, '*', i64, i64, puz.limit);
    std::vector<int> core = {i1, i2, i3, i4, i5, i7, i8, i9, i11, i13, i16, i17, i19, i23, i25, i29, i31, i49, i64, i125, i256, i4096, i65536};
    u64 v2_32;
    if (safe_mul(65536ULL, 65536ULL, puz.limit, v2_32)) {
        core.push_back(dag_add_node(dag, val2idx, '*', i65536, i65536, puz.limit));
    }
    if (K0 >= 30) {
        int i32 = dag_add_node(dag, val2idx, '+', i16, i16, puz.limit);
        int i37 = dag_add_node(dag, val2idx, '+', i32, i5, puz.limit);
        int i41 = dag_add_node(dag, val2idx, '+', i32, i9, puz.limit);
        int i43 = dag_add_node(dag, val2idx, '+', i32, i11, puz.limit);
        int i47 = dag_add_node(dag, val2idx, '+', i31, i16, puz.limit);
        int i53 = dag_add_node(dag, val2idx, '+', i49, i4, puz.limit);
        core.insert(core.end(), {i32, i37, i41, i43, i47, i53});
    }
    if ((int)core.size() > K0) core.resize(K0);

    struct Prod { u64 val; int op_cnt; int a, b; char op; };
    std::vector<Prod> prods;
    FastU64Map pmap;
    pmap.reset(32768);
    for (int ci : core) {
        u64 v = dag[ci].val;
        if (pmap.insert_if_absent(v, (int)prods.size())) {
            prods.push_back({v, 0, ci, -1, 'C'});
        }
    }
    int n0 = (int)prods.size();
    for (int i = 0; i < n0; ++i) {
        for (int j = i; j < n0; ++j) {
            u64 a = prods[i].val, b = prods[j].val, out;
            if (safe_mul(a, b, puz.limit, out) && pmap.insert_if_absent(out, (int)prods.size()))
                prods.push_back({out, 1, i, j, '*'});
            if (safe_add(a, b, puz.limit, out) && pmap.insert_if_absent(out, (int)prods.size()))
                prods.push_back({out, 1, i, j, '+'});
            if (b > a && pmap.insert_if_absent(b - a, (int)prods.size()))
                prods.push_back({b - a, 1, j, i, '-'});
        }
    }
    int n1 = (int)prods.size();
    for (int i = n0; i < n1 && (int)prods.size() < 16000; ++i) {
        for (int j = 0; j < n0; ++j) {
            u64 out;
            if (prods[i].val > 1 && prods[j].val > 1 && safe_mul(prods[i].val, prods[j].val, puz.limit, out)) {
                if (pmap.insert_if_absent(out, (int)prods.size()))
                    prods.push_back({out, 2, i, j, '*'});
            }
        }
    }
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
        int L = std::max(0, lo - 30), R = std::min((int)porder.size(), lo + 30);
        for (int k = L; k < R; ++k) {
            int pi = porder[k];
            u64 v = prods[pi].val;
            u64 d = (v > x) ? (v - x) : (x - v);
            double sc = prods[pi].op_cnt + (d == 0 ? 0.0 : 1.0 + log2p1(d) / 6.5);
            if (sc < best_sc) { best_sc = sc; best_pi = pi; }
        }
        return best_pi;
    };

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

    auto solve_one_smooth = [&](auto &self, u64 x, std::unordered_map<u64, int> &local_map, int depth) -> int {
        auto it = local_map.find(x);
        if (it != local_map.end()) return it->second;
        int idxp = pmap.find_idx(x);
        if (idxp >= 0) return emit_prod_private(emit_prod_private, idxp, local_map);

        int best_mode = 0, best_p1 = find_nearest_smooth(x), best_p2 = -1;
        u64 v0 = prods[best_p1].val;
        u64 d0 = (v0 > x) ? (v0 - x) : (x - v0);
        double best_sc = prods[best_p1].op_cnt + (d0 == 0 ? 0.0 : 1.0 + log2p1(d0) / 6.5);

        if (x > 10000 && depth < 6) {
            u64 sq = (u64)std::sqrt((double)x);
            int lo = 0, hi = (int)porder.size();
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (prods[porder[mid]].val < std::max<u64>(2, sq / 8)) lo = mid + 1;
                else hi = mid;
            }
            int checked = 0;
            for (int k = lo; k < (int)porder.size() && checked < 400; ++k) {
                int pa = porder[k];
                u64 a = prods[pa].val;
                if (a > sq * 8 + 16) break;
                if (prods[pa].op_cnt > 2) continue;
                ++checked;
                u64 q = (x + a / 2) / a;
                if (q < 2) continue;
                int pb = find_nearest_smooth(q);
                u64 b = prods[pb].val, prod_v;
                if (!safe_mul(a, b, puz.limit, prod_v)) continue;
                u64 rem = (prod_v > x) ? (prod_v - x) : (x - prod_v);
                int ridx = pmap.find_idx(rem);
                double rem_est = (rem == 0) ? 0.0 : (ridx >= 0 ? (1.0 + prods[ridx].op_cnt) : (1.0 + log2p1(rem) / 6.5));
                double sc = prods[pa].op_cnt + prods[pb].op_cnt + 1.0 + rem_est;
                if (sc < best_sc) { best_sc = sc; best_mode = 1; best_p1 = pa; best_p2 = pb; }
            }
        }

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
                dag.push_back({x, (pv > x) ? '-' : '+', np, nr});
                local_map[x] = nid;
                return nid;
            }
        } else if (d0 < x) {
            int na = emit_prod_private(emit_prod_private, best_p1, local_map);
            if (v0 == x) return na;
            int nr = self(self, d0, local_map, depth + 1);
            int nid = (int)dag.size();
            dag.push_back({x, (v0 > x) ? '-' : '+', na, nr});
            local_map[x] = nid;
            return nid;
        }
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

    std::vector<u64> sorted_t = puz.targets;
    std::sort(sorted_t.begin(), sorted_t.end());
    for (u64 t : sorted_t) {
        std::unordered_map<u64, int> local_map;
        for (int ci : core) local_map[dag[ci].val] = ci;
        solve_one_smooth(solve_one_smooth, t, local_map, 0);
    }

    // Prune unused core nodes ONLY (preserving strict continuation, no cross-target dedup)
    std::vector<bool> keep(dag.size(), false);
    int s = (int)puz.starts.size();
    for (int i = 0; i < s; ++i) keep[i] = true;
    std::unordered_set<u64> tset(puz.targets.begin(), puz.targets.end()), hit;
    std::vector<int> st;
    for (int i = 0; i < (int)dag.size(); ++i) {
        if (tset.count(dag[i].val) && hit.insert(dag[i].val).second) {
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
// Target-Difference & Ratio Arborescence
// ============================================================================
struct TargetEdge {
    int parent = -1;
    int child = -1;
    char kind = 'D'; // 'D': T_child = T_parent ± delta; 'M': T_child = q * T_parent ± delta
    u64 delta = 0;
    u64 q = 1;
    bool sub = false;
    double bits_saved = 0.0;
};

inline std::vector<TargetEdge> build_target_relation_forest(const Puzzle &puz, double diff_thresh = 8.5) {
    int m = (int)puz.targets.size();
    std::vector<TargetEdge> cands;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            if (i == j) continue;
            u64 ti = puz.targets[i], tj = puz.targets[j];
            u64 d = (ti > tj) ? (ti - tj) : (tj - ti);
            double save = log2p1(tj) - log2p1(d);
            if (save >= diff_thresh && (ti < tj || save >= diff_thresh + 0.5)) {
                cands.push_back({i, j, 'D', d, 1, ti > tj, save});
            }
            if (ti < tj / 2) {
                u64 q = (tj + ti / 2) / ti;
                u64 p;
                if (q >= 2 && safe_mul(q, ti, puz.limit, p)) {
                    u64 r = (p > tj) ? (p - tj) : (tj - p);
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
    std::sort(cands.begin(), cands.end(), [](const TargetEdge &a, const TargetEdge &b) {
        return a.bits_saved > b.bits_saved;
    });
    std::vector<int> par(m, -1);
    std::vector<TargetEdge> chosen;
    auto creates_cycle = [&](int u, int v) {
        int cur = u;
        while (cur != -1) { if (cur == v) return true; cur = par[cur]; }
        return false;
    };
    for (const auto &e : cands) {
        if (par[e.child] != -1 || creates_cycle(e.parent, e.child)) continue;
        par[e.child] = e.parent;
        chosen.push_back(e);
    }
    return chosen;
}

// ============================================================================
// UNIFIED ENGINE FOR:
//   - C2_per_target (joint_mode = false: strictly single-target myopic MITM!)
//   - J1_jimps      (joint_mode = true, use_diff_forest = false: PURE JIMPS!)
//   - J3_jimps_diff (joint_mode = true, use_diff_forest = true: JIMPS + Diff/Ratio!)
//   - F1_frontier_resynth (prefix_dag != nullptr!)
// ============================================================================
struct JimpsConfig {
    bool joint_mode = true;         // false => C2 matched control!
    bool use_diff_forest = false;
    double diff_thresh = 8.5;
    int W_cap = 44;
    int max_v1_mid_scan = 260;
    int keep_top = 12;
    int min_shared_targets_for_vote = 2; // require >= 2 distinct targets to emit a shared pool node!
    int max_votes_in_row = 5;
    double share_lambda = 0.45;     // reward closure whose V1 intermediates help other targets
    uint64_t seed = 1;
};

struct JimpsTelemetry {
    int exact_closures_by_cost[9] = {0};
    int joint_pool_votes = 0;
    int multi_target_votes = 0;
    int partial_splits = 0;
    int diff_edges = 0;
    double mean_targets_per_vote = 0.0;
};

struct AssemblyEdge {
    u64 goal_val;
    u64 a_val, b_val, r_val; // goal = a*b ± r (or a ± r if is_add_only)
    bool sub;
    bool is_add_only;
    bool done = false;
};

// Core wave-capable JIMPS runner operating in-place on (dag, val2idx, W) for a specified goal/assembly batch!
inline void run_jimps_batch_inplace(
    const Puzzle &puz,
    const JimpsConfig &cfg,
    std::vector<DagNode> &dag,
    std::unordered_map<u64, int> &val2idx,
    std::vector<int> &W,
    std::unordered_set<u64> &goal_set,
    std::vector<AssemblyEdge> &assemblies,
    JimpsTelemetry &tel,
    int max_loops = 400
) {
    double Lbits = std::log2((double)puz.limit);
    std::unordered_set<u64> target_set(puz.targets.begin(), puz.targets.end());
    std::unordered_set<u64> open_partial_res; // residuals whose high product p_k is already materialized!
    std::unordered_map<int, int> node_age;
    int cur_step = 0;
    for (int id : W) node_age[id] = 0;

    // Only protect tiny constants and reusable mid-tier operands (NOT frozen high partial-split products!)
    auto is_protected = [&](int id) {
        u64 v = dag[id].val;
        if (v <= 4) return true;
        if (log2p1(v) > Lbits * 0.72) return false; // never let high products clog W!
        for (const auto &ae : assemblies) {
            if (!ae.done && (ae.a_val == v || ae.b_val == v || ae.r_val == v)) return true;
        }
        return false;
    };

    auto add_to_W = [&](int nid, const std::vector<u64> &goals, bool allow_high = false) {
        u64 nv = dag[nid].val;
        if (!allow_high && log2p1(nv) > Lbits * 0.76 && !target_set.count(nv)) return; // keep W clean mid+small!
        for (int x : W) if (x == nid) { node_age[nid] = cur_step; return; }
        W.push_back(nid);
        node_age[nid] = cur_step;
        while ((int)W.size() > cfg.W_cap) {
            int best_ev = -1;
            double worst_u = 1e18;
            for (int i = 0; i < (int)W.size(); ++i) {
                int id = W[i];
                if (id == nid || is_protected(id)) continue;
                u64 v = dag[id].val;
                double vb = log2p1(v);
                double u = 0.0;
                if (target_set.count(v)) {
                    double min_d = 100.0;
                    for (u64 g : goals) {
                        u64 d = (v > g) ? (v - g) : (g - v);
                        min_d = std::min(min_d, log2p1(d));
                    }
                    u = (min_d < Lbits - 7.0) ? (8.0 + Lbits - min_d) : -20.0;
                } else if (vb > Lbits * 0.72) {
                    u = -15.0 + 0.05 * node_age[id];
                } else {
                    double dist_half = std::abs(vb - Lbits * 0.5);
                    double small_bon = (vb < Lbits * 0.32) ? 3.5 : 0.0;
                    u = 10.0 - 0.35 * dist_half + small_bon + 0.08 * node_age[id];
                }
                if (u < worst_u) { worst_u = u; best_ev = i; }
            }
            if (best_ev < 0) break;
            W.erase(W.begin() + best_ev);
        }
    };

    auto fire_assemblies = [&](const std::vector<u64> &goals) {
        bool prog = true;
        while (prog) {
            prog = false;
            for (auto &ae : assemblies) {
                if (ae.done) continue;
                if (val2idx.count(ae.goal_val)) {
                    ae.done = true;
                    open_partial_res.erase(ae.r_val);
                    continue;
                }
                auto ita = val2idx.find(ae.a_val);
                if (ita == val2idx.end()) continue;
                if (ae.is_add_only) {
                    auto itr = val2idx.find(ae.r_val);
                    if (itr == val2idx.end()) continue;
                    int nid = dag_add_node(dag, val2idx, ae.sub ? '-' : '+', ita->second, itr->second, puz.limit);
                    add_to_W(nid, goals);
                    open_partial_res.erase(ae.r_val);
                    ae.done = true;
                    prog = true;
                } else {
                    auto itb = val2idx.find(ae.b_val);
                    if (itb == val2idx.end()) continue;
                    if (ae.r_val > 0 && !val2idx.count(ae.r_val)) continue;
                    int np = dag_add_node(dag, val2idx, '*', ita->second, itb->second, puz.limit);
                    if (ae.r_val == 0) {
                        add_to_W(np, goals);
                        ae.done = true; prog = true;
                    } else {
                        int nid = dag_add_node(dag, val2idx, ae.sub ? '-' : '+', np, val2idx[ae.r_val], puz.limit);
                        add_to_W(nid, goals);
                        ae.done = true; prog = true;
                    }
                }
            }
        }
    };

    auto get_goals = [&]() {
        // Prune solved residuals from open_partial_res
        for (auto it = open_partial_res.begin(); it != open_partial_res.end(); ) {
            if (val2idx.count(*it)) it = open_partial_res.erase(it);
            else ++it;
        }
        std::vector<u64> g;
        // Register-hygiene gate: if >= 3 high partial-split products are waiting on residuals,
        // jointly close those open residuals FIRST so their high-product registers retire immediately!
        if (cfg.joint_mode && (int)open_partial_res.size() >= 3) {
            for (u64 v : open_partial_res) if (!val2idx.count(v)) g.push_back(v);
        }
        if (g.empty()) {
            for (u64 v : goal_set) if (!val2idx.count(v)) g.push_back(v);
        }
        std::sort(g.begin(), g.end());
        return g;
    };

    V1Table vt;
    int votes_in_row = 0;
    int total_helped_votes = 0;

    for (int iter = 0; iter < max_loops; ++iter) {
        cur_step = iter + 1;
        auto goals = get_goals();
        fire_assemblies(goals);
        goals = get_goals();
        if (goals.empty()) break;

        vt.build(dag, W, puz.limit);
        int nV1 = (int)vt.items.size();
        int nG = (int)goals.size();

        if (!cfg.joint_mode) {
            // MATCHED CONTROL C2: Strict per-target myopic MITM (single goal!)
            u64 T = goals[0];
            auto decomps = find_mitm_decomps(puz, vt, T, cfg.max_v1_mid_scan, 4, false);
            if (!decomps.empty() && decomps[0].is_exact) {
                auto created = apply_plan(dag, val2idx, decomps[0].steps, puz.limit);
                for (int id : created) add_to_W(id, goals);
                if (decomps[0].exact_ops <= 8) tel.exact_closures_by_cost[decomps[0].exact_ops]++;
                continue;
            }
            auto decomps_p = find_mitm_decomps(puz, vt, T, cfg.max_v1_mid_scan, 4, true);
            bool split_done = false;
            for (const auto &dm : decomps_p) {
                if (dm.has_partial && dm.partial_rem < T / 2 && dm.partial_rem > 0) {
                    int ia = vt.w_val_to_dag.find_idx(dm.partial_a);
                    if (ia < 0) {
                        int k = vt.val_to_idx.find_idx(dm.partial_a);
                        if (k >= 0) {
                            const auto &e = vt.items[k];
                            ia = dag_add_node(dag, val2idx, e.op, e.p1, e.p2, puz.limit);
                            add_to_W(ia, goals);
                        }
                    }
                    int ib = vt.w_val_to_dag.find_idx(dm.partial_b);
                    if (ib < 0) {
                        int k = vt.val_to_idx.find_idx(dm.partial_b);
                        if (k >= 0) {
                            const auto &e = vt.items[k];
                            ib = dag_add_node(dag, val2idx, e.op, e.p1, e.p2, puz.limit);
                            add_to_W(ib, goals);
                        }
                    }
                    if (ia >= 0 && ib >= 0) {
                        int ip = dag_add_node(dag, val2idx, '*', ia, ib, puz.limit);
                        goal_set.erase(T);
                        goal_set.insert(dm.partial_rem);
                        assemblies.push_back({T, dag[ip].val, 0, dm.partial_rem, dm.partial_sub, true, false});
                        tel.partial_splits++;
                        split_done = true;
                        break;
                    }
                }
            }
            if (!split_done) {
                u64 sq = (u64)std::sqrt((double)T);
                int pos = vt.lower_bound_w(sq);
                int wi = std::min(pos, (int)vt.w_sorted.size() - 1);
                if (wi > 0 && vt.w_sorted[wi].first > T / 2) wi = std::max(0, pos - 1);
                u64 a = vt.w_sorted[wi].first;
                u64 q = (a >= 2 && a < T) ? ((T + a / 2) / a) : 0;
                u64 p;
                if (q >= 2 && q < T / 2 && safe_mul(a, q, puz.limit, p)) {
                    u64 r = (p > T) ? (p - T) : (T - p);
                    goal_set.erase(T);
                    if (!val2idx.count(q)) goal_set.insert(q);
                    if (r > 0 && !val2idx.count(r)) goal_set.insert(r);
                    assemblies.push_back({T, a, q, r, p > T, false, false});
                    tel.partial_splits++;
                } else {
                    int nid = emit_via_binary(dag, val2idx, T, puz.limit);
                    add_to_W(nid, goals);
                }
            }
            continue;
        }

        // ==================================================================
        // JOINT INVERSE MITM SHARED-POOL SYNTHESIS (JIMPS!)
        // ==================================================================
        std::vector<std::vector<MitmDecomp>> all_decomps(nG);
        std::vector<double> v1_vote_score(nV1, 0.0);
        std::vector<int> v1_targets_helped(nV1, 0);
        std::vector<int> v1_exact_targets(nV1, 0);

        int global_min_exact = 99;
        for (int gi = 0; gi < nG; ++gi) {
            all_decomps[gi] = find_mitm_decomps(puz, vt, goals[gi], cfg.max_v1_mid_scan, cfg.keep_top, true);
            if (!all_decomps[gi].empty() && all_decomps[gi][0].is_exact) {
                global_min_exact = std::min(global_min_exact, all_decomps[gi][0].exact_ops);
            }
        }

        // If no cheap <= 4 exact closure yet, run a slightly deeper exact scan on the top-6 closest goals!
        if (global_min_exact >= 5 && cfg.max_v1_mid_scan < 420) {
            std::vector<int> ord(nG);
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                double ea = all_decomps[a].empty() ? 999.0 : all_decomps[a][0].est_ops;
                double eb = all_decomps[b].empty() ? 999.0 : all_decomps[b][0].est_ops;
                return ea < eb;
            });
            int lim = std::min(nG, 6);
            for (int k = 0; k < lim; ++k) {
                int gi = ord[k];
                all_decomps[gi] = find_mitm_decomps(puz, vt, goals[gi], 420, cfg.keep_top, true);
                if (!all_decomps[gi].empty() && all_decomps[gi][0].is_exact) {
                    global_min_exact = std::min(global_min_exact, all_decomps[gi][0].exact_ops);
                }
            }
        }

        std::vector<double> g_v1_best(nV1, 0.0);
        std::vector<int> g_v1_exact(nV1, 0);
        std::vector<int> touched;
        touched.reserve(64);

        for (int gi = 0; gi < nG; ++gi) {
            if (all_decomps[gi].empty()) continue;
            double best_est = all_decomps[gi][0].est_ops;
            touched.clear();
            for (const auto &dm : all_decomps[gi]) {
                if (dm.est_ops > best_est + 1.5) continue;
                double w_sc = (dm.is_exact ? 2.5 : 1.0) / (1.0 + 0.7 * (dm.est_ops - best_est));
                for (int k = 0; k < dm.n_v1_used; ++k) {
                    int vi = dm.v1_used[k];
                    if (vi < 0 || vi >= nV1) continue;
                    if (g_v1_best[vi] == 0.0) touched.push_back(vi);
                    if (w_sc > g_v1_best[vi]) g_v1_best[vi] = w_sc;
                    if (dm.is_exact) g_v1_exact[vi] = 1;
                }
            }
            for (int vi : touched) {
                v1_vote_score[vi] += g_v1_best[vi];
                v1_targets_helped[vi] += 1;
                v1_exact_targets[vi] += g_v1_exact[vi];
                g_v1_best[vi] = 0.0;
                g_v1_exact[vi] = 0;
            }
        }

        // Decision 1: Immediate emit if ANY goal closes in <= 3 ops (picking highest-sharing one!)
        if (global_min_exact <= 3) {
            int best_gi = -1, best_di = -1;
            double best_sc = 1e18;
            for (int gi = 0; gi < nG; ++gi) {
                for (int di = 0; di < (int)all_decomps[gi].size(); ++di) {
                    const auto &dm = all_decomps[gi][di];
                    if (!dm.is_exact || dm.exact_ops > global_min_exact) break;
                    double shared_val = 0.0;
                    for (int k = 0; k < dm.n_v1_used; ++k) {
                        shared_val += std::max(0, v1_targets_helped[dm.v1_used[k]] - 1);
                    }
                    double sc = dm.exact_ops - cfg.share_lambda * shared_val;
                    if (sc < best_sc) { best_sc = sc; best_gi = gi; best_di = di; }
                }
            }
            if (best_gi >= 0) {
                const auto &dm = all_decomps[best_gi][best_di];
                auto created = apply_plan(dag, val2idx, dm.steps, puz.limit);
                for (int id : created) add_to_W(id, goals);
                if (dm.exact_ops <= 8) tel.exact_closures_by_cost[dm.exact_ops]++;
                votes_in_row = 0;
                continue;
            }
        }

        // Decision 2: Genuine multi-target exact shared pool hub w* in V1 (>= 2 distinct exact targets!)
        int best_vi = -1;
        double best_vscore = -1.0;
        for (int vi = 0; vi < nV1; ++vi) {
            if (v1_exact_targets[vi] >= cfg.min_shared_targets_for_vote) {
                double sc = 10.0 * v1_exact_targets[vi] + v1_vote_score[vi] + 1.5 * v1_targets_helped[vi];
                if (sc > best_vscore) { best_vscore = sc; best_vi = vi; }
            }
        }
        if (best_vi >= 0 && votes_in_row < cfg.max_votes_in_row) {
            const auto &ew = vt.items[best_vi];
            int nid = dag_add_node(dag, val2idx, ew.op, ew.p1, ew.p2, puz.limit);
            add_to_W(nid, goals);
            tel.joint_pool_votes++;
            tel.multi_target_votes++;
            total_helped_votes += v1_exact_targets[best_vi];
            votes_in_row++;
            continue;
        }

        // Decision 3: Globally best exact closure (cost 4..7) maximizing shared-intermediate value!
        if (global_min_exact <= 7) {
            int best_gi = -1, best_di = -1;
            double best_sc = 1e18;
            for (int gi = 0; gi < nG; ++gi) {
                for (int di = 0; di < (int)all_decomps[gi].size(); ++di) {
                    const auto &dm = all_decomps[gi][di];
                    if (!dm.is_exact || dm.exact_ops > global_min_exact + 1) break;
                    double shared_val = 0.0;
                    for (int k = 0; k < dm.n_v1_used; ++k) {
                        int vi = dm.v1_used[k];
                        shared_val += 1.5 * std::max(0, v1_exact_targets[vi] - 1)
                                    + 0.35 * std::max(0, v1_targets_helped[vi] - 1);
                    }
                    double sc = dm.exact_ops - cfg.share_lambda * shared_val;
                    if (sc < best_sc) { best_sc = sc; best_gi = gi; best_di = di; }
                }
            }
            if (best_gi >= 0) {
                const auto &dm = all_decomps[best_gi][best_di];
                auto created = apply_plan(dag, val2idx, dm.steps, puz.limit);
                for (int id : created) add_to_W(id, goals);
                if (dm.exact_ops <= 8) tel.exact_closures_by_cost[dm.exact_ops]++;
                votes_in_row = 0;
                continue;
            }
        }

        // Decision 4: Consensus partial multi-target vote (>= 4 distinct goals!)
        int best_pvi = -1;
        double best_pvsc = -1.0;
        if (votes_in_row < 2 && nG >= 6) {
            for (int vi = 0; vi < nV1; ++vi) {
                if (v1_targets_helped[vi] >= 4) {
                    double sc = v1_vote_score[vi] + 2.0 * v1_targets_helped[vi];
                    if (sc > best_pvsc) { best_pvsc = sc; best_pvi = vi; }
                }
            }
        }
        if (best_pvi >= 0) {
            const auto &ew = vt.items[best_pvi];
            int nid = dag_add_node(dag, val2idx, ew.op, ew.p1, ew.p2, puz.limit);
            add_to_W(nid, goals);
            tel.joint_pool_votes++;
            tel.multi_target_votes++;
            total_helped_votes += v1_targets_helped[best_pvi];
            votes_in_row++;
            continue;
        }

        // Decision 5: Globally best partial bilinear split T = a*b ± r across ALL active goals!
        // Notice: ip (the frozen high product) is NOT added to W, and partial_rem is tracked
        // in open_partial_res so at most 3 partial high products stay open simultaneously!
        int best_gi = -1, best_di = -1;
        double best_psc = 1e18;
        for (int gi = 0; gi < nG; ++gi) {
            for (int di = 0; di < (int)all_decomps[gi].size(); ++di) {
                const auto &dm = all_decomps[gi][di];
                if (!dm.has_partial || dm.partial_rem == 0 || dm.partial_rem >= goals[gi] / 2) continue;
                double shared_val = 0.0;
                for (int k = 0; k < dm.n_v1_used; ++k) shared_val += std::max(0, v1_targets_helped[dm.v1_used[k]] - 1);
                double sc = dm.est_ops - 0.5 * shared_val;
                if (sc < best_psc) { best_psc = sc; best_gi = gi; best_di = di; }
            }
        }
        if (best_gi >= 0) {
            const auto &dm = all_decomps[best_gi][best_di];
            u64 T = goals[best_gi];
            int ia = vt.w_val_to_dag.find_idx(dm.partial_a);
            if (ia < 0) {
                int k = vt.val_to_idx.find_idx(dm.partial_a);
                if (k >= 0) {
                    ia = dag_add_node(dag, val2idx, vt.items[k].op, vt.items[k].p1, vt.items[k].p2, puz.limit);
                    add_to_W(ia, goals);
                }
            }
            int ib = vt.w_val_to_dag.find_idx(dm.partial_b);
            if (ib < 0) {
                int k = vt.val_to_idx.find_idx(dm.partial_b);
                if (k >= 0) {
                    ib = dag_add_node(dag, val2idx, vt.items[k].op, vt.items[k].p1, vt.items[k].p2, puz.limit);
                    add_to_W(ib, goals);
                }
            }
            if (ia >= 0 && ib >= 0) {
                int ip = dag_add_node(dag, val2idx, '*', ia, ib, puz.limit);
                goal_set.erase(T);
                open_partial_res.erase(T);
                if (!val2idx.count(dm.partial_rem)) {
                    goal_set.insert(dm.partial_rem);
                    open_partial_res.insert(dm.partial_rem);
                }
                assemblies.push_back({T, dag[ip].val, 0, dm.partial_rem, dm.partial_sub, true, false});
                tel.partial_splits++;
                votes_in_row = 0;
                continue;
            }
        }

        // Clean fallback for any stubborn goal
        u64 T = goals[0];
        u64 sq = (u64)std::sqrt((double)T);
        int pos = vt.lower_bound_w(sq);
        int wi = std::min(pos, (int)vt.w_sorted.size() - 1);
        if (wi > 0 && vt.w_sorted[wi].first > T / 2) wi = std::max(0, pos - 1);
        u64 a = vt.w_sorted[wi].first;
        u64 q = (a >= 2 && a < T) ? ((T + a / 2) / a) : 0;
        u64 p;
        if (q >= 2 && q < T / 2 && safe_mul(a, q, puz.limit, p)) {
            u64 r = (p > T) ? (p - T) : (T - p);
            goal_set.erase(T);
            open_partial_res.erase(T);
            if (!val2idx.count(q)) goal_set.insert(q);
            if (r > 0 && !val2idx.count(r)) goal_set.insert(r);
            assemblies.push_back({T, a, q, r, p > T, false, false});
            tel.partial_splits++;
            votes_in_row = 0;
        } else {
            int nid = emit_via_binary(dag, val2idx, T, puz.limit);
            open_partial_res.erase(T);
            add_to_W(nid, goals);
            votes_in_row = 0;
        }
    }
    fire_assemblies({});
    if (tel.joint_pool_votes > 0) {
        tel.mean_targets_per_vote = (double)total_helped_votes / tel.joint_pool_votes;
    }
}

inline ScheduleResult run_jimps_engine(
    const Puzzle &puz,
    const JimpsConfig &cfg,
    JimpsTelemetry *tel_out = nullptr,
    const std::vector<DagNode> *prefix_dag = nullptr,
    const std::vector<int> *prefix_W = nullptr,
    const std::vector<AssemblyEdge> *external_assemblies = nullptr
) {
    JimpsTelemetry tel;
    std::vector<DagNode> dag;
    std::unordered_map<u64, int> val2idx;
    std::vector<int> W;

    if (prefix_dag != nullptr) {
        dag = *prefix_dag;
        for (int i = 0; i < (int)dag.size(); ++i) {
            if (!val2idx.count(dag[i].val)) val2idx[dag[i].val] = i;
        }
        if (prefix_W != nullptr) W = *prefix_W;
        else for (int i = 0; i < (int)dag.size(); ++i) W.push_back(i);
    } else {
        init_dag_with_12(puz, dag, val2idx);
        bootstrap_multiscale_pool(puz, dag, val2idx, W);
    }

    std::vector<AssemblyEdge> assemblies;
    if (external_assemblies != nullptr) assemblies = *external_assemblies;

    std::unordered_set<u64> goal_set;
    if (external_assemblies != nullptr && !external_assemblies->empty()) {
        std::unordered_set<u64> assembled_vals;
        for (const auto &ae : assemblies) {
            assembled_vals.insert(ae.goal_val);
            if (!val2idx.count(ae.a_val)) goal_set.insert(ae.a_val);
            if (!ae.is_add_only && ae.b_val > 0 && !val2idx.count(ae.b_val)) goal_set.insert(ae.b_val);
            if (ae.r_val > 0 && !val2idx.count(ae.r_val)) goal_set.insert(ae.r_val);
        }
        for (u64 t : puz.targets) {
            if (!val2idx.count(t) && !assembled_vals.count(t)) goal_set.insert(t);
        }
    } else {
        std::vector<TargetEdge> edges;
        if (cfg.use_diff_forest) {
            edges = build_target_relation_forest(puz, cfg.diff_thresh);
            tel.diff_edges = (int)edges.size();
        }
        std::unordered_map<int, TargetEdge> child_edge;
        for (const auto &e : edges) child_edge[e.child] = e;
        for (int i = 0; i < (int)puz.targets.size(); ++i) {
            u64 tv = puz.targets[i];
            if (val2idx.count(tv)) continue;
            auto it = child_edge.find(i);
            if (it != child_edge.end()) {
                const auto &e = it->second;
                if (e.kind == 'D') {
                    assemblies.push_back({tv, puz.targets[e.parent], 0, e.delta, e.sub, true, false});
                    if (e.delta > 0 && !val2idx.count(e.delta)) goal_set.insert(e.delta);
                } else {
                    assemblies.push_back({tv, puz.targets[e.parent], e.q, e.delta, e.sub, false, false});
                    if (e.q > 1 && !val2idx.count(e.q)) goal_set.insert(e.q);
                    if (e.delta > 0 && !val2idx.count(e.delta)) goal_set.insert(e.delta);
                }
            } else {
                goal_set.insert(tv);
            }
        }
    }

    run_jimps_batch_inplace(puz, cfg, dag, val2idx, W, goal_set, assemblies, tel, 450);

    // Ensure every target exists
    for (u64 t : puz.targets) {
        if (!val2idx.count(t)) emit_via_binary(dag, val2idx, t, puz.limit);
    }
    if (tel_out) *tel_out = tel;
    auto clean = prune_and_dedup_dag(puz, dag);
    return schedule_dag(puz, clean, cfg.seed, true);
}

// ============================================================================
// JOINT METHOD J2: Wave-Scheduled Coupled-Layer Bilinear-Difference Synthesis (v4)
// Jointly inverts ALL high targets over a coupled mid-band factor pool F,
// then synthesizes & retires targets in register-clean coupled waves grouped by
// shared factors a_k (inheriting the enriched shared mid-pool W across waves!)
// ============================================================================
inline ScheduleResult run_J2_coupled_layers(
    const Puzzle &puz,
    double factor_reuse_pen = 2.8,
    int wave_size = 10,
    uint64_t seed = 1,
    JimpsTelemetry *tel_out = nullptr,
    double alpha_shift = 0.0
) {
    JimpsTelemetry tel;
    std::vector<DagNode> dag;
    std::unordered_map<u64, int> val2idx;
    std::vector<int> W;
    init_dag_with_12(puz, dag, val2idx);
    bootstrap_multiscale_pool(puz, dag, val2idx, W);
    double Lbits = std::log2((double)puz.limit);

    // Step 1: Exact Target-Difference & Ratio Arborescence
    auto edges = build_target_relation_forest(puz, 8.5);
    tel.diff_edges = (int)edges.size();
    std::unordered_map<int, TargetEdge> child_edge;
    for (const auto &e : edges) child_edge[e.child] = e;

    std::vector<AssemblyEdge> diff_assemblies;
    std::vector<u64> high_targets;
    std::vector<u64> low_targets;
    double split_thresh = std::max(Lbits * 0.72, 29.0);
    for (int i = 0; i < (int)puz.targets.size(); ++i) {
        u64 tv = puz.targets[i];
        if (val2idx.count(tv)) continue;
        auto it = child_edge.find(i);
        if (it != child_edge.end()) {
            const auto &e = it->second;
            if (e.kind == 'D') {
                diff_assemblies.push_back({tv, puz.targets[e.parent], 0, e.delta, e.sub, true, false});
                if (log2p1(e.delta) > split_thresh) high_targets.push_back(e.delta);
                else if (e.delta > 0 && !val2idx.count(e.delta)) low_targets.push_back(e.delta);
            } else {
                diff_assemblies.push_back({tv, puz.targets[e.parent], e.q, e.delta, e.sub, false, false});
                if (e.q > 1) {
                    if (log2p1(e.q) > split_thresh) high_targets.push_back(e.q);
                    else if (!val2idx.count(e.q)) low_targets.push_back(e.q);
                }
                if (e.delta > 0) {
                    if (log2p1(e.delta) > split_thresh) high_targets.push_back(e.delta);
                    else if (!val2idx.count(e.delta)) low_targets.push_back(e.delta);
                }
            }
        } else {
            if (log2p1(tv) > split_thresh) high_targets.push_back(tv);
            else low_targets.push_back(tv);
        }
    }

    JimpsConfig wave_cfg;
    wave_cfg.joint_mode = true;
    wave_cfg.use_diff_forest = false;
    wave_cfg.W_cap = 44;
    wave_cfg.max_v1_mid_scan = 220;
    wave_cfg.keep_top = 10;
    wave_cfg.min_shared_targets_for_vote = 2;
    wave_cfg.max_votes_in_row = 3;
    wave_cfg.share_lambda = 0.55;
    wave_cfg.seed = seed;

    // Step 1.5: Solve low/mid direct targets FIRST (critical for mixed puzzles!) so solved
    // low/mid targets are ALREADY in W and enter the coupled factor pool F!
    if (!low_targets.empty()) {
        std::unordered_set<u64> lgoals(low_targets.begin(), low_targets.end());
        std::vector<AssemblyEdge> empty_ae;
        run_jimps_batch_inplace(puz, wave_cfg, dag, val2idx, W, lgoals, empty_ae, tel, 150);
    }

    // Step 2: Coupled mid-band factor pool F = {mid-band W (now including solved low targets!)} U {mid-band V1}
    V1Table vt;
    vt.build(dag, W, puz.limit);
    double alpha = ((Lbits > 55.0) ? 27.5 : ((Lbits > 45.0) ? 24.8 : 19.8)) + alpha_shift;
    u64 lo_a = (u64)std::pow(2.0, std::max(4.0, alpha - 3.8));
    u64 hi_a = (u64)std::pow(2.0, alpha + 3.8);

    struct FacCand { u64 val; int cost; int v1_idx; };
    std::vector<FacCand> F;
    for (const auto &wy : vt.w_sorted) {
        if (wy.first >= lo_a && wy.first <= hi_a) F.push_back({wy.first, 0, -1});
    }
    int pos_lo = vt.lower_bound_v1(lo_a), pos_hi = vt.lower_bound_v1(hi_a);
    int step_f = std::max(1, (pos_hi - pos_lo) / 640);
    for (int i = pos_lo; i < pos_hi; i += step_f) {
        F.push_back({vt.items[i].val, 1, i});
    }

    // Step 3: JOINTLY INVERT ALL high_targets OVER F (checking dq in {-2..+2}!)
    struct TCand { int fi; u64 a, b, c; bool sub; };
    int nH = (int)high_targets.size();
    std::vector<std::vector<TCand>> cands(nH);
    std::unordered_map<u64, int> cross_freq;
    cross_freq.reserve(nH * 500 + 64);

    for (int hi = 0; hi < nH; ++hi) {
        u64 T = high_targets[hi];
        std::vector<TCand> raw;
        std::unordered_set<u64> seen_hi;
        for (int fi = 0; fi < (int)F.size(); ++fi) {
            u64 a = F[fi].val;
            if (a < 2 || a >= T) continue;
            u64 q0 = (T + a / 2) / a;
            for (int dq = -2; dq <= 2; ++dq) {
                if ((i64)q0 + dq < 2) continue;
                u64 b = (u64)((i64)q0 + dq);
                u64 p;
                if (!safe_mul(a, b, puz.limit, p)) continue;
                u64 c = (p > T) ? (p - T) : (T - p);
                if (c >= T / 2) continue;
                raw.push_back({fi, a, b, c, p > T});
                if (seen_hi.insert(b).second) cross_freq[b]++;
                if (c > 0 && seen_hi.insert(c).second) cross_freq[c]++;
            }
        }
        std::sort(raw.begin(), raw.end(), [&](const TCand &x, const TCand &y) {
            auto sc = [&](const TCand &t) {
                double s = F[t.fi].cost * factor_reuse_pen + log2p1(t.c) * 0.58;
                if (t.c == 0) s -= 22.0;
                else if (vt.w_val_to_dag.contains(t.c)) s -= 16.0;
                else if (vt.val_to_idx.contains(t.c)) s -= 10.5;
                if (vt.w_val_to_dag.contains(t.b)) s -= 16.0;
                else if (vt.val_to_idx.contains(t.b)) s -= 10.5;
                if (cross_freq[t.b] >= 2) s -= 7.0 * (cross_freq[t.b] - 1);
                if (t.c > 0 && cross_freq[t.c] >= 2) s -= 7.0 * (cross_freq[t.c] - 1);
                return s;
            };
            return sc(x) < sc(y);
        });
        if (raw.size() > 64) raw.resize(64);
        cands[hi] = std::move(raw);
    }

    // Joint multi-target coordinate selection minimizing exact induced mid-pool + difference cost!
    std::vector<int> sel(nH, 0);
    std::map<u64, int> mid_pool;
    for (const auto &wy : vt.w_sorted) mid_pool[wy.first] += 100;
    for (int hi = 0; hi < nH; ++hi) {
        if (cands[hi].empty()) continue;
        const auto &t = cands[hi][0];
        mid_pool[t.a]++; mid_pool[t.b]++; if (t.c > 0) mid_pool[t.c]++;
    }
    auto val_mcost = [&](u64 v) -> double {
        if (v == 0) return 0.0;
        auto it = mid_pool.find(v);
        if (it != mid_pool.end() && it->second > 0) return 0.0;
        if (vt.val_to_idx.contains(v)) return 1.0;
        auto ub = mid_pool.lower_bound(v);
        u64 best_d = v;
        if (ub != mid_pool.end()) best_d = std::min(best_d, ub->first - v);
        if (ub != mid_pool.begin()) best_d = std::min(best_d, v - std::prev(ub)->first);
        if (mid_pool.count(best_d)) return 1.0;
        if (vt.val_to_idx.contains(best_d)) return 2.0;
        return 1.0 + log2p1(best_d) / 6.5;
    };
    for (int sweep = 0; sweep < 6; ++sweep) {
        bool changed = false;
        for (int hi = 0; hi < nH; ++hi) {
            if (cands[hi].empty()) continue;
            const auto &old = cands[hi][sel[hi]];
            if (--mid_pool[old.a] == 0) mid_pool.erase(old.a);
            if (--mid_pool[old.b] == 0) mid_pool.erase(old.b);
            if (old.c > 0 && --mid_pool[old.c] == 0) mid_pool.erase(old.c);
            int best_ci = sel[hi];
            double best_sc = 1e18;
            for (int ci = 0; ci < (int)cands[hi].size(); ++ci) {
                const auto &t = cands[hi][ci];
                double ca = mid_pool.count(t.a) ? 0.0 : (double)F[t.fi].cost * factor_reuse_pen;
                double cb = val_mcost(t.b);
                double cc = (t.c == t.b) ? 0.0 : val_mcost(t.c);
                double sc = ca + cb + cc;
                if (sc < best_sc) { best_sc = sc; best_ci = ci; }
            }
            if (best_ci != sel[hi]) { sel[hi] = best_ci; changed = true; }
            const auto &nw = cands[hi][sel[hi]];
            mid_pool[nw.a]++; mid_pool[nw.b]++; if (nw.c > 0) mid_pool[nw.c]++;
        }
        if (!changed) break;
    }

    // Step 4: Group targets by shared factor a_k (and sorted b_k), then execute in register-clean WAVES!
    std::unordered_map<u64, int> a_freq;
    for (int hi = 0; hi < nH; ++hi) {
        if (!cands[hi].empty()) a_freq[cands[hi][sel[hi]].a]++;
    }
    std::vector<int> h_ord(nH);
    std::iota(h_ord.begin(), h_ord.end(), 0);
    std::sort(h_ord.begin(), h_ord.end(), [&](int i, int j) {
        if (cands[i].empty() != cands[j].empty()) return !cands[i].empty();
        if (cands[i].empty()) return high_targets[i] < high_targets[j];
        const auto &ti = cands[i][sel[i]];
        const auto &tj = cands[j][sel[j]];
        if (a_freq[ti.a] != a_freq[tj.a]) return a_freq[ti.a] > a_freq[tj.a];
        if (ti.a != tj.a) return ti.a < tj.a;
        return ti.b < tj.b;
    });

    // Execute high targets in coupled waves of size <= wave_size!
    for (int w0 = 0; w0 < nH; w0 += wave_size) {
        int w1 = std::min(nH, w0 + wave_size);
        std::vector<AssemblyEdge> wave_ae;
        std::unordered_set<u64> wave_goals;
        std::vector<u64> wave_subs;

        // First emit wave's shared factors a_k (if 1-op from initial W, emit directly!)
        for (int wi = w0; wi < w1; ++wi) {
            int hi = h_ord[wi];
            if (cands[hi].empty()) {
                if (!val2idx.count(high_targets[hi])) wave_goals.insert(high_targets[hi]);
                continue;
            }
            const auto &t = cands[hi][sel[hi]];
            if (!val2idx.count(t.a) && F[t.fi].v1_idx >= 0) {
                const auto &e = vt.items[F[t.fi].v1_idx];
                int na = dag_add_node(dag, val2idx, e.op, e.p1, e.p2, puz.limit);
                if (std::find(W.begin(), W.end(), na) == W.end() && (int)W.size() < 44) W.push_back(na);
            }
            wave_ae.push_back({high_targets[hi], t.a, t.b, t.c, t.sub, false, false});
            if (!val2idx.count(t.a)) wave_goals.insert(t.a);
            if (!val2idx.count(t.b)) { wave_goals.insert(t.b); wave_subs.push_back(t.b); }
            if (t.c > 0 && !val2idx.count(t.c)) { wave_goals.insert(t.c); wave_subs.push_back(t.c); }
        }

        // Depth-1 star difference links STRICTLY inside this wave when gap is in current W U V1!
        V1Table cur_vt;
        cur_vt.build(dag, W, puz.limit);
        std::sort(wave_subs.begin(), wave_subs.end());
        wave_subs.erase(std::unique(wave_subs.begin(), wave_subs.end()), wave_subs.end());
        std::unordered_set<u64> is_star_child;
        for (size_t i = 1; i < wave_subs.size(); ++i) {
            u64 x = wave_subs[i], prev = wave_subs[i - 1];
            if (is_star_child.count(prev)) continue; // strictly depth-1 star (NO chains!)
            if (cur_vt.val_to_idx.contains(x)) continue;
            u64 gap = x - prev;
            if (gap > 0 && (cur_vt.w_val_to_dag.contains(gap) || cur_vt.val_to_idx.contains(gap))) {
                wave_ae.push_back({x, prev, 0, gap, false, true, false});
                wave_goals.erase(x);
                if (!val2idx.count(gap)) wave_goals.insert(gap);
                is_star_child.insert(x);
            }
        }

        run_jimps_batch_inplace(puz, wave_cfg, dag, val2idx, W, wave_goals, wave_ae, tel, 180);

        // Immediately fire any ready diff_assemblies whose parent just materialized!
        for (auto &dae : diff_assemblies) {
            if (dae.done) continue;
            if (val2idx.count(dae.goal_val)) { dae.done = true; continue; }
            if (!val2idx.count(dae.a_val)) continue;
            if (dae.is_add_only && val2idx.count(dae.r_val)) {
                dag_add_node(dag, val2idx, dae.sub ? '-' : '+', val2idx[dae.a_val], val2idx[dae.r_val], puz.limit);
                dae.done = true;
            } else if (!dae.is_add_only && val2idx.count(dae.b_val) && (dae.r_val == 0 || val2idx.count(dae.r_val))) {
                int np = dag_add_node(dag, val2idx, '*', val2idx[dae.a_val], val2idx[dae.b_val], puz.limit);
                if (dae.r_val > 0) dag_add_node(dag, val2idx, dae.sub ? '-' : '+', np, val2idx[dae.r_val], puz.limit);
                dae.done = true;
            }
        }
    }

    // Final cleanup pass for any remaining diff_assemblies / targets
    std::unordered_set<u64> rem_goals;
    for (const auto &dae : diff_assemblies) {
        if (!dae.done) {
            if (!val2idx.count(dae.a_val)) rem_goals.insert(dae.a_val);
            if (!dae.is_add_only && dae.b_val > 0 && !val2idx.count(dae.b_val)) rem_goals.insert(dae.b_val);
            if (dae.r_val > 0 && !val2idx.count(dae.r_val)) rem_goals.insert(dae.r_val);
        }
    }
    for (u64 t : puz.targets) {
        if (!val2idx.count(t)) {
            bool covered = false;
            for (const auto &dae : diff_assemblies) if (!dae.done && dae.goal_val == t) covered = true;
            if (!covered) rem_goals.insert(t);
        }
    }
    if (!rem_goals.empty() || !diff_assemblies.empty()) {
        run_jimps_batch_inplace(puz, wave_cfg, dag, val2idx, W, rem_goals, diff_assemblies, tel, 200);
    }
    for (u64 t : puz.targets) {
        if (!val2idx.count(t)) emit_via_binary(dag, val2idx, t, puz.limit);
    }
    if (tel_out) *tel_out = tel;
    auto clean = prune_and_dedup_dag(puz, dag);
    return schedule_dag(puz, clean, seed, true);
}

// ============================================================================
// JOINT METHOD J3: Unified Coupled-Layer + JIMPS Deterministic Portfolio
// ============================================================================
inline ScheduleResult run_J3_hybrid(const Puzzle &puz, JimpsTelemetry *best_tel = nullptr, uint64_t seed = 1) {
    ScheduleResult best;
    JimpsTelemetry btel;
    // Candidate 1: Pure JIMPS + Diff/Ratio Forest
    {
        JimpsConfig c;
        c.joint_mode = true; c.use_diff_forest = true; c.diff_thresh = 8.5;
        c.W_cap = 44; c.max_v1_mid_scan = 260; c.keep_top = 12;
        c.min_shared_targets_for_vote = 2; c.max_votes_in_row = 3; c.share_lambda = 0.55; c.seed = seed + 1;
        JimpsTelemetry tel;
        ScheduleResult r = run_jimps_engine(puz, c, &tel);
        if (r.ok && (!best.ok || r.prog.size() < best.prog.size())) { best = std::move(r); btel = tel; }
    }
    // Candidate 2: Wave-Coupled J2 (balanced reuse=1.6, wave=8)
    {
        JimpsTelemetry tel;
        ScheduleResult r = run_J2_coupled_layers(puz, 1.6, 8, seed + 2, &tel, 0.0);
        if (r.ok && (!best.ok || r.prog.size() < best.prog.size())) { best = std::move(r); btel = tel; }
    }
    // Candidate 3: Wave-Coupled J2 (tight factor reuse=3.0, wave=10)
    {
        JimpsTelemetry tel;
        ScheduleResult r = run_J2_coupled_layers(puz, 3.0, 10, seed + 3, &tel, 0.0);
        if (r.ok && (!best.ok || r.prog.size() < best.prog.size())) { best = std::move(r); btel = tel; }
    }
    // Candidate 4: Wave-Coupled J2 (wider wave=14, reuse=2.2, lower-band anchor shift -1.5 like 26b*33b!)
    {
        JimpsTelemetry tel;
        ScheduleResult r = run_J2_coupled_layers(puz, 2.2, 14, seed + 4, &tel, -1.5);
        if (r.ok && (!best.ok || r.prog.size() < best.prog.size())) { best = std::move(r); btel = tel; }
    }
    // Candidate 5: Wave-Coupled J2 (wider wave=14, reuse=2.2, balanced band shift 0.0)
    {
        JimpsTelemetry tel;
        ScheduleResult r = run_J2_coupled_layers(puz, 2.2, 14, seed + 5, &tel, 0.0);
        if (r.ok && (!best.ok || r.prog.size() < best.prog.size())) { best = std::move(r); btel = tel; }
    }
    if (best_tel) *best_tel = btel;
    return best;
}

// ============================================================================
// TRACK 2: Frontier Reference Joint Inverse Re-Synthesis
// ============================================================================
inline std::unordered_map<std::string, std::vector<Instr>> load_submission_csv(const std::string &path) {
    std::ifstream in(path);
    if (!in) { std::cerr << "Failed to open " << path << "\n"; std::exit(1); }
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

inline ScheduleResult run_F1_frontier_resynth(const Puzzle &puz, const std::vector<Instr> &ref_prog, double keep_frac, uint64_t seed = 1) {
    int cut = std::max(0, std::min((int)ref_prog.size() - 1, (int)std::round(ref_prog.size() * keep_frac)));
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
    std::unordered_set<u64> tset(puz.targets.begin(), puz.targets.end());
    double Lbits = std::log2((double)puz.limit);
    // Collect live registers at the cut point, prioritizing reusable small/mid nodes over completed targets
    // and capping live_W at 38 so the re-synthesized suffix has >= 10 registers of headroom within K=48!
    std::vector<std::pair<double, int>> scored_live;
    for (int r = 0; r < puz.K; ++r) {
        if (reg_node[r] >= 0 && seen_w.insert(reg_node[r]).second) {
            int nid = reg_node[r];
            u64 v = prefix_dag[nid].val;
            double vb = log2p1(v);
            double sc = 10.0 - 0.3 * std::abs(vb - Lbits * 0.5);
            if (v <= 4) sc += 50.0;
            if (tset.count(v)) sc -= 15.0; // completed targets are rarely needed unless close
            if (vb > Lbits * 0.78) sc -= 12.0;
            scored_live.push_back({sc, nid});
        }
    }
    std::sort(scored_live.begin(), scored_live.end(), [](const auto &a, const auto &b) {
        return a.first > b.first;
    });
    for (size_t i = 0; i < scored_live.size() && i < 38; ++i) {
        live_W.push_back(scored_live[i].second);
    }

    JimpsConfig cfg;
    cfg.joint_mode = true;
    cfg.use_diff_forest = false;
    cfg.W_cap = 42;
    cfg.max_v1_mid_scan = 360;
    cfg.keep_top = 14;
    cfg.min_shared_targets_for_vote = 2;
    cfg.max_votes_in_row = 5;
    cfg.share_lambda = 0.60;
    cfg.seed = seed;
    return run_jimps_engine(puz, cfg, nullptr, &prefix_dag, &live_W);
}

int main(int argc, char **argv) {
    std::string mode = (argc > 1) ? argv[1] : "pilot";
    uint64_t seed_off = (argc > 2) ? std::stoull(argv[2]) : 0ULL;
    std::string ROOT = "D:\\tri-model-blitz\\03-santa-2026-elf-calc";
    std::string PARENT = ROOT + "\\sota_strike\\santa_astra_ultra_research_118k";
    std::string NEON = PARENT + "\\neon";

    auto puzzles = load_puzzles_csv(ROOT + "\\data\\official\\puzzles.csv");
    auto cohort = load_cohort_txt(PARENT + "\\cohort.txt");
    auto frontier = load_submission_csv(ROOT + "\\sota_strike\\santa_astra73_shared_dag_sub122k\\submission_best_frontier.csv");
    auto scratch = load_submission_csv(ROOT + "\\sota_strike\\santa_astra73_shared_dag_sub122k\\submission_from_scratch.csv");

    std::vector<std::string> run_ids = cohort;
    if (mode == "pilot") run_ids = {"scored_0098", "scored_1000", "scored_0031", "scored_0140"};

    std::cout << std::left
              << std::setw(12) << "id"
              << std::setw(6) << "F_ref"
              << std::setw(6) << "S_ref"
              << std::setw(7) << "C1_24"
              << std::setw(7) << "C1_30"
              << std::setw(7) << "C2_pt"
              << std::setw(7) << "J1_jm"
              << std::setw(7) << "J2_cl"
              << std::setw(7) << "J3_hy"
              << std::setw(7) << "F1_50"
              << std::setw(7) << "F1_70"
              << std::setw(7) << "F1_80"
              << " sec | J1_votes(splits)\n" << std::flush;

    std::string out_jsonl = NEON + "\\exp_" + mode + (seed_off ? ("_s" + std::to_string(seed_off)) : "") + ".jsonl";
    std::ofstream json_out(out_jsonl);
    for (const auto &pid : run_ids) {
        const auto &puz = puzzles.at(pid);
        const auto &fprog = frontier.at(pid);
        const auto &sprog = scratch.at(pid);
        auto t0 = Clock::now();

        auto tm_run = [](auto fn) {
            auto s = Clock::now();
            auto r = fn();
            double dt = std::chrono::duration<double>(Clock::now() - s).count();
            return std::make_pair(std::move(r), dt);
        };

        auto [r_c1_24, t_c1_24] = tm_run([&]() { return run_C1_smooth_cont(puz, 24, 101 + seed_off); });
        auto [r_c1_30, t_c1_30] = tm_run([&]() { return run_C1_smooth_cont(puz, 30, 102 + seed_off); });

        JimpsConfig c2_cfg;
        c2_cfg.joint_mode = false; c2_cfg.W_cap = 44; c2_cfg.max_v1_mid_scan = 260; c2_cfg.seed = 201 + seed_off;
        JimpsTelemetry tel_c2;
        auto [r_c2, t_c2] = tm_run([&]() { return run_jimps_engine(puz, c2_cfg, &tel_c2); });

        JimpsConfig j1_cfg;
        j1_cfg.joint_mode = true; j1_cfg.use_diff_forest = false; j1_cfg.W_cap = 44;
        j1_cfg.max_v1_mid_scan = 260; j1_cfg.keep_top = 12;
        j1_cfg.min_shared_targets_for_vote = 2; j1_cfg.max_votes_in_row = 5; j1_cfg.share_lambda = 0.45; j1_cfg.seed = 301 + seed_off;
        JimpsTelemetry tel_j1;
        auto [r_j1, t_j1] = tm_run([&]() { return run_jimps_engine(puz, j1_cfg, &tel_j1); });

        JimpsTelemetry tel_j2;
        auto [r_j2, t_j2] = tm_run([&]() { return run_J2_coupled_layers(puz, 2.8, 10, 401 + seed_off, &tel_j2, 0.0); });

        JimpsTelemetry tel_j3;
        auto [r_j3, t_j3] = tm_run([&]() { return run_J3_hybrid(puz, &tel_j3, 501 + seed_off); });

        auto [r_f50, t_f50] = tm_run([&]() { return run_F1_frontier_resynth(puz, fprog, 0.50, 601 + seed_off); });
        auto [r_f70, t_f70] = tm_run([&]() { return run_F1_frontier_resynth(puz, fprog, 0.70, 602 + seed_off); });
        auto [r_f80, t_f80] = tm_run([&]() { return run_F1_frontier_resynth(puz, fprog, 0.80, 603 + seed_off); });

        double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();
        auto fmt = [](const ScheduleResult &r) -> std::string {
            return r.ok ? std::to_string(r.prog.size()) : "FAIL";
        };
        std::cout << std::left
                  << std::setw(12) << pid
                  << std::setw(6) << fprog.size()
                  << std::setw(6) << sprog.size()
                  << std::setw(7) << fmt(r_c1_24)
                  << std::setw(7) << fmt(r_c1_30)
                  << std::setw(7) << fmt(r_c2)
                  << std::setw(7) << fmt(r_j1)
                  << std::setw(7) << fmt(r_j2)
                  << std::setw(7) << fmt(r_j3)
                  << std::setw(7) << fmt(r_f50)
                  << std::setw(7) << fmt(r_f70)
                  << std::setw(7) << fmt(r_f80)
                  << std::fixed << std::setprecision(2) << elapsed << "s | "
                  << tel_j1.joint_pool_votes << "(" << tel_j1.partial_splits << ")\n" << std::flush;

        auto emit_res = [&](const std::string &name, const ScheduleResult &r, double dt, uint64_t seed_used, const JimpsTelemetry *tel = nullptr) {
            json_out << "{\"id\":\"" << pid << "\",\"method\":\"" << name << "\",\"seed\":" << seed_used
                     << ",\"cpu_sec\":" << std::fixed << std::setprecision(4) << dt
                     << ",\"ok\":" << (r.ok ? "true" : "false") << ",\"len\":" << (r.ok ? (int)r.prog.size() : -1)
                     << ",\"peak_live\":" << r.peak_live << ",\"remat\":" << r.remat_added
                     << ",\"err\":\"" << r.err << "\"";
            if (tel) {
                json_out << ",\"votes\":" << tel->joint_pool_votes
                         << ",\"multi_votes\":" << tel->multi_target_votes
                         << ",\"partial_splits\":" << tel->partial_splits
                         << ",\"diff_edges\":" << tel->diff_edges
                         << ",\"mean_t_per_vote\":" << std::fixed << std::setprecision(3) << tel->mean_targets_per_vote;
            }
            json_out << ",\"prog\":" << (r.ok ? format_program_json(r.prog) : "[]") << "}\n";
        };
        emit_res("C1_smooth_cont_24", r_c1_24, t_c1_24, 101 + seed_off);
        emit_res("C1_smooth_cont_30", r_c1_30, t_c1_30, 102 + seed_off);
        emit_res("C2_per_target_mitm", r_c2, t_c2, 201 + seed_off, &tel_c2);
        emit_res("J1_jimps_pure", r_j1, t_j1, 301 + seed_off, &tel_j1);
        emit_res("J2_coupled_layers", r_j2, t_j2, 401 + seed_off, &tel_j2);
        emit_res("J3_jimps_hybrid", r_j3, t_j3, 501 + seed_off, &tel_j3);
        emit_res("F1_frontier_resynth_50", r_f50, t_f50, 601 + seed_off);
        emit_res("F1_frontier_resynth_70", r_f70, t_f70, 602 + seed_off);
        emit_res("F1_frontier_resynth_80", r_f80, t_f80, 603 + seed_off);
        json_out.flush();
    }
    return 0;
}
