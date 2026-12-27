#include "scheduler.hpp"
#include <chrono>
#include <iomanip>
#include <unordered_set>

using Clock = std::chrono::steady_clock;

// Fast exact minimal closure pruning + greedy shared-aware E-Graph Steiner extraction
static bool prune_minimal(const Puzzle& P, const std::vector<u64>& cand_nonstarts,
                          std::vector<u64>& minimal_out, Rng& rng, int prune_trials = 24) {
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

int main() {
    auto t0 = Clock::now();
    auto puzzles = load_puzzles_csv("D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv");
    auto sub_z = load_submission_csv("D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\zikuanqi-santa\\submission.csv");
    auto sub_y = load_submission_csv("D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\yeshenyue-santa\\data\\best_verified.csv");
    auto sub_m = load_submission_csv("D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\yeshenyue-santa\\data\\merged_best_v1.csv");
    auto sub_s = load_starts_csv("D:\\tri-model-blitz\\00-alphaevolve-arena\\research\\sota_repos\\zikuanqi-santa\\vendor\\slow_cooling\\starts.csv");

    Rng rng(42);
    int z_tot = 0, min_tot = 0, union_tot = 0, union_hits = 0, sched_ok = 0;

    for (const auto& P : puzzles) {
        std::vector<Program> progs = {sub_z[P.id]};
        if (sub_y.count(P.id)) progs.push_back(sub_y[P.id]);
        if (sub_m.count(P.id)) progs.push_back(sub_m[P.id]);
        if (sub_s.count(P.id)) for (const auto& sp : sub_s[P.id]) progs.push_back(sp);

        int zl = (int)progs[0].size();
        int ml = zl;
        for (const auto& pr : progs) ml = std::min(ml, (int)pr.size());
        z_tot += zl;
        min_tot += ml;

        std::unordered_set<u64> u_all;
        std::vector<std::unordered_set<u64>> vsets;
        for (const auto& pr : progs) {
            auto vs = program_values(P, pr);
            std::unordered_set<u64> st(vs.begin(), vs.end());
            bool dup = false;
            for (const auto& prev : vsets) if (prev == st) { dup = true; break; }
            if (!dup) {
                vsets.push_back(std::move(st));
                for (u64 v : vs) u_all.insert(v);
            }
        }
        int best_u = ml;
        if (vsets.size() >= 2) {
            // Also inject 1-step cross-lineage bridges!
            std::vector<u64> u_vec(u_all.begin(), u_all.end());
            std::vector<u64> minimal;
            if (prune_minimal(P, u_vec, minimal, rng, 60) && (int)minimal.size() < ml) {
                union_hits++;
                DagScheduler sched(P);
                Program out;
                bool ok = sched.build_from_values(minimal) && sched.schedule(out, rng, 20, 120000);
                if (ok && (int)out.size() < ml) {
                    sched_ok++;
                    best_u = (int)out.size();
                }
                std::cout << "  UNION HIT " << P.id << ": z=" << zl << " min=" << ml
                          << " union_vset=" << minimal.size() << " sched_ok=" << ok
                          << " (|U|=" << u_vec.size() << ", lineages=" << vsets.size() << ")\n" << std::flush;
            }
        }
        union_tot += best_u;
    }
    double el = std::chrono::duration<double>(Clock::now() - t0).count();
    std::cout << "DONE in " << std::fixed << std::setprecision(1) << el << "s: z_tot=" << z_tot
              << " min_tot=" << min_tot << " union_tot=" << union_tot
              << " union_vset_hits=" << union_hits << " sched_ok=" << sched_ok << "\n";
    return 0;
}
