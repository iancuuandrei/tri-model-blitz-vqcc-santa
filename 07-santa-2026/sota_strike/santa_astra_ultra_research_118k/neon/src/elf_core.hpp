#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using u64 = uint64_t;
using i64 = int64_t;
using u128 = unsigned __int128;
using i128 = __int128;

struct Puzzle {
    std::string id;
    std::vector<u64> starts;
    std::vector<u64> targets;
    u64 limit = 0;
    int K = 48;
};

struct DagNode {
    u64 val = 0;
    char op = 'S'; // 'S' for start, '+', '-', '*', '/'
    int p1 = -1;
    int p2 = -1;
};

struct Instr {
    char op;
    int r1, r2, rd;
};

struct ScheduleResult {
    bool ok = false;
    int peak_live = 0;
    int remat_added = 0;
    std::vector<Instr> prog;
    std::string err;
};

inline bool safe_add(u64 a, u64 b, u64 limit, u64 &out) {
    u128 s = (u128)a + (u128)b;
    if (s == 0 || s > limit) return false;
    out = (u64)s;
    return true;
}

inline bool safe_mul(u64 a, u64 b, u64 limit, u64 &out) {
    u128 p = (u128)a * (u128)b;
    if (p == 0 || p > limit) return false;
    out = (u64)p;
    return true;
}

inline bool safe_sub_ordered(u64 a, u64 b, u64 &out) {
    if (a <= b) return false;
    out = a - b;
    return true;
}

inline bool safe_div_ordered(u64 a, u64 b, u64 &out) {
    if (b == 0 || a < b || (a % b) != 0) return false;
    out = a / b;
    return out > 0;
}

// Parse CSV line handling quoted JSON fields
inline std::vector<std::string> parse_csv_line(const std::string &line) {
    std::vector<std::string> cols;
    std::string cur;
    bool in_q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (in_q) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    cur.push_back('"');
                    ++i;
                } else {
                    in_q = false;
                }
            } else {
                cur.push_back(c);
            }
        } else {
            if (c == '"') {
                in_q = true;
            } else if (c == ',') {
                cols.push_back(cur);
                cur.clear();
            } else if (c != '\r' && c != '\n') {
                cur.push_back(c);
            }
        }
    }
    cols.push_back(cur);
    return cols;
}

inline std::vector<u64> parse_u64_list(const std::string &s) {
    std::vector<u64> out;
    u64 cur = 0;
    bool in_num = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            cur = cur * 10 + (u64)(c - '0');
            in_num = true;
        } else {
            if (in_num) {
                out.push_back(cur);
                cur = 0;
                in_num = false;
            }
        }
    }
    if (in_num) out.push_back(cur);
    return out;
}

inline std::unordered_map<std::string, Puzzle> load_puzzles_csv(const std::string &path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "Failed to open " << path << "\n";
        std::exit(1);
    }
    std::string line;
    std::getline(in, line); // header
    std::unordered_map<std::string, Puzzle> mp;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_line(line);
        if (cols.size() < 5) continue;
        Puzzle p;
        p.id = cols[0];
        p.starts = parse_u64_list(cols[1]);
        p.targets = parse_u64_list(cols[2]);
        p.limit = std::stoull(cols[3]);
        p.K = std::stoi(cols[4]);
        mp[p.id] = std::move(p);
    }
    return mp;
}

inline std::vector<std::string> load_cohort_txt(const std::string &path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "Failed to open " << path << "\n";
        std::exit(1);
    }
    std::vector<std::string> ids;
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
            line.pop_back();
        if (!line.empty()) ids.push_back(line);
    }
    return ids;
}

inline std::string format_program_json(const std::vector<Instr> &prog) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < prog.size(); ++i) {
        if (i) oss << ",";
        oss << "[\"" << prog[i].op << "\"," << prog[i].r1 << "," << prog[i].r2 << "," << prog[i].rd << "]";
    }
    oss << "]";
    return oss.str();
}

inline bool verify_program(const Puzzle &puz, const std::vector<Instr> &prog, std::string *err_out = nullptr) {
    std::vector<u64> regs(puz.K, 0);
    std::vector<bool> init(puz.K, false);
    std::unordered_set<u64> produced;
    for (size_t i = 0; i < puz.starts.size(); ++i) {
        if ((int)i >= puz.K) {
            if (err_out) *err_out = "too many starts";
            return false;
        }
        regs[i] = puz.starts[i];
        init[i] = true;
        produced.insert(puz.starts[i]);
    }
    for (size_t step = 0; step < prog.size(); ++step) {
        const auto &ins = prog[step];
        if (ins.r1 < 0 || ins.r1 >= puz.K || ins.r2 < 0 || ins.r2 >= puz.K || ins.rd < 0 || ins.rd >= puz.K) {
            if (err_out) *err_out = "reg out of range at step " + std::to_string(step);
            return false;
        }
        if (!init[ins.r1] || !init[ins.r2]) {
            if (err_out) *err_out = "uninit reg at step " + std::to_string(step);
            return false;
        }
        u64 a = regs[ins.r1], b = regs[ins.r2], v = 0;
        bool ok = false;
        if (ins.op == '+') ok = safe_add(a, b, puz.limit, v);
        else if (ins.op == '-') ok = safe_sub_ordered(a, b, v);
        else if (ins.op == '*') ok = safe_mul(a, b, puz.limit, v);
        else if (ins.op == '/') ok = safe_div_ordered(a, b, v);
        if (!ok || v == 0 || v > puz.limit) {
            if (err_out) *err_out = "illegal arithmetic at step " + std::to_string(step);
            return false;
        }
        regs[ins.rd] = v;
        init[ins.rd] = true;
        produced.insert(v);
    }
    for (u64 t : puz.targets) {
        if (!produced.count(t)) {
            if (err_out) *err_out = "missing target " + std::to_string(t);
            return false;
        }
    }
    return true;
}

// Prune dead nodes and deduplicate values (keeping earliest occurrence of each value)
inline std::vector<DagNode> prune_and_dedup_dag(const Puzzle &puz, const std::vector<DagNode> &raw) {
    int s = (int)puz.starts.size();
    // First deduplicate values in order
    std::vector<DagNode> dedup;
    std::unordered_map<u64, int> val_to_idx;
    std::vector<int> old_to_new(raw.size(), -1);
    for (int i = 0; i < (int)raw.size(); ++i) {
        if (i < s) {
            int nid = (int)dedup.size();
            dedup.push_back(raw[i]);
            if (!val_to_idx.count(raw[i].val)) val_to_idx[raw[i].val] = nid;
            old_to_new[i] = nid;
        } else {
            auto it = val_to_idx.find(raw[i].val);
            if (it != val_to_idx.end()) {
                old_to_new[i] = it->second;
            } else {
                DagNode nd = raw[i];
                nd.p1 = old_to_new[nd.p1];
                nd.p2 = old_to_new[nd.p2];
                assert(nd.p1 >= 0 && nd.p2 >= 0);
                int nid = (int)dedup.size();
                dedup.push_back(nd);
                val_to_idx[nd.val] = nid;
                old_to_new[i] = nid;
            }
        }
    }
    // Backward reachability from targets
    std::vector<bool> keep(dedup.size(), false);
    for (int i = 0; i < s; ++i) keep[i] = true;
    std::vector<int> q;
    for (u64 t : puz.targets) {
        auto it = val_to_idx.find(t);
        if (it != val_to_idx.end() && !keep[it->second]) {
            keep[it->second] = true;
            q.push_back(it->second);
        }
    }
    while (!q.empty()) {
        int u = q.back();
        q.pop_back();
        if (dedup[u].op != 'S') {
            if (!keep[dedup[u].p1]) { keep[dedup[u].p1] = true; q.push_back(dedup[u].p1); }
            if (!keep[dedup[u].p2]) { keep[dedup[u].p2] = true; q.push_back(dedup[u].p2); }
        }
    }
    std::vector<DagNode> out;
    std::vector<int> remap(dedup.size(), -1);
    for (int i = 0; i < (int)dedup.size(); ++i) {
        if (!keep[i]) continue;
        DagNode nd = dedup[i];
        if (nd.op != 'S') {
            nd.p1 = remap[nd.p1];
            nd.p2 = remap[nd.p2];
        }
        remap[i] = (int)out.size();
        out.push_back(nd);
    }
    return out;
}

// Convert a topological order of computed nodes (indices >= s) into physical K-register instructions
inline ScheduleResult allocate_order(const Puzzle &puz, const std::vector<DagNode> &dag, const std::vector<int> &order) {
    ScheduleResult res;
    int s = (int)puz.starts.size();
    int N = (int)dag.size();
    std::vector<int> last_step(N, -1);
    for (int st = 0; st < (int)order.size(); ++st) {
        int u = order[st];
        last_step[dag[u].p1] = std::max(last_step[dag[u].p1], st);
        last_step[dag[u].p2] = std::max(last_step[dag[u].p2], st);
    }
    std::vector<int> node_reg(N, -1);
    std::vector<bool> reg_busy(puz.K, false);
    int cur_live = 0;
    for (int i = 0; i < s; ++i) {
        if (last_step[i] >= 0) {
            node_reg[i] = i;
            reg_busy[i] = true;
            ++cur_live;
        }
    }
    int peak = cur_live;
    res.prog.reserve(order.size());
    for (int st = 0; st < (int)order.size(); ++st) {
        int u = order[st];
        int p1 = dag[u].p1, p2 = dag[u].p2;
        int r1 = node_reg[p1], r2 = node_reg[p2];
        if (r1 < 0 || r2 < 0) {
            res.ok = false;
            res.err = "operand not in register";
            return res;
        }
        // Free dying parents (they are read BEFORE rd is written, so rd can reuse r1 or r2!)
        bool p1_dies = (last_step[p1] == st);
        bool p2_dies = (last_step[p2] == st && p2 != p1);
        int freed_r = -1;
        if (p1_dies) {
            reg_busy[r1] = false;
            --cur_live;
            freed_r = r1;
        }
        if (p2_dies) {
            reg_busy[r2] = false;
            --cur_live;
            if (freed_r < 0) freed_r = r2;
        }
        int rd = freed_r;
        if (rd < 0) {
            for (int r = 0; r < puz.K; ++r) {
                if (!reg_busy[r]) { rd = r; break; }
            }
        }
        if (rd < 0) {
            // Exceeded K registers! Still compute true peak_live for diagnostics
            res.ok = false;
            // Compute exact peak over full order without K cap
            int L = 0;
            for (int i = 0; i < s; ++i) if (last_step[i] >= 0) ++L;
            int pk = L;
            for (int t = 0; t < (int)order.size(); ++t) {
                int v = order[t];
                bool d1 = (last_step[dag[v].p1] == t);
                bool d2 = (last_step[dag[v].p2] == t && dag[v].p2 != dag[v].p1);
                if (!d1 && !d2) pk = std::max(pk, L + 1);
                else pk = std::max(pk, L);
                if (d1) --L;
                if (d2) --L;
                if (last_step[v] > t) ++L;
                pk = std::max(pk, L);
            }
            res.peak_live = pk;
            res.err = "exceeded K registers (peak=" + std::to_string(pk) + ")";
            return res;
        }
        res.prog.push_back({dag[u].op, r1, r2, rd});
        if (last_step[u] > st) {
            reg_busy[rd] = true;
            node_reg[u] = rd;
            ++cur_live;
            peak = std::max(peak, cur_live);
        } else {
            // Written and immediately dead; used rd transiently
            peak = std::max(peak, cur_live + 1);
        }
    }
    res.peak_live = peak;
    std::string verr;
    if (!verify_program(puz, res.prog, &verr)) {
        res.ok = false;
        res.err = "verify failed: " + verr;
        return res;
    }
    res.ok = true;
    return res;
}

// Evaluate peak live of a topological order quickly
inline int eval_order_peak(int s, const std::vector<DagNode> &dag, const std::vector<int> &order) {
    int N = (int)dag.size();
    std::vector<int> last_step(N, -1);
    for (int st = 0; st < (int)order.size(); ++st) {
        int u = order[st];
        last_step[dag[u].p1] = std::max(last_step[dag[u].p1], st);
        last_step[dag[u].p2] = std::max(last_step[dag[u].p2], st);
    }
    int L = 0;
    for (int i = 0; i < s; ++i) if (last_step[i] >= 0) ++L;
    int pk = L;
    for (int st = 0; st < (int)order.size(); ++st) {
        int u = order[st];
        bool d1 = (last_step[dag[u].p1] == st);
        bool d2 = (last_step[dag[u].p2] == st && dag[u].p2 != dag[u].p1);
        if (!d1 && !d2) pk = std::max(pk, L + 1);
        else pk = std::max(pk, L);
        if (d1) --L;
        if (d2) --L;
        if (last_step[u] > st) ++L;
        pk = std::max(pk, L);
    }
    return pk;
}

// Multi-policy register-pressure-minimizing topological scheduler + optional rematerialization
inline ScheduleResult schedule_dag(const Puzzle &puz, const std::vector<DagNode> &dag_in, uint64_t seed = 42, bool allow_remat = true) {
    std::vector<DagNode> dag = dag_in;
    int s = (int)puz.starts.size();
    int remat_total = 0;

    for (int remat_round = 0; remat_round <= (allow_remat ? 80 : 0); ++remat_round) {
        int N = (int)dag.size();
        int M = N - s;
        if (M <= 0) {
            ScheduleResult r;
            r.ok = verify_program(puz, r.prog, &r.err);
            return r;
        }
        std::vector<std::vector<int>> children(N);
        std::vector<int> init_indeg(N, 0), init_rem_uses(N, 0);
        for (int u = s; u < N; ++u) {
            int p1 = dag[u].p1, p2 = dag[u].p2;
            children[p1].push_back(u);
            init_rem_uses[p1]++;
            init_indeg[u]++;
            if (p2 != p1) {
                children[p2].push_back(u);
                init_rem_uses[p2]++;
                init_indeg[u]++;
            }
        }
        std::vector<int> depth(N, 0);
        {
            std::vector<int> indeg_d = init_indeg;
            std::vector<int> q;
            for (int i = 0; i < s; ++i) {
                for (int c : children[i]) {
                    if (--indeg_d[c] == 0) q.push_back(c);
                }
            }
            for (size_t qi = 0; qi < q.size(); ++qi) {
                int u = q[qi];
                depth[u] = 1 + std::max(depth[dag[u].p1], depth[dag[u].p2]);
                for (int c : children[u]) {
                    if (--indeg_d[c] == 0) q.push_back(c);
                }
            }
        }

        // Candidate order 0: original order ONLY on remat_round == 0 (when dag is guaranteed topological!)
        std::vector<int> best_order;
        int best_peak = 1000000000;
        if (remat_round == 0) {
            best_order.resize(M);
            std::iota(best_order.begin(), best_order.end(), s);
            best_peak = eval_order_peak(s, dag, best_order);
        }

        auto try_greedy_policy = [&](int mode, std::mt19937_64 &rng) {
            std::vector<int> indeg = init_indeg;
            std::vector<int> rem = init_rem_uses;
            std::vector<int> ready;
            for (int u = s; u < N; ++u) {
                if (dag[u].p1 < s && dag[u].p2 < s) {
                    ready.push_back(u);
                }
            }
            // Actually compute exact ready from indeg after marking starts done
            ready.clear();
            for (int i = 0; i < s; ++i) {
                for (int c : children[i]) {
                    if (--indeg[c] == 0) ready.push_back(c);
                }
            }
            std::vector<int> order;
            order.reserve(M);
            while (!ready.empty()) {
                int best_idx = 0;
                double best_sc = -1e18;
                for (int idx = 0; idx < (int)ready.size(); ++idx) {
                    int u = ready[idx];
                    int p1 = dag[u].p1, p2 = dag[u].p2;
                    int freed = (rem[p1] == 1 ? 1 : 0) + ((p2 != p1 && rem[p2] == 1) ? 1 : 0);
                    int add = (rem[u] > 0 ? 1 : 0);
                    int net = freed - add; // higher is better (reduces live count!)
                    double sc = 0.0;
                    if (mode == 0) {
                        // Max net relief, prefer sinks, prefer high depth, prefer low parent rem
                        sc = net * 1000.0 + (rem[u] == 0 ? 300.0 : 0.0)
                           - 20.0 * (rem[p1] + rem[p2]) - 5.0 * rem[u] + 2.0 * depth[u];
                    } else if (mode == 1) {
                        // Aggressive sink completion / small fanout first
                        sc = net * 1000.0 + (rem[u] == 0 ? 500.0 : 0.0)
                           + 30.0 * freed - 15.0 * rem[u] + 10.0 * depth[u];
                    } else if (mode == 2) {
                        // Prefer killing low-rem parents & keeping original locality
                        sc = net * 800.0 + (rem[u] == 0 ? 200.0 : 0.0)
                           - 40.0 * std::min(rem[p1], rem[p2]) - 0.5 * u;
                    } else if (mode == 3) {
                        // Reverse-order preference (late nodes first when ready)
                        sc = net * 1000.0 + (rem[u] == 0 ? 250.0 : 0.0)
                           - 10.0 * (rem[p1] + rem[p2]) + 0.5 * u;
                    } else {
                        // Randomized tie-breaking around net relief
                        std::uniform_real_distribution<double> dist(0.0, 250.0);
                        sc = net * 1000.0 + (rem[u] == 0 ? 300.0 : 0.0)
                           - 15.0 * (rem[p1] + rem[p2]) - 5.0 * rem[u] + dist(rng);
                    }
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_idx = idx;
                    }
                }
                int u = ready[best_idx];
                ready[best_idx] = ready.back();
                ready.pop_back();
                order.push_back(u);
                rem[dag[u].p1]--;
                if (dag[u].p2 != dag[u].p1) rem[dag[u].p2]--;
                for (int c : children[u]) {
                    if (--indeg[c] == 0) ready.push_back(c);
                }
            }
            if ((int)order.size() == M) {
                int pk = eval_order_peak(s, dag, order);
                if (pk < best_peak) {
                    best_peak = pk;
                    best_order = std::move(order);
                }
            }
        };

        // Also try sink-cone DFS scheduler (finish sinks with smallest remaining unscheduled cone!)
        auto try_cone_dfs = [&]() {
            std::vector<bool> done(N, false);
            for (int i = 0; i < s; ++i) done[i] = true;
            std::vector<int> sinks;
            for (int u = s; u < N; ++u) if (init_rem_uses[u] == 0) sinks.push_back(u);
            std::vector<int> order;
            order.reserve(M);
            std::vector<bool> sink_done(sinks.size(), false);
            auto emit_cone = [&](auto &self, int u) -> void {
                if (done[u]) return;
                // Emit deeper/larger-cone parent first (Sethi-Ullman heuristic)
                int p1 = dag[u].p1, p2 = dag[u].p2;
                if (!done[p1] && !done[p2] && p1 != p2) {
                    if (depth[p1] >= depth[p2]) { self(self, p1); self(self, p2); }
                    else { self(self, p2); self(self, p1); }
                } else {
                    if (!done[p1]) self(self, p1);
                    if (!done[p2]) self(self, p2);
                }
                done[u] = true;
                order.push_back(u);
            };
            // Greedily pick next sink with smallest remaining unscheduled cone
            for (size_t done_cnt = 0; done_cnt < sinks.size(); ++done_cnt) {
                int best_si = -1, best_sz = 1e9;
                for (size_t si = 0; si < sinks.size(); ++si) {
                    if (sink_done[si]) continue;
                    // Count unscheduled ancestors
                    std::vector<int> st = {sinks[si]};
                    std::unordered_set<int> vis;
                    while (!st.empty()) {
                        int x = st.back(); st.pop_back();
                        if (done[x] || vis.count(x)) continue;
                        vis.insert(x);
                        st.push_back(dag[x].p1);
                        st.push_back(dag[x].p2);
                    }
                    int sz = (int)vis.size();
                    if (sz < best_sz) { best_sz = sz; best_si = (int)si; }
                }
                if (best_si < 0) break;
                sink_done[best_si] = true;
                emit_cone(emit_cone, sinks[best_si]);
            }
            for (int u = s; u < N; ++u) if (!done[u]) emit_cone(emit_cone, u);
            if ((int)order.size() == M) {
                int pk = eval_order_peak(s, dag, order);
                if (pk < best_peak) {
                    best_peak = pk;
                    best_order = std::move(order);
                }
            }
        };

        std::mt19937_64 rng(seed + remat_round * 1009ULL);
        for (int m = 0; m < 4 && best_peak > puz.K; ++m) try_greedy_policy(m, rng);
        if (best_peak > puz.K) try_cone_dfs();
        for (int t = 0; t < 40 && best_peak > puz.K; ++t) try_greedy_policy(4, rng);

        if (best_peak <= puz.K) {
            ScheduleResult r = allocate_order(puz, dag, best_order);
            r.remat_added = remat_total;
            return r;
        }
        if (!allow_remat) {
            ScheduleResult r = allocate_order(puz, dag, best_order);
            r.remat_added = remat_total;
            return r;
        }

        // Rematerialize one node live across the peak step!
        // Find peak step in best_order, and pick a live node v (>= s) whose parents are BOTH
        // live (or cheap starts) after the peak step, or whose next use is far after the peak!
        std::vector<int> pos(N, -1);
        for (int st = 0; st < M; ++st) pos[best_order[st]] = st;
        std::vector<std::vector<int>> use_steps(N);
        for (int st = 0; st < M; ++st) {
            int u = best_order[st];
            use_steps[dag[u].p1].push_back(st);
            if (dag[u].p2 != dag[u].p1) use_steps[dag[u].p2].push_back(st);
        }
        // Compute live count at each step
        std::vector<int> last_step(N, -1);
        for (int u = 0; u < N; ++u) if (!use_steps[u].empty()) last_step[u] = use_steps[u].back();
        int peak_step = 0, pk_val = 0, L = 0;
        for (int i = 0; i < s; ++i) if (last_step[i] >= 0) ++L;
        for (int st = 0; st < M; ++st) {
            int u = best_order[st];
            bool d1 = (last_step[dag[u].p1] == st);
            bool d2 = (last_step[dag[u].p2] == st && dag[u].p2 != dag[u].p1);
            int cur_pk = (!d1 && !d2) ? (L + 1) : L;
            if (cur_pk > pk_val) { pk_val = cur_pk; peak_step = st; }
            if (d1) --L;
            if (d2) --L;
            if (last_step[u] > st) ++L;
            if (L > pk_val) { pk_val = L; peak_step = st; }
        }
        // Find best live node v >= s at peak_step with smallest rematerialization mini-cone
        // over leaves that are ALREADY live past last_step[v] (or start nodes <= s).
        // Cloning that mini-cone is mathematically guaranteed to reduce live count at peak_step!
        int best_v = -1;
        std::vector<int> best_cone;
        int best_cone_sz = 1e9;
        int best_gap = -1;

        for (int v = s; v < N; ++v) {
            if (pos[v] >= peak_step || last_step[v] <= peak_step) continue;
            int next_u = -1;
            for (int us : use_steps[v]) if (us > peak_step) { next_u = us; break; }
            if (next_u < 0) continue;
            int prev_u = pos[v];
            for (int us : use_steps[v]) if (us <= peak_step) prev_u = us;
            int gap = next_u - prev_u;

            // Collect minimal ancestor mini-cone of v whose boundary leaves are either < s
            // or already live through last_step[v] (last_step[leaf] >= last_step[v])
            std::vector<int> cone;
            std::unordered_set<int> vis;
            auto collect = [&](auto &self, int x) -> void {
                if (x < s || vis.count(x)) return;
                if (x != v && last_step[x] >= last_step[v]) return; // already live!
                if ((int)cone.size() > 24) return; // cap search
                vis.insert(x);
                self(self, dag[x].p1);
                self(self, dag[x].p2);
                cone.push_back(x);
            };
            collect(collect, v);
            int csz = (int)cone.size();
            if (csz > 24) continue;
            if (csz < best_cone_sz || (csz == best_cone_sz && gap > best_gap)) {
                best_cone_sz = csz;
                best_gap = gap;
                best_v = v;
                best_cone = std::move(cone);
            }
        }
        if (best_v < 0) {
            // Fallback: clone smallest-depth live node v >= s directly
            int best_d = 1e9;
            for (int v = s; v < N; ++v) {
                if (pos[v] >= peak_step || last_step[v] <= peak_step) continue;
                if (depth[v] < best_d) { best_d = depth[v]; best_v = v; }
            }
            if (best_v >= 0) best_cone = {best_v};
        }
        if (best_v < 0 || best_cone.empty()) break;

        // Clone best_cone in topological order and redirect all uses of best_v after peak_step!
        int old_N = (int)dag.size();
        std::unordered_map<int, int> clone_map;
        for (int x : best_cone) {
            DagNode nd = dag[x];
            if (clone_map.count(nd.p1)) nd.p1 = clone_map[nd.p1];
            if (clone_map.count(nd.p2)) nd.p2 = clone_map[nd.p2];
            int cid = (int)dag.size();
            dag.push_back(nd);
            clone_map[x] = cid;
        }
        int clone_root = clone_map[best_v];
        for (int u = s; u < old_N; ++u) {
            if (pos[u] > peak_step) {
                if (dag[u].p1 == best_v) dag[u].p1 = clone_root;
                if (dag[u].p2 == best_v) dag[u].p2 = clone_root;
            }
        }
        remat_total += (int)best_cone.size();
    }
    ScheduleResult fail;
    fail.ok = false;
    fail.err = "failed to schedule within K=" + std::to_string(puz.K);
    return fail;
}
