#pragma once
#include "puzzle.hpp"
#include <numeric>
#include <cmath>
#include <array>

// ============================================================================
// Exact Belady / Sethi-Ullman / Reverse-DFS + E-Node Switching 48-Reg Scheduler
// Given a closed set of non-start values V (plus puzzle starts), constructs a
// valid <= 48 register program of length |V| (zero duplicates!) if possible.
// ============================================================================
struct DagScheduler {
    struct ENode {
        int a, b;
        char op;
    };

    const Puzzle& P;
    int R = 48;
    int k = 0; // number of unique starts
    int N = 0; // total nodes (0..k-1 are starts, k..N-1 are computed)
    int n = 0; // N - k
    std::vector<u64> val;
    std::vector<u8> is_target;
    std::vector<std::vector<ENode>> opts; // opts[x] = all valid derivations of node x

    explicit DagScheduler(const Puzzle& p) : P(p), R(p.regs) {}

    // Build full value-level E-Graph of all valid arithmetic derivations inside V_nonstart
    bool build_from_values(const std::vector<u64>& nonstart_vals) {
        val.clear();
        FlatMap<int> v2id;
        v2id.init(P.starts.size() + nonstart_vals.size() + 32);

        // Add starts (preserve initial register order; deduplicate if any)
        std::vector<u64> uniq_starts;
        for (u64 s : P.starts) {
            bool cr = false;
            int id = (int)val.size();
            v2id.get_or_create(s, id, cr);
            if (cr) val.push_back(s);
        }
        k = (int)val.size();
        for (u64 v : nonstart_vals) {
            if (v == 0 || v > P.limit) return false;
            bool cr = false;
            int id = (int)val.size();
            v2id.get_or_create(v, id, cr);
            if (cr) val.push_back(v);
        }
        N = (int)val.size();
        n = N - k;

        is_target.assign(N, 0);
        for (u64 t : P.targets) {
            int* idp = v2id.find(t);
            if (!idp) return false;
            is_target[*idp] = 1;
        }

        opts.assign(N, {});
        auto add_opt = [&](int c, char op, int a, int b) {
            if (c < k || a == c || b == c) return;
            if ((op == '+' || op == '*') && a > b) std::swap(a, b);
            for (const auto& e : opts[c]) if (e.op == op && e.a == a && e.b == b) return;
            opts[c].push_back({a, b, op});
        };

        int* one_id = v2id.find(1);
        if (one_id && *one_id >= k) {
            // 1 = s / s for any start s (or any node, prefers starts so zero extra liveness!)
            for (int i = 0; i < k; ++i) add_opt(*one_id, '/', i, i);
        }

        u64 L = P.limit;
        for (int i = 0; i < N; ++i) {
            u64 a = val[i];
            if (one_id && *one_id >= k && i >= k) {
                if (opts[*one_id].size() < 4) add_opt(*one_id, '/', i, i);
            }
            for (int j = i; j < N; ++j) {
                u64 b = val[j];
                if (a <= L - b) {
                    if (int* s = v2id.find(a + b)) {
                        add_opt(*s, '+', i, j);
                        add_opt(i, '-', *s, j);
                        add_opt(j, '-', *s, i);
                    }
                }
                if (a > 1 && b > 1 && (u128)a * b <= L) {
                    if (int* p = v2id.find(a * b)) {
                        add_opt(*p, '*', i, j);
                        add_opt(i, '/', *p, j);
                        add_opt(j, '/', *p, i);
                    }
                }
            }
        }
        // Quick reachability check
        std::vector<u8> done(N, 0);
        for (int i = 0; i < k; ++i) done[i] = 1;
        int left = n;
        while (left > 0) {
            bool prog = false;
            for (int x = k; x < N; ++x) {
                if (done[x]) continue;
                for (const auto& e : opts[x]) {
                    if (done[e.a] && done[e.b]) { done[x] = 1; --left; prog = true; break; }
                }
            }
            if (!prog) return false;
        }
        return true;
    }

    // Emit concrete 48-register program for a chosen derivation ch[] and topological order seq[]
    bool emit_registers(const std::vector<int>& seq, const std::vector<int>& ch, Program& out) const {
        if ((int)seq.size() != n) return false;
        std::vector<int> last(N, -1);
        for (int i = 0; i < n; ++i) {
            const auto& e = opts[seq[i]][ch[seq[i]]];
            last[e.a] = i;
            last[e.b] = i;
        }

        // Map initial registers -> node ids (handles duplicate starts gracefully)
        int reg_of[1024];
        for (int i = 0; i < N; ++i) reg_of[i] = -1;
        u64 free_mask = (R == 64) ? ~0ULL : ((1ULL << R) - 1ULL);
        for (size_t r = 0; r < P.starts.size(); ++r) {
            // find node id of P.starts[r]
            int nid = -1;
            for (int i = 0; i < k; ++i) if (val[i] == P.starts[r]) { nid = i; break; }
            if (nid >= 0 && reg_of[nid] < 0 && last[nid] >= 0) {
                reg_of[nid] = (int)r;
                free_mask &= ~(1ULL << r);
            }
        }
        // Any start used but not assigned? shouldn't happen
        for (int i = 0; i < k; ++i) if (last[i] >= 0 && reg_of[i] < 0) return false;

        out.clear();
        out.reserve(n);
        for (int i = 0; i < n; ++i) {
            int x = seq[i];
            const auto& e = opts[x][ch[x]];
            int ra = reg_of[e.a], rb = reg_of[e.b];
            if (ra < 0 || rb < 0) return false;
            // Free operands whose last use is THIS instruction (read happens before write!)
            if (last[e.a] == i) {
                free_mask |= (1ULL << ra);
                reg_of[e.a] = -1;
            }
            if (e.b != e.a && last[e.b] == i) {
                free_mask |= (1ULL << rb);
                reg_of[e.b] = -1;
            }
            if (free_mask == 0) return false;
            int rd = __builtin_ctzll(free_mask);
            out.push_back({e.op, (u8)ra, (u8)rb, (u8)rd});
            if (last[x] > i) {
                free_mask &= ~(1ULL << rd);
                reg_of[x] = rd;
            }
            // If last[x] <= i (sink/target), rd stays free immediately after write!
        }
        return verify_program(P, out);
    }

    // Compute exact peak register usage for (seq, ch)
    int eval_liveness(const std::vector<int>& seq, const std::vector<int>& ch,
                      std::vector<int>& last, std::vector<int>& live_after_free, int& ov, double& pen) const {
        last.assign(N, -1);
        for (int i = 0; i < n; ++i) {
            const auto& e = opts[seq[i]][ch[seq[i]]];
            last[e.a] = i;
            last[e.b] = i;
        }
        int a = 0;
        for (int i = 0; i < k; ++i) if (last[i] >= 0) ++a;
        live_after_free.resize(n);
        int peak = a;
        ov = 0;
        pen = 0.0;
        auto phi = [&](int l) -> double {
            int d = l + 1 - (R - 1);
            if (d <= 0) return 0.0;
            if (d == 1) return 0.15;
            return 1.0 + (d - 2);
        };
        for (int i = 0; i < n; ++i) {
            int x = seq[i];
            const auto& e = opts[x][ch[x]];
            int die = (last[e.a] == i) + (e.b != e.a && last[e.b] == i);
            int before_write = a - die;
            live_after_free[i] = before_write;
            if (before_write + 1 > peak) peak = before_write + 1;
            if (before_write + 1 > R) ov += (before_write + 1 - R);
            pen += phi(before_write);
            a = before_write + (last[x] > i ? 1 : 0);
        }
        return peak;
    }

    // Exact reverse-topological branch-and-bound packer (Belady / min-live)
    bool reverse_pack(const std::vector<int>& ch, std::vector<int>& seq_out, int budget = 40000) const {
        std::vector<int> deg(N, 0), need(N, 0);
        for (int x = k; x < N; ++x) {
            const auto& e = opts[x][ch[x]];
            deg[e.a]++;
            if (e.b != e.a) deg[e.b]++;
        }
        std::vector<int> rev_ord;
        rev_ord.reserve(n);
        // Priority buffer per depth
        std::vector<std::vector<std::pair<int, int>>> pool(n + 1);
        for (auto& v : pool) v.reserve(n);

        auto dfs = [&](auto& self, int depth, int live) -> bool {
            if (depth == n) return true;
            if (--budget < 0) return false;
            auto& ready = pool[depth];
            ready.clear();
            for (int x = k; x < N; ++x) {
                if (deg[x] != 0) continue;
                // When emitting x in reverse: x needs a register if !need[x] (sink write needs 1 temp slot)
                if (live + (need[x] == 0 ? 1 : 0) > R) continue;
                const auto& e = opts[x][ch[x]];
                int delta = (need[e.a] == 0 ? 1 : 0) + (e.b != e.a && need[e.b] == 0 ? 1 : 0) - (need[x] > 0 ? 1 : 0);
                if (live + delta <= R) {
                    // Prefer smallest delta (frees live regs!), tiebreak by higher id / larger val
                    int score = delta * 4096 - x;
                    ready.push_back({score, x});
                }
            }
            std::sort(ready.begin(), ready.end());
            for (auto [sc, x] : ready) {
                const auto& e = opts[x][ch[x]];
                int next_live = live - (need[x] > 0 ? 1 : 0);
                deg[x] = -1;
                deg[e.a]--;
                if (need[e.a]++ == 0) next_live++;
                if (e.b != e.a) {
                    deg[e.b]--;
                    if (need[e.b]++ == 0) next_live++;
                }
                rev_ord.push_back(x);
                if (self(self, depth + 1, next_live)) return true;
                rev_ord.pop_back();
                if (e.b != e.a) { deg[e.b]++; need[e.b]--; }
                deg[e.a]++; need[e.a]--;
                deg[x] = 0;
                if (budget < 0) return false;
            }
            return false;
        };
        if (!dfs(dfs, 0, 0)) return false;
        seq_out.assign(rev_ord.rbegin(), rev_ord.rend());
        return true;
    }

    // Master schedule solver with optional warm-start hints from incumbent program!
    // hint_pos: val -> original topological position; hint_der: val -> (val_a, val_b)
    bool schedule(Program& out, Rng& rng, int max_restarts = 8, int anneal_iters = 60000,
                  const FlatMap<int>* hint_pos = nullptr,
                  const FlatMap<std::pair<u64, u64>>* hint_der = nullptr) const {
        if (n == 0) { out.clear(); return verify_program(P, out); }
        std::vector<int> ch(N, -1), seq, last, live_c;

        auto pick_acyclic_enodes = [&](bool use_hint, bool bias_starts) -> bool {
            ch.assign(N, -1);
            std::vector<u8> done(N, 0);
            for (int i = 0; i < k; ++i) done[i] = 1;
            std::vector<int> todo;
            todo.reserve(n);
            for (int x = k; x < N; ++x) todo.push_back(x);
            if (use_hint && hint_pos) {
                // Sort todo by hint_pos so unchanged nodes resolve in their original valid order!
                std::sort(todo.begin(), todo.end(), [&](int a, int b) {
                    const int* pa = hint_pos->find(val[a]);
                    const int* pb = hint_pos->find(val[b]);
                    int va = pa ? *pa : 1000000 + a;
                    int vb = pb ? *pb : 1000000 + b;
                    return va < vb;
                });
            }
            while (!todo.empty()) {
                bool any = false;
                if (!use_hint) {
                    for (size_t i = todo.size(); i > 1; --i) std::swap(todo[i - 1], todo[rng(i)]);
                }
                for (size_t q = 0; q < todo.size(); ++q) {
                    int x = todo[q];
                    const auto& O = opts[x];
                    int pick = -1, nd = 0;
                    const std::pair<u64, u64>* hd = (use_hint && hint_der) ? hint_der->find(val[x]) : nullptr;
                    for (int j = 0; j < (int)O.size(); ++j) {
                        if (done[O[j].a] && done[O[j].b]) {
                            if (hd && ((val[O[j].a] == hd->first && val[O[j].b] == hd->second) ||
                                       (val[O[j].a] == hd->second && val[O[j].b] == hd->first))) {
                                pick = j;
                                break;
                            }
                            if (bias_starts && O[j].a < k && O[j].b < k) { pick = j; break; }
                            if (rng(++nd) == 0) pick = j;
                        }
                    }
                    if (pick >= 0) {
                        ch[x] = pick;
                        done[x] = 1;
                        todo[q] = todo.back();
                        todo.pop_back();
                        --q;
                        any = true;
                    }
                }
                if (!any) return false;
            }
            return true;
        };

        auto hint_order_build = [&](double noise, bool jit_mode) {
            std::vector<double> p(N, -1.0);
            for (int i = 0; i < k; ++i) p[i] = -10.0;
            for (int x = k; x < N; ++x) {
                const int* hp = hint_pos ? hint_pos->find(val[x]) : nullptr;
                if (hp) p[x] = (double)(*hp) + noise * rng.u01();
            }
            if (jit_mode) {
                // Backward Just-In-Time: place each new helper right before its earliest consumer!
                std::vector<std::vector<int>> ulist(N);
                for (int x = k; x < N; ++x) {
                    const auto& e = opts[x][ch[x]];
                    ulist[e.a].push_back(x);
                    if (e.b != e.a) ulist[e.b].push_back(x);
                }
                for (int iter = 0; iter < 12; ++iter) {
                    bool chg = false;
                    for (int x = k; x < N; ++x) {
                        if (p[x] >= 0.0) continue;
                        double best_u = 1e18;
                        for (int u : ulist[x]) if (p[u] >= 0.0) best_u = std::min(best_u, p[u]);
                        if (best_u < 1e17) { p[x] = std::max(0.0, best_u - 0.05) + noise * 0.01 * rng.u01(); chg = true; }
                    }
                    if (!chg) break;
                }
            }
            // Forward topological fill for any still-unplaced new nodes (proper recursion, never 0.0!)
            auto fill_p = [&](auto& self, int x) -> double {
                if (p[x] >= -1e-6) return p[x];
                if (x < k) return -10.0;
                const auto& e = opts[x][ch[x]];
                double pa = self(self, e.a), pb = self(self, e.b);
                p[x] = std::max(pa, pb) + 0.05 + noise * 0.05 * rng.u01();
                return p[x];
            };
            for (int x = k; x < N; ++x) if (p[x] < 0.0) fill_p(fill_p, x);
            std::vector<int> ord;
            ord.reserve(n);
            for (int x = k; x < N; ++x) ord.push_back(x);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return p[a] < p[b]; });
            std::vector<u8> done(N, 0);
            for (int i = 0; i < k; ++i) done[i] = 1;
            seq.clear();
            seq.reserve(n);
            auto emit_h = [&](auto& self, int x) -> void {
                if (done[x]) return;
                const auto& e = opts[x][ch[x]];
                self(self, e.a);
                self(self, e.b);
                done[x] = 1;
                seq.push_back(x);
            };
            for (int x : ord) emit_h(emit_h, x);
        };

        auto cone_greedy = [&](double noise) {
            std::vector<std::vector<int>> users(N);
            for (int x = k; x < N; ++x) {
                const auto& e = opts[x][ch[x]];
                users[e.a].push_back(x);
                if (e.b != e.a) users[e.b].push_back(x);
            }
            std::vector<int> rem(N, 0);
            for (int i = 0; i < N; ++i) rem[i] = (int)users[i].size();
            std::vector<u8> done(N, 0);
            for (int i = 0; i < k; ++i) done[i] = 1;

            std::vector<int> sinks;
            for (int x = k; x < N; ++x) if (is_target[x] || users[x].empty()) sinks.push_back(x);
            seq.clear();
            seq.reserve(n);

            std::vector<int> cone, dec(N, 0), mk(N, 0), stk, touched;
            int ms = 0;
            auto emit = [&](auto& self, int x) -> void {
                if (done[x]) return;
                const auto& e = opts[x][ch[x]];
                int a = e.a, b = e.b;
                auto sz = [&](int y) {
                    if (done[y]) return 0;
                    const auto& ey = opts[y][ch[y]];
                    return 1 + (!done[ey.a]) + (!done[ey.b]) + (ey.a >= k && !done[ey.a] ? 1 : 0);
                };
                if (sz(b) > sz(a) || (sz(a) == sz(b) && rng(2))) std::swap(a, b);
                self(self, a);
                self(self, b);
                done[x] = 1;
                seq.push_back(x);
                rem[a]--;
                if (a != b) rem[b]--;
            };

            while (!sinks.empty()) {
                int bi = -1;
                double bs = 1e18;
                for (int i = 0; i < (int)sinks.size(); ++i) {
                    int t = sinks[i];
                    if (done[t]) { sinks[i] = sinks.back(); sinks.pop_back(); --i; continue; }
                    cone.clear(); stk.clear(); ++ms;
                    stk.push_back(t); mk[t] = ms;
                    while (!stk.empty()) {
                        int x = stk.back(); stk.pop_back();
                        cone.push_back(x);
                        const auto& e = opts[x][ch[x]];
                        for (int y : {e.a, e.b}) if (!done[y] && mk[y] != ms) { mk[y] = ms; stk.push_back(y); }
                    }
                    int net = 0;
                    touched.clear();
                    for (int x : cone) {
                        const auto& e = opts[x][ch[x]];
                        if (!dec[e.a]++) touched.push_back(e.a);
                        if (e.b != e.a && !dec[e.b]++) touched.push_back(e.b);
                    }
                    for (int y : touched) if (done[y] && rem[y] == dec[y]) net--;
                    for (int x : cone) if (rem[x] > dec[x]) net++;
                    for (int y : touched) dec[y] = 0;
                    double s = net + 0.02 * (double)cone.size() + noise * rng.u01();
                    if (s < bs) { bs = s; bi = i; }
                }
                if (bi < 0) break;
                emit(emit, sinks[bi]);
            }
            // Any remaining nodes not in target cones?
            for (int x = k; x < N; ++x) if (!done[x]) emit(emit, x);
        };

        for (int rst = 0; rst < max_restarts; ++rst) {
            bool use_hint = (hint_pos != nullptr) && (rst % 3 != 2);
            if (!pick_acyclic_enodes(use_hint, rst == 0)) return false;

            // Fast try 0: Warm-start JIT + forward hint order!
            double best_pen = 1e18;
            std::vector<int> best_seq, best_ch;
            if (use_hint) {
                for (int htry = 0; htry < 5; ++htry) {
                    bool jit = (htry < 3);
                    double ns = (htry == 0 || htry == 3) ? 0.0 : (htry == 1 ? 1.5 : 6.0);
                    hint_order_build(ns, jit);
                    int ov = 0; double pen = 0;
                    eval_liveness(seq, ch, last, live_c, ov, pen);
                    if (ov == 0 && emit_registers(seq, ch, out)) return true;
                    if (pen < best_pen) { best_pen = pen; best_seq = seq; best_ch = ch; }
                }
            }

            // Fast try 0.5: Exact reverse-topological Belady packer!
            if (rst < 3) {
                std::vector<int> rseq;
                if (reverse_pack(ch, rseq, 45000)) {
                    int ov = 0; double pen = 0;
                    eval_liveness(rseq, ch, last, live_c, ov, pen);
                    if (ov == 0 && emit_registers(rseq, ch, out)) return true;
                }
            }

            // Fast try 1: multi-start cone greedy (preserving hint derivations when use_hint!)
            int G = (rst == 0) ? 8 : 6;
            for (int g = 0; g < G; ++g) {
                if (g && g % 3 == 0) pick_acyclic_enodes(use_hint && (g < 6), false);
                cone_greedy(g == 0 ? 0.0 : 0.4 + 2.0 * rng.u01());
                int ov = 0; double pen = 0;
                eval_liveness(seq, ch, last, live_c, ov, pen);
                if (ov == 0 && emit_registers(seq, ch, out)) return true;
                if (pen < best_pen) { best_pen = pen; best_seq = seq; best_ch = ch; }
            }
            seq = best_seq; ch = best_ch;

            // Try 3: min-cut liveness local search + e-node derivation switching
            // Fast bailout if ov is way too huge on later restarts!
            int ov_pre = 0; double pen_pre = 0;
            eval_liveness(seq, ch, last, live_c, ov_pre, pen_pre);
            if (ov_pre == 0 && emit_registers(seq, ch, out)) return true;
            if (rst >= 3 && ov_pre > 90) continue; // hopeless derivation choice, skip slow anneal!
            std::vector<int> pos(N, -1);
            for (int i = 0; i < n; ++i) pos[seq[i]] = i;
            std::vector<std::vector<int>> users(N);
            for (int x = k; x < N; ++x) {
                const auto& e = opts[x][ch[x]];
                users[e.a].push_back(x);
                if (e.b != e.a) users[e.b].push_back(x);
            }
            int ov = 0; double cur = 0;
            eval_liveness(seq, ch, last, live_c, ov, cur);
            if (ov == 0 && emit_registers(seq, ch, out)) return true;
            int a0 = 0;
            for (int i = 0; i < k; ++i) if (last[i] >= 0) ++a0;

            std::vector<int> stamp(N, 0);
            int st = 0;
            auto phi = [&](int l) -> double {
                int d = l + 1 - (R - 1);
                return d <= 0 ? 0.0 : (d == 1 ? 0.15 : 1.0 + (d - 2));
            };
            auto live_before = [&](int p) -> int {
                return p == 0 ? a0 : live_c[p - 1] + (last[seq[p - 1]] > p - 1 ? 1 : 0);
            };
            auto window_eval = [&](int lo, int hi, int a_bef) -> double {
                ++st;
                for (int p = hi; p >= lo; --p) {
                    const auto& e = opts[seq[p]][ch[seq[p]]];
                    for (int o : {e.a, e.b}) {
                        if (stamp[o] != st) {
                            stamp[o] = st;
                            if (last[o] <= hi) last[o] = p;
                        }
                    }
                }
                double s = 0.0;
                int a = a_bef;
                for (int p = lo; p <= hi; ++p) {
                    int x = seq[p];
                    const auto& e = opts[x][ch[x]];
                    int die = (last[e.a] == p) + (e.b != e.a && last[e.b] == p);
                    live_c[p] = a - die;
                    a = live_c[p] + (last[x] > p ? 1 : 0);
                    s += phi(live_c[p]);
                }
                return s;
            };
            auto rot = [&](int f, int t) {
                if (f < t) std::rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1);
                else std::rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1);
            };

            double T0 = (rst == 0) ? 3.0 : 12.0, T1 = 0.25;
            int its = (rst == 0) ? std::min(anneal_iters, 25000) : anneal_iters;
            double T = T0;
            std::vector<int> sc, slast;
            for (int it = 0; it < its; ++it) {
                if ((it & 1023) == 0) {
                    double fr = (double)it / its;
                    T = T0 * std::pow(T1 / T0, fr);
                }
                int i = (int)rng(n), x = seq[i];
                if (rng(7) == 0 && opts[x].size() >= 2) {
                    // E-node derivation switch!
                    int j = (int)rng(opts[x].size());
                    if (j == ch[x]) continue;
                    const auto& ne = opts[x][j];
                    if (pos[ne.a] >= i || pos[ne.b] >= i) continue;
                    double c0 = cur; int oj = ch[x]; int ov0 = ov; int a00 = a0;
                    sc = live_c; slast = last;
                    ch[x] = j;
                    eval_liveness(seq, ch, last, live_c, ov, cur);
                    a0 = 0; for (int q = 0; q < k; ++q) if (last[q] >= 0) ++a0;
                    if (cur <= c0 || rng.u01() < std::exp((c0 - cur) / T)) {
                        const auto& oe = opts[x][oj];
                        auto rm_u = [&](int u) {
                            auto& v = users[u];
                            for (size_t q = 0; q < v.size(); ++q) if (v[q] == x) { v[q] = v.back(); v.pop_back(); return; }
                        };
                        rm_u(oe.a); if (oe.b != oe.a) rm_u(oe.b);
                        users[ne.a].push_back(x); if (ne.b != ne.a) users[ne.b].push_back(x);
                        if (ov == 0 && emit_registers(seq, ch, out)) return true;
                    } else {
                        ch[x] = oj; live_c = sc; last = slast; cur = c0; ov = ov0; a0 = a00;
                    }
                    continue;
                }
                const auto& e = opts[x][ch[x]];
                int lo = std::max(pos[e.a], pos[e.b]) + 1;
                int hi = n - 1;
                for (int u : users[x]) hi = std::min(hi, pos[u] - 1);
                if (hi <= lo) continue;
                int j;
                if (rng(3)) {
                    int w = 1 + (int)rng(14);
                    j = rng(2) ? i + w : i - w;
                    if (j < lo) j = lo;
                    if (j > hi) j = hi;
                } else {
                    j = lo + (int)rng(hi - lo + 1);
                }
                if (j == i) continue;
                int lo_w = std::min(i, j), hi_w = std::max(i, j);
                int ab = live_before(lo_w);
                double s0 = 0.0;
                for (int p = lo_w; p <= hi_w; ++p) s0 += phi(live_c[p]);
                rot(i, j);
                double s1 = window_eval(lo_w, hi_w, ab);
                if (s1 <= s0 || rng.u01() < std::exp((s0 - s1) / T)) {
                    cur += s1 - s0;
                    for (int p = lo_w; p <= hi_w; ++p) pos[seq[p]] = p;
                    if (cur < 4.0) {
                        bool feas = true;
                        for (int p = 0; p < n; ++p) if (live_c[p] + 1 > R) { feas = false; break; }
                        if (feas && emit_registers(seq, ch, out)) return true;
                    }
                } else {
                    rot(j, i);
                    window_eval(lo_w, hi_w, ab);
                }
            }
        }
        return false;
    }
};
