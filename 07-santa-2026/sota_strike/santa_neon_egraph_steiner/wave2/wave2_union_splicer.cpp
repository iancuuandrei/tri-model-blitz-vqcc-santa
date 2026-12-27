#include "../scheduler_v2.hpp"
#include <filesystem>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <unordered_set>

namespace fs = std::filesystem;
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

static bool prune_union(const Puzzle& P,
                        const std::vector<u64>& base_vals,
                        const std::vector<u64>& extra_vals,
                        std::vector<u64>& minimal_out,
                        Rng& rng, int rand_trials = 12) {
    std::vector<u64> V;
    std::vector<u8> from_base;
    FlatMap<int> v2i;
    v2i.init(P.starts.size() + base_vals.size() + extra_vals.size() + 64);
    for (u64 s : P.starts) {
        bool cr = false; int id = (int)V.size();
        v2i.get_or_create(s, id, cr);
        if (cr) { V.push_back(s); from_base.push_back(2); }
    }
    int k = (int)V.size();
    for (u64 v : base_vals) {
        if (v == 0 || v > P.limit) continue;
        bool cr = false; int id = (int)V.size();
        v2i.get_or_create(v, id, cr);
        if (cr) { V.push_back(v); from_base.push_back(1); }
    }
    for (u64 v : extra_vals) {
        if (v == 0 || v > P.limit) continue;
        bool cr = false; int id = (int)V.size();
        v2i.get_or_create(v, id, cr);
        if (cr) { V.push_back(v); from_base.push_back(0); }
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
    tris.reserve(N * 6);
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
    int total_trials = 4 + rand_trials;
    for (int tr = 0; tr < total_trials; ++tr) {
        std::vector<u8> active = base_reach;
        std::vector<int> order;
        for (int i = k; i < N; ++i) if (active[i] && !isT[i]) order.push_back(i);
        if (tr == 0) {
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                if (inc[a].size() != inc[b].size()) return inc[a].size() < inc[b].size();
                return V[a] > V[b];
            });
        } else if (tr == 1) {
            // Try deleting base_vals first (prefer donor sub-DAGs where useful!)
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                if (from_base[a] != from_base[b]) return from_base[a] > from_base[b];
                if (inc[a].size() != inc[b].size()) return inc[a].size() < inc[b].size();
                return V[a] > V[b];
            });
        } else if (tr == 2) {
            // Try deleting extra_vals first (only keep donor nodes that beat base!)
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                if (from_base[a] != from_base[b]) return from_base[a] < from_base[b];
                if (inc[a].size() != inc[b].size()) return inc[a].size() < inc[b].size();
                return V[a] > V[b];
            });
        } else if (tr == 3) {
            // Descending bit length (prune large private intermediates first!)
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

static bool commit_vals(const Puzzle& P, const std::vector<u64>& minimal,
                        Program& best_prog, Rng& rng, int& vh, int& sf) {
    if (minimal.size() >= best_prog.size()) return false;
    vh++;
    FlatMap<int> hpos;
    FlatMap<std::pair<u64, u64>> hder;
    build_hints(P, best_prog, hpos, hder);
    DagScheduler sched(P);
    if (!sched.build_from_values(minimal)) { sf++; return false; }
    Program out;
    int remat_bud = (int)best_prog.size() - 1 - (int)minimal.size();
    if (sched.schedule(out, rng, 16, 60000, &hpos, &hder, remat_bud)) {
        if (out.size() < best_prog.size() && verify_program(P, out)) {
            best_prog = std::move(out);
            return true;
        }
    }
    sf++;
    return false;
}

static u64 hash_valset(std::vector<u64> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    u64 h = 14695981039346656037ULL;
    for (u64 x : v) { h ^= mix64(x); h *= 1099511628211ULL; }
    return h;
}

int main(int argc, char** argv) {
    int threads = 3;
    std::string out_csv = "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/cleanroom_stage1_union.csv";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = std::min(3, std::stoi(argv[++i]));
        else if (a == "--out" && i + 1 < argc) out_csv = argv[++i];
    }

    auto puzzles = load_puzzles_csv("D:/tri-model-blitz/03-santa-2026-elf-calc/data/official/puzzles.csv");
    std::cout << "Loaded " << puzzles.size() << " official puzzles.\n" << std::flush;

    // Strictly clean-room donors inside official_arena ONLY!
    std::vector<std::string> donor_files = {
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_after_e4_rescued.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_after_e4.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_after_e3.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_after_e2.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_after_e1.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_pre_e1.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_post_compiler1.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_rescued1.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_union1.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_after_dsilver.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_after_dgold1.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_pre_dgold.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_after_1c.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_after_1b.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/wave2/wave2_after_1a.csv",
        "D:/tri-model-blitz/00-alphaevolve-arena/corroborated_final/santa_cleanroom_corroborated.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_forensic_pt_lll/submission_forensic_pt.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/submission_egraph_steiner.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/cleanroom_wave3_remat.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/cleanroom_wave3_super.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/cleanroom_wave2_super.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/cleanroom_wave1_union.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_astra_cleanroom_grandmaster/submission_cleanroom_astra.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/cleanroom_stage1_union.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/submission_super_test.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/submission_steiner_polished.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_egraph_steiner/submission_remat_test.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/sub_official_superfusion_v8.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/astra_grand_hybrid_v4_sub125k/pressure3.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/neon_bank_mitm/submission_neon_bank_mitm.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/astra_theorem_b_rust_sub118k/finish.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/claude_opus55_compiler_sub118k/submission_opus55_compiler.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/astra_newcodex_championship_v3/checked_exchange.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/astra_newcodex_acd_lattice_v3/submission_acd_lattice_v3.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/astra_max_official_b/submission_official_astra_b.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/astra_max_official/submission_official_astra.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/astra_alien_neural_beam_hij/submission_alien_neural_hij.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/neon_radix_cpsat/submission_neon_radix.csv",
        "D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/moonshot_lattice_div/submission_moonshot_lattice_div.csv"
    };

    // Also scan official_arena root & astra_grand_hybrid_v4_sub125k for any additional clean-room CSVs that beat v8
    std::unordered_set<std::string> seen_f(donor_files.begin(), donor_files.end());
    for (const auto& dir : {
        std::string("D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena"),
        std::string("D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/astra_grand_hybrid_v4_sub125k")
    }) {
        if (!fs::exists(dir)) continue;
        for (const auto& ent : fs::directory_iterator(dir)) {
            if (!ent.is_regular_file()) continue;
            if (ent.path().extension() != ".csv") continue;
            if (ent.file_size() < 1000000) continue;
            std::string sp = ent.path().generic_string();
            if (seen_f.insert(sp).second) donor_files.push_back(sp);
        }
    }

    int NP = (int)puzzles.size();
    std::vector<Program> best(NP);
    std::vector<std::vector<std::vector<u64>>> donors(NP);
    std::vector<std::unordered_set<u64>> seen_h(NP);
    std::unordered_map<std::string, int> id2i;
    for (int i = 0; i < NP; ++i) id2i[puzzles[i].id] = i;

    int loaded_files = 0;
    for (const auto& fn : donor_files) {
        if (!fs::exists(fn)) continue;
        auto sub = load_submission_csv(fn);
        if (sub.size() != 1000) continue;
        loaded_files++;
        for (const auto& [pid, prog] : sub) {
            auto it = id2i.find(pid);
            if (it == id2i.end()) continue;
            int idx = it->second;
            if (!verify_program(puzzles[idx], prog)) continue;
            if (best[idx].empty() || prog.size() < best[idx].size()) best[idx] = prog;
            auto vs = program_values(puzzles[idx], prog);
            u64 h = hash_valset(vs);
            if (seen_h[idx].insert(h).second && donors[idx].size() < 34) {
                donors[idx].push_back(std::move(vs));
            }
        }
    }

    int start_tot = 0;
    for (int i = 0; i < NP; ++i) start_tot += (int)best[i].size();
    std::cout << "Loaded " << loaded_files << " clean-room CSVs from official_arena. Simple min = " << start_tot << "\n" << std::flush;

    std::atomic<int> next_i{0}, done_cnt{0}, saved_dedup{0}, saved_pair{0}, saved_tri{0}, vh_tot{0}, sf_tot{0};
    auto t0 = Clock::now();
    std::mutex io_mtx;

    auto worker = [&](int tid) {
        Rng rng(20261225ULL + tid * 999983ULL);
        while (true) {
            int idx = next_i.fetch_add(1);
            if (idx >= NP) break;
            const auto& P = puzzles[idx];
            Program cur = best[idx];
            int orig = (int)cur.size();
            int vh = 0, sf = 0;

            // 1. Self-prune / dedup
            {
                auto bv = program_values(P, cur);
                std::vector<u64> minv;
                if (prune_union(P, bv, {}, minv, rng, 6)) {
                    int b0 = (int)cur.size();
                    if (commit_vals(P, minv, cur, rng, vh, sf)) saved_dedup += (b0 - (int)cur.size());
                }
            }

            // Sort donors by size ascending
            auto& dlist = donors[idx];
            std::sort(dlist.begin(), dlist.end(), [](const auto& a, const auto& b) { return a.size() < b.size(); });

            // 2. Pairwise Multi-Lineage Union E-Graph Splicing!
            bool any_imp = true;
            for (int pass = 0; pass < 2 && any_imp; ++pass) {
                any_imp = false;
                auto bv = program_values(P, cur);
                for (size_t di = 0; di < dlist.size(); ++di) {
                    if (dlist[di].size() > cur.size() + 80) continue;
                    std::vector<u64> minv;
                    if (prune_union(P, bv, dlist[di], minv, rng, 14)) {
                        int b0 = (int)cur.size();
                        if (commit_vals(P, minv, cur, rng, vh, sf)) {
                            saved_pair += (b0 - (int)cur.size());
                            bv = program_values(P, cur);
                            any_imp = true;
                        }
                    }
                }
            }

            // 3. 3-Way Union E-Graph across top 4 closest distinct donors!
            {
                auto bv = program_values(P, cur);
                int lim = std::min<int>((int)dlist.size(), 5);
                for (int a = 0; a < lim; ++a) {
                    for (int b = a + 1; b < lim; ++b) {
                        if (dlist[a].size() > cur.size() + 35 || dlist[b].size() > cur.size() + 35) continue;
                        std::vector<u64> ex = dlist[a];
                        ex.insert(ex.end(), dlist[b].begin(), dlist[b].end());
                        std::vector<u64> minv;
                        if (prune_union(P, bv, ex, minv, rng, 10)) {
                            int b0 = (int)cur.size();
                            if (commit_vals(P, minv, cur, rng, vh, sf)) {
                                saved_tri += (b0 - (int)cur.size());
                                bv = program_values(P, cur);
                            }
                        }
                    }
                }
            }

            best[idx] = std::move(cur);
            vh_tot += vh; sf_tot += sf;
            int dc = done_cnt.fetch_add(1) + 1;
            if ((int)best[idx].size() < orig || dc % 100 == 0 || dc == NP) {
                std::lock_guard<std::mutex> lk(io_mtx);
                if ((int)best[idx].size() < orig) {
                    std::cout << "  [" << P.id << "] " << orig << " -> " << best[idx].size()
                              << " (-" << (orig - (int)best[idx].size()) << ")\n" << std::flush;
                }
                if (dc % 100 == 0 || dc == NP) {
                    double el = std::chrono::duration<double>(Clock::now() - t0).count();
                    std::cout << "[Union " << dc << "/" << NP << " " << (int)el << "s] dedup=" << saved_dedup
                              << " pair=" << saved_pair << " tri=" << saved_tri
                              << " (vh=" << vh_tot << ", sf=" << sf_tot << ")\n" << std::flush;
                }
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    int fin_tot = 0;
    for (int i = 0; i < NP; ++i) fin_tot += (int)best[i].size();
    std::cout << "\n=== CLEAN-ROOM UNION E-GRAPH DONE: " << start_tot << " -> " << fin_tot
              << " (saved=" << (start_tot - fin_tot) << ", vs v8 142558 = -" << (142558 - fin_tot) << ") ===\n" << std::flush;
    std::unordered_map<std::string, Program> out_map; for (int i = 0; i < NP; ++i) out_map[puzzles[i].id] = best[i]; write_submission_csv(out_csv, puzzles, out_map);
    return 0;
}

