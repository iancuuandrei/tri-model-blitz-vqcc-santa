#include "../scheduler_v2.hpp"
#include <thread>
#include <mutex>
#include <atomic>
#include <sstream>
#include <unordered_set>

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

// Multi-Op Iterative LLVM Register Rematerialization (duplicates 1..max_remat cheap ops across peak!)
// Works even when operands are NOT live at first_after if extending them doesn't raise peak,
// OR when a value can be derived from starts / long-lived values!
static bool multi_op_remat_schedule(const Puzzle& P, const std::vector<u64>& nonstarts,
                                    Program& out, Rng& rng, int max_len, int& peak_diag,
                                    const FlatMap<int>* hpos = nullptr,
                                    const FlatMap<std::pair<u64, u64>>* hder = nullptr) {
    DagScheduler ds(P);
    if (!ds.build_from_values(nonstarts)) { peak_diag = 999; return false; }
    // 1. Try direct 0-remat schedule via scheduler_v2 AND capture annealed minimum-overflow (best_seq, best_ch)!
    std::vector<int> ann_seq, ann_ch;
    if (ds.schedule(out, rng, 14, 55000, hpos, hder, 0, &ann_seq, &ann_ch) && (int)out.size() <= max_len) {
        peak_diag = 48;
        return true;
    }

    int max_remat = max_len - ds.n;
    if (max_remat <= 0) { peak_diag = 50; return false; }

    // 2. Start from annealed (ann_seq, ann_ch) if available (often peak=49 with 1-3 overflow slots!)
    std::vector<int> best_seq = ann_seq, best_ch = ann_ch;
    int best_peak = 999;
    if (!best_seq.empty()) {
        std::vector<int> l0, lv0; int ov0 = 0; double p0 = 0;
        best_peak = ds.eval_liveness(best_seq, best_ch, l0, lv0, ov0, p0);
    }
    if (best_seq.empty()) {
    // Fallback cone_greedy if annealed failed to build
    std::vector<int> ch(ds.N, -1), seq, last, live_c;
    double best_pen = 1e18;
    for (int rst = 0; rst < 10; ++rst) {
        // Pick acyclic derivations
        ch.assign(ds.N, -1);
        std::vector<u8> done(ds.N, 0);
        for (int i = 0; i < ds.k; ++i) done[i] = 1;
        std::vector<int> todo;
        for (int x = ds.k; x < ds.N; ++x) todo.push_back(x);
        while (!todo.empty()) {
            bool any = false;
            for (size_t i = todo.size(); i > 1; --i) std::swap(todo[i - 1], todo[rng(i)]);
            for (size_t q = 0; q < todo.size(); ++q) {
                int x = todo[q];
                int pick = -1, nd = 0;
                for (int j = 0; j < (int)ds.opts[x].size(); ++j) {
                    const auto& e = ds.opts[x][j];
                    if (done[e.a] && done[e.b] && rng(++nd) == 0) pick = j;
                }
                if (pick >= 0) {
                    ch[x] = pick; done[x] = 1;
                    todo[q] = todo.back(); todo.pop_back(); --q; any = true;
                }
            }
            if (!any) break;
        }
        if (!todo.empty()) continue;

        // Cone-greedy order
        std::vector<std::vector<int>> users(ds.N);
        for (int x = ds.k; x < ds.N; ++x) {
            const auto& e = ds.opts[x][ch[x]];
            users[e.a].push_back(x);
            if (e.b != e.a) users[e.b].push_back(x);
        }
        std::vector<int> rem(ds.N, 0);
        for (int i = 0; i < ds.N; ++i) rem[i] = (int)users[i].size();
        std::fill(done.begin(), done.end(), 0);
        for (int i = 0; i < ds.k; ++i) done[i] = 1;
        std::vector<int> sinks;
        for (int x = ds.k; x < ds.N; ++x) if (ds.is_target[x] || users[x].empty()) sinks.push_back(x);
        seq.clear();
        auto emit = [&](auto& self, int x) -> void {
            if (done[x]) return;
            const auto& e = ds.opts[x][ch[x]];
            self(self, e.a); self(self, e.b);
            done[x] = 1; seq.push_back(x);
            rem[e.a]--; if (e.b != e.a) rem[e.b]--;
        };
        std::vector<int> cone, dec(ds.N, 0), mk(ds.N, 0), stk, touched; int ms = 0;
        while (!sinks.empty()) {
            int bi = -1; double bs = 1e18;
            for (int i = 0; i < (int)sinks.size(); ++i) {
                int t = sinks[i];
                if (done[t]) { sinks[i] = sinks.back(); sinks.pop_back(); --i; continue; }
                cone.clear(); stk.clear(); ++ms;
                stk.push_back(t); mk[t] = ms;
                while (!stk.empty()) {
                    int x = stk.back(); stk.pop_back(); cone.push_back(x);
                    const auto& e = ds.opts[x][ch[x]];
                    for (int y : {e.a, e.b}) if (!done[y] && mk[y] != ms) { mk[y] = ms; stk.push_back(y); }
                }
                int net = 0; touched.clear();
                for (int x : cone) {
                    const auto& e = ds.opts[x][ch[x]];
                    if (!dec[e.a]++) touched.push_back(e.a);
                    if (e.b != e.a && !dec[e.b]++) touched.push_back(e.b);
                }
                for (int y : touched) if (done[y] && rem[y] == dec[y]) net--;
                for (int x : cone) if (rem[x] > dec[x]) net++;
                for (int y : touched) dec[y] = 0;
                double s = net + 0.02 * (double)cone.size() + 0.5 * rng.u01();
                if (s < bs) { bs = s; bi = i; }
            }
            if (bi < 0) break;
            emit(emit, sinks[bi]);
        }
        for (int x = ds.k; x < ds.N; ++x) if (!done[x]) emit(emit, x);

        int ov = 0; double pen = 0;
        int pk = ds.eval_liveness(seq, ch, last, live_c, ov, pen);
        if (pk < best_peak || (pk == best_peak && pen < best_pen)) {
            best_peak = pk; best_pen = pen; best_seq = seq; best_ch = ch;
        }
    }
    }
    peak_diag = best_peak;
    if (best_seq.empty()) return false;

    // 3. Iterative Multi-Op LLVM Register Rematerialization (up to max_remat duplicates!)
    // Maintain a dynamic sequence of (node_id, ENode) where node_id can grow beyond ds.N!
    struct DynOp { int id; DagScheduler::ENode e; };
    std::vector<DynOp> ops;
    ops.reserve(ds.n + max_remat);
    for (int x : best_seq) ops.push_back({x, ds.opts[x][best_ch[x]]});
    int next_id = ds.N;

    auto eval_dyn = [&](const std::vector<DynOp>& cur_ops, int tot_ids,
                        std::vector<int>& dlast, std::vector<int>& dlive, int& peak_out, int& ov_cnt) {
        int m = (int)cur_ops.size();
        dlast.assign(tot_ids, -1);
        for (int i = 0; i < m; ++i) { dlast[cur_ops[i].e.a] = i; dlast[cur_ops[i].e.b] = i; }
        int a = 0;
        for (int i = 0; i < ds.k; ++i) if (dlast[i] >= 0) ++a;
        peak_out = a; ov_cnt = 0;
        dlive.assign(m, 0);
        for (int i = 0; i < m; ++i) {
            const auto& e = cur_ops[i].e;
            int die = (dlast[e.a] == i) + (e.b != e.a && dlast[e.b] == i);
            int bw = a - die;
            dlive[i] = bw;
            if (bw + 1 > peak_out) peak_out = bw + 1;
            if (bw + 1 > ds.R) ov_cnt += (bw + 1 - ds.R);
            a = bw + (dlast[cur_ops[i].id] > i ? 1 : 0);
        }
    };

    for (int step = 0; step <= max_remat; ++step) {
        std::vector<int> dlast, dlive; int pk = 0, ovc = 0;
        eval_dyn(ops, next_id, dlast, dlive, pk, ovc);
        peak_diag = std::min(peak_diag, pk);
        if (ovc == 0) {
            // Emit 48-reg program!
            int m = (int)ops.size();
            std::vector<int> reg_of(next_id, -1);
            u64 fmask = (1ULL << ds.R) - 1ULL;
            for (size_t si = 0; si < P.starts.size(); ++si) {
                int nid = -1;
                for (int q = 0; q < ds.k; ++q) if (ds.val[q] == P.starts[si]) { nid = q; break; }
                if (nid >= 0 && reg_of[nid] < 0 && dlast[nid] >= 0) {
                    reg_of[nid] = (int)si; fmask &= ~(1ULL << si);
                }
            }
            Program cand; cand.reserve(m);
            bool ok = true;
            for (int i = 0; i < m; ++i) {
                const auto& e = ops[i].e;
                int ra = reg_of[e.a], rb = reg_of[e.b];
                if (ra < 0 || rb < 0) { ok = false; break; }
                if (dlast[e.a] == i) { fmask |= (1ULL << ra); reg_of[e.a] = -1; }
                if (e.b != e.a && dlast[e.b] == i) { fmask |= (1ULL << rb); reg_of[e.b] = -1; }
                int rd;
                if (dlast[ops[i].id] < 0) rd = fmask ? __builtin_ctzll(fmask) : 0;
                else {
                    if (!fmask) { ok = false; break; }
                    rd = __builtin_ctzll(fmask); fmask &= ~(1ULL << rd); reg_of[ops[i].id] = rd;
                }
                cand.push_back({e.op, (u8)ra, (u8)rb, (u8)rd});
            }
            if (ok && verify_program(P, cand)) { out = std::move(cand); return true; }
            return false;
        }
        if (step == max_remat) break;

        // Pick best rematerialization (v, split_idx) that strictly reduces ovc (and peak)!
        int m = (int)ops.size();
        std::vector<int> pos_of(next_id, -1);
        for (int i = 0; i < m; ++i) pos_of[ops[i].id] = i;
        std::vector<std::vector<int>> use_pos(next_id);
        for (int i = 0; i < m; ++i) {
            use_pos[ops[i].e.a].push_back(i);
            if (ops[i].e.b != ops[i].e.a) use_pos[ops[i].e.b].push_back(i);
        }
        int best_pk = pk, best_ov = ovc;
        std::vector<DynOp> best_next;
        // Find peak position
        int p_hot = 0;
        for (int i = 0; i < m; ++i) if (dlive[i] > dlive[p_hot]) p_hot = i;

        for (int i = 0; i < p_hot; ++i) {
            int vid = ops[i].id;
            if (dlast[vid] <= p_hot) continue;
            auto ev = ops[i].e;
            // Find first use after p_hot
            int first_after = -1;
            for (int up : use_pos[vid]) if (up > p_hot) { first_after = up; break; }
            if (first_after < 0) continue;
            // Operands must already be defined before first_after (always true since i < first_after!)
            // Test inserting clone right before first_after!
            std::vector<DynOp> cand_ops; cand_ops.reserve(m + 1);
            for (int q = 0; q < first_after; ++q) cand_ops.push_back(ops[q]);
            cand_ops.push_back({next_id, ev});
            for (int q = first_after; q < m; ++q) {
                DynOp d = ops[q];
                if (d.e.a == vid) d.e.a = next_id;
                if (d.e.b == vid) d.e.b = next_id;
                cand_ops.push_back(d);
            }
            std::vector<int> tl, tlv; int tpk = 0, tov = 0;
            eval_dyn(cand_ops, next_id + 1, tl, tlv, tpk, tov);
            if (tov < best_ov || (tov == best_ov && tpk < best_pk)) {
                best_ov = tov; best_pk = tpk; best_next = std::move(cand_ops);
            }
        }
        if (best_next.empty()) break;
        ops = std::move(best_next);
        next_id++;
    }
    return false;
}

// Fast minimal closure union pruner
static bool prune_union(const Puzzle& P, const std::vector<u64>& base_vals,
                        const std::vector<u64>& extra_vals, std::vector<u64>& out_min,
                        Rng& rng, int trials = 16) {
    std::vector<u64> V; std::vector<u8> fb;
    FlatMap<int> v2i; v2i.init(P.starts.size() + base_vals.size() + extra_vals.size() + 64);
    for (u64 s : P.starts) { bool cr=false; int id=(int)V.size(); v2i.get_or_create(s, id, cr); if (cr) { V.push_back(s); fb.push_back(2); } }
    int k = (int)V.size();
    for (u64 v : base_vals) if (v >= 1 && v <= P.limit) { bool cr=false; int id=(int)V.size(); v2i.get_or_create(v, id, cr); if (cr) { V.push_back(v); fb.push_back(1); } }
    for (u64 v : extra_vals) if (v >= 1 && v <= P.limit) { bool cr=false; int id=(int)V.size(); v2i.get_or_create(v, id, cr); if (cr) { V.push_back(v); fb.push_back(0); } }
    int N = (int)V.size();
    std::vector<u8> isT(N, 0); std::vector<int> tids;
    for (u64 t : P.targets) { int* p = v2i.find(t); if (!p) return false; isT[*p] = 1; if (*p >= k) tids.push_back(*p); }
    struct Tri { int a, b, c; }; std::vector<Tri> tris; tris.reserve(N * 6);
    std::vector<std::vector<int>> inc(N); u64 L = P.limit;
    int* op = v2i.find(1); int oid = (op && *op >= k) ? *op : -1;
    for (int i = 0; i < N; ++i) {
        u64 a = V[i];
        for (int j = i; j < N; ++j) {
            u64 b = V[j];
            if (a <= L - b) if (int* sp = v2i.find(a + b)) { int tid=(int)tris.size(); tris.push_back({i,j,*sp}); inc[i].push_back(tid); if (j!=i) inc[j].push_back(tid); inc[*sp].push_back(tid); }
            if (a > 1 && b > 1 && (u128)a * b <= L) if (int* pp = v2i.find(a * b)) { int tid=(int)tris.size(); tris.push_back({i,j,*pp}); inc[i].push_back(tid); if (j!=i) inc[j].push_back(tid); inc[*pp].push_back(tid); }
        }
    }
    int T = (int)tris.size(); std::vector<int> tx(T); for (int t=0;t<T;++t) tx[t]=tris[t].a^tris[t].b^tris[t].c;
    std::vector<int> rem(T), que(N); std::vector<u8> tk(T), vis(N);
    auto ok = [&](const std::vector<u8>& act, std::vector<u8>& rch) -> bool {
        std::copy(tx.begin(), tx.end(), rem.begin()); std::fill(tk.begin(), tk.end(), 0); std::fill(vis.begin(), vis.end(), 0);
        int qh=0, qt=0; for (int i=0;i<k;++i){ vis[i]=1; que[qt++]=i; }
        if (oid>=0 && act[oid] && !vis[oid]) { vis[oid]=1; que[qt++]=oid; }
        while (qh < qt) {
            int v = que[qh++];
            for (int t : inc[v]) {
                u8 c = ++tk[t]; rem[t] ^= v;
                if (c == 2) { int w = rem[t]; if (act[w] && !vis[w]) { vis[w]=1; que[qt++]=w; } }
                else if (c == 1 && tris[t].a == tris[t].b && v == tris[t].a) { int w = tris[t].c; if (act[w] && !vis[w]) { vis[w]=1; que[qt++]=w; } }
            }
        }
        for (int tid : tids) if (!vis[tid]) return false;
        rch = vis; return true;
    };
    std::vector<u8> ba(N, 1), br; if (!ok(ba, br)) return false;
    int bsz = 1e9; std::vector<u8> bset;
    for (int tr = 0; tr < trials; ++tr) {
        std::vector<u8> act = br; std::vector<int> ord;
        for (int i=k;i<N;++i) if (act[i] && !isT[i]) ord.push_back(i);
        if (tr == 0) std::sort(ord.begin(), ord.end(), [&](int a, int b){ return fb[a]!=fb[b] ? fb[a]>fb[b] : inc[a].size()<inc[b].size(); });
        else if (tr == 1) std::sort(ord.begin(), ord.end(), [&](int a, int b){ return fb[a]!=fb[b] ? fb[a]<fb[b] : inc[a].size()<inc[b].size(); });
        else if (tr == 2) std::sort(ord.begin(), ord.end(), [&](int a, int b){ return inc[a].size()<inc[b].size(); });
        else for (size_t i=ord.size(); i>1; --i) std::swap(ord[i-1], ord[rng(i)]);
        std::vector<u8> tmp;
        for (int u : ord) { if (!act[u]) continue; act[u]=0; if (ok(act, tmp)) act=tmp; else act[u]=1; }
        int sz=0; for (int i=k;i<N;++i) if (act[i]) ++sz;
        if (sz < bsz) { bsz=sz; bset=act; }
    }
    out_min.clear(); for (int i=k;i<N;++i) if (bset[i]) out_min.push_back(V[i]);
    return true;
}

int main(int argc, char** argv) {
    std::string in_csv, r_file, u_file, out_csv;
    int threads = 3;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in" && i+1<argc) in_csv = argv[++i];
        else if (a == "--rfile" && i+1<argc) r_file = argv[++i];
        else if (a == "--ufile" && i+1<argc) u_file = argv[++i];
        else if (a == "--out" && i+1<argc) out_csv = argv[++i];
        else if (a == "--threads" && i+1<argc) threads = std::min(3, std::stoi(argv[++i]));
    }
    auto puzzles = load_puzzles_csv("D:/tri-model-blitz/03-santa-2026-elf-calc/data/official/puzzles.csv");
    auto sub = load_submission_csv(in_csv);
    int NP = (int)puzzles.size();
    std::unordered_map<std::string, int> id2i;
    std::vector<Program> progs(NP);
    int start_tot = 0;
    for (int i = 0; i < NP; ++i) { id2i[puzzles[i].id] = i; progs[i] = sub[puzzles[i].id]; start_tot += (int)progs[i].size(); }

    // 1. Ingest scheduled R-records!
    int r_saved = 0, r_cnt = 0;
    if (!r_file.empty()) {
        std::ifstream f(r_file); std::string tag;
        while (f >> tag) {
            if (tag != "R") break;
            std::string pid; int s0, s1; f >> pid >> s0 >> s1;
            Program pr(s1);
            for (auto& I : pr) { std::string op; int a, b, d; f >> op >> a >> b >> d; I = {op[0], (u8)a, (u8)b, (u8)d}; }
            auto it = id2i.find(pid);
            if (it != id2i.end() && pr.size() < progs[it->second].size() && verify_program(puzzles[it->second], pr)) {
                r_saved += (int)progs[it->second].size() - (int)pr.size();
                progs[it->second] = std::move(pr);
                r_cnt++;
            }
        }
    }

    // 2. Load unscheduled U-records per puzzle!
    std::vector<std::vector<std::vector<u64>>> u_sets(NP);
    if (!u_file.empty()) {
        std::ifstream f(u_file); std::string line;
        while (std::getline(f, line)) {
            if (line.size() < 3 || line[0] != 'U') continue;
            std::istringstream is(line);
            std::string tag, pid; int s0, nv; is >> tag >> pid >> s0 >> nv;
            auto it = id2i.find(pid); if (it == id2i.end()) continue;
            std::vector<u64> vs(nv); for (int q = 0; q < nv; ++q) is >> vs[q];
            u_sets[it->second].push_back(std::move(vs));
        }
    }

    std::vector<int> work;
    for (int i = 0; i < NP; ++i) if (!u_sets[i].empty()) work.push_back(i);
    std::cout << "=== WAVE2 REMAT + UNION E-GRAPH RESCUER ===\n"
              << "Start=" << start_tot << " | R-wins=" << r_cnt << " (-" << r_saved << ") | U-puzzles=" << work.size() << "\n" << std::flush;

    std::atomic<size_t> next_w{0};
    std::atomic<int> u_remat_saved{0}, u_union_saved{0};
    std::mutex mtx;

    auto worker = [&](int tid) {
        Rng rng(90012026ULL + tid * 1000039ULL);
        while (true) {
            size_t wi = next_w.fetch_add(1);
            if (wi >= work.size()) break;
            int idx = work[wi];
            const auto& P = puzzles[idx];
            Program cur = progs[idx];
            int orig = (int)cur.size();
            auto& sets = u_sets[idx];
            std::sort(sets.begin(), sets.end(), [](const auto& a, const auto& b){ return a.size() < b.size(); });

            int best_pk = 999;
            // Try direct multi-op LLVM Remat on top 3 smallest U-sets!
            for (size_t si = 0; si < std::min<size_t>(sets.size(), 3); ++si) {
                if (sets[si].size() >= cur.size()) continue;
                Program cand; int pk = 999;
                if (multi_op_remat_schedule(P, sets[si], cand, rng, (int)cur.size() - 1, pk)) {
                    int sv = (int)cur.size() - (int)cand.size();
                    cur = std::move(cand);
                    u_remat_saved += sv;
                }
                best_pk = std::min(best_pk, pk);
            }

            // Try Union E-Graph Splicing (Incumbent U U-set) with warm-start hints + LLVM Remat!
            for (size_t si = 0; si < std::min<size_t>(sets.size(), 3); ++si) {
                auto bv = program_values(P, cur);
                std::vector<u64> umin;
                if (prune_union(P, bv, sets[si], umin, rng, 18) && umin.size() < cur.size()) {
                    FlatMap<int> hpos; FlatMap<std::pair<u64, u64>> hder;
                    build_hints(P, cur, hpos, hder);
                    Program cand; int pk = 999;
                    if (multi_op_remat_schedule(P, umin, cand, rng, (int)cur.size() - 1, pk, &hpos, &hder)) {
                        int sv = (int)cur.size() - (int)cand.size();
                        cur = std::move(cand);
                        u_union_saved += sv;
                    }
                    best_pk = std::min(best_pk, pk);
                }
            }

            progs[idx] = std::move(cur);
            std::lock_guard<std::mutex> lk(mtx);
            std::cout << "  [" << P.id << "] " << orig << " -> " << progs[idx].size()
                      << " (save=" << (orig - (int)progs[idx].size()) << ", minU=" << sets[0].size()
                      << ", best_peak_regs=" << best_pk << ")\n" << std::flush;
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    int fin_tot = 0;
    std::unordered_map<std::string, Program> out_map;
    for (int i = 0; i < NP; ++i) { fin_tot += (int)progs[i].size(); out_map[puzzles[i].id] = progs[i]; }
    std::cout << "=== RESCUE DONE: " << start_tot << " -> " << fin_tot
              << " (R=-" << r_saved << ", U_remat=-" << u_remat_saved << ", U_union=-" << u_union_saved << ") ===\n" << std::flush;
    if (!out_csv.empty()) write_submission_csv(out_csv, puzzles, out_map);
    return 0;
}

