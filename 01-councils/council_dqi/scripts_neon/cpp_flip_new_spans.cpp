#include <bits/stdc++.h>
using namespace std;

struct Term { uint32_t u, v, w; };

static int NIN = 12, NOUT = 24;
static uint32_t target_mat[24][24];

bool verify_terms(const vector<Term>& T) {
    uint32_t got[24][24] = {};
    for (auto &t : T) {
        for (int i = 0; i < NIN; ++i) if ((t.u >> i) & 1)
            for (int j = 0; j < NIN; ++j) if ((t.v >> j) & 1)
                got[i][j] ^= t.w;
    }
    for (int i = 0; i < NIN; ++i)
        for (int j = 0; j < NIN; ++j)
            if (got[i][j] != target_mat[i][j]) return false;
    return true;
}

bool reduce_exact(vector<Term>& T) {
    bool changed = false;
    while (true) {
        bool step = false;
        for (size_t i = 0; i < T.size(); ) {
            if (!T[i].u || !T[i].v || !T[i].w) { T[i] = T.back(); T.pop_back(); step = true; changed = true; }
            else ++i;
        }
        int n = (int)T.size();
        for (int i = 0; i < n && !step; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (T[i].u == T[j].u && T[i].v == T[j].v) { T[i].w ^= T[j].w; T[j] = T.back(); T.pop_back(); step = true; changed = true; break; }
                if (T[i].u == T[j].u && T[i].w == T[j].w) { T[i].v ^= T[j].v; T[j] = T.back(); T.pop_back(); step = true; changed = true; break; }
                if (T[i].v == T[j].v && T[i].w == T[j].w) { T[i].u ^= T[j].u; T[j] = T.back(); T.pop_back(); step = true; changed = true; break; }
            }
        }
        if (!step) break;
    }
    return changed;
}

void run_seed(const string& in_path, const string& out_path, int n_in, int n_out, double budget_sec, uint64_t seed_val) {
    NIN = n_in; NOUT = n_out;
    ifstream fin(in_path);
    int m; fin >> m;
    vector<Term> init(m);
    for (int i = 0; i < m; ++i) fin >> init[i].u >> init[i].v >> init[i].w;
    memset(target_mat, 0, sizeof(target_mat));
    for (auto &t : init)
        for (int i = 0; i < NIN; ++i) if ((t.u >> i) & 1)
            for (int j = 0; j < NIN; ++j) if ((t.v >> j) & 1)
                target_mat[i][j] ^= t.w;
    assert(verify_terms(init));
    vector<Term> best = init;
    reduce_exact(best);
    vector<vector<Term>> pool = {best};
    mt19937_64 rng(seed_val);
    auto t0 = chrono::steady_clock::now();
    uint64_t flips = 0, plus_ops = 0, restarts = 0;

    while (chrono::duration<double>(chrono::steady_clock::now() - t0).count() < budget_sec) {
        restarts++;
        vector<Term> cur = pool[rng() % pool.size()];
        // 30% chance to do a Plus-transition (+1 rank, then walk back down!) to escape local flip-graph components!
        if (restarts % 3 == 0 && cur.size() >= 3) {
            int i = rng() % cur.size(), j = rng() % cur.size();
            if (i != j) {
                // Split along random axis: T_i + T_j -> (u_i, v_i^v_j, w_i) + (u_i^u_j, v_j, w_i^w_j) + ... standard Kauers-Moosbauer Plus!
                // Exact Plus identity: u1 x v1 x w1 + u2 x v2 x w2
                // = (u1^u2) x v1 x w1 + u2 x (v1^v2) x w1 + u2 x v2 x (w1^w2)
                Term a = cur[i], b = cur[j];
                Term t1{a.u ^ b.u, a.v, a.w};
                Term t2{b.u, a.v ^ b.v, a.w};
                Term t3{b.u, b.v, a.w ^ b.w};
                cur[i] = t1; cur[j] = t2; cur.push_back(t3);
                reduce_exact(cur);
                plus_ops++;
            }
        }
        int walk_len = 8000;
        for (int step = 0; step < walk_len; ++step) {
            int n = (int)cur.size();
            vector<tuple<int,int,int>> moves;
            moves.reserve(64);
            for (int i = 0; i < n; ++i) {
                uint32_t ui = cur[i].u, vi = cur[i].v, wi = cur[i].w;
                for (int j = i + 1; j < n; ++j) {
                    if (ui == cur[j].u) moves.emplace_back(0, i, j);
                    if (vi == cur[j].v) moves.emplace_back(1, i, j);
                    if (wi == cur[j].w) moves.emplace_back(2, i, j);
                }
            }
            if (moves.empty()) break;
            auto [ax, i, j] = moves[rng() % moves.size()];
            int ori = rng() & 1;
            if (ax == 0) { if (ori) { cur[i].v ^= cur[j].v; cur[j].w ^= cur[i].w; } else { cur[j].v ^= cur[i].v; cur[i].w ^= cur[j].w; } }
            else if (ax == 1) { if (ori) { cur[i].u ^= cur[j].u; cur[j].w ^= cur[i].w; } else { cur[j].u ^= cur[i].u; cur[i].w ^= cur[j].w; } }
            else { if (ori) { cur[i].u ^= cur[j].u; cur[j].v ^= cur[i].v; } else { cur[j].u ^= cur[i].u; cur[i].v ^= cur[j].v; } }
            flips++;
            bool hit = (!cur[i].u || !cur[i].v || !cur[i].w || !cur[j].u || !cur[j].v || !cur[j].w);
            if (!hit) {
                for (int k = 0; k < n; ++k) {
                    if (k != i && ((cur[k].u == cur[i].u) + (cur[k].v == cur[i].v) + (cur[k].w == cur[i].w) >= 2)) { hit = true; break; }
                    if (k != j && ((cur[k].u == cur[j].u) + (cur[k].v == cur[j].v) + (cur[k].w == cur[j].w) >= 2)) { hit = true; break; }
                }
            }
            if (hit) reduce_exact(cur);
            if (cur.size() < best.size()) {
                assert(verify_terms(cur));
                best = cur;
                pool.clear(); pool.push_back(best);
                double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                cout << "  [NEW BEST] " << in_path.substr(in_path.find_last_of("/\\")+1)
                     << " -> rank=" << best.size() << " at " << fixed << setprecision(2) << el
                     << "s (flips=" << flips << ", plus=" << plus_ops << ")" << endl;
            } else if (cur.size() == best.size() && step == walk_len - 1 && pool.size() < 24) {
                pool.push_back(cur);
            }
        }
    }
    assert(verify_terms(best));
    cout << "[DONE] " << in_path.substr(in_path.find_last_of("/\\")+1)
         << ": start=" << m << " -> best=" << best.size()
         << " (flips=" << flips << ", plus=" << plus_ops << ", restarts=" << restarts << ", verified=1)" << endl;
    ofstream fout(out_path);
    fout << best.size() << "\n";
    for (auto &t : best) fout << t.u << " " << t.v << " " << t.w << "\n";
}

int main() {
    string dir = "D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/";
    run_seed(dir + "paired_new63_inf.txt", dir + "paired_new63_inf_best.txt", 12, 24, 10.0, 101);
    run_seed(dir + "paired_new63_0.txt",   dir + "paired_new63_0_best.txt",   12, 24, 10.0, 202);
    run_seed(dir + "paired_f16_76.txt",    dir + "paired_f16_76_best.txt",    12, 24, 10.0, 303);
    run_seed(dir + "mul12_f4_42.txt",      dir + "mul12_f4_42_best.txt",      12, 12,  8.0, 404);
    run_seed(dir + "mul24_f8_99.txt",      dir + "mul24_f8_99_best.txt",      24, 24, 10.0, 505);
    return 0;
}
