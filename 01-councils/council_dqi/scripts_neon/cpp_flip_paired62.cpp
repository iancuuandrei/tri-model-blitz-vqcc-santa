#include <bits/stdc++.h>
using namespace std;

// High-speed GF(2) Flip-Graph + Plus-Transition + Exact Rank-Reduction for paired62 (12x12 -> 24)
// Optimizes (x*y, x*y^2) in GF(2^12) starting directly from #47's exact 62-term seed!
// Every -1 T here saves 798 Toffolis across #47 at Q = 889 (0 extra qubits)!

struct Term {
    uint32_t u, v, w; // u:12b, v:12b, w:24b
};

static uint32_t target_mat[12][12]; // target_mat[i][j] = 24-bit output for e_i x e_j

bool verify_terms(const vector<Term>& T) {
    uint32_t got[12][12] = {};
    for (auto &t : T) {
        for (int i = 0; i < 12; ++i) if ((t.u >> i) & 1)
            for (int j = 0; j < 12; ++j) if ((t.v >> j) & 1)
                got[i][j] ^= t.w;
    }
    for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 12; ++j)
            if (got[i][j] != target_mat[i][j]) return false;
    return true;
}

// Fast cleanup: remove zeros and merge any pair matching on 2 axes
bool reduce_exact(vector<Term>& T) {
    bool changed = false;
    while (true) {
        bool step = false;
        // remove zero terms
        for (size_t i = 0; i < T.size(); ) {
            if (!T[i].u || !T[i].v || !T[i].w) {
                T[i] = T.back(); T.pop_back(); step = true; changed = true;
            } else ++i;
        }
        // check pairwise collisions on 2 axes
        int n = (int)T.size();
        for (int i = 0; i < n && !step; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (T[i].u == T[j].u && T[i].v == T[j].v) {
                    T[i].w ^= T[j].w; T[j] = T.back(); T.pop_back(); step = true; changed = true; break;
                }
                if (T[i].u == T[j].u && T[i].w == T[j].w) {
                    T[i].v ^= T[j].v; T[j] = T.back(); T.pop_back(); step = true; changed = true; break;
                }
                if (T[i].v == T[j].v && T[i].w == T[j].w) {
                    T[i].u ^= T[j].u; T[j] = T.back(); T.pop_back(); step = true; changed = true; break;
                }
            }
        }
        if (!step) break;
    }
    return changed;
}

// Check for 1-step reduction opportunity: two terms with u_i==u_j where v_i^v_j or w_i^w_j matches a 3rd term!
// Also do full greedy merge scan if any 3-term triangle reduces rank by 1.
bool greedy_triangle_reduce(vector<Term>& T) {
    int n = (int)T.size();
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (T[i].u == T[j].u) {
                uint32_t v1 = T[i].v ^ T[j].v, w1 = T[i].w ^ T[j].w;
                for (int k = 0; k < n; ++k) if (k != i && k != j) {
                    if ((T[k].u == T[i].u && (T[k].v == v1 || T[k].w == w1)) ||
                        (T[k].v == v1 && T[k].w == T[i].w) ||
                        (T[k].v == T[j].v && T[k].w == w1) ||
                        (T[k].v == T[i].v && T[k].w == w1) ||
                        (T[k].v == v1 && T[k].w == T[j].w)) {
                        // Try both flip orientations
                        for (int ori = 0; ori < 2; ++ori) {
                            auto T2 = T;
                            if (ori == 0) { T2[i].v ^= T2[j].v; T2[j].w ^= T2[i].w; }
                            else          { T2[j].v ^= T2[i].v; T2[i].w ^= T2[j].w; }
                            if (reduce_exact(T2) && T2.size() < T.size()) { T = move(T2); return true; }
                        }
                    }
                }
            }
            if (T[i].v == T[j].v) {
                uint32_t u1 = T[i].u ^ T[j].u, w1 = T[i].w ^ T[j].w;
                for (int k = 0; k < n; ++k) if (k != i && k != j) {
                    if ((T[k].v == T[i].v && (T[k].u == u1 || T[k].w == w1)) ||
                        (T[k].u == u1 && (T[k].w == T[i].w || T[k].w == T[j].w)) ||
                        (T[k].w == w1 && (T[k].u == T[i].u || T[k].u == T[j].u))) {
                        for (int ori = 0; ori < 2; ++ori) {
                            auto T2 = T;
                            if (ori == 0) { T2[i].u ^= T2[j].u; T2[j].w ^= T2[i].w; }
                            else          { T2[j].u ^= T2[i].u; T2[i].w ^= T2[j].w; }
                            if (reduce_exact(T2) && T2.size() < T.size()) { T = move(T2); return true; }
                        }
                    }
                }
            }
            if (T[i].w == T[j].w) {
                uint32_t u1 = T[i].u ^ T[j].u, v1 = T[i].v ^ T[j].v;
                for (int k = 0; k < n; ++k) if (k != i && k != j) {
                    if ((T[k].w == T[i].w && (T[k].u == u1 || T[k].v == v1)) ||
                        (T[k].u == u1 && (T[k].v == T[i].v || T[k].v == T[j].v)) ||
                        (T[k].v == v1 && (T[k].u == T[i].u || T[k].u == T[j].u))) {
                        for (int ori = 0; ori < 2; ++ori) {
                            auto T2 = T;
                            if (ori == 0) { T2[i].u ^= T2[j].u; T2[j].v ^= T2[i].v; }
                            else          { T2[j].u ^= T2[i].u; T2[i].v ^= T2[j].v; }
                            if (reduce_exact(T2) && T2.size() < T.size()) { T = move(T2); return true; }
                        }
                    }
                }
            }
        }
    }
    return false;
}

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    string seed_path = argc > 1 ? argv[1] : "D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/paired62_seed.txt";
    int max_seconds = argc > 2 ? atoi(argv[2]) : 90;
    uint64_t seed_val = argc > 3 ? strtoull(argv[3], nullptr, 10) : 42ULL;

    ifstream fin(seed_path);
    int n0; fin >> n0;
    vector<Term> init_T(n0);
    for (int i = 0; i < n0; ++i) fin >> init_T[i].u >> init_T[i].v >> init_T[i].w;
    for (auto &t : init_T)
        for (int i = 0; i < 12; ++i) if ((t.u >> i) & 1)
            for (int j = 0; j < 12; ++j) if ((t.v >> j) & 1)
                target_mat[i][j] ^= t.w;

    cout << "Loaded seed rank=" << init_T.size() << ", verified=" << verify_terms(init_T) << endl;

    mt19937_64 rng(seed_val);
    vector<Term> best = init_T;
    auto t_start = chrono::steady_clock::now();

    // Maintain a pool of diverse low-rank schemes for multi-start + plus-transitions
    vector<vector<Term>> pool;
    pool.push_back(init_T);

    uint64_t total_flips = 0;
    int restarts = 0;

    while (true) {
        double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t_start).count();
        if (elapsed >= max_seconds) break;
        restarts++;

        // Pick starting scheme from pool (mostly best)
        vector<Term> cur = (restarts % 4 == 0 && pool.size() > 1) ? pool[rng() % pool.size()] : best;

        // With probability 40%, apply a Plus transition (+1 rank) to escape local flip-component!
        if (restarts % 5 == 2 || restarts % 5 == 4) {
            int n = (int)cur.size();
            int i = rng() % n, j = rng() % (n - 1);
            if (j >= i) j++;
            int axis = rng() % 3;
            // Plus transition (Kauers-Moosbauer):
            // u_i x v_i x w_i + u_j x v_j x w_j
            // = u_i x v_i x (w_i^w_j) + (u_i^u_j) x v_j x w_j + u_i x (v_i^v_j) x w_j
            // Wait check identity!
            // RHS = u_i v_i w_i + u_i v_i w_j + u_i v_j w_j + u_j v_j w_j + u_i v_i w_j + u_i v_j w_j
            //     = u_i v_i w_i + u_j v_j w_j ! EXACT!!
            Term a = cur[i], b = cur[j];
            if (axis == 0) {
                Term t1{a.u, a.v, a.w ^ b.w};
                Term t2{a.u ^ b.u, b.v, b.w};
                Term t3{a.u, a.v ^ b.v, b.w};
                cur[i] = t1; cur[j] = t2; cur.push_back(t3);
            } else if (axis == 1) {
                Term t1{a.u ^ b.u, a.v, a.w};
                Term t2{b.u, a.v ^ b.v, b.w};
                Term t3{b.u, a.v, a.w ^ b.w};
                cur[i] = t1; cur[j] = t2; cur.push_back(t3);
            } else {
                Term t1{a.u, a.v ^ b.v, a.w};
                Term t2{b.u, b.v, a.w ^ b.w};
                Term t3{a.u ^ b.u, b.v, a.w};
                cur[i] = t1; cur[j] = t2; cur.push_back(t3);
            }
            reduce_exact(cur);
        }

        // Fast flip walk (50,000 steps per episode)
        vector<tuple<int,int,int>> moves;
        moves.reserve(512);
        int walk_len = 40000;
        for (int step = 0; step < walk_len; ++step) {
            if ((step & 4095) == 0) {
                double el = chrono::duration<double>(chrono::steady_clock::now() - t_start).count();
                if (el >= max_seconds) break;
                if (cur.size() <= best.size() + 1) {
                    while (greedy_triangle_reduce(cur)) {
                        if (cur.size() < best.size()) {
                            assert(verify_terms(cur));
                            best = cur;
                            pool.clear(); pool.push_back(best);
                            cout << "[NEW BEST] rank=" << best.size() << " at t=" << fixed << setprecision(2) << el
                                 << "s (flips=" << total_flips << ", restart=" << restarts << ")" << endl;
                        }
                    }
                }
            }
            // Collect all flip pairs (u, v, w collisions)
            moves.clear();
            int n = (int)cur.size();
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
            if (ax == 0) {
                if (ori) { cur[i].v ^= cur[j].v; cur[j].w ^= cur[i].w; }
                else     { cur[j].v ^= cur[i].v; cur[i].w ^= cur[j].w; }
            } else if (ax == 1) {
                if (ori) { cur[i].u ^= cur[j].u; cur[j].w ^= cur[i].w; }
                else     { cur[j].u ^= cur[i].u; cur[i].w ^= cur[j].w; }
            } else {
                if (ori) { cur[i].u ^= cur[j].u; cur[j].v ^= cur[i].v; }
                else     { cur[j].u ^= cur[i].u; cur[i].v ^= cur[j].v; }
            }
            total_flips++;

            // Instant local check for rank drop!
            if (!cur[i].u || !cur[i].v || !cur[i].w || !cur[j].u || !cur[j].v || !cur[j].w) {
                reduce_exact(cur);
            } else {
                // Quick check if cur[i] or cur[j] collided on 2 axes with any term
                bool hit = false;
                for (int k = 0; k < n && !hit; ++k) {
                    if (k != i) {
                        int eq = (cur[k].u == cur[i].u) + (cur[k].v == cur[i].v) + (cur[k].w == cur[i].w);
                        if (eq >= 2) hit = true;
                    }
                    if (k != j && !hit) {
                        int eq = (cur[k].u == cur[j].u) + (cur[k].v == cur[j].v) + (cur[k].w == cur[j].w);
                        if (eq >= 2) hit = true;
                    }
                }
                if (hit) reduce_exact(cur);
            }

            if (cur.size() < best.size()) {
                assert(verify_terms(cur));
                best = cur;
                pool.clear(); pool.push_back(best);
                double el = chrono::duration<double>(chrono::steady_clock::now() - t_start).count();
                cout << "[NEW BEST] rank=" << best.size() << " at t=" << fixed << setprecision(2) << el
                     << "s (flips=" << total_flips << ", restart=" << restarts << ")" << endl;
            } else if (cur.size() == best.size() && step == walk_len - 1 && pool.size() < 24) {
                pool.push_back(cur);
            }
        }
    }

    assert(verify_terms(best));
    cout << "FINAL BEST RANK = " << best.size() << " (total_flips=" << total_flips << ", restarts=" << restarts << ", verified=1)" << endl;
    string out_path = "D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/paired_best.txt";
    ofstream fout(out_path);
    fout << best.size() << "\n";
    for (auto &t : best) fout << t.u << " " << t.v << " " << t.w << "\n";
    fout.close();
    cout << "Saved to " << out_path << endl;
    return 0;
}
