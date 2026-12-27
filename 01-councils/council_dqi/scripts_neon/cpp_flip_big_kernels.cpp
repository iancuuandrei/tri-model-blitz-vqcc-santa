#include <bits/stdc++.h>
using namespace std;

// Direct C++20 Flip-Graph + Plus-Transitions on BIG 24x24->48 & 12x12->12 kernels:
//   - aligned166 (360 calls = 59,760 T! Every -1 T saves 360 T at Q=889!)
//   - gf24_wron_best (172 -> <160 T! Replaces jb186!)
//   - mul12_seed (42 -> <42? Every -1 T saves 3,373 T!)
// Supports up to 24-bit u, 24-bit v, 48-bit w!

struct Term { uint32_t u, v; uint64_t w; };

static int N1, N2;
static uint64_t TARGET[24][24];

bool verify_T(const vector<Term>& T) {
    uint64_t got[24][24] = {};
    for (auto &t : T) {
        for (int i = 0; i < N1; ++i) if ((t.u >> i) & 1)
            for (int j = 0; j < N2; ++j) if ((t.v >> j) & 1)
                got[i][j] ^= t.w;
    }
    for (int i = 0; i < N1; ++i)
        for (int j = 0; j < N2; ++j)
            if (got[i][j] != TARGET[i][j]) return false;
    return true;
}

bool reduce_exact(vector<Term>& T) {
    bool ch = false;
    while (true) {
        bool step = false;
        for (size_t i = 0; i < T.size(); ) {
            if (!T[i].u || !T[i].v || !T[i].w) { T[i] = T.back(); T.pop_back(); step = true; ch = true; }
            else ++i;
        }
        int n = (int)T.size();
        for (int i = 0; i < n && !step; ++i)
            for (int j = i + 1; j < n; ++j) {
                if (T[i].u == T[j].u && T[i].v == T[j].v) { T[i].w ^= T[j].w; T[j] = T.back(); T.pop_back(); step = true; ch = true; break; }
                if (T[i].u == T[j].u && T[i].w == T[j].w) { T[i].v ^= T[j].v; T[j] = T.back(); T.pop_back(); step = true; ch = true; break; }
                if (T[i].v == T[j].v && T[i].w == T[j].w) { T[i].u ^= T[j].u; T[j] = T.back(); T.pop_back(); step = true; ch = true; break; }
            }
        if (!step) break;
    }
    return ch;
}

int main(int argc, char** argv) {
    if (argc < 5) { cerr << "Usage: exe seed.txt out.txt N1 seconds [rng_seed]\n"; return 1; }
    string in_path = argv[1], out_path = argv[2];
    N1 = N2 = atoi(argv[3]);
    int seconds = atoi(argv[4]);
    uint64_t rseed = argc > 5 ? strtoull(argv[5], nullptr, 10) : 2026ULL;

    ifstream fin(in_path);
    int n0; fin >> n0;
    vector<Term> init_T(n0);
    for (int i = 0; i < n0; ++i) fin >> init_T[i].u >> init_T[i].v >> init_T[i].w;
    memset(TARGET, 0, sizeof(TARGET));
    for (auto &t : init_T)
        for (int i = 0; i < N1; ++i) if ((t.u >> i) & 1)
            for (int j = 0; j < N2; ++j) if ((t.v >> j) & 1)
                TARGET[i][j] ^= t.w;
    reduce_exact(init_T);
    assert(verify_T(init_T));
    cout << "Loaded " << in_path << " N=" << N1 << " start_rank=" << init_T.size() << endl;

    mt19937_64 rng(rseed);
    vector<Term> best = init_T;
    vector<vector<Term>> pool = {best};
    auto t0 = chrono::steady_clock::now();
    uint64_t flips = 0;
    int restarts = 0;

    // Fast hash-based move finder for large rank (up to ~200)
    vector<tuple<int,int,int>> moves;
    moves.reserve(2048);

    while (true) {
        double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        if (el >= seconds) break;
        restarts++;
        vector<Term> cur = (restarts % 3 == 0 && pool.size() > 1) ? pool[rng() % pool.size()] : best;

        // 1 to 3 Plus transitions to ensure dense flip-graph connectivity!
        int nplus = (restarts % 3 == 1) ? 1 : ((restarts % 3 == 2) ? 2 : 3);
        for (int pl = 0; pl < nplus; ++pl) {
            int n = (int)cur.size();
            int i = rng() % n, j = rng() % (n - 1); if (j >= i) j++;
            Term a = cur[i], b = cur[j];
            int ax = rng() % 3;
            if (ax == 0) { cur[i] = {a.u, a.v, a.w ^ b.w}; cur[j] = {a.u ^ b.u, b.v, b.w}; cur.push_back({a.u, a.v ^ b.v, b.w}); }
            else if (ax == 1) { cur[i] = {a.u ^ b.u, a.v, a.w}; cur[j] = {b.u, a.v ^ b.v, b.w}; cur.push_back({b.u, a.v, a.w ^ b.w}); }
            else { cur[i] = {a.u, a.v ^ b.v, a.w}; cur[j] = {b.u, b.v, a.w ^ b.w}; cur.push_back({a.u ^ b.u, b.v, a.w}); }
            reduce_exact(cur);
        }

        int wlen = 15000;
        for (int step = 0; step < wlen; ++step) {
            if ((step & 1023) == 0 && chrono::duration<double>(chrono::steady_clock::now() - t0).count() >= seconds) break;
            moves.clear();
            int n = (int)cur.size();
            for (int i = 0; i < n; ++i) {
                uint32_t ui = cur[i].u, vi = cur[i].v; uint64_t wi = cur[i].w;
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
            if (!cur[i].u || !cur[i].v || !cur[i].w || !cur[j].u || !cur[j].v || !cur[j].w) {
                reduce_exact(cur);
            } else {
                bool hit = false;
                for (int k = 0; k < n && !hit; ++k) {
                    if (k != i && ((cur[k].u==cur[i].u)+(cur[k].v==cur[i].v)+(cur[k].w==cur[i].w) >= 2)) hit = true;
                    if (k != j && ((cur[k].u==cur[j].u)+(cur[k].v==cur[j].v)+(cur[k].w==cur[j].w) >= 2)) hit = true;
                }
                if (hit) reduce_exact(cur);
            }
            if (cur.size() < best.size()) {
                assert(verify_T(cur));
                best = cur;
                pool.clear(); pool.push_back(best);
                double el2 = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                cout << "  [NEW BEST] rank=" << best.size() << " at " << fixed << setprecision(2) << el2
                     << "s (flips=" << flips << ", restart=" << restarts << ")" << endl;
            } else if (cur.size() == best.size() && step == wlen - 1 && pool.size() < 16) {
                pool.push_back(cur);
            }
        }
    }
    assert(verify_T(best));
    cout << "FINAL rank=" << best.size() << " (flips=" << flips << ", restarts=" << restarts << ", verified=1)" << endl;
    ofstream fout(out_path);
    fout << best.size() << "\n";
    for (auto &t : best) fout << t.u << " " << t.v << " " << t.w << "\n";
    return 0;
}
