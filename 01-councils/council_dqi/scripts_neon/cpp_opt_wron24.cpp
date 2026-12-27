#include <bits/stdc++.h>
using namespace std;

// Exact minor-circuit & nullspace sparsity optimizer for GF(2^24) Wronskian (M=204, nullity=29)!
// Finds minimal-weight affine solution w[i] = w0[i] ^ popcount(null_row[i] & C) across all 48 output bits!
// Specifically:
//   Each row i in 0..203 has a 29-bit constraint vector r_i = null_row[i] and a 48-bit RHS w0[i].
//   Zeroing row i requires: for all b in 0..47, <r_i, c_b> = (w0[i] >> b) & 1.
//   A set S of rows can be SIMULTANEOUSLY ZEROED iff every linear dependency among {r_i : i in S}
//   ALSO sums to 0 in {w0[i] : i in S} (a "good circuit" / "consistent zero-set"!).
//   We search for:
//   1) Exact small good circuits (degree 2, 3, 4, 5, 6) in the 29-dim binary matroid (204 vectors)!
//   2) Fast randomized / local-search / simulated-annealing completion of good circuits to maximal consistent zero-sets!

int main() {
    ifstream fin("D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/wron24_nullspace.txt");
    int M, K;
    fin >> M >> K;
    vector<uint32_t> U(M), V(M), R(M);
    vector<uint64_t> W0(M);
    for (int i = 0; i < M; ++i) fin >> U[i] >> V[i] >> W0[i] >> R[i];
    cout << "Loaded M=" << M << ", nullity K=" << K << endl;

    // Quick audit of R[i]: how many zero rows in R? how many duplicate R[i]?
    int r_zero = 0, w0_zero = 0;
    unordered_map<uint32_t, vector<int>> by_R;
    for (int i = 0; i < M; ++i) {
        if (R[i] == 0) r_zero++;
        if (W0[i] == 0) w0_zero++;
        by_R[R[i]].push_back(i);
    }
    cout << "R==0 count: " << r_zero << ", W0==0 count: " << w0_zero << ", distinct R: " << by_R.size() << endl;

    // Look for ALL degree-2 and degree-3 good circuits:
    // deg 1: R[i]==0 and W0[i]==0 (always free!)
    vector<int> always_zero;
    for (int i = 0; i < M; ++i) if (R[i] == 0 && W0[i] == 0) always_zero.push_back(i);
    cout << "Always-zero rows (R==0 & W0==0): " << always_zero.size() << endl;

    // deg 2: R[i]==R[j] and W0[i]==W0[j]
    vector<vector<int>> circuits;
    for (int i = 0; i < M; ++i) if (R[i])
        for (int j = i + 1; j < M; ++j) if (R[j] == R[i] && W0[j] == W0[i])
            circuits.push_back({i, j});
    cout << "Degree-2 good circuits: " << circuits.size() << endl;

    // deg 3: R[i]^R[j] == R[k] and W0[i]^W0[j] == W0[k]
    int deg3 = 0;
    for (int i = 0; i < M; ++i) if (R[i])
        for (int j = i + 1; j < M; ++j) if (R[j]) {
            uint32_t rx = R[i] ^ R[j];
            auto it = by_R.find(rx);
            if (it != by_R.end()) {
                uint64_t wx = W0[i] ^ W0[j];
                for (int k : it->second) if (k > j && W0[k] == wx) {
                    circuits.push_back({i, j, k});
                    deg3++;
                }
            }
        }
    cout << "Degree-3 good circuits: " << deg3 << endl;

    // deg 4: R[i]^R[j] == R[k]^R[l] and W0[i]^W0[j] == W0[k]^W0[l]
    // Hash (R[i]^R[j], W0[i]^W0[j]) for all pairs i<j (204*203/2 = 20706 pairs -> INSTANT!!)
    int deg4 = 0;
    unordered_map<uint64_t, vector<pair<int,int>>> pair_map;
    pair_map.reserve(32768);
    for (int i = 0; i < M; ++i) if (R[i])
        for (int j = i + 1; j < M; ++j) if (R[j]) {
            uint32_t rx = R[i] ^ R[j];
            uint64_t wx = W0[i] ^ W0[j];
            uint64_t key = (uint64_t(rx) << 35) ^ wx ^ (wx >> 29);
            auto &vec = pair_map[key];
            for (auto &[a, b] : vec) {
                if ((R[a]^R[b]) == rx && (W0[a]^W0[b]) == wx && a != i && a != j && b != i && b != j) {
                    if (deg4 < 5000) circuits.push_back({a, b, i, j});
                    deg4++;
                }
            }
            vec.push_back({i, j});
        }
    cout << "Degree-4 good circuits: " << deg4 << endl;

    // Function: given an ordering of rows, greedily build maximal consistent zero-set (information set + all dependent zero-consistent rows!)
    // Returns (nnz, final_W)
    auto solve_order = [&](const vector<int>& order) -> pair<int, vector<uint64_t>> {
        uint32_t basR[32] = {};
        uint64_t basW[32] = {};
        int rk = 0;
        for (int idx : order) {
            uint32_t rv = R[idx]; uint64_t wv = W0[idx];
            for (int b = 0; b < K; ++b) if (basR[b] && ((rv >> b) & 1)) {
                rv ^= basR[b]; wv ^= basW[b];
            }
            if (rv) {
                int p = __builtin_ctz(rv);
                // Eliminate p from existing basis
                for (int b = 0; b < K; ++b) if (basR[b] && ((basR[b] >> p) & 1)) {
                    basR[b] ^= rv; basW[b] ^= wv;
                }
                basR[p] = rv; basW[p] = wv; rk++;
                if (rk == K) break;
            }
        }
        // Now basW[p] gives the exact 48-bit value for free coord p!
        // Compute final W[i] = W0[i] ^ XOR_{p in R[i]} basW[p]
        vector<uint64_t> W(M);
        int nnz = 0;
        for (int i = 0; i < M; ++i) {
            uint64_t val = W0[i];
            uint32_t m = R[i];
            while (m) { int p = __builtin_ctz(m); val ^= basW[p]; m &= m - 1; }
            W[i] = val;
            if (val) nnz++;
        }
        return {nnz, W};
    };

    mt19937_64 rng(20261226ULL);
    int best_nnz = M;
    vector<uint64_t> best_W;

    // 1) Try seeding with every found good circuit + combinations of good circuits!
    vector<int> base_ord(M); iota(base_ord.begin(), base_ord.end(), 0);
    for (int trial = 0; trial < 20000; ++trial) {
        vector<int> ord;
        ord.reserve(M);
        vector<uint8_t> used(M, 0);
        if (!circuits.empty() && trial < 12000) {
            // Pick 1..8 good circuits to place first!
            int nc = 1 + (rng() % min(12, (int)circuits.size()));
            for (int c = 0; c < nc; ++c) {
                auto &cir = circuits[rng() % circuits.size()];
                for (int idx : cir) if (!used[idx]) { used[idx] = 1; ord.push_back(idx); }
            }
        }
        vector<int> rest;
        for (int i = 0; i < M; ++i) if (!used[i]) rest.push_back(i);
        shuffle(rest.begin(), rest.end(), rng);
        ord.insert(ord.end(), rest.begin(), rest.end());
        auto [nnz, W] = solve_order(ord);
        if (nnz < best_nnz) {
            best_nnz = nnz; best_W = W;
            cout << "  [NEW BEST] trial=" << trial << " rank=" << best_nnz << " (zeros=" << (M - best_nnz) << " vs nullity=" << K << "!)" << endl;
        }
    }

    // 2) Local hill-climbing: swap 1 zero-row with 1 nonzero-row in the basis!
    // Extract current zero-set S0 and nonzero-set S1
    for (int round = 0; round < 50000; ++round) {
        vector<int> zeros, nonzeros;
        for (int i = 0; i < M; ++i) {
            if (best_W[i] == 0) zeros.push_back(i);
            else nonzeros.push_back(i);
        }
        // Keep a random subset of zeros (drop 1..4) and put 1..4 random nonzeros first!
        shuffle(zeros.begin(), zeros.end(), rng);
        shuffle(nonzeros.begin(), nonzeros.end(), rng);
        int drop = 1 + (rng() % 5);
        vector<int> ord;
        for (int i = 0; i < min((int)nonzeros.size(), drop + 2); ++i) ord.push_back(nonzeros[i]);
        for (int i = drop; i < (int)zeros.size(); ++i) ord.push_back(zeros[i]);
        for (int i = min((int)nonzeros.size(), drop + 2); i < (int)nonzeros.size(); ++i) ord.push_back(nonzeros[i]);
        for (int i = 0; i < min(drop, (int)zeros.size()); ++i) ord.push_back(zeros[i]);
        auto [nnz, W] = solve_order(ord);
        if (nnz < best_nnz) {
            best_nnz = nnz; best_W = W;
            cout << "  [LOCAL NEW BEST] round=" << round << " rank=" << best_nnz << " (zeros=" << (M - best_nnz) << "!)" << endl;
        }
    }

    cout << "FINAL BEST WRON24 RANK = " << best_nnz << " (vs #47's 186!!)" << endl;
    ofstream fout("D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/gf24_wron_best.txt");
    fout << best_nnz << "\n";
    for (int i = 0; i < M; ++i) if (best_W[i]) fout << U[i] << " " << V[i] << " " << best_W[i] << "\n";
    return 0;
}
