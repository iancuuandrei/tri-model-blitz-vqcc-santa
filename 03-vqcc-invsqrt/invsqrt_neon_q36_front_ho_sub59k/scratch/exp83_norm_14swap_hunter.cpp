// Ultra-fast C++ Guided Meet-in-the-Middle + SWAR Hamming-Distance SA Hunter for M-swap zero-supported shifts!
// Targets: L=7 M=8, L=8 M=10, L=9 M=12, L=10 M=14/13, L=11 M=16/15/14 (K=9)!
// Uses exact deduplicated MitM + 4-cycle SWAR nibble Hamming distance -> smooth gradient all the way to err=0!
#include <bits/stdc++.h>
using namespace std;

struct Rand {
    uint64_t s;
    Rand(uint64_t seed) : s(seed) {}
    inline uint64_t next() {
        uint64_t x = s;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        return s = x;
    }
    inline int randint(int n) { return (int)(next() % (uint64_t)n); }
    inline double uniform() { return (next() >> 11) * (1.0 / (1ULL << 53)); }
};

static inline uint64_t pack_state(const int8_t* st, int L) {
    uint64_t v = 0;
    for (int i = 0; i < L; ++i) v |= (uint64_t)(uint8_t)(st[i] + 1) << (4 * i);
    return v;
}

static inline int nibble_dist(uint64_t a, uint64_t b) {
    uint64_t d = a ^ b;
    d = (d | (d >> 1) | (d >> 2) | (d >> 3)) & 0x1111111111111111ULL;
    return __builtin_popcountll(d);
}

struct Solver {
    int L, K, M;
    vector<pair<int,int>> pairs;
    int P;
    vector<uint64_t> Lst, Rst;

    Solver(int L_, int K_, int M_) : L(L_), K(K_), M(M_) {
        for (int a = 0; a < L; ++a)
            for (int b = a + 1; b < L; ++b)
                pairs.push_back({a, b});
        P = (int)pairs.size();
        Lst.reserve(512);
        Rst.reserve(512);
    }

    int eval(const vector<int>& seq, bool verify_and_print = false) {
        int m1 = M / 2;
        int pa[20], pb[20];
        for (int i = 0; i < M; ++i) {
            pa[i] = pairs[seq[i]].first;
            pb[i] = pairs[seq[i]].second;
        }
        int total_energy = 0;
        vector<uint32_t> sol_masks(K + 1, 0);

        for (int k = 1; k <= K; ++k) {
            int8_t st[16];
            for (int i = 0; i < L; ++i) st[i] = (i < L - k) ? (int8_t)i : (int8_t)-1;
            Lst.clear();
            auto dfsL = [&](auto&& self, int d) -> void {
                if (d == m1) { Lst.push_back(pack_state(st, L)); return; }
                self(self, d + 1);
                if (st[pa[d]] != st[pb[d]]) {
                    swap(st[pa[d]], st[pb[d]]);
                    self(self, d + 1);
                    swap(st[pa[d]], st[pb[d]]);
                }
            };
            dfsL(dfsL, 0);
            sort(Lst.begin(), Lst.end());
            Lst.erase(unique(Lst.begin(), Lst.end()), Lst.end());

            for (int i = 0; i < L; ++i) st[i] = (i >= k) ? (int8_t)(i - k) : (int8_t)-1;
            Rst.clear();
            bool found = false;
            auto dfsR = [&](auto&& self, int d) -> void {
                if (found) return;
                if (d < m1) {
                    uint64_t h = pack_state(st, L);
                    if (binary_search(Lst.begin(), Lst.end(), h)) { found = true; return; }
                    Rst.push_back(h);
                    return;
                }
                self(self, d - 1);
                if (found) return;
                if (st[pa[d]] != st[pb[d]]) {
                    swap(st[pa[d]], st[pb[d]]);
                    self(self, d - 1);
                    swap(st[pa[d]], st[pb[d]]);
                }
            };
            dfsR(dfsR, M - 1);
            if (found) continue;

            sort(Rst.begin(), Rst.end());
            Rst.erase(unique(Rst.begin(), Rst.end()), Rst.end());

            // Compute exact min SWAR nibble Hamming distance between Lst and Rst!
            int best_d = 99;
            int nl = (int)Lst.size(), nr = (int)Rst.size();
            const uint64_t* lp = Lst.data();
            const uint64_t* rp = Rst.data();
            for (int i = 0; i < nl; ++i) {
                uint64_t a = lp[i];
                for (int j = 0; j < nr; ++j) {
                    int d = nibble_dist(a, rp[j]);
                    if (d < best_d) {
                        best_d = d;
                        if (best_d <= 2) goto done_k;
                    }
                }
            }
            done_k:
            total_energy += 4 + best_d; // 4 per failed k + exact mismatch count!
        }

        if (total_energy == 0 && verify_and_print) {
            cout << "  *** SOLVED L=" << L << " K=" << K << " M=" << M << "!! ***" << endl;
            cout << "  seq = [";
            for (int i = 0; i < M; ++i) {
                if (i) cout << ", ";
                cout << "(" << pa[i] << "," << pb[i] << ")";
            }
            cout << "]" << endl;
            // Reconstruct exact firing masks for each k=1..K
            for (int k = 1; k <= K; ++k) {
                unordered_map<uint64_t, uint32_t> mp;
                int8_t st[16];
                for (int i = 0; i < L; ++i) st[i] = (i < L - k) ? (int8_t)i : (int8_t)-1;
                auto dL = [&](auto&& self, int d, uint32_t mask) -> void {
                    if (d == m1) { mp[pack_state(st, L)] = mask; return; }
                    self(self, d + 1, mask);
                    swap(st[pa[d]], st[pb[d]]);
                    self(self, d + 1, mask | (1u << d));
                    swap(st[pa[d]], st[pb[d]]);
                };
                dL(dL, 0, 0);
                for (int i = 0; i < L; ++i) st[i] = (i >= k) ? (int8_t)(i - k) : (int8_t)-1;
                uint32_t ans = 0; bool ok = false;
                auto dR = [&](auto&& self, int d, uint32_t mask) -> void {
                    if (ok) return;
                    if (d < m1) {
                        auto it = mp.find(pack_state(st, L));
                        if (it != mp.end()) { ans = it->second | mask; ok = true; }
                        return;
                    }
                    self(self, d - 1, mask);
                    if (ok) return;
                    swap(st[pa[d]], st[pb[d]]);
                    self(self, d - 1, mask | (1u << d));
                    swap(st[pa[d]], st[pb[d]]);
                };
                dR(dR, M - 1, 0);
                cout << "    k=" << k << ": ";
                for (int i = 0; i < M; ++i) cout << ((ans >> i) & 1);
                cout << endl;
            }
        }
        return total_energy;
    }

    int pair_id(int a, int b) {
        if (a > b) swap(a, b);
        for (int i = 0; i < P; ++i) if (pairs[i].first == a && pairs[i].second == b) return i;
        return 0;
    }

    vector<int> run(int restarts, int steps, const vector<int>* seed_seq = nullptr) {
        Rand rng(987654321ULL + L * 10007 + K * 131 + M * 17);
        int gbest = 999999;
        vector<int> gseq;
        for (int r = 0; r < restarts; ++r) {
            vector<int> seq(M);
            if (seed_seq && r % 2 == 0) {
                // Drop random (seed.size() - M) swaps from seed!
                vector<int> idx(seed_seq->size());
                iota(idx.begin(), idx.end(), 0);
                for (int i = (int)idx.size() - 1; i > 0; --i) swap(idx[i], idx[rng.randint(i + 1)]);
                idx.resize(M);
                sort(idx.begin(), idx.end());
                for (int i = 0; i < M; ++i) seq[i] = (*seed_seq)[idx[i]];
            } else {
                for (int i = 0; i < M; ++i) seq[i] = rng.randint(P);
            }
            int cur = eval(seq);
            for (int step = 0; step < steps; ++step) {
                if (cur == 0) {
                    eval(seq, true);
                    return seq;
                }
                double frac = (double)step / steps;
                double T = 6.0 * pow(0.03, frac);
                vector<int> nxt = seq;
                int mv = rng.randint(5);
                if (mv == 0) {
                    nxt[rng.randint(M)] = rng.randint(P);
                } else if (mv == 1) {
                    int i = rng.randint(M), j = rng.randint(M);
                    swap(nxt[i], nxt[j]);
                } else if (mv == 2) {
                    // Move one swap to a new position in the sequence
                    int i = rng.randint(M), j = rng.randint(M);
                    int val = nxt[i];
                    nxt.erase(nxt.begin() + i);
                    nxt.insert(nxt.begin() + j, val);
                } else if (mv == 3) {
                    // Perturb one endpoint
                    int i = rng.randint(M);
                    auto [a, b] = pairs[nxt[i]];
                    int c = rng.randint(L);
                    if (c != a && c != b) {
                        if (rng.randint(2)) a = c; else b = c;
                        nxt[i] = pair_id(a, b);
                    }
                } else {
                    // Perturb 2 swaps at once
                    for (int t = 0; t < 2; ++t) {
                        int i = rng.randint(M);
                        auto [a, b] = pairs[nxt[i]];
                        int c = rng.randint(L);
                        if (c != a && c != b) {
                            if (rng.randint(2)) a = c; else b = c;
                            nxt[i] = pair_id(a, b);
                        }
                    }
                }
                int val = eval(nxt);
                if (val <= cur || rng.uniform() < exp((cur - val) / T)) {
                    seq = nxt;
                    cur = val;
                    if (cur < gbest) {
                        gbest = cur;
                        gseq = seq;
                    }
                }
            }
        }
        cout << "  L=" << L << " K=" << K << " M=" << M << ": best_energy=" << gbest << endl;
        return {};
    }
};

// Build butterfly seed for (L, K)
vector<int> butterfly_seed(Solver& sv) {
    vector<int> s;
    for (int j = 0; j < 4; ++j) {
        int d = 1 << j;
        for (int p = 0; p < sv.L; ++p) {
            int q = p + d;
            if ((p & d) == 0 && q < sv.L) s.push_back(sv.pair_id(p, q));
        }
    }
    return s;
}

int main() {
    // 1. Test L=7 K=6 M=8 and L=8 K=7 M=10 first!
    {
        Solver s7(7, 6, 8);
        s7.run(20, 8000);
    }
    {
        Solver s8(8, 7, 10);
        s8.run(20, 8000);
    }
    // 2. Cascade L=10 K=9: 15 -> 14 -> 13!
    {
        Solver s10_14(10, 9, 14);
        auto seed15 = butterfly_seed(s10_14);
        auto sol14 = s10_14.run(25, 12000, &seed15);
        if (!sol14.empty()) {
            Solver s10_13(10, 9, 13);
            s10_13.run(25, 12000, &sol14);
        }
    }
    // 3. Cascade L=11 K=9: 17 -> 16 -> 15 -> 14!
    {
        Solver s11_16(11, 9, 16);
        auto seed17 = butterfly_seed(s11_16);
        auto sol16 = s11_16.run(20, 10000, &seed17);
        vector<int>* prev = sol16.empty() ? &seed17 : &sol16;
        Solver s11_15(11, 9, 15);
        auto sol15 = s11_15.run(25, 12000, prev);
        prev = sol15.empty() ? prev : &sol15;
        Solver s11_14(11, 9, 14);
        s11_14.run(30, 15000, prev);
    }
    return 0;
}
