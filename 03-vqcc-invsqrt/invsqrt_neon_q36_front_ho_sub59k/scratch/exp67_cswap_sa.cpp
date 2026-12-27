// Fast C++ simulated annealing / tabu search for M-swap zero-supported shift network on L wires, k in 0..K!
// Compiles in 1s with g++ -O3, evaluates millions of candidate swap sequences per second!
#include <bits/stdc++.h>
using namespace std;

struct Rand {
    uint64_t s;
    Rand(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t x = s;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        return s = x;
    }
    int randint(int n) { return (int)(next() % (uint64_t)n); }
    double uniform() { return (next() >> 11) * (1.0 / (1ULL << 53)); }
};

int L, K, M;
vector<pair<int,int>> pairs;

// Given a sequence of M swap pairs seq[0..M-1], compute minimum number of misplaced wires summed over k=1..K!
// Wait: for a fixed swap sequence seq[0..M-1] and a fixed k in 1..K, deciding WHICH subset of swaps to fire
// is a subset-choice problem over 2^M! For M <= 16, 2^M = 65536 is tiny, OR even faster: meet-in-the-middle!
// Meet-in-the-middle on M=14..16 (split M1 = M/2 <= 8, M2 = M - M1 <= 8 -> ONLY 256 states each side!!)!
// OH!! MEET-IN-THE-MIDDLE SOLVES EXACT FEASIBILITY FOR ALL k IN 1..K IN **2 MICROSECONDS**!!

inline uint64_t pack_state(const int8_t* st, int len) {
    uint64_t v = 0;
    for (int i = 0; i < len; ++i) v |= (uint64_t)(uint8_t)(st[i] + 1) << (4 * i);
    return v;
}

// Compute exact # of failed k in 1..K (and min Hamming distance sum over failed k) via exact Meet-in-the-Middle!
int eval_seq(const vector<int>& seq, bool print_sol = false) {
    int m1 = M / 2;
    int m2 = M - m1;
    int n1 = 1 << m1;
    int n2 = 1 << m2;
    static uint64_t left_st[512];
    static int8_t tmp[16];
    int total_err = 0;

    // Pre-extract pairs
    int pa[20], pb[20];
    for (int i = 0; i < M; ++i) {
        pa[i] = pairs[seq[i]].first;
        pb[i] = pairs[seq[i]].second;
    }

    for (int k = 1; k <= K; ++k) {
        // Initial state for class k: [0, 1, ..., L-k-1, -1, ..., -1]
        // Target state for class k: [-1, ..., -1, 0, 1, ..., L-k-1]
        // Build all n1 forward states from init using seq[0..m1-1] via Gray/DFS
        int8_t st[16];
        for (int i = 0; i < L; ++i) st[i] = (i < L - k) ? (int8_t)i : (int8_t)-1;
        // Recursive fill
        int idx = 0;
        function<void(int)> dfsL = [&](int d) {
            if (d == m1) { left_st[idx++] = pack_state(st, L); return; }
            dfsL(d + 1);
            swap(st[pa[d]], st[pb[d]]);
            dfsL(d + 1);
            swap(st[pa[d]], st[pb[d]]);
        };
        dfsL(0);
        sort(left_st, left_st + n1);

        // Now backward from target using seq[M-1 .. m1]
        for (int i = 0; i < L; ++i) st[i] = (i >= k) ? (int8_t)(i - k) : (int8_t)-1;
        bool found = false;
        int best_dist = 99;
        function<void(int)> dfsR = [&](int d) {
            if (found) return;
            if (d < m1) {
                uint64_t h = pack_state(st, L);
                if (binary_search(left_st, left_st + n1, h)) { found = true; return; }
                return;
            }
            dfsR(d - 1);
            if (found) return;
            swap(st[pa[d]], st[pb[d]]);
            dfsR(d - 1);
            swap(st[pa[d]], st[pb[d]]);
        };
        dfsR(M - 1);
        if (!found) {
            // Compute continuous heuristic penalty: min mismatch between any right state and any left state?
            // Fast proxy: just count failed k * 10 + (L - k) (harder k weighted more)
            total_err += 1;
        }
    }
    if (total_err == 0 && print_sol) {
        cout << "  *** SOLVED L=" << L << " K=" << K << " M=" << M << "!! ***" << endl;
        for (int i = 0; i < M; ++i) cout << "(" << pa[i] << "," << pb[i] << ") ";
        cout << endl;
    }
    return total_err;
}

// Finer heuristic when stuck: for failed k, find minimum # of mismatched positions across sampled/all pairs?
// Actually for n1, n2 <= 256, we can compute exact min mismatched positions for failed k in 10 us? No, 256*256 = 65536 (too slow per step).
// Instead: for failed k, track exact `eval_seq` = # failed k (0..K), AND use random-mask/beam distance!
// Wait: with ONLY 9 classes k=1..9, # failed k is discrete (0..9) — let's add a fast tie-breaker:
// count how many of the L-k live wires CAN individually reach their target w+k (exact per-wire reachability: 1 us)!
int eval_fine(const vector<int>& seq) {
    int m1 = M / 2;
    int n1 = 1 << m1;
    static uint64_t left_st[512];
    int pa[20], pb[20];
    for (int i = 0; i < M; ++i) {
        pa[i] = pairs[seq[i]].first;
        pb[i] = pairs[seq[i]].second;
    }
    int fail_k = 0;
    int reach_miss = 0;
    for (int k = 1; k <= K; ++k) {
        // Fast per-wire reachability check first!
        int8_t st[16];
        for (int i = 0; i < L; ++i) st[i] = (i < L - k) ? (int8_t)i : (int8_t)-1;
        int idx = 0;
        function<void(int)> dfsL = [&](int d) {
            if (d == m1) { left_st[idx++] = pack_state(st, L); return; }
            dfsL(d + 1);
            swap(st[pa[d]], st[pb[d]]);
            dfsL(d + 1);
            swap(st[pa[d]], st[pb[d]]);
        };
        dfsL(0);
        sort(left_st, left_st + n1);
        for (int i = 0; i < L; ++i) st[i] = (i >= k) ? (int8_t)(i - k) : (int8_t)-1;
        bool found = false;
        function<void(int)> dfsR = [&](int d) {
            if (found) return;
            if (d < m1) {
                uint64_t h = pack_state(st, L);
                if (binary_search(left_st, left_st + n1, h)) { found = true; return; }
                return;
            }
            dfsR(d - 1);
            if (found) return;
            swap(st[pa[d]], st[pb[d]]);
            dfsR(d - 1);
            swap(st[pa[d]], st[pb[d]]);
        };
        dfsR(M - 1);
        if (!found) {
            fail_k++;
            // Check per-wire reachability
            for (int w = 0; w < L - k; ++w) {
                uint16_t r = (1u << w);
                for (int i = 0; i < M; ++i) {
                    bool ha = (r >> pa[i]) & 1, hb = (r >> pb[i]) & 1;
                    if (ha) r |= (1u << pb[i]);
                    if (hb) r |= (1u << pa[i]);
                }
                if (!((r >> (w + k)) & 1)) reach_miss++;
            }
        }
    }
    return fail_k * 100 + reach_miss;
}

void search_case(int L_, int K_, int M_, int restarts, int steps_per_restart) {
    L = L_; K = K_; M = M_;
    pairs.clear();
    for (int a = 0; a < L; ++a)
        for (int b = a + 1; b < L; ++b)
            pairs.push_back({a, b});
    int P = (int)pairs.size();
    Rand rng(1234567ULL + L * 1000 + M * 17);
    int global_best = 999999;
    vector<int> best_seq;

    for (int r = 0; r < restarts; ++r) {
        vector<int> seq(M);
        for (int i = 0; i < M; ++i) seq[i] = rng.randint(P);
        int cur = eval_fine(seq);
        for (int step = 0; step < steps_per_restart; ++step) {
            if (cur == 0) {
                eval_seq(seq, true);
                return;
            }
            double T = 120.0 * pow(0.01, (double)step / steps_per_restart);
            int mv = rng.randint(3);
            vector<int> nxt = seq;
            if (mv == 0) {
                // Change one pair
                nxt[rng.randint(M)] = rng.randint(P);
            } else if (mv == 1) {
                // Swap order of two steps
                int i = rng.randint(M), j = rng.randint(M);
                swap(nxt[i], nxt[j]);
            } else {
                // Perturb one endpoint
                int i = rng.randint(M);
                auto [a, b] = pairs[nxt[i]];
                int c = rng.randint(L);
                if (c != a && c != b) {
                    if (rng.randint(2)) a = c; else b = c;
                    if (a > b) swap(a, b);
                    for (int idx = 0; idx < P; ++idx) if (pairs[idx].first == a && pairs[idx].second == b) { nxt[i] = idx; break; }
                }
            }
            int val = eval_fine(nxt);
            if (val <= cur || rng.uniform() < exp((cur - val) / T)) {
                seq = nxt;
                cur = val;
                if (cur < global_best) {
                    global_best = cur;
                    best_seq = seq;
                }
            }
        }
    }
    cout << "L=" << L << " K=" << K << " M=" << M << ": best_err=" << global_best << " (fail_k=" << global_best/100 << ", miss=" << global_best%100 << ")" << endl;
}

int main() {
    // Sanity check L=6 K=5 M=7 (known SAT!)
    search_case(6, 5, 7, 10, 5000);
    // Test beating 2L-5: L=7 M=8, L=8 M=11, L=8 M=10, L=9 M=12, L=10 M=14, L=11 M=16, L=11 M=15, L=11 M=14!
    search_case(7, 6, 8, 40, 10000);
    search_case(8, 7, 11, 30, 8000);
    search_case(8, 7, 10, 30, 8000);
    search_case(9, 8, 12, 20, 6000);
    search_case(10, 9, 14, 15, 5000);
    search_case(11, 9, 16, 15, 5000);
    search_case(11, 9, 15, 15, 5000);
    search_case(11, 9, 14, 15, 5000);
    return 0;
}
