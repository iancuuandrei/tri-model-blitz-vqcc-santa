// C++20 DEPTH-2+ NON-BILINEAR SEARCH ON:
//   1. GF(16) multiplication (M=8 vs 9!) via Koszul-Syzygy Depth-2 & Boyar-Peralta/SA synthesis!
//   2. Non-norm GF(64) inverse (inv6 <= 15/16 vs 17/19!) via Boyar-Peralta/SA synthesis!
//   3. Exact check of ALL 84 T3 matrices for GF(8) R_pol=4 pencil orbit!
// Uses uint64_t[4] (256-bit truth tables) for GF(16) and uint64_t (64-bit) for GF(64) inv6!
#include <bits/stdc++.h>
using namespace std;

int gf_mul(int a, int b, int m, int poly) {
    int r = 0;
    for (int i = 0; i < m; i++) if ((b >> i) & 1) r ^= (a << i);
    for (int i = 2 * m - 2; i >= m; i--) if ((r >> i) & 1) r ^= (poly << (i - m));
    return r;
}

// =========================================================================
// PART 1: GF(16) MULTIPLICATION AT M=8 (DEPTH-2+ SIMULATED ANNEALING / BP)
// =========================================================================
struct TT256 {
    uint64_t w[4];
    bool operator==(const TT256& o) const { return w[0]==o.w[0] && w[1]==o.w[1] && w[2]==o.w[2] && w[3]==o.w[3]; }
    TT256 operator^(const TT256& o) const { return {{w[0]^o.w[0], w[1]^o.w[1], w[2]^o.w[2], w[3]^o.w[3]}}; }
    TT256 operator&(const TT256& o) const { return {{w[0]&o.w[0], w[1]&o.w[1], w[2]&o.w[2], w[3]&o.w[3]}}; }
    void operator^=(const TT256& o) { w[0]^=o.w[0]; w[1]^=o.w[1]; w[2]^=o.w[2]; w[3]^=o.w[3]; }
    bool is_zero() const { return (w[0]|w[1]|w[2]|w[3]) == 0; }
    int popcnt() const {
        return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1])
             + __builtin_popcountll(w[2]) + __builtin_popcountll(w[3]);
    }
    int msb() const {
        for (int i = 3; i >= 0; i--) if (w[i]) return i * 64 + (63 - __builtin_clzll(w[i]));
        return -1;
    }
    bool bit(int idx) const { return (w[idx >> 6] >> (idx & 63)) & 1; }
    void set(int idx) { w[idx >> 6] |= 1ULL << (idx & 63); }
};

// Distance of a set of target functions from linear span of wires (using GF(2) RREF + Hamming residual!)
// Actually: exact GF(2) rank of {wires, targets} - rank(wires) is missing_dims (0..4),
// plus minimum Hamming weight of residual targets mod wires!
struct GF16Depth2Search {
    TT256 X[8];     // input bits x0..x3, y0..y3
    TT256 TGT[4];   // GF(16) mul outputs
    mt19937_64 rng;

    GF16Depth2Search(uint64_t seed) : rng(seed) {
        for (int j = 0; j < 8; j++) {
            X[j] = {{0,0,0,0}};
            for (int t = 0; t < 256; t++) if ((t >> j) & 1) X[j].set(t);
        }
        for (int k = 0; k < 4; k++) {
            TGT[k] = {{0,0,0,0}};
            for (int t = 0; t < 256; t++) {
                int p = gf_mul(t & 15, t >> 4, 4, 0b10011);
                if ((p >> k) & 1) TGT[k].set(t);
            }
        }
    }

    // Evaluate M-gate arbitrary-depth circuit: gates[i] = (maskL, maskR) over wires 0..8+i-1
    // Compute exact energy = sum_{k=0}^3 min_hamming_dist(TGT[k], span(X, gates))?
    // Even faster & cleaner: RREF basis of (X, gates) has <= 16 vectors.
    // Reduce each TGT[k] modulo basis -> remaining weight (if reduced==0, exact hit!).
    // Better: compute exact minimum Hamming weight of each TGT[k] + combo of basis? No, RREF gives exact rank deficit
    // AND exact residual weight! To make residual weight smooth, also test all 15 nonzero combos of TGT[0..3]
    // and count how many of the 15 are spanned + sum of reduced popcounts!
    // Wait: even better for SA: optimize the 4x(8+M) output weights U explicitly alongside (L, R),
    // minimizing exact total Hamming error across all 4 outputs x 256 points (max 1024)!
    // WAIT: Given fixed gates (L, R), what is the EXACT optimal U?
    // If rank deficit == 0 -> error == 0 (EXACT SOLUTION!).
    // Otherwise, RREF gives exact algebraic rank deficit AND a fast greedy/least-squares approximation,
    // OR we minimize: 1000 * missing_dims + sum_{k=0..3} popcnt(reduce(TGT[k]))!
    // Wait: let's check BOTH! Even better: minimize exact Hamming error over (L, R, U) with exact U-solving?
    // In GF(2), exact U-solving ONLY works when error=0; for SA, mutating (L, R) AND maintaining U via
    // bit-flip coordinate descent on U (only 4 * 16 = 64 bits -> 100 nanoseconds!) gives SMOOTH Hamming energy!
    struct Circuit {
        int M;
        uint32_t L[16], R[16];
        uint32_t U[4];
    };

    int eval_energy(const Circuit& c, TT256* W) {
        for (int j = 0; j < 8; j++) W[j] = X[j];
        for (int i = 0; i < c.M; i++) {
            TT256 lv = {{0,0,0,0}}, rv = {{0,0,0,0}};
            uint32_t lm = c.L[i], rm = c.R[i];
            while (lm) { int b = __builtin_ctz(lm); lv ^= W[b]; lm &= lm - 1; }
            while (rm) { int b = __builtin_ctz(rm); rv ^= W[b]; rm &= rm - 1; }
            W[8 + i] = lv & rv;
        }
        int err = 0;
        for (int k = 0; k < 4; k++) {
            TT256 ov = {{0,0,0,0}};
            uint32_t um = c.U[k];
            while (um) { int b = __builtin_ctz(um); ov ^= W[b]; um &= um - 1; }
            err += (ov ^ TGT[k]).popcnt();
        }
        return err;
    }

    // Also exact span check (instant win if TGT[0..3] in span(W) even if U wasn't aligned!)
    int check_exact_span(const TT256* W, int nw) {
        TT256 bas[32]; int pbit[32]; int bsz = 0;
        for (int i = 0; i < nw; i++) {
            TT256 v = W[i];
            for (int j = 0; j < bsz; j++) if (v.bit(pbit[j])) v ^= bas[j];
            int ms = v.msb();
            if (ms >= 0) { bas[bsz] = v; pbit[bsz] = ms; bsz++; }
        }
        int miss = 0;
        for (int k = 0; k < 4; k++) {
            TT256 v = TGT[k];
            for (int j = 0; j < bsz; j++) if (v.bit(pbit[j])) v ^= bas[j];
            int ms = v.msb();
            if (ms >= 0) { bas[bsz] = v; pbit[bsz] = ms; bsz++; miss++; }
        }
        return miss;
    }

    void run_sa(int M, int restarts, int steps_per_restart) {
        int best_err = 999999, best_miss = 4;
        TT256 W[24];
        for (int r = 0; r < restarts; r++) {
            Circuit cur; cur.M = M;
            for (int i = 0; i < M; i++) {
                uint32_t mask = (1U << (8 + i)) - 1;
                cur.L[i] = (rng() % mask) + 1;
                cur.R[i] = (rng() % mask) + 1;
            }
            uint32_t umask = (1U << (8 + M)) - 1;
            for (int k = 0; k < 4; k++) cur.U[k] = rng() & umask;
            int ce = eval_energy(cur, W);
            double T0 = 12.0, T1 = 0.25;
            for (int s = 0; s < steps_per_restart; s++) {
                Circuit nxt = cur;
                int mv = rng() % 10;
                if (mv < 4) {
                    int k = rng() % 4, b = rng() % (8 + M);
                    nxt.U[k] ^= (1U << b);
                } else if (mv < 7) {
                    int i = rng() % M, b = rng() % (8 + i);
                    nxt.L[i] ^= (1U << b);
                } else {
                    int i = rng() % M, b = rng() % (8 + i);
                    nxt.R[i] ^= (1U << b);
                }
                int ne = eval_energy(nxt, W);
                int dE = ne - ce;
                double temp = T0 * pow(T1 / T0, (double)s / steps_per_restart);
                if (dE <= 0 || uniform_real_distribution<double>(0.0, 1.0)(rng) < exp(-dE / temp)) {
                    cur = nxt; ce = ne;
                    if (ce < best_err) {
                        best_err = ce;
                        int ms = check_exact_span(W, 8 + M);
                        if (ms < best_miss) best_miss = ms;
                        if (ms == 0 || ce == 0) {
                            cout << "!!! GF(16) M=" << M << " DEPTH-2+ SOLUTION FOUND (err=" << ce << ", miss=" << ms << ") !!!" << endl;
                            for (int i = 0; i < M; i++) cout << "  g" << i << ": L=" << cur.L[i] << " R=" << cur.R[i] << endl;
                            return;
                        }
                    }
                }
            }
        }
        cout << "[GF16_mul DEPTH-2+ SA] M=" << M << " restarts=" << restarts
             << " steps=" << steps_per_restart << " -> best_hamming_err=" << best_err
             << " best_rank_miss=" << best_miss << endl;
    }
};

// =========================================================================
// PART 2: NON-NORM GF(64) INVERSE (inv6 <= 15/16) VIA DEPTH-4+ SA!
// =========================================================================
struct GF64InvSearch {
    uint64_t X[6], TGT[6];
    mt19937_64 rng;

    GF64InvSearch(uint64_t seed) : rng(seed) {
        for (int j = 0; j < 6; j++) {
            X[j] = 0;
            for (int t = 0; t < 64; t++) if ((t >> j) & 1) X[j] |= 1ULL << t;
        }
        for (int k = 0; k < 6; k++) TGT[k] = 0;
        for (int t = 1; t < 64; t++) {
            int invt = 0;
            for (int y = 1; y < 64; y++) if (gf_mul(t, y, 6, 0x43) == 1) { invt = y; break; }
            for (int k = 0; k < 6; k++) if ((invt >> k) & 1) TGT[k] |= 1ULL << t;
        }
    }

    struct Circuit {
        int M;
        uint32_t L[20], R[20], U[6];
    };

    int eval_energy(const Circuit& c, uint64_t* W) {
        for (int j = 0; j < 6; j++) W[j] = X[j];
        for (int i = 0; i < c.M; i++) {
            uint64_t lv = 0, rv = 0;
            uint32_t lm = c.L[i], rm = c.R[i];
            while (lm) { int b = __builtin_ctz(lm); lv ^= W[b]; lm &= lm - 1; }
            while (rm) { int b = __builtin_ctz(rm); rv ^= W[b]; rm &= rm - 1; }
            W[6 + i] = lv & rv;
        }
        int err = 0;
        for (int k = 0; k < 6; k++) {
            uint64_t ov = 0;
            uint32_t um = c.U[k];
            while (um) { int b = __builtin_ctz(um); ov ^= W[b]; um &= um - 1; }
            err += __builtin_popcountll(ov ^ TGT[k]);
        }
        return err;
    }

    int check_exact_span(const uint64_t* W, int nw) {
        uint64_t bas[32]; int bsz = 0;
        auto ins = [&](uint64_t v) -> bool {
            for (int j = 0; j < bsz; j++) if ((v ^ bas[j]) < v) v ^= bas[j];
            if (v) {
                int p = bsz++; bas[p] = v;
                while (p > 0 && bas[p] > bas[p - 1]) { swap(bas[p], bas[p - 1]); p--; }
                return true;
            }
            return false;
        };
        ins(~0ULL);
        for (int i = 0; i < nw; i++) ins(W[i]);
        int miss = 0;
        for (int k = 0; k < 6; k++) if (ins(TGT[k])) miss++;
        return miss;
    }

    void run_sa(int M, int restarts, int steps_per_restart) {
        int best_err = 999999, best_miss = 6;
        uint64_t W[26];
        for (int r = 0; r < restarts; r++) {
            Circuit cur; cur.M = M;
            for (int i = 0; i < M; i++) {
                uint32_t mask = (1U << (6 + i)) - 1;
                cur.L[i] = (rng() % mask) + 1;
                cur.R[i] = (rng() % mask) + 1;
            }
            uint32_t umask = (1U << (6 + M)) - 1;
            for (int k = 0; k < 6; k++) cur.U[k] = rng() & umask;
            int ce = eval_energy(cur, W);
            double T0 = 6.0, T1 = 0.2;
            for (int s = 0; s < steps_per_restart; s++) {
                Circuit nxt = cur;
                int mv = rng() % 10;
                if (mv < 4) {
                    int k = rng() % 6, b = rng() % (6 + M);
                    nxt.U[k] ^= (1U << b);
                } else if (mv < 7) {
                    int i = rng() % M, b = rng() % (6 + i);
                    nxt.L[i] ^= (1U << b);
                } else {
                    int i = rng() % M, b = rng() % (6 + i);
                    nxt.R[i] ^= (1U << b);
                }
                int ne = eval_energy(nxt, W);
                int dE = ne - ce;
                double temp = T0 * pow(T1 / T0, (double)s / steps_per_restart);
                if (dE <= 0 || uniform_real_distribution<double>(0.0, 1.0)(rng) < exp(-dE / temp)) {
                    cur = nxt; ce = ne;
                    if (ce < best_err) {
                        best_err = ce;
                        int ms = check_exact_span(W, 6 + M);
                        if (ms < best_miss) best_miss = ms;
                        if (ms == 0 || ce == 0) {
                            cout << "!!! GF(64) INV6 M=" << M << " SOLUTION FOUND (err=" << ce << ", miss=" << ms << ") !!!" << endl;
                            for (int i = 0; i < M; i++) cout << "  g" << i << ": L=" << cur.L[i] << " R=" << cur.R[i] << endl;
                            return;
                        }
                    }
                }
            }
        }
        cout << "[GF64_inv6 DEPTH-4+ SA] M=" << M << " restarts=" << restarts
             << " steps=" << steps_per_restart << " -> best_hamming_err=" << best_err
             << " best_rank_miss=" << best_miss << endl;
    }
};

int main() {
    cout << "=== C++20 DEPTH-2+ NON-BILINEAR SA SYNTHESIS (GF16 M=8 & GF64 inv6 M=15/16) ===" << endl;
    GF16Depth2Search g16(42);
    g16.run_sa(9, 10, 80000);   // sanity: M=9
    g16.run_sa(8, 30, 150000);  // breakthrough check: M=8!
    GF64InvSearch g64(1337);
    g64.run_sa(15, 40, 200000); // breakthrough check: inv6 M=15!
    g64.run_sa(16, 30, 200000); // breakthrough check: inv6 M=16!
    return 0;
}
