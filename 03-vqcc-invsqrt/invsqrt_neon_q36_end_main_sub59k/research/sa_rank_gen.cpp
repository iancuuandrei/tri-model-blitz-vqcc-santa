// SPDX-License-Identifier: Apache-2.0
// Fast-restart C++ Bilinear SA with exact nvars + exhaustive 1-bit & 2-bit polish when err<=2!
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <chrono>
#include <cmath>

struct B256 {
    uint64_t w[4];
    inline void zero() { w[0]=w[1]=w[2]=w[3]=0; }
    inline int msb() const {
        if (w[3]) return 192 + (63 - __builtin_clzll(w[3]));
        if (w[2]) return 128 + (63 - __builtin_clzll(w[2]));
        if (w[1]) return  64 + (63 - __builtin_clzll(w[1]));
        if (w[0]) return       (63 - __builtin_clzll(w[0]));
        return -1;
    }
};
inline void bxor_eq(B256& a, const B256& b) {
    a.w[0]^=b.w[0]; a.w[1]^=b.w[1]; a.w[2]^=b.w[2]; a.w[3]^=b.w[3];
}
inline B256 band(const B256& a, const B256& b) {
    return {{a.w[0]&b.w[0], a.w[1]&b.w[1], a.w[2]&b.w[2], a.w[3]&b.w[3]}};
}

struct Basis {
    B256 piv[256];
    uint64_t has[4];
    inline void clear() { has[0]=has[1]=has[2]=has[3]=0; }
    inline bool get_has(int p) const { return (has[p>>6] >> (p&63)) & 1ULL; }
    inline void set_has(int p) { has[p>>6] |= (1ULL << (p&63)); }
    inline void insert(B256 v) {
        while (true) {
            int p = v.msb();
            if (p < 0) return;
            if (!get_has(p)) { piv[p] = v; set_has(p); return; }
            bxor_eq(v, piv[p]);
        }
    }
    inline int reduce_weight(B256 v) const {
        int wt = 0;
        while (true) {
            int p = v.msb();
            if (p < 0) return wt;
            if (get_has(p)) bxor_eq(v, piv[p]);
            else { wt++; v.w[p>>6] ^= (1ULL << (p&63)); }
        }
    }
};

int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "r");
    if (!f) return 1;
    int nvars = atoi(argv[2]);
    int r = atoi(argv[3]);
    double limit_sec = (argc > 4) ? atof(argv[4]) : 15.0;
    int ncol = nvars + 1;
    B256 C[32];
    char buf[512];
    for (int j = 0; j < 31; ++j) {
        if (!fgets(buf, sizeof(buf), f)) return 2;
        if (j < ncol) {
            C[j].zero();
            for (int i = 0; buf[i] == '0' || buf[i] == '1'; ++i)
                if (buf[i] == '1') C[j].w[i>>6] |= (1ULL << (i&63));
        }
    }
    B256 y; y.zero();
    if (!fgets(buf, sizeof(buf), f)) return 3;
    for (int i = 0; buf[i] == '0' || buf[i] == '1'; ++i)
        if (buf[i] == '1') y.w[i>>6] |= (1ULL << (i&63));
    fclose(f);

    Basis base_b; base_b.clear();
    for (int j = 0; j < ncol; ++j) base_b.insert(C[j]);
    uint32_t mask_all = (ncol == 32) ? ~0U : ((1U << ncol) - 1U);

    auto make_L = [&](uint32_t m) -> B256 {
        B256 v; v.zero();
        while (m) { int b = __builtin_ctz(m); bxor_eq(v, C[b]); m &= m-1; }
        return v;
    };

    std::mt19937_64 rng(99887766 + r * 31337 + nvars * 17);
    auto t0 = std::chrono::steady_clock::now();
    int global_best = 999;
    int restarts = 0, err1_hits = 0;
    while (true) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= limit_sec) break;
        restarts++;
        std::vector<uint32_t> Lm(r);
        std::vector<B256> Ls(r);
        for (int i = 0; i < r; ++i) {
            Lm[i] = (uint32_t)(rng() & mask_all);
            if (!Lm[i]) Lm[i] = 1;
            Ls[i] = make_L(Lm[i]);
        }
        Basis cur_b = base_b;
        for (int i = 0; i < r; ++i)
            for (int j = 1; j < ncol; ++j) cur_b.insert(band(Ls[i], C[j]));
        int cur_err = cur_b.reduce_weight(y);
        int blocks = 40;
        for (int blk = 0; blk < blocks; ++blk) {
            double frac = (double)blk / (blocks - 1);
            double T = 0.55 * pow(0.20, frac);
            int idx = blk % r;
            Basis b_wo = base_b;
            for (int i = 0; i < r; ++i) {
                if (i == idx) continue;
                for (int j = 1; j < ncol; ++j) b_wo.insert(band(Ls[i], C[j]));
            }
            uint32_t m = Lm[idx];
            B256 Lc = Ls[idx];
            if (cur_err <= 2) {
                // Exhaustive 1-bit polish
                for (int bit = 0; bit < ncol; ++bit) {
                    B256 Ln = Lc; bxor_eq(Ln, C[bit]);
                    Basis bt = b_wo;
                    for (int j = 1; j < ncol; ++j) bt.insert(band(Ln, C[j]));
                    int err = bt.reduce_weight(y);
                    if (err == 0) {
                        Lm[idx] = m ^ (1U << bit);
                        double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        printf(">>> JACKPOT r=%d SOLVED in %.2fs (rs=%d, blk=%d)!! L_masks = [", r, el2, restarts, blk);
                        for (int i = 0; i < r; ++i) printf("%u%s", Lm[i], i+1<r ? ", " : "]\n");
                        fflush(stdout);
                        return 0;
                    }
                    if (err < cur_err) { cur_err = err; m ^= (1U << bit); Lc = Ln; }
                }
                // Exhaustive 2-bit polish if err == 1!
                if (cur_err == 1) {
                    for (int b1 = 0; b1 < ncol; ++b1) {
                        B256 L1 = Lc; bxor_eq(L1, C[b1]);
                        for (int b2 = b1 + 1; b2 < ncol; ++b2) {
                            B256 Ln = L1; bxor_eq(Ln, C[b2]);
                            Basis bt = b_wo;
                            for (int j = 1; j < ncol; ++j) bt.insert(band(Ln, C[j]));
                            int err = bt.reduce_weight(y);
                            if (err == 0) {
                                Lm[idx] = m ^ (1U << b1) ^ (1U << b2);
                                double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                                printf(">>> JACKPOT2 r=%d SOLVED in %.2fs (rs=%d, blk=%d)!! L_masks = [", r, el2, restarts, blk);
                                for (int i = 0; i < r; ++i) printf("%u%s", Lm[i], i+1<r ? ", " : "]\n");
                                fflush(stdout);
                                return 0;
                            }
                        }
                    }
                }
            }
            for (int st = 0; st < 12; ++st) {
                int bit = rng() % ncol;
                uint32_t nm = m ^ (1U << bit);
                B256 Ln = Lc; bxor_eq(Ln, C[bit]);
                Basis bt = b_wo;
                for (int j = 1; j < ncol; ++j) bt.insert(band(Ln, C[j]));
                int err = bt.reduce_weight(y);
                if (err == 0) {
                    Lm[idx] = nm;
                    double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    printf(">>> JACKPOT r=%d SOLVED in %.2fs (rs=%d, blk=%d)!! L_masks = [", r, el2, restarts, blk);
                    for (int i = 0; i < r; ++i) printf("%u%s", Lm[i], i+1<r ? ", " : "]\n");
                    fflush(stdout);
                    return 0;
                }
                if (err <= cur_err || (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < exp((cur_err - err) / T))) {
                    cur_err = err; m = nm; Lc = Ln;
                    if (err == 1) err1_hits++;
                    if (err < global_best) {
                        global_best = err;
                        double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        printf("r=%d rs=%d blk=%d t=%.2fs T=%.3f BEST err=%d\n", r, restarts, blk, el2, T, global_best);
                        fflush(stdout);
                    }
                }
            }
            Lm[idx] = m; Ls[idx] = Lc;
        }
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("DONE r=%d restarts=%d err1_hits=%d t=%.2fs global_best=%d\n", r, restarts, err1_hits, el, global_best);
    return 0;
}
