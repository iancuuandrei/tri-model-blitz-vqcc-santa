// Exhaustive 2^24 = 16,777,216-pair C++20 Verifier for Wave-2 GF(2^12) Pair Primitives!
#include <bits/stdc++.h>
using namespace std;

static inline uint32_t fmul(uint32_t a, uint32_t b) {
    uint32_t r = 0;
    while (b) { if (b & 1) r ^= a; b >>= 1; a <<= 1; if (a >> 12) a ^= 0x1053; }
    return r;
}
static inline uint32_t fpow(uint32_t a, int e) {
    uint32_t r = 1;
    while (e) { if (e & 1) r = fmul(r, a); a = fmul(a, a); e >>= 1; }
    return r;
}

static void verify_16m(const string& path, int frob_exp, const string& label) {
    ifstream fin(path);
    int nu, nv, nw, R;
    fin >> nu >> nv >> nw >> R;
    vector<uint32_t> U(R), V(R), W(R);
    for (int i = 0; i < R; ++i) fin >> hex >> U[i] >> V[i] >> W[i];

    // Precompute reference table & parity masks for x in 0..4095, y in 0..4095
    auto t0 = chrono::steady_clock::now();
    vector<uint32_t> yf(4096);
    for (uint32_t y = 0; y < 4096; ++y) yf[y] = fpow(y, frob_exp);

    // Precompute 64-bit active mask for each x (which terms r have par(U[r]&x)==1)
    vector<uint64_t> xmask(4096, 0ULL), ymask(4096, 0ULL);
    vector<uint64_t> xmask2(4096, 0ULL), ymask2(4096, 0ULL);
    for (uint32_t x = 0; x < 4096; ++x) {
        for (int r = 0; r < R; ++r) {
            if (__builtin_parity(U[r] & x)) {
                if (r < 64) xmask[x] |= (1ULL << r); else xmask2[x] |= (1ULL << (r - 64));
            }
            if (__builtin_parity(V[r] & x)) {
                if (r < 64) ymask[x] |= (1ULL << r); else ymask2[x] |= (1ULL << (r - 64));
            }
        }
    }
    uint64_t errs = 0;
    for (uint32_t x = 0; x < 4096; ++x) {
        uint64_t xm1 = xmask[x], xm2 = xmask2[x];
        for (uint32_t y = 0; y < 4096; ++y) {
            uint64_t m1 = xm1 & ymask[y], m2 = xm2 & ymask2[y];
            uint32_t got = 0;
            while (m1) { int r = __builtin_ctzll(m1); m1 &= m1 - 1; got ^= W[r]; }
            while (m2) { int r = __builtin_ctzll(m2); m2 &= m2 - 1; got ^= W[64 + r]; }
            uint32_t exp = fmul(x, y) | (fmul(x, yf[y]) << 12);
            if (got != exp) errs++;
        }
    }
    double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "[EXHAUSTIVE 16,777,216/16,777,216 PAIRS] " << label << " (R=" << R << "): errors=" << errs
         << " in " << fixed << setprecision(3) << dt << "s -> " << (errs == 0 ? "PASS" : "FAIL") << endl;
    if (errs != 0) exit(1);
}

int main(int argc, char** argv) {
    string dir = argv[1];
    verify_16m(dir + "/seeds/pair12_xy_xy64_55T.txt", 64, "pair12_xy_xy64_55T");
    verify_16m(dir + "/seeds/xy_xy2_67T.txt", 2, "pair12_xy_xy2_67T");
    return 0;
}
