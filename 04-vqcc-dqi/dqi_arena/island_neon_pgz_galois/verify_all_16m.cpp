// Exhaustive 2^24 = 16,777,216-pair C++20 verifier for any bilinear GF(2^12, 0x1053) multiplier!
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static inline uint16_t gf12_mul(uint16_t a, uint16_t b) {
    uint16_t r = 0;
    while (b) {
        if (b & 1) r ^= a;
        a <<= 1;
        if (a & 0x1000) a ^= 0x1053;
        b >>= 1;
    }
    return r;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "Usage: verify_all_16m <scheme.txt>\n"; return 1; }
    std::ifstream in(argv[1]);
    std::vector<uint16_t> U, V, W;
    uint32_t u, v, w;
    while (in >> std::hex >> u >> v >> w) {
        U.push_back((uint16_t)u);
        V.push_back((uint16_t)v);
        W.push_back((uint16_t)w);
    }
    int R = (int)U.size();
    auto t0 = std::chrono::steady_clock::now();

    // Precompute 4096-entry parity bitmasks for U and V (each fits in uint64_t since R <= 64!)
    uint64_t up[4096] = {0}, vp[4096] = {0};
    for (int x = 0; x < 4096; ++x) {
        uint64_t mu = 0, mv = 0;
        for (int r = 0; r < R; ++r) {
            if (__builtin_parity(U[r] & x)) mu |= (1ULL << r);
            if (__builtin_parity(V[r] & x)) mv |= (1ULL << r);
        }
        up[x] = mu;
        vp[x] = mv;
    }
    // Precompute W bit-sliced masks: Wbit[k] has bit r set iff (W[r] >> k) & 1
    uint64_t Wbit[12] = {0};
    for (int r = 0; r < R; ++r)
        for (int k = 0; k < 12; ++k)
            if ((W[r] >> k) & 1) Wbit[k] |= (1ULL << r);

    // Log/antilog reference table
    uint16_t ex[8192], lg[4096] = {0};
    uint16_t cur = 1;
    for (int i = 0; i < 4095; ++i) {
        ex[i] = ex[i + 4095] = cur;
        lg[cur] = (uint16_t)i;
        cur = gf12_mul(cur, 2);
    }

    uint64_t errors = 0;
    for (int a = 0; a < 4096; ++a) {
        uint64_t ma = up[a];
        uint16_t la = lg[a];
        for (int b = 0; b < 4096; ++b) {
            uint64_t prod_bits = ma & vp[b];
            uint16_t got = 0;
            for (int k = 0; k < 12; ++k)
                got |= (uint16_t)(__builtin_parityll(prod_bits & Wbit[k]) << k);
            uint16_t ref = (a && b) ? ex[la + lg[b]] : 0;
            if (got != ref) errors++;
        }
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << argv[1] << ": rank=" << R << " | checked=16777216 pairs | errors=" << errors
              << " | time=" << el << "s\n";
    return errors ? 1 : 0;
}
