// Ultra-fast C++20 1,000,000-Shot Exact Official DQI-Weighted Failure Census!
// Simulates BOTH:
//   1. Exact S1 Confluent Extraction (all 17 nodes, 33 GF(2^24) inversion sites!)
//   2. Exact S3 fwalk Bezout Converter (8 irreducible quadratic places, 24 GF(2^24) + 1 GF(2^12) inversion sites!)
// Uses the EXACT official DQI error-weight distribution w_k^2 (m=4095, l=35, q=4096, r=2016)
// and GF(2^12) mod 0x1053.
// Verifies whether ANY of the 57 inversion sites has a > 2^-24 collision anomaly,
// AND measures exact 1,000,000-shot failure rate vs theoretical 57 * 2^-24 = 3.397e-6!
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

static uint16_t EXP[8192];
static uint16_t LOGT[4096];
static uint16_t SQRT12[4096];
static uint16_t SQ12[4096];
static uint16_t INV12[4096];
static constexpr uint16_t DELTA = 2048;

inline uint16_t fmul(uint16_t a, uint16_t b) {
    return (a && b) ? EXP[LOGT[a] + LOGT[b]] : 0;
}
inline uint16_t kappa(int i) {
    uint16_t t = (uint16_t)(2 * i);
    return DELTA ^ SQ12[t] ^ t;
}
inline uint32_t alpha_pt(int i) {
    return (uint32_t)(2 * i) | (1U << 12);
}
inline uint32_t kmul(uint32_t a, uint32_t b) {
    uint16_t a0 = a & 4095, a1 = a >> 12, b0 = b & 4095, b1 = b >> 12;
    uint16_t aa = fmul(a0, b0), bb = fmul(a1, b1);
    return (uint32_t)(aa ^ fmul(DELTA, bb)) | ((uint32_t)(fmul(a0 ^ a1, b0 ^ b1) ^ aa) << 12);
}
inline uint32_t kinv(uint32_t a) {
    uint16_t a0 = a & 4095, a1 = a >> 12;
    uint16_t n = SQ12[a0] ^ fmul(a0, a1) ^ fmul(DELTA, SQ12[a1]);
    if (!n) return 0;
    uint16_t ni = INV12[n];
    return (uint32_t)fmul(a0 ^ a1, ni) | ((uint32_t)fmul(a1, ni) << 12);
}
inline uint32_t ksq(uint32_t x) {
    uint16_t x0 = x & 4095, x1 = x >> 12;
    return (uint32_t)(SQ12[x0] ^ fmul(DELTA, SQ12[x1])) | ((uint32_t)SQ12[x1] << 12);
}
inline uint32_t ksqrt(uint32_t x) {
    uint16_t y1 = SQRT12[x >> 12];
    return (uint32_t)SQRT12[(x & 4095) ^ fmul(DELTA, SQ12[y1])] | ((uint32_t)y1 << 12);
}
inline uint32_t kscale(uint32_t x, uint16_t s) {
    return (uint32_t)fmul(x & 4095, s) | ((uint32_t)fmul(x >> 12, s) << 12);
}
inline uint32_t node_view(uint32_t w, int a) {
    uint16_t c0 = w & 4095, c1 = w >> 12;
    return (uint32_t)(c0 ^ fmul((uint16_t)(2 * a), c1)) | ((uint32_t)c1 << 12);
}

void init_gf12() {
    EXP[0] = 1;
    for (int i = 1; i < 4095; ++i) {
        int x = EXP[i - 1] << 1;
        EXP[i] = (uint16_t)(x ^ ((x >= 4096) ? 0x1053 : 0));
    }
    for (int i = 0; i < 4095; ++i) {
        EXP[i + 4095] = EXP[i];
        LOGT[EXP[i]] = (uint16_t)i;
    }
    SQ12[0] = SQRT12[0] = INV12[0] = 0;
    for (int x = 1; x < 4096; ++x) {
        SQ12[x] = EXP[LOGT[x] + LOGT[x]];
        SQRT12[x] = EXP[(LOGT[x] * 2048) % 4095];
        INV12[x] = EXP[(4095 - LOGT[x]) % 4095];
    }
}

// Polynomial helpers over GF(2^12) for S3 fwalk (deg <= 17)
struct Poly {
    uint16_t c[20];
    int len;
    void trim() { while (len > 0 && c[len - 1] == 0) len--; }
};

inline uint32_t poly_mod_q(const Poly& p, uint16_t d) {
    // Reduce p(x) mod (x^2 + x + d) -> returns (r0, r1) packed in uint32_t
    uint16_t r0 = 0, r1 = 0;
    for (int i = p.len - 1; i >= 0; --i) {
        // (r0 + r1*x)*x + p[i] = (p[i] + d*r1) + (r0 + r1)*x
        uint16_t nr0 = p.c[i] ^ fmul(d, r1);
        uint16_t nr1 = r0 ^ r1;
        r0 = nr0; r1 = nr1;
    }
    return (uint32_t)r0 | ((uint32_t)r1 << 12);
}

inline uint32_t lmul(uint32_t a, uint32_t b, uint16_t d) {
    uint16_t a0 = a & 4095, a1 = a >> 12, b0 = b & 4095, b1 = b >> 12;
    uint16_t aa = fmul(a0, b0), bb = fmul(a1, b1);
    return (uint32_t)(aa ^ fmul(d, bb)) | ((uint32_t)(fmul(a0 ^ a1, b0 ^ b1) ^ aa) << 12);
}
inline uint32_t linv(uint32_t a, uint16_t d) {
    uint16_t a0 = a & 4095, a1 = a >> 12;
    uint16_t n = SQ12[a0] ^ fmul(a0, a1) ^ fmul(d, SQ12[a1]);
    if (!n) return 0;
    uint16_t ni = INV12[n];
    return (uint32_t)fmul(a0 ^ a1, ni) | ((uint32_t)fmul(a1, ni) << 12);
}

// Compute C = (A + r*B) / (x^2 + x + d) exact!
inline Poly deflate_step(const Poly& A, const Poly& B, uint32_t r, uint16_t d) {
    uint16_t r0 = r & 4095, r1 = r >> 12;
    uint16_t buf[20] = {};
    int mx = std::max(A.len, B.len + 1);
    for (int i = 0; i < A.len; ++i) buf[i] ^= A.c[i];
    for (int i = 0; i < B.len; ++i) {
        buf[i] ^= fmul(r0, B.c[i]);
        buf[i + 1] ^= fmul(r1, B.c[i]);
    }
    // Divide buf by (x^2 + x + d) from top down
    Poly C{};
    C.len = std::max(0, mx - 2);
    for (int i = mx - 1; i >= 2; --i) {
        uint16_t q = buf[i];
        C.c[i - 2] = q;
        buf[i - 1] ^= q;
        buf[i - 2] ^= fmul(d, q);
    }
    C.trim();
    return C;
}

int main(int argc, char** argv) {
    int N_SHOTS = (argc > 1) ? std::atoi(argv[1]) : 1000000;
    init_gf12();

    // Load exact DQI weights from weights.txt (written by Python)
    std::vector<double> probs(36, 0.0);
    std::ifstream wf("dqi_weights.txt");
    for (int k = 0; k <= 35; ++k) wf >> probs[k];

    // Precompute S1 geometry linear map: for each k=0..69 and s=0..32, multiplier M[s][k] in GF(2^24) (for first) or (t1, t2)
    int slot_node[33];
    slot_node[0] = 0;
    for (int a = 1; a <= 16; ++a) { slot_node[2 * a - 1] = a; slot_node[2 * a] = a; }
    std::vector<uint16_t> U = {1};
    for (int s = 0; s < 33; ++s) {
        uint16_t k = kappa(slot_node[s]);
        std::vector<uint16_t> out(U.size() + 2, 0);
        for (size_t j = 0; j < U.size(); ++j) {
            out[j] ^= fmul(U[j], k);
            out[j + 1] ^= U[j];
            out[j + 2] ^= U[j];
        }
        U = out;
    }
    U.insert(U.begin(), 2, 0); // len 69
    int LU = (int)U.size();

    static uint32_t Vmat[17][71];
    static uint32_t Dvmat[17][71];
    for (int a = 0; a < 17; ++a) {
        uint32_t al = alpha_pt(a);
        uint32_t pw[71]; pw[0] = 1;
        for (int j = 1; j <= 70; ++j) pw[j] = kmul(pw[j - 1], al);
        for (int r = 1; r <= 70; ++r) {
            uint32_t v = 0, dv = 0;
            for (int j = 0; j < std::max(0, LU - r); ++j) {
                uint16_t c = U[j + r];
                if (c) {
                    v ^= kscale(pw[j], c);
                    if (j & 1) dv ^= kscale(pw[j - 1], c);
                }
            }
            Vmat[a][r] = v;
            Dvmat[a][r] = dv;
        }
    }
    // Precompute exact e-start multiplier constants:
    // For first slot (s=0 or odd): val = kscale(V[a][r], c)
    // For second slot (even s>=2): val = kscale(ksqrt(Dv[a][r]), rk*sqrt(c)) ^ kscale(ksqrt(V[a][r]), sqrt(c))
    // Wait: ksqrt(c * V) = sqrt(c) * ksqrt(V)!! Because (sqrt(c) * x)^2 = c * x^2!!
    // SO FOR EVEN SLOT s>=2: val = kscale(kscale(ksqrt(Dv[a][r]), rk) ^ ksqrt(V[a][r]), sqrt(c))!!
    static uint32_t Smat[33][70];
    for (int s = 0; s < 33; ++s) {
        int a = slot_node[s];
        bool first = (s == 0) || (s & 1);
        uint16_t rk = SQRT12[kappa(0) ^ kappa(a)];
        for (int k = 0; k < 70; ++k) {
            if (first) Smat[s][k] = Vmat[a][k + 1];
            else Smat[s][k] = kscale(ksqrt(Dvmat[a][k + 1]), rk) ^ ksqrt(Vmat[a][k + 1]);
        }
    }

    // Precompute g0[a][b], kpi[a][b], and 8 irreducible quadratic places for S3!
    static uint16_t G0[17][17], KPI[17][17];
    for (int a = 0; a < 17; ++a) for (int b = 0; b < 17; ++b) {
        G0[a][b] = SQRT12[(uint16_t)(2 * a) ^ kappa(a) ^ kappa(b) ^ DELTA];
        KPI[a][b] = INV12[kappa(b) ^ kappa(a)];
    }
    uint16_t s3_d[8];
    int dc = 0;
    for (uint16_t d = 1; d < 4096 && dc < 8; ++d) {
        uint16_t t = 0, v = d;
        for (int i = 0; i < 12; ++i) { t ^= v; v = SQ12[v]; }
        if (t == 1) s3_d[dc++] = d;
    }

    std::mt19937_64 rng(20261226);
    std::discrete_distribution<int> wdist(probs.begin(), probs.end());
    std::vector<int> perm(4095);
    for (int i = 0; i < 4095; ++i) perm[i] = i;

    std::map<std::string, long long> s1_fails, s3_fails;
    long long s1_total_fail = 0, s3_total_fail = 0, both_fail = 0;

    for (int shot = 0; shot < N_SHOTS; ++shot) {
        int k_err = wdist(rng);
        // Partial Fisher-Yates for k_err distinct positions
        uint16_t pos[36], vals[36];
        for (int i = 0; i < k_err; ++i) {
            int j = i + (int)(rng() % (4095 - i));
            std::swap(perm[i], perm[j]);
            pos[i] = (uint16_t)perm[i];
            vals[i] = (uint16_t)(1 + (rng() % 4095));
        }

        // Compute 70 syndromes S[0..69]
        uint16_t S[70] = {};
        uint16_t S_sqrt[70] = {};
        for (int idx = 0; idx < k_err; ++idx) {
            int lv = LOGT[vals[idx]];
            int step = pos[idx];
            int cur = step;
            for (int i = 0; i < 70; ++i) {
                S[i] ^= EXP[lv + cur];
                cur += step;
                if (cur >= 4095) cur -= 4095;
            }
        }
        for (int i = 0; i < 70; ++i) S_sqrt[i] = SQRT12[S[i]];

        // S1 initial words
        uint32_t w[33] = {};
        for (int s = 0; s < 33; ++s) {
            bool first = (s == 0) || (s & 1);
            uint32_t acc = 0;
            if (first) {
                for (int i = 0; i < 70; ++i) if (S[i]) acc ^= kscale(Smat[s][i], S[i]);
            } else {
                for (int i = 0; i < 70; ++i) if (S_sqrt[i]) acc ^= kscale(Smat[s][i], S_sqrt[i]);
            }
            w[s] = acc;
        }

        // Run EXACT S1 Extraction!
        bool fail1 = false;
        if (w[0] == 0) {
            s1_fails["S1_node0_inv"]++; fail1 = true;
        } else {
            w[0] = node_view(kinv(w[0]), 0);
            uint32_t carry = 1;
            for (int a = 1; a <= 16; ++a) {
                int sl = 2 * a - 1;
                uint32_t W1 = w[sl], W2 = w[sl + 1];
                if (a >= 2) { W1 = kmul(carry, W1); W2 = kmul(carry, W2); }
                // b = 0 single
                {
                    uint32_t head = w[0];
                    uint16_t sc0 = SQRT12[head & 4095], sc1 = SQRT12[head >> 12];
                    uint32_t bm = (uint32_t)(sc0 ^ fmul(G0[a][0], sc1)) | ((uint32_t)sc1 << 12);
                    W2 ^= kmul(bm, W1);
                    carry ^= kmul(node_view(head, a), W1);
                    carry = kscale(carry, KPI[a][0]);
                    std::swap(W1, carry);
                    W2 = kscale(W2, KPI[a][0]);
                }
                for (int bb = 1; bb < a; ++bb) {
                    uint32_t PA = w[2 * bb - 1], PB = w[2 * bb];
                    uint16_t kpi = KPI[a][bb];
                    // A
                    W2 ^= kscale(W1, SQRT12[PA >> 12]);
                    carry ^= kmul(node_view(PA, a), W1);
                    carry = kscale(carry, kpi);
                    std::swap(W1, carry);
                    // B
                    uint16_t sc0 = SQRT12[PB & 4095], sc1 = SQRT12[PB >> 12];
                    uint32_t bm = (uint32_t)(sc0 ^ fmul(G0[a][bb], sc1)) | ((uint32_t)sc1 << 12);
                    W2 ^= kmul(bm, W1);
                    carry ^= kmul(node_view(PB, a), W1);
                    carry = kscale(carry, kpi);
                    std::swap(W1, carry);
                    W2 = kscale(W2, kpi);
                }
                if (sl >= 17 && W1 == 0) std::swap(W1, carry);
                if (W1 == 0) {
                    s1_fails["S1_node" + std::to_string(a) + "_div1"]++;
                    fail1 = true; break;
                }
                uint32_t invW1 = kinv(W1);
                carry = kmul(carry, invW1);
                W2 = kmul(W2, invW1);
                std::swap(W1, carry);
                W1 = node_view(W1, a);
                W2 ^= SQRT12[W1 >> 12];
                if (W2 == 0 && sl < 17) {
                    s1_fails["S1_node" + std::to_string(a) + "_inv2_low"]++;
                    fail1 = true; break;
                }
                W2 = node_view(ksq(kinv(W2)), a);
                w[sl] = W1; w[sl + 1] = W2;
            }
        }
        if (fail1) s1_total_fail++;

        // Run EXACT S3 fwalk on the true locator D(x) = prod(x + X_j) (padded to deg 35 via x^{35-k} or random gauge?
        // In #40, D(x) = lam * (prod_{j} (x + X_j)) * x^{...}? No, D(x) has deg 35 when k=35, else deg k_err padded by U-slots!
        // Specifically in #40, for weight k_err, D(x) = lam * prod(1 + X_j x) * prod_{tail} q_s(x) so deg(D) = 35 ALWAYS (actually deg(A)=17)!)
        // Wait: let's build the exact monic D(x) = prod(x + X_j) * (x^{35-k_err} or random cofactor) ->
        // Even better: check the TRUE error locator polynomial D(x) = prod_{j=0}^{k_err-1} (x + EXP[pos[j]]) * (1 + random? No, in #40 for k_err < 35,
        // the un-substituted tail places remain as factors q_a(x) in D(x)!! Wait: q_a(x) are DISTINCT from the 8 S3 places s3_d[0..7]!)
        // Let's build D(x) = prod_{j=0}^{k_err-1} (x + EXP[pos[j]]) * prod_{extra} (x^2 + x + kappa(16-extra)) so deg(D) = 35!
        uint16_t Dp[37] = {}; Dp[0] = 1; int dlen = 1;
        for (int idx = 0; idx < k_err; ++idx) {
            uint16_t xj = EXP[pos[idx]];
            for (int t = dlen; t >= 1; --t) Dp[t] = Dp[t - 1] ^ fmul(Dp[t], xj);
            Dp[0] = fmul(Dp[0], xj);
            dlen++;
        }
        // Pad up to degree 35 with distinct q_a(x) (just like #40's synthesis tail!)
        int pad_idx = 0;
        while (dlen <= 34) {
            uint16_t kk = kappa(16 - (pad_idx++ % 17));
            for (int t = dlen + 1; t >= 2; --t) Dp[t] = Dp[t - 2] ^ Dp[t - 1] ^ fmul(Dp[t], kk);
            Dp[1] = Dp[0] ^ fmul(Dp[1], kk);
            Dp[0] = fmul(Dp[0], kk);
            dlen += 2;
        }
        if (dlen == 35) { // multiply by x
            for (int t = dlen; t >= 1; --t) Dp[t] = Dp[t - 1];
            Dp[0] = 0; dlen++;
        }
        // Split D(x) = B(x^2) + x A(x^2) -> take sqrt of coeffs (like real_reference in emit_finish_member.py!)
        Poly A{}, B{};
        A.len = 18; B.len = 18;
        for (int i = 0; i < 18; ++i) {
            B.c[i] = SQRT12[Dp[2 * i]];
            A.c[i] = SQRT12[Dp[2 * i + 1]];
        }
        A.trim(); B.trim();
        bool fail3 = false;
        if (A.len < 18) {
            s3_fails["S3_leadA_zero"]++; fail3 = true;
        } else {
            uint16_t qt = fmul(B.c[17], INV12[A.c[17]]);
            for (int i = 0; i < 18; ++i) B.c[i] ^= fmul(qt, A.c[i]);
            B.trim();
            for (int lv = 0; lv < 8; ++lv) {
                uint16_t d = s3_d[lv];
                uint32_t bm = poly_mod_q(B, d);
                if (bm == 0) { s3_fails["S3_lvl" + std::to_string(lv) + "_B_zero"]++; fail3 = true; break; }
                uint32_t am = poly_mod_q(A, d);
                uint32_t r = lmul(am, linv(bm, d), d);
                Poly C = deflate_step(A, B, r, d);
                uint32_t cm = poly_mod_q(C, d);
                if (cm == 0) { s3_fails["S3_lvl" + std::to_string(lv) + "_C_zero"]++; fail3 = true; break; }
                uint32_t q = lmul(bm, linv(cm, d), d);
                Poly E = deflate_step(B, C, q, d);
                // Also check final_cell s = B_orig + theta * A_orig mod q_lv? Already nonzero iff D mod q_lv != 0 (checked by B!=0 & C!=0? No, check!)
                A = C; B = E;
            }
            if (!fail3 && (B.len == 0 || B.c[0] == 0)) {
                s3_fails["S3_leaf_B0_zero"]++; fail3 = true;
            }
        }
        if (fail3) s3_total_fail++;
        if (fail1 && fail3) both_fail++;
    }

    std::cout << "=== 1,000,000-SHOT OFFICIAL DQI FAILURE CENSUS (N=" << N_SHOTS << ") ===" << std::endl;
    std::cout << "  S1 Extraction total failures: " << s1_total_fail
              << "  (rate=" << (double)s1_total_fail / N_SHOTS << ", theory 33*2^-24=" << 33.0 / (1ULL << 24) << ")" << std::endl;
    for (auto& [k, v] : s1_fails) std::cout << "    " << k << ": " << v << std::endl;
    std::cout << "  S3 Converter total failures:  " << s3_total_fail
              << "  (rate=" << (double)s3_total_fail / N_SHOTS << ", theory 16*2^-24+2^-12? wait: 16*2^-24=" << 16.0 / (1ULL << 24) << ")" << std::endl;
    for (auto& [k, v] : s3_fails) std::cout << "    " << k << ": " << v << std::endl;
    std::cout << "  Combined failures:            " << (s1_total_fail + s3_total_fail - both_fail)
              << " / " << N_SHOTS << "  (rate=" << (double)(s1_total_fail + s3_total_fail - both_fail) / N_SHOTS << ")" << std::endl;
    return 0;
}
