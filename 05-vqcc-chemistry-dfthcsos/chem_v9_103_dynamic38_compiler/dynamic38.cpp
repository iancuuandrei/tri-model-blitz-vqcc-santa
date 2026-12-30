// SPDX-License-Identifier: Apache-2.0
// V9-TITAN Clean-Room C++20 Dynamic-Cut 3|8 + 4|7 FWHT Compiler Engine
// Supports H <= 256 (A <= 2048), bit-packed Gray-code 1-AND dynamic cuts,
// exact 2-AND in-place coset creation, L=7 and L<=15 FWHT paired-plane covers,
// and low-RAM execution (<= 60 MB RSS).

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

using u64 = uint64_t;
using u32 = uint32_t;
using u16 = uint16_t;
using u8  = uint8_t;

static inline u64 xorshift64(u64 *st) {
    u64 x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static inline void fwht_i32(int32_t *a, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; j++) {
                int32_t u = a[i + j];
                int32_t v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
}

/* =========================================================================
 * Bit-packed 256-bit and 512-bit vectors over GF(2)
 * ========================================================================= */
struct Vec256 {
    u64 w[4];

    inline bool zero() const { return (w[0] | w[1] | w[2] | w[3]) == 0; }
    inline Vec256 operator^(const Vec256 &o) const {
        return {{w[0] ^ o.w[0], w[1] ^ o.w[1], w[2] ^ o.w[2], w[3] ^ o.w[3]}};
    }
    inline Vec256 operator&(const Vec256 &o) const {
        return {{w[0] & o.w[0], w[1] & o.w[1], w[2] & o.w[2], w[3] & o.w[3]}};
    }
    inline void ixor(const Vec256 &o) {
        w[0] ^= o.w[0]; w[1] ^= o.w[1]; w[2] ^= o.w[2]; w[3] ^= o.w[3];
    }
    inline int lead() const {
        if (w[3]) return 255 - __builtin_clzll(w[3]);
        if (w[2]) return 191 - __builtin_clzll(w[2]);
        if (w[1]) return 127 - __builtin_clzll(w[1]);
        if (w[0]) return 63 - __builtin_clzll(w[0]);
        return -1;
    }
    inline int low() const {
        if (w[0]) return __builtin_ctzll(w[0]);
        if (w[1]) return 64 + __builtin_ctzll(w[1]);
        if (w[2]) return 128 + __builtin_ctzll(w[2]);
        if (w[3]) return 192 + __builtin_ctzll(w[3]);
        return -1;
    }
    inline bool bit(int i) const { return (w[i >> 6] >> (i & 63)) & 1ULL; }
    inline void toggle(int i) { w[i >> 6] ^= 1ULL << (i & 63); }
    static inline Vec256 single(int i) {
        Vec256 r{{0, 0, 0, 0}};
        r.w[i >> 6] = 1ULL << (i & 63);
        return r;
    }
    static inline Vec256 load(const u64 *p) {
        return {{p[0], p[1], p[2], p[3]}};
    }
};

struct Tagged256 {
    Vec256 base[256]{};
    Vec256 tag[256]{};
    u8 has[256]{};

    void clear() { memset(has, 0, sizeof(has)); }

    bool push(Vec256 v, Vec256 t) {
        for (int p; (p = v.lead()) >= 0;) {
            if (!has[p]) {
                base[p] = v;
                tag[p] = t;
                has[p] = 1;
                return true;
            }
            v.ixor(base[p]);
            t.ixor(tag[p]);
        }
        return false;
    }

    Vec256 image(Vec256 v) const {
        Vec256 y{{0, 0, 0, 0}};
        for (int p; (p = v.lead()) >= 0;) {
            y.ixor(tag[p]);
            v.ixor(base[p]);
        }
        return y;
    }
};

struct u128_mask {
    u64 lo, hi;
    inline bool zero() const { return (lo | hi) == 0; }
    inline int ctz() const {
        return lo ? __builtin_ctzll(lo) : (hi ? 64 + __builtin_ctzll(hi) : -1);
    }
    inline u128_mask operator^(const u128_mask &o) const { return {lo ^ o.lo, hi ^ o.hi}; }
    inline bool bit(int i) const {
        return i < 64 ? ((lo >> i) & 1ULL) : ((hi >> (i - 64)) & 1ULL);
    }
    static inline u128_mask single(int i) {
        return i < 64 ? u128_mask{1ULL << i, 0} : u128_mask{0, 1ULL << (i - 64)};
    }
};

struct u512 { u64 w[8]; };

static inline bool u512_zero(const u512 &a) {
    return (a.w[0]|a.w[1]|a.w[2]|a.w[3]|a.w[4]|a.w[5]|a.w[6]|a.w[7]) == 0;
}
static inline int u512_ctz(const u512 &a) {
    for (int i = 0; i < 8; i++)
        if (a.w[i]) return (i << 6) + __builtin_ctzll(a.w[i]);
    return -1;
}
static inline u512 u512_xor(const u512 &a, const u512 &b) {
    u512 r;
    for (int i = 0; i < 8; i++) r.w[i] = a.w[i] ^ b.w[i];
    return r;
}
static inline u512 make_tensor_gen(u64 s, u32 y, int m, int L) {
    u512 r{};
    for (int l = 0; l < L; l++) {
        if (!((y >> l) & 1u)) continue;
        int bit0 = l * m;
        int wi = bit0 >> 6, sh = bit0 & 63;
        r.w[wi] ^= (s << sh);
        if (sh > 0 && sh + m > 64 && wi + 1 < 8)
            r.w[wi + 1] ^= (s >> (64 - sh));
    }
    return r;
}

struct Mat512 {
    u512 piv[512];
    u8 has[512];
    int rank;
    void clear() { memset(has, 0, sizeof(has)); rank = 0; }
    int push(u512 a) {
        while (!u512_zero(a)) {
            int j = u512_ctz(a);
            if (!has[j]) { piv[j] = a; has[j] = 1; rank++; return j; }
            a = u512_xor(a, piv[j]);
        }
        return -1;
    }
};

struct Mat256 {
    Vec256 piv[256];
    u8 has[256];
    int rank;
    void clear() { memset(has, 0, sizeof(has)); rank = 0; }
    int push(Vec256 a) {
        while (!a.zero()) {
            int j = a.low();
            if (!has[j]) { piv[j] = a; has[j] = 1; rank++; return j; }
            a.ixor(piv[j]);
        }
        return -1;
    }
};

/* =========================================================================
 * MODULE A: Vec256 Fast Bit-Packed Gray-Code 1-AND Dynamic Cut (H <= 256)
 * ========================================================================= */
static inline bool deficient_256(const Vec256 *cols, int d, int q, int omit) {
    const int n = d - 2;
    if (n <= 0) return false;
    if (q < n) return true; // Pigeonhole: more columns than quotient bits -> guaranteed kernel!

    if (q <= 64) {
        const u64 mask = (q == 64) ? ~0ULL : ((1ULL << q) - 1ULL);
        u64 b[64]{};
        for (int i = 1; i < d; i++) {
            if (i == omit) continue;
            u64 a = cols[i].w[0] & mask;
            while (a) {
                int p = __builtin_ctzll(a);
                if (!b[p]) { b[p] = a; break; }
                a ^= b[p];
            }
            if (!a) return true;
        }
        return false;
    }

    if (q <= 128) {
        alignas(64) u64 w0[128]{}, w1[128]{};
        const u64 m1 = (q == 128) ? ~0ULL : ((1ULL << (q - 64)) - 1ULL);
        for (int i = 1, j = 0; i < d; i++) {
            if (i != omit) { w0[j] = cols[i].w[0]; w1[j++] = cols[i].w[1] & m1; }
        }
#ifdef __AVX512F__
        const int e = (n + 7) >> 3;
        for (int i = 0; i < n; i++) {
            const u64 a = w0[i], b = w1[i];
            if (!(a | b)) return true;
            const u64 u = a ? (a & -a) : (b & -b);
            const __m512i A = _mm512_set1_epi64((long long)a);
            const __m512i B = _mm512_set1_epi64((long long)b);
            const __m512i U = _mm512_set1_epi64((long long)u);
            for (int k = i >> 3; k < e; k++) {
                __m512i L = _mm512_load_si512(w0 + 8 * k);
                __m512i H = _mm512_load_si512(w1 + 8 * k);
                __mmask8 mk = _mm512_test_epi64_mask(a ? L : H, U);
                _mm512_store_si512(w0 + 8 * k, _mm512_mask_xor_epi64(L, mk, L, A));
                _mm512_store_si512(w1 + 8 * k, _mm512_mask_xor_epi64(H, mk, H, B));
            }
        }
#elif defined(__AVX2__)
        const int e = (n + 3) >> 2;
        const __m256i ZERO = _mm256_setzero_si256();
        for (int i = 0; i < n; i++) {
            const u64 a = w0[i], b = w1[i];
            if (!(a | b)) return true;
            const u64 u = a ? (a & -a) : (b & -b);
            const __m256i A = _mm256_set1_epi64x((long long)a);
            const __m256i B = _mm256_set1_epi64x((long long)b);
            const __m256i U = _mm256_set1_epi64x((long long)u);
            if (a) {
                for (int k = (i >> 2); k < e; k++) {
                    __m256i L = _mm256_load_si256((const __m256i *)(w0 + 4 * k));
                    __m256i H = _mm256_load_si256((const __m256i *)(w1 + 4 * k));
                    __m256i tst = _mm256_and_si256(L, U);
                    __m256i mk = _mm256_cmpeq_epi64(tst, U);
                    _mm256_store_si256((__m256i *)(w0 + 4 * k), _mm256_xor_si256(L, _mm256_and_si256(mk, A)));
                    _mm256_store_si256((__m256i *)(w1 + 4 * k), _mm256_xor_si256(H, _mm256_and_si256(mk, B)));
                }
            } else {
                for (int k = (i >> 2); k < e; k++) {
                    __m256i L = _mm256_load_si256((const __m256i *)(w0 + 4 * k));
                    __m256i H = _mm256_load_si256((const __m256i *)(w1 + 4 * k));
                    __m256i tst = _mm256_and_si256(H, U);
                    __m256i mk = _mm256_cmpeq_epi64(tst, U);
                    _mm256_store_si256((__m256i *)(w0 + 4 * k), _mm256_xor_si256(L, _mm256_and_si256(mk, A)));
                    _mm256_store_si256((__m256i *)(w1 + 4 * k), _mm256_xor_si256(H, _mm256_and_si256(mk, B)));
                }
            }
            (void)ZERO;
        }
#else
        for (int i = 0; i < n; i++) {
            const u64 a = w0[i], b = w1[i];
            if (!(a | b)) return true;
            const u64 u = a ? (a & -a) : (b & -b);
            for (int k = i + 1; k < n; k++) {
                if ((a ? w0[k] : w1[k]) & u) { w0[k] ^= a; w1[k] ^= b; }
            }
        }
#endif
        return false;
    }

    if (q <= 192) {
        alignas(64) u64 w0[128]{}, w1[128]{}, w2[128]{};
        const u64 m2 = (q == 192) ? ~0ULL : ((1ULL << (q - 128)) - 1ULL);
        for (int i = 1, j = 0; i < d; i++) {
            if (i != omit) {
                w0[j] = cols[i].w[0];
                w1[j] = cols[i].w[1];
                w2[j++] = cols[i].w[2] & m2;
            }
        }
#ifdef __AVX2__
        const int e = (n + 3) >> 2;
        for (int i = 0; i < n; i++) {
            const u64 a = w0[i], b = w1[i], c = w2[i];
            if (!(a | b | c)) return true;
            const int which = a ? 0 : (b ? 1 : 2);
            const u64 u = (which == 0) ? (a & -a) : ((which == 1) ? (b & -b) : (c & -c));
            const __m256i A = _mm256_set1_epi64x((long long)a);
            const __m256i B = _mm256_set1_epi64x((long long)b);
            const __m256i C = _mm256_set1_epi64x((long long)c);
            const __m256i U = _mm256_set1_epi64x((long long)u);
            const u64 *src = (which == 0) ? w0 : ((which == 1) ? w1 : w2);
            for (int k = (i >> 2); k < e; k++) {
                __m256i S = _mm256_load_si256((const __m256i *)(src + 4 * k));
                __m256i mk = _mm256_cmpeq_epi64(_mm256_and_si256(S, U), U);
                __m256i L0 = _mm256_load_si256((const __m256i *)(w0 + 4 * k));
                __m256i L1 = _mm256_load_si256((const __m256i *)(w1 + 4 * k));
                __m256i L2 = _mm256_load_si256((const __m256i *)(w2 + 4 * k));
                _mm256_store_si256((__m256i *)(w0 + 4 * k), _mm256_xor_si256(L0, _mm256_and_si256(mk, A)));
                _mm256_store_si256((__m256i *)(w1 + 4 * k), _mm256_xor_si256(L1, _mm256_and_si256(mk, B)));
                _mm256_store_si256((__m256i *)(w2 + 4 * k), _mm256_xor_si256(L2, _mm256_and_si256(mk, C)));
            }
        }
#else
        for (int i = 0; i < n; i++) {
            const u64 a = w0[i], b = w1[i], c = w2[i];
            if (!(a | b | c)) return true;
            const int which = a ? 0 : (b ? 1 : 2);
            const u64 u = (which == 0) ? (a & -a) : ((which == 1) ? (b & -b) : (c & -c));
            const u64 *src = (which == 0) ? w0 : ((which == 1) ? w1 : w2);
            for (int k = i + 1; k < n; k++) {
                if (src[k] & u) { w0[k] ^= a; w1[k] ^= b; w2[k] ^= c; }
            }
        }
#endif
        return false;
    }

    // 192 < q <= 256
    alignas(64) u64 w0[128]{}, w1[128]{}, w2[128]{}, w3[128]{};
    const u64 m3 = (q == 256) ? ~0ULL : ((1ULL << (q - 192)) - 1ULL);
    for (int i = 1, j = 0; i < d; i++) {
        if (i != omit) {
            w0[j] = cols[i].w[0];
            w1[j] = cols[i].w[1];
            w2[j] = cols[i].w[2];
            w3[j++] = cols[i].w[3] & m3;
        }
    }
    for (int i = 0; i < n; i++) {
        const u64 a = w0[i], b = w1[i], c = w2[i], e = w3[i];
        if (!(a | b | c | e)) return true;
        const int which = a ? 0 : (b ? 1 : (c ? 2 : 3));
        const u64 u = (which == 0) ? (a & -a) : ((which == 1) ? (b & -b) : ((which == 2) ? (c & -c) : (e & -e)));
        const u64 *src = (which == 0) ? w0 : ((which == 1) ? w1 : ((which == 2) ? w2 : w3));
        for (int k = i + 1; k < n; k++) {
            if (src[k] & u) { w0[k] ^= a; w1[k] ^= b; w2[k] ^= c; w3[k] ^= e; }
        }
    }
    return false;
}

static int cut_256_chunk(
    int d, int x_start, int q, const Vec256 *p, u64 seed, int budget,
    u64 *out, std::atomic<int> *found_flag
) {
    u64 rng = seed ? seed : 0x243f6a8885a308d3ULL;
    Vec256 cols[128]{};
    u64 lo_mask = (x_start >= 63) ? 0ULL : (((1ULL << std::min(d, 63)) - 1ULL) & ~((1ULL << x_start) - 1ULL));
    u64 hi_mask = (d <= 63) ? 0ULL : (((1ULL << (d - 63)) - 1ULL) & ~((x_start > 63) ? ((1ULL << (x_start - 63)) - 1ULL) : 0ULL));
    u64 init = xorshift64(&rng) & lo_mask;
    u64 extra = xorshift64(&rng) & hi_mask;
    if (!init && !extra) {
        if (x_start < 63) init = 1ULL << x_start;
        else extra = 1ULL << (x_start - 63);
    }
    for (int i = x_start; i < d; i++) {
        if ((i < 63) ? ((init >> i) & 1ULL) : ((extra >> (i - 63)) & 1ULL)) {
            const Vec256 *row = p + i * d;
            for (int j = 1; j < d; j++) cols[j].ixor(row[j]);
        }
    }
    int nx = d - x_start;
    int ig[128];
    for (int i = 0; i < nx; i++) ig[i] = x_start + i;
    for (int i = nx - 1; i > 0; i--) {
        int j = (int)(xorshift64(&rng) % (u64)(i + 1));
        std::swap(ig[i], ig[j]);
    }

    for (int s = 0; s < budget; s++) {
        if ((s & 2047) == 0 && found_flag && found_flag->load(std::memory_order_relaxed))
            return -1;
        if (s > 0) {
            int idx = ig[__builtin_ctz((u32)s) % nx];
            if (idx < 63) init ^= 1ULL << idx;
            else extra ^= 1ULL << (idx - 63);
            const Vec256 *row = p + idx * d;
            for (int j = 1; j < d; j++) cols[j].ixor(row[j]);
        }
        int omit = init ? __builtin_ctzll(init) : (extra ? 63 + __builtin_ctzll(extra) : -1);
        if (omit < 0) continue;
        if (d <= 126 && q >= d - 2) {
            if (!deficient_256(cols, d, q, omit)) continue;
        }
        Vec256 bs[256]{}, co[256]{};
        u8 has[256]{};
        for (int j = 1; j < d; j++) {
            Vec256 a = cols[j];
            Vec256 y = Vec256::single(j);
            for (int h; (h = a.low()) >= 0;) {
                if (h >= q) {
                    out[0] = init;
                    out[1] = extra;
                    out[2] = y.w[0];
                    out[3] = y.w[1];
                    return s + 1;
                }
                if (!has[h]) {
                    bs[h] = a;
                    co[h] = y;
                    has[h] = 1;
                    break;
                }
                a.ixor(bs[h]);
                y.ixor(co[h]);
            }
        }
    }
    return -1;
}

API int steer_cut_256(
    int H, int d, int x_start, int n_goals,
    const u64 *w_pack, const u64 *g_pack, const u64 *z0_pack,
    u64 seed, int budget, int n_threads, u64 *out
) {
    if (H <= 0 || H > 256 || d >= 127 || d < 2 || x_start < 1 || x_start >= d) return -5;
    Vec256 z0 = Vec256::load(z0_pack);
    Tagged256 B;
    B.clear();
    std::vector<Vec256> w(d);
    for (int i = 0; i < d; i++) {
        w[i] = Vec256::load(w_pack + 4 * i);
        if (!B.push(w[i], {{0, 0, 0, 0}})) return -2;
    }
    int a = 0;
    for (int i = 0; i < n_goals; i++) {
        Vec256 gv = Vec256::load(g_pack + 4 * i);
        if (B.push(gv, Vec256::single(H - 1 - a))) a++;
    }
    if (!a) return -3;
    int q_T = 0;
    for (int i = 0; i < H; i++) {
        if (!z0.bit(i) && B.push(Vec256::single(i), Vec256::single(q_T))) q_T++;
    }
    int q_all = q_T;
    for (int i = 0; i < H; i++) {
        if (z0.bit(i) && B.push(Vec256::single(i), Vec256::single(q_all))) q_all++;
    }
    if (q_all != H - d - a) return -4;

    std::vector<Vec256> p((size_t)d * d);
    for (int i = x_start; i < d; i++)
        for (int j = 1; j < d; j++)
            if (i != j) p[(size_t)i * d + j] = B.image(w[i] & w[j]);

    if (n_threads <= 1 || budget < 4096) {
        return cut_256_chunk(d, x_start, q_T, p.data(), seed, budget, out, nullptr);
    }
    if (n_threads > 4) n_threads = 4;
    std::atomic<int> found_flag(0);
    int res_steps[4] = {-1, -1, -1, -1};
    u64 res_out[4][4]{};
    int per_t = (budget + n_threads - 1) / n_threads;
    std::vector<std::thread> ts;
    for (int tid = 0; tid < n_threads; tid++) {
        ts.emplace_back([&, tid]() {
            u64 tseed = seed ^ (0x9e3779b97f4a7c15ULL * (u64)(tid + 1));
            int r = cut_256_chunk(d, x_start, q_T, p.data(), tseed, per_t, res_out[tid], &found_flag);
            if (r > 0) {
                res_steps[tid] = r;
                found_flag.store(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto &t : ts) t.join();
    for (int tid = 0; tid < n_threads; tid++) {
        if (res_steps[tid] > 0) {
            memcpy(out, res_out[tid], 4 * sizeof(u64));
            return res_steps[tid];
        }
    }
    return -1;
}

/* =========================================================================
 * MODULE A2: Exact 2-AND In-Place Coset Creation (H <= 256)
 * Solves (u1 & v1) ^ (u2 & v2) in (W + Z_goals) \ W with 0 extra ancillas!
 * ========================================================================= */
API int coset_2and_256(
    int H, int d, int n_goals,
    const u64 *w_pack, const u64 *g_pack,
    u64 seed, int max_tries, u64 *out_8
) {
    if (H <= 0 || H > 256 || d >= 127 || d < 3) return -5;
    Tagged256 B;
    B.clear();
    std::vector<Vec256> w(d);
    for (int i = 0; i < d; i++) {
        w[i] = Vec256::load(w_pack + 4 * i);
        if (!B.push(w[i], {{0, 0, 0, 0}})) return -2;
    }
    int a = 0;
    for (int i = 0; i < n_goals; i++) {
        Vec256 gv = Vec256::load(g_pack + 4 * i);
        if (B.push(gv, Vec256::single(H - 1 - a))) a++;
    }
    if (!a) return -3;
    int q = 0;
    for (int i = 0; i < H; i++) {
        if (B.push(Vec256::single(i), Vec256::single(q))) q++;
    }
    if (q != H - d - a) return -4;

    u64 rng = seed ? seed : 0x517cc1b727220a95ULL;
    auto rand_u = [&](u64 &m_lo, u64 &m_hi, Vec256 &u_vec) {
        m_lo = 0; m_hi = 0; u_vec = {{0, 0, 0, 0}};
        // Pick random linear combo of w[1..d-1]
        for (int tries = 0; tries < 16; tries++) {
            u64 r0 = xorshift64(&rng);
            u64 r1 = xorshift64(&rng);
            if (d <= 64) {
                u64 mk = (d == 64) ? ~1ULL : (((1ULL << d) - 1ULL) & ~1ULL);
                m_lo = r0 & mk;
                m_hi = 0;
            } else {
                m_lo = r0 & ~1ULL;
                m_hi = r1 & ((1ULL << (d - 64)) - 1ULL);
            }
            if (m_lo | m_hi) break;
        }
        for (int i = 1; i < d; i++) {
            bool on = (i < 64) ? ((m_lo >> i) & 1ULL) : ((m_hi >> (i - 64)) & 1ULL);
            if (on) u_vec.ixor(w[i]);
        }
    };

    for (int tr = 0; tr < max_tries; tr++) {
        u64 u1_lo, u1_hi, u2_lo, u2_hi;
        Vec256 u1, u2;
        rand_u(u1_lo, u1_hi, u1);
        rand_u(u2_lo, u2_hi, u2);
        if ((u1_lo == u2_lo && u1_hi == u2_hi) || u1.zero() || u2.zero()) continue;

        Vec256 bs[256]{};
        Vec256 co[256]{}; // bits 0..127 = v1 mask, bits 128..255 = v2 mask
        u8 has[256]{};

        for (int pass = 0; pass < 2; pass++) {
            const Vec256 &uu = (pass == 0) ? u1 : u2;
            const int bit_off = pass * 128;
            for (int j = 1; j < d; j++) {
                Vec256 img = B.image(uu & w[j]);
                Vec256 tag = Vec256::single(bit_off + j);
                for (int h; (h = img.low()) >= 0;) {
                    if (h >= q) {
                        out_8[0] = u1_lo; out_8[1] = u1_hi;
                        out_8[2] = tag.w[0]; out_8[3] = tag.w[1];
                        out_8[4] = u2_lo; out_8[5] = u2_hi;
                        out_8[6] = tag.w[2]; out_8[7] = tag.w[3];
                        return tr + 1;
                    }
                    if (!has[h]) {
                        bs[h] = img;
                        co[h] = tag;
                        has[h] = 1;
                        break;
                    }
                    img.ixor(bs[h]);
                    tag.ixor(co[h]);
                }
            }
        }
    }
    return -1;
}

API int order_pairs_256(
    int W, int n_anc, const u64 *anc_pack, const u64 *pairs_pack,
    int n_pref, int tries, u64 seed, int *out_order
) {
    if (W <= 0 || W > 512) return -1;
    std::vector<Vec256> base_piv(256);
    std::vector<u8> base_has(256, 0);
    int base_rk = 0;
    for (int i = 0; i < n_anc; i++) {
        Vec256 v = Vec256::load(anc_pack + 4 * i);
        for (int p; (p = v.lead()) >= 0;) {
            if (!base_has[p]) { base_piv[p] = v; base_has[p] = 1; base_rk++; break; }
            v.ixor(base_piv[p]);
        }
    }
    std::vector<Vec256> F(W), G(W);
    for (int i = 0; i < W; i++) {
        F[i] = Vec256::load(pairs_pack + 8 * i);
        G[i] = Vec256::load(pairs_pack + 8 * i + 4);
    }
    u64 rng = seed ? seed : 0x123456789abcdefULL;
    int best_rk = 9999;
    std::vector<int> best_ord(W);
    std::vector<int> perm(W);
    for (int i = 0; i < W; i++) perm[i] = i;

    for (int tr = 0; tr < tries; tr++) {
        for (int i = W - 1; i > 0; i--) {
            int j = (int)(xorshift64(&rng) % (u64)(i + 1));
            std::swap(perm[i], perm[j]);
        }
        std::vector<Vec256> piv = base_piv;
        std::vector<u8> has = base_has;
        int rk = base_rk;
        for (int idx = n_pref; idx < W; idx++) {
            int pi = perm[idx];
            Vec256 vs[2] = {F[pi], G[pi]};
            for (int t = 0; t < 2; t++) {
                Vec256 v = vs[t];
                for (int p; (p = v.lead()) >= 0;) {
                    if (!has[p]) { piv[p] = v; has[p] = 1; rk++; break; }
                    v.ixor(piv[p]);
                }
            }
        }
        if (rk < best_rk) {
            best_rk = rk;
            best_ord = perm;
        }
    }
    memcpy(out_order, best_ord.data(), (size_t)W * sizeof(int));
    return best_rk;
}

/* =========================================================================
 * MODULE B: L=7 FWHT Beam Paired-Plane Cover Solver for 3|8
 * ========================================================================= */
static int nullspace_u64(const u64 *rows, int k_eq, int m, u64 *out_ns, int max_ns) {
    u64 piv[64]{};
    for (int i = 0; i < k_eq; i++) {
        u64 v = rows[i];
        while (v) {
            int j = __builtin_ctzll(v);
            if (!piv[j]) { piv[j] = v; break; }
            v ^= piv[j];
        }
    }
    for (int j = m - 1; j >= 0; j--) {
        if (!piv[j]) continue;
        for (int i = 0; i < j; i++)
            if (piv[i] && ((piv[i] >> j) & 1ULL)) piv[i] ^= piv[j];
    }
    int cnt = 0;
    for (int f = 0; f < m && cnt < max_ns; f++) {
        if (!piv[f]) {
            u64 x = 1ULL << f;
            for (int j = 0; j < m; j++)
                if (piv[j] && ((piv[j] >> f) & 1ULL)) x |= (1ULL << j);
            out_ns[cnt++] = x;
        }
    }
    return cnt;
}

static void expand_q7(const u64 *q, u64 *qy) {
    qy[0] = 0;
    for (int y = 1; y < 128; y++) {
        int l = __builtin_ctz((u32)y);
        qy[y] = qy[y ^ (1 << l)] ^ q[l];
    }
}

static inline bool is_linear_low7(u16 y) {
    // Nonzero linear combinations of l0=0x55, l1=0x66, l2=0x78
    return y == 0x55 || y == 0x66 || y == 0x78 ||
           y == 0x33 || y == 0x2d || y == 0x1e || y == 0x4b;
}

struct Pair64 { u64 s; u16 y, z; };

struct BeamState7 {
    int d;
    u128_mask basis[40];
    u64 hash;
    std::vector<Pair64> pool;
};

static u64 canonicalize_u128(u128_mask *b, int d) {
    u128_mask piv[128]{};
    int pcols[40], np = 0;
    for (int i = 0; i < d; i++) {
        u128_mask v = b[i];
        while (!v.zero()) {
            int j = v.ctz();
            if (piv[j].zero()) { piv[j] = v; pcols[np++] = j; break; }
            v = v ^ piv[j];
        }
    }
    std::sort(pcols, pcols + np);
    for (int a = np - 1; a >= 0; a--) {
        int pa = pcols[a];
        for (int c = 0; c < a; c++) {
            int pc = pcols[c];
            if (piv[pc].bit(pa)) piv[pc] = piv[pc] ^ piv[pa];
        }
    }
    u64 h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < np; i++) {
        b[i] = piv[pcols[i]];
        h ^= b[i].lo; h *= 0x100000001b3ULL;
        h ^= b[i].hi; h *= 0x100000001b3ULL;
    }
    return h;
}

static bool extract_cover_l7(
    const std::vector<Pair64> &pool, int m, int target_rank, int need_pairs, u64 *rng,
    u64 *out_s, u32 *out_y, u32 *out_z, int *out_npairs
) {
    int psz = (int)pool.size();
    if (psz < need_pairs) return false;
    Mat512 cov, backup;
    cov.clear();
    for (int i = 0; i < psz && cov.rank < target_rank; i++) {
        cov.push(make_tensor_gen(pool[i].s, pool[i].y, m, 7));
        cov.push(make_tensor_gen(pool[i].s, pool[i].z, m, 7));
    }
    if (cov.rank < target_rank) return false;

    // Split indices into linear-low pairs first, then remaining pairs
    std::vector<int> lin_idx, non_idx;
    lin_idx.reserve(psz);
    non_idx.reserve(psz);
    for (int i = 0; i < psz; i++) {
        if (is_linear_low7(pool[i].y) && is_linear_low7(pool[i].z))
            lin_idx.push_back(i);
        else
            non_idx.push_back(i);
    }

    std::vector<int> idx(psz);
    for (int tr = 0; tr < 192; tr++) {
        if (tr < 96 && !lin_idx.empty()) {
            // Bias first half of trials to pick linear-low pairs first (enables w=91/96 bootstrap!)
            for (int i = (int)lin_idx.size() - 1; i > 0; i--) {
                int j = (int)(xorshift64(rng) % (u64)(i + 1));
                std::swap(lin_idx[i], lin_idx[j]);
            }
            for (int i = (int)non_idx.size() - 1; i > 0; i--) {
                int j = (int)(xorshift64(rng) % (u64)(i + 1));
                std::swap(non_idx[i], non_idx[j]);
            }
            int k = 0;
            for (int x : lin_idx) idx[k++] = x;
            for (int x : non_idx) idx[k++] = x;
        } else {
            for (int i = 0; i < psz; i++) idx[i] = i;
            for (int i = psz - 1; i > 0; i--) {
                int j = (int)(xorshift64(rng) % (u64)(i + 1));
                std::swap(idx[i], idx[j]);
            }
        }
        cov.clear();
        int chosen = 0;
        for (int i = 0; i < psz && chosen < need_pairs; i++) {
            const Pair64 &pr = pool[idx[i]];
            u512 v1 = make_tensor_gen(pr.s, pr.y, m, 7);
            u512 v2 = make_tensor_gen(pr.s, pr.z, m, 7);
            backup = cov;
            if (cov.push(v1) >= 0 && cov.push(v2) >= 0) {
                out_s[chosen] = pr.s; out_y[chosen] = pr.y; out_z[chosen] = pr.z;
                chosen++;
            } else {
                cov = backup;
            }
        }
        if (chosen == need_pairs && cov.rank == target_rank) {
            *out_npairs = chosen;
            return true;
        }
    }
    return false;
}

static bool solve_beam_l7_single(
    int m, int d_phi, int d_target, int beam_w,
    const u64 *phi_7, u64 rst_seed,
    const std::vector<u16> &pl_y, const std::vector<u16> &pl_z,
    int need_pairs, int target_rank,
    u64 *out_s, u32 *out_y, u32 *out_z,
    std::atomic<int> *best_rst, int my_idx
) {
    u64 rng = rst_seed ? rst_seed : 0x517cc1b727220a95ULL;
    int n_planes = (int)pl_y.size();
    int d_init = (m - 5) / 2;
    if (d_init < 1) d_init = 1;
    if (d_init > d_target) d_init = d_target;

    std::vector<u64> phi_y((size_t)d_phi * 128);
    for (int i = 0; i < d_phi; i++)
        expand_q7(phi_7 + (size_t)i * 7, phi_y.data() + (size_t)i * 128);

    std::vector<u64> pl_piv((size_t)n_planes * 64, 0);
    std::vector<int> pl_rk(n_planes, 0);
    u128_mask init_basis[40]{};
    u128_mask q_piv[128]{};
    u64 cand_qy[128];

    auto eval_mask_qy = [&](const u128_mask &cm, u64 *dst) {
        memset(dst, 0, 128 * sizeof(u64));
        for (int i = 0; i < d_phi; i++) {
            if (cm.bit(i)) {
                const u64 *src = phi_y.data() + (size_t)i * 128;
                for (int y = 0; y < 128; y++) dst[y] ^= src[y];
            }
        }
    };
    auto rand_indep = [&](u128_mask *piv_arr) -> u128_mask {
        for (int tr = 0; tr < 64; tr++) {
            u128_mask cm{0, 0};
            if (d_phi <= 64) {
                u64 mask = (d_phi == 64) ? ~0ULL : ((1ULL << d_phi) - 1ULL);
                cm.lo = xorshift64(&rng) & mask;
            } else {
                cm.lo = xorshift64(&rng);
                cm.hi = xorshift64(&rng) & ((d_phi == 128) ? ~0ULL : ((1ULL << (d_phi - 64)) - 1ULL));
            }
            u128_mask v = cm;
            while (!v.zero()) {
                int j = v.ctz();
                if (piv_arr[j].zero()) return cm;
                v = v ^ piv_arr[j];
            }
        }
        return {0, 0};
    };
    auto insert_mask = [&](u128_mask *piv_arr, u128_mask v) -> bool {
        while (!v.zero()) {
            int j = v.ctz();
            if (piv_arr[j].zero()) { piv_arr[j] = v; return true; }
            v = v ^ piv_arr[j];
        }
        return false;
    };

    for (int cur_d = 0; cur_d < d_init; cur_d++) {
        if (best_rst && my_idx >= best_rst->load(std::memory_order_relaxed)) return false;
        int n_cand = (cur_d >= d_init - 5) ? 256 : ((cur_d >= d_init - 8) ? 64 : 1);
        double best_sc = -1.0;
        u128_mask best_cm{0, 0};
        for (int ci = 0; ci < n_cand; ci++) {
            u128_mask cm = rand_indep(q_piv);
            if (cm.zero()) continue;
            if (n_cand == 1) { best_cm = cm; best_sc = 1.0; break; }
            eval_mask_qy(cm, cand_qy);
            double sc = 0.0;
            for (int pi = 0; pi < n_planes; pi++) {
                const u64 *pv = pl_piv.data() + (size_t)pi * 64;
                int rk = pl_rk[pi];
                u64 v1 = cand_qy[pl_y[pi]], v2 = cand_qy[pl_z[pi]];
                while (v1) { int b = __builtin_ctzll(v1); if (pv[b]) v1 ^= pv[b]; else break; }
                int add = 0, b1 = -1;
                if (v1) { add = 1; b1 = __builtin_ctzll(v1); }
                while (v2) {
                    int b = __builtin_ctzll(v2);
                    if (pv[b]) v2 ^= pv[b]; else if (b == b1) v2 ^= v1; else break;
                }
                if (v2) add++;
                int ns = m - (rk + add);
                if (ns > 0) sc += (double)(1ULL << std::min(ns, 18));
            }
            if (sc > best_sc) { best_sc = sc; best_cm = cm; }
        }
        if (best_sc < 0.0) return false;
        insert_mask(q_piv, best_cm);
        init_basis[cur_d] = best_cm;
        eval_mask_qy(best_cm, cand_qy);
        for (int pi = 0; pi < n_planes; pi++) {
            u64 *pv = pl_piv.data() + (size_t)pi * 64;
            u64 vs[2] = {cand_qy[pl_y[pi]], cand_qy[pl_z[pi]]};
            for (int t = 0; t < 2; t++) {
                u64 v = vs[t];
                while (v) {
                    int b = __builtin_ctzll(v);
                    if (!pv[b]) { pv[b] = v; pl_rk[pi]++; break; }
                    v ^= pv[b];
                }
            }
        }
    }

    BeamState7 st0;
    st0.d = d_init;
    memcpy(st0.basis, init_basis, d_init * sizeof(u128_mask));
    st0.hash = canonicalize_u128(st0.basis, d_init);
    st0.pool.reserve(131072);
    u64 init_qy[40][128];
    for (int i = 0; i < d_init; i++) eval_mask_qy(st0.basis[i], init_qy[i]);
    u64 rows_eq[80], ns_b[64];
    for (int pi = 0; pi < n_planes; pi++) {
        u16 y = pl_y[pi], z = pl_z[pi];
        for (int i = 0; i < d_init; i++) {
            rows_eq[2 * i] = init_qy[i][y];
            rows_eq[2 * i + 1] = init_qy[i][z];
        }
        int k_ns = nullspace_u64(rows_eq, 2 * d_init, m, ns_b, 64);
        if (k_ns <= 0) continue;
        int lim = std::min(k_ns, 9);
        int n_enum = (1 << lim) - 1;
        for (int cm = 1; cm <= n_enum && (int)st0.pool.size() < 524288; cm++) {
            u64 s = 0; int t = cm;
            while (t) { int j = __builtin_ctz((u32)t); s ^= ns_b[j]; t &= t - 1; }
            st0.pool.push_back({s, y, z});
        }
    }
    if ((int)st0.pool.size() < need_pairs) return false;
    if (d_init == d_target) {
        int np = 0;
        return extract_cover_l7(st0.pool, m, target_rank, need_pairs, &rng, out_s, out_y, out_z, &np);
    }

    std::vector<BeamState7> beam;
    beam.push_back(std::move(st0));
    std::vector<int32_t> hist(1 << 17);
    u64 Bqy[17][128];
    u128_mask B_masks[17];

    struct CandChild {
        int score;
        int parent_idx;
        u128_mask new_mask;
        u64 hash;
        u128_mask new_basis[40];
    };

    for (int step_d = d_init; step_d < d_target; step_d++) {
        if (best_rst && my_idx >= best_rst->load(std::memory_order_relaxed)) return false;
        int rem_dim = d_phi - step_d;
        int K_cap = (beam.size() <= 8) ? 17 : ((step_d >= d_target - 3) ? 16 : 14);
        int K = std::min(rem_dim, K_cap);
        if (K <= 0) return false;
        int keep_per_parent = (step_d == d_init) ? beam_w : ((step_d + 1 == d_target) ? 16 : 20);

        std::vector<CandChild> cands;
        cands.reserve((size_t)beam.size() * keep_per_parent);
        std::unordered_set<u64> seen_h;
        seen_h.reserve((size_t)beam.size() * keep_per_parent * 2);

        for (int bi = 0; bi < (int)beam.size(); bi++) {
            const BeamState7 &st = beam[bi];
            int psz = (int)st.pool.size();
            if (psz < need_pairs) continue;

            u128_mask comp_piv[128]{};
            for (int i = 0; i < step_d; i++) insert_mask(comp_piv, st.basis[i]);
            int got = 0;
            if (rem_dim <= K) {
                for (int i = 0; i < d_phi && got < K; i++) {
                    u128_mask e = u128_mask::single(i);
                    if (insert_mask(comp_piv, e)) {
                        B_masks[got] = e;
                        memcpy(Bqy[got], phi_y.data() + (size_t)i * 128, 128 * sizeof(u64));
                        got++;
                    }
                }
            } else {
                for (int tr = 0; tr < 2000 && got < K; tr++) {
                    u128_mask cm = rand_indep(comp_piv);
                    if (!cm.zero() && insert_mask(comp_piv, cm)) {
                        B_masks[got] = cm;
                        eval_mask_qy(cm, Bqy[got]);
                        got++;
                    }
                }
            }
            int Ku = got;
            if (Ku <= 0) continue;
            int u_hsz = 1 << Ku;
            memset(hist.data(), 0, (size_t)u_hsz * sizeof(int32_t));
            for (int i = 0; i < psz; i++) {
                u64 s = st.pool[i].s; u16 y = st.pool[i].y, z = st.pool[i].z;
                u32 sx = 0, sy = 0;
                for (int j = 0; j < Ku; j++) {
                    sx |= (u32)(__builtin_parityll(Bqy[j][y] & s)) << j;
                    sy |= (u32)(__builtin_parityll(Bqy[j][z] & s)) << j;
                }
                hist[sx]++; hist[sy]++; hist[sx ^ sy]++;
            }
            fwht_i32(hist.data(), u_hsz);
            int min_h = 4 * need_pairs - psz;
            std::vector<std::pair<int32_t, int>> top;
            top.reserve(256);
            for (int cm = 1; cm < u_hsz; cm++) {
                if (hist[cm] >= min_h) top.push_back({hist[cm], cm});
            }
            if ((int)top.size() > keep_per_parent) {
                std::nth_element(top.begin(), top.begin() + keep_per_parent, top.end(),
                                 [](const auto &a, const auto &b) { return a.first > b.first; });
                top.resize(keep_per_parent);
            }
            for (const auto &kv : top) {
                int surv = (kv.first + psz) >> 2;
                int cm = kv.second;
                u128_mask nm{0, 0};
                for (int j = 0; j < Ku; j++) if ((cm >> j) & 1) nm = nm ^ B_masks[j];
                CandChild ch;
                ch.score = surv;
                ch.parent_idx = bi;
                ch.new_mask = nm;
                memcpy(ch.new_basis, st.basis, step_d * sizeof(u128_mask));
                ch.new_basis[step_d] = nm;
                ch.hash = canonicalize_u128(ch.new_basis, step_d + 1);
                if (seen_h.insert(ch.hash).second) cands.push_back(std::move(ch));
            }
        }
        if (cands.empty()) return false;
        int take = std::min((int)cands.size(), (step_d + 1 == d_target) ? std::max(beam_w, 128) : beam_w);
        if ((int)cands.size() > take) {
            std::nth_element(cands.begin(), cands.begin() + take, cands.end(),
                             [](const CandChild &a, const CandChild &b) { return a.score > b.score; });
            cands.resize(take);
        }
        std::sort(cands.begin(), cands.end(),
                  [](const CandChild &a, const CandChild &b) { return a.score > b.score; });

        std::vector<BeamState7> next_beam;
        next_beam.reserve(take);
        for (int ci = 0; ci < take; ci++) {
            const CandChild &ch = cands[ci];
            const BeamState7 &par = beam[ch.parent_idx];
            eval_mask_qy(ch.new_mask, cand_qy);
            std::vector<Pair64> npool;
            npool.reserve((size_t)ch.score + 8);
            for (const Pair64 &pr : par.pool) {
                if (!__builtin_parityll(cand_qy[pr.y] & pr.s) && !__builtin_parityll(cand_qy[pr.z] & pr.s)) {
                    npool.push_back(pr);
                }
            }
            if ((int)npool.size() < need_pairs) continue;
            if (step_d + 1 == d_target) {
                int np = 0;
                if (extract_cover_l7(npool, m, target_rank, need_pairs, &rng, out_s, out_y, out_z, &np))
                    return true;
            } else {
                BeamState7 nst;
                nst.d = step_d + 1;
                memcpy(nst.basis, ch.new_basis, nst.d * sizeof(u128_mask));
                nst.hash = ch.hash;
                nst.pool = std::move(npool);
                next_beam.push_back(std::move(nst));
            }
        }
        if (step_d + 1 == d_target) return false;
        beam.swap(next_beam);
        if (beam.empty()) return false;
    }
    return false;
}

API int solve_pairs_l7_fwht(
    int m, int d_phi, int d_target, int beam_w,
    const u64 *phi_7, u64 seed, int n_restarts, int n_threads,
    u64 *out_s, u32 *out_y, u32 *out_z, int *out_npairs
) {
    if (m < 4 || m > 64 || d_phi <= 0 || d_phi > 128 || d_target < 0 || d_target > d_phi || d_target > 40)
        return 0;
    if ((7 * m - d_target) & 1) return 0;
    int target_rank = 7 * m - d_target;
    int need_pairs = target_rank / 2;
    if (beam_w < 8) beam_w = 8;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 2) n_threads = 2; // Keep RSS well under 450 MB
    if (n_threads > n_restarts) n_threads = n_restarts;

    std::vector<u16> pl_y, pl_z;
    pl_y.reserve(2667); pl_z.reserve(2667);
    for (u16 y = 1; y < 128; y++)
        for (u16 z = y + 1; z < 128; z++)
            if ((u16)(y ^ z) > z) { pl_y.push_back(y); pl_z.push_back(z); }

    std::atomic<int> best_rst(n_restarts + 1);
    std::vector<u64> res_s((size_t)n_restarts * 256);
    std::vector<u32> res_y((size_t)n_restarts * 256);
    std::vector<u32> res_z((size_t)n_restarts * 256);
    std::vector<int> res_ok(n_restarts, 0);

    auto worker = [&](int tid) {
        for (int r = tid; r < n_restarts; r += n_threads) {
            if (r >= best_rst.load(std::memory_order_relaxed)) break;
            u64 rseed = seed ^ (0x9e3779b97f4a7c15ULL * (u64)(r + 1));
            bool ok = solve_beam_l7_single(
                m, d_phi, d_target, beam_w, phi_7, rseed, pl_y, pl_z, need_pairs, target_rank,
                res_s.data() + (size_t)r * 256, res_y.data() + (size_t)r * 256, res_z.data() + (size_t)r * 256,
                &best_rst, r
            );
            if (ok) {
                res_ok[r] = 1;
                int prev = best_rst.load();
                while (r < prev && !best_rst.compare_exchange_weak(prev, r)) {}
            }
        }
    };
    if (n_threads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> ts;
        for (int tid = 0; tid < n_threads; tid++) ts.emplace_back(worker, tid);
        for (auto &t : ts) t.join();
    }

    int win = best_rst.load();
    if (win >= n_restarts || !res_ok[win]) return 0;
    memcpy(out_s, res_s.data() + (size_t)win * 256, need_pairs * sizeof(u64));
    memcpy(out_y, res_y.data() + (size_t)win * 256, need_pairs * sizeof(u32));
    memcpy(out_z, res_z.data() + (size_t)win * 256, need_pairs * sizeof(u32));
    *out_npairs = need_pairs;
    return 1;
}

/* =========================================================================
 * MODULE C: L <= 15 Exact K(s) + FWHT Relation-Subspace Cover for 4|7
 * ========================================================================= */
static int nullspace_u16(const u16 *rows, int k_eq, int L, u16 *out_ns) {
    u16 piv[16]{};
    for (int i = 0; i < k_eq; i++) {
        u16 v = rows[i];
        while (v) {
            int j = __builtin_ctz((u32)v);
            if (!piv[j]) { piv[j] = v; break; }
            v ^= piv[j];
        }
    }
    for (int j = L - 1; j >= 0; j--) {
        if (!piv[j]) continue;
        for (int i = 0; i < j; i++)
            if (piv[i] && ((piv[i] >> j) & 1u)) piv[i] ^= piv[j];
    }
    int cnt = 0;
    for (int f = 0; f < L; f++) {
        if (!piv[f]) {
            u16 x = (u16)(1u << f);
            for (int j = 0; j < L; j++)
                if (piv[j] && ((piv[j] >> f) & 1u)) x |= (u16)(1u << j);
            out_ns[cnt++] = x;
        }
    }
    return cnt;
}

static inline Vec256 make_tensor_256(u32 s, u16 y, int m, int L) {
    Vec256 r{{0, 0, 0, 0}};
    u64 sv = (u64)s;
    for (int l = 0; l < L; l++) {
        if (!((y >> l) & 1u)) continue;
        int bit0 = l * m;
        int wi = bit0 >> 6, sh = bit0 & 63;
        r.w[wi] ^= (sv << sh);
        if (sh > 0 && sh + m > 64 && wi + 1 < 4)
            r.w[wi + 1] ^= (sv >> (64 - sh));
    }
    return r;
}

struct PairL15 { u16 s, y, z; };

struct BeamState15 {
    int d;
    u128_mask basis[48];
    u64 hash;
    std::vector<PairL15> pool;
};

static bool extract_cover_l15(
    const std::vector<PairL15> &pool, int L, int m, int target_rank, int need_pairs, u64 *rng,
    u32 *out_s, u32 *out_y, u32 *out_z, int *out_npairs
) {
    int psz = (int)pool.size();
    if (psz < need_pairs) return false;
    Mat256 cov, backup;
    cov.clear();
    for (int i = 0; i < psz && cov.rank < target_rank; i++) {
        cov.push(make_tensor_256(pool[i].s, pool[i].y, m, L));
        cov.push(make_tensor_256(pool[i].s, pool[i].z, m, L));
    }
    if (cov.rank < target_rank) return false;
    std::vector<int> idx(psz);
    for (int i = 0; i < psz; i++) idx[i] = i;
    for (int tr = 0; tr < 192; tr++) {
        for (int i = psz - 1; i > 0; i--) {
            int j = (int)(xorshift64(rng) % (u64)(i + 1));
            std::swap(idx[i], idx[j]);
        }
        cov.clear();
        int chosen = 0;
        for (int i = 0; i < psz && chosen < need_pairs; i++) {
            const PairL15 &pr = pool[idx[i]];
            Vec256 v1 = make_tensor_256(pr.s, pr.y, m, L);
            Vec256 v2 = make_tensor_256(pr.s, pr.z, m, L);
            backup = cov;
            if (cov.push(v1) >= 0 && cov.push(v2) >= 0) {
                out_s[chosen] = pr.s; out_y[chosen] = pr.y; out_z[chosen] = pr.z;
                chosen++;
            } else {
                cov = backup;
            }
        }
        if (chosen == need_pairs && cov.rank == target_rank) {
            *out_npairs = chosen;
            return true;
        }
    }
    return false;
}

// Evaluate row vector phi(s) in GF(2)^L for all s in 0 .. (1<<m)-1 using Gray/table expansion
static void expand_phi_l15_s(const u32 *phi_row, int L, int m, u16 *out_s) {
    // Transpose: bit_l_of_s = parity(phi_row[l] & s)
    // First compute per-bit-of-s vector in GF(2)^L: col[b] has bit l = (phi_row[l] >> b) & 1
    u16 col[16]{};
    for (int b = 0; b < m; b++) {
        u16 v = 0;
        for (int l = 0; l < L; l++)
            if ((phi_row[l] >> b) & 1u) v |= (u16)(1u << l);
        col[b] = v;
    }
    out_s[0] = 0;
    int n_s = 1 << m;
    for (int s = 1; s < n_s; s++) {
        int b = __builtin_ctz((u32)s);
        out_s[s] = out_s[s ^ (1 << b)] ^ col[b];
    }
}

API int solve_pairs_l15_group(
    int L, int m, int d_phi, int d_target, int beam_w,
    const u32 *phi_L, u64 seed, int n_restarts,
    u32 *out_s, u32 *out_y, u32 *out_z, int *out_npairs
) {
    if (L < 2 || L > 15 || m < 1 || m > 14 || L * m > 256) return 0;
    if (d_phi <= 0 || d_phi > 128 || d_target < 0 || d_target > d_phi || d_target > 48) return 0;
    if (((L * m - d_target) & 1) != 0) return 0;
    int target_rank = L * m - d_target;
    int need_pairs = target_rank / 2;
    if (beam_w < 8) beam_w = 8;

    int n_s = 1 << m;
    // Precompute phi_s[i][s] = 15-bit vector (phi_i * s)
    std::vector<u16> phi_s((size_t)d_phi * n_s);
    for (int i = 0; i < d_phi; i++) {
        expand_phi_l15_s(phi_L + (size_t)i * L, L, m, phi_s.data() + (size_t)i * n_s);
    }

    // Choose d_init so average dim(K(s)) is ~3..5 (small plane pool!)
    int d_init = std::min(d_target, std::max(1, L - ((m >= 11) ? 3 : ((m >= 9) ? 4 : 5))));

    for (int rst = 0; rst < n_restarts; rst++) {
        u64 rng = seed ^ (0x9e3779b97f4a7c15ULL * (u64)(rst + 1));
        u128_mask q_piv[128]{};
        u128_mask init_basis[48]{};
        std::vector<u16> cand_s(n_s);

        auto eval_mask_s = [&](const u128_mask &cm, u16 *dst) {
            memset(dst, 0, (size_t)n_s * sizeof(u16));
            for (int i = 0; i < d_phi; i++) {
                if (cm.bit(i)) {
                    const u16 *src = phi_s.data() + (size_t)i * n_s;
                    for (int s = 1; s < n_s; s++) dst[s] ^= src[s];
                }
            }
        };
        auto rand_indep = [&](u128_mask *piv_arr) -> u128_mask {
            for (int tr = 0; tr < 64; tr++) {
                u128_mask cm{0, 0};
                if (d_phi <= 64) {
                    u64 mask = (d_phi == 64) ? ~0ULL : ((1ULL << d_phi) - 1ULL);
                    cm.lo = xorshift64(&rng) & mask;
                } else {
                    cm.lo = xorshift64(&rng);
                    cm.hi = xorshift64(&rng) & ((d_phi == 128) ? ~0ULL : ((1ULL << (d_phi - 64)) - 1ULL));
                }
                u128_mask v = cm;
                while (!v.zero()) {
                    int j = v.ctz();
                    if (piv_arr[j].zero()) return cm;
                    v = v ^ piv_arr[j];
                }
            }
            return {0, 0};
        };
        auto insert_mask = [&](u128_mask *piv_arr, u128_mask v) -> bool {
            while (!v.zero()) {
                int j = v.ctz();
                if (piv_arr[j].zero()) { piv_arr[j] = v; return true; }
                v = v ^ piv_arr[j];
            }
            return false;
        };

        // Build d_init rows greedily maximizing expected surviving planes
        std::vector<u16> s_piv((size_t)n_s * 16, 0);
        std::vector<int> s_rk(n_s, 0);
        bool init_ok = true;
        for (int cur_d = 0; cur_d < d_init; cur_d++) {
            int n_cand = (d_init == d_phi) ? 1 : ((cur_d >= d_init - 4) ? 64 : ((cur_d >= d_init - 7) ? 24 : 1));
            double best_sc = -1.0;
            u128_mask best_cm{0, 0};
            if (d_init == d_phi) {
                best_cm = u128_mask::single(cur_d);
                best_sc = 1.0;
            } else {
                for (int ci = 0; ci < n_cand; ci++) {
                    u128_mask cm = rand_indep(q_piv);
                    if (cm.zero()) continue;
                    if (n_cand == 1) { best_cm = cm; best_sc = 1.0; break; }
                    eval_mask_s(cm, cand_s.data());
                    double sc = 0.0;
                    for (int s = 1; s < n_s; s++) {
                        const u16 *pv = s_piv.data() + (size_t)s * 16;
                        int rk = s_rk[s];
                        u16 v = cand_s[s];
                        while (v) {
                            int b = __builtin_ctz((u32)v);
                            if (pv[b]) v ^= pv[b]; else break;
                        }
                        int nk = L - (rk + (v ? 1 : 0));
                        if (nk >= 2) sc += (double)(1ULL << std::min(2 * nk - 2, 16));
                    }
                    if (sc > best_sc) { best_sc = sc; best_cm = cm; }
                }
            }
            if (best_sc < 0.0) { init_ok = false; break; }
            insert_mask(q_piv, best_cm);
            init_basis[cur_d] = best_cm;
            eval_mask_s(best_cm, cand_s.data());
            for (int s = 1; s < n_s; s++) {
                u16 *pv = s_piv.data() + (size_t)s * 16;
                u16 v = cand_s[s];
                while (v) {
                    int b = __builtin_ctz((u32)v);
                    if (!pv[b]) { pv[b] = v; s_rk[s]++; break; }
                    v ^= pv[b];
                }
            }
        }
        if (!init_ok) continue;

        // Enumerate surviving planes (s, y, z) from K(s)
        BeamState15 st0;
        st0.d = d_init;
        memcpy(st0.basis, init_basis, d_init * sizeof(u128_mask));
        st0.hash = canonicalize_u128(st0.basis, d_init);
        st0.pool.reserve(65536);

        std::vector<u16> init_s((size_t)d_init * n_s);
        for (int i = 0; i < d_init; i++)
            eval_mask_s(st0.basis[i], init_s.data() + (size_t)i * n_s);

        u16 rows_s[48], ns_y[16];
        for (int s = 1; s < n_s && (int)st0.pool.size() < 400000; s++) {
            for (int i = 0; i < d_init; i++) rows_s[i] = init_s[(size_t)i * n_s + s];
            int ks = nullspace_u16(rows_s, d_init, L, ns_y);
            if (ks < 2) continue;
            // Expand up to 2^min(ks, 6) nonzero vectors in K(s) and collect planes
            int lim = std::min(ks, 6);
            int nv = (1 << lim) - 1;
            u16 vecs[64];
            vecs[0] = 0;
            for (int c = 1; c <= nv; c++) {
                int b = __builtin_ctz((u32)c);
                vecs[c] = vecs[c ^ (1 << b)] ^ ns_y[b];
            }
            for (int a = 1; a <= nv && (int)st0.pool.size() < 400000; a++) {
                u16 y = vecs[a];
                for (int b = a + 1; b <= nv && (int)st0.pool.size() < 400000; b++) {
                    u16 z = vecs[b];
                    if ((u16)(y ^ z) > z && y < z) {
                        st0.pool.push_back({(u16)s, y, z});
                    }
                }
            }
        }

        if ((int)st0.pool.size() < need_pairs) continue;
        if (d_init == d_target) {
            int np = 0;
            if (extract_cover_l15(st0.pool, L, m, target_rank, need_pairs, &rng, out_s, out_y, out_z, &np)) {
                *out_npairs = np;
                return 1;
            }
            continue;
        }

        // FWHT beam search from d_init -> d_target
        std::vector<BeamState15> beam;
        beam.push_back(std::move(st0));
        std::vector<int32_t> hist(1 << 16);
        std::vector<u16> Bs((size_t)16 * n_s);
        u128_mask B_masks[16];

        struct Cand15 {
            int score;
            int parent_idx;
            u128_mask new_mask;
            u64 hash;
            u128_mask new_basis[48];
        };

        for (int step_d = d_init; step_d < d_target; step_d++) {
            int rem_dim = d_phi - step_d;
            int K_cap = (beam.size() <= 8) ? 16 : 14;
            int K = std::min(rem_dim, K_cap);
            if (K <= 0) { beam.clear(); break; }
            int keep_per = (step_d == d_init) ? beam_w : 16;

            std::vector<Cand15> cands;
            cands.reserve((size_t)beam.size() * keep_per);
            std::unordered_set<u64> seen_h;
            seen_h.reserve((size_t)beam.size() * keep_per * 2);

            for (int bi = 0; bi < (int)beam.size(); bi++) {
                const BeamState15 &st = beam[bi];
                int psz = (int)st.pool.size();
                if (psz < need_pairs) continue;

                u128_mask comp_piv[128]{};
                for (int i = 0; i < step_d; i++) insert_mask(comp_piv, st.basis[i]);
                int got = 0;
                if (rem_dim <= K) {
                    for (int i = 0; i < d_phi && got < K; i++) {
                        u128_mask e = u128_mask::single(i);
                        if (insert_mask(comp_piv, e)) {
                            B_masks[got] = e;
                            memcpy(Bs.data() + (size_t)got * n_s, phi_s.data() + (size_t)i * n_s, (size_t)n_s * sizeof(u16));
                            got++;
                        }
                    }
                } else {
                    for (int tr = 0; tr < 2000 && got < K; tr++) {
                        u128_mask cm = rand_indep(comp_piv);
                        if (!cm.zero() && insert_mask(comp_piv, cm)) {
                            B_masks[got] = cm;
                            eval_mask_s(cm, Bs.data() + (size_t)got * n_s);
                            got++;
                        }
                    }
                }
                int Ku = got;
                if (Ku <= 0) continue;
                int u_hsz = 1 << Ku;
                memset(hist.data(), 0, (size_t)u_hsz * sizeof(int32_t));
                for (int i = 0; i < psz; i++) {
                    u16 s = st.pool[i].s, y = st.pool[i].y, z = st.pool[i].z;
                    u32 sx = 0, sy = 0;
                    for (int j = 0; j < Ku; j++) {
                        u16 v = Bs[(size_t)j * n_s + s];
                        sx |= (u32)(__builtin_parity((u32)(v & y))) << j;
                        sy |= (u32)(__builtin_parity((u32)(v & z))) << j;
                    }
                    hist[sx]++; hist[sy]++; hist[sx ^ sy]++;
                }
                fwht_i32(hist.data(), u_hsz);
                int min_h = 4 * need_pairs - psz;
                std::vector<std::pair<int32_t, int>> top;
                top.reserve(128);
                for (int cm = 1; cm < u_hsz; cm++)
                    if (hist[cm] >= min_h) top.push_back({hist[cm], cm});
                if ((int)top.size() > keep_per) {
                    std::nth_element(top.begin(), top.begin() + keep_per, top.end(),
                                     [](const auto &a, const auto &b) { return a.first > b.first; });
                    top.resize(keep_per);
                }
                for (const auto &kv : top) {
                    int surv = (kv.first + psz) >> 2;
                    int cm = kv.second;
                    u128_mask nm{0, 0};
                    for (int j = 0; j < Ku; j++) if ((cm >> j) & 1) nm = nm ^ B_masks[j];
                    Cand15 ch;
                    ch.score = surv;
                    ch.parent_idx = bi;
                    ch.new_mask = nm;
                    memcpy(ch.new_basis, st.basis, step_d * sizeof(u128_mask));
                    ch.new_basis[step_d] = nm;
                    ch.hash = canonicalize_u128(ch.new_basis, step_d + 1);
                    if (seen_h.insert(ch.hash).second) cands.push_back(std::move(ch));
                }
            }
            if (cands.empty()) { beam.clear(); break; }
            int take = std::min((int)cands.size(), (step_d + 1 == d_target) ? std::max(beam_w, 64) : beam_w);
            if ((int)cands.size() > take) {
                std::nth_element(cands.begin(), cands.begin() + take, cands.end(),
                                 [](const Cand15 &a, const Cand15 &b) { return a.score > b.score; });
                cands.resize(take);
            }
            std::sort(cands.begin(), cands.end(),
                      [](const Cand15 &a, const Cand15 &b) { return a.score > b.score; });

            std::vector<BeamState15> next_beam;
            next_beam.reserve(take);
            for (int ci = 0; ci < take; ci++) {
                const Cand15 &ch = cands[ci];
                const BeamState15 &par = beam[ch.parent_idx];
                eval_mask_s(ch.new_mask, cand_s.data());
                std::vector<PairL15> npool;
                npool.reserve((size_t)ch.score + 8);
                for (const PairL15 &pr : par.pool) {
                    u16 v = cand_s[pr.s];
                    if (!__builtin_parity((u32)(v & pr.y)) && !__builtin_parity((u32)(v & pr.z)))
                        npool.push_back(pr);
                }
                if ((int)npool.size() < need_pairs) continue;
                if (step_d + 1 == d_target) {
                    int np = 0;
                    if (extract_cover_l15(npool, L, m, target_rank, need_pairs, &rng, out_s, out_y, out_z, &np)) {
                        *out_npairs = np;
                        return 1;
                    }
                } else {
                    BeamState15 nst;
                    nst.d = step_d + 1;
                    memcpy(nst.basis, ch.new_basis, nst.d * sizeof(u128_mask));
                    nst.hash = ch.hash;
                    nst.pool = std::move(npool);
                    next_beam.push_back(std::move(nst));
                }
            }
            if (step_d + 1 == d_target) break;
            beam.swap(next_beam);
            if (beam.empty()) break;
        }
    }
    return 0;
}
