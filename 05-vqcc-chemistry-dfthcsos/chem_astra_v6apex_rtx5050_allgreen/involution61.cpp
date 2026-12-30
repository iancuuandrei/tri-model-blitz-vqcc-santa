// SPDX-License-Identifier: Apache-2.0
/* Clean-room Apache-2.0 C++/AVX-512 Reachable-State Involution Engine #61
 * for FeMoCo76o113e (11, 127, 37), brot = 7, discussion/753092 word-controlled loaders.
 *
 * Exports:
 *   V6 uses only the bounded decomposition in paired.py.
 *   2. steer_192_mt            : Deterministic chunk-parallel AVX-512 blocked-8x8 1-CCX steering
 *                                for arbitrary H <= 192.
 *   3. order_greedy_suf_192    : Fast deterministic randomized greedy-suffix pair ordering.
 */
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <thread>
#include <atomic>
#include <unordered_set>
#include <immintrin.h>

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

struct Vec192 {
    u64 a, b, c;
    inline Vec192 operator^(const Vec192 &o) const { return {a ^ o.a, b ^ o.b, c ^ o.c}; }
    inline Vec192 operator&(const Vec192 &o) const { return {a & o.a, b & o.b, c & o.c}; }
    inline int lead() const { return c ? 191 - __builtin_clzll(c) : b ? 127 - __builtin_clzll(b) : a ? 63 - __builtin_clzll(a) : -1; }
    inline int low()  const { return a ? __builtin_ctzll(a) : b ? 64 + __builtin_ctzll(b) : c ? 128 + __builtin_ctzll(c) : -1; }
    inline void toggle(int i) { if (i < 64) a ^= 1ULL << i; else if (i < 128) b ^= 1ULL << (i - 64); else c ^= 1ULL << (i - 128); }
    static inline Vec192 single(int i) { Vec192 x{0, 0, 0}; x.toggle(i); return x; }
};

struct Tagged192 {
    Vec192 base[192]{}, tag[192]{};
    bool push(Vec192 v, Vec192 t) {
        for (int p; (p = v.lead()) >= 0; ) {
            if (base[p].lead() < 0) { base[p] = v; tag[p] = t; return true; }
            v = v ^ base[p]; t = t ^ tag[p];
        }
        return false;
    }
    Vec192 image(Vec192 v) const {
        Vec192 y{0, 0, 0};
        for (int p; (p = v.lead()) >= 0; ) { y = y ^ tag[p]; v = v ^ base[p]; }
        return y;
    }
};

static inline bool deficient_192(const Vec192 *cols, int d, int q, int omit) {
    alignas(64) u64 lo[128]{}, hi[128]{};
    const int n = d - 2;
    const u64 mask = (q >= 128) ? ~0ULL : ((1ULL << (q - 64)) - 1ULL);
    for (int i = 1, j = 0; i < d; i++) {
        if (i != omit) { lo[j] = cols[i].a; hi[j++] = cols[i].b & mask; }
    }
    const int e = (n + 7) >> 3;
    for (int i = 0; i < n; i++) {
        const u64 a = lo[i], b = hi[i];
        if (!(a | b)) return true;
        const u64 u = a ? (a & -a) : (b & -b);
#ifdef __AVX512F__
        const __m512i A = _mm512_set1_epi64((long long)a);
        const __m512i B = _mm512_set1_epi64((long long)b);
        const __m512i U = _mm512_set1_epi64((long long)u);
        for (int k = i >> 3; k < e; k++) {
            __m512i L = _mm512_load_si512(lo + 8 * k);
            __m512i H = _mm512_load_si512(hi + 8 * k);
            __mmask8 m = _mm512_test_epi64_mask(a ? L : H, U);
            _mm512_store_si512(lo + 8 * k, _mm512_mask_xor_epi64(L, m, L, A));
            _mm512_store_si512(hi + 8 * k, _mm512_mask_xor_epi64(H, m, H, B));
        }
#else
        for (int k = i; k < n; k++) {
            if ((a ? lo[k] : hi[k]) & u) { lo[k] ^= a; hi[k] ^= b; }
        }
#endif
    }
    return false;
}

static int cut_192_chunk(
    int d, int x_start, int q, const Vec192 *p, u64 seed, int budget,
    u64 *out, std::atomic<int> *best_chunk, int my_chunk
) {
    u64 rng = seed ? seed : 0x243f6a8885a308d3ULL;
    Vec192 cols[128]{};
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
            const Vec192 *row = p + i * d;
            for (int j = 1; j < d; j++) cols[j] = cols[j] ^ row[j];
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
        if ((s & 4095) == 0 && best_chunk && my_chunk >= best_chunk->load(std::memory_order_relaxed)) return -1;
        if (s) {
            int idx = ig[__builtin_ctz((u32)s) % nx];
            if (idx < 63) init ^= 1ULL << idx; else extra ^= 1ULL << (idx - 63);
            const Vec192 *row = p + idx * d;
            for (int j = 1; j < d; j++) cols[j] = cols[j] ^ row[j];
        }
        int omit = init ? __builtin_ctzll(init) : (extra ? 63 + __builtin_ctzll(extra) : -1);
        if (omit < 0) continue;
        if (q >= 64 && q <= 128 && q >= d - 2 && d <= 120) {
            if (!deficient_192(cols, d, q, omit)) continue;
        } else if (q < 64) {
            u64 b[64]{};
            int missing = 0; bool ok = false;
            u64 qmask = (q == 64) ? ~0ULL : ((1ULL << q) - 1ULL);
            for (int j = 1; j < d; j++) {
                u64 a = cols[j].a & qmask;
                while (a) {
                    int u = __builtin_ctzll(a);
                    if (!b[u]) { b[u] = a; break; }
                    a ^= b[u];
                }
                if (!a && ++missing > 1) { ok = true; break; }
            }
            if (!ok) continue;
        }
        Vec192 bs[192]{}, co[192]{};
        for (int j = 1; j < d; j++) {
            Vec192 a = cols[j], y = Vec192::single(j);
            for (int h; (h = a.low()) >= 0; ) {
                if (h >= q) {
                    out[0] = init; out[1] = extra; out[2] = y.a; out[3] = y.b;
                    return s + 1;
                }
                if (bs[h].low() < 0) { bs[h] = a; co[h] = y; break; }
                a = a ^ bs[h]; y = y ^ co[h];
            }
        }
    }
    return -1;
}

API int steer_subspace_192_mt(
    int H, int d, int x_start, int n_goals, const u64 *w_pack, const u64 *g_pack,
    const u64 *z0_pack, u64 seed, int budget, int n_threads, u64 *out
) {
    if (H > 192 || d >= 127 || d < 2 || x_start < 1 || x_start >= d) return -5;
    Vec192 z0{z0_pack[0], z0_pack[1], z0_pack[2]};
    Tagged192 B;
    std::vector<Vec192> w(d);
    for (int i = 0; i < d; i++) {
        w[i] = {w_pack[3 * i], w_pack[3 * i + 1], w_pack[3 * i + 2]};
        if (!B.push(w[i], {0, 0, 0})) return -2;
    }
    int a = 0;
    for (int i = 0; i < n_goals; i++) {
        Vec192 gv = {g_pack[3 * i], g_pack[3 * i + 1], g_pack[3 * i + 2]};
        if (B.push(gv, Vec192::single(H - 1 - a))) a++;
    }
    if (!a) return -3;
    int q_T = 0;
    for (int i = 0; i < H; i++) {
        bool in_z0 = (i < 64) ? ((z0.a >> i) & 1ULL) : (i < 128) ? ((z0.b >> (i - 64)) & 1ULL) : ((z0.c >> (i - 128)) & 1ULL);
        if (!in_z0 && B.push(Vec192::single(i), Vec192::single(q_T))) q_T++;
    }
    int q_all = q_T;
    for (int i = 0; i < H; i++) {
        bool in_z0 = (i < 64) ? ((z0.a >> i) & 1ULL) : (i < 128) ? ((z0.b >> (i - 64)) & 1ULL) : ((z0.c >> (i - 128)) & 1ULL);
        if (in_z0 && B.push(Vec192::single(i), Vec192::single(q_all))) q_all++;
    }
    if (q_all != H - d - a) return -4;

    std::vector<Vec192> p((size_t)d * d);
    for (int i = x_start; i < d; i++)
        for (int j = 1; j < d; j++)
            if (i != j) p[i * d + j] = B.image(w[i] & w[j]);

    if (n_threads <= 1 || budget <= 4096) {
        return cut_192_chunk(d, x_start, q_T, p.data(), seed, budget, out, nullptr, 0);
    }
    int n_chunks = std::max(n_threads, (budget + 131071) / 131072);
    if (n_chunks > 256) n_chunks = 256;
    int per_chunk = (budget + n_chunks - 1) / n_chunks;
    std::atomic<int> best_chunk(n_chunks + 1);
    std::vector<u64> res_out((size_t)n_chunks * 4, 0);
    std::vector<int> res_st(n_chunks, -1);

    auto worker = [&](int tid) {
        for (int c = tid; c < n_chunks; c += n_threads) {
            if (c >= best_chunk.load(std::memory_order_relaxed)) break;
            u64 cseed = seed ^ (0x9e3779b97f4a7c15ULL * (u64)(c + 1));
            int st = cut_192_chunk(d, x_start, q_T, p.data(), cseed, per_chunk, res_out.data() + (size_t)c * 4, &best_chunk, c);
            if (st > 0) {
                res_st[c] = st;
                int prev = best_chunk.load();
                while (c < prev && !best_chunk.compare_exchange_weak(prev, c)) {}
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; t++) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();

    int win = best_chunk.load();
    if (win >= n_chunks || res_st[win] <= 0) return -1;
    memcpy(out, res_out.data() + (size_t)win * 4, 4 * sizeof(u64));
    return res_st[win];
}

API int steer_192_mt(
    int H, int d, int n_goals, const u64 *w_pack, const u64 *g_pack,
    u64 seed, int budget, int n_threads, u64 *out
) {
    u64 z0_zero[3] = {0ULL, 0ULL, 0ULL};
    return steer_subspace_192_mt(H, d, 1, n_goals, w_pack, g_pack, z0_zero, seed, budget, n_threads, out);
}

API int order_greedy_suf_192(
    int W, int n_anc, const u64 *anc_pack, const u64 *pairs_pack,
    int n_pref, int tries, u64 seed, int *out_order
) {
    if (W <= 0 || W > 256) return -1;
    std::vector<Vec192> base_piv(192);
    std::vector<u8> base_has(192, 0);
    int base_rk = 0;
    for (int i = 0; i < n_anc; i++) {
        Vec192 v = {anc_pack[3 * i], anc_pack[3 * i + 1], anc_pack[3 * i + 2]};
        for (int p; (p = v.lead()) >= 0; ) {
            if (!base_has[p]) { base_piv[p] = v; base_has[p] = 1; base_rk++; break; }
            v = v ^ base_piv[p];
        }
    }
    std::vector<Vec192> F(W), G(W);
    for (int i = 0; i < W; i++) {
        F[i] = {pairs_pack[6 * i], pairs_pack[6 * i + 1], pairs_pack[6 * i + 2]};
        G[i] = {pairs_pack[6 * i + 3], pairs_pack[6 * i + 4], pairs_pack[6 * i + 5]};
    }
    int n_suf = W - n_pref;
    if (n_suf < 0) n_suf = 0;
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
        std::vector<Vec192> piv = base_piv;
        std::vector<u8> has = base_has;
        int rk = base_rk;
        for (int idx = n_pref; idx < W; idx++) {
            int pi = perm[idx];
            Vec192 vs[2] = {F[pi], G[pi]};
            for (int t = 0; t < 2; t++) {
                Vec192 v = vs[t];
                for (int p; (p = v.lead()) >= 0; ) {
                    if (!has[p]) { piv[p] = v; has[p] = 1; rk++; break; }
                    v = v ^ piv[p];
                }
            }
        }
        if (rk < best_rk) {
            best_rk = rk;
            best_ord = perm;
        }
    }
    for (int i = 0; i < W; i++) out_order[i] = best_ord[i];
    return best_rk;
}
