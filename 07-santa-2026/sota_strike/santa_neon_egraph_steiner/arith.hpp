#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <bit>
#include <cmath>

using u64 = uint64_t;
using u32 = uint32_t;
using u16 = uint16_t;
using u8  = uint8_t;
using i64 = int64_t;
using u128 = unsigned __int128;

static constexpr u64 MAX_VAL_LIMIT = 1000000000000000000ULL;

static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline u64 fast_hash(u64 x) {
    x *= 0x9E3779B97F4A7C15ULL;
    return x ^ (x >> 32);
}

struct Rng {
    u64 s;
    explicit Rng(u64 seed = 0x123456789abcdef1ULL) : s(seed ? seed : 1ULL) {}
    inline u64 next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    inline u64 operator()(u64 n) {
        return (u64)(((u128)next() * n) >> 64);
    }
    inline double u01() {
        return (next() >> 11) * 0x1.0p-53;
    }
};

// Granlund-Montgomery exact divisibility without hardware div
struct DivMagic {
    u64 inv;
    u8 shift;
};

static inline DivMagic make_magic(u64 a) {
    if (a <= 1) return {1, 0};
    u8 s = (u8)__builtin_ctzll(a);
    u64 m = a >> s;
    u64 inv = m;
    for (int k = 0; k < 5; ++k) inv *= 2ULL - m * inv;
    return {inv, s};
}

static inline bool exact_div(u64 x, u64 a, const DivMagic& dm, u64& q_out) {
    u64 q = std::rotr(x * dm.inv, (int)dm.shift);
    if ((u128)q * a == x) {
        q_out = q;
        return true;
    }
    return false;
}

// Forward binary operations between a and b within [1, L]
// Calls fn(res, op_char, lhs, rhs) where lhs op rhs = res
template<class F>
static inline void fwd_ops_typed(u64 a, u64 b, u64 L, F&& fn) {
    if (a <= L - b) fn(a + b, '+', a, b);
    if (a > b) fn(a - b, '-', a, b);
    else if (b > a) fn(b - a, '-', b, a);
    if (a > 1 && b > 1 && (u128)a * b <= L) fn(a * b, '*', a, b);
    if (a > b && b > 1 && a % b == 0) fn(a / b, '/', a, b);
    if (b > a && a > 1 && b % a == 0) fn(b / a, '/', b, a);
    if (a == b && a >= 1) fn(1, '/', a, b);
}

// All values w such that some op(w, a) == target or op(a, w) == target (inverse operations!)
// Uses DivMagic for zero-div speed.
template<class F>
static inline void inv_ops_fast(u64 target, u64 a, u64 L, const DivMagic& dmT, const DivMagic& dmA, u64 limA, F&& fn) {
    // target = w + a  => w = target - a
    // target = a - w  => w = a - target
    if (target != a) fn(target > a ? target - a : a - target);
    // target = w - a  => w = target + a
    if (target <= L - a) fn(target + a);
    // target = w / a  => w = target * a
    if (a > 1 && target > 1 && target <= limA) fn(target * a);
    // target = w * a  => w = target / a
    if (target > a && a > 1) { u64 q; if (exact_div(target, a, dmA, q)) fn(q); }
    // target = a / w  => w = a / target
    if (a > target && target > 1) { u64 q; if (exact_div(a, target, dmT, q)) fn(q); }
}

template<class F>
static inline void inv_ops_w(u64 target, u64 a, u64 L, const DivMagic& dmT, const DivMagic& dmA, F&& fn) {
    if (target != a) fn(target > a ? target - a : a - target);
    if (target <= L - a) fn(target + a);
    if (a > 1 && target > 1 && (u128)target * a <= L) fn(target * a);
    if (target > a && a > 1) { u64 q; if (exact_div(target, a, dmA, q)) fn(q); }
    if (a > target && target > 1) { u64 q; if (exact_div(a, target, dmT, q)) fn(q); }
}

// ============================================================================
// Deterministic 64-bit Miller-Rabin + Pollard-Rho Factorization
// ============================================================================
static inline u64 mul_mod(u64 a, u64 b, u64 m) {
    return (u64)((u128)a * b % m);
}

static inline u64 pow_mod(u64 a, u64 e, u64 m) {
    u64 r = 1;
    a %= m;
    while (e) {
        if (e & 1) r = mul_mod(r, a, m);
        a = mul_mod(a, a, m);
        e >>= 1;
    }
    return r;
}

static inline u64 gcd_u64(u64 a, u64 b) {
    if (!a) return b;
    if (!b) return a;
    int shift = __builtin_ctzll(a | b);
    a >>= __builtin_ctzll(a);
    do {
        b >>= __builtin_ctzll(b);
        if (a > b) std::swap(a, b);
        b -= a;
    } while (b);
    return a << shift;
}

static inline bool is_prime_u64(u64 n) {
    if (n < 2) return false;
    static constexpr u64 small_p[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : small_p) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    if (n < 37 * 37) return true;
    u64 d = n - 1;
    int s = __builtin_ctzll(d);
    d >>= s;
    // Deterministic bases for all 64-bit integers
    static constexpr u64 bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = pow_mod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod(x, x, n);
            if (x == n - 1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

static inline u64 pollard_rho(u64 n) {
    if ((n & 1) == 0) return 2;
    thread_local u64 seed = 0x517cc1b727220a95ULL;
    // Fast 64-bit Montgomery multiplication (n is odd, n < 2^63):
    // inv_n = -n^-1 mod 2^64
    u64 inv = n;
    for (int i = 0; i < 5; ++i) inv *= 2ULL - n * inv;
    u64 neg_inv = ~inv + 1ULL;
    auto mont_mul = [&](u64 a, u64 b) -> u64 {
        u128 t = (u128)a * b;
        u64 m = (u64)t * neg_inv;
        u128 u = t + (u128)m * n;
        u64 r = (u64)(u >> 64);
        return r >= n ? r - n : r;
    };
    for (;;) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        u64 c = (seed % (n - 1)) + 1;
        u64 y = (seed >> 16) % n;
        u64 g = 1, q = 1, r = 1;
        u64 x = y, ys = y;
        constexpr int m = 128;
        auto f = [&](u64 v) { u64 t = mont_mul(v, v) + c; return t >= n ? t - n : t; };
        while (g == 1) {
            x = y;
            for (u64 i = 0; i < r; ++i) y = f(y);
            u64 k = 0;
            while (k < r && g == 1) {
                ys = y;
                u64 lim = std::min((u64)m, r - k);
                for (u64 i = 0; i < lim; ++i) {
                    y = f(y);
                    u64 diff = x > y ? x - y : y - x;
                    q = mont_mul(q, diff);
                }
                g = gcd_u64(q, n);
                k += m;
            }
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = f(ys);
                u64 diff = x > ys ? x - ys : ys - x;
                g = gcd_u64(diff, n);
            } while (g == 1);
        }
        if (g != n) return g;
    }
}

static inline void factor_rec(u64 n, std::vector<u64>& pf) {
    if (n <= 1) return;
    if (is_prime_u64(n)) { pf.push_back(n); return; }
    u64 d = pollard_rho(n);
    factor_rec(d, pf);
    factor_rec(n / d, pf);
}

static inline void factorize(u64 n, std::vector<std::pair<u64, int>>& out) {
    out.clear();
    if (n <= 1) return;
    static constexpr u64 trial[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97};
    for (u64 p : trial) {
        if (p * p > n) break;
        if (n % p == 0) {
            int e = 0;
            while (n % p == 0) { n /= p; ++e; }
            out.push_back({p, e});
        }
    }
    if (n > 1) {
        std::vector<u64> pf;
        pf.reserve(16);
        factor_rec(n, pf);
        std::sort(pf.begin(), pf.end());
        for (size_t i = 0; i < pf.size(); ) {
            size_t j = i + 1;
            while (j < pf.size() && pf[j] == pf[i]) ++j;
            out.push_back({pf[i], (int)(j - i)});
            i = j;
        }
    }
}

// Enumerate all divisors <= max_div (default all divisors, capped at max_count to avoid pathological highly-composite explosion)
static inline void get_divisors(u64 n, std::vector<u64>& divs, u64 max_div = ~0ULL, size_t max_count = 4096) {
    divs.clear();
    if (n <= 1) { if (n == 1 && 1 <= max_div) divs.push_back(1); return; }
    std::vector<std::pair<u64, int>> pf;
    factorize(n, pf);
    divs.push_back(1);
    for (auto [p, e] : pf) {
        size_t sz = divs.size();
        u64 pe = 1;
        for (int k = 1; k <= e; ++k) {
            if ((u128)pe * p > max_div) break;
            pe *= p;
            for (size_t i = 0; i < sz; ++i) {
                u128 v = (u128)divs[i] * pe;
                if (v <= max_div) {
                    divs.push_back((u64)v);
                    if (divs.size() >= max_count) return;
                }
            }
        }
    }
}

// ============================================================================
// Fast Flat Epoch Hash Set & Map for u64 keys (with automatic growth!)
// ============================================================================
struct FlatSet {
    std::vector<u64> keys;
    std::vector<u32> ep;
    u32 cur = 1;
    size_t mask = 0;
    size_t count = 0;
    int shift = 64;

    void init(size_t expected) {
        int bits = 8;
        while ((1ULL << bits) < expected * 3) ++bits;
        size_t sz = 1ULL << bits;
        if (keys.size() < sz) { keys.assign(sz, 0); ep.assign(sz, 0); cur = 1; }
        mask = keys.size() - 1;
        shift = 64 - __builtin_ctzll(keys.size());
        count = 0;
        if (++cur == 0) { std::fill(ep.begin(), ep.end(), 0); cur = 1; }
    }
    void grow() {
        size_t old_sz = keys.size();
        size_t new_sz = old_sz ? old_sz * 2 : 256;
        std::vector<u64> ok = std::move(keys);
        std::vector<u32> oe = std::move(ep);
        u32 ocur = cur;
        keys.assign(new_sz, 0);
        ep.assign(new_sz, 0);
        cur = 1;
        mask = new_sz - 1;
        shift = 64 - __builtin_ctzll(new_sz);
        count = 0;
        for (size_t i = 0; i < old_sz; ++i) {
            if (oe[i] == ocur) insert(ok[i]);
        }
    }
    inline bool insert(u64 k) {
        if ((count + 1) * 5 >= keys.size() * 3) grow();
        size_t i = (k * 0x9E3779B97F4A7C15ULL) >> shift;
        while (ep[i] == cur) {
            if (keys[i] == k) return false;
            i = (i + 1) & mask;
        }
        keys[i] = k;
        ep[i] = cur;
        ++count;
        return true;
    }
    inline bool has(u64 k) const {
        if (keys.empty()) return false;
        size_t i = (k * 0x9E3779B97F4A7C15ULL) >> shift;
        while (ep[i] == cur) {
            if (keys[i] == k) return true;
            i = (i + 1) & mask;
        }
        return false;
    }
};

template<class V>
struct FlatMap {
    std::vector<u64> keys;
    std::vector<V> vals;
    std::vector<u32> ep;
    u32 cur = 1;
    size_t mask = 0;
    size_t count = 0;
    int shift = 64;

    void init(size_t expected) {
        int bits = 8;
        while ((1ULL << bits) < expected * 3) ++bits;
        size_t sz = 1ULL << bits;
        if (keys.size() < sz) { keys.assign(sz, 0); vals.resize(sz); ep.assign(sz, 0); cur = 1; }
        mask = keys.size() - 1;
        shift = 64 - __builtin_ctzll(keys.size());
        count = 0;
        if (++cur == 0) { std::fill(ep.begin(), ep.end(), 0); cur = 1; }
    }
    void grow() {
        size_t old_sz = keys.size();
        size_t new_sz = old_sz ? old_sz * 2 : 256;
        std::vector<u64> ok = std::move(keys);
        std::vector<V> ov = std::move(vals);
        std::vector<u32> oe = std::move(ep);
        u32 ocur = cur;
        keys.assign(new_sz, 0);
        vals.resize(new_sz);
        ep.assign(new_sz, 0);
        cur = 1;
        mask = new_sz - 1;
        shift = 64 - __builtin_ctzll(new_sz);
        count = 0;
        for (size_t i = 0; i < old_sz; ++i) {
            if (oe[i] == ocur) {
                bool cr = false;
                get_or_create(ok[i], ov[i], cr);
            }
        }
    }
    inline V* find(u64 k) {
        if (keys.empty()) return nullptr;
        size_t i = (k * 0x9E3779B97F4A7C15ULL) >> shift;
        while (ep[i] == cur) {
            if (keys[i] == k) return &vals[i];
            i = (i + 1) & mask;
        }
        return nullptr;
    }
    inline const V* find(u64 k) const {
        if (keys.empty()) return nullptr;
        size_t i = (k * 0x9E3779B97F4A7C15ULL) >> shift;
        while (ep[i] == cur) {
            if (keys[i] == k) return &vals[i];
            i = (i + 1) & mask;
        }
        return nullptr;
    }
    inline V& get_or_create(u64 k, const V& def, bool& created) {
        if ((count + 1) * 5 >= keys.size() * 3) grow();
        size_t i = (k * 0x9E3779B97F4A7C15ULL) >> shift;
        while (ep[i] == cur) {
            if (keys[i] == k) { created = false; return vals[i]; }
            i = (i + 1) & mask;
        }
        keys[i] = k;
        vals[i] = def;
        ep[i] = cur;
        ++count;
        created = true;
        return vals[i];
    }
};
