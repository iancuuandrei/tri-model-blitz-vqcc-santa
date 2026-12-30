// SPDX-License-Identifier: Apache-2.0
// V10-TITAN #143 Spill-Aware & Width-Staged FWHT Beam Paired-Plane Solver (planes143.cpp)
// Clean-room generalization of #134 planes89.cpp adding:
//   1) Optional spill-closure filter `(vals_u16, ok_u8)` so L=14 (omit {15}) and L=13 (omit {14,15})
//      blocks run at FULL FWHT beam strength (instead of weak random subspace sampling)!
//   2) Optional progressive width-staged extraction (`stage_w`, `stage_goal`) so `extract` front-loads
//      early low-wire pairs, enabling ZERO-EVICTION incremental low staging (`high = H_eff - n_base`)
//      even on `A = 1,473` (`H_eff = 92`) for L=15, L=14, L=13, L=12!
//   3) Supports `L = 3..9` (unlocking `6+9_k3` on L=15!) with strict low-RAM atom cap!
#include <cstdint>
#include <bit>
#include <vector>
#include <algorithm>
#include <random>
#include <array>
#include <unordered_set>

using namespace std;
using U = uint32_t;
using V = uint64_t;

struct Atom { U s, y, z; };
struct Node { vector<Atom> atoms; vector<V> masks; };
struct Child { int survivor, parent; V mask, hash; };

static inline int parity(V x) { return popcount(x) & 1; }

template <class T>
static inline bool add_basis(T *b, T x) {
    while (x) {
        int i = countr_zero(x);
        if (!b[i]) { b[i] = x; return true; }
        x ^= b[i];
    }
    return false;
}

static V canon(array<V, 64> b) {
    V h = 0x1878427a8637a21dULL;
    for (int k = 63; k >= 0; k--) if (b[k]) {
        for (int j = 0; j < k; j++) if ((b[j] >> k) & 1) b[j] ^= b[k];
        h ^= b[k];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static vector<U> kernel_u32(array<U, 32> b, int m) {
    vector<U> r;
    for (int j = 0; j < m; j++) if (!b[j]) {
        U x = 1u << j;
        for (int i = j - 1; i >= 0; i--) if (parity(x & b[i])) x ^= 1u << i;
        r.push_back(x);
    }
    return r;
}

// Supports up to L*m <= 256 (e.g. L=9, m=24 -> 216; L=8, m=30 -> 240; L=7, m=30 -> 210)
using Col = array<V, 4>;
struct Cover {
    array<Col, 256> piv{};
    int pivot(U s, U y, int m) {
        Col c{};
        while (y) {
            int i = countr_zero(y) * m;
            y &= y - 1;
            c[i >> 6] ^= V(s) << (i & 63);
            if ((i & 63) + m > 64) c[1 + (i >> 6)] ^= V(s) >> (64 - (i & 63));
        }
        for (int k = 0; k < 4; k++) while (c[k]) {
            int i = k * 64 + countr_zero(c[k]);
            if (!piv[i][k]) { piv[i] = c; return i; }
            for (int l = k; l < 4; l++) c[l] ^= piv[i][l];
        }
        return -1;
    }
};

static bool extract_staged(
    vector<Atom> atoms, int m, int need, int odd, mt19937_64 &rng, U *out,
    int n_stages, const int *stage_w, const int *stage_goal
) {
    if ((int)atoms.size() < need) return false;
    Cover b;
    int rank = 0;
    for (auto &a : atoms) {
        rank += b.pivot(a.s, a.y, m) >= 0;
        rank += b.pivot(a.s, a.z, m) >= 0;
    }
    if (rank < 2 * need + odd) return false;

    if (n_stages <= 0) {
        for (int t = 0; t < 100; t++) {
            Cover c;
            int j = 0;
            shuffle(atoms.begin(), atoms.end(), rng);
            for (auto &a : atoms) {
                int i = c.pivot(a.s, a.y, m);
                if (i < 0) continue;
                if (c.pivot(a.s, a.z, m) < 0) { c.piv[i] = {}; continue; }
                out[j++] = a.s; out[j++] = a.y; out[j++] = a.z;
                if (j == 3 * need) return true;
            }
        }
        return false;
    }

    // Staged extraction: bucket atoms by smallest stage width containing (y | z)!
    vector<vector<Atom>> buckets(n_stages);
    for (auto &a : atoms) {
        U u = a.y | a.z;
        for (int si = 0; si < n_stages; si++) {
            if (u < (1u << stage_w[si])) {
                buckets[si].push_back(a);
                break;
            }
        }
    }
    // Check basic feasibility of early stage goals
    int cum_avail = 0;
    for (int si = 0; si < n_stages; si++) {
        cum_avail += (int)buckets[si].size();
        if (cum_avail < stage_goal[si]) return false;
    }

    for (int t = 0; t < 80; t++) {
        Cover c;
        int cnt = 0;
        bool ok = true;
        // Build cumulative pool up to stage si and fill to stage_goal[si]
        vector<Atom> pool;
        for (int si = 0; si < n_stages; si++) {
            int prev_sz = (int)pool.size();
            pool.insert(pool.end(), buckets[si].begin(), buckets[si].end());
            shuffle(pool.begin() + prev_sz, pool.end(), rng);
            if (si > 0) shuffle(pool.begin(), pool.end(), rng);
            int target_cnt = stage_goal[si];
            for (auto &a : pool) {
                if (cnt >= target_cnt) break;
                int i = c.pivot(a.s, a.y, m);
                if (i < 0) continue;
                if (c.pivot(a.s, a.z, m) < 0) { c.piv[i] = {}; continue; }
                out[3 * cnt + 0] = a.s;
                out[3 * cnt + 1] = a.y;
                out[3 * cnt + 2] = a.z;
                cnt++;
            }
            if (cnt < target_cnt) { ok = false; break; }
        }
        if (ok && cnt == need) return true;
    }
    return false;
}

extern "C" __declspec(dllexport) int plane143(
    int m, int L, int d, int target, int bw, int seed, int tries,
    const U *constraints,
    const uint16_t *spill_vals, // length 1<<L, or nullptr if spill-closed
    const uint8_t *spill_ok,    // length 65536, or nullptr if spill-closed
    int n_stages,               // 0 for unstaged
    const int *stage_w,         // length n_stages
    const int *stage_goal,      // length n_stages (last == need)
    U *out,
    int *log
) {
    if (m < 2 || m > 30 || L < 3 || L > 9 || L * m > 256 || d > 63 || target > d || target < 1 || bw > 64)
        return -1;
    mt19937_64 rng((uint64_t)seed);
    int N = 1 << L;
    int need = (m * L - target) / 2;
    int odd = (m * L - target) & 1;

    vector<vector<U>> rows(d, vector<U>(N, 0));
    for (int i = 0; i < d; i++) {
        for (int x = 1; x < N; x++) {
            rows[i][x] = rows[i][x & (x - 1)] ^ constraints[i * L + countr_zero((U)x)];
        }
    }
    auto expand = [&](V a) {
        vector<U> r(N, 0);
        while (a) {
            auto &v = rows[countr_zero(a)];
            a &= a - 1;
            for (int j = 1; j < N; j++) r[j] ^= v[j];
        }
        return r;
    };
    auto fresh = [&](array<V, 64> &b) {
        V v;
        do { v = rng() & ((d == 64) ? ~0ULL : ((1ULL << d) - 1ULL)); } while (!add_basis(b.data(), v));
        return v;
    };

    vector<int> hist(1 << 16);
    for (int t = 0; t < tries; t++) {
        // Choose init so root atom count stays compact even for L=8 or L=9!
        int init_base = max(1, (m - 3) / 2);
        if (L == 8) init_base = max(init_base, (m - 1) / 2);
        if (L == 9) init_base = max(init_base, (m + 1) / 2);
        int init = min(target, init_base);
        Node root;
        array<V, 64> B{};
        vector<vector<U>> c;
        for (int i = 0; i < init; i++) {
            V v = fresh(B);
            root.masks.push_back(v);
            c.push_back(expand(v));
        }
        bool overflow = false;
        for (int y = 1; y < N && !overflow; y++) {
            for (int z = y + 1; z < N; z++) {
                if ((y ^ z) <= z) continue;
                if (spill_ok && !spill_ok[spill_vals[y] & spill_vals[z]]) continue;
                array<U, 32> b{};
                for (auto &r : c) { add_basis(b.data(), r[y]); add_basis(b.data(), r[z]); }
                auto K = kernel_u32(b, m);
                U s = 0;
                int lim = min(10, (int)K.size());
                for (U i = 1; i < (1u << lim); i++) {
                    s ^= K[countr_zero(i)];
                    root.atoms.push_back({s, (U)y, (U)z});
                    if (root.atoms.size() > 500000) { overflow = true; break; }
                }
                if (overflow) break;
            }
        }
        if (overflow) continue;
        vector<Node> beam;
        beam.push_back(move(root));

        for (int step = init; step <= target; step++) {
            if (beam.empty()) break;
            if (log) log[step] = max(log[step], (int)beam.front().atoms.size());
            if (step == target) {
                for (auto &n : beam) {
                    if (extract_staged(n.atoms, m, need, odd, rng, out, n_stages, stage_w, stage_goal))
                        return need;
                }
                break;
            }
            vector<Child> cand;
            unordered_set<V> seen;
            int K = min(d - step, (step == init || target - step <= 2) ? 16 : 13);
            for (int p = 0; p < (int)beam.size(); p++) {
                auto &parent = beam[p];
                auto &a = parent.atoms;
                array<V, 64> b{};
                for (V v : parent.masks) add_basis(b.data(), v);
                auto basis = b;
                V tab[16];
                vector<U> f[16];
                for (int j = 0; j < K; j++) { tab[j] = fresh(b); f[j] = expand(tab[j]); }
                int size = 1 << K;
                fill_n(hist.data(), size, 0);
                for (auto &w : a) {
                    int x = 0, y = 0;
                    for (int i = 0; i < K; i++) {
                        x |= parity(f[i][w.y] & w.s) << i;
                        y |= parity(f[i][w.z] & w.s) << i;
                    }
                    ++hist[x]; ++hist[y]; ++hist[x ^ y];
                }
                for (int l = 1; l < size; l *= 2)
                    for (int j = 0; j < size; j += l * 2)
                        for (int k = j; k < j + l; k++) {
                            int x = hist[k], y = hist[k + l];
                            hist[k] = x + y;
                            hist[k + l] = x - y;
                        }
                vector<pair<int, int>> good;
                for (int i = 1; i < size; i++) {
                    int q = (hist[i] + (int)a.size()) / 4;
                    if (q >= need) good.emplace_back(q, i);
                }
                int keep = min((int)good.size(), step == init ? bw : 12);
                partial_sort(good.begin(), good.begin() + keep, good.end(), greater<>());
                for (int i = 0; i < keep; i++) {
                    auto [q, u] = good[i];
                    V v = 0;
                    while (u) { v ^= tab[countr_zero((U)u)]; u &= u - 1; }
                    auto bb = basis;
                    add_basis(bb.data(), v);
                    V h = canon(bb);
                    if (seen.insert(h).second) cand.push_back({q, p, v, h});
                }
            }
            sort(cand.begin(), cand.end(), [](auto &a, auto &b) {
                return a.survivor != b.survivor ? a.survivor > b.survivor : a.hash < b.hash;
            });
            vector<Node> next;
            for (auto &q : cand) {
                auto &parent = beam[q.parent];
                auto f = expand(q.mask);
                Node n;
                n.masks = parent.masks;
                n.masks.push_back(q.mask);
                n.atoms.reserve(q.survivor);
                for (auto &w : parent.atoms)
                    if (!parity(f[w.y] & w.s) && !parity(f[w.z] & w.s))
                        n.atoms.push_back(w);
                if ((int)n.atoms.size() != q.survivor) return -3;
                next.push_back(move(n));
                if ((int)next.size() == bw) break;
            }
            beam.swap(next);
        }
    }
    return 0;
}
