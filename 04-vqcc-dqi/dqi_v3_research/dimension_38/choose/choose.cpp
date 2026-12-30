// SPDX-License-Identifier: Apache-2.0
#include "../common/abi.hpp"

#include <bit>
#include <cstdint>
#include <initializer_list>

namespace r38 {
namespace {
using U = uint64_t;
constexpr int N = 192;
constexpr int H = 512;

struct Random {
    U state;
    explicit Random(U seed) {
        U v = seed + 0x9e3779b97f4a7c15ULL;
        v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
        v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
        state = (v ^ (v >> 31)) | 1;
    }
    unsigned next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return unsigned(state >> 32);
    }
    int below(int limit) { return int((U(next()) * unsigned(limit)) >> 32); }
};

unsigned bucket(U word) {
    return unsigned((word * 0x9e3779b97f4a7c15ULL) >> 55);
}

struct Start {
    int pos[10]{};
    int len = 0;
    int strength = 0;
    unsigned tie = 0;

    void propose(int level, unsigned score, int i, int j, int h = -1) {
        if (strength > level || (strength == level && tie >= score)) return;
        strength = level;
        tie = score;
        len = h < 0 ? 2 : 3;
        pos[0] = i;
        pos[1] = j;
        pos[2] = h;
    }
};

struct Edge { int i, j, q; };
struct Edges {
    Edge e[16];
    int count = 0;
};

// Exact equality classes are circular lists. A hash collision never links two
// unequal factors. A double match permits a merge. For two edges through i,
// (a,b,c), (a,d,e), (f,b,c+e) = (a,b+d,e), (a+f,b,c+e).
Start shared(const Term* t, int n, Random& rng, Edges* edges) {
    uint8_t head[3][H]{}, next[3][N], peer[3][N];
    uint8_t active[N]{};
    Start root;
    for (int q = 0; q < 3; ++q) {
        for (int i = 0; i < n; ++i) {
            U x = t[i].m[q];
            auto& first = head[q][bucket(x)];
            int j = int(first) - 1;
            while (j >= 0 && t[j].m[q] != x) j = int(next[q][j]) - 1;
            if (j < 0) {
                next[q][i] = first;
                first = uint8_t(i + 1);
                peer[q][i] = uint8_t(i);
            } else {
                peer[q][i] = peer[q][j];
                peer[q][j] = uint8_t(i);
                active[i] |= uint8_t(1u << q);
                active[j] |= uint8_t(1u << q);
                root.propose(1, rng.next(), i, j);
                if (edges && edges->count < 16) edges->e[edges->count++] = {i,j,q};
            }
        }
    }
    if (!root.len) return root;
    for (int i = 0; i < n; ++i) {
        if (!(active[i] & (active[i] - 1))) continue;
        for (int q = 0; q < 3; ++q) {
            const int r = (q + 1) % 3, s = (q + 2) % 3;
            if (peer[q][i] == i || peer[r][i] == i) continue;
            // Keep work bounded even for a degenerate repeated-factor input.
            int left = 4;
            for (int j = peer[q][i]; j != i && left--; j = peer[q][j]) {
                int right = 4;
                for (int h = peer[r][i]; h != i && right--; h = peer[r][h]) {
                    if (h == j) root.propose(4, rng.next(), i, j);
                    else {
                        bool hit = (t[i].m[s] ^ t[j].m[s]) == t[h].m[s];
                        root.propose(hit ? 3 : 2, rng.next(), i, j, h);
                    }
                }
            }
        }
    }
    return root;
}

// A flip on one of the shared edges can expose a reduction that was
// invisible before. Test only states with overlapping edges and no direct
// hit. Keeping every touched term embeds this exact identity in each prefix.
void lookahead(const Term* t, int n, Random& rng, const Edges& edges, Start& root) {
    Term u[N];
    for (int i = 0; i < n; ++i) u[i] = t[i];
    int offset = rng.below(edges.count);
    for (int step = 0; step < 2 * edges.count && step < 20; ++step) {
        auto [a,b,q] = edges.e[(offset + step / 2) % edges.count];
        int i = (step & 1) ? a : b, j = (step & 1) ? b : a;
        int r = (q + 1) % 3, s = (q + 2) % 3;
        u[i].m[r] ^= u[j].m[r];
        u[j].m[s] ^= u[i].m[s];
        Start post = shared(u, n, rng, nullptr);
        u[i] = t[i];
        u[j] = t[j];
        if (post.strength < 3) continue;
        root = post;
        for (int h : {i, j}) {
            int m = 0;
            while (m < root.len && root.pos[m] != h) ++m;
            if (m == root.len) root.pos[root.len++] = h;
        }
        return;
    }
}

bool extend(U* basis, U x) {
    while (x) {
        int p = std::countr_zero(x);
        if (!basis[p]) {
            basis[p] = x;
            return true;
        }
        x ^= basis[p];
    }
    return false;
}

// A certified short subexpression survives any extension. Prefer independent
// slices so that the fast solver can recover it even for a wide cross-block
// window. The shuffle gives all other terms a chance, including distant ones.
void pad(const Term* t, int n, int k, int* idx, int p, Random& rng) {
    U mask[3]{};
    uint8_t deck[N];
    int m = 0;
    for (int i = 0; i < n; ++i) {
        for (int q = 0; q < 3; ++q) mask[q] |= t[i].m[q];
        int j = 0;
        while (j < p && i != idx[j]) ++j;
        if (j == p) deck[m++] = uint8_t(i);
    }
    int z = rng.below(3);
    for (int q = 0; q < 3; ++q)
        if (std::popcount(mask[q]) > std::popcount(mask[z])) z = q;
    U basis[64]{};
    for (int i = 0; i < p; ++i) extend(basis, t[idx[i]].m[z]);
    int deferred = 0;
    for (int i = 0; i < m && p < k; ++i) {
        int j = i + rng.below(m - i);
        int a = deck[j];
        deck[j] = deck[i];
        if (extend(basis, t[a].m[z])) idx[p++] = a;
        else deck[deferred++] = uint8_t(a);
    }
    for (int i = 0; p < k; ++i) idx[p++] = deck[i];
}

// A fundamental circuit from a shuffled basis can connect blocks that
// share no factor or three-term relation. Bound its size to leave room for
// closures on the other axes in the shortest (ten-product) prefix.
void circuit(const Term* t, int n, int q, Random& rng, Start& root) {
    U row[64]{};
    unsigned support[64]{};
    uint8_t deck[N], pivot[24];
    for (int i = 0; i < n; ++i) deck[i] = uint8_t(i);
    int d = 0;
    for (int i = 0; i < n && i < 40 && d < 24; ++i) {
        int j = i + rng.below(n - i);
        int a = deck[j];
        deck[j] = deck[i];
        U x = t[a].m[q];
        unsigned v = 0;
        while (x) {
            int b = std::countr_zero(x);
            if (!row[b]) {
                row[b] = x;
                support[b] = v ^ (1u << d);
                pivot[d++] = uint8_t(a);
                break;
            }
            x ^= row[b];
            v ^= support[b];
        }
        if (x || std::popcount(v) < 3 || std::popcount(v) > 6) continue;
        root.len = 0;
        root.pos[root.len++] = a;
        for (; v; v &= v - 1) root.pos[root.len++] = pivot[std::countr_zero(v)];
        return;
    }
}

// Apply one pivot to every candidate. A zero residual is in the current
// span. Equal nonzero residuals are an exact two-term closure modulo it.
void project(U* v, int n, int chosen) {
    U pivot = v[chosen];
    if (!pivot) return;
    int bit = std::countr_zero(pivot);
    for (int i = 0; i < n; ++i)
        v[i] ^= pivot & (0ULL - ((v[i] >> bit) & 1));
}

int pair_step(const U* v, const Term* t, int n, int q, Random& rng) {
    // Direct-mapped lookahead: eviction can lose an opportunity, never add
    // a spurious one. Equal original words alone do not bridge the prefix.
    uint8_t last[H]{};
    int choice = -1;
    unsigned best = 0;
    for (int i = 0; i < n; ++i) {
        U x = v[i];
        if (!x) continue;
        auto& tag = last[bucket(x)];
        int j = int(tag) - 1;
        tag = uint8_t(i + 1);
        if (j < 0 || x != v[j] || t[i].m[q] == t[j].m[q]) continue;
        unsigned r = rng.next();
        if (choice < 0 || r > best) {
            best = r;
            choice = (r & 1) ? i : j;
        }
    }
    return choice;
}
} // namespace

void choose38(const Term* full, int n, int k, int* idx, uint64_t rng_seed) {
    if (k <= 0 || n < k || n > N) return;
    Random rng(rng_seed);
    Edges edges;
    Start root = shared(full, n, rng, &edges);
    if (root.strength == 2) lookahead(full, n, rng, edges, root);
    if (!root.len || (root.strength == 1 && rng.below(4) != 0)) {
        root.pos[0] = rng.below(n);
        root.len = 1;
    }
    if (root.strength >= 3 && k >= root.len) {
        for (int i = 0; i < root.len; ++i) idx[i] = root.pos[i];
        pad(full, n, k, idx, root.len, rng);
        return;
    }
    alignas(64) U v[3][N];
    for (int i = 0; i < n; ++i)
        for (int q = 0; q < 3; ++q) v[q][i] = full[i].m[q];
    uint8_t used[N]{};
    int z = rng.below(5) ? 2 : rng.below(2);
    int x = (z + 1) % 3, y = (z + 2) % 3;
    if (root.strength <= 1 && rng.below(3) == 0)
        circuit(full, n, rng.below(2), rng, root);
    int bridge = rng.below(2) ? -1 : 3 + rng.below(6);
    bool linked = false;
    for (int p = 0; p < k; ++p) {
        int a;
        if (p < root.len) a = root.pos[p];
        else {
            // Close both small axes whenever possible. On a fraction of
            // calls open another component before the first is exhausted.
            int best = -1;
            unsigned salt = rng.next();
            a = -1;
            for (int i = 0; i < n; ++i) {
                int noise = int(((salt + unsigned(i) * 0x9e3779b9u) * (salt | 1u)) >> 27);
                int hits = int(!v[x][i]) + int(!v[y][i]);
                int score = 40 * hits + (linked ? 9 : 30) * int(!v[z][i]) + noise - used[i];
                if (score > best) { best = score; a = i; }
            }
            if (p == bridge) {
                int start = rng.below(n);
                for (int t = 0; t < n; ++t) {
                    int i = start + t;
                    if (i >= n) i -= n;
                    if (v[x][i] && v[y][i]) { a = i; break; }
                }
            } else if (v[x][a] && v[y][a] && (linked || v[z][a])) {
                int q = (rng.next() & 1) ? x : y;
                int b = pair_step(v[q], full, n, q, rng);
                if (b < 0) b = pair_step(v[x + y - q], full, n, x + y - q, rng);
                if (b >= 0) a = b;
            }
        }
        idx[p] = a;
        used[a] = 192;
        if (p + 1 == k) break;
        linked |= !v[z][a];
        for (int q = 0; q < 3; ++q) project(v[q], n, a);
    }
}
} // namespace r38
