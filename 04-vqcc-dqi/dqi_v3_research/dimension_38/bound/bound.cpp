// SPDX-License-Identifier: Apache-2.0
#include "../common/abi.hpp"
#include <bit>
#include <cstdint>

namespace r38 {
namespace {

using Bits = unsigned;
constexpr int K = 14;
constexpr int N = 1 << (K - 1);  // a full mode exits before enumerating slices

enum class Proof { none, flatten, span, mean, walsh, pair, four, tight };

struct Basis {
    Bits p[K]{};
    int dim = 0;
    void put(Bits x) {
        while (x) {
            Bits& y = p[std::countr_zero(x)];
            if (!y) {
                y = x;
                ++dim;
                break;
            }
            x ^= y;
        }
    }
};

// Write the surviving factors in a basis selected among their own columns.
// The rows span exactly the possible supports of one-mode contractions.
struct Mode {
    Bits row[K]{}, col[K]{}, isolated = 0;
    int d = 0;

    void build(const Term* input, int q, Bits live) {
        uint64_t pivot[64]{};
        Bits repr[64];
        for (Bits s = live; s; s &= s - 1) {
            int t = std::countr_zero(s);
            uint64_t x = input[t].m[q];
            Bits u = 0;
            while (x) {
                int i = std::countr_zero(x);
                if (!pivot[i]) {
                    pivot[i] = x;
                    repr[i] = u ^ (1u << d);
                    u = 1u << d++;
                    break;
                }
                x ^= pivot[i];
                u ^= repr[i];
            }
            col[t] = u;
            for (; u; u &= u - 1)
                row[std::countr_zero(u)] |= 1u << t;
        }
        // Each basis row has a private pivot column. Unit words are visible.
        for (int i = 0; i < d; ++i)
            if (std::has_single_bit(row[i])) isolated |= row[i];
    }
};

bool independent(const Mode& b, const Mode& c, int k) {
    Basis products;
    for (int i = 0; i < b.d; ++i) {
        for (int j = 0; j < c.d; ++j)
            products.put(b.row[i] & c.row[j]);
        if (products.dim == k) return true;
    }
    return false;
}

// Matrix entries are computed from the actual contraction, including XORs.
// Return its row space in c coordinates, optionally adding to a running span.
void image(Bits support, const Mode& b, const Mode& c, Basis& out) {
    for (int i = 0; i < b.d; ++i) {
        Bits y = 0;
        for (Bits v = b.row[i] & support; v; v &= v - 1)
            y ^= c.col[std::countr_zero(v)];
        out.put(y);
    }
}

void transform(int* w, int n) {
    for (int step = 1; step < n; step *= 2) {
        for (int j = 0; j < n; j += 2 * step)
            for (int i = j; i < j + step; ++i) {
                int a = w[i], b = w[i + step];
                w[i] = a + b;
                w[i + step] = a - b;
            }
    }
}

// Orthogonal complement in F_2^d. A basis row at pivot j contains no
// coordinates smaller than j, so one back substitution per free bit suffices.
Basis perpendicular(const Basis& s, int d) {
    Basis out;
    for (int i = 0; i < d; ++i) if (!s.p[i]) {
        Bits v = 1u << i;
        for (int j = d - 1; j >= 0; --j)
            if (std::popcount(s.p[j] & v) & 1) v |= 1u << j;
        out.put(v);
    }
    return out;
}

// Enumerate nonnegative weight excesses only in a small, fixed regime.
// Rows of a slice attaining its weight span all its active third factors.
struct Tight {
    int n, width;
    Basis rows[16], normal[16];
    int excess[16]{};
    const int* rank;

    Tight(const Mode& b, const Mode& c, int m, const Bits* words, const int* rho)
        : n(m), width(c.d), rank(rho) {
        for (int x = 1; x < n; ++x) {
            image(words[x], b, c, rows[x]);
            normal[x] = perpendicular(rows[x], width);
        }
    }

    bool possible(int left, int first = 1) {
        if (left) {
            for (int x = first; x < n; ++x) {
                ++excess[x];
                bool ok = possible(left - 1, x);
                --excess[x];
                if (ok) return true;
            }
            return false;
        }
        int w[16];
        for (int x = 0; x < n; ++x) w[x] = rank[x] + excess[x];
        transform(w, n);
        for (int u = 1; u < n; ++u)
            if (w[u] > 0 || w[u] % (n / 2)) return false;

        Basis allowed[16];
        for (int u = 1; u < n; ++u) if (w[u]) {
            Basis constraints;
            bool tight = false;
            for (int x = 1; x < n; ++x)
                if (!excess[x] && (std::popcount(unsigned(x & u)) & 1)) {
                    tight = true;
                    for (Bits y : normal[x].p) constraints.put(y);
                }
            allowed[u] = perpendicular(constraints, width);
            if (tight && allowed[u].dim < -w[u] / (n / 2)) return false;
        }
        for (int x = 1; x < n; ++x) {
            Basis sum;
            for (int u = 1; u < n; ++u)
                if (w[u] && (std::popcount(unsigned(x & u)) & 1))
                    for (Bits y : allowed[u].p) sum.put(y);
            int before = sum.dim;
            for (Bits y : rows[x].p) sum.put(y);
            if (sum.dim != before) return false;
        }
        return true;
    }
};

// Test a four-dimensional subspace on which all nonzero matrices are
// invertible 4-by-4 after compression. It needs >=9 terms (see PROOF.md).
// Columns that might contribute there vanish on its computed annihilator.
bool four_block(const Mode& b, const Mode& c, int n, int r,
                const Bits* words, const int* rank, const int* w, int slack) {
    if (r < 8 || n < 16) return false;
    Basis f;
    for (int x = 1; x < n; ++x) if (rank[x] == 4) {
        f.put(x);
        if (f.dim > 4) return false;
    }
    if (f.dim != 4) return false;
    Basis rows, cols;
    Bits sub[16] = {};
    int size = 1;
    for (Bits v : f.p) if (v) {
        image(words[v], b, c, rows);
        image(words[v], c, b, cols);
        if (rows.dim > 4 || cols.dim > 4) return false;
        for (int i = 0; i < size; ++i) {
            sub[size+i] = sub[i] ^ v;
            if (rank[sub[size+i]] != 4) return false;
        }
        size *= 2;
    }
    if (r < 9) return true;
    Basis active;
    for (int u = 1; u < n; ++u) if (slack - w[u] >= n / 2) {
        for (Bits v : f.p) if (std::popcount(v & u) & 1) {
            active.put(u);
            break;
        }
    }
    int sum = 0, count = 0;
    for (int x = 0; x < n; ++x) {
        bool annihilated = true;
        for (Bits v : active.p) if (std::popcount(v & x) & 1) {
            annihilated = false;
            break;
        }
        if (annihilated) {
            sum += rank[x];
            ++count;
        }
    }
    return 2 * sum > (r - 9) * count;
}

Proof slices(const Mode& a, const Mode& b, const Mode& c, int k) {
    constexpr int max_low = 128;
    const int d = a.d, n = 1 << d, r = k - 1, h = r - d;
    Bits words[N], low[max_low];
    int rank[N], w[N];
    words[0] = 0;
    rank[0] = 0;
    int total = 0, count = 0;
    Basis span;
    for (int x = 1; x < n; ++x) {
        Bits s = words[x & (x - 1)] ^ a.row[std::countr_zero(unsigned(x))];
        words[x] = s;
        Basis mat;
        image(s, b, c, mat);
        rank[x] = mat.dim;
        total += mat.dim;
        if (mat.dim <= h + 1) {
            if (count < max_low) low[count] = x;
            ++count;
            if (span.dim < d) span.put(x);
        }
    }
    // A systematic generator has d independent slice words of weight <= h+1.
    if (span.dim < d) return Proof::span;
    int slack = r * (n / 2) - total;
    if (slack < 0) return Proof::mean;

    // A hypothetical shorter formula can be padded to r nonzero code
    // columns. Their multiplicities are the nonconstant Walsh coefficients
    // of the weight function divided by -n/2. Bound all of them at once.
    if (slack < n) {
        for (int x = 0; x < n; ++x) w[x] = rank[x];
        transform(w, n);
        int lower = 0, upper = 0;
        for (int u = 1; u < n; ++u) {
            int hi = slack - w[u], lo = -slack - w[u];
            if (hi < 0) return Proof::walsh;
            int cap = hi / (n / 2);
            int need = lo > 0 ? (lo + n / 2 - 1) / (n / 2) : 0;
            if (need > cap) return Proof::walsh;
            lower += need;
            upper += cap;
        }
        if (upper < r || lower > r) return Proof::walsh;
        if (four_block(b, c, n, r, words, rank, w, slack)) return Proof::four;
        if (n <= 16 && slack <= 3) {
            if (!Tight(b, c, n, words, rank).possible(slack)) return Proof::tight;
            if (!Tight(c, b, n, words, rank).possible(slack)) return Proof::tight;
        }
    }

    // Every pair of systematic rows together uses at most h+2 columns.
    // The pair and its sum count each such column exactly twice.
    if (count <= max_low) {
        Basis viable;
        for (int i = 0; i < count; ++i) {
            Bits x = low[i];
            Basis near;
            for (int j = 0; j < count && near.dim < d; ++j) {
                Bits y = low[j];
                if (rank[x] + rank[y] + rank[x ^ y] <= 2 * (h + 2))
                    near.put(y);
            }
            if (near.dim == d) viable.put(x);
            if (viable.dim == d) break;
        }
        if (viable.dim < d) return Proof::pair;
    }
    return Proof::none;
}

Proof certify(const Term* input, int k) {
    if (!input || k < 10 || k > K) return Proof::none;
    for (int i = 0; i < k; ++i)
        for (uint64_t x : input[i].m) if (!x) return Proof::none;

    Bits live = (1u << k) - 1;
    while (live) {
        Mode m[3];
        int z = 0;
        for (int q = 0; q < 3; ++q) {
            m[q].build(input, q, live);
            if (m[q].d > m[z].d) z = q;
        }
        int a = (z + 1) % 3, b = (z + 2) % 3;
        if (m[z].d == k) {
            if (m[a].d == k || m[b].d == k) return Proof::flatten;
            return independent(m[a], m[b], k) ? Proof::flatten : Proof::none;
        }

        // A term isolated in two modes costs one rank by substitution.
        // Removing other terms cannot destroy either isolation property.
        Bits x = m[0].isolated, y = m[1].isolated, t = m[2].isolated;
        Bits peel = (x & y) | (x & t) | (y & t);
        if (peel) {
            live &= ~peel;
            k = std::popcount(live);
            continue;
        }

        // If any pair span is deficient the given formula is reducible.
        // Otherwise all three factor ranks are true flattening ranks.
        for (int q = 0; q < 3; ++q)
            if (!independent(m[(q+1)%3], m[(q+2)%3], k)) return Proof::none;
        // Small modes are cheap and may already suffice by averaging.
        int order[3] = {z, a, b};
        if (m[a].d > m[b].d) { order[1] = b; order[2] = a; }
        if (m[z].d >= m[order[1]].d + 2 && m[z].d < k - 1) {
            order[0] = order[1];
            order[1] = z;
        }
        for (int q : order) {
            Proof p = slices(m[q], m[(q+1)%3], m[(q+2)%3], k);
            if (p != Proof::none) return p;
        }
        return Proof::none;
    }
    return Proof::flatten; // all summands peeled
}

} // namespace

int bound38(const Term* input, int k) {
    return certify(input, k) == Proof::none ? UNKNOWN : PROVED;
}
} // namespace r38
