// SPDX-License-Identifier: Apache-2.0
#include "../common/abi.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>

namespace r38 {
namespace {
using U = std::uint64_t;
using Mask = unsigned;
constexpr int K = 14;
constexpr int max_splits = 3 * ((1 << (K - 2)) - 1);

int index_of(Mask x) { return std::countr_zero(x); }
Mask low(Mask x) { return x & -x; }

struct Span {
    Mask row[K]{};
    int rank = 0;

    bool insert(Mask v) {
        while (v) {
            Mask& b = row[index_of(v)];
            if (!b) {
                b = v;
                ++rank;
                return true;
            }
            v ^= b;
        }
        return false;
    }
};

// A pivot is named by its original term index. Each dependent column is
// expressed in actual pivot columns, so expansion needs no inverse bit map.
struct Axis {
    Mask pivot, isolated;
    Mask col[K], row[K];

    void build(const Term* in, int axis, Mask active, Mask first = 0) {
        U used = 0, reduced[K];
        int slot[64];
        Mask code[K];
        pivot = 0;
        Mask shared = 0;
        for (Mask group : {first, active ^ first}) {
            for (Mask m = group; m; m &= m - 1) {
                const int i = index_of(m);
                U v = in[i].m[axis];
                Mask c = 0;
                while (v && (used & (v & -v))) {
                    int j = slot[std::countr_zero(v)];
                    v ^= reduced[j];
                    c ^= code[j];
                }
                if (v) {
                    used |= v & -v;
                    slot[std::countr_zero(v)] = i;
                    reduced[i] = v;
                    code[i] = c ^ low(m);
                    pivot |= low(m);
                    row[i] = col[i] = low(m);
                } else {
                    col[i] = c;
                    shared |= c;
                    for (; c; c &= c - 1) row[index_of(c)] |= low(m);
                }
            }
        }
        isolated = pivot & ~shared;
    }
};

U expand(const Term* in, int axis, Mask v) {
    U w = 0;
    for (; v; v &= v - 1) w ^= in[index_of(v)].m[axis];
    return w;
}

// Rows of the opposite products are intersections of the two row supports.
// If dependent, put the product matrix into reduced row echelon form and
// absorb all nonpivot terms into the pivot terms in one pass.
int eliminate(const Term* in, Term* out, const Axis& x, const Axis& y,
              int z, int n) {
    if (std::popcount(x.isolated | y.isolated) == n) return n;
    Span products;
    for (Mask a = x.pivot; a; a &= a - 1)
        for (Mask b = y.pivot; b; b &= b - 1)
            if (products.insert(x.row[index_of(a)] & y.row[index_of(b)]) &&
                products.rank == n) return n;
    int count = 0;
    for (int i = K - 1; i >= 0; --i) {
        const Mask r = products.row[i];
        if (!r) continue;
        for (int j = 0; j < i; ++j)
            if (products.row[j] & (1u << i)) products.row[j] ^= r;
        U w = expand(in, z, r);
        if (w) {
            out[count] = in[i];
            out[count++].m[z] = w;
        }
    }
    return count;
}

// Key of the nonzero binary rank-one matrix x*y^T.
Mask key(Mask x, Mask y) { return (x << K) | y; }
struct Atom { Mask direction, product; };
struct Split { Mask anchor, other, direction; };

// Online row factorization M = a*u^T + b*v^T. A partial matrix already
// above the rank limit cannot be rescued by appending more rows.
struct Rows {
    Mask a = 0, u = 0, b = 0, v = 0;
    template<bool two>
    bool add(Mask bit, Mask value) {
        if (!value) return true;
        if (!u || value == u) { a |= bit; u = value; return true; }
        if constexpr (two) {
            if (!v || value == v) { b |= bit; v = value; return true; }
            if (value == (u ^ v)) { a |= bit; b |= bit; return true; }
        }
        return false;
    }
};

struct Search {
    const Axis &x, &y, &z;
    int d;
    Mask base[K]{};
    Span core;
    Atom chosen[K];
    int size = 0;
    Split* pairs;

    Search(const Axis* axes, int i, int j, int k, int rank, Split* storage = nullptr)
        : x(axes[i]), y(axes[j]), z(axes[k]), d(rank), pairs(storage) {}

    void split(Mask t, Mask p, Mask q) {
        if (p > q) std::swap(p, q);
        pairs[size++] = {p, q, t};
    }

    // z was pivoted on the nonpivots of x first. Hence every free pivot
    // shared by x and z changes just its own row and possibly forced rows.
    template<bool two>
    bool visit(Mask free, Mask t, Rows r) {
        if (free) {
            int i = index_of(free);
            Mask bit = low(free);
            free ^= bit;
            Rows off = r;
            if (off.add<two>(bit, base[i]) && visit<two>(free, t, off)) return true;
            return r.add<two>(bit, base[i] ^ y.col[i]) &&
                   visit<two>(free, t ^ z.row[i], r);
        }
        if (!t) return false;
        for (Mask m = x.pivot & ~z.pivot; m; m &= m - 1) {
            int i = index_of(m);
            if (!r.add<two>(low(m), base[i] ^ ((t & low(m)) ? y.col[i] : 0)))
                return false;
        }
        if (!r.v) {
            if (core.insert(t)) chosen[core.rank - 1] = {t, key(r.a, r.u)};
            return core.rank == d;
        }
        if constexpr (two) {
            // All three unordered binary bases of the two-dimensional column space.
            split(t, key(r.a, r.u), key(r.b, r.v));
            split(t, key(r.a ^ r.b, r.u), key(r.b, r.u ^ r.v));
            split(t, key(r.a ^ r.b, r.v), key(r.a, r.u ^ r.v));
        }
        return false;
    }

    template<bool two>
    bool enumerate() {
        Mask toggles[K], t = 0;
        int count = 0;
        for (Mask m = z.pivot & ~x.pivot; m; m &= m - 1)
            toggles[count++] = z.row[index_of(m)];
        for (Mask s = 0; s < (1u << count); ++s) {
            if (s) {
                // Reflected Gray code changes a single independent z coordinate.
                Mask delta = toggles[index_of(s)];
                t ^= delta;
                for (Mask m = delta & ~x.pivot; m; m &= m - 1) {
                    int j = index_of(m);
                    for (Mask a = x.col[j]; a; a &= a - 1)
                        base[index_of(a)] ^= y.col[j];
                }
            }
            if (visit<two>(x.pivot & z.pivot, t, {})) return true;
        }
        return false;
    }

    // The least rank-one matrix of a useful outside class can serve as
    // the anchor for every difference. No quotient reduction is needed.
    Mask find_anchor() {
        const int gap = d - core.rank;
        // An anchor and gap independent partners must be distinct in
        // BOTH factors. All their pair differences are distinct rank twos.
        if (gap + 1 >= (1 << std::popcount(y.pivot))) return 0;
        if (size / 3 < gap * (gap + 1) / 2) return 0;
        if (gap > 1) {
            Span all = core;
            for (int i = 0; i < size && all.rank < d; i += 3)
                all.insert(pairs[i].direction);
            if (all.rank < d) return 0;
            std::sort(pairs, pairs + size, [](const Split& a, const Split& b) {
                return a.anchor < b.anchor;
            });
        }
        for (int i = 0; i < size;) {
            const Mask p = pairs[i].anchor;
            int j = i + 1;
            while (j < size && pairs[j].anchor == p) ++j;
            if (j - i >= gap) {
                Span cover = core;
                for (int h = i; h < j; ++h) {
                    const auto& e = pairs[h];
                    if (cover.insert(e.direction)) {
                        chosen[cover.rank - 1] = {e.direction, e.other};
                        if (cover.rank == d) return p;
                    }
                }
            }
            i = j;
        }
        return 0;
    }

    // Row-reduce the chosen directions while tracking the change of basis.
    // The original z columns at the resulting pivots are the dual weights.
    int emit(const Term* in, int ax, int ay, int az, Mask anchor, Term* out) const {
        Mask rows[K], change[K];
        for (int i = 0; i < d; ++i) {
            rows[i] = chosen[i].direction;
            change[i] = 1u << i;
        }
        for (int i = 0; i < d; ++i) {
            Mask p = low(rows[i]);
            for (int j = 0; j < d; ++j) {
                if (i != j && (rows[j] & p)) {
                    rows[j] ^= rows[i];
                    change[j] ^= change[i];
                }
            }
        }
        U w[K]{};
        for (int i = 0; i < d; ++i) {
            U value = in[index_of(rows[i])].m[az];
            for (Mask m = change[i]; m; m &= m - 1) w[index_of(m)] ^= value;
        }
        const int n = d + (anchor != 0);
        for (int i = 0; i < n; ++i) {
            Mask p = i == d ? anchor : chosen[i].product;
            out[i].m[ax] = expand(in, ax, p >> K);
            out[i].m[ay] = expand(in, ay, p & ((1u << K) - 1));
            out[i].m[az] = w[i];
            if (i >= core.rank && i < d) w[d] ^= w[i];
        }
        return n;
    }
};

int with_extra(const Axis* axes, int d, const Term* in, int x, int y, int z, Term* out) {
    Split pairs[max_splits];
    Search s(axes, x, y, z, d, pairs);
    if (s.enumerate<true>()) return s.emit(in, x, y, z, 0, out);
    Mask p = s.find_anchor();
    return p ? s.emit(in, x, y, z, p, out) : PROVED;
}

int reduce_once(const Term* in, int k, Term* out, bool& optimal) {
    Mask active = (1u << k) - 1;
    Axis a[3];
    for (;;) {
        int n = std::popcount(active);
        if (!n) return PROVED;
        for (int j = 0; j < 3; ++j) a[j].build(in, j, active);
        int z = 0;
        for (int j = 1; j < 3; ++j)
            if (std::popcount(a[j].pivot) > std::popcount(a[z].pivot)) z = j;
        int d = std::popcount(a[z].pivot);
        if (d < n - 2) return UNKNOWN;
        int x = (z + 1) % 3, y = (z + 2) % 3;
        if (std::popcount(a[x].pivot) < std::popcount(a[y].pivot)) std::swap(x, y);

        // A factor outside the other factors' span on two axes contributes
        // exactly one unit of rank. Remove all such terms, then recompress.
        Mask peel = (a[x].isolated & a[y].isolated) |
                    (a[z].isolated & (a[x].isolated | a[y].isolated));
        if (peel && d != n) {
            active ^= peel;
            continue;
        }
        int r = eliminate(in, out, a[x], a[y], z, n);
        // Full z rank makes the product rank tight. A completed slice
        // search is also optimal. Only a dependent pair with deficient
        // z can require another pass after a successful reduction.
        optimal = d == n || r == n;
        if (r == n) {
            // Opposite products are independent, so d is now the TRUE
            // maximum flattening rank and the z directions inject into S.
            if (d == n) return PROVED;
            a[z].build(in, z, active, active ^ a[x].pivot);
            if (d == n - 1) {
                Search s(a, x, y, z, d);
                if (!s.enumerate<false>()) return PROVED;
                r = s.emit(in, x, y, z, 0, out);
            } else {
                r = with_extra(a, d, in, x, y, z, out);
                if (r < 0) return r;
            }
        }
        for (Mask m = ((1u << k) - 1) ^ active; m; m &= m - 1)
            out[r++] = in[index_of(m)];
        return r;
    }
}

// Verify the full bilinear map in the original coordinates before publishing.
bool equal(const Term* a, int n, const Term* b, int m) {
    U first = 0;
    for (int i = 0; i < n; ++i) first |= a[i].m[0];
    for (int i = 0; i < m; ++i) {
        if (!b[i].m[0] || !b[i].m[1] || !b[i].m[2]) return false;
        first |= b[i].m[0];
    }
    for (; first; first &= first - 1) {
        U row[64]{}, used = 0;
        for (int i = 0; i < n + m; ++i) {
            const Term& t = i < n ? a[i] : b[i - n];
            if (!(t.m[0] & (first & -first))) continue;
            used |= t.m[1];
            for (U v = t.m[1]; v; v &= v - 1) row[std::countr_zero(v)] ^= t.m[2];
        }
        for (; used; used &= used - 1)
            if (row[std::countr_zero(used)]) return false;
    }
    return true;
}
}  // namespace

int fast38(const Term* input, int k, Term* out) {
    if (!input || !out || k < 1 || k > K) return UNKNOWN;
    Term work[2][K];
    int n = 0;
    for (int i = 0; i < k; ++i)
        if (input[i].m[0] && input[i].m[1] && input[i].m[2]) work[0][n++] = input[i];
    int side = 0;
    while (n > 0) {
        bool optimal = false;
        int r = reduce_once(work[side], n, work[side ^ 1], optimal);
        if (r < 0) {
            if (n == k) return r;
            break;
        }
        if (r >= n) return UNKNOWN;
        side ^= 1;
        n = r;
        if (optimal) break;
    }
    if (!equal(input, k, work[side], n)) return UNKNOWN;
    std::copy_n(work[side], n, out);
    return n;
}
}  // namespace r38
