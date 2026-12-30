// SPDX-License-Identifier: Apache-2.0
#include "../common/abi.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>

namespace r38 {
#ifdef R38_DEEP_TEST
void recordDeepCut(int codim);
#endif
namespace {

using Word = uint64_t;
using Mask = unsigned;
using Small = uint16_t;
constexpr int K = 14;
constexpr int MAX_ONE = 128, MAX_TWO = 512;
constexpr int MAX_VOTES = 6 * MAX_TWO, HASH = 4096;
constexpr int MAX_WORDS = 63;

inline int lsb(Mask u) { return std::countr_zero(u); }
inline int weight(Mask u) { return std::popcount(u); }
inline int parity(Mask u) { return weight(u) & 1; }

struct Basis {
    Small row[K]{};
    int rank = 0;
    bool add(Mask u) {
        while (u) {
            Small &p = row[lsb(u)];
            if (!p) {
                p = Small(u);
                ++rank;
                return true;
            }
            u ^= p;
        }
        return false;
    }
};

// The first independent factors become the coordinate axes. Their term
// indices are also pivots for the two-choice column generation below.
struct Axis {
    Word raw[K], vector[K], pivval[K];
    int piv[K], pivotTerm[K], freeTerm[K];
    Mask repr[K], coord[K], row[K]{}, rel[K];
    int dim = 0, nullity = 0;

    void init(const Term *terms, int k, int axis) {
        for (int i = 0; i < k; ++i) {
            Word u = raw[i] = terms[i].m[axis];
            Mask c = 0;
            for (int j = 0; j < dim; ++j) {
                if ((u >> piv[j]) & 1) {
                    u ^= pivval[j];
                    c ^= repr[j];
                }
            }
            if (u) {
                piv[dim] = std::countr_zero(u);
                repr[dim] = c ^ (1u << dim);
                pivval[dim] = u;
                vector[dim] = raw[i];
                pivotTerm[dim] = i;
                c = 1u << dim++;
            } else {
                Mask f = 1u << i;
                for (Mask t = c; t; t &= t-1) f |= 1u << pivotTerm[lsb(t)];
                freeTerm[nullity] = i;
                rel[nullity++] = f;
            }
            coord[i] = c;
            for (Mask t = c; t; t &= t-1) row[lsb(t)] |= 1u << i;
        }
    }

    Word expand(Mask u) const {
        Word result = 0;
        for (; u; u &= u-1) result ^= vector[lsb(u)];
        return result;
    }
};

// Row space of P, whose columns are x_i tensor y_i. If P has a right
// kernel, simultaneously eliminate all free columns from the output.
int dependent(const Term *in, int k, Term *out, int z, const Axis &x, const Axis &y) {
    Basis p;
    for (int i = 0; i < x.dim; ++i)
        for (int j = 0; j < y.dim; ++j)
            if (p.add(x.row[i] & y.row[j]) && p.rank == k) return UNKNOWN;
    Word delta[K];
    Term result[K];
    int n = 0;
    for (int i = k-1; i >= 0; --i) {
        Mask u = p.row[i];
        if (!u) {
            delta[i] = in[i].m[z];
            continue;
        }
        delta[i] = 0;
        for (u &= u-1; u; u &= u-1) delta[i] ^= delta[lsb(u)];
        Word w = in[i].m[z] ^ delta[i];
        if (w) {
            result[n] = in[i];
            result[n++].m[z] = w;
        }
    }
    std::copy_n(result, n, out);
    return n;
}

// Products are encoded only after independence and d <= k-4 <= 10.
constexpr Mask atom(Mask a, Mask b) { return (a << 10) | b; }
constexpr Mask left(Mask p) { return p >> 10; }
constexpr Mask right(Mask p) { return p & 1023; }
struct One { Mask u, p; };
struct Two { Mask u, p, q; };

// Enumerate rank <= 2 sums of the OLD products, without enumerating
// (x,y) in the ambient space. After the non-pivot terms are fixed,
// each remaining Y-column can take exactly two possible values.
// Reject as soon as the chosen values span three dimensions.
struct Low {
    const Axis &x, &y;
    One one[MAX_ONE];
    Two two[MAX_TWO];
    int n1 = 0, n2 = 0;
    Mask cover = 0;
    Mask col[K]{}, flip[K], bit[K];

    void visit(int i, Mask u, Mask a, Mask b, Mask r, Mask s) {
        if (i == y.dim) {
            if (b) {
                if (n2 < MAX_TWO) two[n2++] = {u, atom(a,r), atom(b,s)};
            } else if (a && (u & (u-1)) && n1 < MAX_ONE) {
                one[n1++] = {u, atom(a,r)};
                cover |= u;
            }
            return;
        }
        Mask c = col[i], e = 1u << i;
        for (int t = 0; t < 2; ++t) {
            if (!c)             visit(i+1, u, a, b, r, s);
            else if (!a || c==a) visit(i+1, u, c, b, r|e, s);
            else if (!b || c==b) visit(i+1, u, a, c, r, s|e);
            else if (c==(a^b))   visit(i+1, u, a, b, r|e, s|e);
            c ^= flip[i];
            u ^= bit[i];
        }
    }

    Low(const Axis &xx, const Axis &yy) : x(xx), y(yy) {
        for (int i = 0; i < y.dim; ++i) {
            int t = y.pivotTerm[i];
            flip[i] = x.coord[t];
            bit[i] = 1u << t;
        }
        Mask u = 0;
        for (Mask h = 0; h < (1u << y.nullity); ++h) {
            if (h) {
                int j = y.freeTerm[lsb(h)];
                u ^= 1u << j;
                for (Mask v = y.coord[j]; v; v &= v-1) col[lsb(v)] ^= x.coord[j];
            }
            visit(0,u,0,0,0,0);
        }
    }
};

// Each rank-two M = A+B gives two ordered choices of shared product.
// Over F2 the three unordered decompositions are the three bases of
// the column plane. Exclude pivots already in the old product space.
struct Stars {
    struct Entry { Mask p, cover; Small count, head; };
    struct Link { Mask partner; Small u, next; };
    Entry group[MAX_VOTES+MAX_ONE+K+1];
    Link link[MAX_VOTES+1];
    Small table[HASH]{};
    Small shared[MAX_VOTES/2];
    int groups = 0, links = 0, nshared = 0, largest = 0;
    Word forbidden[MAX_VOTES/2];
    Small solo[MAX_VOTES/2];
    int nsolo = 0;
    bool ready = false;
    static constexpr int OLD = 65535;
    Small &slot(Mask p) {
        unsigned i = (p * 2654435761u) >> 20;
        while (table[i] && group[table[i]].p != p) i = (i+1) & (HASH-1);
        return table[i];
    }

    void mark(Mask p) {
        Small &id = slot(p);
        if (!id) {
            id = Small(++groups);
            group[id] = {p,0,OLD,0};
        }
    }

    void vote(Mask p, Mask q, Mask u) {
        Small &id = slot(p);
        if (!id) {
            id = Small(++groups);
            group[id] = {p,0,0,0};
        }
        Entry &g = group[id];
        if (g.count == OLD) return;
        link[++links] = {q,Small(u),g.head};
        g.head = Small(links);
        g.cover |= u;
        if (++g.count == 2) shared[nshared++] = id;
        if (g.count > largest) largest = g.count;
    }

    void split(Mask p, Mask q, Mask u) {
        vote(p,q,u);
        vote(q,p,u);
    }

    void init(const Low &l, int k, const Mask *words, int nw) {
        ready = true;
        for (int i = 0; i < k; ++i) mark(atom(l.x.coord[i], l.y.coord[i]));
        for (int i = 0; i < l.n1; ++i) mark(l.one[i].p);
        for (int i = 0; i < l.n2; ++i) {
            const Two &m = l.two[i];
            Mask a = left(m.p), b = left(m.q), r = right(m.p), s = right(m.q);
            split(m.p,m.q,m.u);
            split(atom(a^b,r),atom(b,r^s),m.u);
            split(atom(a^b,s),atom(a,r^s),m.u);
        }
        // A shared pivot needs at least two eligible splits for every
        // chosen relation. A lone pivot also needs to cover its support.
        Word incidence[K]{};
        for (int j = 0; j < nw; ++j)
            for (Mask t = words[j]; t; t &= t-1) incidence[lsb(t)] |= Word(1)<<j;
        Word all = (Word(1)<<nw)-1;
        for (int i = 0; i < nshared; ++i) {
            const auto &g = group[shared[i]];
            Word once = 0, twice = 0;
            for (int v = g.head; v; v = link[v].next) {
                Word ok = all;
                for (Mask u = link[v].u; u; u &= u-1) ok ^= incidence[lsb(u)];
                twice |= once & ok;
                once |= ok;
            }
            forbidden[i] = ~twice;
            Mask missing = ((1u<<k)-1) & ~(l.cover|g.cover);
            for (; missing; missing &= missing-1) twice &= ~incidence[lsb(missing)];
            if (std::popcount(twice) >= 2) solo[nsolo++] = Small(i);
        }
    }
};

// L is one, two or three independent relations on the old outputs.
// The retained unit columns outside supp(L) are implicit.
struct Cut {
    Mask f, g, h, support;
    int codim, need;
    int i = 0, j = 0, l = 0;
    Cut(Mask a, Mask b=0, Mask c=0)
        : f(a), g(b), h(c), support(a|b|c), codim(1+(b!=0)+(c!=0)),
          need(weight(support)-codim) {}
    bool has(Mask u) const {
        return !parity(f&u) && !parity(g&u) && !parity(h&u);
    }
};
struct Choice {
    Basis basis;
    Two col[K]{};
    bool take(Mask support, Two m) {
        if (!basis.add(support & m.u)) return false;
        col[basis.rank-1] = m;
        return true;
    }
};

// Complete the last one or two directions using arbitrary splits if
// affordable. Otherwise search for a product shared by several splits.
struct Search {
    const Axis &z;
    int xx, yy, zz, k;
    Term *out;
    Low low;
    Stars stars;
    Mask words[MAX_WORDS];
    int nw = 0;
    static constexpr int CHUNKS = MAX_TWO/64;
    Word allowed[MAX_WORDS][CHUNKS];
    bool indexed = false;
    Mask heavy[64];
    int nh = 0;
    Word eligible[MAX_WORDS];

    // Positions carry a nonzero binary label (membership in f,g,h).
    // A weight-two move in the cut only connects equal labels. If there
    // are r labels their parity vectors must span r-codim dimensions.
    // For r=codim and no crossing at all, one label would already give
    // a one-relation solution. See PROOF.md for the pivot argument.
    void crossings() {
        auto consider = [&](Mask u) {
            if (weight(u) >= 3 && nh <= 64) {
                if (nh < 64) heavy[nh] = u;
                ++nh;
            }
        };
        for (int i = 0; i < low.n1; ++i) consider(low.one[i].u);
        for (int i = 0; i < low.n2; ++i) consider(low.two[i].u);
        if (!nh || nh > 64) return;
        Word incidence[K]{};
        for (int i = 0; i < nh; ++i)
            for (Mask t = heavy[i]; t; t &= t-1) incidence[lsb(t)] |= Word(1)<<i;
        for (int i = 0; i < nw; ++i) {
            Word a = ~Word(0) >> (64-nh);
            for (Mask t = words[i]; t; t &= t-1) a ^= incidence[lsb(t)];
            eligible[i] = a;
        }
    }

    bool canCross(const Cut &c) const {
        if (nh > 64) return true;
        Word v = eligible[c.i] & eligible[c.j] & eligible[c.l];
        if (!v) return false;
        Mask a = c.f, b = c.g, d = c.h;
        int need;
        if (!d) {
            need = (a&b) && (a&~b) && (b&~a);
            if (need) {
                for (; v; v &= v-1)
                    if (parity(heavy[std::countr_zero(v)] & a & b)) return true;
                return false;
            }
        } else {
            int r = int(bool(d & ~(a|b)));
            for (Mask part : {a&~b,b&~a,a&b})
                r += int(bool(part&d)) + int(bool(part&~d));
            need = r-3;
            if (need > std::popcount(v)) return false;
        }
        Basis labels;
        for (; v; v &= v-1) {
            Mask u = heavy[std::countr_zero(v)] & c.support;
            if (!need) {
                if (((u&a) && (u&~a)) || ((u&b) && (u&~b)) || ((u&d) && (u&~d))) return true;
            } else {
                // Products of label bits complete the three linear
                // functions to a basis of functions on nonzero labels.
                Mask p = parity(u&a&b) | (parity(u&a&d)<<1) |
                         (parity(u&b&d)<<2) | (parity(u&a&b&d)<<3);
                if (labels.add(p) && labels.rank == need) return true;
            }
        }
        return false;
    }

    // Bit j of allowed[i] means the j-th rank-two sum is orthogonal
    // to relation i. Build all these sets by XOR, then intersect them.
    void index() {
        Word incidence[K][CHUNKS]{};
        for (int j = 0; j < low.n2; ++j) {
            for (Mask t = low.two[j].u; t; t &= t-1)
                incidence[lsb(t)][j/64] |= Word(1) << (j%64);
        }
        for (int i = 0; i < nw; ++i) {
            for (int b = 0; b*64 < low.n2; ++b) {
                Word bits = ~Word(0);
                for (Mask f = words[i]; f; f &= f-1) bits ^= incidence[lsb(f)][b];
                int nbits = low.n2-64*b;
                if (nbits < 64) bits &= (Word(1)<<nbits)-1;
                allowed[i][b] = bits;
            }
        }
        indexed = true;
    }

    static Mask order(Mask u) { return (Mask(weight(u)) << K) | u; }

    Search(const Axis *axis, int x, int y, int a, int n, Term *dst)
        : z(axis[a]), xx(x), yy(y), zz(a), k(n), out(dst), low(axis[x],axis[y]) {
        Mask w[256];
        int m = 1;
        w[0] = 0;
        for (int i = 0; i < std::min(z.nullity,8); ++i) {
            for (int j = 0; j < m; ++j) w[m+j] = w[j] ^ z.rel[i];
            m *= 2;
        }
        // Low support first. The tie break is also used to visit each
        // binary plane or 3-space at most once.
        std::sort(w+1,w+m,[](Mask i, Mask j){ return order(i)<order(j); });
        nw = std::min(m-1,MAX_WORDS);
        std::copy_n(w+1,nw,words);
    }

    // Solve the k simultaneous vector equations Z_i = sum_j c_ij W_j.
    // The projected independence check permits reinstating the untouched
    // old units here. Accumulate equal factors before checking the length.
    int emit(const Cut &cut, Choice &sel) const {
        int r = sel.basis.rank;
        for (int i = 0; i < k; ++i) if (!(cut.support & (1u<<i))) {
            sel.col[r++] = {1u<<i,atom(low.x.coord[i],low.y.coord[i]),0};
        }
        Mask eq[K]{};
        Word rhs[K];
        for (int i = 0; i < k; ++i) rhs[i] = z.raw[i];
        for (int i = 0; i < r; ++i)
            for (Mask t = sel.col[i].u; t; t &= t-1) eq[lsb(t)] |= 1u<<i;
        for (int j = 0; j < r; ++j) {
            int p = j;
            while (p < k && !(eq[p] & (1u<<j))) ++p;
            if (p == k) return UNKNOWN;
            std::swap(eq[p],eq[j]);
            std::swap(rhs[p],rhs[j]);
            for (int i = 0; i < k; ++i) if (i != j && (eq[i] & (1u<<j))) {
                eq[i] ^= eq[j];
                rhs[i] ^= rhs[j];
            }
        }
        for (int i = r; i < k; ++i) if (rhs[i]) return UNKNOWN;

        Mask product[2*K];
        Word w[2*K]{};
        int m = 0;
        auto add = [&](Mask a, Word v) {
            if (!a || !v) return;
            int j = 0;
            while (j < m && product[j] != a) ++j;
            if (j == m) product[m++] = a;
            w[j] ^= v;
        };
        for (int j = 0; j < r; ++j) {
            add(sel.col[j].p,rhs[j]);
            add(sel.col[j].q,rhs[j]);
        }
        // Confirm every compressed matrix entry against the input,
        // independently of the incidence and pivot bookkeeping.
        Word diff[10][10]{};
        auto toggle = [&](Mask a, Mask b, Word v) {
            for (; a; a &= a-1)
                for (Mask d = b; d; d &= d-1) diff[lsb(a)][lsb(d)] ^= v;
        };
        for (int i = 0; i < k; ++i) toggle(low.x.coord[i],low.y.coord[i],z.raw[i]);
        Term result[K];
        int n = 0;
        for (int j = 0; j < m; ++j) if (w[j]) {
            if (n >= k-1) return UNKNOWN;
            Mask a = left(product[j]), b = right(product[j]);
            toggle(a,b,w[j]);
            result[n].m[xx] = low.x.expand(a);
            result[n].m[yy] = low.y.expand(b);
            result[n++].m[zz] = w[j];
        }
        for (const auto &row : diff) for (Word e : row) if (e) return UNKNOWN;
#ifdef R38_DEEP_TEST
        recordDeepCut(cut.codim);
#endif
        std::copy_n(result,n,out);
        return n;
    }

    // Add the rank-two differences associated to a common new product.
    // A group of h independent such differences costs at most h+1 terms.
    int extend(const Cut &cut, const Choice &core, int gap) {
        int budget = cut.codim-1;
        if (gap > budget && !stars.ready) stars.init(low,k,words,nw);
        if (gap > budget && gap > budget*stars.largest) return UNKNOWN;
        Word ids = (Word(1)<<cut.i) | (Word(1)<<cut.j) | (Word(1)<<cut.l);
        if (budget == 1 && gap > 1) {
            Choice test = core;
            for (int idx = 0; idx < stars.nsolo; ++idx) {
                int i = stars.solo[idx];
                if (stars.forbidden[i] & ids) continue;
                const auto &g = stars.group[stars.shared[i]];
                if (g.count < gap || (cut.support & ~(low.cover | g.cover))) continue;
                test.basis = core.basis;
                int left = g.count;
                for (int v = g.head; v; v = stars.link[v].next) {
                    const auto &e = stars.link[v];
                    if (cut.has(e.u) && test.take(cut.support,{e.u,e.partner,g.p}) &&
                        test.basis.rank == cut.need) return emit(cut,test);
                    if (test.basis.rank + --left < cut.need) break;
                }
            }
            return UNKNOWN;
        }

        // If all rank-two elements together cannot span the missing
        // directions, neither can two groups of them.
        if (!indexed) index();
        Choice all = core;
        for (int b = 0; b*64 < low.n2 && all.basis.rank < cut.need; ++b) {
            Word v = allowed[cut.i][b] & allowed[cut.j][b] & allowed[cut.l][b];
            for (; v; v &= v-1) {
                const Two &m = low.two[64*b + std::countr_zero(v)];
                if (all.take(cut.support,m) && all.basis.rank == cut.need) break;
            }
        }
        if (all.basis.rank < cut.need) return UNKNOWN;
        if (gap <= budget) return emit(cut,all);

        // A 3-space of relations buys two new pivots. Try each first
        // group, then either one free split or a second shared group.
        int trials = 128;
        Choice first = core;
        for (int i = 0; i < stars.nshared; ++i) {
            if (stars.forbidden[i] & ids) continue;
            const auto &g = stars.group[stars.shared[i]];
            if (2*g.count < gap || 2*weight(g.cover&cut.support) < gap+2) continue;
            first.basis = core.basis;
            int remaining = g.count;
            for (int v = g.head; v; v = stars.link[v].next) {
                const auto &e = stars.link[v];
                if (cut.has(e.u)) first.take(cut.support,{e.u,e.partner,g.p});
                if (2*(first.basis.rank - core.basis.rank + --remaining) < gap) break;
            }
            if (2*(first.basis.rank-core.basis.rank) < gap) continue;
            int missing = cut.need-first.basis.rank;
            if (!missing) return emit(cut,first);
            if (missing == 1) {
                for (int j = core.basis.rank; j < all.basis.rank; ++j)
                    if (first.take(cut.support,all.col[j])) return emit(cut,first);
            } else {
                for (int j = 0; j < stars.nshared; ++j) {
                    if (stars.forbidden[j] & ids) continue;
                    const auto &h = stars.group[stars.shared[j]];
                    if (i == j || h.count < missing ||
                        (cut.support & ~(low.cover | g.cover | h.cover))) continue;
                    if (--trials < 0) return UNKNOWN;
                    Choice second = first;
                    for (int v = h.head; v; v = stars.link[v].next) {
                        const auto &e = stars.link[v];
                        if (cut.has(e.u) && second.take(cut.support,{e.u,e.partner,h.p}) &&
                            second.basis.rank == cut.need) return emit(cut,second);
                    }
                }
            }
        }
        return UNKNOWN;
    }

    int test(const Cut &cut) {
        if (cut.codim == 1 && ((cut.support & ~low.cover) || cut.need > low.n1))
            return UNKNOWN;
        Choice core;
        for (int i = 0; i < low.n1; ++i) {
            const One &e = low.one[i];
            if (cut.has(e.u) && core.take(cut.support,{e.u,e.p,0}) &&
                core.basis.rank == cut.need) return emit(cut,core);
        }
        if (cut.codim == 1) return UNKNOWN;
        return extend(cut,core,cut.need-core.basis.rank);
    }

    int run() {
        for (int i = 0; i < nw; ++i) {
            int n = test(Cut(words[i]));
            if (n >= 0) return n;
        }
        crossings();
        if (!nh) return UNKNOWN;
        int pairs = 180, triples = 48;
        for (int i = 0; i < nw && pairs > 0; ++i) for (int j = i+1; j < nw && pairs > 0; ++j) {
            Mask f = words[i], g = words[j];
            if (order(f^g) <= order(g)) continue;
            --pairs;
            Cut cut(f,g);
            cut.i = i; cut.j = j; cut.l = j;
            if (!canCross(cut)) continue;
            int n = test(cut);
            if (n >= 0) return n;
        }
        for (int i = 0; i < nw; ++i) for (int j = i+1; j < nw; ++j) {
            Mask f = words[i], g = words[j];
            if (order(f^g) <= order(g)) continue;
            for (int l = j+1; l < nw; ++l) {
                Mask h = words[l];
                if (order(h^f) <= order(h) || order(h^g) <= order(h) ||
                    order(h^f^g) <= order(h)) continue;
                if (--triples < 0) return UNKNOWN;
                Cut cut(f,g,h);
                cut.i = i; cut.j = j; cut.l = l;
                if (!canCross(cut)) continue;
                int n = test(cut);
                if (n >= 0) return n;
            }
        }
        return UNKNOWN;
    }
};

} // namespace

int deep38(const Term *input, int k, Term *out) {
    if (!input || !out || k < 10 || k > K) return UNKNOWN;
    Axis axis[3];
    for (int i = 0; i < 3; ++i) axis[i].init(input,k,i);
    int order[3] = {0,1,2};
    std::sort(order,order+3,[&](int a, int b){ return axis[a].dim > axis[b].dim; });
    for (int z : order) {
        int n = dependent(input,k,out,z,axis[(z+1)%3],axis[(z+2)%3]);
        if (n >= 0) return n;
    }
    // With all paired-product maps injective, raw ranks equal true ranks.
    if (axis[order[0]].dim > k-4) return UNKNOWN;
    for (int pos = 0; pos < 3; ++pos) {
        int z = order[pos];
        bool duplicate = false;
        for (int j = 0; j < pos; ++j) {
            const Axis &a = axis[order[j]];
            if (a.dim == axis[z].dim && std::equal(a.coord,a.coord+k,axis[z].coord))
                duplicate = true;
        }
        if (duplicate) continue;
        int x = (z+1)%3, y = (z+2)%3;
        if (axis[x].dim > axis[y].dim) std::swap(x,y);
        Search search(axis,x,y,z,k,out);
        int n = search.run();
        if (n >= 0) return n;
    }
    return UNKNOWN;
}
} // namespace r38
