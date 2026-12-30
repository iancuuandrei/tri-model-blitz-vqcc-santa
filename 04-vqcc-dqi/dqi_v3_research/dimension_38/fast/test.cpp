// SPDX-License-Identifier: Apache-2.0
#include "../common/abi.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using r38::Term;
using U = std::uint64_t;
using V = unsigned;
using Clock = std::chrono::steady_clock;

void require(bool ok, const char* name, V id, int got, int expected) {
    if (!ok) {
        std::fprintf(stderr, "%s #%u got=%d expected=%d\n", name, id, got, expected);
        std::exit(1);
    }
}

// This oracle works directly in all 18 bits of a 2 x 3 x 3 tensor.
// Edges add a single nonzero rank-one tensor. BFS gives the exact rank.
V atom(V x, V y, V z) {
    V a = 0;
    for (V i = 0; i < 2; ++i) for (V j = 0; j < 3; ++j)
        if ((x >> i) & (y >> j) & 1u) a |= z << (9 * i + 3 * j);
    return a;
}
int flatten(V t) {
    V rows[3][3]{};
    for (V i = 0; i < 2; ++i) for (V j = 0; j < 3; ++j) for (V l = 0; l < 3; ++l) {
        if ((t >> (9*i + 3*j + l)) & 1u) {
            rows[0][i] |= 1u << (3*j + l);
            rows[1][j] |= 1u << (3*i + l);
            rows[2][l] |= 1u << (3*i + j);
        }
    }
    int d = 0;
    for (auto& a : rows) {
        int n = 0;
        for (int i = 0; i < 3; ++i) if (a[i]) {
            ++n;
            for (int j = i + 1; j < 3; ++j) a[j] = std::min(a[j], a[j] ^ a[i]);
        }
        d = std::max(d, n);
    }
    return d;
}

void scramble(Term* v, int k, int order);
void check(Term* v, int k, int expected, const char* test, bool alias);

void exhaustive() {
    constexpr V count = 1u << 18;
    std::vector<V> moves, queue{0};
    std::vector<int> rank(count, -1);
    for (V x = 1; x < 4; ++x) for (V y = 1; y < 8; ++y)
        for (V z = 1; z < 8; ++z) moves.push_back(atom(x, y, z));
    rank[0] = 0;
    for (V head = 0; head < queue.size(); ++head) {
        V t = queue[head];
        for (V v : moves) if (rank[t ^ v] == -1) {
            rank[t ^ v] = rank[t] + 1;
            queue.push_back(t ^ v);
        }
    }
    require(queue.size() == count, "BFS", 0, int(queue.size()), count);
    int valid = 0, proved = 0, tight = 0, extra = 0, other = 0, padded = 0;
    for (V t = 1; t < count; ++t) {
        Term in[6], out[6];
        int k = 0;
        for (V i = 0; i < 6; ++i) {
            V z = (t >> (3*i)) & 7;
            if (z) in[k++] = {{1u << (i/3), 1u << (i%3), z}};
        }
        int d = flatten(t);
        int r = r38::fast38(in, k, out);
        if (d >= k - 2) {
            ++valid;
            int expected = rank[t] == k ? r38::PROVED : rank[t];
            require(r == expected, "rank", t, r, expected);
            if (r == r38::PROVED) ++proved;
            else if (r == d) ++tight;
            else ++extra;
            if (k >= 3 && t % 113 == 0) {
                // Add independent diagonal terms, then obscure the resulting
                // direct sum by dense embeddings and a noncontiguous ordering.
                Term full[14];
                int n = 10 + padded % 5;
                std::copy_n(in, k, full);
                for (int j = k; j < n; ++j) {
                    U e = 1u << (3 + j - k);
                    full[j] = {{e, e, e}};
                }
                scramble(full, n, padded);
                check(full, n, expected < 0 ? expected : expected + n - k,
                      "embedded_BFS", padded % 3 == 0);
                ++padded;
            }
        } else {
            ++other;
            if (r == r38::PROVED) require(rank[t] == k, "outside", t, rank[t], k);
            else if (r != r38::UNKNOWN) require(r >= rank[t] && r < k, "outside", t, r, k);
        }
        if (r >= 0) {
            V reconstructed = 0;
            for (int i = 0; i < r; ++i) {
                auto p = out[i].m;
                require(p[0] && p[0] < 4 && p[1] && p[1] < 8 && p[2] && p[2] < 8,
                        "mask", t, i, r);
                reconstructed ^= atom(V(p[0]), V(p[1]), V(p[2]));
            }
            require(t == reconstructed, "witness", t, reconstructed, t);
        }
    }
    require(proved && tight && extra, "branches", 0, extra, 1);
    std::printf("BFS tensors=%u nonzero_in_scope=%d PROVED=%d rank_d=%d rank_d_plus_1=%d outside=%d\n",
                count, valid, proved, tight, extra, other);
    std::printf("embedded_BFS k=10..14 cases=%d\n", padded);
}

U random_word() {
    static U state = 0x385DEEDu;
    state ^= state << 13;
    state ^= state >> 7;
    return state ^= state << 17;
}

// Random invertible triangular embeddings put pivots at the high bits
// (23,23,59). Shuffle both term order and tensor axes before each test.
void scramble(Term* v, int k, int order) {
    static constexpr int perm[][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    U basis[3][14];
    for (int a = 0; a < 3; ++a) for (int i = 0; i < 14; ++i) {
        U top = U(1) << ((a == 2 ? 59 : 23) - i);
        basis[a][i] = top | (random_word() & (top - 1));
    }
    for (int i = 0; i < k; ++i) {
        Term t = v[i];
        for (int a = 0; a < 3; ++a) {
            U w = 0;
            for (U m = t.m[perm[order % 6][a]]; m; m &= m - 1)
                w ^= basis[a][std::countr_zero(m)];
            v[i].m[a] = w;
        }
    }
    for (int i = k - 1; i > 0; --i) std::swap(v[i], v[random_word() % (i + 1)]);
}

U value(const Term* v, int n, int i, int j) {
    U x = 0;
    for (int a = 0; a < n; ++a)
        if ((v[a].m[0] >> i) & (v[a].m[1] >> j) & 1u) x ^= v[a].m[2];
    return x;
}

int checked = 0, negatives = 0;
void check(Term* v, int k, int expected, const char* test, bool alias) {
    Term copy[14], buf[15];
    std::copy_n(v, k, copy);
    for (auto& t : buf) t = {{991, 992, 993}};
    Term* dst = alias ? copy : buf;
    int r = r38::fast38(copy, k, dst);
    ++checked;
    require(r == expected, test, checked, r, expected);
    if (!alias) for (int i = std::max(0, r); i < 15; ++i)
        for (int j = 0; j < 3; ++j)
            require(buf[i].m[j] == U(991 + j), "guard", checked, i, r);
    if (r < 0) { negatives += r == r38::PROVED; return; }
    for (int i = 0; i < r; ++i) for (int a = 0; a < 3; ++a)
        require(dst[i].m[a] && (dst[i].m[a] >> (a == 2 ? 60 : 24)) == 0,
                "width", checked, i, r);
    for (int i = 0; i < 24; ++i) for (int j = 0; j < 24; ++j)
        require(value(v, k, i, j) == value(dst, r, i, j), "table", checked, i, j);
}

// A simplex of length l has no rank-one nonzero slices. Its slices
// are the even subsets of the l diagonal products (including J).
void simplex(Term* v, int start, int l) {
    for (int i = 0; i < l; ++i) {
        U e = i + 1 == l ? ((U(1) << (l - 1)) - 1) << start : U(1) << (start + i);
        v[i] = {{e, e, e}};
    }
}

void wide() {
    int start = checked, before = negatives;
    for (int k = 10; k <= 14; ++k) for (int rep = 0; rep < 36; ++rep) {
        Term v[14];
        auto run = [&](int expected, const char* name) {
            scramble(v, k, rep);
            check(v, k, expected, name, rep % 5 == 0);
        };
        auto diagonal = [&](int len) {
            for (int i = 0; i < len; ++i) {
                U e = 1u << i;
                v[i] = {{e, e, e}};
            }
        };
        diagonal(k);
        run(r38::PROVED, "independent");
        simplex(v, 0, k);
        run(r38::PROVED, "deficit_one");
        int a = k/2;
        simplex(v, 0, a);
        simplex(v + a, a - 1, k - a);
        run(r38::PROVED, "two_incompatible_anchors");
        simplex(v, 0, k - 1);
        v[k-1] = v[0];
        v[0].m[1] ^= 2; v[k-1].m[1] = 2;
        run(k - 1, "full_gap_one_anchor");
        for (int extra = 1; extra <= 2; ++extra) {
            int d = k - extra;
            simplex(v, 0, d);
            for (int j = 0; j < d; ++j) v[j].m[2] = 1u << j;
            for (int j = 0; j < extra; ++j) {
                v[d+j] = v[j];
                v[d+j].m[1] = 1u << (j+2);
                v[j].m[1] ^= v[d+j].m[1];
            }
            run(d, "rank_one_basis");
        }
        diagonal(k - 2);
        v[k - 2] = v[k - 1] = {{1u << (k-2), 1u << (k-2), 1u << (k-2)}};
        run(k - 2, "cancellation");
        diagonal(k);
        v[k-1].m[0] = v[k-1].m[1] = 1;
        v[k-2].m[0] = v[k-2].m[1] = 2;
        run(k - 2, "misleading_factor_rank");
        simplex(v, 0, k - 2);
        v[k-1] = {{1u << (k-3), 1u << (k-3), 1}};
        v[k-2] = v[k-1]; v[k-2].m[2] = 2;
        run(k - 1, "peel_two_axes");
    }
    std::printf("wide k=10..14 cases=%d PROVED=%d verified_witnesses=%d\n",
                checked - start, negatives - before, (checked - start) - (negatives - before));
}

// A 2 x 2 pencil spanned by I and [[0,1],[1,1]] has three rank-two
// nonzero slices. Its four elementary products compress to three.
// With two pencils there are only three possible first factors for
// partners of an anchor, fewer than the five distinct ones needed.
void dense_slices() {
    int start = checked;
    for (int copies : {1, 2}) for (int rep = 0; rep < 12; ++rep) {
        Term v[14];
        int n = 0;
        for (int c = 0; c < copies; ++c) {
            U e = 1u << (2*c), f = e << 1;
            if (copies == 1) {
                v[n++] = {{1, e, e}};
                v[n++] = {{1, f, f}};
                v[n++] = {{2, e, f}};
                v[n++] = {{2, f, e ^ f}};
            } else {
                v[n++] = {{1, e, e ^ f}};
                v[n++] = {{2, f, e}};
                v[n++] = {{3, e ^ f, f}};
            }
        }
        // Complete the remaining eight or ten dimensions by full columns.
        int z = 2*copies;
        for (int col = 2*copies; n < 14; ++col)
            for (int i = 0; i < 2; ++i)
                v[n++] = {{1u << i, 1u << col, 1u << z++}};
        scramble(v, 14, rep);
        check(v, 14, copies == 1 ? 13 : r38::PROVED, "pencil", rep % 2);
    }
    std::printf("dense_slices cases=%d rank_two_per_positive=4002 rank_two_per_negative=4050\n",
                checked - start);
}

void edge() {
    Term v[14]{}, out[14];
    check(v, 10, 0, "zero", false);
    check(v, 10, 0, "zero_alias", true);
    for (auto& t : v) t = {{1,1,1}};
    check(v, 14, r38::UNKNOWN, "outside", false);
    require(r38::fast38(v, 15, out) == r38::UNKNOWN, "too_big", 0, 0, 0);
    require(r38::fast38(nullptr, 14, out) == r38::UNKNOWN, "null_in", 0, 0, 0);
    require(r38::fast38(v, 14, nullptr) == r38::UNKNOWN, "null_out", 0, 0, 0);
    std::puts("API zero=2 unsupported=2 null=2");
}

// Each opposite product has a distinct highest cell in a 7 x 7 grid.
// The third factor rank is therefore the true maximum flattening rank.
void timing() {
    for (int d : {14, 13, 12}) {
        constexpr int count = 512;
        int proved = 0;
        Clock::duration elapsed{};
        for (int rep = 0; rep < count; ++rep) {
            Term v[14], out[14];
            for (int i = 0; i < 14; ++i) {
                U x = 1u << (i % 7), y = 1u << ((i + i/7) % 7);
                v[i] = {{x | (random_word() & (x - 1)), y | (random_word() & (y - 1)),
                         i < d ? (1u << i) : 1 + random_word() % ((1u << d) - 1)}};
            }
            scramble(v, 14, rep);
            auto t0 = Clock::now();
            int r = r38::fast38(v, 14, out);
            elapsed += Clock::now() - t0;
            if (r == r38::PROVED) { ++proved; continue; }
            require(r >= d && r < 14, "synthetic", rep, r, d);
            for (int i = 0; i < 24; ++i) for (int j = 0; j < 24; ++j)
                require(value(v, 14, i, j) == value(out, r, i, j), "synthetic_table", rep, i, j);
        }
        std::printf("synthetic k=14 d=%d cases=%d PROVED=%d witnesses=%d mean_us=%.3f\n",
                    d, count, proved, count - proved,
                    std::chrono::duration<double, std::micro>(elapsed).count() / count);
    }
}
}  // namespace

int main() {
    auto start = Clock::now();
    exhaustive();
    wide();
    dense_slices();
    edge();
    timing();
    std::printf("PASS runtime_ms=%.3f\n",
                std::chrono::duration<double, std::milli>(Clock::now() - start).count());
}
