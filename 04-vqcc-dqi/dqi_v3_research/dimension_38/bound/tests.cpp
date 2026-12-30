// SPDX-License-Identifier: Apache-2.0
// Compile the production source directly for attribution to individual lemmas.
#include "bound.cpp"
#include <cassert>
#include <chrono>
#include <cinttypes>
#include <cstdio>

// Independent raw-coordinate matrix rank. No factor compression and the
// opposite pivot order from the certificate.
int raw_rank(const r38::Term* t, unsigned s, int a, int b) {
    uint64_t rows[64]{}, pivots[64]{};
    for (; s; s &= s - 1) {
        const auto& v = t[std::countr_zero(s)];
        for (auto mask = v.m[a]; mask; mask &= mask - 1)
            rows[std::countr_zero(mask)] ^= v.m[b];
    }
    int dim = 0;
    for (auto v : rows) while (v) {
        auto& p = pivots[std::bit_width(v) - 1];
        if (!p) { p = v; ++dim; break; }
        v ^= p;
    }
    return dim;
}

// Every case supplies its own feasible multiplicities. On a <=4-dimensional
// restriction in each mode, feed that exact witness to the tight-slice test.
int validate_slices(const r38::Term* t, int k) {
    using namespace r38;
    Mode m[3];
    for (int q = 0; q < 3; ++q) m[q].build(t, q, (1u << k) - 1);
    int checked = 0;
    for (int q = 0; q < 3; ++q) {
        int b = (q + 1) % 3, c = (q + 2) % 3;
        int n = 1 << (m[q].d < 4 ? m[q].d : 4);
        Bits word[16]{};
        int rank[16]{};
        for (int x = 1; x < n; ++x) {
            for (int j = 0; j < m[q].d; ++j)
                if (x >> j & 1) word[x] ^= m[q].row[j];
            rank[x] = raw_rank(t, word[x], b, c);
            ++checked;
        }
        Tight check(m[b], m[c], n, word, rank);
        for (int x = 1; x < n; ++x) {
            assert(rank[x] == check.rows[x].dim);
            check.excess[x] = std::popcount(word[x]) - rank[x];
            assert(check.excess[x] >= 0);
        }
        assert(check.possible(0));
    }
    return checked;
}

int main() {
    using namespace r38;
    Term t[14]{};
    assert(bound38(nullptr, 12) == UNKNOWN);
    assert(bound38(t, 9) == UNKNOWN && bound38(t, 15) == UNKNOWN);
    assert(bound38(t, 11) == UNKNOWN);

    int k = 0, index = 0;
    while (std::scanf("%d", &k) == 1) {
        assert(k >= 10 && k <= 14);
        for (int i = 0; i < k; ++i)
            for (auto& x : t[i].m) assert(std::scanf("%" SCNu64, &x) == 1 && x);
        auto start = std::chrono::steady_clock::now();
        int result = bound38(t, k);
        auto elapsed = std::chrono::steady_clock::now() - start;
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed);
        Proof p = certify(t, k);
        assert(result == (p == Proof::none ? UNKNOWN : PROVED));
        std::printf("%d %d %d %lld %d\n", index++, result, static_cast<int>(p),
                    static_cast<long long>(ns.count()), validate_slices(t, k));
    }
    assert(std::feof(stdin));
}
