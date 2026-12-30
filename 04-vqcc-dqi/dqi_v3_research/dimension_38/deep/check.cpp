// SPDX-License-Identifier: Apache-2.0
#include "../common/profile.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>

using r38::Term;
using U = uint64_t;
using Clock = std::chrono::steady_clock;
static int branch = 0;
namespace r38 { void recordDeepCut(int v) { branch = v; } }

static U state = 0xd93efea865400055ULL;
static U rnd() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

struct Linear {
    U row[64]{};
    int rank = 0;
    U reduce(U x) const {
        while (x && row[std::countr_zero(x)]) x ^= row[std::countr_zero(x)];
        return x;
    }
    bool insert(U x) {
        x = reduce(x);
        if (!x) return false;
        row[std::countr_zero(x)] = x;
        ++rank;
        return true;
    }
};

// Independent literal row computation in the original coordinates.
static int rank3(const Term *t, unsigned word, int z) {
    U m[64]{};
    for (; word; word &= word-1) {
        const auto &p = t[std::countr_zero(word)].m;
        for (U a = p[(z+1)%3]; a; a &= a-1)
            m[std::countr_zero(a)] ^= p[(z+2)%3];
    }
    U a = 0, b = 0;
    for (U u : m) if (u && u != a && u != b && u != (a^b)) {
        if (!a) a = u;
        else if (!b) b = u;
        else return 3;
    }
    return int(a != 0)+int(b != 0);
}

// A rank-d flattening in d+2 independent products has at most three
// nonzero quotient classes. Their internal differences and the zero
// class give at least d-1 independent elements of matrix rank <= 2.
static int small_span(const Term *t, int k, int z) {
    Linear rows, small;
    unsigned basis[14];
    int d = 0;
    for (int j = 0; j < 64; ++j) {
        unsigned v = 0;
        for (int i = 0; i < k; ++i) v |= unsigned((t[i].m[z] >> j)&1) << i;
        if (rows.insert(v)) basis[d++] = v;
    }
    unsigned word = 0;
    for (int i = 1; i < (1<<d); ++i) {
        word ^= basis[std::countr_zero(unsigned(i))];
        if (rank3(t,word,z) <= 2) small.insert(word);
    }
    return small.rank;
}

// Test whether there is ANY strict solution in an old paired-product
// span. Used only on small fixed adversarial cases, never in the solver.
static bool old_span(const Term *t, int k) {
    for (int z = 0; z < 3; ++z) {
        unsigned a[16384];
        int n = 0;
        for (int j = 1; j < (1<<k); ++j) {
            int rank = rank3(t,j,z);
            if (!rank) return true;
            if (rank == 1) a[n++] = j;
        }
        for (int f = 1; f < (1<<k); ++f) {
            U w = 0;
            for (int j = f; j; j &= j-1) w ^= t[std::countr_zero(unsigned(j))].m[z];
            if (w) continue;
            Linear possible;
            for (int j = 0; j < n; ++j)
                if ((std::popcount(a[j]&unsigned(f))&1) == 0) possible.insert(a[j]);
            if (possible.rank == k-1) return true;
        }
    }
    return false;
}

static int checked(const Term *a, int k, bool alias = false, double *timing = nullptr) {
    Term b[16]{};
    if (alias) std::copy_n(a,k,b);
    branch = 0;
    auto start = Clock::now();
    int n = r38::deep38(alias ? b : a,k,b);
    if (timing) *timing += std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    assert(n == r38::UNKNOWN || (n >= 0 && n < k));
    if (n >= 0) {
        assert(r38::same(a,k,b,n));
        for (int i = 0; i < n; ++i)
            assert(!(b[i].m[0]>>24) && !(b[i].m[1]>>24) && !(b[i].m[2]>>60));
    } else {
        for (int i = 0; i < k; ++i) for (int j = 0; j < 3; ++j)
            assert(b[i].m[j] == (alias ? a[i].m[j] : 0));
    }
    for (int i = k; i < 16; ++i) for (U x : b[i].m) assert(!x);
    return n;
}

static void lift(Term *t, int k) {
    int sh = int(rnd()%3);
    for (int i = 0; i < k; ++i)
        std::rotate(t[i].m,t[i].m+sh,t[i].m+3);
    for (int j = 0; j < 3; ++j) {
        U b[14];
        int bits = j == 2 ? 60 : 24;
        for (int i = 0; i < 14; ++i)
            b[i] = (1ULL<<i) | ((rnd() & ((1ULL<<bits)-1)) & ~16383ULL) | (1ULL<<(bits-1));
        for (int i = 0; i < k; ++i) {
            U u = t[i].m[j], x = 0;
            for (; u; u &= u-1) x ^= b[std::countr_zero(u)];
            t[i].m[j] = x;
        }
    }
}

static void random_input(Term *t, int k, int d) {
    for (int i = 0; i < k; ++i) for (U &v : t[i].m) v = 1 + rnd()%((1u<<d)-1);
}

static bool inflate(Term *t, int k) {
    int i = int(rnd()%(k-1)), j = int(rnd()%(k-1));
    for (int a = 0; a < 3; ++a) if (t[i].m[a] == t[j].m[a]) return false;
    t[k-1] = {{t[i].m[0],t[j].m[1],t[i].m[2]^t[j].m[2]}};
    t[i].m[1] ^= t[j].m[1];
    t[j].m[0] ^= t[i].m[0];
    return true;
}

static void flip(Term *t, int k) {
    int n = 0, a = -1, b = -1, y = -1, z = -1;
    for (int i = 0; i < k; ++i) for (int j = 0; j < k; ++j) if (i != j)
        for (int x = 0; x < 3; ++x) {
            int p = (x+1)%3, q = (x+2)%3;
            if (t[i].m[x] != t[j].m[x] || t[i].m[p] == t[j].m[p] ||
                t[i].m[q] == t[j].m[q]) continue;
            if (rnd()%(++n) == 0) { a = i; b = j; y = p; z = q; }
        }
    if (a >= 0) {
        t[a].m[y] ^= t[b].m[y];
        t[b].m[z] ^= t[a].m[z];
    }
}

struct Counts {
    int total = 0, broad = 0, solved[4]{}, wins = 0, wide = 0;
    double us = 0;
    int sample(Term *q, int k, bool alias = false) {
        r38::Profile p(q,k);
        if (p.dmax > k-4) return -3;
        ++total;
        broad += p.ab > 13;
        int n = checked(q,k,alias,&us);
        if (n >= 0) {
            ++solved[branch];
            ++wins;
            wide += p.ab > 13;
        }
        return n;
    }
    void report(const char *name) const {
        std::printf("%s valid=%d strict=%d broad=%d/%d dep=%d cuts=%d,%d,%d mean_us=%.2f\n",
            name,total,wins,wide,broad,solved[0],solved[1],solved[2],solved[3],us/std::max(total,1));
    }
};

static void mine() {
    bool found[4]{};
    Counts c;
    for (int i = 0; i < 2500; ++i) {
        Term t[14]{};
        int k = 10, d = 6;
        random_input(t,k,d);
        if (i%2 && inflate(t,k)) for (int j = 0; j < 8; ++j) flip(t,k);
        int n = c.sample(t,k);
        if (n < 0 || !branch || found[branch] || old_span(t,k)) continue;
        r38::Profile p(t,k);
        int e = small_span(t,k,p.z);
        if (e > p.dmax - 2 || p.dmax != 6) continue;
        std::printf("found cut=%d n=%d dims=%d,%d,%d small=%d seedindex=%d\n",branch,n,
            p.d[0],p.d[1],p.d[2],e,i);
        for (int j = 0; j < k; ++j)
            std::printf("{{%llu,%llu,%llu}},",t[j].m[0],t[j].m[1],t[j].m[2]);
        std::puts("");
        found[branch] = true;
        if (found[2] && found[3]) break;
    }
    c.report("mine");
}

static void sample_parents() {
    std::printf("parent_rng_start=%llu\n",state);
    FILE *f = std::fopen("../common/parents.txt","r");
    assert(f);
    Counts c;
    int step, fam, n, rows = 0;
    char tag[32];
    Term a[192];
    while (std::fscanf(f,"%31s %d %d %d",tag,&step,&fam,&n) == 4) {
        assert(n <= 192 && n >= 14);
        for (int i = 0; i < n; ++i) for (U &x : a[i].m) assert(std::fscanf(f,"%llu",&x) == 1);
        ++rows;
        int k = 10 + int(rnd()%5), s = int(rnd()%(n-k+1));
        Term b[14];
        std::copy_n(a+s,k,b);
        int result = c.sample(b,k);
        if (result >= 0 && branch) {
            r38::Profile p(b,k);
            std::printf("parent row=%d tag=%s step=%d fam=%d n=%d s=%d k=%d after=%d cut=%d d=%d ab=%d old_span=%d small=%d\n",
                rows,tag,step,fam,n,s,k,result,branch,p.dmax,p.ab,old_span(b,k),small_span(b,k,p.z));
        }
        if (result >= 0) {
            Term finalTerms[192];
            std::copy_n(a,s,finalTerms);
            assert(r38::deep38(b,k,finalTerms+s) == result);
            std::copy(a+s+k,a+n,finalTerms+s+result);
            assert(r38::same(a,n,finalTerms,n-k+result));
            if (rows == 2607) {
                assert(k == 13 && s == 15 && result == 12 && !old_span(b,k));
                std::printf("witness_2607=");
                for (int j = s; j < s+result; ++j) {
                    auto &m = finalTerms[j].m;
                    std::printf("%llu %llu %llu ",m[0],m[1],m[2]);
                }
                std::puts("");
            }
        }
    }
    std::fclose(f);
    std::printf("rows=%d ",rows);
    c.report("contiguous");
}

static void regress() {
    Term a[14] = {
        {{53,39,33}},{{18,40,34}},{{38,24,11}},{{18,61,33}},{{23,40,56}},
        {{39,53,44}},{{22,24,31}},{{50,4,35}},{{59,56,33}},{{54,2,8}},
        {{64,64,64}},{{128,128,128}},{{256,256,256}},{{512,452,448}}
    };
    Term b[10] = {
        {{30,13,2}},{{1,6,20}},{{27,25,17}},{{4,12,27}},{{8,31,20}},
        {{9,5,21}},{{31,2,3}},{{21,3,27}},{{1,16,30}},{{17,4,2}}
    };
    Term c[14] = {
        {{1,5,7}},{{16,31,26}},{{31,15,10}},{{3,15,26}},{{30,17,7}},
        {{22,18,27}},{{31,23,6}},{{22,27,3}},{{23,21,8}},{{12,8,29}},
        {{32,32,32}},{{64,64,64}},{{128,128,128}},{{224,224,224}}
    };
    for (Term *t : {a,b,c}) {
        int k = 10;
        auto p = r38::Profile(t,k);
        assert(!old_span(t,k));
        int e = small_span(t,k,p.z);
        int n = checked(t,k);
        assert(n == 9 && branch >= 2);
        if (t == a) assert(p.dmax == 6 && e == 4);
        if (t == b) assert(branch == 3);
        std::printf("regression k=%d d=%d small=%d n=%d cut=%d\n",k,p.dmax,e,n,branch);
        if (t == b) continue;
        assert(e <= p.dmax-2);
        k = 14;
        p = r38::Profile(t,k);
        e = small_span(t,k,p.z);
        if (t == a) assert(p.dmax == 10 && e == 8);
        assert(!old_span(t,k));
        assert(p.ab > 13 && e <= p.dmax-2);
        for (int i = 0; i < k; ++i) {
            int isolated = 0;
            for (int j = 0; j < 3; ++j) {
                Linear span;
                for (int l = 0; l < k; ++l) if (l != i) span.insert(t[l].m[j]);
                isolated += span.insert(t[i].m[j]);
            }
            assert(isolated < 2);
        }
        n = checked(t,k);
        assert(n == 13 && branch >= 2);
        std::printf("regression k=%d d=%d ab=%d small=%d n=%d cut=%d\n",k,p.dmax,p.ab,e,n,branch);
        for (int i = 0; i < 16; ++i) {
            Term q[14];
            std::copy_n(t,14,q);
            lift(q,14);
            assert(checked(q,14,i%2) == 13);
        }
    }
}

static void hostile() {
    Term t[14]{}, out[14]{};
    assert(r38::deep38(nullptr,14,out) == r38::UNKNOWN);
    assert(r38::deep38(t,14,nullptr) == r38::UNKNOWN);
    assert(r38::deep38(t,9,out) == r38::UNKNOWN);
    assert(r38::deep38(t,15,out) == r38::UNKNOWN);
    for (int k = 10; k <= 14; ++k) {
        for (int i = 0; i < k; ++i) t[i] = {{1ULL<<(23-i),1ULL<<(23-i),1ULL<<(59-i)}};
        assert(checked(t,k) == r38::UNKNOWN);
        for (int i = 0; i < k; ++i) t[i] = {{1ULL<<(23-i/2),1ULL<<(23-i/2),1ULL<<(59-i)}};
        r38::Profile p(t,k);
        assert(p.r[2] == k && p.dmax == (k+1)/2 && p.dmax <= k-4);
        assert(checked(t,k,true) == p.dmax);
        if (k%2 == 0) {
            for (int i = 1; i < k; i += 2) t[i] = t[i-1];
            assert(checked(t,k,true) == 0);
        }
    }
    Counts dense, hidden;
    for (int i = 0; i < 300; ++i) {
        int k = 10+i%5;
        random_input(t,k,3+i%3);
        lift(t,k);
        dense.sample(t,k,i%2);
        do { random_input(t,k,k-4); } while (!inflate(t,k));
        for (int j = 0; j < 7; ++j) flip(t,k);
        lift(t,k);
        hidden.sample(t,k,i%2);
    }
    dense.report("dense");
    hidden.report("planted+7flips");
}

int main(int argc, char **argv) {
    std::setvbuf(stdout,nullptr,_IONBF,0);
    if (argc > 1 && std::strcmp(argv[1],"--mine") == 0) {
        mine();
        return 0;
    }
    Counts random, planted;
    for (int i = 0; i < 240; ++i) {
        Term a[14];
        int k = 10 + i%5;
        random_input(a,k,k-4);
        lift(a,k);
        random.sample(a,k,i%2);
        do { random_input(a,k,k-4); } while (!inflate(a,k));
        lift(a,k);
        assert(planted.sample(a,k,i%2) >= 0);
    }
    random.report("random");
    planted.report("planted");
    sample_parents();
    regress();
    hostile();
}
