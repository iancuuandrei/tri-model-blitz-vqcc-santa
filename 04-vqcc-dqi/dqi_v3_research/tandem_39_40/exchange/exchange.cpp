// SPDX-License-Identifier: Apache-2.0
// Isolated exchange of binary rank-one products in a quotient of the old span.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using U = unsigned;
using M = __uint128_t;
using List = std::vector<U>;
static inline int pop(U x) { return std::popcount(x); }
static inline int bit(U x) { assert(x); return std::countr_zero(x); }
static inline int first(M x) {
    auto lo=uint64_t(x);
    return lo ? std::countr_zero(lo) : 64+std::countr_zero(uint64_t(x>>64));
}
constexpr int K=18, D=12;
struct Term { U a[3]{}; };
struct Axis {
    U coord[1<<D]{}, value[1<<D]{};
    int n=1;
    void add(U u) {
        if (coord[u]) return;
        for(int i=0;i<n;++i) {
            value[n+i]=value[i]^u;
            coord[value[n+i]]=n+i;
        }
        n*=2;
    }
};
static inline M outer(U x,U y, int width) {
    M r=0;
    for(;x;x&=x-1) r |= M(y)<<(bit(x)*width);
    return r;
}
struct Reduced {
    M q=0;
    U coeff=0;
    void plus(const Reduced& z) {q^=z.q; coeff^=z.coeff;}
};
struct Atom {
    M q;
    U coeff, pair, next, cap;
};
static inline bool separate(U a,U b) {
    return (a>>D)!=(b>>D) && ((a^b)&4095u);
}
// Exact 128-bit quotient keys. Hash collisions compare both halves.
struct Catalog {
    std::vector<Atom> atoms;
    List table, active, reps, extras;
    U mask=0;
    U locate(M q) const {
        uint64_t x=uint64_t(q)*0xc2b2ae3d27d4eb4full+uint64_t(q>>64)*0x9e3779b97f4a7c15ull;
        U i=U(x>>32)&mask;
        while(table[i] && atoms[table[i]].q!=q) i=(i+1)&mask;
        return i;
    }
    U find(M q) const {return table[locate(q)];}
    int maximum(U cur,U* picked,int np) const {
        int best=np;
        for(U j=cur;j;j=atoms[j].next) {
            bool ok=true;
            for(int i=0;i<np;++i) if(!separate(atoms[j].pair,picked[i])) {ok=false;break;}
            if(!ok) continue;
            assert(np<32);
            picked[np]=atoms[j].pair;
            best=std::max(best,maximum(atoms[j].next,picked,np+1));
        }
        return best;
    }
    void build(const Axis& x, const Axis& y, const Term* t, int k,int l,int r) {
        int width=bit(y.n);
        assert(bit(x.n)*width<=128);
        Reduced piv[128]{};
        for(int i=0;i<k;++i) {
            Reduced u{outer(x.coord[t[i].a[l]],y.coord[t[i].a[r]],width),1u<<i};
            while(u.q && piv[first(u.q)].q) u.plus(piv[first(u.q)]);
            assert(u.q);
            piv[first(u.q)]=u;
        }
        Reduced base[D][D]{};
        for(int a=0;a<bit(x.n);++a) for(int b=0;b<width;++b) {
            auto& v=base[a][b];
            v.q=M(1)<<(a*width+b);
            for(int j=0;j<bit(x.n)*width;++j)
                if(((v.q>>j)&1) && piv[j].q) v.plus(piv[j]);
        }
        unsigned N=x.n*y.n;
        assert(N<=1u<<21);
        atoms.reserve(N); atoms.push_back({});
        table.resize(2*N); mask=2*N-1;
        Reduced buf[1<<D]{};
        for(int a=1;a<x.n;++a) {
            Reduced col[D]{};
            for(int j=0;j<width;++j) for(U v=a;v;v&=v-1) col[j].plus(base[bit(v)][j]);
            for(int b=1;b<y.n;++b) {
                auto& w=buf[b];
                w=buf[b&(b-1)]; w.plus(col[bit(b)]);
                if(!w.q && pop(w.coeff)==1) continue; // implicit old unit
                U pos=locate(w.q), id=U(atoms.size());
                atoms.push_back({w.q,w.coeff,U(a<<D|b),table[pos],0});
                if(!w.q) extras.push_back(id);
                else table[pos]=id;
            }
        }
        for(U idx:table) if(idx) {
            reps.push_back(idx);
            U picked[32]{};
            U cap=atoms[idx].next ? maximum(idx,picked,0) : 1;
            atoms[idx].cap=cap;
            if(cap>=2) active.push_back(idx);
        }
        std::sort(active.begin(),active.end());
    }
};
struct Space {
    U piv[K+4]{};
    uint64_t repr[K+4]{};
    int rank=0;
    uint64_t indep=0;
    void insert(U v,int j) {
        uint64_t r=1ull<<j;
        while(v && piv[bit(v)]) {
            r^=repr[bit(v)];v^=piv[bit(v)];
        }
        if(!v) return;
        ++rank; indep|=1ull<<j;
        repr[bit(v)]=r; piv[bit(v)]=v;
    }
    bool solve(U v,uint64_t& r) const {
        r=0;
        while(v) {
            if(!piv[bit(v)]) return false;
            r^=repr[bit(v)];v^=piv[bit(v)];
        }
        return true;
    }
};
struct Stats {
    uint64_t raw=0, unique=0, capacity=0, support=0, tested=0, feasible=0, nodes=0, combos=0;
    uint64_t joined=0, extra=0;
};
struct Search {
    int rid,z,x,y,k,h=0;
    Term old[K]{};
    Axis X,Y;
    Catalog lib;
    U Z[D]{}, all=0;
    int least[5]{};
    List candidates[5];
    std::vector<unsigned char> min_in;
    std::vector<unsigned char> nullity;
    bool won=false;
    Stats stat;
    void prepare() {
        x=(z+1)%3; y=(z+2)%3;
        for(int i=0;i<k;++i) {
            for(U c:old[i].a) assert(c&&c<4096);
            X.add(old[i].a[x]); Y.add(old[i].a[y]);
            for(U v=old[i].a[z];v;v&=v-1) Z[bit(v)]|=1u<<i;
        }
        lib.build(X,Y,old,k,x,y);
        all=(1u<<k)-1;
        nullity.resize(1u<<k);
        std::fill(least,least+5,k+1);
        for(U B=1;B<=all;++B) {
            U piv[D]{};
            int n=0;
            for(U u=B;u;u&=u-1) {
                U a=old[bit(u)].a[z];
                while(a && piv[bit(a)]) a^=piv[bit(a)];
                if(a) piv[bit(a)]=a; else ++n;
            }
            nullity[B]=static_cast<unsigned char>(n);
            bool ok=n>0;
            for(U u=B;ok && u;u&=u-1) if(nullity[B^(u&-u)]==n) ok=false;
            if(ok) {
                for(int j=1;j<=4 && j<n;++j) {
                    least[j]=std::min(least[j],pop(B));
                    candidates[j].push_back(B);
                }
            }
        }
    }
    static int rank(U* words,int n) {
        U piv[32]{};
        int r=0;
        for(int i=0;i<n;++i) {
            U u=words[i];
            while(u && piv[bit(u)]) u^=piv[bit(u)];
            if(u) {piv[bit(u)]=u;++r;}
        }
        return r;
    }
    int dim(U B,int j) const {
        U list[K];int n=0;
        for(;B;B&=B-1) list[n++]=old[bit(B)].a[j];
        return rank(list,n);
    }
    U block=0, leftkill=0, small=0, smallkill=0;
    bool block_bound(U B) const {
        for(int i=0;i<3;++i) {
            if(dim(B,i)!=4) return false;
            U row[D]{};
            for(U b=B;b;b&=b-1) for(U v=old[bit(b)].a[i];v;v&=v-1)
                row[bit(v)]|=b&-b;
            U basis[K]{};
            for(U v:row) {
                while(v && basis[bit(v)]) v^=basis[bit(v)];
                if(v) basis[bit(v)]=v;
            }
            U span[16]{};int n=1;
            for(U v:basis) if(v) {
                for(int j=0;j<n;++j) span[n+j]=span[j]^v;
                n*=2;
            }
            assert(n==16);
            int sum=0,sq=0;
            for(int j=1;j<n;++j) {
                U rows[D]{};
                for(U q=span[j];q;q&=q-1) {
                    auto& t=old[bit(q)];
                    for(U v=t.a[(i+1)%3];v;v&=v-1) rows[bit(v)]^=t.a[(i+2)%3];
                }
                int r=rank(rows,D);
                sum+=r; sq+=r*r;
            }
            if(pop(B)==9 && sum!=60) return false;
            if(pop(B)==8) {
                int gap=56-sum;
                if(gap>=0 && sq+gap*(8+gap)>=224) return false;
            }
        }
        return true;
    }
    // Project the exterior products to zero while preserving all block vectors
    // on both sides. A nonsingular binary 4x4x4 block requires >=9 products.
    void isolate() {
        for(U b:candidates[3]) if((pop(b)==9||pop(b)==8) && block_bound(b)) {
            U F=all^b;
            for(U v=F;;v=(v-1)&F) {
                if(dim(b|v,x)==4+dim(v,x) && dim(b|(F^v),y)==4+dim(F^v,y)) {
                    if(pop(b)==9) { block=b;leftkill=v; }
                    else { small=b;smallkill=v; }
                    break;
                }
                if(!v) break;
            }
        }
        for(int j=1;j<=4;++j) {
            auto& L=candidates[j];
            L.erase(std::remove_if(L.begin(),L.end(),[&](U B){return !(B&~block) || !(B&~small);}),L.end());
            least[j]=k+1;
            for(U B:L) least[j]=std::min(least[j],pop(B));
            std::sort(L.begin(),L.end(),[](U a,U b){return pop(a)<pop(b);});
        }
    }
    void start(int depth) {
        h=depth;
        assert(lib.extras.empty());
        min_in.assign(1u<<k,static_cast<unsigned char>(k+1));
        for(U B:candidates[h]) min_in[B]=static_cast<unsigned char>(pop(B));
        for(U i=1;i<=all;i*=2) for(U base=0;base<=all;base+=2*i)
            for(U j=base;j<base+i;++j) min_in[j+i]=std::min(min_in[j+i],min_in[j]);
    }
    struct Flat {
        U w[32]{};
        int n=0;
        void add(U u) {
            while(u && w[bit(u)]) u^=w[bit(u)];
            if(u) {w[bit(u)]=u;++n;}
        }
    };
    // A flat spanned by multi-product classes has r=1 or 2 here.
    // The remaining classes in the 3-space have capacity at most one.
    // New atoms outside the flat must cover both the target rank deficit
    // and 3-r independent quotient dimensions, plus any capacity shortfall.
    int required(const U* heads,int r) const {
        int c=0;
        for(int i=1;i<(1<<r);++i) c+=cap(heads[i]);
        int outside=8-(1<<r);
        if(c+outside+1<least[3]) return 99;
        U cols[32]{}; int n=0;
        for(int i=1;i<(1<<r);++i) for(U j=heads[i];j;j=lib.atoms[j].next) {
            assert(n<32);
            cols[n++]=lib.atoms[j].coeff|(U(i)<<k);
        }
        int best=99;
        for(U B:candidates[3]) {
            int need=pop(B)-1-c;
            if(need>outside || need>=best) break;
            Flat f;
            for(int i=0;i<n;++i) f.add(cols[i]&(B|~all));
            int prev=f.n;
            for(U v:Z) f.add(v&B);
            int def=f.n-prev+3-r;
            if(def<=outside) best=std::min(best,std::max(def,need));
        }
        return best;
    }
    struct Pair {U lo,hi;};
    using Pairs=std::vector<Pair>;
    Pairs pairs(M t) {
        Pairs out;
        ++stat.extra;
        for(U b:lib.reps) if(cap(b)==1) {
            ++stat.combos;
            U c=lib.find(key(b)^t);
            if(c>b && cap(c)==1) out.push_back({b,c});
        }
        stat.joined+=out.size();
        return out;
    }
    struct Plane {U a,b,c;int need;};
    uint64_t rank1=0, rank2=0, rank1ok=0, rank2ok=0;
    void finish_plane(Plane T, const Pairs& p, int t) {
        for(auto pair:p) {
            U d=pair.lo;
            if(d==T.c || pair.hi==T.c) continue;
            U heads[]={0u,T.a,T.b,T.c,d,0u,0u,0u};
            heads[4+t]=pair.hi;
            for(int j=1;j<=3;++j) if(j!=t) {
                M q=j==3 ? key(T.a)^key(T.b) : key(heads[j]);
                heads[4+j]=lib.find(key(d)^q);
            }
            if(cap(heads[5])>1 || cap(heads[6])>1 || cap(heads[7])>1) continue;
            int n=1+(heads[5]!=0)+(heads[6]!=0)+(heads[7]!=0);
            if(n<T.need) continue;
            // >=3 occupied in a coset of four guarantees a pair at t=1.
            // If all four are present, keep the smaller of the two pairs.
            if(t!=1 && n>=3) continue;
            if(n==4 && std::min(heads[6],heads[7])<d) continue;
            ++stat.raw;
            evaluate(heads);
            if(won) return;
        }
    }
    void finish_line(U a, const Pairs& full,int need) {
        // With >=5 occupied outer labels two complete pairs must exist.
        // Each such pair with a itself is a plane whose own deficit must fit.
        Pairs ps;
        for(auto p:full) {
            U heads[]={0u,a,p.lo,p.hi};
            if(required(heads,2)<=4) ps.push_back(p);
        }
        for(auto p:ps) for(auto q:ps) if(p.lo<q.lo) {
            U f=lib.find(key(p.lo)^key(q.lo));
            U g=lib.find(key(p.hi)^key(q.lo));
            if(cap(f)>1 || cap(g)>1 || 4+(f!=0)+(g!=0)<need) continue;
            if(f && g && std::min(f,g)<q.lo) continue;
            U heads[]={0u,a,p.lo,p.hi,q.lo,q.hi,f,g};
            ++stat.raw;
            evaluate(heads);
            if(won) return;
        }
    }
    void sparse() {
        start(3);
        assert(least[3]>=9); // zero multi-product classes cannot reach |B|-1
        if(candidates[3].empty()) return;
        List A=lib.active;
        std::sort(A.begin(),A.end(),[&](U a,U b){
            return cap(a)!=cap(b)?cap(a)>cap(b):a<b;
        });
        for(U a:A) {
            U line[]={0,a};
            ++rank1;
            int need=required(line,1);
            assert(need>=5);
            if(need<=6) ++rank1ok;
            std::vector<Plane> planes;
            for(U b:A) if(cap(a)>cap(b) || (cap(a)==cap(b)&&a<b)) {
                U c=lib.find(key(a)^key(b));
                if(cap(c)>cap(b) || (cap(c)==cap(b)&&c<b)) continue;
                U T[]={0,a,b,c};
                ++rank2;
                int req=required(T,2);
                assert(req>=2);
                if(req<=4) {
                    ++rank2ok;
                    planes.push_back({a,b,c,req});
                }
            }
            if(need>6 && planes.empty()) continue;
            Pairs p=pairs(key(a));
            if(need<=6) finish_line(a,p,need);
            if(won) return;
            for(auto T:planes) {
                finish_plane(T,p,1);
                if(won) return;
                if(T.need==2) {
                    finish_plane(T,pairs(key(T.b)),2);
                    if(won) return;
                    finish_plane(T,pairs(key(T.a)^key(T.b)),3);
                    if(won) return;
                }
            }
        }
    }
    int num=0;
    U id[64]{}, col[64]{};
    void emit(const Space& s, U B) {
        U outputs[64]{}, rem[K]{};
        for(int i=0;i<k;++i) rem[i]=old[i].a[z];
        for(int j=0;j<D;++j) {
            uint64_t r;
            bool ok=s.solve(Z[j]&B,r);
            assert(ok);
            for(;r;r&=r-1) outputs[std::countr_zero(r)]^=1u<<j;
        }
        std::vector<Term> res;
        for(int j=0;j<num;++j) if(outputs[j]) {
            auto& p=lib.atoms[id[j]];
            Term t;
            t.a[x]=X.value[p.pair>>D]; t.a[y]=Y.value[p.pair&4095]; t.a[z]=outputs[j];
            res.push_back(t);
            for(U u=p.coeff;u;u&=u-1) rem[bit(u)]^=outputs[j];
        }
        for(int i=0;i<k;++i) if(rem[i]) {
            assert(!(B>>i&1));
            Term t=old[i]; t.a[z]=rem[i]; res.push_back(t);
        }
        assert(int(res.size())<k);
        std::printf("W %d",rid);
        for(const auto& t:res) std::printf(" %u %u %u",t.a[0],t.a[1],t.a[2]);
        std::puts("");won=true;
    }
    // A solution eliminating B needs at most |B|-1 dictionary atoms and cannot
    // span a deleted unit modulo the retained old units. Branch on a basis
    // for such a forbidden unit, or on an over-budget independent subset.
    void dfs(U B, uint64_t live, uint64_t forced, bool root) {
        ++stat.nodes;
        Space s;
        const int goal=pop(B)-1;
        if(std::popcount(forced)>goal) return;
        for(uint64_t u=live;u;u&=u-1) {
            int j=std::countr_zero(u);
            s.insert(col[j]&(B|~all),j);
        }
        uint64_t r;
        for(U v:Z) if(!s.solve(v&B,r)) return;
        if(root) ++stat.feasible;
        if(s.rank<=goal) {emit(s,B);return;}
        uint64_t block=s.indep&~forced;
        for(U v=B;v;v&=v-1) if(s.solve(v&-v,r)) {
            if(std::popcount(r&~forced)<std::popcount(block)) block=r&~forced;
        }
        for(;block && !won;block&=block-1) {
            uint64_t j=block&-block;
            dfs(B,live^j,forced,false);
            forced|=j;
        }
    }
    void evaluate(const U* heads) {
        ++stat.unique;
        int cap=int(lib.extras.size());
        for(int i=1;i<(1<<h);++i) cap+=lib.atoms[heads[i]].cap;
        if(cap+1<least[h]) return;
        ++stat.capacity;
        U C=0, piv[4]{}, lift[4]{};
        num=0;
        auto put=[&](U j,U label) {
            assert(num<63);
            U coeff=lib.atoms[j].coeff;
            id[num]=j;col[num++]=coeff|(label<<k);
            while(label && piv[bit(label)]) {
                coeff^=lift[bit(label)];
                label^=piv[bit(label)];
            }
            if(label) {piv[bit(label)]=label;lift[bit(label)]=coeff;}
            else C|=coeff;
        };
        for(U j:lib.extras) put(j,0);
        for(int i=1;i<(1<<h);++i)
            for(U j=heads[i];j;j=lib.atoms[j].next) put(j,i);
        if(min_in[C]>cap+1 || min_in[C]>k) return;
        ++stat.support;
        for(U b:candidates[h]) {
            if(pop(b)>cap+1) break;
            if(b&~C) continue;
            ++stat.tested;
            dfs(b,(1ull<<num)-1,0,true);
            if(won) return;
        }
    }
    M key(U id) const {return lib.atoms[id].q;}
    int cap(U id) const {return int(lib.atoms[id].cap);}
    void one() {
        start(1);
        assert(least[1]>=3);
        for(U a:lib.active) {
            ++stat.raw;
            U heads[]={0,a};
            evaluate(heads);
            if(won) return;
        }
    }
    void two() {
        start(2);
        assert(least[2]>4);
        auto& A=lib.active;
        for(U a:A) {
            if(won) return;
            for(U b:A) if(a<b) {
                ++stat.raw;
                U c=lib.find(key(a)^key(b));
                if(cap(c)>1 && c<b) continue;
                U heads[4]={0,a,b,c};
                evaluate(heads);
                if(won) return;
            }
            if(cap(a)+2+int(lib.extras.size())+1<least[h]) continue;
            ++stat.extra;
            for(U b:lib.reps) if(cap(b)==1) {
                ++stat.combos;
                U c=lib.find(key(a)^key(b));
                if(c>b && cap(c)==1) {
                    ++stat.joined;
                    U heads[4]={0,a,b,c}; evaluate(heads);
                    if(won) return;
                }
            }
        }
    }
    void three() {
        start(3);
        if(candidates[3].empty()) return;
        auto& A=lib.active;
        for(U a:A) for(U b:A) if(b>a) {
            U c=lib.find(key(a)^key(b));
            if(cap(c)>1 && c<b) continue;
            for(U d:A) if(d>b && d!=c) {
                ++stat.raw;
                U e=lib.find(key(a)^key(d)), f=lib.find(key(b)^key(d));
                U g=lib.find(key(a)^key(b)^key(d));
                if((cap(e)>1&&e<d)||(cap(f)>1&&f<d)||(cap(g)>1&&g<d)) continue;
                U heads[8]={0,a,b,c,d,e,f,g};
                evaluate(heads);
                if(won) return;
            }
        }
    }
    void report() const {
        auto& s=stat;
        int hist[10]{};
        for(U id:lib.active) ++hist[std::min(9,cap(id))];
        std::printf("row=%d z=%d k=%d xdim=%d ydim=%d zdim=%d extra_atoms=%zu"
            " classes=%zu multi=%zu m2=%d m3=%d m4=%d m5=%d m6=%d"
            " b2=%d b3=%d b4=%d supports2=%zu supports3=%zu"
            " block=%u kill=%u small=%u smallkill=%u h=%d raw=%llu unique=%llu capacity=%llu support=%llu tested=%llu feasible=%llu"
            " nodes=%llu scans=%llu joins=%llu seeds=%llu r1=%llu r2=%llu r1ok=%llu r2ok=%llu won=%d\n",
            rid,z,k,bit(X.n),bit(Y.n),k-nullity[all],lib.extras.size(),lib.reps.size(),
            lib.active.size(),hist[2],hist[3],hist[4],hist[5],hist[6],least[2],least[3],least[4],
            candidates[2].size(),candidates[3].size(),block,leftkill,small,smallkill,h,s.raw,s.unique,s.capacity,s.support,
            s.tested,s.feasible,s.nodes,s.combos,s.joined,s.extra,rank1,rank2,rank1ok,rank2ok,int(won));
        std::fflush(stdout);
    }
};
int main(int argc,char** argv) {
    assert(argc==2);
    for(;;) {
        Search s;
        if(std::scanf("%d%d%d",&s.rid,&s.z,&s.k)!=3) break;
        assert(s.k<=K);
        for(int i=0;i<s.k;++i) for(U& v:s.old[i].a) assert(std::scanf("%u",&v)==1);
        s.prepare();s.isolate();
        if(std::strcmp(argv[1],"one")==0) s.one();
        else if(std::strcmp(argv[1],"two")==0) s.two();
        else if(std::strcmp(argv[1],"three")==0) s.three();
        else if(std::strcmp(argv[1],"sparse")==0) s.sparse();
        else assert(std::strcmp(argv[1],"profile")==0);
        s.report();
    }
}
