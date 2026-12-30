// SPDX-License-Identifier: Apache-2.0
// Isolated arithmetic review, see probe.py. No dependency on R37 search/decoder.
#include <cstdio>
#include <random>
#include <array>
#include <map>
#include <algorithm>
#include <bit>
using namespace r38;
using std::array;
using std::vector;
static std::mt19937_64 rnd(0x3880cdeULL);
static int exacts=0,checks=0,stops=0,larges=0,delta=0;
static std::map<int,int> exactRoute,largeRoute;
struct B {
    unsigned p[16]{}; int d=0;
    void put(unsigned m) {
        while(m) {
            int b=std::bit_width(m)-1;
            if(!p[b]) {p[b]=m; ++d; break;}
            m^=p[b];
        }
    }
};
// Enumerate all superspaces of a tiny slice space, including arbitrary
// nonproduct directions. No rank-two pair extraction, triples or pruning.
int oracle(const Term *u,int k,int z,const int *dims,int expected) {
    int x=(z+1)%3,y=(z+2)%3,a=dims[x],b=dims[y],c=dims[z];
    assert(a*b<=12);
    B s;
    for(int h=0;h<c;h++) {
        unsigned m=0;
        for(int i=0;i<k;i++) if(u[i].m[z]>>h&1)
            for(int j=0;j<a;j++) if(u[i].m[x]>>j&1) m^=u[i].m[y]<<(b*j);
        s.put(m);
    }
    assert(s.d==expected);
    if(s.d==k) return k;
    vector<unsigned> in{0},reps{0};
    for(int i=0;i<a*b;i++) {
        bool pivot=s.p[i]!=0;
        auto& table=pivot?in:reps;
        auto v=pivot?s.p[i]:1u<<i;
        for(int j=int(table.size())-1;j>=0;j--) table.push_back(v^table[j]);
    }
    bool one[4096]{};
    for(int i=1;i<(1<<a);i++)for(int j=1;j<(1<<b);j++) {
        int m=0;
        for(int t=0;t<a;t++)if(i>>t&1)m|=j<<(t*b);
        one[m]=true;
    }
    vector<vector<unsigned>> parts(reps.size());
    for(unsigned i=0;i<reps.size();i++) for(unsigned v:in)
        if(one[v^reps[i]])parts[i].push_back(v^reps[i]);
    B core;for(auto v:parts[0])core.put(v);
    if(core.d==s.d) return s.d;
    if(s.d+1>=k)return k;
    for(unsigned i=1;i<reps.size();i++) {
        B f=core;
        for(auto v:parts[i])f.put(v);
        if(f.d==s.d+1)return s.d+1;
    }
    if(s.d+2>=k)return k;
    for(unsigned i=1;i<reps.size();i++) for(unsigned j=i+1;j<reps.size();j++) {
        if(j>=(i^j))continue;
        B f=core;
        for(auto r:{i,j,i^j}) for(auto v:parts[r])f.put(v);
        if(f.d==s.d+2)return s.d+2;
    }
    return k;
}
using Grid=array<array<unsigned,14>,14>;
Grid grid(const Term* u,int k,int z) {
    Grid m{};
    for(int h=0;h<k;h++)
        for(int i=0;i<14;i++)if(u[h].m[(z+1)%3]>>i&1)
            for(int j=0;j<14;j++)if(u[h].m[(z+2)%3]>>j&1)m[i][j]^=u[h].m[z];
    return m;
}
int flat(const Grid& g) {
    B s;
    for(auto& row:g)for(unsigned v:row)s.put(v);
    return s.d;
}
void check(Term* raw,int k,int z,int *dims,bool tiny,bool known,bool sparse) {
    U e[3][14]{};Term t[14]{},w[14]{},back[14]{};
    for(int q=0;q<3;q++)for(int j=0;j<dims[q];j++)
        e[q][j]=(1ULL<<(59-j))|(sparse?0ULL:rnd()&((1ULL<<46)-1));
    auto encode=[&](unsigned m,int q) {
        U r=0;
        for(int j=0;j<dims[q];j++)if(m>>j&1)r^=e[q][j];
        return r;
    };
    for(int i=0;i<k;i++)for(int q=0;q<3;q++)t[i].m[q]=encode(unsigned(raw[i].m[q]),q);
    Profile p(t,k);
    int dmax=0;
    for(int q=0;q<3;q++) {
        int f=flat(grid(raw,k,q));assert(p.d[q]==f); dmax=std::max(f,dmax);
    }
    assert(dmax==p.dmax&&p.d[p.z]==dmax);
    if(z<0)z=p.z;
    Evidence ev;
    int n=plane38(t,k,w,z,&ev);
    assert(ev.d==p.d[z]);
    assert(n==UNKNOWN || n==PROVED || (n>=dmax && n<k));
    if(n>=0) {
        for(int i=0;i<n;i++)for(int q=0;q<3;q++) {
            U mask=w[i].m[q]; unsigned m=0;
            for(int j=0;j<dims[q];j++)m|=unsigned((mask>>(59-j))&1)<<j;
            assert(m && mask==encode(m,q));
            back[i].m[q]=m;
        }
        assert(grid(raw,k,2)==grid(back,n,2));
        if((checks%59)==0)assert(same(t,k,w,n));
    }
    assert(ev.decision!=-9);
    assert(n>=0 || n==(ev.d>=k-3 ? PROVED : UNKNOWN));
    if(known&&ev.d>=k-3) assert(n>=0);
    if(known)assert(n!=PROVED);
    if(tiny) {
        ++exacts; ++exactRoute[ev.decision];
        int ans=oracle(raw,k,z,dims,ev.d);
        assert((ans<k)==(n>=0));
        if(n>=0){assert(n>=ans); delta+=(n!=ans);}
    } else {++larges; ++largeRoute[ev.decision];}
    long long cost=ev.pairs+ev.tests;
    if(cost>0 && (tiny||checks%23==0)) {
        Evidence ev2;
        assert(plane38(t,k,w,z,&ev2,cost-1)==UNKNOWN && ev2.decision==-9);
        assert(plane38(t,k,w,z,&ev2,cost)==n && ev2.decision==ev.decision);
        ++stops;
    }
    ++checks;
}
void report(){
    std::printf("checks %d oracle %d large %d budget boundaries %d nonminimal %d\n",checks,exacts,larges,stops,delta);
    for(auto *r:{&exactRoute,&largeRoute}) {
        for(auto [code,n]:*r)std::printf(" %d=%d",code,n);
        std::puts("");
    }
    std::fflush(stdout);
}
int main() {
    for(int test=0;test<4500;test++) {
        int z=test%3,dims[3]={3,3,3};
        if(test>=2800){dims[(z+2)%3]=4;dims[z]=4+int(test%2);}
        int k=dims[z]+3-(test%9==0)-(test%27==0);
        Term a[14]{};
        for(int i=0;i<k;i++)for(int q=0;q<3;q++)a[i].m[q]=1+rnd()%((1<<dims[q])-1);
        if(test%19==0)a[k-1]=a[1];
        check(a,k,z,dims,true,false,test%4==0);
    }
    report();
    for(int test=0;test<540;test++) {
        int k=10+test%5,dims[3]={k-3,k-3,k-3};
        int z=(test/5)%3;dims[z]=k-(test/15)%4;
        Term a[14]{};
        for(int i=0;i<k;i++)for(int q=0;q<3;q++)
            a[i].m[q]=(i<dims[q]&&q==z)?(1ULL<<i):1+rnd()%((1<<dims[q])-1);
        int mode=(test/60)%3;
        if(mode==1)a[k-1]=a[k-2];
        if(mode==2) {
            auto p=a[k-3],r=a[k-2];
            if(p.m[0]!=r.m[0]&&p.m[1]!=r.m[1]&&p.m[2]!=r.m[2]) {
                a[k-3].m[0]^=r.m[0];a[k-2].m[2]^=p.m[2];a[k-1]={{r.m[0],p.m[1]^r.m[1],p.m[2]}};
            } else a[k-1]=a[k-2];
        }
        check(a,k,-1,dims,false,mode!=0,test%7==0);
    }
    for(int z=0;z<3;z++)for(int k=1;k<=14;k++) {
        int dims[3]={14,14,14}; Term a[14]{};
        for(int i=0;i<k;i++)for(int q=0;q<3;q++)a[i].m[q]=1ULL<<i;
        check(a,k,z,dims,false,false,true);
        if(k>=2){
            for(int i=1;i<k;i+=2)a[i]=a[i-1];
            check(a,k,z,dims,false,true,false);
        }
    }
    report();
}
