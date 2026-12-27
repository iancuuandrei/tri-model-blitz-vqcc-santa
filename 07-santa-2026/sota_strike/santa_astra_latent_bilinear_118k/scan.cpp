// Exhaustive arithmetic decomposition over a finite offset dictionary.
// The puzzle-local initial values and the official target set are the only inputs.
#include <bits/stdc++.h>
using namespace std;
#include "arithmetic.inc"
constexpr u64 lo=2048, hi=(1ULL<<26)-1;
constexpr int maxR=4096;
struct Edge { uint32_t a,b,c; int16_t d; uint16_t target; };
static_assert(sizeof(Edge)==16);
struct Puz {string id; u64 L; int regs; vector<u64> s,t;};
istream& operator>>(istream& f,Puz& p) {
    int a,b;
    if(f>>p.id>>p.L>>p.regs>>a>>b) {
        p.s.resize(a);p.t.resize(b);
        for(auto& x:p.s)f>>x;
        for(auto& x:p.t)f>>x;
    }
    return f;
}
template<class F> void one(u64 a,u64 b,u64 lim,F emit) {
    if(a<b)swap(a,b);
    if(a+b<=lim)emit(a+b);
    if(a>b)emit(a-b);
    if(a<=lim/b)emit(a*b);
    if(!(a%b))emit(a/b);
}
set<int> offsets(const Puz& p) {
    set<int>d;
    for(int i=0;i<=32;i++) if(i<=p.L)d.insert(i);
    auto put=[&](u64 x){ if(x<=maxR)d.insert(x); };
    for(auto a:p.s){
        put(a);
        for(auto b:p.s) if(a>=b)one(a,b,p.L,[&](u64 w){
            put(w);
            for(auto v:p.s)one(w,v,p.L,put);
            one(w,w,p.L,put);
        });
    }
    return d;
}
struct Report {
    long long tested=0,pairs=0,triples=0,ambiguous=0,offs=0;
    int byPair=0,byTriple=0,byNarrow=0,byBothShared=0,byAnyShared=0,byPert=0,byNarrowRepeated=0;
};
Report scan(const Puz& p,vector<Edge>& E) {
    auto D=offsets(p);
    Report res;res.offs=D.size();
    vector<u64> prime,divs;prime.reserve(60);divs.reserve(4096);
    Rng rng(p.L^8118212);
    // factorize64 is the existing puzzle solver's bounded Pollard-Brent helper.
    // Retry an unresolved composite before producing the divisor list.
    for(unsigned idx=0;idx<p.t.size();idx++) {
        const auto T=p.t[idx];
        if(T+maxR<lo*lo) continue;
        for(int r:D)for(int sign:{1,-1}){
            if(r==0&&sign==1)continue;
            int delta=sign*r;
            u64 n=T-delta;
            if(n>p.L||n<lo*lo) continue;
            res.tested++;prime.clear();
            factorize64(n,prime,rng);
            bool skip=false;
            for(size_t j=0;j<prime.size();j++){
                u64 q=prime[j];
                if(q<=10000) continue;
                if(isPrime64(q)){if(q>hi){skip=true;break;}continue;}
                res.ambiguous++;
                u64 f=q;
                for(int rep=0;rep<4&&f==q;rep++)f=pollardBrent(q,rng);
                if(f==q) {
                    for(u64 x=101;x<=hi && x*x<=q;x+=2)if(q%x==0){f=x;break;}
                    if(f==q){skip=true;break;}
                }
                prime[j]=f;
                prime.push_back(q/f);
                --j;
            }
            if(skip)continue;
            sort(prime.begin(),prime.end());
            divs.assign(1,1);
            for(size_t j=0,k;j<prime.size();j=k){
                auto m=divs.size();u64 x=1;
                for(k=j;k<prime.size()&&prime[k]==prime[j];k++) {
                    x*=prime[j];
                    if(x>hi)continue;
                    for(size_t a=0;a<m;a++)if(divs[a]<=hi/x)divs.push_back(divs[a]*x);
                }
            }
            sort(divs.begin(),divs.end());
            auto it=lower_bound(divs.begin(),divs.end(),lo);
            if(n<=hi*hi)for(auto i=it;i!=divs.end()&&*i * *i<=n;++i) {
                u64 a=*i,b=n/a;
                if(b>hi)continue;
                E.push_back({(u32)a,(u32)b,0,(int16_t)delta,(uint16_t)idx});res.pairs++;
            }
            if(n>=lo*lo*lo) for(auto i=it;i!=divs.end()&&*i * *i<=n/ *i;++i){
                u64 a=*i,m=n/a;
                for(auto j=lower_bound(i,divs.end(),(m+hi-1)/hi);j!=divs.end()&&*j * *j<=m;++j){
                    if(m%*j)continue;
                    E.push_back({(u32)a,(u32)*j,(u32)(m/ *j),(int16_t)delta,(uint16_t)idx});res.triples++;
                }
            }
        }
    }
    unsigned pair=0,trip=0,narrow=0,shb=0,sha=0,shn=0;
    unordered_map<unsigned,unsigned> used,nused;
    for(auto e:E) {
        unsigned mask=1U<<e.target;
        if(!e.c){
            pair|=mask;used[e.a]|=mask;used[e.b]|=mask;
            if(e.a>=16384&&e.b<(1<<22)){ narrow|=mask;nused[e.a]|=mask;nused[e.b]|=mask; }
        }else trip|=mask;
    }
    for(auto e:E)if(!e.c){
        unsigned mask=1U<<e.target;
        if((used[e.a]|used[e.b])&~mask)sha|=mask;
        if((used[e.a]&~mask)&&(used[e.b]&~mask))shb|=mask;
        if(e.a>=16384&&e.b<(1<<22)&&(nused[e.a]&~mask)&&(nused[e.b]&~mask))shn|=mask;
    }
    res.byPair=popcount(pair);res.byTriple=popcount(trip);res.byNarrow=popcount(narrow);
    res.byBothShared=popcount(shb);res.byAnyShared=popcount(sha);res.byNarrowRepeated=popcount(shn);
    for(auto t:p.t)for(auto v:p.t)if(v<t&&v>=1000) {
        auto q=(t+v/2)/v;
        if(q>65536)continue;
        auto y=(t+q/2)/q;
        if(abs((i64)v-(i64)y)<=4096&&abs((i64)t-(i64)(y*q))<=4096&&y*q<=p.L){res.byPert++;break;}
    }
    return res;
}
int main(int argc,char** argv){
    string out=argc>1?argv[1]:"all";
    int count=argc>2?atoi(argv[2]):1000;
    ifstream f("instances.txt");ofstream csv(out+".stats.csv"),bin(out+".edges",ios::binary);
    csv<<"id,targets,offsets,tests,unresolved_retried,pair_edges,triple_edges,by_pair,by_triple,narrow,one_reused,both_reused,narrow_both_reused,perturbed\n";
    Puz p;vector<Edge> E;
    auto t0=chrono::steady_clock::now();int done=0;
    while(count-->0&&f>>p) {
        E.clear();Report r=scan(p,E);uint64_t n=E.size();
        bin.write((char*)&n,8);bin.write((char*)E.data(),n*sizeof(Edge));
        csv<<p.id<<','<<p.t.size()<<','<<r.offs<<','<<r.tested<<','<<r.ambiguous<<','<<r.pairs<<','<<r.triples<<','<<r.byPair<<','<<r.byTriple<<','<<r.byNarrow<<','<<r.byAnyShared<<','<<r.byBothShared<<','<<r.byNarrowRepeated<<','<<r.byPert<<'\n';
        if(!(++done%25)){
            csv.flush();bin.flush();cerr<<done<<" puzzles in "<<chrono::duration<double>(chrono::steady_clock::now()-t0).count()<<"s\n";
        }
    }
    if(!bin||!csv||!done) return 1;
}
