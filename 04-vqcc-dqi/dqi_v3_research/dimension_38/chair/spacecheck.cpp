// SPDX-License-Identifier: Apache-2.0
#include "plane.hpp"
#include "../common/dataset.hpp"
#include <iostream>
#include <random>
#include <map>
#include <chrono>
#include <cassert>
#include <array>
using namespace r38;
struct Count{
    int yes=0,no=0,skip=0;
    std::map<int,int> route;
    void note(int verdict,int how){
        if(verdict>=0)++yes;else if(verdict==PROVED)++no;else ++skip;
        ++route[how];
    }
    void dump(const char* type){
        std::cout<<type<<" reduced="<<yes<<" proved="<<no<<" unknown="<<skip<<" route";
        for(auto[a,n]:route)std::cout<<" "<<a<<"="<<n;
        std::cout<<std::endl;
    }
};
static std::mt19937_64 rnd(0xF33117);
static void small(){
    constexpr int N=1<<18;
    std::vector<uint8_t> d(N,255);d[0]=0;
    std::vector<unsigned> moves;
    for(int u=1;u<4;++u)for(int v=1;v<8;++v)for(int w=1;w<8;++w){
        unsigned x=0;
        for(int i=0;i<2;++i)for(int j=0;j<3;++j)if((u>>i)&(v>>j)&1)x|=w<<(3*(3*i+j));
        moves.push_back(x);
    }
    for(int k=0;k<6;++k)for(int x=0;x<N;++x)if(d[x]==k)
        for(auto v:moves)if(d[x^v]==255)d[x^v]=k+1;
    Count st;int hist[7]={};
    for(int x=0;x<N;++x){
        Term terms[16]{},out[16]{};int k=0;
        for(int i=0;i<2;++i)for(int j=0;j<3;++j){
            U w=(x>>(3*(3*i+j)))&7;
            if(w)terms[k++]={{1ULL<<i,1ULL<<j,w}};
        }
        assert(d[x]<=k);++hist[d[x]];
        if(!k)continue;
        Profile r(terms,k);
        // d=3 or smaller. Ask all three orientations with explicit witness checks.
        for(int z=0;z<3;++z){
            Evidence e;
            int n=k-r.d[z]==4 ? space38(terms,k,out,z,&e) : plane38(terms,k,out,z,&e);
            assert(e.d==r.d[z]);st.note(n,e.decision);
            if(n>=0)assert(n<k&&n>=d[x]&&same(terms,k,out,n));
            if(n==PROVED)assert(d[x]==k);
            if(k<=e.d+4)assert(n!=UNKNOWN);
            if(d[x]<k&&d[x]<=e.d+2)assert(n>=0);
        }
    }
    st.dump("2x3x3");
    std::cout<<"exact min histogram";for(auto h:hist)std::cout<<" "<<h;std::cout<<std::endl;
}
static void random_cases(){
    Count st;int exact=0;
    for(int i=0;i<18000;++i){
        int k=6+rnd()%9;
        Term t[16]{},o[16]{};
        int m=std::min(k,3+int(rnd()%9));
        U B[3][16]{};
        for(int q=0;q<3;++q)for(int j=0;j<14;++j)B[q][j]=(1ULL<<(j+42))^(rnd()&((1ULL<<42)-1));
        for(int q=0;q<3;++q){
            int d=q==0?m:1+rnd()%m;
            for(int j=0;j<k;++j){
                unsigned a=1+rnd()%((1<<d)-1);
                for(;a;a&=a-1)t[j].m[q]^=B[q][std::countr_zero(a)];
            }
        }
        // A certified smaller decomposition hidden by a two-to-three expansion.
        if(i%2==0){
            int j=k-3;
            auto p=t[j],s=t[j+1];
            if(p.m[0]!=s.m[0]&&p.m[1]!=s.m[1]&&p.m[2]!=s.m[2]){
                t[j].m[0]^=s.m[0];t[j+1].m[2]^=p.m[2];t[j+2]={{s.m[0],p.m[1]^s.m[1],p.m[2]}};
            }else t[k-1]=p;
        }
        Profile r(t,k);Evidence e;
        int n=plane38(t,k,o,r.z,&e);
        if(k-r.dmax==4 && e.d>0 && i<3000){
            Evidence q;
            Term other[16]{};
            int alt=space38(t,k,other,r.z,&q,60000);
            if(alt>=0)assert(alt<k&&alt>=r.dmax&&same(t,k,other,alt));
            if(alt==PROVED)assert(n<0&&(i%2));
            if(n>=0)assert(alt!=PROVED);
        }
        assert(e.d==r.dmax);st.note(n,e.decision);
        if(n>=0)assert(n<k&&n>=e.d&&same(t,k,o,n));
        if(i%2==0)assert(n!=PROVED);
        if(k<=e.d+3){assert(n!=UNKNOWN);++exact;}
        if(i%7==0&&r.ab<=11&&k<=e.d+3){
            Term qo[16];windows37::Stats ss;
            int rr=windows37::reduce(t,k,qo,ss,60000);
            if(rr>=0)assert(n>=0&&same(t,k,qo,rr));
            if(ss.proved)assert(n==PROVED);
        }
    }
    st.dump("permuted");std::cout<<"small slack exact="<<exact<<std::endl;
}
int main(int argc,char**argv){
    small();random_cases();
    if(argc==1)return 0;
    auto ps=read_parents();auto cases=panel(ps,std::stoull(argv[1]));
    Count groups[5];auto start=std::chrono::steady_clock::now();
    for(auto c:cases){
        auto&p=ps[c.pid];Term t[16]{},o[16]{};int idx[16];pick(c,p,t,idx,windows37::select);
        Profile r(t,c.k);
        if(c.k-r.dmax<3)continue;
        Evidence e;
        int n=plane38(t,c.k,o,r.z,&e);
        assert(r.dmax==e.d);
        if(n>=0)assert(n<c.k&&n>=e.d&&same(t,c.k,o,n));
        groups[(c.k-r.dmax==3?0:2)+(r.ab>13)].note(n,e.decision);
    }
    for(int i=0;i<4;i++)groups[i].dump(i==0?"d3 near":i==1?"d3 wide":i==2?"d4+ near":"d4+ wide");
    std::cout<<"seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<std::endl;
}
