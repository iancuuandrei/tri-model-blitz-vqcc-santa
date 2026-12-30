// SPDX-License-Identifier: Apache-2.0
// Three multiplicative orbits on the 12-bit DQI product. No heuristic search.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>
namespace {
constexpr int N=4095, P=13;
using U=std::uint16_t;
int lg[N+1],exp2g[N];
int wrap(int x){ x%=N;return x<0?x+N:x; }
int g(int x){return exp2g[wrap(x)];}
struct Entry{
    std::array<U,9> key{};
    U a=0,b=0,diag=0;
};
struct Powers { int x,y; };
void test(int r,int maxa) {
    std::vector<Powers> f;
    for(int i=1;i<=2048;i<<=1) for(int j=1;j<=2048;j<<=1) {
        if((i+r*j-1-r)%P==0 && (i!=1||j!=1)) f.push_back({i,j});
    }
    assert(f.size()==10);
    std::vector<Entry> z;
    z.reserve(maxa*N);
    uint64_t drop=0,collision=0,lines=0,different=0,largest=0;
    for(int a=0;a<maxa;a++)for(int b=0;b<N;b++){
        Entry e;e.a=a;e.b=b;
        const int c=f[0].x*a+f[0].y*b;
        int idx=-1;
        for(int k=0;k<9;k++){
            const int v=g(f[k+1].x*a+f[k+1].y*b-c)^1;
            if(v && idx<0)idx=lg[v];
            e.key[k]=v?g(lg[v]-idx):0;
        }
        int diag=g(a+b-c)^1;
        if(idx<0) {
            if(diag)std::cout << "TWO " <<r<<" "<<a<<" "<<b<<"\n";
            drop++;continue;
        }
        e.diag=diag?g(lg[diag]-idx):0;
        z.push_back(e);
    }
    std::sort(z.begin(),z.end(),[](auto const& x, auto const& y){
        if(x.key!=y.key)return x.key<y.key;
        if(x.diag!=y.diag)return x.diag<y.diag;
        return x.a!=y.a?x.a<y.a:x.b<y.b;
    });
    for(size_t i=0;i<z.size();){
        size_t j=i+1;
        while(j<z.size() && z[i].key==z[j].key)j++;
        uint64_t n=j-i;
        largest=std::max(largest,n);
        collision+=n*(n-1)/2;
        if(z[i].diag!=z[j-1].diag){
            if(!different)std::cout<<"THREE "<<r<<" "<<z[i].a<<" "<<z[i].b<<" "<<z[j-1].a<<" "<<z[j-1].b<<"\n";
            different++;
        }
        i=j;lines++;
    }
    std::cout<<"STATS "<<r<<" "<<N*maxa<<" "<<drop<<" "<<lines<<" "<<largest<<" "<<collision<<" "<<different<<"\n"<<std::flush;
}
}
int main(int argc,char**){
    int u=1;
    for(int l=0;l<N;l++){
        assert(l==0||u!=1);
        lg[u]=l;exp2g[l]=u;
        u=(u<<1)^((u&2048)?0x1053:0);
    }
    assert(u==1);
    for(int r:{1,2,3})test(r,argc>1?4:N/P);
}
