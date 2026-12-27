// SPDX-License-Identifier: Apache-2.0
// Maximize the number of disjoint low planes per fan.  For a kernel K,
// sum_{u in K} (-1)^<a,u> / |K| = [a|K=0].  Restriction loses a
// plane exactly for even positive dim K and a nonzero restriction.
// This objective never enumerates the O(2^(2*n)) low planes.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cassert>
#include <random>
#include <bit>
using namespace std;
using u=uint32_t;
using z=uint64_t;
struct Bin {
    u a[32]{};
    bool push(u v){
        while(v){
            int i=countr_zero(v);
            if(!a[i]){a[i]=v;return true;}
            v^=a[i];
        }
        return false;
    }
    vector<u> kernel(int n)const{
        vector<u> k;
        for(int i=0;i<n;++i)if(!a[i]){
            u x=1u<<i;
            for(int j=i-1;j>=0;--j)if(popcount(x&a[j])&1)x|=1u<<j;
            k.push_back(x);
        }
        return k;
    }
};
static void transform(vector<int>& f){
    int m=int(f.size());
    for(int s=1;s<m;s*=2)for(int j=0;j<m;j+=2*s)for(int i=j;i<j+s;++i){
        int a=f[i],b=f[i+s]; f[i]=a+b; f[i+s]=a-b;
    }
}
extern "C" int extensions47(int n,int b,int r,const u* phi,int top,u* out,int* scores) {
    // All nonzero vectors in the syndrome space. Determine the exact
    // number of *extra* disjoint pairs when dropping one relation.
    assert(n<=31 && r<=21);
    vector<int> h(1<<r,0);
    int baseline=0;
    for(int s=1;s<(1<<b);s++){
        Bin M;
        for(int j=0;j<n;j++){
            u x=0;
            for(u m=s;m;m&=m-1)x^=phi[n*countr_zero(m)+j];
            M.push(x);
        }
        auto K=M.kernel(r);
        int d=n-r+int(K.size());
        baseline+=d/2;
        if(!(d&1))continue;
        u v=0;
        for(u i=0;i<(1u<<K.size());i++){
            if(i)v^=K[countr_zero(i)];
            h[v]+=1<<(r-K.size());
        }
    }
    transform(h);
    vector<int> ids;
    for(int i=1;i<(1<<r);i++){
        h[i]=(h[i]>>r)+baseline;
        if(2*h[i]>=n*b-r+1)ids.push_back(i);
    }
    int t=min(top,int(ids.size()));
    partial_sort(ids.begin(),ids.begin()+t,ids.end(),[&](int a,int b){return h[a]>h[b]||(h[a]==h[b]&&a<b);});
    for(int j=0;j<t;++j){out[j]=ids[j];scores[j]=h[ids[j]];}
    return t;
}
// Each feature is a fan tensor a low vector. Search for an independent
// paired basis, using dense random combinations inside each fan's fiber.
struct Wide {
    z lo,hi;
    int pivot()const{return lo?countr_zero(lo):(hi?64+countr_zero(hi):-1);}
    Wide operator^(Wide x)const{return {lo^x.lo,hi^x.hi};}
};
struct Span{
    Wide B[128]{};
    int push(Wide v){
        while(true){
            int k=v.pivot();
            if(k<0)return -1;
            if(B[k].pivot()<0){B[k]=v;return k;}
            v=v^B[k];
        }
    }
};
struct Fiber {u f;vector<u> K;};
extern "C" int pairs47(int n,int b,int r,const u* phi,z seed,int trials,u* triples,int* stats){
    assert(n*b<=128 && n<=31 && b<=12 && r<=31);
    mt19937_64 g(seed);
    auto feature=[&](u f,u x){
        Wide v{};
        for(u m=f;m;m&=m-1){
            int j=n*countr_zero(m);
            if(j<64){v.lo^=z(x)<<j;if(j>0)v.hi^=z(x)>>(64-j);}
            else v.hi^=z(x)<<(j-64);
        }
        return v;
    };
    vector<Fiber> A;
    int cap=0,rank=0,goal=n*b-r;
    Span total;
    for(int f=1;f<(1<<b);f++){
        Bin M;
        for(int i=0;i<r;++i){
            u x=0;
            for(u m=f;m;m&=m-1)x^=phi[b*i+countr_zero(m)];
            M.push(x);
        }
        auto K=M.kernel(n);
        if(K.size()<2)continue;
        cap+=int(K.size())/2;
        for(u x:K)rank+=total.push(feature(f,x))>=0;
        A.push_back({u(f),K});
    }
    stats[0]=rank;stats[1]=cap;
    if(rank<goal||2*cap<goal||goal%2)return 0;
    for(int t=0;t<trials;t++){
        shuffle(A.begin(),A.end(),g);
        Span S;int p=0;
        for(auto& a:A){
            auto& V=a.K;
            if(V.size()>2)for(int j=0;j<2*int(V.size());j++){
                int x=g()%V.size(),y=g()%V.size();
                if(x!=y)V[x]^=V[y];
            }
            int pivot=-1;u left=0;
            for(u x:V){
                int j=S.push(feature(a.f,x));if(j<0)continue;
                if(pivot<0){left=x;pivot=j;continue;}
                triples[3*p]=a.f;triples[3*p+1]=left;triples[3*p+2]=x;
                pivot=-1;p++;
                if(2*p==goal)return t+1;
            }
            if(pivot>=0)S.B[pivot]={};
        }
        stats[2]=max(stats[2],p);
    }
    return 0;
}
