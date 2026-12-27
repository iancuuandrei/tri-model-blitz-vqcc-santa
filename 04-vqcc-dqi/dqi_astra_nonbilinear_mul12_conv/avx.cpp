// SPDX-License-Identifier: Apache-2.0
// Packed matrix rank, alternating (genuine MC) and polarized (cross-only) walks.
#include <immintrin.h>
#include <array>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <bit>
using namespace std;
struct alignas(64) Mat {
    uint32_t m[32]{};
    Mat operator^(const Mat& b)const{
        Mat c;
        for(int i=0;i<32;i+=16)_mm512_store_si512(c.m+i,_mm512_xor_si512(_mm512_load_si512(m+i),_mm512_load_si512(b.m+i)));
        return c;
    }
    bool zero()const{
        auto x=_mm512_or_si512(_mm512_load_si512(m),_mm512_load_si512(m+16));
        return !_mm512_test_epi32_mask(x,x);
    }
    int rk()const{ // capped at 3
        auto a=_mm512_load_si512(m),b=_mm512_load_si512(m+16);
        unsigned z=(unsigned)_mm512_test_epi32_mask(a,a)|((unsigned)_mm512_test_epi32_mask(b,b)<<16);
        if(!z)return 0;
        auto x=_mm512_set1_epi32(m[countr_zero(z)]);
        z&=~((unsigned)_mm512_cmpeq_epi32_mask(a,x)|((unsigned)_mm512_cmpeq_epi32_mask(b,x)<<16));
        if(!z)return 1;
        auto y=_mm512_set1_epi32(m[countr_zero(z)]),d=_mm512_xor_si512(x,y);
        z&=~((unsigned)(_mm512_cmpeq_epi32_mask(a,y)|_mm512_cmpeq_epi32_mask(a,d))|((unsigned)(_mm512_cmpeq_epi32_mask(b,y)|_mm512_cmpeq_epi32_mask(b,d))<<16));
        return z?3:2;
    }
};
static Mat product(unsigned a,unsigned b,bool wedge){
    Mat m;
    for(unsigned t=a;t;t&=t-1)m.m[countr_zero(t)]^=b;
    if(wedge)for(unsigned t=b;t;t&=t-1)m.m[countr_zero(t)]^=a;
    return m;
}
uint64_t seed=0x9e3779b97f4a7c15ull;
static inline uint32_t rnd(){seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;return seed>>16;}
static uint32_t pick(const Mat& m,int n,bool column){
    unsigned z;
    do{
        int u=rnd()%n;z=0;
        if(!column)z=m.m[u];
        else for(int i=0;i<n;++i)z|=((m.m[i]>>u)&1)<<i;
    }while(!z);
    return z;
}
struct Term { Mat mat; unsigned w; };
using Lines=vector<Term>;
static array<Mat,24> tensor(const Lines& x){
    array<Mat,24> t{};
    for(auto& q:x){
        assert(q.w && !q.mat.zero() && q.mat.rk()<=2);
        for(unsigned z=q.w;z;z&=z-1)t[countr_zero(z)]=t[countr_zero(z)]^q.mat;
    }
    return t;
}
static void save(const string& fname,const Lines& t){
    ofstream s(fname);
    for(const auto& z:t){s<<z.w;for(int j=0;j<24;j++)s<<" "<<z.mat.m[j];s<<"\n";}
}
int main(int argc,char** argv){
    assert(argc==6);
    string name=argv[1],mode=argv[2];uint64_t steps=stoull(argv[3]); seed=stoull(argv[4]);int drift=stoi(argv[5]);
    const bool alt=mode=="wedge";int n=alt?24:12;
    Lines init; unsigned x,y,w;
    while(cin>>x>>y>>w) {
        Mat a=alt? product(x,y,true) : product(x&4095,y>>12,false)^product(y&4095,x>>12,false);
        init.push_back({a,w});
    }
    int best=init.size();auto goal=tensor(init);
    if(best<=25) {
        Mat m;int count=0;uint32_t prev=0;
        ofstream s(name+".low");
        for(unsigned j=1;j<(1u<<best);j++){
            uint32_t a=j^(j>>1);m=m^init[countr_zero(a^prev)].mat;prev=a;
            int r=m.rk();if(r<=2){s<<a<<" "<<r<<"\n";count++;}
        }
        cout<<"span "<<(1u<<best)-1<<" low "<<count<<endl;
    }
    uint64_t flips=0,plus=0,merges=0,restarts=0,repart=0,audits=0;
    Lines v=init;v.reserve(64);
    auto audit=[&](){auto t=tensor(v);for(int i=0;i<24;i++)assert((t[i]^goal[i]).zero());audits++;};
    auto erase=[&](int i){v[i]=v.back();v.pop_back();};
    for(uint64_t st=0;st<steps;st++){
        if(st%10000==0)audit();
        if(st%1000==0 && st){v=init;restarts++;}
        int l=v.size(),i=rnd()%l,j=rnd()%(l-1);j+=j>=i;
        auto& a=v[i];auto& b=v[j];
        Mat d=a.mat^b.mat;
        if(d.zero()){
            a.w^=b.w;bool kill=!a.w;
            if(kill){erase(max(i,j));erase(min(i,j));}else erase(j);
            merges++;
        }else if(d.rk()<=2){
            if(a.w==b.w){a.mat=d;erase(j);merges++;}
            else{a.mat=d;b.w^=a.w;flips++;}
        }else if(a.w==b.w || (l<best+drift && (rnd()&63)==0)){
            // Outer(u_i,v_j) fits both rank-two blocks. For the alternating
            // model u_i wedge u_j also preserves simplicity on both sides.
            unsigned u=pick(a.mat,n,true),z=pick(b.mat,n,false);
            Mat e=product(u,z,alt);if(e.zero())continue;
            Mat A=a.mat^e,B=b.mat^e;
            if(A.zero()||B.zero())continue;
            unsigned h=a.w^b.w;
            a.mat=A;b.mat=B;
            if(h){v.push_back({e,h});plus++;}else repart++;
        }
        if((int)v.size()<best){
            audit();best=v.size();save(name+".best",v);cout<<"record "<<best<<" after "<<st<<endl;init=v;
        }
    }
    audit();
    cout<<"best "<<best<<" attempts "<<steps<<" flips "<<flips<<" plus "<<plus<<" merges "<<merges<<" repartitions "<<repart<<" restarts "<<restarts<<" audits "<<audits<<endl;
}
