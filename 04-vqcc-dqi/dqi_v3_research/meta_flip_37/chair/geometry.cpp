// SPDX-License-Identifier: Apache-2.0
#include "geometry.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <vector>
#include <cstdio>
#include <cassert>
namespace geom37 {
using U=uint64_t;
struct M{
    U w[3]{};
    void add(const M& v){for(int i=0;i<3;++i)w[i]^=v.w[i];}
    int lead()const{
        for(int i=0;i<3;++i)if(w[i])return 64*i+std::countr_zero(w[i]);
        return -1;
    }
};
static M pack(unsigned u,unsigned v){
    M m;
    for(;u;u&=u-1){
        int r=12*std::countr_zero(u);
        m.w[r>>6]^=U(v)<<(r&63);
        if((r&63)>52)m.w[(r>>6)+1]^=U(v)>>(64-(r&63));
    }
    return m;
}
struct Echelon{
    M p[144]{};
    int rank=0;
    void put(M m){
        while(true){
            int b=m.lead();
            if(b<0)return;
            if(((p[b].w[b>>6]>>(b&63))&1)==0){p[b]=m;++rank;return;}
            m.add(p[b]);
        }
    }
    M reduce(M m)const{
        for(int b=0;b<144;++b)if((m.w[b>>6]>>(b&63))&1)m.add(p[b]);
        return m;
    }
};
struct Geometry{
    // Full 144-bit cosets, not hashes. Each table holds one 6-bit half at fixed u.
    M row[12][128]{};
    uint16_t left[4096]{},right[4096]{};
    M residual(unsigned u,unsigned v)const{
        M m{};
        for(;u;u&=u-1){
            auto a=row[std::countr_zero(u)];
            m.add(a[v&63]);m.add(a[64+(v>>6)]);
        }
        return m;
    }
};
static std::vector<Geometry> bank;
void initialize(int s,int n,const uint16_t*u,const uint16_t*v){
    assert(s==(int)bank.size()&&n<=128);
    bank.emplace_back();
    auto& g=bank.back();Echelon B;
    int group[128]{};
    for(int i=0;i<n;++i){B.put(pack(u[i],v[i]));group[i]=i;}
    // Group exactly those initial forms linked by a common U,V xor relation.
    auto unite=[&](int i,int j){int a=group[i],b=group[j];if(a!=b)for(int t=0;t<n;++t)if(group[t]==b)group[t]=a;};
    for(int i=0;i<n;++i)for(int j=0;j<i;++j){
        if(u[i]==u[j]||v[i]==v[j])unite(i,j);
        for(int t=0;t<j;++t)if((u[i]^u[j])==u[t]&&(v[i]^v[j])==v[t]){unite(i,j);unite(i,t);}
    }
    int gi[128]{},nc=0;
    for(int j=0;j<n;++j){
        if(!gi[group[j]])gi[group[j]]=1<<(nc++%16);
        g.left[u[j]]|=gi[group[j]];g.right[v[j]]|=gi[group[j]];
    }
    for(int i=0;i<n;++i)for(int j=0;j<i;++j)if(group[i]==group[j]){
        g.left[u[i]^u[j]]|=gi[group[i]];g.right[v[i]^v[j]]|=gi[group[i]];
    }
    for(int i=0;i<12;++i)for(int j=0;j<64;++j){
        g.row[i][j]=B.reduce(pack(1u<<i,j));
        g.row[i][64+j]=B.reduce(pack(1u<<i,j<<6));
    }
}
int distance(int s,int n,const uint16_t*u,const uint16_t*v){
    assert(s>=0&&s<(int)bank.size());
    const auto& g=bank[s];Echelon D;
    for(int i=0;i<n;++i)D.put(g.residual(u[i],v[i]));
    return D.rank;
}
bool refresh(int s,int n,const uint16_t*u,const uint16_t*v,uint16_t*b){
    if(n==0)return false;
    const auto& g=bank[s];
    bool fresh=false;
    for(int i=0;i<n;++i){
        uint16_t q=g.left[u[i]]|g.right[v[i]];
        if(q&&q!=b[i]){b[i]=q;fresh=true;}
    }
    return fresh;
}
int test(){
    // Compare the lookup against raw elimination in two independent orientations.
    assert(bank.empty());U state=422411;
    auto rand=[&](){state^=state<<13;state^=state>>7;state^=state<<17;return uint16_t(1+(state%4095));};
    uint16_t u[90]{},v[90]{},a[90]{},b[90]{};
    for(int s=0;s<8;++s){
        int n=(s&1)?62:42;
        Echelon seed;
        for(int i=0;i<n;++i){u[i]=rand();v[i]=rand();seed.put(pack(v[i],u[i]));}
        initialize(s,n,u,v);
        if(distance(s,n,u,v))return 1;
        for(int k=0;k<32;++k){
            Echelon t=seed;
            for(int j=0;j<n;++j){
                a[j]=j<k?rand():u[j];b[j]=j<k?rand():v[j];t.put(pack(b[j],a[j]));
            }
            if(t.rank-seed.rank!=distance(s,n,a,b))return 2;
        }
    }
    bank.clear();
    u[0]=1;u[1]=2;u[2]=3;u[3]=4;u[4]=8;u[5]=12;
    for(int i=0;i<6;++i)v[i]=u[i];
    initialize(0,6,u,v);
    uint16_t tags[6]={63,63,63,63,63,63};
    if(!refresh(0,6,u,v,tags)||tags[0]!=tags[2]||tags[1]==tags[4]||tags[3]!=tags[5])return 3;
    v[1]=4;
    if(distance(0,6,u,v)!=1)return 4;
    bank.clear();
    std::printf("[GEOM_TEST] transpose=256 refresh=OK outside=1\n");
    return 0;
}
}
#ifdef GEOM_TEST
int main(){return geom37::test();}
#endif
