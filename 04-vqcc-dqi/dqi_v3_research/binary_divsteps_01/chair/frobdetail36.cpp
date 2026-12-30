// SPDX-License-Identifier: Apache-2.0
// Stable symmetric binary multiplication. Full orbits plus a superset
// of every shorter orbit. Test all output slices, not just point ranks.
#include <cstdint>
#include <cassert>
#include <array>
#include <vector>
#include <algorithm>
#include <iostream>
using I=unsigned __int128;
using U=uint64_t;
struct Basis{
    I col[78]{};
    int rank=0;
    static int top(I a){
        U b=U(a>>64);
        return b?127-__builtin_clzll(b):63-__builtin_clzll(U(a));
    }
    I reduce(I x)const{
        while(x){int k=top(x);if(!col[k])return x;x^=col[k];}
        return 0;
    }
    void add(I x){
        if((x=reduce(x))){col[top(x)]=x;rank++;}
    }
};
int mul(int a,int b){
    int z=0;
    for(;b;b>>=1){if(b&1)z^=a;a=(a<<1)^((a&2048)?0x1053:0);}
    return z;
}
int tr(int a){
    int v=0;
    for(int k=0;k<12;k++){v^=a;a=mul(a,a);}
    assert(v==0||v==1);return v;
}
I lift(int a){
    int m=0;
    for(int i=0;i<12;i++)m|=tr(mul(a,1<<i))<<i;
    assert(m);
    I x=0;
    for(int i=0;i<12;i++)if(m>>i&1)x|=I(m&((2<<i)-1))<<(i*(i+1)/2);
    return x;
}
using Orb=std::vector<I>;
std::vector<Orb> small,big;
std::vector<int> sl,bl;
I targets[12]{};
void include(Basis& d,const Orb& v){for(I x:v)d.add(x);}
bool ok(const Basis& d){
    for(auto x:targets)if(d.reduce(x))return false;
    return true;
}
void setup(){
    for(int i=0;i<12;i++)for(int j=0;j<=i;j++){
        int a=mul(1<<i,1<<j);
        for(int k=0;k<12;k++)targets[k]|=I((a>>k)&1)<<(i*(i+1)/2+j);
    }
    std::array<bool,4096> used{};
    for(int i=1;i<4096;i++){
        if(used[i])continue;
        Orb v;int j=i;
        do{assert(!used[j]);used[j]=true;v.push_back(lift(j));j=mul(j,j);}while(j!=i);
        if(v.size()==12){big.push_back(v);bl.push_back(i);}
        else{small.push_back(v);sl.push_back(i);}
    }
    assert(big.size()==335 && small.size()==16);
    Basis t;for(auto u:targets)t.add(u);assert(t.rank==12);
    Basis c;for(auto& u:small)include(c,u);
    std::cout<<"RELAX "<<c.rank<<" "<<big.size()<<" "<<small.size()<<"\n";
    for(auto& u:big)include(c,u);
    assert(c.rank==78 && ok(c));
}
U tested[4]{},relaxed[4]{},finals[4]{},hits[4]{};
int minterms=999;
std::vector<int> winner;
std::vector<std::pair<int,int>> shortlist[4];
void precise(const std::vector<int>& ids){
    int k=int(ids.size());
    Basis d;
    for(int i:ids)include(d,big[i]);
    for(auto [size,mask]:shortlist[k]){
        if(size>=minterms)break;
        Basis a=d;
        for(int i=0;i<16;i++)if(mask>>i&1)include(a,small[i]);
        finals[k]++;
        if(ok(a)){
            minterms=size;winner.clear();hits[k]++;
            for(int i:ids)winner.push_back(bl[i]);
            for(int i=0;i<16;i++)if(mask>>i&1)winner.push_back(sl[i]);
            break;
        }
    }
}
void recurse(const Basis& d,std::vector<int>& cur,int i,int count){
    int k=int(cur.size());tested[k]++;
    if(ok(d)){
        relaxed[k]++;
        std::cout<<"RELAXED";
        Basis raw;
        for(int i:cur){std::cout<<" "<<bl[i];include(raw,big[i]);}
        int vr=raw.rank;
        for(auto x:targets)raw.add(x);
        std::cout<<" "<<vr<<" "<<raw.rank-vr<<"\n";
        precise(cur);
    }
    if(k==3)return;
    for(int j=i;j<count;j++){
        Basis a=d;include(a,big[j]);cur.push_back(j);recurse(a,cur,j+1,count);cur.pop_back();
    }
}
int main(int argc,char**){
    setup();
    for(int k=0;k<=3;k++){
        for(int mask=0;mask<65536;mask++){
            int length=12*k;
            for(int j=0;j<16;j++)if(mask>>j&1)length+=int(small[j].size());
            if(length<=47)shortlist[k].emplace_back(length,mask);
        }
        std::sort(shortlist[k].begin(),shortlist[k].end());
    }
    Basis d;for(auto&v:small)include(d,v);
    std::vector<int> cur;recurse(d,cur,0,argc>1?24:int(big.size()));
    for(int k=0;k<4;k++){
        std::cout<<"ROW "<<k<<" "<<tested[k]<<" "<<shortlist[k].size()<<" "<<relaxed[k]<<" "<<finals[k]<<" "<<hits[k]<<"\n";
    }
    if(!winner.empty()){std::cout<<"HIT "<<minterms;for(int u:winner)std::cout<<" "<<u;std::cout<<"\n";}
}
