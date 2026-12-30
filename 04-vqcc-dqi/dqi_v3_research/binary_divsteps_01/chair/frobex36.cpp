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
U hist[14]{},survive[14]{},shown[14]{};
I lookup[4096]{};
void recurse(const Basis& d,std::vector<int>& cur,int i,int count){
    if(cur.size()==3){
        Basis e=d;
        for(int k=0;k<12;k++){
            e.add(targets[k]);
            if(e.rank-d.rank>=7)break;
        }
        int gap=e.rank-d.rank;hist[gap]++;
        if(gap<=5){
            Basis f=d;int extra=0;
            for(int j=1;j<4096;j++)if(!e.reduce(lookup[j])){
                if(d.reduce(lookup[j]))extra++;
                f.add(lookup[j]);
            }
            if(f.rank==e.rank)survive[gap]++;
            if((shown[gap]++<32||f.rank==e.rank)&&gap<=5&&shown[gap]<200){
                std::cout<<"RELAXED";for(int j:cur)std::cout<<" "<<bl[j];
                std::cout<<" "<<d.rank<<" "<<gap<<" "<<extra<<" "<<f.rank-d.rank<<"\n";
            }
        }
        return;
    }
    for(int j=i;j<count;j++){
        Basis a=d;include(a,big[j]);cur.push_back(j);recurse(a,cur,j+1,count);cur.pop_back();
    }
}
int main(int argc,char**){
    setup();
    for(int j=1;j<=4095;j++)lookup[j]=lift(j);
    Basis d;
    std::vector<int> cur;recurse(d,cur,0,argc>1?24:int(big.size()));
    for(int k=0;k<=7;k++)std::cout<<"DEFICIT "<<k<<" "<<hist[k]<<" "<<survive[k]<<"\n";
}
