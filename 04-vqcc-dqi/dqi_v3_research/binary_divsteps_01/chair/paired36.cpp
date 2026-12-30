// SPDX-License-Identifier: Apache-2.0
// Paired GF(4096) product. Exact support searches for a specified family.
#include <cstdint>
#include <cassert>
#include <array>
#include <iostream>
#include <algorithm>
#include <vector>
namespace {
using U=uint64_t;
constexpr int N=4095;
int p[N],lg[N+1],tr[N]; // tr stores the GF64 coordinates of z+z^64
int red(int a){a%=N;return a<0?a+N:a;}
int mul(int a,int b){return a&&b?p[(lg[a]+lg[b])%N]:0;}
void initialize(){
    int v=1;
    for(int i=0;i<N;i++){assert(i==0||v!=1);p[i]=v;lg[v]=i;v=(v<<1)^((v&2048)?0x1053:0);}
    assert(v==1);
    int rep[N+1];std::fill(rep,rep+N+1,-1);
    for(int i=0;i<64;i++){
        int x=0;
        for(int j=0;j<6;j++)if(i>>j&1)x^=p[j*65];
        assert(rep[x]<0);rep[x]=i;
    }
    for(int i=0;i<N;i++){
        int y=p[i]^p[i*64%N];
        tr[i]=rep[y];assert(tr[i]>=0&&tr[i]<64);
    }
}
struct Pair{int a,b;};
using S=std::array<Pair,11>;
S spec(int r,int target){
    S f{};int n=0;
    for(int x=1;x<4096;x*=2)for(int y=1;y<4096;y*=2)
        if((x+r*y-target-r)%13==0&&(x!=target||y!=1))f[n++]={x,y};
    assert(n==10);f[n]={target,1};return f;
}
using Atoms=std::array<Pair,4>;
bool good(const S& f,const Atoms& terms,int length=4){
    // Basis of the columns over GF(4096). The wanted row is last.
    int basis[11][11]{};bool known[11]{};
    for(int i=0;i<length;i++){
        int a=terms[i].a,b=terms[i].b;int coeff[11];
        for(int j=0;j<11;j++)coeff[j]=p[(a*f[j].a+b*f[j].b)%N];
        for(int j=0;j<11;j++){
            if(!coeff[j])continue;
            if(known[j]){
                int t=coeff[j];for(int k=j;k<11;k++)coeff[k]^=mul(t,basis[j][k]);
            }else{
                int v=p[red(-lg[coeff[j]])];for(int k=j;k<11;k++)basis[j][k]=mul(v,coeff[k]);
                if(j==10)return true;
                known[j]=true;break;
            }
        }
    }
    return false;
}
Pair frob(Pair a,int t){return {a.a*t%N,a.b*t%N};}
Atoms together(Pair a,Pair b){return {a,frob(a,64),b,frob(b,64)};}
struct Entry{U key;int owner;int next;};
constexpr int bits=22;
int hash64(U x){return (x*UINT64_C(0x9e3779b97f4a7c15))>>(64-bits);}
std::vector<int> head(1<<bits);
std::vector<Entry> bank;
std::array<U,12> masks(Pair a,const S& f){
    std::array<U,12> out{};
    for(int j=0;j<10;j++){
        int e=(a.a*f[j].a+a.b*f[j].b)%N;
        for(int k=0;k<12;k++)out[k]|=U(tr[(e+65*(k%6)+k/6)%N])<<(6*j);
    }
    return out;
}
void hit(int r,int kind,const Atoms&t){
    std::cout<<"HIT "<<r<<" "<<kind;
    for(auto g:t)std::cout<<" "<<g.a<<" "<<g.b;
    std::cout<<"\n";
}
[[maybe_unused]] void test(int r,bool fast){
    auto f=spec(r,1),h=spec(r,2);
    int pop=0,qfirst=0,qboth=0;
    for(int a=0;a<45;a++)for(int b=0;b<585;b++){
        Pair v{a,b};Atoms t{};
        for(int i=0;i<4;i++){t[i]=v;v=frob(v,8);}
        pop++;
        if(good(f,t)){
            qfirst++;
            if(good(h,t)&&qboth++==0)hit(r,4,t);
        }
    }
    std::fill(head.begin(),head.end(),-1);bank.clear();
    for(int i=0;i<325;i++){
        Pair v{i/65,i%65};assert(!good(f,together(v,v),2));
        auto w=masks(v,f);U g=0;
        for(int q=1;q<=4095;q++){
            g^=w[__builtin_ctz(q)];if(!g)continue;
            auto& prev=head[hash64(g)];bank.push_back({g,i,prev});prev=int(bank.size())-1;
        }
    }
    U n=0,nz=0,overlap=0,first=0,both=0;
    std::array<int,325> seen{};
    for(int a=0;a<(fast?3:315);a++)for(int b=0;b<4095;b++){
        Pair v{a,b};auto w=masks(v,f);n++;
        U g=w[0];
        for(int q=0;q<65;q++){
            if(q==64)g=w[6];else if(q)g^=w[6+__builtin_ctz(q)];
            if(!g)continue;
            nz++;
            for(int j=head[hash64(g)];j!=-1;j=bank[j].next){
                auto&e=bank[j];if(e.key!=g)continue;
                int id=e.owner;if(seen[id]==int(n))continue;
                seen[id]=n;overlap++;
                auto t=together({id/65,id%65},v);
                if(good(f,t)){
                    first++;
                    if(good(h,t)&&both++==0)hit(r,2,t);
                }
            }
        }
    }
    std::cout<<"ROW "<<r<<" "<<pop<<" "<<qfirst<<" "<<qboth<<" "<<bank.size()<<" "<<n<<" "<<nz<<" "<<overlap<<" "<<first<<" "<<both<<"\n"<<std::flush;
}
}
#ifndef PAIR36_UTILITIES
int main(int argc,char**){
    initialize();bank.reserve(325*4095);
    for(int r=1;r<=(argc>1?1:10);r++)test(r,argc>1);
}
#endif
