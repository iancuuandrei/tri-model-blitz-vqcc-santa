// SPDX-License-Identifier: Apache-2.0
// Triangular reversible substitutions for a partially specified sign.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstdio>
using U=uint64_t;
struct Basis {
    U p[64],c[64];
    Basis(){std::fill(p,p+64,0);std::fill(c,c+64,0);}
    U reduce(U x,U& z) const {
        while(x){int i=__builtin_ctzll(x);if(!p[i])break;x^=p[i];z^=c[i];}
        return x;
    }
    void add(U x,U z){
        x=reduce(x,z);
        if(x){int i=__builtin_ctzll(x);p[i]=x;c[i]=z;}
    }
};
static int rank2(U t){
    unsigned p[7]={},x[7]={},r=0;
    for(int i=0,k=7;i<6;i++)for(int j=i+1;j<6;j++,k++)if(t>>k&1){x[i]|=1<<j;x[j]|=1<<i;}
    for(unsigned a:x)while(a){int i=__builtin_ctz(a);if(!p[i]){p[i]=a;r++;break;}a^=p[i];}
    return r/2;
}
int main(){
    U valid,y,in[6]={};
    if(scanf("%llu%llu",&valid,&y)!=2)return 1;
    for(int i=0;i<64;i++)if(valid>>i&1)for(int j=0;j<6;j++)if(i>>j&1)in[j]|=U(1)<<i;
    std::vector<std::pair<int,int>> pairs={{0,0}};
    for(int a=1;a<64;a++)for(int b=a+1;b<64;b++)if((a^b)>b)pairs.push_back({a,b});
    auto func=[](int a,U* p){U v=0;while(a){v^=p[__builtin_ctz(a)];a&=a-1;}return v;};
    int best=99;
    for(auto [a,b]:pairs){
        U prod=func(a,in)&func(b,in);
        for(int v=(!a?0:1);v<(!a?1:64);v++){
            if(__builtin_parity(v&a)||__builtin_parity(v&b))continue;
            U x[6],X[64]={};
            for(int j=0;j<6;j++)x[j]=in[j]^((v>>j&1)?prod:0);
            for(int j=1;j<64;j++)X[j]=func(j,x);
            for(auto [c,d]:pairs){
                U g=X[c]&X[d];
                if(!c)continue;
                for(int w=1;w<64;w++){
                    if(__builtin_parity(w&c)||__builtin_parity(w&d))continue;
                    U z[6];Basis bas;
                    bas.add(valid,1);
                    for(int j=0;j<6;j++){
                        z[j]=x[j]^((w>>j&1)?g:0);
                        bas.add(z[j],U(2)<<j);
                    }
                    for(int i=0,k=7;i<6;i++)for(int j=i+1;j<6;j++,k++)bas.add(z[i]&z[j],U(1)<<k);
                    U out=0;
                    if(bas.reduce(y,out))continue;
                    int cost=(a?2:0)+2+rank2(out);
                    if(cost<best){
                        best=cost;printf("%d %d %d %d %d %d %d %llu\n",best,a,b,v,c,d,w,out);fflush(stdout);
                    }
                }
            }
        }
    }
}
