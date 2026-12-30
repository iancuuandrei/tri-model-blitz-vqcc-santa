// SPDX-License-Identifier: Apache-2.0
// The quotient coordinates of a product are bilinear in the masks.
// For a fixed left operand enumerate the kernel on the right operand.
#include <cstdint>
#include <cstdio>
#include <cassert>
#include <cstdlib>
using U=std::uint64_t;
struct Space{
    U rows[64]={};
    void put(U a){
        while(a){
            int i=63-__builtin_clzll(a);
            if(!rows[i]){rows[i]=a;return;}
            a^=rows[i];
        }
    }
    U rem(U x)const{
        for(int i=63;i>=0;i--)if(x>>i&1)x^=rows[i];
        return x;
    }
};
int main(){
    int n,m,id;unsigned long long z;
    while(std::scanf("%d%d%d",&id,&n,&m)==3){
        assert(n>0&&n<=21&&m>=0&&m<=64);
        Space T;U a[22]={};
        for(int j=0;j<n+m;j++){
            if(std::scanf("%llx",&z)!=1)std::abort();
            T.put(z);if(j<n)a[j]=z;
        }
        U init[22][22]={},row[22]={};
        for(int i=0;i<n;++i)for(int j=0;j<n;++j)init[i][j]=T.rem(a[i]&a[j]);
        int hits=0;
        for(int s=1;s<(1<<n);++s){
            int j=__builtin_ctz(s),u=s^(s>>1);
            U pivot[64]={};
            int arg[64]={},ker[22]={},d=0;
            for(int i=0;i<n;i++){
                U x=row[i]^=init[i][j];int v=1<<i;
                while(x){
                    int h=63-__builtin_clzll(x);
                    if(!pivot[h]){pivot[h]=x;arg[h]=v;break;}
                    v^=arg[h];x^=pivot[h];
                }
                if(!x)ker[d++]=v;
            }
            if(d<=1)continue;
            int b=0;
            for(int j2=1;j2<(1<<d);j2++){
                b^=ker[__builtin_ctz(j2)];
                if(u<b&&b<(u^b)){
                    ++hits;std::printf("%d %d %d\n",id,u,b);
                }
            }
        }
        std::printf("%d %d 0\n",id,hits);
    }
}
