// SPDX-License-Identifier: Apache-2.0
// Test all 1024 parity shears on the top selection bit. B and D are the
// base matrix and constrained completion of the derivative along bit 10.
#include <cstdint>
#include <bit>
using u=uint16_t;
extern "C" void price(const u*B,const u*D,int n,int*cost) {
    for(int m=0;m<1024;m++){
        unsigned l=0;
        for(int j=0;j<16;j++)l|=__builtin_parity(m&j)<<j;
        u v[64];
        for(int h=0;h<64;h++) v[h]=u(l^(-__builtin_parity((m>>4)&h)));
        int products=0;
        for(int t=0;t<n;t++){
            u rows[16]{};int rank=0;
            auto at=[&](int h){int i=64*t+h;return u(B[i]^(D[i]&v[h]));};
            u y=at(0);
            for(int i=1;i<64;i++){
                u x=at(i)^y;
                x^=u(-(x&1));
                while(x){
                    int j=__builtin_ctz(x);
                    if(!rows[j]){rows[j]=x;rank++;break;}
                    x^=rows[j];
                }
                if(rank==15)break;
            }
            products+=(rank+1)/2;
        }
        cost[m]=products;
    }
}
