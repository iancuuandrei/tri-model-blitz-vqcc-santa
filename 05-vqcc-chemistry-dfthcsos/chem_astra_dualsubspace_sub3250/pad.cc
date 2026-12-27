// SPDX-License-Identifier: Apache-2.0
// Check 32 free choices of parity for the truncated 153rd bank. The 30
// residual word bits are updated together with the high-high contributions
// of the chosen 96 output planes. A separate exact solve checks each winner.
#include <cstdint>
#include <bit>
#include <vector>
#include <cstddef>
using u=uint32_t;
extern "C" int pad(const u*edge,u goal,u*out){
    constexpr int block=13,cap=1<<block;
    std::vector<u> v(32*cap);
    for(int i=0;i<32;i++)for(int j=1;j<cap;j++)
        v[i*cap+j]=v[i*cap+(j&(j-1))]^(i==__builtin_ctz(j)?0:edge[i*32+__builtin_ctz(j)]);
    u x=0,par=goal;
    if(!par){*out=0;return 1;}
    for(u b=0;b<(1u<<(32-block));b++){
        const u hi=(b^(b>>1))<<block;
        u ext[block];
        for(int i=0;i<block;i++){
            u c=edge[i*32+i];
            for(u z=hi;z;z&=z-1)c^=edge[i*32+__builtin_ctz(z)];
            ext[i]=c;
        }
        for(u t=1;t<cap;t++){
            int i=__builtin_ctz(t);
            par^=ext[i]^v[cap*i+(x&(cap-1))];
            x^=(1u<<i);
            if(!par){*out=x;return 1;}
        }
        if(b+1==(1u<<(32-block)))break;
        int i=block+__builtin_ctz(b+1);
        par^=edge[i*32+i];
        for(u z=x&~(1u<<i);z;z&=z-1)par^=edge[i*32+__builtin_ctz(z)];
        x^=(1u<<i);
        if(!par){*out=x;return 1;}
    }
    return 0;
}
