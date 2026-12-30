// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
using u64=uint64_t;
struct Mask {u64 x,y;};
extern "C" __declspec(dllexport) unsigned nearest(const Mask* m, const Mask* t,unsigned n,unsigned len,unsigned cutoff,unsigned cap,unsigned *out){
    auto [x,y]=*t;unsigned count=0;
    for(unsigned i=0;i<(1u<<(n-1));i++){
        if(i){auto [a,b]=m[1+__builtin_ctz(i)]; x^=a;y^=b;}
        unsigned d=__builtin_popcountll(x)+__builtin_popcountll(y);
        if(d<=cutoff || d>=len-cutoff){
            if(count<cap)out[count++]=((i^(i>>1))<<1)|(d>len/2);
        }
    }
    return count;
}
