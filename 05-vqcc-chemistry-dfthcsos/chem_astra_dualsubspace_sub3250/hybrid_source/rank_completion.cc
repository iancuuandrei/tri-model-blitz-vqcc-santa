// SPDX-License-Identifier: Apache-2.0
// Seek a small-rank completion in the quotient left by four blocks. Each
// trial fixes a low subspace and solves for its high coefficients linearly.
#include <cstdint>
#include <random>
#include <cstring>
#include <cassert>
using U=__uint128_t;
using z=uint64_t;
inline int lo(U x){return z(x)?__builtin_ctzll(z(x)):64+__builtin_ctzll(z(x>>64));}
extern "C" int complete(int cols,int rank,int tries,const z*raw,z seed,unsigned*answer){
    assert(cols<=17&&rank*cols<=120);
    U E[15][17]{};
    for(int i=0;i<15;i++)for(int j=0;j<cols;j++){
        E[i][j]=(U(raw[1])<<64)|raw[0];raw+=2;
    }
    const U goal=(U(raw[1])<<64)|raw[0];
    std::mt19937_64 rnd(seed);
    U X[8][17]{};
    // Draw the left operands directly, and solve the quotient system. A
    // Gray walk on a new random offset changes one whole operand at a time.
    unsigned A[8]{};
    for(int t=0;t<tries;t++){
        int which=t%rank;
        if(t<rank){
            A[t]=rnd()&32767;
            for(int m=A[t];m;m&=m-1)for(int j=0;j<cols;j++)X[t][j]^=E[__builtin_ctz(m)][j];
            if(t+1<rank)continue;
        }else{
            int i=rnd()%15;A[which]^=1<<i;
            for(int j=0;j<cols;j++)X[which][j]^=E[i][j];
        }
        U B[128]{},tag[128];
        for(int i=0;i<rank;i++)for(int j=0;j<cols;j++){
            U v=X[i][j],a=U(1)<<(i*cols+j);
            while(v){
                int p=lo(v);
                if(!B[p]){B[p]=v;tag[p]=a;break;}
                v^=B[p];a^=tag[p];
            }
        }
        U v=goal,u=0;
        while(v){
            int p=lo(v);if(!B[p])break;
            v^=B[p];u^=tag[p];
        }
        if(!v){
            for(int i=0;i<rank;i++){
                answer[2*i]=A[i];answer[2*i+1]=(u>>(cols*i))&((1<<cols)-1);
            }
            return t+1;
        }
    }
    return 0;
}
