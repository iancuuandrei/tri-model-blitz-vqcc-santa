// SPDX-License-Identifier: Apache-2.0
// Output-first search for a basis of paired writes on up to 15 low masks.
// Fixed memory, one thread. No table of 2^(2L) low plane candidates.
#include <cstdint>
#include <cstring>
using I=uint32_t;
using W=uint64_t;
struct Span {
    W rows[480][8]{};
    int add(I s,I y,int m) {
        W t[8]{};
        while(y) {
            unsigned k=__builtin_ctz(y)*m; y&=y-1;
            t[k>>6]^=W(s)<<(k%64);
            if((k%64)+m>64)t[(k>>6)+1]^=W(s)>>(64-k%64);
        }
        for(int i=0;i<8;i++)while(t[i]){
            int k=64*i+__builtin_ctzll(t[i]);
            if(!rows[k][i]){memcpy(rows[k],t,64);return k;}
            for(int j=i;j<8;++j)t[j]^=rows[k][j];
        }
        return -1;
    }
};
static I draw(I& x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
extern "C" __declspec(dllexport) int cover(int m,int L,int d,I seed,const I* eq,
                       const uint16_t* truth,const uint8_t* ok,I* out,int attempts) {
    if(m<2||m>30||L<3||L>15||d<1||d>24||((m*L-d)&1))return -1;
    int need=(m*L-d)/2;
    I mask=(I(1)<<m)-1;
    for(int it=0;it<attempts;++it){
        Span matrix;
        int n=0;
        I start=draw(seed), step=draw(seed)|1;
        const I num=m<=18?(1u<<m):262144u;
        for(I k=0;k<num;++k){
            I s=(start+k*step)&mask;
            if(!s)continue;
            I rows[16]{};
            for(int l=0;l<d;l++){
                I v=0;
                for(int j=0;j<L;j++)v|=__builtin_parity(eq[l*L+j]&s)<<j;
                while(v){
                    int j=__builtin_ctz(v);
                    if(!rows[j]){rows[j]=v;break;}
                    v^=rows[j];
                }
            }
            I b[16]{},z=0;
            for(int j=0;j<L;j++)if(!rows[j]){
                I v=1u<<j;
                for(int h=j-1;h>=0;--h)if(__builtin_parity(v&rows[h]))v|=1u<<h;
                b[z++]=v;
            }
            if(z<2)continue;
            I vals[32]{};
            for(I j=1;j<32&&j<(1u<<z);++j)vals[j]=vals[j&(j-1)]^b[__builtin_ctz(j)];
            I lim=z>=5?32:1u<<z;
            for(I i=1;i<lim;++i)for(I j=i+1;j<lim;++j){
                I x=vals[i],y=vals[j];
                if((x^y)<y||!ok[truth[x]&truth[y]])continue;
                int a=matrix.add(s,x,m);if(a<0)continue;
                if(matrix.add(s,y,m)<0){memset(matrix.rows[a],0,64);continue;}
                out[3*n]=s;out[3*n+1]=x;out[3*n+2]=y;
                if(++n==need)return n;
            }
        }
    }
    return 0;
}

