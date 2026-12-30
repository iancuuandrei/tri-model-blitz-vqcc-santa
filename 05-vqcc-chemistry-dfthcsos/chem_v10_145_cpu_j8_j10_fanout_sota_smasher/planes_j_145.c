// SPDX-License-Identifier: Apache-2.0
// Paired-plane cover in a random slice of the right kernel, m <= 64.
#include <stdint.h>
#include <string.h>
typedef uint64_t U;
static U sample(U *s) {
    U x=*s;
    x^=x<<13; x^=x>>7; x^=x<<17;
    return *s=x;
}
static U contract(int y, int l, const U *p){
    U r=0;
    for(;y;y&=y-1) r^=p[__builtin_ctz(y)];
    return r;
}
static int add(U *v,U *basis,int words){
    for(int i=words-1;i>=0;i--)while(v[i]){
        int p=64*i+63-__builtin_clzll(v[i]);
        U *b=basis+words*p;
        if(!b[i]){
            memcpy(b,v,words*sizeof(U));return p;
        }
        for(int j=0;j<=i;j++)v[j]^=b[j];
    }
    return -1;
}
static int column(U mask,int a,int m,U* basis,int words){
    U v[16]={0};
    for(;a;a&=a-1){
        int p=__builtin_ctz(a)*m;
        v[p/64]^=mask<<(p%64);
        if(p%64)v[p/64+1]^=mask>>(64-p%64);
    }
    return add(v,basis,words);
}
__declspec(dllexport) int solve(int m,int l,int dt,const U *phi,U seed,int maxiter,
      const uint16_t *val,const uint8_t *ok,U *out){
    if(m<2||m>64||l<2||l>15||dt<0||dt>64||((m*l-dt)&1))return -1;
    U basis[960*15]={0};
    int words=(m*l+63)/64, n=0,lim=(1<<l)-1;
    for(int t=0;t<maxiter;t++){
        int a=1+sample(&seed)%lim,b=1+sample(&seed)%lim;
        if(a==b || !ok[val[a]&val[b]]) continue;
        U eq[64]={0};int r=0;
        for(int i=0;i<dt;i++)for(int j=0;j<2;j++){
            U x=contract(j?a:b,l,phi+l*i);
            while(x){
                int h=63-__builtin_clzll(x);
                if(!eq[h]){eq[h]=x;r++;break;}
                x^=eq[h];
            }
        }
        if(r==m)continue;
        U s=sample(&seed) & (~(U)0>>(64-m));
        for(int i=0;i<m;i++)if(eq[i] && __builtin_parityll(s&eq[i]))s^=(U)1<<i;
        if(!s)continue;
        int p=column(s,a,m,basis,words);
        if(p<0)continue;
        if(column(s,b,m,basis,words)<0){
            memset(basis+p*words,0,words*sizeof(U));continue;
        }
        out[3*n]=s;out[3*n+1]=a;out[3*n+2]=b;
        n++;
        if(n*2==m*l-dt)return n;
    }
    return 0;
}
