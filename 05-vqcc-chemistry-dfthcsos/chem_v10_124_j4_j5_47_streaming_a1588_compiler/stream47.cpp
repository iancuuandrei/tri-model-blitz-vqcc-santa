// SPDX-License-Identifier: Apache-2.0
// Single-threaded x64 cut synthesis. Vectors are little-endian pairs of limbs.
#include <cstdint>
using U = unsigned __int128;
using W = uint64_t;
struct Space {
    U row[128]{}, mask[128]{};
    bool insert(U &x,U &m) {
        while(x) {
            W hi=x>>64;
            unsigned i=hi?127-__builtin_clzll(hi):63-__builtin_clzll((W)x);
            if(!row[i]) {row[i]=x;mask[i]=m;return true;}
            x^=row[i];m^=mask[i];
        }
        return false;
    }
    U reduce(U x) const {
        U v=0;
        while(x) {
            W hi=x>>64;
            unsigned i=hi?127-__builtin_clzll(hi):63-__builtin_clzll((W)x);
            if(row[i]) x^=row[i];
            else {v|=U(1)<<i;x^=U(1)<<i;}
        }
        return v;
    }
};
static W next64(W &x) {
    x^=x<<13;x^=x>>7;x^=x<<17;
    return x;
}
static U readpair(const W* p){return (U(p[1])<<64)|p[0];}
static void put(W* p,U x){p[0]=W(x);p[1]=W(x>>64);}
// For random a solve b -> (a & b) mod (live + targets). Any kernel
// vector with a product outside live advances the requested intersection.
extern "C" __declspec(dllexport) int grow(const W* src,int n,int count,
                                          W seed,int tries,W* out) {
    if(n<2||n>=128||count<=n||seed==0)return -1;
    U wires[128];
    Space live;
    for(int i=0;i<n;++i){
        U x=wires[i]=readpair(src+2*i),m=0;
        if(!live.insert(x,m)) return -2;
    }
    Space goal=live;
    for(int i=n;i<count;++i){U x=readpair(src+2*i),m=0;goal.insert(x,m);}
    for(int t=1;t<=tries;++t){
        U a=next64(seed);a|=U(next64(seed))<<64;
        a&=(U(1)<<n)-2;
        U av=0;
        for(int i=1;i<n;++i)if((a>>i)&1)av^=wires[i];
        Space b;
        int offset=next64(seed)%(n-1);
        for(int l=0;l<n-1;++l){
            int i=1+(l+offset)%(n-1);
            U z=goal.reduce(av&wires[i]),m=U(1)<<i;
            if(b.insert(z,m))continue;
            U bv=0;
            for(int j=1;j<n;++j)if((m>>j)&1)bv^=wires[j];
            U p=av&bv;
            if(!live.reduce(p))continue;
            put(out,a);put(out+2,m);put(out+4,p);
            return t;
        }
    }
    return 0;
}

