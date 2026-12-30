// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstdint>
#include <utility>
#include <random>
#include <algorithm>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif
using u=uint64_t;
struct Col{ u d[4]; Col& operator^=(const Col&c){for(int i=0;i<4;i++)d[i]^=c.d[i];return *this;} };
Col X[31];
inline Col val(unsigned mask){Col c={};while(mask){c^=X[__builtin_ctz(mask)];mask&=mask-1;}return c;}
struct Leaf{int score;unsigned mask;};
Leaf fit(const Col&t,bool inv){
    u rest=(t.d[0]^(inv?~u{}:u{}))&((1ull<<63)-1);
    // Basis with a known linear/constant splitter. A direction
    // supported off the active leaf has zero effect.
    int n=__builtin_popcountll(rest);
    u piv[64]={};unsigned tag[64],deps[31];int N=0;
    for(int i=0;i<31;i++){
        u a=rest&X[i].d[0];unsigned b=1u<<i;
        while(a){
            int p=__builtin_ctzll(a);
            if(!piv[p]){piv[p]=a;tag[p]=b;break;}
            a^=piv[p];b^=tag[p];
        }
        if(!a)deps[N++]=b;
    }
    Leaf best{999,0};
    unsigned q=0;Col C=X[0];
    for(int j=1;j<(1<<std::min(N,10));j++){
        auto z=deps[__builtin_ctz(j)];q^=z;C^=val(z);
        int score=0,bad=0;
        for(int i=0;i<4;i++){
            u c=t.d[i]^(inv?~u{}:u{});
            score+=__builtin_popcountll(c&C.d[i]);
            bad+=__builtin_popcountll(c&X[0].d[i]&~C.d[i]);
        }
        if(bad>0 && score<best.score)best={score,q};
    }
    return best;
}
int main(int argc,char**argv){
    if(argc!=4)return 2;
    FILE*f=fopen(argv[1],"rb");if(!f||fread(X,sizeof(X),1,f)!=1)return 1;fclose(f);
    std::mt19937 rng(27466);
    FILE*g=fopen(argv[2],"w");if(!g)return 3;
    int best=150,tot=0;
    const int iters=atoi(argv[3]);
    for(int j=0;j<iters;j++){
        unsigned a=rng()&0x7fffffffu;if(a<2)continue;
        Col T=val(a);int cnt=__builtin_popcountll(T.d[0]&((1ull<<63)-1));
        if(cnt<26||cnt>37)continue;
        // First test the more constrained leaf.
        Leaf L=fit(T,cnt<32);if(L.score>=999)continue;
        Leaf R=fit(T,cnt>=32);if(R.score>=999)continue;
        if(cnt<32)std::swap(L,R);
        int s=L.score+R.score;tot++;
        if(s<139){
            fprintf(g,"%d %u %u %u\n",s,1u^R.mask,a,L.mask^R.mask);
            if(s<best){best=s;printf("post search at %d: %d\n",j,best);fflush(stdout);}
        }
    }
    fclose(g);printf("trials %d both-active %d best %d\n",iters,tot,best);
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
    printf("peak %llu\n",(unsigned long long)p.PeakWorkingSetSize);
#endif
}
