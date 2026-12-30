// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <random>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif
using u=uint64_t;
struct Col{
    u a,b,c;
    Col operator&(const Col&m)const{return {a&m.a,b&m.b,c&m.c};}
    Col& operator^=(const Col&m){a^=m.a;b^=m.b;c^=m.c;return *this;}
    int low()const{return a?__builtin_ctzll(a):b?64+__builtin_ctzll(b):c?128+__builtin_ctzll(c):192;}
};
Col X[31];
inline Col val(unsigned mask){Col c={};while(mask){c^=X[__builtin_ctz(mask)];mask&=mask-1;}return c;}
struct Matrix{
    Col p[192];int present[192]={};int gen=0;
    bool add(Col x,bool store=true){
        for(int i=x.low();i<192;i=x.low()){
            if(present[i]!=gen){
                if(store){p[i]=x;present[i]=gen;}
                return false;
            }
            x^=p[i];
        }
        return true;
    }
};
int main(int argc,char**argv){
    if(argc!=4)return 2;
    FILE*f=fopen(argv[1],"rb");if(!f||fread(X,sizeof(X),1,f)!=1)return 1;fclose(f);
    unsigned seed=atoi(argv[2]);int limit=atoi(argv[3]);
    const Col target={(1ull<<63)-1,0,0};
    std::mt19937 rnd(seed);
    Matrix A;
    unsigned sel[3]{};
    for(int j=0;j<limit;j++){
        A.gen++;
        for(auto c:X)A.add(c);
        for(int i=0;i<3;i++){
            sel[i]=rnd()&0x7fffffffu;
            auto L=val(sel[i]);
            for(int k=1;k<=30;k++)A.add(X[k]&L);
        }
        if(A.add(target,false)){
            printf("%d %u %u %u",j,sel[0],sel[1],sel[2]);
#ifdef _WIN32
            PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
            printf(" %llu",(unsigned long long)p.PeakWorkingSetSize);
#endif
            puts("");return 0;
        }
    }
    puts("none");return 0;
}
