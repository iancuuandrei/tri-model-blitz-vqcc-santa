// SPDX-License-Identifier: Apache-2.0
// Seek the 64-residue power-of-two grid within the central signed layer.
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <windows.h>
#include <psapi.h>
using U=uint64_t;
struct B {U a,b,c,d;};
B add(B v,int k){
    auto r=[&](U x){return (x<<k)|(x>>(64-k));};
    return {v.a|(1ull<<k),v.b|r(v.a),v.c|r(v.b),v.d|r(v.c)};
}
long long tested=0;int data[8],high=0,count=0;
void visit(B z,int j,int lo){
    for(int u=lo;u<=64-8+j;u++){
        B w=add(z,u);data[j]=u;
        if(j==7){
            ++tested;
            int k=__builtin_popcountll(w.d);
            if(k>high||k==64){
                printf("ordered %lld support %d offsets",tested,k);
                for(auto x:data)printf(" %d",x);
                printf(" sec %.4f\n",clock()/double(CLOCKS_PER_SEC));fflush(stdout);
                high=k;if(k==64)count++;
            }
        }else{
            if(j==6&&__builtin_popcountll(w.c)<32)continue;
            visit(w,j+1,u+1);
        }
    }
}
int main(){
    data[0]=0;data[1]=1;visit(add({1,0,0,0},1),2,2);
    PROCESS_MEMORY_COUNTERS pp{};GetProcessMemoryInfo(GetCurrentProcess(),&pp,sizeof(pp));
    printf("sets %lld best %d full %d peak %llu\n",tested,high,count,(unsigned long long)pp.PeakWorkingSetSize);
}
