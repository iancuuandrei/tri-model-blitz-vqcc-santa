// SPDX-License-Identifier: Apache-2.0
// Constraint elimination on a partially observed H-by-L matrix.
// DSU edge potentials subtract an arbitrary separable function u(h)+v(l).
// Each leftover cycle contributes a 35-bit obstruction.
#include <cstdint>
#include <numeric>
#include <algorithm>
#include <cassert>
using W=uint64_t;
struct Node {int parent;W offset;};
static int find(Node* p,int i) {
    if(p[i].parent==i)return i;
    const int q=p[i].parent;
    int r=find(p,q);
    p[i].offset^=p[q].offset;
    return p[i].parent=r;
}
extern "C" int ranks(int count,const uint16_t* maps,int width,const W* table,uint8_t* results) {
    int last=0;
    for(int it=0;it<count;it++) {
        const auto m=maps+1219*it;
        const int low=1<<width,n=low+(2048>>width);
        int all[2048][2];
        int used=0;
        for(int i=0;i<1219;i++) {
            all[i][0]=m[i]&(low-1); all[i][1]=low+(m[i]>>width);
        }
        for(int k=0;k<15;k++) {
            Node p[300];W basis[35]={};
            for(int i=0;i<n;i++)p[i]={i,0};
            int r=0;
            for(int i=0;i<1219;i++){
                int a=all[i][0],b=all[i][1];
                int x=find(p,a),y=find(p,b);
                W v=table[1219*k+i]^p[a].offset^p[b].offset;
                if(x!=y){p[x]={y,v};continue;}
                while(v){
                    int j=__builtin_ctzll(v);
                    if(!basis[j]){basis[j]=v;r++;break;}
                    v^=basis[j];
                }
            }
            results[it*15+k]=r;
            last+=r;
        }
    }
    return last;
}
