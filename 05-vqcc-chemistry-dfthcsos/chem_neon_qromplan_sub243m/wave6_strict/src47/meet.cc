// SPDX-License-Identifier: Apache-2.0
// Test two subspaces in a 23-dimensional quotient. Each mask selects a free
// linear combination of output adjustments preserving the seven pivot rows.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <array>
using Row=uint32_t;
using Mat=std::array<Row,15>;
static int rank(const Mat& x,const Mat& y,int cap) {
    Row space[32]={};int n=0;
    for(auto M:{&x,&y})for(Row v:*M){
        while(v){
            int p=__builtin_ctz(v);
            if(!space[p]){space[p]=v;if(++n>cap)return n;break;}
            v^=space[p];
        }
    }
    return n;
}
extern "C" int pairsearch(const Row* in,int d,int n,int missing,int *a,int *b) {
    const int count=1<<std::min(n,10);
    if(d>31)return -1;
    std::vector<Mat> X(count),Y(count);
    for(int i=0;i<15;i++){X[0][i]=in[i];Y[0][i]=in[i+15];}
    for(int j=1;j<count;j++){
        int r=__builtin_ctz(j),p=j&(j-1);
        for(int i=0;i<15;i++){
            X[j][i]=X[p][i]^in[30+15*r+i];
            Y[j][i]=Y[p][i]^in[30+15*r+i];
        }
    }
    for(int i=0;i<count;i++)for(int j=0;j<count;j++){
        if(rank(X[i],Y[j],d-missing)<=d-missing){*a=i;*b=j;return 1;}
    }
    return 0;
}
