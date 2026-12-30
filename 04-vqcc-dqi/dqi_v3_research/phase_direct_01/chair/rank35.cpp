// SPDX-License-Identifier: Apache-2.0
// Local rank test on explicit public columns. No simulator inputs consumed.
#include <cstdint>
#include <algorithm>
using u=std::uint16_t;
extern "C" __declspec(dllexport) int rank35(unsigned count,unsigned weight,
    unsigned cut,const u *support,const u *mat,const u *log,const u *exp,
    const u *inv,u *results) {
    if(weight>35 || cut>35 || !cut) return 1;
    for(unsigned b=0;b<count;++b){
        u basis[35][35]={};unsigned rank=0;
        for(unsigned j=0;j<35;++j){
            u row[35];
            for(unsigned k=0;k<weight;++k){
                const unsigned x=support[b*weight+k];
                if (!x || x>4095) return 2;
                row[k]=mat[4096*j+x];
            }
            for(unsigned i=0;i<weight;++i){
                if(!row[i]) continue;
                if(!basis[i][i]){
                    const unsigned scale=log[inv[row[i]]];
                    for(unsigned k=i;k<weight;++k) basis[i][k]=exp[scale+log[row[k]]];
                    ++rank;break;
                }
                const unsigned a=log[row[i]];
                for(unsigned k=i+1;k<weight;++k)row[k]^=exp[a+log[basis[i][k]]];
            }
            if(j+1==cut) results[2*b]=rank;
            if(rank==weight && j+1>=cut)break;
        }
        results[2*b+1]=rank;
    }
    return 0;
}
