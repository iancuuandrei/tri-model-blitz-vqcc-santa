// SPDX-License-Identifier: Apache-2.0
// Difference-pair cover for additive fibers over GF(64). Integer-only finite certificate.
#include <cassert>
#include "../../pair_council_03/chair/dual.cpp"
extern "C" __declspec(dllexport) int cover(int k,int count,const F *basis,const F *elem,unsigned char *hit,int*steps){
    init();assert(1<=k&&k<=5);
    int left[65]{},missing=65*4094;
    for(int i=0;i<65;i++)left[i]=4094;
    for(int row=0;row<count && missing;row++,basis+=k-1){
        *steps=row+1;
        F t[4096];
        for(int i=0;i<4096;i++)t[i]=F(i);
        bool dependent=false;
        for(int j=0;j<k-1;j++){
            F z=t[basis[j]];
            if(!z){dependent=true;break;}
            for(F& u:t)u=mul(u,u^z);
        }
        if(dependent)continue;
        bool seen[4096]{};F img[4096];int m=0;
        for(auto u:t)if(!seen[u]){img[m++]=u;seen[u]=true;}
        if(m!=(4096>>(k-1)))return -1;
        for(int i=0;i<65;i++)if(left[i]){
            F h=ex[i];auto s=hit+4096*i;
            for(int j=1;j<64 && left[i];j++){
                F r=t[elem[j]];if(!r)continue;
                F z=r^mul(h,si[r]);if(!z||!seen[z])continue;
                if(mul(r,r^z)!=h)return -2;
                for(int l=0;l<m;l++){
                    F p=mul(img[l],img[l]^z);
                    if(p && p!=h && !s[p]){
                        s[p]=1;
                        missing--;left[i]--;
                    }
                }
            }
        }
    }
    return missing;
}
