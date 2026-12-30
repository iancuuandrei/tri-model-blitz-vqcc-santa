// SPDX-License-Identifier: Apache-2.0
// Value-only reference to s,p. No output coefficients of C are accessible.
#include "../../pair_council_03/chair/locator.cpp"
extern "C" __declspec(dllexport) int choice_xor(int count,int r,const F *input,const F *lo,F *target){
    init();
    for(int i=0;i<count;++i,input+=r,target+=2){
        if(!input[0]&&!input[1])continue;
        int need=input[0]?2:1;
        F s=0,p=0;
        for(int j=1+int(lo[i]);need&&j<4096;++j){
            F v=1;
            for(int t=r-1;t>=0;--t)v=mul(v,F(j))^input[t];
            if(!v){p=mul(s,F(j));s^=F(j);--need;}
        }
        if(need)return 1;
        target[0]^=s;target[1]^=p;
    }
    return 0;
}
