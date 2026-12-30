// SPDX-License-Identifier: Apache-2.0
#include "selector.cpp"
// Value-only reference to the alternative ordered map (a,b), loaded separately from the s,p case.
extern "C" __declspec(dllexport) int choice_ab(int count,int r,const F *input,const F *lo,F *target){
    init();
    for(int i=0;i<count;++i,input+=r,target+=2){
        if(!input[0]&&!input[1])continue;
        int need=input[0]?2:1;
        for(int j=1+int(lo[i]);need&&j<4096;++j){
            F v=1;
            for(int t=r-1;t>=0;--t)v=mul(v,F(j))^input[t];
            if(!v){target[2-need]^=F(j);--need;}
        }
        if(need)return 1;
    }
    return 0;
}
