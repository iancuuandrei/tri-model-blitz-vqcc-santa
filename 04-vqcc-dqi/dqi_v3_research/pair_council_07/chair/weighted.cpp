// SPDX-License-Identifier: Apache-2.0
#include "../../pair_council_06/chair/norm.cpp"
// Inverse from a restored h9 record. Recover the weighted polynomial pair, with no side information.
extern "C" __declspec(dllexport) int unweight9(int count,const F *h9,const F *elem,F *out){
    using namespace norms;
    init();
    for(int k=0;k<count;k++,h9+=70,out+=70){
        Node z;z.d[0]=1;
        for(int p=0;p<35;){
            int end=p+1,id=h9[p]>>3;
            while(end<35 && (h9[end]>>3)==id)end++;
            Node y;y.r=end-p;y.d[y.r]=1;
            for(int i=0;i<y.r;i++){y.d[i]=elem[h9[p+i]&7];y.n[i]=elem[h9[35+p+i]];}
            shift(y,elem[id<<3]);append(z,y);p=end;
        }
        if(z.r!=35)return 1;
        std::copy(z.n.c,z.n.c+35,out);
        std::copy(z.d.c,z.d.c+35,out+35);
    }
    return 0;
}
