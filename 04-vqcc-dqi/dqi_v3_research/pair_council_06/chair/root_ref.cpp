// SPDX-License-Identifier: Apache-2.0
#include "../../pair_council_05/chair/tree.cpp"
// Independent R5 polynomial reference. Only data consumed by the circuit is N and D.
extern "C" __declspec(dllexport) int start_root(int count,const F *entries,F *parent,unsigned char *pkt,unsigned char *k,F *value){
    using namespace bin_tree;
    setup();
    for(int lane=0;lane<count;lane++,entries+=70,parent+=70,pkt+=107,k++,value+=2){
        F S[70]{};
        if(startS(1,entries,S)||startD(1,S,parent+35))return 1;
        Node v,child[2];v.r=35;v.d[35]=1;
        for(int i=0;i<35;i++)v.d[i]=parent[35+i];
        for(int i=0;i<35;i++)for(int j=0;j<=i;j++)v.n[34-i]^=mul(S[j],v.d[35-i+j]);
        std::copy(v.n.c,v.n.c+35,parent);
        int b=split(v,child,11);
        Record code;encode(code,child,b,1);
        std::copy(code.data,code.data+107,pkt);
        const auto &r=child[b-1];
        *k=r.id?r.r:0;
        value[0]=0;value[1]=1;
        if(r.id)for(int j=0;j<r.r;j++){
            value[0]^=r.n[j];value[1]^=r.d[j];
        }
    }
    return 0;
}
