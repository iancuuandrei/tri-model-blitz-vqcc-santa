// SPDX-License-Identifier: Apache-2.0
#include "../../pair_council_05/chair/tree.cpp"
// References for a linearized coordinate system of the amplitude register.
// No mask is supplied to the measured gate schedules. The Q model is classical.
namespace cart {
using namespace bin_tree;
F root(F x){return x?ex[(2048*lg[x])%4095]:0;}
void chart(const Node &v,const bin_tree::Poly &M,F *out){
    F E[18]{},S[17]{},A[18]{},B[18]{};B[17]=1;
    for(int i=0;i<18;i++){
        A[i]=root(v.d[2*i]);E[i]=root(M[2*i]);
        if(i<17){B[i]=root(v.d[2*i+1]);S[i]=root(M[2*i+1]);}
    }
    out[34]=E[17];
    for(int i=0;i<17;i++){
        F z=M[17+i];out[17+i]=S[i];
        for(int j=i;j<18;j++)z^=mul(E[j],B[17+i-j]);
        for(int j=i;j<17;j++)z^=mul(S[j],A[17+i-j]);
        out[i]=z;
    }
}
}
extern "C" __declspec(dllexport) int chart_trial(int count,const F *entries,F *parent,F *masked,F *ref,F *small,I *stats){
    using namespace bin_tree;
    setup();
    for(int k=0;k<count;k++,entries+=70,parent+=70,ref+=35,masked+=35,small+=17){
        F S[70]{};
        if(startS(1,entries,S)||startD(1,S,parent+35))return 1;
        Node v,child[2];v.r=35;v.d[35]=1;
        for(int i=0;i<35;i++)v.d[i]=parent[35+i];
        for(int i=0;i<35;i++)for(int j=0;j<=i;j++)v.n[34-i]^=mul(S[j],v.d[35-i+j]);
        std::copy(v.n.c,v.n.c+35,parent);
        // Q = L R'. Check its two independent constructions.
        int b=split(v,child,11);
        bin_tree::Poly l,r,q,other;
        l[0]=r[0]=1;
        if(!child[0].id)l=child[0].d;
        if(child[b-1].id)r=child[b-1].d;
        int m=deg(l),n=deg(r);
        for(int i=1;i<=n;i+=2)accum(q.c+i-1,l.c,m+1,r[i]);
        for(int i=0;i<35;i++)if(entries[i]>>11){
            F a=1;
            for(int j=34;j>=0;j--){other[j]^=a;a=mul(entries[i],a)^v.d[j];}
            if(a)return 2;
        }
        F code[35]{},moved[35]{};bin_tree::Poly z;
        for(int j=0;j<35;j++){
            if(other[j]!=q[j])return 3;
            masked[j]=z[j]=v.n[j]^q[j];
        }
        cart::chart(v,q,code);
        cart::chart(v,v.n,ref);
        cart::chart(v,z,moved);
        for(int j=0;j<35;j++)if(moved[j]!=(ref[j]^code[j]))return 4;
        for(int j=0;j<17;j++){
            if(code[j])return 5;
            small[j]=code[17+j];
        }
        if(code[34]!=(n&1)||code[34]!=(v.d[34]>>11))return 6;
        stats[0]+=n==0;stats[1]+=m==0;stats[2]+=entries[0]==0;
        stats[3]+=std::all_of(small,small+17,[](F t){return !t;});
        stats[4]+=n&1;
    }
    return 0;
}
