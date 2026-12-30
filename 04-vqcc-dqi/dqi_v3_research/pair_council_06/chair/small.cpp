// SPDX-License-Identifier: Apache-2.0
// CPU reference only. The difference is supplied by the tester, never by the gate schedule.
#include "chart.cpp"
extern "C" __declspec(dllexport) int recover_small(int count,const F *parent,const F *changed,const unsigned char *degree,F *children,I *stats){
    using namespace bin_tree;
    setup();
    for(int k=0;k<count;k++,parent+=70,changed+=35,children+=35){
        int n=degree[k],m=35-n,t=std::min(n,m);
        if(t<0||t>17)return 1;
        bin_tree::Poly d,delta;d[35]=1;
        for(int i=0;i<35;i++){d[i]=parent[35+i];delta[i]=parent[i]^changed[i];}
        // Expand at infinity. Constants from a root at zero affect only p_0.
        F p[35]{};
        for(int j=0;j<35;j++){
            p[j]=delta[34-j];
            for(int i=1;i<=j;i++)p[j]^=mul(p[j-i],d[35-i]);
        }
        if(p[0]!=(t&1))return 2;
        F odd[17],s[34]{};
        for(int i=0;i<17;i++)odd[i]=p[2*i+1];
        for(int i=1;i<=34;i++){
            s[i-1]=(i&1)?odd[i/2]:mul(s[i/2-1],s[i/2-1]);
            if(s[i-1]!=p[i])return 3;
        }
        State w;if(!solve(s,34,w)||w.k>t)return 4;
        if(n<=17 && w.k!=t)return 5;
        bin_tree::Poly small,large,work=d;
        for(int i=0;i<=w.k;i++)small[i+t-w.k]=w.D[i];
        for(int i=35-t;i>=0;i--){
            large[i]=work[i+t];
            for(int j=0;j<=t;j++)work[i+j]^=mul(large[i],small[j]);
        }
        if(deg(work)>=0)return 6;
        const auto &l=n<=17?large:small;
        const auto &r=n<=17?small:large;
        if(deg(l)!=m||deg(r)!=n)return 7;
        for(int i=0;i<m;i++)children[i]=l[i];
        for(int i=0;i<n;i++)children[m+i]=r[i];
        Node v,child[2];v.r=35;v.d=d;
        std::copy(parent,parent+35,v.n.c);
        int b=split(v,child,11);
        if(b!=int(m!=0)+int(n!=0))return 8;
        for(int i=0;i<b;i++){
            const auto &want=child[i].id?r:l;
            if(deg(want)!=child[i].r||!std::equal(want.c,want.c+36,child[i].d.c))return 9;
        }
        stats[0]+=n<=17;stats[1]+=n>17;stats[2]+=t==0;stats[3]+=t==17;
        stats[4]+=w.k<t;stats[5]+=(t-w.k)%2;
    }
    return 0;
}
