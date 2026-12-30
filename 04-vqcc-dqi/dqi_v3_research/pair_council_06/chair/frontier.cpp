// SPDX-License-Identifier: Apache-2.0
// Value reference only. Compute R5 nodes from moments without a list of roots.
// Consumer sees the projected monomial coordinates, not the R5 enumerative code.
#include "../../pair_council_05/chair/tree.cpp"
namespace local_front {
using namespace bin_tree;
bin_tree::Poly translate(const bin_tree::Poly &a,int n,F base){
    // coefficient of Y^j in a(Y+base), Lucas binomial coefficients in characteristic two
    bin_tree::Poly z;F pow[36]{1};
    for(int i=1;i<=n;i++)pow[i]=mul(pow[i-1],base);
    for(int i=0;i<=n;i++)if(a[i]){
        for(int j=i;;j=(j-1)&i){
            z[j]^=mul(a[i],pow[i-j]);
            if(!j)break;
        }
    }
    return z;
}
F project8(F u){
    for(int i=11;i>=3;i--)if(u&(1<<i))u^=F(11<<(i-3));
    return u;
}
int render(const Node* v,int b,int depth,F* out,I* stats){
    const int w=12-depth,mask=(1<<w)-1;
    int pos=0;
    for(int j=0;j<b;j++){
        const Node &a=v[j];F base=F(a.id<<w);
        bin_tree::Poly d=translate(a.d,a.r,base),n=translate(a.n,a.r-1,base);
        if(d[a.r]!=1)return 1;
        if(stats)stats[a.r]++;
        for(int i=0;i<a.r;i++,pos++){
            if(depth==10 && a.r-i>3 && d[i])return 2;
            if(depth==11 && (a.r-i>1 && d[i]))return 3;
            out[pos]=base|(depth==9 ? project8(d[i]) : (d[i]&mask));
            out[35+pos]=n[i];
        }
    }
    return pos==35?0:4;
}
}
extern "C" __declspec(dllexport) int nodes(int count,const F *s,const F *dd,F *local10,F *local11,I *stats){
    using namespace bin_tree;
    setup();
    for(int lane=0;lane<count;lane++,s+=70,dd+=35,local10+=70,local11+=70){
        Node a[35],b[35];a[0].r=35;a[0].d[35]=1;
        for(int i=0;i<35;i++)a[0].d[i]=dd[i];
        for(int i=0;i<35;i++)for(int j=0;j<=i;j++)a[0].n[34-i]^=mul(s[j],a[0].d[35-i+j]);
        int num=1;
        for(int h=1;h<=11;h++){
            int next=0;
            for(int j=0;j<num;j++)next+=split(a[j],b+next,12-h);
            Record st;encode(st,b,next,h);num=decode(st,a,h);
            if(num!=next)return 1;
            if(h==10&&local_front::render(a,num,10,local10,stats))return 2;
            if(h==11&&local_front::render(a,num,11,local11,stats+36))return 3;
        }
    }
    return 0;
}


extern "C" __declspec(dllexport) int nodes9(int count,const F *s,const F *dd,F *local9,I *stats){
    using namespace bin_tree;
    setup();
    for(int lane=0;lane<count;lane++,s+=70,dd+=35,local9+=70){
        Node a[35],b[35];a[0].r=35;a[0].d[35]=1;
        for(int i=0;i<35;i++)a[0].d[i]=dd[i];
        for(int i=0;i<35;i++)for(int j=0;j<=i;j++)a[0].n[34-i]^=mul(s[j],a[0].d[35-i+j]);
        int num=1;
        for(int h=1;h<=9;h++){
            int next=0;
            for(int j=0;j<num;j++)next+=split(a[j],b+next,12-h);
            Record st;encode(st,b,next,h);num=decode(st,a,h);
            if(num!=next)return 1;
        }
        if(local_front::render(a,num,9,local9,stats))return 2;
    }
    return 0;
}
