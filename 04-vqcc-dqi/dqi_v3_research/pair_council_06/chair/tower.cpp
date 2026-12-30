// SPDX-License-Identifier: Apache-2.0
// Field tower alignment. Original moments, labels and locator stay in the original field.
// The bit separating two children is now dual to a tower coordinate.
#include "frontier.cpp"
namespace tower {
using namespace bin_tree;
int local(const Node* nodes,int b,int h,const F* coord,const F* elem,F* out,I* stats){
    int w=12-h,pos=0;
    for(int j=0;j<b;j++){
        const Node &a=nodes[j];F label=F(a.id<<w),base=elem[label];
        auto d=local_front::translate(a.d,a.r,base);
        auto n=local_front::translate(a.n,a.r-1,base);
        stats[a.r]++;
        for(int i=0;i<a.r;i++,pos++){
            F z=coord[d[i]];
            if(z>=(1<<w))return 1;
            out[pos]=label^z;
            out[35+pos]=coord[n[i]];
        }
    }
    return pos==35?0:2;
}
int align(const F* coord,const F* elem){
    setup();
    for(int x=0;x<4096;x++)if(elem[coord[x]]!=x)return 1;
    F initial[12]{};
    for(int bit=0;bit<12;bit++)initial[bit]=bin_tree::dual[bit][0];
    for(int i=0;i<12;i++){
        F z=0;
        for(int j=0;j<12;j++)if((coord[1<<j]>>i)&1)z^=initial[j];
        bin_tree::dual[i][0]=z;
        for(int j=1;j<12;j++)bin_tree::dual[i][j]=mul(bin_tree::dual[i][j-1],bin_tree::dual[i][j-1]);
        for(int x=0;x<4096;x++)if(trace(mul(z,F(x)))!=((coord[x]>>i)&1))return 2;
    }
    return 0;
}
}
extern "C" __declspec(dllexport) int tower_nodes(int count,const F *s,const F *dd,const F *coord,const F *elem,F *h6,F *h9,I *stats,unsigned char *root_packet){
    using namespace bin_tree;
    if(tower::align(coord,elem))return 1;
    for(int lane=0;lane<count;lane++,s+=70,dd+=35,h6+=70,h9+=70,root_packet+=107){
        Node a[35],b[35];a[0].r=35;a[0].d[35]=1;
        for(int i=0;i<35;i++)a[0].d[i]=dd[i];
        for(int i=0;i<35;i++)for(int j=0;j<=i;j++)a[0].n[34-i]^=mul(s[j],a[0].d[35-i+j]);
        int num=1;
        for(int h=1;h<=9;h++){
            int next=0;
            for(int j=0;j<num;j++){
                if(a[j].r==1){
                    // R5 special-cases a singleton by reading a power-basis bit. Use a tower bit instead.
                    b[next]=a[j];
                    b[next++].id=2*a[j].id+((coord[a[j].d[0]]>>(12-h))&1);
                }else next+=split(a[j],b+next,12-h);
            }
            if(h==1){
                // Exactly the original, power-basis R5 h=1 packet from root_join.py.
                Record st;encode(st,b,next,h);num=decode(st,a,h);
                std::copy(st.data,st.data+107,root_packet);
            }else{
                // At subsequent public cuts the first h coordinates are taken in the tower.
                for(int j=0;j<next;j++)for(int i=0;i<b[j].r;i++){
                    b[j].d[i]=coord[b[j].d[i]];b[j].n[i]=coord[b[j].n[i]];
                }
                Record st;encode(st,b,next,h);num=decode(st,a,h);
                for(int j=0;j<num;j++)for(int i=0;i<a[j].r;i++){
                    a[j].d[i]=elem[a[j].d[i]];a[j].n[i]=elem[a[j].n[i]];
                }
            }
            if(num!=next)return 2;
            if(h==6 && tower::local(a,num,6,coord,elem,h6,stats))return 3;
            if(h==9 && tower::local(a,num,9,coord,elem,h9,stats+36))return 4;
        }
    }
    return 0;
}
