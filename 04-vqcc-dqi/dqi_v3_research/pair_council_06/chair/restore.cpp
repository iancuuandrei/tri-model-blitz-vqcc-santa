// SPDX-License-Identifier: Apache-2.0
// Recover the entire parent from only the repeated prefix records and the public tower basis.
// Intermediate levels here are CPU-only verification, not a gate implementation.
#include "tower.cpp"
namespace outer {
using namespace bin_tree;
int groups(const F* in,const F* elem,int h,Node* out){
    int w=12-h,b=0;
    for(int i=0;i<35;){
        int id=in[i]>>w,last=i+1;
        while(last<35 && (in[last]>>w)==id)++last;
        if(b&&out[b-1].id>=id)return -1;
        Node &o=out[b++];o.id=id;o.r=last-i;
        bin_tree::Poly d,n;d[o.r]=1;
        for(int j=0;j<o.r;j++){
            d[j]=elem[in[i+j]&((1<<w)-1)];
            n[j]=elem[in[i+j+35]];
        }
        o.d=local_front::translate(d,o.r,elem[id<<w]);
        o.n=local_front::translate(n,o.r-1,elem[id<<w]);
        i=last;
    }
    return b;
}
}
extern "C" __declspec(dllexport) int restore9(int count,const F *leaves,const F *coord,const F *elem,
                                               F *h6,F *parent,F *S,unsigned char *root_packet){
    using namespace bin_tree;
    setup();
    for(int lane=0;lane<count;lane++,leaves+=70,h6+=70,parent+=70,S+=70,root_packet+=107){
        Node a[35],b[35];int num=outer::groups(leaves,elem,9,a);
        if(num<1)return 1;
        for(int h=9;h>=1;h--){
            if(h==6){
                I stats[36]{};
                if(tower::local(a,num,6,coord,elem,h6,stats))return 2;
            }
            if(h==1){
                Record st;encode(st,a,num,1);
                std::copy(st.data,st.data+107,root_packet);
            }
            int next=0;
            for(int i=0;i<num;){
                if(i+1<num && a[i].id/2==a[i+1].id/2){b[next++]=join(a[i],a[i+1]);i+=2;}
                else {b[next]=a[i++];b[next++].id/=2;}
            }
            num=next;std::copy(b,b+num,a);
        }
        if(num!=1||a[0].r!=35||a[0].id!=0)return 3;
        const Node &root=a[0];
        std::copy(root.n.c,root.n.c+35,parent);
        std::copy(root.d.c,root.d.c+35,parent+35);
        for(int i=0;i<70;i++){
            F z=i<35?root.n[34-i]:0;
            for(int j=1;j<=std::min(i,35);j++)z^=mul(root.d[35-j],S[i-j]);
            S[i]=z;
        }
    }
    return 0;
}
