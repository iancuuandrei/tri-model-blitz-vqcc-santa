// SPDX-License-Identifier: Apache-2.0
// Check the connection to the independent Astra W2 transfer from one serialized degree record.
#include "tree.cpp"
namespace bin_tree {
int used(int j,int r){return std::min(2,std::max(0,j-r+2));}
int extract_nine(Record &s,const F *table,F *result,I *stats){
    Node nodes[35];int count=decode(s,nodes,9);
    for(int row=0;row<14;row++){
        const int r=35-2*row;
        F u=0,v=0;
        for(int rev=0;rev<2;rev++){
            int processed=0,hit=0;
            for(int j=0;j<count;j++){
                const auto &node=nodes[rev?j:count-1-j];
                const int d=node.r, right=rev?35-processed-d:processed;
                int copies=used(right+d,r)-used(right,r);
                hit+=copies;
                // W2(K) code is (u,v). Add or subtract copies * [window].
                const F label=F(node.id);
                if(copies==1){
                    if(rev)u^=label;
                    v^=table[512*u+label];
                    if(!rev)u^=label;
                }else if(copies==2){v^=table[513*label];if(!rev)stats[row]++;}
                else if(copies)return 1;
                processed+=d;
            }
            if(hit!=2||processed!=35)return 2;
            if(rev){if(u||v)return 3;}
            else {result[2*row]=u;result[2*row+1]=v;}
        }
    }
    return 0;
}
}
extern "C" __declspec(dllexport) int degree_witt(int count,const F *ss,const F *dd,const F *table,F *result,I *stats){
    using namespace bin_tree;
    setup();
    for(int lane=0;lane<count;lane++,ss+=70,dd+=35,result+=28){
        Node a[35],b[35];a[0].r=35;a[0].d[35]=1;
        for(int i=0;i<35;i++)a[0].d[i]=dd[i];
        for(int i=0;i<35;i++)for(int j=0;j<=i;j++)a[0].n[34-i]^=mul(ss[j],a[0].d[35-i+j]);
        int num=1;
        for(int h=1;h<=9;h++){
            int next=0;
            for(int j=0;j<num;j++)next+=split(a[j],b+next,12-h);
            Record st;encode(st,b,next,h);
            if(h==9){
                int rc=extract_nine(st,table,result,stats);
                if(rc)return rc;
            }else num=decode(st,a,h);
        }
    }
    return 0;
}
