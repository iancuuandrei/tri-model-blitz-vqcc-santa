// SPDX-License-Identifier: Apache-2.0
// Value maps only. D and N are nonleading/strictly proper, slots in ascending order.
#include "anchors.cpp"
extern "C" __declspec(dllexport) int fromN(int count,const F *dd,const F *nn,F *ss){
    init();
    for(int i=0;i<count;i++,dd+=N,nn+=N,ss+=2*N){
        Word p,q,num,pinv,qinv;F n2,n4;
        for(int j=0;j<N;j++){p[j]=q[j]=dd[j];num[j]=nn[j];}
        p[0]^=2;q[0]^=4;
        if(!reciprocal(p,2,pinv,n2)||!reciprocal(q,4,qinv,n4))return 1;
        Word u=times(num,pinv,2),v=times(num,qinv,4);
        for(int j=0;j<N;j++){
            ss[j]=mul(u[34-j]^v[34-j],si[6]);ss[j+N]=u[34-j]^mul(4,ss[j]);
        }
    }
    return 0;
}
extern "C" __declspec(dllexport) int toN(int count,const F *ss,F *dd,F *nn){
    init();
    for(int i=0;i<count;i++,ss+=2*N,dd+=N,nn+=N){
        Word u,v,d;
        for(int j=0;j<N;j++){
            u[34-j]=ss[35+j]^mul(4,ss[j]); v[34-j]=ss[35+j]^mul(2,ss[j]);
        }
        if(rank_map(u,v,d)<0)return 1;
        std::copy(d.x,d.x+N,dd);
        d[0]^=2;
        Word num=times(d,u,2);
        d[0]^=6;
        if(!same(num,times(d,v,4)))return 2;
        std::copy(num.x,num.x+N,nn);
    }
    return 0;
}
// Independent successive insertion of g/(X+x), including any zero slots.
extern "C" __declspec(dllexport) int checkND(int count,int r,const F *pair,const F *data){
    init();
    for(int i=0;i<count;i++,pair+=70,data+=2*r){
        F d[36]{1},z[36]{};
        for(int t=0;t<r;t++){
            F x=pair[35-r+t],g=pair[70-r+t];d[t+1]=1;
            for(int j=t;j>=0;j--){
                z[j]=(j?z[j-1]:0)^mul(x,z[j])^mul(g,d[j]);
                d[j]=(j?d[j-1]:0)^mul(x,d[j]);
            }
        }
        if(!std::equal(z,z+r,data))return 1;
        if(!std::equal(d,d+r,data+r))return 2;
    }
    return 0;
}
