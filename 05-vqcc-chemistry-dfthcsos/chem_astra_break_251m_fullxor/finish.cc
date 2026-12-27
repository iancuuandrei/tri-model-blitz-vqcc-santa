// SPDX-License-Identifier: Apache-2.0
#include "inherited/exacttail.cc"
// Put the terminal quadratic requirements at the end of the demand sequence.
// They need not be present at the start. A closure result of 77 is required.
extern "C" int suffix(const Vec*init,int nW,const Vec*dem,int n,const Vec*A,int d,Vec*log,int limit,int *tower) {
    Vec H[86]; std::copy(init,init+nW,H);
    int cost=0,live=nW;
    Bin must;
    for(int j=0;j<9;j++)must.add(H[j]);
    for(int j=0;j<n;j++){
        Bin T;
        for(int i=0;i<live;i++)T.add(H[i]);
        if(T.reduce(dem[j]).lead()<0)continue;
        if(++cost>limit)return cost;
        Vec phi{};
        if(live==86){
            Bin S=must;
            // Keep each installed terminal resource until the end.
            int start=std::min(j&~1,n-d);
            for(int i=start;i<n;i++){
                Vec u=T.reduce(dem[i]);
                if(u.lead()>=0){T.add(u);S.add(dem[i]);}
                else if(T.rank>S.rank+1)S.add(dem[i]);
            }
            int m=-1;
            for(int i=9;i<live;i++)m=std::max(m,S.reduce(H[i]).lead());
            if(m<0)return 10000;
            phi=Vec::single(m);
            for(int i=m+1;i<153;i++)if(dot(S.B[i],phi))phi.toggle(i);
            int ix=-1;
            for(int i=9;i<live;i++)if(dot(H[i],phi)){
                if(ix<0)ix=i;
                else H[i]=H[i]^H[ix];
            }
            if(ix<0)return 10000;
            H[ix]=dem[j];
        } else H[live++]=dem[j];
        log[cost-1]=phi;
    }
    Bin all;
    for(int i=0;i<live;i++)all.add(H[i]);
    for(int j=0;j<d;j++)if(all.reduce(A[j]).lead()>=0)return 10000;
    Vec L[90]{};
    std::copy(H,H+9,L);std::copy(A,A+d,L+9);
    *tower=closure(H,live,L,9+d)-9;
    return cost;
}
