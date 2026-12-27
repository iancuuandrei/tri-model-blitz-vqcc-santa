// SPDX-License-Identifier: Apache-2.0
#include "tower.inc"
struct Bin {
    Vec B[157]{};
    int rank=0;
    Vec reduce(Vec x)const{
        for(int p;(p=x.lead())>=0;){
            auto v=B[p];
            if(!(v.a|v.b|v.c))break;
            x=x^v;
        }
        return x;
    }
    void add(Vec x){
        x=reduce(x);int p=x.lead();
        if(p>=0){B[p]=x;rank++;}
    }
};
static bool dot(Vec x,Vec y){Vec v=x&y;return __builtin_parityll(v.a^v.b^v.c);}
// Put the terminal quadratic requirements at the end of the demand sequence.
// They need not be present at the start. A closure result of 77 is required.
extern "C" int suffix(const Vec*init,int nW,const Vec*dem,int n,const Vec*A,int d,Vec*log,int limit,int *tower) {
    Vec H[90]; std::copy(init,init+nW,H);
    int cost=0,live=nW;
    Bin must;
    for(int j=0;j<9;j++)must.add(H[j]);
    for(int j=0;j<n;j++){
        Bin T;
        for(int i=0;i<live;i++)T.add(H[i]);
        if(T.reduce(dem[j]).lead()<0)continue;
        if(++cost>limit)return cost;
        Vec phi{};
        if(live==90){
            Bin S=must; S.add(Vec::single(153));
            // Keep each installed terminal resource until the end.
            int start=std::min(j&~1,n-d);
            for(int i=start;i<n;i++){
                Vec u=T.reduce(dem[i]);
                if(u.lead()>=0){T.add(u);S.add(dem[i]);}
                else if(T.rank>S.rank+1)S.add(dem[i]);
            }
            // Drop only a pure high pivot. Keep a single low quadratic
            // available to clear the cubic at the end of the schedule.

            int m=-1;
            Vec lead[4]{};
            for(int i=9;i<live;i++){
                Vec x=H[i];
                int l=0;
                while((l=x.lead())>=153){
                    if(lead[l-153].lead()<0){lead[l-153]=x;break;}
                    x=x^lead[l-153];
                }
                if(l<153)m=std::max(m,S.reduce(x).lead());
            }
            if(m<0)return 9000+j;
            phi=Vec::single(m);
            for(int i=m+1;i<157;i++)if(dot(S.B[i],phi))phi.toggle(i);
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
    // Four non-linear low coordinates can ride on the high cache.
    // Test closure only on the intersection with the pure high algebra.
    Vec pure[90]{},lead[4]{};
    int nh=0;
    for(int j=0;j<live;j++){
        Vec x=H[j];
        int i=0;
        while((i=x.lead())>=153){
            if(lead[i-153].lead()<0){lead[i-153]=x;break;}
            x=x^lead[i-153];
        }
        if(i<153)pure[nh++]=x;
    }
    if(nh!=86)return 8800+nh;
    Vec L[90]{};
    std::copy(H,H+9,L);std::copy(A,A+d,L+9);
    *tower=closure(pure,nh,L,9+d)-9;
    return cost;
}
