// SPDX-License-Identifier: Apache-2.0
// Search the *actual* terminal subspace of a Belady schedule. The full
// chronology matters because earlier linear combinations survive past use.
#include "tower.cc"
struct Bin {
    Vec B[153]{};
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
static int simulate(const Vec*init,int nW,const Vec*dem,int n,const Vec*A,int d,Vec*log,int limit,int *tower){
    Vec H[86];std::copy(init,init+nW,H);
    int cost=0,live=nW;
    Bin must;
    for(int j=0;j<9;j++)must.add(H[j]);
    for(int j=0;j<d;j++)must.add(A[j]);
    for(int j=0;j<n;j++){
        Bin T;
        for(int i=0;i<live;i++)T.add(H[i]);
        if(T.reduce(dem[j]).lead()<0)continue;
        if(++cost>limit)return cost;
        Vec phi{};
        if(live==86){
            Bin S=must;
            for(int i=j&~1;i<n;i++){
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
    Vec L[90]{};
    std::copy(H,H+9,L);std::copy(A,A+d,L+9);
    *tower=closure(H,live,L,9+d)-9;
    return cost;
}
extern "C" int chronology(const Vec*init,int nW,const Vec*dem,int n,const Vec*Q,int q,int p,int tests,int seed,int limit,Vec*out,int*hist){
    std::mt19937_64 rng(seed);
    for(int t=0;t<tests;t++){
        Vec A[10]{};
        Bin S;
        for(int j=0;j<9;j++)S.add(init[j]);
        for(int j=0;j<p;j++){
            Vec x{};
            do{
                x={};u64 mask=rng();
                for(int l=0;l<q;l++)if(mask>>l&1)x=x^Q[l];
            }while(S.reduce(x).lead()<0);
            S.add(x);A[j]=x;
        }
        int k=0;
        int cost=simulate(init,nW,dem,n,A,p,out+p,limit,&k);
        if(cost>limit){hist[0]++;continue;}
        hist[k]++;
        if(k==77){
            std::copy(A,A+p,out);hist[80]=cost;return t+1;
        }
    }
    return 0;
}
