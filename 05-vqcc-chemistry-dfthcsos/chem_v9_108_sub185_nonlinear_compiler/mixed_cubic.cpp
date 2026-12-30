// SPDX-License-Identifier: Apache-2.0
// Bank-space steering. Solve (u & v) in target + live over <= 128 rows.
// When homogeneous, find an independent new direction in span(live,allowed).
#include <bit>
#include <cstdint>
using U=uint64_t;
struct B {
    U l=0,h=0;
    B operator^(B y)const{return {l^y.l,h^y.h};}
    B operator&(B y)const{return {l&y.l,h&y.h};}
    int lead()const{return h?127-std::countl_zero(h):63-std::countl_zero(l);}
    static B one(int i){return i<64?B{1ULL<<i,0}:B{0,1ULL<<(i-64)};}
};
struct Elim{
    B x[128]{},y[128]{};
    bool insert(B &a,B &b,bool write=true){
        for(int p;(p=a.lead())>=0;){
            if(x[p].lead()<0){
                if(write){x[p]=a;y[p]=b;}
                return true;
            }
            a=a^x[p];b=b^y[p];
        }
        return false;
    }
    void include(B a){B b;insert(a,b);}
};
static U random64(U &s){
    s+=0x9e3779b97f4a7c15ULL;
    U z=s; z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return z^(z>>31);
}
extern "C" __declspec(dllexport) int steer(const B* live,int n,const B* more,int m,const B* goal,U seed,int tries,B* out){
    Elim base;
    for(int i=0;i<n;i++)base.include(live[i]);
    Elim init=base;
    for(int i=0;i<m;i++)init.include(more[i]);
    for(int t=0;t<tries;t++){
        B u,mask;
        for(int i=0;i<n;i++)if(random64(seed)&1){u=u^live[i];mask=mask^B::one(i);}
        Elim e=init;
        for(int j=0;j<n;j++){
            B v=live[j]&u,c=B::one(j);
            if(!e.insert(v,c)&&m){
                B z,k;
                for(int i=0;i<=j;i++)if((c&B::one(i)).lead()>=0)z=z^(live[i]&u);
                if(base.insert(z,k,false)){out[0]=mask;out[1]=c;return t+1;}
            }
        }
        if(!m){
            B v=*goal,c;
            if(!e.insert(v,c,false)){out[0]=mask;out[1]=c;return t+1;}
        }
    }
    return 0;
}
