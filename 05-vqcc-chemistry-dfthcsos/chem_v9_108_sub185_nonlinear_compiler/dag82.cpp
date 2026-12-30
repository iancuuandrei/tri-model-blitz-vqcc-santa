// SPDX-License-Identifier: Apache-2.0
// Return a bank functional that vanishes on the protected subspace and
// the longest attainable prefix of future requests, but not on all live wires.
#include <bit>
#include <cstdint>
using U=uint64_t;
struct B {
    U l=0,h=0;
    B operator^(B b)const{return {l^b.l,h^b.h};}
    int top()const{return h?127-std::countl_zero(h):63-std::countl_zero(l);}
    int parity(B b)const{return (std::popcount(l&b.l)+std::popcount(h&b.h))&1;}
    void set(int p){if(p<64)l|=1ULL<<p;else h|=1ULL<<(p-64);}
};
struct Rows {
    B r[128]{};
    B reduce(B a)const{for(int p;(p=a.top())>=0&&r[p].top()>=0;)a=a^r[p];return a;}
    void add(B a){a=reduce(a);if(a.top()>=0)r[a.top()]=a;}
};
extern "C" __declspec(dllexport) int cut(const B* live,int n,int pinned,const B* wants,int count,B* dual){
    Rows Q;
    for(int j=0;j<pinned;j++)Q.add(live[j]);
    int p=pinned;
    B b=Q.reduce(live[p]);
    int k=0;
    for(;k<count;k++){
        B row=Q.reduce(wants[k]);
        if(row.top()<0)continue;
        Q.add(row); B temp=Q.reduce(b);
        int j=p;
        while(temp.top()<0 && ++j<n)temp=Q.reduce(live[j]);
        if(temp.top()<0){Q.r[row.top()]={};break;}
        p=j;b=temp;
    }
    B x;
    if(b.top()<0)return -1;
    x.set(b.top());
    for(int j=0;j<128;j++)if(Q.r[j].parity(x))x.set(j);
    *dual=x;return k;
}
