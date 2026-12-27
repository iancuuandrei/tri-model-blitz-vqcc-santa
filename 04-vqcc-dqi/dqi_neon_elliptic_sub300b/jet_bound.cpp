// SPDX-License-Identifier: Apache-2.0
// Width of the supplied 216-term ordered-by-point tensor when raw input and
// partial outputs must occupy disjoint linear registers. Full blocks only.
#include <cstdint>
#include <array>
#include <iostream>
#include <algorithm>
#include <string>
#include <cassert>
using namespace std;
using u=uint64_t;
struct Space{
    u z[48]={};
    int r=0;
    void put(u a){
        while(a){
            int k=__builtin_ctzll(a);assert(k<48);
            if(!z[k]){z[k]=a;r++;return;}
            a^=z[k];
        }
    }
};
array<array<u,4>,24> in,out;
u hist[97]={};
int countSets=0;
void walk(int n,int i,Space a,Space b){
    if(n==24){
        ++hist[a.r+b.r];++countSets;return;
    }
    if(i<12){Space q=a;for(auto u:out[n])q.put(u);walk(n+1,i+1,q,b);}
    if(n-i<12){for(auto u:in[n])b.put(u);walk(n+1,i,a,b);}
}
int main(){
    int a,b,c,n;cin>>a>>b>>c>>n;
    assert(a==48&&b==48&&c==48&&n==216);
    cin>>hex;
    for(int k=0;k<24;k++){
        Space l,r;
        for(int j=0;j<9;j++){u x,y,z;cin>>x>>y>>z;l.put(y);r.put(z);}
        assert(l.r==4&&r.r==4);
        int i=0,j=0;
        for(auto t:l.z)if(t)in[k][i++]=t;
        for(auto t:r.z)if(t)out[k][j++]=t;
    }
    walk(0,0,{},{});
    cout<<"{\"sets\":"<<countSets<<",\"width_counts\":{";
    bool first=true;
    for(int j=0;j<=96;j++)if(hist[j]){
        if(!first)cout<<",";
        first=false;
        cout<<"\""<<(865-48+j)<<"\":"<<hist[j];
    }
    cout<<"}}"<<endl;
    assert(countSets==2704156);
}

