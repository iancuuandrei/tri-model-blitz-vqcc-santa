// SPDX-License-Identifier: Apache-2.0
#include <bit>
#include <cassert>
#include <iostream>
#include <string>
#include <vector>
#include <random>
using namespace std;
struct Term {unsigned a,b,c,d,w;};
unsigned mul(unsigned x,unsigned y,unsigned n){
    unsigned z=0,m=n==6?67:n==12?0x1053:0x100001b;
    while(y){if(y&1)z^=x;x*=2;if(x>>n)x^=m;y/=2;}
    return z;
}
int main(){
    string tag;int n,k,r,ncases=0;
    mt19937 gen(40954025);
    while(cin>>tag>>n>>k>>r){
        vector<Term> ops(r);
        for(auto& t:ops){
            cin>>t.a>>t.b>>t.c>>t.d>>t.w;
            assert(cin && t.a<(1u<<n)&&t.b<(1u<<n)&&t.c<(1u<<n)&&t.d<(1u<<n)&&t.w<(1u<<k));
        }
        auto p=[&](unsigned x,unsigned y){
            unsigned z=0;
            for(auto [a,b,c,d,w]:ops){
                int f=(popcount(a&x)^popcount(b&y))&1,g=(popcount(c&x)^popcount(d&y))&1;
                if(f&g)z^=w;
            }
            return z;
        };
        int tests=0,raw_fails=0;
        auto check=[&](unsigned x,unsigned y){
            unsigned z=mul(x,y,n);
            if(k!=n)z^=mul(x,mul(y,y,n),n)<<n;
            unsigned u=p(x,y);
            assert((u^p(0,y)^p(x,0))==z);
            raw_fails+=u!=z; tests++;
        };
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)check(1u<<i,1u<<j);
        if(n==6)for(int i=0;i<64;i++)for(int j=0;j<64;j++)check(i,j);
        else for(int i=0;i<65536;i++)check(gen()% (1u<<n),gen()%(1u<<n));
        assert(raw_fails>0);
        cout<<tag<<" rank "<<r<<" verified "<<tests<<", uncorrected mismatches "<<raw_fails<<'\n';
        ncases++;
    }
    assert(ncases==4);
}
