// SPDX-License-Identifier: Apache-2.0
// Test whether eight 2-input mixed ANDs can compute GF(16) xy plus
// an arbitrary quadratic in x, with NO nonlinear correction in y.
#include <bit>
#include <cassert>
#include <iostream>
#include <vector>
#include <array>
#include <utility>
#include <algorithm>
#include <cstdint>
using namespace std;
using P=pair<int,int>;
int wedge(int x,int y){
    int w=0;
    for(int i=0;i<4;i++)for(int j=0;j<i;j++)
        w=w*2+((((x>>i)&(y>>j))^((x>>j)&(y>>i)))&1);
    return w;
}
struct Lin {
    uint64_t p[64]={};
    uint64_t red(uint64_t a)const {
        for(auto b=a;b;){
            auto j=countr_zero(b);
            if(p[j]){a^=p[j];b^=p[j];}
            else b&=b-1;
        }
        return a;
    }
    bool push(uint64_t a){
        auto t=red(a);if(!t)return false;
        p[countr_zero(t)]=t;return true;
    }
};
int mul(int x,int y){
    int z=0;
    for(;y;y>>=1){
        if(y&1)z^=x;
        x<<=1;if(x&16)x^=19;
    }
    return z;
}
vector<int> supports;
using Planes=array<P,8>;
bool covers(const Planes& t) {
    // Every output slice of weight four must have binary rank four.
    for(int s:supports){
        unsigned span=1;
        for(int i=0;i<8;i++)if(s>>i&1){
            auto [u,v]=t[i];
            for(int w:{u,v}){
                if(!w||((span>>w)&1))continue;
                auto q=span;
                while(q){span|=1u<<(countr_zero(q)^w);q&=q-1;}
            }
        }
        if(span!=65535)return false;
    }
    return true;
}
bool compatible(const Planes& t){
    // W = [1;i] is a fixed binary generator. Seek an invertible output
    // change B such that every B M_a (multiplication by a) lies in
    // span_i { W_i u^T : u in the i-th y-plane }. The x forms can
    // then be chosen independently at each of the four basis vectors.
    Lin space;
    for(int i=0;i<8;i++){
        auto [p,q]=t[i];
        for(auto y:{p,q}){
            int m=0;
            for(int j=0;j<4;j++) if(((8+i)>>j)&1)m|=y<<(4*j);
            space.push(m);
        }
    }
    uint64_t piv[64]={};int lab[64]={};
    vector<int> sol{0};
    for(int v=0;v<16;++v){
        uint64_t col=0;
        for(int i=0;i<4;i++){
            int t0=0;
            for(int j=0;j<4;j++)
                if(mul(1<<i,1<<j)>>(v%4)&1)t0|=1<<(4*(v/4)+j);
            col|=space.red(t0)<<(16*i);
        }
        int x=1<<v;
        while(col){
            int i=countr_zero(col);
            if(!piv[i]){piv[i]=col;lab[i]=x;break;}
            col^=piv[i];x^=lab[i];
        }
        if(col)continue;
        int n=(int)sol.size();
        for(int j=0;j<n;++j){
            int b=sol[j]^x;Lin r;
            bool ok=true;
            for(int k=0;k<4;k++)ok&=r.push((b>>(k*4))&15);
            if(ok)return true;
            sol.push_back(b);
        }
    }
    return false;
}
int main(){
    vector<int> planes{0};P repr[64]={};
    for(int a=1;a<16;a++)for(int b=a+1;b<16;b++){
        int p=wedge(a,b);
        if(!repr[p].first){planes.push_back(p);repr[p]={a,b};}
    }
    assert(planes.size()==36);
    for(int t=1;t<=15;++t){
        int m=0;
        for(int i=0;i<8;++i)m|=(popcount(unsigned((i+8)&t))%2)<<i;
        if(popcount(unsigned(m))==4)supports.push_back(m);
    }
    assert(supports.size()==14);
    long long affine=0,tests=0,left=0,sat=0;
    auto check=[&](const Planes& t){
        ++tests;
        if(!covers(t))return;
        ++left;
        if(compatible(t))++sat;
    };
    for(int a:planes)for(int b:planes)for(int c:planes)for(int e:planes){
        // Affine map F2^3 -> exterior square of the y variables.
        int p[8]={a,b,c,a^b^c,e,a^b^e,a^c^e,b^c^e};
        bool valid=true;Planes t;vector<int> zeros;
        for(int j=0;j<8;j++){
            if(!p[j])zeros.push_back(j);
            t[j]=repr[p[j]];
            if(p[j]&&!t[j].first){valid=false;break;}
        }
        if(!valid)continue;
        ++affine;
        // Eight zero wedges means a purely bilinear tensor. Check it below.
        if(zeros.size()==8)continue;
        // If the zero set is a plane, the complementary plane has a
        // constant nonzero wedge, hence at most two right dimensions.
        if(zeros.size()==4)continue;
        assert(zeros.size()<=2);
        // A zero wedge allows any single right form. The case where no
        // right form is used is covered by setting its left factor to 0.
        for(int i=1;i<=(zeros.empty()?1:15);++i){
            if(!zeros.empty())t[zeros[0]]={i,0};
            for(int j=1;j<=(zeros.size()<2?1:15);++j){
                if(zeros.size()==2)t[zeros[1]]={j,0};
                check(t);
            }
        }
    }
    auto mixed_tests=tests,mixed_cover=left,mixed_sat=sat;
    // With only rank-one cross matrices, the eight right forms must
    // themselves generate a binary [8,4,4] code by contracting on y.
    // Their unordered set is exactly a nonzero affine hyperplane.
    for(int h=1;h<16;++h){
        vector<int> ys;
        for(int i=1;i<16;++i)if(popcount(unsigned(h&i))&1)ys.push_back(i);
        assert(ys.size()==8);
        do {
            Planes t;for(int i=0;i<8;i++)t[i]={ys[i],0};
            check(t);
        }while(next_permutation(ys.begin(),ys.end()));
    }
    cout<<"{\"affine\":"<<affine<<",\"mixed_assignments\":"<<mixed_tests
        <<",\"mixed_cover\":"<<mixed_cover<<",\"mixed_compatible\":"<<mixed_sat
        <<",\"pure_assignments\":"<<tests-mixed_tests<<",\"pure_cover\":"<<left-mixed_cover
        <<",\"pure_compatible\":"<<sat-mixed_sat<<"}\n";
}
