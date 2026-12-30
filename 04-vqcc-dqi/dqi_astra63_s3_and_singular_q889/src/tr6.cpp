// SPDX-License-Identifier: Apache-2.0
#include <bits/stdc++.h>
using namespace std;
using U=uint64_t;
struct Space{
 U p[64]{},d[64]{};
 U reduce(U a,U&c){while(a){
  int i=__builtin_ctzll(a); if(!p[i])break;a^=p[i];c^=d[i];}
  return a;}
 void push(U a,U b){a=reduce(a,b);if(a){int i=__builtin_ctzll(a);p[i]=a;d[i]=b;}}
};
int mul(int a,int b){int x=0;for(;b;b>>=1){if(b&1)x^=a;a<<=1;if(a&64)a^=67;}return x;}
int tr(int a){int r=0;for(int j=0;j<6;j++){r^=a;a=mul(a,a);}assert(r<2);return r;}
int main(){
 U F=0, X[256]{};
 for(int a=0;a<64;a++){int h=a;for(int i=1;i<62;i++)h=mul(h,a);F|=U(tr(h))<<a;
 for(int k=0;k<64;k++)X[k]|=U(__builtin_parity(k&a))<<a;}
 int top=0;for(int j=0;j<6;j++)top|=__builtin_parityll(F&~X[1<<j])<<j;
 cout<<"top "<<top<<endl;
 unsigned long long tested=0;
 vector<pair<int,int>> planes;
 for(int a=1;a<128;a++)for(int b=a+1;b<128;b++)if((a^b)>b)planes.push_back({a,b});
 for(auto [a,b]:planes){if(b>=64||__builtin_parity(a&top)||__builtin_parity(b&top))continue;
 for(int i=0;i<64;i++)X[i+64]=(X[a]&X[b])^X[i];
 for(auto [c,d]:planes){
    if(d<64&&(__builtin_parity(c&top)||__builtin_parity(d&top)))continue;
    if(d>=64&&(c==a||c==b||c==(a^b)||__builtin_parity(c&top)))continue;
    U G=X[c]&X[d];
    Space q;int id=0;
    for(int i=0;i<128;i++)X[128+i]=X[i]^G;
    for(int j=0;j<8;j++){
       U z=X[1<<j];
       for(int i=0;i<=j;i++){q.push(z&X[1<<i],U(1)<<id);id++;}
    }
    U fc=0;U goal=q.reduce(F,fc);
    if(!goal){cout<<"found2"<<endl;return 0;}
    // Work in the quotient by all linear and quadratic terms.
    U basis[64]{},pr[64]{};
    for(int j=63;j>=0;j--){
        if(!q.p[j]){basis[j]=U(1)<<j;continue;}
        auto t=q.p[j]^(U(1)<<j);pr[j]=q.d[j];
        while(t){int i=__builtin_ctzll(t);t&=t-1;basis[j]^=basis[i];pr[j]^=pr[i];}
    }
    auto red=[&](U x){U z=0;while(x){int i=__builtin_ctzll(x);x&=x-1;z^=basis[i];}return z;};
    goal=red(F);
    U pc[8][8][8]{};
    for(int j=0;j<8;j++)for(int k=0;k<j;k++)for(int h=0;h<k;h++){
      U r=red(X[1<<j]&X[1<<k]&X[1<<h]);
      pc[j][k][h]=pc[j][h][k]=pc[k][j][h]=pc[k][h][j]=pc[h][j][k]=pc[h][k][j]=r;
    }
    for(auto [v,t]:planes){
        if(!((v|t|d)&64))continue;
        Space s{};U mask=0;tested++;
        U target=X[v]&X[t];
        for(int k=0;k<8;k++)s.push(red(target&X[1<<k]),1<<k);
        if(!s.reduce(goal,mask)){
           U p=F^(target&X[mask]);U coeff=0;assert(!q.reduce(p,coeff));
           cout<<"found "<<a<<" "<<b<<" "<<c<<" "<<d<<" "<<v<<" "<<t<<" "<<mask<<" "<<coeff<<endl;return 0;
        }
    }
 }
 }
 cout<<"no 3 in "<<tested<<" trials"<<endl;
}
