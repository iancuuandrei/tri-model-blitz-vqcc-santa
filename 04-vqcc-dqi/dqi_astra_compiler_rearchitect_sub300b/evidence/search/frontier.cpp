// SPDX-License-Identifier: Apache-2.0
// Test a 4-product first half with arbitrary affine controls on x and W.
// The raw norm products may also supply additive corrections. No assumptions
// on which linear coordinates of the reciprocal are produced first.
#include <cstdint>
#include <array>
#include <bit>
#include <iostream>
#include <algorithm>
#include <vector>
#include <set>
using namespace std;
using U=uint32_t;
U mul(U a,U b){U s=0;while(b){if(b&1)s^=a;b>>=1;a=(a<<1)^(a&4?11:0);}return s;}
U wedge(U a,U b,int n=6){U r=0;int t=0;for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)
 r|=(((a>>i)&(b>>j))^((b>>i)&(a>>j)))%2<<t++;return r;}
struct Basis{
 U b[15]={};int n=0;
 U red(U x)const{for(int j=14;j>=0;j--)if(x&(1<<j))x^=b[j];return x;}
 void add(U u){
    u=red(u);if(!u)return;
    n++;int j=bit_width(u)-1;b[j]=u;
    for(int k=j+1;k<15;k++)if(b[k]>>j&1)b[k]^=u;
 }
 vector<U> rows()const{vector<U> r;for(U u:b)if(u)r.push_back(u);return r;}
};
int nr[1<<18];U gram[1<<18];
vector<U> corrections[1<<18];
U wt[8][8],N[3],M[64];bool simple[32768];
U parity(U x){return popcount(x)&1;}
int main(){
 vector<U> blades;
 for(U a=1;a<64;a++)for(U b=a+1;b<64;b++)if((a^b)>b){
    U r=wedge(a,b);simple[r]=true;blades.push_back(r);
 }
 for(int i=0;i<6;i++)for(int j=0;j<3;j++){
    U z=mul(1<<(i%3),1<<j)<<(3*(i/3));
    for(int k=1;k<64;k++)M[k]|=parity(k&z)<<(i+6*j);
    if(i<3)for(int k=0;k<3;k++)if((z>>k)&1)N[k]^=wedge(1<<i,1<<(j+3));
 }
 for(int i=1;i<8;i++)for(int j=1;j<8;j++){
    int cnt=0;
    for(int a=0;a<8;a++)for(int b=0;b<8;b++){
        bool valid=true;
        for(int w=0;w<8;w++){
          int n=1;for(int t=0;t<6;t++)n=mul(n,w);
          if(((parity(i&w)&parity(j&w))^parity(a&w)^parity(b&n)))valid=false;
        }
        if(valid){cnt++;for(int k=0;k<3;k++)if(b>>k&1)wt[i][j]^=N[k];}
    }
    if(cnt!=1)return 2;
 }
 vector<int> allowed;
 for(U t=1;t<(1<<18);t++){
    U v[3]={t&63,(t>>6)&63,t>>12};
    U a=0,b=0;
    for(auto x:v)if(x){if(!a)a=x;else if(x!=a&&!b)b=x;}
    if(!b){
      nr[t]=1;U p=0;for(int j=0;j<3;j++)if(v[j])p|=1<<j;
      set<U> opts;
      for(U k=0;k<64;k++)opts.insert(wedge(a,k));
      for(U k=0;k<8;k++)opts.insert(wt[p][k]);
      corrections[t]={opts.begin(),opts.end()};
    }else{
      U p=0,q=0;bool valid=true;
      for(int j=0;j<3;j++){
        if(v[j]==a||v[j]==(a^b))p|=1<<j;
        if(v[j]==b||v[j]==(a^b))q|=1<<j;
        if(v[j]&&v[j]!=a&&v[j]!=b&&v[j]!=(a^b))valid=false;
      }
      nr[t]=valid?2:3;
      if(valid){gram[t]=wedge(a,b)^wt[p][q]; corrections[t]={gram[t]};}
    }
    if(nr[t]<=2)allowed.push_back(t);
 }
 for(int i=1;i<64;i++)if(nr[M[i]]!=3)return 3;
 // Even weight [4,3] code. Every basis of three masks can define the
 // three products XORed with one common fourth product.
 long long groups=0,tuples=0,one=0,tests=0;set<vector<U>> seen;long long dims[7]={};
 for(U a=1;a<64;a++)for(U b=a+1;b<64;b++)for(U c=b+1;c<64;c++)if((a^b)!=c){
  groups++;
  for(U t:allowed){
    U x=t^M[a],y=t^M[b],z=t^M[c];
    if(nr[x]>2||nr[y]>2||nr[z]>2)continue;
    ++tuples;
    if(min({nr[t],nr[x],nr[y],nr[z]})==1)one++;
    for(auto ct:corrections[t])for(auto cx:corrections[x])for(auto cy:corrections[y])for(auto cz:corrections[z]){
        tests++;
        Basis B;for(auto u:N)B.add(u);
        B.add(ct^cx);B.add(ct^cy);B.add(ct^cz);
        auto rows=B.rows();
        if(seen.insert(rows).second)dims[B.n]++;
    }
  }
 }
 cout<<"independent_triples "<<groups<<" cross_witnesses "<<tuples<<" rank_one_cases "<<one<<" correction_tests "<<tests<<" unique_spaces "<<seen.size()<<"\n";
 long long exact=0,extra=0,open=0;int shown=0;long long cnt[7][7]={};
 for(auto rows:seen){
    Basis B;for(U u:rows)B.add(u);
    vector<U> inside;
    for(U u:blades)if(B.red(u)==0)inside.push_back(u);
    Basis D;for(U u:inside)D.add(u);
    cnt[B.n][D.n]++;
    if(D.n==B.n){exact++;if(shown++<4){for(auto x:rows)cerr<<x<<" ";cerr<<"\n";}continue;}
    if(B.n<5){open++;continue;}
    if(B.n==6)continue;
    set<U> cosets;
    for(U u:blades)cosets.insert(B.red(u));
    for(U v:cosets)if(v){
        Basis E=D;
        for(U u:blades)if(B.red(u)==v){E.add(u);if(E.n==6)break;}
        if(E.n==6){extra++;break;}
    }
 }
 for(int i=0;i<=6;i++)for(int j=0;j<=6;j++)if(cnt[i][j])cout<<"dimension "<<i<<" simple_rank "<<j<<" count "<<cnt[i][j]<<"\n";
 cout<<"exact "<<exact<<" extra "<<extra<<" open "<<open<<"\n";
}
