// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <vector>
#include <unordered_map>
#include <algorithm>
using U=uint64_t;
struct Reduce{
 U p[64]{},a[64]{};
 void add(U u,U m){while(u){int i=63-__builtin_clzll(u);if(!p[i]){p[i]=u;a[i]=m;return;}u^=p[i];m^=a[i];}}
 U tab[6][256]{},corr[6][256]{};
 void prep(){for(int i=0;i<6;i++)for(int j=0;j<256;j++){
 U v=U(j)<<(8*i),m=0;
 for(int k=47;k>=0;k--)if(v>>k&1){v^=p[k];m^=a[k];}
 tab[i][j]=v;corr[i][j]=m;}}
 U operator()(U u){U v=0;for(int i=0;i<6;i++)v^=tab[i][u>>(8*i)&255];return v;}
 U solution(U u){U v=0;for(int i=0;i<6;i++)v^=corr[i][u>>(8*i)&255];return v;}
};
int main(){
 U X[128]{},z;
 while(scanf("%llu",&z)==1){
 for(int i=0;i<7;i++){U x; if(scanf("%llu",&x)!=1)return 1;
 for(int j=0;j<(1<<i);j++)X[j+(1<<i)]=X[j]^x;}
 bool done=false;
 for(int l=1;l<64&&!done;l++){
 Reduce r; r.add(X[64],64);
 for(int i=0;i<6;i++){r.add(X[1<<i],1<<i);r.add(X[1<<i]&X[l],1<<(7+i));}
 r.prep();
 std::unordered_map<U,int> dict;
 for(int a=0;a<64;a++)for(int b=0;b<=a;b++)dict[r(X[a]&X[b])]=a+128*b;
 for(int i=1;i<64&&!done;i++)for(int j=1;j<i&&!done;j++)if((i^j)>i){
 U t=X[i]&X[j];
 for(int a=1;a<64&&!done;a++)for(int b=0;b<64;b++){if(b>(a^b))continue;
 U h=X[a]&(X[b]^t);
 for(int m:{l,l+64}){
 U u=z^t^(h&X[m]); auto it=dict.find(r(u));if(it==dict.end())continue;
 int d=it->second&127,e=it->second>>7;
 U k=r.solution(u^(X[d]&X[e]));
 printf("first %d %d next %d %d last %d %d %d final %llu %llu\n",i,j,a,b,m,d,e,k&127,k>>7);
 fflush(stdout); done=true;break;}
 if(done)break;}
 }}
 if(!done)puts("none");fflush(stdout);
 }
}


