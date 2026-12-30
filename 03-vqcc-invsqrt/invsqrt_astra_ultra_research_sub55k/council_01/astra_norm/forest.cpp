/* SPDX-License-Identifier: Apache-2.0
  Median frame forest solver. Input words describe minimal factorizations for
  classes 0,1,2. Check all linear extensions up to disjoint commutations.
*/
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <cstdlib>
#include <algorithm>
#include <windows.h>
#include <psapi.h>
using namespace std;
using u=unsigned;
using U=unsigned long long;
constexpr int L=LANE;
constexpr int D=LANE==6?7:LANE+3;
constexpr int ALL=(1<<D)-1;
constexpr int N=1<<D;
using Row=array<unsigned short,L>;
int p[L],a[D],b[D],w[D],as[D],bs[D];
u pr[D],dest[L],incident[D],conflict[D];
u valid[N],orderid[N],stamp;
Row possible[N],reach[16];
U hist[D+1],passes[11],cutC,ca,sol;
int num;
FILE* fp;
inline void join(Row &x,const Row&y){for(int i=0;i<L;i++)x[i]|=y[i];}
inline void merge(Row &x,int j){x[a[j]]=x[b[j]]=x[a[j]]|x[b[j]];}
void dp(u v){
 if(orderid[v]==stamp)return;
 orderid[v]=stamp;ca++;
 if(!v){for(int i=0;i<L;i++)possible[0][i]=1u<<i;return;}
 Row res{};u can=0;
 for(u bits=v;bits;bits&=bits-1){
    int i=__builtin_ctz(bits);
    if(v&pr[i])continue;
    can|=1u<<i;
    int tail=v^(1u<<i);
    dp(tail);
    auto r=possible[tail];
    merge(r,i);join(res,r);
 }
 valid[v]=can;possible[v]=res;
}
inline U sw(U x,int i){
 U c=((x>>as[i])^(x>>bs[i]))&15;
 return x^(c<<as[i])^(c<<bs[i]);
}
U left[1<<(D-6)],right[64];
inline void finish(){
 passes[2]++;
 U v=0;for(int j=0;j<L;j++)v|=U(j)<<(4*j);
 left[0]=right[0]=v;
 for(int i=0;i<D-6;i++)for(int j=0;j<(1<<i);j++)left[j+(1<<i)]=sw(left[j],w[i]);
 for(int i=0;i<6;i++)for(int j=0;j<(1<<i);j++)right[j+(1<<i)]=sw(right[j],w[D-1-i]);
 U tab[11][11]={};
 for(int m=0;m<64;m++){
   U t=right[m];
   for(int j=0;j<L;j++,t>>=4)tab[t&15][j]|=1ull<<m;
 }
 int ans[11]={};
 for(int k=3;k<=9;k++){
   bool hit=false;
   for(int m=0;m<(1<<(D-6));m++){
     U s=~0ull,t=left[m];
     for(int j=0;j<L&&s;j++,t>>=4)if(int(t&15)<L-k)s&=tab[p[k+(t&15)]][j];
     if(s){hit=true;ans[k]=m+(__builtin_ctzll(s)<<(D-6));break;}
   }
   if(!hit)return;
   passes[k]++;
 }
 fprintf(fp,"solution %d ",num);for(int i=0;i<D;i++)fprintf(fp,"%d ",w[i]);for(int k=3;k<=9;k++)fprintf(fp,"%x ",ans[k]);fprintf(fp,"\n");fflush(fp);
 sol++;
}
void dfs(u v,u block,int d){
 hist[d]++;
 if(!v){finish();return;}
 // For a fixed suffix subset, possible[v][i] overestimates the sets
 // of attainable outputs of a token entering at i. An absent path is final.
 auto &z=possible[v];auto &r=reach[d];
 for(int j=L-1;j>=0;j--){
   u need=dest[j];
   for(u rr=r[j];need&&rr;rr&=rr-1)need &= ~z[__builtin_ctz(rr)];
   if(need){cutC++;return;}
 }
 for(u opts=valid[v]&~block;opts;opts&=opts-1){
    int i=__builtin_ctz(opts);u bit=1u<<i;
    // A noncommuting step wakes the older choice.
    u next=v^bit;
    // A repeat of the same swap with only disjoint swaps between
    // can be contracted by XORing its masks (excluded by the triangle bound).
    for(int h=d-1;h>=0;--h)if(conflict[i]>>w[h]&1u){
        if(incident[i]==incident[w[h]])goto skip;
        break;
    }
    w[d]=i;
    for(int j=0;j<L;j++){
        u x=r[j];if(x&incident[i])x|=incident[i];reach[d+1][j]=x;
    }
    dfs(next,block&~conflict[i],d+1);
 skip:
    block|=bit;
 }
}
bool read(){
 if(scanf("%d",p)!=1)return false;
 for(int i=1;i<L;i++)assert(scanf("%d",p+i)==1);
 int c1,c2;assert(scanf("%d%d",&c1,&c2)==2);
 for(int i=0;i<D;i++){
   int e;assert(scanf("%d",&e)==1);
   a[i]=e/16;b[i]=e%16;as[i]=a[i]*4;bs[i]=b[i]*4;
   incident[i]=(1<<a[i])|(1<<b[i]);pr[i]=0;conflict[i]=0;
 }
 for(int i=0;i<D;i++)for(int j=0;j<D;j++)if(incident[i]&incident[j]){
    conflict[i]|=1u<<j;
    if(j<i&&((i<c1)==(j<c1))&&((i<c2)==(j<c2)))pr[i]|=1u<<j;
 }
 for(int i=0;i<L;i++){
   dest[i]=0;reach[0][i]=1u<<i;
   for(int k=3;k<=9&&i+k<L;k++)dest[i]|=1u<<p[i+k];
 }
 return true;
}
void log(){
 PROCESS_MEMORY_COUNTERS pp{};GetProcessMemoryInfo(GetCurrentProcess(),&pp,sizeof(pp));
 printf("rows %d seconds %.2f peak %llu dp %llu pruned %llu visits",num,clock()/double(CLOCKS_PER_SEC),(U)pp.PeakWorkingSetSize,ca,cutC);
 for(auto x:hist)printf(" %llu",x);
 printf(" passes");for(int k=2;k<=9;k++)printf(" %llu",passes[k]);puts("");fflush(stdout);
}
int main(int argc,char**argv){
 assert(SetProcessWorkingSetSizeEx(GetCurrentProcess(),1u<<20,424u<<20,4));
 fp=fopen(L==11?"hits11.txt":L==10?"hits10.txt":"hits6.txt","w");assert(fp);
 assert(freopen(L==11?"forest11.dat":L==10?"forest10.dat":"forest6.dat","r",stdin));
 int cap=argc>1?atoi(argv[1]):200000;
 int start=argc>2?atoi(argv[2]):0;
 while(num<cap&&read()){
   stamp=++num;
   if(num<=start)continue;
   dp(ALL);dfs(ALL,0,0);
   if(sol&&L>6)break;
   if(num%10000==0)log();
 }
 log();fclose(fp);
}


