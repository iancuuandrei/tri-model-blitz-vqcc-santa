// SPDX-License-Identifier: Apache-2.0
// Truth vectors on at most 64 admitted points. Search three hidden products,
// then a quadratic of rank two or four on the nine exposed coordinates.
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cassert>
#include <ctime>
#include <random>
#include <windows.h>
#include <psapi.h>
using U=uint64_t;
struct Space{
 U p[64]={},label[64]={};
 U reduce(U x){
  U tmp=0;
  while(x){int i=__builtin_ctzll(x);if(!p[i]){tmp|=1ull<<i;x&=x-1;}else x^=p[i];}
  return tmp;
 }
 bool solve(U x,U &tag){
  tag=0;while(x){int i=__builtin_ctzll(x);if(!p[i])return false;x^=p[i];tag^=label[i];}return true;
 }
 bool add(U x,U z=0,U*ret=nullptr){
  while(x){int i=__builtin_ctzll(x);if(!p[i]){p[i]=x;label[i]=z;return true;}x^=p[i];z^=label[i];}
  if(ret)*ret=z;
  return false;
 }
};
U coords[1024]={};
struct Pair{int a,b;};
std::vector<Pair> forms(int n){
 std::vector<Pair> f;
 for(int a=1;a<1<<n;a++)for(int b=a+1;b<1<<n;b++)if((a^b)>b)f.push_back({a,b});
 return f;
}
U peak(){PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));return p.PeakWorkingSetSize;}
void append(int n,U val){for(int i=0;i<1<<n;i++)coords[i+(1<<n)]=coords[i]^val;}
int factor(int N,U repr,int lim,Pair *pr,int&aff){
 int Q[12]={};
 aff=int(repr&((1ull<<(N+1))-1));repr>>=N+1;
 for(int i=1;i<N;i++)for(int j=0;j<i;j++,repr>>=1)if(repr&1)Q[i]|=1<<j,Q[j]|=1<<i;
 int rank=0;
 for(int i=0;i<N;i++)if(Q[i]){
    if(rank>=lim)return 999;
    int j=__builtin_ctz(Q[i]);int a=Q[j],b=Q[i];pr[rank++]={a,b};aff^=a&b;
    for(int t=0;t<N;t++)Q[t]^=((a>>t&1)?b:0)^((b>>t&1)?a:0);
 }
 return rank;
}
int main(int argc,char**argv){
 assert(argc>=5);
 auto fp=fopen(argv[1],"r");assert(fp);
 int id,n;U mask,goal,seed=atoi(argv[3]),lim=atoll(argv[4]);int maxr=argc>5?atoi(argv[5]):2;
 int job=atoi(argv[2]);
 while(fscanf(fp,"%d%d%llu%llu",&id,&n,&mask,&goal)==4){
  if(id!=job)continue;
  assert(n<=6);fclose(fp);
  for(int j=0;j<n;j++){
   U w=0;for(int z=0;z<(1<<n);z++)if(z>>j&1)w|=1ull<<z;
   append(j,w&mask);
  }
  std::mt19937_64 rnd(seed);
  auto A=forms(n),B=forms(n+1),C=forms(n+2);
  std::shuffle(A.begin(),A.end(),rnd);
  std::shuffle(B.begin(),B.end(),rnd);
  std::shuffle(C.begin(),C.end(),rnd);
  U classes=0,pairs=0,passed=0,tests=0,ok=0,hits=0;
  int N=n+2;
  for(Pair h:A){
   U v=coords[h.a]&coords[h.b];append(n,v);
   for(Pair j:B){
    if(j.b<(1<<n)&&j.a<=h.a)continue;
    U w=coords[j.a]&coords[j.b];append(n+1,w);
    Space basis;basis.add(mask);
    bool indep=true;
    for(int i=0;i<N;i++)if(!basis.add(coords[1<<i])){indep=false;break;}
    if(!indep)continue;
    for(int i=1;i<N;i++)for(int r=0;r<i;r++)basis.add(coords[1<<i]&coords[1<<r]);
    pairs++;
    U res=basis.reduce(goal);
    if(!res)continue;
    U f[8][8][8]={};
    Space reachable;
    for(int i=2;i<N;i++)for(int j1=1;j1<i;j1++)for(int k=0;k<j1;k++){
      U r=basis.reduce(coords[1<<i]&coords[1<<j1]&coords[1<<k]);
      f[i][j1][k]=f[i][k][j1]=f[j1][i][k]=f[j1][k][i]=f[k][i][j1]=f[k][j1][i]=r;
      reachable.add(r);
    }
    U ta;if(!reachable.solve(res,ta))continue;
    passed++;
    U outer[256][8][8]={};
    for(int b0=1;b0<(1<<N);b0++){
       int z=__builtin_ctz(b0);
       for(int i=0;i<N;i++)for(int r=0;r<N;r++)outer[b0][i][r]=outer[b0&(b0-1)][i][r]^f[z][i][r];
    }
    for(Pair k:C){
     tests++;
     if(tests>lim)goto done;
     U lines[8]={};
     for(int s=k.b;s;s&=s-1){
       int b=__builtin_ctz(s);
       for(int t=0;t<N;t++)lines[t]^=outer[k.a][b][t];
     }
     U y=res;
     for(int t=0;t<N&&y;t++)if(lines[t]){
        U a=lines[t],pivot=a&-a;
        if(y&pivot)y^=a;
        for(int u=t+1;u<N;u++)if(lines[u]&pivot)lines[u]^=a;
     }
     if(y)continue;
     ok++;
     U g=coords[k.a]&coords[k.b];
     append(N,g);int D=N+1;
     Space s;s.add(mask,1<<D);
     for(int i=0;i<D;i++)if(!s.add(coords[1<<i],1<<i)){indep=false;break;}
     if(!indep){indep=true;continue;}
     U a=0,ker[48]={},tmp=0;
     int d=0;
     for(int i=1,p=D+1;i<D;i++)for(int r=0;r<i;r++,p++)
        if(!s.add(coords[1<<i]&coords[1<<r],1ull<<p,&tmp))ker[d++]=tmp;
     assert(s.solve(goal,a));if(d>17)continue;
     for(int z=0;z<1<<d;z++){
        if(z)a^=ker[__builtin_ctz(z)];
        Pair P[6]={};int aff=0;int t=factor(D,a,maxr,P,aff);
        if(t>maxr)continue;
        U check=coords[aff&((1<<D)-1)]^(aff>>D?mask:0);
        for(int l=0;l<t;l++)check^=coords[P[l].a]&coords[P[l].b];
        assert(check==goal);
        hits++;
        printf("solution %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",id,n,h.a,h.b,j.a,j.b,k.a,k.b,t,P[0].a,P[0].b,P[1].a,P[1].b,aff);fflush(stdout);
        if(hits>=5||t<maxr)goto done;
        break;
     }
    }
   }
   classes++;
   if(classes%20==0){printf("progress %d %llu %llu %llu %llu %llu %.3f\n",id,classes,pairs,passed,tests,ok,clock()/double(CLOCKS_PER_SEC));fflush(stdout);}
  }
done:
  printf("end %d %llu %llu %llu %llu %llu %llu peak %llu s %.3f\n",id,classes,pairs,passed,tests,ok,hits,peak(),clock()/double(CLOCKS_PER_SEC));
  return 0;
 }
 return 1;
}
