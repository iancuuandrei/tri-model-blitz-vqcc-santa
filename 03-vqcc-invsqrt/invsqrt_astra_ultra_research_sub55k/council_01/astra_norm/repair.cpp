/* SPDX-License-Identifier: Apache-2.0
  Re-solve a 16-switch neighborhood. Both replacement transpositions have
  unconstrained endpoints and insertion gaps, and all controls are reoptimized.
*/
#include <array>
#include <cassert>
#include <cstdio>
#include <ctime>
#include <cstdlib>
#include <algorithm>
#include <windows.h>
#include <psapi.h>
using namespace std;
using U=unsigned long long;
using u=unsigned;
using Net=array<int,16>;
constexpr int L=11,D=16;
constexpr U ID=0xa9876543210ull;
int et[55],num,A[256],B[256];u goal[L];
U pair_start[L][L],pair_goal[L][L];
U counts[13],visited,wins;
U sw(U x,int e){
  int i=A[e]*4,j=B[e]*4;U d=((x>>i)^(x>>j))&15;
  return x^(d<<i)^(d<<j);
}
void init(){
  for(int a=0;a<L;a++)for(int b=a+1;b<L;b++){
    int e=16*a+b;et[num]=e;A[e]=a;B[e]=b;
    pair_start[a][b]=pair_start[b][a]=1ull<<num;num++;
  }
  for(int j=0;j<L;j++){
    goal[j]=(2u<<j)-1;
    if(j==10)goal[j]^=1;
    for(int k=0;k<j;k++)for(int s=0;s<=k;s++)pair_goal[k][j]|=pair_start[k-s][j-s];
  }
}
bool single(const Net&w){
  u path[11]={1,2,4,8,16,32,64,128,256,512,1024};
  for(auto e:w){int a=A[e],b=B[e];path[a]=path[b]=path[a]|path[b];}
  for(int j=10;j>=1;j--)if((path[j]&goal[j])!=goal[j])return false;
  return true;
}
bool pairs(const Net&w){
  U tmp[11][11];__builtin_memcpy(tmp,pair_start,sizeof(tmp));
  for(auto e:w){
    int a=A[e],b=B[e];
    for(int j=0;j<L;j++)if(j!=a&&j!=b)tmp[a][j]=tmp[j][a]=tmp[b][j]=tmp[j][b]=tmp[a][j]|tmp[b][j];
  }
  for(int j=10;j>=1;j--)for(int k=j-1;k>=1;k--)if((tmp[k][j]&pair_goal[k][j])!=pair_goal[k][j])return false;
  return true;
}
int rev(int m){int x=0;for(int j=0;j<6;j++)x=2*x+(m>>j&1);return x;}
int solve(const Net&w,int *mask){
  U left[1024],right[64];left[0]=right[0]=ID;
  for(int j=0;j<10;j++)for(int h=0;h<(1<<j);h++)left[h+(1<<j)]=sw(left[h],w[j]);
  for(int j=0;j<6;j++)for(int h=0;h<(1<<j);h++)right[h+(1<<j)]=sw(right[h],w[15-j]);
  U r[11][11]={};
  for(int i=0;i<64;i++){
    auto x=right[i];
    for(int j=0;j<11;j++,x>>=4)r[j][x&15]|=1ull<<i;
  }
  for(int k=1;k<=9;k++){
    bool ok=false;
    for(int m=0;m<1024;m++){
      U x=left[m],v=~0ull;
      for(int j=0;j<11&&v;j++,x>>=4)if((x&15)+k<11)v&=r[j][(x&15)+k];
      if(v){ok=true;mask[k]=m+(rev(__builtin_ctzll(v))<<10);break;}
    }
    if(!ok)return k-1;
  }
  return 9;
}
void test(const Net&w){
  visited++;
  if(!single(w))return;
  counts[0]++;
  if(!pairs(w))return;
  counts[1]++;
  int masks[11];int depth=solve(w,masks);
  for(int i=1;i<=depth;i++)counts[i+1]++;
  if(depth==9){
    printf("WIN");for(auto e:w)printf(" %x",e);printf(" |");for(int j=1;j<=9;j++)printf(" %x",masks[j]);puts("");fflush(stdout);
    wins++;
  }
}
void search(const Net&origin){
 for(int i=0;i<16&&!wins;i++)for(int j=i+1;j<16&&!wins;j++){
    int part[14],p=0;
    for(int a=0;a<16;a++)if(a!=i&&a!=j)part[p++]=origin[a];
    for(int s=0;s<16&&!wins;s++)for(int t=s+1;t<16&&!wins;t++){
       Net w{};p=0;
       for(int a=0;a<16;a++)if(a!=s&&a!=t)w[a]=part[p++];
       for(int f:et)for(int e:et){w[s]=f;w[t]=e;test(w);}
    }
 }
}
int main(){
 assert(SetProcessWorkingSetSizeEx(GetCurrentProcess(),1u<<20,424u<<20,4));
 init();
 const Net seeds[]={{0x45,1,0x57,0x23,0x13,0x15,4,0x26,2,0x2a,0x8a,0x19,0x9a,0x37,0x46,8},
 {4,0x18,0x14,2,0x15,0x36,6,4,0x19,0x28,0x37,0x56,0x79,0xa,0x9a,0x38}};
 for(auto seed:seeds){
   visited=0;fill(counts,counts+13,0);search(seed);
   PROCESS_MEMORY_COUNTERS pp{};GetProcessMemoryInfo(GetCurrentProcess(),&pp,sizeof(pp));
   printf("trials %llu thresholds",visited);for(int j=0;j<11;j++)printf(" %llu",counts[j]);
   printf(" wins %llu peak %llu seconds %.2f\n",wins,(U)pp.PeakWorkingSetSize,double(clock())/CLOCKS_PER_SEC);
   fflush(stdout);
 }
 return 0;
}
