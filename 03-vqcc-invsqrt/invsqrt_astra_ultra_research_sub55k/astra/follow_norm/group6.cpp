// Check arbitrary grouped six-slot subshifts for all words up to seven edges.
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <vector>
#include <array>
#include <map>
#include <cstring>
#include <ctime>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif
using namespace std;
using P=array<int,6>;using U=uint64_t;
struct Job {int index; P target[10];};
vector<Job> jobs;
using Row=array<U,2>;
Row match[10][720];
int sw[720][15];
int A[15],B[15],H[15],E[15]; int ed=0;
long long visits[8],passed[8];
void setup(){
 P p={0,1,2,3,4,5};
 map<P,int> ids;
 do {ids.emplace(p,ids.size());}while(next_permutation(p.begin(),p.end()));
 for(int i=0;i<6;i++)for(int j=i+1;j<6;j++)A[ed]=i,B[ed]=j,H[ed++]=(1<<i)|(1<<j);
 for(auto &[v,i]:ids){
    for(int e=0;e<15;e++){
        auto g=v;
        for(auto&x:g)if(x==A[e]||x==B[e])x^=A[e]^B[e];
        sw[i][e]=ids[g];
    }
    for(int j=0;j<int(jobs.size());j++)for(int k=1;k<10;k++){
      bool yes=true;
      for(int l=0;l<6;l++)if(jobs[j].target[k][l]>=0 && v[l]!=jobs[j].target[k][l])yes=false;
      if(yes)match[k][i][j/64]|=U(1)<<(j%64);
    }
 }
}
int perms[8][128];
void test(int d){
 int n=1<<d;
 Row left={~U(0),~U(0)};
 for(int k: {1,2,3,4,5,6,7,8,9}){
    Row a={};
    for(int i=0;i<n;i++){auto &v=match[k][perms[d][i]];a[0]|=v[0];a[1]|=v[1];}
    left[0]&=a[0];left[1]&=a[1];if(!(left[0]|left[1]))return;
 }
 for(int z=0;z<2;z++){
   auto x=left[z];
   while(x){
      int j=__builtin_ctzll(x)+64*z;x&=x-1;
      passed[d]++;
      printf("%d %d",jobs[j].index,d);
      for(int e=0;e<d;e++)printf(" %d",A[E[e]]*16+B[E[e]]);
      printf("\n");
   }
 }
}
void search(int d){
 visits[d]++;
 if(d>=5)test(d);
 if(d==7)return;
 for(int i=0;i<15;i++){
   bool skip=false;
   for(int j=d-1;j>=0;j--){
     int a=E[j];
     if(H[a]&H[i]){skip=i==a;break;}
     if(a>i){skip=true;break;}
   }
   if(skip)continue;
   E[d]=i;
   int n=1<<d;
   memcpy(perms[d+1],perms[d],n*sizeof(int));
   for(int a=0;a<n;a++)perms[d+1][a+n]=sw[perms[d][a]][i];
   search(d+1);
 }
}
int main(int argc,char**argv){
 Job j;
 while(scanf("%d",&j.index)==1){
    for(auto &v:j.target)for(auto &x:v)if(scanf("%d",&x)!=1)return 3;
    jobs.push_back(j);
 }
 if(jobs.size()>128||jobs.empty())return 2;
 setup();search(0);
 for(int i=5;i<=7;i++)fprintf(stderr,"depth %d checked %lld accepted %lld\n",i,visits[i],passed[i]);
 fprintf(stderr,"seconds %.2f jobs %d\n",clock()/double(CLOCKS_PER_SEC),int(jobs.size()));
#ifdef _WIN32
 PROCESS_MEMORY_COUNTERS p;GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof p);fprintf(stderr,"RSS %llu\n",(unsigned long long)p.PeakWorkingSetSize);
#endif
}
