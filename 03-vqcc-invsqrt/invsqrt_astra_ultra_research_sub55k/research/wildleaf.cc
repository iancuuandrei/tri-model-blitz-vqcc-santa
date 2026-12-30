// SPDX-License-Identifier: Apache-2.0
// Recover the affine side of a cube-plus-linear classifier from the small
// error set of an affine prediction. Factor the other side modulo the linear span.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <tuple>
#include <cassert>
#include <ctime>
#include <windows.h>
#include <psapi.h>
using U=uint64_t;using I=uint32_t;
struct B {
 U x[3];
 B operator^(const B&b)const{return {{x[0]^b.x[0],x[1]^b.x[1],x[2]^b.x[2]}};}
 B operator&(const B&b)const{return {{x[0]&b.x[0],x[1]&b.x[1],x[2]&b.x[2]}};}
 B&operator^=(const B&b){*this=*this^b;return *this;}
 int wt()const{return __builtin_popcountll(x[0])+__builtin_popcountll(x[1])+__builtin_popcountll(x[2]);}
 int low()const{return x[0]?__builtin_ctzll(x[0]):x[1]?64+__builtin_ctzll(x[1]):x[2]?128+__builtin_ctzll(x[2]):192;}
};
B X[31],T;
int dim=27,N;I A[192];
B eval(I mask){B r{};while(mask){r^=X[__builtin_ctz(mask)];mask&=mask-1;}return r;}
struct Mat {
 B cols[192]={};I label[192]={};bool use[192]={};
 bool add(B x,I i){
  while(x.low()!=192){
    int p=x.low();
    if(!use[p]){use[p]=true;cols[p]=x;label[p]=i;return true;}
    x^=cols[p];i^=label[p];
  }
  return false;
 }
 B reduce(B x,I&tag){
   B r{};tag=0;
   while(x.low()!=192){
     int p=x.low();
     if(!use[p]){r.x[p/64]|=1ull<<(p%64);x.x[p/64]^=1ull<<(p%64);}
     else{x^=cols[p];tag^=label[p];}
   }
   return r;
 }
};
struct Fit {
 U R[31][31]={},cur[31]={};
 U piv[64];I path[64];I age[64]={},it=0;
 U goal=0;
 bool solve(I&v){
  ++it;
  for(int j=1;j<dim;j++){
    U z=cur[j];I m=1u<<j;
    while(z){
     int s=__builtin_ctzll(z);
     if(age[s]!=it){age[s]=it;piv[s]=z;path[s]=m;break;}
     z^=piv[s];m^=path[s];
    }
  }
  v=0;U g=goal;
  while(g){
   int p=__builtin_ctzll(g);if(age[p]!=it)return false;
   g^=piv[p];v^=path[p];
  }
  return true;
 }
};
long long tested=0;
bool right(I l,I f,int cap){
 B Z=eval(f),y=(T^eval(l))&Z;Mat M;
 for(int i=0;i<dim;i++)M.add(Z&X[i],1u<<i);
 int count=0;int pos[192];
 for(int j=0;j<N;j++)if((Z.x[j/64]>>(j%64)&1)&&!M.use[j])pos[j]=count++;
 if(count>63)return false;
 auto val=[&](B x){
   I r=0;x=M.reduce(x,r);
   U a=0;
   for(int i=0;i<3;i++)for(U s=x.x[i];s;s&=s-1)a|=1ull<<pos[64*i+__builtin_ctzll(s)];
   return a;
 };
 Fit s;s.goal=val(y);
 for(int i=1;i<dim;i++)for(int j=1;j<i;j++)s.R[i][j]=s.R[j][i]=val(Z&X[i]&X[j]);
 int t=std::min(dim-2,cap);
 for(I i=1;i<1u<<t;i++){
   int a=1+__builtin_ctz(i);
   for(int j=1;j<dim;j++)s.cur[j]^=s.R[a][j];
   I b=0;
   if(!s.solve(b))continue;
   I u=(i^(i>>1))<<1,w=0;
   assert(M.reduce(y^(Z&eval(u)&eval(b)),w).low()==192);
   assert((T^eval(l)^(Z&(eval(w)^(eval(u)&eval(b))))).low()==192);
   printf("answer %u %u %u %u %u\n",l,f,w,u,b);fflush(stdout);
   tested+=i;return true;
 }
 tested+=(1u<<t)-1;
 return false;
}
using Trip=std::tuple<int,I,I>;
int main(int argc,char**argv){
 assert(argc>=7);
 FILE*in=fopen(argv[1],"rb");assert(in);
 int rounds=atoi(argv[2]);dim=atoi(argv[3]);T.x[0]=(1ull<<atoi(argv[4]))-1;
 int cut=atoi(argv[5]);int cap=atoi(argv[6]);
 for(int row=0;row<rounds&&fread(X,sizeof(B),dim,in)==size_t(dim);row++){
   N=X[0].wt();assert(N<=192);
   for(int j=0;j<N;j++){
     A[j]=0;for(int a=0;a<dim;a++)A[j]|=I(X[a].x[j>>6]>>(j&63)&1)<<a;
   }
   B cur=T;std::vector<Trip> choices;
   I piv[31],age[31]={},ep=0;
   int best=999;long long splits=0,probes=0;
   auto scan=[&](B err,I mask){
     probes++;ep++;int r=0;
     for(int b=0;b<3;b++)for(U e=err.x[b];e;e&=e-1){
        I x=A[64*b+__builtin_ctzll(e)];
        while(x){
          int j=__builtin_ctz(x);
          if(age[j]!=ep){
            age[j]=ep;piv[j]=x;if(++r==dim)return;break;
          }
          x^=piv[j];
        }
     }
     I K[31];int n=0;
     for(int j=dim-1;j>=0;j--)if(age[j]!=ep){
       I k=1u<<j;
       for(int i=j-1;i>=0;i--)if(age[i]==ep&&__builtin_parity(k&piv[i]))k|=1u<<i;
       K[n++]=k;
     }
     I f=1;B S=X[0];
     for(I i=1;i<(1u<<std::min(n,12));i++){
       I j=K[__builtin_ctz(i)];
       f^=j;S^=eval(j);int h=S.wt();splits++;
       if(h>std::min(best+3,dim*2+21))continue;
       if(h<best)best=h;
       if(choices.size()<500000)choices.push_back({h,mask,f});
     }
   };
   for(I i=1;i<(1u<<(dim-1));i++){
     cur^=X[1+__builtin_ctz(i)];
     int w=cur.wt();I m=(i^(i>>1))<<1;
     if(w<=cut)scan(cur,m);
     else if(N-w<=cut)scan(cur^X[0],m^1);
   }
   std::sort(choices.begin(),choices.end());
   printf("row %d count %d tests %lld splits %lld choices %zu best %d seconds %.3f\n",row,N,probes,splits,choices.size(),best,clock()/double(CLOCKS_PER_SEC));fflush(stdout);
   int rounds=0;bool ok=false;
   for(auto [h,m,f]:choices){
      if(rounds>=4)break;
      assert(((T^eval(m))&eval(f)).wt()==(T^eval(m)).wt());
      printf("try %d h %d masks %u %u\n",row,h,m,f);fflush(stdout);
      if(right(m,f,cap)){printf("row %d\n",row);fflush(stdout);ok=true;break;}
      rounds++;
   }
   if(ok)break;
 }
 fclose(in);
 PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
 printf("steps %lld peak %llu s %.2f\n",tested,(unsigned long long)p.PeakWorkingSetSize,clock()/double(CLOCKS_PER_SEC));
}
