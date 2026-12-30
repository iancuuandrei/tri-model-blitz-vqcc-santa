// SPDX-License-Identifier: Apache-2.0
#include <windows.h>
#include <psapi.h>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <cassert>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
using U=uint64_t;
struct Linear{
 U base[64]={},label[64]={};
 bool add(U val,U tag,U*dep){
    while(val){
       int j=__builtin_ctzll(val);
       if(!base[j]){base[j]=val;label[j]=tag;return true;}
       val^=base[j];tag^=label[j];
    }
    *dep=tag;return false;
 }
 bool solve(U v,U&net){
    net=0;while(v){
       int j=__builtin_ctzll(v);if(!base[j])return false;
       v^=base[j];net^=label[j];
    }return true;
 }
};
struct Half{U mask,t;};
using uint=unsigned int;
uint wedge[256][256];
int rank4(uint q,int* span){
   int R[8]={};
   for(int i=1,j=0;i<8;i++)for(int l=0;l<i;l++,j++)if(q>>j&1)R[i]|=1<<l,R[l]|=1<<i;
   int t[8]={},d=0;
   for(int x:R)while(x){
      int j=__builtin_ctz(x);
      if(!t[j]){
         if(d>=4)return 5;
         t[j]=x;
         for(int k=0;k<(1<<d);k++)span[(1<<d)+k]=span[k]^x;
         d++;break;
      }
      x^=t[j];
   }
   return d;
}
struct Digits{
 U data[4];
 bool operator==(const Digits&t)const{return std::equal(data,data+4,t.data);}
};
struct Hash{
 size_t operator()(const Digits &x)const{U u=374761393;for(U v:x.data){u^=v;u*=11400714819323198485ull;u^=u>>35;}return size_t(u);}
};
static std::unordered_set<Digits,Hash> memo;
int main(int argc,char**argv){
   if(argc!=4)return 1;
   FILE*fp=fopen(argv[1],"r"),*set=fopen(argv[2],"rb"),*fo=fopen(argv[3],"w");
   assert(fp&&set&&fo);Half V[256];unsigned int n=fread(V,sizeof(Half),256,set);
   std::unordered_map<uint,int> table;
   for(int a=1;a<256;a++)for(int b=a+1;b<256;b++){
      uint val=0;
      for(int i=1,j=0;i<8;i++)for(int h=0;h<i;h++,j++)
          val+=((((a>>i)&(b>>h))^((b>>i)&(a>>h)))&1)<<j;
      wedge[a][b]=wedge[b][a]=val;
      if((a^b)>b)table[val]=a|(b<<8);
   }
   U X[256]={};int total=0,rk4=0,large=0,items=0,maxd=0;
   for(int i=1;i<64;i++)for(int j=0;j<64;j++)if(__builtin_parity(i&j))X[i]|=1ull<<j;
   int id,p,q,k,l,prev=-1,kept=0;
   while(fscanf(fp,"%d%d%d%d%d",&id,&p,&q,&k,&l)==5){
      assert(id>=0&&id<int(n));
      if(prev!=id){prev=id;memo.clear();}
       auto [mask,y]=V[id];U A=X[p]&X[q];
      for(int i=0;i<64;i++)X[i+64]=X[i]^A;
      U B=X[k]&X[l];for(int i=0;i<128;i++)X[i+128]=X[i]^B;
      Linear Z;U u=0,ker[64],answer;int d=0;
      Z.add(mask,1<<8,&u);
      for(int i=0;i<8;i++)assert(Z.add(X[1<<i]&mask,1u<<i,&u));
      for(int i=1,j=9;i<8;i++)for(int h=0;h<i;h++,j++)
         if(!Z.add(mask&X[1<<i]&X[1<<h],1ull<<j,&u))ker[d++]=u;
      assert(Z.solve(y&mask,answer));
      maxd=std::max(maxd,d);total++;
      if(d>14){large++;continue;}
      std::unordered_set<uint> found;
      for(int j=0;j<(1<<d);j++){
         if(j)answer^=ker[__builtin_ctz(j)];
         int S[16]={};
         uint quad=uint(answer>>9);if(rank4(quad,S)!=4)continue;rk4++;
         for(int s=1;s<16;s++)for(int t=s+1;t<16;t++){
            int a=S[s],b=S[t];
            if(b<a)std::swap(a,b);
            if((a^b)<b)continue;
            auto el=table.find(quad^wedge[a][b]);if(el==table.end())continue;
            int c=el->second&255,e=el->second>>8;
            int f0=(answer&511)^(a&b)^(c&e);
            U z=X[a]&X[b],r=X[c]&X[e];
            U W=X[f0&255]^z^r^(f0&256?~0ull:0);
            assert(!((W^y)&mask));
            if(!found.insert(wedge[a][b]).second)continue;
            items++;
            auto strip=[&](U x){
               if(x&1)x=~x;
               for(int i=1;i<64;i*=2)if(x>>i&1)x^=X[i];
               return x;
            };
            Digits sig{{strip(A),strip(B),strip(z),strip(W)}};
            for(int j=0;j<3;j++){
               for(int i=j+1;i<3;i++)if(sig.data[i]>sig.data[j])std::swap(sig.data[j],sig.data[i]);
               if(!sig.data[j])break;
               U v=1ull<<(63-__builtin_clzll(sig.data[j]));
               for(int i=0;i<4;i++)if(i!=j&&(sig.data[i]&v))sig.data[i]^=sig.data[j];
            }
            if(!memo.insert(sig).second)continue;
            kept++;
            fprintf(fo,"%d %d %d %d %d %d %d %d %d %d\n",id,p,q,k,l,a,b,c,e,f0);
         }
      }
   }
   fclose(fo);fclose(fp);fclose(set);
   PROCESS_MEMORY_COUNTERS pp{};GetProcessMemoryInfo(GetCurrentProcess(),&pp,sizeof(pp));
   printf("sets %u cases %d maxdim %d capped %d rank4 %d networks %d kept %d peak %llu seconds %.3f\n",n,total,maxd,large,rk4,items,kept,(unsigned long long)pp.PeakWorkingSetSize,clock()/double(CLOCKS_PER_SEC));return 0;
}
