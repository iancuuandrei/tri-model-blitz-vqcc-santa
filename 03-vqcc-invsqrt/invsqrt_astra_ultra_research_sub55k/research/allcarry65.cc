// SPDX-License-Identifier: Apache-2.0
#define main project_support
#include "qforms.cc"
#undef main
// Search a single nested product on each nontrivial affine cofactor.
struct Solve{
 U R[64]; unsigned W[64],When[64]={},it=0;
 void add(U x,unsigned w){
    while(x){
       int j=__builtin_ctzll(x);
       if(When[j]!=it){When[j]=it;R[j]=x;W[j]=w;break;}
       x^=R[j];w^=W[j];
    }
 }
 bool has(U v,unsigned &ret){
    ret=0;
    while(v){
       int j=__builtin_ctzll(v);if(When[j]!=it)return false;
       v^=R[j];ret^=W[j];
    }
    return true;
 }
 bool solve(U*x,U m,U b,unsigned &ret,U A=0){
    ++it;
    for(int i=1;i<=512;i*=2)add(x[i]&m,i);
    if(A){
       for(int i=1;i<512;i*=2)add(x[i]&A&m,i<<10);
    }
    return has(b&m,ret);
 }
};
int main(int argc,char**argv){
   if(argc!=5)return 1;
   FILE*fp=fopen(argv[1],"r"),*set=fopen(argv[2],"rb"),*fo=fopen(argv[3],"w");
   assert(fp&&set&&fo);Half V[256];unsigned int n=fread(V,sizeof(Half),256,set);
   U X[1024]={};
   for(int i=1;i<64;i++)for(int j=0;j<64;j++)if(__builtin_parity(i&j))X[i]|=1ull<<j;
   Solve H;
   int id,p,q,k,l,a,b,c,d,aff;
   int cap=atoi(argv[4]);int cnt=0,lin=0,hits=0;long long splits=0;
   while(fscanf(fp,"%d%d%d%d%d%d%d%d%d%d",&id,&p,&q,&k,&l,&a,&b,&c,&d,&aff)==10){
      assert(id>=0&&id<int(n));
      if(cnt>=cap)break;cnt++;
      auto [mask,y]=V[id^1];U A=X[p]&X[q];
      for(int i=0;i<64;i++)X[i+64]=X[i]^A;
      U B=X[k]&X[l];for(int i=0;i<128;i++)X[i+128]=X[i]^B;
      U Z=X[a]&X[b];for(int i=0;i<256;i++)X[i+256]=X[i]^Z;
      for(int i=0;i<512;i++)X[i+512]=~X[i];
      U W=X[aff&255]^Z^(X[c]&X[d])^(aff&256?~0ull:0);
      assert((V[id].mask&(W^V[id].t))==0);
      U goal=(W^y)&mask;
      ++H.it;
      H.add(mask,0);
      for(int j=1;j<512;j*=2){
          H.add(X[j]&mask,0);
          for(int k=1;k<j;k*=2)H.add(X[j]&X[k]&mask,0);
      }
      unsigned z=0;
      if(!H.has(goal,z))continue;
      lin++;
      for(int g=0;g<256;g++){
          unsigned t;
          splits++;
          if(H.solve(X,mask,goal,t,X[g])){
              unsigned v=t&1023,m=t>>10;
              assert(!(mask&(goal^X[v]^(X[g]&X[m]))));
              fprintf(fo,"%d %d %d %d %d %d %d %d %d %d %u %d %u\n",id,p,q,k,l,a,b,c,d,aff,v,g,m);
              fflush(fo);hits++;
              break; // Retain one solution per projected basis.
          }
      }
      if(cnt%20000==0){printf("prefix %d splits %lld affine %d time %.2f\n",cnt,splits,lin,clock()/double(CLOCKS_PER_SEC));fflush(stdout);}
   }
finish:
   fclose(fo);fclose(fp);fclose(set);
   PROCESS_MEMORY_COUNTERS pp{};GetProcessMemoryInfo(GetCurrentProcess(),&pp,sizeof(pp));
   printf("sets %u cases %d splits %lld affine %d hits %d peak %llu seconds %.3f\n",n,cnt,splits,lin,hits,(unsigned long long)pp.PeakWorkingSetSize,clock()/double(CLOCKS_PER_SEC));return 0;
}
