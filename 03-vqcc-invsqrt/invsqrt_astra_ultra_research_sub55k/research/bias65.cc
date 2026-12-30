// SPDX-License-Identifier: Apache-2.0
#include <ctime>
#define FZ_IMPORT
#include "fz65.cc"
struct Cell{I mi=INT64_MAX;int32_t worst,bad=0;void add(I m,int x){bad+=m<0;if(m<mi)mi=m,worst=x;}};
struct Us{Cell raw,opt;int errors=0,base=0;};
Us A[4096][13];int freq[4096];
bool valid(int p,int u){
   int t=p>>7,tt=u>>8;int c=tt-t;
   if(c< -1||c>8||((p<0)!=(u<0))||tt<-2048||tt>2047)return false;
   int sig=((tt^(tt>>20))>>6)|((c&1)<<5)|((u>>7&1)<<6);
   // The four exceptional words of the expanded-grid check share address 63.
   if(sig==63)return false;
   int s=sig>>6;int r=(sig&63)^(s*28);
   auto k=[&](int m){return __builtin_parity(r&m);};
   int a=k(5)&k(8);r|=a<<6;
   int b=k(22)&k(78);r|=b<<7;
   int z=k(16)&k(128);r|=z<<8;
   int f=1^k(144)^z^(k(56)&k(156));
   int g=1^k(4)^(k(188)&k(346));
   int ci=f^((s^1)&g);if(ci!=(c>>1&1))return false;
   int x4=sig>>4&1,x3=sig>>3&1,x2=sig>>2&1,lo=c&1;
   int h0=x4^lo^ci^((x3^lo^ci)&(x2^lo^f));
   int h1=x4^lo^ci^(x4&(lo^ci));if(h0!=(-c>>2&1)||h1!=(-c>>3&1))return false;
   for(int t0:{t,tt}){
      int zz=(t0^(t0>>20))>>8;
      int q0=zz&1,q1=zz>>1&1,q2=zz>>2&1;
      int maj=(ci^lo)&q2,t1=(lo^maj)&(q0^q2^maj),p1=(lo^ci^q1)&(q0^maj^t1);
      if(h0!=(lo^ci^q2^p1)||h1!=(lo^ci^q2^maj))return false;
   }
   return true;
}
int main(int argc,char**argv){
   assert(argc==2);cfg();
   FILE*f=fopen("scratch/words69.bin","rb"),*ref=fopen("scratch/targets.u64","rb"),*o=fopen(argv[1],"wb");assert(f&&ref&&o);
   static CR S[8192];static Ref T[8192];I mini=INT64_MAX;int wrong=0,mis=0;
   for(int i=0;i<N;i+=8192){
      int m=min(8192,N-i);
      assert(fread(S,sizeof(CR),m,f)==unsigned(m)&&fread(T,sizeof(Ref),m,ref)==unsigned(m));
      for(int j=0;j<m;j++){
          auto &x=S[j];int t=(x.P>>7)+2048;freq[t]++;
          for(int k=-6;k<=6;k++){
              auto &u=A[t][k+6];int w=2*x.P+h0[t]+2*k;
              int b=lowbit(x.q,w,x.k);I r0=margin(x.q,w,x.k,x.oct,T[j]),r1=margin(x.q,w^1,x.k,x.oct,T[j]);
              bool ok=valid(x.P,w);
              const I big=-9000000000000000000LL;
              I raw=b?r1:r0,opt=max(r0,r1);
              u.errors+=!ok;
              u.raw.add(ok?raw:big,i+j+1);u.opt.add(ok?opt:big,i+j+1);
              if(!k)mini=min(raw,mini),wrong+=!ok,mis+=raw<0;
          }
      }
   }
   assert(mini==61689477&&wrong==0&&mis==0);fwrite(A,sizeof(A),1,o);fwrite(freq,sizeof(freq),1,o);fclose(f);fclose(ref);fclose(o);
   PROCESS_MEMORY_COUNTERS pp{};GetProcessMemoryInfo(GetCurrentProcess(),&pp,sizeof(pp));
   printf("rows %d,candidates %d,model errors %d,phase misses %d,margin %lld,peak %llu,secs %.3f\n",N,13*N,wrong,mis,(long long)mini,(unsigned long long)pp.PeakWorkingSetSize,clock()/double(CLOCKS_PER_SEC));return 0;
}
