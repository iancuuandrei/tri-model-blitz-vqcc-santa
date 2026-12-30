// SPDX-License-Identifier: Apache-2.0
#define FZ_IMPORT
#include "fz65.cc"
#include <ctime>
struct Input { int x,j,bit;unsigned mask;I zero,one,flip0,flip1;};
using S=unsigned;
struct R{int y,raw,low,old;};
inline R evaluate(int q,int u,int horizon,int choose){
    int d=q*2+1;
    int a=(1<<27)+u,h=a/(2*d),v=a-(2*h+1)*d;
    int y=h*2+(v>=0),ref=0,raw=0,r=0,value=0;
    for(int j=1;j<=7;j++){
        int s=v<0;if(j==2)ref=s;
        int A=(d>>(j-1))&1,B=(d>>max(0,j-2))&1;
        int c=j==1?s:j==2?1-s:j<=4?(s==ref?B:A):j<7?A:(d>>7)&1;
        if(j==horizon){raw=y;r=v;value=c;c=choose;}
        int p=j==7;
        v=sx(v+(s*2-1)*(((d>>(j+p))+c)<<p),10-j);y=2*y+(v>=0);
    }
    return {y,raw,r,value};
}
inline I cost(CR &a,int y,Ref&r){
    if((y>>25)!=1)return -9000000000000000000LL;
    U w=form(y,a.k),b=(U(a.oct)<<61)+(w<<28);
    b+=price[0][w&255]+price[1][w>>8&255]+price[2][w>>16&255]+price[3][w>>24&255]+price[4][(w>>32)&1];
    I err=I(b-r.t);return I(r.s)-(err<0?-err:err);
}
int main(int argc,char**argv){
   assert(argc==2);cfg();
   FILE*f=fopen("scratch/words69.bin","rb"),*ref=fopen("scratch/targets.u64","rb"),*o=fopen(argv[1],"wb");assert(f&&ref&&o);
   static CR X[8192];static Ref T[8192];I mini=INT64_MAX;int n=0,seen[8]={};
   for(int i=0;i<N;i+=8192){
      int m=min(8192,N-i);
      assert(fread(X,sizeof(CR),m,f)==unsigned(m)&&fread(T,sizeof(Ref),m,ref)==unsigned(m));
      for(int j=0;j<m;j++){
          auto &x=X[j];int t=(x.P>>7)+2048,V=x.P*2+h0[t];
          V^=lowbit(x.q,V,x.k);
          for(int k=3;k<=4;k++){
            R a=evaluate(x.q,V,k,0),b=evaluate(x.q,V,k,1),c=evaluate(x.q,V^1,k,0),d=evaluate(x.q,V^1,k,1);
            I q=cost(x,a.y,T[j]),r=cost(x,b.y,T[j]),s=cost(x,c.y,T[j]),t=cost(x,d.y,T[j]);
            mini=min(mini,a.old?r:q);
            if(min(min(q,r),min(s,t))>150000000)continue;
            // low 7 denominator bits, previous quotient digits W_j ... W22,
            // three saturated scale coordinates and constant one.
            S mask=unsigned(x.q&127)|((unsigned(a.raw)&((1u<<(22-(8-k)))-1))<<7)|(unsigned(min(int(x.k),7))<<26)|(1u<<29);
            Input ent{i+j+1,k,a.old,mask,q,r,s,t};assert(sizeof(ent)==48);
            fwrite(&ent,sizeof(ent),1,o);n++;seen[k]++;
          }
      }
   }
   assert(mini==61689477);fclose(f);fclose(ref);fclose(o);
   PROCESS_MEMORY_COUNTERS pp{};GetProcessMemoryInfo(GetCurrentProcess(),&pp,sizeof(pp));
   printf("rows %d cases %d (j3 %d j4 %d) margin %lld peak %llu s %.2f\n",N,n,seen[3],seen[4],(long long)mini,(unsigned long long)pp.PeakWorkingSetSize,clock()/double(CLOCKS_PER_SEC));return 0;
}
