// SPDX-License-Identifier: Apache-2.0
#define main previous_classifier
#include "tree65.cc"
#undef main
#include <vector>
#include <array>
using std::vector;
struct Item {Col code;int mask;};
int main(int argc,char**argv){
   if(argc!=6)return 2;
   FILE*f=fopen(argv[1],"rb");if(!f||fread(X,sizeof(X),1,f)!=1)return 3;fclose(f);
   FILE*r=fopen(argv[2],"r");FILE*w=fopen(argv[3],"w");if(!r||!w)return 4;
   Fit T{};T.solve(M^Y);printf("ker %d\n",T.n);fflush(stdout);
   if(T.n>18)return 5;
   vector<Item> v;Col F=X[0];int k=1;
   int pc[256]={};
   for(int i=1;i<(1<<T.n);i++){
       int z=T.ker[__builtin_ctz(i)];k^=z; F^=value(z);
       v.push_back({F,k});
   }
   for(int j=63;j<255;j++){
       for(int i=0;i<T.n;i++)pc[j]|=int(value(T.ker[i]).v[j>>6]>>(j&63)&1)<<i;
       if(!pc[j])printf("impossible k7 %d\n",j+1);
   }
   // For B=1+ker, rows where A=1 and fi=0 require dot(ker,pc)=1.
   int n=0,h,l,a,b,vis=0,small=0,largest=0;
   int minH=atoi(argv[4]),maxH=atoi(argv[5]);long long tested=0;
   auto fit=[&](const Col&cur,int mask1,int &m2){
      uint32_t mat[24]={};
      for(int part=0;part<4;part++){
        for(U t=cur.v[part];t;t&=t-1){
            int p=__builtin_ctzll(t)+64*part;
            uint32_t q=(pc[p]<<1)|1;
            while(q>1){
                int s=31-__builtin_clz(q);
                if(!mat[s]){mat[s]=q; q=0;break;}
                q^=mat[s];
            }
            if(q)return false;
        }
      }
      unsigned x=1;m2=1;
      for(int j=1;j<=T.n;j++)if(__builtin_parity(x&mat[j])){
        x^=1u<<j;m2^=T.ker[j-1];}
      return true;
   };
   while(fscanf(r,"%d%d%d%d",&h,&l,&a,&b)==4){
      if(h<minH||h>maxH)continue;
      Col H=X[0];H^=value(l);Col A=value(a),B=value(b);
      for(int i=0;i<4;i++)H.v[i]^=(A.v[i]&B.v[i]);
      H.v[0]&=~M;
      vis++;
      for(const Item& u:v){
          Col C{};int z=0;
          for(int i=0;i<4;i++)z+=__builtin_popcountll(C.v[i]=H.v[i]&u.code.v[i]);
          // smallest of the three equivalent affine factors
          // hits at most one third of the 243-h negative rows.
          tested++;
          if(3*z>243-h)continue;
          small++;int m2;
          if(!fit(C,u.mask,m2))continue;
          n++;largest=std::max(largest,255-h);
          fprintf(w,"%d %d %d %d %d %d\n",h,l,a,b,u.mask,m2);
          if(n<=8||255-h==largest){printf("hit %d, h0 %d h1 %d masks %d %d\n",n,255-h,h,u.mask,m2);fflush(stdout);}
          break;
      }
   }
   fclose(r);fclose(w);
   PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
   printf("tried %d hi, %lld annihilators, solved %d pair, %d hits, peak %llu, seconds %.3f\n",vis,tested,small,n,(unsigned long long)p.PeakWorkingSetSize,clock()/double(CLOCKS_PER_SEC));return 0;
}
