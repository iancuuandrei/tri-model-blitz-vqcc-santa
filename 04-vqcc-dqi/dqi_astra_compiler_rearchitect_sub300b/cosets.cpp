// SPDX-License-Identifier: Apache-2.0
// Packed minimum-span elimination. Uses the six beta powers from the archived
// 32,891 construction and the odd-twist moment characterization in the
// cyclic Chien study (see NOTICE). Produces the actual dependency bitsets.
#include "stream.h"
constexpr int M=4026,K=6,ROWS=M*K,A=296,H=(ROWS+63)/64;
struct alignas(64) Row{U a[A],h[H];};
static Row mat[ROWS+1];
static int birth[A*64],owner[A*64];
int main(){
 int e[4095]={1},l[4096]={};for(int i=1;i<4095;i++)l[e[i]=mul(2,e[i-1])]=i;
 const int beta[]={0,273,91,364,182,728},basis[]={1,70,396,1068,1315,1615,2,4,8,16,32,2048};
 FILE*f=fopen("spans.bin","wb");int used=0,id=0,n=0;
 memset(birth,-1,sizeof birth);
 for(int j=0;j<M;j++){
   int x=0;for(int z=0;z<12;z++)if((j+70)>>z&1)x^=basis[z];
   for(int r=0;r<K;r++){
     int i=K*j+r,start=i;auto row=mat+id;memset(row,0,sizeof(Row));
     row->h[i/64]=U(1)<<(i%64);
     int p=0;
     for(int d:{3,9,33}){
       int b=beta[r]*d%4095;
       for(int a=0;a<=35*d;a++){
          U v=e[b];row->a[p/64]|=v<<(p%64);if(p%64>52)row->a[p/64+1]|=v>>(64-p%64);
          p+=12;b+=l[x];if(b>=4095)b-=4095;
       }
     }
     assert(p==18936);int w=A-1;
     for(;;){
       while(w>=0&&!row->a[w])w--;
       if(w<0){
         assert((row->h[start/64]>>(start%64))&1);
         assert((row->h[i/64]>>(i%64))&1);
         fwrite(&start,4,1,f);fwrite(&i,4,1,f);fwrite(row->h,8,H,f);n++;break;
       }
       int q=w*64+63-__builtin_clzll(row->a[w]);
       if(birth[q]<0){owner[q]=id;birth[q]=start;id=++used;break;}
       if(birth[q]<start){swap(owner[q],id);swap(birth[q],start);row=mat+id;}
       auto other=mat+owner[q];
       for(int a=0;a<=w;a++)row->a[a]^=other->a[a];
       for(int a=birth[q]/64;a<=i/64;a++)row->h[a]^=other->h[a];
     }
   }
 }
 fclose(f);assert(n+used==M*6);printf("rank=%d checks=%d\n",used,n);
}
