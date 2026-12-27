// SPDX-License-Identifier: Apache-2.0
#include "stream.h"
// Find a concrete *valid* input with the retained gauge bit set. Hold mask lane
// and random outcomes fixed to bit 0 of Witness. Neither depends on the syndrome.
struct G{short t,x,y,z;};
int main(int argc,char**argv){
 Data d(argv[1]);auto w=new Witness(d);
 vector<G> g;int alpha[4095]={1};for(int i=1;i<4095;i++)alpha[i]=mul(2,alpha[i-1]);
 for(int i=0;i<stages[4].lo;i++){
   auto o=d.op(i);bool on=(w->active&(o.c<0?~U(0):w->b[o.c]))&1;
   if(on&&o.k&&(o.t&127)!=16&&(o.t&127)!=32&&(o.t&127)!=48)
      g.push_back({short(o.t&127),short(o.w[0]),short(o.w[1]),short(o.w[2])});
   w->step(o);
 }
 printf("%d value operations on one fixed classical branch\n",int(g.size()));
 U seed=8637422382ull;
 const int B=32;
 static U a[889][B],input[889][B];
 int logs[4096];for(int i=0;i<4095;i++)logs[alpha[i]]=i;
 for(int batch=0;batch<30;batch++){
  memset(a,0,sizeof a);
  for(int j=0;j<B*64;j++){
    int y[70]={};set<int> used;
    for(int k=0;k<35;k++){
       int i;do{i=rng(seed)%4095;}while(!used.insert(i).second);
       int u=logs[1+rng(seed)%4095];
       for(int l=0;l<70;l++){u+=i;if(u>=4095)u-=4095;y[l]^=alpha[u];}
    }
    for(int i=0;i<840;i++)if((y[i/12]>>(i%12))&1)a[d.s[i]][j/64]|=U(1)<<(j%64);
  }
  memcpy(input,a,sizeof a);
  for(auto [t,x,y,z]:g){
   switch(t){
    case 17:for(auto&v:a[x])v=~v;break;
    case 18:case 80:memset(a[x],0,sizeof a[x]);break;
    case 33:for(int l=0;l<B;l++)a[y][l]^=a[x][l];break;
    case 34:swap(a[x],a[y]);break;
    case 49:for(int l=0;l<B;l++)a[z][l]^=a[x][l]&a[y][l];break;
    case 50:for(int l=0;l<B;l++){U v=a[x][l]&(a[y][l]^a[z][l]);a[y][l]^=v;a[z][l]^=v;}break;
    default:assert(false);
   }
  }
  for(int k=0;k<B;k++)if(a[848][k]){
     int l=__builtin_ctzll(a[848][k]);
     printf("found gauge flag witness %d\n",batch*B*64+k*64+l);
     FILE*f=fopen("gauge.txt","w");for(int i=0;i<840;i++)fprintf(f,"%d",int((input[d.s[i]][k]>>l)&1));fclose(f);return 0;
  }
 }
 return 1;
}
