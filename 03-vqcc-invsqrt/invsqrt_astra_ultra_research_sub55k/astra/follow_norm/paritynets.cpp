// Enumerate short supports modulo commuting edges. Refuse a missing
// low->high path or impossible 1-,2-... shifts as soon as possible.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <ctime>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif
using namespace std;
struct State {unsigned p;int a;};
struct Edge{int i,j;unsigned bits,idx;};
Edge es[40],w[15]; int num,L,steps;
unsigned init,token[15],goal[15];
State part[16][8192];int countp[16];long long walked[16],valid=0,all=0;
inline unsigned ex(unsigned q,int a,int b){
 unsigned d=((q>>(4*a))^(q>>(4*b)))&15u;
 return q^(d<<(4*a))^(d<<(4*b));
}
int opts[10][8192],choices[10];
void finish(int d) {
 for(int s=1;s<L;s++)choices[s]=0;
 for(int h=0;h<countp[d];h++){
   auto a=part[d][h];
   int s=(a.p&15);
   if(s==0||s>=L)continue;
   if((a.p&token[s])==goal[s])opts[s][choices[s]++]=a.a;
 }
 for(int s=1;s<L;s++)if(s!=5&&!choices[s])return;
 valid++;
 printf("%d",L);for(int i=0;i<steps;i++)printf(" %d",w[i].i*16+w[i].j);
 long long combinations=1;
 for(int s=1;s<L;s++){
   printf(" |");combinations*=choices[s];
   for(int a=0;a<choices[s];a++)printf(" %d",opts[s][a]);
 }
 printf("\n");
 all+=combinations;
}
void dfs(int d,unsigned*reach){
 walked[d]++;
 if (d==steps){finish(d);return;}
 for(int l=0;l<num;l++){
   Edge e=es[l];int a=e.i,b=e.j;
   bool skip=false;
   for(int i=d-1;i>=0;i--){
      Edge f=w[i];
      if(f.bits&e.bits){if(f.idx==e.idx)skip=true;break;}
      if(f.idx>e.idx){skip=true;break;}
   }
   if(skip)continue;
   unsigned nxt[12];
   copy(reach,reach+L,nxt);nxt[a]=nxt[b]=(reach[a]|reach[b]);
   if(d+3>=steps){
      int missing=0;
      for(int i=0;i<L;i++)if((nxt[i]&((2u<<i)-1-uint32_t(i==5)))!=((2u<<i)-1-uint32_t(i==5)))missing++;
      if(missing>2*(steps-d-1))continue;
   }
   w[d]=e;
   int size=1<<d;
   for(int i=0;i<size;i++){
      State q=part[d][i];part[d+1][i]=q;
      // low nibble represents start token 0, storing its current slot.
      for(int j=0;j<L;j++){
        int s=(q.p>>(4*j))&15;
        if(s==a||s==b) q.p^=(a^b)<<(4*j);
      }
      q.a|=size;
      part[d+1][i+size]=q;
   }
   countp[d+1]=size*2;dfs(d+1,nxt);
 }
}
int main(int argc,char**argv){
 L=atoi(argv[1]);steps=atoi(argv[2]);
 if(L>7||steps>12||L<3||steps<2)return 2;
 unsigned reach[12]={};
 for(int i=0;i<L;i++){
  init|=i<<(4*i);reach[i]=1<<i;
  for(int j=i+1;j<L;j++)es[num]={i,j,(1u<<i)|(1u<<j),unsigned(num)},num++;
 }
 for(int s=1;s<L;s++){
   for(int j=0;j<L-s;j++)token[s]|=15<<(4*j),goal[s]|=(s+j)<<(4*j);
 }
 part[0][0]={init,0};countp[0]=1;dfs(0,reach);
 fprintf(stderr,"length %d steps %d valid %lld settings %lld ",L,steps,valid,all);
 for(int i=0;i<=steps;i++)fprintf(stderr,"%lld ",walked[i]);
 fprintf(stderr,"seconds %.2f\n",clock()/double(CLOCKS_PER_SEC));
#ifdef _WIN32
 PROCESS_MEMORY_COUNTERS p;GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof p);fprintf(stderr,"RSS %llu\n",(unsigned long long)p.PeakWorkingSetSize);
#endif
}

