/* Exact high/low coset enumeration for R=26, B=127, n=76.
   Native diagnostic only. g++ -O3 -mpopcnt -std=c++17 kernels2.cpp -o kernels2.exe */
#include <cstdio>
#include <cstdint>
using U=uint64_t;
struct Bits {U a,b;};
static Bits tab[32][128][2];
static int inter[1<<20],touched[3000],nt;
static int terms,n,forced,dup;
static long long tested,checked;
struct Record {int obj,u,v,n,f,d,p;};
static Record best[5];
static int currentF,currentG,currentV,bf,bg,bv;
static int f1,g1,v1;
static inline void add(int i,int w,int sign){
  int t=inter[i];
  terms+=sign*w*(2*t+w);
  if(!t)touched[nt++]=i;
  inter[i]=t+w;
}
static inline void group(int q0,int q1,int q2,int q3,int code,int w){
  int qs[4]={q0,q1,q2,q3}; unsigned bits=0; bool one=false;
  int cnt=0;
  for (int j=0;j<4;j++){
    int g=qs[j]-1+((code>>j)&1);
    if(g<0)one=true;
    else if(g<26){bits|=(1u<<g);cnt++;}
  }
  if(one){forced+=w*cnt;return;}
  if(!bits)return;
  n+=w;dup+=w*(cnt-__builtin_popcount(bits));
  int a[4],m=0;
  while(bits){a[m++]=__builtin_ctz(bits)+1;bits&=bits-1;}
  for(int j=0;j<m;j++){
    add(a[j],w,1);
    for(int k=j+1;k<m;k++){
      int b=32*a[j]+a[k];
      add(b,w,-1);
      for(int l=k+1;l<m;l++){
        int c=32*b+a[l];add(c,w,1);
        if(l+1<m)add(32*c+a[l+1],w,-1);
      }
    }
  }
}
static inline void record(int k,int u,int v){
 if(terms>best[k].obj || (terms==best[k].obj && forced<best[k].f)){
   best[k]={terms,u,v,n,forced,dup,(terms-n)/2};
   if(k==0){bf=currentF;bg=currentG;bv=currentV;}
   if(k==1){f1=currentF;g1=currentG;v1=currentV;}
 }
}
static inline void search(int x,int y,const int *map){
  int z=x^y;
  int rep[8],nr=0;
  for(int q=0;q<32;q++)if(q<(q^x)&&q<(q^y)&&q<(q^z))rep[nr++]=q;
  if(nr!=8)return;
  for(int a=0;a<128;a++)for(int b=0;b<128;b++){
   if(currentF && ((map[x]==26 && a<124) || (map[y]==26 && b<124) || (map[z]==26 && (a^b)<124)))continue;
   int u=x*128+a,v=y*128+b;
   tested++;n=forced=terms=dup=nt=0;
   for(int r=0;r<nr;r++){
    int q=rep[r],j=map[q],k=map[q^x],l=map[q^y],m=map[q^z];
    for(int c=0;c<16;c++){
      Bits i0=tab[j][0][c&1],i1=tab[k][a][(c>>1)&1],i2=tab[l][b][(c>>2)&1],i3=tab[m][a^b][c>>3];
      int w=__builtin_popcountll(i0.a&i1.a&i2.a&i3.a)+__builtin_popcountll(i0.b&i1.b&i2.b&i3.b);
      if(w)group(j,k,l,m,c,w);
    }
   }
   for(int i=0;i<nt;i++)inter[touched[i]]=0;
   if(n!=948)continue;
   record(0,u,v);
   if(!dup){checked++;record(1,u,v);if(forced==76)record(2,u,v);if(forced==152)record(3,u,v);if(forced==228)record(4,u,v);}
  }
}
int main(int argc,char**){
 for(int q=0;q<32;q++)for(int s=0;s<128;s++)for(int j=0;j<128;j++){
    int t=((j^s)>=76-q);
    (j<64?tab[q][s][t].a:tab[q][s][t].b)|=U(1)<<(j%64);
 }
 int map[32];
 for(int i=0;i<32;i++)map[i]=i;
 if(argc==1){
   for(int x=1;x<32;x++)for(int y=x+1;y<32;y++)if((x^y)>y)search(x,y,map);
 }else{
   // f,g homogeneous on the high 5 bits. Block 26 has valid low values 0..49;
   // the only shifts avoiding collision with 0..75 there are 124..127.
   for(int f=1;f<32;f++)for(int g=f+1;g<32;g++)for(int t=1;t<32;t++){
    if(__builtin_parity(t&f)||__builtin_parity(t&g))continue;
    for(int q=0;q<32;q++)map[q]=q^((__builtin_parity(q&f)&__builtin_parity(q&g))*t);
    currentF=f;currentG=g;currentV=t;
    for(int x=1;x<32;x++)if(map[x]>=26)
      for(int y=x+1;y<32;y++)if((x^y)>y&&map[y]>=26&&map[x^y]>=26)search(x,y,map);
   }
   std::printf("best quadratic f g v: %d %d %d\n",bf,bg,bv);
   std::printf("best duplicate-free quadratic f g v: %d %d %d\n",f1,g1,v1);
 }
 std::printf("tested %lld, full row count with zero within-group duplicates %lld\n",tested,checked);
 for(auto t:best)std::printf("terms %d masks %d %d n %d forced %d dup %d pairs %d\n",t.obj,t.u,t.v,t.n,t.f,t.d,t.p);
}
