/* SPDX-License-Identifier: Apache-2.0
  For each known 17-edge topology delete any two edges, insert an arbitrary
  transposition in any of the 16 gaps, and independently solve the masks.
*/
#define main two_edit
#include "repair.cpp"
#undef main
#include <set>
using W=array<int,17>;
using R=array<unsigned,11>;
static U bit[11][11],all=(1ull<<55)-1;
U table[2048][11];
U ruled=0,base=0;
void scan(W src){
 for(int i=0;i<17;i++)for(int j=i+1;j<17;j++){
    int t[15],p=0;
    for(int h=0;h<17;h++)if(h!=i&&h!=j)t[p++]=src[h];
    R f[16]{},r[16]{};
    // f[g][i] and r[g][i] are slots accessible from an input and,
    // respectively, an output, at gap g.
    for(int h=0;h<11;h++)f[0][h]=r[15][h]=1u<<h;
    for(int h=0;h<15;h++){
       u b=(1u<<A[t[h]])|(1u<<B[t[h]]);
       u c=(1u<<A[t[14-h]])|(1u<<B[t[14-h]]);
       for(int l=0;l<11;l++){
            u x=f[h][l],y=r[15-h][l];
            f[h+1][l]=x|((x&b)?b:0);
            r[14-h][l]=y|((y&c)?c:0);
       }
    }
    int starts[65],ends[65],n=0;
    for(int x=0;x<10;x++)for(int y=x+1;y<11&&y<=x+9;y++)if(!(f[15][x]>>y&1u))starts[n]=x,ends[n++]=y;
    if(!n)base++;
    for(int g=0;g<16;g++){
       U poss=all;
       for(int l=0;l<n&&poss;l++){
          u x=f[g][starts[l]],y=r[g][ends[l]];U set=0;
          for(;x;x&=x-1)set|=table[y][__builtin_ctz(x)];
          poss&=set;
       }
       ruled+=55-__builtin_popcountll(poss);
       if(!poss)continue;
       Net w{};p=0;
       for(int s=0;s<16;s++)if(g!=s)w[s]=t[p++];
       while(poss){int sw=__builtin_ctzll(poss);poss&=poss-1;w[g]=et[sw];test(w);}
    }
 }
}
int main(){
 assert(SetProcessWorkingSetSizeEx(GetCurrentProcess(),1u<<20,424u<<20,4));
 init();
 for(int j=0;j<55;j++){int a=A[et[j]],b=B[et[j]];bit[a][b]=bit[b][a]=1ull<<j;}
 for(int m=0;m<2048;m++)for(int l=0;l<11;l++)for(int x=0;x<11;x++)if(m>>x&1)table[m][l]|=bit[l][x];
 FILE*in=fopen("bank.dat","r");assert(in);
 W w;int n=0;
 while(fscanf(in,"%d",&w[0])==1){
    for(int j=1;j<17;j++)assert(fscanf(in,"%d",&w[j])==1);
    scan(w);n++;
    if(wins)break;
 }
 fclose(in);
 PROCESS_MEMORY_COUNTERS pp{};GetProcessMemoryInfo(GetCurrentProcess(),&pp,sizeof(pp));
 printf("bank %d trials %llu via_unmodified_paths %llu ruled_out %llu thresholds",n,visited+ruled,base,ruled);for(int j=0;j<11;j++)printf(" %llu",counts[j]);
 printf(" wins %llu peak %llu seconds %.2f\n",wins,(U)pp.PeakWorkingSetSize,double(clock())/CLOCKS_PER_SEC);
 assert(visited+ruled==(U)n*136*16*55&&visited==counts[0]);
 return 0;
}
