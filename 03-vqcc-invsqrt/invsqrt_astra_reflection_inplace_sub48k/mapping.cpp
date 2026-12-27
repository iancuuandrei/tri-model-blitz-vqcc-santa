// SPDX-License-Identifier: Apache-2.0
// Address transitions for the compact realization. No per-x answers are used by the emitter.
#define main disabled_native_screen
#include "sweep.cpp"
#undef main
#include <map>
#include <set>
#include <tuple>
#include <cstdlib>
#include <cmath>
using namespace std;
struct Cell{
 int M=0,lo=2048,hi=0;
 int pre[2]={-1,-1},post[2]={-1,-1};
 int bValues=0,preErr=0;
 I min=1<<28,max=-(1<<28);
};
struct Permutation {
 int fwd[65536],rev[65536],size=0;
 Permutation(){fill_n(fwd,65536,-1);fill_n(rev,65536,-1);}
 void insert(int x,int y){
    if(fwd[x]!=-1&&fwd[x]!=y){fprintf(stderr,"inconsistent function %d %d %d\n",x,fwd[x],y);abort();}
    if(rev[y]!=-1&&rev[y]!=x){fprintf(stderr,"inconsistent inverse %d %d %d\n",y,rev[y],x);abort();}
    size+=fwd[x]==-1;fwd[x]=y;rev[y]=x;
 }
 void save(const char* fn){
    FILE* out=fopen(fn,"w");
    for(int i=0;i<65536;i++)if(fwd[i]>=0)fprintf(out,"%d,%d\n",i,fwd[i]);
    fclose(out);
 }
};
Permutation first,last,smallFirst,smallLast;
Cell group[4096];
int main(){
    FILE* fp=fopen("map36.raw","wb");
    for(int i=1024;i<4096;i++){
        group[i].M=clamp(int(round(1024./sqrt((i+.5)/1024.))),512,1023);
    }
    int anybad=0,tailfail=0,badforce=0,over=0;
    for(int x=1;x<=MAX_X;x++){
        int k=::norm(x),n=x<<(2*k);
        int d=n>>10,D=2*d+1;
        I t=n-(D<<9),v=(t^(t>>31))>>6;
        int step=(1+2*(v>=4)+2*(v>=6)+2*(v>=7))>>(n>>21);
        if(n>>20==3)step=0;
        I Z=(I(1024*D-n)<<6)+2*step-1,rr;
        I q=root(Z,6,26,0,&rr);
        I field=2*q+((rr>>1)&1);
        I original=bm(q,D,9,26,1,25,0,(rr>>1)&1);
        first.insert(((field>>16)&2047)|((d&3)<<11),((field>>16)&7)|(d<<3));
        smallFirst.insert(((field>>15)&4095)|((d&1)<<12),((field>>15)&15)|(d<<4));
        Cell& cell=group[d];
        I M=cell.M;
        I u=field-64*M*D;
        int b=u>=0;
        cell.min=min(cell.min,u);cell.max=max(cell.max,u);
        int sign=1-(u>>18&1);
        if(cell.pre[sign]>=0 && cell.pre[sign]!=b)anybad++;
        cell.pre[sign]=b;
        cell.bValues|=1<<b;
        if(sign!=b)cell.preErr++;
        over+=sign!=b;
        int Y9=M-1+b;
        cell.lo=min(cell.lo,Y9);cell.hi=max(cell.hi,Y9);
        if(Y9!=(original>>16)){if(!badforce++)fprintf(stderr,"head changed at %d: %d / %lld\n",x,Y9,(long long)(original>>16));}
        I R=sx(u+(b?-32:32)*D,19);
        int post=(R>>18)&1;
        if(cell.post[post]!=-1 && cell.post[post]!=b)tailfail++;
        cell.post[post]=b;
        int Y=Y9;
        for(int j=9;j<25;j++){
            int top=R>=0;Y=Y*2+top;
            if(j<24)R=sx(R+(top?-1:1)*scale(D,13-j),27-j);
        }
        if(Y!=original)abort();
        last.insert(d|(((Y>>13)&7)<<12),((Y>>13)&4095)|((d&3)<<12));
        smallLast.insert(d|(((Y>>12)&15)<<12),((Y>>12)&8191)|((d&1)<<13));
        I word=(I(Y)<<k)&((1LL<<36)-1);
        fwrite(&word,8,1,fp);
    }
    fclose(fp);
    printf("pre-conflicts=%d post-conflicts=%d head-error=%d sign-adjust=%d front-edges=%d end-edges=%d\n",anybad,tailfail,badforce,over,first.size,last.size);
    first.save("root_to_d.csv");
    last.save("d_to_phase.csv");
    smallFirst.save("root_to_d35.csv");
    smallLast.save("d_to_phase35.csv");
    printf("Q35 front-edges=%d end-edges=%d\n",smallFirst.size,smallLast.size);
    FILE* out=fopen("centers36.csv","w");
    fprintf(out,"address,M,min_y,max_y,bits,pre0,pre1,post0,post1,min_u,max_u,err\n");
    for(int i=1024;i<4096;i++){
        Cell &c=group[i];
        fprintf(out,"%d,%d,%d,%d,%d,%d,%d,%d,%d,%lld,%lld,%d\n",i,c.M,c.lo,c.hi,c.bValues,c.pre[0],c.pre[1],c.post[0],c.post[1],(long long)c.min,(long long)c.max,c.preErr);
    }
    fclose(out);
    return anybad||tailfail||badforce;
}
