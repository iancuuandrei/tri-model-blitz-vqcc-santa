// SPDX-License-Identifier: Apache-2.0
// Search for rank-one affine splits of the fixed pre-DIV2 care set.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <ctime>
#include <windows.h>
#include <psapi.h>
using U=uint64_t;
struct Col{U v[4];Col& operator^=(const Col&c){for(int i=0;i<4;i++)v[i]^=c.v[i];return *this;}};
#ifndef WIDTH
#define WIDTH 26
#endif
Col X[WIDTH];
static constexpr U M=(1ull<<63)-1,Y=M^(4095ull<<3);
static U D[64]; static int path[64],stamp[64],epoch;
struct Fit{
 int solution,ker[WIDTH+1],n;
 bool solve(U s){
    n=0;epoch++;
    for(int i=0;i<WIDTH;i++){
        U z=X[i].v[0]&s;int way=1<<i;
        while(z){
            int p=__builtin_ctzll(z);
            if(stamp[p]!=epoch){stamp[p]=epoch;D[p]=z;path[p]=way;break;}
            z^=D[p];way^=path[p];
        }
        if(!z)ker[n++]=way;
    }
    solution=0;
    for(U t=Y&s;t;){
        int p=__builtin_ctzll(t);
        if(stamp[p]!=epoch)return false;
        t^=D[p];solution^=path[p];
    }
    return true;
 }
};
inline Col value(int m){
    Col c={};while(m){c^=X[__builtin_ctz(m)];m&=m-1;}return c;
}
FILE* fo;int total=0,best=256,worst=0,fitted=0;
void output(int l,int a,int b){
    // Quotient by A,B exchange and B -> A^B with affine change.
    if(a>=b||a>=(a^b)||b>=(a^b))return;
    Col W=value(l),P=value(a),Q=value(b);
    int h=0;
    for(int i=0;i<4;i++){W.v[i]^=P.v[i]&Q.v[i];h+=__builtin_popcountll(W.v[i]);}
    if((W.v[0]&M)!=Y)abort();
    fprintf(fo,"%d %d %d %d\n",h,l,a,b);total++;
    if(h<best||h>worst){
        best=std::min(best,h);worst=std::max(worst,h);
        printf("range [%d, %d] after %d solutions\n",best,worst,total);fflush(stdout);
    }
}
int main(int argc,char**argv){
    if(argc!=4)return 2;
    FILE*f=fopen(argv[1],"rb");if(!f||fread(X,sizeof(X),1,f)!=1)return 3;fclose(f);
    fo=fopen(argv[2],"w");if(!fo)return 4;
    int upto=atoi(argv[3]),count=0;
    Fit A{},B{};U mask=0;
    // In a two-dimensional binary factor space, the unique smallest
    // element has no bit in the leading position of the larger two.
    for(int j=1;j<1<<upto;j++){
        int a=(j^(j>>1))<<1;
        mask^=X[1+__builtin_ctz(j)].v[0]&M;
        U sel=mask;
        bool flip=__builtin_popcountll(sel)<32;
        if(flip)sel^=M;
        if(!A.solve(sel)||!B.solve(sel^M))continue;
        fitted++;
        for(int p=0;p<(1<<A.n);p++){
            int u=A.solution;
            for(int w=p;w;w&=w-1)u^=A.ker[__builtin_ctz(w)];
            for(int q=0;q<(1<<B.n);q++){
                int v=B.solution;
                for(int w=q;w;w&=w-1)v^=B.ker[__builtin_ctz(w)];
                int l=flip?u:v,b=u^v;
                // Select one representative by sorting the three factors.
                if(b&1)continue;
                output(l,a,b);count++;
            }
        }
        if((j&((1<<20)-1))==0){printf("progress %d\n",j);fflush(stdout);}
    }
    fclose(fo);
    PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
    printf("scanned %d masks, %d solvable, %d outputs, %d ordered, peak %llu, seconds %.3f\n",(1<<upto)-1,fitted,total,count,(unsigned long long)p.PeakWorkingSetSize,clock()/double(CLOCKS_PER_SEC));return 0;
}
