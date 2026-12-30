// SPDX-License-Identifier: Apache-2.0
// Recover a shortest arc of conditional binary transvections. Each slot is
// one CCX in a fixed CNOT basis. All masks depend only on the exponent.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <ctime>
#include <cstring>
#include <array>
#include <vector>
#include <algorithm>
#include <windows.h>
#include <psapi.h>
using namespace std;
namespace st{
using U=uint16_t;
int L=10,K=9;long long calls=0,limit=0,scans=0,success=0;
struct Gate{int a,b,c;};
struct Mat{U x[11][11]{};};
using Gates=vector<Gate>;
struct Lin{
    int p[11]={},piv=0;U w[11]={},span[2048]={};int n=0,N=1;
    bool add(int t,int y=0){
        while(t){
            int j=__builtin_ctz(t);
            if(!p[j]){p[j]=t;w[j]=y;piv|=1<<j;n++;return true;}
            t^=p[j];y^=w[j];
        }
        return !y;
    }
    void all(){
        N=1;
        for(int i=0;i<L;i++)if(p[i]){
            for(int j=0;j<N;j++)span[N+j]=span[j]^p[i];N*=2;
        }
    }
    void perp(){
        N=1;span[0]=0;
        for(int j=L-1;j>=0;j--){
            if(p[j]){
               for(int i=0;i<N;i++)span[i]|=(__builtin_parity(p[j]&span[i])^w[j])<<j;
            }else{
               for(int i=0;i<N;i++)span[i+N]=span[i]|(1<<j);
               N+=N;
            }
        }
    }
};
Mat start(int shift){
    Mat m;
    for(int k=0;k<=K;k++)for(int j=0;j<L-k;j++)m.x[k][j]=1<<(j+(shift?k:0));return m;
}
void apply(Mat&m,Gate g){
    assert(!__builtin_parity(g.a&g.b));
    for(int k=1;k<=K;k++)if((g.c>>k)&1)
        for(int j=0;j<L-k;j++)if(__builtin_parity(g.b&m.x[k][j]))m.x[k][j]^=g.a;
}
int fit(const Mat&X,const Mat&Y,Gates&w,int cap){
    if(++calls>limit)return -1;
    Mat D;Lin V;
    for(int k=1;k<=K;k++)for(int i=0;i<L-k;i++){
        int d=D.x[k][i]=X.x[k][i]^Y.x[k][i];
        if(d)V.add(d);
    }
    if(!V.n)return 1;
    if(V.n>cap)return 0;
    V.all();
    for(int h=V.piv;h;h=(h-1)&V.piv){
        int c=0;bool ok=true;Lin B;
        for(int k=1;k<=K&&ok;k++){
            int y=0;for(int i=0;i<L-k;i++)y|=__builtin_parity(h&D.x[k][i])<<i;
            if(y){
                c|=1<<k;
                for(int i=0;i<L-k;i++)if(!B.add(X.x[k][i],(y>>i)&1)){ok=false;break;}
            }
        }
        if(!ok||!c)continue;
        B.perp();
        for(int b0=0;b0<B.N;b0++){
            int b=B.span[b0];
            for(int j=1;j<V.N;j++){
                int a=V.span[j];
                if(!__builtin_parity(a&h)||__builtin_parity(a&b))continue;
                Mat T=X;Gate g{a,b,c};apply(T,g);
                w.push_back(g);
                int r=fit(T,Y,w,cap-1);if(r!=0)return r;
                w.pop_back();
            }
        }
    }
    return 0;
}
int bound(const Mat&X,const Mat&Y){
    Lin V;for(int k=1;k<=K;k++)for(int i=0;i<L-k;i++)V.add(X.x[k][i]^Y.x[k][i]);return V.n;
}
void report(const Gates&z){
    Mat m=start(0);
    printf("length %d",int(z.size()));
    for(auto g:z){printf(" %x.%x.%x",g.a,g.b,g.c);apply(m,g);}
    assert(!bound(m,start(1)));puts("");fflush(stdout);
}
bool patches(const Gates&z,int lo,int hi,int off,int budget){
    int n=z.size();Mat A[20],B[20];A[0]=start(0);B[n]=start(1);
    for(int j=0;j<n;j++){A[j+1]=A[j];apply(A[j+1],z[j]);}
    for(int j=n;j--;){B[j]=B[j+1];apply(B[j],z[j]);}
    for(int d=lo;d<=hi;d++)for(int i=0;i+d<=n;i++){
        int j=i+d,r=bound(A[i],B[j]);if(r>d-off)continue;scans++;
        Gates h;limit=calls+budget;
        int v=fit(A[i],B[j],h,d-off);if(v!=1)continue;
        Gates ans(z.begin(),z.begin()+i);
        ans.insert(ans.end(),h.begin(),h.end());ans.insert(ans.end(),z.begin()+j,z.end());
        printf("solution from %d..%d rank %d ",i,j,r);report(ans);success++;return true;
    }
    return false;
}
Gates parse(int n, int *edges,int*masks){
    Gates r;
    for(int i=0;i<n;i++){
        int x=edges[i],t=(1<<(x>>4))|(1<<(x&15)),d=0;
        for(int k=1;k<=K;k++)d|=((masks[k]>>i)&1)<<k;
        r.push_back({t,t,d});
    }
    return r;
}
}
#ifndef TRANS_IMPORT
int main(int argc,char**argv){
   using namespace st;
   if(argc!=4)return 1;
   FILE*f=fopen(argv[1],"r");assert(f);
   int n,edges[19],masks[12]={};
   while(fscanf(f,"%d%d%d",&L,&K,&n)==3){
       for(int i=0;i<n;i++)assert(fscanf(f,"%x",edges+i)==1);
       for(int k=1;k<=K;k++)assert(fscanf(f,"%x",masks+k)==1);
       Gates s=parse(n,edges,masks);
       int off=n==(L==10?15:17);
       patches(s,1,atoi(argv[2]),off,atoi(argv[3]));
       printf("L %d n %d scanned %lld total nodes %lld sec %.3f\n",L,n,scans,calls,clock()/double(CLOCKS_PER_SEC));fflush(stdout);
   }
   fclose(f);
   PROCESS_MEMORY_COUNTERS pp{};GetProcessMemoryInfo(GetCurrentProcess(),&pp,sizeof(pp));
   printf("scans %lld nodes %lld hits %lld peak %llu\n",scans,calls,success,(unsigned long long)pp.PeakWorkingSetSize);
}
#endif
