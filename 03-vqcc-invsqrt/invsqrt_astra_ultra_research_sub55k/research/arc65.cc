// SPDX-License-Identifier: Apache-2.0
#define TRANS_IMPORT
#include "trans65.cc"
#include <random>
namespace st{
int branches=0,trips=0,budgetcut=0,abc=0;long long tr=0;
struct Basis{
    unsigned v[24]{};int n=0;
    inline void put(unsigned w){
        while(w){
            int k=__builtin_ctz(w);
            if(!v[k]){v[k]=w;n++;break;}
            w^=v[k];
        }
    }
};
bool possible(const Mat&X,const Mat&Y,const Mat&D,int r){
    int w[11];
    int pairs[11][11]{};int o[11]={};for(int k=1;k<=K;k++){
        Basis Q;for(int i=0;i<L-k;i++)Q.put(D.x[k][i]);
        w[k]=Q.n;if(Q.n)o[0]++,o[o[0]]=k;
    }
    for(int h=1;h<=o[0];h++)for(int j=h+1;j<=o[0];j++){
        int k=o[h],z=o[j];
        if((2*r-w[k]-w[z])>=r)continue;
        Basis q;for(int b:{k,z})for(int i=0;i<L-b;i++)q.put(X.x[b][i]|(unsigned(Y.x[b][i])<<11));
        int lo=q.n-L;
        if(w[k]+w[z]+lo>2*r)return false;
        if(lo<=0)continue;
        Basis a,b;
        for(int p:{k,z})for(int i=0;i<L-p;i++){a.put(X.x[p][i]);b.put(Y.x[p][i]);}
        int d=q.n-min(a.n,b.n);pairs[h][j]=d;
        if(w[k]+w[z]+d>2*r)return false;
    }
    return true;
}
int greedy(const Mat&X,const Mat&Y,Gates&w,int cap){
    if(++calls>limit)return -1;
    Mat D;Lin V;
    for(int k=1;k<=K;k++)for(int i=0;i<L-k;i++){
        int d=D.x[k][i]=X.x[k][i]^Y.x[k][i];
        if(d)V.add(d);
    }
    if(!V.n)return 1;
    if(V.n>cap)return 0;
    if(!possible(X,Y,D,V.n)){tr++;return 0;}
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
                int r=greedy(T,Y,w,cap-1);if(r!=0)return r;
                w.pop_back();
            }
        }
    }
    return 0;
}
bool try_arc(const Gates&z,int lo,int hi,int off,int budget){
    int n=z.size();Mat A[20],B[20];A[0]=start(0);B[n]=start(1);
    for(int j=0;j<n;j++){A[j+1]=A[j];apply(A[j+1],z[j]);}
    for(int j=n;j--;){B[j]=B[j+1];apply(B[j],z[j]);}
    if(off)assert(!bound(A[n],B[n]));
    for(int d=lo;d<=hi;d++)for(int i=0;i+d<=n;i++){
        int j=i+d,r=bound(A[i],B[j]);if(r>d-off)continue;scans++;
        Gates h;limit=calls+budget;
        int v=greedy(A[i],B[j],h,d-off);if(v<0)budgetcut++;
        if(v!=1)continue;
        Gates ans(z.begin(),z.begin()+i);
        ans.insert(ans.end(),h.begin(),h.end());ans.insert(ans.end(),z.begin()+j,z.end());
        printf("solution from %d..%d rank %d ",i,j,r);report(ans);success++;return true;
    }
    return false;
}
Gate conj(Gate x,Gate b){
    if(__builtin_parity(x.a&b.b))x.a^=b.a;
    if(__builtin_parity(x.b&b.a))x.b^=b.b;
    return x;
}
void perm(Gates&w,mt19937&r){
    int i=r()%(w.size()-1);auto&a=w[i],&b=w[i+1];
    if(!(__builtin_parity(a.b&b.a)|__builtin_parity(b.b&a.a))||!(a.c&b.c))swap(a,b);
    else if((a.c&b.c)==a.c){a=conj(a,b);swap(a,b);}
    else if((a.c&b.c)==b.c){b=conj(b,a);swap(a,b);}
}
}
using namespace st;
int main(int argc,char**argv){
   if(argc!=8||!freopen(argv[7],"wx",stdout))return 1;
   FILE*f=fopen(argv[1],"r");assert(f);
   int n,edges[19],masks[12]={};
   using Row=pair<int,Gates>;vector<Row>bank;
   while(fscanf(f,"%d%d%d",&L,&K,&n)==3){
       for(int i=0;i<n;i++)assert(fscanf(f,"%x",edges+i)==1);
       for(int k=1;k<=K;k++)assert(fscanf(f,"%x",masks+k)==1);
       Gates s=parse(n,edges,masks);bank.push_back({L,s});
   }
   fclose(f);
   if(atoi(argv[2])){
      f=fopen("astra/follow_norm/nets.txt","r");assert(f);
      int a=0;
      while(fscanf(f,"%d",&a)==1){
          Gates z;
          for(int i=0;i<17;i++){
              if(i)assert(fscanf(f,"%d",&a)==1);
              int t=(1<<(a>>14))|(1<<((a>>10)&15));
              z.push_back({t,t,a&1023});
          }
          bank.push_back({11,z});
      }
      fclose(f);
   }
   auto sec=atoi(argv[3]),first=atoi(argv[4]),maxd=atoi(argv[5]);mt19937 rnd(atoi(argv[6]));
   int stamp=0;time_t t0=time(0);long long tries=0;
   printf("bank %lld sec %d budget %d maxwidth %d\n",(long long)bank.size(),sec,first,maxd);fflush(stdout);
   for(;;tries++){
        size_t sel=rnd()%bank.size();if((rnd()%3)==0)sel=rnd()%15;
        if(tries<15)sel=tries;
        auto& origin=bank[sel];L=origin.first;K=9;
        auto z=origin.second;n=z.size();int off=n==(L==10?15:17);
        if(tries>=15)for(unsigned j=rnd()%400;j;j--)perm(z,rnd);
        if(try_arc(z,3,maxd,off,first)){printf("case %zu L %d\n",sel,L);break;}
        int elapsed=int(time(0)-t0);
        if(elapsed>=sec)break;
        if(elapsed>=stamp+60){printf("progress %d tries %lld scans %lld nodes %lld prunes %lld cap %d\n",elapsed,tries,scans,calls,tr,budgetcut);stamp=elapsed;fflush(stdout);}
   }
   PROCESS_MEMORY_COUNTERS pp{};GetProcessMemoryInfo(GetCurrentProcess(),&pp,sizeof(pp));
   printf("tries %lld scans %lld nodes %lld hits %lld prunes %lld cap %d peak %llu\n",tries,scans,calls,success,tr,budgetcut,(unsigned long long)pp.PeakWorkingSetSize);
}
