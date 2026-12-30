// SPDX-License-Identifier: Apache-2.0
// Local real-angle infeasibility over 17 control bits. Simplex pivots are
// a search heuristic. A rejection requires a nonnegative integer combination
// of actual signed constraints whose selector sum is exactly zero in Z.
// Only k=0 inputs, with an independent, unrestricted intercept, are used.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <tuple>
#include <algorithm>
#include <iterator>
#include <cassert>
#include <cstring>
#include <vector>
#include <ctime>
#include <windows.h>
#include <psapi.h>
using I=int64_t;using U=uint64_t;
struct Term{int care,bits,P,y,w;};
struct Atom{I pos;int x,n,code,cover,word,base;I slack;};
struct Target{I value,tolerance;};
constexpr int N=1<<17,M=28,K=352;
static Target refs[3133452];
static std::vector<int> chosen;static int counts[N],idx[N],focus[N],total=0;
static double dots[M][M],weights[M],point[M],coeff[M];
static int rankn,steps,baseid[M],zero[M],missing[M];
static std::vector<int> anchors;
static std::vector<Atom> atoms;
struct Row{unsigned mask;int s;I rhs;};
static std::vector<Row> rows;
int mode;
static unsigned peakm(){
 PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
 return unsigned(p.PeakWorkingSetSize);
}
static inline int label(int y){
 return mode==2?((y>>2)<<2)+((y&3)==0?0:((y&3)==3?2:1)):((y+mode)>>1);
}
static void load_list(const char*filter,int width,int cap){
 std::fill(idx,idx+N,-1);
 if(filter){
  auto f=fopen(filter,"rb");assert(f);
  int rec[40];
  while(fread(rec,sizeof(int),width+7,f)==unsigned(width+7)){
     assert(rec[3]==width+1);if(rec[1]==1)continue;
     idx[rec[0]]=total;focus[total++]=rec[0];
  }
  fclose(f);
 }else for(int i=0;i<N;i++){idx[i]=i;focus[total++]=i;}
 assert(I(total)*cap*sizeof(int)<=280000000);
 chosen.resize(I(total)*cap);
}
static void prepare(int cap){
 auto data=fopen("scratch/atom32.bin","rb");assert(data);
 auto tar=fopen("scratch/targets.u64","rb");assert(tar&&fread(refs,sizeof(Target),3133452,tar)==3133452);fclose(tar);
 Atom a{};
 while(fread(&a,sizeof(a),1,data)){
    if(a.code!=mode)continue;
    int w=a.word;
    if((mode==2?(w>>25):(w>>24))!=1)continue;
    atoms.push_back(a);
 }
 fclose(data);std::sort(atoms.begin(),atoms.end(),[](auto&p,auto&q){return std::tie(p.slack,p.x,p.word)<std::tie(q.slack,q.x,q.word);});
 int num=0;U visits=0,expanded=0;
 FILE*in=fopen("scratch/rowcloud.bin","rb");assert(in);
 std::vector<Term> cache;
 int width=mode==2?26:25;
 rankn=width+1;
 rows.push_back({0,0,0});
 for(auto &z:atoms){
   auto r=refs[z.x-1];int w=z.word;
   I phase=mode<2?I(w)*(1<<29)+(mode?-1:1)*(1<<27):I(w&~3)*(1<<28)+I(w&3)*3*(1<<27);
   assert(z.slack==r.tolerance-std::abs(phase-r.value));
   unsigned mask=mode<2?w:((w>>2)|(int((w%4)==1)<<24)|(int((w%4)==2)<<25));
   int sig=phase>r.value?1:-1;int ix=int(rows.size());
   rows.push_back({mask,sig,z.slack});
   if(num==total)continue;
   assert(_fseeki64(in,z.pos,SEEK_SET)==0);int header[2];
   assert(fread(header,sizeof(int),2,in)==2&&header[0]==z.x&&header[1]==z.n);
   cache.resize(z.n);assert(fread(cache.data(),sizeof(Term),z.n,in)==unsigned(z.n));
   int total=0;
   for(auto&t:cache){
     if(!t.y||label(t.y)!=w||label(t.w)!=w)continue;
     int mask=(N-1)^t.care;int v=mask;
     total+=1<<__builtin_popcount(mask);
     for(;;){
        int q=v|t.bits;
        if(idx[q]>=0&&counts[q]<cap){chosen[I(idx[q])*cap+counts[q]++]=ix;num+=(counts[q]==cap);expanded++;}
        if(!v)break;
        v=(v-1)&mask;
     }
   }
   assert(total==z.cover);visits+=z.cover;
   // The next rows can still provide two-sided global anchors.
 }
 fclose(in);
 // The adverse rows are often all on the same side of one angular
 // coordinate. Add two-sided controls shared by every design.
 int next=rows.size();
 for(int i=1;i<next;i++)if(atoms[i-1].cover==N){
   Row r=rows[i];anchors.push_back(i);anchors.push_back(int(rows.size()));
   rows.push_back({r.mask,-r.s,2*refs[atoms[i-1].x-1].tolerance-r.rhs});
 }
 printf("anchors %d ",int(anchors.size()));
 printf("selected %d mode %d full %d atoms %zu visits %llu entries %llu min %d peak %u %.3fs\n",cap,mode,num,rows.size()-1,visits,expanded,*std::min_element(counts,counts+N),peakm(),clock()/double(CLOCKS_PER_SEC));fflush(stdout);
}
static inline bool proof(double det,I&best){
    I D=llround(std::abs(det));if(!D)return false;
    I Z[M]={},sum=0;__int128 p=0;
    for(int j=0;j<rankn;j++){
        I h=llround(weights[j]*D);if(!h)continue;
        if(h<0||baseid[j]<=0)return false;
        const auto&r=rows[baseid[j]];
        sum+=h;p+=__int128(h)*r.rhs;
        for(unsigned v=r.mask;v;v&=v-1)Z[__builtin_ctz(v)]+=r.s*h;
    }
    if(!sum||p>=0)return false;
    for(int i=0;i<rankn-1;i++)if(Z[i])return false;
    best=I(p/sum);
    return true;
}
static inline double violation(const Row&r){
    double p=0;
    for(unsigned m=r.mask;m;m&=m-1)p+=point[__builtin_ctz(m)];
    return r.rhs*1.e-6-r.s*p-point[rankn-1];
}
static int solve(int q,int *chosen,int count,I&bound){
    int n=rankn,v=n-1;
    double det=n;
    for(int j=0;j<n;j++){
        weights[j]=1./n;point[j]=0;baseid[j]=0;
        for(int i=0;i<n;i++)dots[j][i]=i==v?1./n:double(i==j)-1./n;
    }
    point[v]=50000;
    for(steps=0;steps<740;steps++){
        int id=0;double worst=-1.e-6;
        for(int i=0;i<count;i++){
            int p=chosen[i];double t=violation(rows[p]);
            if(t<worst){worst=t;id=p;}
            if((i==383||i==767||i==1535)&&id)break;
        }
        if(!id||point[v]>1000){
          for(int p:anchors){
            double t=violation(rows[p]);
            if(t<worst){worst=t;id=p;}
          }
        }
        if(!id)return 0;
        auto&b=rows[id];
        for(int j=0;j<n;j++)coeff[j]=dots[j][v];
        for(unsigned m=b.mask;m;m&=m-1){
            int s=__builtin_ctz(m);
            for(int j=0;j<n;j++)coeff[j]+=dots[j][s]*b.s;
        }
        int k=-1;double alpha=1.e99;
        for(int i=0;i<n;i++)if(coeff[i]>1.e-9){
            double t=weights[i]/coeff[i];
            bool accept=t<alpha-1.e-10;
            if(!accept&&t<alpha+1.e-10&&k>=0){
                for(int s=0;s<v;s++){
                    double a=dots[i][s]*coeff[k]-dots[k][s]*coeff[i];
                    if(std::abs(a)>1.e-9){accept=a<0;break;}
                }
            }
            if(accept){k=i;alpha=t;}
        }
        if(k<0)return -1;
        double term=coeff[k];det*=term;
        baseid[k]=id;
        for(int j=0;j<n;j++){
           dots[k][j]/=term;
           point[j]+=worst*dots[k][j];
        }
        weights[k]=alpha;
        for(int a=0;a<n;a++)if(a!=k){
            weights[a]-=alpha*coeff[a];
            for(int j=0;j<n;j++)dots[a][j]-=coeff[a]*dots[k][j];
        }
        if(point[v]<-1.e-5&&proof(det,bound))return 1;
    }
    return -2;
}
int main(int argc,char**argv){
 assert(argc>=5);mode=atoi(argv[1]);int cap=atoi(argv[2]),n=atoi(argv[3]);assert(n<=N);load_list(argc>5?argv[5]:nullptr,(mode==2?26:25),cap);n=std::min(n,total);prepare(cap);
 FILE*out=fopen(argv[4],"wb");assert(out);
 I ac=0,worst=INT64_MIN;int win=0,bad=0,sample=0,fails=0;
 for(int i=0;i<n;i++){
    I bound=0;
    int q=focus[i];
    int h=solve(q,chosen.data()+I(idx[q])*cap,counts[q],bound);ac+=steps;
    if(h==1){win++;worst=std::max(worst,bound);}
    else{bad++;if(h!=0)fails++;if(sample<8){printf("retained %d reason %d %.3f\n",q,h,point[rankn-1]);sample++;}}
    int fields[4]={q,h,steps,rankn};
    assert(fwrite(fields,4,4,out)==4&&fwrite(&bound,8,1,out)==1&&fwrite(baseid,4,rankn,out)==unsigned(rankn));
    if((i+1)%16384==0){printf("progress %d wins %d bound %lld %.2f\n",i+1,win,worst,clock()/double(CLOCKS_PER_SEC));fflush(stdout);}
 }
 fclose(out);
 printf("outcomes %d proved %d open %d numeric %d pivots %lld least_strict %lld peak %u seconds %.3f\n",n,win,bad,fails,ac,worst,peakm(),clock()/double(CLOCKS_PER_SEC));
}
