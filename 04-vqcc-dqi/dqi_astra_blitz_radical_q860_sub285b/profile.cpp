// SPDX-License-Identifier: Apache-2.0
// Width and operand census, circuit format 2, read-only stream pointers.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <array>
#include <algorithm>
#include <cassert>
#include <string>
using namespace std;
struct Edge { int op; int dw; int q; };
static int word(const void* a,int j){int x;memcpy(&x,(const unsigned char*)a+4LL*j,4);return x;}
extern "C" __declspec(dllexport) int scan(const char* label,int n,const unsigned char* opcode,
 const void* t0,const void* t1,const void* t2,const void* d0,const void* d1,const void* s0,
 int nstage,const int* start){
  string base(label);
  vector<Edge> edges; int first[889],last[889],a[4]={},dep=0;
  fill_n(first,889,-1);fill_n(last,889,-1);
  auto close=[&](int w,int i){
     if(first[w]<0)return;
     edges.push_back({first[w],1,w});edges.push_back({i+1,-1,w});
     first[w]=-1;
  };
  auto walk=[&](auto visit){
    fill_n(a,4,0);dep=0;
    for(int i=0;i<n;++i){
      unsigned char op=opcode[i];
      if(op==1)--dep;
      if(op==129)++dep;
      assert(dep>=0);
      int k=(op>>4)&3,j=a[k]++,q[3]={-1,-1,-1};
      if(k==3){q[0]=word(t0,j);q[1]=word(t1,j);q[2]=word(t2,j);}
      if(k==2){q[0]=word(d0,j);q[1]=word(d1,j);}
      if(k==1)q[0]=word(s0,j);
      visit(i,op,k,q);
    }
    assert(dep==0);
  };
  walk([&](int i,int op,int k,int* q){
    for(int j=0;j<k;j++){
      int w=q[j];assert(w>=0&&w<889);if(w<840)continue;
      if(first[w]==-1)first[w]=i;
      last[w]=i;
      if(!dep&&(op==18||op==80))close(w,i);
    }
  });
  for(int w=840;w<889;w++)close(w,last[w]);
  sort(edges.begin(),edges.end(),[](auto a,auto b){return a.op!=b.op?a.op<b.op:a.dw<b.dw;});
  auto file=[&](const char* suffix){auto f=fopen((base+suffix).c_str(),"wb");assert(f);return f;};
  FILE* rle=file("_live.csv"),*t=file("_gates.csv"),*touch=file("_touch.csv"),*agg=file("_hist.csv");
  fprintf(rle,"stage,start,stop,width,mask_q840_lsb,static_T\n");
  fprintf(t,"stage,op,width,opcode,q0,q1,q2,guarded\n");
  fprintf(touch,"stage,band,opcode,guarded,count\n");
  fprintf(agg,"stage,width,ops,static_T,guarded_T\n");
  int stats[50][3]={},freq[3][128][2]={};
  int st=0,from=0,live=840,cost=0;uint64_t mask=0;size_t e=0;
  auto finish=[&](int i){
     if(i>from)fprintf(rle,"%d,%d,%d,%d,%013llx,%d\n",st,from,i,live,(unsigned long long)mask,cost);
     from=i;cost=0;
  };
  auto emit=[&](){
     for(int j=0;j<50;j++)if(stats[j][0])fprintf(agg,"%d,%d,%d,%d,%d\n",st,j+840,stats[j][0],stats[j][1],stats[j][2]);
     for(int x=0;x<3;x++)for(int o=0;o<128;o++)for(int g=0;g<2;g++)if(freq[x][o][g])fprintf(touch,"%d,%d,%d,%d,%d\n",st,x==0?865:x==1?875:880,o,g,freq[x][o][g]);
     memset(stats,0,sizeof(stats));memset(freq,0,sizeof(freq));
  };
  walk([&](int i,int op,int k,int* q){
     if(st+1<nstage&&i==start[st+1]){finish(i);emit();st++;}
     if(e<edges.size()&&edges[e].op==i){
       finish(i);
       while(e<edges.size()&&edges[e].op==i){
         auto h=edges[e++];live+=h.dw;mask^=uint64_t(1)<<(h.q-840);
       }
       assert(live>=840&&live<=889);
     }
     int guarded=(dep>0 || op>=128);auto &s=stats[live-840];++s[0];
     if(k==3){
        ++s[1];s[2]+=guarded;cost++;
        fprintf(t,"%d,%d,%d,%d,%d,%d,%d,%d\n",st,i,live,op&127,q[0],q[1],q[2],guarded);
     }
     int top=*max_element(q,q+3);
     for(int x=0;x<3;x++)if(top>=(x==0?865:x==1?875:880))freq[x][op&127][guarded]++;
  });
  finish(n);emit();
  fclose(t);fclose(rle);fclose(touch);fclose(agg);
  return st+1;
}