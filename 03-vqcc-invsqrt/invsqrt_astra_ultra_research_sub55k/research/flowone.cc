// SPDX-License-Identifier: Apache-2.0
// Full-domain, multi-controller screen. Preserve the unrouted toggles of each
// propagated trajectory until both signed margins are evaluated at the target
// angles. A zero toggle is the original trajectory on the chosen base.
// Compile including the design and arithmetic functions in wildcascade.cc.
// Rename its main via the small wrapper extracted by flowone.py.
#include "flowmath.hpp"
struct Row{
    int id,flips,x; unsigned int key;
    int a0,a1,q,k,ea,eb;
    I as,bs;
};
struct Set{
    int id;Design d;int bs=0,ori=0;
    int count[40]={},inf[40]={};
};
struct Val{ I s,m; int changed; int fail; };
Trace ta;
Val values[1<<19];
Val pay(int P){
    int i=P&524287;
    if(sg[i]!=x){
        sg[i]=x;
        bool bad=false;Out q=result(P,u,rr,bad);
        int b=bit(q.q,q.u,q.k);
        values[i]={max(q.s0,q.s1),b?q.s1:q.s0,q.W0!=q.W1,bad};
        words++;
    }
    return values[i];
}
int main(int argc,char**argv){
 assert(argc>=5);
 auto cfg=fopen(argv[1],"rb");assert(cfg);
 assert(fread(delta,8,33,cfg)==33&&fread(H,4,4096,cfg)==4096&&fread(weights,4,24,cfg)==24);fclose(cfg);
 for(int i=0;i<33;i++)for(int j=0;j<256;j++)if(j>>(i%8)&1)price[i/8][j]+=U(delta[i]);
 auto data=fopen("scratch/fz65.bin","rb"),ref=fopen("scratch/targets.u64","rb");assert(data&&ref);
 FILE*in=fopen(argv[2],"r");assert(in);
 I cut=atoll(argv[3]);
 vector<Set> designs;int id;
 while(fscanf(in,"%d",&id)==1){
    Set s{};s.id=id;
    int flip;
    assert(fscanf(in,"%d%d%d",&s.d.lo1,&s.d.lo2,&flip)==3);
    for(auto &m:s.d.dref)assert(fscanf(in,"%u",&m)==1);
    for(auto &m:s.d.pref)assert(fscanf(in,"%u",&m)==1);
    designs.push_back(s);
 }
 fclose(in);
 FILE*f=fopen(argv[4],"wb");assert(f);
 for(x=1;x<=N;x++){
    assert(fread(&u,sizeof(u),1,data)==1&&fread(&rr,sizeof(rr),1,ref)==1);
    for(auto&s:designs){
       int P=front(s.d,u,x,ta);Val A=pay(P);s.ori+=A.m<0;s.bs+=A.s<0;
       for(int j=7;j<=38;j++){
          if(j==18)j=32;
          Trace tb;
          int Q=front(s.d,u,x,tb,j);
          unsigned ka=j<20?ta.D1[j-7]:ta.P2[j-32];
          assert(ka==(j<20?tb.D1[j-7]:tb.P2[j-32]));
          Val B=pay(Q);
          if(A.s<cut||B.s<cut||A.fail||B.fail){
             Row z{s.id,j,x,ka,P,Q,u.q,u.k,A.fail,B.fail,A.s,B.s};
             assert(fwrite(&z,sizeof(z),1,f)==1);
             s.count[j]++;s.inf[j]+=max(A.s,B.s)<0;
          }
       }
    }
 }
 fclose(f);
 for(auto&s:designs){
    printf("id %d refbad %d priorbad %d risk",s.id,s.bs,s.ori);
    for(int j=7;j<=38;j++){if(j==18)j=32;printf(" %d:%d/%d",j,s.count[j],s.inf[j]);}
    puts("");
 }
 PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
 printf("rows %d distinct %lld peak %llu s %.2f\n",N,words,(unsigned long long)p.PeakWorkingSetSize,clock()/double(CLOCKS_PER_SEC));return 0;
}
