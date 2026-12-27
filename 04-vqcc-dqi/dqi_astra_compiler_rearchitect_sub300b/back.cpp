// SPDX-License-Identifier: Apache-2.0
#include "stream.h"
// Reverse-mode exact obligations, in F2 with interned, opaque AND variables.
#include "reverse.h"
constexpr int WORDS=512;
struct Vec{
 U v[WORDS]={};int l=WORDS,h=-1;
 void zero(){for(int i=l;i<=h;i++)v[i]=0;l=WORDS;h=-1;}
 void trim(){while(l<=h&&!v[l])l++;while(h>=l&&!v[h])h--;if(l>h)l=WORDS,h=-1;}
 void flip(int j){int a=j/64;l=min(l,a);h=max(h,a);v[a]^=U(1)<<(j%64);trim();}
 void add(const Vec&x){if(x.h<0)return;l=min(l,x.l);h=max(h,x.h);for(int i=x.l;i<=x.h;i++)v[i]^=x.v[i];trim();}
 void retire(Vec&bad){for(int i=l;i<=h;i++)bad.v[i]|=v[i];zero();}
};
Vec m[Q],bad,one;
using Small=bitset<128>;
struct Space {
 Small v[Q];Small e[128];int rank=0;
 void add(Small t){
   while(t.any()){
    int j=(int)t._Find_first();
    if(e[j].none()){e[j]=t;rank++;return;}
    t^=e[j];
   }
 }
 void drop(int x){add(v[x]);v[x].reset();}
 int finish(){for(int i=0;i<Q;i++)drop(i);int r=rank;rank=0;for(auto&j:e)j.reset();return r;}
};
struct Block{int lo,hi,n;};Space s[2];
int main(int argc,char**argv){
 Data d(argv[1]);Rev rev[7];for(int i=0;i<7;i++)rev[i].init(d.cols[i]);
 int n,k,i,j;FILE*f=fopen("claims.txt","r");assert(f&&fscanf(f,"%d%d",&n,&k)==2&&n<=64*WORDS);
 vector<int> tok(327469,-1);vector<Vec> ledger(k);
 while(fscanf(f,"%d%d",&i,&j)==2&&i>=0)tok[i]=j;
 vector<pair<int,int>> demand;
 while(fscanf(f,"%d%d",&i,&j)==2)demand.push_back({i,j});fclose(f);sort(demand.begin(),demand.end());
 vector<Block> blocks;Block r{};f=fopen("blocks.txt","r");while(fscanf(f,"%d%d%d",&r.lo,&r.hi,&r.n)==3)blocks.push_back(r);fclose(f);
 int proved=0,partial=0,in=0,depth=0,ord=327469;
 FILE*ro=fopen("ranks.csv","w");fprintf(ro,"begin,end,dimension,left,right\n");
 for(int ix=N;ix-->0;){
   int t=rev[0].next<unsigned char>(),a=(t>>4)&3;
   if(t==1){depth++;continue;}if(t==129){assert(--depth>=0);continue;}
   if(!a)continue;
   int x=-1,y=-1,z=-1;
   if(a==3){x=rev[1].next<I>();y=rev[2].next<I>();z=rev[3].next<I>();ord--;if(!blocks.empty()&&ord==blocks.back().hi)in=1;}
   if(a==2){x=rev[4].next<I>();y=rev[5].next<I>();}
   if(a==1)x=rev[6].next<I>();
   bool top=t<128&&depth==0;
   auto retire=[&](int w){m[w].retire(bad);if(in)for(auto&b:s)b.drop(w);};
   switch(t&127){
    case 17:if(top)one.add(m[x]);else if(m[x].h>=0){for(int j=m[x].l;j<=m[x].h;j++)bad.v[j]|=m[x].v[j];}
      if(in)for(auto&b:s)b.add(b.v[x]);break;
    case 18:case 80:if(top){m[x].zero();if(in)for(auto&b:s)b.v[x].reset();}else retire(x);break;
    case 33:if(top){m[x].add(m[y]);if(in)for(auto&b:s)b.v[x]^=b.v[y];}else{
      for(int j=m[y].l;j<=m[y].h;j++)bad.v[j]|=m[y].v[j];
      if(in)for(auto&b:s)b.add(b.v[y]);
    }break;
    case 34:if(top){swap(m[x],m[y]);if(in)for(auto&b:s)swap(b.v[x],b.v[y]);}else{retire(x);retire(y);}break;
    case 49:if(top){
       if(tok[ord]>=0)ledger[tok[ord]].add(m[z]);
       else for(int j=m[z].l;j<=m[z].h;j++)bad.v[j]|=m[z].v[j];
       if(in)for(auto&b:s)b.add(b.v[z]);
    }else retire(z);break;
    case 50:retire(y);retire(z);break;
   }
   if(a==3){
     while(!demand.empty()&&demand.back().first/2==ord){
        auto [p,h]=demand.back();demand.pop_back();
        m[p&1?y:x].flip(h);
     }
     if(in){
       auto [l,h,b]=blocks.back();assert(t==49&&h-l<128);
       s[0].v[x].set(ord-l);s[1].v[y].set(ord-l);
       if(ord==l){int u=s[0].finish(),v=s[1].finish();
        fprintf(ro,"%d,%d,%d,%d,%d\n",l,h,b,u,v);if(u==b&&v==b)proved++;else partial++;
        in=0;blocks.pop_back();}
     }
   }
 }
 assert(!ord&&!depth&&!in&&blocks.empty()&&demand.empty());
 for(auto&v:ledger)v.retire(bad);one.retire(bad);for(int j:d.s)m[j].retire(bad);
 int fail=0;
 for(int h=0;h<n;h++)if((bad.v[h/64]>>(h%64))&1){if(fail<12)printf("mismatch at %d\n",h);fail++;}
 printf("claims=%d bad=%d exact projection ranks=%d other=%d\n",n,fail,proved,partial);
 fclose(ro);assert(!fail);
 f=fopen("proof.json","w");fprintf(f,R"({"obligations":%d,"failed":%d,"exact_rank_blocks":%d,"other":%d})",n,fail,proved,partial);fclose(f);
}
