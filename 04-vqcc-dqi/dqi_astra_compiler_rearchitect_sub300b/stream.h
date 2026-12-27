// SPDX-License-Identifier: Apache-2.0
// New bounded reader. Column semantics follow the archived kmbsim.cpp.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cassert>
#include <algorithm>
#include <string>
#include <vector>
#include <array>
#include <map>
#include <set>
#include <bitset>
#include <unordered_map>
#include <utility>
using namespace std;
using U=uint64_t;
using I=uint32_t;
constexpr int Q=889, N=67835041;
using W=bitset<Q>;
using Ids=array<int,Q>;
struct Stage {char name[48];int lo,hi,cost;};
vector<Stage> stages;
template<class T>T get(FILE*f){T t;assert(fread(&t,sizeof(T),1,f)==1);return t;}
struct Col{
 FILE*f;int here=0,n=0;U todo;unsigned char*buf;
 void start(const char*path,U off,U len){f=fopen(path,"rb");assert(f&&!_fseeki64(f,off,SEEK_SET));todo=len;buf=new unsigned char[1<<18];}
 template<class T>T next(){
  if(here==n){n=(int)min<U>(1<<18,todo);assert(n>0&&fread(buf,1,n,f)==size_t(n));todo-=n;here=0;}
  T t;memcpy(&t,buf+here,sizeof(t));here+=sizeof(T);return t;
 }
};
struct Op{int i,t,k,w[3],b,c;};
struct Data{
 Col cols[9];vector<int> s,e;
 Data(const char*path){
  FILE*f=fopen(path,"rb");assert(f);
  _fseeki64(f,16,SEEK_SET);assert(get<I>(f)==2&&get<I>(f)==889&&get<I>(f)==97542);
  I nr=get<I>(f);assert(get<U>(f)==N);_fseeki64(f,104,SEEK_SET);
  for(I i=0;i<nr;i++){
    _fseeki64(f,16,SEEK_CUR);int n=get<I>(f),m=get<I>(f);string name(n,' ');assert(fread(name.data(),1,n,f)==(size_t)n&&m==12);
    auto&v=(name[0]=='S'?s:e);int idx=stoi(name.substr(1));if(int(v.size())<12*(idx+1))v.resize(12*(idx+1));
    for(int j=0;j<m;j++){I w=get<I>(f);assert((w>>31)==(name[0]=='S'));v[12*idx+j]=w&0x7fffffff;}
  }
  for(int j=0;j<9;j++){assert(get<U>(f)==U(j+1));U len=get<U>(f);cols[j].start(path,_ftelli64(f),len);_fseeki64(f,len,SEEK_CUR);}
  fclose(f);
  f=fopen("stages.txt","r");Stage z;while(fscanf(f,"%47s%d%d%d",z.name,&z.lo,&z.hi,&z.cost)==4)stages.push_back(z);fclose(f);
  assert(stages.size()==13&&s.size()==840&&e.size()==49140);
 }
 Op op(int i){
  int t=cols[0].next<unsigned char>(),k=(t>>4)&3;
  Op o{i,t,k,{-1,-1,-1},-1,-1};
  int a=k==3?1:k==2?4:6;
  for(int j=0;j<k;j++){o.w[j]=cols[a+j].next<I>();assert(o.w[j]>=0&&o.w[j]<Q);}
  if(t&64)o.b=cols[7].next<I>();if(t&128)o.c=cols[8].next<I>();
  return o;
 }
 void done(){for(auto&c:cols){assert(!c.todo&&c.n==c.here);fclose(c.f);delete[]c.buf;}}
};
string wires(const W& w){
 string s;
 for(int i=0;i<Q;i++)if(w[i]){
   if(!s.empty())s+=".";s+=to_string(i);
   int j=i;while(i+1<Q&&w[i+1])i++;
   if(i>j)s+="-"+to_string(i);
 }
 return s;
}
U rng(U& x){x^=x<<13;x^=x>>7;x^=x<<17;return x;}
int mul(int a,int b){int r=0;while(b){if(b&1)r^=a;b>>=1;a<<=1;if(a&4096)a^=0x1053;}return r;}
struct Witness{
 U seed=345467097012345ull,active=~U(0),phase=0,correct=0;
 U b[97542]{},q[889]{},original[889]{};
 vector<U> stk;
 Witness(const Data& d,bool special=false){
    for(auto i:d.e)b[i]=rng(seed);
    int alpha[4095]={1};for(int i=1;i<4095;i++)alpha[i]=mul(2,alpha[i-1]);
    U synd=6781623519ull;
    for(int j=0;j<64;j++){
     int y[70]={};set<int> used;
     int weight=j<35?j:35;
     for(int l=0;l<weight;l++){
       int i;do{i=rng(synd)%4095;}while(!used.insert(i).second);
       int x=1+rng(synd)%4095,t=x;
       for(int a=0;a<70;a++){t=mul(t,alpha[i]);y[a]^=t;}
       for(int a=0;a<12;a++)if((x>>a)&1)correct^=b[d.e[i*12+a]]&(U(1)<<j);
     }
     for(int i=0;i<840;i++)if((y[i/12]>>(i%12))&1)q[d.s[i]]|=U(1)<<j;
    }
    if(special){
     FILE*f=fopen("gauge.txt","r");assert(f);
     for(auto i:d.s){int h=fgetc(f);assert(h==48||h==49);q[i]=(q[i]&~U(1))|(h-48);}
     fclose(f);
    }
    memcpy(original,q,sizeof q);
 }
 void step(const Op&o){
  U a=active&(o.c<0?~U(0):b[o.c]);auto [x,y,z]=o.w;
  switch(o.t&127){
   case 1:if(o.t==129){stk.push_back(active);active=a;}else{active=stk.back();stk.pop_back();}break;
   case 6:break;case 0:phase^=a;break;
   case 64:b[o.b]&=~a;break;case 65:b[o.b]|=a;break;case 66:b[o.b]^=a;break;
   case 16:phase^=q[x]&a;break;case 17:q[x]^=a;break;
   case 18:phase^=rng(seed)&q[x]&a;q[x]&=~a;break;
   case 80:{U m=rng(seed);phase^=q[x]&a&m;q[x]&=~a;b[o.b]=(b[o.b]&~a)|(m&a);}break;
   case 32:phase^=q[x]&q[y]&a;break;case 33:q[y]^=q[x]&a;break;
   case 34:{U v=(q[x]^q[y])&a;q[x]^=v;q[y]^=v;}break;
   case 48:phase^=q[x]&q[y]&q[z]&a;break;case 49:q[z]^=q[x]&q[y]&a;break;
   case 50:{U v=(q[y]^q[z])&q[x]&a;q[y]^=v;q[z]^=v;}break;
   default:assert(false);
  }
 }
};
