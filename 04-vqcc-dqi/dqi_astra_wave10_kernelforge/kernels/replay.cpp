// SPDX-License-Identifier: Apache-2.0
// Read emitted Kickmix KMX. No random samples. A classical bit is a linear
// combination of independent HMR outcomes. Each set bit in the phase word
// is a nonzero coefficient on one of those outcomes.
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <iostream>
#include <vector>
#include <cassert>
#include <algorithm>
using namespace std;
struct Op{string name;int a=-1,b=-1,c=-1,mask=-1;};
int mul(int a,int b){
 int r=0;for(;b;b>>=1){if(b&1)r^=a;a*=2;if(a&64)a^=0x43;}
 return r;
}
int inv(int x){if(!x)return 0;for(int i=1;i<64;i++)if(mul(x,i)==1)return i;abort();}
int field12(int x,int y){
 int r=0;for(;y;y>>=1){if(y&1)r^=x;x*=2;if(x>=4096)x^=0x1053;}return r;
}
int inv12(int x){int z=1;for(int e=4094;e;e>>=1){if(e&1)z=field12(z,x);x=field12(x,x);}return z;}
void run(string path,bool parent,bool compact=false,bool lift=false,bool fused=false,bool retire=false,int reduced=0){
 ifstream f(path);assert(f);string line;vector<Op> ops;int tof=0;
 int n=parent?12:6;
 while(getline(f,line)){
  istringstream s(line);Op op;
  if(!(s>>op.name)||op.name=="APPEND_TO_REGISTER"||op.name=="REGISTER")continue;
  string y;int j=0;
  while(s>>y){
   if(y=="if"){s>>y;assert(y.at(0)=='b');op.mask=stoi(y.substr(1));break;}
   assert(y[0]=='q'||y[0]=='b');
   int k=stoi(y.substr(1));(j==0?op.a:j==1?op.b:op.c)=k;j++;
  }
  if(op.mask>=0)assert(op.name=="Z"||op.name=="CZ"||op.name=="BIT_INVERT"||op.name=="PUSH_CONDITION");
  if(op.name=="CCX")tof++;
  ops.push_back(op);
 }
 assert(tof==(retire?2:lift?64:reduced?17+15*parent:20-int(compact)+15*parent));
 int coeff=0,dirty=0,wrong=0;
 for(int x=0;x<(1<<n);x++){
  unsigned q[64]{},m[64]{},phase=0,hm=0,control=0;
  if(fused){m[0]=1u<<30;m[1]=1u<<31;if(!x)phase=m[0]^m[1];}
  for(int j=0;j<n;j++)q[j]=x>>j&1;
  if(retire){
   int a=x&7,b=x>>3,y=0,t=0;
   auto f=[](int a,int b){int z=0;for(;b;b>>=1){if(b&1)z^=a;a*=2;if(a&8)a^=11;}return z;};
   t=f(a,a)^f(a,b)^f(5,f(b,b));
   for(int i=1;i<8;i++)if(f(i,t)==1)y=i;
   for(int k=0;k<3;k++)q[6+k]=y>>k&1;
  }
  for(auto &op:ops){
   auto [name,a,b,c,k]=op;
   if(name=="PUSH_CONDITION"){assert(fused&&!control&&k>=0);control=m[k];continue;}
   if(name=="POP_CONDITION"){assert(fused&&control);control=0;continue;}
   if(control)assert(k<0&&(name=="Z"||name=="CZ"));
   if(name=="R"){assert(q[a]==0);}
   else if(name=="HMR"){m[b]=1u<<hm++;if(q[a])phase^=m[b];q[a]=0;}
   else if(name=="BIT_INVERT"){assert(k>=0);m[a]^=m[k];}
   else if(name=="BIT_STORE0")m[a]=0;
   else if(name=="SWAP")swap(q[a],q[b]);
   else if(name=="X")q[a]^=1;
   else if(name=="CX")q[b]^=q[a];
   else if(name=="CCX")q[c]^=q[a]&q[b];
   else if(name=="Z"||name=="CZ"){
    assert(k>=0||control);if(q[a]&&(name=="Z"||q[b]))phase^=control?control:m[k];
   }else{cerr<<name;abort();}
  }
  assert(!control&&hm==(retire?3u:lift?27u:reduced?unsigned(reduced):compact?11u:fused?10u:9u));
  int a=x&63,b=x>>6;
  int answer=retire?0:lift?inv12(x):inv(parent?(mul(a,a)^mul(a,b)^mul(42,mul(b,b))):x);
  uint64_t z=0;for(int j=0;j<64;j++)z|=uint64_t(q[j])<<j;int bits=n+(retire?0:lift?12:6);
  wrong+=((z&((1<<bits)-1))!=(x|(answer<<n)));
  dirty+=(z>>bits)!=0;
  coeff+=phase!=0;
 }
 cout<<path<<" distinct="<<(1<<n)<<" HMR_vectors_per_input="<<(retire?8:lift?134217728:reduced?(1<<reduced):compact?2048:fused?1024:512)<<" charged="<<tof<<" dirty="<<dirty<<" wrong="<<wrong<<" phase_nonzero="<<coeff<<endl;
 assert(!coeff&&!dirty&&!wrong);
}
int main(int argc,char**argv){
 assert(argc==8||argc==11);
 if(argc==11){
  run(argv[8],false,false,false,false,false,11);
  run(argv[9],false,false,false,false,false,17);
  run(argv[10],true,false,false,false,false,17);
 }
 run(argv[7],false,false,false,false,true);run(argv[6],false,false,false,true);run(argv[5],true,false,true);run(argv[1],false);run(argv[2],true);run(argv[3],false,true);run(argv[4],true,true);
}